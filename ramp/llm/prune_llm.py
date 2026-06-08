"""Prune a HuggingFace causal LM with a chosen mask, then a chosen compensator.

Two orthogonal axes, so the comparison is clean:

  * **mask**       : ``ramp`` (``|W| std``) | ``wanda`` (``|W| rms``) | ``magnitude``
  * **compensator**: ``none`` | ``restorelcc`` (per-head rank-k lost component)
                     | ``constant`` (RAMP's free-bias mean shift, all linears)

The three headline configs are:
  1. mask=wanda,  compensator=none           — Wanda baseline
  2. mask=wanda,  compensator=restorelcc     — Wanda + RestoreLCC
  3. mask=ramp,   compensator=restorelcc     — RAMP (recoverability-aware mask)

Selection is global per-matrix (required for RAMP's per-column std to bite).
GPU path; shape-validated on a tiny LLaMA on CPU (see tests/scripts).
"""

from __future__ import annotations

import torch
from tqdm import tqdm

from ramp.baselines import global_mask, per_row_mask
from ramp.llm.hooks import WrappedRAMP
from ramp.llm.model_loader import find_layers, get_decoder_layers
from ramp.utils.logging_utils import get_logger

_log = get_logger("ramp.prune_llm")


def _all_linears(model):
    out = {}
    for li, layer in enumerate(get_decoder_layers(model)):
        for name, m in find_layers(layer).items():
            out[f"layers.{li}.{name}"] = m
    return out


@torch.no_grad()
def calibrate(model, calib_data, batch_size=1, device=None,
              collect_head_acts=False, sample_size=0):
    """Dense calibration pass.

    Returns ``(linears, wrapped, dense_head_acts)``:
      * ``wrapped`` — per-linear ``WrappedRAMP`` with input mean/2nd-moment and
        the dense output mean ``E[z_dense]`` (and, if ``sample_size>0``, a buffer
        of raw input rows for the iterative pruner).
      * ``dense_head_acts`` — ``{layer: (N, H, D)}`` head outputs (``o_proj``
        input), only if ``collect_head_acts`` (needed by RestoreLCC).
    """
    device = device or next(model.parameters()).device
    linears = _all_linears(model)
    wrapped = {n: WrappedRAMP(m, device, sample_size=sample_size)
               for n, m in linears.items()}

    handles = [m.register_forward_hook(
        (lambda w: (lambda _mod, inp, out: w.add_batch_forward(
            inp[0].detach(), out.detach())))(wrapped[n]))
        for n, m in linears.items()]

    head_acc = None
    if collect_head_acts:
        H = model.config.num_attention_heads
        layers = get_decoder_layers(model)
        head_acc = {li: [] for li in range(len(layers))}

        def make_pre(li):
            def pre(_mod, inp):
                x = inp[0].detach()
                B, T, HD = x.shape
                D = HD // H
                head_acc[li].append(x.view(B, T, H, D)[:, -1, :, :].float().cpu())
            return pre
        handles += [get_decoder_layers(model)[li].self_attn.o_proj
                    .register_forward_pre_hook(make_pre(li))
                    for li in range(len(layers))]

    for i in tqdm(range(0, calib_data.shape[0], batch_size),
                  desc="calibration (dense fwd)"):
        model(calib_data[i:i + batch_size].to(device))
    for h in handles:
        h.remove()

    dense_head_acts = ({li: torch.cat(v, dim=0) for li, v in head_acc.items()}
                       if head_acc is not None else None)
    return linears, wrapped, dense_head_acts


def _iterative_mask(wm, sparsity, rank, delta_s):
    """Run the closed-loop joint pruner on one linear, return its keep-mask.

    Uses the buffered input rows to recompute recoverability each round and
    re-protect coordinates the compensator could not absorb (the circular
    prune <-> compensate <-> residual-feedback loop of :class:`JointPruner`).
    The loop's internal compensator only *guides* the mask; final recovery is
    done by the chosen LLM compensator (e.g. RestoreLCC).
    """
    from ramp.joint_prune import JointPruner
    W = wm.layer.weight.data.float()
    X = wm.input_sample().float()
    jp = JointPruner(target_sparsity=sparsity, rank=rank, delta_s=delta_s,
                     free_bias=True)
    return jp.run(W, X).mask


@torch.no_grad()
def apply_masks(linears, wrapped, sparsity, mask_method="ramp",
                selection="global", rank=16, delta_s=0.05):
    """Score, select, and zero weights in place. Returns ``{name: mask}``.

    ``mask_method='ramp_iterative'`` runs the full closed-loop joint pruner per
    linear (needs ``calibrate(..., sample_size>0)``); the others are single-shot
    score + global/per-row top-k.
    """
    masks = {}
    for name, wm in tqdm(wrapped.items(), desc=f"{mask_method} masks"):
        if mask_method == "ramp_iterative":
            mask = _iterative_mask(wm, sparsity, rank, delta_s)
        else:
            if mask_method == "ramp":
                score = wm.ramp_score()
            elif mask_method == "wanda":
                score = wm.wanda_score()
            elif mask_method == "magnitude":
                score = wm.layer.weight.data.float().abs()
            else:
                raise ValueError(f"unknown mask_method {mask_method!r}")
            mask = (global_mask(score, sparsity) if selection == "global"
                    else per_row_mask(score, sparsity))
        masks[name] = mask
        lin = linears[name]
        lin.weight.data *= mask.to(lin.weight.dtype).to(lin.weight.device)
        wm.free()
    return masks


@torch.no_grad()
def install_constant_compensator(model, calib_data, linears, dense_out_mean,
                                 batch_size=1, device=None):
    """RAMP's free-bias constant compensator on *every* linear.

    ``c = E[z_dense] - E[z_pruned]`` folded into ``layer.bias``. This is the
    rank-∞ mean-shift (RestoreLCC's constant ``c`` with a free bias), applied to
    all linears rather than only attention heads.
    """
    device = device or next(model.parameters()).device
    acc = {n: {"sum": torch.zeros_like(dense_out_mean[n]), "n": 0} for n in linears}

    def make_hook(name):
        def hook(_mod, inp, out):
            o = out.reshape(-1, out.shape[-1]).float()
            acc[name]["sum"] += o.sum(dim=0)
            acc[name]["n"] += o.shape[0]
        return hook

    handles = [linears[n].register_forward_hook(make_hook(n)) for n in linears]
    for i in tqdm(range(0, calib_data.shape[0], batch_size),
                  desc="constant compensator (pruned fwd)"):
        model(calib_data[i:i + batch_size].to(device))
    for h in handles:
        h.remove()

    n_installed = 0
    for name, lin in linears.items():
        n = max(acc[name]["n"], 1)
        c = (dense_out_mean[name] - acc[name]["sum"] / n).to(lin.weight.dtype)
        if c.abs().max() == 0:
            continue
        if lin.bias is None:
            lin.bias = torch.nn.Parameter(c.to(lin.weight.device))
        else:
            lin.bias.data += c.to(lin.bias.device)
        n_installed += 1
    _log.info("installed constant compensators on %d/%d linears",
              n_installed, len(linears))
    return model


def _sparsity_of_linears(linears):
    tot = sum(l.weight.numel() for l in linears.values())
    zer = sum((l.weight == 0).sum().item() for l in linears.values())
    return zer / max(tot, 1)


def prune(model, calib_data, sparsity=0.5, mask_method="ramp",
          compensator="none", selection="global", rank=10, topk_heads=None,
          iter_rank=16, delta_s=0.05, sample_size=512,
          tokenizer=None, alpaca=None, lcc_epochs=3, lcc_lr=1e-3,
          lcc_batch=4, lcc_seqlen=256, lora_r=8, lora_lr=1e-4,
          batch_size=1, device=None):
    """Full pipeline: calibrate -> mask -> compensate. Returns the (possibly
    PEFT-wrapped) model; the mask sparsity is stashed on ``model._ramp_sparsity``.

    masks: ramp | ramp_iterative | wanda | magnitude | sparsegpt
    recovery: none | restorelcc | restorelcc_trained | constant | lora | dora
    """
    need_heads = compensator in ("restorelcc", "restorelcc_trained")
    dense_out_mean = None

    # ---- mask ----
    if mask_method == "sparsegpt":
        # SparseGPT does its own per-block calibration + weight reconstruction,
        # so cache dense head activations (for RestoreLCC) BEFORE it prunes.
        dense_head_acts = None
        if need_heads:
            from ramp.llm.restorelcc import collect_head_activations
            with torch.no_grad():
                dense_head_acts = collect_head_activations(
                    model, calib_data, batch_size=batch_size, device=device)
        from ramp.llm.sparsegpt import prune as sparsegpt_prune
        sparsegpt_prune(model, calib_data, sparsity=sparsity, device=device)
        linears = _all_linears(model)
    else:
        need_sample = (mask_method == "ramp_iterative")
        with torch.no_grad():
            linears, wrapped, dense_head_acts = calibrate(
                model, calib_data, batch_size=batch_size, device=device,
                collect_head_acts=need_heads,
                sample_size=sample_size if need_sample else 0)
            dense_out_mean = {n: wrapped[n].out_mean.clone() for n in wrapped}
            apply_masks(linears, wrapped, sparsity, mask_method=mask_method,
                        selection=selection, rank=iter_rank, delta_s=delta_s)

    achieved = _sparsity_of_linears(linears)   # base-weight sparsity, pre-recovery

    # ---- recovery ----
    if compensator == "none":
        pass
    elif compensator == "restorelcc":
        from ramp.llm.restorelcc import restorelcc_compensate
        with torch.no_grad():
            restorelcc_compensate(model, calib_data, dense_head_acts, rank=rank,
                                  topk_heads=topk_heads, batch_size=batch_size,
                                  device=device)
    elif compensator == "restorelcc_trained":
        from ramp.llm.restorelcc_train import train_restorelcc
        if tokenizer is None or alpaca is None:
            raise ValueError("restorelcc_trained needs tokenizer and alpaca")
        train_restorelcc(model, calib_data, dense_head_acts, alpaca, tokenizer,
                         rank=rank, topk_heads=topk_heads or 256,
                         epochs=lcc_epochs, lr=lcc_lr, batch_size=lcc_batch,
                         seqlen=lcc_seqlen, device=device)
    elif compensator in ("lora", "dora"):
        from ramp.llm.lora_recover import lora_recover
        if tokenizer is None or alpaca is None:
            raise ValueError("lora/dora needs tokenizer and alpaca")
        model = lora_recover(model, alpaca, tokenizer,
                             use_dora=(compensator == "dora"), r=lora_r,
                             epochs=lcc_epochs, lr=lora_lr, batch_size=lcc_batch,
                             seqlen=lcc_seqlen, device=device)
    elif compensator == "constant":
        if dense_out_mean is None:
            raise ValueError("constant compensator unsupported with this mask")
        with torch.no_grad():
            install_constant_compensator(model, calib_data, linears,
                                         dense_out_mean, batch_size=batch_size,
                                         device=device)
    else:
        raise ValueError(f"unknown compensator {compensator!r}")

    setattr(model, "_ramp_sparsity", achieved)
    _log.info("done: mask=%s compensator=%s sparsity=%.4f selection=%s",
              mask_method, compensator, achieved, selection)
    return model
