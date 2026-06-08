"""Faithful RestoreLCC lost-component compensation (Feng et al., NeurIPS 2025).

Reimplemented from the authors' repo (github.com/zijian678/restorelcc): the
per-head lost-component extraction of ``utils/components.py`` and the constant
injection of ``models/modeling_llama.py``.

Per attention head ``h`` we collect the head-output activations (the input to
``o_proj``, reshaped to ``H x D``) on calibration data, for the *dense* and the
*pruned* model, and form the activation loss

    dZ_h = Z_dense_h - Z_pruned_h            (Eq. 2, shape (N, D))

We SVD it and reconstruct the *mean* lost component truncated to rank ``k``
(their ``obtain_main_components``):

    dZ_h = U S Vᵀ ;   c_h = Σ_{i<k} mean_t(U[:,i]) · S_i · V_i      (Eqs. 3–4)

This is the rank-``k`` truncation of ``mean_t(dZ_h)`` in the SVD basis. The
authors' full method then learns per-direction magnitudes on Alpaca and selects
top-k heads by contrastive probing; the *fine-tuning-free* core used here is the
constant ``c_h`` itself (their non-trained injection, and the part that is
calibration-driven rather than task-trained).

Injection (their ``modeling_llama``): the head output gets ``+ c_h`` before
``o_proj``. Since ``o_proj`` is linear, that equals adding ``W_o · c_full`` as a
bias on ``o_proj`` (``c_full`` = concatenated per-head ``c_h``) — free at
inference, preserving sparsity and speed, exactly as RestoreLCC promises.
"""

from __future__ import annotations

import torch
from tqdm import tqdm

from ramp.llm.model_loader import get_decoder_layers
from ramp.utils.logging_utils import get_logger

_log = get_logger("ramp.restorelcc")


def _o_proj(layer):
    return layer.self_attn.o_proj


@torch.no_grad()
def collect_head_activations(model, calib_data, batch_size=1, device=None,
                             tokens="last"):
    """Cache per-layer head-output activations (the ``o_proj`` input).

    Returns ``{layer_idx: tensor (N, H, D)}``. ``tokens='last'`` keeps the last
    token of each sequence (RestoreLCC's protocol); ``'all'`` keeps every token.
    """
    device = device or next(model.parameters()).device
    layers = get_decoder_layers(model)
    H = model.config.num_attention_heads
    acc = {li: [] for li in range(len(layers))}

    def make_pre_hook(li):
        def pre_hook(_mod, inp):
            x = inp[0].detach()                      # (B, T, H*D)
            B, T, HD = x.shape
            D = HD // H
            x = x.view(B, T, H, D)
            x = x[:, -1, :, :] if tokens == "last" else x.reshape(B * T, H, D)
            acc[li].append(x.float().cpu())
        return pre_hook

    handles = [_o_proj(layer).register_forward_pre_hook(make_pre_hook(li))
               for li, layer in enumerate(layers)]
    for i in tqdm(range(0, calib_data.shape[0], batch_size),
                  desc="RestoreLCC head-act collect"):
        model(calib_data[i:i + batch_size].to(device))
    for h in handles:
        h.remove()
    return {li: torch.cat(acc[li], dim=0) for li in acc}


def _main_component_head(dZ_h: torch.Tensor, rank: int) -> torch.Tensor:
    """``c_h = Σ_{i<k} mean(U[:,i]) S_i V_i`` for one head (their Eqs. 3–4)."""
    X = dZ_h.float()
    U, S, Vt = torch.linalg.svd(X, full_matrices=False)
    k = min(rank, S.shape[0])
    coeff = U[:, :k].mean(dim=0)                      # mean projection αᵢ
    return ((coeff * S[:k]).unsqueeze(1) * Vt[:k, :]).sum(dim=0)   # (D,)


def compute_main_components(dense_acts, pruned_acts, rank=10):
    """Per-layer main components and per-head lost-energy.

    Returns ``(comps, energy)`` where ``comps[li]`` is ``(H, D)`` and
    ``energy[li]`` is ``(H,)`` (``||dZ_h||``, used for optional head selection).
    """
    comps, energy = {}, {}
    for li in tqdm(sorted(dense_acts), desc="RestoreLCC SVD per head"):
        dZ = dense_acts[li] - pruned_acts[li]        # (N, H, D)
        N, H, D = dZ.shape
        c = torch.zeros(H, D)
        e = torch.zeros(H)
        for h in range(H):
            Xh = dZ[:, h, :]
            c[h] = _main_component_head(Xh, rank)
            e[h] = Xh.norm()
        comps[li] = c
        energy[li] = e
    return comps, energy


def _select_topk_heads(energy, topk):
    """Indices of the ``topk`` highest-energy heads across all layers."""
    flat = []
    for li in sorted(energy):
        for h in range(energy[li].shape[0]):
            flat.append((float(energy[li][h]), li, h))
    flat.sort(reverse=True)
    return {(li, h) for _, li, h in flat[:topk]}


@torch.no_grad()
def install_restorelcc(model, comps, energy=None, topk_heads=None):
    """Fold each layer's main component into ``o_proj.bias`` (free at inference).

    ``topk_heads``: if set, only the top-``k`` heads by lost-energy are
    compensated (RestoreLCC's ``use_topk_heads``); the rest are zeroed. Here the
    ranking is by activation-loss energy on the calibration set — a
    calibration-driven proxy for the paper's contrastive-probing head score.
    """
    layers = get_decoder_layers(model)
    H = model.config.num_attention_heads
    selected = None
    if topk_heads is not None and energy is not None:
        selected = _select_topk_heads(energy, topk_heads)

    n_heads_used = 0
    for li, layer in enumerate(layers):
        c = comps[li].clone()                        # (H, D)
        if selected is not None:
            for h in range(H):
                if (li, h) not in selected:
                    c[h] = 0.0
                else:
                    n_heads_used += 1
        else:
            n_heads_used += H
        o = _o_proj(layer)
        c_full = c.reshape(-1).to(o.weight.device, o.weight.dtype)   # (H*D,)
        bias_add = (o.weight.data.to(torch.float32)
                    @ c_full.to(torch.float32)).to(o.weight.dtype)
        if o.bias is None:
            o.bias = torch.nn.Parameter(bias_add)
        else:
            o.bias.data += bias_add
    _log.info("RestoreLCC installed on %d heads (rank-k main component, "
              "o_proj bias)", n_heads_used)
    return model


@torch.no_grad()
def restorelcc_compensate(model, calib_data, dense_acts, rank=10,
                          topk_heads=None, batch_size=1, device=None):
    """End-to-end: cache pruned head acts, build main components, install them.

    ``dense_acts`` must be the head activations cached on the *dense* model
    *before* pruning (use :func:`collect_head_activations`).
    """
    pruned_acts = collect_head_activations(model, calib_data,
                                           batch_size=batch_size, device=device)
    comps, energy = compute_main_components(dense_acts, pruned_acts, rank=rank)
    return install_restorelcc(model, comps, energy=energy, topk_heads=topk_heads)
