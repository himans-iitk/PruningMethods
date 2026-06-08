"""Trained RestoreLCC recovery (the authors' engine, reimplemented in our stack).

The fine-tuning-free core (`restorelcc.py`) injects a *fixed* per-head constant =
the mean lost activation. The authors' actual method **learns** the per-head
component on task data: with the SVD directions `V` fixed, it trains magnitudes
`beta` (and a bias `b`) so the injected `c_h = Vᵀβ + b` minimises a completion-only
LM loss on Alpaca (3 epochs), base frozen. Because `V` is a *full* orthonormal
basis, `Vᵀβ + b` spans any vector — so the trained object is effectively an
**arbitrary per-head constant**, initialised at the SVD mean component and then
optimised. That is what we implement here, applied identically to any pruned
model (Wanda- or RAMP-pruned), so the comparison is apples-to-apples.

Mechanics: a trainable constant is added to each compensated head's output (the
`o_proj` input) via a forward-pre-hook; gradients flow to the constants while the
7B base stays frozen (gradient checkpointing keeps it in memory). After training
the constant is folded into `o_proj.bias` — free at inference, exactly RestoreLCC.

Head selection here is by calibration lost-energy (`--topk_heads`), not the paper's
contrastive probing; it is identical across methods, so it does not bias the
Wanda-vs-RAMP comparison.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tqdm import tqdm

from ramp.llm.model_loader import get_decoder_layers
from ramp.llm.restorelcc import (
    _select_topk_heads,
    collect_head_activations,
    compute_main_components,
)
from ramp.utils.logging_utils import get_logger

_log = get_logger("ramp.restorelcc_train")


class TrainedHeadBias(nn.Module):
    """Trainable per-head constant added to each layer's attention output."""

    def __init__(self, model, init_c, selected):
        super().__init__()
        layers = get_decoder_layers(model)
        self.n_layers = len(layers)
        self.H = model.config.num_attention_heads
        self.c = nn.ParameterDict()
        for li in range(self.n_layers):
            self.c[str(li)] = nn.Parameter(init_c[li].clone().float())  # (H, dh)
            sel = torch.zeros(self.H, 1)
            for h in range(self.H):
                if (li, h) in selected:
                    sel[h, 0] = 1.0
            self.register_buffer(f"sel_{li}", sel)
        self._handles = []

    def _c_full(self, li, dtype):
        sel = getattr(self, f"sel_{li}")
        return (self.c[str(li)] * sel).reshape(-1).to(dtype)        # (H*dh,)

    def install(self, model):
        layers = get_decoder_layers(model)
        for li, layer in enumerate(layers):
            o = layer.self_attn.o_proj

            def pre(_mod, args, li=li):
                x = args[0]
                return (x + self._c_full(li, x.dtype),)
            self._handles.append(o.register_forward_pre_hook(pre))

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    @torch.no_grad()
    def fold_into_bias(self, model):
        """Fold the learned constants into ``o_proj.bias`` and remove hooks."""
        layers = get_decoder_layers(model)
        for li, layer in enumerate(layers):
            o = layer.self_attn.o_proj
            c = self._c_full(li, torch.float32)
            bias_add = (o.weight.data.to(torch.float32) @ c).to(o.weight.dtype)
            if o.bias is None:
                o.bias = nn.Parameter(bias_add, requires_grad=False)
            else:
                o.bias.data += bias_add
        self.remove()


def _build_batches(data, tokenizer, batch_size, seqlen, device):
    """Completion-only LM batches: prompt tokens masked to -100, response kept."""
    exs = []
    for it in data:
        prompt = it["text"].strip()
        full = prompt + it["label"]
        pids = tokenizer(prompt, add_special_tokens=True).input_ids
        fids = tokenizer(full, add_special_tokens=True).input_ids[:seqlen]
        labels = list(fids)
        for i in range(min(len(pids), len(labels))):
            labels[i] = -100                                # mask the prompt
        if sum(1 for x in labels if x != -100) == 0:
            continue
        exs.append((fids, labels))

    pad = tokenizer.pad_token_id
    batches = []
    for i in range(0, len(exs), batch_size):
        chunk = exs[i:i + batch_size]
        m = max(len(f) for f, _ in chunk)
        ids = torch.full((len(chunk), m), pad, dtype=torch.long)
        lab = torch.full((len(chunk), m), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), m), dtype=torch.long)
        for j, (f, l) in enumerate(chunk):
            ids[j, :len(f)] = torch.tensor(f)
            lab[j, :len(l)] = torch.tensor(l)
            att[j, :len(f)] = 1
        batches.append((ids, att, lab))
    return batches


@torch.no_grad()
def _init_components(model, calib_data, dense_acts, rank, batch_size, device):
    """Per-layer (H, dh) init constant (mean lost component) + per-head energy."""
    pruned_acts = collect_head_activations(model, calib_data,
                                           batch_size=batch_size, device=device)
    comps, energy = compute_main_components(dense_acts, pruned_acts, rank=rank)
    return comps, energy


def train_restorelcc(model, calib_data, dense_acts, alpaca, tokenizer,
                     rank=10, topk_heads=256, epochs=3, lr=1e-3,
                     batch_size=4, seqlen=256, device=None):
    """Fit and install the trained per-head compensator.

    ``dense_acts`` = head activations cached on the DENSE model before pruning.
    Returns the model with the learned constants folded into ``o_proj.bias``.
    """
    device = device or next(model.parameters()).device
    comps, energy = _init_components(model, calib_data, dense_acts, rank,
                                     batch_size, device)
    selected = (_select_topk_heads(energy, topk_heads) if topk_heads
                else {(li, h) for li in comps for h in range(comps[li].shape[0])})
    _log.info("trained RestoreLCC: %d heads selected, %d epochs lr=%g",
              len(selected), epochs, lr)

    biaser = TrainedHeadBias(model, comps, selected).to(device)

    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()          # so grads flow through ckpt
    model.train()

    biaser.install(model)
    opt = torch.optim.Adam(biaser.parameters(), lr=lr)
    batches = _build_batches(alpaca, tokenizer, batch_size, seqlen, device)
    _log.info("training on %d Alpaca batches/epoch", len(batches))

    for ep in range(epochs):
        tot, n = 0.0, 0
        for ids, att, lab in tqdm(batches, desc=f"LCC train ep{ep+1}/{epochs}"):
            out = model(input_ids=ids.to(device), attention_mask=att.to(device),
                        labels=lab.to(device))
            out.loss.backward()
            opt.step(); opt.zero_grad()
            tot += float(out.loss); n += 1
        _log.info("epoch %d mean loss = %.4f", ep + 1, tot / max(n, 1))

    model.eval()
    model.config.use_cache = True
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    biaser.fold_into_bias(model)
    _log.info("trained RestoreLCC folded into o_proj bias (free at inference)")
    return model


def load_alpaca(path):
    """Load the authors' Alpaca-2000 list of {text, label} dicts."""
    return torch.load(path, weights_only=False)
