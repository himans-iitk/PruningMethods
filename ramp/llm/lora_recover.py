"""LoRA / DoRA recovery baselines (the standard PEFT recovery for pruned LLMs).

These are the recovery methods RestoreLCC compares against. Unlike RestoreLCC
(which adds only a per-head constant and preserves sparsity), LoRA/DoRA add
trainable low-rank adapters to every linear and are trained on the same Alpaca
data with the same completion-only LM loss — base frozen. We keep the adapters
*unmerged* at eval (merging would densify the pruned weights and destroy
sparsity — the well-known LoRA-vs-sparsity tension this comparison exposes).

Implemented with `peft`; `use_dora=True` gives DoRA.
"""

from __future__ import annotations

import torch
from tqdm import tqdm

from ramp.llm.restorelcc_train import _build_batches
from ramp.utils.logging_utils import get_logger

_log = get_logger("ramp.lora_recover")

# The attention + MLP projections of a LLaMA-family block.
_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"]


def lora_recover(model, alpaca, tokenizer, use_dora=False, r=8, alpha=16,
                 dropout=0.0, epochs=3, lr=1e-4, batch_size=4, seqlen=256,
                 device=None):
    """Attach LoRA/DoRA adapters, train on Alpaca (base frozen), return model.

    Returns the PEFT-wrapped model (adapters active, *not* merged).
    """
    from peft import LoraConfig, get_peft_model
    device = device or next(model.parameters()).device

    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                     target_modules=_TARGETS, bias="none",
                     task_type="CAUSAL_LM", use_dora=use_dora)
    model = get_peft_model(model, cfg)        # freezes base, adds trainable LoRA
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    _log.info("%s recovery: %d trainable params, %d epochs lr=%g",
              "DoRA" if use_dora else "LoRA", n_train, epochs, lr)

    opt = torch.optim.Adam(trainable, lr=lr)
    batches = _build_batches(alpaca, tokenizer, batch_size, seqlen, device)
    for ep in range(epochs):
        tot, n = 0.0, 0
        for ids, att, lab in tqdm(batches, desc=f"{'DoRA' if use_dora else 'LoRA'} ep{ep+1}/{epochs}"):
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
    _log.info("%s recovery done (adapters kept unmerged; sparsity preserved in "
              "base, extra adapter params added)", "DoRA" if use_dora else "LoRA")
    return model
