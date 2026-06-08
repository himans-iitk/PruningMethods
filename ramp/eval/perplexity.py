"""Perplexity on WikiText-2 — matches the Wanda/SparseGPT protocol.

Non-overlapping ``seq_len`` windows; ``exp(sum(nll) / total_tokens)``.
"""

from __future__ import annotations

import torch
from tqdm import tqdm


@torch.no_grad()
def _ppl_from_chunks(model, enc, seq_len: int, desc: str):
    n_chunks = enc.shape[1] // seq_len
    if n_chunks == 0:
        raise ValueError(f"Eval text shorter than seq_len={seq_len}")
    nlls = []
    for i in tqdm(range(n_chunks), desc=desc):
        chunk = enc[:, i * seq_len: (i + 1) * seq_len].to(model.device)
        loss = model(chunk, labels=chunk).loss
        nlls.append(loss.float() * seq_len)
    return torch.exp(torch.stack(nlls).sum() / (n_chunks * seq_len)).item()


@torch.no_grad()
def evaluate_wikitext2(model, tokenizer, seq_len: int = 2048) -> float:
    from datasets import load_dataset
    model.eval()
    testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    enc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt").input_ids
    return _ppl_from_chunks(model, enc, seq_len, "WikiText-2 PPL")
