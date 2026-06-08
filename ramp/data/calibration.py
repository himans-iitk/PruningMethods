"""Calibration data loading (LLM path).

Replicates the SparseGPT / Wanda C4 sampling protocol so RAMP's numbers are
directly comparable to the baselines and to the sibling ``FWanda`` repo.
"""

from __future__ import annotations

import random

import torch


def get_c4_calibration(tokenizer, n_samples: int = 128, seq_len: int = 2048,
                       seed: int = 0) -> torch.Tensor:
    """Sample ``n_samples`` sequences of ``seq_len`` tokens from C4 train.

    Matches the Wanda/SparseGPT protocol: a uniformly random document, rejected
    if shorter than ``seq_len`` tokens, then a random contiguous window.
    """
    from datasets import load_dataset
    random.seed(seed)
    traindata = load_dataset(
        "allenai/c4",
        data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
        split="train")
    samples = []
    n_docs = len(traindata)
    while len(samples) < n_samples:
        i = random.randint(0, n_docs - 1)
        enc = tokenizer(traindata[i]["text"], return_tensors="pt")
        if enc.input_ids.shape[1] <= seq_len:
            continue
        start = random.randint(0, enc.input_ids.shape[1] - seq_len - 1)
        samples.append(enc.input_ids[:, start: start + seq_len])
    return torch.cat(samples, dim=0)


def get_calibration(source: str, tokenizer, n_samples: int = 128,
                    seq_len: int = 2048, seed: int = 0) -> torch.Tensor:
    """Dispatch to the requested calibration corpus (currently ``c4``)."""
    source = source.lower()
    if source == "c4":
        return get_c4_calibration(tokenizer, n_samples, seq_len, seed)
    raise ValueError(f"Unknown calibration source {source!r}; expected: c4")
