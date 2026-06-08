"""End-to-end LLM pruning path on a tiny fake LLaMA-shaped module (CPU, no HF).

Exercises the forward hooks, the std-based RAMP score, global mask application,
the per-head RestoreLCC SVD lost-component compensator, and the constant
compensator — without downloading a model.
"""

from types import SimpleNamespace

import torch
import torch.nn as nn

from ramp.llm.prune_llm import _all_linears, prune

D_MODEL, N_HEADS = 32, 4


class _Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        a = torch.softmax(
            self.q_proj(x) @ self.k_proj(x).transpose(1, 2) / (x.shape[-1] ** 0.5), -1)
        return self.o_proj(a @ self.v_proj(x))


class _MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gate_proj = nn.Linear(d, 2 * d, bias=False)
        self.down_proj = nn.Linear(2 * d, d, bias=False)

    def forward(self, x):
        return self.down_proj(torch.relu(self.gate_proj(x)))


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.self_attn = _Attn(d)
        self.mlp = _MLP(d)

    def forward(self, x):
        x = x + self.self_attn(x)
        return x + self.mlp(x)


class _Inner(nn.Module):
    def __init__(self, d, L):
        super().__init__()
        self.layers = nn.ModuleList([_Block(d) for _ in range(L)])


class _FakeLLaMA(nn.Module):
    def __init__(self, d=D_MODEL, L=2):
        super().__init__()
        self.model = _Inner(d, L)
        self.config = SimpleNamespace(num_attention_heads=N_HEADS, hidden_size=d)

    def forward(self, x):
        for blk in self.model.layers:
            x = blk(x)
        return x


def _run(mask, compensator, **kw):
    torch.manual_seed(0)
    m = _FakeLLaMA()
    calib = torch.randn(8, 16, D_MODEL)
    prune(m, calib, sparsity=0.5, mask_method=mask, compensator=compensator,
          selection="global", rank=4, device=torch.device("cpu"), **kw)
    return m


def test_all_masks_reach_target_sparsity():
    for mask in ("magnitude", "wanda", "ramp"):
        m = _run(mask, "none")
        lins = _all_linears(m)
        tot = sum(l.weight.numel() for l in lins.values())
        zer = sum((l.weight == 0).sum().item() for l in lins.values())
        assert abs(zer / tot - 0.5) < 0.02


def test_iterative_mask_reaches_target_and_compensates():
    # The closed-loop joint pruner per linear + RestoreLCC, end to end.
    m = _run("ramp_iterative", "restorelcc",
             iter_rank=4, delta_s=0.1, sample_size=64)
    lins = _all_linears(m)
    tot = sum(l.weight.numel() for l in lins.values())
    zer = sum((l.weight == 0).sum().item() for l in lins.values())
    assert abs(zer / tot - 0.5) < 0.03
    o_projs = [l for n, l in lins.items() if n.endswith("o_proj")]
    assert all(l.bias is not None for l in o_projs)


def test_restorelcc_installs_o_proj_bias():
    m = _run("wanda", "restorelcc")
    o_projs = [l for n, l in _all_linears(m).items() if n.endswith("o_proj")]
    assert o_projs and all(l.bias is not None for l in o_projs)
    # RestoreLCC touches only attention head outputs, not the MLP linears.
    mlp = [l for n, l in _all_linears(m).items() if "mlp" in n]
    assert all(l.bias is None for l in mlp)


def test_constant_compensator_installs_all_biases():
    m = _run("ramp", "constant")
    assert all(l.bias is not None for l in _all_linears(m).values())


def test_ramp_and_wanda_differ():
    mr = _run("ramp", "none")
    mw = _run("wanda", "none")
    diffs = sum(int((a.weight != 0).ne(b.weight != 0).any())
                for a, b in zip(_all_linears(mr).values(),
                                _all_linears(mw).values()))
    assert diffs > 0
