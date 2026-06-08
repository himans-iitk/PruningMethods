"""Trained RestoreLCC: trainable per-head bias, grad flow, exact fold, masking."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from ramp.llm.restorelcc_train import TrainedHeadBias, _build_batches

H, DH, L = 4, 8, 2
D = H * DH


class _SA(nn.Module):
    def __init__(self):
        super().__init__()
        self.o_proj = nn.Linear(D, D, bias=False)


class _Blk(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _SA()


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Blk() for _ in range(L)])


class _M(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Inner()
        self.config = SimpleNamespace(num_attention_heads=H)


def _model():
    m = _M()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_grad_reaches_only_selected_heads():
    m = _model()
    b = TrainedHeadBias(m, {li: torch.zeros(H, DH) for li in range(L)},
                        selected={(0, 0), (0, 1), (1, 2)})
    b.install(m)
    x = torch.randn(2, 3, D)
    m.model.layers[0].self_attn.o_proj(x).pow(2).mean().backward()
    g = b.c["0"].grad
    assert g[[0, 1]].abs().sum() > 0          # selected heads get gradient
    assert g[[2, 3]].abs().sum() == 0         # unselected heads do not
    b.remove()


def test_fold_matches_injection_exactly():
    m = _model()
    b = TrainedHeadBias(m, {li: torch.randn(H, DH) * 0.1 for li in range(L)},
                        selected={(0, 0), (1, 1)})
    o = m.model.layers[0].self_attn.o_proj
    x = torch.randn(2, 3, D)
    expected = o(x) + (o.weight.data @ b._c_full(0, torch.float32))
    b.fold_into_bias(m)
    got = m.model.layers[0].self_attn.o_proj(x)
    assert torch.allclose(expected, got, atol=1e-5)
    assert o.bias.requires_grad is False


def test_completion_only_masks_prompt():
    class _Tok:
        pad_token_id = 0

        def __call__(self, t, add_special_tokens=True):
            return SimpleNamespace(input_ids=list(range(1, len(t.split()) + 2)))

    batches = _build_batches([{"text": "a b c", "label": " d e"}], _Tok(),
                             batch_size=1, seqlen=32, device="cpu")
    _, _, lab = batches[0]
    row = lab.tolist()[0]
    assert row[0] == -100 and row[1] == -100      # prompt masked
    assert any(x != -100 for x in row)            # response kept
