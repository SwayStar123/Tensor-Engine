"""mHC depth transfer: the executed Sinkhorn's column sums and consensus form (p21 Lemma 1, 4), the engine's stated
consensus and leakage, and upper-bound gradients (mHC's mixing-only parameters, a weight behind a zero-init one) with
the coefficients stated one-sided because they read them."""
from __future__ import annotations


import pytest
import torch
from torch import nn

from tensor_engine.frontend import trace

from experiments.models.deepseek import STREAMS, Collapse, Sublayer


# the upper_only ATTAINS rows beside the Sinkhorn's that leave mHC gradients upper bounds: a gain's and a norm gain's own
# gradient (their coherent terms may cancel) and the stream sum's coherent backward into the block (training alignment)
class _Body(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.up, self.down = nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class _Block(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.sub = Sublayer(d, _Body(d))

    def forward(self, X):
        return self.sub(X)


class _FusedMHC(nn.Module):
    """DeepSeek V4's mHC stream around an MLP body, built from the replica's own `Sublayer` and `Collapse`: each
    Sinkhorn's logits, the read gate and the write gate are slices of one projection (`HyperConnection.fn`)."""

    def __init__(self, width: int, depth: int, vocab: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([_Block(width) for _ in range(depth)])
        self.collapse, self.norm = Collapse(width), nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.blocks:
            X = block(X)
        return self.head(self.norm(self.collapse(X)))


@pytest.fixture(scope="module")
def fused_mhc():
    torch.manual_seed(0)
    return trace(lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)}).graph


# per frontier optimizer, the fused mHC projection's one step over its unequal slices (L^-2, L^-1, L^-1): "rule" (each
# row's own step, no premise), "band" (Muon's polar branch: the rule under `ROW_BLOCK_SATURATION`), or the refusal;
# V4.1's own optimizer steps the projection by RMS-matched Muon (`UnitRMS`), which declares no share
@pytest.fixture
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)
