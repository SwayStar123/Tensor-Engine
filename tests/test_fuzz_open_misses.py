"""Architecture-fuzzer misses at a fixed hidden width (PR #464's fixtures): their first-step delta rows missed along
width; the engine now refuses that reading (`OpenBranchConstants`), so each test pins the refusal and fails once the
module can be read along width alone again."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, MUON, derive_for, parameterize, trace, validate
from tensor_engine.errors import OpenBranchConstants

SEEDS, FIRST_SEED = 24, 100
RATIOS = (2, 4, 8)


class _ReluResidual(nn.Module):
    """A series stem, then x + down(relu(up x + b) + c) at a hidden width of its own, then a readout; biases zero."""

    def __init__(self, width, hidden):
        super().__init__()
        self.stem = nn.Conv1d(12, width, 3, padding=1, bias=False)
        self.up, self.down = nn.Linear(width, hidden), nn.Linear(hidden, width)
        self.head = nn.Linear(width, 32, bias=False)
        nn.init.zeros_(self.up.bias)
        nn.init.zeros_(self.down.bias)

    def forward(self, x):
        x = self.stem(x).transpose(1, 2)
        return self.head(x + self.down(torch.relu(self.up(x))))


class _Glu(nn.Module):
    """image stem, a global-average pool, a bare residual SwiGLU at its own (fixed) hidden width, a readout."""

    def __init__(self, width, hidden):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, padding=1)
        self.gate, self.up = nn.Linear(width, hidden, bias=False), nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.head = nn.Linear(width, 8, bias=False)
        nn.init.zeros_(self.stem.bias)

    def forward(self, x):
        x = self.stem(x).mean((2, 3))
        return self.head(x + self.down(F.silu(self.gate(x)) * self.up(x)))


def _width_checks(model, example, layout, optimizer):
    traced = trace(lambda **sizes: model(sizes["width"], sizes["hidden"]), lambda m: (torch.randn(*example),), None,
                   {"x": layout}, axes={"width": (8, 16), "hidden": (16, 32)})
    derivation = derive_for(traced.graph, optimizer)
    checks = validate.module_conformance(
        lambda **sizes: model(sizes["width"], sizes["hidden"]), lambda m: (torch.randn(*example),), traced, derivation,
        parameterize(derivation, optimizer), optimizer, ratios={"width": RATIOS}, seeds=SEEDS, first_seed=FIRST_SEED,
        gradient_scale="init", allow_unobservable=True, axes=["width"])
    return checks["width"]


@pytest.mark.parametrize("model, example, layout, optimizer", [(_Glu, (4, 3, 8, 8), "BCHW", MUON),
                                                             (_ReluResidual, (4, 12, 8), "BCT", ADAM)])
def test_a_fixed_hidden_width_refuses_conformance_along_width_alone(model, example, layout, optimizer):
    """``up``'s init is min(hidden^1/2 n^-1, n^-1/2) (readout-like along width at a fixed hidden width): its branches
    move apart along width with hidden held, so its factor rests on constants the theory leaves open."""
    with pytest.raises(OpenBranchConstants, match="relative constants"):
        _width_checks(model, example, layout, optimizer)
