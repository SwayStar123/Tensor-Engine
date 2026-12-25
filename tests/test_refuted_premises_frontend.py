"""Stated premises the traced model refutes are never the ground a coefficient is emitted on: a detached row slice of
a decayed fused parameter, computed ids no table reads that reach too few rows, and loaded tables whose RMS drifts
without sampling noise."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, CROSS_ENTROPY, MSE, Sphere, derive_for, parameterize, trace
from tensor_engine.assumptions import LOADED_TABLE_ENTRIES, SPREAD_IDS, UNIFORM_GROWTH, Decision
from tensor_engine.frontend import FrontendError
from tensor_engine.parts import GRADIENT_FREE_SLICE


class Fused(nn.Module):
    """A fused two-slice projection, the second slice read through ``view``."""

    def __init__(self, width, view):
        super().__init__()
        self.view = view
        self.inp = nn.Linear(8, width, bias=False)
        self.fused = nn.Linear(width, 2 * width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        a, b = self.fused(torch.tanh(self.inp(x))).chunk(2, dim=-1)
        return self.head(torch.tanh(a) + torch.tanh(self.view(b)))


def _fused(view, optimizer):
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(0))
    traced = trace(lambda width: Fused(width, view), lambda model: (x,), widths=(4, 8), layouts={"x": "BF"},
                   objective=MSE)
    d = derive_for(traced.graph, optimizer)
    return d, parameterize(d, optimizer), traced


def test_a_retracted_detached_slice_is_refused():
    """The slice takes no gradient step but a whole-matrix sphere's retraction moves it: no coefficients."""
    _, rules, _ = _fused(lambda b: b.detach(), Sphere(ADAM))
    assert "refuted premise: gradient-free slice" in "; ".join(rules["fused.weight"].refused)


def decayed_groups(decay):
    """The groups of the detached-slice model under ADAM with base weight decay ``decay``."""
    d, rules, traced = _fused(lambda b: b.detach(), ADAM)
    assert not rules["fused.weight"].refused and GRADIENT_FREE_SLICE in d.param_stated["fused.weight"]
    return traced.param_groups(Fused(8, lambda b: b.detach()), rules, {"width": 8}, 1e-3, 1e-8,
                               base_betas=(0.9, 0.99), optimizer=ADAM, base_weight_decay=decay, reference=traced.bases)


@pytest.mark.parametrize("decay", [0.1, 0.0, None])
def test_a_detached_slice_is_refused_a_nonzero_weight_decay(decay):
    """Decay would move the slice its rule keeps at init: the groups refuse a nonzero value, naming the premise."""
    if decay:
        with pytest.raises(ValueError, match="refuted premise: gradient-free slice"):
            decayed_groups(decay)
    else:
        assert any(group["name"] == "fused.weight" for group in decayed_groups(decay))


@pytest.mark.parametrize("view, optimizer, stated", [
    (lambda b: b, ADAM, False), (lambda b: b.detach(), Sphere(ADAM, per="row"), True)], ids=["no_detach", "no_decay"])
def test_a_fused_parameter_whose_slices_all_step_or_stay_keeps_its_rules(view, optimizer, stated):
    """Without a detach nothing is stated; a row sphere has no decay and keeps each row: not refuted, still stated."""
    d, rules, _ = _fused(view, optimizer)
    assert not rules["fused.weight"].refused
    assert (GRADIENT_FREE_SLICE in d.param_stated.get("fused.weight", ())) is stated


class Looked(nn.Module):
    """A table of ``rows`` rows (8 * width by default) read at ``ids(tokens)``."""

    def __init__(self, width, ids, rows):
        super().__init__()
        self.ids = ids
        self.emb = nn.Embedding(rows(width), width)
        self.head = nn.Linear(width, 10, bias=False)

    def forward(self, tokens):
        return self.head(torch.tanh(self.emb(self.ids(tokens))))


def _looked(ids, rows=lambda width: 8 * width):
    def example(model):
        positions = model.head.in_features
        return (torch.randint(0, 16, (8, positions), generator=torch.Generator().manual_seed(0)),)
    return trace(lambda width: Looked(width, ids, rows), example, (8, 16), {"tokens": "BT"}, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("ids", [lambda t: t % 2, lambda t: (t + F.pad(t, (1, 0))[:, :-1]) % 2],
                         ids=["one_position", "two_positions"])
def test_a_hash_of_unbounded_tokens_reaching_two_rows_of_a_growing_table_is_refused(ids):
    with pytest.raises(FrontendError, match="refuted premise: spread ids"):
        _looked(ids)


def test_the_direct_read_and_a_hash_over_the_whole_table_keep_their_premises():
    direct = derive_for(_looked(lambda t: t).graph, ADAM)
    assert UNIFORM_GROWTH in direct.stated and SPREAD_IDS not in direct.stated
    assert SPREAD_IDS in _looked(lambda t: (7 * t + 3) % 16, rows=lambda width: 16).graph.stated


class Normed(nn.Module):
    """An eval-mode BatchNorm over a ``width``-wide linear, its running variance ``variance(width)``."""

    def __init__(self, width, variance):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.bn = nn.BatchNorm1d(width, affine=False)
        self.head = nn.Linear(width, 2, bias=False)
        with torch.no_grad():
            self.bn.running_var.copy_(variance(width))
        self.eval()

    def forward(self, x):
        return self.head(torch.tanh(self.bn(self.fc1(x))))


def _normed(variance):
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(0))
    return trace(lambda width: Normed(width, variance), lambda model: (x,), widths=(4, 8), layouts={"x": "BF"},
                 objective=MSE)


@pytest.mark.parametrize("power", [1.0, 0.25, -0.125])
def test_a_constant_table_drifting_with_the_width_is_refused_at_any_widths(power):
    """Entries of one magnitude carry no sampling noise: any RMS ratio between the builds is a drift."""
    with pytest.raises(FrontendError, match="running variance's inverse deviation.*LOADED_TABLE_ENTRIES"):
        _normed(lambda width: torch.full((width,), width ** power))


def test_a_noisy_table_states_its_unresolved_drift_and_a_constant_one_does_not():
    """Spread entries leave the drift exponent an interval at small widths: the premise stays stated, recorded
    undecided with the range; a width-free constant table is exact."""
    noisy = derive_for(_normed(lambda width: torch.linspace(0.8, 1.2, width)).graph, ADAM)
    assert LOADED_TABLE_ENTRIES in noisy.stated
    (open_,) = [o for o in noisy.decided if o.name == LOADED_TABLE_ENTRIES.name]
    assert open_.outcome is Decision.UNDECIDED and "drift exponent along width in [" in open_.reason
    constant = derive_for(_normed(lambda width: torch.ones(width)).graph, ADAM)
    assert LOADED_TABLE_ENTRIES in constant.stated
    assert not [o for o in constant.decided if o.name == LOADED_TABLE_ENTRIES.name]
