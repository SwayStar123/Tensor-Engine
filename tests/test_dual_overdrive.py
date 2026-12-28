"""A tied or packed parameter's max-norm step (`dual.DUAL`, `max_norm`) moves each use's output by at most Θ(1):
lr + the use's multiplier + log sup n_use / n_governing <= 0 along the scaling axes (`overdrive`)."""
import pytest

from tensor_engine import ADAM, MUON, Mono, UnitInit, derive_for, lint, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.dual import DUAL
from tensor_engine.graph import Graph
from tensor_engine.model_zoo import models as M
from tensor_engine.errors import DerivationError
from tensor_engine.overdrive import _use_index, use_drives
from tests.test_dual_max_norm import OVERLAP, THIRDS, _packed

n = Mono.of(width=1)
ONE = Mono()

ZOO = {
    "deep_transformer": lambda: M.deep_transformer(tied=True),
    "lookup_mlp": lambda: M.lookup_mlp(tied=True),
    "tied_roundtrip": M.tied_roundtrip,
    "thirds": lambda: _packed(THIRDS),
    "overlap": lambda: _packed(OVERLAP),
}


def _tied_head(head_scale, vocab_grows: bool = True) -> Graph:
    """tokens -> a lookup of ``embed`` -> relu layer -> a head using ``embed`` transposed with the multiplier
    ``head_scale`` (None: derived)."""
    g = Graph()
    vocab = g.dim("vocab", width=1) if vocab_grows else g.dim("vocab")
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.linear(g.input("tokens", vocab), hidden, "embed"), hidden, "W_h"), "relu", name="h")
    g.loss(g.linear(h, vocab, "readout", shared="embed", scale=head_scale, free_axes=("width",)), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("vocab_grows, lr", [(True, n / 2), (False, n)])
def test_an_imposed_head_multiplier_that_overdrives_the_head_is_reported(vocab_grows, lr):
    """The tied head imposed at multiplier 1 (the derived one is n^-1/2 with the vocabulary growing, n^-1 without): the
    step in the head's norm at the derived lr moves its logits by n^(1/2) (n) per unit step, while the lookup stays at
    its bound; the issue names the parameter, the use, the governing use and the three exponents with their sum."""
    d = derive_for(_tied_head(ONE, vocab_grows), DUAL)
    (issue,) = d.issues
    assert issue == ("coefficients not derived: embed's step in the max of its uses' norms (governed by linear "
                     "readout) moves linear readout's output by more than Θ(1) per step: "
                     f"lr {lr} x multiplier 1 x norm ratio 1 = {lr}")
    assert [(u.op, u.total) for u in use_drives(d, DUAL)] == [("linear embed", ONE), ("linear readout", lr)]


@pytest.mark.parametrize("vocab_grows", [True, False])
@pytest.mark.parametrize("scale", [None, Mono.of(width=-1), Mono.of(width="-3/2")])
def test_a_derived_or_smaller_head_multiplier_is_not_reported(vocab_grows, scale):
    """The derived head multiplier (``scale=None``) and imposed ones n^-1, n^-3/2 (at most the derived n^-1 without a
    growing vocabulary, n^-1/2 with it) raise nothing."""
    assert derive_for(_tied_head(scale, vocab_grows), DUAL).issues == []


@pytest.mark.parametrize("case", sorted(ZOO))
def test_the_zoo_models_are_never_overdriven(case):
    """Tied and packed zoo graphs under DUAL: every use's total is at most 0 (no issue), and each group's governing use
    has ratio 0 and total exactly 0: its unit step at lr moves its output by exactly Θ(1)."""
    d = derive_for(ZOO[case](), DUAL)
    drives = use_drives(d, DUAL)
    assert drives and d.issues == []
    assert all(u.total.le(ONE) for u in drives)
    governing = [u for u in drives if u.op in u.governing.split(", ")]
    assert governing and all(u.ratio == ONE and u.total == ONE for u in governing)


def test_the_tied_transformer_uses_are_exactly_at_the_bound():
    """deep_transformer(tied=True): the head's lr n, multiplier n^-1, ratio 1 and the lookup's multiplier 1, ratio n^-1
    (the head's norm bounds the lookup's by sqrt(vocab) / d, vocab fixed) both total exactly 0."""
    drives = {u.op: u for u in use_drives(derive_for(M.deep_transformer(tied=True), DUAL), DUAL)}
    assert {op: (u.lr, u.multiplier, u.ratio, u.total) for op, u in drives.items()} == {
        "linear embed": (n, ONE, n * -1, ONE), "linear unembed": (n, n * -1, ONE, ONE)}


@pytest.mark.parametrize("optimizer", [ADAM, MUON])
def test_only_a_max_of_uses_norms_step_is_checked(optimizer):
    """A transform that does not step in the max of its uses' norms (Adam, Muon on the tied matrix) has no check."""
    assert use_drives(derive_for(M.deep_transformer(tied=True), optimizer), optimizer) == []


@pytest.mark.parametrize("gauge", [None, UnitInit()])
def test_the_totals_are_gauge_invariant(gauge):
    """tied_roundtrip's tied W has a width-dependent derived init, which the unit-init gauge moves into its multiplier
    and the inverse into its lr: in either gauge the rule's lr + multiplier plus the use's own multiplier and norm ratio
    is the use's total."""
    d = derive_for(M.tied_roundtrip(), DUAL)
    base = parameterize(d, DUAL)
    rules = parameterize(d, DUAL, *([gauge] if gauge else []))
    drives = use_drives(d, DUAL)
    assert drives
    assert [u.total for u in drives] == [rules[u.param].lr + rules[u.param].multiplier + u.multiplier + u.ratio
                                         for u in drives]
    sigma = base["W"].init_std
    assert sigma != ONE
    moved = ONE if gauge is None else sigma
    assert (rules["W"].init_std, rules["W"].lr, rules["W"].multiplier) == (
        sigma - moved, base["W"].lr - moved, base["W"].multiplier + moved)


def test_lint_reports_the_overdriven_tied_pair():
    """The tied head imposed at multiplier 1 is an undetermined finding naming the tied parameter and the issue's
    reason; the derived head multiplier and the zoo's tied transformer have none."""
    (found,) = [f for f in lint(_tied_head(ONE), DUAL) if "coefficients not derived" in f.reason]
    assert (found.kind, found.params) == ("undetermined", ("embed",))
    assert found.reason == derive_for(_tied_head(ONE), DUAL).issues[0]
    for clean in (_tied_head(None), M.deep_transformer(tied=True)):
        assert [f for f in lint(clean, DUAL) if "coefficients not derived" in f.reason] == []


def test_a_use_matching_none_of_the_transforms_uses_raises_naming_it():
    """An op's use missing from the transform's uses is a DerivationError naming the op and the parameter."""
    g = _tied_head(ONE)
    (op,) = [op for op in g.ops if op.param is not None and op.param.name == "embed" and op.output.name == "readout"]
    with pytest.raises(DerivationError, match="linear readout's use of embed matches none"):
        _use_index({}, op, "embed")
