"""The delta rule's value projection: why a hidden-to-hidden v gets a readout-like rule, measured on the user's module.

The read o_t = sum_s beta_s (q_t . Phi(t, s) k_s) v_s is bilinear in (q, v): W_q c, W_v / c is an exact symmetry of
the loss (`DeltaRule.rescaling`): the point with q hidden and v small (against a normalised key's Theta(n^(1/2))
trained score) and the exchanged one are one gauge orbit, which only an operand order would rank; the derivation takes
its midpoint (`solve._order_choices`: q and v share one rule), whatever the order of the scan's operands or the
projections' runs. An erasing scan needs beta ||k||^2 = O(1) once trained as at init, so an unnormalised key gets a
normalised key's scale, and reads it Theta(1) (a nondegeneracy desideratum): a key computed deeper than v, which the
order alone would shrink until the erasure vanishes, keeps it.
"""
import math
from dataclasses import replace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, Assumptions, derive_for, lint, parameterize, trace
from tensor_engine.solve import EXCHANGE_MIDPOINT
from tensor_engine.primitives import of
from tensor_engine.primitives.base import slots
from tensor_engine.rescaling import gauges, kernel
from tensor_engine.torch_ops import delta_rule  # bare name: fx autowrap sees module globals only
from tensor_engine.validate import BASE_EPS
from tests.slope_null import Mean, lowered, predicted, shifted, slopes
from tests.test_liveness import delta_graph

V, T, HEADS = 32, 4, 2
LAYOUTS = {"tokens": "BT"}
RATIOS = (1, 2, 4)      # three widths: bands and detectors hold at 64..256 as at 64..512 (runtime)
BASE = 64       # widths 64..256 with one sequence of T tokens: n >> tokens, the sign update's asymptotic regime


class Mixer(nn.Module):
    """Gated DeltaNet's read through the engine's `delta_rule` op; ``order``: the order the projections run in;
    ``deep_key``: the key through two projections."""

    def __init__(self, w, erase=True, decay=True, normalize=True, order="qvk", deep_key=False):
        super().__init__()
        self.erase, self.normalize, self.order = erase, normalize, order
        self.q, self.k, self.v, self.o = (nn.Linear(w, w, bias=False) for _ in range(4))
        if deep_key:
            self.k = nn.Sequential(nn.Linear(w, w, bias=False), nn.Linear(w, w, bias=False))
        self.b = nn.Linear(w, HEADS, bias=False) if erase else None
        self.g = nn.Linear(w, w, bias=False) if decay else None

    def forward(self, x):
        b, t, w = x.shape
        shape = (b, t, HEADS, w // HEADS)
        projected = {name: getattr(self, name)(x).view(shape) for name in self.order}
        q, k, v = projected["q"], projected["k"], projected["v"]
        if self.normalize:
            k = F.normalize(k, dim=-1)
        beta = None if self.b is None else torch.sigmoid(self.b(x))
        decay = None if self.g is None else torch.sigmoid(self.g(x)).view(shape)
        return self.o(delta_rule(q, k, v, decay, beta, erase=self.erase).reshape(b, t, w))


class LM(nn.Module):
    def __init__(self, w, **mixer):
        super().__init__()
        self.emb, self.norm, self.head = nn.Embedding(V, w), nn.LayerNorm(w), nn.Linear(w, V, bias=False)
        self.mixer = Mixer(w, **mixer)

    def forward(self, tokens):
        h = self.emb(tokens)
        return self.head(h + self.mixer(self.norm(h)))


def example(_model):
    return (torch.randint(0, V, (1, T)),)


@pytest.fixture
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def derived(**mixer):
    build = lambda w: LM(w, **mixer)       # noqa: E731
    traced = trace(build, example, (BASE, 2 * BASE), LAYOUTS)
    d = derive_for(traced.graph, ADAM)
    return build, traced, d, parameterize(d, ADAM)


def measured(build, traced, d, rules):
    found, hidden = slopes(build, example, traced, d, rules, ADAM.with_base(eps=BASE_EPS), ratios=RATIOS,
                           allow_unobservable=True)
    assert hidden == lowered("norm.weight")
    return found


def within(result, key) -> bool:
    engine, values = result[key]
    return Mean.of(values).within(engine)


def rejected(result, key, wrong) -> bool:
    """``key``'s slope leaves the engine's band, with power against the exponent ``wrong`` predicts for it."""
    engine, values = result[key]
    return Mean.of(values).rejects(engine, at=wrong[key])


def with_rule(rules, name, source, *fields):
    """``rules`` with parameter ``name``'s ``fields`` taken from ``source``'s rule."""
    return {**rules, name: replace(rules[name], **{f: getattr(rules[source], f) for f in fields})}


FIELDS = ("init_std", "lr", "eps", "weight_decay")
Q, K, VALUE, OUT = "mixer.q.weight", "mixer.k.weight", "mixer.v.weight", "mixer.o.weight"


@pytest.mark.parametrize("erase", [False, True])
@pytest.mark.parametrize("decay", [None, "channel", "head"])
@pytest.mark.parametrize("beta", [False, True])
def test_the_rescaling_rule_holds_on_the_executed_scan(erase, decay, beta):
    """Random positive factors on the slots satisfying the rule's ties give f(c . x) = prod c^a f(x) to float64
    precision, with the erasure's k / beta tie exercised when both are present."""
    (op,) = [op for op in delta_graph(erase, decay, beta).ops if op.kind == "delta_rule"]
    rule = of(op).rescaling(op)
    present = slots(op)
    basis = kernel([[tie.get(s, 0) for s in present] for tie in rule.ties], len(present))
    gen = torch.Generator().manual_seed(0)
    shapes = {"q": (2, T, HEADS, 5), "k": (2, T, HEADS, 5), "v": (2, T, HEADS, 3), "beta": (2, T, HEADS),
              "decay": (2, T, HEADS, 5) if decay == "channel" else (2, T, HEADS)}
    xs = [torch.rand(shapes[slot], generator=gen, dtype=torch.float64) * (1 if slot in ("beta", "decay") else 2) - (
        0 if slot in ("beta", "decay") else 1) for slot in op.attrs["slots"]]
    weights = torch.randn(len(basis), generator=gen, dtype=torch.float64).tolist()
    factor = [math.exp(sum(float(v[i]) * r for v, r in zip(basis, weights))) for i in range(len(present))]

    def run(inputs):
        named = dict(zip(op.attrs["slots"], inputs))
        return delta_rule(named["q"], named["k"], named["v"], named.get("decay"), named.get("beta"), erase=erase)

    out = run(xs)
    expected = out * math.prod(factor[s] ** float(a) for s, a in rule.degrees.items())
    assert torch.allclose(run([x * c for x, c in zip(xs, factor)]), expected, rtol=1e-10, atol=0)
    assert {op.attrs["slots"][s] for s in rule.homogeneous} == (
        {"q", "v"} if erase else {"q", "v", "k"} | ({"beta"} if beta else set()))


def test_the_query_value_exchange_is_a_reported_exact_gauge(float64):
    """The gauge analysis finds W_q c, W_v / c from the scan's rule, and the module's logits are invariant to it."""
    build, traced, _, _ = derived()
    found = [v for g in gauges(traced.graph, ADAM) for v in g.basis]
    assert any(set(v) == {Q, VALUE} and v[Q] == -v[VALUE] for v in found), found
    torch.manual_seed(0)
    model, (tokens,) = build(BASE), example(None)
    before = model(tokens)
    with torch.no_grad():
        model.mixer.q.weight.mul_(7.0)
        model.mixer.v.weight.div_(7.0)
    assert torch.allclose(model(tokens), before, rtol=1e-12, atol=1e-14)


def test_the_projection_order_does_not_pick_the_point_on_the_orbit():
    """Running v's projection first changes no rule, and neither does the scan's operand order: q and v tie, and the
    derivation splits their exchange equally (one rule for both), a gauge choice its certificate shows trains as each
    order's point (`exchange.certify`), so not stated."""
    _, _, d, query_first = derived()
    _, _, _, value_first = derived(order="vqk")
    for name, rule in query_first.items():
        assert [getattr(rule, f) for f in FIELDS] == [getattr(value_first[name], f) for f in FIELDS], name
    assert [getattr(query_first[VALUE], f) for f in FIELDS] == [getattr(query_first[Q], f) for f in FIELDS]
    assert not [s for s in d.stated if s.name == EXCHANGE_MIDPOINT]
    assert [c.params for c in d.exchange_certificates] == [(Q, VALUE)]


@pytest.fixture(scope="module")
def gated():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        build, traced, d, rules = derived()
        yield build, traced, d, rules, measured(build, traced, d, rules)
    finally:
        torch.set_default_dtype(previous)


def test_value_and_mixer_slopes_match_the_engine(gated):
    """v's forward and change, and the mixer output's, measured at three widths within the calibrated band; the mixer
    output's change is Theta(1): the update is maximal."""
    *_, result = gated
    for key in (("forward", VALUE), ("delta", VALUE), ("forward", OUT), ("delta", OUT)):
        assert within(result, key), (key, result[key])
    assert result["delta", OUT][0] == 0


def test_a_hidden_value_rule_is_detected_and_the_exchanged_point_is_not(gated, float64):
    """v with a hidden rule (o's): v's forward and change leave the band; q and v both hidden (each at its own maximum,
    the exchange ignored): the mixer output's change leaves it too (it grows like the trained score, n^(1/2)). The
    orbit's end with q hidden (derived with q's init given at o's: v takes the whole exchange) moves the mixer output
    exactly as the engine's midpoint does."""
    build, traced, d, rules, _ = gated
    hidden = measured(build, traced, d, with_rule(rules, VALUE, OUT, *FIELDS))
    assert rules[VALUE].multiplier == rules[OUT].multiplier       # the same fan-in: v executes o's scales
    wrong = predicted(d, {VALUE: d.scales[OUT]})
    for key in (("forward", VALUE), ("delta", VALUE)):
        assert rejected(hidden, key, wrong), (key, hidden[key], wrong[key])
    both = measured(build, traced, d, with_rule(with_rule(rules, VALUE, OUT, *FIELDS), Q, OUT, *FIELDS))
    wrong = predicted(d, {VALUE: d.scales[OUT], Q: d.scales[OUT]})
    assert rejected(both, ("delta", OUT), wrong), (both["delta", OUT], wrong["delta", OUT])
    end = parameterize(derive_for(traced.graph, ADAM, init={Q: rules[OUT].init_std}), ADAM)
    assert end[VALUE].init_std.get("width") < rules[VALUE].init_std.get("width")
    exchanged = measured(build, traced, d, {**rules, Q: end[Q], VALUE: end[VALUE]})
    for key in (("forward", OUT), ("delta", OUT)):
        assert within(exchanged, key), (key, exchanged[key])


def test_an_unnormalised_erasing_key_is_kept_a_contraction_once_trained(float64):
    """Erasure with an unnormalised key, projected in either order (the scan reads k before v, so k takes the largest
    scale the contraction allows): the derived key change keeps beta ||k + dk||^2 = O(1) (entries n^-1/2, as at init),
    measured within the band; the key at a hidden lr (o's) moves like n^0 and is detected."""
    build, traced, d, rules = derived(normalize=False, order="qvk")
    result = measured(build, traced, d, rules)
    assert within(result, ("delta", K)), result["delta", K]
    fast = measured(build, traced, d, with_rule(rules, K, OUT, "lr"))
    wrong = predicted(d, shifted(d, K, rules[OUT].lr - rules[K].lr))
    assert rejected(fast, ("delta", K), wrong), (fast["delta", K], wrong["delta", K])


def _without_desiderata(traced):
    """The order's point alone, before the erasure's reads are enforced."""
    d = derive_for(traced.graph, ADAM, Assumptions(desiderata=()))
    return d, parameterize(d, ADAM)


DEEP_K = "mixer.k.1.weight"


def test_a_deeper_unnormalised_erasing_key_keeps_its_erasure(float64):
    """An unnormalised erasing key through two projections: the order alone shrinks it until beta ||k||^2 vanishes,
    but the erasure's reads (key length, write strength) are nondegeneracy desiderata, so the derived rules keep every
    read of the scan Theta(1), with nothing reported but the sigmoid decay's uncertified horizon (`DeltaRule.issues`),
    and the key's last projection takes a one-projection key's rule (in either run order) as every shared parameter
    does."""
    _, traced, deep, deep_rules = derived(normalize=False, deep_key=True)
    pure, _ = _without_desiderata(traced)
    assert any(read.what == "key length" and ray is not None for read, ray in pure.regimes().items())
    assert not [f for f in lint(traced, ADAM) if f.kind in ("vanishing", "conflict")]
    for order in ("qvk", "kqv"):
        _, traced, d, rules = derived(normalize=False, order=order)
        for derivation in (deep, d):
            (scan,) = [op.output.name for op in derivation.graph.ops if op.kind == "delta_rule"]
            assert derivation.issues == [f"{scan}: delta_rule reads a fixed memory 1 next to a decay gate whose "
                                         "primitive rule establishes no contraction gap: the Theta(1) decay horizon "
                                         "(`EFFECTIVE_MEMORY`) is not certified"]
            assert all(ray is None for read, ray in derivation.regimes().items() if read.kind == "delta_rule")
        assert not [f for f in lint(traced, ADAM) if f.kind in ("vanishing", "conflict")]
        for name, rule in rules.items():
            other = deep_rules[DEEP_K if name == K else name]
            assert [getattr(rule, f) for f in FIELDS] == [getattr(other, f) for f in FIELDS], name


def test_a_deeper_unnormalised_erasing_key_measures_its_derived_slopes(float64):
    """The two-projection key's forward and change and the mixer output's measured within the band; under the order's
    rules alone (the key shrunk) the key's forward and change leave it."""
    build, traced, d, rules = derived(normalize=False, deep_key=True)
    keys = (("forward", DEEP_K), ("delta", DEEP_K), ("forward", OUT), ("delta", OUT))
    result = measured(build, traced, d, rules)
    for key in keys:
        assert within(result, key), (key, result[key])
    order, pure = _without_desiderata(traced)
    names = ("mixer.k.0.weight", DEEP_K, VALUE)
    assert all(pure[name].multiplier == rules[name].multiplier for name in names)
    shrunk = measured(build, traced, d, {**rules, **{name: pure[name] for name in names}})
    wrong = predicted(d, {name: order.scales[name] for name in names})
    for key in keys[:2]:
        assert rejected(shrunk, key, wrong), (key, shrunk[key], wrong[key])
