"""`tp.atoms`: sign-descent atoms at a Gaussian readout (P80, P87, P88). The value numbering's identities against the
executed model, the declared parities against the executed activations, the batch search against brute force over
ordered batches and labels, and the kernel's and particle estimator's verdicts: the known example (one token, K = 2,
B = 2) derived with the readout correction and checked against the executed first step at width 1024, a no-atom
control, K = 3, refusals for hidden ties and limit-only ties."""
import itertools
import math
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.activations import ACTIVATIONS, torch_functions
from tensor_engine.assumptions import ATOM_READING_BOUND, ATOMIC_INDEPENDENCE, EXACT_TIES, FINITE_DATA_LAW, DataLaw
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.tp.atoms import Atlas, Numbering, Role, combine
from tensor_engine.tp.kappa import first_steps
from tensor_engine.tp.kernel import ExactGain, _gradient, _replica, first_order_gains
from tensor_engine.tp.program import LimitModel
from tensor_engine.validate import _ratios_of

WIDTH = 16


def _mlp(fn: str | None = None, bias: bool = False) -> Graph:
    """One-hot tokens through W_in (and ``fn`` of it plus a bias), then a Gaussian readout W_out."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "W_in")
    h = g.bias(h, "b") if bias else h
    g.loss(g.linear(h if fn is None else g.act(h, fn, name="h0"), d_out, "W_out"))
    return g


def _head(normed: bool, layers: int = 1) -> Graph:
    """``layers`` causal attention heads over the growing width (μP scores: uniform in the limit), then a readout: of
    the last head alone, or of a residual stream after a final LayerNorm (and one between layers)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "embed")
    for i in range(layers):
        x = g.norm(h, f"ln{i}", kind="layer") if i else h
        s = g.contract(g.linear(x, n, f"W_q{i}"), g.linear(x, n, f"W_k{i}"), over=n, name=f"scores{i}", scale=None,
                       free_axes=("width",))
        o = g.linear(g.attend(g.softmax(s, f"probs{i}"), g.linear(x, n, f"W_v{i}"), f"attn{i}"), n, f"W_o{i}")
        h = g.add(h, o, f"res{i}") if normed else o
    g.loss(g.linear(g.norm(h, "ln_f", kind="layer") if normed else h, d_out, "unembed"))
    return g


def _sign_model(graph: Graph, base: dict, width: float = 1.0, shift: int = -1) -> GraphModel:
    """Adam with eps ``shift`` width orders from each gradient's (default one below: a pure sign step)."""
    d = derive_for(graph, ADAM)
    low = {h: replace(r, eps=r.eps + Mono.of(width=shift)) for h, r in parameterize(d, ADAM).items()}
    return GraphModel(graph, d, low, Shape(base, _ratios_of({"width": width}), {}))


def _limit(graph: Graph, base: dict) -> LimitModel:
    d = derive_for(graph, ADAM)
    return LimitModel(graph, d, parameterize(d, ADAM), ADAM, base, virtual=1, sample=1)


# ----- the value numbering ---------------------------------------------------------------------------------------------

def test_the_numbering_folds_the_declared_parities_and_homogeneity():
    """tanh(-a) = -tanh(a), silu(-a) = silu(a) - a, relu(2a) = 2 relu(a), relu(-a) = relu(a) - a; sigmoid (no
    declared parity) keeps -a as its own argument."""
    vn = Numbering(None, np.zeros((1, 1), dtype=np.int64))
    a = vn.unit(("a",))
    minus, twice = combine((-1, a)), combine((2, a))

    def act(fn, s):
        return vn.nonlinear(("act", fn), s, fn)
    assert act("tanh", minus) == combine((-1, act("tanh", a)))
    assert act("silu", minus) == combine((1, act("silu", a)), (-1, a))
    assert act("relu", twice) == combine((2, act("relu", a)))
    assert act("relu", minus) == combine((1, act("relu", a)), (-1, a))
    assert act("sigmoid", minus) not in (act("sigmoid", a), combine((-1, act("sigmoid", a))))
    norm = ("norm", "n")
    assert vn.nonlinear(norm, twice, odd=True, scale_free=True) == vn.nonlinear(norm, a, odd=True, scale_free=True)
    assert vn.nonlinear(norm, twice, odd=True) != vn.nonlinear(norm, a, odd=True)     # eps > 0: no scale fold


@pytest.mark.parametrize("fn", sorted(name for name, a in ACTIVATIONS.items() if a.odd_part_linear or a.odd))
def test_the_declared_parities_hold_for_the_executed_activation(fn):
    """phi(t) - phi(-t) = t (``odd_part_linear``) or phi(-t) = -phi(t) (``odd``) on the executed float64 function;
    tanh's odd part is not the identity (a control the check can fail)."""
    t = torch.linspace(-6, 6, 1201, dtype=torch.float64)
    phi = torch_functions()[fn]
    target = t if ACTIVATIONS[fn].odd_part_linear else 2 * phi(t)
    assert torch.allclose(phi(t) - phi(-t), target, rtol=0, atol=1e-12), fn
    assert not torch.allclose(torch.tanh(t) - torch.tanh(-t), t, atol=1e-3)


@pytest.mark.parametrize("normed, layers", [(True, 1), (False, 1), (True, 2)])
def test_equal_value_numbers_are_equal_rows_of_the_executed_model(normed, layers):
    """Every sequence of 4 tokens over 2 under causal heads at width 64: rows of one finite-level class have equal
    executed logits (normalised key histograms: AAA at position 2 is A at 0, ABAB at 3 is AB at 1, also through a
    second layer), rows of distinct classes differ. Without the stream the limit level merges classes the executed
    rows keep apart (AB and BA at position 1: limit-only)."""
    graph, base = _head(normed, layers), {"in": 2, "hidden": WIDTH, "out": 2}
    uniform = frozenset((f"probs{i}", 0) for i in range(layers))
    atlas = Atlas(_limit(graph, base), DataLaw(targets=(0.6, 0.4)), 2, 4, 2, uniform)
    torch.manual_seed(0)
    net = GraphModel(graph, derive_for(graph, ADAM), parameterize(derive_for(graph, ADAM), ADAM),
                     Shape(base, _ratios_of({"width": 4.0}), {})).double()
    logits = net(torch.tensor(atlas.sequences))[0][0].detach().numpy().reshape(-1, 2)
    view = atlas.view(Role.of(_limit(graph, base), "unembed"))
    cls = view.cls.reshape(-1)
    assert len(set(cls)) < len(cls)        # ties exist
    for i, j in itertools.combinations(range(len(cls)), 2):
        gap = np.abs(logits[i] - logits[j]).max()
        assert gap <= 1e-12 if cls[i] == cls[j] else gap > 1e-6, (i, j, cls[i], cls[j], gap)
    assert (view.limit_only is None) == normed or layers > 1


# ----- the batch search against brute force ----------------------------------------------------------------------------

def _brute(atlas: Atlas, role: Role) -> tuple[bool, bool]:
    """(some batch makes an atom, one over two or more classes) by every multiset of sequences and every labelling:
    sum_i (1/K - [y_i = k]) sig_i == 0 exactly for some k (readout) or every k (hidden), sig_i the group's Jacobian
    rows (`Atlas.view`)."""
    k_, found, spread, readout = atlas.classes, False, False, role.readout
    v = atlas.view(role)
    for batch in itertools.combinations_with_replacement(range(len(atlas.sequences)), atlas.batch):
        rows = [v.sigs[c] for s in batch for c in v.cls[s] if c >= 0]
        for labels in itertools.product(range(k_), repeat=len(rows)):
            zero = [not combine(*((Fraction(1, k_) - (y == k), s) for s, y in zip(rows, labels))) for k in range(k_)]
            if rows and (any(zero) if readout else all(zero)):
                found = True
                spread |= len(set(rows)) > 1
    return found, spread


@pytest.mark.parametrize("fn, vocab, classes, batch, seq_len", [
    (None, 1, 2, 2, 1), (None, 1, 2, 3, 1), ("tanh", 2, 2, 4, 1), ("tanh", 2, 3, 3, 1), ("silu", 2, 2, 2, 2),
    ("tanh", 3, 2, 3, 1)])
def test_the_batch_search_matches_brute_force(fn, vocab, classes, batch, seq_len):
    """`Atlas.kinds`' readout atoms (and over two or more classes) and hidden whole-group ties equal the brute-force
    enumeration of every batch and labelling on the same signatures."""
    graph = _mlp(fn, bias=fn is not None)
    base = {"in": vocab, "hidden": WIDTH, "out": classes}
    limit = _limit(graph, base)
    atlas = Atlas(limit, DataLaw(targets=(1 / classes,) * classes), batch, seq_len, classes, frozenset())
    out, inner = Role.of(limit, "W_out"), Role.of(limit, "W_in")
    readout, hidden = atlas.kinds(out), atlas.kinds(inner)
    assert (readout.readout, readout.spread) == _brute(atlas, out)
    assert hidden.whole == _brute(atlas, inner)[0]


@pytest.mark.parametrize("vocab, classes, batch", [(1, 2, 2), (2, 2, 4), (2, 3, 3), (3, 2, 4)])
def test_the_atom_probability_bound_holds(vocab, classes, batch):
    """`Atlas.probability` against the exact probability over every ordered batch of (token, label) rows: the
    readout's union over classes k at least the probability of an atom on some k (and equal to the sum of the per-k
    probabilities it adds up; at K = 2 to the one k it reads); W_in's whole-group tie plus its one-hot columns at least the probability of either."""
    graph, base = _mlp("tanh", bias=True), {"in": vocab, "hidden": WIDTH, "out": classes}
    limit = _limit(graph, base)
    tokens = tuple(w / sum(range(1, vocab + 1)) for w in range(1, vocab + 1))
    labels = tuple(w / sum(range(1, classes + 1)) for w in range(classes, 0, -1))
    atlas = Atlas(limit, DataLaw(tokens=tokens, targets=labels), batch, 1, classes, frozenset())
    out, inner = Role.of(limit, "W_out"), Role.of(limit, "W_in")
    any_k, per_k, hidden = 0.0, [0.0] * classes, 0.0
    for cells in itertools.product(range(vocab * classes), repeat=batch):
        pr = math.prod(tokens[c // classes] * labels[c % classes] for c in cells)
        rows = [(c // classes, c % classes) for c in cells]
        zero = [all(Fraction(sum(t == s for t, _ in rows), classes) == sum(t == s and y == k for t, y in rows)
                    for s in range(vocab)) for k in range(classes)]
        any_k += pr * any(zero)
        per_k = [p + pr * z for p, z in zip(per_k, zero)]
        column = any(0 < sum(t == s for t, _ in rows) and all(
            Fraction(sum(t == s for t, _ in rows), classes) == sum(t == s and y == k for t, y in rows)
            for k in range(classes)) for s in range(vocab))
        hidden += pr * (all(zero) or column)
    union = any_k if classes == 2 else min(1.0, sum(per_k))      # K = 2: the two classes' balances coincide
    assert atlas.probability(out) >= any_k - 1e-12
    assert math.isclose(atlas.probability(out), union, rel_tol=1e-9, abs_tol=1e-15)
    assert atlas.probability(inner) >= hidden - 1e-12


# ----- the kernel's and the particle estimator's verdicts --------------------------------------------------------------

KNOWN = {"in": 1, "hidden": WIDTH, "out": 2}


@lru_cache(maxsize=None)
def _known(batch: int, classes: int = 2, replicas: int = 32) -> tuple:
    """The one-token example (Gaussian features, P80 §6.3) under a pure sign step: the model, its probe, the kernel's
    gains."""
    targets = {2: (0.7, 0.3), 3: (0.5, 0.3, 0.2)}[classes]
    model = _sign_model(_mlp(), {**KNOWN, "out": classes})
    probe = dict(betas=DEFAULT_BETAS, batch=batch, seq_len=1, data=DataLaw(tokens=(1.0,), targets=targets))
    return model, probe, first_order_gains(model, ADAM, **probe, replicas=replicas, curvature=True)


def _atom_replicas(model, probe, replicas: int) -> list[bool]:
    """Per replica, whether its step batch is a readout atom (its labels balanced over the classes)."""
    out = []
    for r in range(replicas):
        gen = torch.Generator().manual_seed(r)
        _, targets, _ = kappa.probe(model.graph, model.shape.base, probe["batch"], 1, probe["data"], gen)
        counts = np.bincount(targets.reshape(-1).numpy(), minlength=model.shape.base["out"])
        out.append(any(probe["batch"] == len(counts) * c for c in counts))
    return out


def test_the_known_example_takes_the_readout_correction_and_refuses_the_hidden_tie():
    """K = 2, B = 2, one token: a balanced step batch (Pr 0.42) cancels W_out's leading gradient exactly. With the
    correction (P80 (7.2), one class: E[sign c_k sign c_l] = 2/pi arcsin(-1)) its b on an atom replica equals the
    no-atom one, lambda^2 mu^2 at every batch (P80 §6.3: 0.6366 lambda^2; the leading model's 0 there would give
    0.3692); W_in (one-hot input: its column's rows cancel, a partial tie) has its a read with P 2 sup |a| in its
    error and its b refused (the mixed acceleration). Stated: exact ties, atomic independence, the finite data law."""
    model, probe, found = _known(2)
    out, hidden = found["W_out"], found["W_in"]
    atoms = _atom_replicas(model, probe, 32)
    assert any(atoms) and not all(atoms)
    assert isinstance(out.b, float) and {EXACT_TIES, ATOMIC_INDEPENDENCE, FINITE_DATA_LAW} <= set(out.stated)
    b = np.array(out.b_per_replica)
    assert np.allclose(b, b[0], rtol=1e-12, atol=0), b
    assert math.isclose(b[0] / (WIDTH ** 2), 2 / math.pi, rel_tol=1e-9), b[0]
    # its one column: a partial atom; a read with its bound in the error, b refused (the mixed acceleration, W-5)
    assert ATOM_READING_BOUND in hidden.stated and hidden.error > 0, hidden
    assert isinstance(hidden.b, Undetermined) and "W-5" in hidden.b.reason, hidden


@pytest.mark.parametrize("shift", [-1, 0])
def test_the_particle_estimator_refuses_the_known_example(shift):
    """`kappa.first_steps` carries no correction: its W_out on the known example is refused for the atom (PR #250
    returned kappa 50.7, b 103 against the executed 162), under a pure sign step (a drawn batch's atom refuses the
    step, `LimitModel._sign_check`, before the data law's) and under the derived Adam rule (eps at the gradient's
    order, its coefficient far below the gradient's: the atom reads the remainder's sign at every stated width,
    break-it #284; the limit's own refusal of a damping regime starting beyond the reached widths comes first)."""
    _, probe, _ = _known(2)
    model = _sign_model(_mlp(), KNOWN, shift=shift)
    (found,) = first_steps(model, ADAM, **probe, replicas=4, seed=1, groups={"W_out"}).values()
    why = "an undamped sign step" if shift else "a damping regime starts only beyond width ratio"
    assert isinstance(found, Undetermined) and why in found.reason, found


def test_no_atom_no_correction():
    """K = 2, B = 3, one token: no batch balances (3 is odd), so b is derived without a correction (the same
    lambda^2 mu^2: sign(c) at every batch), resting on the atom statements."""
    model, probe, found = _known(3)
    out = found["W_out"]
    assert isinstance(out.b, float) and EXACT_TIES in out.stated
    assert math.isclose(out.b / WIDTH ** 2, 2 / math.pi, rel_tol=1e-9)
    assert isinstance(found["W_in"].b, float)       # no hidden tie either


def test_three_classes_one_token():
    """K = 3, B = 3, q = (.5, .3, .2): every class entry is an atom or a nonzero sign; the correction's
    E[sign c_k sign c_l] = 2/pi arcsin(-1/2) = -1/3 gives b = (8/9) lambda^2 mu^2 on every replica (sum over H0:
    3 * 2/9 + 6 * 1/9 * 1/3)."""
    _, _, found = _known(3, classes=3)
    b = np.array(found["W_out"].b_per_replica)
    assert np.allclose(b / WIDTH ** 2, 8 / 9 * 2 / math.pi, rtol=1e-9, atol=0), b


def test_a_limit_only_tie_refuses_a_and_b():
    """A causal head read alone: AB and BA at position 1 tie only in the limit (uniform attention), whose sign the
    theory does not give (P89): the readout's a and b refused, or read with their bound in the errors. Through a
    residual stream and a final norm the rows stay apart: not refused for it."""
    base, probe = {"in": 2, "hidden": WIDTH, "out": 2}, dict(betas=DEFAULT_BETAS, batch=2, seq_len=2,
                                                            data=DataLaw(targets=(0.6, 0.4)))
    bare = first_order_gains(_sign_model(_head(False), base), ADAM, **probe, replicas=2, groups={"unembed"},
                             curvature=True)["unembed"]
    assert isinstance(bare, Undetermined) or ATOM_READING_BOUND in bare.stated and bare.error > 0, bare
    kept = first_order_gains(_sign_model(_head(True), base), ADAM, **probe, replicas=2, groups={"unembed"},
                             curvature=True)["unembed"]
    assert isinstance(kept, ExactGain) and (not isinstance(kept.b, Undetermined) or "P89" not in kept.b.reason)


# ----- against the executed first step ---------------------------------------------------------------------------------

SEEDS, M = 256, 1024


@pytest.mark.slow
@pytest.mark.parametrize("batch, classes", [(2, 2), (3, 2), (3, 3)])
def test_the_derived_b_is_the_executed_b_at_width_1024(batch, classes):
    """The executed pure sign step (GraphModel + EngineOptimizer at width 1024, 256 seeds): its E b within z standard
    errors plus the referee's a-priori allowance |B| / sqrt(m) (P80; Gaussian features meet P90's small-ball
    condition) of the kernel's b; the leading model's (sign(0) = 0 on the atoms: b times 1 - Pr(atom)) excluded where
    atoms exist."""
    _, probe, found = _known(batch, classes)
    b = found["W_out"].b
    wide = _sign_model(_mlp(), {**KNOWN, "out": classes}, M / WIDTH)
    run = kappa.executed(wide, ADAM, "W_out", **probe, seeds=range(SEEDS))
    band = float(stats.t.ppf(1 - kappa.TAIL, SEEDS - 1)) * run.b_se + abs(b) / math.sqrt(M)
    assert abs(run.b - b) <= band, (b, run.b, band)
    atom = {(2, 2): 2 * 0.7 * 0.3, (3, 2): 0.0, (3, 3): 6 * 0.5 * 0.3 * 0.2}[(batch, classes)]
    if atom:
        assert abs(run.b - (1 - atom) * b) > band


def test_a_relu_readout_stratum_is_refused_not_passed():
    """ReLU readout features, K = 2, three rows of two tokens (P80's `relu` case): no batch balances every class, yet a
    unit inactive on the odd token leaves the readout's entry to the other token's two rows, which cancel when their
    labels differ (a kink stratum, a partial atom: ΔB 0.0067, P88). Refused over the data law and on such a drawn batch
    (`LimitModel._sign_check`); a batch whose same-token rows share their label is not (no stratum cancels)."""
    graph, base = _mlp("relu", bias=True), {"in": 2, "hidden": WIDTH, "out": 2}
    limit = _limit(graph, base)
    atlas = Atlas(limit, DataLaw(tokens=(0.5, 0.5), targets=(0.6, 0.4)), 3, 1, 2, frozenset())
    role = Role.of(limit, "W_out")
    assert atlas.kinds(role).readout and not atlas._search(atlas.view(role))
    d = derive_for(graph, ADAM)
    for labels, refused in (([0, 1, 0], True), ([0, 0, 1], False)):
        sign = LimitModel(graph, d, parameterize(d, ADAM), ADAM, base, virtual=8, sample=32, seed=0, base_eps=None)
        found = sign.train(torch.tensor([[0, 0, 1]]), torch.tensor([labels]), 1).refusals
        assert any(i.startswith("W_out__0") and "a stratum's rows cancel" in i for i in found) == refused, found


def _sign_refusals(graph: Graph, base: dict, tokens, labels) -> list[str]:
    """`Trace.refusals` of one pure sign step (no eps) on the batch ``tokens`` with targets ``labels``."""
    d = derive_for(graph, ADAM)
    sign = LimitModel(graph, d, parameterize(d, ADAM), ADAM, base, virtual=8, sample=32, seed=0, base_eps=None)
    return sign.train(torch.tensor(tokens), torch.tensor(labels), 1).refusals


def test_a_map_after_the_readout_refuses_the_sign_atoms():
    """Logits = a zero-init bias on the readout's output (the known example otherwise): the readout's fluctuation and
    role are not read through it, so every sign step refuses (its atoms undecided) instead of deriving the leading
    model's b."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.bias(g.linear(g.linear(g.input("x", d_in), n, "W_in"), d_out, "W_out"), "c"))
    model = _sign_model(g, KNOWN)
    probe = dict(betas=DEFAULT_BETAS, batch=2, seq_len=1, data=DataLaw(tokens=(1.0,), targets=(0.7, 0.3)))
    (found,) = first_steps(model, ADAM, **probe, replicas=2, seed=1, groups={"W_out"}).values()
    assert isinstance(found, Undetermined) and "not a plain linear readout" in found.reason, found
    exact = first_order_gains(model, ADAM, **probe, replicas=2, groups={"W_out"})["W_out"]
    assert isinstance(exact, Undetermined) and "not a plain linear readout" in exact.reason, exact


def test_a_hidden_tie_is_read_off_its_jacobian_rows():
    """x = tanh(W_in e) + P pos: two positions of one token give distinct readout inputs, yet W_in's Jacobian rows
    (the part reading W_in) are equal, so labels (0, 1) cancel its leading gradient (a whole-group tie): refused, and
    found over the data law; W_out (distinct rows) is not tied there. Labels (0, 0): no refusal."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.add(g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0"),
              g.linear(g.input("pos", g.dim("ctx"), encoding="position_index"), n, "P"), "sum")
    g.loss(g.linear(x, d_out, "W_out"))
    base = {"in": 1, "ctx": 2, "hidden": WIDTH, "out": 2}
    tied = _sign_refusals(g, base, [[0, 0]], [[0, 1]])
    assert any(i.startswith("W_in__0") and "its rows cancel" in i for i in tied), tied
    assert not any(i.startswith("W_out__0") for i in tied), tied
    assert not any(i.startswith("W_in__0") for i in _sign_refusals(g, base, [[0, 0]], [[0, 0]]))
    limit = _limit(g, base)
    atlas = Atlas(limit, DataLaw(tokens=(1.0,), targets=(0.5, 0.5)), 1, 2, 2, frozenset())
    assert atlas.kinds(Role.of(limit, "W_in")).whole and not atlas.kinds(Role.of(limit, "W_out")).readout


def test_a_kink_stratum_spanning_two_classes_is_refused():
    """relu(W e) + b (b drawn at init): rows of tokens A and B are distinct classes, but on a unit inactive for both
    only b remains, which labels (0, 1) cancel: refused on that batch and possible over the data law (kinked atoms
    beside a shared part); labels (0, 0) cancel on no stratum."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.bias(g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0"), "b", zero_init=False)
    g.loss(g.linear(h, d_out, "W_out"))
    base = {"in": 2, "hidden": WIDTH, "out": 2}
    split = _sign_refusals(g, base, [[0, 1]], [[0, 1]])
    assert any(i.startswith("W_out__0") and "a stratum's rows cancel" in i for i in split), split
    assert not any(i.startswith("W_out__0") for i in _sign_refusals(g, base, [[0, 1]], [[0, 0]]))
    limit = _limit(g, base)
    kinds = Atlas(limit, DataLaw(tokens=(0.5, 0.5), targets=(0.5, 0.5)), 1, 2, 2, frozenset()).kinds(
        Role.of(limit, "W_out"))
    assert kinds.readout and kinds.spread


@pytest.mark.parametrize("classes", [6, 7, 10])
def test_a_balanced_batch_reads_as_an_exact_zero_at_many_classes(classes):
    """One token, K rows labelled 0..K-1: 1/K's rounding leaves the readout's V at 1e-17 of its terms; flushed to an
    exact 0 on every class (the atoms the numbering predicts, so the correction applies), none on an unbalanced
    batch."""
    model = _sign_model(_mlp(), {**KNOWN, "out": classes})
    limit = LimitModel(model.graph, model.derivation, model.rules, ADAM, dict(model.shape.base), virtual=1, sample=1,
                       base_eps=1e-8)
    data = DataLaw(tokens=(1.0,), targets=tuple(w / sum(range(1, classes + 1)) for w in range(1, classes + 1)))
    for labels, zero in ((range(classes), True), ([0] * classes, False)):
        batch = (torch.zeros(classes, 1, dtype=torch.long), torch.tensor(list(labels)).reshape(-1, 1), {})
        replica = _replica(limit, [batch, batch], np.full(classes, 1 / classes), data)
        gradient = _gradient(replica.recursion, replica.backward(replica.residual[replica.step:]), "W_out", classes)
        hyper = limit.hyper["W_out"]
        assert hyper.transform.limit_rule().kernel_zeros(gradient, hyper).all() == zero


def test_the_bound_covers_the_limit_reading_between_the_orders():
    """The known example with eps at the gradient's order (the derived rule: "between"): the kernel reports the
    corrected b, lambda^2 mu^2 on every batch; the limit's reading (sign(0) = 0 on the atoms) is (1 - Pr atom) of it,
    Pr atom = 2 q (1 - q) over the enumerated law; b's error covers the gap."""
    _, probe, _ = _known(2)
    found = first_order_gains(_sign_model(_mlp(), KNOWN, shift=0), ADAM, **probe, replicas=8, groups={"W_out"},
                              curvature=True)["W_out"]
    q = probe["data"].targets[0]
    gap = found.b * 2 * q * (1 - q)
    assert ATOM_READING_BOUND in found.stated and found.b_error >= gap * (1 - 1e-9), (found.b, found.b_error, gap)


def test_the_atom_probability_stays_finite_at_large_batches():
    """N = 200 rows (N! overflows a float): the bound in log space equals the exact one-class balance,
    C(200, 100) q^100 (1 - q)^100."""
    limit = _limit(_mlp(), KNOWN)
    atlas = Atlas(limit, DataLaw(tokens=(1.0,), targets=(0.7, 0.3)), 200, 1, 2, frozenset())
    exact = math.exp(math.lgamma(201) - 2 * math.lgamma(101) + 100 * math.log(0.7 * 0.3))
    assert math.isclose(atlas.probability(Role.of(limit, "W_out")), exact, rel_tol=1e-9)


@pytest.mark.slow
def test_a_hidden_whole_tie_is_covered_by_its_bound():
    """A trained hidden bias b (x = W_in e + b, one token, K = 2, B = 2, pure sign): its leading gradient R^T sum_i r_i
    cancels on a balanced batch (a whole tie, Pr 0.42); the kernel reads it at its leading value with P sup |delta b|
    in b's error. The executed b at width 1024 (256 seeds) lies within b +- (b_error + z se + |b| / sqrt m); the
    leading value alone (its bound dropped) does not."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.bias(g.linear(g.input("x", d_in), n, "W_in"), "b", zero_init=False), d_out, "W_out"))
    _, probe, _ = _known(2)
    found = first_order_gains(_sign_model(g, KNOWN), ADAM, **probe, replicas=8, groups={"b"}, curvature=True)["b"]
    assert ATOM_READING_BOUND in found.stated and found.b_error > 0, found
    run = kappa.executed(_sign_model(g, KNOWN, M / WIDTH), ADAM, "b", **probe, seeds=range(SEEDS))
    noise = float(stats.t.ppf(1 - kappa.TAIL, SEEDS - 1)) * run.b_se + abs(found.b) / math.sqrt(M)
    assert abs(run.b - found.b) <= found.b_error + noise, (found.b, found.b_error, run.b)
    assert abs(run.b - found.b) > noise, (found.b, run.b)

