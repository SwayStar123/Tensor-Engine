"""Input capture of Muon updates (`tensor_engine.capture`): the facts its certificates rest on, checked on the executed
quintic and optimizer, and the certificates the graph rules produce (docs/research/adam_clock_rule.md, sixth and
seventh follow-ups)."""
import math

import mpmath
import numpy as np
import pytest
import torch

from tensor_engine import Graph, derive_for
from tensor_engine.calculus import ORTHOGONAL_INPUT_CAPTURE, Chain, Orthogonal
from tensor_engine.capture import (DIFFUSE_LAW, KEY_CONTRAST, MEAN_GRADIENT_WITNESS, MOMENTUM_LEDGER,
                                   ROW_SPACE_SHARE, Law, Outcome, input_laws)
from tensor_engine.exponents import Mono
from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, newton_schulz_polynomial, orthogonalise
from tensor_engine.walk import momentum_filter

A = NEWTON_SCHULZ[0] ** NEWTON_SCHULZ_STEPS


def _quintic_range(lo, hi, pieces):
    """An enclosure of one Newton-Schulz step's image of [lo, hi] by interval arithmetic."""
    a, b, c = (mpmath.iv.mpf(str(k)) for k in NEWTON_SCHULZ)
    low, high = mpmath.inf, -mpmath.inf
    for i in range(pieces):
        x = mpmath.iv.mpf([lo + (hi - lo) * mpmath.mpf(i) / pieces, lo + (hi - lo) * mpmath.mpf(i + 1) / pieces])
        y = a * x + b * x ** 3 + c * x ** 5
        low, high = min(low, y.a), max(high, y.b)
    return low, high


def test_quintic_bounds():
    """(2/3) t <= f(t) <= min(A t, 5/4) on [0, 1] for the executed five-step quintic f: one step maps [1/4, 5/4] into
    [2/3, 5/4] and multiplies x in (0, 1/4] by at least a + b / 16 > 1, so every iterate either enters [2/3, 5/4] or
    grows geometrically; and p(x) <= a x while x^2 <= -b / c. Hence U^T U >= (4/9) Y^T Y / (|Y|_F + eps)^2."""
    a, b, c = NEWTON_SCHULZ
    low, high = _quintic_range(mpmath.mpf(1) / 4, mpmath.mpf(5) / 4, 4000)
    assert low >= mpmath.mpf(2) / 3 and high <= mpmath.mpf(5) / 4
    assert a + b / 16 > 1 and (5 / 4) ** 2 <= -b / c
    t = np.linspace(1e-9, 1.0, 200001)
    f = newton_schulz_polynomial(t)
    assert (f >= 2 * t / 3).all() and (f <= np.minimum(A * t * (1 + 1e-12), 1.25)).all()
    assert newton_schulz_polynomial(1.0) == pytest.approx(0.6964364094697522, abs=1e-15)


def test_rule_a_frame_capture():
    """kappa_in >= lower^2 c / r (claim `capture_frame`, proved for `Ops.orthogonalise`; v0 = 1 at eps = 0) for rows
    of Y in a frame S of rank r with C >= c (tr C / r) P_S, through the executed torch orthogonalisation, and
    kappa_in <= upper^2."""
    from tensor_engine.claims.capture import CAPTURE_FRAME
    lower, upper = (float(CAPTURE_FRAME.value(k)) for k in ("lower", "upper"))
    rng = np.random.default_rng(0)
    for _ in range(200):
        n, r, m = 48, int(rng.integers(1, 7)), 24
        frame = np.linalg.qr(rng.standard_normal((n, r)))[0]
        energy = rng.uniform(0.2, 1.0, r)
        cov = frame @ np.diag(energy) @ frame.T
        c = energy.min() / energy.mean()
        y = rng.standard_normal((m, r)) @ frame.T * rng.uniform(0.01, 10)
        u = orthogonalise(torch.tensor(y), eps=0.0).numpy()
        kappa = np.trace(u @ cov @ u.T) / np.trace(cov)
        assert lower ** 2 * c / r <= kappa <= upper ** 2


def test_momentum_ledger():
    """||Y_t (I - P_t)||_F <= mu R_t (Q_t = mu Q_{t-1} + (1 - mu) q_t, R_t = mu R_{t-1} + mu d_t Q_{t-1}) for the
    executed Muon filter (`Orthogonal.execute`'s Nesterov buffer: its input g + mu m is Y / (1 - mu) in the EMA form),
    whose decay gives the certificate's constant mu^2 / (1 - mu) = 18.05."""
    from tensor_engine.claims.capture import LEDGER_BOUND, ledger
    transform = Orthogonal()
    mu = momentum_filter(transform)[2]
    assert ledger(mu) == pytest.approx(18.05) and "μ ^ 2 / (1 - μ)" in LEDGER_BOUND.lean_identity
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(30):
        n, m, N = 24, 10, 3
        x_prev = rng.standard_normal((n, N))
        state, Q, R = {}, 0.0, 0.0
        for t in range(25):
            x = x_prev + rng.uniform(0, 0.3) * rng.standard_normal((n, N))
            D = rng.standard_normal((m, N))
            G = D @ x.T / N
            q, d = np.linalg.norm(D) / math.sqrt(N), np.linalg.norm(x - x_prev) / math.sqrt(N)
            R = mu * R + mu * d * Q if t else 0.0
            Q = mu * Q + (1 - mu) * q
            transform.execute(torch.tensor(G), state, t + 1, None, 1e-12)
            Y = (1 - mu) * (G + mu * state["m"].numpy())
            leak = np.linalg.norm(Y @ (np.eye(n) - x @ np.linalg.pinv(x)))
            assert leak <= mu * R * (1 + 1e-9) + 1e-12
            worst = max(worst, leak / (mu * R) if R else 0.0)
            x_prev = x
    assert worst > 0.1                  # the bound is exercised, not vacuous


def test_depth_cone():
    """At a first update U = c G R with R = g(Y^T Y) between (2/3) I and A I (the quintic bounds), so each group's
    output tangent is K r with K >= 0, and cos(r, K r) >= rho 2 sqrt(Q) / (1 + Q) for a share rho of r in K's range
    and condition number Q (Kantorovich), attained up to rounding."""
    rng = np.random.default_rng(2)
    y = rng.standard_normal((6, 9))
    s = np.linalg.svd(y / np.linalg.norm(y), compute_uv=False)
    ratio = newton_schulz_polynomial(s) / s
    assert (ratio >= 2 / 3).all() and (ratio <= A).all()
    tightest = math.inf
    for _ in range(3000):
        n, k = 12, int(rng.integers(1, 13))
        basis = np.linalg.qr(rng.standard_normal((n, k)))[0]
        energy = rng.uniform(1, rng.uniform(1, 20), k)
        kernel = basis @ np.diag(energy) @ basis.T
        r = rng.standard_normal(n)
        rho = np.linalg.norm(basis.T @ r) / np.linalg.norm(r)
        q = energy.max() / energy.min()
        cos = r @ kernel @ r / np.linalg.norm(r) / np.linalg.norm(kernel @ r)
        tightest = min(tightest, cos / (rho * 2 * math.sqrt(q) / (1 + q)))
    assert 1 - 1e-9 <= tightest < 1.01


def test_gated_mean_identity():
    """For phi(t) - phi(-t) = t (SiLU) and a centrally symmetric input law, E phi(w_g . x)(w_u . x) = w_g^T C w_u / 2:
    a gate's mean is a covariance, random in sign over channels for independently initialised projections, so
    `Mul.capture_law` keeps such a product diffuse, and leaves a product of one projection with itself undetermined."""
    from tensor_engine.exponents import ONE
    rng = np.random.default_rng(3)
    n = 20
    mix = rng.standard_normal((n, n)) / math.sqrt(n)
    w_g, w_u = rng.standard_normal(n), rng.standard_normal(n)
    x = rng.standard_normal((100000, n)) @ mix.T
    x = np.concatenate([x, -x])
    silu = lambda t: t / (1 + np.exp(-t))  # noqa: E731
    cov = x.T @ x / len(x)
    assert (silu(x @ w_g) * (x @ w_u)).mean() == pytest.approx(w_g @ cov @ w_u / 2, rel=1e-9)
    g = Graph()
    d, d_ff = g.dim("d", width=1), g.dim("d_ff", width=1)
    x = g.input("x", d, encoding="dense")
    gate = g.linear(x, d_ff, "W_g")
    independent = g.mul(g.act(gate, "silu", name="gate1"), g.linear(x, d_ff, "W_u"), "independent")
    shared = g.mul(g.act(gate, "silu", name="gate2"), gate, "shared")
    g.loss(g.linear(g.add(independent, shared, "sum"), g.dim("out"), "head"))
    laws = input_laws(g, {t: ONE for t in g.tensors})
    assert laws["independent"] is Law.DIFFUSE and laws["shared"] is Law.UNKNOWN


def _block(act: str, glu: bool, rope: bool, bias: bool = False, mean: bool = False) -> Graph:
    """One pre-norm attention + MLP block on a dense input (``mean``: through a GELU first, which gives the stream a
    shared mean); width grows the model and MLP dims."""
    g = Graph()
    d_in, d, heads, head_dim, d_ff = (g.dim("d_in", width=1), g.dim("d", width=1), g.dim("heads", width=1),
                                      g.dim("head_dim"), g.dim("d_ff", width=1))
    h = g.linear(g.input("x", d_in, encoding="dense"), d, "W_in")
    if mean:
        h = g.act(h, "gelu", name="act_in")
    a = g.norm(h, "ln_attn")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    if rope:
        q, k = g.rope(q, "rope_q", over=head_dim), g.rope(k, "rope_k", over=head_dim)
    o = g.attend(g.softmax(g.contract(q, k, over=head_dim, name="scores", scale=None), "probs"), v, "attn")
    h = g.add(h, g.linear(g.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    m = g.norm(h, "ln_mlp")
    up = g.linear(m, d_ff, "W_up")
    if bias:
        up = g.bias(up, "b_up")
    u = g.act(up, act, name="act")
    if glu:
        u = g.mul(u, g.linear(m, d_ff, "W_gate"), "glu")
    g.loss(g.linear(g.add(h, g.linear(u, d, "W_down"), "res_mlp"), g.dim("out"), "head"))
    return g


RANK_ONE = Chain(Orthogonal(rank="one"), "muon_rank_one")


@pytest.mark.parametrize("act, glu, law", [("silu", True, Law.DIFFUSE), ("gelu", False, Law.MEAN),
                                           ("tanh", False, Law.DIFFUSE)])
def test_mlp_down_law(act, glu, law):
    """On a centred dense input a SwiGLU product stays diffuse (its mean ~ 0.70 / r_eff), an ungated activation with a
    nonzero Gaussian mean gives every coordinate the same mean (GELU), an odd one stays centred; a rank-capped Muon
    down projection is then obstructed (+1/2 on its lr width exponent) or conditional on rule B."""
    d = derive_for(_block(act, glu, rope=False), RANK_ONE)
    laws = input_laws(d.graph, {t: d.trained(t) for t in d.graph.tensors})
    down = d.graph.ops[[op.param.name if op.param else None for op in d.graph.ops].index("W_down")]
    assert laws[down.inputs[0].name] is law
    population = d.capture["W_down"].population
    if law is Law.DIFFUSE:
        assert population.outcome is Outcome.OBSTRUCTED and population.correction == Mono.of(width=1) / 2
        assert DIFFUSE_LAW in population.stated and DIFFUSE_LAW in d.stated
    else:
        assert population.outcome is Outcome.CONDITIONAL and population.stated == (MEAN_GRADIENT_WITNESS,)


def test_bias_leaves_the_mean_undetermined():
    d = derive_for(_block("tanh", False, rope=False, bias=True), RANK_ONE)
    assert d.capture["W_down"].law is Law.UNKNOWN
    assert d.capture["W_down"].population.outcome is Outcome.UNDETERMINED


@pytest.mark.parametrize("rope", [False, True])
def test_key_null_derived_and_executed(rope):
    """The keys' projection of an unrotated softmax sees the loss only up to a shift the same at every position, so its
    gradient sums to zero over positions and annihilates every input direction constant across them; a rotation
    breaks it. The flag is derived from the graph; the identity is checked by autograd on the executed GraphModel."""
    from tensor_engine.parameterize import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    g = _block("gelu", False, rope=rope, mean=True)
    d = derive_for(g, RANK_ONE)
    assert d.capture["W_k"].law is Law.MEAN and d.capture["W_k"].position_null is not rope
    assert not d.capture["W_q"].position_null and not d.capture["W_v"].position_null
    key = d.capture["W_k"].population
    assert key.outcome is (Outcome.CONDITIONAL if rope else Outcome.UNDETERMINED)
    assert key.stated == ((MEAN_GRADIENT_WITNESS,) if rope else (KEY_CONTRAST, DIFFUSE_LAW))
    torch.manual_seed(0)
    base = {"d_in": 32, "d": 32, "heads": 4, "head_dim": 8, "d_ff": 32, "out": 5}
    model = GraphModel(g, d, parameterize(d, RANK_ONE), Shape(base, {"width": 1.0}, {})).double()
    logits, recorded = model(None, record=True, inputs={"x": torch.randn(2, 6, 32, dtype=torch.float64)})
    logits[0].pow(2).sum().backward()
    k_input = next(op for op in g.ops if op.param is not None and op.param.name == "W_k").inputs[0].name
    x = recorded[k_input][0].reshape(-1, 32)
    constant = torch.linalg.lstsq(x, torch.ones(len(x), 1, dtype=torch.float64)).solution[:, 0]
    assert torch.allclose(x @ constant, torch.ones(len(x), dtype=torch.float64))
    share = {name: (model.params[GraphModel.key(name, 0)].grad.reshape(-1, 32) @ constant).norm()
             / model.params[GraphModel.key(name, 0)].grad.norm() for name in ("W_q", "W_k", "W_v")}
    assert share["W_q"] > 1e-3 and share["W_v"] > 1e-3
    assert (share["W_k"] < 1e-10) is not rope


def test_persistence_and_depth_obligations():
    """A rank-capped update with momentum needs the ledger once its frame can move; a full-rank one spans the input
    space. Only parameters of a block repeated along a growing depth carry the depth obligation."""
    from tensor_engine.calculus import MUON
    from tensor_engine.capture import DEPTH_CONE
    from tensor_engine.model_zoo.models import prenorm_mlp_stack
    from tensor_engine.roles import blocks
    capped, full = (derive_for(_block("gelu", False, rope=False), optimizer) for optimizer in (RANK_ONE, MUON))
    assert capped.capture["W_q"].persistence.stated == (MOMENTUM_LEDGER,)
    assert full.capture["W_q"].persistence.outcome is Outcome.DERIVED
    assert full.capture["W_q"].population.stated == (ROW_SPACE_SHARE,)       # full rank: a fixed share of the directions
    assert full.capture["head"].population.stated == (MEAN_GRADIENT_WITNESS,)   # a fixed fan-out on the GELU's shared mean
    assert all(c.depth is None for c in full.capture.values())
    stack = derive_for(prenorm_mlp_stack(), MUON)
    repeated = {op.param.name for block in blocks(stack.graph).values() for op in block.ops if op.param is not None}
    assert repeated and all((c.depth is not None) == (name in repeated) for name, c in stack.capture.items())
    assert all(c.depth.stated == (DEPTH_CONE,) for name, c in stack.capture.items() if name in repeated)
    assert ORTHOGONAL_INPUT_CAPTURE in stack.stated


def test_law_lattice():
    from tensor_engine.capture import averaged, join, shifted
    F, M, D, U = Law.FRAME, Law.MEAN, Law.DIFFUSE, Law.UNKNOWN
    assert join(F, F) is F and join(F, D) is M and join(M, U) is M and join(D, D) is D and join(D, U) is U
    assert averaged(F) is M and averaged(D) is D and shifted(D) is U and shifted(F) is F


def test_primitive_laws_on_a_lookup_stream():
    """A fixed-vocabulary lookup is a frame; position-wise ops keep it, attention averages it into a shared mean, fresh
    dropout masks end the dictionary, a feature concat joins, and a stream's writes join its start (fixed point)."""
    from tensor_engine.exponents import ONE
    g = Graph()
    vocab, d, d2 = g.dim("vocab"), g.dim("d", width=1), g.dim("d2", width=2)
    e = g.linear(g.input("tokens", vocab), d, "embed")
    s = g.stream(e, "s", depth=Mono.of(depth=1))
    a = g.norm(s, "ln")
    probs = g.softmax(g.contract(g.linear(a, d, "W_q"), g.linear(a, d, "W_k"), over=d, name="sc", scale=None), "p")
    o = g.attend(probs, g.linear(a, d, "W_v"), "att")
    s = g.residual(s, g.linear(o, d, "W_o"), "res")
    cat = g.concat([g.dropout(e, name="drop"), a], (d2,), "cat")
    out = g.dim("out")
    g.loss(g.add(g.linear(cat, out, "head"), g.linear(g.norm(s, "ln_f"), out, "head2"), "logits"))
    laws = input_laws(g, {t: ONE for t in g.tensors})
    assert laws["embed"] is Law.FRAME and laws["att"] is Law.MEAN and laws["drop"] is Law.MEAN
    assert laws["s"] is Law.MEAN and laws["ln"] is Law.MEAN and laws["cat"] is Law.MEAN   # the writes joined in


def test_concat_passes_position_shifts():
    """A shift the same at every position of one feature part is one of the concat; along positions it is not."""
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import ANY, KEYS, POSITION
    g = Graph()
    d = g.dim("d", width=1)
    a, b = g.input("a", d, encoding="dense"), g.input("b", d, encoding="dense")
    for along, expected in (("features", {POSITION, KEYS}), ("positions", set())):
        op = g.concat([a, b], (d,) if along == "positions" else (g.dim(f"d2{along}", width=1),), f"c_{along}",
                      along=along).producer
        assert all(kinds == frozenset(expected) for kinds in of(op).invariance(op, frozenset({POSITION, KEYS}), [[], []]))
        assert all(ANY in kinds for kinds in of(op).invariance(op, frozenset({ANY}), [[], []]))


def test_undetermined_paths():
    """A tied (transposed) use, unordered rank and fans, and a transform stating no momentum filter are reported
    undetermined, not guessed."""
    from tensor_engine.calculus import Elementwise, Grafted
    from tensor_engine.model_zoo.models import lookup_mlp
    tied = derive_for(lookup_mlp(tied=True), RANK_ONE)
    assert any(c.own.outcome is Outcome.UNDETERMINED and "transposed" in c.own.reason for c in tied.capture.values())
    g = Graph()
    d, e = g.dim("d", width=1), g.dim("e", experts=1)
    g.loss(g.linear(g.act(g.linear(g.input("x", d, encoding="dense"), e, "W_r"), "relu"), g.dim("out"), "W_o"))
    unordered = derive_for(g, Chain(Orthogonal(), "muon"))
    assert unordered.capture["W_r"].population.outcome is Outcome.UNDETERMINED
    grafted = derive_for(_block("gelu", False, rope=False), Chain(Grafted(Elementwise(), Orthogonal())))
    assert all(c.persistence.outcome is Outcome.UNDETERMINED for c in grafted.capture.values())


def test_a_small_mean_does_not_make_a_diffuse_sum_a_mean():
    """A mean-carrying summand of smaller scale dilutes a diffuse sum to an undetermined share; of the same scale it
    gives the sum its mean."""
    from tensor_engine.capture import join_scaled
    small, big = Mono.of(width=-1), Mono()
    assert join_scaled([Law.DIFFUSE, Law.MEAN], [big, small]) is Law.UNKNOWN
    assert join_scaled([Law.DIFFUSE, Law.MEAN], [big, big]) is Law.MEAN
    assert join_scaled([Law.MEAN, Law.DIFFUSE], [big, small]) is Law.MEAN
    assert join_scaled([Law.DIFFUSE, Law.DIFFUSE], [big, small]) is Law.DIFFUSE


def test_certificates_reach_the_rules_and_the_export():
    """Each Muon parameter's rule carries its certificate, and the JSON export round-trips it (lr corrections as exact
    exponents)."""
    import json
    from tensor_engine import export_rules, load_rules, parameterize
    d = derive_for(_block("silu", True, rope=False), RANK_ONE)
    rules = parameterize(d, RANK_ONE)
    assert {name for name, rule in rules.items() if rule.capture is not None} == set(d.capture)
    assert rules["W_down"].capture.population.correction == Mono.of(width=1) / 2
    loaded = load_rules(json.loads(json.dumps(export_rules(d, rules, optimizer=RANK_ONE, base_sizes={"width": 32}))))
    assert loaded.rules == rules


def test_a_malformed_certificate_is_rejected():
    import json
    from tensor_engine import export_rules, load_rules, parameterize
    d = derive_for(_block("gelu", False, rope=False), RANK_ONE)
    data = json.loads(json.dumps(export_rules(d, parameterize(d, RANK_ONE), optimizer=RANK_ONE,
                                              base_sizes={"width": 32})))
    data["parameters"]["W_q"]["capture"]["own"] = None
    with pytest.raises(ValueError, match="W_q.capture"):
        load_rules(data)
