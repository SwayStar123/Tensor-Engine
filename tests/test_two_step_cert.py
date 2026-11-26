"""The two-step certificate generator (tools/order_one_cert/two_step.py) encloses the true moments: every enclosure of
the shipped run contains the float oracle's value (tools/order_one_cert/two_step_reference.py, Gauss-Hermite
quadrature of the integrals as defined in TwoStep.lean), at both ends of each check and the midpoint of J, and every
gate passes with the output margin; the node checks behind the mixture tolerances pass; the 4-jets are the Taylor
coefficients, the prelude split changes no enclosure, the Lean splits are the channels', and Check/Programs.lean and
Check/Nodes.lean are current; every channel's chunks tile its domain exactly and the committed Cert/*.lean files are
what the shipped run emits. The shipped run takes about 20 seconds."""
from fractions import Fraction

import mpmath
import pytest

from tools.order_one_cert import dyadic as dy
from tools.order_one_cert import quad4 as q4
from tools.order_one_cert import two_step as ts
from tools.order_one_cert import two_step_cert as cert
from tools.order_one_cert.program import ALL_PROGRAMS as PROGRAMS, eval_ival, eval_jet4, eval_jxy, hoist
from tools.order_one_cert.two_step_reference import moments

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_base_contains_oracle",
    "test_check_contains_oracle",
    "test_every_gate_passes",
    "test_every_channel_tiles_its_domain",
    "test_tiling_checks_fail_on_a_gap_and_an_overlap",
    "test_emitted_cert_files_are_current",
})

ORACLE = {"v0": "sigmaSq"}


def contains(i: dy.Ival, x: float) -> bool:
    return i.lo / (1 << dy.P) <= x <= i.hi / (1 << dy.P)


@pytest.fixture(scope="module")
def run():
    return ts.build(lambda *_: None)


def test_base_contains_oracle(run):
    bs, _, _ = run
    ref = moments(1.0, 48)  # computes the s-dependent moments too (0.2 s); the oracle has no base-only path
    for k in ("q", "beta", "alpha", "chi", "K"):
        assert contains(getattr(bs, k), ref[k]), k


def test_every_gate_passes(run):
    bs, checks, ok = run
    assert ts.k_gates(bs.K) == {"1/K inside J": True}
    assert {ch.name: [k for k, v in ch.gates.items() if not v] for ch in checks} == {n: [] for n in ts.CHECKS}
    assert all(ts.margin(ch.name, ch.m["f2"]) >= ts.MARGIN for ch in checks)
    assert ok


def test_node_checks_pass():
    """The Python mirror of `fineNodeOk` passes at every node Check/Nodes.lean checks (49 blocks of 16), and the
    tolerances cover the node tolerances plus the interpolation slacks and the tails; either node check can fail
    (halving the tanh or the d tolerance fails some node)."""
    assert ts.node_slack_ok()
    assert all(ts.node_ok(j) for j in range(-(-ts.NODES // 16) * 16))
    for tight in ((ts.NODE_TOL[0] / 2, ts.NODE_TOL[1]), (ts.NODE_TOL[0], ts.NODE_TOL[1] / 2)):
        assert not all(ts.node_ok(j, tight) for j in range(ts.NODES)), tight


@pytest.mark.parametrize("name", list(ts.CHECKS))
def test_check_contains_oracle(run, name):
    ch = next(c for c in run[1] if c.name == name)
    lo, hi = ts.CHECKS[name]
    for s in sorted({lo, (lo + hi) / 2, hi}):  # 48 Gauss-Hermite nodes err far below the enclosure widths
        ref = moments(float(s), 48)
        missed = [k for k in ts.ORDER if not contains(ch.m[k], ref[ORACLE.get(k, k)])]
        assert missed == [], (float(s), {k: (ts.fl(ch.m[k]), ref[ORACLE.get(k, k)]) for k in missed})


F = Fraction
ROW = [F(7, 5), F(3943, 10000), F(358, 1000), F(536, 1000), F(33, 100)]  # s, q, C, Q, D
FIRST = [F(7, 5), F(3943, 10000), F(6365, 10000), F(358, 1000), F(536, 1000), F(33, 100), F(675, 1000),
         F(2265, 10000), F(2478, 10000)]  # s, q, β, C, Q, D, F, ϱ, S₁₁ (ω, v₀ > 0)
COL = FIRST + [F(1393, 10000), F(-1785, 10000)]  # τ, ε
FIN = FIRST + [F(15, 100), F(1, 10), F(1, 2), F(-5, 100), F(8, 100)]  # k₀, k_h, Q₂, m_B, m_N
VAR = [F(-7, 10), F(3, 10)]


CASES = [("rowProg", ROW), ("colProg", COL + [F(3, 10)]), ("finProg", FIN + [F(3, 10)])]


@pytest.mark.parametrize("prog,params", CASES)
def test_prelude_split_is_exact(prog, params):
    """The prelude and main parts give bit for bit the program's interval enclosures, on a box with widths."""
    fixed = len(params) - (prog != "rowProg")
    box = [dy.Ival(dy.rat(c).lo - (1 << 50), dy.rat(c).hi + (1 << 52)) for c in params]
    pre, main = hoist(PROGRAMS[prog], fixed)
    mbox = eval_ival(pre, box[:fixed], dy.ZERO)
    for x in VAR:
        assert eval_ival(main, mbox + box[fixed:], dy.rat(x)) == eval_ival(PROGRAMS[prog], box, dy.rat(x))


def mp_outs(prog, params: list, x) -> list:
    """The program's outputs evaluated in mpmath at exact parameters."""
    ops = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "neg": lambda a: -a,
           "sq": lambda a: a * a, "inv": lambda a: 1 / a, "sqrt": mpmath.sqrt, "exp": mpmath.exp,
           "tanh": mpmath.tanh, "erf": mpmath.erf}
    slots = []
    for ins in prog[0]:
        if ins[0] == "rat":
            slots.append(mpmath.mpf(ins[1].numerator) / ins[1].denominator)
        elif ins[0] == "pi":
            slots.append(+mpmath.pi)
        elif ins[0] == "param":
            slots.append(mpmath.mpf(params[ins[1]].numerator) / params[ins[1]].denominator)
        elif ins[0] == "var":
            slots.append(x)
        else:
            slots.append(ops[ins[0]](*(slots[i] for i in ins[1:])))
    return [slots[k] for k in prog[1]]


@pytest.mark.parametrize("prog,params", CASES)
@pytest.mark.parametrize("x", VAR)
def test_jets_are_the_taylor_coefficients(prog, params, x):
    """At a point, every 4-jet coefficient c₀ … c₄ encloses f⁽ᵏ⁾/k! of the program evaluated in mpmath (40 digits,
    `mpmath.taylor`) with half-width below 1e-12, so a wrong rule constant fails; and the x-jet of the jet pair is the
    4-jet with y boxed, its y-jet the 4-jet in y likewise."""
    p = PROGRAMS[prog]
    box = [dy.rat(c) for c in params]
    jets = eval_jet4(p, box, dy.rat(x))
    with mpmath.workdps(40):
        x0 = mpmath.mpf(x.numerator) / x.denominator
        refs = [mpmath.taylor(lambda t, k=k: mp_outs(p, params, t)[k], x0, 4) for k in range(len(p[1]))]
    for k, (jet, ref) in enumerate(zip(jets, refs)):
        for order in range(5):
            c, r = jet.c[order], float(ref[order])
            lo, hi = c.lo / (1 << dy.P), c.hi / (1 << dy.P)
            assert lo - 1e-30 <= r <= hi + 1e-30 and hi - lo < 2e-12, (prog, k, order, lo, hi, r)
    if prog != "rowProg":
        xi, yi = dy.Ival(dy.rat(x).lo, dy.rat(x).lo + (1 << 56)), dy.Ival(box[-1].lo, box[-1].lo + (1 << 56))
        pair = eval_jxy(p, box[:-1], xi, yi)
        assert [jx for jx, _ in pair] == eval_jet4(p, box[:-1] + [yi], xi)
        swap = {"var": ("param", len(box) - 1)}
        q = ([swap.get(i[0], ("var",) if i == ("param", len(box) - 1) else i) for i in p[0]], p[1])
        assert [jy for _, jy in pair] == eval_jet4(q, box[:-1] + [xi], yi)


def test_splits_are_the_channels(run):
    """`two_step_cert.SPLITS` gives every shipped channel its own split (fixed = its box length)."""
    bs, checks, _ = run
    sp = cert.splits()
    for ch in cert.channels(bs, checks):
        assert sp[cert.split_name(ch)][1] == ts.split_of(ch), ch.name


@pytest.mark.parametrize("path", list(cert.COMMITTED))
def test_committed_files_are_current(path):
    """formal/.../Instance/TwoStep/Check/{Programs,Nodes}.lean are what `two_step_cert --programs` emits."""
    assert (cert.ROOT / path).read_text(encoding="utf-8") == cert.COMMITTED[path]()


def tiles_1d(chunks) -> bool:
    """Chunk j covers the cells from its start through its points (their right ends): contiguous from 0 to 8."""
    edge = 0
    for c in chunks:
        ends = [c.start] + list(c.pts)
        if ends[0] != edge or any(a >= b for a, b in zip(ends, ends[1:])):
            return False
        edge = ends[-1]
    return edge == q4.X_ROOT[1]


def tiling_2d(top: q4.Node) -> dict:
    """The split tree is rooted at the root cell and halves each cell at its midpoint (so its claimed subtrees are
    disjoint), and the claimed subtrees' areas add up to the root's (no unclaimed leaf above the chunks)."""
    def halves(nd):
        a, b, c, d = nd.r
        if nd.dir == "x":
            return (a, (a + b) // 2, c, d), ((a + b) // 2, b, c, d)
        return (a, b, c, (c + d) // 2), (a, b, (c + d) // 2, d)

    def sound(nd):
        if nd.claim is not None or nd.dir is None:
            return nd.claim is not None or not nd.kids
        return all(k.r == h and sound(k) for k, h in zip(nd.kids, halves(nd)))

    area = sum((b - a) * (d - c) for a, b, c, d in (c.r for c in q4.chunks_of(top)))
    r = q4.ROOT
    return {"root": top.r == r, "sound": sound(top), "area": area == (r[1] - r[0]) * (r[3] - r[2])}


def tiles_2d(top: q4.Node) -> bool:
    return all(tiling_2d(top).values())


def unclaim_first(nd: q4.Node) -> q4.Node:
    """The tree with its first claimed subtree replaced by an unclaimed leaf."""
    if nd.claim is not None:
        return nd._replace(dir=None, kids=(), claim=None)
    return nd._replace(kids=(unclaim_first(nd.kids[0]),) + nd.kids[1:])


def test_every_channel_tiles_its_domain(run):
    bs, checks, _ = run
    for ch in cert.channels(bs, checks):
        two = ts.plane(ch.prog, len(ch.box))
        assert (tiles_2d(ch.part) if two else tiles_1d(ch.part)), ch.name


def test_tiling_checks_fail_on_a_gap_and_an_overlap(run):
    """The checks can fire: a dropped chunk or a shifted start fails a 1-D channel; a 2-D one fails `sound` with a
    subtree in place of its sibling and `area` alone with an unclaimed leaf above the chunks."""
    bs, checks, _ = run
    chans = cert.channels(bs, checks)
    one = next(c for c in chans if not ts.plane(c.prog, len(c.box)) and len(c.part) > 1)
    assert not tiles_1d(one.part[1:]) and not tiles_1d(one.part[:-1])
    assert not tiles_1d([one.part[0]._replace(start=1)] + one.part[1:])
    two = next(c for c in chans if ts.plane(c.prog, len(c.box)) and c.part.dir is not None)
    assert not tiling_2d(two.part._replace(kids=(two.part.kids[0],) * 2))["sound"]
    assert tiling_2d(unclaim_first(two.part)) == {"root": True, "sound": True, "area": False}


def test_emitted_cert_files_are_current(run):
    """Cert/*.lean is exactly what `two_step_cert --write` emits from the shipped run (no stale or extra file)."""
    bs, checks, _ = run
    emitted = cert.files(bs, checks)
    folder = cert.ROOT / "Cert"
    assert {f.stem for f in folder.glob("*.lean")} == set(emitted)
    stale = [k for k, text in emitted.items() if (folder / f"{k}.lean").read_text(encoding="utf-8") != text]
    assert stale == []
