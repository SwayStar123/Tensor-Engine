"""Bit-exact mirror of formal/.../Window/Check/{Program,Integrands}.lean: straight-line programs read at output slots,
their interval and interval-jet evaluation, and the integrand programs (built here with common-subexpression sharing
across all outputs of a program; `lean_def` prints them as the Lean definitions of Integrands.lean, which
tests/test_order_one_cert.py compares)."""
from fractions import Fraction
from typing import NamedTuple, Optional

from . import dyadic as dy
from .dyadic import Ival

UNARY = ("neg", "sq", "inv", "sqrt", "exp", "tanh", "erf")
BINARY = ("add", "sub", "mul")

MIX_K = [Fraction(53697034, 10**8), Fraction(85457706, 10**8), Fraction(132747250, 10**8)]
MIX_W = [Fraction(20753047, 10**8), Fraction(58672273, 10**8), Fraction(20574680, 10**8)]


class Builder:
    """Appends instructions, reusing the slot of an identical earlier instruction."""

    def __init__(self):
        self.prog: list[tuple] = []
        self.index: dict[tuple, int] = {}

    def emit(self, *ins) -> int:
        if ins not in self.index:
            self.index[ins] = len(self.prog)
            self.prog.append(ins)
        return self.index[ins]

    def rat(self, q) -> int:
        return self.emit("rat", Fraction(q))

    def __getattr__(self, op):
        if op in ("pi", "var"):
            return lambda: self.emit(op)
        if op == "param" or op in UNARY:
            return lambda i: self.emit(op, i)
        if op in BINARY:
            return lambda i, j: self.emit(op, i, j)
        raise AttributeError(op)


def _sum(b: Builder, terms: list[int]) -> int:
    acc = terms[0]
    for t in terms[1:]:
        acc = b.add(acc, t)
    return acc


def _d(b: Builder, u: int) -> int:
    return b.sub(b.rat(1), b.sq(b.tanh(u)))


def _pdf(b: Builder, x: int) -> int:
    return b.mul(b.inv(b.sqrt(b.mul(b.rat(2), b.pi()))), b.exp(b.neg(b.mul(b.sq(x), b.rat(Fraction(1, 2))))))


def _gauss(b: Builder, c: int, a, mu: int, r: int) -> int:
    """c r^{-1/2} e^{-a μ²/r}: the Gaussian expectation of c e^{-a x²} at x ~ N(μ, v), r = 1 + 2av."""
    return b.mul(b.mul(c, b.inv(b.sqrt(r))), b.exp(b.neg(b.mul(b.mul(b.rat(a), b.sq(mu)), b.inv(r)))))


def _gj(b: Builder, j: int, mu: int, r: int) -> int:
    k, w = MIX_K[j], MIX_W[j]
    return _gauss(b, b.mul(b.rat(2 * w * k), b.inv(b.sqrt(b.pi()))), k * k, mu, r)


def _mix_r(b: Builder, j: int, v: int) -> int:
    return b.add(b.rat(1), b.mul(b.rat(2 * MIX_K[j] ** 2), v))


def _mix(b: Builder, mu: int, v: int, kind: str) -> int:
    """mixG, mixM, mixMv or mixGv at slots (μ, v)."""
    terms = []
    for j in range(3):
        k, r = MIX_K[j], _mix_r(b, j, v)
        if kind == "M":
            terms.append(b.mul(b.rat(MIX_W[j]), b.erf(b.mul(b.mul(b.rat(k), mu), b.inv(b.sqrt(r))))))
        elif kind == "G":
            terms.append(_gj(b, j, mu, r))
        elif kind == "Mv":
            terms.append(b.mul(_gj(b, j, mu, r), b.mul(b.mul(b.rat(k * k), mu), b.inv(r))))
        else:
            inner = b.sub(b.mul(b.mul(b.rat(2 * k**4), b.sq(mu)), b.sq(b.inv(r))), b.mul(b.rat(k * k), b.inv(r)))
            terms.append(b.mul(_gj(b, j, mu, r), inner))
    s = _sum(b, terms)
    return b.neg(s) if kind == "Mv" else s


Program = tuple[list[tuple], list[int]]  # instructions, output slots


def _inner(slope: bool) -> Program:
    """cInt, qInt, dInt (or their s-derivatives) at params 0 = β, 1 = s, each times the Gaussian density."""
    b = Builder()
    u = b.var()
    bb, s = b.param(0), b.param(1)
    t, d = b.tanh(u), _d(b, u)
    v = b.mul(b.mul(bb, b.sq(s)), b.sq(d))
    pdf = _pdf(b, u)
    if slope:
        v1 = b.mul(b.mul(b.mul(b.rat(2), bb), s), b.sq(d))
        gv = _mix(b, u, v, "Gv")
        fs = [b.mul(b.mul(t, _mix(b, u, v, "Mv")), v1), b.neg(b.mul(gv, v1)), b.mul(b.mul(d, gv), v1)]
    else:
        g = _mix(b, u, v, "G")
        fs = [b.mul(t, _mix(b, u, v, "M")), g, b.mul(d, g)]
    return b.prog, [b.mul(f, pdf) for f in fs]


def _q() -> Program:
    b = Builder()
    x = b.var()
    return b.prog, [b.mul(b.sq(b.tanh(x)), _pdf(b, x))]


def _beta() -> Program:
    """d(√p z)² times the density (param 0 = p)."""
    b = Builder()
    x = b.var()
    return b.prog, [b.mul(b.sq(_d(b, b.mul(b.sqrt(b.param(0)), x))), _pdf(b, x))]


class Row(NamedTuple):
    """Slots of the conditional first row given H = h = √p x: H₁ ~ N(μ, v), v = e + j², j = J d(h), a = s tanh h."""
    x: int
    s: int
    e: int
    h: int
    dh: int
    jj: int
    mu: int
    v: int
    j: int
    a: int
    f: int


def _row(b: Builder, x: int, s: int, p: int, c: int, dd: int, e: int) -> Row:
    """The slots of outerInt s p c dd e x; f is outerInt itself."""
    h = b.mul(b.sqrt(p), x)
    dh = _d(b, h)
    jj = b.mul(s, b.add(c, dd))
    mu = b.mul(b.mul(c, b.inv(p)), h)
    v = b.add(e, b.mul(b.sq(jj), b.sq(dh)))
    j = b.mul(jj, dh)
    fg = b.mul(j, _mix(b, mu, v, "G"))
    a = b.mul(s, b.tanh(h))
    f = b.add(fg, b.mul(a, _mix(b, mu, v, "M")))
    return Row(x, s, e, h, dh, jj, mu, v, j, a, f)


def _outer() -> Program:
    """outerInt times the density (params s, p, c, dd, e)."""
    b = Builder()
    x = b.var()
    r = _row(b, x, *(b.param(i) for i in range(5)))
    return b.prog, [b.mul(r.f, _pdf(b, r.x))]


def _nodes() -> Program:
    """tanh x − φ̃ x and d x − d̃ x."""
    b = Builder()
    x = b.var()
    phi = _sum(b, [b.mul(b.rat(MIX_W[j]), b.erf(b.mul(b.rat(MIX_K[j]), x))) for j in range(3)])
    terms = []
    for j in range(3):
        k, w = MIX_K[j], MIX_W[j]
        coef = b.mul(b.rat(2 * w * k), b.inv(b.sqrt(b.pi())))
        terms.append(b.mul(coef, b.exp(b.neg(b.mul(b.rat(k * k), b.sq(x))))))
    return b.prog, [b.sub(b.tanh(x), phi), b.sub(_d(b, x), _sum(b, terms))]


# Lean name → (docstring, program); φ is the standard Gaussian density.
DEFS = {
    "qProg": ("tanh(x)² φ(x), the integrand of q.", _q()),
    "betaProg": ("d(√p x)² φ(x) (param p), the integrand of β at p = q.", _beta()),
    "innerProg": ("`cInt`, `qInt`, `dInt` β s x · φ(x) (params β, s).", _inner(False)),
    "inner'Prog": ("`cInt'`, `qInt'`, `dInt'` β s x · φ(x) (params β, s).", _inner(True)),
    "outerProg": ("`outerInt` s p c dd e x · φ(x) (params s, p, c, dd, e).", _outer()),
    "nodeProg": ("tanh x − φ̃ x and d x − d̃ x.", _nodes()),
}


# ---- the two-step integrands (tools/order_one_cert/two_step.py) ----

def _chi() -> Program:
    """tanh(√p x)² times the density (param 0 = p)."""
    b = Builder()
    x = b.var()
    return b.prog, [b.mul(b.sq(b.tanh(b.mul(b.sqrt(b.param(0)), x))), _pdf(b, x))]


def _tilt(b: Builder, a, r: int, mu: int, j: int, j2: int) -> tuple[int, int, int]:
    """ξ = −2aμj/r, ζ = 1 − 2aj²/r and 2a/r of the tilt of a Gaussian component c e^{−a H₁²} (p5e (41))."""
    bb = b.mul(b.rat(2 * a), b.inv(r))
    return b.neg(b.mul(bb, b.mul(mu, j))), b.sub(b.rat(1), b.mul(bb, j2)), bb


def _v0(b: Builder, p: int, c: int, qq: int) -> int:
    """v₀ = Q − C²/q."""
    return b.sub(qq, b.mul(b.sq(c), b.inv(p)))


def _first_row() -> Program:
    """outerInt, rhoInt, s11Int, tauInt, epsInt times the density (params s, q, C, Q, D)."""
    b = Builder()
    x = b.var()
    s, p, c, qq, dd = (b.param(i) for i in range(5))
    r = _row(b, x, s, p, c, dd, _v0(b, p, c, qq))
    j2 = b.mul(b.sq(r.jj), b.sq(r.dh))
    rho, tau, eps, s11 = [], [], [], []
    for i in range(3):
        k = MIX_K[i]
        ri = _mix_r(b, i, r.v)
        w = _gj(b, i, r.mu, ri)
        xi, ze, bi = _tilt(b, k * k, ri, r.mu, r.j, j2)
        rho.append(b.mul(w, b.add(b.add(ze, b.sq(xi)), b.mul(r.a, xi))))
        tau.append(b.mul(w, b.add(xi, r.a)))
        eps.append(b.mul(w, b.sub(b.mul(r.j, b.sub(b.mul(b.sq(bi), b.sq(r.mu)), bi)), b.mul(b.mul(r.a, bi), r.mu))))
    for i in range(3):
        for k in range(i, 3):
            a = MIX_K[i] ** 2 + MIX_K[k] ** 2
            c2 = (4 if i == k else 8) * MIX_W[i] * MIX_W[k] * MIX_K[i] * MIX_K[k]
            rr = b.add(b.rat(1), b.mul(b.rat(2 * a), r.v))
            w = _gauss(b, b.mul(b.rat(c2), b.inv(b.pi())), a, r.mu, rr)
            xi, ze, _ = _tilt(b, a, rr, r.mu, r.j, j2)
            s11.append(b.mul(w, b.add(ze, b.sq(b.add(xi, r.a)))))
    outs = [r.f, b.mul(r.dh, _sum(b, rho)), _sum(b, s11), b.mul(r.h, _sum(b, tau)), b.mul(b.sqrt(r.e), _sum(b, eps))]
    pdf = _pdf(b, r.x)
    return b.prog, [b.mul(o, pdf) for o in outs]


def _pdf2(b: Builder, x: int, y: int) -> int:
    return b.mul(b.inv(b.mul(b.rat(2), b.pi())), b.exp(b.neg(b.mul(b.add(b.sq(x), b.sq(y)), b.rat(Fraction(1, 2))))))


class Second(NamedTuple):
    """The first-step coefficients from the raw moments (s, q, β, C, Q, D, F, ϱ, S₁₁): v₀, ω, α = s(1 − F)."""
    s: int
    p: int
    bb: int
    c: int
    dd: int
    v0: int
    om: int
    al: int
    rho: int


def _second(b: Builder) -> Second:
    s, p, bb, c, qq, dd, f, rho, s11 = (b.param(i) for i in range(9))
    om = b.sub(s11, b.mul(b.sq(rho), b.inv(bb)))
    return Second(s, p, bb, c, dd, _v0(b, p, c, qq), om, b.mul(s, b.sub(b.rat(1), f)), rho)


def _column(b: Builder, u: int, y: int) -> list[int]:
    """colInt (params s, q, β, C, Q, D, F, ϱ, S₁₁, τ, ε; variables u, y)."""
    c = _second(b)
    tau, eps = b.param(9), b.param(10)
    k1 = b.mul(eps, b.inv(b.sqrt(c.v0)))
    k0 = b.mul(b.sub(tau, b.mul(c.c, k1)), b.inv(c.p))
    big_b = b.mul(b.sqrt(c.bb), y)
    u1 = b.add(u, b.mul(b.mul(c.s, _d(b, u)), big_b))
    h0, h1 = b.tanh(u), b.tanh(u1)
    ad = b.mul(c.al, _d(b, u1))
    mc = b.add(b.add(b.mul(b.add(k0, b.mul(c.s, c.rho)), h0), b.mul(k1, h1)), b.mul(b.mul(c.rho, b.inv(c.bb)), big_b))
    m = b.add(u1, b.mul(ad, mc))
    jc = b.mul(ad, b.sqrt(c.om))
    v = b.sq(jc)
    mm, gm = _mix(b, m, v, "M"), _mix(b, m, v, "G")
    return [b.mul(h0, mm), b.mul(h1, mm), b.mul(big_b, mm), b.mul(jc, gm), gm]


def _final(b: Builder, x: int, z: int) -> list[int]:
    """finInt (params s, q, β, C, Q, D, F, ϱ, S₁₁, k₀, k_h, Q₂, m_B, m_N; variables x, z)."""
    c = _second(b)
    k0, kh, q2, mb, mn = (b.param(i) for i in range(9, 14))
    ip = b.inv(c.p)
    so = b.sqrt(c.om)
    iso = b.inv(so)
    kp = b.sub(kh, b.mul(b.mul(c.c, ip), k0))
    v2 = b.sub(b.sub(q2, b.mul(b.sq(k0), ip)), b.mul(b.sq(kp), b.inv(c.v0)))
    l0 = b.sub(b.add(b.mul(mb, b.inv(c.bb)), b.mul(c.s, k0)), b.mul(b.mul(c.rho, mn), b.mul(b.inv(c.bb), iso)))
    l1 = b.add(b.mul(mn, iso), b.mul(c.al, kh))
    h = b.mul(b.sqrt(c.p), x)
    eh = _d(b, h)
    jj = b.mul(c.s, b.add(c.c, c.dd))
    sig = b.sqrt(b.add(c.v0, b.mul(b.sq(jj), b.sq(eh))))
    isg = b.inv(sig)
    t = b.mul(b.mul(jj, eh), isg)
    se = b.sqrt(c.v0)
    nu = b.mul(se, isg)
    yy = b.add(b.mul(b.mul(c.c, ip), h), b.mul(sig, z))
    ar = b.add(b.mul(t, z), b.mul(c.s, b.tanh(h)))
    dy_ = _d(b, yy)
    l0e = b.mul(l0, eh)
    mu = b.add(b.add(b.add(b.mul(b.mul(k0, ip), h), b.mul(b.mul(kp, b.inv(se)), b.mul(nu, z))),
                     b.mul(b.mul(l0e, t), z)), b.mul(b.mul(l1, ar), dy_))
    lam = b.add(b.add(b.neg(b.mul(b.mul(kp, b.inv(se)), t)), b.mul(l0e, nu)), b.mul(b.mul(l1, nu), dy_))
    v = b.add(v2, b.sq(lam))
    return [b.add(b.mul(b.add(ar, b.mul(c.al, b.tanh(yy))), _mix(b, mu, v, "M")),
                  b.mul(b.mul(nu, lam), _mix(b, mu, v, "G")))]


def _plane(f, n: int) -> Program:
    """f(x, y) φ(x) φ(y) with x the variable and y = param n."""
    b = Builder()
    x, y = b.var(), b.param(n)
    outs = f(b, x, y)
    pdf = _pdf2(b, x, y)
    return b.prog, [b.mul(o, pdf) for o in outs]


def _copy(b: Builder, prog: Program) -> list[int]:
    """Emits the instructions of prog into b; returns their slots."""
    val: list = []
    for ins in prog[0]:
        val.append(b.emit(ins[0], *(val[a] for a in ins[1:])) if ins[0] in UNARY + BINARY else b.emit(*ins))
    return val


def deriv_prog(prog: Program, wide: list[int]) -> Program:
    """The program followed by its forward-mode tangents in each param of `wide`; its outputs are
    ∂_i out_k for i in wide (in order), k over the outputs (a zero tangent is the slot `rat 0`)."""
    b = Builder()
    val = _copy(b, prog)
    zero = b.rat(0)
    outs = []
    for i in wide:
        tan: list = []
        for k, ins in enumerate(prog[0]):
            args = ins[1:] if ins[0] in UNARY + BINARY else ()
            tan.append(_tangent(b, ins, val[k], [val[j] for j in args], [tan[j] for j in args], i))
        outs += [zero if tan[k] is None else tan[k] for k in prog[1]]
    return b.prog, outs


def _slope(b: Builder, op: str, v: int, a: int) -> int:
    """The slot of g′(a) for the unary g = op with value slot v (op ≠ neg)."""
    return {"sq": lambda: b.mul(b.rat(2), a), "inv": lambda: b.neg(b.sq(v)),
            "sqrt": lambda: b.mul(b.rat(Fraction(1, 2)), b.inv(v)), "exp": lambda: v,
            "tanh": lambda: b.sub(b.rat(1), b.sq(v)),
            "erf": lambda: b.mul(b.mul(b.rat(2), b.inv(b.sqrt(b.pi()))), b.exp(b.neg(b.sq(a))))}[op]()


def _tangent(b: Builder, ins: tuple, v: int, a: list, ta: list, i: int) -> Optional[int]:
    """The tangent in param i of one instruction (None for zero) from its value slot v and its arguments' slots."""
    op = ins[0]
    if op == "param":
        return b.rat(1) if ins[1] == i else None
    if op in ("rat", "pi", "var") or all(t is None for t in ta):
        return None
    if op in ("add", "sub"):
        if ta[1] is None:
            return ta[0]
        if ta[0] is None:
            return ta[1] if op == "add" else b.neg(ta[1])
        return b.emit(op, ta[0], ta[1])
    if op == "mul":
        terms = [b.mul(ta[0], a[1]) if ta[0] is not None else None, b.mul(a[0], ta[1]) if ta[1] is not None else None]
        terms = [x for x in terms if x is not None]
        return terms[0] if len(terms) == 1 else b.add(*terms)
    return b.neg(ta[0]) if op == "neg" else b.mul(_slope(b, op, v, a[0]), ta[0])


def adjoint_prog(prog: Program, wide: list[int]) -> Program:
    """The program followed by one reverse-mode sweep per output; the outputs as in `deriv_prog`."""
    b = Builder()
    val = _copy(b, prog)
    params = {ins[1]: k for k, ins in enumerate(prog[0]) if ins[0] == "param"}
    grads: list = []
    for o in prog[1]:
        adj = {o: b.rat(1)}

        def acc(k: int, t: int) -> None:
            adj[k] = b.add(adj[k], t) if k in adj else t

        for k in range(len(prog[0]) - 1, -1, -1):
            ins = prog[0][k]
            if k not in adj or ins[0] not in UNARY + BINARY:
                continue
            a = adj[k]
            if ins[0] in ("add", "sub"):
                acc(ins[1], a)
                acc(ins[2], a if ins[0] == "add" else b.neg(a))
            elif ins[0] == "mul":
                acc(ins[1], b.mul(a, val[ins[2]]))
                acc(ins[2], b.mul(a, val[ins[1]]))
            else:
                acc(ins[1], b.neg(a) if ins[0] == "neg" else b.mul(a, _slope(b, ins[0], val[k], val[ins[1]])))
        grads.append([adj.get(params.get(i)) for i in wide])
    zero = b.rat(0)
    return b.prog, [zero if g[j] is None else g[j] for j in range(len(wide)) for g in grads]


def sens_prog(prog: Program, wide: list[int]) -> Program:
    """The shorter of the forward- and the reverse-mode derivative programs (the same outputs)."""
    return min(deriv_prog(prog, wide), adjoint_prog(prog, wide), key=lambda p: len(p[0]))


def hoist(prog: Program, fixed: int) -> tuple[Program, Program]:
    """(prelude, main): the slots depending on params < `fixed` only, computed once by the prelude (whose outputs are
    the ones main reads), and main reading them as its first params (the other params moved after them)."""
    dep: list = []
    for ins in prog[0]:
        if ins[0] in UNARY + BINARY:
            dep.append(any(dep[a] for a in ins[1:]))
        else:
            dep.append(ins[0] == "var" or (ins[0] == "param" and ins[1] >= fixed))
    used = sorted({a for ins, d in zip(prog[0], dep) if d and ins[0] in UNARY + BINARY for a in ins[1:]
                   if not dep[a]} | {k for k in prog[1] if not dep[k]})
    pre = Builder()
    pre_val: dict = {}
    for k, ins in enumerate(prog[0]):
        if not dep[k]:
            op = ins[0] in UNARY + BINARY
            pre_val[k] = pre.emit(ins[0], *(pre_val[a] for a in ins[1:])) if op else pre.emit(*ins)
    n = len(used)
    main = Builder()
    slot: dict = {k: main.param(j) for j, k in enumerate(used)}
    for k, ins in enumerate(prog[0]):
        if not dep[k]:
            continue
        if ins[0] in UNARY + BINARY:
            slot[k] = main.emit(ins[0], *(slot[a] for a in ins[1:]))
        else:
            slot[k] = main.emit("param", n + ins[1] - fixed) if ins[0] == "param" else main.var()
    return (pre.prog, [pre_val[k] for k in used]), (main.prog, [slot[k] for k in prog[1]])


TWO_STEP_DEFS = {
    "chiProg": ("tanh(√p x)² φ(x) (param p), the integrand of χ at p = q.", _chi()),
    "rowProg": ("`outerInt`, `rhoInt`, `s11Int`, `tauInt`, `epsInt` · φ(x) (params s, q, C, Q, D).", _first_row()),
    "colProg": ("`colInt` · φ(u)φ(y) (params s, q, β, C, Q, D, F, ϱ, S₁₁, τ, ε, y).", _plane(_column, 11)),
    "finProg": ("`finInt` · φ(x)φ(z) (params s, q, β, C, Q, D, F, ϱ, S₁₁, k₀, k_h, Q₂, m_B, m_N, z).",
                _plane(_final, 14)),
}
PROGRAMS = {name: prog for name, (_, prog) in DEFS.items()}  # #90's programs (the Lean differential covers these)
TWO_STEP_PROGRAMS = {name: prog for name, (_, prog) in TWO_STEP_DEFS.items()}
ALL_PROGRAMS = {**PROGRAMS, **TWO_STEP_PROGRAMS}


def show(ins: tuple) -> str:
    """One instruction in the text form of `showInstr` (tests/test_lean_differential_order_one.py's Lean side)."""
    if ins[0] == "rat":
        return f"rat {ins[1].numerator} {ins[1].denominator}"
    return " ".join(str(a) for a in ins)


def lean_instr(ins: tuple) -> str:
    if ins[0] != "rat":
        return "." + " ".join(str(a) for a in ins)
    q = ins[1]
    return f".rat ({q.numerator} / {q.denominator})" if q.denominator != 1 else f".rat {q.numerator}"


WIDTH = 120


def wrap(head: str, items: list[str], tail: str, indent: str = "    ") -> str:
    """head + items joined by ", " + tail, wrapped at WIDTH."""
    lines, cur = [], head
    for k, item in enumerate(items):
        piece = item + (tail if k == len(items) - 1 else ",")
        if len(cur) + len(piece) + 1 > WIDTH:
            lines.append(cur)
            cur = indent + piece
        else:
            cur += ("" if cur == head else " ") + piece
    return "\n".join(lines + [cur])


def outs_name(name: str) -> str:
    """The Lean name of a program's output slots: `qProg` → `qOuts`."""
    return name.removesuffix("Prog") + "Outs"


def lean_def(name: str, doc: str, prog: Program) -> str:
    """The Lean definitions of a program and of its output slots, wrapped at WIDTH."""
    prog, outs = prog
    return (f"/-- {doc} -/\n" + wrap(f"def {name} : List Instr := [", [lean_instr(i) for i in prog], "]", "  ")
            + f"\n\n/-- The output slots of `{name}`. -/\ndef {outs_name(name)} : List ℕ := {outs}")


# ---- evaluation (mirrors `ivalOps`, `jetIOps`, `Ops.run`) ----

HALF = dy.rat(Fraction(1, 2))
EIGHTH = dy.rat(Fraction(1, 8))


class IJ(NamedTuple):
    v: Ival
    d1: Ival
    d2: Ival


def _ival_op(ins: tuple, a: list, box: list[Ival], x: Ival) -> Optional[Ival]:
    op = ins[0]
    if op == "rat":
        return dy.rat(ins[1])
    if op == "pi":
        return dy.PI
    if op == "param":
        return box[ins[1]] if ins[1] < len(box) else dy.ZERO
    if op == "var":
        return x
    if op in BINARY:
        return {"add": dy.add, "sub": dy.sub, "mul": dy.mul}[op](a[0], a[1])
    if op == "inv":
        return dy.inv(a[0]) if dy.inv_ok(a[0]) else None
    if op == "sqrt":
        return dy.sqrt(a[0]) if dy.pos(a[0]) else None
    return {"neg": dy.neg, "sq": dy.sq, "exp": dy.exp, "tanh": dy.tanh, "erf": dy.erf}[op](a[0])


def _is_const(a: IJ) -> bool:
    """`IJ.isConst`: both derivative enclosures are [0, 0]."""
    return a.d1.lo >= 0 and -a.d1.hi >= 0 and a.d2.lo >= 0 and -a.d2.hi >= 0


def _comp(a: IJ, g: Ival, g1: Ival, g2: Ival) -> IJ:
    if _is_const(a):
        return IJ(g, dy.ZERO, dy.ZERO)
    return IJ(g, dy.mul(g1, a.d1), dy.add(dy.mul(g1, a.d2), dy.mul(g2, dy.sq(a.d1))))


def _jet_op(ins: tuple, a: list, box: list[Ival], x: Ival) -> Optional[IJ]:
    op = ins[0]
    if op in ("rat", "pi", "param"):
        return IJ(_ival_op(ins, a, box, x), dy.ZERO, dy.ZERO)
    if op == "var":
        return IJ(x, dy.ONE, dy.ZERO)
    if op in ("add", "sub"):
        f = dy.add if op == "add" else dy.sub
        return IJ(*(f(p, q) for p, q in zip(a[0], a[1])))
    if op == "mul":
        p, q = a
        if _is_const(p):
            return IJ(dy.mul(p.v, q.v), dy.mul(p.v, q.d1), dy.mul(p.v, q.d2))
        if _is_const(q):
            return IJ(dy.mul(p.v, q.v), dy.mul(p.d1, q.v), dy.mul(p.d2, q.v))
        return IJ(dy.mul(p.v, q.v), dy.add(dy.mul(p.v, q.d1), dy.mul(p.d1, q.v)),
                  dy.add(dy.add(dy.mul(p.v, q.d2), dy.mul(p.d1, q.d1)), dy.mul(p.d2, q.v)))
    p = a[0]
    if op == "neg":
        return IJ(dy.neg(p.v), dy.neg(p.d1), dy.neg(p.d2))
    if op == "sq":
        return IJ(dy.sq(p.v), dy.mul_nat(dy.mul(p.v, p.d1), 2),
                  dy.add(dy.mul_nat(dy.mul(p.v, p.d2), 2), dy.sq(p.d1)))
    if op == "inv":
        if not dy.inv_ok(p.v):
            return None
        i = dy.inv(p.v)
        return _comp(p, i, dy.neg(dy.sq(i)), dy.mul(i, dy.sq(i)))
    if op == "sqrt":
        s = dy.sqrt(p.v)
        if not (dy.pos(p.v) and dy.inv_ok(s)):
            return None
        si = dy.inv(s)
        return _comp(p, s, dy.mul(HALF, si), dy.neg(dy.mul(EIGHTH, dy.mul(dy.inv(p.v), si))))
    if op == "exp":
        e = dy.exp(p.v)
        return _comp(p, e, e, dy.mul(e, HALF))
    if op == "tanh":
        t = dy.tanh(p.v)
        t1 = dy.sub(dy.ONE, dy.sq(t))
        return _comp(p, t, t1, dy.neg(dy.mul(t, t1)))
    e1 = dy.mul(dy.ERF_C, dy.exp(dy.neg(dy.sq(p.v))))
    return _comp(p, dy.erf(p.v), e1, dy.neg(dy.mul(p.v, e1)))


def _run(op, prog: Program, box: list[Ival], x: Ival):
    ins_list, outs = prog
    slots: list = []
    for ins in ins_list:
        args = [slots[i] for i in ins[1:]] if ins[0] in UNARY + BINARY else []
        r = op(ins, args, box, x)
        if r is None:
            return None
        slots.append(r)
    n = len(slots)
    rev = slots[::-1] + [op(("var",), [], box, x)]  # `Ops.slot`: index n − 1 − k (truncated) of the reversed slots
    return [rev[max(n - 1 - k, 0)] for k in outs]


def eval_ival(prog: Program, box: list[Ival], x: Ival) -> Optional[list[Ival]]:
    """`(ivalOps box x).outs prog outs`."""
    return _run(_ival_op, prog, box, x)


def eval_jet(prog: Program, box: list[Ival], x: Ival) -> Optional[list[IJ]]:
    """`(jetIOps box x).outs prog outs`."""
    return _run(_jet_op, prog, box, x)


# ---- 4-jets (mirrors TwoStep/Check/Jet4.lean `jet4Ops`) ----

class J4(NamedTuple):
    """Enclosures of the Taylor coefficients f, f′, f″/2, f‴/6, f⁗/24."""
    c: tuple


Z4 = (dy.ZERO,) * 4
THREE = dy.of_int(3)
TWO = dy.of_int(2)


def _j4_const(a: J4) -> bool:
    """`J4.isConst`: the four derivative enclosures are [0, 0]."""
    return all(d.lo >= 0 and -d.hi >= 0 for d in a.c[1:])


def _j4_comp(a: J4, g: tuple) -> J4:
    """g ∘ a by Faà di Bruno, g = enclosures of g^(k)/k! (k ≤ 4) over a's value; g[1:] unused for a constant a."""
    if _j4_const(a):
        return J4((g[0],) + Z4)
    a1, a2, a3, a4 = a.c[1:]
    p2 = dy.sq(a1)
    c2 = dy.add(dy.mul(g[1], a2), dy.mul(g[2], p2))
    c3 = dy.add(dy.add(dy.mul(g[1], a3), dy.mul(g[2], dy.mul_nat(dy.mul(a1, a2), 2))), dy.mul(g[3], dy.mul(a1, p2)))
    c4 = dy.add(dy.add(dy.mul(g[1], a4), dy.mul(g[2], dy.add(dy.mul_nat(dy.mul(a1, a3), 2), dy.sq(a2)))),
                dy.add(dy.mul(g[3], dy.mul_nat(dy.mul(p2, a2), 3)), dy.mul(g[4], dy.sq(p2))))
    return J4((g[0], dy.mul(g[1], a1), c2, c3, c4))


def _j4_mul(p: J4, q: J4) -> J4:
    if _j4_const(p):
        return J4(tuple(dy.mul(p.c[0], b) for b in q.c))
    if _j4_const(q):
        return J4(tuple(dy.mul(a, q.c[0]) for a in p.c))
    out = []
    for k in range(5):
        acc = dy.mul(p.c[0], q.c[k])
        for i in range(1, k + 1):
            acc = dy.add(acc, dy.mul(p.c[i], q.c[k - i]))
        out.append(acc)
    return J4(tuple(out))


def _j4_sq(p: J4) -> J4:
    a0, a1, a2, a3, a4 = p.c
    two = lambda i: dy.mul_nat(i, 2)
    return J4((dy.sq(a0), two(dy.mul(a0, a1)), dy.add(two(dy.mul(a0, a2)), dy.sq(a1)),
               two(dy.add(dy.mul(a0, a3), dy.mul(a1, a2))),
               dy.add(two(dy.add(dy.mul(a0, a4), dy.mul(a1, a3))), dy.sq(a2))))


def _unary4(op: str, t: Ival) -> Optional[tuple]:
    """Enclosures of g^(k)(t)/k!, k = 0…4, over t (None where `jet4Ops` refuses)."""
    if op == "inv":
        if not dy.inv_ok(t):
            return None
        i = dy.inv(t)
        i2 = dy.sq(i)
        i4 = dy.sq(i2)
        return i, dy.neg(i2), dy.mul(i, i2), dy.neg(i4), dy.mul(i, i4)
    if op == "sqrt":
        s = dy.sqrt(t)
        if not (dy.pos(t) and dy.inv_ok(s)):
            return None
        r = dy.inv(s)
        r2 = dy.sq(r)
        r3 = dy.mul(r, r2)
        r5 = dy.mul(r3, r2)
        return (s, dy.div_nat(r, 2), dy.neg(dy.div_nat(r3, 8)), dy.div_nat(r5, 16),
                dy.neg(dy.div_nat(dy.mul_nat(dy.mul(r5, r2), 5), 128)))
    if op == "exp":
        e = dy.exp(t)
        return e, e, dy.div_nat(e, 2), dy.div_nat(e, 6), dy.div_nat(e, 24)
    if op == "tanh":
        th = dy.tanh(t)
        t2 = dy.sq(th)
        u = dy.sub(dy.ONE, t2)
        tu = dy.mul(th, u)
        return (th, u, dy.neg(tu), dy.div_nat(dy.mul(u, dy.sub(dy.mul_nat(t2, 3), dy.ONE)), 3),
                dy.div_nat(dy.mul(tu, dy.sub(TWO, dy.mul_nat(t2, 3))), 3))
    e = dy.mul(dy.ERF_C, dy.exp(dy.neg(dy.sq(t))))
    t2 = dy.sq(t)
    te = dy.mul(t, e)
    return (dy.erf(t), e, dy.neg(te), dy.div_nat(dy.mul(e, dy.sub(dy.mul_nat(t2, 2), dy.ONE)), 3),
            dy.div_nat(dy.mul(te, dy.sub(THREE, dy.mul_nat(t2, 2))), 6))


def _jet4_op(ins: tuple, a: list, box: list[Ival], x: Ival) -> Optional[J4]:
    op = ins[0]
    if op in ("rat", "pi", "param"):
        return J4((_ival_op(ins, a, box, x),) + Z4)
    if op == "var":
        return J4((x, dy.ONE) + Z4[1:])
    if op in ("add", "sub"):
        f = dy.add if op == "add" else dy.sub
        return J4(tuple(f(p, q) for p, q in zip(a[0].c, a[1].c)))
    if op == "mul":
        return _j4_mul(a[0], a[1])
    if op == "neg":
        return J4(tuple(dy.neg(p) for p in a[0].c))
    if op == "sq":
        return _j4_sq(a[0])
    g = _unary4(op, a[0].c[0])
    return None if g is None else _j4_comp(a[0], g)


def eval_jet4(prog: Program, box: list[Ival], x: Ival) -> Optional[list[J4]]:
    """`(jet4Ops box x).outs prog outs`."""
    return _run(_jet4_op, prog, box, x)


def _jxy_op(ins: tuple, a: list, box: list[Ival], xy: tuple) -> Optional[tuple]:
    """`jxyOps`: the 4-jets in x and in y (y = param len(box)) of one instruction (g-coefficients from the x-jet)."""
    x, y = xy
    op = ins[0]
    if op == "var":
        return J4((x, dy.ONE) + Z4[1:]), J4((x,) + Z4)
    if op == "param" and ins[1] == len(box):
        return J4((y,) + Z4), J4((y, dy.ONE) + Z4[1:])
    if op in UNARY and op not in ("neg", "sq"):
        g = _unary4(op, a[0][0].c[0])
        return None if g is None else (_j4_comp(a[0][0], g), _j4_comp(a[0][1], g))
    pair = [_jet4_op(ins, [p[k] for p in a], box, x) for k in (0, 1)]
    return tuple(pair)


def eval_jxy(prog: Program, box: list[Ival], x: Ival, y: Ival) -> Optional[list[tuple]]:
    """`(jxyOps box x y).outs prog outs`: per output its 4-jets in x and in y over the cell x × y."""
    return _run(_jxy_op, prog, box, (x, y))
