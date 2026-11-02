"""Bit-exact mirror of formal/.../Window/Check/{Program,Integrands}.lean: straight-line programs, their interval and
interval-jet evaluation, and the integrand programs (built here with common-subexpression sharing;
`python -m tools.order_one_cert.program` prints them as the Lean definitions of Integrands.lean)."""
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


def _sum3(b: Builder, terms: list[int]) -> int:
    return b.add(b.add(terms[0], terms[1]), terms[2])


def _d(b: Builder, u: int) -> int:
    return b.sub(b.rat(1), b.sq(b.tanh(u)))


def _pdf(b: Builder, x: int) -> int:
    return b.mul(b.inv(b.sqrt(b.mul(b.rat(2), b.pi()))), b.exp(b.neg(b.mul(b.sq(x), b.rat(Fraction(1, 2))))))


def _gj(b: Builder, j: int, mu: int, r: int) -> int:
    k, w = MIX_K[j], MIX_W[j]
    coef = b.mul(b.mul(b.rat(2 * w * k), b.inv(b.sqrt(b.pi()))), b.inv(b.sqrt(r)))
    return b.mul(coef, b.exp(b.neg(b.mul(b.mul(b.rat(k * k), b.sq(mu)), b.inv(r)))))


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
    s = _sum3(b, terms)
    return b.neg(s) if kind == "Mv" else s


def _inner(kind: str) -> list[tuple]:
    """The (β, s) integrands (params 0 = β, 1 = s) times the Gaussian density."""
    b = Builder()
    u = b.var()
    bb, s = b.param(0), b.param(1)
    t, d = b.tanh(u), _d(b, u)
    v = b.mul(b.mul(bb, b.sq(s)), b.sq(d))
    def v1():
        return b.mul(b.mul(b.mul(b.rat(2), bb), s), b.sq(d))
    f = {
        "cInt": lambda: b.mul(t, _mix(b, u, v, "M")),
        "qInt": lambda: _mix(b, u, v, "G"),
        "dInt": lambda: b.mul(d, _mix(b, u, v, "G")),
        "cInt'": lambda: b.mul(b.mul(t, _mix(b, u, v, "Mv")), v1()),
        "qInt'": lambda: b.neg(b.mul(_mix(b, u, v, "Gv"), v1())),
        "dInt'": lambda: b.mul(b.mul(d, _mix(b, u, v, "Gv")), v1()),
    }[kind]()
    b.mul(f, _pdf(b, u))
    return b.prog


def _q() -> list[tuple]:
    b = Builder()
    x = b.var()
    b.mul(b.sq(b.tanh(x)), _pdf(b, x))
    return b.prog


def _beta() -> list[tuple]:
    """d(√p z)² times the density (param 0 = p)."""
    b = Builder()
    x = b.var()
    b.mul(b.sq(_d(b, b.mul(b.sqrt(b.param(0)), x))), _pdf(b, x))
    return b.prog


def _outer() -> list[tuple]:
    """outerInt times the density (params s, p, c, dd, e)."""
    b = Builder()
    x = b.var()
    s, p, c, dd, e = (b.param(i) for i in range(5))
    h = b.mul(b.sqrt(p), x)
    dh = _d(b, h)
    jj = b.mul(s, b.add(c, dd))
    mu = b.mul(b.mul(c, b.inv(p)), h)
    v = b.add(e, b.mul(b.sq(jj), b.sq(dh)))
    f = b.add(b.mul(b.mul(jj, dh), _mix(b, mu, v, "G")), b.mul(b.mul(s, b.tanh(h)), _mix(b, mu, v, "M")))
    b.mul(f, _pdf(b, x))
    return b.prog


def _node_tanh() -> list[tuple]:
    """tanh x − φ̃ x."""
    b = Builder()
    x = b.var()
    phi = _sum3(b, [b.mul(b.rat(MIX_W[j]), b.erf(b.mul(b.rat(MIX_K[j]), x))) for j in range(3)])
    b.sub(b.tanh(x), phi)
    return b.prog


def _node_d() -> list[tuple]:
    """d x − d̃ x."""
    b = Builder()
    x = b.var()
    terms = []
    for j in range(3):
        k, w = MIX_K[j], MIX_W[j]
        coef = b.mul(b.rat(2 * w * k), b.inv(b.sqrt(b.pi())))
        terms.append(b.mul(coef, b.exp(b.neg(b.mul(b.rat(k * k), b.sq(x))))))
    b.sub(_d(b, x), _sum3(b, terms))
    return b.prog


# Lean name → (docstring, program); φ is the standard Gaussian density.
DEFS = {
    "qProg": ("tanh(x)² φ(x), the integrand of q.", _q()),
    "betaProg": ("d(√p x)² φ(x) (param p), the integrand of β at p = q.", _beta()),
    "cIntProg": ("`cInt` β s x · φ(x) (params β, s).", _inner("cInt")),
    "qIntProg": ("`qInt` β s x · φ(x) (params β, s).", _inner("qInt")),
    "dIntProg": ("`dInt` β s x · φ(x) (params β, s).", _inner("dInt")),
    "cInt'Prog": ("`cInt'` β s x · φ(x) (params β, s).", _inner("cInt'")),
    "qInt'Prog": ("`qInt'` β s x · φ(x) (params β, s).", _inner("qInt'")),
    "dInt'Prog": ("`dInt'` β s x · φ(x) (params β, s).", _inner("dInt'")),
    "outerProg": ("`outerInt` s p c dd e x · φ(x) (params s, p, c, dd, e).", _outer()),
    "nodeTanhProg": ("tanh x − φ̃ x.", _node_tanh()),
    "nodeDProg": ("d x − d̃ x.", _node_d()),
}
PROGRAMS = {name: prog for name, (_, prog) in DEFS.items()}


def show(ins: tuple) -> str:
    """One instruction in the text form of `showInstr` (program_diff.py's Lean side)."""
    if ins[0] == "rat":
        return f"rat {ins[1].numerator} {ins[1].denominator}"
    return " ".join(str(a) for a in ins)


def _lean_instr(ins: tuple) -> str:
    if ins[0] != "rat":
        return "." + " ".join(str(a) for a in ins)
    q = ins[1]
    return f".rat ({q.numerator} / {q.denominator})" if q.denominator != 1 else f".rat {q.numerator}"


def lean_def(name: str, doc: str, prog: list[tuple], width: int = 120) -> str:
    """The Lean definition of a program, wrapped at `width`."""
    lines, cur = [], f"def {name} : List Instr := ["
    items = [_lean_instr(i) for i in prog]
    for k, item in enumerate(items):
        piece = item + ("]" if k == len(items) - 1 else ",")
        if len(cur) + 1 + len(piece) > width:
            lines.append(cur)
            cur = "  " + piece
        else:
            cur += ("" if cur.endswith("[") else " ") + piece
    return f"/-- {doc} -/\n" + "\n".join(lines + [cur])


# ---- evaluation (mirrors `ivalOps`, `jetIOps`, `Ops.run`) ----

ZERO = Ival(0, 0)
ONE = Ival(1 << dy.P, 1 << dy.P)
HALF = dy.of_rat(Fraction(1, 2), Fraction(1, 2))
EIGHTH = dy.of_rat(Fraction(1, 8), Fraction(1, 8))
ERF_C = dy.mul(dy.of_rat(Fraction(2), Fraction(2)), dy.inv(dy.sqrt(dy.PI)))


def inv_ok(i: Ival) -> bool:
    return 0 < i.lo or i.hi < 0


def pos(i: Ival) -> bool:
    return 0 < i.lo


class IJ(NamedTuple):
    v: Ival
    d1: Ival
    d2: Ival


def _ival_op(ins: tuple, a: list, box: list[Ival], x: Ival) -> Optional[Ival]:
    op = ins[0]
    if op == "rat":
        return dy.of_rat(ins[1], ins[1])
    if op == "pi":
        return dy.PI
    if op == "param":
        return box[ins[1]] if ins[1] < len(box) else ZERO
    if op == "var":
        return x
    if op in BINARY:
        return {"add": dy.add, "sub": dy.sub, "mul": dy.mul}[op](a[0], a[1])
    if op == "inv":
        return dy.inv(a[0]) if inv_ok(a[0]) else None
    if op == "sqrt":
        return dy.sqrt(a[0]) if pos(a[0]) else None
    return {"neg": dy.neg, "sq": dy.sq, "exp": dy.exp, "tanh": dy.tanh, "erf": dy.erf}[op](a[0])


def _comp(a: IJ, g: Ival, g1: Ival, g2: Ival) -> IJ:
    return IJ(g, dy.mul(g1, a.d1), dy.add(dy.mul(g1, a.d2), dy.mul(g2, dy.sq(a.d1))))


def _jet_op(ins: tuple, a: list, box: list[Ival], x: Ival) -> Optional[IJ]:
    op = ins[0]
    if op in ("rat", "pi", "param"):
        return IJ(_ival_op(ins, a, box, x), ZERO, ZERO)
    if op == "var":
        return IJ(x, ONE, ZERO)
    if op in ("add", "sub"):
        f = dy.add if op == "add" else dy.sub
        return IJ(*(f(p, q) for p, q in zip(a[0], a[1])))
    if op == "mul":
        p, q = a
        return IJ(dy.mul(p.v, q.v), dy.add(dy.mul(p.v, q.d1), dy.mul(p.d1, q.v)),
                  dy.add(dy.add(dy.mul(p.v, q.d2), dy.mul(p.d1, q.d1)), dy.mul(p.d2, q.v)))
    p = a[0]
    if op == "neg":
        return IJ(dy.neg(p.v), dy.neg(p.d1), dy.neg(p.d2))
    if op == "sq":
        return IJ(dy.sq(p.v), dy.mul_nat(dy.mul(p.v, p.d1), 2),
                  dy.add(dy.mul_nat(dy.mul(p.v, p.d2), 2), dy.sq(p.d1)))
    if op == "inv":
        if not inv_ok(p.v):
            return None
        i = dy.inv(p.v)
        return _comp(p, i, dy.neg(dy.sq(i)), dy.mul(i, dy.sq(i)))
    if op == "sqrt":
        s = dy.sqrt(p.v)
        if not (pos(p.v) and inv_ok(s)):
            return None
        si = dy.inv(s)
        return _comp(p, s, dy.mul(HALF, si), dy.neg(dy.mul(EIGHTH, dy.mul(dy.inv(p.v), si))))
    if op == "exp":
        e = dy.exp(p.v)
        return _comp(p, e, e, dy.mul(e, HALF))
    if op == "tanh":
        t = dy.tanh(p.v)
        t1 = dy.sub(ONE, dy.sq(t))
        return _comp(p, t, t1, dy.neg(dy.mul(t, t1)))
    e1 = dy.mul(ERF_C, dy.exp(dy.neg(dy.sq(p.v))))
    return _comp(p, dy.erf(p.v), e1, dy.neg(dy.mul(p.v, e1)))


def _run(op, prog: list[tuple], box: list[Ival], x: Ival):
    slots: list = []
    for ins in prog:
        args = [slots[i] for i in ins[1:]] if ins[0] in UNARY + BINARY else []
        r = op(ins, args, box, x)
        if r is None:
            return None
        slots.append(r)
    return slots[-1] if slots else None


def eval_ival(prog: list[tuple], box: list[Ival], x: Ival) -> Optional[Ival]:
    """`(ivalOps box x).eval prog`."""
    return _run(_ival_op, prog, box, x)


def eval_jet(prog: list[tuple], box: list[Ival], x: Ival) -> Optional[IJ]:
    """`(jetIOps box x).eval prog`."""
    return _run(_jet_op, prog, box, x)


if __name__ == "__main__":
    print("\n\n".join(lean_def(name, doc, prog) for name, (doc, prog) in DEFS.items()))
