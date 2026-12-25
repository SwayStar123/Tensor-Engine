"""Exponents by greatest balance (an exact LP, no ordering), then a proof by evaluating the step at the point found."""
from fractions import Fraction as Q

from calculus import Env, Sys, single
from lp import Form, maximize, var


class Conflict(ValueError):
    """Desiderata of one class that cannot all reach their own maximum: a trade-off, never silently resolved."""


def problem(E):
    """Rows (each <= 0) and desiderata of a forward pass: every term of a tensor at most its top, ideally at it."""
    owned = {X for _, X, own in E.sites if own}
    rows, wants = [], {"change": [], "init": []}
    for i, (why, X, own) in enumerate(E.sites):
        if own or X not in owned:
            top = Form(0) if own else var(f"top:{i}")
            for o, p in X.up.items():
                loads = tuple(f - top for f in p)
                rows += loads
                wants["init" if o is None else "change"].append((f"{i}:{why}[{o or 'init'}]", loads))
    return rows, wants


def best(f, rows, ors=()):
    """Exact maximum of f where every row <= 0 and each member of ``ors`` has an alternative equal to zero.

    Branch and bound over the alternatives: the value does not depend on the order anything is visited in."""
    top, stack = None, [([a for alts in ors if len(alts) == 1 for a in alts], frozenset())]
    while stack and top != "unbounded":
        fixed, done = stack.pop()
        got = maximize(f, rows, fixed)
        if got is None or (top is not None and got != "unbounded" and got[0] <= top[0]):
            continue
        point = (maximize(Form(0), rows, fixed) if got == "unbounded" else got)[1]
        rest = [i for i, alts in enumerate(ors) if len(alts) > 1 and i not in done]
        failed = [i for i in rest if all(a.at(point) != 0 for a in ors[i])] or (rest[:1] if got == "unbounded" else [])
        if failed:
            stack += [(fixed + [a], done | {failed[0]}) for a in ors[failed[0]]]
        else:
            top = got
    return top


def balance(rows, classes):
    """Per class, every desideratum at the largest value the others still allow, all at once: (alternatives, loads).

    The result is a set (a union of faces of the stable polyhedron), so no evaluation order can change it."""
    ors, profile = [], {}
    for name, wants in classes:
        new = []
        for label, loads in wants:
            got = [(best(f, rows, ors)[0], f) for f in loads]
            profile[label] = max(v for v, _ in got)
            new.append([f - profile[label] for v, f in got if v == profile[label]])
        if best(Form(0), rows, ors + new) is None:
            raise Conflict(f"{name}: these cannot all reach their own maximum: {[label for label, _ in wants]}")
        ors = ors + new
    return ors, profile


def span(f, rows, ors):
    """(min, max) of a form over the balanced set; None where unbounded."""
    hi, lo = best(f, rows, ors), best(f * -1, rows, ors)
    return (None if lo == "unbounded" else -lo[0]), (None if hi == "unbounded" else hi[0])


def settle(rows, ors, forms):
    """Set each form the balance leaves free to zero where the set allows it: a convention, not a claim."""
    for f in forms:
        lo, hi = span(f, rows, ors)
        if lo != hi and (lo is None or lo <= 0) and (hi is None or hi >= 0):
            ors = ors + [[f]]
    return ors


def derive(model, opt, dims):
    """Exponents of one training step: (state, loads, free); ``free`` is empty iff the balanced set is one point.

    The result is a proposal: ``check`` is the proof."""
    E = Env(dims)
    E.forward(model)
    rows, wants = problem(E)
    ors, profile = balance(rows, [("change", wants["change"]), ("init", wants["init"])])
    ors = settle(rows, ors, [single(E.first[name].up[None]) for name in sorted(E.first)])
    names = [f"{kind}:{name}" for name in E.params for kind in ("init", "d")]
    free = {v: s for v in names if (s := span(var(v), rows, ors))[0] != s[1]}
    point = best(Form(0), rows, ors)[1]
    state = {v: point.get(v, Q(0)) for v in names}
    E = Env(dims, at=state)
    loss = E.forward(model)
    grads = dict(zip(E.params, E.grad(loss, list(E.params.values()))))
    E.sys = Sys()                                                   # the optimizer: each update inverted at d
    for name, u in opt(E, {name: E.total(g) for name, g in grads.items()}).items():
        E.sys.tie(single(u.up[None]), Form(state[f"d:{name}"]), f"update {name}")
    for v in E.sys.piv:
        solved = E.sys.red(var(v))
        state[v] = solved.c
        if solved.t:
            free[v] = solved
    return state, profile, free


def check(model, opt, dims, state):
    """Evaluate one step at ``state``: stability at every step by upper bounds, attainment at the first by lower."""
    E = Env(dims, at=state, proving=True)
    loss = E.forward(model)
    grads = dict(zip(E.params, E.grad(loss, list(E.params.values()))))
    val = lambda p: single(p).c
    whole = opt(E, {name: E.total(g) for name, g in grads.items()})
    out = {"stable": True, "kept": {}, "onset": {}, "sites": [],
           "balanced": {(A.hp or B.hp): val(A.up[None]) == val(B.up[None]) for _, A, B in E.sums}}
    out["kept"] = {name: val(u.up[None]) <= state[f"d:{name}"] for name, u in whole.items()}
    out["kept"].update({name: val(X.up[None]) <= state[name] for name, X in E.fixed})
    first, pairing = opt(E, {name: E.init(g) for name, g in grads.items()}), {}
    for name, g in grads.items():
        u = first[name]
        out["onset"][name] = u.lo is not None and u.lo.c == state[f"d:{name}"]
        pairing[name] = E.mul(E.init(g), u, g.axes, "pairing").lo   # <gradient, update>: summands of one sign
    for why, X, own in E.sites:
        tops, cot = {o: val(p) for o, p in X.up.items()}, E.cot.get(X)
        top = Q(0) if own else max(tops.values())
        out["stable"] &= not own or top >= max(tops.values())
        for o, v in tops.items():
            if o is None:
                proved = X.lo is not None and X.lo.c == v and ", ".join(sorted(X.rests))
            elif cot is None or pairing[o] is None or not out["onset"][o] or not E.cut(E.params[o], X, loss):
                proved = False
            else:                                                   # duality gap: |pairing| <= |change| |cotangent|
                count = sum((min(X.kap[ax], cot.kap[ax]) for ax in X.axes), Q(0))
                proved = v + val(cot.up[None]) + count == pairing[o].c and "pairing"
            out["sites"].append((why, o or "init", v, v - top, proved))
    return out
