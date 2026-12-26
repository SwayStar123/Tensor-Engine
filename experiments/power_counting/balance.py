"""Exponents by greatest balance (an exact LP, no ordering), then a proof by evaluating the step at the point found."""
from fractions import Fraction as Q

from calculus import SIGNAL, Env, Sys, Undecided, V, closes, join, single
from lp import Form, eliminate, maximize, reduce, var


class Conflict(ValueError):
    """Desiderata of one class that cannot all reach their own maximum: a trade-off, never silently resolved."""


def problem(E):
    """Rows (each <= 0), desiderata and ties of a forward pass: every term of a tensor at most its top, ideally at it.

    A tie holds the unknown that stands for a whole tensor at that tensor's largest term, and a scan's hypothesis at
    its least closure: each term equal to one of its forms that is not the term itself plus a constant."""
    owned = {X for _, X, own in E.sites if own}
    ties = [[f - W for p in X.up.values() for f in p] for X, W in E.wholes.items()]
    rows, wants = [load for alts in ties for load in alts], {"change": [], "init": []}
    for i, (why, X, own) in enumerate(E.sites):
        if own or X not in owned:
            top = Form(0) if own else E.wholes.get(X) or var(f"top:{i}")
            for o, p in X.up.items():
                loads = tuple(f - top for f in p)
                rows += loads
                wants["init" if o is None else "change"].append((f"{i}:{why}[{o or 'init'}]", loads))
    for names, forms in E.scans:
        rows += closes(names, forms)
        for o, p in forms.items():
            ties.append([f - var(names[o]) for f in p if f.t.get(names[o], 0) != 1])
            if not ties[-1]:
                raise Undecided(f"{names[o]}: no form below the hypothesis to close at")
    return rows, wants, ties


def propagate(solved, groups):
    """Reduce each group of alternative equalities by ``solved``, taking every forced one: None if one cannot hold."""
    step = solved                                                   # groups are kept reduced by all but ``step``
    while True:
        live = {}
        for alts in groups:
            reduced = {a.key(): a for a in (reduce(a, step) for a in alts)}
            if (0, ()) in reduced:
                continue                                            # holds everywhere
            reduced = {key: a for key, a in reduced.items() if a.t}
            if not reduced:
                return None
            live[frozenset(reduced)] = list(reduced.values())
        forced = next((alts[0] for alts in live.values() if len(alts) == 1), None)
        if forced is None:
            return solved, list(live.values())
        before, groups = solved, live.values()
        solved = eliminate(solved, forced)
        step = {v: e for v, e in solved.items() if v not in before}


def best(f, rows, ors=()):
    """Exact maximum of f where every row <= 0 and each member of ``ors`` has an alternative equal to zero.

    Branch and bound over the alternatives: the value does not depend on the order anything is visited in."""
    top, stack = None, [(None, {}, ors)]
    while stack and top != "unbounded":
        bound, solved, groups = stack.pop()                         # bound: the parent's value, None if unbounded
        if top is not None and bound is not None and bound <= top[0]:
            continue
        node = propagate(solved, groups)
        if node is None:
            continue
        solved, groups = node
        here, goal = [reduce(row, solved) for row in rows], reduce(f, solved)
        got = maximize(goal, here)
        if got is None or (top is not None and got != "unbounded" and got[0] <= top[0]):
            continue
        found = (maximize(Form(0), here) if got == "unbounded" else got)[1]
        point = {v: found.get(v, Q(0)) for x in (f, *rows) for v in x.t}
        point.update({v: found.get(v, Q(0)) for alts in ors for a in alts for v in a.t})
        failed = [alts for alts in groups if all(a.at(point) != 0 for a in alts)]
        if got == "unbounded":
            failed = failed or groups
        if failed:
            split = min(failed, key=len)
            rest = [alts for alts in groups if alts is not split]
            value = None if got == "unbounded" else got[0]
            stack += [(value, eliminate(solved, a), rest) for a in split]
        elif got == "unbounded":
            top = got
        else:
            top = got[0], {**point, **{v: e.at(point) for v, e in solved.items()}}
    return top


def balance(rows, classes, ors=()):
    """Per class, every desideratum at the largest value the others still allow, all at once: (alternatives, loads).

    The result is a set (a union of faces of the stable polyhedron), so no evaluation order can change it."""
    ors, profile = list(ors), {}
    for name, wants in classes:
        new = [list(loads) for _, loads in wants]
        if best(Form(0), rows, ors + new) is not None:             # every load can be zero at once: the maximum
            profile.update({label: Q(0) for label, _ in wants})
            ors = ors + new
            continue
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


def pinned(f, rows, ors):
    lo, hi = span(f, rows, ors)
    return lo is not None and lo == hi


def settle(rows, ors, polys):
    """Where the balance leaves the scales of the parameters' uses free, bring them as near order one as they can
    all be at once.

    The largest distance is made smallest, then the next: symmetric in the scales. A convention, not a claim;
    where even that leaves a choice, nothing more is settled and ``derive`` reports what is free."""
    loose = {var(f"scale:{i}"): p for i, p in enumerate(polys) if not all(pinned(f, rows, ors) for f in p)}
    rows = rows + [f - scale for scale, p in loose.items() for f in p]
    ors, far, left = ors + [[f - scale for f in p] for scale, p in loose.items()], var("scale:far"), list(loose)
    while left:
        least = -best(far * -1, rows + [x for scale in left for x in (scale - far, scale * -1 - far)], ors)[0]
        rows = rows + [x for scale in left for x in (scale - least, scale * -1 - least)]
        ends = {scale: [sign * least for sign in (1, -1) if best(scale * -sign, rows, ors)[0] == -least]
                for scale in left}                                  # the scales that cannot come nearer
        rows = rows + [x for scale, end in ends.items() for at in end for x in (scale - at, (scale - at) * -1)]
        left = [scale for scale in left if not ends[scale]] if any(ends.values()) else []
    return rows, ors


def tune(model, opt, dims, state, late):
    """The optimizer's hyperparameters, each update inverted at d: from the first step's gradient, or from the
    largest one for the parameters in ``late`` and for those with no gradient at the first step."""
    E = Env(dims, at=state)
    grads = E.grad(E.forward(model))
    E.sys = Sys()
    part = {name: E.total(g) if name in late or None not in g.up else E.init(g) for name, g in grads.items()}
    for name, u in opt(E, part).items():
        E.sys.tie(single(u.up[None]), Form(state[f"d:{name}"]), f"update {name}")
    return {v: E.sys.red(var(v)) for v in sorted({*E.sys.piv, *(w for f in E.sys.piv.values() for w in f.t)})}


def derive(model, opt, dims):
    """Exponents of one training step: (state, loads, free); ``free`` is empty iff the balanced set is one point.

    The optimizer is sized at the first step wherever no later step then exceeds the update, else at the largest
    gradient. The result is a proposal: ``check`` is the proof."""
    E = Env(dims)
    E.forward(model)
    rows, wants, ties = problem(E)
    ors, profile = balance(rows, [("change", wants["change"]), ("init", wants["init"])], ties)
    rows, ors = settle(rows, ors, [join(*X.up.values()) for X in E.uses])
    names = E.unknowns
    free = {v: span(var(v), rows, ors) for v in names if not pinned(var(v), rows, ors)}
    point = best(Form(0), rows, ors)[1]
    state, late = {v: point.get(v, Q(0)) for v in names}, set()
    while True:
        solved = tune(model, opt, dims, state, late)
        trial = {**state, **{v: f.c for v, f in solved.items()}}
        over = {name for name, ok in check(model, opt, dims, trial)["kept"].items() if not ok}
        if over and over <= late:
            raise Undecided(f"no size of the optimizer keeps the steps of {sorted(over)} within their change")
        if not over:
            return trial, profile, {**free, **{v: f for v, f in solved.items() if f.t}}
        late |= over


def check(model, opt, dims, state):
    """Evaluate the step at ``state``: upper bounds give every step, lower bounds and the pairing give the first.

    ``kept``: no step's update exceeds d. ``onset``: the first step's update reaches d. ``balanced``: a balance
    inside the optimizer holds at the largest gradient or at the first step's. ``maximal``: True when the first step
    is proved to change by order one a site read at order one, False when the parameter's change stays below order
    one at every such site (or there is none), None when its bound reaches order one there and no proof says the
    step does.

    A change term is proved when (its upper bound) x (the cotangent's) equals the exactly known <gradient, update>:
    then neither bound can be slack. This is to first order in the update, and exact at a parameter's first use."""
    state = {name: Q(x) for name, x in state.items()}
    E = Env(dims, at=state, proving=True)
    loss = E.forward(model)
    grads, val = E.grad(loss), lambda p: single(p).c

    def held(since):
        """Per key, whether every balance recorded from there on holds (one key may stand in several sums)."""
        holds = {}
        for key, p, q in E.balances[since:]:
            holds[key] = holds.get(key, True) and val(p) == val(q)
        return holds

    whole = opt(E, {name: E.total(g) for name, g in grads.items()})
    out = {"sites": [], "onset": dict.fromkeys(grads, False),
           "kept": {name: val(u.up[None]) <= state[f"d:{name}"] for name, u in whole.items()}}
    largest, pairing, mark = held(0), {}, len(E.balances)
    start, E.first = {name: E.init(g) for name, g in grads.items() if None in g.up}, True     # the first step
    for name, u in opt(E, start).items():
        out["onset"][name] = u.lo is not None and u.lo.c == state[f"d:{name}"]
        pairing[name] = E.mul(E.init(grads[name]), u, grads[name].axes, "pairing")   # summands of one sign
    first = held(mark)                                              # the balances at the first step's gradient
    out["balanced"] = {key: ok or first.get(key, False) for key, ok in largest.items()}
    out["stable"] = all(val(p) <= 0 for _, X, own in E.sites if own for p in X.up.values())
    for why, X, own in E.sites:
        tops, cot = {o: val(p) for o, p in X.up.items()}, E.cot.get(X)
        top = Q(0) if own else max(tops.values())
        for o, v in tops.items():
            proved = False
            if o is None:
                proved = X.lo is not None and X.lo.c == v and X.rests
            elif out["stable"] and out["onset"][o] and pairing[o].lo is not None and cot is not None \
                    and E.cut(E.params[o], X, loss):
                gap = v + val(cot.up[None]) + E.size(X.axes) - pairing[o].lo.c
                proved = gap == 0 and pairing[o].rests | {"pairing"}
            out["sites"].append([why, o or "init", v, v - top, proved, X])
    found = {}                                                      # the same pairing, from a signal at a small cut
    for at, Z, _ in E.sites:
        names = {site[1] for site in out["sites"] if not site[4] and site[1] in grads}
        names = {name for name in names if E.cut(E.params[name], Z, loss)}
        if names and out["stable"] and not E.size(Z.axes) and Z in E.cot:
            size = Form(max(val(p) for p in E.cot[Z].up.values()))
            cot = E.back(Z, V(Z.axes, {None: (size,)}, size, cap=size, rests=frozenset({"signal"}),
                              deps=frozenset({(SIGNAL, None, None)})))
            seeded = {name: E.init(cot[E.params[name]]) for name in names if None in cot[E.params[name]].up}
            steps = opt(E, start | seeded) if seeded else {}        # an optimizer may read every gradient
            for name in seeded:
                pair = E.mul(seeded[name], steps[name], seeded[name].axes, "pairing")
                for i, (_, term, v, _, proved, X) in enumerate(out["sites"]):
                    if term == name and not proved and pair.lo is not None and E.cut(E.params[name], X, Z) \
                            and v + val(cot[X].up[None]) + E.size(X.axes) == pair.lo.c:
                        found.setdefault(i, []).append((sorted(pair.rests | {"pairing"}), at))
    for i, proofs in found.items():
        out["sites"][i][4] = frozenset(min(proofs)[0])
        E.premises.add(("signal", min(proofs)[1]))
    read = {X for _, X, own in E.sites if own}                      # the sites read at order one
    reach = {name: [bool(proved) for _, term, v, _, proved, X in out["sites"] if term == name and X in read and v >= 0]
             for name in grads}
    out["maximal"] = {name: (out["onset"][name] and any(hits) or None) if hits else False
                      for name, hits in reach.items()}
    out["sites"] = [tuple(site[:5]) for site in out["sites"]]
    out["premises"] = sorted(E.premises)
    return out
