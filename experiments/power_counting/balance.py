"""Exponents by greatest balance (an exact LP, no ordering), then a proof by evaluating the step at the point found."""
from fractions import Fraction as Q

from calculus import SIGNAL, Env, Sys, Undecided, V, join, single
from certificate import Unproved, climbs, gaps, inside
from lp import Form, Program, reduce, var

OPEN = ("open",)


class Conflict(ValueError):
    """Desiderata of one class that cannot all reach their own maximum: a trade-off, never silently resolved."""


class Stalled(Exception):
    """A search that spent the nodes it was given."""


def problem(E):
    """Rows (each <= 0), desiderata and ties of a forward pass: every term of a tensor at most its top, ideally at it.

    A tie holds the unknown that stands for a whole tensor at that tensor's largest term, and a scan's hypothesis at
    its least: each term at least the forms of the stream's start plus the sum of the step's slices on a stream that is
    its init part alone, and equal to one of them (not one of slope one in the term itself, which cannot hold it)."""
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
    for names, least in E.scans:
        for o, p in least.items():
            rows += [f - var(names[o]) for f in p]
            ties.append([f - var(names[o]) for f in p if f.t.get(names[o], 0) != 1])
            if not ties[-1]:
                raise Undecided(f"{names[o]}: no form below the hypothesis to close at")
    return rows, wants, ties


def ray(f):
    """A form's variable part up to a positive factor, its constant by the same factor, and the factor."""
    k = abs(max(f.t.items())[1])
    return tuple(sorted((v, a / k) for v, a in f.t.items())), f.c / k, k


def propagate(rows, groups):
    """The set after the steps that need no search, each one checked (``gaps``): its groups and face, and the
    groups still to search, reduced; None if it is empty.

    A group's only alternative is solved for. An alternative that a row keeps at or below another of its group is
    dropped: a maximum whose terms are known is evaluated, not branched on."""
    face, step, view = {}, {}, {g: dict(alts) for g, alts in groups.items()}

    def take(*proof):
        nonlocal groups, face
        (groups, face), = gaps(None, None, proof, rows, groups, face)

    while True:
        seen = set()
        for g, alts in list(view.items()):                          # brought up to date with the last step
            alts = {i: d for i, d in ((i, reduce(a, step)) for i, a in alts.items()) if d.t or not d.c}
            keys = frozenset(d.key() for d in alts.values())
            if (0, ()) in keys or keys in seen:                     # it holds everywhere, or wherever another does
                del view[g]
                continue
            seen.add(keys)
            first = {}
            for i, d in alts.items():
                if first.setdefault(d.key(), i) != i:
                    take("drop", g, i, first[d.key()], {}, OPEN)
            view[g] = {i: alts[i] for i in first.values()}
        g = next((g for g, alts in view.items() if len(alts) < 2), None)
        if g is not None:
            alts, before = view.pop(g), face
            if not alts:
                gaps(None, None, ("split", g, {}), rows, groups, face)
                return None
            take("split", g, dict.fromkeys(alts, OPEN))
            step = {v: e for v, e in face.items() if v not in before}
            continue
        tight, step, dropped = {}, {}, False
        for key, row in rows.items():
            row = reduce(row, face)
            part, c, k = ray(row) if row.t else (None, 0, 0)
            if row.t and (part not in tight or c > tight[part][0]):
                tight[part] = c, key, k

        def under(d):
            """The weight of the row that keeps the form d at or below zero, None if no single row does."""
            if not d.t:
                return None if d.c > 0 else {}
            part, c, k = ray(d)
            return {tight[part][1]: k / tight[part][2]} if part in tight and c <= tight[part][0] else None

        for g, alts in view.items():
            for i in list(alts):
                above = ((j, under(alts[i] - alts[j])) for j in alts if j != i)
                above = next(((j, weights) for j, weights in above if weights is not None), None)
                if above:
                    take("drop", g, i, *above, OPEN)
                    del alts[i]
                    dropped = True
        if not dropped:
            return groups, face, view


def within(rows, ors=()):
    """Where every row is <= 0 and each member of ``ors`` has an alternative at zero, for ``best``: None if empty.

    An alternative is a row too (never above zero), so the set is a union of faces of one polyhedron. One of its
    points is found here: every search starts from it."""
    rows = {f.key(): f for f in (*rows, *(a for alts in ors for a in alts))}
    whole = {g: dict(enumerate(alts)) for g, alts in enumerate(ors)}
    node = propagate(rows, whole)
    if node is None:
        return None
    program = Program({key: reduce(row, node[1]) for key, row in rows.items()})
    if program.empty is not None:
        gaps(Form(0), -1, ("bound", program.empty), rows, *node[:2])
        return None
    start = rows, whole, node, program, dict.fromkeys((v for row in rows.values() for v in row.t), Q(0))
    found = best(Form(0), start)
    return found and (*start, found[1])


def best(f, start, nodes=float("inf")):
    """Exact maximum of f over ``within``'s set: (value, point), "unbounded", or None if the set is empty; ``Stalled``
    past ``nodes`` nodes.

    Branch and bound over the alternatives, each node a face. Of a node's best points the one looked at brings the
    alternatives nearest zero, all at once, so few groups are left to branch on; a node is left with the
    alternatives its bound rested on, and one that rested on none of a branch skips the branch's other
    alternatives. None of it is trusted. A value's point is checked to be in the set (the one known from the start
    was, when it was found) and the search's proof that nothing there exceeds it is checked by ``gaps``, as is,
    with no point, its proof that the set is empty; "unbounded" is checked by a point and a ray (``climbs``)."""
    if start is None:
        return None
    rows, whole, (groups, face, live), program, zero, *known = start
    goal = reduce(f, face)
    top = (f.at(known[0]), known[0]) if known and f.t.keys() <= known[0].keys() else None

    def search(node, todo):
        """Raise ``top`` to the node's best: the alternatives held at zero that keep the node from beating it, and
        the proof that it does not."""
        nonlocal top, nodes
        nodes -= 1
        if nodes < 0:
            raise Stalled
        got = node.maximize(goal)
        if got != "unbounded" and top is not None and got <= top[0]:
            return node.reason(), ("bound", node.dual())
        spot = node.copy()
        if got != "unbounded":
            spot.keep()
        spot.maximize(sum((a for g in todo for a in live[g].values()), Form(0)))
        point = zero | spot.point()
        failed = [g for g in todo if all(a.at(point) != 0 for a in live[g].values())]
        if got == "unbounded":
            failed = failed or todo
        if not failed:
            point |= {v: e.at(point) for v, e in face.items()}
            if got != "unbounded":
                top = got, point
                return node.reason(), ("bound", node.dual())
            top, ray = got, zero | node.ray                         # the unknowns the face solved for move too
            return set(), ("climb", point, ray | {v: e.at(ray) - e.c for v, e in face.items()})
        split, reason, branches = min(failed, key=lambda g: len(live[g])), set(), {}
        rest = [g for g in todo if g != split]
        for i, a in sorted(live[split].items(), key=lambda item: -item[1].at(point)):     # the nearest zero first
            child = node.copy()
            if child.maximize(a) < 0:                               # it cannot be zero here
                reason |= child.reason()
                branches[i] = "cut", child.dual()
                continue
            held = child.fix(a)
            why, branches[i] = search(child, rest)
            if top == "unbounded" or held not in why:               # the branch was not what kept the node below
                return why, branches[i]
            reason |= why - {held}
        return reason, ("split", split, branches)

    proof = search(program.copy(), list(live))[1]
    if top == "unbounded":
        shown = climbs(f, *proof[1:], rows, whole)
    elif top is None:                                               # no point: 0 <= -1 over the set
        shown = not gaps(Form(0), -1, proof, rows, groups, face)
    else:
        attained = f.at(top[1]) == top[0] and (top[1] in known or inside(top[1], rows, whole))
        shown = attained and not gaps(f, top[0], proof, rows, groups, face)
    if not shown:
        raise Unproved(f"the search's answer for {f}")
    return top


def balance(rows, classes, ors=()):
    """Per class, every desideratum at the largest value the others still allow, all at once: (alternatives, loads).

    The result is a set (a union of faces of the stable polyhedron), so no evaluation order can change it."""
    ors, profile = list(ors), {}
    for name, wants in classes:
        new = [list(loads) for _, loads in wants]
        if within(rows, ors + new) is not None:                     # every load can be zero at once: the maximum
            profile.update({label: Q(0) for label, _ in wants})
            ors = ors + new
            continue
        new, start = [], within(rows, ors)
        for label, loads in wants:
            got = [(best(f, start)[0], f) for f in loads]
            profile[label] = max(v for v, _ in got)
            new.append([f - profile[label] for v, f in got if v == profile[label]])
        if within(rows, ors + new) is None:
            raise Conflict(f"{name}: these cannot all reach their own maximum: {[label for label, _ in wants]}")
        ors = ors + new
    return ors, profile


def pinned(f, start):
    """Whether a form takes one value over the set."""
    hi, lo = best(f, start), best(f * -1, start)
    return "unbounded" not in (hi, lo) and hi[0] == -lo[0]


def spans(rows, ors, names, nodes=64):
    """(min, max) of each unknown that takes more than one value over the balanced set, None where unbounded.

    The searches run in rounds, each within a number of nodes (``nodes`` at first) that grows when a round ends
    none of them; every bound found is a row, and every unknown found pinned an equality, for the rounds after it."""
    todo, ends = [(v, sign) for v in names for sign in (-1, 1)], {}
    while todo:
        start, late = within(rows, ors), []
        for v, sign in todo:
            try:
                got = best(var(v) * sign, start, nodes)
            except Stalled:
                late.append((v, sign))
                continue
            ends[v, sign] = None if got == "unbounded" else got[0] * sign
            if got != "unbounded":
                rows = rows + [(var(v) - ends[v, sign]) * sign]
                ors = ors + [[var(v) - ends[v, sign]]] * (ends.get((v, -sign)) == ends[v, sign])
        todo, nodes = late, nodes * (4 if len(late) == len(todo) else 1)
    found = {v: (ends[v, -1], ends[v, 1]) for v in names}
    return {v: span for v, span in found.items() if None in span or span[0] != span[1]}


def settle(rows, ors, polys):
    """Where the balance leaves the scales of the parameters' uses free, bring them as near order one as they can
    all be at once.

    The largest distance is made smallest, then the next: symmetric in the scales. A convention, not a claim;
    where even that leaves a choice, nothing more is settled and ``derive`` reports what is free."""
    start = within(rows, ors)
    loose = {var(f"scale:{i}"): p for i, p in enumerate(polys) if not all(pinned(f, start) for f in p)}
    ors, far, left = ors + [[f - scale for f in p] for scale, p in loose.items()], var("scale:far"), list(loose)
    while left:
        ends = [x for scale in left for x in (scale - far, scale * -1 - far)]
        least = -best(far * -1, within(rows + ends, ors))[0]
        rows = rows + [x for scale in left for x in (scale - least, scale * -1 - least)]
        start = within(rows, ors)
        ends = {scale: [sign * least for sign in (1, -1) if best(scale * -sign, start)[0] == -least]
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
    free, point = spans(rows, ors, names), within(rows, ors)[-1]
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
