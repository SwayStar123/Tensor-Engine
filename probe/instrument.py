"""Throwaway measurement probes (branch cl-derive-scaling-probe, never merged)."""
import collections
import resource
import time
from functools import wraps

from tensor_engine import solve, rule_memo, lp, provenance

T = collections.Counter()      # inclusive seconds, outermost call only
N = collections.Counter()      # calls
_depth = collections.Counter()
RAYS = set()                   # distinct ray rate vectors evaluated (along_graph keys)
SOLVES = collections.Counter()


def timed(mod, name, label=None):
    label = label or name
    f = getattr(mod, name)

    @wraps(f)
    def run(*a, **k):
        N[label] += 1
        if _depth[label]:
            return f(*a, **k)
        _depth[label] += 1
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            T[label] += time.perf_counter() - t
            _depth[label] -= 1
    setattr(mod, name, run)


# ---- op-level redundancy in sweeps --------------------------------------------------------------------------------
SWEEP = [0]          # current _swept id (innermost)
PASS = [0]
VISIT = {}           # (pass, op id) -> [forward fingerprint, first delta fingerprint]
PREV_PASS = {}       # sweep id -> its previous pass's visits
LAST = {}            # (sweep id, kind, op id) -> fingerprint of its previous evaluation in this sweep
SEEN = set()         # fingerprints seen anywhere (by op identity)
SEEN_STRUCT = set()  # fingerprints keyed by op *content* position (graph-copy independent): name + kind
R = collections.Counter()   # evals, unchanged-in-sweep, seen-anywhere, seen-by-name
RT = collections.Counter()  # seconds in each class


def _base(ctx):
    """The evaluation context under a memo's recording view (reading through the view would mark it incomplete)."""
    return ctx.ctx if type(ctx).__name__ == "_View" else ctx


def _fp_dev(ctx):
    dev = getattr(_base(ctx), "deviations", None)
    if not dev:
        return ()
    cached = _DEV.get(id(dev))
    if cached is None or cached[0] is not dev:
        try:
            h = hash(frozenset((k, v) for k, v in dev.items()))
        except TypeError:
            h = id(dev)
        cached = _DEV[id(dev)] = (dev, h)
    return cached[1]


_DEV = {}


def _key_change(ch):
    try:
        return tuple(sorted(((str(c), v) for c, v in ch.items()), key=lambda x: x[0]))
    except Exception:
        return id(ch)


def _record(kind, op, fp, seconds, computed=True):
    R[kind, "evals"] += 1
    RT[kind, "evals"] += seconds
    if computed:
        R[kind, "computed"] += 1
        RT[kind, "computed"] += seconds
    k = (SWEEP[0], kind, id(op))
    last = LAST.get(k)
    if last is not None and last[1] == fp:
        tag = "unchanged_same_pass" if last[0] == PASS[0] else "unchanged_prev_pass"
        R[kind, tag] += 1
        RT[kind, tag] += seconds
        if computed:
            R[kind, tag + "_computed"] += 1
            RT[kind, tag + "_computed"] += seconds
    LAST[k] = (PASS[0], fp)
    if (id(op), fp) in SEEN:
        R[kind, "seen_same_op"] += 1
        RT[kind, "seen_same_op"] += seconds
    SEEN.add((id(op), fp))
    s = (op.kind, op.output.name, fp)
    if s in SEEN_STRUCT:
        R[kind, "seen_by_name"] += 1
        RT[kind, "seen_by_name"] += seconds
    SEEN_STRUCT.add(s)
    s = (op.kind, _DIGITS.sub("#", op.output.name), fp)
    if s in SEEN_SHAPE:
        R[kind, "seen_by_shape"] += 1
        RT[kind, "seen_by_shape"] += seconds
        if computed:
            R[kind, "seen_by_shape_computed"] += 1
            RT[kind, "seen_by_shape_computed"] += seconds
    SEEN_SHAPE.add(s)


import re
_DIGITS = re.compile(r"\d+")
SEEN_SHAPE = set()


def _hashable(x):
    try:
        hash(x)
        return x
    except TypeError:
        return repr(x)


def install_redundancy():
    swept = solve._swept
    counter = [0]

    @wraps(swept)
    def swept_(*a, **k):
        counter[0] += 1
        outer, SWEEP[0] = SWEEP[0], counter[0]
        try:
            return swept(*a, **k)
        finally:
            SWEEP[0] = outer
    solve._swept = swept_

    pr = solve._propagate

    @wraps(pr)
    def pr_(graph, *a, **k):
        PASS[0] += 1
        me = PASS[0]
        out = pr(graph, *a, **k)
        visits = {o: v for (p_, o), v in VISIT.items() if p_ == me}
        prev = PREV_PASS.get(SWEEP[0])
        if prev is not None:
            for o, v in visits.items():
                R["visit", "after_first_pass"] += 1
                if prev.get(o) == v:
                    R["visit", "unchanged_vs_prev_pass"] += 1
        PREV_PASS[SWEEP[0]] = visits
        for key in [key for key in VISIT if key[0] == me]:
            del VISIT[key]
        return out
    solve._propagate = pr_

    ef = solve._evaluated_forward

    @wraps(ef)
    def ef_(graph, op, fwd, scales, ctx, *rest):
        name = op.param.name if op.param else None
        fp = (tuple(fwd.get(t) for t in op.inputs), _hashable(scales.get(name)), _fp_dev(ctx), ctx.checking)
        t = time.perf_counter()
        out = ef(graph, op, fwd, scales, ctx, *rest)
        _record("forward", op, fp, time.perf_counter() - t)
        VISIT.setdefault((PASS[0], id(op)), [None, None])[0] = fp
        return out
    solve._evaluated_forward = ef_

    dt = rule_memo.delta_terms

    @wraps(dt)
    def dt_(compute, op, xs, change, live, frozen, ctx):
        from tensor_engine.rules import operands
        from tensor_engine.claims.core import shifting
        fp = (tuple(xs), tuple(_key_change(change.get(t, {})) for t in operands(op)), _hashable(live),
              _hashable(frozen), _fp_dev(ctx), getattr(_base(ctx), "checking", None), shifting())
        ran = []

        def counted(*args):
            ran.append(1)
            return compute(*args)
        t = time.perf_counter()
        out = dt(counted, op, xs, change, live, frozen, ctx)
        _record("delta_tagged" if fp[-1] else "delta", op, fp, time.perf_counter() - t, bool(ran))
        visit = VISIT.setdefault((PASS[0], id(op)), [None, None])
        if visit[1] is None and not fp[-1]:
            visit[1] = fp
        return out
    rule_memo.delta_terms = dt_


def install():
    for name in ("_couplings", "_sampled_readers", "_solve_axis", "_evaluated", "_swept", "_propagate", "_backward",
                 "explore", "atlas_envelope", "size_eps", "_derive", "_cone_family", "_components",
                 "_gradient_sampler", "along_graph", "_built"):
        if hasattr(solve, name):
            timed(solve, name)
    timed(provenance, "built_parts")
    timed(lp, "highs_status", "highs")
    solve.highs_status = lp.highs_status
    import os
    if not os.environ.get("PROBE_LIGHT"):       # the per-op fingerprints cost ~2x
        install_redundancy()
        install_typed()
    install_origin()
    sa = solve._solve_axis

    @wraps(sa)
    def sa_(rows, variables, order, axis, *a, **k):
        SOLVES["axis" if isinstance(axis, str) else f"ray{len([x for x in axis.values() if x])}"] += 1
        return sa(rows, variables, order, axis, *a, **k)
    solve._solve_axis = sa_
    ag = solve.along_graph

    @wraps(ag)
    def ag_(graph, rates):
        RAYS.add(tuple(sorted((k, v) for k, v in rates.items())))
        return ag(graph, rates)
    solve.along_graph = ag_


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def report():
    return {"time": {k: round(v, 2) for k, v in T.most_common()}, "calls": dict(N), "solves": dict(SOLVES),
            "distinct_rays": len(RAYS), "max_ray_dim": max((len([x for _, x in r if x]) for r in RAYS), default=0),
            "redundancy": {f"{a}/{b}": v for (a, b), v in R.items()},
            "redundancy_s": {f"{a}/{b}": round(v, 2) for (a, b), v in RT.items()},
            "origin": dict(ORIGIN), "origin_s": {k: round(v, 2) for k, v in ORIGIN_T.items()}}


ORIGIN = collections.Counter()
ORIGIN_T = collections.Counter()
_ORIGINS = ("_sampled_readers", "_gradient_sampler", "_components", "_couplings", "_float_held", "_verify_sampled_rules",
            "_at_returned_rules", "settle", "_derive_with", "_derive", "derive_for")


def install_origin():
    import sys
    ev = solve._evaluated

    @wraps(ev)
    def ev_(graph, *a, **k):
        f, where, extra = sys._getframe(1), "other", ""
        names = []
        while f is not None and len(names) < 40:
            names.append(f.f_code.co_name)
            f = f.f_back
        for n in names:
            if n in _ORIGINS:
                where = n
                break
        if where == "_couplings":
            extra = "/" + next((n for n in names if n in ("solve", "_components", "certified")), "?")
        t = time.perf_counter()
        try:
            return ev(graph, *a, **k)
        finally:
            ORIGIN[where + extra] += 1
            ORIGIN_T[where + extra] += time.perf_counter() - t
    solve._evaluated = ev_


def install_typed():
    td = rule_memo.typed_delta

    @wraps(td)
    def td_(typed, op, xs, change, live, frozen, ctx, zero_inits):
        from tensor_engine.claims.core import regimes_active, shifting, attribution
        from tensor_engine.exponents import maxes_hooked
        why = ("regimes" if regimes_active() else "shift" if shifting() else "attribution" if attribution() is not None
               else "maxes" if maxes_hooked() else "memo" if rule_memo._MEMO.get() is not None else "nomemo")
        t = time.perf_counter()
        try:
            return td(typed, op, xs, change, live, frozen, ctx, zero_inits)
        finally:
            R["typed_delta", why] += 1
            RT["typed_delta", why] += time.perf_counter() - t
    rule_memo.typed_delta = td_
    dt = rule_memo.delta_terms

    @wraps(dt)
    def dt2(compute, op, xs, change, live, frozen, ctx):
        from tensor_engine.claims.core import regimes_active, shifting
        why = "regimes" if regimes_active() else "shift" if shifting() else "other_or_memo"
        R["delta_mustrun", why] += 1
        return dt(compute, op, xs, change, live, frozen, ctx)
    rule_memo.delta_terms = dt2
