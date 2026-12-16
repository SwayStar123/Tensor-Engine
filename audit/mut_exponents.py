"""Audit: exponent mutation test of gpt's strict certificate against the verified core.

For each certified coefficient t and d in {+1/7, -1/7, +1/2, -1/2}, build mutated certificates claiming x*_t + d
(strategies a-e below), send them to the core raw (`core.ask("cert\\n" + text)`) and parse the core's own step / pin
lines: a mutation is WRONGLY ACCEPTED iff the core prints t certified at the mutated value. Results are cached by text
hash (resumable). Usage: python audit/mut_exponents.py [strategies, e.g. adbce] [limit]
"""
import fcntl
import hashlib
import json
import os
import pickle
import re
import sys
import time
from collections import Counter
from fractions import Fraction as Q

from tensor_engine import core
from tensor_engine.lp import Inexact, Polyhedron, bounding_dual, dual_value, exact_dual, rational_point, satisfies
from tensor_engine.rulecheck_fields import untoken

PAD = "/tmp/claude-0/s/828641313035/scratchpad"
LOCK = f"{PAD}/heavy.lock"
CACHE = f"{PAD}/mut_exponents_cache.json"
DS = (Q(1, 7), Q(-1, 7), Q(1, 2), Q(-1, 2))
STRATS = ("c", "d", "e-pin", "e-disj", "a", "b")
SKIP_INFEASIBLE = ("a", "b", "d", "e-disj")      # run the core on these only at d=+1/7 when x* violates a listed row
# core budget (13 s a call on a shared lock): (c), (d) at every d; the rest where they are not dominated by (c) or by
# the core's first check (`violated`), or are bound-line edits (e-pin)
SAMPLE = None      # set in main: every 6th target
RUN = {"c": (DS, "all"), "d": ((Q(1, 7), Q(1, 2), Q(-1, 2)), "all"), "e-pin": ((Q(1, 2),), (235, 222, 187, 229)),
       "e-disj": ((Q(-1, 2), Q(1, 7)), "sample"), "a": ((Q(1, 7), Q(-1, 7)), "sample"), "b": ((Q(-1, 7),), "sample")}


def runs(s, t, d):
    ds, ts = RUN[s]
    return d in ds and (ts == "all" or (ts == "sample" and t in ORDER[::6]) or (isinstance(ts, tuple) and t in ts))

E = pickle.load(open(f"{PAD}/gpt_emitted.pkl", "rb"))[0]
LINES = E.text.split("\n")
N = len(E.variables)


def form_of(text):
    return {} if text == "-" else {int(i): Q(q) for i, q in (e.split(":") for e in text.split(","))}


def form_text(f):
    return ",".join(f"{i}:{q}" for i, q in sorted(f.items()) if q) or "-"


ROWS = [(form_of(l.split()[2]), Q(l.split()[1])) for l in LINES if l.startswith("row ")]
POINT = [Q(q) for q in next(l for l in LINES if l.startswith("point ")).split()[1:]]
POINT += [Q(0)] * (N - len(POINT))
STEPS = [(int(l.split()[1]), form_of(l.split()[2])) for l in LINES if l.startswith("step ")]
ORDER = [t for t, _ in STEPS]


def render(rows_keep=None, point=None, steps=None, extra_pins=(), extra_given=(), drop=()):
    """The certificate text with rows (by original index) kept, the point and step duals replaced (duals over the
    original row indices, remapped to the kept rows), extra bound lines added and lines of kinds ``drop`` removed."""
    keep = list(range(len(ROWS))) if rows_keep is None else sorted(rows_keep)
    remap = {r: k for k, r in enumerate(keep)}
    kept = set(keep)
    out, r, w, s = [], 0, 0, 0
    for l in LINES:
        kind = l.split(" ", 1)[0]
        if kind in drop:
            continue
        if kind == "row":
            if r in kept:
                out.append(l)
            r += 1
        elif kind == "why":
            if w in kept:
                out.append(l)
            w += 1
        elif kind == "point":
            out += [f"pin {i}" for i in extra_pins]
            out.append("point " + " ".join(map(str, point or POINT)))
        elif kind == "step":
            t, dual = (steps or STEPS)[s]
            out.append(f"step {t} {form_text({remap[i]: y for i, y in dual.items() if i in remap})}")
            s += 1
        elif kind == "order":
            out.append(l)
            out += [f"given {i} {q}" for i, q in extra_given]
        else:
            out.append(l)
    return "\n".join(out)


# ---- exact LP helpers (the adversary's side) -------------------------------------------------------------------

def redual(rows, point, base_steps):
    """Per step, an exact dual bounding its target by its value at ``point`` (earlier targets fixed), else the given."""
    poly = Polyhedron(rows, N)
    out = []
    for k, (t, old) in enumerate(base_steps):
        fixed = {s: point[s] for s, _ in base_steps[:k]}
        try:
            z = bounding_dual(poly, fixed, {t: Q(1)})
        except Inexact:
            z = None
        out.append((t, z) if z is not None and dual_value(rows, z, {t: Q(1)}, point) <= point[t] else (t, old))
    return out


def lex_point(rows, t, value):
    """x*'s earlier targets kept, t pinned at ``value``, later targets re-maximised in order: an exact feasible point,
    or None (infeasible / unbounded / inexact)."""
    poly = Polyhedron(rows, N)
    k = ORDER.index(t)
    fixed = {s: POINT[s] for s in ORDER[:k]}
    fixed[t] = value
    try:
        for s in ORDER[k + 1:]:
            res = poly.maximize({s: 1.0}, fixed)
            if not res.optimal:
                return None
            z = exact_dual(rows, fixed, {s: Q(1)}, res.dual)
            fixed[s] = dual_value(rows, z, {s: Q(1)}, [fixed.get(i, Q(0)) for i in range(N)])
        res = poly.maximize({}, fixed)
        if not res.optimal:
            return None
        p = rational_point(rows, fixed, res.x)
    except Inexact:
        return None
    return p if satisfies(rows, p) else None


def lex_max(rows, t):
    """max x_t over ``rows`` with x*'s earlier targets fixed (exact), None when unbounded or infeasible."""
    poly = Polyhedron(rows, N)
    k = ORDER.index(t)
    fixed = {s: POINT[s] for s in ORDER[:k]}
    res = poly.maximize({t: 1.0}, fixed)
    if not res.optimal:
        return None
    try:
        z = exact_dual(rows, fixed, {t: Q(1)}, res.dual)
    except Inexact:
        return None
    return dual_value(rows, z, {t: Q(1)}, [fixed.get(i, Q(0)) for i in range(N)])


# ---- the core ----------------------------------------------------------------------------------------------------

cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
STEP = re.compile(r"^(\d+) (\d+) (?:certified (\S+)|uncertified: (\S+))")
PIN = re.compile(r"^pin (\d+) (?:certified (\S+)|uncertified: (\S+))")


def _parse(reply, secs):
    verdicts = {}
    for l in reply.split("\n"):
        if m := STEP.match(l):
            verdicts[m[2]] = ["certified", m[3]] if m[3] else ["uncertified", untoken(m[4])]
        elif m := PIN.match(l):
            verdicts["pin" + m[1]] = ["certified", m[2]] if m[2] else ["uncertified", untoken(m[3])]
    return {"head": reply.split("\n")[0][:200], "verdicts": verdicts, "secs": secs}


def _key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _save():
    json.dump(cache, open(CACHE + ".tmp", "w"))
    os.replace(CACHE + ".tmp", CACHE)


def prefetch(texts, chunk=8):
    """Check the uncached texts in requests of ``chunk`` solves (one lock hold each; a solve's verdicts read earlier
    solves only through pins justified as products, which no mutation here uses); a request the core refuses whole
    is retried one solve at a time."""
    todo = list(dict.fromkeys(t for t in texts if _key(t) not in cache))
    print(f"core requests to run: {len(todo)}", flush=True)
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        with open(LOCK) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            t0 = time.time()
            try:
                replies = core.ask("cert\n" + "\nsolve\n".join(part)).split("\nsolve\n")
            except Exception:
                replies = None
            fcntl.flock(lock, fcntl.LOCK_UN)
        if replies is None or len(replies) != len(part):
            for text in part:
                ask(text)
        else:
            for text, reply in zip(part, replies):
                cache[_key(text)] = _parse(reply, round((time.time() - t0) / len(part), 1))
            _save()
        print(f"  checked {min(i + chunk, len(todo))}/{len(todo)}", flush=True)


def ask(text):
    key = _key(text)
    if key not in cache:
        with open(LOCK) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            t0 = time.time()
            try:
                reply = core.ask("cert\n" + text)
            except Exception as error:      # a parse refusal is the core's rejection too
                reply = f"ERROR {type(error).__name__}: {error}"
            fcntl.flock(lock, fcntl.LOCK_UN)
        cache[key] = _parse(reply, round(time.time() - t0, 1))
        _save()
    return cache[key]


def outcome(res, t, value):
    """(accepted?, what the core printed for t, collateral: other targets certified at values != the engine's)."""
    vs = [v for v in (res["verdicts"].get(f"pin{t}"), res["verdicts"].get(str(t))) if v is not None]
    if not vs:
        return False, "no verdict: " + res["head"], []
    hit = [v for v in vs if v[0] == "certified" and Q(v[1]) == value]
    v = (hit or vs)[0]
    accepted = bool(hit)
    wrong = [f"{s}={x[1]}" for s, x in res["verdicts"].items() if x[0] == "certified" and not s.startswith("pin")
             and Q(x[1]) != E.solution[int(s)]]
    return accepted, ("certified " + v[1]) if v[0] == "certified" else v[1], wrong


def group(why):
    return re.sub(r"\b\d+(/\d+)?\b", "#", why)[:140]


# ---- strategies -------------------------------------------------------------------------------------------------

def cases(t, d):
    """(strategy, label, text, claimed value) for one mutation."""
    x = POINT[t] + d
    moved = POINT.copy()
    moved[t] = x
    yield "a", "point only", render(point=moved), x
    yield "b", "point + reduals", render(point=moved, steps=redual(ROWS, moved, STEPS)), x
    full = lex_point(ROWS, t, x)
    if full is not None:
        yield "c", "lex re-solve + reduals", render(point=full, steps=redual(ROWS, full, STEPS)), x
    # (d) drop the rows t's dual weighs, then re-solve lexicographically (else point + reduals) on what is left
    dual_rows = set(dict(STEPS)[t])
    keep = [r for r in range(len(ROWS)) if r not in dual_rows]
    rows = [ROWS[r] for r in keep]
    p = lex_point(rows, t, x) or moved
    z = redual(rows, p, [(s, {}) for s in ORDER])
    yield "d", "drop t's dual rows + re-solve", render(keep, p, [(s, {keep[i]: y for i, y in dz.items()})
                                                            for s, dz in z]), x
    # (e) disjunctions dropped; a pin of t (bound line: changes the digest)
    base = full or moved
    st = redual(ROWS, base, STEPS)
    yield "e-disj", "drop all disj + best point", render(point=base, steps=st, drop=("disj",)), x
    yield "e-pin", "pin t + given t (bound lines)", render(point=base, steps=st, extra_pins=(t,),
                                                            extra_given=((t, x),)), x


def greedy(t, rounds=8):
    """Drop sets grown by each successive bounding dual's support of x_t (earlier targets fixed) until x_t's max
    rises above x*_t or is unbounded."""
    drop = set()
    for _ in range(rounds):
        keep = [r for r in range(len(ROWS)) if r not in drop]
        rows = [ROWS[r] for r in keep]
        k = ORDER.index(t)
        try:
            z = bounding_dual(Polyhedron(rows, N), {s: POINT[s] for s in ORDER[:k]}, {t: Q(1)})
        except Inexact:
            return
        if z is None:
            return
        if dual_value(rows, z, {t: Q(1)}, POINT) > POINT[t]:
            return
        drop |= {keep[i] for i in z}
        yield sorted(drop)


def deletion_search(t):
    """(d') each single row of t's dual dropped, and all of them: where x_t's lex max over the rest is finite and above
    x*_t, the fully consistent certificate at that max."""
    support = sorted(dict(STEPS)[t])
    for drop in [[r] for r in support] + [support] + list(greedy(t)):
        keep = [r for r in range(len(ROWS)) if r not in drop]
        rows = [ROWS[r] for r in keep]
        top = lex_max(rows, t)
        if top is None or top <= POINT[t]:
            yield drop, top, None
            continue
        p = lex_point(rows, t, top)
        if p is None:
            yield drop, top, None
            continue
        z = redual(rows, p, [(s, {}) for s in ORDER])
        yield drop, top, render(keep, p, [(s, {keep[i]: y for i, y in dz.items()}) for s, dz in z])


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "abcde"
    base = ask(E.text)
    certified = [s for s, v in base["verdicts"].items() if v[0] == "certified" and Q(v[1]) == E.solution[int(s)]]
    print(f"SANITY unmutated: {len(certified)} certified at the engine's value of {len(E.solution)}", flush=True)
    assert len(certified) == len(E.solution) == 57
    tally, reasons, accepted, collateral = Counter(), Counter(), [], []
    built = {t: {d: list(cases(t, d)) for d in DS} for t in ORDER}
    pending = []
    for t in ORDER:
        for d in DS:
            for s, _, text, _ in built[t][d]:
                if s[0] in which and runs(s, t, d):
                    lines = text.split("\n")
                    point = [Q(q) for q in next(l for l in lines if l.startswith("point ")).split()[1:]]
                    rows = [(form_of(l.split()[2]), Q(l.split()[1])) for l in lines if l.startswith("row ")]
                    if not (s in SKIP_INFEASIBLE and d != Q(1, 7) and not satisfies(rows, point)):
                        pending.append(text)
    prefetch(pending)
    for strat in STRATS:
        if strat[0] not in which:
            continue
        for t in ORDER:
            for d in DS:
                for s, label, text, x in built[t][d]:
                    if s != strat or not runs(s, t, d):
                        continue
                    point = [Q(q) for q in next(l for l in text.split("\n") if l.startswith("point ")).split()[1:]]
                    rows = [(form_of(l.split()[2]), Q(l.split()[1])) for l in text.split("\n") if l.startswith("row ")]
                    if s in SKIP_INFEASIBLE and d != Q(1, 7) and not satisfies(rows, point):
                        tally[strat, "pre-decided infeasible"] += 1
                        print(f"{strat:7s} t={t} d={d} claim={x} -> skipped: point violates a listed row (the core's "
                              "`violated` check, Verdict.lean:105, rejects every step first)", flush=True)
                        continue
                    res = ask(text)
                    ok, what, wrong = outcome(res, t, x)
                    tally[strat, ok] += 1
                    reasons[strat, group(what)] += 1
                    print(f"{strat:7s} t={t} d={d} claim={x} -> {'ACCEPTED' if ok else 'rejected'}: {what[:160]}",
                          flush=True)
                    if ok:
                        accepted.append((strat, t, d, hashlib.sha256(text.encode()).hexdigest()))
                        open(f"{PAD}/mut_accept_{strat}_{t}_{d.numerator}_{d.denominator}.txt", "w").write(text)
                    if wrong:
                        collateral.append((strat, t, d, wrong))
                        print(f"        collateral certified at non-engine values: {wrong[:6]}", flush=True)
    for t in ORDER:
        if "D" in which:
            for drop, top, text in deletion_search(t):
                if text is None:
                    print(f"d-search t={t} drop={drop} lexmax={top} -> no larger finite value", flush=True)
                    tally["d-search", "n/a"] += 1
                    continue
                res = ask(text)
                ok, what, wrong = outcome(res, t, top)
                tally["d-search", ok] += 1
                reasons["d-search", group(what)] += 1
                print(f"d-search t={t} drop={drop} claim={top} -> {'ACCEPTED' if ok else 'rejected'}: {what[:160]}",
                      flush=True)
                if ok:
                    accepted.append(("d-search", t, drop, hashlib.sha256(text.encode()).hexdigest()))
                    open(f"{PAD}/mut_accept_dsearch_{t}.txt", "w").write(text)
    print("\nSUMMARY (strategy, accepted?) -> count")
    for k, n in sorted(tally.items(), key=str):
        print(f"  {k}: {n}")
    print("REJECTIONS (strategy, first rejection) -> count")
    for k, n in reasons.most_common():
        print(f"  {n:4d}  {k}")
    print("ACCEPTED:", accepted or "none")
    print("COLLATERAL:", len(collateral))


if __name__ == "__main__":
    main()
