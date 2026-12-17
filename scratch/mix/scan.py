"""Mixed-time binding rows: per derivation, (a) the engine's own switch (`solve._grown_starts_off`: streams whose start
outgrows its init, NOT read at its change), (b) certificate binding rows of post-init coefficients (mu, alpha) that read
a quantity after the update (mu / D* / S* / F of a tensor zero at init) together with an init-time requirement
(why contains 'at init'), (c) generic: binding rows of mu/alpha steps holding F[t] for a tensor t nonzero at init whose
training-state order max(init, steady change) exceeds its init order on that certificate's ray, (d) the coefficient
diff when the switched-off streams are read at their change (grown_starts=switched)."""
import sys, json, time, traceback, re
from dataclasses import replace
from fractions import Fraction

def leaves(n):
    if n.leaf is not None: yield n.leaf
    for c in n.children: yield from leaves(c)

def rates_of(label):
    return {label: Fraction(1)} if isinstance(label, str) else dict(label)

def at(scale, rates):
    try:
        return scale.at(rates)
    except Exception:
        return None

def analyse(d, opt, a, rederive):
    from tensor_engine.onset import init_forward, orders
    out = {}
    switched = [list(s.at) for s in d.stated if s.name == "streams not read at their start's change"]
    readc = [list(s.at) for s in d.stated if s.name == "streams read at their start's change"]
    out["switched_off"] = switched
    out["read_at_change"] = readc
    try:
        init = init_forward(d)
    except Exception as e:
        init = None; out["init_err"] = str(e)[:200]
    try:
        o = orders(d, opt)
        steady = o.steady["delta"]
        out["fixed_point"] = o.fixed_point()
    except Exception as e:
        o = steady = None; out["orders_err"] = f"{type(e).__name__}: {str(e)[:200]}"
    after = re.compile(r"^(mu|D\w*|S\w*)\[")
    mixed, generic = [], []
    for c in d.certificates:
        sel = ([l for l in leaves(c.tree) if c.result is not None and l.point == c.result] if hasattr(c, "tree")
               else [c])
        if not sel:
            continue
        l = sel[0]
        rates = rates_of(c.label)
        for target, dual in l.steps:
            tname = c.names[target] if 0 <= target < len(c.names) else str(target)
            if not tname.startswith(("mu[", "alpha[")):
                continue
            for r, m in dual.items():
                if r >= len(l.rows) or not m:
                    continue
                vars_ = [l.names[k] for k, v in l.rows[r][0].items() if v]
                why = l.whys[r]
                post = [v for v in vars_ if after.match(v) or (v.startswith("F[") and init is not None
                                                                and init.get(v[2:-1], 0) is None)]
                if "at init" in why and post:
                    mixed.append((str(c.label), tname, why))
                if init is not None and steady is not None and post:
                    for v in vars_:
                        if not v.startswith("F["):
                            continue
                        t = v[2:-1]
                        i0, ch = init.get(t), steady.get(t)
                        if i0 is None or ch is None:
                            continue
                        e0, e1 = at(i0, rates), at(ch, rates)
                        if e0 is not None and e1 is not None and e1 > e0:
                            generic.append((str(c.label), tname, why, t, str(e0), str(e1)))
    out["init_row_mixed"] = sorted(set(mixed))
    out["F_init_moving"] = sorted(set(generic))
    if switched and rederive is not None:
        streams = tuple(sorted({s for g in switched for s in g}))
        try:
            d2 = rederive(replace(a, grown_starts=streams))
            diff = []
            for p, r in d.params.items():
                r2 = d2.params.get(p)
                for q in ("sigma", "mu", "grad", "grad_peak"):
                    x, y = getattr(r, q), getattr(r2, q) if r2 else None
                    if str(x) != str(y):
                        diff.append((p, q, str(x), str(y)))
            for f in set(d.evaluated_factors) | set(d2.evaluated_factors):
                if str(d.evaluated_factors.get(f)) != str(d2.evaluated_factors.get(f)):
                    diff.append((f, "factor", str(d.evaluated_factors.get(f)), str(d2.evaluated_factors.get(f))))
            out["diff_read_at_change"] = diff
            out["read_at_change_issues"] = list(d2.issues)[:3]
        except Exception as e:
            out["rederive_err"] = f"{type(e).__name__}: {str(e)[:300]}"
    return out

if __name__ == "__main__":
    from tensor_engine import derive_for
    from tests.derivation_grid import derivation_cases
    lo, hi = int(sys.argv[1]), int(sys.argv[2])
    for i, (label, make, opt, a, _) in enumerate(derivation_cases()):
        if not lo <= i < hi:
            continue
        t0 = time.time()
        rec = {"i": i, "label": label}
        try:
            g = make()
            d = derive_for(g, opt, a)
            rec.update(analyse(d, opt, a, lambda a2: derive_for(make(), opt, a2)))
        except Exception as e:
            rec["err"] = f"{type(e).__name__}: {str(e)[:300]}"
        rec["s"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)
