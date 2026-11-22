"""Staged certificate: AW (every stage one affine form of theta) and L (unresolved stages lifted to parameters)."""
import itertools, sys
from fractions import Fraction as Fr
import lexlp, witness
from witness import Omega, affine_witness, verify_witness
lp = lexlp.lp
LOG = []

def find(rows, n, shifts, om, prefix, disj, stage=None, lower_obj=None, chosen=None):
    chosen = dict(chosen or {})
    arms = [disj[d][a] for d, a in sorted(chosen.items())]
    sol = affine_witness(rows, n, shifts, om, prefix, arms, stage, lower_obj=lower_obj)
    if sol is None:
        return None
    x0, X = sol[0], sol[1]
    lam, eta = (sol[2], sol[3]) if stage is not None else (None, None)
    bad = verify_witness(rows, n, shifts, om, prefix, arms, x0, X, stage, lam, eta)
    if bad:
        LOG.append(("rationalised solution failed exact verification", bad[:2]))
        return None
    for d, alts in enumerate(disj):
        if d in chosen:
            continue
        ok = False
        for f, b in alts:
            form = {z: sum((c * X[z][i] for i, c in f.items()), Fr(0)) for z in om.keys}
            worst = om.exact_max(form, sum((c * x0[i] for i, c in f.items()), Fr(0)) - b)
            if worst is not None and worst <= 0:
                ok = True
                break
        if not ok:
            for a in range(len(alts)):
                r = find(rows, n, shifts, om, prefix, disj, stage, lower_obj, {**chosen, d: a})
                if r is not None:
                    return r
            return None
    return sol, chosen

def shifted_rows(rows, shifts, theta):
    return [(f, b + sum((s.get(r, 0) * theta[g] for g, s in shifts.items() if g in theta), Fr(0))) for r, (f, b) in enumerate(rows)]

SAMPLING = 'axis'

def staged(rows, n, order, disj, shifts, box, K, lift):
    """box: the FREE groups' intervals (the others sit at 0). Returns per stage ('affine'|'lifted', form) or None on failure."""
    om = Omega(box)
    prefix, out = {}, []
    centre = {g: (lo + hi) / 2 for g, (lo, hi) in box.items()}
    corners = [dict(zip(box, c)) for c in itertools.product(*[(lo, hi) for lo, hi in box.values()])][:64]
    axis = [{**centre, g: end} for g, (lo, hi) in box.items() for end in (lo, hi)]
    samples = [centre, {g: Fr(0) for g in box}] + (corners if SAMPLING == 'corners' else axis)
    sample_sol = [lexlp.lex_solve(shifted_rows(rows, shifts, th), n, order[:K]) for th in samples]
    for k in range(K):
        t = order[k]
        got = find(rows, n, shifts, om, prefix, disj, stage=(t, order[:k]))
        if got is not None:
            (x0, X, lam, eta), arms = got
            prefix[t] = (x0[t], {z: X[z][t] for z in om.keys if X[z][t]})
            out.append(("affine", prefix[t], lam, eta, arms))
            continue
        if not lift:
            return out + [None]
        # unresolved: w_t becomes a parameter with an envelope (dual upper bounds, witness lower bound)
        uppers = []
        for st, vals, duals, pt in sample_sol:
            if st != "optimal":
                continue
            lam = duals[k]
            eta = lexlp.etas(rows, order, duals[:k + 1])[k]
            const = sum((y * rows[r][1] for r, y in lam.items()), Fr(0))
            form = {("g", g): sum((y * s.get(r, 0) for r, y in lam.items()), Fr(0)) for g, s in shifts.items() if g in box}
            for j, e in eta.items():
                const += e * prefix[order[j]][0]
                for z, c in prefix[order[j]][1].items():
                    form[z] = form.get(z, Fr(0)) + e * c
            form = {z: c for z, c in form.items() if c}
            if (const, form) not in uppers:
                uppers.append((const, form))
        at = {("g", g): c for g, c in centre.items()}
        st, vals, _, _ = sample_sol[0]
        for j in range(k):
            if ("w", order[j]) in om.keys:
                at[("w", order[j])] = vals[j]
        got = find(rows, n, shifts, om, prefix, disj, lower_obj=(t, at))
        if got is None:
            return out + [None]
        (x0, X), arms = got
        lower = (x0[t], {z: X[z][t] for z in om.keys if X[z][t]})
        key = ("w", t)
        om.keys.append(key)
        for const, form in uppers:
            om.cons.append(({key: Fr(1), **{z: -c for z, c in form.items()}}, const))
        om.cons.append(({key: Fr(-1), **lower[1]}, -lower[0]))
        prefix[t] = (Fr(0), {key: Fr(1)})
        out.append(("lifted", uppers, lower, arms))
    return out

def show(form, names=None):
    const, cf = form
    return str(const) + "".join(f" {'+' if c > 0 else '-'} {abs(c)}*{z[1] if z[0] == 'g' else 'w[' + (names[z[1]] if names else str(z[1])) + ']'}"
                                for z, c in cf.items())
