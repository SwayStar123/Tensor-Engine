"""Referee fuzz of Thm 2.11: on random lex LPs (single leaf and unions), every stage L reports (affine or lifted)
is compared with exact lex solves on a grid of the box; envelope cuts are checked at the true stage values."""
import itertools, random, sys, time
from fractions import Fraction as Fr
import lexlp, staged
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 240

def random_lp(n=4, m=7, G=2, D=0):
    rows = [({i: Fr(random.randint(-2, 2)) for i in random.sample(range(n), random.randint(1, 3))}, Fr(random.randint(0, 4)))
            for _ in range(m)]
    rows = [(dict((i, c) for i, c in f.items() if c), b) for f, b in rows]
    rows = [r for r in rows if r[0]]
    core = len(rows)
    rows += [({i: Fr(s)}, Fr(6)) for i in range(n) for s in (1, -1)]
    shifts = {g: {r: Fr(random.choice([-2, -1, 1, 1, 2])) for r in random.sample(range(core), min(core, random.randint(1, 3)))} for g in range(G)}
    order = random.sample(range(n), random.randint(2, 4))
    disj = [[({i: Fr(random.randint(-2, 2)) for i in random.sample(range(n), 2)}, Fr(random.randint(-1, 3))) for _ in range(2)]
            for _ in range(D)]
    disj = [[(dict((i, c) for i, c in f.items() if c), b) for f, b in d] for d in disj]
    return rows, shifts, order, disj

def truth(rows, n, order, disj, shifts, theta):
    sr = staged.shifted_rows(rows, shifts, theta)
    best = None
    for arms in itertools.product(*disj) if disj else [()]:
        st, vals, _, _ = lexlp.lex_solve(sr + list(arms), n, order)
        if st == "optimal" and (best is None or vals > best):
            best = vals
        elif st not in ("optimal", "infeasible") and st != "Infeasible":
            return ("other", st)
    return best

def ev(form, theta, w):
    const, cf = form
    return const + sum((c * (theta[z[1]] if z[0] == "g" else w[z[1]]) for z, c in cf.items()), Fr(0))

t0 = time.time()
stats = dict(lps=0, stages_affine=0, stages_lifted=0, noW_affine_after_lift=0, const_after_lift=0, points=0, bad=0)
while time.time() - t0 < BUDGET:
    n = 4
    D = random.choice([0, 0, 1, 2])
    rows, shifts, order, disj = random_lp(n, D=D)
    box = {g: random.choice([(Fr(-1), Fr(1)), (Fr(0), Fr(1)), (Fr(-1, 2), Fr(1, 2))]) for g in shifts}
    try:
        out = staged.staged(rows, n, order, disj, shifts, box, len(order), True)
    except AssertionError:
        continue
    stats["lps"] += 1
    grid = [dict(zip(box, p)) for p in itertools.product(*[[lo, (3 * lo + hi) / 4, (lo + hi) / 2, (lo + 3 * hi) / 4, hi] for lo, hi in box.values()])]
    certified = [o for o in itertools.takewhile(lambda o: o is not None, out)]
    if not certified:
        continue
    lifted_seen = False
    for theta in grid:
        tv = truth(rows, n, order, disj, shifts, theta)
        stats["points"] += 1
        if tv is None or isinstance(tv, tuple):
            stats["bad"] += 1
            print("BAD: certified stage but world not finite", rows, shifts, order, disj, box, theta, tv)
            break
        w = {order[j]: tv[j] for j in range(len(order))}
        for k, o in enumerate(certified):
            if o[0] == "affine":
                if ev(o[1], theta, w) != tv[k]:
                    stats["bad"] += 1
                    print("BAD affine", k, rows, shifts, order, disj, box, theta, o[1], tv)
            else:
                for u in o[1]:
                    if tv[k] > ev(u, theta, w):
                        stats["bad"] += 1
                        print("BAD upper", k, rows, shifts, order, disj, box, theta, u, tv)
                if tv[k] < ev(o[2], theta, w):
                    stats["bad"] += 1
                    print("BAD lower", k, rows, shifts, order, disj, box, theta, o[2], tv)
    seen = False
    for o in certified:
        if o[0] == "lifted":
            seen = True
            stats["stages_lifted"] += 1
        else:
            stats["stages_affine"] += 1
            if seen and not any(z[0] == "w" for z in o[1][1]):
                stats["noW_affine_after_lift"] += 1
                if not o[1][1]:
                    stats["const_after_lift"] += 1
print(stats, "log", len(staged.LOG))
