"""Independent check of T2b Thm 2.2: random 2-quantity sum systems with coherent (P) and unsigned (U) terms.
For each system: sigma*_P, sigma*_all (pair LP, scipy); least envelope (s_bar, w) per exempt set Z0; (D) by the
minimax LP over the box vertices, (G1), (G0). Certified systems are simulated (ODE, log variables) with adversarial
U coefficients (-c+ sgn x, +c+, c+ sin t) and the slope of ln T vs ln n is compared with sigma*_P; we also record
min_t x_i(t)/x_i(0) (Thm 2.2 step 3 predicts >= 1 - O(eta)). Seed 4522."""
import itertools, math, random, sys
import numpy as np
from scipy.optimize import linprog
from scipy.integrate import solve_ivp

rng = random.Random(4522)
N = 2
CP = 2.0


def pair_lp(pairs, d):
    c = np.zeros(N + 1); c[-1] = -1
    Aub, bub = [], []
    for (i, A, e) in pairs:
        Aub.append([-(A[j] - (j == i)) for j in range(N)] + [1]); bub.append(e)
    r = linprog(c, A_ub=Aub, b_ub=bub, bounds=[(0, dj) for dj in d] + [(None, None)])
    return -r.fun


def least_envelope(pairs, d, s, Z0):
    """min sum w s.t. w in [-d, 0], w_i <= -1e-6 and s + A.w - e <= w_i for i not in Z0; w_i = 0 for i in Z0."""
    Aub, bub, bounds = [], [], []
    for j in range(N):
        bounds.append((0, 0) if j in Z0 else (-d[j], -1e-6))
    for (i, A, e) in pairs:
        if i in Z0:
            continue
        Aub.append([A[j] - (j == i) for j in range(N)]); bub.append(e - s)
    r = linprog(np.ones(N), A_ub=Aub or None, b_ub=bub or None, bounds=bounds)
    return list(r.x) if r.status == 0 else None


def gamma_D(Pi, Ap, ep, d, w):
    verts = list(itertools.product(*[(-d[j], w[j]) for j in range(N)]))
    M = len(Pi)
    c = np.zeros(M + 1); c[-1] = -1
    Aub, bub = [], []
    for v in verts:
        Aub.append([-(sum((A[j] - Ap[j]) * v[j] for j in range(N)) - e + ep) for (A, e) in Pi] + [1]); bub.append(0)
    r = linprog(c, A_ub=Aub, b_ub=bub, A_eq=[[1] * M + [0]], b_eq=[1], bounds=[(0, None)] * M + [(None, None)])
    return -r.fun


def certify(P, U, d):
    sP = pair_lp(P, d)
    for s in [sP + 0.05, sP + 0.2, sP + 0.5]:
        for Z0 in [(), (0,), (1,), (0, 1)]:
            w = least_envelope(P + U, d, s, Z0)
            if w is None:
                continue
            ok = True
            for (i, Ap, ep) in U:
                Pi = [(A, e) for (k, A, e) in P if k == i]
                gD = gamma_D(Pi, Ap, ep, d, w) if Pi else -1
                g1 = (ep - s - sum((Ap[j] - (j == i)) * w[j] for j in range(N))) if Ap[i] >= 1 else -1
                g0 = ep - s - d[i] - sum(Ap[j] * w[j] for j in range(N))
                if max(gD, g1, g0) <= 1e-9:
                    ok = False
                    break
            if ok:
                return sP, s, w
    return sP, None, None


def simulate(P, U, d, cP, mode, n):
    x0 = [0.5 + 0.5 * rng.random() for _ in range(N)]
    u0 = [math.log(x0[j]) - d[j] * math.log(n) for j in range(N)]

    def rhs(t, u):
        x = np.exp(np.minimum(u, 5.0))
        du = np.zeros(N)
        for k, (i, A, e) in enumerate(P):
            du[i] += cP[k] * n ** -e * np.prod([x[j] ** A[j] for j in range(N)]) / x[i]
        for (i, A, e) in U:
            c = {"neg": -CP, "pos": CP, "osc": CP * math.sin(5 * math.log1p(t))}[mode]
            du[i] += c * n ** -e * np.prod([x[j] ** A[j] for j in range(N)]) / x[i]
        return du

    ev = lambda t, u: max(u) - math.log(0.5)
    ev.terminal = True
    low = lambda t, u: min(u[j] - u0[j] for j in range(N)) + 3.0
    low.terminal = True
    s = solve_ivp(rhs, [0, 1e30], u0, method="LSODA", events=[ev, low], rtol=1e-8, atol=1e-10)
    if s.t_events[1].size:
        return None, None
    T = s.t_events[0][0] if s.t_events[0].size else math.inf
    mn = min(np.min(s.y[j] - u0[j]) for j in range(N))
    return T, math.exp(mn)


vals = [0, 0.5, 1, 2]
done = bad = cert = 0
worst = []
while done < int(sys.argv[1]) if len(sys.argv) > 1 else done < 40:
    d = [rng.choice([0.5, 1, 2, 3]) for _ in range(N)]
    P, U = [], []
    for i in range(N):
        for _ in range(rng.choice([1, 2])):
            P.append((i, [rng.choice(vals) for _ in range(N)], rng.choice(vals)))
    i = rng.randrange(N)
    U.append((i, [rng.choice(vals) for _ in range(N)], rng.choice(vals)))
    sP, sbar, w = certify(P, U, d)
    if sbar is None or sP > 2.5 or sP < 0.25:
        continue
    sall = pair_lp(P + U, d)
    cert += 1
    cP = [rng.uniform(0.5, 2) for _ in P]
    res = {}
    for mode in ["neg", "pos", "osc"]:
        Ts = []
        for n in [1e3, 1e7]:
            T, mn = simulate(P, U, d, cP, mode, n)
            Ts.append((T, mn))
        res[mode] = Ts
    slopes = {m: (math.log(r[1][0] / r[0][0]) / math.log(1e4) if r[0][0] and r[1][0] and math.isfinite(r[1][0]) else float('nan')) for m, r in res.items()}
    mins = min(t[1] for r in res.values() for t in r if t[1] is not None)
    flag = abs(sP - sall) > 1e-7 or any(not (sP - 0.08 <= v <= sP + 0.2) for v in slopes.values()) or mins < 0.5
    bad += flag
    done += 1
    worst.append(max(abs(v - sP - 0.09) for v in slopes.values()))
    print(f"[{done}] d={d} P={P} U={U} sP={sP:.3f} sall={sall:.3f} sbar={sbar:.2f} w={[round(v,3) for v in w]} "
          f"slopes={ {k: round(v,3) for k,v in slopes.items()} } min x/x0={mins:.3f} {'FLAG' if flag else ''}", flush=True)
print(f"certified systems simulated: {done}; flagged: {bad}")
