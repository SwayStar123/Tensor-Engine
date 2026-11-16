"""Rate tests on the sweep (each can fail): prints n-scaled statistics with standard errors and PASS/FAIL lines."""
import json, glob, sys
import numpy as np

fails = 0


def load(act, tag):
    """Per width, all seeds pooled by pair count (each file is an i.i.d. pair-mean sample)."""
    files = {}
    for f in glob.glob(f"logs/raw/{act}_{tag}_*.json") + glob.glob(f"logs/raw/{act}_{tag}[0-9]_*.json"):
        d = json.load(open(f))
        files.setdefault(d["n"], []).append(d)
    rows = {}
    for n, ds in files.items():
        w = np.array([d["pairs"] for d in ds], float)
        out = dict(ds[0], pairs=int(w.sum()))
        for k, v in ds[0].items():
            if isinstance(v, list) and len(v) == 2 and k != "lim":
                m = sum(wi * np.array(d[k][0]) for wi, d in zip(w, ds)) / w.sum()
                se = np.sqrt(sum((wi * np.array(d[k][1])) ** 2 for wi, d in zip(w, ds))) / w.sum()
                out[k] = [m, se]
        rows[n] = out
    return dict(sorted(rows.items()))


def check(name, ok):
    global fails
    fails += not ok
    print(("PASS " if ok else "FAIL ") + name)


def fit(ns, y, se, powers):
    A = np.array([[n ** -p for p in powers] for n in ns]) / se[:, None]
    c, *_ = np.linalg.lstsq(A, y / se, rcond=None)
    chi2 = float(((A @ c - y / se) ** 2).sum())
    return c, chi2, len(ns) - len(powers)


for act in sys.argv[1:] or ["tanh", "silu"]:
    R = load(act, "F")
    if not R:
        continue
    ns = np.array(list(R), dtype=float)
    lim = R[ns[0]]["lim"]
    g = lambda k, i=0: np.array([R[int(n)][k][i] for n in ns])
    print(f"\n== {act}: b_inf={lim['b']:.6g} a_inf={lim['a']:.6g} |T_inf|^2={np.sum(np.square(lim['T'])):.4g}")
    print("n      pairs  n*E|T-Tinf|^2   n*E|T-Tans|^2   E|T|^4      n*E|Wodd|^2   n^2*E|Weven|^2  n*E|W-W0|      n*(Eb-binf)        n*(Ea-ainf)       n*E[r.W]")
    for n in ns:
        d = R[int(n)]
        print(f"{int(n):<6d} {d['pairs']:<6d} {n * d['dT2'][0]:.4g}±{n * d['dT2'][1]:.1g}  {n * d['dTans'][0]:.4g}  "
              f"{d['T4'][0]:.3g}  {n * d['Wodd2'][0]:.4g}±{n * d['Wodd2'][1]:.1g}  {n * n * d['Weven2'][0]:.4g}±{n * n * d['Weven2'][1]:.1g}  "
              f"{n * d['dW'][0]:.4g}±{n * d['dW'][1]:.1g}  {n * (d['b'][0] - lim['b']):.4g}±{n * d['b'][1]:.2g}  "
              f"{n * (d['a'][0] - lim['a']):.4g}±{n * d['a'][1]:.2g}  {n * d['nc'][0]:.4g}±{n * d['nc'][1]:.2g}")
    big = ns[ns >= 128]
    sel = lambda k, f=lambda n, v: n * v: np.array([f(n, R[int(n)][k][0]) for n in big])
    r = sel("dT2")
    check(f"{act} E: n*E|T_n-T_inf|^2 flat over n>=128 (max/min {r.max() / r.min():.2f} < 1.5)", r.max() / r.min() < 1.5)
    r = sel("dTans")
    check(f"{act} control: answer's kernel (no final-norm factor) does NOT converge (n*E|T-T_ans|^2 grows x{r[-1] / r[0]:.1f} > 4)", r[-1] / r[0] > 4)
    T4inf = np.sum(np.square(lim["T"])) ** 2
    r = sel("T4", lambda n, v: n * (v - T4inf))
    check(f"{act} M4: E|T_n|^4 -> |T_inf|^4 at O(1/n) (n*(E|T|^4-|T_inf|^4) = {np.round(r, 7)}, max/min < 1.5)",
          r.min() > 0 and r.max() / r.min() < 1.5)
    m = ns >= 64
    c, chi, dof = fit(ns[m], g("Wodd2")[m], g("Wodd2", 1)[m], [1, 2])
    print(f"   E|Wodd|^2 = c1/n + c2/n^2: c1={c[0]:.4g} c2={c[1]:.4g} chi2={chi:.1f}/{dof}")
    se1 = np.sqrt(np.linalg.inv((lambda A: A.T @ A)(np.array([[n ** -1, n ** -2] for n in ns[m]]) / g("Wodd2", 1)[m][:, None]))[0, 0])
    check(f"{act} M_W: R-odd part of W_n is Theta(n^-1/2): c1 > 5 se ({c[0] / se1:.0f} se) and fit chi2/dof < 3", c[0] > 5 * se1 and chi / dof < 3)
    r = sel("Weven2", lambda n, v: n * n * v)
    check(f"{act} R-even part of W_n is O(1/n) (n^2*E|Weven|^2 max/min {r.max() / r.min():.2f} < 2)", r.max() / r.min() < 2)
    r = sel("dW")
    check(f"{act} D: E|W_n-W_n^0| = O(1/n), not only D/sqrt(n) (n*E|W-W0| max/min {r.max() / r.min():.2f} < 1.5)", r.max() / r.min() < 1.5)
    for key in ("b", "a"):
        m = ns >= 32
        y, se = g(key)[m] - lim[key], g(key, 1)[m]
        c1, chi1, dof1 = fit(ns[m], y, se, [1, 2])
        ch, chih, dofh = fit(ns[m], y, se, [0.5, 1])
        print(f"   {key}: fit c1/n+c2/n^2: c1={c1[0]:.4g} c2={c1[1]:.4g} chi2={chi1:.1f}/{dof1}; "
              f"fit c/sqrt(n)+d/n: c={ch[0]:.3g} d={ch[1]:.3g} chi2={chih:.1f}/{dofh}")
        check(f"{act} {key}: E{key}_n - lim = c1/n + c2/n^2 fits (chi2/dof {chi1 / dof1:.2f} < 3)", chi1 / dof1 < 3)
    m = ns >= 64
    tb = np.array([np.linalg.norm(R[int(n)]["Tb"][0]) * n for n in ns[m]])
    print("   n*|E T_n - T_inf|:", np.round(tb, 5), "(se of a component ~", np.round([R[int(n)]["Tb"][1][1] * n for n in ns[m]], 5), ")")
noF = load("tanh", "noF")
if noF:
    print("\n== answer's own network (no final RMSNorm) against its recursion (9.2)-(9.5):")
    ns = np.array(list(noF))
    for n in ns:
        print(f"n={n}: n*E|T-T_ans|^2 = {n * noF[n]['dT2'][0]:.4g}±{n * noF[n]['dT2'][1]:.1g}")
    r = np.array([n * noF[n]["dT2"][0] for n in ns if n >= 64])
    check(f"answer's recursion is right for its own network (max/min {r.max() / r.min():.2f} < 1.5)", r.max() / r.min() < 1.5)
print("FAILS", fails)
