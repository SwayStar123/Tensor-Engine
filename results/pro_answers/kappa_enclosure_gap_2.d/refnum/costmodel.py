"""Task 4: radius recursion of pattern (15, 0) as a function of the kernel sample size N and of the tube rule, with the
centres, kernel variances and Z means of a saved run (state_<mode>_l*.pt, run_state_<mode>.pt) held fixed.

Model (NUMERICAL, stated): r_l(N) = Maurer-Pontil radius with the saved sample variance (V_N taken N-independent);
the first-order functional is linear in e, so E Z1(e) = s_B E Z1(e_ref) per block B (SS, HH, HS/SH), s_B = mean_B e /
mean_B e_ref (exact if e keeps its shape inside a block); the widening part scales as s_B * rho / rho_ref;
sqrt(E Z^2) = (sqrt(E Z^2)/E Z)_ref * E Z. Rules:
  old   z = E Z + 3 se + theta sqrt(E Z^2)            (the reference run; se = the saved N_J = 100 standard error)
  old0  the same without the theta term                (p15q0.log, the run without coverage)
  oldx  z = E Z (1 + theta * ratio)                    (exact means, N_J -> infinity)
  new   z = E Z1 + (1/2)(c_a + theta c_b) rho^2         (exact E Z1; Taylor form G2-B with pathwise V1, sqrt V2)
Final a_out radius: run_pattern.py's interval evaluation (`post` branch) on 2000 fixed target draws.
Usage: python3 .../costmodel.py <mode> [zmoments: yes|no]."""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ld  # noqa: E402

torch.set_num_threads(1)
mode = sys.argv[1]
P, T = ld.P, ld.T
LOG = math.log(2 * 20000 / 1e-3)
BL = {"SS": (slice(0, P), slice(0, P)), "HH": (slice(P, T), slice(P, T)), "HS": (slice(P, T), slice(0, P)),
      "SH": (slice(0, P), slice(P, T))}
states = [torch.load(os.path.join(HERE, f"state_{mode}_l{i}.pt")) for i in range(4)]
final_k = torch.load(os.path.join(HERE, f"run_state_{mode}.pt"))["k"]
zmom, phase2 = {}, {}
for i in (1, 2, 3):
    f = os.path.join(HERE, f"phase2_l{i}.pt")
    if mode == "rope" and os.path.exists(f):
        phase2[i] = torch.load(f)
for i in (1, 2, 3):
    f = os.path.join(HERE, f"zmoments_state_{mode}_l{i}.pt")
    if os.path.exists(f):
        zmom[i] = torch.load(f)


def causal_max(c):
    out = c.clone()
    for i in (slice(0, P), slice(P, T)):
        for j in (slice(0, P), slice(P, T)):
            out[i, j] = c[i, j].cummax(0).values.cummax(1).values
    return out


def theta_of(alpha):
    x = 160 * alpha ** 2 / (1 - alpha ** 2) if alpha < 1 else math.inf
    return math.sqrt(math.expm1(x)) if x < 700 else math.inf


def scale(e, e_ref):
    s = torch.zeros(T, T, dtype=torch.float64)
    for sl in BL.values():
        s[sl] = e[sl].mean() / e_ref[sl].mean()
    return s


def zfun(st, e, rule, theta, c_ab):
    i = st["layer"]
    s = scale(e, st["e"])
    rho = e.max().item()
    if i in zmom:                       # zsampler moments at this state: exact parts
        m = zmom[i]["mean"]
        z1 = m["Z1"]
        wide = m["Z"] - m["Z1"]
        ratio = (zmom[i]["m2"]["Z"].sqrt() / m["Z"].clamp_min(1e-300))
        se = zmom[i]["se"]["Z"]
    else:                               # ld functional only (N_J = 100): no Z1 / widening split
        z1, wide = st["Z_mean"], torch.zeros(T, T, dtype=torch.float64)
        ratio = st["Z2"].sqrt() / st["Z_mean"].clamp_min(1e-300)
        se = (st["Z_var"] / st["nj"]).sqrt()
    ez = s * z1 + s * (rho / st["rho"]) * wide
    if rule == "old":
        return ez + 3 * s * se + theta * ratio * ez
    if rule == "old0":
        return ez + 3 * s * se
    if rule == "oldx":
        return ez * (1 + theta * ratio)
    if rule in ("sampled_rho", "sampled_entry", "analytic"):
        if rule == "analytic":          # phase 2: closed-form V1* of kcalc + qcalc, no theta
            return s * z1 + 0.5 * (242.84 * rho ** 2 + 654.11 * rho ** 3 + rho ** 2 * (57.48 + 105.71 * rho))
        acc = phase2[i]                 # degree-2 functional: scaled by s * rho / rho_ref
        key = rule.replace("sampled", "Z2")
        m1, m2 = acc[f"s1_{key}"] / acc["n"], (acc[f"s2_{key}"] / acc["n"]).sqrt()
        return s * z1 + 0.5 * s * (rho / st["rho"]) * (m1 + theta * m2)
    c_a, c_b = c_ab
    return s * z1 + 0.5 * (c_a + theta * c_b) * rho ** 2


def a_out_radius(k, e, draws=2000):
    gen = torch.Generator().manual_seed(4321)
    kt = ld.normalise(k)
    zipf = 1 / torch.arange(1, ld.VOCAB + 1, dtype=torch.float64)
    zipf = zipf / zipf.sum()
    ss, hs = kt[:P, :P], kt[P:, :P]
    et = ld.normalise_radii(k, e)
    e_ss, e_hs = et[:P, :P], et[P:, :P]
    c0 = math.sqrt(2 / math.pi)
    vals, rads = [], []
    for _ in range(draws):
        targets = torch.multinomial(zipf, P, True, generator=gen)
        labels = torch.unique(targets)
        onehot = (targets[:, None] == labels[None]).to(torch.float64)
        ell = torch.cat(((1 / ld.VOCAB - onehot) / P, torch.ones(P, 1, dtype=torch.float64)), 1)
        wts = zipf[labels] - 1 / ld.VOCAB
        num = hs @ ell
        num_r = e_hs @ ell.abs()
        var_ = (ell * (ss @ ell)).sum(0)
        var_lo = var_ - (ell.abs() * (e_ss @ ell.abs())).sum(0)
        var_hi = var_ + (ell.abs() * (e_ss @ ell.abs())).sum(0)
        rho = num / var_.sqrt()
        if (var_lo <= 0).any():
            rho_r = torch.full_like(rho, 2.0)
        else:
            lo, hi = num - num_r, num + num_r
            y_lo, y_hi = var_hi.rsqrt(), var_lo.rsqrt()
            rho_r = torch.maximum(torch.maximum(hi * y_lo, hi * y_hi) - rho,
                                  rho - torch.minimum(lo * y_lo, lo * y_hi)).clamp_max(2.0)
        vals.append((c0 * (-rho[:, :-1] + rho[:, -1:]) @ wts).mean().item())
        rads.append((c0 * (rho_r[:, :-1] + rho_r[:, -1:]) @ wts.abs()).mean().item())
    return sum(rads) / draws, sum(vals) / draws


def recursion(n, rule, c_ab=(0.0, 0.0)):
    post = torch.zeros(T, T, dtype=torch.float64)
    rows = []
    for st in states:
        k = st["k"]
        c = ld.normalise(k)
        e = ld.normalise_radii(k, post)
        width = causal_max(c)
        r = torch.minimum(ld.bernstein(st["att_var"], n, width, LOG), width)
        z = torch.zeros(T, T, dtype=torch.float64)
        row = dict(layer=st["layer"], r_mean=r.mean().item())
        if st["layer"]:
            rho, fro = e.max().item(), e.norm().item()
            alpha = fro / st["lam_min"]
            theta = theta_of(alpha)
            z = zfun(st, e, rule, theta, c_ab)
            s = scale(e, st["e"])
            u1 = s * (zmom[st["layer"]]["mean"]["Z1"] if st["layer"] in zmom else st["Z_mean"])
            second = 0.5 * (c_ab[0] + theta * c_ab[1]) * rho ** 2
            row.update(rho=rho, fro=fro, theta=theta, u1_ss=u1[BL["SS"]].mean().item(), u1_hs=u1[BL["HS"]].mean().item(),
                       second=second)
            for b in ("SS", "HH", "HS"):        # block-mean excess of z over the first-order part, relative
                row[f"excess_{b}"] = ((z - u1)[BL[b]].mean() / u1[BL[b]].mean()).item()
        rows.append(row)
        k = k + st["att_mean"]
        post = post + z + r
        c = ld.normalise(k)
        ec = ld.normalise_radii(k, post)
        post = post + ld.gprime_majorant((c.abs() + ec).clamp_max(1)) * ec
    return rows, post


def show(n, rule, c_ab=(0.0, 0.0), draws=2000):
    rows, post = recursion(n, rule, c_ab)
    rad, centre = a_out_radius(final_k, post, draws)
    txt = f"N = {n:.2e} {rule}{'' if rule != 'new' else f' c_a = {c_ab[0]:g} c_b = {c_ab[1]:g}'}:"
    for row in rows[1:]:
        txt += (f" l{row['layer']} rho {row['rho']:.3e} |e|_F {row['fro']:.3e} theta {row['theta']:.3f}"
                + (f" 2nd/U1(SS mean) {row['second'] / row['u1_ss']:.3f} (HS {row['second'] / row['u1_hs']:.2f});"
                   if rule == "new" else ";"))
    txt += f" a_out radius {rad:.3e} = {100 * rad / centre:.2f}% (centre {centre:.4e})"
    print(txt, flush=True)
    return rows, rad / centre


def ok(n, rule, c_ab, test):
    try:
        rows, post = recursion(n, rule, c_ab)
    except AssertionError:          # a diagonal lower end <= 0: the box left the normaliser's domain
        return False
    if any(not math.isfinite(row.get("theta", 0.0)) for row in rows):
        return False
    if test == "theta":
        return max(row["theta"] for row in rows[1:]) <= 0.1
    if test.startswith("exc_"):
        return all(row[f"excess_{test[4:]}"] <= 0.1 for row in rows[1:])
    if test in ("2nd_SS", "2nd_HS"):
        key = "u1_ss" if test == "2nd_SS" else "u1_hs"
        return all(row["second"] <= 0.1 * row[key] for row in rows[1:])
    rad, centre = a_out_radius(final_k, post)
    return rad <= float(test) * centre


def smallest_n(rule, c_ab, test, lo=1e4, hi=1e10):
    """Smallest N (to 2%) passing the test; the tests are monotone in N in every case printed."""
    if not ok(int(hi), rule, c_ab, test):
        return math.inf
    while hi / lo > 1.02:
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if ok(int(mid), rule, c_ab, test) else (mid, hi)
    return hi


if __name__ == "__main__":
    if sys.argv[2:] == ["phase2"]:
        print(f"== mode {mode}: phase-2 rules; excess = block mean of (z - E Z1) / block mean of E Z1 (widening + "
              f"coverage / second order); smallest N with excess <= 10% at every layer, and a_out radius 5%, 1%")
        for rule in ("oldx", "sampled_rho", "sampled_entry", "analytic"):
            show(400000, rule)
            rows, _ = recursion(400000, rule)
            print("   excess at N = 4e5: " + "; ".join(f"l{r['layer']} " + ", ".join(
                f"{b} {r[f'excess_{b}']:.4f}" for b in ("SS", "HH", "HS")) for r in rows[1:]))
            res = [smallest_n(rule, (0.0, 0.0), t) for t in ("exc_SS", "exc_HH", "exc_HS", "0.05", "0.01")]
            print(f"   {rule}: excess<=10% SS {res[0]:.2e}, HH {res[1]:.2e}, HS {res[2]:.2e}; a_out 5% {res[3]:.2e},"
                  f" 1% {res[4]:.2e}", flush=True)
        print(f"   oldx smallest N with theta <= 0.1 at every layer: {smallest_n('oldx', (0.0, 0.0), 'theta'):.3e}")
        sys.exit()
    print(f"== mode {mode}; zsampler moments for layers {sorted(zmom)}")
    for rule in ("old", "old0", "oldx"):
        show(400000, rule)
    print("-- old rule (exact means, oldx): theta and a_out radius against N")
    for n in (4e5, 1e6, 4e6, 1e7, 2e7, 4e7, 1e8):
        show(int(n), "oldx")
    for test in ("theta", "0.05", "0.01"):
        print(f"   oldx smallest N with {test}: {smallest_n('oldx', (0.0, 0.0), test):.3e}", flush=True)
    print("-- new rule z = E Z1 + (1/2)(c_a + theta c_b) rho^2: smallest N with the second-order part <= 10% of the"
          " block-mean U1 (SS, HS) at every layer, and with a_out radius <= 5%, 1%")
    for c_a, c_b in ((0, 0), (1, 1), (10, 0), (0, 10), (10, 10), (100, 0), (0, 100), (100, 100), (1e3, 1e3), (1e4, 1e4)):
        res = [smallest_n("new", (c_a, c_b), t) for t in ("2nd_SS", "2nd_HS", "0.05", "0.01")]
        print(f"   c_a = {c_a:g}, c_b = {c_b:g}: 2nd<=10% SS {res[0]:.2e}, HS {res[1]:.2e}; a_out 5% {res[2]:.2e},"
              f" 1% {res[3]:.2e}", flush=True)
    for n, c in ((1e6, 100), (4e6, 100), (1e6, 1e3), (4e6, 1e3)):
        show(int(n), "new", (c, c))
