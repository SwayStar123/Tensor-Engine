"""Exact rate-additive class: modes k, groups g, SGD. q_k <- q_k (1-mu_kt)^2 + mu_kt^2 sig_k^2, mu_kt = s_t sum_g eta_g lam_gk,
L = 1/2 sum_k q_k(T). Checks (i) w_g = sum_k rho_gk h_k / sum_k h_k, (ii) the continuous-time form, (iii) a pair of
networks equal in every step-1 statistic of group g (absolute and shares) and in g's whole mode, with different w_g."""
import numpy as np
from scipy.optimize import minimize_scalar, linprog
from toys import sched

T = 128
S = sched(T)


def mode_loss(mu, e0, sig2):
    """Final 1/2 E e^2 of each mode at base rate mu (arrays over modes)."""
    q = np.array(e0, float)
    for s in S:
        m = s * mu
        q = q * (1 - m) ** 2 + m * m * sig2
    return 0.5 * q


def loss(theta, lam, e0, sig2):
    return mode_loss((2.0 ** np.asarray(theta))[:, None].__mul__(lam).sum(0), e0, sig2).sum()


def sstar(lam, e0, sig2, G):
    r = minimize_scalar(lambda s: loss(np.full(G, s), lam, e0, sig2), bounds=(-12, 1), method="bounded", options=dict(xatol=1e-10))
    return r.x


def analyse(lam, e0, sig2, tag, g=0, verbose=True):
    lam, e0, sig2 = map(np.asarray, (lam, e0, sig2))
    G = lam.shape[0]
    s0 = sstar(lam, e0, sig2, G)
    eta = 2.0 ** s0
    mu = eta * lam.sum(0)
    rho = lam / lam.sum(0)
    d = 1e-3                                   # octaves
    f = lambda x: mode_loss(mu * 2.0 ** x, e0, sig2)
    h = (f(d) - 2 * f(0) + f(-d)) / d ** 2     # per-mode curvature in log2 rate
    w_thm = (rho * h).sum(1) / h.sum()
    # direct FD of the per-group loss
    F = lambda th: loss(th, lam, e0, sig2)
    one = np.full(G, s0)
    c = (F(one + d) - 2 * F(one) + F(one - d)) / d ** 2
    w_fd = []
    for gg in range(G):
        e = np.zeros(G)
        e[gg] = d
        w_fd.append((F(one + d + e) - F(one + d - e) - F(one - d + e) + F(one - d - e)) / (4 * d * d) / c)
    # direct optimum shift for delta = -0.1 octave on each group
    w_shift = []
    for gg in range(G):
        e = np.zeros(G)
        e[gg] = -0.1
        r = minimize_scalar(lambda s: F(np.full(G, s) + e), bounds=(s0 - 2, s0 + 2), method="bounded", options=dict(xatol=1e-10))
        w_shift.append((r.x - s0) / 0.1)
    # continuous-time closed form: l_k = e_k exp(-kap_k)/2, kap_k = 2 mu_k Gamma, floor = sum_k phi_k mu_k (degree 1)
    Gam = S.sum()
    kap = 2 * mu * Gam
    ell = 0.5 * e0 * np.exp(-kap)
    floor = mode_loss(mu, 0 * e0, sig2)        # exact noise-only loss per mode
    num = (rho * (ell * kap * (kap - 1))).sum(1) + (rho * floor).sum(1)
    w_ct = num / num.sum()
    # step-1 statistics (expected, eta at the optimum, schedule factor dropped)
    gain = (lam * e0).sum(1)                                   # first-order loss decrease per group, unit lr
    curv = (lam * (lam.sum(0) * (e0 + sig2))).sum(1)           # curvature row incl. cross terms and noise, unit lr
    own = dict(gain=gain[g], own_curv=(lam[g] ** 2 * (e0 + sig2)).sum(), noise=(lam[g] ** 2 * sig2).sum(),
               gain_share=gain[g] / gain.sum(), row_share=curv[g] / curv.sum(), L0=0.5 * e0.sum())
    if verbose:
        print(f"[{tag}] s*={s0:+.4f} c={c:.5f} kappa={np.round(kap, 2)} h/sum={np.round(h / h.sum(), 3)}")
        print("    w theorem ", np.round(w_thm, 4), "\n    w FD      ", np.round(w_fd, 4), "\n    w shift   ", np.round(w_shift, 4),
              "\n    w cont-time", np.round(w_ct, 4))
        print("    group-%d step-1: " % g + " ".join(f"{k}={v:.5f}" for k, v in own.items()))
    return dict(s0=s0, w=w_thm, w_fd=np.array(w_fd), w_shift=np.array(w_shift), w_ct=w_ct, own=own, h=h, kap=kap)


def matched_rest(lams_a, e_a, sig_a, lams_b):
    """Energies/noises on modes lams_b with the same sum e, sum lam e, sum lam^2 e and sum lam^2 sig2 as (lams_a, e_a, sig_a)."""
    A = np.vstack([lams_b ** 0, lams_b, lams_b ** 2])
    b = A_ = np.vstack([lams_a ** 0, lams_a, lams_a ** 2]) @ e_a
    r = linprog(-np.eye(len(lams_b))[0], A_eq=A, b_eq=b, bounds=[(1e-3, None)] * len(lams_b))
    if not r.success:
        return None
    e_b = r.x
    sig_b = np.full(len(lams_b), (lams_a ** 2 * sig_a).sum() / (lams_b ** 2).sum())
    return e_b, sig_b


if __name__ == "__main__":
    np.set_printoptions(linewidth=160)
    print("=== 1. theorem check: random rate-additive networks (3 groups, 6 modes) ===")
    rng = np.random.default_rng(0)
    worst = 0
    for i in range(6):
        lam = rng.lognormal(0, 1.5, (3, 6)) * (rng.random((3, 6)) < 0.7)
        lam[:, lam.sum(0) == 0] = 1.0
        e0 = rng.lognormal(0, 1, 6)
        sig2 = rng.lognormal(-1, 1, 6)
        r = analyse(lam, e0, sig2, f"rand{i}")
        worst = max(worst, np.abs(r["w"] - r["w_shift"]).max())
    print("max |w_theorem - w_shift(delta=-0.1)| =", worst)

    print("\n=== 2. sign and size: group 0 drives one mode; group 1 the others (modes: g's, main, fast) ===")
    for tag, lg, eg in (("g on an unfit mode (kappa<1), large energy", 0.004, 40.0), ("g on a marginal mode", 0.05, 4.0),
                        ("g on a marginal mode, large energy", 0.05, 40.0), ("g on a depleted mode", 3.0, 40.0)):
        lam = np.array([[lg, 0, 0], [0, 0.3, 1.0]])
        analyse(lam, np.array([eg, 1.0, 1.0]), np.array([4.0, 4.0, 4.0]), tag)

    print("\n=== 3. counterexample pairs: group 0's mode identical; rest matched in sum e, sum lam e, sum lam^2 e, sum lam^2 sig2 ===")
    rng = np.random.default_rng(1)
    best = {}
    for it in range(4000):
        gm = dict(lam_g=10 ** rng.uniform(-2.5, 0), lam_r=10 ** rng.uniform(-3, 0) * rng.integers(0, 2), e=10 ** rng.uniform(0, 1.5), sig2=0.5)
        la = np.sort(10 ** rng.uniform(-1.5, 1, 2))
        ea, sa = 10 ** rng.uniform(-1, 1, 2), np.full(2, 0.5)
        lb = np.sort(10 ** rng.uniform(-1.5, 1, 3))
        m = matched_rest(la, ea, sa, lb)
        if m is None:
            continue
        nets = {}
        for name, (lr_, er, sr) in (("A", (la, ea, sa)), ("B", (lb, m[0], m[1]))):
            lam = np.array([[gm["lam_g"]] + [0.0] * len(lr_), [gm["lam_r"]] + list(lr_)])
            nets[name] = (lam, np.concatenate([[gm["e"]], er]), np.concatenate([[gm["sig2"]], sr]))
        ra, rb = analyse(*nets["A"], "A", verbose=False), analyse(*nets["B"], "B", verbose=False)
        if max(ra["kap"].max(), rb["kap"].max()) > 2 * S.sum() * 0.5 or min(ra["h"].sum(), rb["h"].sum()) <= 0:
            continue                         # keep every mode's rate below 0.5: interior optimum away from the stability wall
        wa, wb = ra["w"][0], rb["w"][0]
        for key, score in (("largest gap", abs(wa - wb)), ("opposite sign", -min(wa, wb) if wa * wb < 0 else -1)):
            if key not in best or score > best[key][0]:
                best[key] = (score, nets, la, ea, lb, m)
    for key, (score, nets, la, ea, lb, m) in best.items():
        print(f"--- {key} (score {score:.4f}); rest A: lam {np.round(la, 4)} e {np.round(ea, 4)} | rest B: lam {np.round(lb, 4)} e {np.round(m[0], 4)} sig2 {np.round(m[1], 4)}")
        for name in "AB":
            print("   lam =", np.round(nets[name][0], 4).tolist(), "e0 =", np.round(nets[name][1], 4).tolist())
            analyse(*nets[name], name)

    print("\n=== 4. negative weight: g's mode is the only loaded one and stays unfit; the rest is a noise floor ===")
    for eg in (0.02, 0.05, 0.2, 1.0, 5.0):
        r = analyse(np.array([[0.02, 0.0], [0.0, 1.0]]), np.array([eg, 0.0]), np.array([0.0, 1.0]), f"e_g={eg}")
        k = r["kap"][0]
        print(f"    closed form 1 - 1/kappa_g = {1 - 1 / k:+.4f}")
