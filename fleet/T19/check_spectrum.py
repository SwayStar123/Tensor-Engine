"""F200-T19: deterministic equivalents for the spectrum of a drawn matrix-optimizer step, checked in numpy.

Model: G = sum_i theta_i u_i v_i^T + (sigma / sqrt(B)) Z, Z an n x m iid N(0, 1) matrix (n = fan_out <= m = fan_in),
c = n / m, tau = sigma / sqrt(B), t_i = theta_i / (tau sqrt(m)) the normalised spike. The negative control is a
flat-spectrum gradient of the same Frobenius norm (Haar U V^T): every Marchenko-Pastur prediction must reject it.

Run: python fleet/T19/check_spectrum.py   (numpy only; prints one line per check, exits nonzero on a failure)
"""
import math
import sys

import numpy as np

NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)      # tensor_engine/newton_schulz.py:33
NEWTON_SCHULZ_STEPS = 5
FAILED = []


def report(name, measured, predicted, tolerance, expect=True):
    ok = abs(measured - predicted) <= tolerance
    verdict = "ok" if ok == expect else "FAIL"
    kind = "" if expect else "  [negative control: must miss]"
    print(f"{verdict:4s} {name}: measured {measured:.4f}  predicted {predicted:.4f}  tol {tolerance:.3f}{kind}")
    if ok != expect:
        FAILED.append(name)


# ---- deterministic equivalents ------------------------------------------------------------------------------------

def mp_edges(c):
    """Singular values of Z / sqrt(m) fill [1 - sqrt(c), 1 + sqrt(c)]."""
    return 1 - math.sqrt(c), 1 + math.sqrt(c)


def mp_sv_density(x, c):
    """Density of the n singular values of Z / sqrt(m) (Marchenko-Pastur in s^2, ratio c <= 1)."""
    lo, hi = mp_edges(c)
    inside = np.clip((hi ** 2 - x ** 2) * (x ** 2 - lo ** 2), 0, None)
    return np.sqrt(inside) / (math.pi * c * np.maximum(x, 1e-300))


def spike(t, c):
    """Benaych-Georges--Nadakuditi: the outlier singular value and the squared left / right alignments of a spike t
    (in units of tau sqrt(m)); below t = c^(1/4) there is no outlier and no alignment."""
    if t <= c ** 0.25:
        return mp_edges(c)[1], 0.0, 0.0
    rho = math.sqrt((1 + t * t) * (c + t * t)) / t
    left = 1 - c * (1 + t * t) / (t * t * (t * t + c))
    right = 1 - (c + t * t) / (t * t * (t * t + 1))
    return rho, left, right


def row_space_share(t, c):
    """v^T P_row(G) v for the spike's input direction v at n < m: (c + t^2) / (1 + t^2), from the residue at z = 0
    of v^T z (z^2 - G^T G)^-1 v = phi~ / (1 - t^2 phi phi~) with phi phi~ -> -1."""
    return (c + t * t) / (1 + t * t)


def _mp_grid(c, points=200001):
    """Midpoints in s^2 across the MP bulk, with the boundary value of its Stieltjes transform (Im m > 0)."""
    lo, hi = mp_edges(c)
    angle = (np.arange(points) + 0.5) * math.pi / points          # Chebyshev nodes: square-root edges resolved
    w = (lo ** 2 + hi ** 2) / 2 + (hi ** 2 - lo ** 2) / 2 * np.cos(angle)
    weight = (hi ** 2 - lo ** 2) / 2 * np.sin(angle) * math.pi / points
    m = ((1 - c - w) + 1j * np.sqrt(np.clip(4 * c - (w - 1 - c) ** 2, 0, None))) / (2 * c * w)
    return w, weight, m


def cross_measure(t, c, f):
    """u^T [sum_i f(s_i) u_i v_i^T] v for G = t u v^T + Z / sqrt(m): the spike's mass f(rho) a_u a_v plus the bulk of
    nu = sum_i <u, u_i><v_i, v> delta_{s_i}, whose transform is int s / (z^2 - s^2) dnu = t phi phi~ / (1 - t^2 phi
    phi~), phi = -z m(z^2), phi~ = c phi + (1 - c) / z (Woodbury on the Hermitian dilation)."""
    w, weight, m = _mp_grid(c)
    z = np.sqrt(w)
    phi = -z * m
    phi_t = c * phi + (1 - c) / z
    transform = t * phi * phi_t / (1 - t * t * phi * phi_t)
    bulk = np.sum(weight * (-transform.imag / math.pi) / z * f(z))      # nu's density in s^2 is -Im T / (pi s)
    rho, left, right = spike(t, c)
    return bulk + (f(np.array(rho)) * math.sqrt(left * right) if left > 0 else 0.0)


def polar_signal_share(t, c):
    """u^T polar(G) v: the share of a unit spike the polar step keeps (f = 1)."""
    return float(cross_measure(t, c, np.ones_like))


def newton_schulz_polynomial(s, steps=NEWTON_SCHULZ_STEPS):
    a, b, c5 = NEWTON_SCHULZ
    for _ in range(steps):
        s = a * s + b * s ** 3 + c5 * s ** 5
    return s


def newton_schulz_energy(ts, c, n, steps=NEWTON_SCHULZ_STEPS):
    """||NS_K(G)||_F^2 / n for the MP + spike gradient: the quintic acts on s / ||G||_F, and ||G||_F^2 =
    tau^2 m (n + sum t^2), so a bulk singular value x enters at x / sqrt(n + sum t^2)."""
    scale = math.sqrt(n + sum(t * t for t in ts))
    lo, hi = mp_edges(c)
    x = np.linspace(lo, hi, 400001)
    bulk = np.trapezoid(mp_sv_density(x, c) * newton_schulz_polynomial(x / scale, steps) ** 2, x)
    outliers = sum(newton_schulz_polynomial(spike(t, c)[0] / scale, steps) ** 2 for t in ts if t > c ** 0.25)
    return (bulk * (n - len(ts)) + outliers) / n


def sign_spike(t, n):
    """Sign(S + tau Z) for a delocalised spike S_ij = tau t xi_i eta_j / sqrt(n) (xi, eta ~ N(0, 1)): its mean is the
    kernel erf(alpha xi eta), alpha = t / sqrt(2 n), whose component on xi eta is E[xi eta erf(alpha xi eta)] =
    E[2 alpha xi^2 / sqrt(pi (1 + 2 alpha^2 xi^2))], and its noise has variance 1 - E erf^2. Returns the effective
    spike (in units of the noise's sqrt(m)) and the noise scale; as alpha -> 0 they are sqrt(2 / pi) t and 1."""
    alpha = t / math.sqrt(2 * n)
    nodes, weights = np.polynomial.hermite_e.hermegauss(200)
    weights = weights / weights.sum()
    component = np.sum(weights * 2 * alpha * nodes ** 2 / np.sqrt(math.pi * (1 + 2 * alpha ** 2 * nodes ** 2)))
    erf = np.vectorize(math.erf)
    noise = math.sqrt(1 - np.sum(np.outer(weights, weights) * erf(alpha * np.outer(nodes, nodes)) ** 2))
    return math.sqrt(n) * component / noise, noise


# ---- draws --------------------------------------------------------------------------------------------------------

def haar(rng, rows, cols):
    q, r = np.linalg.qr(rng.standard_normal((rows, cols)))
    return q * np.sign(np.diag(r))


def spiked(rng, n, m, ts, delocalised=False):
    """G in units of tau sqrt(m): spikes ts on Haar directions plus Z / sqrt(m)."""
    u, v = haar(rng, n, len(ts)), haar(rng, m, len(ts))
    return (u * np.array(ts)) @ v.T + rng.standard_normal((n, m)) / math.sqrt(m), u, v


def flat(rng, n, m):
    """The negative control: n equal singular values, Frobenius norm that of the pure-noise G."""
    return haar(rng, n, n) @ haar(rng, m, n).T


def polar(g):
    u, _, vt = np.linalg.svd(g, full_matrices=False)
    return u @ vt


def newton_schulz(g, steps=NEWTON_SCHULZ_STEPS):
    a, b, c5 = NEWTON_SCHULZ
    x = g / np.linalg.norm(g)
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c5 * s @ s) @ x
    return x


def soap_step_one(g, eps, basis, dtype=np.float64):
    """Adam's first step in the rotated basis: Q_L [G' / (|G'| + eps)] Q_R^T, G' = Q_L^T G Q_R."""
    g = g.astype(dtype)
    if basis == "svd":
        q_left, _, vt = np.linalg.svd(g, full_matrices=True)
        q_right = vt.T
    else:
        q_left, q_right = np.linalg.eigh(g @ g.T)[1], np.linalg.eigh(g.T @ g)[1]
    rotated = q_left.T @ g @ q_right
    return (q_left @ (rotated / (np.abs(rotated) + dtype(eps))) @ q_right.T).astype(np.float64)


def op(x):
    return float(np.linalg.norm(x, 2))


# ---- checks -------------------------------------------------------------------------------------------------------

def check_spectrum(rng):
    print("# 1. singular spectrum: Marchenko-Pastur bulk + BBP spike")
    n, m, ts = 400, 1600, (0.4, 1.5, 3.0)             # c = 1/4, threshold c^(1/4) = 0.707: the first spike is buried
    c = n / m
    g, u, v = spiked(rng, n, m, ts)
    left, s, right_t = np.linalg.svd(g, full_matrices=False)
    lo, hi = mp_edges(c)
    report("bulk upper edge (3rd singular value)", s[2], hi, 0.04)
    report("bulk lower edge", s[-1], lo, 0.03)
    for index, t in ((0, 3.0), (1, 1.5)):
        rho, a_left, a_right = spike(t, c)
        column = ts.index(t)
        report(f"outlier of t={t}", s[index], rho, 0.03)
        report(f"left alignment^2 of t={t}", (left[:, index] @ u[:, column]) ** 2, a_left, 0.04)
        report(f"right alignment^2 of t={t}", (right_t[index] @ v[:, column]) ** 2, a_right, 0.04)
    report("buried spike t=0.4: best left alignment^2", np.max((left.T @ u[:, 0]) ** 2), 0.0, 0.08)
    x = np.linspace(lo, hi, 20001)
    second = np.trapezoid(mp_sv_density(x, c) * x ** 4, x)            # MP fourth moment 1 + c
    report("bulk E s^4 (flatness statistic)", float(np.mean(s[3:] ** 4)), second, 0.03)
    control = np.linalg.svd(flat(rng, n, m), compute_uv=False)
    report("control: s_min / s_max vs MP", control[-1] / control[0], lo / hi, 0.05, expect=False)
    report("control: E s^4 vs MP", float(np.mean(control ** 4)), second, 0.03, expect=False)


def check_row_space(rng):
    print("# 2. polar(G): row-space share and kept signal")
    n, m = 300, 1200
    c = n / m
    for t in (0.0, 0.5, 1.0, 2.0, 4.0):
        shares, kept = [], []
        for _ in range(6):
            g, u, v = spiked(rng, n, m, (t,))
            o = polar(g)
            shares.append(float(np.sum((o @ v[:, 0]) ** 2)))          # |P_row v|^2: polar(G)'s rows span G's row space
            kept.append(float(u[:, 0] @ o @ v[:, 0]))
        report(f"row-space share of v, t={t}", float(np.mean(shares)), row_space_share(t, c), 0.02)
        if t:
            report(f"kept signal u^T polar(G) v, t={t}", float(np.mean(kept)), polar_signal_share(t, c), 0.02)
    report("sanity: int s dnu = t at t=2", float(cross_measure(2.0, c, lambda z: z)), 2.0, 0.005)
    o = flat(rng, n, m)                                               # control: a Haar step carries no signal lift
    v = haar(rng, m, 1)
    report("control: Haar step's share vs t=2 prediction", float(np.sum((o @ v[:, 0]) ** 2)),
           row_space_share(2.0, c), 0.1, expect=False)
    report("control: Haar step's share is c", float(np.sum((o @ v[:, 0]) ** 2)), c, 0.1)


def check_newton_schulz(rng):
    print("# 3. Muon's quintic on the MP + spike spectrum: ||NS_5(G)||_F^2 / n")
    for n, m, ts in ((256, 256, ()), (256, 1024, ()), (256, 1024, (6.0,)), (256, 1024, (40.0,)), (1024, 1024, (60.0,))):
        g, _, _ = spiked(rng, n, m, ts)
        measured = float(np.sum(newton_schulz(g) ** 2)) / n
        report(f"n={n} m={m} spikes={ts}", measured, newton_schulz_energy(ts, n / m, n), 0.02)
    n, m = 256, 1024
    measured = float(np.sum(newton_schulz(flat(rng, n, m)) ** 2)) / n
    report("flat gradient: p_5(n^-1/2)^2", measured, float(newton_schulz_polynomial(n ** -0.5) ** 2), 0.005)
    report("control: flat gradient vs the t=40 MP prediction", measured, newton_schulz_energy((40.0,), n / m, n), 0.02,
           expect=False)
    square = float(np.sum(newton_schulz(spiked(rng, 256, 256, ())[0]) ** 2)) / 256
    report("control: flat rule (energy 1 +- 0.1) at the square hard edge", square, 1.0, 0.1, expect=False)


def check_soap(rng):
    print("# 4. SOAP at a full-rank batch (pure noise, square)")
    for n in (128, 512):
        g = spiked(rng, n, n, ())[0]
        typical = np.linalg.norm(g) / math.sqrt(n)
        exact = soap_step_one(g, 1e-8 * typical, "svd")
        report(f"n={n}: step one in the SVD basis, ||.||_op", op(exact), 1.0, 1e-4)
        for dtype, label in ((np.float64, "float64"), (np.float32, "float32")):
            excess = op(soap_step_one(g, 1e-8 * typical, "eigh", dtype))
            print(f"     n={n}: step one in an eigh basis ({label}), eps = 1e-8 s_typ: ||.||_op = {excess:.4f}")
    unit = np.finfo(np.float64).eps / 2
    for n in (128, 512):                                # the eigh excess: C u n s_max / eps, read off at two eps
        g = spiked(rng, n, n, ())[0]
        typical, top = np.linalg.norm(g) / math.sqrt(n), op(g)
        for relative in (1e-12, 1e-13):
            excess = op(soap_step_one(g, relative * typical, "eigh")) - 1
            print(f"     n={n}: eigh basis (float64), eps = {relative:g} s_typ: excess {excess:.4f}, "
                  f"C = excess eps / (u n s_max) = {excess * relative * typical / (unit * n * top):.2f}")
    n = 256
    control = flat(rng, n, n)
    report("control: flat gradient, SVD basis", op(soap_step_one(control, 1e-8, "svd")), 1.0, 1e-4)
    print(f"     control: flat gradient, eigh basis (degenerate): ||.||_op = {op(soap_step_one(control, 1e-8, 'eigh')):.2f}")
    beta1, beta2 = 0.9, 0.999
    for n in (128, 512):                                # step two, a fresh draw in step one's basis: dense sign matrix
        g1, g2 = spiked(rng, n, n, ())[0], spiked(rng, n, n, ())[0]
        q_left, _, vt = np.linalg.svd(g1)
        r1, r2 = q_left.T @ g1 @ vt.T, q_left.T @ g2 @ vt.T
        mean = (beta1 * (1 - beta1) * r1 + (1 - beta1) * r2) / (1 - beta1 ** 2)
        second = (beta2 * (1 - beta2) * r1 ** 2 + (1 - beta2) * r2 ** 2) / (1 - beta2 ** 2)
        step = q_left @ (mean / (np.sqrt(second) + 1e-12)) @ vt
        predicted = 2 * math.sqrt(n) * math.sqrt(1 + beta2) / (1 + beta1)       # Bai-Yin on iid signs
        report(f"n={n}: step two ||.||_op / (2 sqrt(n) sqrt(1+b2)/(1+b1))", op(step) / predicted, 1.0, 0.05)


def check_sign(rng):
    print("# 5. AdaMuon: Sign(G) of signal + noise is the spiked model at sqrt(2/pi) t")
    n, m = 600, 2400
    c = n / m
    for t in (1.5, 3.0, 6.0):
        tops, aligned = [], []
        for _ in range(4):
            g, u, v = spiked(rng, n, m, (t,))
            left, s, right_t = np.linalg.svd(np.sign(g) / math.sqrt(m), full_matrices=False)
            tops.append(s[0])
            aligned.append((left[:, 0] @ u[:, 0]) ** 2)
        effective, noise = sign_spike(t, n)
        rho, a_left, _ = spike(effective, c)
        report(f"t={t}: top singular value of Sign(G) / sqrt(m)", float(np.mean(tops)), noise * rho, 0.04)
        report(f"t={t}: left alignment^2", float(np.mean(aligned)), a_left, 0.05)
    report("small-signal limit of the effective spike / t", sign_spike(1e-3, n)[0] / 1e-3, math.sqrt(2 / math.pi), 1e-4)
    g, _, _ = spiked(rng, n, m, (3.0,))
    top = np.linalg.svd(np.sign(g) / math.sqrt(m), compute_uv=False)[0]
    report("control: Sign(G) outlier vs the unshrunk spike t=3", float(top), spike(3.0, c)[0], 0.04, expect=False)
    big = 40 * math.sqrt(n)                              # |S_ij| >> tau: Sign(G) -> Sign(S), rank Theta(1)
    g, _, _ = spiked(rng, n, m, (big,))
    s = np.linalg.svd(np.sign(g), compute_uv=False)
    report("control: entrywise-dominant signal, stable rank of Sign(G) / n", float(np.sum(s ** 2) / s[0] ** 2) / n,
           1 / (1 + math.sqrt(c)) ** 2, 0.05, expect=False)


if __name__ == "__main__":
    generator = np.random.default_rng(19)
    for check in (check_spectrum, check_row_space, check_newton_schulz, check_soap, check_sign):
        check(generator)
    print(f"# {len(FAILED)} failed" + "".join(f"\n#   {name}" for name in FAILED))
    sys.exit(1 if FAILED else 0)
