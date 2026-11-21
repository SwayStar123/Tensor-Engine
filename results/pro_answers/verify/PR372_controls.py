"""Negative controls for PR #372 on the exact `PNNet` recursion (Net.lean: linChg / normChg / reluChg / state).

Histories are legal `PNAdam` histories (every step entry is eta * (+-1 or 0), t <= 2, eta at the alpha = 1/2 scales):
  H1  embedding step only, its sign pattern chosen from the draw (top singular direction of the summed init Jacobians)
  H2  H1 plus each block's grown G_a = eta * sign(B_l^T u) sign(du)^T (reads its own block's last matrix)
Reported per variant and L:  Q = max_j k^2 ms(sum_{l<j} db_l,P)   (HDEPTH's left side, per draw, mean over draws)
                             H = mean_l crossN(x_l, b_l)          (HORTH's integrand, mean over draws and blocks)
                             P(E^c) of the operator-norm event    (conclusion 3)
"""
import sys
import numpy as np

EPS = 1.0


def ms(v):
    return float(np.mean(v * v))


def rmsnorm(x):
    return x / np.sqrt(np.mean(x * x) + EPS)


def relu(a):
    return np.maximum(a, 0.0)


def draw(rng, law, shape):
    if law == "gauss":
        return rng.standard_normal(shape)
    if law == "t3":                       # unit variance, infinite fourth moment
        return rng.standard_t(3, shape) / np.sqrt(3.0)
    if law == "cauchy":
        return rng.standard_cauchy(shape)
    raise ValueError(law)


def in_event(Z):
    m, n = Z.shape
    return np.linalg.norm(Z, 2) ** 2 <= 64 * (m + n)


def run(rng, n, m, L, d0=4, d3=4, law="gauss", tied=False, readout_is_embedding=False, hist="H1", gain_step=0.0):
    k = L ** -0.5
    Ze = draw(rng, law, (n, d0))
    if tied:
        Za0, Zb0 = draw(rng, law, (m, n)), draw(rng, law, (n, m))
        Za, Zb = [Za0] * L, [Zb0] * L
    else:
        Za = [draw(rng, law, (m, n)) for _ in range(L)]
        Zb = [draw(rng, law, (n, m)) for _ in range(L)]
    Zo = Ze.T.copy() if readout_is_embedding else draw(rng, law, (d3, n))
    sd_a, sd_b, sd_o = n ** -0.5, m ** -0.5, 1.0 / n
    x0 = np.ones(d0)
    ok = in_event(Ze) and in_event(Zo) and all(in_event(Z) for Z in (Za[:1] if tied else Za)) and all(
        in_event(Z) for Z in (Zb[:1] if tied else Zb))

    # base-point forward pass and the summed init Jacobian (the adversary's view of the draw)
    xs, S = [Ze @ x0], np.zeros((n, n))
    cross = []
    for l in range(L):
        x = xs[-1]
        u = rmsnorm(x)
        a = sd_a * Za[l] @ u
        b = sd_b * Zb[l] @ relu(a)
        cross.append(float(np.mean(x * b)))
        r = np.sqrt(np.mean(x * x) + EPS)
        P = np.eye(n) / r - np.outer(x, x) / (n * r ** 3)
        S += (sd_b * Zb[l] * (a > 0)) @ (sd_a * Za[l]) @ P
        xs.append(x + k * b)
    f = rmsnorm(xs[-1])
    y = sd_o * Zo @ f

    # H1: embedding step eta_E = 1, entries +-1, sign pattern = top right singular direction of S
    d = np.sign(np.linalg.svd(S)[2][0])
    s = np.outer(d, np.ones(d0)) @ x0 / d0          # dW_e x0, ms = 1
    eta_blk = L ** -0.5 / n                         # muHalf: depth^-1/2 width^-1
    uvec = d                                        # the direction the adversary aligns the grown channel with
    pref, Q, du_shared = np.zeros(n), 0.0, 0.0
    for l in range(L):
        x = xs[l]
        u = rmsnorm(x)
        du3 = rmsnorm(x + s) - u                    # normChg on inGrown s: channel 3 only; channels 0..2 are 0
        du_shared = max(du_shared, ms(gain_step * u))   # what a trained gain would add to the shared channel
        a = sd_a * Za[l] @ u
        Ga = np.zeros((m, n))
        if hist == "H2":
            Ga = eta_blk * np.outer(np.sign(Zb[l].T @ uvec), np.sign(du3))
        da2, da3 = sd_a * Za[l] @ du3, Ga @ du3
        dh2, dh3 = relu(a + da2) - relu(a), relu(a + da3) - relu(a)
        dbP = sd_b * Zb[l] @ (dh2 + dh3)            # db[2] = k W0 dx_P + k W0 dx_PG ; db[0], db[1], db[3] are 0 here
        pref = pref + dbP
        Q = max(Q, k * k * ms(pref))
        s = s + k * dbP
    return dict(Q=Q, H=float(np.mean(cross[1:])) if L > 1 else 0.0, ok=ok, y=ms(y), du_shared=du_shared)


def table(title, n, Ls, draws, **kw):
    print(f"\n{title}  (n = m = {n}, {draws} draws)")
    print(f"{'L':>6} {'Q mean':>12} {'Q max':>12} {'Q/L':>12} {'HORTH mean':>12} {'se':>10} {'P(E^c)':>8}")
    for L in Ls:
        rng = np.random.default_rng(1000 + L)
        out = [run(rng, n, n, L, **kw) for _ in range(draws)]
        Q = np.array([o["Q"] for o in out])
        H = np.array([o["H"] for o in out])
        print(f"{L:>6} {Q.mean():>12.4g} {Q.max():>12.4g} {Q.mean() / L:>12.4g} {H.mean():>12.4g} "
              f"{H.std() / np.sqrt(draws):>10.2g} {1 - np.mean([o['ok'] for o in out]):>8.2f}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    draws = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    Ls = (16, 64, 256, 1024)
    table("BASELINE Gaussian, untied, history H1", n, Ls, draws)
    table("BASELINE Gaussian, untied, history H2 (grown G_a reads its block's B)", n, Ls, draws, hist="H2")
    table("CONTROL 2 tied blocks (Za_l = Za_0, Zb_l = Zb_0), H1", n, Ls, draws, tied=True)
    table("CONTROL 1a heavy tails: Student-t3 (unit variance), H1", n, Ls, draws, law="t3")
    table("CONTROL 1b heavy tails: Cauchy, H1", n, Ls[:2], draws, law="cauchy")

    print("\nCONTROL 4 readout row = embedding column (Zo = Ze^T, d3 = d0 = 4), L = 64")
    print(f"{'n':>6} {'n ms(y) indep':>15} {'n ms(y) Zo=Ze^T':>17}")
    for nn in (32, 64, 128, 256):
        rng = np.random.default_rng(7)
        a = np.mean([run(rng, nn, nn, 64)["y"] for _ in range(draws)])
        b = np.mean([run(rng, nn, nn, 64, readout_is_embedding=True)["y"] for _ in range(draws)])
        print(f"{nn:>6} {nn * a:>15.4g} {nn * b:>17.4g}")

    print("\nCONTROL 3 gain in the norm: PNNet's norm has shared = local = prop = 0 change (normChg on inGrown);")
    rng = np.random.default_rng(3)
    o = run(rng, n, n, 64, gain_step=64 ** -0.5)
    print(f"  a trained gain step dg = L^-1/2 adds a shared change dg * u of ms {o['du_shared']:.4g} != 0: not a PNNet")
