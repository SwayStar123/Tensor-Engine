"""F200-T17 numpy check: what a whole-step-rescaled or polar update upstream of a top-k route's scores does.

A: a rescaled step is c * u, c = rho ||W||_F / ||u||_F.  For a dense use upstream of the scores (no member rows)
   rms(u) has slope 0 in N, so the routed change is the unrescaled one's at lr rho rms(W).  Control: a member-private
   matrix, whose untouched rows are zero in u, where rms(u)^2 is the touched share 1 - (1 - k/N)^(T P).
B: a polar router step puts its score change on the selected rows, sqrt(N / k) above the all-row RMS, when its
   cotangent is k-sparse.  Control: a dense cotangent (no selection on its rows) shows no concentration.
C: selection flips under the polar step are linear in the step and collapse on step / boundary gap.
"""
import sys

import numpy as np

SEEDS = 8


def draw(rng, D, N, P):
    s = 1 / np.sqrt(D)
    return dict(A=rng.normal(0, s, (D, D)), R=rng.normal(0, s, (N, D)), E=rng.normal(0, s, (N, D, D))), rng.normal(0, s, (P, D))


def forward(w, Z, k):
    x = Z @ w["A"].T * np.sqrt(w["A"].shape[0])           # rms(x) = 1
    s = x @ w["R"].T
    idx = np.argsort(-s, axis=1)[:, :k]
    sel = np.take_along_axis(s, idx, 1)
    wt = np.exp(sel - sel.max(1, keepdims=True))
    wt /= wt.sum(1, keepdims=True)
    V = np.einsum("pjab,pb->pja", w["E"][idx], x)
    return dict(x=x, s=s, idx=idx, wt=wt, V=V, y=np.einsum("pj,pja->pa", wt, V))


def grads(w, Z, C, k, dense=False):
    f = forward(w, Z, k)
    a = np.einsum("pa,pja->pj", C, f["V"])
    ds = f["wt"] * (a - (f["wt"] * a).sum(1, keepdims=True))
    delta = np.zeros_like(f["s"])
    np.put_along_axis(delta, f["idx"], ds, 1)
    if dense:                                             # control: a reader of every member's score (no selection)
        delta = np.random.default_rng(int(1e6 * abs(f["s"][0, 0]))).normal(size=f["s"].shape)
    gx = delta @ w["R"] + np.einsum("pj,pjab,pa->pb", f["wt"], w["E"][f["idx"]], C)
    GE = np.zeros_like(w["E"])
    np.add.at(GE, f["idx"], np.einsum("pj,pa,pb->pjab", f["wt"], C, f["x"]))
    return dict(A=gx.T @ Z * np.sqrt(Z.shape[1]), E=GE, R=delta.T @ f["x"]), f


def adam_direction(rng, w, D, N, P, k, T, b1=0.9, b2=0.999, eps=1e-12):
    m = {n: 0.0 for n in ("A", "E")}
    v = {n: 0.0 for n in ("A", "E")}
    for _ in range(T):
        Z, C = rng.normal(0, 1 / np.sqrt(D), (P, D)), rng.normal(size=(P, D))
        g, _ = grads(w, Z, C, k)
        for n in m:
            m[n] = b1 * m[n] + (1 - b1) * g[n]
            v[n] = b2 * v[n] + (1 - b2) * g[n] ** 2
    return {n: (m[n] / (1 - b1 ** T)) / (np.sqrt(v[n] / (1 - b2 ** T)) + eps) for n in m}


def rms(a):
    return float(np.sqrt(np.mean(a ** 2)))


def slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def part_a(D=48, P=8, k=2, T=2, rho=2e-4, Ns=(16, 32, 64, 128, 256)):
    rows = {n: [] for n in ("A", "E")}
    for N in Ns:
        acc = {n: [] for n in rows}
        for seed in range(SEEDS):
            rng = np.random.default_rng(1000 * N + seed)
            w, Z = draw(rng, D, N, 64)
            u = adam_direction(rng, w, D, N, P, k, T)
            base = forward(w, Z, k)["y"]
            for n in rows:
                plain = dict(w, **{n: w[n] - rho * rms(w[n]) * u[n]})                       # lr rho rms(W)
                whole = dict(w, **{n: w[n] - rho * np.linalg.norm(w[n]) * u[n] / np.linalg.norm(u[n])})
                acc[n].append((rms(u[n]), rms(forward(plain, Z, k)["y"] - base), rms(forward(whole, Z, k)["y"] - base)))
        for n in rows:
            rows[n].append(np.mean(acc[n], 0))
    out = {}
    for n, label in (("A", "upstream dense use"), ("E", "member rows (control)")):
        r, plain, whole = np.array(rows[n]).T
        out[n] = (slope(Ns, r), slope(Ns, whole) - slope(Ns, plain))
        print(f"A {label:24s} rms(u) by N {np.round(r, 3)}  slope {out[n][0]:+.3f}  "
              f"routed-change slope rescaled - plain {out[n][1]:+.3f}")
    touched = [np.sqrt(1 - (1 - k / N) ** (T * P)) for N in Ns]
    print(f"A control prediction: rms(u) slope of sqrt(touched share) {slope(Ns, touched):+.3f}, rescaled - plain {-slope(Ns, touched):+.3f}")
    return out, slope(Ns, touched)


def polar(G):
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    keep = S > 1e-9 * S[0]
    return U[:, keep] @ Vt[keep]


def part_b(D=128, P=8, k=2, Ns=(32, 64, 128, 256)):
    out = {}
    for dense in (False, True):
        ratios = []
        for N in Ns:
            acc = []
            for seed in range(SEEDS):
                rng = np.random.default_rng(7000 * N + seed)
                w, Z = draw(rng, D, N, P)
                g, f = grads(w, Z, rng.normal(size=(P, D)), k, dense)
                dS = f["x"] @ polar(g["R"]).T
                acc.append((rms(np.take_along_axis(dS, f["idx"], 1)) / rms(dS), rms(np.take_along_axis(dS, f["idx"], 1)) / np.sqrt(D / k)))
            ratios.append(np.mean(acc, 0))
        ratio, size = np.array(ratios).T
        out[dense] = (slope(Ns, ratio), ratio, size)
        print(f"B {'dense cotangent (control)' if dense else 'k-sparse cotangent      '} selected/all RMS {np.round(ratio, 2)} "
              f"vs sqrt(N/k) {np.round(np.sqrt(np.array(Ns) / k), 2)}  slope {out[dense][0]:+.3f}  "
              f"selected RMS / sqrt(D/k) {np.round(size, 2)}")
    return out


def part_c(P=8, k=2, cells=((64, 32), (128, 64), (128, 256), (256, 128)), xs=(0.05, 0.1, 0.2, 0.4)):
    table = []
    for D, N in cells:
        acc = np.zeros(len(xs))
        for seed in range(12 * SEEDS):
            rng = np.random.default_rng(31 * D + N + seed)
            w, Z = draw(rng, D, N, P)
            g, f = grads(w, Z, rng.normal(size=(P, D)), k)
            top = -np.sort(-f["s"], axis=1)
            gap = np.mean(top[:, k - 1] - top[:, k])
            step = polar(g["R"])
            for i, x in enumerate(xs):                    # x = selected score change / boundary gap
                eta = x * gap / np.sqrt(D / k)
                new = forward(dict(w, R=w["R"] - eta * step), Z, k)["idx"]
                acc[i] += np.mean([set(a) != set(b) for a, b in zip(f["idx"], new)])
        table.append(acc / (12 * SEEDS))
        print(f"C D={D:4d} N={N:4d} flip share at step/gap {xs}: {np.round(table[-1], 3)}  slope {slope(xs, table[-1]):+.2f}")
    table = np.array(table)
    return slope(xs, table.mean(0)), float((table.max(0) / table.min(0)).max())


def main():
    a, predicted = part_a()
    b = part_b()
    c_slope, c_spread = part_c()
    checks = {
        "A upstream: rms(u) slope 0 in N": abs(a["A"][0]) < 0.03,
        "A upstream: rescaled = plain routed-change slope": abs(a["A"][1]) < 0.05,
        "A control flagged: member rows follow the touched share": abs(a["E"][0] - predicted) < 0.05 and a["E"][1] > 0.25,
        "B sparse: selected/all RMS slope 1/2 in N": abs(b[False][0] - 0.5) < 0.05,
        "B sparse: selected RMS = sqrt(D/k) within 15%": bool(np.all(np.abs(b[False][2] - 1) < 0.15)),
        "B control flagged: dense cotangent has no sqrt(N/k)": abs(b[True][0]) < 0.15,
        "C flips linear in the step": abs(c_slope - 1) < 0.2,
        "C flips collapse on step/gap within 2x": c_spread < 2,
    }
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"C pooled slope {c_slope:+.2f}, max spread across (D, N) {c_spread:.2f}x")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
