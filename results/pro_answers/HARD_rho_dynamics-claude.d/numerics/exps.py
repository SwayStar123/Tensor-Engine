"""Experiments E1..E5 + null. Usage: python exps.py <name>; writes out/<name>.json (list of records)."""
import json
import os
import sys
import time

import core

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]
TL = [0, 1, 2, 5, 20]


def rec(tag, res, **kw):
    return [dict(tag=tag, T=T, **kw, **m) for T, m in res.items() if m["D"] > 0]


def save(name, rows, t0):
    with open(os.path.join(OUT, name + ".json"), "w") as fh:
        json.dump(rows, fh)
    print(name, "done", len(rows), "rows", round(time.time() - t0), "s", flush=True)


def e1():
    t0, rows = time.time(), []
    L = 16
    for opt, tk, tl in [("sign", "lin", TL), ("null", "lin", [0, 1, 5]), ("adam", "lin", [1, 5]), ("sign", "he2", [1, 5])]:
        for n in [128, 512, 2048]:
            for s in SEEDS:
                r = core.run(n, L, L ** -0.5, L ** -0.5, tl, s, teacher_kind=tk, opt=opt)
                rows += rec("e1", r, n=n, L=L, opt=opt, teacher=tk, seed=s)
        print("e1", opt, tk, round(time.time() - t0), flush=True)
        save("e1", rows, t0)


def e2():
    t0, rows = time.time(), []
    n = 512
    for opt, tk in [("sign", "lin"), ("adam", "lin"), ("sign", "he2")]:
        for alpha in [0.5, 0.75, 1.0]:
            for L in [4, 8, 16, 32, 64]:
                for s in SEEDS:
                    r = core.run(n, L, L ** -alpha, L ** (alpha - 1), TL, s, teacher_kind=tk, opt=opt)
                    rows += rec("e2", r, n=n, L=L, alpha=alpha, opt=opt, teacher=tk, seed=s)
        print("e2", opt, tk, round(time.time() - t0), flush=True)
    L = 16  # c-independence of theta: vary c0 at fixed eta
    for opt in ["sign", "adam"]:
        for c0 in [0.25, 0.5, 1.0, 2.0, 4.0]:
            for s in SEEDS:
                r = core.run(n, L, c0 * L ** -0.5, L ** -0.5, TL, s, opt=opt)
                rows += rec("e2c", r, n=n, L=L, c0=c0, opt=opt, teacher="lin", seed=s)
    # eta-linearity of theta at fixed c
    for eta0 in [0.25, 0.5, 1.0, 2.0, 4.0]:
        for s in SEEDS:
            r = core.run(n, L, L ** -0.5, eta0 * L ** -0.5, TL, s)
            rows += rec("e2eta", r, n=n, L=L, eta0=eta0, opt="sign", teacher="lin", seed=s)
    save("e2", rows, t0)


def e3():
    t0, rows = time.time(), []
    n, T, B, P = 256, 5, 128, 64
    for opt in ["sign"]:
        for eta0 in [0.3, 3.0]:
            for L in [4, 8, 16, 32, 64]:
                for s in SEEDS:
                    for start in [0.0, 1.0]:
                        rho, hist = start, []
                        for it in range(14):
                            x = 1 + (L - 1) * max(rho, -0.9 / (L - 1))  # clip: law undefined for Q/D <= 0
                            c = (L * x) ** -0.5
                            eta = eta0 * L ** -0.5 * x ** 0.5
                            m = core.run(n, L, c, eta, [T], s, B=B, P=P, opt=opt)[T]
                            hist.append(dict(rho_in=rho, **m))
                            done = abs(m["rho"] - rho) < 1e-3 + 0.01 * abs(rho)
                            rho = m["rho"]
                            if done:
                                break
                        rows.append(dict(tag="e3", n=n, L=L, eta0=eta0, opt=opt, seed=s, start=start,
                                         converged=done, iters=len(hist), hist=hist))
            print("e3", eta0, round(time.time() - t0), flush=True)
            save("e3", rows, t0)


def e4():
    t0, rows = time.time(), []
    n = 256
    for opt, tk in [("sign", "lin"), ("sign", "he2"), ("adam", "lin")]:
        for alpha in [0.5, 1.0]:
            for L in [4, 16, 64]:
                for s in SEEDS:
                    r = core.run(n, L, L ** -alpha, L ** (alpha - 1), [1, 2, 5, 20], s, teacher_kind=tk, opt=opt, zero_w2=True)
                    rows += rec("e4", r, n=n, L=L, alpha=alpha, opt=opt, teacher=tk, seed=s)
    save("e4", rows, t0)


def e5():
    t0, rows = time.time(), []
    n = 256
    for L in [32, 64]:
        for alpha in [0.5, 1.0]:
            for tk in (["lin", "he2", "relu"] if L == 32 else ["lin"]):
                for B in [1, 256]:
                    for s in SEEDS:
                        r = core.run(n, L, L ** -alpha, L ** (alpha - 1), [1, 5, 20], s, B=B, teacher_kind=tk, want_cos=True)
                        rows += rec("e5", r, n=n, L=L, alpha=alpha, B=B, opt="sign", teacher=tk, seed=s)
        print("e5", L, round(time.time() - t0), flush=True)
    save("e5", rows, t0)


def e9():
    """Joint width/depth: deep net at several widths (alpha = 1/2 and 1); n=2048 at L=64 exceeded the memory limit."""
    t0, rows = time.time(), []
    L = 64
    for alpha in [0.5, 1.0]:
        for n in [128, 512, 1024]:
            for s in SEEDS:
                r = core.run(n, L, L ** -alpha, L ** (alpha - 1), [5], s, B=128, P=64)
                rows += rec("e9", r, n=n, L=L, alpha=alpha, opt="sign", teacher="lin", seed=s)
        print("e9", alpha, round(time.time() - t0), flush=True)
        save("e9", rows, t0)


def e3b():
    """Primary closed loop: eta depth-free, c = [L(1+(L-1)rho)]^-1/2 iterated to its fixed point."""
    t0, rows = time.time(), []
    n, B, P = 256, 128, 64
    for T, etas in [(1, [0.1, 0.3, 1.0]), (5, [0.1, 0.3, 1.0]), (20, [0.3, 1.0])]:
        for eta in etas:
            for L in [4, 8, 16, 32, 64]:
                for s in SEEDS:
                    for start in [0.0, 1.0]:
                        rho, hist = start, []
                        for it in range(10):
                            x = 1 + (L - 1) * max(rho, -0.9 / (L - 1))
                            m = core.run(n, L, (L * x) ** -0.5, eta, [T], s, B=B, P=P)[T]
                            hist.append(dict(rho_in=rho, **m))
                            done = abs(m["rho"] - rho) < 1e-3 + 0.01 * abs(rho)
                            rho = m["rho"]
                            if done:
                                break
                        rows.append(dict(tag="e3b", n=n, L=L, eta=eta, T=T, seed=s, start=start,
                                         converged=done, iters=len(hist), hist=hist))
            print("e3b", T, eta, round(time.time() - t0), flush=True)
            save("e3b", rows, t0)


def e3c():
    """E3b extended to L = 128, 256 (n=256: L >= n/2, joint-limit caveat) and to n=1024 at L=64."""
    t0, rows = time.time(), []
    B, P, T = 128, 64, 5
    for n, Ls in [(256, [128, 256])]:
        for eta in [0.1, 0.3, 1.0]:
            for L in Ls:
                for s in SEEDS:
                    for start in [0.0, 1.0]:
                        rho, hist = start, []
                        for it in range(10):
                            x = 1 + (L - 1) * max(rho, -0.9 / (L - 1))
                            m = core.run(n, L, (L * x) ** -0.5, eta, [T], s, B=B, P=P)[T]
                            hist.append(dict(rho_in=rho, **m))
                            done = abs(m["rho"] - rho) < 1e-3 + 0.01 * abs(rho)
                            rho = m["rho"]
                            if done:
                                break
                        rows.append(dict(tag="e3c", n=n, L=L, eta=eta, T=T, seed=s, start=start,
                                         converged=done, iters=len(hist), hist=hist))
            print("e3c", n, eta, round(time.time() - t0), flush=True)
            save("e3c", rows, t0)


def e2f():
    """eta depth-free, c = L^-alpha (open loop)."""
    t0, rows = time.time(), []
    n = 256
    for eta in [0.3, 1.0]:
        for alpha in [0.5, 1.0]:
            for L in [4, 8, 16, 32, 64]:
                for s in SEEDS:
                    r = core.run(n, L, L ** -alpha, eta, [1, 5, 20], s)
                    rows += rec("e2f", r, n=n, L=L, alpha=alpha, eta=eta, opt="sign", teacher="lin", seed=s)
    save("e2f", rows, t0)


def ehist():
    """Realized vs pooled: fixed init (seed 0), 6 data histories; and fixed history, 6 inits."""
    t0, rows = time.time(), []
    n, L = 256, 32
    for alpha in [0.5, 1.0]:
        for B in [1, 256]:
            for k in range(6):
                r = core.run(n, L, L ** -alpha, L ** (alpha - 1), [1, 5, 20], 0, B=B, data_seed=100 + k)
                rows += rec("hist", r, vary="history", alpha=alpha, B=B, k=k)
                r = core.run(n, L, L ** -alpha, L ** (alpha - 1), [1, 5, 20], 10 + k, B=B, data_seed=100)
                rows += rec("hist", r, vary="init", alpha=alpha, B=B, k=k)
    save("ehist", rows, t0)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()[name]()
