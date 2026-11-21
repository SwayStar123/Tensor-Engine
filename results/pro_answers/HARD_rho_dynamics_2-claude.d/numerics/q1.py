"""Q1: scan the loop map F(rho_in) -> rho_out with common random numbers. python q1.py small|big"""
import json, sys, time, warnings
import numpy as np
import torch
import lib
warnings.filterwarnings("ignore")
torch.set_num_threads(1)
CASES = {  # name: (T, eta, L, failing seed, rho range)
    "A": (5, 0.3, 16, 2, 0.2), "E": (20, 0.3, 32, 1, 0.3), "B": (5, 0.3, 64, 1, 0.2),
    "C": (5, 0.3, 256, 1, 0.2), "D": (5, 1.0, 256, 0, 0.6),
}
stage = sys.argv[1]
fh = open(f"out/q1_{stage}.jsonl", "a")
t0 = time.time()


def scan(case, n, seeds, npts, tag="grid", B=128, data_seed=None):
    T, eta, L, _, hi = CASES[case]
    for s in seeds:
        for r in np.linspace(0, hi, npts):
            m = lib.F(n, L, eta, T, s, float(r), B=B, data_seed=data_seed)
            fh.write(json.dumps(dict(case=case, tag=tag, n=n, seed=s, B=B, dseed=data_seed, **m)) + "\n")
        fh.flush()
        print(case, tag, n, s, B, round(time.time() - t0), flush=True)


def solve(case, n, s):
    T, eta, L, _, hi = CASES[case]
    f = lambda r: lib.F(n, L, eta, T, s, r)["rho"]
    lo, hi_ = 0.0, 1.0
    glo, ghi = f(lo) - lo, f(hi_) - hi_
    hist = []
    for _ in range(14):
        mid = (lo + hi_) / 2
        gm = f(mid) - mid
        hist.append((mid, gm))
        if gm > 0:
            lo = mid
        else:
            hi_ = mid
    r, dh = 0.0, []
    for _ in range(16):  # damped iteration
        r = 0.5 * r + 0.5 * f(r)
        dh.append(r)
    fh.write(json.dumps(dict(case=case, tag="solve", n=n, seed=s, g0=glo, g1=ghi, bis=hist, damped=dh)) + "\n")
    fh.flush()


if stage == "small":
    scan("A", 256, range(6), 41)
    scan("E", 256, range(5), 31)
    scan("B", 256, range(5), 26)
    for case in "AEB":
        for s in range(5):
            solve(case, 256, s)
    scan("A", 256, [2], 41, tag="B1024", B=1024)
    scan("E", 256, [1], 31, tag="B1024", B=1024)
    for ds in (100, 101, 102):
        scan("A", 256, [2], 41, tag="dseed", data_seed=ds)
    scan("C", 256, range(3), 21)
    scan("D", 256, range(2), 17)
    for case in "CD":
        solve(case, 256, CASES[case][3])
if stage == "big":
    scan("A", 1024, [2, 0, 1], 41)
    scan("A", 2048, [2], 21)
    scan("E", 1024, [1], 16)
if stage == "bigB":
    scan("B", 1024, [1, 0], 26)
    scan("A", 1024, [3, 4], 41)
if stage == "rest":
    scan("A", 256, [2], 41, tag="B1024", B=1024)
    for ds in (100, 101):
        scan("A", 256, [2], 41, tag="dseed", data_seed=ds)
    for case, s, lo, hi, npts in [("A", 2, 0.045, 0.060, 31), ("E", 1, 0.105, 0.125, 21), ("B", 4, 0.060, 0.084, 25)]:
        T, eta, L, _, _ = CASES[case]
        for r in np.linspace(lo, hi, npts):
            m = lib.F(256, L, eta, T, s, float(r))
            fh.write(json.dumps(dict(case=case, tag="zoom", n=256, seed=s, B=128, dseed=None, **m)) + "\n")
        fh.flush()
        print("zoom", case, round(time.time() - t0), flush=True)
    scan("E", 256, [1], 16, tag="B1024", B=1024)
    scan("C", 256, [1], 11)
    scan("D", 256, [0], 9)
if stage == "fin":
    T, eta, L, _, hi = CASES["B"]
    for s_, lo in ((1, 14), (0, 0)):
        for r in np.linspace(0, hi, 26)[lo:]:
            m = lib.F(1024, L, eta, T, s_, float(r))
            fh.write(json.dumps(dict(case="B", tag="grid", n=1024, seed=s_, B=128, dseed=None, **m)) + "\n")
            fh.flush()
        print("B 1024", s_, round(time.time() - t0), flush=True)
    scan("E", 1024, [1], 16)
    scan("A", 2048, [2], 21)
