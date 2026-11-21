"""Q2: T >= 2 tests of the horizon premise at c = c0/L, eta depth-free. python q2.py <stage>"""
import json, sys, time, warnings
import numpy as np
import torch
import lib
warnings.filterwarnings("ignore")
torch.set_num_threads(1)
stage = sys.argv[1]
fh = open(f"out/q2_{stage}.jsonl", "a")
t0 = time.time()
N, P = 512, 64
LAGS = [1 / 32, 1 / 8, 1 / 4, 1 / 2, 3 / 4]


def one(tag, L, c, eta, TL, seed, B=128, kind="lin", opt="sign", eta_out=0.05, n=N, **kw):
    net = lib.Net(n, L, 32, seed)
    probe = torch.randn(P, 32, generator=torch.Generator().manual_seed(77_000 + seed), dtype=lib.DT)
    r = lib.train(net, c, eta, TL, B, kind, opt, seed, {"probe": probe}, eta_out=eta_out, full=True, want_cos=True)
    d = r["diag"]
    for T in TL:
        m = r[T]["probe"]
        cos = np.array(m.pop("cos_aa"))
        m.pop("cos_xx")
        m.pop("c")
        lag = {}
        for fr in LAGS + [1 / L, (L - 1) / L]:
            k = max(1, round(fr * L))
            lag[f"{fr:.4f}"] = float(np.mean(np.diagonal(cos, k)))
        fh.write(json.dumps(dict(tag=tag, L=L, c=c, eta=eta, T=T, seed=seed, B=B, kind=kind, opt=opt, eta_out=eta_out, n=n,
                                 lag=lag, lag1=float(np.mean(np.diagonal(cos, 1))), eff1=d["eff_W1"], eff2=d["eff_W2"],
                                 Tmax=max(TL), loss_tr=d["loss"], agree=d["agree"], **kw, **m)) + "\n")
    fh.flush()


LS = [8, 16, 32, 64]
if stage == "main":  # (a) at c0 = 1, eta = 0.3
    for opt in ["sign", "adam"]:
        for B in [128, 1]:
            for kind in ["lin", "he2"]:
                for s in range(3):
                    for L in LS:
                        one("main", L, 1.0 / L, 0.3, [2, 5, 20], s, B=B, kind=kind, opt=opt, c0=1.0)
                print("main", opt, B, kind, round(time.time() - t0), flush=True)
if stage == "aux":
    for s in range(8):  # null at the same operating point
        for L in LS:
            one("null", L, 1.0 / L, 0.3, [2, 5, 20], s, opt="null", c0=1.0)
    print("null", round(time.time() - t0), flush=True)
    for s in range(3):  # (e) cross term: c = L^-1/2 vs 1/L, eta depth-free and eta = L^-1/2 (round-1 point)
        for L in LS:
            one("xhalf", L, L ** -0.5, 0.3, [2, 5], s, c0=1.0)
            one("xhalf_r1", L, L ** -0.5, L ** -0.5, [2, 5], s, c0=1.0)
    print("xhalf", round(time.time() - t0), flush=True)
    for c0 in [0.0625, 0.25, 4.0]:  # (b), (c)
        for opt in ["sign", "adam"]:
            for s in range(3):
                for L in LS:
                    one("c0", L, c0 / L, 0.3, [2, 5, 20], s, opt=opt, c0=c0)
        print("c0", c0, round(time.time() - t0), flush=True)
if stage == "break":  # (d) attempts to break the premise at c = 1/L, L = 32
    L = 32
    cfgs = [dict(eta=1.0), dict(eta=3.0), dict(eta=10.0), dict(eta=0.03), dict(eta=0.3, eta_out=1.0),
            dict(eta=0.3, kind="rand"), dict(eta=0.3, kind="rand", B=1), dict(eta=0.3, kind="rand", opt="adam"),
            dict(eta=0.3, kind="rand", opt="adam", B=1), dict(eta=3.0, kind="rand"), dict(eta=3.0, opt="adam"),
            dict(eta=3.0, kind="he2", B=1), dict(eta=0.3, kind="he2", B=1, opt="adam")]
    for i, cf in enumerate(cfgs):
        for s in range(3):
            one("break", L, 1.0 / L, cf.pop("eta") if False else cf["eta"], [5, 20], s, cfg=i, c0=1.0,
                **{k: v for k, v in cf.items() if k != "eta"})
        print("break", i, cf, round(time.time() - t0), flush=True)
