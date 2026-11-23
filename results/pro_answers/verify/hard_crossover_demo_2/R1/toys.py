"""New adversarial toys: measured optimum drift (seeds, paired SE) against the NSR prediction (independent feature
draws). Usage: python toys.py name [name ...]"""
import sys
import numpy as np
import core

U = lambda V: np.full(V, 1.0 / V)
TOYS = {
    # name: (cfg, opt, T, P, tau)
    "A1_unifV32_sign": (dict(V=32, p=U(32)), "sign", 128, 64, 1.0),
    "A2_unifV32_sign_tau4": (dict(V=32, p=U(32)), "sign", 128, 64, 4.0),
    "A3_unifV32_adam_tau.1_T256": (dict(V=32, p=U(32)), "adam", 256, 64, 0.1),
    "B1_zipfV512_sign": (dict(V=512, p=core.zipf(512)), "sign", 128, 64, 1.0),
    "B2_zipfV512_adam": (dict(V=512, p=core.zipf(512)), "adam", 128, 64, 1.0),
    "B3_zipfV512_sgd": (dict(V=512, p=core.zipf(512)), "sgd", 128, 64, 1.0),
    "C1_zipfV512_spike.3_tshare.5_adam_T256": (dict(V=512, p=core.zipf(512), spike=0.3, tshare=0.5), "adam", 256, 64, 1.0),
    "C2_unifV64_spike.5_sign": (dict(V=64, p=U(64), spike=0.5), "sign", 128, 64, 1.0),
    "D1_zipfV2048_adam_P256": (dict(V=2048, p=core.zipf(2048)), "adam", 128, 256, 1.0),
    "D2_zipf1.5V2048_sign_P256_tau.3": (dict(V=2048, p=core.zipf(2048, a=1.5, q=1.0)), "sign", 128, 256, 0.3),
    "E1_unifV256_sign_T32_tau.3": (dict(V=256, p=U(256)), "sign", 32, 64, 0.3),
    "E2_unifV256_adam_const": (dict(V=256, p=U(256), sched="const"), "adam", 128, 64, 1.0),
    "G1_orthV64_sign": (dict(V=64, p=U(64), feat="orth"), "sign", 128, 64, 1.0),
    "G2_orthV64_adam": (dict(V=64, p=U(64), feat="orth"), "adam", 128, 64, 1.0),
    "F1_teacherV2048_sign_P256": (dict(V=2048, p=core.zipf(2048), target="teacher"), "sign", 128, 256, 1.0),
}
WIDTHS = [64, 128, 256, 512]
SEEDS, DRAWS = 8, 2


def run(name):
    cfg, opt, T, P, tau = TOYS[name]
    cfg = dict(cfg, m=min(64, max(4, 4096 // cfg['V'])), nmax=max(WIDTHS))
    sched = cfg.get("sched", "demo")
    pred = np.zeros((DRAWS, len(WIDTHS)))
    meas = np.zeros((SEEDS, len(WIDTHS)))
    flags = []
    for i, n in enumerate(WIDTHS):
        for d in range(DRAWS):
            lam, Q2, e0, null = core.spectrum(cfg, n, 1000 + d)
            fn = lambda e: core.nsr(lam, Q2, e0, null, cfg["p"], n, e, opt, T, P, tau, sched=sched)
            pred[d, i], edge, _, _ = core.find_opt(fn)
        co = np.round(pred[:, i].mean()) + np.arange(-3.0, 3.01, 1.0)
        with np.errstate(all="ignore"):
            lc = np.log(core.simulate(cfg, n, 0, 2.0**co, opt, T, P, tau))
            o0 = co[int(np.argmin(np.where(np.isfinite(lc), lc, 1e3)))]
            fo = o0 + np.arange(-1.5, 1.501, 0.125)
            ll = np.log(np.stack([core.simulate(cfg, n, s, 2.0**fo, opt, T, P, tau) for s in range(SEEDS)]))
        for s in range(SEEDS):
            meas[s, i], edge = core.parab_opt(fo, ll[s])
            if edge:
                flags.append((n, s))
    k = np.diff(np.log2(WIDTHS))
    dm = np.diff(meas, axis=1) / k
    dp = np.diff(pred, axis=1) / k
    se = dm.std(0, ddof=1) / np.sqrt(SEEDS)
    print(f"== {name}: opt={opt} T={T} P={P} tau={tau} widths {WIDTHS}")
    print("   opt log2 eta0  measured:", " ".join(f"{v:+.3f}" for v in meas.mean(0)), " NSR:", " ".join(f"{v:+.3f}" for v in pred.mean(0)))
    print("   drift measured :", " ".join(f"{a:+.3f}±{b:.3f}" for a, b in zip(dm.mean(0), se)))
    print("   drift NSR      :", " ".join(f"{a:+.3f}" for a in dp.mean(0)), "  z:", " ".join(f"{(a-b)/c:+.1f}" for a, b, c in zip(dp.mean(0), dm.mean(0), se)))
    tot_m = (meas[:, -1] - meas[:, 0]) / np.log2(WIDTHS[-1] / WIDTHS[0])
    kk = np.log2(WIDTHS[-1] / WIDTHS[0])
    print(f"   secant {WIDTHS[0]}->{WIDTHS[-1]}: measured {tot_m.mean():+.3f}±{tot_m.std(ddof=1)/np.sqrt(SEEDS):.3f}  NSR {(pred[:, -1]-pred[:, 0]).mean()/kk:+.3f}"
          + (f"  EDGE {flags}" if flags else ""), flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
