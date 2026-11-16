"""Routed-r2 referee simulation jobs (exact model, eta -> 0). Usage: python runs.py JOB; one line per point."""
import sys
import torch
from simb import cfg_of, mup_lam, run

torch.set_num_threads(1)


def show(tag, cfg, seeds, **kw):
    r = run(cfg, seeds, **kw)
    k = cfg["k"]
    print(f"{tag} rho={r['rho']:+.5f} +- {r['se']:.5f} (k-1)rho={r['rho'] * (k - 1):+.4f} +- {r['se'] * (k - 1):.4f} "
          f"wd2={r['wd2']:.4g} vd2={r['vd2']:.4g}", flush=True)


def fd(lam_name, Ds, seeds):
    """F = D, P = 4, V = 4, k = 2, kappa = 1/2, trained raw stream: the p78 joint-limit point."""
    for D in Ds:
        lam = mup_lam(D, D) if lam_name == "mup" else None
        show(f"fd {lam_name} D={D}", cfg_of(D, 4, 4, 2, 0.5, D, lam=lam), seeds(D), seed=D, bs=16 if D >= 256 else 256)


def p1frozen(V, gamma, Ds, seeds):
    """P117 Theorem 4A/4B: P = 1, frozen E, F = gamma D, k = 2, N = 4; equal steps and mu-P."""
    for D in Ds:
        F = max(1, round(gamma * D))
        Vd = V(D) if callable(V) else V
        for name, lam in (("equal", None), ("muP", mup_lam(D, F))):
            show(f"p1frozen V={Vd} gamma={gamma} {name} D={D} F={F}", cfg_of(D, Vd, 1, 2, 0.5, F, frozen_E=True, lam=lam),
                 seeds(D), seed=D, bs=16 if D >= 256 else 256)


def many(tag, ks, seeds, **kw):
    """Many members at fixed D, F, P, V (N = k / kappa)."""
    D, V, P, F, kappa = kw.pop("D", 2), kw.pop("V", 4), kw.pop("P", 1), kw.pop("F", 2), kw.pop("kappa", 0.5)
    for k in ks:
        show(f"{tag} D={D} V={V} P={P} F={F} kappa={kappa} k={k}", cfg_of(D, V, P, k, kappa, F, **kw), seeds, seed=k)


def mup_tangent(Ds, seeds):
    """P117 9.1: mean squared gate tangent per (position, member) under mu-P, trained vs frozen embedding, P = 1."""
    for D in Ds:
        for frozen in (False, True):
            show(f"mup_tangent frozen={frozen} D={D}", cfg_of(D, 4, 1, 2, 0.5, D, frozen_E=frozen, lam=mup_lam(D, D)),
                 seeds, seed=D, bs=8 if D >= 256 else 64)


X0 = torch.tensor([1.0, 0.5])
JOBS = {
    "fd_equal_small": lambda: fd("equal", [8, 16, 32, 64, 128], lambda D: 20000),
    "fd_equal_large": lambda: fd("equal", [256, 512], lambda D: {256: 12000, 512: 6000}[D]),
    "fd_mup_large": lambda: fd("mup", [256, 512], lambda D: {256: 8000, 512: 4000}[D]),
    "fd_mup": lambda: fd("mup", [16, 32, 64, 128, 256], lambda D: 12000 if D < 256 else 8000),
    "p1_V8": lambda: p1frozen(8, 1.0, [16, 32, 64, 128, 256], lambda D: 40000 if D < 128 else 15000),
    "p1_V8_256": lambda: p1frozen(8, 1.0, [256], lambda D: 12000),
    "p1_V8_g4": lambda: p1frozen(8, 0.25, [32, 128], lambda D: 40000 if D < 128 else 15000),
    "p1_V4": lambda: p1frozen(4, 1.0, [16, 64, 256], lambda D: 40000 if D < 128 else 15000),
    "p1_V2": lambda: p1frozen(2, 1.0, [16, 64], lambda D: 20000),
    "p1_Vbig": lambda: p1frozen(lambda D: 2 * D, 1.0, [16, 64, 128], lambda D: 20000),
    "many": lambda: [many("trained", [8, 32, 128], 20000), many("frozen", [8, 32, 128], 20000, frozen_E=True),
                     many("frozen_V2", [8, 64], 5000, V=2, frozen_E=True),
                     many("frozen_D1", [8, 64], 5000, D=1, frozen_E=True),
                     many("frozen_V3", [8, 32, 128], 40000, V=3, frozen_E=True)],
    "p107_id": lambda: many("p107_id", [16, 64, 256], 200000, F=1, frozen_E=True, phi="id", x0=X0),
    "norm": lambda: [many("norm2", [2], 50000, D=1, V=2, F=2, kappa=1.0, frozen_E=True, route="norm"),
                     many("norm2_adam", [2], 50000, D=1, V=2, F=2, kappa=1.0, frozen_E=True, route="norm",
                          opt=("adam", 1e-3)),
                     many("norm_trained", [8, 32, 128], 20000, route="norm"),
                     many("norm_trained_adam", [8, 32, 128], 20000, route="norm", opt=("adam", 0.1)),
                     many("raw_trained_adam", [8, 32, 128], 20000, opt=("adam", 0.1))],
    "norm_adam_eps1": lambda: many("norm_trained_adam_eps1", [32, 128, 512], 20000, route="norm", opt=("adam", 1.0)),
    "mup_tangent": lambda: mup_tangent([16, 64, 256, 512], 64),
}

if __name__ == "__main__":
    JOBS[sys.argv[1]]()
