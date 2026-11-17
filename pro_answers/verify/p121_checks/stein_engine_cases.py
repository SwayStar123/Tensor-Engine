"""PR #297's Stein ratio (`step_constants.stein_shared` via `muon_spectrum_response(...).shared`, run from a checkout of
19e0e02e6 given as argv[1]) against executed Monte Carlo of the exact NS5 divergence on correlated-use laws. Decomposes
the engine's error into (i) the deterministic equivalent's error on the mean, engine vs K tr((E S_D M)^2) / tr(E S_D M)^2
with E S_D M from Monte Carlo, and (ii) the dropped fluctuation, that vs the ratio of expectations K E tr((S_D M)^2) /
(E tr S_D M)^2 (the quantity the consumer needs). Also P(T <= 0) (the infinite-mean mechanism of answer (41)), the
median of per-draw R, and the independent-input heuristic (answer (45)) as fresh inputs."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/tests")
from tests.test_equivalents import _law                       # noqa: E402
from tensor_engine.step_constants import muon_spectrum_response    # noqa: E402
from tensor_engine.use_kernels import dense                   # noqa: E402
from tensor_engine.errors import DerivationError              # noqa: E402
import ns                                                      # noqa: E402

DRAWS = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
CASES = [] if len(sys.argv) > 3 else [
    dict(rows=16, cols=16, uses=16, batch=2, rho=0.5, across=0.3),
    dict(rows=8, cols=8, uses=8, batch=2, rho=0.5, across=0.3),
    dict(rows=6, cols=6, uses=6, batch=2, rho=0.9, across=0.5),
    dict(rows=16, cols=8, uses=32, batch=4, rho=0.5, across=0.3),
    dict(rows=64, cols=16, uses=256, batch=16, rho=0.8, across=0.5),
    dict(rows=32, cols=32, uses=32, batch=4, rho=0.9, across=0.9, signals=0.5),
    dict(rows=48, cols=48, uses=48, batch=6, rho=0.5, across=0.3),
    dict(rows=24, cols=24, uses=8, batch=2, rho=0.95, across=0.9),
    dict(rows=64, cols=64, uses=64, batch=8, rho=0.5, across=0.3),
    dict(rows=64, cols=64, uses=256, batch=8, rho=0.5, across=0.3),
]
if len(sys.argv) > 3:
    CASES = [eval(c) for c in sys.argv[3:]]
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def root(a):
    w, v = np.linalg.eigh((a + a.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


for spec in CASES:
    law = _law(**spec)
    m, n, k = law.rows, int(law.cols), int(law.uses)
    try:
        engine = muon_spectrum_response(law).shared
    except DerivationError as e:
        print(f"{spec}: PR #297 refuses: {e}")
        continue
    coh = law.coherence
    gamma, s_in = dense(coh.signals, coh.batch), dense(coh.inputs, coh.batch)
    gram = dense(law.delta.gram if law.delta.gram is not None else coh.signals, coh.batch)
    lg, ls, mr = np.linalg.cholesky(gamma + 1e-12 * np.eye(k)), np.linalg.cholesky(s_in + 1e-12 * np.eye(k)), root(gram)
    rng = np.random.default_rng(7)
    chunk = max(1, min(DRAWS, 2_000_000 // (m * k + n * k + n * n)))
    ts, bs, tf, bf = [], [], [], []
    hsum = np.zeros((k, k))
    done = 0
    while done < DRAWS:
        size = min(chunk, DRAWS - done)
        delta = rng.standard_normal((size, m, k)) @ lg.T
        x = rng.standard_normal((size, n, k)) @ ls.T
        xf = rng.standard_normal((size, n, k)) @ ls.T
        g = delta @ np.swapaxes(x, 1, 2)
        _, s, vt = np.linalg.svd(g, full_matrices=True)
        c = ns.divergence_coeffs(s[:, :min(m, n)], m, n)
        for inputs, tl, bl in ((x, ts, bs), (xf, tf, bf)):
            w = (vt @ inputs) @ mr
            h = np.swapaxes(w, 1, 2) @ (c[:, :, None] * w)
            tl.append(np.trace(h, axis1=1, axis2=2))
            bl.append(np.einsum("bij,bij->b", h, h))
            if inputs is x:
                hsum += h.sum(0)
        done += size
    t, b, t2, b2 = map(np.concatenate, (ts, bs, tf, bf))
    hm = hsum / DRAWS
    mean_only = k * np.trace(hm @ hm) / np.trace(hm) ** 2
    roe = k * b.mean() / t.mean() ** 2
    cov = np.cov(np.vstack([b, t])) / t.size
    grad = np.array([k / t.mean() ** 2, -2 * k * b.mean() / t.mean() ** 3])
    se = float(np.sqrt(grad @ cov @ grad))
    fresh = k * b2.mean() / t2.mean() ** 2
    r = k * b / t ** 2
    print(f"{spec} m,n,K={m},{n},{k}: engine={engine:.4f} MC mean-only={mean_only:.4f} RoE={roe:.4f}±{se:.4f} "
          f"fresh-input RoE={fresh:.4f} median R={np.median(r):.4f} E[min(R,1e4)]={np.mean(np.minimum(r, 1e4)):.4f} "
          f"P(T<=0)={np.mean(t <= 0):.3g}  engine/RoE-1={engine / roe - 1:+.1%} DE err={engine / mean_only - 1:+.1%} "
          f"fluct={mean_only / roe - 1:+.1%}", flush=True)
    check(f"Jensen: MC mean-only <= RoE at {m},{n},{k}", mean_only <= roe + 3 * se)
print("FAILS:", fails)
