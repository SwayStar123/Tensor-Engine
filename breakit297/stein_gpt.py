"""STEIN_MEAN on a GPT's own gradient laws: engine R against the Monte Carlo ratio of expectations of the executed
Newton-Schulz divergence (tests/test_equivalents.py's sampler and Daleckii-Krein reference)."""
import math, sys
import numpy as np
from tests.step_constants_cases import predict
from tests.test_equivalents import _sample, _exact_divergence
from tensor_engine import MUON
from tensor_engine.model_zoo.models import gpt
from tensor_engine.use_kernels import dense

graph, base = gpt(2), {"vocab": 64, "ctx": 16, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
sc = predict(graph, MUON, base, {"width": 1.0}, 4, 8)
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
for key in [("W_v0", 0), ("W_o1", 0), ("W_k0", 0), ("W_down0", 0), ("W_up1", 0)]:
    p = sc.params[key]
    law, coh = p.law, p.law.coherence
    gram = dense(law.delta.gram if law.delta.gram is not None else coh.signals, coh.batch)
    rng = np.random.default_rng(2)
    num, den = [], []
    for _ in range(reps):
        g, x = _sample(law, rng)
        sm = _exact_divergence(g, x) @ gram
        num.append(float(np.sum(sm * sm.T))); den.append(float(np.trace(sm)))
    num, den = np.array(num), np.array(den)
    roe = law.uses * num.mean() / den.mean() ** 2
    cov = np.cov(np.vstack([num, den])) / reps
    gr = np.array([law.uses / den.mean() ** 2, -2 * law.uses * num.mean() / den.mean() ** 3])
    print(key, f"shape=({law.rows},{int(law.cols)},K={int(law.uses)}) engine R={p.response.shared:.4f} MC RoE={roe:.4f}±{math.sqrt(gr@cov@gr):.4f} short={1-p.response.shared/roe:.1%}")
