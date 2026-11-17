"""Direction of STEIN_MEAN's lower bound in the shipped consumers: raise every spectral step's Stein ratio R by a
factor (the mean-only bound is up to 29% low, so the truth is up to 1/0.71 = 1.41x higher) and see how function_space's
rms (documented a LOWER bound) and greedy (documented an UPPER bound) move."""
import dataclasses, math, sys
from tests.step_constants_cases import predict
from tensor_engine import MUON
from tensor_engine.model_zoo.models import gpt

graph, base = gpt(2), {"vocab": int(sys.argv[3]) if len(sys.argv) > 3 else 64, "ctx": 16, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
batch, seq = int(sys.argv[1]) if len(sys.argv) > 1 else 4, int(sys.argv[2]) if len(sys.argv) > 2 else 8
sc = predict(graph, MUON, base, {"width": 1.0}, batch, seq)
spectral = {k: p for k, p in sc.params.items() if p.response.shared is not None}
print("stated:", sorted({s.name for s in sc.stated}))
for k, p in spectral.items():
    print(k, "R=%.4f" % p.response.shared, "SF=%.4f" % p.shared_factor, "share=%.3f" % p.share, "logit_moment=%.3f" % p.logit_moment,
          "(v+1)/rows=%.3f" % ((sc.classes + 1) / p.law.rows), "mixed", p.mixed)
names = {k[0] for k in spectral}
for factor in (1.0, 1.1, 1.41, 2.0, 3.5):
    params = dict(sc.params)
    for k, p in spectral.items():
        params[k] = dataclasses.replace(p, response=dataclasses.replace(p.response, shared=p.response.shared * factor))
    alt = dataclasses.replace(sc, params=params)
    fa, fs = alt.function_space(names), alt.function_space()
    print(f"R x{factor}: spectral-group rms={fa['rms']:.6g} greedy={fa['greedy']:.6g} | all rms={fs['rms']:.6g} greedy={fs['greedy']:.6g}")
