"""Break-it #259: does the derived first step (with ln_f reading the attention block) match execution when v carries a
drawn bias shared by growing heads? Control: the same graph without the bias. Same comparison as
tests/test_first_step_mhc.py::_misses (budget 15% Adam / 25% SGD plus two measured SEs)."""
import sys
import numpy as np
from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.step_constants_cases import hashed_seeds
sys.path.insert(0, "experiments/breakit_280_259")
import attend_shared_bias as asb

asb.FINAL = True
asb.NORM_O = len(sys.argv) > 5
kind, name, width, seeds = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
opt = {"adam": ADAM, "sgd": SGD}[name]
budget = {"adam": 0.15, "sgd": 0.25}[name]
BATCH, SEQ = 2, 8
g = asb.graph(kind)
d = derive_for(g, opt)
model = GraphModel(g, d, parameterize(d, opt), Shape(asb.BASE, _ratios_of({"width": width}), {}))
pred = step_constants(model, opt, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)
runs = [measure_first_step(g, opt, asb.BASE, {"width": width}, batch=BATCH, seq=SEQ, seed=s, derivation=d)
        for s in hashed_seeds(seeds, 91)]
meas = {k: np.array([r.gain[k] for r in runs]) for k in runs[0].gain}
for k, gains in sorted(meas.items()):
    m, se = gains.mean(), gains.std(ddof=1) / np.sqrt(len(gains))
    p = pred.params[k].gain if k in pred.params else 0.0
    miss = abs(p / m - 1) > budget + 2 * se / abs(m) if m else p != 0
    print(f"{kind} {name} w={width} {k[0]:>8}: pred {p:.4g} meas {m:.4g} (SE {se / abs(m):.1%}) ratio {p / m:.3f}"
          f"{'  MISS' if miss else ''}", flush=True)
