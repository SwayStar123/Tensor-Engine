"""F200-C01 part B: the DeepSeek-V4.1 replica's eps crossovers at the traced (float32) default eps, then with the
default-eps norm ops whose executed input dtype is bfloat16 (sites.json, from sites.py) re-read at bfloat16's eps.
The graph's attrs are edited in this script only (no engine patch): `_eps_crossovers` reads op.attrs["eps"]."""
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.frontier_rules import OPTIMIZERS  # noqa: E402
from experiments.models.frontier import REDUCED  # noqa: E402
from tensor_engine import derive_for, trace  # noqa: E402
from tensor_engine.objectives import CROSS_ENTROPY  # noqa: E402

model, optimizer, mode = sys.argv[1], sys.argv[2], sys.argv[3]   # mode: traced | executed | all_bf16
replica, opt = REDUCED[model], OPTIMIZERS[optimizer]
torch.manual_seed(0)
traced = trace(replica.build, lambda m: (torch.randint(0, 256, (2, replica.seq)),), None, {"idx": "BT"},
               axes=replica.trace_axes, objective=CROSS_ENTROPY)
BF16 = torch.finfo(torch.bfloat16).eps
sites = json.loads((Path(__file__).parent / "sites.json").read_text()).get(model, {}) if mode == "executed" else {}
ops = []
for op in traced.graph.ops:
    if not op.attrs.get("default_eps"):
        continue
    name = op.output.name
    hit = mode == "all_bf16" or (mode == "executed" and sites.get(name) == "torch.bfloat16")
    if mode == "executed" and name not in sites:
        print("UNMATCHED graph norm op", name, flush=True)
    if hit:
        op.attrs["eps"] = BF16
    ops.append((name, op.kind, op.attrs["eps"]))
start = time.time()
d = derive_for(traced.graph, opt)
out = {"model": model, "optimizer": optimizer, "mode": mode, "derive_seconds": time.time() - start, "norm_ops": ops,
       "crossovers": [{"tensor": c.tensor, "axis": c.axis, "holds": c.holds, "at": c.crossover,
                       "leading": str(c.leading), "dropped": str(c.dropped), "kind": c.kind}
                      for (direction, _), cs in d.crossovers.items() if direction == "forward" for c in cs]}
(Path(__file__).parent / f"crossovers_{model}_{optimizer}_{mode}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
