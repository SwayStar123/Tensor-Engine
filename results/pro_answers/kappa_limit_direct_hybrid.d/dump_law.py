"""law.json: per variant the trained proxy's base init (`architecture_part.graph_model(cfg).base_init`) and layer pattern,
plus the rules' width exponents of init_std (the finite-width check's init). Traced at 8 positions (the base values are
the trace's draws, independent of the positions; 32 positions need 7 GB).

    python dump_law.py gdn kda dense     # one process per variant keeps the trace's 5 GB peak
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch

from experiments.demos import architecture_part, predictions
from experiments.release import arms

torch.set_num_threads(2)
out = Path(__file__).resolve().parent / "law.json"
found = json.loads(out.read_text()) if out.exists() else {}
variant = sys.argv[1]
cfg = predictions.proxy_config(variant, seq=8)
model = architecture_part.graph_model(cfg)
_, _, rules = arms.derived(cfg)
found[variant] = {"mixers": list(cfg.mixers), "base_init": model.base_init,
                  "init_width_exponent": {name: str(r.init_std) for name, r in rules.items() if r.init_std is not None},
                  "multiplier": {name: str(r.multiplier) for name, r in rules.items()}}
out.write_text(json.dumps(found, indent=1, sort_keys=True))
print(variant, cfg.mixers, len(model.base_init), "parameters")
