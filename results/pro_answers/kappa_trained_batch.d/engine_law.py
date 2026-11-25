"""Dump the dense proxy's base init (`Traced.base_values`, the limit's one source) and the readout's rule constants.

    python engine_law.py [vocab]   -> base_<vocab>.json
"""
import json
import resource
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[2]))
from experiments.demos import architecture_part   # noqa: E402


def main():
    vocab = int(sys.argv[1]) if len(sys.argv) > 1 else 50304
    cfg = replace(architecture_part.proxy("dense"), vocab=vocab)
    model = architecture_part.graph_model(cfg)
    run = architecture_part.run(cfg)
    out = {"vocab": vocab, "base": {k: float(v) for k, v in model.base_init.items()},
           "sizes": dict(model.shape.base), "eps": run.eps, "weight_decay": run.weight_decay,
           "rules": {k: str(model.rules[k].lr) + " | wd " + str(model.rules[k].weight_decay) + " | eps "
                     + str(model.rules[k].eps) for k in ("out.weight", "norm.weight")},
           "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    (HERE / f"base_{vocab}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:3000])


if __name__ == "__main__":
    main()
