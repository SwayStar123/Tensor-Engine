"""The DeepSeek-V4.1 replica's release rules (`tools.formalization_map.release_rules`' engine arm, misses not applied) as
one row per (parameter, coefficient): its value, verification level, whether its parameter's gradient is read attained,
and the premises it rests on (`Verification.stated`, sorted). Stable row keys, so two checkouts or two configurations
diff line by line.

    python tools/release_rule_rows.py > a.tsv
    python tools/release_rule_rows.py --coherent-mixes > b.tsv   # every mix read coherent along its summed dims
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # this checkout, not the editable install

import torch  # noqa: E402

from experiments.models.frontier import REPLICAS  # noqa: E402
from experiments.release import arms  # noqa: E402
from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize, trace  # noqa: E402
from tensor_engine.assumptions import Assumptions  # noqa: E402
from tensor_engine.parameterization import COEFFICIENTS  # noqa: E402


def rows(coherent_mixes: bool) -> list[str]:
    rep = REPLICAS["deepseek_v41"]
    torch.manual_seed(0)
    traced = trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None,
                   {"idx": "BT"}, axes=rep.trace_axes)
    graph = traced.graph
    entries = tuple((op.output, tuple(d.name for d in op.attrs["over"])) for op in graph.ops if op.kind == "mix")
    d = derive_for(graph, ADAM, Assumptions(init_coherent=entries) if coherent_mixes else Assumptions())
    rules = parameterize(d, ADAM, MultiplierFree(), training=arms.engine_training(d))
    weak = d.unattained_grads[0]
    out = []
    for name in sorted(rules):
        rule = rules[name]
        gradient = "upper bound" if name in weak else "attained"
        for field in COEFFICIENTS:
            found = rule.verification.get(field) if rule.verification else None
            level, premises = (found.level.value, "; ".join(sorted(found.stated))) if found else ("-", "-")
            out.append(f"{name}\t{field}\t{getattr(rule, field)}\t{level}\t{gradient}\t{premises}")
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coherent-mixes", action="store_true", help="read every mix coherent at init")
    print("\n".join(rows(parser.parse_args(argv).coherent_mixes)))


if __name__ == "__main__":
    main()
