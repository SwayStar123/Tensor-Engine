"""Whether more data per seed (batch) buys seeds: a case's run at its own batch and at a larger one, the same seeds;
per run, the seconds, the rows' verdicts, the seeds the power rule still asks and the largest per-seed slope variance.
Usage: python -m experiments.generic_conformance.counts KIND AXIS OPT SEEDS BATCH..."""
from __future__ import annotations

import json
import sys

import torch

from experiments.generic_conformance import harness
from experiments.generic_conformance.compare import OUT


def main(kind: str, axis: str, opt: str, seeds: str, *batches: str) -> None:
    torch.set_num_threads(1)
    case = harness.conformance_cases()[kind]
    own = harness.case_design(case)
    found = {}
    for batch in map(int, batches):
        r = harness.run(kind, axis, opt, harness.Design(own.ratios, int(seeds), (("batch", batch),)))
        statuses = [row.status for row in r.rows]
        gated = {(row.quantity, row.name) for row in r.rows if row.status != "undetermined"}
        key = max(gated & r.slope_var.keys(), key=r.slope_var.get)
        found[batch] = {"seconds": r.seconds, "statuses": {s: statuses.count(s) for s in sorted(set(statuses))},
                        "needed": max((row.needed or 0 for row in r.rows), default=0),
                        "worst_row": " ".join(key), "worst_slope_var": r.slope_var[key],
                        "failing": [f"{row.quantity} {row.name}" for row in r.rows if row.status == "fail"]}
        print(batch, found[batch], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"counts-{kind}-{axis}-{opt}.json").write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
