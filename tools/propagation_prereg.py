"""Record the engine's predictions for the propagation cases (`tests/propagation_cases.py`) in
tests/golden/propagation_preregistered.json.

    python tools/propagation_prereg.py old      # BEFORE the reading is derived: both Assumptions.delta_propagation readings
    python tools/propagation_prereg.py old-frontier  # redo the frontier entries of "old" (old engine only)
    python tools/propagation_prereg.py old-posthoc  # the cases found after the rule changed (old engine only; post hoc)
    python tools/propagation_prereg.py derived-posthoc
    python tools/propagation_prereg.py derived-frontier  # the frontier entries of "derived" only
    python tools/propagation_prereg.py derived  # the derived reading (adds the "derived" section; "old" is never touched)

"old" is the pre-registration (committed before any rule changed, so git holds its date). It records for each case x
optimizer the engine's exponents at the contractions under the 'spectral' (the default) and the 'independent' readings,
the Tensor Programs limit's verdict rows under both, and measured finite-width slopes (`validate.conformance`) where the
case's graph is executable.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tensor_engine import Assumptions  # noqa: E402
from tests import propagation_cases as P  # noqa: E402
from tensor_engine.provenance import contractions  # noqa: E402

PATH = REPO / "tests" / "golden" / "propagation_preregistered.json"
PARTIAL = Path("/tmp/claude-0/t9/prereg_partial.json")     # progress of a long run, not part of the repo
MEASURED = {"mlp_readout": ({"in": 32, "hidden": 32, "out": 32}, {}, 1, 1),
            "transformer_unembed": ({"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}, {"stream": 2},
                                    1, 4),
            "gqa_fixed_kv": ({"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86, "kv_heads": 1},
                             {"stream": 2}, 1, 4)}


def measured(case: P.Case, optimizer_name: str) -> list:
    """Finite-width slopes at the contractions along width (`validate.conformance`): (quantity, name, measured, engine)."""
    from tensor_engine.validate import conformance
    base, depth, batch, seq = MEASURED[case.name]
    names = set()
    for op in contractions(case.build()):
        names |= {op.inputs[0].name, op.output.name, op.param.name}
    checks = conformance(case.build(), P.OPTIMIZERS[optimizer_name], "width", ratios=(1, 2, 4, 8), base=base,
                         base_depth=depth, batch=batch, seq=seq, seeds=3, gradient_scale="init")
    return [[c.quantity, c.name, round(c.measured, 3), round(c.engine, 3)] for c in checks if c.name in names]


def derived_assumptions(case: P.Case, reading: str | None) -> Assumptions:
    kwargs = dict(case.assumptions)
    if reading is not None:
        kwargs["delta_propagation"] = reading
    return Assumptions(**kwargs)


def tp_wanted(case: P.Case, opt: str) -> bool:
    """The Tensor Programs limit is run for every case that has one under SGD, and under Adam only for the small graphs
    (a deep transformer under Adam takes ~15 minutes per run)."""
    return case.base is not None and (opt == "sgd" or "stream" not in case.base_depth)


def tp_size(case: P.Case) -> dict:
    return {"virtual": 64, "sample": 256} if "stream" in case.base_depth else {}


def old() -> dict:
    """Only on the engine as of the pre-registration commit (it passes `Assumptions.delta_propagation`, removed since)."""
    out = json.loads(PARTIAL.read_text()) if PARTIAL.exists() else {}
    for case in P.CASES:
        for opt in ("sgd", "adam"):
            if f"{case.name}/{opt}" in out:
                continue
            t0 = time.time()
            entry = {"why": case.why, "readings": {}}
            for reading in ("spectral", "independent"):
                a = derived_assumptions(case, reading)
                graph = case.build()
                entry["readings"][reading] = {"engine": P.snapshot(graph, P.OPTIMIZERS[opt], a)}
                if tp_wanted(case, opt):
                    entry["readings"][reading]["tp"] = P.tp_rows(case, opt, a, **tp_size(case))
            if case.name in MEASURED:
                entry["measured_width_slopes"] = measured(case, opt)
            out[f"{case.name}/{opt}"] = entry
            PARTIAL.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
            print(f"{case.name}/{opt}  {time.time() - t0:.0f}s", flush=True)
    out.update(old_frontier())
    return out


def old_frontier() -> dict:
    """The frontier replicas under both readings (derived without an init-independence requirement, as
    `tests/test_frontier_replicas.py` does)."""
    out = {}
    for model in P.FRONTIER:
        for opt in ("adam", "muon"):
            entry = {"why": f"frontier replica {model}", "readings": {}}
            for reading in ("spectral", "independent"):
                entry["readings"][reading] = {"engine": P.snapshot(P.frontier_graph(model), P.OPTIMIZERS[opt],
                                                                   derived_assumptions(P.Case("", None, ""), reading), ())}
            out[f"{model}/{opt}"] = entry
            print(f"{model}/{opt}", flush=True)
    return out


def derived() -> dict:
    out = {}
    for case in P.CASES:
        for opt in ("sgd", "adam"):
            graph = case.build()
            entry = {"engine": P.snapshot(graph, P.OPTIMIZERS[opt], derived_assumptions(case, None))}
            if tp_wanted(case, opt):
                entry["tp"] = P.tp_rows(case, opt, derived_assumptions(case, None), **tp_size(case))
            if case.name in MEASURED:
                entry["measured_width_slopes"] = measured(case, opt)
            out[f"{case.name}/{opt}"] = entry
            print(f"{case.name}/{opt}", flush=True)
    out.update(derived_frontier())
    return out


POSTHOC_OPTIMIZERS = ("adam", "sgd", "muon")


def old_posthoc() -> dict:
    """The post-hoc cases under both readings, on the old engine only (it passes `Assumptions.delta_propagation`)."""
    out = {}
    for case in P.POSTHOC:
        for opt in POSTHOC_OPTIMIZERS:
            out[f"{case.name}/{opt}"] = {"why": case.why, "readings": {
                reading: {"engine": P.snapshot(case.build(), P.OPTIMIZERS[opt], derived_assumptions(case, reading), ())}
                for reading in ("spectral", "independent")}}
    return out


def derived_posthoc() -> dict:
    return {f"{case.name}/{opt}": {"engine": P.snapshot(case.build(), P.OPTIMIZERS[opt], Assumptions(**case.assumptions), ())}
            for case in P.POSTHOC for opt in POSTHOC_OPTIMIZERS}


def derived_frontier() -> dict:
    out = {}
    for model in P.FRONTIER:
        for opt in ("adam", "muon"):
            out[f"{model}/{opt}"] = {"engine": P.snapshot(P.frontier_graph(model), P.OPTIMIZERS[opt], None, ())}
            print(f"{model}/{opt}", flush=True)
    return out


def main() -> None:
    mode = sys.argv[1]
    data = json.loads(PATH.read_text()) if PATH.exists() else {}
    if mode == "old":
        if "old" in data:
            raise SystemExit("the pre-registration exists; it is never overwritten (restore it from git to redo it)")
        data["old"] = old()
    elif mode == "old-frontier":
        # the first pre-registration derived the replicas with the test graphs' depth-independence requirement, under which
        # no reading is feasible for three of them (errors recorded); this redoes only those entries, on the old engine
        data["old"].update(old_frontier())
    elif mode == "old-posthoc":
        data["old_posthoc"] = old_posthoc()
    elif mode == "derived-posthoc":
        data["derived_posthoc"] = derived_posthoc()
    elif mode == "derived-frontier":
        data["derived"].update(derived_frontier())
    elif mode == "derived":
        data["derived"] = derived()
    else:
        raise SystemExit(__doc__)
    PATH.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
