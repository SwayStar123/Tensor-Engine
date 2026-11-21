"""Record the engine's predictions for the propagation cases (`tests/propagation_cases.py`) in
tests/golden/propagation_preregistered.json.

    python tools/propagation_prereg.py old      # BEFORE the reading is derived: both Assumptions.delta_propagation readings
    python tools/propagation_prereg.py old-posthoc  # the cases found after the rule changed (old engine only; post hoc)
    python tools/propagation_prereg.py derived-posthoc
    python tools/propagation_prereg.py derived-frontier [KEY ...]  # update only the (named) frontier rows in "derived"
    python tools/propagation_prereg.py derived  # the derived reading (adds the "derived" section; "old" is never touched)
    python tools/propagation_prereg.py derived-tp lora/sgd ...  # re-run only the named entries' limit rows in "derived"

"old" is the pre-registration (committed before any rule changed, so git holds its date). It records for each case x
optimizer the engine's exponents at the contractions under the 'spectral' (the default) and the 'independent' readings,
the Tensor Programs limit's verdict rows under both, and measured finite-width slopes (`validate.conformance`) where the
case's graph is executable.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

from tensor_engine import Assumptions, solve  # noqa: E402
from tests import propagation_cases as P  # noqa: E402
from tensor_engine.provenance import contractions  # noqa: E402

PATH = REPO / "tests" / "golden" / "propagation_preregistered.json"
PARTIAL = Path(tempfile.gettempdir()) / "propagation_prereg_partial.json"  # a long run's progress
MEASURED = {"mlp_readout": ({"in": 32, "hidden": 32, "out": 32}, {}, 1, 1),
            "transformer_unembed": ({"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}, {"stream": 2},
                                    1, 4),
            "gqa_fixed_kv": ({"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86, "kv_heads": 1},
                             {"stream": 2}, 1, 4)}


def measured(case: P.Case, optimizer_name: str) -> list:
    """Finite-width slopes at the contractions along width (`validate.conformance`): (quantity, name, measured, engine)."""
    from tensor_engine.validate import conformance
    base, depth, batch, seq = MEASURED[case.name]
    graph, optimizer = case.build(), P.OPTIMIZERS[optimizer_name]
    a = solve.resolve_assumptions(graph, solve._for(graph, optimizer, Assumptions(gradient_scale="init")))
    names = set()
    for op in contractions(graph, a):
        names |= {op.inputs[0].name, op.output.name, op.param.name}
    checks = conformance(graph, optimizer, "width", ratios=(1, 2, 4, 8), base=base,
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


ROBUST = 16     # full-count replica seeds of the particle-noise test: power 0.93 on the dropout residue (test_tp_particle_noise)


def tp_size(case: P.Case) -> dict:
    return {"robust": ROBUST, **({"virtual": 64, "sample": 256} if "stream" in case.base_depth else {})}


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


def derived_frontier(keys: list[str]) -> dict:
    """The named frontier rows (default: all of them)."""
    out = {}
    for key in keys or [f"{model}/{opt}" for model in P.FRONTIER for opt in ("adam", "muon")]:
        model, opt = key.split("/")
        out[key] = {"engine": P.snapshot(P.frontier_graph(model), P.OPTIMIZERS[opt], None, ())}
        print(key, flush=True)
    return out


def main() -> None:
    mode = sys.argv[1]
    data = json.loads(PATH.read_text()) if PATH.exists() else {}
    if mode == "old":
        if "old" in data:
            raise SystemExit("the pre-registration exists; it is never overwritten (restore it from git to redo it)")
        data["old"] = old()
    elif mode == "old-posthoc":
        data["old_posthoc"] = old_posthoc()
    elif mode == "derived-posthoc":
        data["derived_posthoc"] = derived_posthoc()
    elif mode == "derived-frontier":
        data["derived"].update(derived_frontier(sys.argv[2:]))
    elif mode == "derived":
        data["derived"] = derived()
    elif mode == "derived-tp":
        cases = {c.name: c for c in P.CASES}
        for key in sys.argv[2:]:
            name, opt = key.split("/")
            data["derived"][key]["tp"] = P.tp_rows(cases[name], opt, derived_assumptions(cases[name], None),
                                                   **tp_size(cases[name]))
    else:
        raise SystemExit(__doc__)
    PATH.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
