"""Metamorphic equivalence: the same computation written two ways must get the same rules.

    python -m experiments.archfuzz.metamorphic --seeds 0:1200 --out results/archfuzz/rewrites --jobs 4
    python -m experiments.archfuzz.report results/archfuzz/rewrites

For each synthesized module and each class of rewrite it admits (`synth.rewrites`: fused or separate qkv, nn.MultiheadAttention
or a hand-written attention, Linear or a 1x1 convolution, ...), both writings are built, the original's parameters are
copied into the rewrite (`Rewrite.transfer`) and their outputs compared: a rewrite that is not the same function is the
generator's bug, never a finding. Then, per optimizer, the rules of corresponding parameters are compared coefficient
by coefficient, exactly (exponents are exact rationals: no statistic, so no band).
Kinds: pass; mismatch (a coefficient differs); split (one parameter rewritten as several whose rules differ among
themselves, the one rule equal to some of them); asymmetry (one writing is refused or crashes, the other is not);
refusal (both refused).
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch

from tensor_engine import derive_for, parameterize
from tensor_engine.parameterization import COEFFICIENTS

from . import gate, run, synth

TOLERANCE = 1e-4        # of the outputs' largest entry: float32 round-off of a reordered sum, not a different function


def _output(case, model: torch.nn.Module) -> torch.Tensor:
    torch.manual_seed(0)
    inputs = case.example(model)
    return model.eval()(*inputs)


def same_function(original, rewritten, transfer: Callable) -> tuple[bool, dict[str, tuple[str, ...]]]:
    """Whether the two cases' base builds agree on the example once the original's parameters are transferred, and
    the parameter correspondence."""
    base = {axis: values[0] for axis, values in original.axes.items()}
    torch.manual_seed(0)
    a, b = original.build(**base), rewritten.build(**base)
    with torch.no_grad():
        mapping = transfer(a, b)
        ya, yb = _output(original, a), _output(rewritten, b)
    return ya.shape == yb.shape and bool((ya - yb).abs().max() <= TOLERANCE * ya.abs().max()), mapping


def _rules(traced, name: str) -> dict:
    """An optimizer's rules, or its failure's outcome (`run.error_signature`)."""
    optimizer, stage = gate.OPTIMIZERS[name], "derive"
    try:
        with run.time_limit(run.OPTIMIZER_SECONDS):
            derivation = derive_for(traced.graph, optimizer)
            stage = "rules"
            return {"kind": "ok", "rules": parameterize(derivation, optimizer)}
    except Exception as error:
        return run.failed(stage, error)


def writing(spec, optimizers) -> tuple[dict, tuple | None, dict[str, dict]]:
    """One writing: its trace outcome, (case, traced) and each optimizer's rules (`_rules`); after one optimizer
    times out the rest are listed as that timeout, not run (as `run.trial`)."""
    outcome, traced = run.model(spec)
    rules, slow = {}, None
    for name in optimizers if traced else ():
        rules[name] = slow or _rules(traced[1], name)
        if rules[name]["kind"] == "timeout":
            slow = rules[name]
    return outcome, traced, rules


def differences(rules: dict, rewritten: dict, mapping: dict[str, tuple[str, ...]]) -> tuple[list[str], list[str]]:
    """(mismatches, splits) of the corresponding parameters' coefficients, each as ``field param: value != values``."""
    mismatches, splits = [], []
    for name, others in sorted(mapping.items()):
        for field in COEFFICIENTS:
            value, values = getattr(rules[name], field), [getattr(rewritten[other], field) for other in others]
            if all(v == value for v in values):
                continue
            line = f"{field} {name}: {value} != {', '.join(f'{o} {v}' for o, v in zip(others, values))}"
            (splits if value in values else mismatches).append(line)
    return mismatches, splits


def compare(original: tuple, rewrite, plant: Callable | None = None) -> dict:
    """One rewrite's record against the ``original`` writing (`writing`); ``plant`` mutates the rewritten side's
    rendered rules (a planted control)."""
    outcome, traced, rules = original
    record = {"rewrite": rewrite.name, "rewritten": synth.to_json(rewrite.spec),
              "constructs": [f"rewrite:{rewrite.name}"], "optimizers": {}}
    rewritten_outcome, rewritten_traced, rewritten_rules = writing(rewrite.spec, tuple(rules) if traced else ())
    if traced is None or rewritten_traced is None:
        record["model"] = _one_sided("trace", outcome, rewritten_outcome, rewrite.name)
        return record
    try:
        same, mapping = same_function(traced[0], rewritten_traced[0], rewrite.transfer)
    except Exception as error:      # a transfer that does not fit its modules is the generator's bug too
        same, mapping = False, f"{type(error).__name__}: {error}"
    if not same:
        record["model"] = {"kind": "crash", "stage": "synth", "signature": f"not_equivalent:{rewrite.name}",
                           "detail": f"the rewrite computes a different function (the generator's bug): {mapping}"}
        return record
    record["model"] = {"kind": "ok"}
    for name, a in rules.items():
        b = rewritten_rules[name]
        if "rules" not in a or "rules" not in b:
            record["optimizers"][name] = _one_sided(a.get("stage") or b.get("stage"), a, b, rewrite.name)
            continue
        mismatches, splits = differences(a["rules"], b["rules"] if plant is None else plant(dict(b["rules"])), mapping)
        kind = "mismatch" if mismatches else "split" if splits else "pass"
        record["optimizers"][name] = {"kind": kind, "findings": mismatches or splits}
        if kind != "pass":      # the coefficients are in the findings: which differ depends on the optimizer
            record["optimizers"][name]["signature"] = f"{kind}:{rewrite.name}"
    return record


def _one_sided(stage: str, original: dict, rewritten: dict, name: str) -> dict:
    """The outcome when a writing fails at ``stage``: both the same way is the module's own refusal or crash, a
    timeout of either is a timeout (a resource limit, no finding); otherwise one alone, or each differently, is an
    asymmetry of the rewrite."""
    slow = next((o for o in (original, rewritten) if o["kind"] == "timeout"), None)
    if slow or original.get("signature") == rewritten.get("signature"):
        return slow or original
    side = "rewritten" if original["kind"] == "ok" else "original" if rewritten["kind"] == "ok" else "both"
    failures = " | ".join(o["signature"] for o in (original, rewritten) if "signature" in o)
    return {"kind": "asymmetry", "stage": stage, "signature": f"asymmetry:{name}:{side}:{failures}",
            "detail": " | ".join(o.get("detail", "ok") for o in (original, rewritten))}


def _records(seed: int, optimizers) -> list[dict]:
    spec = synth.sample(seed)
    first = {}
    for rewrite in synth.rewrites(spec):
        first.setdefault(rewrite.name, rewrite)
    if not first:
        return []
    original = writing(spec, optimizers)
    slow = next((rules for rules in original[2].values() if rules["kind"] == "timeout"), None)
    if slow:
        return [{"seed": seed, "constructs": [], "model": {"kind": "ok"}, "optimizers": dict.fromkeys(optimizers, slow)}]
    return [compare(original, rewrite) | {"seed": seed, "spec": synth.to_json(spec)} for rewrite in first.values()]


def trial(seed: int, optimizers=tuple(gate.OPTIMIZERS)) -> list[dict]:
    """The records of one synthesized module's rewrites, the first site of each class (every site of a deep module
    costs hours of derivations): one empty record if it admits none, only the timeout if the original's derivation
    times out (each rewrite's would too), and a crash record if the generator or the comparison itself raises."""
    torch.set_num_threads(1)
    try:
        records = _records(seed, optimizers)
    except Exception as error:
        return [{"seed": seed, "constructs": [], "model": run.failed("synth", error), "optimizers": {}}]
    return records or [{"seed": seed, "constructs": [], "model": {"kind": "ok"}, "optimizers": {}}]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default="0:100", help="first:stop")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--optimizers", default=",".join(gate.OPTIMIZERS))
    args = parser.parse_args()
    first, stop = map(int, args.seeds.split(":"))
    run.run(range(first, stop), args.out, args.jobs, run.progress, partial(trial, optimizers=args.optimizers.split(",")))
