"""Metamorphic equivalence: the same computation written two ways must get the same rules.

    python -m experiments.archfuzz.metamorphic --seeds 0:300 --out results/archfuzz/rewrites --jobs 4
    python -m experiments.archfuzz.report results/archfuzz/rewrites

For a synthesized module and a rewrite of it (`synth.rewrites`), in this order:
  1. `established`: before anything is traced, at every size the trace builds, the rewritten module's parameters
     are exactly the images of the original's (`Rewrite.transfer`), and on several inputs both give the same output
     and gradients that map the same way. A rewrite that fails is the generator's bug, never a finding.
  2. `transported`: the rewritten writing is traced with the original's init carried over by the transfer, so both
     have one init law (natively nn.MultiheadAttention draws Xavier where a Linear draws fan-in uniform, and a
     concatenated input doubles a Linear's fan-in).
  3. Per optimizer, corresponding parameters' rules are compared coefficient by coefficient, exactly. A difference
     is a mismatch only if the optimizer's executed step commutes with the rewrite, by a numerical spot check
     (`commutes`: two steps of each writing at the base sizes end at parameters that still map, each within a
     tolerance of its own update); a packed weight under a whole-matrix step need not equal its parts.
Kinds: pass; mismatch; noncommuting (rules differ, and so do the steps); split (one parameter rewritten as several
whose rules differ among themselves, the one rule equal to some); asymmetry (one writing is refused or crashes, the
other is not); refusal (both, alike); timeout.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine import EngineOptimizer, derive_for, parameterize
from tensor_engine.parameterization import COEFFICIENTS
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import BASE_EPS

from . import gate, run, synth

TOLERANCE = 1e-4        # of the largest entry compared: float32 round-off of a reordered sum, not a different function
INPUTS = 3              # the inputs each size is compared on
# `commutes`: the steps taken, the mapped difference allowed of a parameter's own update, and the least update
# (of the largest) it is compared at
STEPS, STEP_TOLERANCE, STEP_FLOOR = 2, 1e-2, 1e-3
LIMIT = 900             # seconds one rewrite's record may take (`run.supervised`)


def sizes(case) -> list[dict]:
    """The sizes `tensor_engine.trace` builds: the base, and each axis at its second value and its geometric third."""
    base = {axis: low for axis, (low, _) in case.axes.items()}
    return [base] + [base | {axis: size} for axis, (low, high) in case.axes.items()
                     for size in (high, high * high // low)]


def _close(a: torch.Tensor, b: torch.Tensor, scale: float) -> bool:
    return a.shape == b.shape and (a - b).abs().max().item() <= TOLERANCE * scale


def _mapped(source: torch.nn.Module, holder: torch.nn.Module, values: dict, transfer: Callable) -> dict:
    """``values`` (per parameter of ``source``'s writing) carried through ``transfer`` into ``holder``'s writing."""
    with torch.no_grad():
        for name, p in source.named_parameters():
            p.copy_(values[name])
        transfer(source, holder)
    return {name: p.detach().clone() for name, p in holder.named_parameters()}


def established(original, rewritten, transfer: Callable) -> tuple[str | None, dict[str, tuple[str, ...]]]:
    """Why the rewrite is not the same function (None: it is, at every size of `sizes` and on `INPUTS` inputs), and
    the parameter correspondence."""
    mapping = {}
    for size in sizes(original):
        a, b = original.build(**size).eval(), rewritten.build(**size).eval()
        with torch.no_grad():
            mapping = transfer(a, b)
        images = {n for others in mapping.values() for n in others}
        if (set(mapping) != set(dict(a.named_parameters())) or images != set(dict(b.named_parameters()))
                or not all(mapping.values())):
            return f"at {size}: the transfer leaves a parameter of one writing unmapped", mapping
        for draw in range(INPUTS):
            torch.manual_seed(draw)
            inputs = original.example(a)
            ya, yb = a(*inputs), b(*inputs)
            if not _close(ya, yb, ya.abs().max().item()):
                return f"at {size}, input {draw}: the outputs differ", mapping
            cotangent = torch.randn(ya.shape, generator=torch.Generator().manual_seed(draw))
            grads = []
            for model, y in ((a, ya), (b, yb)):
                model.zero_grad()
                (y * cotangent).sum().backward()
                grads.append({n: torch.zeros_like(p) if p.grad is None else p.grad.clone()
                              for n, p in model.named_parameters()})
            carried = _mapped(original.build(**size), rewritten.build(**size), grads[0], transfer)
            scale = 10 * max(g.abs().max().item() for g in grads[1].values())    # one scale: a key bias's is round-off
            if not all(_close(carried[name], grads[1][name], scale) for name in carried):
                return f"at {size}, input {draw}: the gradients do not map as the parameters do", mapping
    return None, mapping


def transported(original, rewritten, transfer: Callable):
    """The rewritten case, each build initialised as the original's and carried over: one init law for both."""
    def build(**size):
        a, b = original.build(**size), rewritten.build(**size)
        with torch.no_grad():
            transfer(a, b)
        return b
    return replace(rewritten, build=build)


def _stepped(case, traced, rules, optimizer, model: torch.nn.Module) -> None:
    """`STEPS` executed steps of ``model`` at the trace's base sizes (every rule's factor is 1 there: the step is the
    optimizer's alone) on a fixed linear loss, each module whose mode selects its function in its traced mode (setup
    refuses another forward)."""
    traced.hold_modes(model)
    base = {axis: traced.bases[axis] for axis in traced.build_axes}
    stepper = EngineOptimizer(traced.param_groups(model, rules, base, 1e-2, BASE_EPS, optimizer=optimizer,
                                                  base_betas=DEFAULT_BETAS))
    for step in range(STEPS):
        torch.manual_seed(step)
        y = model(*case.example(model))
        stepper.zero_grad()
        (y * torch.randn(y.shape, generator=torch.Generator().manual_seed(step))).sum().backward()
        stepper.step()


def commutes(original: tuple, rewritten: tuple, name: str, transfer: Callable) -> bool:
    """A numerical spot check, not a proof, that ``name``'s executed step is the same on both writings ((case, traced,
    rules) each): from mapped parameters, after `STEPS` steps at the base sizes every stepped parameter still maps,
    within `STEP_TOLERANCE` of its own update (of `STEP_FLOOR` of the largest update, for one that barely moves)."""
    case, traced, _ = original
    base = {axis: traced.bases[axis] for axis in traced.build_axes}
    torch.manual_seed(0)
    a, b, holder = case.build(**base).eval(), rewritten[0].build(**base).eval(), rewritten[0].build(**base)
    with torch.no_grad():
        transfer(a, b)
    before = {n: p.detach().clone() for n, p in b.named_parameters()}
    for side, model in ((original, a), (rewritten, b)):
        _stepped(*side, gate.OPTIMIZERS[name], model)
    expected = _mapped(a, holder, {n: p.detach() for n, p in a.named_parameters()}, transfer)
    after = dict(b.named_parameters())
    moved = {n: (after[n] - before[n]).abs().max().item() for n in before}
    floor = STEP_FLOOR * max(moved.values())
    return all((after[n] - expected[n]).abs().max().item() <= STEP_TOLERANCE * max(moved[n], floor) for n in before)


def _rules(traced, name: str) -> dict:
    """An optimizer's rules, or its failure's outcome (`run.error_signature`)."""
    optimizer, stage = gate.OPTIMIZERS[name], "derive"
    try:
        derivation = derive_for(traced.graph, optimizer)
        stage = "rules"
        return {"kind": "ok", "rules": parameterize(derivation, optimizer)}
    except Exception as error:
        return run.failed(stage, error)


def writing(case, optimizers) -> tuple[dict, object, dict[str, dict]]:
    """One writing: its trace outcome, its trace and each optimizer's rules (`_rules`)."""
    try:
        traced = run.trace(case.build, case.example, None, case.layouts, axes=case.axes)
    except Exception as error:
        return run.failed("trace", error), None, {}
    return {"kind": "ok"}, traced, {name: _rules(traced, name) for name in optimizers}


def _coefficient(rules: dict, name: str, field: str):
    """A parameter's coefficient; "no rule" for one the trace gives none (dropped as unused)."""
    return getattr(rules[name], field) if name in rules else "no rule"


def differences(rules: dict, rewritten: dict, mapping: dict[str, tuple[str, ...]]) -> tuple[list[str], list[str]]:
    """(mismatches, splits) of the corresponding parameters' coefficients. One parameter against the several it is
    split into, or packed from, is a split if they disagree among themselves and it equals some of them."""
    packed = {}
    for name, others in mapping.items():
        for other in others:
            packed.setdefault(other, []).append(name)
    pairs = [(name, rules, others, rewritten) for name, others in sorted(mapping.items())
             if len(others) > 1 or len(packed[others[0]]) == 1]
    pairs += [(other, rewritten, names, rules) for other, names in sorted(packed.items()) if len(names) > 1]
    mismatches, splits = [], []
    for one, its, parts, theirs in pairs:
        for field in COEFFICIENTS:
            value, values = _coefficient(its, one, field), [_coefficient(theirs, part, field) for part in parts]
            if all(v == value for v in values):
                continue
            line = f"{field} {one}: {value} != {', '.join(f'{part} {v}' for part, v in zip(parts, values))}"
            (splits if value in values else mismatches).append(line)
    return mismatches, splits


def _one_sided(stage: str, original: dict, rewritten: dict, name: str) -> dict:
    """The outcome when a writing fails at ``stage``: both the same way is the module's own refusal or crash;
    otherwise one alone, or each differently, is an asymmetry of the rewrite."""
    if original.get("signature") == rewritten.get("signature"):
        return original
    side = "rewritten" if original["kind"] == "ok" else "original" if rewritten["kind"] == "ok" else "both"
    failures = " | ".join(o["signature"] for o in (original, rewritten) if "signature" in o)
    return {"kind": "asymmetry", "stage": stage, "signature": f"asymmetry:{name}:{side}:{failures}",
            "detail": " | ".join(o.get("detail", "ok") for o in (original, rewritten))}


def proof(case, rewrite) -> tuple[str | None, dict, object]:
    """`established` for a rewrite of ``case``: why not (None: it is), the correspondence and the rewritten case."""
    try:
        native = synth.case(rewrite.spec)
        return *established(case, native, rewrite.transfer), native
    except Exception as error:      # a transfer that does not fit its modules is the generator's bug too
        return f"{type(error).__name__}: {error}", {}, None


def compare(case, original: tuple, rewrite, plant: Callable | None = None, proved: tuple | None = None) -> dict:
    """One rewrite's record against the ``original`` writing of ``case`` (`writing`). ``proved``: its `proof`, if
    already established; ``plant`` mutates the rewritten side's rendered rules (a planted control)."""
    outcome, traced, rules = original
    record = {"rewrite": rewrite.name, "rewritten": synth.to_json(rewrite.spec),
              "constructs": [f"rewrite:{rewrite.name}"], "optimizers": {}}
    why, mapping, native = proved or proof(case, rewrite)
    if why is not None:
        record["model"] = {"kind": "crash", "stage": "synth", "signature": f"not_equivalent:{rewrite.name}",
                           "detail": f"the rewrite is not established as the same function: {why}"}
        return record
    rewritten_case = transported(case, native, rewrite.transfer)
    rewritten_outcome, rewritten_traced, rewritten_rules = writing(rewritten_case, tuple(rules) if traced else ())
    record["model"] = _one_sided("trace", outcome, rewritten_outcome, rewrite.name)
    if traced is None or rewritten_traced is None:
        return record
    for name, a in rules.items():
        b = rewritten_rules[name]
        if "rules" not in a or "rules" not in b:
            record["optimizers"][name] = _one_sided(a.get("stage") or b.get("stage"), a, b, rewrite.name)
            continue
        theirs = b["rules"] if plant is None else plant(dict(b["rules"]))
        mismatches, splits = differences(a["rules"], theirs, mapping)
        kind = "mismatch" if mismatches else "split" if splits else "pass"
        if kind == "mismatch" and not commutes((case, traced, a["rules"]), (rewritten_case, rewritten_traced, theirs),
                                               name, rewrite.transfer):
            kind = "noncommuting"
        record["optimizers"][name] = {"kind": kind, "findings": mismatches or splits}
        if kind != "pass":      # the coefficients are in the findings: which differ depends on the optimizer
            record["optimizers"][name]["signature"] = f"{kind}:{rewrite.name}"
    return record


def records(send: Callable, spec_json: str, optimizers: tuple[str, ...], only: str | None) -> None:
    """Send the record of each rewrite class's first site (every site of a deep module costs hours of derivations;
    ``only``: that class alone), after a `run.STAGE` mark as each starts."""
    spec = synth.from_json(spec_json)
    first = {}
    for rewrite in synth.rewrites(spec):
        first.setdefault(rewrite.name, rewrite)
    chosen = [r for r in first.values() if only in (None, r.name)]
    if not chosen:
        return
    case = synth.case(spec)
    send((run.STAGE, "establish"))
    proofs = [proof(case, rewrite) for rewrite in chosen]       # before anything is traced or derived
    send((run.STAGE, "original"))
    original = writing(case, optimizers)
    for rewrite, proved in zip(chosen, proofs):
        send((run.STAGE, rewrite.name))
        try:
            send((rewrite.name, compare(case, original, rewrite, proved=proved)))
        except Exception as error:
            send((rewrite.name, {"rewrite": rewrite.name, "constructs": [f"rewrite:{rewrite.name}"],
                                 "model": run.failed("compare", error), "optimizers": {}}))


def of_spec(spec, optimizers, only: str | None = None) -> list[dict]:
    """A spec's rewrite records, run in a supervised child; a rewrite it was cut in is a timeout or a crash record,
    and those after it are not run."""
    messages, ended = run.supervised(records, (synth.to_json(spec), tuple(optimizers), only), LIMIT)
    found = [value for key, value in messages if key != run.STAGE]
    if ended is not None:
        stage = next((value for key, value in reversed(messages) if key == run.STAGE), "rewrites")
        found.append({"rewrite": stage, "constructs": [f"rewrite:{stage}"],
                      "model": run.cut(ended, "compare", LIMIT), "optimizers": {}})
    return found


def trial(seed: int, optimizers=tuple(gate.OPTIMIZERS)) -> list[dict]:
    """The rewrite records of one synthesized module; one empty record if it admits none."""
    spec = synth.sample(seed)
    found = [record | {"seed": seed, "spec": synth.to_json(spec)} for record in of_spec(spec, optimizers)]
    return found or [{"seed": seed, "constructs": [], "model": {"kind": "ok"}, "optimizers": {}}]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default="0:100", help="first:stop")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--optimizers", default=",".join(gate.OPTIMIZERS))
    args = parser.parse_args()
    first, stop = map(int, args.seeds.split(":"))
    of_seed = partial(trial, optimizers=args.optimizers.split(","))
    run.run(range(first, stop), args.out, args.jobs, run.progress, of_seed)
