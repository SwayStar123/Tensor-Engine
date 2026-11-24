"""Random-architecture conformance fuzzing: synthesize plain-PyTorch modules, trace, derive, and referee each
optimizer's rules by measurement (`gate.referee`); one JSON line per module.

    python -m experiments.archfuzz.run --seeds 0:2000 --out results/archfuzz/master --jobs 4
    python -m experiments.archfuzz.report results/archfuzz/master        # failure rates and bug buckets

A module's record holds, for the model (synth, trace) and for each optimizer (derive, rules, measure, gate), an
outcome: ``kind`` (pass / miss / drifting / finite_size / underpowered / refusal / crash / timeout), the ``stage`` it ended at and
a root-cause ``signature`` (`signature`, `error_signature`) that `report` buckets by.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import signal
import time
import traceback
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import torch

from tensor_engine import derive_for, parameterize, trace
from tensor_engine.errors import DerivationError, FrontendError, LimitRefusal, UnsupportedMeasurementError
from tensor_engine.validate import param_uses

from . import gate, synth

# What the library raises where it does not reach (`tensor_engine.errors`); any other exception is a crash.
REFUSALS = (FrontendError, DerivationError, UnsupportedMeasurementError, LimitRefusal)
MODEL_SECONDS = 180         # synth and trace
OPTIMIZER_SECONDS = 300     # one optimizer's derivation, rules and referee
ENGINE = Path(__file__).resolve().parents[2] / "tensor_engine"


class Timeout(Exception):
    pass


@contextmanager
def time_limit(seconds: int):
    def expire(signum, frame):
        raise Timeout(f"over {seconds} s")
    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def template(message: str) -> str:
    """A message's first line up to its first bracketed payload, names and numbers blanked: one template per cause."""
    line = message.splitlines()[0] if message else ""
    line = re.sub(r"'[\w.:\[\]-]+'|\"[^\"]*\"|`[^`]*`", "<name>", line)
    line = re.sub(r"\b[\w.]*\d[\w.]*\b|\b\w+(?:\.\w+)+\b", "<n>", line)
    payload = re.search(r"[\[{(]", line[20:])
    return (line[:20 + payload.start()] if payload else line)[:160].rstrip(" :;,")


def error_signature(stage: str, error: BaseException) -> tuple[str, str]:
    """(kind, signature) of an exception at ``stage``: a refusal by its message template, a crash by its type and
    the innermost engine frame."""
    if isinstance(error, Timeout):
        return "timeout", f"timeout:{stage}"
    if isinstance(error, REFUSALS):
        return "refusal", f"refusal:{stage}:{type(error).__name__}:{template(str(error))}"
    frames = [f for f in traceback.extract_tb(error.__traceback__) if ENGINE in Path(f.filename).parents]
    where = f"{Path(frames[-1].filename).name}:{frames[-1].name}" if frames else "outside the engine"
    return "crash", f"crash:{stage}:{type(error).__name__}:{where}:{template(str(error))}"


def _root(findings, order: dict[str, int]):
    """The miss the others most plausibly follow from: a forward miss before a gradient's before an update's; the
    earliest tensor of a forward or update miss, the latest (nearest the loss) of a gradient's."""
    stage = {"forward": 0, "grad": 1, "param": 1, "delta": 2}

    def rank(f):
        _, quantity, name = f.key
        position = order.get(name, len(order))
        return stage[quantity], -position if stage[quantity] == 1 else position
    return min(findings, key=rank)


def signature(traced, derivation, findings, kind: str = "miss") -> str:
    """A miss's (or a drift's) root cause: the root finding's quantity, the op kind producing (or using) what it names, whether its
    axis is a stack's, and its error to the nearest half."""
    graph = derivation.graph
    root = _root(findings, {name: i for i, name in enumerate(graph.tensors)})
    axis, quantity, name = root.key
    if quantity == "param":
        op = "+".join(sorted({use.kind for use in param_uses(graph, name)}))
    else:
        op = graph.tensors[name].producer.kind
    along = "depth" if axis in traced.stacks.values() else axis
    size = "nan" if root.error != root.error else f"{round(2 * root.error) / 2:+.1f}"
    return f"{kind}:{quantity}:{op}:{along}:{size}"


def failed(stage: str, error: BaseException) -> dict:
    kind, sig = error_signature(stage, error)
    return {"kind": kind, "stage": stage, "signature": sig, "detail": f"{type(error).__name__}: {error}"[:2000]}


def model(spec) -> tuple[dict, tuple | None]:
    """The model's outcome and, if it traced, (case, traced)."""
    stage = "synth"
    try:
        with time_limit(MODEL_SECONDS):
            case = synth.case(spec)
            stage = "trace"
            traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
    except Exception as error:
        return failed(stage, error), None
    return {"kind": "ok"}, (case, traced)


def optimizer_outcome(case, traced, name: str, *, edit: Callable | None = None, **referee) -> dict:
    """One optimizer's outcome on a traced model, the library's path: `derive_for`, `parameterize`, then the referee
    (``referee``: its options). ``edit`` mutates the rendered rules (a planted control)."""
    optimizer, stage = gate.OPTIMIZERS[name], "derive"
    try:
        with time_limit(OPTIMIZER_SECONDS):
            derivation = derive_for(traced.graph, optimizer)
            stage = "rules"
            rules = parameterize(derivation, optimizer)
            if edit is not None:
                rules = edit(dict(rules))
            stage = "measure"
            verdict = gate.referee(case, traced, derivation, rules, optimizer, **referee)
            outcome = {"kind": verdict.kind, "stage": "gate", "checks": verdict.checks, "ungated": verdict.ungated,
                       "findings": [str(f) for f in verdict.findings]}
            if verdict.kind in ("miss", "drifting"):
                outcome["signature"] = signature(traced, derivation, verdict.of(verdict.kind), verdict.kind)
    except Exception as error:
        return failed(stage, error)
    return outcome


def trial(seed: int, optimizers=tuple(gate.OPTIMIZERS)) -> dict:
    """The record of one synthesized module. After one optimizer times out the rest are not run: they are listed as
    that timeout, skipped."""
    torch.set_num_threads(1)
    start = time.time()
    try:
        spec = synth.sample(seed)
    except Exception as error:
        return {"seed": seed, "model": failed("synth", error), "optimizers": {}, "constructs": []}
    record = {"seed": seed, "spec": synth.to_json(spec), "constructs": sorted(synth.constructs(spec))}
    record["model"], traced = model(spec)
    looks, slow = [], None      # the looks the module's optimizers share (`gate.referee`); the first timeout
    record["optimizers"] = {}
    for name in optimizers if traced else ():
        outcome = slow | {"detail": "skipped: an earlier optimizer timed out"} if slow else \
            optimizer_outcome(*traced, name, earlier=looks)
        if outcome["kind"] == "timeout":
            slow = outcome
        record["optimizers"][name] = outcome
    record["seconds"] = round(time.time() - start, 1)
    return record


def outcome_of(spec, optimizer: str | None, **referee) -> dict:
    """The model's outcome, or ``optimizer``'s if the model traces (what `shrink` compares)."""
    outcome, traced = model(spec)
    return outcome if traced is None or optimizer is None else optimizer_outcome(*traced, optimizer, **referee)


def read(out: Path) -> list[dict]:
    path = out / "records.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run(seeds: range, out: Path, jobs: int, each: Callable[[dict], None] = lambda record: None,
        of_seed: Callable[[int], dict | list[dict]] = trial) -> None:
    """Append ``of_seed``'s records of the ``seeds`` not yet in ``out`` (a rerun resumes). A worker the system kills
    (memory) stalls the pool: rerun to resume."""
    out.mkdir(parents=True, exist_ok=True)
    done = {r["seed"] for r in read(out)}
    todo = [s for s in seeds if s not in done]
    with multiprocessing.get_context("forkserver").Pool(jobs, maxtasksperchild=25) as pool, \
            open(out / "records.jsonl", "a") as log:
        for records in pool.imap_unordered(of_seed, todo):
            for record in records if isinstance(records, list) else [records]:
                log.write(json.dumps(record) + "\n")
                each(record)
            log.flush()


def progress(record: dict) -> None:
    kinds = [record["model"]["kind"], *(o["kind"] for o in record["optimizers"].values())]
    print(f"seed {record['seed']}: {' '.join(kinds)} ({record.get('seconds', 0)} s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default="0:100", help="first:stop")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    first, stop = map(int, args.seeds.split(":"))
    run(range(first, stop), args.out, args.jobs, progress)
