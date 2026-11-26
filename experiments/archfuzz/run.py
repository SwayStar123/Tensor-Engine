"""Random-architecture conformance fuzzing: synthesize plain-PyTorch modules, trace, derive, and referee each
optimizer's rules by measurement (`gate.referee`); one JSON line per module.

    python -m experiments.archfuzz.run --seeds 0:2000 --out results/archfuzz/master --jobs 4
    python -m experiments.archfuzz.report results/archfuzz/master        # coverage by stage and buckets

A record holds an outcome for the model (synth, trace) and for each optimizer (derive, rules, measure, gate): its
``kind``, the ``stage`` it ended at and a root-cause ``signature`` that `report` buckets by. Kinds: the referee's
(pass / miss / drifting / finite_size / underpowered: `gate`), uncalibrated (an optimizer the null does not cover),
zero_row (an exactly zero measured row: one seed's, or a seed mean's confirmed at held-out seeds), refusal, crash,
timeout and skipped (after a timeout). Each module runs in a child process the parent stops when a stage runs over
`LIMIT`.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import sys
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine import derive_for, parameterize, trace
from tensor_engine.errors import DerivationError, FrontendError, LimitRefusal, UnsupportedMeasurementError
from tensor_engine.validate import STEP_QUANTITIES, param_uses

from . import gate, synth

# What the library raises where it does not reach (`tensor_engine.errors`); any other exception is a crash.
REFUSALS = (FrontendError, DerivationError, UnsupportedMeasurementError, LimitRefusal)
LIMIT = 300         # seconds one stage (trace; an optimizer's derive, rules, measure) may take
ENGINE = Path(__file__).resolve().parents[2] / "tensor_engine"
START = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
DONE, STAGE = "done", "stage"


def _child(connection, target, args) -> None:
    torch.set_num_threads(1)
    target(connection.send, *args)
    connection.send(DONE)


def supervised(target: Callable, args: tuple, limit: float = LIMIT) -> tuple[list, str | None]:
    """The messages ``target(send, *args)`` sends from a child process, and how it ended early: None, "timeout" (no
    message for ``limit`` seconds: stopped) or "died" (it exited without finishing)."""
    context = multiprocessing.get_context(START)
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(sender, target, args))
    process.start()
    sender.close()
    messages, ended = [], "died"
    while True:
        if not receiver.poll(limit):
            process.terminate()
            ended = "timeout"
            break
        try:
            message = receiver.recv()
        except EOFError:
            break
        if message == DONE:
            ended = None
            break
        messages.append(message)
    process.join()
    return messages, ended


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
    if isinstance(error, REFUSALS):
        return "refusal", f"refusal:{stage}:{type(error).__name__}:{template(str(error))}"
    frames = [f for f in traceback.extract_tb(error.__traceback__) if ENGINE in Path(f.filename).parents]
    where = f"{Path(frames[-1].filename).name}:{frames[-1].name}" if frames else "outside the engine"
    return "crash", f"crash:{stage}:{type(error).__name__}:{where}:{template(str(error))}"


def _root(findings, order: dict[str, int]):
    """The miss the others most plausibly follow from: an init or forward miss before a gradient's (or a damped row's)
    before an update's (any other quantity); the earliest tensor of a forward or update miss, the latest (nearest the
    loss) of a gradient's."""
    stage = dict.fromkeys(("init", "forward"), 0) | dict.fromkeys(("grad", "param", "signal", "eps", "damped"), 1)

    def rank(f):
        _, quantity, name = f.key
        position = order.get(name, len(order))
        return stage.get(quantity, 2), -position if stage.get(quantity) == 1 else position
    return min(findings, key=rank)


def _op(graph, quantity: str, name: str) -> str:
    """The op kind producing a tensor, or using a parameter (its init scale, or a quantity read off its gradient or
    step)."""
    if quantity in (*STEP_QUANTITIES, "init"):
        return "+".join(sorted({use.kind for use in param_uses(graph, name)}))
    return graph.tensors[name].producer.kind


def _row(traced, derivation, axis: str, quantity: str, name: str) -> str:
    """A measured row by its quantity, the op kind of what it names and whether its axis is a stack's."""
    along = "depth" if axis in traced.stacks.values() else axis
    return f"{quantity}:{_op(derivation.graph, quantity, name)}:{along}"


def signature(traced, derivation, findings, kind: str = "miss") -> str:
    """A miss's or a drift's root cause: the root finding's row (`_row`) and its error to the nearest half; an
    unexpected zero row's (`gate.Failed`) row alone, a zero_row."""
    root = _root(findings, {name: i for i, name in enumerate(derivation.graph.tensors)})
    row = _row(traced, derivation, *root.key)
    if isinstance(root, gate.Failed):
        return f"zero_row:{row}"
    size = "nan" if root.error != root.error else f"{round(2 * root.error) / 2:+.1f}"
    return f"{kind}:{row}:{size}"


def failed(stage: str, error: BaseException) -> dict:
    kind, sig = error_signature(stage, error)
    return {"kind": kind, "stage": stage, "signature": sig, "detail": f"{type(error).__name__}: {error}"[:2000]}


def model(spec) -> tuple[dict, tuple | None]:
    """The model's outcome and, if it traced, (case, traced)."""
    stage = "synth"
    try:
        case = synth.case(spec)
        stage = "trace"
        traced = trace(case.build, case.example, None, case.layouts, axes=case.axes)
    except Exception as error:
        return failed(stage, error), None
    return {"kind": "ok"}, (case, traced)


def optimizer_outcome(case, traced, name: str, *, edit: Callable | None = None,
                      mark: Callable[[str], None] = lambda stage: None, **referee) -> dict:
    """One optimizer's outcome on a traced model, the library's path: `derive_for`, `parameterize`, then the referee
    (``referee``: its options). ``edit`` mutates the rendered rules (a planted control); ``mark`` hears each stage
    as it starts."""
    optimizer, stage = gate.OPTIMIZERS[name], "derive"
    try:
        mark(stage)
        derivation = derive_for(traced.graph, optimizer)
        mark(stage := "rules")
        rules = parameterize(derivation, optimizer)
        if edit is not None:
            rules = edit(dict(rules))
        mark(stage := "measure")
        verdict = gate.referee(case, traced, derivation, rules, optimizer, **referee)
        outcome = {"kind": verdict.kind, "stage": "gate", "checks": verdict.checks, "ungated": verdict.ungated,
                   "unobservable": verdict.unobservable, "findings": [str(f) for f in verdict.findings]}
        if verdict.kind in ("miss", "drifting"):
            outcome["signature"] = signature(traced, derivation, verdict.of(verdict.kind), verdict.kind)
        if name not in gate.CALIBRATED_OPTIMIZERS:
            outcome |= {"kind": "uncalibrated", "verdict": verdict.kind}
    except gate.DeterministicMiss as miss:
        axis, finding = miss.first
        return {"kind": "miss", "stage": "gate", "detail": str(miss),
                "signature": f"miss:{_row(traced, derivation, axis, finding.quantity, finding.name)}:deterministic"}
    except gate.ZeroRow as zero:
        row = _row(traced, derivation, zero.axis, zero.quantity, zero.name)
        return {"kind": "zero_row", "stage": stage, "detail": str(zero), "signature": f"zero_row:{row}:seed"}
    except Exception as error:
        return failed(stage, error)
    return outcome


def stages(send: Callable, spec_json: str, optimizers: tuple[str, ...], referee: dict) -> None:
    """Send a module's outcomes as they come: (None, the model's), then (optimizer, its outcome) each, with a
    (`STAGE`, stage) as every stage starts (what `supervised` times, and where a stopped child was)."""
    send((STAGE, "trace"))
    outcome, traced = model(synth.from_json(spec_json))
    send((None, outcome))
    for name in optimizers if traced else ():
        send((name, optimizer_outcome(*traced, name, mark=lambda stage: send((STAGE, stage)), **referee)))


def cut(ended: str, stage: str, limit: float = LIMIT) -> dict:
    """The outcome of the stage a child was in when it was stopped or died."""
    if ended == "timeout":
        return {"kind": "timeout", "stage": stage, "signature": f"timeout:{stage}", "detail": f"over {limit} s"}
    return {"kind": "crash", "stage": stage, "signature": f"crash:{stage}:the process died", "detail": "no exception"}


def assembled(messages: list[tuple], ended: str | None, optimizers: tuple[str, ...]) -> dict:
    """{"model", "optimizers"} from a child's messages; the stage it was cut in is a timeout or a crash, and the
    optimizers after it are skipped."""
    outcomes = {key: value for key, value in messages if key != STAGE}
    stage = next((value for key, value in reversed(messages) if key == STAGE), "trace")
    record = {"model": outcomes.pop(None) if None in outcomes else cut(ended, stage), "optimizers": outcomes}
    missing = [name for name in optimizers if name not in outcomes] if record["model"]["kind"] == "ok" else []
    for i, name in enumerate(missing):
        outcomes[name] = cut(ended, stage) if i == 0 else {"kind": "skipped", "stage": stage,
                                                            "detail": "an earlier optimizer was cut"}
    return record


def record(spec, optimizers=tuple(gate.OPTIMIZERS), **referee) -> dict:
    """A spec's outcomes (`assembled`), run in a supervised child."""
    return assembled(*supervised(stages, (synth.to_json(spec), tuple(optimizers), referee)), tuple(optimizers))


def trial(seed: int, optimizers=tuple(gate.OPTIMIZERS)) -> dict:
    """The record of one synthesized module."""
    start = time.time()
    try:
        spec = synth.sample(seed)
    except Exception as error:
        return {"seed": seed, "model": failed("synth", error), "optimizers": {}, "constructs": []}
    return {"seed": seed, "spec": synth.to_json(spec), "constructs": sorted(synth.constructs(spec)),
            **record(spec, optimizers), "seconds": round(time.time() - start, 1)}


def outcome_of(spec, optimizer: str | None, **referee) -> dict:
    """The model's outcome, or ``optimizer``'s if the model traces (what `shrink` compares)."""
    found = record(spec, (optimizer,) if optimizer else (), **referee)
    return found["optimizers"].get(optimizer, found["model"])


def read(out: Path) -> list[dict]:
    path = out / "records.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run(seeds: range, out: Path, jobs: int, each: Callable[[dict], None] = lambda record: None,
        of_seed: Callable[[int], dict | list[dict]] = trial) -> None:
    """Append ``of_seed``'s records of the ``seeds`` not yet in ``out`` (a rerun resumes); ``jobs`` at a time, each
    in its own supervised child."""
    out.mkdir(parents=True, exist_ok=True)
    done = {r["seed"] for r in read(out)}
    with ThreadPoolExecutor(jobs) as pool, open(out / "records.jsonl", "a") as log:
        for future in as_completed([pool.submit(of_seed, seed) for seed in seeds if seed not in done]):
            records = future.result()
            for found in records if isinstance(records, list) else [records]:
                log.write(json.dumps(found) + "\n")
                each(found)
            log.flush()


def progress(found: dict) -> None:
    kinds = [found["model"]["kind"], *(o["kind"] for o in found["optimizers"].values())]
    print(f"seed {found['seed']}: {' '.join(kinds)} ({found.get('seconds', 0)} s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default="0:100", help="first:stop")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    first, stop = map(int, args.seeds.split(":"))
    run(range(first, stop), args.out, args.jobs, progress)
