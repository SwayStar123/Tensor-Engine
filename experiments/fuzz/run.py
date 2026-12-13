"""Shared plumbing of the Tensor Programs reference runner (`experiments.tp_reference`) over random recipes: timed
workers, resumable JSON-lines files and budgeted shrinking."""
from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from experiments.timed import Overtime, WorkerLost, timed_call

from .graphs import Recipe, failure, refusal_family
from .shrink import describe, shrink_recipe


def op_kinds(graph) -> dict[str, str]:
    """Every tensor's and parameter's name -> the kind of the op producing (or first using) it; "input" for inputs."""
    kinds = {name: "input" for name, t in graph.tensors.items() if t.producer is None}
    for op in graph.ops:
        kinds[op.output.name] = op.kind
        if op.param is not None:
            kinds.setdefault(op.param.name, op.kind)
    return kinds


def failure_record(error: Exception) -> dict:
    status, message = failure(error)
    return {"status": status, "message": message[:2000], "family": refusal_family(message)}


class Undecided(Exception):
    """A shrink predicate whose comparison did not run: the shrink stops with the reason."""


def _one_thread():
    torch.set_num_threads(1)


def _single_thread_call(fn, args):
    _one_thread()
    return fn(*args)


RETRIED = ("timed_out", "worker_lost")     # outcomes of the execution, not of the task: a resume runs them again


def timed_record(fn, args, seconds: float) -> dict:
    """``fn``'s record from a disposable worker; a deadline, a lost worker or the task's failure is a record too."""
    try:
        return timed_call(_single_thread_call, (fn, args), seconds)
    except Overtime as e:
        return {"status": "timed_out", "reason": str(e)}
    except WorkerLost as e:
        return {"status": "worker_lost", "reason": str(e)}
    except Exception as e:
        return failure_record(e)


def budgeted_shrink(recipe: Recipe, fails, budget: int) -> dict:
    """`shrink_recipe` with at most ``budget`` predicate calls (later calls count as passing; "exhausted" if any was
    refused). `Undecided` stops the shrink; a candidate whose predicate raises anything else counts as passing,
    counted in ``predicate_errors`` with the first message; one that raises on ``recipe`` itself is "crashed". The
    minimal recipe is confirmed once, outside the budget."""
    calls, errors, first_error, cut = 0, 0, None, False

    def test(candidate: Recipe) -> bool:
        nonlocal calls, errors, first_error, cut
        if calls >= budget:
            cut = True
            return False
        calls += 1
        try:
            return fails(candidate)
        except Undecided:
            raise
        except Exception as e:      # a measurement error or refusal in a candidate: not the failure being shrunk
            errors += 1
            first_error = first_error or failure(e)[1][:500]
            return False

    def counts() -> dict:
        return {"calls": calls, "predicate_errors": errors, "first_error": first_error}
    try:
        small = shrink_recipe(recipe, test)
    except ValueError as e:
        crashed = errors > 0 and calls == 1
        return {"status": "crashed" if crashed else "not_reproduced", "message": first_error if crashed else str(e),
                **counts()}
    try:
        confirmed = fails(small)
    except Undecided:
        raise
    except Exception as e:
        confirmed, errors, first_error = False, errors + 1, first_error or failure(e)[1][:500]
    return {"status": "exhausted" if cut else "minimal", **counts(), "confirmed": confirmed,
            "steps_before": len(recipe.steps), "steps_after": len(small.steps), "recipe": small.to_json(),
            "describe": describe(small)}



def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _map(fn, items, workers: int):
    if workers <= 1:
        _one_thread()
        yield from map(fn, items)
        return
    # Executor workers are non-daemonic, so a timed task can own a disposable child.
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_one_thread) as pool:
        yield from (future.result() for future in as_completed([pool.submit(fn, item) for item in items]))
