"""pytest plugin (``-p experiments.symbolic_extents.plugin``): wraps the shipped replay certificate at run time and, at
each call, asks the symbolic route (`symbolic`) the same question. One JSON line per call into ``$SYMEXT_LOG/<pid>``.
The shipped verdict is what the test sees; the symbolic one is only logged."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from tensor_engine import frontend
from tensor_engine.errors import FrontendError

from . import symbolic

LOG = Path(os.environ.get("SYMEXT_LOG", "symext_log"))
B = frontend._Builder
depth = {"certificate": 0, "trace": 0}


def emit(**row) -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    row["test"] = os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0]
    with open(LOG / f"{os.getpid()}.jsonl", "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def runs(builder) -> list[symbolic.Run]:
    """The builder's symbolic runs, one per build, made at its first certificate."""
    made = builder.__dict__.get("_symbolic_runs")
    if made is None:
        made = []
        inputs = [p.name for p in builder.gms[0].graph.nodes if p.op == "placeholder"]
        for gm, record in zip(builder.gms, builder.records):
            names = [p.name for p in gm.graph.nodes if p.op == "placeholder"]
            dynamic = {name: {j: role for j, c in enumerate(builder.layouts.get(base, ""))
                              if (role := frontend.LAYOUT_ROLES.get(c)) in ("batch", "pos")}
                       for name, base in zip(names, inputs)}
            try:
                made.append(symbolic.run(gm, record, dynamic))
            except Exception as error:     # noqa: BLE001 - logged as the route's failure
                made.append(symbolic.Run(error=f"{type(error).__name__}: {str(error)[:200]}"))
        builder.__dict__["_symbolic_runs"] = made
        started = time.perf_counter()
        pins = [domain_verdicts(builder, k, r) for k, r in enumerate(made)]
        emit(kind="run", builds=[{**symbolic.describe(r), "pins": pin} for r, pin in zip(made, pins)],
             seconds=sum(r.seconds for r in made) + time.perf_counter() - started,
             pin_seconds=time.perf_counter() - started,
             nodes=sum(len(list(gm.graph.nodes)) for gm in builder.gms))
    return made


RUN_GROWTH = 256        # as `frontend.RUN_GROWTH`: the model is not run at inputs over this many times the traced size


def domain_verdicts(builder, k: int, r: symbolic.Run) -> dict[str, str]:
    """Per guard of the run that is false at some extent above the traced ones (a pin, or a domain bounded above): one
    run of the model at such an extent, moved alone or with the other extents of its role. The model raises there: the
    guard is the model's own domain, stated. It runs: an op read a scalar computed from the extent as a literal (the
    graph still computes it, the engine would bake it), `Run.specialised`, a refusal. A guard false at no tested
    extent above is stated without a run. The check `_Builder.dynamo_guards` makes at a guard's false point."""
    out = {}
    if not hasattr(builder, "graph_is_model"):
        return out
    inputs = [p for p in builder.gms[k].graph.nodes if p.op == "placeholder"]
    records = [builder.records[k][p.name] for p in inputs]
    traced = sum(x.numel() for x in records if isinstance(x, torch.Tensor))
    where = {s: name.rsplit(".", 1) for s, name in r.names.items()}
    for guard in [*r.pinned, *r.domain]:
        verdict = "stated: false at no tested extent above"
        for s in sorted(guard.free_symbols & set(r.hints), key=str):
            together = {t for t in r.hints if r.roles[t] == r.roles[s] and r.hints[t] == r.hints[s]}
            for moved in ({s}, together):
                above = sorted(p[s] for p in symbolic.points({s: r.hints[s]}) if p[s] > r.hints[s])
                at = next((v for v in above if guard.xreplace(
                    {t: symbolic.sympy.Integer(v if t in moved else n) for t, n in r.hints.items()})
                    is symbolic.sympy.false), None)
                if at is None:
                    continue
                sizes = {(where[t][0], int(where[t][1])): at for t in moved}
                resized = [frontend._resized(x, {j: sizes[p.name, j] for j in range(x.dim()) if (p.name, j) in sizes})
                           if isinstance(x, torch.Tensor) else x for p, x in zip(inputs, records)]
                if sum(x.numel() for x in resized if isinstance(x, torch.Tensor)) > RUN_GROWTH * traced:
                    verdict = "stated: the model is not run at its false extent (inputs too large)"
                    continue
                try:
                    ran = builder.graph_is_model(k, resized) is not None
                except Exception:     # noqa: BLE001 - counted as the model raising
                    ran = False
                if ran:
                    verdict = "refuse: the model runs where the guard is false"
                    if not r.specialised:
                        r.specialised = (f"{r.names[s]} = {r.hints[s]} is read as a literal: {guard} at "
                                         f"{r.sources.get(str(guard), '?')}")
                    break
                verdict = "stated: the model raises where the guard is false"
            if verdict.startswith("refuse"):
                break
        out[str(guard)] = verdict
    return out


def symbolic_verdict(builder, m) -> tuple[str, float]:
    started = time.perf_counter()
    try:
        verdicts = [symbolic.certify(r, builder.groups[m.name][k].name) for k, r in enumerate(runs(builder))]
        verdict = str(next((v for v in verdicts if not v.ok), verdicts[0]))
    except Exception as error:     # noqa: BLE001
        verdict = f"refuse:error ({type(error).__name__}: {str(error)[:200]})"
    return verdict, time.perf_counter() - started


def cone(builder, m) -> list[str]:
    nodes = frontend._ancestors([m], inputs=frontend._certificate_inputs)
    return sorted({str(frontend.op_key(n) or n.op) for n in nodes})


def timed(name: str, original, log):
    def wrapper(self, *args, **kwargs):
        outer = depth["certificate"] == 0
        depth["certificate"] += 1
        started, outcome, result = time.perf_counter(), "accept", None
        try:
            result = original(self, *args, **kwargs)
            return result
        except FrontendError as error:
            outcome = f"refuse: {str(error)[:300]}"
            raise
        finally:
            depth["certificate"] -= 1
            seconds = time.perf_counter() - started
            try:
                log(self, args, outcome, result, seconds, outer)
            except Exception as error:     # noqa: BLE001 - instrumentation never fails a test
                emit(kind="plugin_error", where=name, error=f"{type(error).__name__}: {error}")
    return wrapper


def log_extent_free(self, args, outcome, result, seconds, outer):
    m, what = args[0], args[1]
    if outcome == "accept" and seconds < 1e-5:       # memoised (`certified`)
        return
    verdict, symbolic_seconds = symbolic_verdict(self, m)
    record = self.records[0].get(m.name)
    emit(kind="extent_free", node=m.name, what=what[:80], replay=outcome, symbolic=verdict, seconds=seconds,
         symbolic_seconds=symbolic_seconds, outer=outer, input_free=self.input_free(m), cone=cone(self, m),
         tensor=isinstance(record, torch.Tensor),
         shape=list(record.shape) if isinstance(record, torch.Tensor) else None, builds=len(self.gms))


def log_copy_extents(self, args, outcome, result, seconds, outer):
    n = args[0]
    source = frontend.node_argument(n, "input", 0)
    started = time.perf_counter()
    try:
        found = [symbolic.copy_roles(r, self.groups[n.name][k].name, self.groups[source.name][k].name)
                 for k, r in enumerate(runs(self))] if n.name in self.groups else ["not grouped"]
        refusal = next((v for v in found if isinstance(v, symbolic.Verdict)), None)
        verdict = str(refusal) if refusal else f"accept:{json.dumps(found[0], sort_keys=True)}" \
            if all(f == found[0] for f in found) else f"refuse:dep (builds differ: {found})"
    except Exception as error:     # noqa: BLE001
        verdict = f"refuse:error ({type(error).__name__}: {str(error)[:200]})"
    replay = outcome if outcome != "accept" else f"accept:{json.dumps(result, sort_keys=True)}"
    emit(kind="copy_extents", node=n.name, op=frontend.op_key(n), replay=replay, symbolic=verdict, seconds=seconds,
         symbolic_seconds=time.perf_counter() - started, outer=outer, input_free=self.input_free(n),
         builds=len(self.gms))


def log_dynamo_guards(self, args, outcome, result, seconds, outer):
    guards = sorted({g for gm in self.gms for p in gm.graph.nodes
                     if p.op == "placeholder" and frontend.DYNAMO_EXTENTS in p.meta
                     for g in p.meta[frontend.DYNAMO_EXTENTS][1]})
    static = sorted({f"{p.name}.{j}={size}" for gm in self.gms for p in gm.graph.nodes
                     if p.op == "placeholder" and frontend.DYNAMO_EXTENTS in p.meta
                     for j, size in p.meta[frontend.DYNAMO_EXTENTS][0].items()
                     if frontend.LAYOUT_ROLES.get(self.layouts.get(p.name, "")[j:j + 1]) in ("batch", "pos")})
    if not guards and not static and seconds < 1e-3:
        return
    stated = [s.name for s in self.g.stated if s.name.startswith("extent domain") or s.name == "one batch extent"]
    emit(kind="dynamo_guards", replay=outcome, guards=[g for g in guards if "L['self']" not in g], static=static,
         stated=stated, seconds=seconds, symbolic=guard_policy(self, guards, static))


def guard_policy(self, guards, static) -> list[str]:
    """What the symbolic route does with Dynamo's guards without running the model: a guard the core proves at every
    extent >= 2 is certified, one that pins an extent to its traced value refuses, any other is the stated domain."""
    import sympy
    from tensor_engine import shape_guards
    out = [f"refuse:static {s}" for s in static]
    k = 0
    records = {p.name: self.records[k][p.name] for p in self.gms[k].graph.nodes if p.op == "placeholder"}
    roles = {(name, j): role for name, x in records.items() if isinstance(x, torch.Tensor) for j in range(x.dim())
             if (role := frontend.LAYOUT_ROLES.get(self.layouts.get(name, "")[j:j + 1])) in ("batch", "pos")}
    symbols = {key: sympy.Symbol("batch" if role == "batch" else f"{key[0]}_{key[1]}", integer=True)
               for key, role in roles.items()}
    hints = {symbols[name, j]: records[name].shape[j] for name, j in roles}
    scope = {"L": {**{name: frontend._Sizes(x.shape) if isinstance(x, torch.Tensor) else x
                      for name, x in records.items()}, "self": self.models[k]}}
    for guard in guards:
        try:
            formula = shape_guards.formula(guard, symbols, lambda source: eval(source, frontend.GUARD_NAMES, scope))
        except Exception as error:     # noqa: BLE001
            out.append(f"refuse:unread {guard} ({type(error).__name__})")
            continue
        for conjunct in shape_guards.conjuncts(formula):
            if conjunct is sympy.true or not conjunct.free_symbols:
                continue
            if shape_guards.always(conjunct):
                out.append(f"certified {conjunct}")
            elif symbolic.pins(conjunct, hints, {symbols[key]: role for key, role in roles.items()}):
                out.append(f"refuse:pinned {conjunct}")
            else:
                out.append(f"domain {conjunct}")
    return out


def log_trace(original):
    def wrapper(*args, **kwargs):
        outer = depth["trace"] == 0
        depth["trace"] += 1
        started, outcome = time.perf_counter(), "ok"
        try:
            return original(*args, **kwargs)
        except FrontendError as error:
            outcome = f"refuse: {str(error)[:200]}"
            raise
        finally:
            depth["trace"] -= 1
            if outer:
                emit(kind="trace", outcome=outcome, seconds=time.perf_counter() - started)
    return wrapper


def pytest_configure(config):
    if getattr(B, "_symext_wrapped", False):
        return
    B._symext_wrapped = True
    B.extent_free = timed("extent_free", B.extent_free, log_extent_free)
    B.copy_extents = timed("copy_extents", B.copy_extents, log_copy_extents)
    if hasattr(B, "dynamo_guards"):
        B.dynamo_guards = timed("dynamo_guards", B.dynamo_guards, log_dynamo_guards)
    frontend.trace = log_trace(frontend.trace)
    import tensor_engine
    if getattr(tensor_engine, "trace", None) is not None:
        tensor_engine.trace = frontend.trace
