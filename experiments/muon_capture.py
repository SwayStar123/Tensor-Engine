"""Measure each Muon update direction against the inputs that produced it; expert members use only their routed
tokens.

    python -m experiments.muon_capture --model kimi_k3 --values 64,128,256
"""
from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.frontier_check import _replicas, engine, example, make, text
from tensor_engine.torch_optim import EngineOptimizer


def _kappa(xs: list[torch.Tensor | None], us: list[torch.Tensor]) -> float:
    """kappa_in of each member's update over its inputs, averaged over the members of a stacked parameter."""
    if len(xs) != len(us):
        raise ValueError(f"capture has {len(xs)} member inputs for {len(us)} update directions")
    measured = [(x.double() @ u.double().T).pow(2).sum() / x.double().pow(2).sum()
                for x, u in zip(xs, us) if x is not None]
    if not measured:
        raise ValueError("capture has no members with observed inputs")
    return float(np.mean(measured))


@functools.cache
def _base_positions(model: str) -> dict:
    """Each traced tensor's structural FX position (`validate._node_positions`), from a base build of the replica:
    node names shift between builds, positions do not."""
    from tensor_engine.frontend import canonical_graph
    from tensor_engine.validate import _node_positions
    traced, _, _ = engine(model, "muon")
    rep = _replicas()[model]
    sizes = {**rep.defaults, **traced.bases, **{axis: 1 for axis in traced.stacks.values()}}
    with torch.random.fork_rng():       # its record passes draw nothing the probe and steps will
        graph = canonical_graph(rep.build(**sizes), example(rep), use_export=traced.use_export)[0]
    positions = _node_positions(graph, traced.stack_outside)
    return {name: positions[node] for name, node in traced.tensor_nodes.items() if node in positions}


def _uses(model: str, net, opt, recorder) -> tuple[dict, list[str]]:
    """Each Muon-trained parameter of the traced representative block read by one stored-orientation matrix use, with
    the FX node of its input in this build (the first block's node at the input's structural position); and the
    parameters skipped, with why."""
    from tensor_engine.primitives import of
    traced, _, _ = engine(model, "muon")
    positions = _base_positions(model)
    graph, groups = traced.graph, {p: g for g in opt.param_groups for p in g["params"]}
    out, skipped = {}, []
    for name, p in net.named_parameters():
        if p not in groups or groups[p]["transform"].name != "muon" or name in traced.transposed \
                or traced.engine_name(name) != name:
            continue
        uses = [op for op in graph.ops if op.param is not None and op.param.name == name]
        if len(uses) != 1 or not of(uses[0]).applies_matrix(uses[0]) or of(uses[0]).param_transposed(uses[0]):
            skipped.append(f"{name}: not one stored-orientation matrix use")
            continue
        position = positions.get(uses[0].inputs[0].name)
        nodes = [node for node, at in recorder.positions.items() if at == position]
        if not nodes:
            skipped.append(f"{name}: no FX node at the input's position")
            continue
        routes = []
        frontier = [uses[0].output]
        seen = set()
        while frontier:
            tensor = frontier.pop()
            if tensor in seen:
                continue
            seen.add(tensor)
            consumers = [op for op in graph.ops if tensor in op.inputs]
            routes.extend(op for op in consumers if op.kind == "route" and op.inputs[1] is tensor)
            frontier.extend(op.output for op in consumers if op.kind != "route" and tensor.dims[0] in op.output.dims)
        if len(routes) > 1:
            raise ValueError(f"{name}: expert values feed {len(routes)} routing ops")
        route_node = None
        if routes:
            route_position = positions.get(routes[0].output.name)
            route_nodes = [node for node, at in recorder.positions.items() if at == route_position]
            if len(route_nodes) != 1:
                raise ValueError(f"{name}: routed expert values have {len(route_nodes)} FX route nodes")
            route_node = route_nodes[0]
        elif uses[0].attrs.get("support_over") is not None:
            raise ValueError(f"{name}: active expert parameter has no downstream route")
        out[p] = (name, nodes[0], route_node)
    return out, skipped


def _member_inputs(x: torch.Tensor, members: int, cols: int,
                   selected: torch.Tensor | None = None) -> list[torch.Tensor | None]:
    """Return flattened inputs per stack member, filtered by routed selections."""
    carried = members > 1 and x.dim() >= 4 and x.shape[-2] == members
    values = ([x[..., e, :].reshape(-1, cols) for e in range(members)] if carried
              else [x.reshape(-1, cols)] * members)
    if selected is None:
        return values
    masks = selected.reshape(-1, members)
    if masks.shape[0] != values[0].shape[0]:
        raise ValueError(f"routed selection has {masks.shape[0]} tokens, inputs have {values[0].shape[0]}")
    routed = [value[masks[:, e]] for e, value in enumerate(values)]
    return [value if len(value) else None for value in routed]


class _CaptureRecorder:
    """Wrap `_ModuleRecorder` and retain the exact selected-member masks of executed route calls."""

    def __new__(cls, model, inputs, traced):
        from tensor_engine.frontend import canonical_graph
        from tensor_engine.primitives.route import route
        from tensor_engine.validate import _ModuleRecorder

        class Recorder(_ModuleRecorder):
            def __init__(self):     # the canonical graph's record passes leave a route's state and the RNG as they were
                with torch.random.fork_rng():
                    graph = canonical_graph(model, inputs, use_export=traced.use_export)[0]
                super().__init__(graph, traced)
                self.selections = {}

            def run_node(self, node):
                selected = None
                if node.op == "call_function" and node.target is route:
                    args, kwargs = self.fetch_args_kwargs_from_env(node)
                    scores = args[0]
                    k = args[2] if len(args) > 2 else kwargs["k"]
                    bias = args[5] if len(args) > 5 else kwargs.get("bias")
                    configuration = args[6] if len(args) > 6 else kwargs.get("configuration")
                    token_ids = args[7] if len(args) > 7 else kwargs.get("token_ids")
                    if configuration is None:
                        biased = scores if bias is None else scores + bias.detach()
                        selected = biased.detach().topk(k, dim=-1).indices
                    else:
                        selected = configuration.selection(scores, k, token_ids)
                value = super().run_node(node)
                if selected is not None:
                    self.selections[node.name] = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, selected, True)
                return value

        return Recorder()


def measure(model: str, sizes: dict, seed: int, steps: int, batch: int, data, lr: float) -> dict:
    traced, _, _ = engine(model, "muon")
    net, opt = make(model, "muon", sizes, seed, lr)
    (probe,), _ = data.batch(torch.Generator().manual_seed(7), batch)
    net.eval()
    probe_recorder = _CaptureRecorder(net, (probe,), traced)
    net.train()
    recorder = _CaptureRecorder(net, (probe,), traced)
    tracked, skipped = _uses(model, net, opt, recorder)
    directions: dict[int, torch.Tensor] = {}
    executed = EngineOptimizer._direction

    def record(self, group, state, g):
        u = executed(self, group, state, g)
        directions[id(state)] = u.detach().clone()
        return u

    def inputs(target, x):
        with torch.no_grad(), torch.random.fork_rng():
            target.values = {}
            target.selections = {}
            target.run(x)
        return ({p: target.values.get(node) for p, (_, node, _) in tracked.items()},
                {p: target.selections.get(route) for p, (_, _, route) in tracked.items()})

    gen = torch.Generator().manual_seed(seed)
    out = {}
    EngineOptimizer._direction = record
    try:
        for step in range(1, steps + 1):
            (x,), y = data.batch(gen, batch)
            fresh, fresh_selected = inputs(probe_recorder, probe)
            recorder.values = {}
            recorder.selections = {}
            logits = recorder.run(x)
            own = {p: recorder.values.get(node) for p, (_, node, _) in tracked.items()}
            own_selected = {p: recorder.selections.get(route) for p, (_, _, route) in tracked.items()}
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in (1, steps):
                for p, (name, _, _) in tracked.items():
                    states = opt.state[p].get("members", [opt.state[p]])
                    if own[p] is None or any(id(s) not in directions for s in states):
                        skipped.append(f"{name}: no input value or direction")
                        continue
                    us = [directions[id(s)] for s in states]
                    cols = us[0].shape[1]
                    if own[p].shape[-1] != cols:
                        skipped.append(f"{name}: input width {own[p].shape[-1]} != fan-in {cols}")
                        continue
                    xs = _member_inputs(own[p], len(us), cols, own_selected[p])
                    fs = _member_inputs(fresh[p], len(us), cols, fresh_selected[p])
                    if not any(x is not None for x in xs) or not any(x is not None for x in fs):
                        skipped.append(f"{name}: no routed inputs")
                        continue
                    diffuse = np.mean([min(len(x), *u.shape) / cols for x, u in zip(fs, us) if x is not None])
                    out[(name, step)] = (_kappa(xs, us), _kappa(fs, us), float(diffuse))
    finally:
        EngineOptimizer._direction = executed
    for line in sorted(set(skipped)):
        print(f"  skipped {line}", flush=True)
    return out


def run(model: str, values: list[int], seeds: int, steps: int, batch: int, lr: float, rank: str, out=None):
    """``rank``: the Muon rank the certificates are derived with ("full", the preset; "auto", from the traced use
    counts: rank-capped when tokens per step stay fixed as the width grows). Execution is the same Muon."""
    from tensor_engine import Chain, Orthogonal, derive_for
    rep = _replicas()[model]
    data = text(rep.seq)
    traced, _, d = engine(model, "muon")
    if rank != "full":
        d = derive_for(traced.graph, Chain(Orthogonal(rank=rank), "muon"))
    table: dict = {}
    for v in values:
        for seed in range(seeds):
            for key, kappas in measure(model, {**rep.defaults, "width": v}, seed, steps, batch, data, lr).items():
                table.setdefault(key, {}).setdefault(v, []).append(kappas)
    x = np.log(np.array(values, dtype=float))
    rows = []
    for (name, step), per in sorted(table.items()):
        if len(per) != len(values):
            print(f"  skipped {name} step {step}: measured at {sorted(per)} only", flush=True)
            continue
        cap = d.capture.get(traced.engine_name(name))
        fits = []
        for i in range(3):
            ys = np.array([[per[v][s][i] for v in values] for s in range(seeds)])
            slopes = [float(np.polyfit(x, np.log(y), 1)[0]) for y in ys]
            fits.append((float(ys.mean(0)[-1]), float(np.mean(slopes)), float(np.std(slopes))))
        rows.append({"param": name, "step": step, "own": fits[0], "fresh": fits[1], "diffuse": fits[2],
                     "certificate": None if cap is None else {"law": str(cap.law), "null": cap.position_null,
                                                              "own": str(cap.own.outcome),
                                                              "population": str(cap.population.outcome)}})
        c = rows[-1]["certificate"] or {}
        print(f"{name:44s} step {step}: own {fits[0][0]:.3f} ({fits[0][1]:+.2f}+-{fits[0][2]:.2f})  fresh "
              f"{fits[1][0]:.3f} ({fits[1][1]:+.2f}+-{fits[1][2]:.2f})  diffuse {fits[2][0]:.3f} "
              f"({fits[2][1]:+.2f})  [{c.get('law')}, own {c.get('own')}, population {c.get('population')}]",
              flush=True)
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": model, "values": values, "seeds": seeds, "steps": steps, "batch": batch,
                                "lr": lr, "rank": rank, "rows": rows}) + "\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--values", default="64,128,256")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.0 ** -6)
    ap.add_argument("--rank", default="full", choices=("full", "auto"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run(args.model, [int(v) for v in args.values.split(",")], args.seeds, args.steps, args.batch, args.lr, args.rank,
        args.out)


if __name__ == "__main__":
    main()
