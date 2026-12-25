"""The reader's layout facts against the frontend's on every traced node of the community corpus.

    python -m experiments.index_map.compare [case ...] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

import torch
from torch.utils import _pytree as pytree

from experiments.index_map.capture import axis_fact, traced
from experiments.index_map.reader import Reader, part_roles, sources
from tensor_engine.frontend import LAYOUT_ROLES, Value
from tensor_engine.fx_ops import op_key
from tests.test_community_model_corpus import CASES


def role_of(layouts: dict):
    def role(root) -> str:
        if root[0] != "in":
            return "feat"
        return LAYOUT_ROLES.get(layouts.get(root[1], "")[root[2]:root[2] + 1], "feat")
    return role


def merged(parts: tuple) -> tuple:
    return tuple(role for k, role in enumerate(parts) if k == 0 or parts[k - 1] != role)


def compare_case(case) -> dict:
    started = time.time()
    builder, refusal = traced(case)
    if builder is None:
        return {"case": case.name, "refusal": refusal, "nodes": 0}
    readers = [Reader(gm, record, raw).run()
               for gm, record, raw in list(zip(builder.gms, builder.records, builder.raw_modules))[:2]]
    reader, role = readers[0], role_of(case.layouts)
    counts, differing, relations, unread = Counter(), [], Counter(), Counter()
    for found in reader.maps.values():
        relations.update(relation[0] for leaf in found for relation in leaf.values())
    for node in builder.gms[0].graph.nodes:
        labels = reader.labels.get(node.name)
        if labels is None:
            continue
        counts["nodes"] += 1
        if node.name in reader.notes:
            unread[f"{op_key(node) or node.op}: {reader.notes[node.name]}"] += 1
        leaves = pytree.tree_leaves(builder.records[0][node.name])
        tensors = [(leaf, label) for leaf, label in zip(leaves, labels) if isinstance(leaf, torch.Tensor)]
        other = readers[1].labels.get(node.name)
        if other is not None:           # the reading is a function of structure: the same at the other width
            same = [[part_roles(l, role, readers[0].found) for l in label] for label in labels if isinstance(label, list)] == \
                   [[part_roles(l, role, readers[1].found) for l in label] for label in other if isinstance(label, list)]
            counts["nodes read alike at both widths" if same else "nodes read differently at the two widths"] += 1
        value = builder.values.get(node.name)
        if len(tensors) != 1:
            continue
        tensor, label = tensors[0]
        counts["tensor nodes"] += 1
        counts["axes"] += tensor.dim()
        if not isinstance(value, Value) or len(value.axes) != tensor.dim():
            counts["axes the frontend keeps no layout for"] += tensor.dim()
            continue
        for axis, (kept, read) in enumerate(zip(value.axes, label)):
            theirs, ours = merged(axis_fact(kept)[1]), part_roles(read, role, reader.found)
            runtime = any(reader.found(r)[0] == "in" for r in sources(read))
            if tensor.shape[axis] == 1:
                counts["unit axes" if theirs == ours else "unit axes, role differs"] += 1
            elif theirs == ours:
                counts["axes agreeing"] += 1
                if axis_fact(kept)[4]:      # the frontend reads this extent at runtime
                    counts["runtime extents the reader traces to an input axis" if runtime
                           else "runtime extents the reader does not trace"] += 1
            else:
                counts["axes differing"] += 1
                differing.append({"node": node.name, "op": op_key(node) or node.op, "axis": axis,
                                  "shape": list(tensor.shape), "frontend": theirs, "reader": ours,
                                  "kind": value.kind})
    return {"case": case.name, "refusal": refusal, "seconds": round(time.time() - started, 1), **counts,
            "relations": dict(relations), "unread": dict(unread), "differing": differing}


def difference(item: dict) -> str:
    """What a differing axis shows, from the two readings alone."""
    theirs, ours = tuple(item["frontend"]), tuple(item["reader"])
    if set(theirs) < set(ours):
        return "reader finer: a flattened axis kept as its digits"
    if item["kind"] == "ids":
        return ("reader sharper: an index axis sized by the batch" if ours == ("batch",)
                else "convention: the frontend calls every index axis a position; the reader has no lineage for it")
    return "reader looser: probe resolution (a window as wide as the axis reads as whole)"


def summary(results: list) -> dict:
    keys = ("nodes", "tensor nodes", "axes", "axes agreeing", "axes differing", "unit axes", "unit axes, role differs",
            "axes the frontend keeps no layout for", "nodes read alike at both widths",
            "nodes read differently at the two widths", "runtime extents the reader traces to an input axis",
            "runtime extents the reader does not trace")
    total = {key: sum(result.get(key, 0) for result in results) for key in keys}
    total["cases"] = len(results)
    total["cases the frontend refuses"] = sum(result["refusal"] is not None for result in results)
    total["nodes not replayed"] = sum(sum(result.get("unread", {}).values()) for result in results)
    total["differences"] = dict(Counter(difference(item) for result in results for item in result.get("differing", [])))
    relations = Counter()
    for result in results:
        relations.update(result.get("relations", {}))
    total["relations"] = dict(relations)
    return total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--out")
    options = parser.parse_args()
    results = []
    for case in CASES:
        if options.cases and case.name not in options.cases:
            continue
        result = compare_case(case)
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "differing"}), flush=True)
        for item in result.get("differing", [])[:40]:
            print("   ", item, flush=True)
    print(json.dumps(summary(results), indent=1))
    if options.out:
        with open(options.out, "w") as out:
            json.dump({"summary": summary(results), "cases": results}, out, indent=1)


if __name__ == "__main__":
    main()
