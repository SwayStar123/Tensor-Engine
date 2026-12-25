"""What-if: which output-side floored-divisor premises close if missing init row kinds succeeded.

Monkeypatches `Primitive.init_rows` in this process only, then re-asks the shipped `floor_certificate`.

    python -m experiments.row_moment_whatif.whatif run <model> <optimizer> <out.json>
    python -m experiments.row_moment_whatif.whatif report <json>...
"""
from __future__ import annotations

import json
import sys

FLOOR = "depth_read floor rows"     # pseudo-kind: `DepthRead` declares no `floor_rows`
MODES = ("values", "all inputs", "unconditional")
# The input slots a kind carries into its output (summands, mixed or multiplied values); None: every input.
# Gates, softmax and routing weights and logits are left out.
VALUE_SLOTS = {"mix": [1], "hyper_residual": [0, 3], "pool": [0], "route": [1], "attend": [1],
               "delta_rule": [0, 1, 2], "add": None, "concat": None, "mul": None, "contract": None,
               "depth_read": None, "depth_push": None}


def kind_of(op) -> str:
    return op.attrs["fn"] if op.kind == "act" else op.kind


def run(model: str, optimizer: str, out: str) -> None:
    import torch

    from experiments.frontier_rules import OPTIMIZERS
    from experiments.models.frontier import REDUCED
    from tensor_engine import derive_for, measurable, parameterize, trace
    from tensor_engine.objectives import CROSS_ENTROPY
    from tensor_engine.primitives import base, of
    from tests.derivation_grid import RULE_SETTINGS

    certify, premised = base.floor_certificate, {}

    def record(op, d, side):
        if side == "output":
            premised[op.output.name] = op
        return certify(op, d, side)

    base.floor_certificate = record
    replica = REDUCED[model]
    torch.manual_seed(0)
    graph = trace(replica.build, lambda m: (torch.randint(0, 256, (2, replica.seq)),), None, {"idx": "BT"},
                  axes=replica.trace_axes, objective=CROSS_ENTROPY).graph
    d = derive_for(graph, OPTIMIZERS[optimizer])
    for gauge, scale in RULE_SETTINGS:
        parameterize(d, OPTIMIZERS[optimizer], gauge, scale)
    base.floor_certificate = certify

    native, state = base.Primitive.init_rows, {"kinds": frozenset(), "mode": "values"}

    def over_of(x, over, kind):
        return x.dims if kind == "reshape" else x.dims[-min(len(over), len(x.dims)):]

    class Certified(measurable.Rows):
        """Every row `Rows.of` could certify taken as certified: what a rule refuses here it refuses by itself."""

        def of(self, t, over):
            rows = bool(over) and t.producer is not None and t.dims[-len(over):] == tuple(over)
            return measurable.EVERY if rows and not self.zeros[t.name] else None

    assumed: list = []

    def assume():
        if not assumed:
            assumed.append(Certified(d))
        return assumed[0]

    fired: set = set()

    def stubbed(self, op, over, rows):
        level = native(self, op, over, rows)
        kind = kind_of(op)
        # stub only a rule's own refusal: one inherited from an input's rows is left to that input
        if level is not None or kind not in state["kinds"] or native(self, op, over, assume()) is not None:
            return level
        site = (kind, op.output.name, "x".join(x.name for x in over))
        if state["mode"] == "unconditional":
            fired.add(site)
            return measurable.EVERY
        slots = VALUE_SLOTS.get(kind, [0]) if state["mode"] == "values" else None
        # Graph inputs, scalars and exactly zero tensors carry no row to certify.
        read = [op.inputs[i] for i in (range(len(op.inputs)) if slots is None else slots)]
        read = [x for x in read if x.producer is not None and x.dims and not rows.zeros[x.name]]
        if all(rows.of(x, over_of(x, over, kind)) is not None for x in read):
            fired.add(site)
            return measurable.EVERY
        return None

    base.Primitive.init_rows = stubbed
    depth_reads = {type(of(op)) for op in graph.ops if op.kind == "depth_read"}
    declared = {cls: cls.floor_rows for cls in depth_reads}

    def closed(kinds, mode) -> set:
        state.update(kinds=frozenset(kinds), mode=mode)
        for cls, rows_of in declared.items():
            cls.floor_rows = ((lambda self, op: op.output.dims[-1:]) if FLOOR in kinds else rows_of)
        d.row_floors._found.clear()     # its only cache; the analysis of the graph is kept
        fired.clear()
        return {name for name, op in premised.items() if certify(op, d, "output") is not None}

    kinds = sorted({kind_of(op) for op in graph.ops}) + ([FLOOR] if depth_reads else [])

    def first_blocker(name) -> str:
        """The nearest kind on the value path from the premise's op that refuses whatever its inputs hold."""
        op = premised[name]
        over = of(op).floor_rows(op)
        if not over:
            return FLOOR
        while True:
            if native(of(op), op, over, assume()) is None:
                return kind_of(op)
            slots = VALUE_SLOTS.get(kind_of(op), [0])
            real = d.row_floors
            x = next(x for i in (range(len(op.inputs)) if slots is None else slots)
                     if (x := op.inputs[i]).producer is not None and not real.zeros[x.name]
                     and real.of(x, over_of(x, over, kind_of(op))) is None)
            over = over_of(x, over, kind_of(op))
            op = x.producer

    baseline = closed((), "values")
    result = {"model": model, "optimizer": optimizer, "kinds": kinds, "premises": sorted(premised),
              "baseline": sorted(baseline), "first": {n: first_blocker(n) for n in sorted(premised)}, "modes": {}}
    for mode in MODES:
        full = closed(kinds, mode)
        sites = sorted(fired)
        without = {k: closed([j for j in kinds if j != k], mode) for k in kinds}
        needs = {n: [k for k in kinds if n not in without[k]] for n in sorted(full)}
        # Closure is monotone in the stubbed set and each premise's necessary kinds are checked sufficient, so
        # under any set S exactly the premises with `needs[n] <= S` close.
        for need in {tuple(v) for v in needs.values()}:
            got = closed(need, mode)
            assert all(n in got for n, v in needs.items() if tuple(v) == need), (mode, need)
        result["modes"][mode] = {"full": sorted(full), "needs": needs, "sites": sites}
        print(mode, len(full), "/", len(premised), flush=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


def report(paths: list[str]) -> None:
    runs = [json.load(open(p)) for p in paths]
    replicas = {"DeepSeek-V4.1": "deepseek", "Kimi-K3": "kimi"}
    groups = {label: [r for r in runs if r["model"].startswith(key)] for label, key in replicas.items()}
    for label, group in groups.items():
        print(f"\n## {label}: {len(group)} derivations, {sum(len(r['premises']) for r in group)} premises, "
              f"baseline closed {sum(len(r['baseline']) for r in group)}")
        same = {json.dumps([r["premises"], r["first"], {m: r["modes"][m]["needs"] for m in MODES}]) for r in group}
        print("distinct results across derivations:", len(same))
        r = group[0]
        first: dict = {}
        for n, k in r["first"].items():
            first.setdefault(k, []).append(n)
        print("first blocker (per derivation):", {k: len(v) for k, v in sorted(first.items())})
        for mode in MODES:
            needs = r["modes"][mode]["needs"]
            print(f"\n### mode: {mode} (closable {len(needs)} of {len(r['premises'])} per derivation)")
            for blocker, names in sorted(first.items()):
                behind = sorted({tuple(sorted(set(needs[n]) - {blocker})) for n in names if n in needs})
                print(f"  behind {blocker} ({len(names)}):", [list(b) for b in behind])
            alone = {k: sum(set(v) <= {k} for x in group for v in x["modes"][mode]["needs"].values())
                     for k in r["kinds"]}
            print("  one kind at a time:", {k: v for k, v in alone.items() if v})

    print("\n## best sets (exact)")
    for label, group in [*groups.items(), ("both", runs)]:
        total = sum(len(r["premises"]) for r in group)
        for mode in MODES:
            needs = [frozenset(v) for r in group for v in r["modes"][mode]["needs"].values()]
            used = sorted(set().union(*needs))

            def count(s):
                return sum(n <= s for n in needs)

            # A best set of at most k kinds is a union of need sets, so those are all the candidates.
            unions = {frozenset()}
            for need in set(needs):
                unions |= {u | need for u in unions}
            greedy: list = []
            for _ in range(4):
                greedy.append(max((k for k in used if k not in greedy), key=lambda k: count(set(greedy) | {k})))
            print(f"\n{label} / {mode}: {total} premises")
            print("  greedy:", [(k, count(set(greedy[:i + 1]))) for i, k in enumerate(greedy)])
            for k in range(1, 5):
                top = max((u for u in unions if len(u) <= k), key=count)
                print(f"  k={k}: {count(top)} {sorted(top)}")
            print("  frontier:", [(k, max(count(u) for u in unions if len(u) <= k)) for k in range(len(used) + 1)])
            for share in (0.5, 1.0):
                hit = min((u for u in unions if count(u) >= share * total), key=len, default=None)
                if hit is None:
                    print(f"  {share:.0%}: unreachable (max {count(set(used))}/{total})")
                else:
                    ties = sorted(sorted(u) for u in unions if len(u) == len(hit) and count(u) >= share * total)
                    print(f"  {share:.0%}: {len(hit)} kinds, {len(ties)} minimal set(s): {ties[:6]}")


if __name__ == "__main__":
    run(*sys.argv[2:]) if sys.argv[1] == "run" else report(sys.argv[2:])
