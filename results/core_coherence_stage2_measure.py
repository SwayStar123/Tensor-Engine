"""Core init-coherence verdicts vs provenance, per kind, on the derivation grid and three reduced replicas.

    python results/core_coherence_stage2_measure.py dump OUT.json     # from a master checkout: provenance's verdicts
    python results/core_coherence_stage2_measure.py compare OUT.json  # from this branch: core vs that dump, and
                                                                      # this branch's provenance vs master's
"""
import json
import sys
from collections import Counter

from tensor_engine import provenance
from tensor_engine.rules import reads_init_coherence


def graphs():
    import torch
    from experiments.models.frontier import REDUCED
    from tensor_engine import trace
    from tensor_engine.objectives import CROSS_ENTROPY
    from tests.derivation_grid import GRAPHS
    for name, make in GRAPHS.items():
        yield name, make()
    for model in ("deepseek_v41", "deepseek_v41_headwise", "kimi_k3"):
        r = REDUCED[model]
        torch.manual_seed(0)
        t = trace(r.build, lambda m: (torch.randint(0, 256, (2, r.seq)),), None, {"idx": "BT"},
                  axes=r.trace_axes, objective=CROSS_ENTROPY)
        yield "replica_" + model, t.graph


def verdicts(g):
    named = provenance.coherent_at_init(g)
    recs = {c.op: c for c in provenance.init_coherence(g)}
    premised = provenance.premised_sums(g)
    return {op.output.name: [op.kind, sorted(named.get(op.output.name, ())),
                             recs[op.output.name].reason if op.output.name in recs else "",
                             sorted(p.name for p in premised.get(op.output.name, ((), ()))[1])]
            for op in g.ops if reads_init_coherence(op) or op.output.name in recs or op.output.name in named}


def compare(master):
    from tensor_engine import core
    from tensor_engine.graph import AVERAGED
    from tensor_engine.primitives import of
    from tensor_engine.rules import slot_dim, summed_links, unanchored_summed_dims
    table, moved = Counter(), Counter()
    for name, g in graphs():
        with provenance.memoized({}):
            prov = provenance.init_provenance(g)
            mine = verdicts(g)
            for o, (kind, coh, reason, prem) in master[name].items():
                op = g.tensors[o].producer
                summed = [slot_dim(op, ends[0]) for ends in summed_links(op)] + list(unanchored_summed_dims(op))
                summed += [d for d in of(op).coherence_count_dims(op) if d.name != AVERAGED]
                growing = tuple(d for d in summed if provenance.grows((d,)))
                reading = prov.core.get(o, core.Coherence(False, (), ()))
                clt = reading.clt or bool(growing) and len(provenance.core_clt(op, growing, prov)[0]) == len(growing)
                where = "replicas" if name.startswith("replica_") else "grid"
                table[(where, kind, "prov LLN" if coh else "prov CLT", "core CLT" if clt else "core not CLT")] += 1
                if (not coh) != clt:
                    print("disagrees", name, o, kind, coh, reason[:80])
                if mine.get(o, [kind, [], "", []])[1::2] != [coh, prem]:
                    moved[kind] += 1
                    print("provenance moved", name, o, (coh, prem), mine.get(o))
    for k, v in sorted(table.items()):
        print(v, *k, sep="\t")
    print("branch provenance differs from master's at:", dict(moved))


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        out = {}
        for name, g in graphs():
            with provenance.memoized({}):
                out[name] = verdicts(g)
        json.dump(out, open(sys.argv[2], "w"), indent=0)
    else:
        compare(json.load(open(sys.argv[2])))
