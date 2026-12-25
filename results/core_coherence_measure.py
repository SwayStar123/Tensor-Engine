"""Core init-coherence verdict vs provenance's, per contraction, on the grid graphs and the release replicas."""
import sys
from collections import Counter
sys.path.insert(0, "/home/user/Tensor-Engine")
from tensor_engine import core, provenance, certificate
from tensor_engine.provenance import init_provenance

def core_verdicts(graph):
    zero = init_provenance(graph).zero
    lines = certificate.overlap_lines(graph, zero)
    reply = core.ask("coherence\n" + "\n".join(lines))
    out = {}
    for line in reply.splitlines():
        if line.strip():
            name, exact = line.rsplit(" ", 1)
            out[core._unname(name)] = exact == "1"
    prod = core.product_laws("\n".join(lines))
    return out, prod

def graphs():
    from tests.derivation_grid import GRAPHS
    for name, make in GRAPHS.items():
        if "--only-replicas" not in sys.argv:
            yield name, make()
    if "--replicas" in sys.argv:
        import torch
        from experiments.models.frontier import REDUCED
        from tensor_engine import trace
        from tensor_engine.objectives import CROSS_ENTROPY
        for model in ("deepseek_v41", "deepseek_v41_headwise", "kimi_k3"):
            r = REDUCED[model]
            torch.manual_seed(0)
            t = trace(r.build, lambda m: (torch.randint(0, 256, (2, r.seq)),), None, {"idx": "BT"},
                      axes=r.trace_axes, objective=CROSS_ENTROPY)
            yield "replica_" + model, t.graph

from tensor_engine.rules import reads_init_coherence
tally = Counter()
for name, g in graphs():
  with provenance.memoized({}):
      import time; t0 = time.time()
      clt, prod = core_verdicts(g)
      print("##", name, "core", round(time.time() - t0), flush=True)
      named = provenance.coherent_at_init(g)
      recs = {c.op: c for c in provenance.init_coherence(g)}
      for op in g.ops:
          o = op.output.name
          if not (reads_init_coherence(op) or o in recs or o in named):
              continue
          coh = named.get(o, ())
          c = recs.get(o)
          core_clt = o in clt
          key = ("prov CLT" if not coh else "prov LLN") + ("; core CLT" if core_clt else "; core NOT") + (" [rec]" if c else "")
          tally[(op.kind, key)] += 1
          if (not coh and not core_clt) or (coh and core_clt):
              print(f"{name:28s} {key:28s} {o:30s} {op.kind:12s} coh={list(coh)} prod={o in prod} exact={clt.get(o)} "
                    f"| {c.reason[:90] if c else ''}")
for k, v in sorted(tally.items()):
    print(v, k)
