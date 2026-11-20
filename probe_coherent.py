"""Probe: coherent_at_init(every=True) keys versus the names _coherent_param_queries indexes."""
import traceback
from tensor_engine import provenance
from tests.rulecheck_differential_shared import GRAPHS, NEW_KIND_GRAPHS

graphs = {**GRAPHS, **NEW_KIND_GRAPHS}
for gname, name in (("frontier_mix_fixed_sums", "S_pre"), ("frontier_attnres", "read_attn0"),
                    ("frontier_attnres", "ln_attn0"), ("frontier_sink_softmax", "probs"),
                    ("deep_normalized_logit", "res_attn"), ("deep_normalized_logit", "logit_scale"),
                    ("hdit", "skip")):
    try:
        g = graphs[gname]()
        op = g.tensors[name].producer
        keys = provenance.coherent_at_init(g, every=True)
        print(gname, name, "op", op.kind, op.name if hasattr(op, "name") else "", "param", op.param and op.param.name,
              "output", op.output.name, "in keys:", name in keys)
        print("   keys", sorted(keys))
        print("   copy_sums", [(c.site, c.identical, c.bound is not None, c.mean) for c in provenance.copy_sums(g)])
    except Exception:
        traceback.print_exc()
