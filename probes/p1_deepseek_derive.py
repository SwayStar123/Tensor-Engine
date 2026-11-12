"""Item 1: derive_for(release DeepSeek graph, ADAM): unresolved, issues, wall time. Trace as arms._cached_engine does."""
import torch
from common import release_cfg, timed
from experiments.release import arms
from tensor_engine import ADAM, derive_for, trace

import os
arms.TRACE_BATCH = int(os.environ.get('TRACE_BATCH', arms.TRACE_BATCH))
print('TRACE_BATCH', arms.TRACE_BATCH)
cfg = release_cfg("deepseek")
print("cfg: width", cfg.width, "depth", cfg.depth, "experts", cfg.experts, "dims", cfg.dims, "trace_axes", cfg.trace_axes)
key = arms._engine_key(cfg)
builder, example = arms._builders(key)
axes = dict(key[7])
with timed() as t:
    traced = trace(builder, example, None, {"idx": "BT"}, axes=axes, scale_bases={"batch": key[8][0], "tokens": key[8][1]})
print(f"trace wall time: {t.seconds:.1f}s; params {len(traced.graph.params)}, ops {len(traced.graph.ops)}")
with timed() as t:
    d = derive_for(traced.graph, ADAM)
print(f"derive_for wall time: {t.seconds:.1f}s")
print("unresolved:", d.unresolved)
print("issues:", [str(i) for i in d.issues])
print("n stated:", len(d.stated))
import resource; print("peak RSS GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6)
