"""The two trace deviations of probe.py, checked at a vocabulary where they fit in memory: the graph-equals-model check
passes, and the trace example's sequence count (1 in the probe, 8 in the demo) leaves every engine group unchanged.
usage: check_trace.py WIDTH VOCAB"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.demos import plan
from experiments.release import arms
from experiments.release.config import RunConfig

width, vocab = int(sys.argv[1]), int(sys.argv[2])
groups = {}
for seqs, check in ((1, True), (8, False)):
    c = plan.config("dense", "engine", width, -8, 1)
    c.update(vocab=vocab, compile=False, reference={**c["reference"], "trace_seqs": seqs})
    cfg = RunConfig(**c)
    _trace = arms.trace
    arms.trace = lambda *a, **kw: _trace(*a, **{**kw, "check": check})
    model, g, info = arms.build(cfg)
    arms.trace = _trace
    groups[seqs] = [{k: v for k, v in x.items() if k != "params"} for x in g]
    print(f"V {vocab} trace_seqs {seqs} check {check}: unresolved {info['derivation'].unresolved}, {len(g)} groups")
assert groups[1] == groups[8], "trace example size changes the groups"
print("groups identical for trace_seqs 1 and 8")
