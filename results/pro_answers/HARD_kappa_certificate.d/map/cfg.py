"""Print the proxy configs arm (d) traces (no trace)."""
import sys
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from experiments.demos import architecture_part as ap
for v in ("dense", "gdn", "kda"):
    c = ap.proxy(v)
    d = asdict(c)
    print(v, {k: d[k] for k in ("arch", "width", "depth", "vocab", "seq", "head_dim", "qk_norm", "mixers", "dims",
                                "batch_seqs", "betas", "eps", "weight_decay", "trace_axes", "reference") if k in d})
