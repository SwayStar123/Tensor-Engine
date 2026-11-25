"""The variant's `architecture_part.graph_model` objects a `LimitModel` needs, pickled (traced at 8 positions: the graph
runs at any sequence length; 32 positions need 7 GB).

    python pickle_model.py gdn|kda out.pkl
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import cloudpickle
import torch

from experiments.demos import architecture_part, predictions

torch.set_num_threads(2)
cfg = predictions.proxy_config(sys.argv[1], seq=8)
m = architecture_part.graph_model(cfg)
cloudpickle.dump(dict(graph=m.graph, derivation=m.derivation, rules=m.rules, base=dict(m.shape.base),
                      base_depth=dict(m.shape.base_depth), ratios=dict(m.shape.ratios), base_init=m.base_init,
                      eps=cfg.eps, betas=tuple(cfg.betas)), open(sys.argv[2], "wb"))
