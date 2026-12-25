"""Trace GCN / GAT over width and nodes and print the engine's coefficients per optimizer."""
import sys
import warnings
import torch
from tensor_engine import ADAM, LION, MUON, SGD, CROSS_ENTROPY, derive_for, format_stated, format_table, parameterize, trace
sys.path.insert(0, "fleet/V23d")
from models import D_IN, GAT, GCN  # noqa: E402

warnings.simplefilter("default")
example = lambda m: (torch.randn(*(1,) * (len(m.layout) - 2), m.nodes, D_IN, generator=torch.Generator().manual_seed(0)),)
for cls in [{"GCN": GCN, "GAT": GAT}[c] for c in sys.argv[1:] or ("GCN", "GAT")]:
    traced = trace(cls, example, None, {"x": cls.layout}, axes={"width": (8, 16)},
                   objective=CROSS_ENTROPY)
    for name, opt in (("SGD", SGD), ("AdamW", ADAM), ("Muon", MUON), ("sign", LION)):
        d = derive_for(traced.graph, opt)
        print(f"== {cls.__name__} {name}\n{format_table(parameterize(d, opt))}")
        if name == "AdamW":
            print(format_stated(d.stated))
