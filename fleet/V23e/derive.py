"""Trace the plain model along width and print the engine's rules for Adam(W) and Muon."""
import sys
import warnings
import torch
from tensor_engine import ADAM, MUON, CROSS_ENTROPY, derive_for, parameterize, format_table, format_stated, trace
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from model import Decoder

torch.manual_seed(0)
tokens = torch.randint(0, 32, (4, 9))
example = lambda model: (tokens[:, :-1],)
traced = trace(Decoder, example, None, {"ids": "BT"}, axes={"width": (16, 32), "depth": (1, 2)}, objective=CROSS_ENTROPY)
for name, opt in (("ADAM", ADAM), ("MUON", MUON)):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        derivation = derive_for(traced.graph, opt)
    print(f"===== {name}  warnings: {sorted({str(x.category.__name__) for x in w})}")
    print(format_table(parameterize(derivation, opt)))
    print(format_stated(derivation.stated))
