"""Trace the V23b ConvNeXt and print the engine's width rules for SGD, Adam, Muon, sign (LION)."""
import sys
import warnings

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from model import ConvNeXt  # noqa: E402
from tensor_engine import ADAM, CROSS_ENTROPY, LION, MUON, SGD, derive_for, format_stated, format_table, parameterize, trace  # noqa: E402

warnings.simplefilter("always")
x = torch.randn(2, 3, 32, 32)
traced = trace(ConvNeXt, lambda m: (x,), widths=(4, 8), layouts={"x": "BCHW"}, objective=CROSS_ENTROPY)
for name, opt in [("SGD", SGD), ("ADAM", ADAM), ("MUON", MUON), ("SIGN/LION", LION)]:
    print(f"===== {name}")
    try:
        d = derive_for(traced.graph, opt)
        print(format_table(parameterize(d, opt)))
        if name == "ADAM":
            print(format_stated(d.stated))
    except Exception as e:  # report refusals verbatim
        print("REFUSED:", type(e).__name__, e)
