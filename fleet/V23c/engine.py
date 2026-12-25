"""Trace the DiT block and print the engine's rules for SGD, AdamW, Muon, sign (Lion)."""
import sys, warnings
import torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dit import DiT, C, IMG, CLASSES
from tensor_engine import ADAM, LION, MSE, MUON, SGD, derive_for, format_stated, format_table, parameterize, trace

torch.manual_seed(0)
x, t, y = torch.randn(4, C, IMG, IMG), torch.rand(4) * 1000, torch.randint(0, CLASSES, (4,))
warnings.simplefilter("always")
traced = trace(DiT, lambda m: (x, t, y), widths=(8, 16), layouts={"x": "BCHW", "t": "B", "y": "B"}, objective=MSE)
for name, opt in [("sgd", SGD), ("adamw", ADAM), ("muon", MUON), ("sign", LION)]:
    print("=" * 30, name)
    try:
        d = derive_for(traced.graph, opt)
        rules = parameterize(d, opt)
        print(format_table(rules))
        if name == "adamw":
            print(format_stated(d.stated))
    except Exception as e:
        print("ERROR", type(e).__name__, e)
