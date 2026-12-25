"""Derive every zoo topology under Adam (and SGD) over width x depth; print rules, factors, refusals."""
import sys, time, traceback, warnings
import torch
from tensor_engine import ADAM, SGD, MSE, derive_for, parameterize, format_table, format_stated, trace
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from zoo import ZOO
import zoo2

names = [a for a in sys.argv[2:] if not a.startswith("-")] or list(ZOO)
opt = {"adam": ADAM, "sgd": SGD}[sys.argv[1]]
x = torch.randn(16, 8)
for name in names:
    print(f"\n===== {name} / {sys.argv[1]}", flush=True)
    t = time.time()
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            traced = trace(ZOO[name], lambda m: (x,), None, {"x": "BF"}, axes={"width": (8, 16), "depth": (1, 2)},
                           objective=MSE)
            d = derive_for(traced.graph, opt)
            rules = parameterize(d, opt)
        print(format_table(rules))
        print("factors:", {k: str(v) for k, v in d.factors.items()})
        print("unresolved:", d.unresolved, "| lazy:", {k: str(v) for k, v in d.lazy().items()})
        print("stacks:", getattr(traced, "stack_blocks", None))
        for m in {str(i.message)[:300] for i in w}:
            print("WARN:", m)
        if "-v" in sys.argv:
            print(format_stated(d.stated))
    except Exception as e:
        print("REFUSED:", type(e).__name__, str(e)[:1500])
        if "-t" in sys.argv:
            traceback.print_exc()
    print(f"[{time.time() - t:.1f}s]", flush=True)
