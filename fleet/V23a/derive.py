"""Engine derivation for fleet/V23a/mamba.py under SGD, AdamW, Muon and sign (Lion's update geometry)."""
import sys
import warnings

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mamba import LM  # noqa: E402
from tensor_engine import ADAM, CROSS_ENTROPY, LION, MUON, SGD, derive_for, format_stated, format_table, parameterize, trace  # noqa: E402

torch.manual_seed(0)
tokens = torch.randint(0, 32, (4, 9))
example = lambda model: (tokens[:, :-1],)
traced = trace(LM, example, widths=(16, 32), layouts={"ids": "BT"}, objective=CROSS_ENTROPY)
for name, opt in [("SGD", SGD), ("AdamW", ADAM), ("Muon", MUON), ("sign/Lion", LION)] + [
        (n, None) for n in sys.argv[1:]]:
    if opt is None:
        continue
    print(f"===== {name}")
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            d = derive_for(traced.graph, opt)
            print(format_table(parameterize(d, opt)))
        for x in w:
            print("WARNING:", str(x.message)[:300])
        if name == "AdamW":
            print(format_stated(d.stated))
    except Exception as e:
        print("ERROR", type(e).__name__, str(e)[:2000])
