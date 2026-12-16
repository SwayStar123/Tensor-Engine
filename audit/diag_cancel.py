"""Diagnosis (c): cancel_small's derivation: forward / attained_forward, divided tensors, stated premises at diff/y."""
import sys
sys.path.insert(0, "audit")
from attack_cancel import cancel_small  # noqa: E402
from tensor_engine import ADAM, derive_for  # noqa: E402

d = derive_for(cancel_small(), ADAM)
for t in ("W", "negh", "diff", "z", "y", "ln"):
    print(f"{t}: forward {d.forward.get(t)} attained {d.attained_forward.get(t)} delta {d.delta.get(t)}")
for s in d.stated:
    print("stated:", s.name, "| at", getattr(s, "at", ""), "|", str(getattr(s, "text", getattr(s, "statement", "")))[:160])
