"""Setup on a target whose sharing / trainability differs from the trace: each must be refused."""
import warnings
warnings.simplefilter("ignore")
from harness import run, short
from models import *
from tensor_engine import CROSS_ENTROPY, MSE

for label, traced_build, target in (
        ("trace tied, target untied", P(TiedLM), TiedLM(16, tied=False)),
        ("trace untied, target tied", P(TiedLM, tied=False), TiedLM(16)),
        ("trace trainable, target frozen", P(Frozen, how="none"), Frozen(16, "flag")),
        ("trace frozen, target trainable", P(Frozen, how="flag"), Frozen(16, "none")),
        ("trace trainable, target grad-hooked", P(Frozen, how="none"), Frozen(16, "hook"))):
    lm_case = isinstance(target, TiedLM)
    traced, derivation, rules = run(label, traced_build, ide if lm_case else xe, {"i": "BT"} if lm_case else {"x": "BF"},
                                    objective=CROSS_ENTROPY if lm_case else MSE,
                                    conf=False)
    try:
        traced.init_(target, rules, {"width": 16})
        print("  SETUP ACCEPTED")
    except Exception as e:
        print("  SETUP REFUSED", short(e))
