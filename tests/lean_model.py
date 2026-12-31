"""The Lean rule model's hand-written and generated source, for tests that read it."""
import re

from tensor_engine.rulelang.lean import TARGET

RULES = TARGET.parent
MODEL_MODULES = ("Op", "Parse", "Gains", "Read", "Lang", "Gen", "Forward", "Delta", "Backward", "ParamActivation",
                 "Model")


def model_source() -> str:
    """The rule model's modules, comments removed."""
    text = "\n".join((RULES / f"{m}.lean").read_text(encoding="utf-8") for m in MODEL_MODULES)
    return re.sub(r"/-.*?-/|--[^\n]*", "", text, flags=re.DOTALL)
