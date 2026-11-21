"""Prompt text for blind wave 5 (cases_w5.py)."""
from setups_w4b import _BD_EXTRA, _BD_SETUP, _BD_TRAINING

SGD_EPS = "- **ε**: irrelevant (SGD has none); say so;\n"


def _swap(text, old, new):
    if old not in text:
        raise KeyError(old)
    return text.replace(old, new)


def register(setups, optimizers):
    for new, old in (("w5-dsmoe-sgd", "w4-dsmoe"), ("w5-mhc-sgd", "w4-mhc"), ("w5-vit-sgd", "vit"),
                     ("w5-resnet-sgd", "resnet")):
        setups[new] = {**setups[old], "optimizers": (("SGD", None),), "eps": SGD_EPS}
    base = setups["w4-auxfree"]
    text = base["setup"]
    limit = text[text.index("- **Limit.**"):text.index("- **Routing.**")]
    bd = _BD_SETUP.replace("n, L, B, D → ∞", "n, E, B, D → ∞").replace(
        "Along n and L the init", "Along n and E the init").replace("Sequence length, vocabulary",
                                                                    "Depth, k, sequence length, vocabulary")
    text = _swap(text, limit, bd)
    text = _swap(text, "a fraction 2/E of a step's 256\n  tokens", "a fraction 2/E of a step's 32·B\n  tokens")
    text = _swap(text, "k · 256 / N − load_e), with load_e the number of the step's 256 tokens",
                 "k · 32B / N − load_e), with load_e the number of the step's 32·B tokens")
    text = _swap(text, text[text.index("- **Training.**"):], _BD_TRAINING)
    setups["w5-auxfree-bd"] = {**base, "setup": text, "optimizers": (("ADAMW_BD", None),), "extra":
                               _BD_EXTRA.replace("of n and L", "of n and E"), "axes": "n, E, B and D"}
