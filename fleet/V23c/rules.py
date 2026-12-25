"""Width parameterizations as {param: (init variance exponent | None for zero, lr exponent)} per optimizer."""
HIDDEN_W = ["t2.weight", "qkv.weight", "proj.weight", "fc1.weight", "fc2.weight"]
INPUT_W = ["patch.weight", "t1.weight", "cls.weight"]
HIDDEN_B = ["patch.bias", "t1.bias", "t2.bias", "qkv.bias", "proj.bias", "fc1.bias", "fc2.bias"]
ZERO_HIDDEN_W = ["mod.weight", "fmod.weight"]
ZERO_B = ["mod.bias", "fmod.bias"]

# blind lr exponents: (input, hidden, output weight, hidden bias, output bias)
BLIND_LR = {"sgd": (1, 0, -1, 1, 0), "adam": (0, -1, -1, 0, 0), "sign": (0, -1, -1, 0, 0),
            "muon": (0.5, 0, -0.5, 0, 0)}   # muon vectors run Adam (exponent 0) in the harness; see blind.md


def blind(kind):
    i, h, o, hb, ob = BLIND_LR[kind]
    r = {n: (0.0, i) for n in INPUT_W} | {n: (-1.0, h) for n in HIDDEN_W} | {n: (0.0, hb) for n in HIDDEN_B}
    r |= {n: (None, h) for n in ZERO_HIDDEN_W} | {n: (None, hb) for n in ZERO_B}
    r |= {"out.weight": (None, o), "out.bias": (None, ob)}
    return r


# the engine's rules (fleet/V23c/engine.py output) differ from the blind ones only on the attention block
ENGINE_ATTN = {"sgd": (-0.5, 0.5, 0.5), "adam": (-1.25, -0.25, -0.75), "sign": (-1.25, -0.25, -0.75),
               "muon": (-0.25, -0.25, 0.25)}     # lr exponents of qkv.weight, qkv.bias, proj.weight


def engine(kind):
    qw, qb, pw = ENGINE_ATTN[kind]
    return blind(kind) | {"qkv.weight": (-1.5, qw), "qkv.bias": (-0.5, qb), "proj.weight": (-0.5, pw)}
