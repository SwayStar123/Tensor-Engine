"""Blind check, normalisation and depth: the engine's reading of one case at one shape through its API: the rule
table, each parameter's first step (`step_constants`), and the numbers `replica.rules` must reproduce."""
from __future__ import annotations

import warnings

from cases import OPTIMIZERS, Case, graph
from replica import BASE_WIDTH
from tensor_engine import derive_for, format_table, parameterize
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS
from tensor_engine.validate import _ratios_of

VOCAB, CLASSES = 16, 4


def base() -> dict:
    return {"in": VOCAB, "n": BASE_WIDTH, "out": CLASSES}


def derived(case: Case, opt: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = graph(case)
        d = derive_for(g, OPTIMIZERS[opt], init_independent_of=("depth",))
        return g, d, parameterize(d, OPTIMIZERS[opt])


def model(case: Case, opt: str, n: int, depth: int):
    g, d, rules = derived(case, opt)
    ratios = _ratios_of({"width": n / BASE_WIDTH, "depth": depth})
    return GraphModel(g, d, rules, Shape(base(), ratios, {"stream": 1}))


def table(case: Case, opt: str) -> str:
    return format_table(derived(case, opt)[2])


def applied(case: Case, opt: str, n: int, depth: int) -> dict:
    """name -> (init std of layer 0 (None: all ones), lr at base lr 1): what the shipped model executes."""
    m = model(case, opt, n, depth)
    groups = {g["name"]: g for g in _measuring_param_groups(m, 1.0, DEFAULT_EPS, optimizer=OPTIMIZERS[opt],
                                                            base_betas=DEFAULT_BETAS)}
    out = {}
    for key, p in m.params.items():
        name, layer = key.rsplit("__", 1)
        if layer == "0":
            ones = bool((p == 1).all())
            out[name] = (None if ones else float(p.detach().pow(2).mean().sqrt()), groups[key]["lr"])
    return out


def first_step(case: Case, opt: str, n: int, depth: int, batch: int) -> dict:
    """("gain" | "fro", name, layer) and ("rms" | "aligned" | "group_gain", name): `step_constants`' prediction."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc = step_constants(model(case, opt, n, depth), OPTIMIZERS[opt], batch=batch, seq_len=1, betas=DEFAULT_BETAS)
    out = {}
    for (name, layer), p in sc.params.items():
        out["gain", name, layer] = p.gain
        out["fro", name, layer] = p.step_fro
    for name in {name for name, _ in sc.params}:
        try:
            space = sc.function_space({name})
        except Exception as error:       # a refused function-space reading is reported, not hidden
            out["refused", name] = f"{type(error).__name__}: {error}"
            continue
        out["rms", name], out["aligned", name] = space["rms"], space["aligned"]
    return out
