"""The unit-gauge arm: each variant of `absolute_lr_adam/common.py` (branch cl-model-kappa-replication) traced, derived
under Adam, rendered in the unit gauge (`UnitInit`) with the engine's batch / duration factors at an asserted
duration exponent gamma_D = -1/2 (`arms.engine_training`, PR #329), and executed by the engine's own `GraphModel` with
``unit=True, seq_len=SEQ``: unit stored entries, forward multipliers carrying each use's base gain, and the
activation / attention op constants from the engine's init-moment theory (`GraphModel.unit_op_scales`).

The traced-module path (`Traced.init_` / `parameter_multipliers`) evaluates every unit-gauge coefficient at the base
shape to 1, i.e. it is the muP arm there; only `GraphModel` executes the derived O(1) constants.
"""
import contextlib
import functools
import math

import torch
import torch.nn.functional as F

import common
import demo_common as dc
from experiments.release import arms
from tensor_engine import ADAM, MultiplierFree, UnitInit, derive_for, parameterize, trace
from tensor_engine.parameterization import Status
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape, param_groups

REFERENCE_WIDTH = 128
TOKENS = dc.STEPS * dc.BATCH * dc.SEQ
SCALE_BASES = {"batch": dc.BATCH, "tokens": TOKENS}
BASE_EPS = 1e-8
TRAINING_KEYS = ("batch", "steps")
GAUGES = {"unit": UnitInit(), "mup": MultiplierFree()}
COEFFICIENTS = ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


@contextlib.contextmanager
def _torch_sdpa():
    """torch's SDPA while tracing (demo_common's math SDPA does not FX-trace)."""
    patched = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = torch._C._nn.scaled_dot_product_attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = patched


def family(variant):
    """The variant whose graph ``variant`` shares (its spec without the training keys)."""
    s = {k: v for k, v in common.VARIANTS[variant].items() if k not in TRAINING_KEYS}
    return next(name for name, other in common.VARIANTS.items() if other == s)


@functools.lru_cache(maxsize=None)
def engine(name):
    """(traced, derivation, training) of a width-128 variant, traced at widths 128 and 256."""
    s = common.spec(name)

    def build(width):
        return common.finish(s, common.build_llama(s, width, s["depth"], fast=False))
    with torch.random.fork_rng(devices=[]), _torch_sdpa():
        traced = trace(lambda **kw: build(**kw), lambda model: (torch.randint(0, dc.VOCAB, (dc.BATCH, dc.SEQ)),),
                       None, {"idx": "BT"}, axes={"width": (REFERENCE_WIDTH, 2 * REFERENCE_WIDTH)},
                       scale_bases=SCALE_BASES)
    derivation = derive_for(traced.graph, ADAM)
    if derivation.unresolved or derivation.factors:
        raise RuntimeError(f"{name}: unresolved {derivation.unresolved}, factors {sorted(derivation.factors)}")
    return traced, derivation, arms.engine_training(derivation)


@functools.lru_cache(maxsize=None)
def rules(variant, gauge="unit"):
    traced, derivation, training = engine(family(variant))
    out = parameterize(derivation, ADAM, GAUGES[gauge], training=training)
    for name, rule in out.items():
        for c in COEFFICIENTS:
            if isinstance(getattr(rule, c), Undetermined):
                raise RuntimeError(f"{variant}: {name}.{c} undetermined: {getattr(rule, c).reason}")
    return out


def ratios(variant):
    s = common.spec(variant)
    traced = engine(family(variant))[0]
    return traced.ratios({"width": s["width"], "batch": s["batch"], "tokens": s["steps"] * s["batch"] * dc.SEQ})


def graph_model(variant, seed, gauge="unit"):
    """The variant's `GraphModel` at its engine init, drawn from ``seed``: unit gauge with its op constants, or the
    muP gauge at the trace's recorded base init std (the torch module's init law)."""
    traced, derivation, _ = engine(family(variant))
    base = {n: size for n, size in traced.base_sizes.items() if n in traced.graph.dims}
    shape = Shape(base, ratios(variant), dict(traced.graph.base_depths))
    torch.manual_seed(seed)
    if gauge == "unit":
        return GraphModel(traced.graph, derivation, rules(variant, gauge), shape, unit=True, seq_len=dc.SEQ)
    base_std = {p: v for p, (kind, v) in traced.base_init.items() if kind == "normal"}
    return GraphModel(traced.graph, derivation, rules(variant, gauge), shape, base_std)


def groups(model, c):
    """`torch_model.param_groups` at base lr ``c``, base eps 1e-8, base decay 0.1, base betas (0.9, 0.95)."""
    out = param_groups(model, c, BASE_EPS, base_weight_decay=common.WD, base_betas=common.BETAS)
    stepped = {n for n, r in model.rules.items() if r.status is Status.STEPPED}
    held = {g["name"].rsplit("__", 1)[0] for g in out}
    if held != stepped:
        raise RuntimeError(f"groups {sorted(held ^ stepped)} differ from the stepped parameters")
    return out


def coefficients(variant):
    """Per stepped parameter: the unit gauge's multiplier (rule x base gain of its first use), stored init std and
    lr / eps / wd / betas at the variant's ratios; and the op constants (op, layer) -> output scale."""
    model = graph_model(variant, 0)
    rel = model.shape.ratios
    params = {}
    for name, rule in model.rules.items():
        if rule.status is not Status.STEPPED:
            continue
        op = model.first_use[name]
        params[name] = {"multiplier": model.use_multiplier(op), "init_std": rule.init_std.value(rel),
                        **{c: getattr(rule, c).value(rel) for c in COEFFICIENTS}}
        uses = [model.use_multiplier(o) for o in model.graph.ops if o.param is not None and o.param.name == name]
        if len(set(uses)) > 1:
            params[name]["use_multipliers"] = uses
    return {"params": params, "op_scale": {f"{op.output.name}@{layer}": v for (op, layer), v in model.op_scale.items()}}


def graph_equals_module(variant, seed=1):
    """max |logits| difference between the variant's torch module and its muP-gauge `GraphModel` holding the same
    weights (float64), and the logits' rms: the executor runs the traced graph."""
    traced = engine(family(variant))[0]
    module = common.make_model(variant, seed, fast=False).double()
    model = graph_model(variant, seed, "mup").double()
    with torch.no_grad():
        for name, p in module.named_parameters(remove_duplicate=False):
            engine_name = traced.engine_name(name)
            key = model.key(engine_name, 0)
            if key not in model.params:
                continue
            model.params[key].copy_(p)
        x, _ = dc.batch(torch.Generator().manual_seed(0), 8)
        with _torch_sdpa():
            a = module(x)
        b = model(x)[0][0]
    return float((a - b).abs().max()), float(a.pow(2).mean().sqrt())


if __name__ == "__main__":
    import json
    import sys
    for v in sys.argv[1:]:
        print(v, graph_equals_module(v), json.dumps(coefficients(v)), flush=True)
