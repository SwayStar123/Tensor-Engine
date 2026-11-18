"""The three parameterization arms on the demo Llama skeleton (dense / GDN-hybrid / KDA-hybrid) at any width.

- sp: PyTorch default init, one lr everywhere.
- mup: the release protocol's μP (experiments/release/PROTOCOL.md, TP5 Table 3 base-width form) with base width 64:
  every >=2-D weight N(0, 0.02) scaled by `release.arms.ordinary_init_std`, lr scaled by `ordinary_lr_scale`; width
  classes from comparing parameter shapes of the builds at 64 and 128 (`release.arms._width_scaled_shapes`'s rule).
- engine: `tensor_engine` traces each variant (width 64, 128; dense also depth 1, 2), derives Adam rules in the μP
  gauge (MultiplierFree) and applies its init, multipliers and param groups at the target width.
Optimizer settings shared by every arm (absolute_lr's): Adam (0.9, 0.99), eps 1e-8 (engine: its eps rule on 1e-8), no
weight decay.
"""
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research" / "absolute_lr"), str(ROOT)]

from experiments.release.arms import ordinary_init_std, ordinary_lr_scale  # noqa: E402
from llama import Llama  # noqa: E402
from source import SEQ, VOCAB  # noqa: E402
from tensor_engine import ADAM, MultiplierFree, TrainingScale, derive_for, parameterize, trace  # noqa: E402
from tensor_engine.sde import parameter_exposures  # noqa: E402

ARCHS = {"dense": ("attention",), "gdn": ("gdn",) * 3 + ("attention",), "kda": ("kda",) * 3 + ("attention",)}
DEPTH, HEAD_DIM, BASE_WIDTH = 4, 16, 64
BATCH, STEPS = 16, 1000
TOKENS = BATCH * SEQ * STEPS
BETAS, EPS = (0.9, 0.99), 1e-8
SP_INIT_STD = 0.02          # the release SP's constant std, which μP scales


def construct(arch, width, fast=True):
    return Llama(width, DEPTH, VOCAB, SEQ, head_dim=HEAD_DIM, mixers=ARCHS[arch], fast=fast)


@lru_cache(maxsize=None)
def mup_shapes(arch):
    """`release.arms._width_scaled_shapes` on this builder: hidden / input / output / vector / fixed per parameter."""
    with torch.random.fork_rng():
        one, two = construct(arch, BASE_WIDTH), construct(arch, 2 * BASE_WIDTH)
    params_two = dict(two.named_parameters())
    shapes = {}
    for name, p in one.named_parameters():
        ratios = [b / a for a, b in zip(p.shape[-2:], params_two[name].shape[-2:])] if p.ndim >= 2 else []
        if ratios == [2, 2]:
            shapes[name] = "hidden"
        elif ratios == [1, 2]:
            embedding = isinstance(one.get_submodule(name.rsplit(".", 1)[0]), nn.Embedding)
            shapes[name] = "input" if embedding else "output"
        elif ratios == [2, 1]:
            shapes[name] = "input"
        elif p.ndim < 2:
            shapes[name] = "vector"
        elif ratios == [1, 1]:
            shapes[name] = "fixed"
        else:
            raise ValueError(f"{name}: unsupported width shape ratios {ratios}")
    return shapes


@lru_cache(maxsize=None)
def engine(arch):
    """(traced, derivation, rules) for one variant; traced at widths 64, 128 (absolute_lr's 'minimal' bases)."""
    held = {} if arch == "dense" else {"depth": DEPTH}      # hybrids hold depth: it must be whole layer patterns
    axes = {"width": (BASE_WIDTH, 2 * BASE_WIDTH), **({"depth": (1, 2)} if arch == "dense" else {})}
    build = lambda **sizes: Llama(**held, **sizes, vocab=VOCAB, seq=SEQ, head_dim=HEAD_DIM, mixers=ARCHS[arch])
    example = lambda model: (torch.randint(0, VOCAB, (8, SEQ)),)
    with torch.random.fork_rng():
        traced = trace(build, example, None, {"idx": "BT"}, axes=axes, scale_bases={"batch": BATCH, "tokens": TOKENS})
        derivation = derive_for(traced.graph, ADAM)
    if derivation.unresolved:
        raise RuntimeError(f"{arch}: unresolved {derivation.unresolved}")
    exposures = parameter_exposures(traced.graph, derivation.trained_uses)
    training = TrainingScale.weak_force(*sorted({a for e in exposures.values() for a in e.scale.axes}))
    return traced, derivation, parameterize(derivation, ADAM, MultiplierFree(), training=training)


def build(arm, arch, width, seed, base_lr):
    """(model, Adam param groups) for one run."""
    if arm == "engine":
        traced, derivation, rules = engine(arch)
    torch.manual_seed(seed)
    model = construct(arch, width)
    if arm == "sp":
        return model, [{"params": list(model.parameters()), "lr": base_lr, "eps": EPS}]
    if arm == "mup":
        cfg = SimpleNamespace(width=width, mup_base_width=BASE_WIDTH, sp_init_std=SP_INIT_STD)
        shapes = mup_shapes(arch)
        groups = []
        with torch.no_grad():
            for name, p in model.named_parameters():
                std = ordinary_init_std(cfg, shapes, name, p)
                if std is not None:
                    p.normal_(0, std)
                groups.append({"params": [p], "lr": base_lr * ordinary_lr_scale(cfg, shapes, name), "eps": EPS})
        return model, groups
    scale = {"width": width, "batch": BATCH, "tokens": TOKENS, **({"depth": DEPTH} if arch == "dense" else {})}
    traced.init_(model, rules, scale)
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
    groups = traced.param_groups(model, rules, scale, base_lr, EPS, base_betas=BETAS)
    return model, [{k: v for k, v in g.items() if k in ("params", "lr", "eps", "betas")} for g in groups]
