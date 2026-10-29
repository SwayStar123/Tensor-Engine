"""Parameterization arms for the release experiment."""

from __future__ import annotations

import copy
from functools import lru_cache
import math

import torch
import torch.nn as nn

from experiments.models.deepseek import DeepSeekV41, Dims, MoE
from experiments.models.llama import Llama
from tensor_engine import (
    ADAM,
    Envelope,
    MultiplierFree,
    TrainingScale,
    Undetermined,
    UnitInit,
    derive_for,
    parameterize,
    trace,
)
from tensor_engine.frontend import original_parameter_name
from tensor_engine.sde import parameter_exposures
from tensor_engine.validate import module_conformance

ROLES = ("in", "hidden", "write", "out", "vector", "other")


def _dims(cfg):
    return Dims(**cfg.dims)


def construct(cfg, *, sparse_moe=None, indexer_loss=False):
    torch.manual_seed(cfg.seed)
    if cfg.arch == "llama":
        return Llama(
            cfg.width, cfg.depth, cfg.vocab, cfg.seq, cfg.head_dim, cfg.qk_norm
        )
    sparse = True if sparse_moe is None else sparse_moe
    return DeepSeekV41(
        cfg.width,
        cfg.depth,
        cfg.experts,
        vocab=cfg.vocab,
        dims=_dims(cfg),
        sparse_moe=sparse,
        indexer_loss=indexer_loss,
    )


def initialize(cfg, model):
    info = {}
    if cfg.arm in {"sp", "mup"}:
        with torch.random.fork_rng():   # building the probe models must not shift the init draws: muP = SP at base width
            shapes = _width_scaled_shapes(cfg) if cfg.arm == "mup" else {}
        ntilde = cfg.width / cfg.mup_base_width
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if parameter.ndim < 2:
                    continue
                std = cfg.sp_init_std
                kind = shapes.get(name)
                if kind == "hidden":    # TP5 Table 3: variance 1/fan_in
                    std /= math.sqrt(ntilde)
                elif kind == "output":    # TP5 Table 3: variance 1/fan_in^2
                    std /= ntilde
                parameter.normal_(0, std)
        info["mup_shapes"] = shapes
        return info
    with torch.random.fork_rng(devices=[]):    # tracing draws random inputs: the init must not depend on the cache state
        traced, derivation, rules = _engine(cfg)
    scale = target_scale(cfg)
    traced.init_(model, rules, scale)
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
    return {
        "traced": traced,
        "derivation": derivation,
        "rules": rules,
        "stated": [str(item) for item in derivation.stated],
    }


def make_groups(cfg, model, info):
    base_lr = 2**cfg.log2_lr
    if cfg.arm == "sp":
        return _ordinary_groups(cfg, model, base_lr, {})
    if cfg.arm == "mup":
        ntilde = cfg.width / cfg.mup_base_width
        scales = {
            name: 1 / ntilde
            for name, kind in info["mup_shapes"].items()
            if kind in {"hidden", "output"}
        }
        return _ordinary_groups(cfg, model, base_lr, scales)
    traced, rules = info["traced"], info["rules"]
    groups = traced.param_groups(
        model,
        rules,
        target_scale(cfg),
        base_lr,
        cfg.eps,
        base_weight_decay=cfg.weight_decay,
        base_betas=tuple(cfg.betas),
    )
    _require_adamw_executes_rules(traced, rules, model, groups)
    roles = engine_roles(traced, rules)
    unknown = set(cfg.role_lr) - set(ROLES)
    if unknown:
        raise ValueError(f"unknown engine role names: {sorted(unknown)}")
    for group in groups:
        role = roles[traced.engine_name(group["name"])]
        group["lr"] *= cfg.role_lr.get(role, 1.0)
        group["role"] = role
    if cfg.engine_hold_betas:
        for group in groups:
            group["betas"] = tuple(cfg.betas)
    info["groups"] = [
        {key: value for key, value in group.items() if key != "params"}
        for group in groups
    ]
    return groups


def _require_adamw_executes_rules(traced, rules, model, groups):
    """Fail where torch's AdamW would silently drop a rule: an engine transform, sphere or gradient-coupled L2, a norm
    ball (max_norm), a parameter without a group (frozen engine rule) or a group missing an AdamW hyperparameter.
    Here, not in `param_groups`: descriptor-less groups also seed hand-built EngineOptimizer groups (calculus_transfer)."""
    not_plain = sorted(name for name, rule in rules.items() if rule.lr is not None and not rule.plain_step)
    balls = sorted(name for name, param in traced.graph.params.items() if param.ball is not None)
    if not_plain or balls:
        raise ValueError(f"AdamW cannot execute the engine rules of {not_plain} (transform, sphere or coupled L2) "
                         f"or the norm balls of {balls}: use EngineOptimizer")
    ungrouped = sorted({original_parameter_name(name) for name, p in model.named_parameters() if p.requires_grad}
                       - {group["name"] for group in groups})
    if ungrouped:
        raise ValueError(f"trainable parameters without an engine group would never be updated: {ungrouped}")
    incomplete = sorted(group["name"] for group in groups
                        if not {"lr", "betas", "eps", "weight_decay"} <= group.keys())
    if incomplete:
        raise ValueError(f"engine groups missing an AdamW hyperparameter (torch would default it): {incomplete}")


def build(cfg):
    model = construct(cfg)
    info = initialize(cfg, model)
    return model, make_groups(cfg, model, info), info


def _ordinary_groups(cfg, model, base_lr, lr_scales):
    groups = []
    for name, parameter in model.named_parameters():
        groups.append(
            {
                "params": [parameter],
                "name": name,
                "lr": base_lr * lr_scales.get(name, 1),
                "betas": tuple(cfg.betas),
                "eps": cfg.eps,
                "weight_decay": cfg.weight_decay if parameter.ndim >= 2 else 0.0,
            }
        )
    return groups


def _width_scaled_shapes(cfg):
    base_cfg = _replace_width(cfg, cfg.mup_base_width)
    twice_cfg = _replace_width(cfg, 2 * cfg.mup_base_width)
    one_model = construct(base_cfg, sparse_moe=False)
    two_model = construct(twice_cfg, sparse_moe=False)
    one = dict(one_model.named_parameters())
    two = dict(two_model.named_parameters())
    result = {}
    for name, parameter in one.items():
        ratios = (
            [b / a for a, b in zip(parameter.shape[-2:], two[name].shape[-2:])]
            if parameter.ndim >= 2
            else []
        )
        if ratios == [2, 2]:
            result[name] = "hidden"
        elif ratios == [1, 2]:
            path = name.rsplit(".", 1)[0]
            result[name] = (
                "input"
                if isinstance(one_model.get_submodule(path), nn.Embedding)
                else "output"
            )
        elif ratios == [2, 1]:
            result[name] = "input"
        elif parameter.ndim < 2:
            result[name] = "vector"
        elif ratios == [1, 1]:
            result[name] = "fixed"
        else:
            raise ValueError(f"{name}: unsupported width shape ratios {ratios}")
    return result


def _replace_width(cfg, width):
    from dataclasses import replace

    return replace(cfg, width=width)


def target_scale(cfg):
    """Absolute target values of every traced scaling axis; batch / tokens bases are the config's reference."""
    scale = {"width": cfg.width, "depth": cfg.depth, "batch": cfg.batch_seqs, "tokens": cfg.tokens}
    if "experts" in cfg.trace_axes:
        scale["experts"] = cfg.experts
    return scale


def _engine_key(cfg):
    return (
        cfg.arch,
        tuple(sorted(cfg.dims.items())),
        cfg.vocab,
        cfg.seq,
        cfg.head_dim,
        cfg.qk_norm,
        cfg.experts,
        tuple((name, tuple(values)) for name, values in sorted(cfg.trace_axes.items())),
        (cfg.reference["batch_seqs"], cfg.reference["tokens"]),
    )


def _engine(cfg):
    return _cached_engine(_engine_key(cfg), cfg.gauge)


def _builders(key):
    """The model builder and example input the engine traces; module conformance rebuilds the model with them."""
    arch, dims_items, vocab, seq, head_dim, qk_norm, experts, axes_items, _ = key
    axes = dict(axes_items)
    example = lambda model: (torch.randint(0, vocab, (2, seq)),)
    if arch == "llama":
        builder = lambda width, depth: Llama(
            width, depth, vocab, seq, head_dim, qk_norm
        )
    else:
        dims = Dims(**dict(dims_items))
        if "experts" in axes:
            builder = lambda width, depth, experts: DeepSeekV41(
                width, depth, experts, vocab=vocab, dims=dims, sparse_moe=False
            )
        else:
            builder = lambda width, depth: DeepSeekV41(
                width, depth, experts, vocab=vocab, dims=dims, sparse_moe=False
            )
    return builder, example


def engine_conformance(cfg, **options):
    """``validate.module_conformance`` of the engine's rules for ``cfg`` (ratios, seeds, steps, base_lr, device)."""
    builder, example = _builders(_engine_key(cfg))
    traced, derivation, rules = _engine(cfg)
    return module_conformance(builder, example, traced, derivation, rules, ADAM, **options)


@lru_cache(maxsize=None)
def _cached_engine(key, gauge):
    builder, example = _builders(key)
    axes = dict(key[7])
    batch, tokens = key[8]
    traced = trace(builder, example, None, {"idx": "BT"}, axes=axes,
                   scale_bases={"batch": batch, "tokens": tokens})
    derivation = derive_for(traced.graph, ADAM)
    if derivation.issues:
        raise RuntimeError(f"engine derivation issues: {derivation.issues}")
    gauge_object = MultiplierFree() if gauge == "mup" else UnitInit()
    rules = parameterize(derivation, ADAM, gauge_object, training=engine_training(traced))
    for name, rule in rules.items():
        for coefficient in (
            "lr",
            "eps",
            "weight_decay",
            "one_minus_beta1",
            "one_minus_beta2",
        ):
            if isinstance(getattr(rule, coefficient), Undetermined):
                raise RuntimeError(f"{name}: {coefficient} is undetermined")
    return traced, derivation, rules


def engine_training(traced):
    """The batch / duration assumptions the engine arm derives its coefficients under."""
    axes = {axis for exposure in parameter_exposures(traced.graph).values() for axis in exposure.scale.axes}
    return TrainingScale.weak_force(*sorted(axes))


def engine_roles(traced, rules):
    """Classify parameters using only graph dimensions and derived rules."""
    roles = {}
    for name, rule in rules.items():
        parameter = traced.graph.params[name]
        fan_in = parameter.fan_in.get("width") > 0
        fan_out = parameter.fan_out.get("width") > 0
        width_dim = any(dim.size.get("width") > 0 for dim in parameter.shape)
        if not width_dim:
            role = "other"
        elif not parameter.is_matrix:
            role = "vector"
        elif not fan_in and fan_out:
            role = "in"
        elif fan_in and not fan_out:
            role = "out"
        elif fan_in and fan_out:
            if isinstance(rule.lr, Envelope):
                raise ValueError(
                    f"{name}: ambiguous role because lr depth exponent is an envelope"
                )
            role = "write" if rule.lr.get("depth") < 0 else "hidden"
        else:
            raise ValueError(f"{name}: ambiguous role from graph dimensions")
        roles[name] = role
    return roles


def assert_sparse_matches_dense(model, *_):
    generator = torch.Generator().manual_seed(1729)
    for name, module in model.named_modules():
        if not isinstance(module, MoE):
            continue
        dense = copy.deepcopy(module).double()
        sparse = copy.deepcopy(module).double()
        dense.sparse_moe = False
        sparse.sparse_moe = True
        width = module.router.in_features
        x = torch.randn(2, 16, width, dtype=torch.float64, generator=generator)
        cotangent = torch.randn(2, 16, width, dtype=torch.float64, generator=generator)
        dense_out, sparse_out = dense(x), sparse(x)
        dense_out.backward(cotangent)
        sparse_out.backward(cotangent)
        scale = float(dense_out.detach().abs().max())
        if not torch.allclose(dense_out, sparse_out, rtol=0, atol=1e-10 * scale):
            raise RuntimeError(f"{name}: sparse MoE output differs from dense output")
        for (param_name, left), (_, right) in zip(
            dense.named_parameters(), sparse.named_parameters()
        ):
            grad_scale = float(left.grad.detach().abs().max())
            if not torch.allclose(
                left.grad, right.grad, rtol=0, atol=1e-10 * grad_scale
            ):
                raise RuntimeError(
                    f"{name}.{param_name}: sparse MoE gradient differs from dense gradient"
                )


def parameter_counts(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    embedding_parameters = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, nn.Embedding)
        for parameter in module.parameters(recurse=False)
    }
    embedding = sum(
        parameter.numel()
        for parameter in model.parameters()
        if id(parameter) in embedding_parameters
    )
    return total, total - embedding


def flops_per_token(cfg, model):
    _, nonembedding = parameter_counts(model)
    active = nonembedding
    if cfg.arch == "deepseek":
        routed_total = sum(
            module.w_gate.numel() + module.w_up.numel() + module.w_down.numel()
            for module in model.modules()
            if isinstance(module, MoE)
        )
        active -= routed_total * (1 - 2 / cfg.experts)
    attention = (6 if cfg.arch == "llama" else 42) * cfg.depth * cfg.seq * cfg.width
    return 6 * active + 6 * cfg.vocab * cfg.width + attention
