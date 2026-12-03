"""Parameterization arms for the release experiment."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import math
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

import torch
import torch.nn as nn

from experiments.models.deepseek import DeepSeekV41, Dims, MoE
from experiments.models.llama import SCAN_CHUNK, DeltaMixer, Llama, layer_mixers
from tensor_engine import (
    ADAM,
    Assumptions,
    Chain,
    Mono,
    MultiplierFree,
    TrainingScale,
    Undetermined,
    derive_for,
    factor_branches,
    parameterize,
    trace,
)
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.frontend import original_parameter_name
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.param_geometry import param_geometry
from tensor_engine.parameterization import Status
from tensor_engine.primitives.route import Run
from tensor_engine.roles import stream_contacts
from tensor_engine.rules import ParamScales
from tensor_engine.sde import parameter_exposures
from tensor_engine.solve import _for, evaluate    # _for: the optimizer's update structure, as derive_for reads it
from tensor_engine.torch_optim import ENGINE_OBJECT_KEYS
from tensor_engine.validate import UserModule, module_conformance, premise_readings, premised_locations

ROLES = ("in", "hidden", "write", "out", "vector", "other")
TUNED_ROLES = tuple(role for role in ROLES if role != "other")      # "other" is the null role: no lr fit


def _dims(cfg):
    return Dims(**cfg.dims)


def construct(cfg, *, fast=True, indexer_loss=False):
    """``fast`` (default on): the training executors (DeepSeek's sparse MoE, Llama's chunked scan) in place of the traced reference paths they match (`assert_fast_matches_reference`)."""
    torch.manual_seed(cfg.seed)
    if cfg.arch == "llama":
        return Llama(cfg.width, cfg.depth, cfg.vocab, cfg.seq, cfg.head_dim, cfg.qk_norm, cfg.mixers, fast)
    return DeepSeekV41(
        cfg.width,
        cfg.depth,
        cfg.experts,
        vocab=cfg.vocab,
        dims=_dims(cfg),
        sparse_moe=fast,
        indexer_loss=indexer_loss,
    )


def run_model(cfg):
    """``cfg``'s model as the trainer builds it (`construct`)."""
    return construct(cfg, fast=not cfg.dense_moe_benchmark, indexer_loss=cfg.arch == "deepseek")


def autocast(device):
    """The context the trainer runs every forward in: BF16 autocast on CUDA, none elsewhere."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda")


def initialize(cfg, model, data=None, device="cpu", dtype=None):
    """Initialise ``model`` for ``cfg``'s arm. An engine arm's rules apply only where `premises_confirmed` (on
    ``data``, executed on ``device``, parameters in ``dtype``) holds the premises their locations rest on; its scope is
    ``premise_evidence``."""
    from experiments.nested_init import nest_    # nested_init uses this module's init stds
    if cfg.arm in {"sp", "mup"}:
        info = {}
        shapes = ordinary_shapes(cfg)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                std = ordinary_init_std(cfg, shapes, name, parameter)
                if std is not None:
                    parameter.normal_(0, std)
        info["mup_shapes"] = shapes
        if cfg.nested_init:
            nest_(cfg, model, info)
        return info
    confirmed, reference_confirmed, evidence, drawn = premises_confirmed(cfg, model, data, device, dtype)
    info = _draw(cfg, model, confirmed)
    if drawn is not None and _digest(model) != drawn:
        raise RuntimeError("the premises were read on another draw than the run's")
    return {**info, "reference_confirmed": reference_confirmed, "premise_evidence": evidence}


def _draw(cfg, model, confirmed):
    """``model`` initialised (nested where ``cfg`` says) and multiplied for ``cfg``'s target, its rules applied where
    ``confirmed`` holds their premises (they gate, setting no value: a draw is the same under any); its info."""
    from experiments.nested_init import nest_
    with torch.random.fork_rng(devices=[]):    # tracing draws random inputs: the init must not depend on the cache state
        traced, derivation, rules = engine(cfg)
    scale = target_scale(cfg)
    with reference_executors(model):
        traced.init_(model, rules, scale, confirmed=confirmed)
    info = {"traced": traced, "derivation": derivation, "rules": rules,
            "stated": [str(item) for item in derivation.stated], "confirmed": confirmed}
    with reference_executors(model):    # the nested plan checks the build against the traced forward
        if cfg.nested_init:
            nest_(cfg, model, info)
        traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation),
                                 derivation=derivation, seq_len=cfg.seq, confirmed=confirmed)
    return info


def _digest(model) -> str:
    """A digest of ``model``'s parameters and buffers."""
    found = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        found.update(name.encode())
        found.update(value.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return found.hexdigest()


def premises_confirmed(cfg, model, data=None, device="cpu", param_dtype=None
                       ) -> tuple[frozenset[str], frozenset[str], str, str | None]:
    """(the premises the engine's located crossovers rest on that hold for this run, those holding for its reference
    build, the scope of that evidence, the digest of the draw it read; None: no location rests on one, nothing read).
    Read (`validate.premise_readings`) at init on the run's own draw: a copy of the constructed ``model`` drawn as
    `initialize` draws it at ``cfg``'s seed (the global RNG left as it was, so the run draws the same: `initialize`
    checks the digest), and a base value's premise also on the base build drawn so at the same seed; the reference's
    on its build so drawn. Read on ``data`` (the run's first windows, (sequences, seq)), on ``device`` under the
    trainer's `autocast`, parameters in ``param_dtype`` (None: as stored; `param_dtype`), through the traced reference
    executors (`reference_executors`: the fast ones match them in float64 only, `assert_fast_matches_reference`);
    without data on the traced example, which is no data law: only ops whose inputs are law-free are read. One refuted
    or unread is not confirmed, so the rules resting on it refuse there, naming its location's premises."""
    with torch.random.fork_rng(devices=[]):
        traced, derivation, rules = engine(cfg)
    every = frozenset(op.output.name for found in premised_locations(derivation).values() for op in found)
    if not every:
        return frozenset(), frozenset(), "no location rests on a premise: none read", None
    builder, example = _builders(_engine_key(cfg))
    base = {axis: traced.bases.get(axis, size) if axis in traced.build_axes else size
            for axis, size in tuned_scale(cfg).items()}
    drawn = {}

    def built(scale):
        return {axis: size for axis, size in scale.items() if axis in traced.build_axes}

    def reading(scale):
        """The run's draw at ``scale``'s build as a checked module (``model`` itself at the run's own)."""
        key = tuple(sorted(built(scale).items()))
        if key not in drawn:
            at_cfg = replace(cfg, **{SCALE_FIELDS[axis]: size for axis, size in scale.items()})
            with torch.random.fork_rng(devices=[]):
                instance = copy.deepcopy(model) if built(scale) == built(target_scale(cfg)) else run_model(at_cfg)
                _draw(at_cfg, instance, every)
            digest = _digest(instance)
            for parameter in instance.parameters() if param_dtype is not None else ():
                parameter.data = parameter.data.to(param_dtype)
            drawn[key] = (digest, UserModule(
                builder, example if data is None else lambda _: (data,), traced, derivation, rules, device=str(device),
                inputs_are_data=data is not None, scale=built(scale), instance=instance.to(device),
                execution=lambda: autocast(device)))
        return drawn[key][1]

    def held(scale):
        with reference_executors(reading(scale).instance), reference_executors(reading(base).instance):
            readings = premise_readings(reading(scale), reading(base), seeds=1)
        return frozenset().union(*(found.held for found in readings.values()))
    try:
        confirmed, reference_confirmed = held(target_scale(cfg)), held(tuned_scale(cfg))
    except DerivationError as error:     # a draw refused with every premise held is refused with none: none read
        return frozenset(), frozenset(), f"none read: the draw is refused with every premise held ({error})", None
    windows = ("the traced example (no data law: law-free ops only)" if data is None else
               f"the run's first {len(data)} training windows in its order")
    path = ", ".join([f"on {device}", *(["under BF16 autocast"] if torch.device(device).type == "cuda" else []),
                      *([f"parameters in {param_dtype} (not FSDP's cast of each block's inputs: the traced graph "
                         "keeps no block hooks)"] if param_dtype is not None else []),
                      "through the traced reference executors"])
    evidence = (f"at init, on {windows}, {path}: this run's draw (seed {cfg.seed}"
                f"{', nested' if cfg.nested_init else ''}) at {target_scale(cfg)}, base values also on the base build "
                f"{base} drawn at that seed, the reference's on {tuned_scale(cfg)}")
    return confirmed, reference_confirmed, evidence, drawn[tuple(sorted(built(target_scale(cfg)).items()))][0]


def param_dtype(cfg, world, device):
    """The dtype the trainer's forward holds parameters in: BF16 under FSDP's mixed precision on CUDA; None: as
    stored."""
    return torch.bfloat16 if world > 1 and cfg.parallel == "fsdp" and torch.device(device).type == "cuda" else None


@contextlib.contextmanager
def reference_executors(model):
    """``model`` on the traced function inside: reference paths (the fast ones rest on `assert_fast_matches_reference`)
    and no indexer KL, a loss side term that changes no forward value (PROTOCOL.md)."""
    switches = [(module, switch[0], getattr(module, switch[0])) for module in model.modules()
                if (switch := _fast_switch(module)) is not None]
    switches += [(module, "compute_indexer_loss", module.compute_indexer_loss) for module in model.modules()
                 if hasattr(module, "compute_indexer_loss")]
    try:
        for module, attribute, _ in switches:
            setattr(module, attribute, False)
        yield
    finally:
        for module, attribute, value in switches:
            setattr(module, attribute, value)


def make_groups(cfg, model, info):
    base_lr = 2**cfg.log2_lr
    if cfg.arm in {"sp", "mup"}:
        return _ordinary_groups(cfg, model, base_lr, info["mup_shapes"])
    traced, rules = info["traced"], info["rules"]
    with reference_executors(model):
        groups = traced.param_groups(model, rules, target_scale(cfg), base_lr, cfg.eps,
                                     base_weight_decay=cfg.weight_decay, base_betas=tuple(cfg.betas),
                                     reference=tuned_scale(cfg), stock=True, optimizer=ADAM,
                                     base_steps=reference_run(cfg), confirmed=info["confirmed"],
                                     reference_confirmed=info["reference_confirmed"])
    _require_adamw_executes_rules(rules, model, groups)
    roles = engine_roles(traced)
    unknown = set(cfg.role_lr) - set(ROLES)
    if unknown:
        raise ValueError(f"unknown engine role names: {sorted(unknown)}")
    apply_role_lr(traced, groups, roles, cfg.role_lr)
    apply_group_lr(traced, groups, rules, cfg.group_lr)
    if cfg.engine_hold_betas:
        for group in groups:
            group["betas"] = tuple(cfg.betas)
    info["groups"] = [
        {key: value for key, value in group.items() if key not in ("params", *ENGINE_OBJECT_KEYS)}
        for group in groups
    ]
    return groups


def _require_adamw_executes_rules(rules, model, groups):
    """Fail where torch's AdamW would silently drop a rule: one whose update AdamW does not execute (`Rule.stock`), a
    parameter without a group (frozen engine rule) or a group missing an AdamW hyperparameter. A norm ball (max_norm)
    is executed by the module's forward, not the optimizer."""
    not_adamw = sorted(name for name, rule in rules.items() if rule.lr is not None and rule.stock != "AdamW")
    if not_adamw:
        raise ValueError(f"AdamW cannot execute the engine rules of {not_adamw} (`Rule.stock`): use EngineOptimizer")
    ungrouped = sorted({original_parameter_name(name) for name, p in model.named_parameters() if p.requires_grad}
                       - {group["name"] for group in groups})
    if ungrouped:
        raise ValueError(f"trainable parameters without an engine group would never be updated: {ungrouped}")
    incomplete = sorted(group["name"] for group in groups
                        if not {"lr", "betas", "eps", "weight_decay"} <= group.keys())
    if incomplete:
        raise ValueError(f"engine groups missing an AdamW hyperparameter (torch would default it): {incomplete}")


def build(cfg, *, fast=True, indexer_loss=False, data=None):
    model = construct(cfg, fast=fast, indexer_loss=indexer_loss)
    info = initialize(cfg, model, data)
    return model, make_groups(cfg, model, info), info


def ordinary_shapes(cfg):
    """The μP width class of every parameter (`_width_scaled_shapes`); SP has none."""
    with torch.random.fork_rng():   # building the probe models must not shift the init draws: muP = SP at base width
        return _width_scaled_shapes(cfg) if cfg.arm == "mup" else {}


def ordinary_init_std(cfg, shapes, name, parameter):
    """The SP / μP init std of a parameter (None: left as constructed)."""
    if parameter.ndim < 2:
        return None
    ntilde = cfg.width / cfg.mup_base_width
    # TP5 Table 3: init variance 1/fan_in (hidden), 1/fan_in² (output) against SP's constant std
    return cfg.sp_init_std * {"hidden": ntilde**-0.5, "output": 1 / ntilde}.get(shapes.get(name), 1)


def ordinary_lr_scale(cfg, shapes, name):
    """The SP / μP lr of a parameter per unit base lr (TP5 Table 3: 1/fan_in for hidden and output)."""
    return 1 / (cfg.width / cfg.mup_base_width) if shapes.get(name) in {"hidden", "output"} else 1


def _ordinary_groups(cfg, model, base_lr, shapes):
    groups = []
    for name, parameter in model.named_parameters():
        groups.append(
            {
                "params": [parameter],
                "name": name,
                "lr": base_lr * ordinary_lr_scale(cfg, shapes, name),
                "betas": tuple(cfg.betas),
                "eps": cfg.eps,
                "weight_decay": cfg.weight_decay if parameter.ndim >= 2 else 0.0,
            }
        )
    return groups


def _width_scaled_shapes(cfg):
    base_cfg = _replace_width(cfg, cfg.mup_base_width)
    twice_cfg = _replace_width(cfg, 2 * cfg.mup_base_width)
    one_model = construct(base_cfg, fast=False)
    two_model = construct(twice_cfg, fast=False)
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
    return replace(cfg, width=width)


SCALE_FIELDS = {"width": "width", "depth": "depth", "batch": "batch_seqs", "tokens": "tokens", "experts": "experts"}
REFERENCE_AXES = ("batch", "tokens")    # the trace's bases of these are the reference's; other axes where traced


def target_scale(cfg):
    """Absolute target values of every scaling axis the engine arm carries: the traced ones and batch / tokens (their
    bases the config's reference). An untraced axis is held at the config's value (`_builders`)."""
    return {axis: getattr(cfg, field) for axis, field in SCALE_FIELDS.items()
            if axis in REFERENCE_AXES or axis in cfg.trace_axes}


def tuned_scale(cfg):
    """The build the base optimizer constants are tuned at: the config's reference on `target_scale`'s axes."""
    return {axis: cfg.reference[SCALE_FIELDS[axis]] for axis in target_scale(cfg)}


EXECUTED = math.floor       # the trainer runs whole batches: floor(D / B) optimizer steps (`train.main`)


def reference_run(cfg) -> Run:
    """The reference run as the trainer executes it: `EXECUTED` of its D / B."""
    return Run(Fraction(cfg.reference["tokens"], cfg.reference["batch_seqs"] * cfg.seq), EXECUTED)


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
        cfg.mixers,
        None if "depth" in cfg.trace_axes else cfg.depth,
        cfg.reference.get("trace_seqs", TRACE_BATCH),
    )


def derived(cfg):
    """(traced, derivation, rules) of ``cfg``'s engine arm as derived: unresolved issues and undetermined coefficients
    included (`engine` refuses them)."""
    return _cached_engine(_engine_key(cfg))


def engine(cfg):
    traced, derivation, rules = derived(cfg)
    if derivation.unresolved:
        raise EngineRefusal(f"engine derivation issues: {derivation.unresolved}")
    for name, rule in rules.items():
        for coefficient in ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2"):
            if isinstance(getattr(rule, coefficient), Undetermined):
                raise EngineRefusal(f"{name}: {coefficient} is undetermined")
    return traced, derivation, rules


TRACE_BATCH = 8    # the traced sequences of every stage but coord, whose reference names its run's (`design.DESIGN`)


def _builders(key):
    """The model builder and example input the engine traces; module conformance rebuilds the model with them. The
    builder takes the traced axes as keywords; an untraced depth is the config's."""
    arch, dims_items, vocab, seq, head_dim, qk_norm, experts, _, _, mixers, depth, sequences = key
    held = {} if depth is None else {"depth": depth}
    example = lambda model: (torch.randint(0, vocab, (sequences, seq)),)
    if arch == "llama":
        builder = lambda **sizes: Llama(**held, **sizes, vocab=vocab, seq=seq, head_dim=head_dim, qk_norm=qk_norm,
                                        mixers=mixers)
    else:
        dims = Dims(**dict(dims_items))
        builder = lambda **sizes: DeepSeekV41(**{"experts": experts, **held, **sizes}, vocab=vocab, dims=dims,
                                              sparse_moe=False)
    return builder, example


def predicted(cfg):
    """(traced, derivation) of ``cfg``'s arm on the engine's trace: the engine's derivation, or `solve.evaluate` of the
    SP / μP arm's own scales (`ordinary_scales`) under Adam's structure, on a copy of the graph (`Derivation.graph`)
    zero at init exactly where the arm's init is (the trace reads zeros off the model as constructed)."""
    traced, derivation, _ = engine(cfg)
    if cfg.arm == "engine":
        return traced, derivation
    scales = ordinary_scales(cfg, traced, ADAM)
    graph = copy.deepcopy(traced.graph)
    for name, scale in scales.items():
        graph.params[name].zero_init = scale.sigma is None
    return traced, evaluate(graph, scales, _for(graph, ADAM, Assumptions()))


def ordinary_scales(cfg, traced, optimizer):
    """{graph parameter: ParamScales} of the SP / μP arm: every exponent is the log2 change of the arm's own init std
    and lr (`ordinary_init_std`, `ordinary_lr_scale`) as one scaling axis of ``cfg`` doubles; a parameter left as
    constructed must be constant-valued (its value is its scale)."""
    base = _ordinary_coefficients(cfg)
    doubled = {axis: _ordinary_coefficients(replace(cfg, **{field: 2 * getattr(cfg, field)}))
               for axis, field in SCALE_FIELDS.items() if axis in target_scale(cfg)}
    exponents = {}
    for name, (std, lr) in base.items():
        stds = [std, *(at[name][0] for at in doubled.values())]
        if 0 in stds and any(stds):
            raise ValueError(f"{name}: init std {stds} (base, then each axis doubled) is zero at some sizes only")
        sigma = None if std == 0 else Mono.from_dict(
            {axis: _doubling_exponent(at[name][0] / std, f"{name} init along {axis}") for axis, at in doubled.items()})
        rate = Mono.from_dict(
            {axis: _doubling_exponent(at[name][1] / lr, f"{name} lr along {axis}") for axis, at in doubled.items()})
        found = exponents.setdefault(traced.engine_name(name), (sigma, rate))
        if found != (sigma, rate):
            raise ValueError(f"{name}: scales {(sigma, rate)} differ from {found}, read off another parameter of "
                             f"{traced.engine_name(name)}")
    graph = traced.graph
    if set(exponents) != set(graph.params):
        raise ValueError(f"arm parameters {sorted(set(exponents) - set(graph.params))} are not in the graph, graph "
                         f"parameters {sorted(set(graph.params) - set(exponents))} not in the arm")
    geometry = param_geometry(graph)
    return {name: ParamScales(sigma, rate + _update_entry(optimizer, graph.params[name], geometry[name])
                              if graph.params[name].trainable else None)
            for name, (sigma, rate) in exponents.items()}


def _ordinary_coefficients(cfg):
    """{torch name: (init entry scale, lr per unit base lr)} of the SP / μP arm at ``cfg``."""
    shapes = ordinary_shapes(cfg)
    with torch.random.fork_rng():
        model = construct(cfg)
    coefficients = {}
    for name, parameter in model.named_parameters():
        std = ordinary_init_std(cfg, shapes, name, parameter)
        if std is None:
            values = parameter.detach().unique()
            if values.numel() != 1:
                raise ValueError(f"{name}: left as constructed but not constant-valued: its init law is not readable")
            std = abs(float(values[0]))
        coefficients[name] = (std, ordinary_lr_scale(cfg, shapes, name))
    return coefficients


def _doubling_exponent(ratio, what):
    """The exact exponent e with 2^e = ``ratio``."""
    exponent = Fraction(math.log2(ratio)).limit_denominator(12) if ratio > 0 else None
    if exponent is None or not math.isclose(2.0 ** float(exponent), ratio, rel_tol=1e-12):
        raise ValueError(f"{what}: ratio {ratio} under doubling is not 2 to a small rational power")
    return exponent


def _update_entry(optimizer, param, geometry):
    """The update entry exponent per unit lr, inverting `Chain.lr` (lr = mu - alpha - entry) with alpha = 1: the arms
    have no multipliers."""
    if not isinstance(optimizer, Chain):
        raise TypeError(f"{optimizer.name}: only a Chain's lr is inverted to an update size")
    transform = optimizer.transform_for(param, geometry)
    degree = optimizer.noise_powers(param, geometry)[0]
    if degree != 0 or transform.weight_relative:
        raise ValueError(f"{optimizer.name} on {param.name}: the update depends on the gradient (degree {degree}) or "
                         "the weight, so a fixed lr exponent does not set its size")
    return transform.entry(ONE, geometry.read_fan_in, param.fan_out)


def engine_conformance(cfg, **options):
    """``validate.module_conformance`` of the engine's rules for ``cfg`` (ratios, seeds, steps, base_lr, device)."""
    builder, example = _builders(_engine_key(cfg))
    traced, derivation, rules = engine(cfg)
    return module_conformance(builder, example, traced, derivation, rules, ADAM, **options)


class EngineRefusal(RuntimeError):
    """The engine arm cannot run: an unresolved derivation issue or an undetermined coefficient."""


@lru_cache(maxsize=None)
def _cached_engine(key):
    builder, example = _builders(key)
    axes = dict(key[7])
    batch, tokens = key[8]
    traced = trace(builder, example, None, {"idx": "BT"}, axes=axes,
                   scale_bases={"batch": batch, "tokens": tokens}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM, MultiplierFree(), training=engine_training(derivation))


def engine_training(derivation):
    """The batch / duration assumptions the engine arm derives its coefficients under."""
    exposures = parameter_exposures(derivation.graph, derivation.trained_uses)
    axes = {axis for exposure in exposures.values() for axis in exposure.scale.axes}
    return TrainingScale.noise_dominated(*sorted(axes), duration_exponent=Fraction(-1, 2))


def engine_roles(traced):
    """Classify parameters by graph structure only: width dims, matrix shape and the residual stream side."""
    contacts = stream_contacts(traced.graph)
    roles = {}
    for name, parameter in traced.graph.params.items():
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
            if contacts[name] == {"in", "out"}:
                raise ValueError(f"{name}: ambiguous role because it both reads and writes the residual stream")
            role = "write" if contacts[name] == {"out"} else "hidden"
        else:
            raise ValueError(f"{name}: ambiguous role from graph dimensions")
        roles[name] = role
    return roles


def apply_role_lr(traced, groups, roles, role_lr):
    """Tag each engine group with its role and multiply its lr by that role's multiplier (default 1)."""
    for group in groups:
        role = roles[traced.engine_name(group["name"])]
        group["lr"] *= role_lr.get(role, 1.0)
        group["role"] = role


def apply_group_lr(traced, groups, rules, group_lr):
    """Multiply each engine group's lr by 2 ** its ``group_lr`` entry (default 0); a name no stepped group has raises."""
    unknown = set(group_lr) - {name for name, rule in rules.items() if rule.status is Status.STEPPED}
    if unknown:
        raise ValueError(f"group_lr names no stepped engine group: {sorted(unknown)}")
    for group in groups:
        group["lr"] *= 2.0 ** group_lr.get(traced.engine_name(group["name"]), 0.0)


def _fast_switch(module):
    """(the attribute selecting ``module``'s training executor, its input width, a sequence length it accepts); None:
    it has none."""
    if isinstance(module, MoE):
        return "sparse_moe", module.router.in_features, 16
    if isinstance(module, DeltaMixer):
        return "fast", module.wo.out_features, 2 * SCAN_CHUNK
    return None


def assert_fast_matches_reference(model):
    """Every training executor of ``model`` (`_fast_switch`) matches its traced reference path in float64: the output
    and each parameter's gradient, within 1e-10 of their largest entry."""
    generator = torch.Generator().manual_seed(1729)
    for name, module in model.named_modules():
        if (switch := _fast_switch(module)) is None:
            continue
        attribute, width, seq = switch
        reference = copy.deepcopy(module).double()
        fast = copy.deepcopy(module).double()
        setattr(reference, attribute, False)
        setattr(fast, attribute, True)
        x = torch.randn(2, seq, width, dtype=torch.float64, generator=generator)
        cotangent = torch.randn(2, seq, width, dtype=torch.float64, generator=generator)
        reference_out, fast_out = reference(x), fast(x)
        reference_out.backward(cotangent)
        fast_out.backward(cotangent)
        scale = float(reference_out.detach().abs().max())
        if not torch.allclose(reference_out, fast_out, rtol=0, atol=1e-10 * scale):
            raise RuntimeError(f"{name}: the fast executor's output differs from the reference path's")
        for (param_name, left), (_, right) in zip(reference.named_parameters(), fast.named_parameters()):
            grad_scale = float(left.grad.detach().abs().max())
            if not torch.allclose(left.grad, right.grad, rtol=0, atol=1e-10 * grad_scale):
                raise RuntimeError(f"{name}.{param_name}: the fast executor's gradient differs from the reference "
                                   "path's")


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
    _, active = parameter_counts(model)    # the untied head is a non-embedding matmul: counted once, here
    for module in model.modules():    # the sparse dispatch computes k of the N experts
        if isinstance(module, MoE):
            routed = sum(parameter.numel() for parameter in module.parameters(recurse=False) if parameter.ndim == 3)
            active -= routed * (1 - module.k / module.router.out_features)
    if cfg.arch == "deepseek":
        sequence = 42 * cfg.depth * cfg.seq * cfg.width
    else:    # per block: attention 6 seq width; `chunked_delta_rule`'s matmuls per position, forward and backward,
        # 3 (8 SCAN_CHUNK + 6 head_dim) width
        sequence = sum(6 * cfg.seq * cfg.width if mixer == "attention"
                       else 3 * cfg.width * (8 * SCAN_CHUNK + 6 * cfg.head_dim)
                       for mixer in layer_mixers(cfg.mixers, cfg.depth))
    return 6 * active + sequence
