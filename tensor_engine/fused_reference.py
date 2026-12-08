"""Per-op reference paths of the torch ops the frontend lowers to several engine ops, for measurement only.

A reference computes the op's output explicitly and returns the engine tensors no FX node holds, by role. It declares
its roles and when it cannot reproduce the op; `validate._ModuleRecorder` checks it equal to the op at every pass. A
leaf module's reference (keyed by its class) takes the module, then its call's arguments with its own parameters and
buffers added by name (`module_call`).
"""
from __future__ import annotations

import math
import operator
import weakref
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize
from torch.nn.modules.batchnorm import _BatchNorm

from .fingerprint import memo

SCORES, MASKED, PROBS = "scores", "masked", "probs"
KEY_SHARED, VALUE_SHARED, OPERAND_SHARED = "key_shared", "value_shared", "operand_shared"
SUBTRAHEND = "subtrahend"
UNBIASED = "unbiased"


@dataclass(frozen=True)
class Reference:
    run: Callable                               # the op's arguments -> (output, {role: intermediate})
    ops: dict[str, str] = field(default_factory=dict)   # engine op kind of the frontend's lowering -> its output's role
    operands: dict[int, str] = field(default_factory=dict)   # argument index -> role of the lowering's copy of it
    obstacle: Callable[..., str | None] = lambda **literals: None   # why `run` cannot equal the op, per literal argument

    @property
    def roles(self) -> frozenset[str]:
        return frozenset({*self.ops.values(), *self.operands.values()})


def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """Roles: scores (q.k * scale, unmasked), masked (hidden entries -inf, with a mask), probs, key/value_shared (gqa).
    A floating ``attn_mask`` hides its -inf and dtype-lowest entries and adds the others after the mask, as the
    frontend's keymask then score bias (`_Builder.score_bias`).

    A fully masked row has zero probabilities and a zero output and gradient, as in torch's fused op.
    """
    roles = {}
    if enable_gqa:
        groups = query.size(-3) // key.size(-3)
        key = roles[KEY_SHARED] = key.repeat_interleave(groups, dim=-3)
        value = roles[VALUE_SHARED] = value.repeat_interleave(groups, dim=-3)
    scale = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    scores = roles[SCORES] = query @ key.transpose(-2, -1) * scale
    masked = scores
    if is_causal:
        visible = torch.ones(query.size(-2), key.size(-2), dtype=torch.bool, device=query.device).tril()
        masked = roles[MASKED] = scores.masked_fill(~visible, -math.inf)
    elif attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            masked = roles[MASKED] = scores.masked_fill(~attn_mask, -math.inf)
        else:
            fills = torch.isneginf(attn_mask) | (attn_mask == torch.finfo(attn_mask.dtype).min)
            roles[MASKED] = scores.masked_fill(fills, -math.inf)
            masked = roles[MASKED] + attn_mask.masked_fill(fills, 0.0)
    hidden = torch.isneginf(masked).all(-1, keepdim=True)
    probs = roles[PROBS] = torch.softmax(masked.masked_fill(hidden, 0.0), dim=-1).masked_fill(hidden, 0.0)
    return probs @ value, roles


def matmul(a, b):
    """Role ``operand_shared``: ``b`` broadcast over the batch dims."""
    shared = b.expand(*torch.broadcast_shapes(a.shape[:-2], b.shape[:-2]), *b.shape[-2:])
    return a @ shared, {OPERAND_SHARED: shared}


def subtract(input, other, alpha=1):
    """Role ``subtrahend``: ``-alpha * other``, which the output adds."""
    subtrahend = -alpha * other
    return input + subtrahend, {SUBTRAHEND: subtrahend}


def reverse_subtract(input, other, alpha=1):
    """``torch.rsub``: role ``subtrahend``, ``-alpha * input``."""
    return subtract(other, input, alpha)


def _biased(unbiased, bias):
    """``unbiased`` plus ``bias`` (broadcast over the leading axes), and the role ``unbiased``."""
    return (unbiased, {}) if bias is None else (unbiased + bias, {UNBIASED: unbiased})


def _per_channel(bias, x):
    """``bias`` along ``x``'s axis 1 (channels, ahead of the positions)."""
    return None if bias is None else bias.reshape(-1, *(1,) * (x.dim() - 2))


def linear(input, weight, bias=None):
    """Role ``unbiased``: ``input @ weight^T``, before the bias."""
    return _biased(F.linear(input, weight), bias)


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    """Role ``unbiased``: the normalised and gained input, before the bias."""
    return _biased(F.layer_norm(input, normalized_shape, weight, None, eps), bias)


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
    """Role ``unbiased``: the normalised and gained input, before the per-channel bias."""
    unbiased = F.group_norm(input, num_groups, weight, None, eps)
    return _biased(unbiased, _per_channel(bias, unbiased))


def module_parameters(module) -> dict:
    """``module``'s own parameters as its forward reads them, by attribute: a parametrized one computed (so a
    multiplier applies and gradients reach the stored original)."""
    names = [name for name, _ in module.named_parameters(recurse=False)]
    if parametrize.is_parametrized(module):
        names += list(module.parametrizations)
    return {name: getattr(module, name) for name in names}


_PLAIN = memo(weakref.WeakKeyDictionary())     # a parametrized module's structure without its parametrizations


def _plain(module):
    """``module``, or for a parametrized one a copy of its structure with plain parameters in place of the
    parametrized ones (the class torch makes for a parametrization is shared, so the copy leaves it as it is)."""
    if not parametrize.is_parametrized(module):
        return module
    if module not in _PLAIN:
        copy = deepcopy(module)
        (copy.__class__,) = type(module).__bases__
        del copy._modules["parametrizations"]
        for name in module.parametrizations:
            copy.register_parameter(name, nn.Parameter(getattr(module, name).detach().clone()))
        _PLAIN[module] = copy
    return _PLAIN[module].train(module.training)


def module_call(module, args, kwargs, **replaced):
    """``module`` called on ``args`` and ``kwargs``, the entries naming its own parameters (as `module_parameters`
    names them) and buffers (or ``replaced``) standing in for them; a parametrized module runs on those values with
    its structure only."""
    own = {*module_parameters(module), *(name for name, _ in module.named_buffers(recurse=False))}
    rest = {key: value for key, value in kwargs.items() if key not in own}
    state = {key: value for key, value in kwargs.items() if key in own} | replaced
    return torch.func.functional_call(_plain(module), state, args, rest)


def _module_without_bias(per_channel):
    """Role ``unbiased``: the module run without its bias (added on axis 1 if ``per_channel``, else trailing); its
    running statistics update as in the module's own call."""
    def run(module, *args, **kwargs):
        unbiased = module_call(module, args, kwargs, bias=None)
        bias = kwargs.get("bias")
        return _biased(unbiased, _per_channel(bias, unbiased) if per_channel else bias)
    return run


_SDPA_OPS = {"contract": SCORES, "keymask": MASKED, "softmax": PROBS}
_SDPA = Reference(sdpa, _SDPA_OPS, {1: KEY_SHARED, 2: VALUE_SHARED},
                  lambda dropout_p=(0.0,): "dropout mask no reference path reproduces" if any(dropout_p) else None)
_MATMUL = Reference(matmul, operands={1: OPERAND_SHARED})
_SUBTRACT = Reference(subtract, operands={1: SUBTRAHEND})
_LINEAR = Reference(linear, {"linear": UNBIASED})
_LAYER_NORM = Reference(layer_norm, {"norm": UNBIASED})
_GROUP_NORM = Reference(group_norm, {"norm": UNBIASED})
_TRAILING_MODULE, _CHANNEL_MODULE = _module_without_bias(False), _module_without_bias(True)
_NO_REFERENCE = Reference(None)
REFERENCES = {("call_function", F.scaled_dot_product_attention): _SDPA, ("call_function", operator.matmul): _MATMUL,
              ("call_function", torch.matmul): _MATMUL, ("call_method", "matmul"): _MATMUL,
              ("call_function", operator.sub): _SUBTRACT, ("call_function", torch.sub): _SUBTRACT,
              ("call_function", torch.subtract): _SUBTRACT, ("call_method", "sub"): _SUBTRACT,
              ("call_method", "subtract"): _SUBTRACT,
              ("call_function", torch.rsub): Reference(reverse_subtract, operands={0: SUBTRAHEND}),
              ("call_function", F.linear): _LINEAR, ("call_function", F.layer_norm): _LAYER_NORM,
              ("call_function", F.group_norm): _GROUP_NORM,
              ("call_module", nn.Linear): Reference(_TRAILING_MODULE, _LINEAR.ops),
              ("call_module", nn.LayerNorm): Reference(_TRAILING_MODULE, _LAYER_NORM.ops),
              ("call_module", nn.GroupNorm): Reference(_CHANNEL_MODULE, _GROUP_NORM.ops),
              # the bias follows a grouped convolution's merged groups, BatchNorm's batch (norm) or running statistics
              **{("call_module", kind): Reference(_CHANNEL_MODULE, {"linear": UNBIASED, "reshape": UNBIASED})
                 for kind in (nn.Conv1d, nn.Conv2d, nn.Conv3d)},
              ("call_module", _BatchNorm): Reference(_CHANNEL_MODULE, {"norm": UNBIASED, "gain": UNBIASED})}


def reference(node) -> Reference:
    """``node``'s reference: by its target, or for a leaf module by its class or nearest base class."""
    if node.op != "call_module":
        return REFERENCES.get((node.op, node.target), _NO_REFERENCE)
    module = node.graph.owning_module.get_submodule(node.target)
    return next((REFERENCES[key] for cls in type(module).__mro__ if (key := (node.op, cls)) in REFERENCES),
                _NO_REFERENCE)


def usable_roles(node, **literals) -> tuple[frozenset[str], str | None]:
    """The roles of ``node``'s reference for its literal arguments (one per build), and what stops it, if anything."""
    found = reference(node)
    obstacle = found.obstacle(**literals)
    return (frozenset() if obstacle else found.roles), obstacle


def op_roles(node, roles: frozenset[str]) -> dict[str, str]:
    """Engine op kind -> role, for the ``roles`` of ``node``'s reference that an engine op of its lowering returns."""
    return {kind: role for kind, role in reference(node).ops.items() if role in roles}


def operand_role(node, index: int, roles: frozenset[str]) -> str | None:
    """The role of argument ``index``'s shared copies on ``node``'s reference path, if usable (in ``roles``)."""
    role = reference(node).operands.get(index)
    return role if role in roles else None
