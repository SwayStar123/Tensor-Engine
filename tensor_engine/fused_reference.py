"""Per-op reference paths of the torch ops the frontend lowers to several engine ops, for measurement only.

A reference computes the op's output explicitly and returns the engine tensors no FX node holds, by role. It declares
its roles and when it cannot reproduce the op; `validate._ModuleRecorder` checks it equal to the op at every pass.
"""
from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F

SCORES, MASKED, PROBS = "scores", "masked", "probs"
KEY_SHARED, VALUE_SHARED, OPERAND_SHARED = "key_shared", "value_shared", "operand_shared"
SUBTRAHEND = "subtrahend"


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


_SDPA_OPS = {"contract": SCORES, "keymask": MASKED, "softmax": PROBS}
_SDPA = Reference(sdpa, _SDPA_OPS, {1: KEY_SHARED, 2: VALUE_SHARED},
                  lambda dropout_p=(0.0,): "dropout mask no reference path reproduces" if any(dropout_p) else None)
_MATMUL = Reference(matmul, operands={1: OPERAND_SHARED})
_SUBTRACT = Reference(subtract, operands={1: SUBTRAHEND})
_NO_REFERENCE = Reference(None)
REFERENCES = {("call_function", F.scaled_dot_product_attention): _SDPA, ("call_function", operator.matmul): _MATMUL,
              ("call_function", torch.matmul): _MATMUL, ("call_method", "matmul"): _MATMUL,
              ("call_function", operator.sub): _SUBTRACT, ("call_function", torch.sub): _SUBTRACT,
              ("call_function", torch.subtract): _SUBTRACT, ("call_method", "sub"): _SUBTRACT,
              ("call_method", "subtract"): _SUBTRACT,
              ("call_function", torch.rsub): Reference(reverse_subtract, operands={0: SUBTRAHEND})}


def _reference(node) -> Reference:
    return REFERENCES.get((node.op, node.target), _NO_REFERENCE)


def usable_roles(node, **literals) -> tuple[frozenset[str], str | None]:
    """The roles of ``node``'s reference for its literal arguments (one per build), and what stops it, if anything."""
    reference = _reference(node)
    obstacle = reference.obstacle(**literals)
    return (frozenset() if obstacle else reference.roles), obstacle


def op_roles(node, roles: frozenset[str]) -> dict[str, str]:
    """Engine op kind -> role, for the ``roles`` of ``node``'s reference that an engine op of its lowering returns."""
    return {kind: role for kind, role in _reference(node).ops.items() if role in roles}


def operand_role(node, index: int, roles: frozenset[str]) -> str | None:
    """The role of argument ``index``'s shared copies on ``node``'s reference path, if usable (in ``roles``)."""
    role = _reference(node).operands.get(index)
    return role if role in roles else None
