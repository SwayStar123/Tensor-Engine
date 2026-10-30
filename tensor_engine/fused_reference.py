"""Observable reference paths of the torch ops the frontend lowers to several engine ops, for measurement only.

A fused op (``F.scaled_dot_product_attention``, a broadcasting matmul) has engine tensors no FX node holds. Its
reference computes the same output explicitly and returns those intermediates by role, so module conformance can
record them; it runs next to the fused op and must equal it (`validate._ModuleRecorder`). Each takes the op's own
arguments and returns ``(output, {role: intermediate})``.
"""
from __future__ import annotations

import math
import operator

import torch
import torch.nn.functional as F

SDPA_ROLES = {"contract": "scores", "keymask": "masked", "softmax": "probs"}   # engine op kind -> role


def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """``F.scaled_dot_product_attention`` as torch documents it. Roles: ``scores`` (q.k * scale, unmasked, as the engine's
    contraction), ``masked`` (the scores with the mask's hidden entries -inf; only with a mask), ``probs``, and with
    ``enable_gqa`` ``key_shared`` / ``value_shared`` (every key / value head repeated for its query heads)."""
    if dropout_p:
        raise ValueError("a reference path cannot reproduce the random mask of dropout_p > 0")
    if is_causal and attn_mask is not None:
        raise ValueError("is_causal cannot be combined with an explicit attention mask")
    roles = {}
    if enable_gqa:
        groups = query.size(-3) // key.size(-3)
        key = roles["key_shared"] = key.repeat_interleave(groups, dim=-3)
        value = roles["value_shared"] = value.repeat_interleave(groups, dim=-3)
    scale = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    scores = roles["scores"] = query @ key.transpose(-2, -1) * scale
    masked = scores
    if is_causal:
        visible = torch.ones(query.size(-2), key.size(-2), dtype=torch.bool, device=query.device).tril()
        masked = roles["masked"] = scores.masked_fill(~visible, -math.inf)
    elif attn_mask is not None:
        masked = roles["masked"] = (scores.masked_fill(~attn_mask, -math.inf) if attn_mask.dtype == torch.bool
                                    else scores + attn_mask)
    probs = roles["probs"] = torch.softmax(masked, dim=-1)
    return probs @ value, roles


def matmul(a, b):
    """``a @ b`` with ``b`` explicitly broadcast over the batch dims; role ``operand_shared``, that broadcast ``b``."""
    shared = b.expand(*torch.broadcast_shapes(a.shape[:-2], b.shape[:-2]), *b.shape[-2:])
    return a @ shared, {"operand_shared": shared}


REFERENCES = {F.scaled_dot_product_attention: sdpa, operator.matmul: matmul, torch.matmul: matmul, "matmul": matmul}
