"""Plants of the context axis's mixing reads (`context_count._mixes`, `_couples_keys`) on the causal attention block."""
from __future__ import annotations

from tensor_engine import context_count
from tensor_engine.primitives import of
from tests.plants import Plant


def _read(check, output: str, operand: str):
    """``check`` on the tempered attention block's op ``output`` reading its input ``operand``."""
    from tests.test_context_count import SEQ, _block
    op = next(op for op in _block(SEQ, SEQ, temperature=True).ops if op.output.name == output)
    slot = [x.name for x in op.inputs].index(operand)
    return check(op, slot, of(op).index_map(op).inputs[slot])


PLANTS = {
    # fires on the keys a score reads across positions; silent on its query, read at its own position
    "tensor_engine.context_count:_mixes": Plant(lambda: _read(context_count._mixes, "scores", "W_k"),
                                                lambda: _read(context_count._mixes, "scores", "W_q")),
    # fires on the softmax over one query's keys; silent on the gain reading each score at its own key
    "tensor_engine.context_count:_couples_keys": Plant(lambda: _read(context_count._couples_keys, "probs", "tempered"),
                                                       lambda: _read(context_count._couples_keys, "tempered", "scores")),
}
