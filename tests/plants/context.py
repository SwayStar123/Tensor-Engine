"""Plants of the context axis's mixing read (`context_count._mixes`) on the causal attention block."""
from __future__ import annotations

from tensor_engine import context_count
from tensor_engine.primitives import of
from tests.plants import Plant


def _scores_read(operand: str):
    """`_mixes` on the attention block's score contraction reading ``operand`` (q or k)."""
    from tests.test_context_count import SEQ, _block
    op = next(op for op in _block(SEQ, SEQ).ops if op.output.name == "scores")
    slot = [x.name for x in op.inputs].index(operand)
    return context_count._mixes(op, slot, of(op).index_map(op).inputs[slot])


PLANTS = {
    # fires on the keys a score reads across positions; silent on its query, read at its own position
    "tensor_engine.context_count:_mixes": Plant(lambda: _scores_read("W_k"), lambda: _scores_read("W_q")),
}
