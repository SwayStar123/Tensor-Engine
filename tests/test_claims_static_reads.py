"""Every claim a derivation computes from is read statically (split from `tests/test_claims.py`: its own unit)."""
from tests.test_claims import (
    _COMPUTED_FOR_MESSAGES,
)


def test_every_claim_a_derivation_computes_from_is_read_statically(default_derivation_case):
    """Runtime ground truth for `claim_readers` (static): every claim whose reading (`exponent`, `coef`, `value`,
    `evaluate`: `claims_computed`) the grid's MLP, transformer, MoE, attention and depth graphs evaluate, derived under
    every optimizer and rendered under every gauge and training scale, is a static read, except the reviewed
    message-only readings."""
    from tensor_engine.claim_readers import readers
    from tests.derivation_grid import OPTIMIZERS
    computed = set().union(*(default_derivation_case(graph, optimizer).computed
                             for graph in ("mlp2_relu", "transformer", "moe", "attn_plain", "deep")
                             for optimizer in OPTIMIZERS))
    assert computed - set(readers()) == set(_COMPUTED_FOR_MESSAGES)
