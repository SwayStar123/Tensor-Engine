"""Base betas above a transform's slow-moment floors (`Transform.beta_domain`), for executing it in tests."""
from __future__ import annotations

from tensor_engine.claims.core import BetaSlowStep
from tensor_engine.torch_optim import DEFAULT_BETAS


def domain_betas(transform) -> tuple[float, float]:
    """`DEFAULT_BETAS`, with b2 raised to the midpoint of (beta3^2, 1) where a slow-moment hypothesis needs b2 > beta3^2;
    other hypotheses are left to `check_betas`, which refuses betas outside them."""
    b1, b2 = DEFAULT_BETAS
    floors = [h.at(owner).slow(b1) ** 2 for claim, owner in transform.owned_reads() for h in claim.betas
              if isinstance(h, BetaSlowStep)]
    return b1, max([b2, *((1 + floor) / 2 for floor in floors)])
