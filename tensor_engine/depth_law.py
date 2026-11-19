"""The finite-depth law: a closed-form depth factor on top of the exponent solution (as `sde` sits on top for batch
and duration).

At a constant cross-block coherence rho the blocks' one-step updates, transported to the logits, have the Gram sum
S(L) = L (1 + (L - 1) rho), and the maximal-update condition puts the per-block change at S(L)^-1/2: L^-1/2 at rho = 0,
L^-1 / rho^1/2 past L* = (1 - rho) / rho. The engine's exponent solution has the two ends: the blocks' changes summed
independently (`Coherence.INDEPENDENT`, a sum L^1/2) and coherently (the default, a sum L). Each coefficient's depth
exponent is affine in the sum's exponent b (checked at b = 3/4, a beta of 1/2), so its factor at depth L is
L^e_ind (S(L) / L)^(e_coh - e_ind) = L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind): the split between init, lr and eps is
the derivation's, not written here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from .assumptions import Assumptions, Beta, Coherence, Stated
from .errors import DerivationError
from .parameterization import MultiplierFree, parameterize

FIELDS = ("init_std", "lr", "eps")

RUN_DEPTH_COHERENCE = Stated(
    "run depth coherence",
    "On the target run the blocks' one-step parameter updates, transported to the logits, keep a mean pairwise "
    "correlation rho, constant along depth; it is assumed equal on the base run. rho is a property of the run (in the "
    "refereed Gaussian-feature model it moves with width and batch), not of the graph: supplied, never derived.")


@dataclass(frozen=True)
class RunCoherence:
    """The user-asserted rho of `RUN_DEPTH_COHERENCE`, an exact rational in [0, 1]."""
    rho: Fraction

    def __post_init__(self):
        if isinstance(self.rho, (bool, float)) or not isinstance(self.rho, (int, Fraction)):
            raise ValueError(f"rho must be an exact rational, not {self.rho!r}")
        object.__setattr__(self, "rho", Fraction(self.rho))
        if not 0 <= self.rho <= 1:
            raise ValueError(f"rho = {self.rho} is outside [0, 1]")


@dataclass(frozen=True)
class DepthFactor:
    """One coefficient's depth factor, target over base: L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind). ``ratio``: its
    value at the asserted rho; None when rho is not asserted (undetermined), then within ``bounds``, the rho = 0 and
    rho = 1 ratios (L / L0)^e_ind and (L / L0)^e_coh."""
    independent: Fraction       # e_ind, the depth exponent at rho = 0
    coherent: Fraction          # e_coh, the exponent rho > 0 recovers as L -> infinity
    ratio: float | None
    bounds: tuple[float, float]

    def at(self, depth: int, rho: Fraction) -> float:
        """The factor at ``depth`` (up to the base constant)."""
        return depth ** float(self.independent) * (1 + (depth - 1) * rho) ** float(self.coherent - self.independent)


def _exponents(graph, optimizer, assumptions: Assumptions) -> dict[tuple[str, str], Fraction]:
    from .solve import derive_for
    d = derive_for(graph, optimizer, assumptions)
    rules = parameterize(d, optimizer, MultiplierFree())
    return ({(name, f): Fraction(getattr(rule, f).get("depth")) if getattr(rule, f) is not None else Fraction(0)
             for name, rule in rules.items() for f in FIELDS}
            | {(name, "multiplier"): Fraction(factor.get("depth")) for name, factor in d.factors.items()})


@dataclass(frozen=True)
class DepthLaw:
    """Per (parameter, field), and per derived multiplier (its op, "multiplier"), the depth factor, and the run
    premise it rests on (none when rho is not asserted)."""
    factors: dict[tuple[str, str], DepthFactor]
    rests_on: tuple[Stated, ...]


def depth_factors(graph, optimizer, base_depth: int, target_depth: int, coherence: RunCoherence | None = None,
                  assumptions: Assumptions = Assumptions()) -> DepthLaw:
    """The depth factors from ``base_depth`` to ``target_depth`` blocks."""
    coherent, independent, half = (_exponents(graph, optimizer, replace(assumptions, depth_coherence=how))
                                   for how in (Coherence.ALIGNED, Coherence.INDEPENDENT, Beta("1/2")))
    if not_affine := sorted(k for k in coherent if half[k] != (coherent[k] + independent[k]) / 2):
        raise DerivationError(f"depth exponents not affine in the blocks' change sum, so no finite-depth law: "
                              f"{not_affine}")
    out = {}
    for key, e_coh in coherent.items():
        e_ind = independent[key]
        ends = tuple(float(Fraction(target_depth, base_depth)) ** float(e) for e in (e_ind, e_coh))
        factor = DepthFactor(e_ind, e_coh, None, (min(ends), max(ends)))
        if coherence is not None:
            factor = replace(factor, ratio=factor.at(target_depth, coherence.rho) / factor.at(base_depth, coherence.rho))
        out[key] = factor
    return DepthLaw(out, () if coherence is None else (RUN_DEPTH_COHERENCE,))
