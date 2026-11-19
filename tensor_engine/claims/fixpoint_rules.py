"""Exact rules for the stream solver's scalar equations and variable elimination."""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports

AREA = "Fixpoint"
LEAN_IMPORTS = ("TensorEngine.Proofs.Fixpoint.Defs",)
EXTRA_THEOREMS: tuple[str, ...] = ()

_GROUPS = "∀ gs : Fixpoint.Groups, (∀ g ∈ gs, ∀ p ∈ g, 0 ≤ p.1) →"
_LEAST_CANDIDATE = _GROUPS + """
  (∀ k ∈ Fixpoint.candidates gs, Fixpoint.Pre gs k →
      (∀ k' ∈ Fixpoint.candidates gs, Fixpoint.Pre gs k' → k ≤ k') →
      Fixpoint.Post gs k ∧ ∀ v, Fixpoint.Pre gs v → k ≤ v) ∧
  ((∀ k ∈ Fixpoint.candidates gs, ¬ Fixpoint.Pre gs k) → ∀ v, ¬ Fixpoint.Pre gs v)"""
_THRESHOLD = """(∀ v, Fixpoint.Pre gs v → ∀ g ∈ gs, (∀ p ∈ g, p.1 < 1) → ∃ p ∈ g, p.2 / (1 - p.1) ≤ v)"""
_BEKIC = """
∀ (α β : Type) [CompleteLattice α] [CompleteLattice β] (F : α × β → α × β), Monotone F →
  let x : β → α := fun w => sInf {v | (F (v, w)).1 ≤ v}
  let w : β := sInf {w | (F (x w, w)).2 ≤ w}
  sInf {p : α × β | F p ≤ p} = (x w, w)"""

FIXPOINT_LEAST_CANDIDATE = Claim(
    name="fixpoint_least_candidate",
    bounds=Bounds.EXACT,
    used_by=("`fixpoint._least_candidate`, `fixpoint._least` and `fixpoint._by_cells` (slopes a >= 0: "
             "`fixpoint.check_monotone`)"),
    statement=("At a ray, the least nonnegative pre-fixed candidate is the least fixed point. Without a pre-fixed "
               "candidate there is no pre-fixed point. Each group with all slopes below 1 bounds every pre-fixed "
               "point from below by its smallest threshold."),
    terms=(),
    lean_identity=_LEAST_CANDIDATE + " ∧\n  " + _THRESHOLD,
    facts={"least_pre_fixed_candidate": _LEAST_CANDIDATE, "threshold_lower_bound": _GROUPS + "\n  " + _THRESHOLD},
)

FIXPOINT_BEKIC = Claim(
    name="fixpoint_bekic",
    bounds=Bounds.EXACT,
    used_by="`fixpoint.least_fixed_point`",
    statement="Bekić elimination computes the product map's least fixed point by substitution of least solutions.",
    terms=(),
    lean_identity=_BEKIC,
    facts={"variable_elimination": _BEKIC},
)

CLAIMS = (FIXPOINT_LEAST_CANDIDATE, FIXPOINT_BEKIC)

__all__ = claim_exports(globals())
