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
_SCALAR_SPEC = """
  ((∀ g ∈ gs, g ≠ []) → ∀ v ≥ 0,
    (Fixpoint.Pre gs v ↔ Fixpoint.step gs v ≤ v) ∧ (Fixpoint.Post gs v ↔ v ≤ Fixpoint.step gs v)) ∧
  (∀ k ∈ Fixpoint.candidates gs, Fixpoint.Pre gs k →
    (∀ k' ∈ Fixpoint.candidates gs, Fixpoint.Pre gs k' → k ≤ k') →
    Fixpoint.step gs k = k ∧ (∀ v ≥ 0, Fixpoint.step gs v = v → k ≤ v) ∧ IsLeast {v | Fixpoint.Pre gs v} k) ∧
  ((∃ k ∈ Fixpoint.candidates gs, Fixpoint.Pre gs k) →
    ∃ k ∈ Fixpoint.candidates gs, Fixpoint.Pre gs k ∧
      ∀ k' ∈ Fixpoint.candidates gs, Fixpoint.Pre gs k' → k ≤ k') ∧
  (∀ (p : ℝ × ℝ) (k : ℝ), Fixpoint.holdsPiece p k ↔ 0 ≤ k ∧ p.2 + p.1 * k ≤ k) ∧
  (∀ decided rest : Fixpoint.Groups, (∀ g, g ∈ gs ↔ g ∈ decided ∨ g ∈ rest) →
    (∀ g ∈ decided, g ≠ [] ∧ ∀ p ∈ g, p.1 < 1) →
    let lower := Fixpoint.decidedLower decided
    (∀ g ∈ rest, ∃ p ∈ g, p.2 + p.1 * lower ≤ lower) → IsLeast {v | Fixpoint.Pre gs v} lower) ∧
  (∀ g : List (ℝ × ℝ), (∃ p ∈ g, p.1 = 1 ∧ p.2 ≤ 0) →
    ∀ v ≥ 0, ∃ p ∈ g, p.2 + p.1 * v ≤ v)"""
_BEKIC = """
∀ (α β : Type) [CompleteLattice α] [CompleteLattice β] (F : α × β → α × β), Monotone F →
  let x : β → α := fun w => sInf {v | (F (v, w)).1 ≤ v}
  let w : β := sInf {w | (F (x w, w)).2 ≤ w}
  sInf {p : α × β | F p ≤ p} = (x w, w) ∧
  F (x w, w) = (x w, w) ∧ IsLeast {p | F p ≤ p} (x w, w) ∧
  ∀ y : β → α, (∀ z, (F (y z, z)).1 ≤ y z) → ∀ z, (F (y z, z)).2 ≤ z →
    F (y z, z) ≤ (y z, z) ∧ (x w, w) ≤ (y z, z)"""

_SWEEP_PHASE = """
∀ (σ ι : Type) [DecidableEq σ] [DecidableEq ι] (sweep : σ → σ) (support : σ → Finset ι) (K : ℕ)
    (leaves : Finset ι), (∀ t, support t ⊆ leaves) → ∀ s : σ,
  (∀ fuel, K * ((leaves \\ support s).card + 1) + 1 ≤ fuel →
    ∃ r, Fixpoint.sweepPhase sweep support K fuel 0 (support s) s = some r ∧ Fixpoint.PhaseResult sweep support K s r) ∧
  ∃ r, Fixpoint.sweepPhase sweep support K (K * (leaves.card + 1) + 1) 0 (support s) s = some r ∧
    Fixpoint.PhaseResult sweep support K s r"""

FIXPOINT_LEAST_CANDIDATE = Claim(
    name="fixpoint_least_candidate",
    bounds=Bounds.EXACT,
    used_by=("`fixpoint._least_candidate`, `fixpoint._least` and `fixpoint._by_cells` (slopes a >= 0: "
             "`fixpoint.check_monotone`)"),
    statement=("At a ray, the piece tests identify pre-fixed candidates, and the least one is the least fixed point "
               "of the floored max-min-affine map. The largest decided threshold, floored at zero, is the least "
               "pre-fixed point when the remaining groups hold there."),
    terms=(),
    lean_identity=_LEAST_CANDIDATE + " ∧\n  " + _THRESHOLD + " ∧" + _SCALAR_SPEC,
    facts={"least_pre_fixed_candidate": _LEAST_CANDIDATE, "threshold_lower_bound": _GROUPS + "\n  " + _THRESHOLD},
)

FIXPOINT_BEKIC = Claim(
    name="fixpoint_bekic",
    bounds=Bounds.EXACT,
    used_by="`fixpoint.least_fixed_point`",
    statement=("Bekić substitution and back-substitution compute the least fixed point of a monotone product map. "
               "Back-substituting pre-fixed bounds gives a pre-fixed point above that least solution."),
    terms=(),
    lean_identity=_BEKIC,
    facts={"variable_elimination": _BEKIC},
)

FIXPOINT_SWEEP_PHASE = Claim(
    name="fixpoint_sweep_phase",
    used_by="`solve._Sweeps` (the sweep phase of `solve.least_swept` and of `solve._sweep`'s rounds)",
    statement=("The sweep phase of the stream loop ends for every sweep map, monotone or not: with n leaves it makes "
               "at most K (n + 1) + 1 loop iterations (n: the leaves the start state did not reach; a sweep reaching "
               "a leaf no earlier state had resets the count, K counted sweeps go to the exact solve). It returns a "
               "fixed point of the sweep, or an iterate whose last K sweeps reached no new leaf."),
    terms=(),
    lean_identity=_SWEEP_PHASE,
    facts={"sweep_phase_terminates": _SWEEP_PHASE},
)

CLAIMS = (FIXPOINT_LEAST_CANDIDATE, FIXPOINT_BEKIC, FIXPOINT_SWEEP_PHASE)

__all__ = claim_exports(globals())
