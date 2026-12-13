"""P478's T1-NG and T1-S: no program-level criterion decides success of the zero-pivot feedback class; exactness on a
support set the scalars leave at a fast rate suffices.

Lean: statement generated into `formal/TensorEngine/Generated/ZeroPivotNoGo.lean`; proof in
`formal/TensorEngine/Proofs/ZeroPivotNoGo.lean` from `Proofs/ZeroPivot/NoGo.lean` and `Proofs/ZeroPivot/Support.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ZeroPivotNoGo"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.BorelFeedback.Master", "TensorEngine.Proofs.ZeroPivot.Support")
LEAN_OPENS: tuple[str, ...] = ("MeasureTheory",)
LEAN_UNIVERSES = ("u",)
EXTRA_THEOREMS: tuple[str, ...] = ()

ZERO_PIVOT_NO_PROGRAM_IFF = Claim(
    name="zero_pivot_no_program_iff",
    used_by="No rule reads it: the limit of what a condition on the program and the law of its scalars can decide",
    statement=("Three independent matrices; two constant-input columns g¹ = A1 and b¹ = B1, then the input "
               "x²_i = θ₁ if g¹_i is outside the finite sample decoded from the code average θ₂, else 0, read by a "
               "third matrix. The decoded sample is a Borel relation (a countable union of graphs of the Borel "
               "decoders of the factorial-spaced dyadic code). Program Q⁺ takes the scalars θ₁ = mean and θ₂ = code "
               "average of g¹, program Q⁻ those of b¹. They share matrices, transposes, times and inputs, and the "
               "laws of their scalar vectors agree at every width. Both satisfy Standing with H1 integrands (the "
               "gate is dominated by |θ₁|, and θ*₁ = 0). Q⁺ executes x² = 0 almost surely, which is the frozen "
               "program with zero third input (a zero pivot, constant exactness), so every conclusion of "
               "`borel_feedback_constant` holds for it; in Q⁻ the decoded sample misses every g¹ entry almost "
               "surely, x² = θ₁1 with θ₁ ≠ 0, and the bounded Borel test 1{u₃ ≠ 0} (an H1 test with population "
               "mean 0) equals 1 on every row, so it fails at every width."),
    terms=(),
    lean_identity="""
∃ Qp Qm : BorelFeedback.Program 3 2, Qp.mat = Qm.mat ∧ Qp.tr = Qm.tr ∧ Qp.time = Qm.time ∧
    Qp.input = Qm.input ∧
  (∀ n, (Programs.matsLaw 3 n).map (fun W => Qp.evalScalars (Qp.run n 3 W)) =
    (Programs.matsLaw 3 n).map (fun W => Qm.evalScalars (Qm.run n 3 W))) ∧
  BorelFeedback.Standing Qp 3 ∧ BorelFeedback.Standing Qm 3 ∧
  Qp.integrands 3 (fun k F => BorelFeedback.H1 (Qp.pop k).law (Qp.pop k).θ F) ∧
  Qm.integrands 3 (fun k F => BorelFeedback.H1 (Qm.pop k).law (Qm.pop k).θ F) ∧
  ((∀ F : BorelFeedback.Row 3 × BorelFeedback.Row 2 → ℝ, BorelFeedback.H1 (Qp.pop 3).law (Qp.pop 3).θ F →
      BorelFeedback.TestRate Qp (fun _ => Set.univ) F ∧
        BorelFeedback.ScalarRate (k := 3) Qp (fun _ => Set.univ) ∧ BorelFeedback.ASLimit.{u} Qp F) ∧
    ∀ g : BorelFeedback.Row 3 → ℝ, Measurable g → Programs.Measurable.PolyBounded g →
      BorelFeedback.TestRate Qp (fun _ => Set.univ) (fun x => g x.1) ∧
        BorelFeedback.ScalarRate (k := 3) Qp (fun _ => Set.univ) ∧
        BorelFeedback.ASLimit.{u} Qp (fun x => g x.1)) ∧
  ∃ F : BorelFeedback.Row 3 × BorelFeedback.Row 2 → ℝ, (∀ x, F x = if x.1 2 = 0 then 0 else 1) ∧
    BorelFeedback.H1 (Qm.pop 3).law (Qm.pop 3).θ F ∧
    ¬ BorelFeedback.TestRate Qm (fun _ => Set.univ) F
""",
)

BOREL_FEEDBACK_SUPPORT = Claim(
    name="borel_feedback_support",
    used_by="No rule reads it: concentration with frozen coefficients when exactness holds only on a support",
    statement=("Take a square program with Standing, H1 integrands, a Borel set E_k of scalar vectors per instruction "
               "that reads only the scalars available at k and contains the population scalars, and constant "
               "exactness at every zero pivot k for the scalar vectors in E_k near θ* (one null set). Let the "
               "scalars executed up to k leave E_k at a fast rate. Then every conclusion of "
               "`borel_feedback_constant` holds: the program whose zero-pivot input is replaced by its "
               "constant-coefficient relation outside E_k is a constant-exactness program with the same "
               "population, and the two executions agree outside the fast event (Borel-Cantelli gives the "
               "almost-sure convergence). Constant exactness is E_k = everything."),
    terms=(),
    lean_identity="""
(∀ {M L K : ℕ} {P : BorelFeedback.Program M L}, BorelFeedback.ConstantHyp P K →
    BorelFeedback.SupportHyp P K fun _ => Set.univ) ∧
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} {E : ℕ → Set (BorelFeedback.Row L)}
    (h : BorelFeedback.SupportHyp P K E),
    (∀ F : BorelFeedback.Row K × BorelFeedback.Row L → ℝ, BorelFeedback.H1 (P.pop K).law (P.pop K).θ F →
      BorelFeedback.TestRate P (fun _ => Set.univ) F ∧
        BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ) ∧ BorelFeedback.ASLimit.{u} P F) ∧
    ∀ g : BorelFeedback.Row K → ℝ, Measurable g → Programs.Measurable.PolyBounded g →
      BorelFeedback.TestRate P (fun _ => Set.univ) (fun x => g x.1) ∧
      BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ) ∧ BorelFeedback.ASLimit.{u} P (fun x => g x.1)
""",
)

CLAIMS = (ZERO_PIVOT_NO_PROGRAM_IFF, BOREL_FEEDBACK_SUPPORT)

__all__ = claim_exports(globals())
