"""P478's T1-NG and T1-S: no program-level criterion decides success of the zero-pivot feedback class; exactness on a
support set the scalars leave at a fast rate suffices.

Lean: statement generated into `formal/TensorEngine/Generated/ZeroPivotNoGo.lean`; proof in
`formal/TensorEngine/Proofs/ZeroPivotNoGo.lean` from `Proofs/ZeroPivot/NoGo.lean` and `Proofs/ZeroPivot/Support.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ZeroPivotNoGo"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.ZeroPivot.SupportPatch",)
LEAN_OPENS: tuple[str, ...] = ("MeasureTheory",)
LEAN_UNIVERSES = ("u",)
EXTRA_THEOREMS: tuple[str, ...] = ()

ZERO_PIVOT_NO_PROGRAM_IFF = Claim(
    name="zero_pivot_no_program_iff",
    used_by="No rule reads it: the limit of what a condition on the program and the law of its scalars can decide",
    statement=("Three independent matrices; columns u0 = A1 and u1 = B1, then the input x2_i = θ0 if u0_i lies outside "
               "the finite sample decoded from the code average θ1 (a Borel relation, a countable union of graphs "
               "of Borel decoders), else 0, read by a third matrix. Q+ takes the scalars θ0 = mean and θ1 = code "
               "average of column u0, Q- those of u1. They share matrices, transposes, times and inputs, their scalar "
               "laws agree at every width, and both satisfy Standing with H1 integrands. Q+ executes x2 = 0 almost "
               "surely, so every conclusion of `borel_feedback_constant` holds for it. In Q- the decoded sample misses "
               "every u0 entry almost surely, x2 = θ0 1 with θ0 ≠ 0, and the bounded Borel test 1{u2 ≠ 0} (population "
               "mean 0) equals 1 almost surely at every width."),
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
    Qm.center F = 0 ∧
    (∀ n, 0 < n → ∀ᵐ W ∂Programs.matsLaw 3 n, Qm.stat F (Qm.run n 3 W) = 1) ∧
    ¬ BorelFeedback.TestRate Qm (fun _ => Set.univ) F
""",
)

BOREL_FEEDBACK_SUPPORT = Claim(
    name="borel_feedback_support",
    used_by="No rule reads it: concentration with frozen coefficients when exactness holds only on a support",
    statement=("A square program with Standing, H1 integrands, a Borel set E_k of scalar vectors per instruction that "
               "reads only the scalars available at k and contains the population scalars, constant exactness at "
               "every zero pivot k for the scalar vectors in E_k near θ* (one null set), and executed scalars up to k "
               "that lie outside E_k with fast-decaying probability, satisfies every conclusion of "
               "`borel_feedback_constant`: the program with its zero-pivot input replaced outside E_k by the "
               "constant-coefficient relation has the same population and satisfies constant exactness, and the "
               "executions agree off the fast event (Borel-Cantelli for almost-sure convergence). Constant exactness "
               "is E_k = everything. The extension is strict: a program whose third input is t0 when t0 is a nonzero "
               "rational and 0 otherwise is exact on E = {t0 irrational or 0}, which the Gaussian mean avoids with "
               "probability 1, and not constant-exact."),
    terms=(),
    lean_identity="""
(∀ {M L K : ℕ} {P : BorelFeedback.Program M L}, BorelFeedback.ConstantHyp P K →
    BorelFeedback.SupportHyp P K fun _ => Set.univ) ∧
(∃ (P : BorelFeedback.Program 3 2) (E : ℕ → Set (BorelFeedback.Row 2)),
    BorelFeedback.SupportHyp P 3 E ∧ ¬ BorelFeedback.ConstantHyp P 3) ∧
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} {E : ℕ → Set (BorelFeedback.Row L)}
    (h : BorelFeedback.SupportHyp P K E),
    (∀ F : BorelFeedback.Row K × BorelFeedback.Row L → ℝ, BorelFeedback.H1 (P.pop K).law (P.pop K).θ F →
      BorelFeedback.TestRate P (fun _ => Set.univ) F ∧
        BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ) ∧ BorelFeedback.ASLimit.{u} P F) ∧
    ∀ (g : BorelFeedback.Row K → ℝ) (hr_measurable : Measurable g), Programs.Measurable.PolyBounded g →
      BorelFeedback.TestRate P (fun _ => Set.univ) (fun x => g x.1) ∧
      BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ) ∧ BorelFeedback.ASLimit.{u} P (fun x => g x.1)
""",
)

CLAIMS = (ZERO_PIVOT_NO_PROGRAM_IFF, BOREL_FEEDBACK_SUPPORT)

__all__ = claim_exports(globals())
