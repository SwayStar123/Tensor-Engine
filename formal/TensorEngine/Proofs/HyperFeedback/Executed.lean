import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.Calculus.ContDiff.Defs
import TensorEngine.OpsReal.HyperResidual
import TensorEngine.Proofs.HyperFeedback.Expansion
import TensorEngine.Proofs.HyperFeedback.Secant

/-!
# The executed multi-stream block's secant split (`Ops.hyperUpdate`)

A block `X ↦ Ops.hyperUpdate σ X (M X) (c X) (β X)` whose mixing `M`, write `c` and branch `β` are
read from the stream differentiates along a segment into a transport-plus-write part (the mixing held,
acting on the direction; the write's derivative) and a mixer-feedback part (the mixing's derivative
acting on the stream). With `exact_secant_recurrence` this is the exact recurrence
`Δ_{l+1} = (A_l + B_l) Δ_l + f_l` for the executed op, `B_l` the feedback.
-/

namespace TensorEngine.HyperFeedback

variable {n d : ℕ}

/-- Transport plus write: the mixing held fixed on the direction `U`, and the write's derivative. -/
def transportPart (σ : ℝ) (M : Fin n → Fin n → ℝ) (c dc : Fin n → ℝ) (β dβ : Fin d → ℝ)
    (U : Fin n → Fin d → ℝ) : Fin n → Fin d → ℝ :=
  fun k r => ∑ j, M j k * U j r + σ * (dc k * β r + c k * dβ r)

/-- Mixer feedback: the mixing's derivative acting on the stream. -/
def feedbackPart (dM : Fin n → Fin n → ℝ) (X : Fin n → Fin d → ℝ) : Fin n → Fin d → ℝ :=
  fun k r => ∑ j, dM j k * X j r

/-- The executed block's derivative along `x + u Δ` splits into transport-plus-write and feedback. -/
theorem hyperUpdate_line_deriv (σ : ℝ) (M : (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ)
    (c : (Fin n → Fin d → ℝ) → Fin n → ℝ) (β : (Fin n → Fin d → ℝ) → Fin d → ℝ)
    (M' : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin n → ℝ))
    (c' : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → ℝ))
    (β' : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) →L[ℝ] (Fin d → ℝ))
    (hM : ∀ X, HasFDerivAt M (M' X) X) (hc : ∀ X, HasFDerivAt c (c' X) X)
    (hβ : ∀ X, HasFDerivAt β (β' X) X) (x Δ : Fin n → Fin d → ℝ) (t : ℝ) :
    HasDerivAt (fun u : ℝ => Ops.hyperUpdate σ (x + u • Δ) (M (x + u • Δ)) (c (x + u • Δ)) (β (x + u • Δ)))
      (transportPart σ (M (x + t • Δ)) (c (x + t • Δ)) (c' (x + t • Δ) Δ) (β (x + t • Δ))
          (β' (x + t • Δ) Δ) Δ +
        feedbackPart (M' (x + t • Δ) Δ) (x + t • Δ)) t := by
  have hline : HasDerivAt (fun u : ℝ => x + u • Δ) Δ t := by
    simpa using (HasDerivAt.smul_const (hasDerivAt_id t) Δ).const_add x
  have hMl := (hM (x + t • Δ)).comp_hasDerivAt t hline
  have hcl := (hc (x + t • Δ)).comp_hasDerivAt t hline
  have hβl := (hβ (x + t • Δ)).comp_hasDerivAt t hline
  rw [hasDerivAt_pi]
  intro k
  rw [hasDerivAt_pi]
  intro r
  simp only [Ops.hyperUpdate_apply, transportPart, feedbackPart, Pi.add_apply]
  have hsum : HasDerivAt
      (fun u => ∑ j, M (x + u • Δ) j k * (x + u • Δ) j r)
      (∑ j, ((M' (x + t • Δ) Δ) j k * (x + t • Δ) j r +
        M (x + t • Δ) j k * Δ j r)) t := by
    convert HasDerivAt.sum (u := Finset.univ) (fun j _ =>
      (hasDerivAt_pi.mp (hasDerivAt_pi.mp hMl j) k).mul
        (hasDerivAt_pi.mp (hasDerivAt_pi.mp hline j) r)) using 1
    · funext u
      simp [Function.comp_apply]
    · rfl
  have hwrite : HasDerivAt
      (fun u => σ * (c (x + u • Δ) k * β (x + u • Δ) r))
      (σ * ((c' (x + t • Δ) Δ) k * β (x + t • Δ) r +
        c (x + t • Δ) k * (β' (x + t • Δ) Δ) r)) t := by
    exact ((hasDerivAt_pi.mp hcl k).mul (hasDerivAt_pi.mp hβl r)).const_mul σ
  convert hsum.add hwrite using 1
  all_goals simp [Finset.sum_add_distrib, add_assoc, add_left_comm, add_comm]

/-- For the executed block: with `C¹` mixing, write and branch, the block's change over a
segment is the integrated transport-plus-write map plus the integrated mixer feedback, both applied to
the segment's direction. `P t`, `Q t` are `transportPart`/`feedbackPart` at `x + t • Δ`, as continuous linear
maps in `U`. -/
theorem hyperUpdate_secant (σ : ℝ) (M : (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ)
    (c : (Fin n → Fin d → ℝ) → Fin n → ℝ) (β : (Fin n → Fin d → ℝ) → Fin d → ℝ)
    (hM : ContDiff ℝ 1 M) (hc : ContDiff ℝ 1 c) (hβ : ContDiff ℝ 1 β) (x Δ : Fin n → Fin d → ℝ) :
    ∃ P Q : ℝ → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin d → ℝ),
      Continuous P ∧ Continuous Q ∧
      (∀ t U, P t U = transportPart σ (M (x + t • Δ)) (c (x + t • Δ)) (fderiv ℝ c (x + t • Δ) U)
          (β (x + t • Δ)) (fderiv ℝ β (x + t • Δ) U) U) ∧
      (∀ t U, Q t U = feedbackPart (fderiv ℝ M (x + t • Δ) U) (x + t • Δ)) ∧
      Ops.hyperUpdate σ (x + Δ) (M (x + Δ)) (c (x + Δ)) (β (x + Δ)) -
          Ops.hyperUpdate σ x (M x) (c x) (β x) =
        secantOperator P Δ + secantOperator Q Δ := by
  let line : ℝ → (Fin n → Fin d → ℝ) := fun t => x + t • Δ
  let P : ℝ → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin d → ℝ) := fun t =>
    LinearMap.toContinuousLinearMap
      { toFun := fun U => transportPart σ (M (line t)) (c (line t)) (fderiv ℝ c (line t) U)
          (β (line t)) (fderiv ℝ β (line t) U) U
        map_add' := by
          intro U V
          ext k r
          simp [transportPart, Finset.sum_add_distrib, mul_add, add_mul]
          ring
        map_smul' := by
          intro a U
          ext k r
          simp [transportPart, Finset.mul_sum, mul_assoc, mul_add, mul_comm, mul_left_comm] }
  let Q : ℝ → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin d → ℝ) := fun t =>
    LinearMap.toContinuousLinearMap
      { toFun := fun U => feedbackPart (fderiv ℝ M (line t) U) (line t)
        map_add' := by
          intro U V
          ext k r
          simp [feedbackPart, Finset.sum_add_distrib, add_mul]
        map_smul' := by
          intro a U
          ext k r
          simp [feedbackPart, Finset.mul_sum, mul_assoc] }
  have hline : Continuous line := by
    exact continuous_const.add (continuous_id.smul continuous_const)
  have hM' : Continuous (fun t => fderiv ℝ M (line t)) :=
    (hM.continuous_fderiv one_ne_zero).comp hline
  have hc' : Continuous (fun t => fderiv ℝ c (line t)) :=
    (hc.continuous_fderiv one_ne_zero).comp hline
  have hβ' : Continuous (fun t => fderiv ℝ β (line t)) :=
    (hβ.continuous_fderiv one_ne_zero).comp hline
  have hP : Continuous P := by
    rw [continuous_clm_apply]
    intro U
    apply continuous_pi
    intro k
    apply continuous_pi
    intro r
    simp only [P, LinearMap.coe_toContinuousLinearMap']
    apply Continuous.add
    · apply continuous_finsetSum
      intro j _
      exact ((continuous_apply k).comp ((continuous_apply j).comp
        (hM.continuous.comp hline))).mul continuous_const
    · apply continuous_const.mul
      apply Continuous.add
      · exact ((continuous_apply k).comp (hc'.clm_apply continuous_const)).mul
          ((continuous_apply r).comp (hβ.continuous.comp hline))
      · exact ((continuous_apply k).comp (hc.continuous.comp hline)).mul
          ((continuous_apply r).comp (hβ'.clm_apply continuous_const))
  have hQ : Continuous Q := by
    rw [continuous_clm_apply]
    intro U
    apply continuous_pi
    intro k
    apply continuous_pi
    intro r
    simp only [Q, LinearMap.coe_toContinuousLinearMap']
    change Continuous (fun a => ∑ j, (fderiv ℝ M (line a) U) j k * line a j r)
    apply continuous_finsetSum
    intro j _
    exact ((continuous_apply k).comp ((continuous_apply j).comp
      (hM'.clm_apply continuous_const))).mul
      ((continuous_apply r).comp ((continuous_apply j).comp hline))
  refine ⟨P, Q, hP, hQ, ?_, ?_, ?_⟩
  · intro t U
    rfl
  · intro t U
    rfl
  · apply exact_secant_recurrence
      (F := fun X => Ops.hyperUpdate σ X (M X) (c X) (β X)) x Δ P Q hP hQ
    intro t
    simpa [P, Q, line] using hyperUpdate_line_deriv σ M c β (fderiv ℝ M) (fderiv ℝ c)
      (fderiv ℝ β) (fun X => (hM.differentiable one_ne_zero X).hasFDerivAt)
      (fun X => (hc.differentiable one_ne_zero X).hasFDerivAt)
      (fun X => (hβ.differentiable one_ne_zero X).hasFDerivAt) x Δ t

/-- The point at `t` of the segment from `Xminus l` to `Xplus l`. -/
def seg (Xminus Xplus : ℕ → Fin n → Fin d → ℝ) (l : ℕ) (t : ℝ) : Fin n → Fin d → ℝ :=
  Xminus l + t • (Xplus l - Xminus l)

/-- Two executed stacks differ by the feedback expansion whose source is their parameter mismatch; `A_l`, `B_l`
integrate the plus block's transport-plus-write and feedback parts along the segment from `X⁻_l` to `X⁺_l`. -/
theorem executed_stack_feedback (σ : ℕ → ℝ)
    (Mplus Mminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ)
    (cplus cminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → ℝ)
    (βplus βminus : ℕ → (Fin n → Fin d → ℝ) → Fin d → ℝ)
    (hMplus : ∀ l, ContDiff ℝ 1 (Mplus l)) (hcplus : ∀ l, ContDiff ℝ 1 (cplus l))
    (hβplus : ∀ l, ContDiff ℝ 1 (βplus l))
    (Xplus Xminus : ℕ → Fin n → Fin d → ℝ)
    (hplus : ∀ l, Xplus (l + 1) = Ops.hyperUpdate (σ l) (Xplus l) (Mplus l (Xplus l))
      (cplus l (Xplus l)) (βplus l (Xplus l)))
    (hminus : ∀ l, Xminus (l + 1) = Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
      (cminus l (Xminus l)) (βminus l (Xminus l))) (L : ℕ) :
    ∃ P Q : ℕ → ℝ → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin d → ℝ),
      (∀ l, Continuous (P l) ∧ Continuous (Q l)) ∧
      (∀ l t U, P l t U = transportPart (σ l) (Mplus l (seg Xminus Xplus l t))
        (cplus l (seg Xminus Xplus l t)) (fderiv ℝ (cplus l) (seg Xminus Xplus l t) U)
        (βplus l (seg Xminus Xplus l t)) (fderiv ℝ (βplus l) (seg Xminus Xplus l t) U) U) ∧
      (∀ l t U, Q l t U = feedbackPart (fderiv ℝ (Mplus l) (seg Xminus Xplus l t) U)
        (seg Xminus Xplus l t)) ∧
      Xplus L - Xminus L =
        feedbackState (fun l => (secantOperator (P l) : _ →ₗ[ℝ] _))
          (fun l => (secantOperator (Q l) : _ →ₗ[ℝ] _))
          (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
              (cplus l (Xminus l)) (βplus l (Xminus l)) -
            Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
              (cminus l (Xminus l)) (βminus l (Xminus l)))
          (Xplus 0 - Xminus 0) L 1 ∧
      Xplus L - Xminus L =
        ∑ k ∈ Finset.range (L + 1),
          feedbackCoeff (fun l => (secantOperator (P l) : _ →ₗ[ℝ] _))
            (fun l => (secantOperator (Q l) : _ →ₗ[ℝ] _))
            (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
                (cplus l (Xminus l)) (βplus l (Xminus l)) -
              Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
                (cminus l (Xminus l)) (βminus l (Xminus l)))
            (Xplus 0 - Xminus 0) L k := by
  classical
  have hsec : ∀ l, ∃ P Q : ℝ → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin d → ℝ),
      Continuous P ∧ Continuous Q ∧
      (∀ t U, P t U = transportPart (σ l) (Mplus l (seg Xminus Xplus l t))
        (cplus l (seg Xminus Xplus l t)) (fderiv ℝ (cplus l) (seg Xminus Xplus l t) U)
        (βplus l (seg Xminus Xplus l t)) (fderiv ℝ (βplus l) (seg Xminus Xplus l t) U) U) ∧
      (∀ t U, Q t U = feedbackPart (fderiv ℝ (Mplus l) (seg Xminus Xplus l t) U)
        (seg Xminus Xplus l t)) ∧
      Ops.hyperUpdate (σ l) (Xplus l) (Mplus l (Xplus l)) (cplus l (Xplus l))
          (βplus l (Xplus l)) -
        Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l)) (cplus l (Xminus l))
          (βplus l (Xminus l)) =
        secantOperator P (Xplus l - Xminus l) + secantOperator Q (Xplus l - Xminus l) := by
    intro l
    obtain ⟨P, Q, hP, hQ, hPc, hQc, heq⟩ := hyperUpdate_secant (σ l) (Mplus l) (cplus l)
      (βplus l) (hMplus l) (hcplus l) (hβplus l) (Xminus l) (Xplus l - Xminus l)
    refine ⟨P, Q, hP, hQ, hPc, hQc, ?_⟩
    simpa [sub_add_cancel] using heq
  choose P Q hP hQ hPc hQc hsec using hsec
  let A : ℕ → (Fin n → Fin d → ℝ) →ₗ[ℝ] (Fin n → Fin d → ℝ) :=
    fun l => secantOperator (P l)
  let B : ℕ → (Fin n → Fin d → ℝ) →ₗ[ℝ] (Fin n → Fin d → ℝ) :=
    fun l => secantOperator (Q l)
  have hstep : ∀ l, Xplus (l + 1) - Xminus (l + 1) =
      (A l + B l) (Xplus l - Xminus l) +
      (Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l)) (cplus l (Xminus l))
          (βplus l (Xminus l)) -
        Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l)) (cminus l (Xminus l))
          (βminus l (Xminus l))) := by
    intro l
    rw [hplus, hminus]
    have hs := hsec l
    simp only [LinearMap.add_apply]
    calc
    _ = (Ops.hyperUpdate (σ l) (Xplus l) (Mplus l (Xplus l)) (cplus l (Xplus l))
          (βplus l (Xplus l)) -
        Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l)) (cplus l (Xminus l))
          (βplus l (Xminus l))) +
        (Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l)) (cplus l (Xminus l))
          (βplus l (Xminus l)) -
        Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l)) (cminus l (Xminus l))
          (βminus l (Xminus l))) := by abel
    _ = _ := by
      rw [hs]
      rfl
  refine ⟨P, Q, fun l => ⟨hP l, hQ l⟩, hPc, hQc, ?_, ?_⟩
  · simpa [A, B] using stack_difference_recurrence Xplus Xminus A B _ hstep L
  · simpa [A, B] using stack_difference_eq_coeff_sum Xplus Xminus A B _ hstep L

end TensorEngine.HyperFeedback
