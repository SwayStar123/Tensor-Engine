/- Stability of programs under mean-square input perturbations with bad events in a rate ideal I: the operator norm of
   every matrix is ≤ 8 off an event in I (`opNorm_I`, from the exponential tail `opNorm_bad_le`), domination off such
   an event (`CvI.of_dom`), and the induction over instructions (`gvars_msClose_I`), the I-version of
   `Stab.gvars_msApprox` at θ = 0. The in-probability `Stab.gvars_msClose'` is the instance I = `ProbRate`
   (`msToZero_iff_cvI`). -/
import Mathlib.Analysis.SpecificLimits.Normed
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.Programs.Stability.Perturb

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx matsLaw blk)
open Programs.GenX (InMap gvarsT xin)
open Programs.Stab (OpNormLe MsToZero ms ms_nonneg ms_op_sub_le gvars_col opNorm_bad_le eighty_one_exp_lt_one)

variable {I : (ℕ → ℝ≥0∞) → Prop}

/-- Every matrix of the family, scaled by 1/√n, has operator norm ≤ 8 off events whose probabilities lie in I. -/
lemma opNorm_I (hI : RateIdeal I) {M : ℕ} (w : Fin M) :
    I fun n => matsLaw M n {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 8} := by
  have hr : |81 * Real.exp (-8)| < 1 := by
    rw [abs_of_nonneg (by positivity)]
    exact eighty_one_exp_lt_one
  obtain ⟨C, hC⟩ := (tendsto_pow_const_mul_const_pow_of_abs_lt_one 2 hr).bddAbove_range
  refine hI.ofReal_inv_sq (C := C) (fun n => prob_le_one) fun n hn => ?_
  refine (opNorm_bad_le M w n).trans (ENNReal.ofReal_le_ofReal ?_)
  rw [le_div_iff₀ (by positivity)]
  have := hC ⟨n, rfl⟩
  linarith

/-- A sequence dominated by one that tends to 0 with rate I, off an event in I, tends to 0 with rate I. -/
lemma CvI.of_dom (hI : RateIdeal I) {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {B : ∀ n, Set (Ω n)} {X Y : ∀ n, Ω n → ℝ}
    (hB : I fun n => μ n (B n)) (hY : CvI I μ Y 0) (h : ∀ n ω, ω ∉ B n → |X n ω| ≤ Y n ω) : CvI I μ X 0 := by
  intro ε hε
  refine hI.of_le (fun n => prob_le_one) (fun n => (measure_mono fun ω hω => ?_).trans (measure_union_le _ _))
    (hI.add hB (hY ε hε))
  by_cases hωB : ω ∈ B n
  · exact Or.inl hωB
  · refine Or.inr ?_
    have h1 := h n ω hωB
    simp only [Set.mem_ofPred_eq, sub_zero] at hω ⊢
    exact hω.trans (h1.trans (le_abs_self _))

/-- `MsToZero` is `CvI ProbRate` of the mean squares. -/
lemma msToZero_iff_cvI {M : ℕ} {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} :
    MsToZero V ↔ CvI ProbRate (fun n => matsLaw M n) (fun n Ws => ms (V n Ws)) 0 := by
  refine forall₂_congr fun ε hε => ?_
  simp only [sub_zero, abs_of_nonneg (ms_nonneg _)]
  rfl

section Program

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : InMap)

/-- One instruction: inputs close in mean square (rate I) give the G-var close in mean square (rate I), since
    ms(g − g') ≤ 64 ms(x − x') off the operator-norm event. -/
lemma gvar_step_I (hI : RateIdeal I) {K k : ℕ} (hk : k < K)
    (hx : CvI I (fun n => matsLaw M n)
      (fun n Ws => ms (xin X (gvarsT mat tr X n k Ws) k - xin X' (gvarsT mat tr X' n k Ws) k)) 0) :
    CvI I (fun n => matsLaw M n)
      (fun n Ws => ms fun i => gvarsT mat tr X n K Ws i ⟨k, hk⟩ - gvarsT mat tr X' n K Ws i ⟨k, hk⟩) 0 := by
  have key : ∀ n (Ws : Idx M n → ℝ), OpNormLe (fun i j => blk Ws (mat k) i j / Real.sqrt n) 8 →
      ms (fun i => gvarsT mat tr X n K Ws i ⟨k, hk⟩ - gvarsT mat tr X' n K Ws i ⟨k, hk⟩)
        ≤ 8 ^ 2 * ms (xin X (gvarsT mat tr X n k Ws) k - xin X' (gvarsT mat tr X' n k Ws) k) := by
    intro n Ws hW
    simp only [gvars_col mat tr X Ws hk, gvars_col mat tr X' Ws hk]
    exact ms_op_sub_le (tr k) _ _ _ hW
  intro ε hε
  refine hI.of_le (fun n => prob_le_one) (fun n => (measure_mono fun Ws hw => ?_).trans (measure_union_le _ _))
    (hI.add (opNorm_I hI (mat k)) (hx (ε / 8 ^ 2) (by positivity)))
  by_cases hW : OpNormLe (fun i j => blk Ws (mat k) i j / Real.sqrt n) 8
  · refine Or.inr ?_
    have h1 := key n Ws hW
    simp only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg (ms_nonneg _)] at hw ⊢
    rw [div_le_iff₀ (by positivity)]
    linarith
  · exact Or.inl hW

/-- **Program stability with bad events in I**: if the input of every instruction k is close in mean square (rate I)
    whenever the earlier G-vars are, then every G-var difference is close in mean square (rate I). -/
theorem gvars_msClose_I (hI : RateIdeal I) (K : ℕ)
    (hin : ∀ k < K, (∀ s : Fin K, (s : ℕ) < k → CvI I (fun n => matsLaw M n) (fun n Ws =>
          ms fun i => gvarsT mat tr X n K Ws i s - gvarsT mat tr X' n K Ws i s) 0) →
        CvI I (fun n => matsLaw M n) (fun n Ws =>
          ms (xin X (gvarsT mat tr X n k Ws) k - xin X' (gvarsT mat tr X' n k Ws) k)) 0) :
    ∀ s : Fin K, CvI I (fun n => matsLaw M n) (fun n Ws =>
      ms fun i => gvarsT mat tr X n K Ws i s - gvarsT mat tr X' n K Ws i s) 0 := by
  have : ∀ k, ∀ s : Fin K, (s : ℕ) < k → CvI I (fun n => matsLaw M n) (fun n Ws =>
      ms fun i => gvarsT mat tr X n K Ws i s - gvarsT mat tr X' n K Ws i s) 0 := by
    intro k
    induction k with
    | zero => exact fun s hs => absurd hs (Nat.not_lt_zero _)
    | succ k ih =>
        intro s hs
        rcases (Nat.lt_succ_iff.1 hs).lt_or_eq with hlt | heq
        · exact ih s hlt
        · obtain ⟨s, hsK⟩ := s
          simp only at heq
          subst heq
          exact gvar_step_I mat tr X X' hI hsK (hin s hsK ih)
  exact fun s => this (s + 1) s (Nat.lt_succ_self _)

end Program

end TensorEngine.ProgramsAS
