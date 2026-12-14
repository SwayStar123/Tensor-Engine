/- P479 Lemma 2: induction on the executed prefix, at the exact moving Convention II parameters, with constants
   polynomial in the size of each profile. -/
import TensorEngine.Proofs.DyckTracking.Bounds

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {U : Usage C M}
  {N : ι → PosProfile C} {ρ : ι → ℝ}

/-- One Gaussian step whose channel constants are controlled by the size. -/
def BoundedStep (U : Usage C M) (N : ι → PosProfile C) (ρ : ι → ℝ) (k : ℕ) : Prop :=
  ∃ (d : ℕ) (V l S : ι → ℝ), Ctl ρ V ∧ Ctl ρ S ∧ (Ctl ρ fun i => (l i)⁻¹) ∧
    Transition (lawsAt U N k) (lawsAt U N (k+1)) d V l S (fun i => transfer U (N i) k)
      (fun i => meanAt U (N i) k) (fun i => √(pivot U (N i) k))

/-- Population invariants, indexed by the prefix length. -/
structure Population (U : Usage C M) (N : ι → PosProfile C) (ρ : ι → ℝ) (k : ℕ) : Prop where
  regular : RegularLaws ρ (lawsAt U N k)
  cancel : Cancellation U N ρ (lawsAt U N k)
  pivots : ∀ j < k, PivotBounds U N ρ j
  steins : ∀ j < k, ∀ t, U.Opp t j → SteinBound U N ρ j t
  steps : ∀ j < k, BoundedStep U N ρ j

variable (h : Admissible U K)
include h

private lemma bounded_step (hk : k < K) (h1 : ∀ i, 1 ≤ ρ i) (hρ : ∀ i, size U (k+1) (N i) ≤ ρ i)
    (hq : PivotBounds U N ρ k) (hd : ∀ t, U.Opp t k → SteinBound U N ρ k t) :
    BoundedStep U N ρ k := by
  have H : ∃ (d : ℕ) (V : ι → ℝ), 1 ≤ d ∧ Ctl ρ V ∧
      ∀ i, Osc (V i) d (transfer U (N i) k) (meanAt U (N i) k) := by
    rcases (U.partners k).eq_empty_or_nonempty with he | ⟨t,ht⟩
    · refine ⟨1, fun _ => 0, le_rfl, Ctl.const ρ 0, fun i => ?_⟩
      rw [h.first_mean (N i) hk he]
      exact ⟨measurable_const, le_rfl, fun j => by simp [transfer, he], fun u => by simp,
        fun _ _ _ _ _ => by simp⟩
    · have ht' := U.mem_partners.mp ht
      exact return_osc h hk ht' h1 (fun i => (refocusSum_le_size (Nat.lt_succ_self k) ht'.1).trans (hρ i))
        (hd t ht')
  obtain ⟨d,V,hd1,hV,ho⟩ := H
  obtain ⟨hz,hpc⟩ := hq
  have hp0 (i) : 0 ≤ pivot U (N i) k := by
    rw [h.pivot_eq (N i) hk]
    exact integral_nonneg fun _ => sq_nonneg _
  have hzero (i) (hi : pivot U (N i) k = 0) : meanAt U (N i) k = 0 := by
    rcases (U.partners k).eq_empty_or_nonempty with he | ⟨t,ht⟩
    · exact h.first_mean (N i) hk he
    · have ht' := U.mem_partners.mp ht
      funext u
      rw [h.return_mean (N i) hk ht', zero_stein h hk ht' (N i) hi, zero_mul]
      rfl
  have hS : Ctl ρ fun i => √(pivot U (N i) k) := ((Ctl.const ρ 1).add h1 hpc).mono fun i => by
    have := hp0 i
    rw [abs_of_nonneg (sqrt_nonneg _), abs_of_nonneg (by positivity)]
    nlinarith [sq_sqrt this, sq_nonneg (√(pivot U (N i) k) - 1)]
  have hl : Ctl ρ fun i => (√(pivotFloor U (k+1) (N i)))⁻¹ := (Ctl.size ρ fun i => zero_le_one.trans (h1 i)).mono
    fun i => by
      rw [abs_of_nonneg (inv_nonneg.mpr (sqrt_nonneg _)), abs_of_nonneg (zero_le_one.trans (h1 i))]
      exact inv_sqrt_pivotFloor_le_size.trans (hρ i)
  refine ⟨d, V, fun i => √(pivotFloor U (k+1) (N i)), fun i => √(pivot U (N i) k), hV, hS, hl,
    ⟨fun i => ⟨ho i, hd1, sqrt_pos.mpr pivotFloor_pos, le_rfl, ?_⟩, ?_, ?_, ?_⟩⟩
  · exact hz.symm.elim (fun hp => .inl (sqrt_le_sqrt (pivotFloor_le_pivot (Nat.lt_succ_self k) (hp i))))
      fun hp => .inr ⟨by rw [hp i, sqrt_zero], hzero i (hp i)⟩
  · exact hz.symm.imp (fun hp i => sqrt_pos.mpr (hp i)) fun hp i => by rw [hp i, sqrt_zero]
  · exact fun i => population_step_law (P := U.skeleton) (p := moving U (N i))
  · exact fun i => polynomial_population h.borel (h.growth (N i)) hk

/-- Population cancellation, nondegeneracy and relative coefficient bounds, including the null-pivot branch. -/
theorem dyck_population (hk : k ≤ K) (hρ : ∀ i, size U k (N i) ≤ ρ i) : Population U N ρ k := by
  induction k with
  | zero =>
    have he (i : ι) : lawsAt U N 0 i = Measure.dirac Fin.elim0 := rfl
    refine ⟨⟨fun i => polynomial_population h.borel (h.growth (N i)) (Nat.zero_le K), fun p => ?_,
      fun i j => by rw [he i, he j]⟩, ?_,
      fun _ hj => (Nat.not_lt_zero _ hj).elim, fun _ hj => (Nat.not_lt_zero _ hj).elim,
      fun _ hj => (Nat.not_lt_zero _ hj).elim⟩
    · refine ⟨1,0,zero_le_one,fun i => ?_⟩
      beta_reduce
      rw [he, integral_dirac, Subsingleton.elim (Fin.elim0 : Row 0) 0,
        norm_zero, add_zero, one_pow]
      simp
    · exact fun _ => ⟨0,0,le_rfl,fun _ _ ht => (Nat.not_lt_zero _ ht).elim⟩
  | succ k ih =>
    have h1 i : 1 ≤ ρ i := one_le_size.trans (hρ i)
    have H := ih (Nat.le_of_succ_le hk) (fun i => (size_mono (Nat.le_succ k)).trans (hρ i))
    have hq := pivot_bounds h hk H.regular
    have hd (t) (ht : U.Opp t k) := relative_bound h hk ht h1 H.cancel fun i hp =>
      (one_le_size_mul_pivot (ht.1.trans (Nat.lt_succ_self k)) hp).trans
        (mul_le_mul_of_nonneg_right (hρ i) hp.le)
    have hs := bounded_step h hk h1 hρ hq hd
    obtain ⟨d,V,l,S,hV,hS,hl,ht⟩ := id hs
    have hp : ∀ i, IsProbabilityMeasure (lawsAt U N k i) :=
      fun i => population_probability h.borel (Nat.le_of_succ_le hk)
    refine ⟨ht.regular h1 hV hS H.regular, cancel_step ht h1 hV hS hl H.regular H.cancel
      (fun he i => h.first_mean (N i) hk he), fun j hj => ?_, fun j hj => ?_, fun j hj => ?_⟩
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.pivots j hj, hq]
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.steins j hj, hd]
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.steps j hj, hs]

end TensorEngine.DyckTracking
