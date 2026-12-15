/- P479 Lemma 2: induction on the executed prefix, at the exact moving Convention II parameters, with constants
   polynomial in the size of each profile, and Lemma 2(3), the conditional expectation specified by its pairing with
   every polynomially bounded prefix test. -/
import TensorEngine.Proofs.DyckTracking.Bounds
import TensorEngine.Proofs.DyckTracking.Size

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {U : Usage C M 0}
  {N : ι → PosProfile C} {ρ : ι → ℝ}

/-- One Gaussian step whose channel constants are controlled by the size: the parametrised step with no parameters. -/
abbrev BoundedStep (U : Usage C M 0) (N : ι → PosProfile C) (ρ : ι → ℝ) (k : ℕ) : Prop :=
  PStep U ρ (popW U N) (popLaws U N) (popMean U N) (popStd U N) k

/-- Population invariants, indexed by the prefix length. -/
structure Population (U : Usage C M 0) (N : ι → PosProfile C) (ρ : ι → ℝ) (k : ℕ) : Prop where
  regular : RegularLaws ρ (lawsAt U N k)
  cancel : PCancellation U ρ (popW U N) (popLaws U N) k
  pivots : ∀ j < k, PivotBounds U N ρ j
  steins : ∀ j < k, ∀ t, U.Opp t j → SteinBound U N ρ j t
  steps : ∀ j < k, BoundedStep U N ρ j

/-- The inverse square root of the pivot floor is controlled by the size. -/
lemma ctl_inv_sqrt_pivotFloor {k : ℕ} (h1 : ∀ i, 1 ≤ ρ i) (hρ : ∀ i, size U k (N i) ≤ ρ i) :
    Ctl ρ fun i => (√(pivotFloor U k (N i)))⁻¹ :=
  (Ctl.size ρ fun i => zero_le_one.trans (h1 i)).mono fun i => by
    rw [abs_of_nonneg (inv_nonneg.mpr (sqrt_nonneg _)), abs_of_nonneg (zero_le_one.trans (h1 i))]
    exact inv_sqrt_pivotFloor_le_size.trans (hρ i)

variable (h : Admissible U K)
include h

/-- A dead gate has zero conditional mean. -/
lemma Admissible.meanAt_zero (hk : k < K) (n : PosProfile C) (hn : pivot U n k = 0) : meanAt U n k = 0 := by
  rcases (U.partners k).eq_empty_or_nonempty with he | ⟨t,ht⟩
  · exact h.first_mean n hk he
  · have ht' := U.mem_partners.mp ht
    funext u
    rw [h.return_mean n hk ht', zero_stein h hk ht' n hn, zero_mul]
    rfl

private lemma bounded_step (hk : k < K) (h1 : ∀ i, 1 ≤ ρ i) (hρ : ∀ i, size U (k+1) (N i) ≤ ρ i)
    (hq : PivotBounds U N ρ k) (hd : ∀ t, U.Opp t k → SteinBound U N ρ k t) :
    BoundedStep U N ρ k := by
  have H : ∃ (d : ℕ) (V : ι → ℝ), 1 ≤ d ∧ Ctl ρ V ∧
      ∀ i, Osc (V i) d (transfer U (N i) k) (meanAt U (N i) k) := by
    rcases (U.partners k).eq_empty_or_nonempty with he | ⟨t,ht⟩
    · refine ⟨1, fun _ => 0, le_rfl, Ctl.const ρ 0, fun i => ?_⟩
      rw [h.first_mean (N i) hk he]
      exact ⟨measurable_const, le_rfl, fun j => by simp [transfer, transferWith, he], fun u => by simp,
        fun _ _ _ _ _ => by simp⟩
    · have ht' := U.mem_partners.mp ht
      exact return_osc h hk ht' h1 (fun i => (refocusSum_le_size (Nat.lt_succ_self k) ht'.1).trans (hρ i))
        (hd t ht')
  obtain ⟨d,V,hd1,hV,ho⟩ := H
  obtain ⟨hz,hpc⟩ := hq
  have hp0 (i) : 0 ≤ pivot U (N i) k := by
    rw [h.pivot_eq (N i) hk]
    exact integral_nonneg fun _ => sq_nonneg _
  have hS := Ctl.sqrt h1 hpc fun i => hp0 i
  have hl := ctl_inv_sqrt_pivotFloor (U := U) (k := k+1) h1 hρ
  refine ⟨d, V, fun i => √(pivotFloor U (k+1) (N i)), fun i => √(pivot U (N i) k), hV, hS, hl,
    fun he i u a x => by simp [popMean, congrFun (h.first_mean (N i) hk he) u],
    ⟨fun i => (ho i).toPOsc fun _ => rfl, hd1, fun i => sqrt_pos.mpr pivotFloor_pos, fun i => sqrt_nonneg _,
      ?_, fun i x _ => population_step_law (P := U.skeleton) (p := moving U (N i)),
      fun i x _ => polynomial_population h.borel (h.growth (N i)) hk⟩⟩
  exact hz.symm.imp (fun hp i => ⟨sqrt_pos.mpr pivotFloor_pos, fun _ _ _ => (abs_of_nonneg (sqrt_nonneg _)).le,
      fun _ _ => sqrt_le_sqrt (pivotFloor_le_pivot (Nat.lt_succ_self k) (hp i)), trivial, fun _ => measurable_const⟩)
    fun hp => ⟨fun i u a x => by simp [popMean, h.meanAt_zero hk (N i) (hp i)], fun i a x => by simp [popStd, hp i]⟩

/-- Population cancellation, nondegeneracy and relative coefficient bounds, including the null-pivot branch. -/
theorem dyck_population (hk : k ≤ K) (hρ : ∀ i, size U k (N i) ≤ ρ i) : Population U N ρ k := by
  induction k with
  | zero =>
    have he (i : ι) : lawsAt U N 0 i = Measure.dirac Fin.elim0 := rfl
    refine ⟨⟨fun i => polynomial_population h.borel (h.growth (N i)) (Nat.zero_le K), fun p => ?_,
      fun i j => by rw [he i, he j]⟩, fun _ => ⟨0, 0, le_rfl, fun _ ht => (Nat.not_lt_zero _ ht).elim⟩,
      fun _ hj => (Nat.not_lt_zero _ hj).elim, fun _ hj => (Nat.not_lt_zero _ hj).elim,
      fun _ hj => (Nat.not_lt_zero _ hj).elim⟩
    refine ⟨1,0,zero_le_one,fun i => ?_⟩
    beta_reduce
    rw [he, integral_dirac, Subsingleton.elim (Fin.elim0 : Row 0) 0,
      norm_zero, add_zero, one_pow]
    simp
  | succ k ih =>
    have h1 i : 1 ≤ ρ i := one_le_size.trans (hρ i)
    have H := ih (Nat.le_of_succ_le hk) (fun i => (size_mono (Nat.le_succ k)).trans (hρ i))
    have hq := pivot_bounds h hk H.regular
    have hd (t) (ht : U.Opp t k) := relative_bound h hk ht h1 H.cancel fun i hp =>
      (one_le_size_mul_pivot (ht.1.trans (Nat.lt_succ_self k)) hp).trans
        (mul_le_mul_of_nonneg_right (hρ i) hp.le)
    have hs := bounded_step h hk h1 hρ hq hd
    have hsteps : ∀ j < k + 1, BoundedStep U N ρ j := fun j hj => by
      rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.steps j hj, hs]
    have hp : ∀ j ≤ k + 1, ∀ i (x : Param 0), inside x → IsProbabilityMeasure (popLaws U N j i x) :=
      fun j hj i _ _ => population_probability h.borel (hj.trans hk)
    obtain ⟨d,V,l,S,hV,hS,hl,-,ht⟩ := id hs
    have hp' : ∀ i, IsProbabilityMeasure (lawsAt U N k i) :=
      fun i => population_probability h.borel (Nat.le_of_succ_le hk)
    refine ⟨ht.regular inside_zero h1 hV hS H.regular, pcancellation h1 hsteps hp (fun _ _ => rfl),
      fun j hj => ?_, fun j hj => ?_, hsteps⟩
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.pivots j hj, hq]
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.steins j hj, hd]

omit h in
variable (U N ρ) in
/-- Backward on the whole prefix down to coordinate `t`, with oscillation at `t` bounded by the path budget. -/
abbrev Backward (k t : ℕ) (ht : t < k) : Prop := PBackward ρ (popW U N) (popLaws U N) k (t+1) ht

/-- Iterating the transition estimate costs exactly the read-path weights. -/
theorem dyck_backward (hk : k ≤ K) (ht : t < k) (hρ : ∀ i, size U k (N i) ≤ ρ i) :
    Backward U N ρ k t ht :=
  pbackward (fun i => one_le_size.trans (hρ i)) ht (fun _ hj => (dyck_population h hk hρ).steps _ hj)
    fun _ hj _ _ _ => population_probability h.borel (hj.trans hk)

end TensorEngine.DyckTracking
