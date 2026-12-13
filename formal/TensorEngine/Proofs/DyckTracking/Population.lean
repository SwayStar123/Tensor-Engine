/- P479 Lemma 2: induction on the executed prefix, at the exact moving Convention II parameters. -/
import TensorEngine.Proofs.DyckTracking.Bounds

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}

def BoundedStep (U : Usage C M) (K : ℕ) (R : ℝ) (k : ℕ) :=
  ∃ V d l S, Transition (laws U K R k) (laws U K R (k+1)) V d l S
    (fun i => transfer U i.val k) (fun i => meanAt U i.val k) (fun i => √(pivot U i.val k))

/-- Population invariants, indexed by the prefix length rather than separately chosen boxes of ratios. -/
structure Population (U : Usage C M) (K : ℕ) (R : ℝ) (k : ℕ) : Prop where
  regular : RegularLaws (laws U K R k)
  cancel : Cancellation U (fun i : Region U K R => i.val) (laws U K R k)
  pivots : ∀ j < k, PivotBounds U K R j
  steins : ∀ j < k, ∀ t, U.Opp t j → SteinBound U K R j t
  steps : ∀ j < k, BoundedStep U K R j

variable (h : Admissible U K) (hR : 0 ≤ R)
include h hR

private lemma bounded_step (hk : k < K) (hq : PivotBounds U K R k)
    (hd : ∀ t, U.Opp t k → SteinBound U K R k t) : BoundedStep U K R k := by
  have H : ∃ V d, 1 ≤ d ∧ ∀ i : Region U K R,
      Osc V d (transfer U i.val k) (meanAt U i.val k) := by
    rcases (U.partners k).eq_empty_or_nonempty with he | ⟨t,ht⟩
    · refine ⟨0,1,le_rfl,fun i => ?_⟩
      rw [h.first_mean i.val hk he]
      exact ⟨measurable_const, le_rfl, fun j => by simp [transfer, he], fun u => by simp, fun _ _ _ _ _ => by simp⟩
    · exact return_osc h hk (U.mem_partners.mp ht) (hd t (U.mem_partners.mp ht)) hR
  obtain ⟨V,d,hn,ho⟩ := H
  obtain ⟨l,S,hl,_,hs,hb⟩ := hq
  have hzero (i : Region U K R) (hi : pivot U i.val k = 0) : meanAt U i.val k = 0 := by
    rcases (U.partners k).eq_empty_or_nonempty with he | ⟨t,ht⟩
    · exact h.first_mean i.val hk he
    · have ht' := U.mem_partners.mp ht
      funext u
      rw [h.return_mean i.val hk ht', zero_stein h hk ht' i.val hi, zero_mul]
      rfl
  refine ⟨V,d,√l,√S, fun i => ⟨ho i,hn,sqrt_pos.mpr hl,sqrt_le_sqrt (hs i),?_⟩, ?_, ?_, ?_⟩
  · exact hb.imp (fun hp => sqrt_le_sqrt (hp i)) fun hz => ⟨by rw [hz i,sqrt_zero], hzero i (hz i)⟩
  · exact hb.imp (fun hp i => sqrt_pos.mpr (hl.trans_le (hp i))) fun hz i => by rw [hz i,sqrt_zero]
  · intro i
    exact population_step_law (P := U.skeleton) (p := moving U i.val)
  · exact fun i => polynomial_population h.borel (h.growth i.val) hk

/-- Population cancellation, nondegeneracy and relative coefficient bounds, including the null-pivot branch. -/
theorem dyck_population (hk : k ≤ K) : Population U K R k := by
  induction k with
  | zero =>
    have he (i : Region U K R) : laws U K R 0 i = Measure.dirac Fin.elim0 := rfl
    refine ⟨⟨fun i => polynomial_population h.borel (h.growth i.val) (Nat.zero_le K), ?_, ?_⟩, ?_,
      fun _ hj => (Nat.not_lt_zero _ hj).elim, fun _ hj => (Nat.not_lt_zero _ hj).elim,
      fun _ hj => (Nat.not_lt_zero _ hj).elim⟩
    · intro p
      refine ⟨1,zero_le_one,fun i => ?_⟩
      rw [he, integral_dirac, Subsingleton.elim (Fin.elim0 : Row 0) 0]
      rw [norm_zero, add_zero, one_pow]
    · rintro f _ _ _ ⟨i,hi⟩
      exact ⟨_,hi,fun j => by rw [he i, he j]⟩
    · exact fun _ => ⟨0,le_rfl,fun _ _ ht => (Nat.not_lt_zero _ ht).elim⟩
  | succ k ih =>
    have H := ih (Nat.le_of_succ_le hk)
    have hq := pivot_bounds h hk H.regular
    have hd (t) (ht : U.Opp t k) := relative_bound h hk ht H.cancel (H.pivots t ht.1)
    have hs := bounded_step h hR hk hq hd
    obtain ⟨_,_,_,_,ht⟩ := id hs
    have hp : ∀ i : Region U K R, IsProbabilityMeasure (laws U K R k i) :=
      fun i => population_probability h.borel (Nat.le_of_succ_le hk)
    refine ⟨ht.regular H.regular, cancel_step ht H.regular H.cancel (fun he i => h.first_mean i.val hk he),
      fun j hj => ?_, fun j hj => ?_, fun j hj => ?_⟩
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.pivots j hj, hq]
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.steins j hj, hd]
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      exacts [H.steps j hj, hs]

end TensorEngine.DyckTracking
