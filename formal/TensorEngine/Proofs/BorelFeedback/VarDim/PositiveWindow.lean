import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveEventGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.FamilyGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowTransfer
import TensorEngine.Proofs.BorelFeedback.VarDim.ConditionalWindowKernel

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable (P : Program C M L) (v : Convention) (p : Scales) (F : Filter (PosProfile C))

/-- The fixed profile case has no varying initial seed. -/
abbrev PositiveWindow (q : StagePolicy L) (k : ℕ) :=
  FamilyPositiveWindow (WindowFamily.fixed (L := L) F) P v p q k

/-- Active-window leverage bound uses the fourth moment of the unpadded rows, not the outer width. -/
lemma leverage_active_window {n d r : ℕ} (hr : 0 < r) (_hrn : r ≤ n)
    (U : Matrix (Fin n) (Fin d) ℝ) (hU : ∀ i, r ≤ i.val → ∀ j, U i j = 0)
    (D : Matrix (Fin d) (Fin d) ℝ) (_hD : D = (1 / (r : ℝ)) • (Uᵀ * U))
    {H B : ℝ} (hH : 0 ≤ H) (hB : 0 ≤ B)
    (hi : ∀ x : Row d, dotProduct x (D⁻¹ *ᵥ x) ≤ 2 * H * ∑ j, x j ^ 2)
    (hm : winAvg r (fun i => (∑ j, U i j ^ 2) ^ 2) ≤ B) :
    ∀ i, ((1 / (r : ℝ)) • (U * D⁻¹ * Uᵀ)) i i ≤ 2 * H * √B / √(r : ℝ) := by
  intro i
  let t (j : Fin n) : ℝ := ∑ k, U j k ^ 2
  have hR : (0 : ℝ) < r := Nat.cast_pos.2 hr
  have hrow : t i ≤ √(r : ℝ) * √B := by
    by_cases hi' : i.val < r
    · have hs : t i ^ 2 ≤ ∑ j : Fin n, if j.val < r then t j ^ 2 else 0 := by
        calc
          _ = (if i.val < r then t i ^ 2 else 0) := (if_pos hi').symm
          _ ≤ _ := Finset.single_le_sum (f := fun j : Fin n => if j.val < r then t j ^ 2 else 0)
            (fun j _ => by split_ifs <;> positivity) (Finset.mem_univ i)
      have hsum : (∑ j : Fin n, if j.val < r then t j ^ 2 else 0) ≤ (r : ℝ) * B := by
        change (r : ℝ)⁻¹ * (∑ j : Fin n, if j.val < r then t j ^ 2 else 0) ≤ B at hm
        exact (inv_mul_le_iff₀ hR).1 hm
      rw [← Real.sqrt_mul hR.le]
      exact (Real.le_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _) (mul_nonneg hR.le hB)).2
        (hs.trans hsum)
    · have hz : t i = 0 := by simp [t,hU i (le_of_not_gt hi')]
      rw [hz]
      positivity
  have hdiag : (U * D⁻¹ * Uᵀ) i i = dotProduct (U i) (D⁻¹ *ᵥ (U i)) := by
    rw [Matrix.mul_assoc]
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.mulVec, dotProduct]
  change (1 / (r : ℝ)) * (U * D⁻¹ * Uᵀ) i i ≤ _
  rw [hdiag]
  calc
    _ ≤ (1 / (r : ℝ)) * (2 * H * t i) := mul_le_mul_of_nonneg_left (hi _) (by positivity)
    _ ≤ (1 / (r : ℝ)) * (2 * H * (√(r : ℝ) * √B)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hrow (by positivity)) (by positivity)
    _ = 2 * H * √B / √(r : ℝ) := by
      have hs : 0 < √(r : ℝ) := Real.sqrt_pos.2 hR
      field_simp
      <;> ring_nf
      <;> simp [Real.sq_sqrt hR.le, mul_assoc, mul_comm, mul_left_comm]

variable {P v p F} {q : StagePolicy L}

/-- Seed limits and active leverage yield the structural event. -/
lemma positive_window_event (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (S : WindowSupport P v p F q k)
    (hS : Reconstruction P v p F q S) (hb : SeedRates P v p F q k) :
    ∃ T : PositiveWindow P v p F q k, ∀ n, T.event n ⊆ S.good n :=
  family_positive_window_event_of_seeds fixed_window_rate_algebra fixed_lifts_profile_rates h hl hk hp S hS hb

/-- Moment cutoff for projected innovation concentration on an active window. -/
lemma positive_window_moments (h : Valid P p q K) (hl : ActiveLimits P v p F K) (hk : k < K) (hp : 0 < P.pivot p k)
    (hs : Invariant P v p F q k) (hb : SeedRates P v p F q k) (T : PositiveWindow P v p F q k)
    {g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ}
    (hm : Measurable g) (hg : PolyBounded g) (s : ℕ) :
    ∃ H : ℝ, ∃ B : ∀ n : PosProfile C, Set (Fin (Width n) → Row k),
      (∀ n, MeasurableSet (B n) ∧ B n ⊆ T.event n) ∧ resRate F (fun n => T.event n \ B n) ∧
      ∀ n E, E ∈ B n →
        (∀ i, MemLp (windowConditionalTest (D := WindowFamily.fixed (L := L) F) (P := P) (p := p) (v := v) (P.outputClass k) g n E i)
          (4*s+4 : ℕ) (gaussianReal 0 1)) ∧
        winAvg (n.1 (P.outputClass k)) (fun i => ∫ z,
          |windowConditionalTest (D := WindowFamily.fixed (L := L) F) (P := P) (p := p) (v := v) (P.outputClass k) g n E i z| ^ (4*s+4)
          ∂gaussianReal 0 1) ≤ H := by
  sorry

/-- Six-term smoothing transfer of the conditional mean, using the class-masked oscillation bounds. -/
lemma positive_window_bias (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (hs : Invariant P v p F q k) (hb : SeedRates P v p F q k)
    (T : PositiveWindow P v p F q k)
    {g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ}
    (hm : Measurable g) (hg : PolyBounded g) :
    ∀ ε > (0 : ℝ), resRate F fun n => T.event n ∩ {E |
      ε ≤ |windowConditionalMean (D := WindowFamily.fixed (L := L) F) (P := P) (p := p) (v := v) (P.outputClass k) g n E -
          ∫ u, g u ∂classPosLaw P p (k+1) (P.outputClass k)|} := by
  sorry

/-- Tail assembly for the projected innovation and the off-output class, which ignores the new coordinate. -/
lemma positive_window_reduced (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (hs : Invariant P v p F q k) (hb : SeedRates P v p F q k)
    (T : PositiveWindow P v p F q k) : ReducedRates P v p F q (k+1) := by
  sorry

end TensorEngine.BorelFeedback.VarDim
