-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.LocalLip

open MeasureTheory Filter Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- One-sided Lipschitzness in the scalar argument at its center, not on pairs in its neighborhood. -/
def LipschitzAtCenter {k l : ℕ} (f : Kernel k l) (θ₀ : Row l) : Prop :=
  ∃ ρ > 0, ∃ C ≥ 0, ∀ u θ, ‖θ - θ₀‖ ≤ ρ → |f (u, θ) - f (u, θ₀)| ≤ C * ‖θ - θ₀‖

/-- T2-G's nine-query program, parameterized by the Cantor code, decoder and tent family. -/
def codedProgram (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ) :
    Program 7 9 3 where
  mat := fun k => if h : k < 6 then ⟨k, by omega⟩ else 6
  tr := fun k => k == 8
  stage := fun l => if l = 0 then 1 else 8
  ordered := by
    intro a b hab
    by_cases ha : a = 0
    · subst a
      by_cases hb : b = 0 <;> simp [hb]
    · have hb : b ≠ 0 := by omega
      simp [ha, hb]
  terminal := by
    intro l _
    by_cases hl : l = 0 <;> simp [hl]
  φ := fun k (u, θ) =>
    if k < 7 then 1 else if k = 7 then 1 + max 0 ((eg θ 0) ^ 2 - |eg u 6|)
    else tent (fun i => eg u (i.val + 1)) (eg θ 2)
  scalar := fun l =>
    if l = 0 then .inl fun (u, _) => eg u 0
    else if l = 1 then .inl fun (u, θ) => eg θ 0 * code (fun i => eg u (i.val + 1))
    else .inr fun θ => decode (eg θ 0) (eg θ 1)

/-- Gate and scalar regularity kept by T2-G. -/
def CodedRegular (P : Program 7 9 3) : Prop :=
      (∀ k < 9, Continuous (P.φ k) ∧
        (∀ u v θ, |P.φ k (u, θ) - P.φ k (v, θ)| ≤ 2 * ‖u - v‖) ∧
        LipschitzAtCenter (P.φ k) (fun l => P.star k l) ∧
        Growth 0 (P.φ k) (fun l => P.star k l)) ∧
      P.scalarCont (fun l => if l = 0 then 1 else 0) ∧ P.scalarCv Rate.FastRate 9

/-- The decoder aligns the transpose query with the single-spike direction. -/
lemma coded_coordinate_spike :
    ∃ (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ),
      let P := codedProgram code decode tent
      CodedRegular P ∧ ∃ c₀ > (0 : ℝ≥0∞), ∃ c₁ > (0 : ℝ), ∀ᶠ n in atTop,
        c₀ ≤ matsLaw 7 n {W | ∃ i : Fin n, c₁ * (n : ℝ) ^ (3 / 10 : ℝ) ≤ |P.rows 9 n W i 8|} := by
  sorry

lemma moment_of_coordinate_spike (P : Program 7 9 3) {c₀ : ℝ≥0∞} {c₁ : ℝ} (hc₁ : 0 < c₁)
    (h : ∀ᶠ n in atTop,
      c₀ ≤ matsLaw 7 n {W | ∃ i : Fin n, c₁ * (n : ℝ) ^ (3 / 10 : ℝ) ≤ |P.rows 9 n W i 8|}) :
    ∃ b > (0 : ℝ), ∀ᶠ n in atTop, c₀ ≤ matsLaw 7 n {W |
      b * (n : ℝ) ^ (1 / 5 : ℝ) ≤ mom 4 (GenX.colOf (P.rows 9 n W) 8)} := by
  refine ⟨c₁ ^ 4, pow_pos hc₁ _, ?_⟩
  filter_upwards [h, eventually_ge_atTop (1 : ℕ)] with n hn hn1
  apply hn.trans (measure_mono ?_)
  rintro W ⟨i, hi⟩
  have hnr : (0 : ℝ) < n := by exact_mod_cast hn1
  let x := GenX.colOf (P.rows 9 n W) 8
  have hx : x i = P.rows 9 n W i 8 := by simp [x, GenX.colOf]
  have hp := pow_le_pow_left₀ (show 0 ≤ c₁ * (n : ℝ) ^ (3 / 10 : ℝ) by positivity) hi 4
  have he : ((n : ℝ) ^ (3 / 10 : ℝ)) ^ (4 : ℕ) = (n : ℝ) ^ (1 / 5 : ℝ) * n := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hnr.le, ← Real.rpow_add_one hnr.ne']
    congr 1
    norm_num
  rw [mul_pow, he, ← mul_assoc, ← hx] at hp
  change c₁ ^ 4 * (n : ℝ) ^ (1 / 5 : ℝ) ≤ mom 4 x
  unfold mom
  apply (le_div_iff₀ hnr).2
  exact hp.trans (Finset.single_le_sum (fun j _ => pow_nonneg (abs_nonneg (x j)) _) (mem_univ i))

/-- T2-G, nine MatMuls (source indices 0–8): pointwise-at-center scalar control does not suffice. -/
lemma coded_witness :
    ∃ (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ),
      let P := codedProgram code decode tent
      (∀ k < 9, Continuous (P.φ k) ∧
        (∀ u v θ, |P.φ k (u, θ) - P.φ k (v, θ)| ≤ 2 * ‖u - v‖) ∧
        LipschitzAtCenter (P.φ k) (fun l => P.star k l) ∧
        Growth 0 (P.φ k) (fun l => P.star k l)) ∧
      P.scalarCont (fun l => if l = 0 then 1 else 0) ∧ P.scalarCv Rate.FastRate 9 ∧
      ∃ c₀ > (0 : ℝ≥0∞), ∃ c₁ > (0 : ℝ), ∀ᶠ n in atTop,
        c₀ ≤ matsLaw 7 n {W | c₁ * (n : ℝ) ^ (1 / 5 : ℝ) ≤
          mom 4 (GenX.colOf (P.rows 9 n W) 8)} := by
  obtain ⟨code, decode, tent, hreg, c₀, hc₀, c₁, hc₁, h⟩ := coded_coordinate_spike
  exact ⟨code, decode, tent, hreg.1, hreg.2.1, hreg.2.2, c₀, hc₀,
    moment_of_coordinate_spike _ hc₁ h⟩

end TensorEngine.Programs.RankFree
