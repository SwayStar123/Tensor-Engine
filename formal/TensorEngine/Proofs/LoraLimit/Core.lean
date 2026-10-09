import Mathlib

open scoped BigOperators

namespace TensorEngine.LoraLimit

/-- The first sign/Adam-limit update of a zero matrix after a fixed-rank bottleneck. -/
noncomputable def signStep {r m : ℕ} (η : ℝ) (u : Fin r → ℝ) (g : Fin m → ℝ) : Fin m → Fin r → ℝ :=
  fun i k => -η * Real.sign (g i * u k)

/-- The executed matrix-vector product of the adapter branch. -/
def out {r m : ℕ} (B : Fin m → Fin r → ℝ) (u : Fin r → ℝ) : Fin m → ℝ :=
  fun i => ∑ k, B i k * u k

/-- Backpropagation through the initially zero downstream matrix. -/
def upstreamGrad {r m : ℕ} (B : Fin m → Fin r → ℝ) (g : Fin m → ℝ) : Fin r → ℝ :=
  fun k => ∑ i, B i k * g i

lemma sign_mul_apply (a b : ℝ) (ha : a ≠ 0) : Real.sign (a * b) * b = Real.sign a * |b| := by
  rcases lt_trichotomy a 0 with ha' | ha' | ha'
  · rw [Real.sign_of_neg ha']
    rcases lt_trichotomy b 0 with hb | hb | hb
    · rw [Real.sign_of_pos (mul_pos_of_neg_of_neg ha' hb), abs_of_neg hb]
      ring
    · subst b
      simp
    · rw [Real.sign_of_neg (mul_neg_of_neg_of_pos ha' hb), abs_of_pos hb]
  · exact (ha ha').elim
  · rw [Real.sign_of_pos ha']
    rcases lt_trichotomy b 0 with hb | hb | hb
    · rw [Real.sign_of_neg (mul_neg_of_pos_of_neg ha' hb), abs_of_neg hb]
      ring
    · subst b
      simp
    · rw [Real.sign_of_pos (mul_pos ha' hb), abs_of_pos hb]

lemma out_signStep {r m : ℕ} (η : ℝ) (u : Fin r → ℝ) (g : Fin m → ℝ)
    (hg : ∀ i, g i ≠ 0) (i : Fin m) :
    out (signStep η u g) u i = -η * Real.sign (g i) * ∑ k, |u k| := by
  simp only [out, signStep]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  calc
    -η * Real.sign (g i * u k) * u k = -η * (Real.sign (g i * u k) * u k) := by ring
    _ = -η * (Real.sign (g i) * |u k|) := by rw [sign_mul_apply (g i) (u k) (hg i)]
    _ = -η * Real.sign (g i) * |u k| := by ring

lemma upstreamGrad_zero {r m : ℕ} (g : Fin m → ℝ) :
    upstreamGrad (r := r) (fun (_ : Fin m) (_ : Fin r) => (0 : ℝ)) g = fun (_ : Fin r) => 0 := by
  funext k
  simp [upstreamGrad]

lemma output_tendsto {r m : ℕ} (η : ℝ) (uN : ℕ → Fin r → ℝ) (u : Fin r → ℝ)
    (g : Fin m → ℝ) (hu : ∀ k, Filter.Tendsto (fun N => uN N k) Filter.atTop (nhds (u k))) (i : Fin m) :
    Filter.Tendsto (fun N => -η * Real.sign (g i) * ∑ k, |uN N k|) Filter.atTop
      (nhds (-η * Real.sign (g i) * ∑ k, |u k|)) := by
  apply Filter.Tendsto.const_mul
  exact tendsto_finsetSum _ fun k _ => (hu k).abs

lemma step1_nonzero_witness :
    out (signStep 1 (fun _ : Fin 1 => 1) (fun _ : Fin 1 => 1)) (fun _ => 1) 0 = -1 := by
  norm_num [out, signStep]

end TensorEngine.LoraLimit
