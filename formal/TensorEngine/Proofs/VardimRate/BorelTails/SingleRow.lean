import TensorEngine.Proofs.VardimRate.BorelTails.Model
import TensorEngine.Proofs.VardimRate.StretchedWitness

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- A single square fresh Gaussian column with an arbitrary scalar test. -/
def oneRow (c : C) (f : ℝ → ℝ) : Observable C := ⟨onesSpec c, 1, c, fun u => f (u 0)⟩

/-- Scalar power readout. -/
def powerTest (b x : ℝ) : ℝ := |x| ^ b

/-- Positive controlled readout. -/
def expPowerTest (h B x : ℝ) : ℝ := Real.exp (B * |x| ^ h)

/-- Standard Gaussian mass on a short interval to the right of a large threshold. -/
lemma gaussian_short_interval (t : ℝ) (ht : 1 ≤ t) :
    ENNReal.ofReal ((Real.sqrt (2 * Real.pi))⁻¹ * t⁻¹ *
      Real.exp (-((t + t⁻¹)^2 / 2))) ≤ gaussianReal 0 1 (Set.Icc t (t + t⁻¹)) := by
  sorry

/-- Concrete one-row witnesses meet the polynomial and controlled hypotheses. -/
lemma oneRow_polynomial (c : C) {q b : ℝ} (hq : 1 ≤ q) (hb : 0 ≤ b) :
    Polynomial (oneRow c (powerTest b)) q b ∧ (onesSpec c).Forward 1 := by
  sorry

lemma oneRow_controlled (c : C) {h B : ℝ} (hh : 0 < h) (hh₂ : h < 2) (hB : 0 < B) :
    ControlledAt (oneRow c (expPowerTest h B)) h ∧ (onesSpec c).Forward 1 ∧
      Integrable (expPowerTest h B) (gaussianReal 0 1) := by
  sorry

/-- For a nonnegative integrable test, one exceptionally large row suffices for the whole average. -/
lemma oneRow_large (c : C) (f : ℝ → ℝ) (hf : Measurable f) (hi : Integrable f (gaussianReal 0 1))
    (hf₀ : ∀ x, 0 ≤ f x) (n : C → ℕ) (hn : 0 < n c) (ε : ℝ) (hε : 0 < ε) :
    gaussianReal 0 1 {x | (n c : ℝ) * ((∫ z, f z ∂gaussianReal 0 1) + ε) ≤ f x} ≤
      tail (oneRow c f) n (center (oneRow c f) (fun _ => 1)) ε := by
  sorry

/-- The Gaussian interval estimate applied at the polynomial single-row threshold. -/
lemma gaussian_power_threshold (b : ℝ) (hb : 2 < b) (M : ℝ) (hM : 0 < M) :
    ∃ a > (0 : ℝ), ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (k * Real.exp (-(a * (n : ℝ) ^ (2 / b)))) ≤
        gaussianReal 0 1 {x | (n : ℝ) * M ≤ powerTest b x} := by
  sorry

lemma gaussian_exp_threshold (h B M a : ℝ) (hh : 0 < h) (hB : 0 < B) (hM : 0 < M)
    (ha : 1 / (2 * B ^ (2 / h)) < a) :
    ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (Real.exp (-(a * logScale (2 / h) n))) ≤
        gaussianReal 0 1 {x | (n : ℝ) * M ≤ expPowerTest h B x} := by
  sorry

/-- Integrability of polynomial powers and positivity of the unit-deviation threshold. -/
lemma power_center (b : ℝ) (hb : 2 < b) :
    Integrable (powerTest b) (gaussianReal 0 1) ∧ 0 < (∫ z, powerTest b z ∂gaussianReal 0 1) + 1 := by
  sorry

/-- The one-MatMul polynomial counterexample has at least the claimed single-row cost. -/
theorem vardim_borel_power_lower (c : C) (b : ℝ) (hb : 2 < b) :
    ∃ a > (0 : ℝ), ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n c →
      ENNReal.ofReal (k * Real.exp (-(a * (n c : ℝ) ^ (2 / b)))) ≤
        tail (oneRow c (powerTest b)) n (center (oneRow c (powerTest b)) (fun _ => 1)) 1 := by
  obtain ⟨hi, hM⟩ := power_center b hb
  obtain ⟨a, ha, k, hk, N, hN⟩ := gaussian_power_threshold b hb _ hM
  refine ⟨a, ha, k, hk, max N 1, fun n hn => (hN _ ((le_max_left _ _).trans hn)).trans ?_⟩
  exact oneRow_large c _ (continuous_abs.rpow_const (fun _ => Or.inr (by linarith))).measurable hi (fun x => Real.rpow_nonneg (abs_nonneg x) _)
    n ((le_max_right N 1).trans hn) 1 one_pos

/-- A positive centre threshold for the controlled one-row event. -/
lemma controlled_threshold_pos (h B : ℝ) :
    0 < (∫ z, expPowerTest h B z ∂gaussianReal 0 1) + 1 := by
  sorry

/-- Logarithmic power sharpness already at one MatMul, with exponent cost tending to zero as B grows. -/
theorem vardim_borel_controlled_lower (c : C) (h B a : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    (hB : 0 < B) (ha : 1 / (2 * B ^ (2 / h)) < a) :
    ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n c →
      ENNReal.ofReal (Real.exp (-(a * logScale (2 / h) (n c)))) ≤
        tail (oneRow c (expPowerTest h B)) n (center (oneRow c (expPowerTest h B)) (fun _ => 1)) 1 := by
  obtain ⟨_, _, hi⟩ := oneRow_controlled c hh hh₂ hB
  obtain ⟨N, hN⟩ := gaussian_exp_threshold h B _ a hh hB (controlled_threshold_pos h B) ha
  refine ⟨max N 1, fun n hn => (hN _ ((le_max_left _ _).trans hn)).trans ?_⟩
  exact oneRow_large c _ (Real.continuous_exp.comp ((continuous_abs.rpow_const (fun _ => Or.inr hh.le)).const_mul B)).measurable hi (fun x => (Real.exp_pos _).le)
    n ((le_max_right N 1).trans hn) 1 one_pos

/-- Comparing the one-row lower bound with a faster scale on square profiles. -/
lemma faster_than_power_impossible (c : C) (b β : ℝ) (hb : 2 < b) (hβ : 2 / b < β)
    (hl : ∃ a > (0 : ℝ), ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n c →
      ENNReal.ofReal (k * Real.exp (-(a * (n c : ℝ) ^ (2 / b)))) ≤
        tail (oneRow c (powerTest b)) n (center (oneRow c (powerTest b)) (fun _ => 1)) 1) :
    ¬ Upper (oneRow c (powerTest b)) (box 1) (fun _ => center (oneRow c (powerTest b)) (fun _ => 1))
      (fun x => x ^ β) 1 := by
  sorry

/-- No positive width exponent bounds the full polynomial class, even within one MatMul. -/
theorem vardim_borel_no_uniform_exponent (c : C) (β : ℝ) (hβ : 0 < β) :
    ∃ b : ℝ, 2 < b ∧ Polynomial (oneRow c (powerTest b)) 1 b ∧
      ¬ Upper (oneRow c (powerTest b)) (box 1) (fun _ => center (oneRow c (powerTest b)) (fun _ => 1))
        (fun x => x ^ β) 1 := by
  let b := max 3 (3 / β)
  have hb : 2 < b := (by norm_num : (2 : ℝ) < 3).trans_le (le_max_left _ _)
  have h' : 2 / b < β := (div_lt_iff₀ (by linarith)).2 (by
    have hm := mul_le_mul_of_nonneg_left (le_max_right (3 : ℝ) (3 / β)) hβ.le
    have he : β * (3 / β) = 3 := by field_simp
    linarith)
  exact ⟨b, hb, (oneRow_polynomial c le_rfl (by linarith)).1,
    faster_than_power_impossible c b β hb h' (vardim_borel_power_lower c b hb)⟩

#print axioms vardim_borel_power_lower
#print axioms vardim_borel_controlled_lower
#print axioms vardim_borel_no_uniform_exponent

end TensorEngine.VardimReal.BorelTails
