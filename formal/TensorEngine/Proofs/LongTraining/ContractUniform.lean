/- Uniform-time width convergence for a genuinely trained, correlated initialization.
   This family updates every layer; it is explicitly distinct from the iid Gaussian law. -/
import TensorEngine.Proofs.LongTraining.BalancedExec
import Mathlib.Analysis.SpecificLimits.Basic

open Filter
open scoped Topology

noncomputable section
namespace TensorEngine.LongTraining
open Programs.GenX

/-- Executed output on the balanced raw arrays. -/
def balancedSquaredOutput (n T : ℕ) (η w : ℝ) (t : ℕ) : ℝ :=
  netOut id (tState id (fun _ => 1) (fun f => f - 1) η T (balancedWs T n w) t).2.1
    (tState id (fun _ => 1) (fun f => f - 1) η T (balancedWs T n w) t).1
    (tState id (fun _ => 1) (fun f => f - 1) η T (balancedWs T n w) t).2.2 ![1, 0]

lemma balancedSquaredOutput_eq {n : ℕ} (hn : 0 < n) (T : ℕ) (η w : ℝ) (t : ℕ) :
    balancedSquaredOutput n T η w t = balancedOrbit (fun f => f - 1) η w t ^ 3 :=
  tState_balanced_out hn _ η w T t

/-- A width-dependent, bounded random perturbation; ξ can have any law supported on [-1,1]. -/
def perturbedInit (n : ℕ) (ξ : ℝ) : ℝ := 19 / 20 + ξ / (100 * Real.sqrt n)

lemma perturbedInit_error {n : ℕ} (hn : 0 < n) {ξ : ℝ} (hξ : |ξ| ≤ 1) :
    |perturbedInit n ξ - 19 / 20| ≤ 1 / (100 * Real.sqrt n) := by
  have hs : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast hn)
  simp only [perturbedInit, add_sub_cancel_left, abs_div, abs_of_pos (show 0 < 100 * Real.sqrt (n : ℝ) by positivity)]
  exact div_le_div_of_nonneg_right hξ (by positivity)

lemma perturbedInit_mem {n : ℕ} (hn : 0 < n) {ξ : ℝ} (hξ : |ξ| ≤ 1) :
    perturbedInit n ξ ∈ Set.Icc (9 / 10 : ℝ) 1 := by
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hs : 1 ≤ Real.sqrt (n : ℝ) :=
    (Real.le_sqrt (by norm_num) (by positivity)).2 (by simpa using hn1)
  have hb : 1 / (100 * Real.sqrt (n : ℝ)) ≤ (1 : ℝ) / 100 := by
    apply one_div_le_one_div_of_le (by norm_num)
    nlinarith
  have he := (perturbedInit_error hn hξ).trans hb
  rw [abs_le] at he
  constructor <;> linarith

/-- The executed all-layer output error retains the geometric contraction factor. -/
theorem balanced_uniform_rate_decay {n : ℕ} (hn : 0 < n) {η ξ : ℝ}
    (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5) (hξ : |ξ| ≤ 1) (T t : ℕ) :
    |balancedSquaredOutput n T η (perturbedInit n ξ) t -
        balancedOrbit (fun f => f - 1) η (19 / 20) t ^ 3|
      ≤ (1 - η) ^ t * (3 / (100 * Real.sqrt n)) := by
  rw [balancedSquaredOutput_eq hn]
  have hb := balancedOrbit_cube_contract hη hη5 (perturbedInit_mem hn hξ)
    (show (19 / 20 : ℝ) ∈ Set.Icc (9 / 10 : ℝ) 1 by norm_num) t
  calc
    _ ≤ 3 * ((1 - η) ^ t * |perturbedInit n ξ - 19 / 20|) := hb
    _ ≤ 3 * ((1 - η) ^ t * (1 / (100 * Real.sqrt n))) := by
      apply mul_le_mul_of_nonneg_left _ (by norm_num)
      exact mul_le_mul_of_nonneg_left (perturbedInit_error hn hξ) (pow_nonneg (by linarith) _)
    _ = _ := by ring

/-- An explicit error bound for the executed all-layer network, with no horizon restriction. -/
theorem balanced_uniform_rate {n : ℕ} (hn : 0 < n) {η ξ : ℝ}
    (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5) (hξ : |ξ| ≤ 1) (T t : ℕ) :
    |balancedSquaredOutput n T η (perturbedInit n ξ) t -
        balancedOrbit (fun f => f - 1) η (19 / 20) t ^ 3|
      ≤ 3 / (100 * Real.sqrt n) := by
  have hq : (1 - η) ^ t ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  exact (balanced_uniform_rate_decay hn hη hη5 hξ T t).trans
    ((mul_le_mul_of_nonneg_right hq (by positivity)).trans_eq (one_mul _))

/-- One N works for every time, every program horizon, and every bounded noise value. -/
theorem balanced_uniform_width_limit (ε : ℝ) (hε : 0 < ε) :
    ∃ N : ℕ, ∀ n ≥ N, ∀ η : ℝ, 0 ≤ η → η ≤ 1 / 5 →
      ∀ ξ : ℝ, |ξ| ≤ 1 → ∀ T t : ℕ,
      |balancedSquaredOutput n T η (perturbedInit n ξ) t -
          balancedOrbit (fun f => f - 1) η (19 / 20) t ^ 3| < ε := by
  have hs : Tendsto (fun n : ℕ => (Real.sqrt (n : ℝ))⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  have hb : Tendsto (fun n : ℕ => 3 / (100 * Real.sqrt (n : ℝ))) atTop (𝓝 0) := by
    convert hs.const_mul (3 / 100 : ℝ) using 1
    · ext n
      simp [div_eq_mul_inv]
      ring
    · simp
  have hev := hb.eventually (gt_mem_nhds hε)
  obtain ⟨N, hN⟩ := Filter.eventually_atTop.1 hev
  refine ⟨max 1 N, fun n hn η hη hη5 ξ hξ T t => ?_⟩
  have hn0 : 0 < n := lt_of_lt_of_le (by norm_num) ((le_max_left 1 N).trans hn)
  exact (balanced_uniform_rate hn0 hη hη5 hξ T t).trans_lt (hN n ((le_max_right 1 N).trans hn))

/-- The contractive family has a nonconstant training history in every parameter group. -/
theorem balanced_every_step_moves {n : ℕ} (hn : 0 < n) {η w : ℝ}
    (hη : 0 < η) (hη5 : η ≤ 1 / 5) (hw : w ∈ Set.Ico (9 / 10 : ℝ) 1)
    (T t : ℕ) (i j : Fin n) :
    let S := tState id (fun _ => 1) (fun f => f - 1) η T (balancedWs T n w)
    (S t).1 i 0 < (S (t + 1)).1 i 0 ∧
    (S t).2.1 i j < (S (t + 1)).2.1 i j ∧
    (S t).2.2 i < (S (t + 1)).2.2 i ∧
    balancedSquaredOutput n T η w t < balancedSquaredOutput n T η w (t + 1) := by
  dsimp only
  simp only [tState_balanced hn, balancedSquaredOutput_eq hn]
  have hm := balancedOrbit_strict hη hη5 hw t
  have hs : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast hn)
  have hw0 : 0 ≤ balancedOrbit (fun f => f - 1) η w t := by
    have := (balancedOrbit_invariant hη.le hη5 ⟨hw.1, hw.2.le⟩ t).1
    linarith
  exact ⟨hm, div_lt_div_of_pos_right hm hs, hm, pow_lt_pow_left₀ hm hw0 (by decide)⟩

lemma perturbedInit_strict {n : ℕ} (hn : 0 < n) {ξ : ℝ} (hξ : |ξ| ≤ 1) :
    perturbedInit n ξ ∈ Set.Ico (9 / 10 : ℝ) 1 := by
  have hmem := perturbedInit_mem hn hξ
  have hs : 1 ≤ Real.sqrt (n : ℝ) :=
    (Real.le_sqrt (by norm_num) (by positivity)).2 (by exact_mod_cast hn)
  have hb : 1 / (100 * Real.sqrt (n : ℝ)) ≤ (1 : ℝ) / 100 := by
    apply one_div_le_one_div_of_le (by norm_num)
    nlinarith
  have he := (perturbedInit_error hn hξ).trans hb
  rw [abs_le] at he
  exact ⟨hmem.1, by linarith⟩

/-- Both bounded-noise trajectories are genuine feature-learning histories at every positive width. -/
theorem balanced_perturbed_witness {n : ℕ} (hn : 0 < n) {ξ : ℝ} (hξ : |ξ| ≤ 1)
    (T t : ℕ) (i j : Fin n) :
    let S := tState id (fun _ => 1) (fun f => f - 1) (1 / 10) T (balancedWs T n (perturbedInit n ξ))
    (S t).1 i 0 < (S (t + 1)).1 i 0 ∧
    (S t).2.1 i j < (S (t + 1)).2.1 i j ∧
    (S t).2.2 i < (S (t + 1)).2.2 i ∧
    balancedSquaredOutput n T (1 / 10) (perturbedInit n ξ) t <
      balancedSquaredOutput n T (1 / 10) (perturbedInit n ξ) (t + 1) :=
  balanced_every_step_moves hn (by norm_num) (by norm_num) (perturbedInit_strict hn hξ) T t i j

#print axioms balanced_perturbed_witness

#print axioms balanced_uniform_rate
#print axioms balanced_uniform_rate_decay
#print axioms balanced_uniform_width_limit

end TensorEngine.LongTraining
