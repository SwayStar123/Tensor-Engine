/- Witness for `erasure_state_energy`: independent fair coins pick each key from {e₀, e₁} (one isotropic law,
   E[u uᵀ] = I/2), each value from ±(1, 1), each beta from {1, 1/2} and each decay from {1, 1/2} (both channels):
   ρ = a² (1 − (2μ − μ₂)/2) = 45/128 < 1. -/
import Mathlib.Probability.ProbabilityMassFunction.Integrals
import Mathlib.Probability.Distributions.Uniform
import TensorEngine.Proofs.DeltaMemory.Erasure

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DeltaMemory

open TensorEngine.Ops

/-- A fair coin. -/
def coin : Measure Bool := (PMF.uniformOfFintype Bool).toMeasure

instance : IsProbabilityMeasure coin := by
  unfold coin
  infer_instance

lemma integral_coin (f : Bool → ℝ) : ∫ b, f b ∂coin = (f true + f false) / 2 := by
  simp [coin, PMF.integral_eq_sum, PMF.uniformOfFintype_apply]
  ring

instance : Fintype Slot := ⟨{.key, .value, .beta, .decay}, fun x => by cases x <;> simp⟩

/-- One coin per input of a `T`-position scan. -/
abbrev Coins (T : ℕ) := Fin T × Slot → Bool

/-- Independent fair coins. -/
def coins (T : ℕ) : Measure (Coins T) := Measure.pi fun _ => coin

instance (T : ℕ) : IsProbabilityMeasure (coins T) := by
  unfold coins
  infer_instance

lemma integral_coins_eval {T : ℕ} (i : Fin T × Slot) (f : Bool → ℝ) :
    ∫ ω, f (ω i) ∂coins T = (f true + f false) / 2 := by
  have h := integral_map (μ := coins T) (measurable_pi_apply i).aemeasurable
    (f := f) (Measurable.of_discrete.aestronglyMeasurable)
  rw [show Measure.map (fun ω : Coins T => ω i) (coins T) = coin from
    (measurePreserving_eval (fun _ => coin) i).map_eq] at h
  rw [← h, integral_coin]

lemma coins_iIndep_eval (T : ℕ) : iIndep (fun i => MeasurableSpace.comap (fun ω : Coins T => ω i) inferInstance)
    (coins T) := by
  have h := iIndepFun_pi (μ := fun _ : Fin T × Slot => coin) (X := fun _ => id) (fun _ => aemeasurable_id)
  rw [iIndepFun_iff_iIndep (fun _ => inferInstance)] at h
  exact h

/-- The key a coin picks: `e₀` or `e₁`. -/
def coinKey (b : Bool) : Fin 2 → ℝ := fun a => if b = (a = 0) then 1 else 0

/-- The value a coin picks: `±(1, 1)`. -/
def coinVal (b : Bool) : Fin 2 → ℝ := fun _ => if b then 1 else -1

/-- The gate a coin picks: 1 or 1/2. -/
def coinGate (b : Bool) : ℝ := if b then 1 else 1 / 2

lemma coins_iIndep (T : ℕ) :
    iIndep (stepσ (fun p (ω : Coins T) => coinKey (ω (p, .key))) (fun p ω => coinVal (ω (p, .value)))
      (fun p ω => coinGate (ω (p, .beta))) (fun p ω (_ : Fin 2) => coinGate (ω (p, .decay)))) (coins T) := by
  refine iIndep_of_iIndep_of_le (coins_iIndep_eval T) fun i => ?_
  rcases i with ⟨p, k⟩
  have h : ∀ {X : Type} [MeasurableSpace X] (f : Bool → X),
      MeasurableSpace.comap (fun ω : Coins T => f (ω (p, k))) inferInstance ≤
        MeasurableSpace.comap (fun ω : Coins T => ω (p, k)) inferInstance := fun f =>
    ((Measurable.of_discrete (f := f)).comp (comap_measurable (fun ω : Coins T => ω (p, k)))).comap_le
  cases k
  exacts [h coinKey, h coinVal, h coinGate, h fun b (_ : Fin 2) => coinGate b]

lemma coins_measurable (k : Slot) {X : Type} [MeasurableSpace X] (f : Bool → X) (p : Fin 2) :
    Measurable fun ω : Coins 2 => f (ω (p, k)) :=
  (Measurable.of_discrete (f := f)).comp (measurable_pi_apply (p, k))

lemma coinGate_top (k : Slot) (p : Fin 2) : MemLp (fun ω : Coins 2 => coinGate (ω (p, k))) ⊤ (coins 2) :=
  memLp_top_of_bound (coins_measurable k coinGate p).aestronglyMeasurable 1
    (ae_of_all _ fun ω => by cases ω (p, k) <;> norm_num [coinGate])

lemma coinKey_unit (p : Fin 2) : ∀ᵐ ω ∂coins 2, ∑ i, coinKey (ω (p, .key)) i ^ 2 = 1 :=
  ae_of_all _ fun ω => by cases ω (p, .key) <;> simp [coinKey, Fin.sum_univ_two]

lemma coinKey_iso (p : Fin 2) (a b : Fin 2) : ∫ ω, coinKey (ω (p, .key)) a * coinKey (ω (p, .key)) b ∂coins 2 =
    if a = b then 1 / ((2 : ℕ) : ℝ) else 0 := by
  rw [integral_coins_eval (p, .key) (fun c => coinKey c a * coinKey c b)]
  fin_cases a <;> fin_cases b <;> simp [coinKey]

lemma coinVal_L2 (p j : Fin 2) : MemLp (fun ω : Coins 2 => coinVal (ω (p, .value)) j) 2 (coins 2) :=
  MemLp.of_bound ((measurable_pi_apply j).comp (coins_measurable .value coinVal p)).aestronglyMeasurable 1
    (ae_of_all _ fun ω => by cases ω (p, .value) <;> simp [coinVal])

lemma coinVal_mean (p j : Fin 2) : ∫ ω, coinVal (ω (p, .value)) j ∂coins 2 = 0 := by
  rw [integral_coins_eval (p, .value) (fun c => coinVal c j)]
  simp [coinVal]

lemma coinVal_var (p j : Fin 2) : ∫ ω, coinVal (ω (p, .value)) j ^ 2 ∂coins 2 = 1 ^ 2 := by
  rw [integral_coins_eval (p, .value) (fun c => coinVal c j ^ 2)]
  simp [coinVal]

lemma coinGate_mean (k : Slot) (p : Fin 2) : ∫ ω, coinGate (ω (p, k)) ∂coins 2 = 3 / 4 := by
  rw [integral_coins_eval (p, k) coinGate]
  norm_num [coinGate]

lemma coinGate_sq (k : Slot) (p : Fin 2) : ∫ ω, coinGate (ω (p, k)) ^ 2 ∂coins 2 = 5 / 8 := by
  rw [integral_coins_eval (p, k) (fun c => coinGate c ^ 2)]
  norm_num [coinGate]

lemma coinGate_sq' (k : Slot) (p : Fin 2) : ∫ ω, coinGate (ω (p, k)) ^ 2 ∂coins 2 = Real.sqrt (5 / 8) ^ 2 := by
  rw [coinGate_sq, Real.sq_sqrt (by norm_num)]

/-- The coin ensemble's inputs: keys `e₀`/`e₁`, values `±(1, 1)`, betas and (both channels') decays in {1, 1/2}. -/
abbrev coinU (p : Fin 2) (ω : Coins 2) : Fin 2 → ℝ := coinKey (ω (p, .key))
abbrev coinV (p : Fin 2) (ω : Coins 2) : Fin 2 → ℝ := coinVal (ω (p, .value))
abbrev coinB (p : Fin 2) (ω : Coins 2) : ℝ := coinGate (ω (p, .beta))
abbrev coinA (p : Fin 2) (ω : Coins 2) : Fin 2 → ℝ := fun _ => coinGate (ω (p, .decay))

/-- Witness: `n = m = 2`, `T = s = 2`, `r = 1`, `ν = 1`, `S0 = I`, beta and decay coins (`μ = 3/4`, `μ₂ = 5/8`,
    `a² = 5/8`): all hypotheses of `erasure_state_energy` hold and `E‖S_2‖_F² = 2ρ² + (5/4)(1 + ρ) = 15865/8192`,
    `ρ = 45/128`. -/
theorem erasure_state_energy_witness :
    ∫ ω, ∑ i, ∑ j, deltaRuleState true (fun p => (1 : ℝ) • coinU p ω) (fun p => coinV p ω) (fun p => coinA p ω)
        (fun p => coinB p ω) (fun i j : Fin 2 => if i = j then 1 else 0) 2 i j ^ 2 ∂coins 2 = 15865 / 8192 := by
  rw [erasure_state_energy (P := coins 2) (coins_measurable .key coinKey) (coins_measurable .value coinVal)
    (coins_measurable .beta coinGate) (coins_measurable .decay fun b (_ : Fin 2) => coinGate b) (coins_iIndep 2)
    coinKey_unit coinKey_iso coinVal_L2 coinVal_mean 1 coinVal_var (coinGate_top .beta) (3 / 4) (5 / 8)
    (coinGate_mean .beta) (coinGate_sq .beta) (fun p _ => coinGate_top .decay p) (Real.sqrt (5 / 8))
    (fun p _ => coinGate_sq' .decay p) 1 _ le_rfl, Real.sq_sqrt (by norm_num)]
  simp [Finset.sum_range_succ]
  norm_num

/-- Witness for `erasure_predict_sigma` on the coin ensemble (`k² = 1/2`, so `r² = n k² = 1`): predict's growth is
    `a² ψ = (5/8)(1 − 3/4 + 5/16) = 45/128` and its write term `μ₂ k² ν² = 5/16`. -/
theorem erasure_predict_sigma_witness (p : Fin 2) :
    (∫ ω, ∑ i, ∑ j, eraseState coinU coinV coinB coinA 1 (fun i j : Fin 2 => if i = j then 1 else 0) (p.val + 1)
        ω i j ^ 2 ∂coins 2) / (2 * 2)
      = 45 / 128 * ((∫ ω, ∑ i, ∑ j, eraseState coinU coinV coinB coinA 1 (fun i j : Fin 2 => if i = j then 1 else 0)
        p.val ω i j ^ 2 ∂coins 2) / (2 * 2)) + 5 / 16 := by
  have h := erasure_predict_sigma (P := coins 2) (coins_measurable .key coinKey) (coins_measurable .value coinVal)
    (coins_measurable .beta coinGate) (coins_measurable .decay fun b (_ : Fin 2) => coinGate b) (coins_iIndep 2)
    coinKey_unit coinKey_iso coinVal_L2 coinVal_mean 1 coinVal_var (coinGate_top .beta) (3 / 4) (5 / 8)
    (coinGate_mean .beta) (coinGate_sq .beta) (fun p _ => coinGate_top .decay p) (Real.sqrt (5 / 8))
    (fun p _ => coinGate_sq' .decay p) (Real.sqrt (1 / 2)) 1 (by rw [Real.sq_sqrt (by norm_num)]; norm_num)
    two_ne_zero two_ne_zero (fun i j : Fin 2 => if i = j then 1 else 0) p
  rw [Real.sq_sqrt (by norm_num), show Real.sqrt (1 / 2) ^ 4 = (Real.sqrt (1 / 2) ^ 2) ^ 2 by ring,
    Real.sq_sqrt (by norm_num)] at h
  norm_num at h ⊢
  linarith

/-- Witness for `erase_step_mean` on the coin ensemble: `E S'_00 = (1 − (3/4)/2) (3/4) S_00 = 15/32` for `S = I`. -/
theorem erase_step_mean_witness :
    ∫ ω, deltaRuleStep true ((1 : ℝ) • coinU 0 ω) (coinV 0 ω) (coinA 0 ω) (coinB 0 ω)
      (fun i j : Fin 2 => if i = j then 1 else 0) 0 0 ∂coins 2 = 15 / 32 := by
  rw [erase_step_mean (P := coins 2) (coins_measurable .key coinKey) (coins_measurable .value coinVal)
    (coins_measurable .beta coinGate) (coins_measurable .decay fun b (_ : Fin 2) => coinGate b) (coins_iIndep 2)
    coinKey_unit coinKey_iso coinVal_L2 coinVal_mean (coinGate_top .beta) (3 / 4) (coinGate_mean .beta)
    (fun p _ => coinGate_top .decay p), coinGate_mean .decay]
  norm_num

end TensorEngine.DeltaMemory
