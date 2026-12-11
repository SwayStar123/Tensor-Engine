-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Witnesses
import TensorEngine.Proofs.VardimRate.BetaStar.SpikeAmplification
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.VardimRate.SlowMin

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Equal next-step maps give equal prefixes, even across differently padded specs. -/
theorem execute_eq_of_next_eq (S S' : Spec C) (n : C → ℕ)
    (W : WIdx S n → ℝ) (W' : WIdx S' n → ℝ) (k : ℕ)
    (h : ∀ j < k, ∀ G : Fin j → ℕ → ℝ, next S n W G = next S' n W' G) :
    execute S n W k = execute S' n W' k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [execute,execute,ih (fun j hj => h j (hj.trans (Nat.lt_succ_self _))),h k (Nat.lt_succ_self _)]

/-- A prefix does not depend on weights from an unread matrix block. -/
theorem execute_eq_of_weights_agree (S : Spec C) (n : C → ℕ)
    (W W' : WIdx S n → ℝ) (k : ℕ)
    (h : ∀ j < k, matrix S W (S.mat j) = matrix S W' (S.mat j)) :
    execute S n W k = execute S n W' k :=
  execute_eq_of_next_eq S S n W W' k fun j hj G => by unfold next; rw [h j hj]

/-- Chain weights are read continuously, irrespective of the unused terminal gate. -/
theorem continuous_chain_execute (c : C) (D p : ℕ) (f : ℝ → ℝ) (terminal : Bool)
    (test : ℝ → ℝ) (n : C → ℕ) (k : ℕ) (hk : k ≤ D+1) (j : Fin k) (i : ℕ) :
    Continuous (fun W : WIdx (chain c D p f terminal test).spec n → ℝ =>
      execute (chain c D p f terminal test).spec n W k j i) := by
  let S := (chain c D p f terminal test).spec
  apply continuous_execute S n (T := D+1) (fun _ _ _ _ _ => rfl) ?_ k hk j i
  intro t ht
  let eff := if t = D-1 ∧ D%2 = 0 then t-1 else t
  have hr : Continuous (fun u : Fin t → ℝ => readAt u (eff-1)) := by
    unfold readAt
    split
    · exact continuous_apply _
    · exact continuous_const
  change Continuous (fun u : Fin t → ℝ => 1*(if t < D then
    (if eff = 0 then 1 else if eff%2 = 1 then reluPow p 0 (readAt u (eff-1)) else readAt u (eff-1))
    else 0))
  simp only [one_mul]
  split
  · split
    · exact continuous_const
    · split
      · unfold reluPow
        exact ((hr.sub continuous_const).max continuous_const).pow _
      · exact hr
  · exact continuous_const

/-- Lower bounds on product sections on a measurable preceding event multiply its mass. -/
theorem product_section_lower {Ω Γ : Type*} [MeasurableSpace Ω] [MeasurableSpace Γ]
    (μ : Measure Ω) (ν : Measure Γ) [SFinite ν] {E : Set Ω} (hE : MeasurableSet E)
    {A : Set (Ω × Γ)} (hA : MeasurableSet A) (a : ℝ≥0∞)
    (ha : ∀ x ∈ E, a ≤ ν ((fun y => (x,y)) ⁻¹' A)) :
    μ E*a ≤ (μ.prod ν) A := by
  rw [Measure.prod_apply hA,mul_comm]
  calc
    _ = ∫⁻ x, E.indicator (fun _ => a) x ∂μ := by rw [lintegral_indicator hE,setLIntegral_const]
    _ ≤ _ := lintegral_mono fun x => by
      by_cases hx : x ∈ E
      · rw [Set.indicator_of_mem hx]
        exact ha x hx
      · rw [Set.indicator_of_notMem hx]
        exact bot_le

/-- The normalized signed Gaussian tail has a Gaussian lower bound at every nonnegative threshold. -/
theorem standard_positive_tail_lower :
    ∃ B > (0 : ℝ), ∀ t ≥ 0,
      ENNReal.ofReal (B*Real.exp (-(t^2))) ≤ gaussianReal 0 1 {z | t ≤ z} := by
  let μ := gaussianReal 0 1
  let C₀ := 2*Real.exp (-(3:ℝ)/2)/Real.sqrt (2*Real.pi)
  have hC₀ : 0 < C₀ := by unfold C₀; positivity [Real.pi_pos]
  have hneg : MeasurePreserving (fun z : ℝ => -z) μ μ :=
    ⟨measurable_neg, by simp [μ,gaussianReal_map_neg]⟩
  have upperThreshold (t : ℝ) (ht : 1 ≤ t) : ENNReal.ofReal (C₀/2*Real.exp (-(t^2))) ≤ μ {z | t ≤ z} := by
    have hsym : μ {z | z ≤ -t} = μ {z | t ≤ z} := by
      have he : {z : ℝ | z ≤ -t} = (fun z : ℝ => -z) ⁻¹' {z | t ≤ z} := by
        ext z
        simp [le_neg]
      rw [he]
      exact hneg.measure_preimage (measurableSet_le measurable_const
        (measurable_id : Measurable fun x : ℝ => x)).nullMeasurableSet
    have htotal : μ {z | t ≤ |z|} ≤ μ {z | t ≤ z}+μ {z | z ≤ -t} := by
      refine (measure_mono ?_).trans (measure_union_le _ _)
      intro z hz
      change t ≤ |z| at hz
      rcases le_abs.mp hz with h|h
      · exact Or.inl h
      · exact Or.inr (le_neg.mp h)
    have hExp : Real.exp (-(t^2)) ≤ Real.exp (-t^2/2)/t := by
      have h1 : t ≤ Real.exp (t^2/2) := by
        have h2 := Real.add_one_le_exp (t^2/2)
        nlinarith [sq_nonneg (t-1)]
      have ht₀ : 0 < t := zero_lt_one.trans_le ht
      apply (le_div_iff₀ ht₀).mpr
      calc
        _ ≤ Real.exp (-(t^2))*Real.exp (t^2/2) :=
          mul_le_mul_of_nonneg_left h1 (Real.exp_pos _).le
        _ = _ := by rw [← Real.exp_add]; congr 1; ring
    have he : C₀*(Real.exp (-t^2/2)/t) = C₀*Real.exp (-t^2/2)/t := by ring
    have leq := (ENNReal.ofReal_le_ofReal ((mul_le_mul_of_nonneg_left hExp hC₀.le).trans_eq he)).trans
      ((VardimRate.stdGaussian_abs_tail_lower t ht).trans htotal)
    rw [hsym, ← two_mul] at leq
    have hh := mul_le_mul' (le_refl (2:ℝ≥0∞)⁻¹) leq
    rw [← mul_assoc, ENNReal.inv_mul_cancel (by norm_num) (by norm_num), one_mul,
      ← ENNReal.ofReal_ofNat, ← ENNReal.ofReal_inv_of_pos (by norm_num : (0:ℝ) < 2),
      ← ENNReal.ofReal_mul (by positivity)] at hh
    exact (le_of_eq (congrArg ENNReal.ofReal (by ring))).trans hh
  refine ⟨C₀/2*Real.exp (-1), by positivity, fun t ht => ?_⟩
  by_cases h : 1 ≤ t
  · refine (ENNReal.ofReal_le_ofReal ?_).trans (upperThreshold t h)
    have h' : Real.exp (-1) ≤ 1 := Real.exp_le_one_iff.mpr (by norm_num)
    nlinarith only [mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h' (by positivity : 0 ≤ C₀/2))
      (Real.exp_pos (-(t^2))).le]
  · refine (ENNReal.ofReal_le_ofReal ?_).trans ((upperThreshold 1 le_rfl).trans (measure_mono fun z hz => ?_))
    · have he : Real.exp (-(t^2)) ≤ 1 := Real.exp_le_one_iff.mpr (neg_nonpos.mpr (sq_nonneg _))
      rw [one_pow]
      exact mul_le_of_le_one_right (by positivity) he
    · exact (le_of_not_ge h).trans hz

end TensorEngine.VardimReal.BetaStar
