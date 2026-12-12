import TensorEngine.Proofs.VardimRate.BorelTails.SingleRow

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Forward VardimRate

/-- Three MatMuls on one class: A₀1, Aᵀ(g^k), then A applied to the second output. -/
def refocusSpec (k : ℕ) : Spec Unit :=
  { onesSpec () with
    M := 2
    source := fun _ => ()
    target := fun _ => ()
    mat := fun j => if j = 0 then 0 else 1
    tr := fun j => decide (j = 1)
    φ := fun j _ u => if h : j = 1 then (u ⟨0, by omega⟩) ^ k
      else if h : j = 2 then u ⟨1, by omega⟩ else 1 }

/-- Read the last coordinate of the transposed-pair witness. -/
def refocus (k : ℕ) (f : ℝ → ℝ) : Observable Unit :=
  ⟨refocusSpec k, 3, (), fun u => f (u 2)⟩

/-- Population marginal of the tested coordinate, before applying a possibly nonintegrable test. -/
def refocusRowLaw (k : ℕ) : Measure ℝ :=
  ((gaussianReal 0 1).prod (gaussianReal 0 1)).map
    (fun z : ℝ × ℝ => z.1 ^ k + Real.sqrt (∫ x, x ^ (2*k) ∂gaussianReal 0 1) * z.2)

/-- Polynomial gates and an exponential-power test satisfy TP1 control. -/
lemma refocus_control (k : ℕ) (h B : ℝ) (hh : 0 < h) (hB : 0 < B) :
    ControlledAt (refocus k (expPowerTest h B)) h := by
  sorry

private theorem refocus_not_forward (k : ℕ) : ¬ (refocusSpec k).Forward 3 := by
  intro h
  have he := h 1 (by decide)
  change true = false at he
  contradiction

/-- Population normal equations identify the final marginal at the equal-width ratio. -/
lemma refocus_center (k : ℕ) (f : ℝ → ℝ) (hf : Measurable f) :
    center (refocus k f) (fun _ => 1) = ∫ x, f x ∂refocusRowLaw k := by
  sorry

/-- The Gaussian representation agrees with the population centre for every Borel scalar readout. -/
def RefocusLimitLaw (k : ℕ) : Prop :=
  ∀ f : ℝ → ℝ, Measurable f →
    center (refocus k f) (fun _ => 1) = ∫ x, f x ∂refocusRowLaw k

/-- On a fixed positive-mass noise interval the Gaussian exponential integral diverges. -/
lemma refocus_bad_moment (k : ℕ) (h : ℝ) (hk : 1 ≤ k) (hh : 0 < h) (hhk : 2 < k * h) :
    (∫⁻ x, ENNReal.ofReal (expPowerTest h 1 x) ∂refocusRowLaw k) = ∞ := by
  sorry

/-- Borel G1 on bounded clips and monotone convergence give divergence of the actual statistic. -/
lemma refocus_diverges_of_clips (k : ℕ) (h : ℝ) (hh : 0 < h)
    (hi : (∫⁻ x, ENNReal.ofReal (expPowerTest h 1 x) ∂refocusRowLaw k) = ∞) :
    ∀ L : ℝ, Tendsto (fun n : ℕ => law (refocusSpec k) (fun _ => n)
      {W | L ≤ average (refocus k (expPowerTest h 1)) (fun _ => n) W}) atTop (𝓝 1) := by
  sorry

/-- Both controlled-transpose examples lack an integrable population readout and diverge in probability. -/
theorem vardim_controlled_transpose_diverges (k : ℕ) (h : ℝ)
    (hcase : (k = 4 ∧ h = 1) ∨ (k = 2 ∧ h = 3/2)) :
    ControlledAt (refocus k (expPowerTest h 1)) h ∧ ¬ (refocusSpec k).Forward 3 ∧
    RefocusLimitLaw k ∧
    (∫⁻ x, ENNReal.ofReal (expPowerTest h 1 x) ∂refocusRowLaw k) = ∞ ∧
    ∀ L : ℝ, Tendsto (fun n : ℕ => law (refocusSpec k) (fun _ => n)
      {W | L ≤ average (refocus k (expPowerTest h 1)) (fun _ => n) W}) atTop (𝓝 1) := by
  have hm : 1 ≤ k ∧ 0 < h ∧ 2 < k * h := by
    rcases hcase with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> norm_num
  have hbad := refocus_bad_moment k h hm.1 hm.2.1 hm.2.2
  exact ⟨refocus_control k h 1 hm.2.1 one_pos, refocus_not_forward k, refocus_center k, hbad, refocus_diverges_of_clips k h hm.2.1 hbad⟩

/-- The integrable controlled-transpose witness, with coefficient strictly below the Gaussian square threshold. -/
def finiteCenterWitness : Observable Unit := refocus 2 (expPowerTest 1 (2/5))

/-- Independence and the Gaussian square mgf give a finite centre. -/
lemma refocus_finite_moment : Integrable (expPowerTest 1 (2/5)) (refocusRowLaw 2) := by
  sorry

/-- The selected-row threshold for an overshoot by one. -/
def refocusThreshold (n : ℕ) : ℝ :=
  Real.log ((center finiteCenterWitness (fun _ => 1) + 1) * n) / (9/25)

/-- Reflection of the first row of A whose h entry exceeds the threshold gives a quarter of the selection mass. -/
lemma refocus_reflection (n : ℕ) (hn : 400 ≤ n) :
    let p := gaussianReal 0 1 {x | refocusThreshold n ≤ x^2}
    (1 - (1 - p)^n) / 4 ≤ tail finiteCenterWitness (fun _ => n)
      (center finiteCenterWitness (fun _ => 1)) 1 := by
  sorry

/-- The Gaussian interval and chi-square upper tail evaluate the probability a row is selected. -/
lemma refocus_selection :
    ∃ c > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (c * (n : ℝ)^(-(7/18 : ℝ)) / Real.sqrt (Real.log (2+n))) ≤
        (1 - (1 - gaussianReal 0 1 {x | refocusThreshold n ≤ x^2})^n) / 4 := by
  sorry

/-- Lower bound at a finite centre: neither every-order tails nor a proportional occurrence-product a.s. theorem. -/
theorem vardim_controlled_transpose_finite_lower :
    ControlledAt finiteCenterWitness 1 ∧ ¬ finiteCenterWitness.spec.Forward finiteCenterWitness.D ∧
    RefocusLimitLaw 2 ∧ Integrable (expPowerTest 1 (2/5)) (refocusRowLaw 2) ∧
    ∃ c > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (c * (n : ℝ)^(-(7/18 : ℝ)) / Real.sqrt (Real.log (2+n))) ≤
        tail finiteCenterWitness (fun _ => n) (center finiteCenterWitness (fun _ => 1)) 1 := by
  obtain ⟨c, hc, N, hN⟩ := refocus_selection
  exact ⟨refocus_control 2 1 (2/5) one_pos (by norm_num), refocus_not_forward 2,
    refocus_center 2, refocus_finite_moment, c, hc, max N 400, fun n hn =>
    (hN _ ((le_max_left _ _).trans hn)).trans (refocus_reflection _ ((le_max_right _ _).trans hn))⟩

/-- Second Borel–Cantelli for the finite-centre witness's divergent lower-bound series. -/
lemma refocus_occurrence_failure
    (hl : ∃ c > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (c * (n : ℝ)^(-(7/18 : ℝ)) / Real.sqrt (Real.log (2+n))) ≤
        tail finiteCenterWitness (fun _ => n) (center finiteCenterWitness (fun _ => 1)) 1) :
    ∀ᵐ W ∂Measure.infinitePi (fun n : ℕ => law (refocusSpec 2) (fun _ => n + 1)),
      ¬ Tendsto (fun n : ℕ => average finiteCenterWitness (fun _ => n+1) (W n))
        atTop (𝓝 (center finiteCenterWitness (fun _ => 1))) := by
  sorry

/-- Even repetition-free proportional widths fail for fresh draws in the integrable transpose example. -/
theorem vardim_controlled_transpose_finite_as_failure :
    ControlledAt finiteCenterWitness 1 ∧ ¬ finiteCenterWitness.spec.Forward finiteCenterWitness.D ∧
    RefocusLimitLaw 2 ∧
    ∀ᵐ W ∂Measure.infinitePi (fun n : ℕ => law (refocusSpec 2) (fun _ => n + 1)),
      ¬ Tendsto (fun n : ℕ => average finiteCenterWitness (fun _ => n+1) (W n))
        atTop (𝓝 (center finiteCenterWitness (fun _ => 1))) :=
  ⟨vardim_controlled_transpose_finite_lower.1, vardim_controlled_transpose_finite_lower.2.1,
    vardim_controlled_transpose_finite_lower.2.2.1,
    refocus_occurrence_failure vardim_controlled_transpose_finite_lower.2.2.2.2⟩

#print axioms vardim_controlled_transpose_diverges
#print axioms vardim_controlled_transpose_finite_lower
#print axioms vardim_controlled_transpose_finite_as_failure

end TensorEngine.VardimReal.BorelTails
