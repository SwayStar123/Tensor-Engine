import TensorEngine.Proofs.Core.MomentActs
import TensorEngine.Proofs.Gelu.Cdf
import TensorEngine.Proofs.VardimRate.SlowMin

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimRate

open Programs VardimReal

/-- Two fresh forward matrices take ones to the hidden class and its ReLU back to the tested class. -/
def slowMinTwoSpec : Spec Bool where
  M := 2
  source := ![false, true]
  target := ![true, false]
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  σ := fun _ => 1
  φ := fun k _ => reluGate k
  ψ := fun _ _ _ => 0
  momentClass := fun _ => false

/-- Slot zero holds the Gaussian input. The hidden preactivation occupies slot one. -/
def slowMinTwoGate (k : ℕ) (u : Fin (slowMinInputs.d + k) → ℝ) : ℝ :=
  reluGate k (fun j => u (Fin.natAdd 1 j))

theorem slowMin_two_controlled :
    slowMinTwoSpec.Forward 2 ∧ (∀ k < 2, Programs.Measurable.Controlled (slowMinTwoGate k)) ∧
      Programs.Measurable.Controlled (fun u : Fin 3 → ℝ => u 2 ^ 2) := by
  refine ⟨fun _ _ => rfl, ?_, ?_⟩
  · intro k hk
    interval_cases k
    · exact Programs.Measurable.controlled_const 1
    · apply (controlled_coordinate (1 : Fin 2)).of_abs_le
      intro u
      change |max (u 1) 0| ≤ |u 1|
      rw [abs_of_nonneg (le_max_right _ _)]
      exact max_le (le_abs_self _) (abs_nonneg _)
  · simpa only [pow_two] using (controlled_coordinate (2 : Fin 3)).mul (controlled_coordinate 2)

private theorem twoLayer_pl : PLProgram slowMinTwoSpec 2 1 0 :=
  ⟨zero_le_one, fun _ _ _ _ _ => rfl, reluGramSpec_pl.pl⟩

private theorem twoLayer_energy (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    slowMinTwoSpec.realLimit (T := 2) ρ false (fun u => u 1 ^ 2) = 1 / 2 := by
  let S := slowMinTwoSpec
  have hv₀ : (S.stage ρ 1).hatCov 1 0 0 = 1 := by
    change (S.stage ρ (0 + 1)).cov 0 0 = 1
    rw [S.stage_succ_cov_new ρ 0 (Or.inl ⟨rfl, le_rfl⟩)]
    simp [Spec.sameClass, Spec.hatScale, Spec.inputClass, S, slowMinTwoSpec,
      Stage.expect, Stage.input, Spec.rowInput, reluGate, (hρ false).ne']
  have hm₀ := measurePreserving_eval_multivariateGaussian (μ := 0) (i := (0 : Fin 1))
    (S.stage_posSemidef ρ twoLayer_pl hρ (by norm_num : 1 ≤ 2))
  simp only [PiLp.zero_apply, hv₀, Real.toNNReal_one] at hm₀
  have hinput (h : ℕ → ℝ) : (S.stage ρ 1).input S 1 1 h = max (h 0) 0 := by
    change 1 * max (S.row (S.stage ρ 1).coef h 1 (Fin.last 0)) 0 = _
    rw [Spec.row, Fin.snoc_last, Fin.sum_univ_zero, add_zero, one_mul]
  have hv₁ : (S.stage ρ 2).hatCov 2 1 1 = 1 / 2 := by
    change (S.stage ρ (1 + 1)).cov 1 1 = _
    rw [S.stage_succ_cov_new ρ 1 (Or.inl ⟨rfl, le_rfl⟩),
      if_pos (show S.sameClass 1 1 from ⟨rfl, rfl⟩)]
    have hscale : S.hatScale ρ 1 = 1 := div_self (hρ true).ne'
    simp only [hscale, one_mul, Stage.expect, hinput, ← sq]
    change (∫ h : EuclideanSpace ℝ (Fin 1), (Ops.relu (h 0)) ^ 2
      ∂multivariateGaussian 0 ((S.stage ρ 1).hatCov 1)) = _
    have hc : Continuous (fun x : ℝ => Ops.relu x ^ 2) := by
      simp only [Ops.relu_real]
      fun_prop
    rw [← integral_map hm₀.measurable.aemeasurable hc.aestronglyMeasurable, hm₀.map_eq]
    simpa only [NNReal.coe_one, one_mul] using Core.Moment.relu_second 1
  have hcross : (S.stage ρ 1).cross S 1 = 0 := by
    funext j
    simp [Stage.cross, Spec.reverse, S, slowMinTwoSpec]
  have hcoef : (S.stage ρ 2).coef 1 0 = 0 := by
    rw [Spec.stage_succ_coef]
    simp [Stage.coefVec, hcross]
  have hrow (h : EuclideanSpace ℝ (Fin 2)) : S.realRow ρ 2 false h 1 = h 1 := by
    change S.row (S.stage ρ 2).coef (padHats h) 2 (Fin.last 1) = _
    calc
      _ = padHats h 1 := by
        -- The sole correction uses the natural index of zero in Fin 1.
        rw [Spec.row, Fin.snoc_last, Fin.sum_univ_one, Fin.val_zero 1, hcoef, zero_mul, add_zero]
      _ = h 1 := rfl
  have hm₁ := measurePreserving_eval_multivariateGaussian (μ := 0) (i := (1 : Fin 2))
    (S.stage_posSemidef ρ twoLayer_pl hρ le_rfl)
  simp only [PiLp.zero_apply, hv₁] at hm₁
  change S.realLimit ρ false (fun u : Fin 2 → ℝ => u 1 ^ 2) = _
  simp only [Spec.realLimit, hrow]
  rw [← integral_map hm₁.measurable.aemeasurable (continuous_pow 2).aestronglyMeasurable, hm₁.map_eq,
    integral_sq_gaussianReal_zero,
    Real.coe_toNNReal _ (by norm_num : (0 : ℝ) ≤ 1 / 2)]

/-- Both gates of the two-layer witness are pseudo-Lipschitz. -/
theorem slowMinTwo_gate_pl : ∀ k < 2, ∃ L p, Limits.PseudoLipschitz
    (fun u => slowMinTwoSpec.σ k * slowMinTwoGate k u) L p := by
  intro k hk
  interval_cases k
  · exact ⟨0, 0, Blocks.pl_const (1 * 1)⟩
  · refine ⟨1, 0, fun u v => ?_⟩
    change |1 * max (u 1) 0 - 1 * max (v 1) 0| ≤ 1 * (1 + ‖u‖ + ‖v‖) ^ 0 * ‖u - v‖
    simpa only [pow_zero, one_mul] using
      (abs_max_sub_max_le_abs (u 1) (v 1) 0).trans (norm_le_pi_norm (u - v) 1)

/-- The native prediction is E[ReLU(Z)²] at every positive class ratio. -/
theorem slowMin_two_realLimit (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    (slowMinInputs.encoded slowMinTwoSpec slowMinTwoGate).realLimit ρ false
      (slowMinInputs.encodedTest (T := 2) false (fun u => u 2 ^ 2)) = 1 / 2 := by
  have hsq {d : ℕ} (i : Fin d) : Limits.PseudoLipschitz (fun u : Fin d → ℝ => u i ^ 2) 1 1 := by
    simpa only [pow_two] using pseudoLipschitz_mul_coord i i
  exact (slowMinInputs.realLimit_of_inputAverage_eq slowMinTwoSpec slowMinTwoGate
    slowMin_two_controlled.1 slowMinTwo_gate_pl false (fun u => u 2 ^ 2) (hsq 2) twoLayer_pl
    (fun u => u 1 ^ 2) (hsq 1) (fun _ _ => rfl) ρ hρ).trans (twoLayer_energy ρ hρ)

private abbrev Draw (n : Bool → ℕ) := slowMinInputs.Rows n × (WIdx slowMinTwoSpec n → ℝ)

private def hidden (n : Bool → ℕ) (q : Draw n) : Fin (n true) → ℝ :=
  Ops.linear (m := n true) (n := n false) (1 / Real.sqrt (n false))
    (matrix slowMinTwoSpec q.2 (slowMinTwoSpec.mat 0)) (fun _ => 1)

private theorem hidden_law (n : Bool → ℕ) (hn : 0 < n false) :
    MeasurePreserving (hidden n) (slowMinInputs.inputLaw slowMinTwoSpec n) (stdPi (n true)) := by
  -- Select exactly the first instruction's matrix entries from the joint weight law.
  let entry (ij : Fin (n true) × Fin (n false)) : WIdx slowMinTwoSpec n :=
    ⟨slowMinTwoSpec.mat 0, ij⟩
  have hread : MeasurePreserving (fun (W : WIdx slowMinTwoSpec n → ℝ) ij => W (entry ij))
      (law slowMinTwoSpec n) (stdG (Fin (n true) × Fin (n false))) :=
    ⟨measurable_pi_iff.2 fun ij => measurable_pi_apply (entry ij),
      stdG_map_comp (g := entry) (fun _ _ h => eq_of_heq (Sigma.mk.inj h).2)⟩
  -- On each draw the selected entries form the rectangular matrix in the hidden layer.
  change MeasurePreserving (fun q : Draw n => Ops.linear (1 / Real.sqrt (n false))
    (fun i j => q.2 (entry (i, j))) (fun _ => 1)) _ _
  exact (GaussianInputs.onesBlock_law (n true) (n false) hn).comp
    (hread.comp (slowMinInputs.weights_preserving slowMinTwoSpec n))

private theorem energy_zero_of_nonpos (n : Bool → ℕ) (q : Draw n) (hh : ∀ j, hidden n q j ≤ 0) :
    slowMinInputs.inputAverage slowMinTwoSpec slowMinTwoGate n (T := 2) false (fun u => u 2 ^ 2) q = 0 := by
  let G := slowMinInputs.executeWithInputs slowMinTwoSpec slowMinTwoGate n q.1 q.2
  have hfirst (j : Fin (n true)) : G 1 0 j = hidden n q j := by
    -- At an in-range row the zero extension reads the first matrix on ones.
    change eg (Ops.linear (m := n true) (n := n false) (1 / Real.sqrt (n false))
      (matrix slowMinTwoSpec q.2 (slowMinTwoSpec.mat 0)) (fun _ => (1 : ℝ) * 1)) j = _
    simpa only [hidden, one_mul] using (eg_of_lt (hidden n q) j)
  have hgate (j : Fin (n true)) : slowMinTwoGate 1
      (Fin.append (q.1 true j) (history slowMinTwoSpec true (G 1) j)) = 0 := by
    -- The first history slot after the input prefix holds the hidden preactivation.
    change max ((Fin.append (q.1 true j) (history slowMinTwoSpec true (G 1) j))
      (Fin.natAdd slowMinInputs.d (0 : Fin 1))) 0 = 0
    rw [Fin.append_right]
    change max (G 1 0 j) 0 = 0
    exact max_eq_right ((hfirst j).trans_le (hh j))
  have hout (i : Fin (n false)) : G 2 1 i = 0 := by
    let W : Fin (n false) → Fin (n true) → ℝ := matrix slowMinTwoSpec q.2 (slowMinTwoSpec.mat 1)
    -- Every input to the second matrix vanishes on the nonpositive hidden orthant.
    change eg (Ops.linear (1 / Real.sqrt (n true)) W (fun j =>
      1 * slowMinTwoGate 1 (Fin.append (q.1 true j) (history slowMinTwoSpec true (G 1) j)))) i = 0
    rw [eg_of_lt, Ops.linear_apply]
    simp only [hgate, mul_zero, Finset.sum_const_zero, zero_mul]
  -- The test squares the second history slot at each output row.
  change (∑ i : Fin (n false), ((Fin.append (q.1 false i) (history slowMinTwoSpec false (G 2) i))
    (Fin.natAdd slowMinInputs.d (1 : Fin 2))) ^ 2) / n false = 0
  simp only [Fin.append_right]
  change (∑ i : Fin (n false), G 2 1 i ^ 2) / n false = 0
  simp only [hout, zero_pow (by norm_num : 2 ≠ 0), Finset.sum_const_zero, zero_div]

private theorem all_nonpos_mass (d : ℕ) :
    stdPi d (Set.univ.pi (fun _ => Set.Iic (0 : ℝ))) = ENNReal.ofReal ((1 / 2 : ℝ) ^ d) := by
  have hhalf : gaussianReal 0 1 (Set.Iic 0) = ENNReal.ofReal (1 / 2) :=
    (ofReal_cdf (gaussianReal 0 1) 0).symm.trans (congrArg ENNReal.ofReal Gelu.normCdf_zero)
  simp only [stdPi, Measure.pi_pi, hhalf, Finset.prod_const, Finset.card_univ, Fintype.card_fin,
    ENNReal.ofReal_pow (by norm_num : (0 : ℝ) ≤ 1 / 2)]

/-- An all-nonpositive hidden layer of logarithmic width occurs infinitely often on [L:4104]. -/
theorem slowMin_two_not_as :
    ∀ᵐ ω ∂slowMinProduct slowMinTwoSpec, ¬ Tendsto (fun k => slowMinInputs.inputAverage slowMinTwoSpec
      slowMinTwoGate (slowMinProfile k) (T := 2) false (fun u => u 2 ^ 2) (ω k)) atTop (𝓝 (1 / 2)) := by
  let orthant (d : ℕ) := Set.univ.pi (fun _ : Fin d => Set.Iic (0 : ℝ))
  have hm (d : ℕ) : MeasurableSet (orthant d) :=
    MeasurableSet.pi Set.countable_univ fun _ _ => measurableSet_Iic
  let A (k : ℕ) := hidden (slowMinProfile k) ⁻¹' orthant (slowMinProfile k true)
  have hA (k : ℕ) : MeasurableSet (A k) :=
    (hidden_law _ (slowMinProfile_pos k false)).measurable (hm _)
  have hfreq := frequently_mem_product (μ := fun k => slowMinInputs.inputLaw slowMinTwoSpec (slowMinProfile k))
    hA (tsum_eq_top_of_slowMin_harmonic (b := 1) zero_lt_one (fun k => by
      let m : ℝ := (k + 3 : ℕ)
      let d := slowMinProfile k true
      -- Cast the width bound before using it in the logarithm estimate.
      have hm₁ : 1 ≤ m := Nat.one_le_cast.2 (show 1 ≤ k + 3 by omega)
      have hpos : 0 < m := zero_lt_one.trans_le hm₁
      have hd : (d : ℝ) ≤ Real.log m := Nat.floor_le (Real.log_nonneg hm₁)
      have hpow : (2 : ℝ) ^ d ≤ m := calc
        _ ≤ (Real.exp 1) ^ d := pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_two.le d
        _ = Real.exp d := by rw [← Real.exp_nat_mul, mul_one]
        _ ≤ m := (Real.exp_le_exp.mpr hd).trans_eq (Real.exp_log hpos)
      change ENNReal.ofReal (1 / m) ≤ slowMinInputs.inputLaw slowMinTwoSpec (slowMinProfile k)
        (hidden (slowMinProfile k) ⁻¹' orthant d)
      rw [(hidden_law _ (slowMinProfile_pos k false)).measure_preimage (hm d).nullMeasurableSet,
        all_nonpos_mass, div_pow, one_pow]
      exact ENNReal.ofReal_le_ofReal (one_div_le_one_div_of_le (by positivity) hpow)))
  filter_upwards [hfreq] with ω hbad
  intro hlim
  have hevent := hlim.eventually (lt_mem_nhds (by norm_num : (0 : ℝ) < 1 / 2))
  apply hbad
  filter_upwards [hevent] with k hk hmem
  exact hk.ne' (energy_zero_of_nonpos _ _ (fun j => hmem j (Set.mem_univ j)))

/-- TP1 [L:3811] fails on [L:4104] even for one independent experiment per tested width. -/
theorem vardim_slow_min_not_as :
    StrictMono (fun k => slowMinProfile k false) ∧
    Tendsto (fun k => min (slowMinProfile k false) (slowMinProfile k true)) atTop atTop ∧
    ((∀ k, witnessSpec.tr k = false) ∧ Programs.Measurable.Controlled (fun _ : Fin 1 → ℝ => (1 : ℝ)) ∧
      Programs.Measurable.Controlled (fun u : Fin 2 → ℝ => u 1)) ∧
    (slowMinTwoSpec.Forward 2 ∧ (∀ k < 2, Programs.Measurable.Controlled (slowMinTwoGate k)) ∧
      Programs.Measurable.Controlled (fun u : Fin 3 → ℝ => u 2 ^ 2)) ∧
    (∀ ρ : Bool → ℝ, (∀ c, 0 < ρ c) →
      (slowMinInputs.encoded witnessSpec (fun _ _ => 1)).realLimit ρ true
        (slowMinInputs.encodedTest (T := 1) true (fun u => u 1)) = 0 ∧
      (slowMinInputs.encoded slowMinTwoSpec slowMinTwoGate).realLimit ρ false
        (slowMinInputs.encodedTest (T := 2) false (fun u => u 2 ^ 2)) = 1 / 2) ∧
    (∀ᵐ ω ∂slowMinProduct witnessSpec, ¬ Tendsto (fun k =>
      slowMinInputs.inputAverage witnessSpec (fun _ _ => 1) (slowMinProfile k)
        (T := 1) true (fun u => u 1) (ω k)) atTop (𝓝 0)) ∧
    (∀ᵐ ω ∂slowMinProduct slowMinTwoSpec, ¬ Tendsto (fun k =>
      slowMinInputs.inputAverage slowMinTwoSpec slowMinTwoGate
        (slowMinProfile k) (T := 2) false (fun u => u 2 ^ 2) (ω k)) atTop (𝓝 (1 / 2))) := by
  exact ⟨slowMin_tested_width_strictMono, slowMin_min_tendsto, slowMin_forward_controlled,
    slowMin_two_controlled, fun ρ hρ => ⟨slowMin_input_realLimit ρ hρ,
      slowMin_two_realLimit ρ hρ⟩, slowMin_input_not_as, slowMin_two_not_as⟩

#print axioms vardim_slow_min_not_as

end TensorEngine.VardimRate
