/- The exact terminal distribution of executed finite-batch SGD in the fixed-feature subfamily. -/
import TensorEngine.Proofs.LongTraining.DurationNoiseExec

open MeasureTheory ProbabilityTheory Finset Filter
open scoped Topology

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

/-- Initial weights and every individual sample are independent standard Gaussians. -/
def noiseLaw (n T B : ℕ) : Measure (noiseIndex n T B → ℝ) :=
  Measure.pi fun _ => gaussianReal 0 1

instance noiseLaw_probability (n T B : ℕ) : IsProbabilityMeasure (noiseLaw n T B) := by
  unfold noiseLaw
  infer_instance

private def terminalCoeff (η : ℝ) (n T B : ℕ) : noiseIndex n T B → ℝ
  | Sum.inl k => initCoeff n T k
  | Sum.inr _ => η / (Real.sqrt B * Real.sqrt T)

private lemma terminalCoeff_sq (η : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T) (hB : 0 < B) :
    ∑ k, terminalCoeff η n T B k ^ 2 = 1 / (n : ℝ) + η ^ 2 := by
  rw [Fintype.sum_sum_type]
  simp only [terminalCoeff]
  have hi : ∑ k, initCoeff n T k ^ 2 = 1 / (n : ℝ) := initOutput_coeff_sq T hn
  rw [hi]
  congr 1
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin,
    nsmul_eq_mul, Nat.cast_mul]
  have hBs : Real.sqrt (B : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast hB)
  have hTs : Real.sqrt (T : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast hT)
  field_simp
  rw [Real.sq_sqrt (Nat.cast_nonneg B), Real.sq_sqrt (Nat.cast_nonneg T)]
  ring

lemma measurable_noisyTerminal (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T) (hB : 0 < B) :
    Measurable (noisyTerminal η φ n T B) := by
  change Measurable fun z => noisyTerminal η φ n T B z
  simp_rw [noisyTerminal_eq_linear η φ n T B hn hT hB]
  fun_prop

/-- The engine's duration/batch lr gives mean `ηφ` and variance `η² + 1/n` at every positive duration and batch. -/
theorem noisyTerminal_law (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T) (hB : 0 < B) :
    (noiseLaw n T B).map (noisyTerminal η φ n T B) =
      gaussianReal (η * φ) (1 / (n : ℝ) + η ^ 2).toNNReal := by
  let L : (noiseIndex n T B → ℝ) → ℝ := fun z => ∑ k, z k * terminalCoeff η n T B k
  have hL : Measurable L := by fun_prop
  have hY : noisyTerminal η φ n T B = (fun x : ℝ => η * φ + x) ∘ L := by
    funext z
    rw [noisyTerminal_eq_linear η φ n T B hn hT hB z]
    simp only [Function.comp_apply, L, Fintype.sum_sum_type, terminalCoeff]
    ring
  rw [hY, ← Measure.map_map (by fun_prop) hL]
  change ((Measure.pi fun _ : noiseIndex n T B => gaussianReal 0 1).map
    (fun z => ∑ k, z k * terminalCoeff η n T B k)).map (fun x : ℝ => η * φ + x) = _
  rw [Programs.Stab.map_sum_gaussian, terminalCoeff_sq η n T B hn hT hB,
    gaussianReal_map_const_add, zero_add]

/-- Positive-width and positive-duration executions are not deterministic; the stochastic duration limit retains η². -/
theorem noisyTerminal_nonatomic (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T)
    (hB : 0 < B) (x : ℝ) :
    (noiseLaw n T B) {z | noisyTerminal η φ n T B z = x} = 0 := by
  have hmeas := measurable_noisyTerminal η φ n T B hn hT hB
  have hpos : 0 < 1 / (n : ℝ) + η ^ 2 := by positivity
  let := nullSingletonClass_gaussianReal (μ := η * φ)
    (v := (1 / (n : ℝ) + η ^ 2).toNNReal) (ne_of_gt (Real.toNNReal_pos.mpr hpos))
  change noiseLaw n T B ((noisyTerminal η φ n T B) ⁻¹' {x}) = 0
  rw [← Measure.map_apply hmeas (measurableSet_singleton x), noisyTerminal_law η φ n T B hn hT hB]
  exact measure_singleton x

/-- The actual network's variance does not vanish with duration or batch size. -/
theorem noisyTerminal_variance (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T) (hB : 0 < B) :
    Var[noisyTerminal η φ n T B; noiseLaw n T B] = 1 / (n : ℝ) + η ^ 2 := by
  rw [← variance_id_map (measurable_noisyTerminal η φ n T B hn hT hB).aemeasurable,
    noisyTerminal_law η φ n T B hn hT hB, variance_id_gaussianReal,
    Real.coe_toNNReal _ (by positivity)]

/-- On every growing width ray and arbitrary positive duration/batch rays, stochastic duration variance tends to η². -/
theorem noisyTerminal_variance_limit (η φ : ℝ) (N T B : ℕ → ℕ) (hN : Tendsto N atTop atTop)
    (hNpos : ∀ k, 0 < N k) (hT : ∀ k, 0 < T k) (hB : ∀ k, 0 < B k) :
    Tendsto (fun k => Var[noisyTerminal η φ (N k) (T k) (B k); noiseLaw (N k) (T k) (B k)])
      atTop (𝓝 (η ^ 2)) := by
  simp_rw [noisyTerminal_variance η φ (N _) (T _) (B _) (hNpos _) (hT _) (hB _)]
  have h := (tendsto_const_div_atTop_nhds_zero_nat (1 : ℝ)).comp hN
  simpa only [zero_add, Function.comp_apply] using h.add_const (η ^ 2)

/-- The limiting endpoint uses the identical minibatch noises, with the finite-width init fluctuation removed. -/
def noiseLimit (η φ : ℝ) (n T B : ℕ) (z : noiseIndex n T B → ℝ) : ℝ :=
  η * φ + ∑ p : Fin T × Fin B, z (Sum.inr p) * (η / (Real.sqrt B * Real.sqrt T))

/-- The coupled endpoint has law `N(ηφ,η²)`, nondegenerate whenever `η ≠ 0`. -/
theorem noiseLimit_law (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T) (hB : 0 < B) :
    (noiseLaw n T B).map (noiseLimit η φ n T B) = gaussianReal (η * φ) (η ^ 2).toNNReal := by
  let c : noiseIndex n T B → ℝ := Sum.elim (fun _ => 0) (fun _ => η / (Real.sqrt B * Real.sqrt T))
  let L : (noiseIndex n T B → ℝ) → ℝ := fun z => ∑ k, z k * c k
  have hL : Measurable L := by fun_prop
  have hY : noiseLimit η φ n T B = (fun x : ℝ => η * φ + x) ∘ L := by
    funext z
    simp only [noiseLimit, Function.comp_apply, L, Fintype.sum_sum_type, c,
      Sum.elim_inl, Sum.elim_inr, mul_zero, Finset.sum_const_zero, zero_add]
  have hc : ∑ k, c k ^ 2 = η ^ 2 := by
    rw [Fintype.sum_sum_type]
    simp only [c, Sum.elim_inl, Sum.elim_inr, zero_pow two_ne_zero, Finset.sum_const_zero, zero_add]
    have h := terminalCoeff_sq η n T B hn hT hB
    rw [Fintype.sum_sum_type] at h
    have hi : ∑ k, initCoeff n T k ^ 2 = 1 / (n : ℝ) := initOutput_coeff_sq T hn
    change (∑ k, initCoeff n T k ^ 2) + (∑ _p : Fin T × Fin B, (η / (Real.sqrt B * Real.sqrt T)) ^ 2) = _ at h
    rw [hi] at h
    linarith
  rw [hY, ← Measure.map_map (by fun_prop) hL]
  change ((Measure.pi fun _ : noiseIndex n T B => gaussianReal 0 1).map
    (fun z => ∑ k, z k * c k)).map (fun x : ℝ => η * φ + x) = _
  rw [Programs.Stab.map_sum_gaussian, hc, gaussianReal_map_const_add, zero_add]

/-- The limiting endpoint is genuinely random for nonzero learning rate. -/
theorem noiseLimit_nonatomic (η φ : ℝ) (hη : η ≠ 0) (n T B : ℕ)
    (hn : 0 < n) (hT : 0 < T) (hB : 0 < B) (x : ℝ) :
    noiseLaw n T B {z | noiseLimit η φ n T B z = x} = 0 := by
  have hmeas : Measurable (noiseLimit η φ n T B) := by unfold noiseLimit; fun_prop
  let := nullSingletonClass_gaussianReal (μ := η * φ)
    (v := (η ^ 2).toNNReal) (ne_of_gt (Real.toNNReal_pos.mpr (sq_pos_of_ne_zero hη)))
  change noiseLaw n T B ((noiseLimit η φ n T B) ⁻¹' {x}) = 0
  rw [← Measure.map_apply hmeas (measurableSet_singleton x), noiseLimit_law η φ n T B hn hT hB]
  exact measure_singleton x

/-- Width error under the shared minibatch coupling is exactly the Gaussian initialization error. -/
theorem noisyTerminal_error_law (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T) (hB : 0 < B) :
    (noiseLaw n T B).map (fun z => noisyTerminal η φ n T B z - noiseLimit η φ n T B z) =
      gaussianReal 0 (1 / (n : ℝ)).toNNReal := by
  let c : noiseIndex n T B → ℝ := Sum.elim (initCoeff n T) (fun _ => 0)
  have hY : (fun z => noisyTerminal η φ n T B z - noiseLimit η φ n T B z) =
      fun z => ∑ k, z k * c k := by
    funext z
    rw [noisyTerminal_eq_linear η φ n T B hn hT hB z]
    simp only [noiseLimit, Fintype.sum_sum_type, c, Sum.elim_inl, Sum.elim_inr, mul_zero,
      Finset.sum_const_zero, add_zero]
    ring
  have hc : ∑ k, c k ^ 2 = 1 / (n : ℝ) := by
    rw [Fintype.sum_sum_type]
    simpa only [c, Sum.elim_inl, Sum.elim_inr, zero_pow two_ne_zero, Finset.sum_const_zero,
      add_zero, initCoeff] using initOutput_coeff_sq T hn
  rw [hY, noiseLaw, Programs.Stab.map_sum_gaussian, hc]

/-- An explicit duration/batch-independent coupling bound for the executed noisy network. -/
theorem noisyTerminal_coupling_tail (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T)
    (hB : 0 < B) {ε : ℝ} (hε : 0 < ε) :
    noiseLaw n T B {z | ε ≤ |noisyTerminal η φ n T B z - noiseLimit η φ n T B z|} ≤
      ENNReal.ofReal (1 / ((n : ℝ) * ε ^ 2)) := by
  have hmeas : Measurable (fun z => noisyTerminal η φ n T B z - noiseLimit η φ n T B z) :=
    (measurable_noisyTerminal η φ n T B hn hT hB).sub (by unfold noiseLimit; fun_prop)
  have hset : MeasurableSet {x : ℝ | ε ≤ |x|} :=
    measurableSet_le measurable_const measurable_id.abs
  have hcheb := meas_ge_le_variance_div_sq
    (memLp_id_gaussianReal (μ := 0) (v := (1 / (n : ℝ)).toNNReal) (2 : NNReal)) hε
  simp only [variance_id_gaussianReal, id_eq, integral_id_gaussianReal, sub_zero] at hcheb
  rw [Real.coe_toNNReal (1 / (n : ℝ)) (by positivity), div_div] at hcheb
  calc
    noiseLaw n T B {z | ε ≤ |noisyTerminal η φ n T B z - noiseLimit η φ n T B z|} =
        ((noiseLaw n T B).map (fun z => noisyTerminal η φ n T B z - noiseLimit η φ n T B z))
          {x | ε ≤ |x|} := (Measure.map_apply hmeas hset).symm
    _ = gaussianReal 0 (1 / (n : ℝ)).toNNReal {x | ε ≤ |x|} := by
      rw [noisyTerminal_error_law η φ n T B hn hT hB]
    _ ≤ _ := hcheb

/-- The coupled endpoint limit holds jointly on every growing width ray, with arbitrary positive T and B. -/
theorem noisyTerminal_coupling_limit (η φ : ℝ) (N T B : ℕ → ℕ) (hN : Tendsto N atTop atTop)
    (hNpos : ∀ k, 0 < N k) (hT : ∀ k, 0 < T k) (hB : ∀ k, 0 < B k)
    {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun k => noiseLaw (N k) (T k) (B k) {z |
      ε ≤ |noisyTerminal η φ (N k) (T k) (B k) z - noiseLimit η φ (N k) (T k) (B k) z|})
      atTop (𝓝 0) := by
  have hb : Tendsto (fun k => ENNReal.ofReal (1 / ((N k : ℝ) * ε ^ 2))) atTop (𝓝 0) := by
    rw [← ENNReal.ofReal_zero]
    apply ENNReal.tendsto_ofReal
    have h := (tendsto_const_div_atTop_nhds_zero_nat (1 / ε ^ 2)).comp hN
    simpa only [Function.comp_def, div_div, mul_comm (ε ^ 2)] using h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hb (fun _ => zero_le) ?_
  intro k
  exact noisyTerminal_coupling_tail η φ (N k) (T k) (B k) (hNpos k) (hT k) (hB k) hε

/-- Executed trajectory: T sampled minibatches, then zero sample noise with the same mean force. -/
def noisyPath (η φ : ℝ) (n T B : ℕ) (z : noiseIndex n T B → ℝ) (t : ℕ) : ℝ :=
  noisyOut (η * Real.sqrt B / Real.sqrt T) (noisyGradient φ z) T (fun k => z (Sum.inl k)) t

/-- The limiting trajectory keeps the same sample gradients and starts from zero output. -/
def noiseLimitPath (η φ : ℝ) (n T B : ℕ) (z : noiseIndex n T B → ℝ) (t : ℕ) : ℝ :=
  -(η * Real.sqrt B / Real.sqrt T) * ∑ s ∈ range t, noisyGradient φ z s

lemma noisyPath_error (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T) (hB : 0 < B)
    (z : noiseIndex n T B → ℝ) (t : ℕ) :
    noisyPath η φ n T B z t - noiseLimitPath η φ n T B z t =
      noisyTerminal η φ n T B z - noiseLimit η φ n T B z := by
  rw [noisyPath, noisyOut_sum _ _ _ hn, initOutput_eq, noisyTerminal_eq_linear η φ n T B hn hT hB z]
  simp only [noiseLimitPath, noiseLimit, initCoeff]
  ring

lemma noiseLimitPath_terminal (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T) (hB : 0 < B)
    (z : noiseIndex n T B → ℝ) : noiseLimitPath η φ n T B z T = noiseLimit η φ n T B z := by
  have h := noisyPath_error η φ n T B hn hT hB z T
  change noisyTerminal η φ n T B z - noiseLimitPath η φ n T B z T = _ at h
  linarith

/-- Coupling through every sampled minibatch and the stated zero-noise continuation, uniformly in T and B. -/
theorem noisyPath_uniform_tail (η φ : ℝ) (n T B : ℕ) (hn : 0 < n) (hT : 0 < T)
    (hB : 0 < B) {ε : ℝ} (hε : 0 < ε) :
    noiseLaw n T B {z | ∃ t : ℕ, ε ≤ |noisyPath η φ n T B z t - noiseLimitPath η φ n T B z t|} ≤
      ENNReal.ofReal (1 / ((n : ℝ) * ε ^ 2)) := by
  simp_rw [noisyPath_error η φ n T B hn hT hB]
  simp only [exists_const]
  exact noisyTerminal_coupling_tail η φ n T B hn hT hB hε

/-- Uniform width convergence along arbitrary positive duration/batch rays, with zero sample noise after T. -/
theorem noisyPath_uniform_limit (η φ : ℝ) (N T B : ℕ → ℕ) (hN : Tendsto N atTop atTop)
    (hNpos : ∀ k, 0 < N k) (hT : ∀ k, 0 < T k) (hB : ∀ k, 0 < B k)
    {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun k => noiseLaw (N k) (T k) (B k) {z | ∃ t : ℕ,
      ε ≤ |noisyPath η φ (N k) (T k) (B k) z t - noiseLimitPath η φ (N k) (T k) (B k) z t|})
      atTop (𝓝 0) := by
  simp_rw [noisyPath_error η φ (N _) (T _) (B _) (hNpos _) (hT _) (hB _)]
  simp only [exists_const]
  exact noisyTerminal_coupling_limit η φ N T B hN hNpos hT hB hε

#print axioms noiseLimit_law
#print axioms noiseLimit_nonatomic
#print axioms noisyTerminal_law
#print axioms noisyTerminal_nonatomic
#print axioms noisyTerminal_variance
#print axioms noisyTerminal_variance_limit
#print axioms noisyTerminal_error_law
#print axioms noisyTerminal_coupling_tail
#print axioms noisyTerminal_coupling_limit
#print axioms noisyPath_uniform_tail
#print axioms noisyPath_uniform_limit

end TensorEngine.LongTraining
