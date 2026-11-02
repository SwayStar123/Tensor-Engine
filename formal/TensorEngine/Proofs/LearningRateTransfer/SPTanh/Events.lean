/- Explicit finite-n bounds for the SP tanh network at its Gaussian initialisation `init Ws`, by Chebyshev and
   conditioning (Fubini over the product law of `SP.gaussianArrays_law`): the kernel LLN, the readout's second
   and fourth moments, the hidden operator norm, the readout's tail and its atoms. -/
import TensorEngine.Proofs.LearningRateTransfer.SPTanh.Gaussian
import TensorEngine.Proofs.LearningRateTransferSPGaussian
import TensorEngine.Proofs.Programs.Stability.OpNorm

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPTanh

open Programs

variable {n : ℕ}

/-! ### From `matsLaw` to the product law -/

/-- The law of (u, W, g) = (column 1, block 0, column 2). -/
abbrev initLaw (n : ℕ) : Measure (((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ)) :=
  ((stdPi n).prod (Limits.weightLaw n n)).prod (stdPi n)

/-- The parameters u, A = W / √n, v = g / √n. -/
def ofArrays (z : ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ)) : Par n where
  u := z.1.1
  A i j := z.1.2 i j / Real.sqrt n
  v i := z.2 i / Real.sqrt n

lemma matsLaw_init_le (S : Set (Par n)) :
    matsLaw 3 n {Ws | init Ws ∈ S} ≤ initLaw n (ofArrays ⁻¹' S) := by
  rw [initLaw, ← SP.gaussianArrays_law (M := 3) 0 1 2 (by decide) (by decide) (by decide) n]
  exact Measure.le_map_apply (μ := matsLaw 3 n) (SP.measurable_gaussianArrays 0 1 2 n).aemeasurable
    (ofArrays ⁻¹' S)

lemma initLaw_snd (T : Set (Fin n → ℝ)) : initLaw n {z | z.2 ∈ T} = stdPi n T := by
  rw [show {z : ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ) | z.2 ∈ T} = Set.univ ×ˢ T by
    ext; simp, Measure.prod_prod, measure_univ, one_mul]

lemma initLaw_fst (T : Set ((Fin n → ℝ) × (Fin n → Fin n → ℝ))) :
    initLaw n {z | z.1 ∈ T} = ((stdPi n).prod (Limits.weightLaw n n)) T := by
  rw [show {z : ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ) | z.1 ∈ T} = T ×ˢ Set.univ by
    ext; simp, Measure.prod_prod, measure_univ, mul_one]

lemma initLaw_u (T : Set (Fin n → ℝ)) : initLaw n {z | z.1.1 ∈ T} = stdPi n T := by
  rw [show {z : ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ) | z.1.1 ∈ T}
      = {z | z.1 ∈ T ×ˢ Set.univ} by ext; simp,
    initLaw_fst, Measure.prod_prod, measure_univ, mul_one]

/-- h = A a with a = tanh u, as the executed linear op on W. -/
lemma pre_ofArrays (z : ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ)) :
    pre (ofArrays z) = Ops.linear (1 / Real.sqrt n) z.1.2 (fun j => Real.tanh (z.1.1 j)) := by
  funext i
  simp only [pre, feat, ofArrays, Ops.linear_apply, sum_mul]
  refine sum_congr rfl fun j _ => ?_
  ring

lemma measurable_pre_ofArrays (i : Fin n) : Measurable fun z => pre (ofArrays (n := n) z) i := by
  simp only [pre_ofArrays, Ops.linear_apply]
  fun_prop

lemma measurable_readout (c : Fin n → ℝ) : Measurable fun g : Fin n → ℝ => ∑ i, g i / Real.sqrt n * c i := by
  fun_prop

lemma measurable_out_ofArrays : Measurable fun z => out (ofArrays (n := n) z) := by
  simp only [out]
  have := measurable_pre_ofArrays (n := n)
  fun_prop

/-- Σ_i c_i g_i / √n with g ~ N(0, I) is N(0, ‖c‖² / n). -/
lemma readout_map (c : Fin n → ℝ) :
    (stdPi n).map (fun g => ∑ i, g i / Real.sqrt n * c i)
      = gaussianReal 0 ((∑ i, c i ^ 2) / n).toNNReal := by
  have h := Limits.map_row_gaussian (1 / Real.sqrt n) c
  have hf : (fun g : Fin n → ℝ => ∑ i, g i / Real.sqrt n * c i)
      = fun g => (∑ i, g i * c i) * (1 / Real.sqrt n) := by
    funext g
    rw [sum_mul]
    refine sum_congr rfl fun i _ => ?_
    ring
  rw [div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg n), one_div_mul_eq_div] at h
  rw [hf]
  exact h

lemma sum_tanh_sq_le_card (x : Fin n → ℝ) : ∑ i, Real.tanh (x i) ^ 2 ≤ n := by
  calc ∑ i, Real.tanh (x i) ^ 2 ≤ ∑ _i : Fin n, (1 : ℝ) :=
        sum_le_sum fun i _ => Programs.GenX.tanh_sq_le_one _
    _ = n := by simp

/-- A coordinate of a non-degenerate centred Gaussian vector vanishes with probability 0. -/
lemma pi_coord_eq_zero {V : NNReal} (hV : V ≠ 0) (i₀ : Fin n) :
    (Measure.pi fun _ : Fin n => gaussianReal 0 V) {y | y i₀ = 0} = 0 := by
  have := nullSingletonClass_gaussianReal (μ := 0) hV
  rw [show {y : Fin n → ℝ | y i₀ = 0} = Function.eval i₀ ⁻¹' {0} from rfl,
    (measurePreserving_eval _ i₀).measure_preimage (measurableSet_singleton 0).nullMeasurableSet]
  exact measure_singleton 0

/-! ### The readout -/

theorem prob_v2 (hn : 0 < n) :
    matsLaw 3 n {Ws | 4 < ∑ i, (init Ws).v i ^ 2} ≤ ENNReal.ofReal (1 / n) := by
  refine (matsLaw_init_le {θ | 4 < ∑ i, θ.v i ^ 2}).trans ?_
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hsub : ofArrays ⁻¹' {θ : Par n | 4 < ∑ i, θ.v i ^ 2}
      ⊆ {z | z.2 ∈ {g : Fin n → ℝ | 3 ≤ |(∑ i, g i ^ 2) / n - ∫ x, x ^ 2 ∂gaussianReal 0 1|}} := by
    intro z hz
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, ofArrays, div_pow, Real.sq_sqrt hn'.le,
      ← sum_div] at hz ⊢
    rw [integral_sq_std]
    exact le_abs.2 (Or.inl (by linarith))
  refine (measure_mono hsub).trans ?_
  rw [initLaw_snd]
  refine (iid_chebyshev (gaussianReal 0 1) (ψ := fun x => x ^ 2) (by fun_prop) ?_ hn
    (by norm_num)).trans ?_
  · simpa using Limits.memLp_two_of_growth (f := fun x : ℝ => x ^ 2) (measurable_id.pow_const 2) (C := 1)
      (p := 2) (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) 1
  refine ENNReal.ofReal_le_ofReal ?_
  have h4 : ∫ x, (x ^ 2) ^ 2 ∂gaussianReal 0 1 = 3 := by
    simpa [← pow_mul] using Limits.integral_pow_four_gaussianReal 1
  rw [h4, div_le_div_iff₀ (by positivity) hn']
  nlinarith

theorem prob_v4 (hn : 0 < n) :
    matsLaw 3 n {Ws | 4 < (n : ℝ) * ∑ i, (init Ws).v i ^ 4} ≤ ENNReal.ofReal (105 / n) := by
  refine (matsLaw_init_le {θ | 4 < (n : ℝ) * ∑ i, θ.v i ^ 4}).trans ?_
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hsub : ofArrays ⁻¹' {θ : Par n | 4 < (n : ℝ) * ∑ i, θ.v i ^ 4}
      ⊆ {z | z.2 ∈ {g : Fin n → ℝ | 1 ≤ |(∑ i, g i ^ 4) / n - ∫ x, x ^ 4 ∂gaussianReal 0 1|}} := by
    intro z hz
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, ofArrays, div_pow] at hz ⊢
    have h4 : Real.sqrt n ^ 4 = (n : ℝ) ^ 2 := by
      rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, Real.sq_sqrt hn'.le]
    rw [h4, ← sum_div, mul_div_assoc', sq, mul_div_mul_left _ _ hn'.ne'] at hz
    rw [Limits.integral_pow_four_gaussianReal 1]
    exact le_abs.2 (Or.inl (by simp at hz ⊢; linarith))
  refine (measure_mono hsub).trans ?_
  rw [initLaw_snd]
  refine (iid_chebyshev (gaussianReal 0 1) (ψ := fun x => x ^ 4) (by fun_prop) ?_ hn one_pos).trans ?_
  · exact Limits.memLp_two_of_growth (f := fun x : ℝ => x ^ 4) (measurable_id.pow_const 4) (C := 1)
      (p := 4) (fun y => by rw [abs_pow, one_mul]; linarith [pow_nonneg (abs_nonneg y) 4]) 1
  refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
  rw [show ∫ x, (x ^ 4) ^ 2 ∂gaussianReal 0 1 = 105 by
    simpa [← pow_mul] using integral_pow_eight_std]
  ring

/-- Readout tail: given (u, A), F ~ N(0, ‖tanh h‖² / n) with variance ≤ 1. -/
theorem prob_out (hn : 0 < n) {s : ℝ} (hs : 0 < s) :
    matsLaw 3 n {Ws | s ≤ |out (init Ws)|} ≤ ENNReal.ofReal (1 / s ^ 2) := by
  refine (matsLaw_init_le {θ | s ≤ |out θ|}).trans ?_
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hE : MeasurableSet (ofArrays ⁻¹' {θ : Par n | s ≤ |out θ|}) :=
    measurableSet_le measurable_const measurable_out_ofArrays.abs
  rw [Measure.prod_apply hE]
  refine (lintegral_mono fun x => (?_ : _ ≤ ENNReal.ofReal (1 / s ^ 2))).trans ?_
  swap
  · rw [lintegral_const, measure_univ, mul_one]
  set c : Fin n → ℝ := fun i => Real.tanh (pre (ofArrays (x, 0)) i)
  have hslice : Prod.mk x ⁻¹' (ofArrays ⁻¹' {θ : Par n | s ≤ |out θ|})
      = (fun g => ∑ i, g i / Real.sqrt n * c i) ⁻¹'
          {y | s ≤ |y - ∫ y, y ∂gaussianReal 0 ((∑ i, c i ^ 2) / n).toNNReal|} := by
    ext g
    simp [out, ofArrays, c, pre, feat, integral_id_gaussianReal]
  rw [hslice]
  refine (Measure.le_map_apply (measurable_readout c).aemeasurable _).trans ?_
  rw [readout_map]
  refine (meas_ge_le_variance_div_sq (memLp_id_gaussianReal' 2 (by simp)) hs).trans ?_
  rw [variance_id_gaussianReal]
  refine ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right ?_ (sq_nonneg s))
  rw [Real.coe_toNNReal _ (by positivity), div_le_one hn']
  exact sum_tanh_sq_le_card _

/-- The readout has no atom on the event of non-zero features. -/
theorem prob_out_atom (hn : 0 < n) (y : ℝ) :
    matsLaw 3 n {Ws | out (init Ws) = y ∧ ∑ i, Real.tanh (pre (init Ws) i) ^ 2 ≠ 0} = 0 := by
  refine le_antisymm ((matsLaw_init_le
    {θ | out θ = y ∧ ∑ i, Real.tanh (pre θ i) ^ 2 ≠ 0}).trans (le_of_eq ?_)) zero_le
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hE : MeasurableSet (ofArrays ⁻¹' {θ : Par n | out θ = y ∧ ∑ i, Real.tanh (pre θ i) ^ 2 ≠ 0}) :=
    (measurableSet_eq_fun measurable_out_ofArrays measurable_const).inter
      (measurableSet_eq_fun (by have := measurable_pre_ofArrays (n := n); fun_prop) measurable_const).compl
  rw [Measure.prod_apply hE]
  refine lintegral_eq_zero_of_ae_eq_zero (ae_of_all _ fun x => ?_)
  set c : Fin n → ℝ := fun i => Real.tanh (pre (ofArrays (x, 0)) i)
  by_cases hc : ∑ i, c i ^ 2 = 0
  · convert measure_empty (μ := stdPi n)
    ext g
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_and, not_not]
    exact fun _ => hc
  · have hV : ((∑ i, c i ^ 2) / n).toNNReal ≠ 0 :=
      (Real.toNNReal_pos.2 (div_pos (lt_of_le_of_ne (sum_nonneg fun i _ => sq_nonneg _) (Ne.symm hc))
        hn')).ne'
    have := nullSingletonClass_gaussianReal (μ := 0) hV
    refine le_antisymm ?_ zero_le
    calc stdPi n (Prod.mk x ⁻¹'
          (ofArrays ⁻¹' {θ : Par n | out θ = y ∧ ∑ i, Real.tanh (pre θ i) ^ 2 ≠ 0}))
        ≤ stdPi n ((fun g => ∑ i, g i / Real.sqrt n * c i) ⁻¹' {y}) := by
          refine measure_mono fun g hg => ?_
          simp only [Set.mem_preimage, Set.mem_ofPred_eq, Set.mem_singleton_iff] at hg ⊢
          rw [← hg.1]
          simp [out, ofArrays, c, pre, feat]
      _ ≤ (stdPi n).map (fun g => ∑ i, g i / Real.sqrt n * c i) {y} :=
          Measure.le_map_apply (measurable_readout c).aemeasurable _
      _ = 0 := by rw [readout_map, measure_singleton]

/-! ### The hidden layer -/

lemma pow_eighty_one_exp_le (hn : 0 < n) : (81 * Real.exp (-8)) ^ n ≤ 1 / n := by
  have h2 : (5 : ℝ) ≤ Real.exp 2 := by
    have := Real.quadratic_le_exp_of_nonneg (x := 2) (by norm_num)
    linarith
  have h8 : (162 : ℝ) ≤ Real.exp 8 := by
    have : Real.exp 8 = Real.exp 2 ^ 4 := by rw [← Real.exp_nat_mul]; norm_num
    rw [this]
    nlinarith [pow_le_pow_left₀ (by norm_num) h2 4]
  have hr : 81 * Real.exp (-8) ≤ 1 / 2 := by
    rw [Real.exp_neg, ← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos 8)]
    linarith
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have h2n : (n : ℝ) ≤ 2 ^ n := by exact_mod_cast Nat.lt_two_pow_self.le
  calc (81 * Real.exp (-8)) ^ n ≤ (1 / 2) ^ n := pow_le_pow_left₀ (by positivity) hr n
    _ = 1 / 2 ^ n := by rw [one_div_pow]
    _ ≤ 1 / n := one_div_le_one_div_of_le hn' h2n

theorem prob_op (hn : 0 < n) : matsLaw 3 n {Ws | ¬ Stab.OpNormLe (init Ws).A 8} ≤ ENNReal.ofReal (1 / n) :=
  (Stab.opNorm_bad_le 3 0 n).trans (ENNReal.ofReal_le_ofReal (pow_eighty_one_exp_le hn))

/-- The features vanish only if u₀ = 0 or (A a)₀ = 0, both null events. -/
theorem prob_features_zero (hn : 0 < n) :
    matsLaw 3 n {Ws | ∑ i, Real.tanh (pre (init Ws) i) ^ 2 = 0} = 0 := by
  refine le_antisymm ((matsLaw_init_le {θ | ∑ i, Real.tanh (pre θ i) ^ 2 = 0}).trans (le_of_eq ?_)) zero_le
  set i₀ : Fin n := ⟨0, hn⟩
  let E : Set ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) :=
    {x | Ops.linear (1 / Real.sqrt n) x.2 (fun j => Real.tanh (x.1 j)) i₀ = 0}
  have hE : MeasurableSet E := by
    refine measurableSet_eq_fun ?_ measurable_const
    simp only [Ops.linear_apply]
    fun_prop
  have hsub : ofArrays ⁻¹' {θ : Par n | ∑ i, Real.tanh (pre θ i) ^ 2 = 0} ⊆ {z | z.1 ∈ E} := by
    intro z hz
    simp only [Set.mem_preimage, Set.mem_ofPred_eq] at hz
    have h0 := (sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg (Real.tanh (pre (ofArrays z) i))).1 hz i₀
      (mem_univ _)
    have ht : Real.tanh (pre (ofArrays z) i₀) = 0 := pow_eq_zero_iff (by norm_num) |>.1 h0
    rw [Real.tanh_eq_sinh_div_cosh, div_eq_zero_iff, Real.sinh_eq_zero] at ht
    have hp := ht.resolve_right (Real.cosh_pos _).ne'
    rw [pre_ofArrays] at hp
    exact hp
  refine le_antisymm ((measure_mono hsub).trans ?_) zero_le
  rw [initLaw_fst, Measure.prod_apply hE]
  have hu : ∀ᵐ u ∂stdPi n, u i₀ ≠ 0 := by
    have h0 : stdPi n {y | y i₀ = 0} = 0 := pi_coord_eq_zero one_ne_zero i₀
    rw [ae_iff]
    simpa using h0
  refine le_of_eq (lintegral_eq_zero_of_ae_eq_zero ?_)
  filter_upwards [hu] with u hu
  set a : Fin n → ℝ := fun j => Real.tanh (u j)
  have ha : 0 < ∑ j, a j ^ 2 := by
    refine lt_of_lt_of_le ?_ (single_le_sum (fun j _ => sq_nonneg (a j)) (mem_univ i₀))
    refine pow_two_pos_of_ne_zero ?_
    simp only [a, Real.tanh_eq_sinh_div_cosh, ne_eq, div_eq_zero_iff, Real.sinh_eq_zero, not_or]
    exact ⟨hu, (Real.cosh_pos _).ne'⟩
  have hV : ((1 / Real.sqrt n) ^ 2 * ∑ j, a j ^ 2).toNNReal ≠ 0 := by
    refine (Real.toNNReal_pos.2 (mul_pos (pow_pos ?_ 2) ha)).ne'
    exact one_div_pos.2 (Real.sqrt_pos.2 (Nat.cast_pos.2 hn))
  have hL : Measurable fun W : Fin n → Fin n → ℝ => Ops.linear (1 / Real.sqrt n) W a := by
    refine measurable_pi_iff.2 fun i => ?_
    simp only [Ops.linear_apply]
    fun_prop
  refine le_antisymm ?_ zero_le
  calc Limits.weightLaw n n (Prod.mk u ⁻¹' E)
      ≤ (Limits.weightLaw n n).map (fun W => Ops.linear (1 / Real.sqrt n) W a) {y | y i₀ = 0} :=
        Measure.le_map_apply (μ := Limits.weightLaw n n) hL.aemeasurable {y | y i₀ = 0}
    _ = 0 := by rw [Limits.map_linear_gaussian, pi_coord_eq_zero hV]

/-! ### The kernel -/

/-- Q = ‖tanh u‖² / n, the variance of each hidden pre-activation given u. -/
def inputMs (u : Fin n → ℝ) : ℝ := (∑ j, Real.tanh (u j) ^ 2) / n

lemma inputMs_nonneg (u : Fin n → ℝ) : 0 ≤ inputMs u :=
  div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n)

lemma inputMs_le_one (hn : 0 < n) (u : Fin n → ℝ) : inputMs u ≤ 1 :=
  (div_le_one (Nat.cast_pos.2 hn)).2 (sum_tanh_sq_le_card u)

/-- (‖tanh h‖² + ‖p‖² ‖a‖²) / n is the average of ψ_Q(h_i, g_i). -/
lemma kernelStat_ofArrays (hn : 0 < n) (z : ((Fin n → ℝ) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ)) :
    (∑ i, Real.tanh (pre (ofArrays z) i) ^ 2
      + (∑ i, bpre (ofArrays z) i ^ 2) * ∑ j, feat (ofArrays z) j ^ 2) / n
      = (∑ i, kerTerm (inputMs z.1.1) (pre (ofArrays z) i, z.2 i)) / n := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  set h := pre (ofArrays z)
  have hp : ∀ i, bpre (ofArrays z) i ^ 2 = d (h i) ^ 2 * z.2 i ^ 2 / n := fun i => by
    simp only [bpre, ofArrays, h]
    rw [mul_pow, div_pow, Real.sq_sqrt hn'.le]
    ring
  simp only [hp]
  rw [← sum_div]
  simp only [kerTerm, sum_add_distrib, ← mul_sum, inputMs, feat, ofArrays]
  ring

lemma kerLip_pos : 0 < kerLip := by
  unfold kerLip
  have := Real.sqrt_pos.2 q_pos
  positivity

/-- The kernel's LLN, P(|(‖tanh h‖² + ‖p‖² ‖a‖²) / n − K| ≥ ε) ≤ kernelProbConst / (n ε²): given u the pairs
    (h_i, g_i) are iid, so Chebyshev bounds the deviation from χ(Q) + Q β(Q); Chebyshev for Q = ‖tanh u‖² / n
    and the variance comparison bound its distance to K. -/
theorem prob_kernel (hn : 0 < n) {ε : ℝ} (hε : 0 < ε) :
    matsLaw 3 n {Ws | ε ≤ |(∑ i, Real.tanh (pre (init Ws) i) ^ 2
      + (∑ i, bpre (init Ws) i ^ 2) * ∑ j, feat (init Ws) j ^ 2) / n - K|}
      ≤ ENNReal.ofReal (kernelProbConst / (n * ε ^ 2)) := by
  refine (matsLaw_init_le {θ | ε ≤ |(∑ i, Real.tanh (pre θ i) ^ 2
      + (∑ i, bpre θ i ^ 2) * ∑ j, feat θ j ^ 2) / n - K|}).trans ?_
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hc := kerLip_pos
  let lin : (Fin n → ℝ) → (Fin n → Fin n → ℝ) → Fin n → ℝ :=
    fun u W => Ops.linear (1 / Real.sqrt n) W fun j => Real.tanh (u j)
  let E1 : Set ((Fin n → ℝ) × ((Fin n → Fin n → ℝ) × (Fin n → ℝ))) :=
    {x | ε / 2 ≤ |(∑ i, kerTerm (inputMs x.1) (lin x.1 x.2.1 i, x.2.2 i)) / n
      - (chi (inputMs x.1) + inputMs x.1 * beta (inputMs x.1))|}
  let E2 : Set (Fin n → ℝ) :=
    {u | ε / (2 * kerLip) ≤ |(∑ j, Real.tanh (u j) ^ 2) / n - ∫ x, Real.tanh x ^ 2 ∂gaussianReal 0 1|}
  have hsub : ofArrays ⁻¹' {θ : Par n | ε ≤ |(∑ i, Real.tanh (pre θ i) ^ 2
      + (∑ i, bpre θ i ^ 2) * ∑ j, feat θ j ^ 2) / n - K|}
      ⊆ MeasurableEquiv.prodAssoc ⁻¹' E1 ∪ {z | z.1.1 ∈ E2} := by
    intro z hz
    simp only [Set.mem_preimage, Set.mem_ofPred_eq] at hz
    rw [kernelStat_ofArrays hn z, pre_ofArrays] at hz
    by_contra hcon
    simp only [Set.mem_union, not_or, Set.mem_preimage, Set.mem_ofPred_eq, not_le, E1, E2,
      MeasurableEquiv.prodAssoc, MeasurableEquiv.coe_mk, Equiv.prodAssoc_apply] at hcon
    obtain ⟨h1, h2⟩ := hcon
    have hm := abs_mean_sub_K_le (inputMs_nonneg z.1.1)
    have h2' : kerLip * |inputMs z.1.1 - q| < ε / 2 := by
      rw [lt_div_iff₀ (by positivity : (0 : ℝ) < 2 * kerLip)] at h2
      unfold inputMs q
      linarith
    have := abs_sub_le ((∑ i, kerTerm (inputMs z.1.1) (lin z.1.1 z.1.2 i, z.2 i)) / n)
      (chi (inputMs z.1.1) + inputMs z.1.1 * beta (inputMs z.1.1)) K
    linarith
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ?_)
  have hP1 : initLaw n (MeasurableEquiv.prodAssoc ⁻¹' E1) ≤ ENNReal.ofReal (24 / (n * ε ^ 2)) := by
    have hE1 : MeasurableSet E1 := by
      have := continuous_chi.measurable
      have := continuous_beta.measurable
      refine measurableSet_le measurable_const ?_
      simp only [kerTerm, inputMs, lin, Ops.linear_apply]
      fun_prop
    rw [(measurePreserving_prodAssoc (stdPi n) (Limits.weightLaw n n) (stdPi n)).measure_preimage_equiv,
      Measure.prod_apply hE1]
    refine (lintegral_mono fun u => (?_ : _ ≤ ENNReal.ofReal (24 / (n * ε ^ 2)))).trans ?_
    swap
    · rw [lintegral_const, measure_univ, mul_one]
    set Q := inputMs u
    have hlaw : ((Limits.weightLaw n n).prod (stdPi n)).map (fun p i => (lin u p.1 i, p.2 i))
        = Measure.pi fun _ : Fin n => pairLaw Q := by
      rw [pair_law, div_pow, one_pow, Real.sq_sqrt hn'.le, one_div_mul_eq_div]
      rfl
    have hL : Measurable fun p : (Fin n → Fin n → ℝ) × (Fin n → ℝ) => fun i => (lin u p.1 i, p.2 i) := by
      refine measurable_pi_iff.2 fun i => ?_
      simp only [lin, Ops.linear_apply]
      fun_prop
    calc ((Limits.weightLaw n n).prod (stdPi n)) (Prod.mk u ⁻¹' E1)
        ≤ ((Limits.weightLaw n n).prod (stdPi n)).map (fun p i => (lin u p.1 i, p.2 i))
            {w | ε / 2 ≤ |(∑ i, kerTerm Q (w i)) / n - ∫ w, kerTerm Q w ∂pairLaw Q|} := by
          rw [integral_kerTerm]
          exact Measure.le_map_apply (μ := (Limits.weightLaw n n).prod (stdPi n)) hL.aemeasurable
            {w | ε / 2 ≤ |(∑ i, kerTerm Q (w i)) / n - (chi Q + Q * beta Q)|}
      _ ≤ ENNReal.ofReal ((∫ w, kerTerm Q w ^ 2 ∂pairLaw Q) / (n * (ε / 2) ^ 2)) := by
          rw [hlaw]
          exact iid_chebyshev (pairLaw Q) (measurable_kerTerm Q)
            (memLp_kerTerm (inputMs_nonneg u) (inputMs_le_one hn u)) hn (half_pos hε)
      _ ≤ ENNReal.ofReal (24 / (n * ε ^ 2)) := by
          refine ENNReal.ofReal_le_ofReal ?_
          calc (∫ w, kerTerm Q w ^ 2 ∂pairLaw Q) / (n * (ε / 2) ^ 2) ≤ 6 / (n * (ε / 2) ^ 2) :=
                div_le_div_of_nonneg_right (integral_kerTerm_sq_le (inputMs_nonneg u)
                  (inputMs_le_one hn u)) (by positivity)
            _ = 24 / (n * ε ^ 2) := by
                field_simp
                ring
  have hP2 : initLaw n {z | z.1.1 ∈ E2} ≤ ENNReal.ofReal (4 * kerLip ^ 2 / (n * ε ^ 2)) := by
    rw [initLaw_u]
    have hb : ∀ x : ℝ, |Real.tanh x ^ 2| ≤ 1 * (1 + |x| ^ 0) := fun x => by
      rw [abs_of_nonneg (sq_nonneg _)]
      linarith [Programs.GenX.tanh_sq_le_one x]
    refine (iid_chebyshev (gaussianReal 0 1) (ψ := fun x => Real.tanh x ^ 2) (by fun_prop)
      (Limits.memLp_two_of_growth (by fun_prop) hb 1) hn (by positivity)).trans
      (ENNReal.ofReal_le_ofReal ?_)
    have h4 : ∫ x, (Real.tanh x ^ 2) ^ 2 ∂gaussianReal 0 1 ≤ 1 := by
      calc ∫ x, (Real.tanh x ^ 2) ^ 2 ∂gaussianReal 0 1 ≤ ∫ _, (1 : ℝ) ∂gaussianReal 0 1 := by
            refine integral_mono (integrable_of_abs_le_one (by fun_prop) fun x => ?_) (integrable_const 1)
              fun x => ?_
            · have := tanh_sq_nonneg_le_one x
              rw [abs_of_nonneg (by positivity)]
              nlinarith
            · have := tanh_sq_nonneg_le_one x
              nlinarith
        _ = 1 := by simp
    calc (∫ x, (Real.tanh x ^ 2) ^ 2 ∂gaussianReal 0 1) / (n * (ε / (2 * kerLip)) ^ 2)
        ≤ 1 / (n * (ε / (2 * kerLip)) ^ 2) := div_le_div_of_nonneg_right h4 (by positivity)
      _ = 4 * kerLip ^ 2 / (n * ε ^ 2) := by
          field_simp
          ring
  refine (add_le_add hP1 hP2).trans (le_of_eq ?_)
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), kernelProbConst, add_div]

end TensorEngine.LearningRateTransfer.SPTanh

#print axioms TensorEngine.LearningRateTransfer.SPTanh.K_pos
#print axioms TensorEngine.LearningRateTransfer.SPTanh.chi_pos
#print axioms TensorEngine.LearningRateTransfer.SPTanh.prob_kernel
#print axioms TensorEngine.LearningRateTransfer.SPTanh.prob_features_zero
#print axioms TensorEngine.LearningRateTransfer.SPTanh.prob_v2
#print axioms TensorEngine.LearningRateTransfer.SPTanh.prob_v4
#print axioms TensorEngine.LearningRateTransfer.SPTanh.prob_op
#print axioms TensorEngine.LearningRateTransfer.SPTanh.prob_out
#print axioms TensorEngine.LearningRateTransfer.SPTanh.prob_out_atom
