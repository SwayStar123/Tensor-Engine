/- Forward init at x* for every depth (`DeepInit k`): the empirical law of each init pre-activation h_m is the
   centred Gaussian of the deterministic scale `Setup.scale m` (`cvP_hInit`, for every pseudo-Lipschitz test
   function), by induction on m through the Gaussian conditioning of one hidden weight at a time. -/
import TensorEngine.Soundness.DeepInitBasic
import TensorEngine.Soundness.GaussLayer
import TensorEngine.Soundness.RatesProd
import TensorEngine.Soundness.Split

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP stdG stdPi)

variable {k d n : ℕ}

/-! ### The input layer -/

section Input

private lemma mp_curry' (n m : ℕ) : MeasurePreserving (MeasurableEquiv.curry (Fin n) (Fin m) ℝ)
    (Measure.pi fun _ : Fin n × Fin m => gaussianReal 0 1)
    (Measure.pi fun _ : Fin n => Measure.pi fun _ : Fin m => gaussianReal 0 1) := by
  refine ⟨MeasurableEquiv.measurable _, ?_⟩
  simp_rw [← Measure.infinitePi_eq_pi]
  exact Measure.infinitePi_map_curry (fun _ _ => gaussianReal 0 1)

/-- W_in's rows are iid standard Gaussian vectors. -/
private lemma mp_rowsIn (n : ℕ) :
    MeasurePreserving (fun (z : Par k d n → ℝ) (i : Fin n) (a : Fin d) => z (.inl (i, a)))
      (law k d n) (Limits.weightLaw n d) :=
  (mp_curry' n d).comp
    ((measurePreserving_fst (μ := Measure.pi fun _ : Fin n × Fin d => gaussianReal 0 1)
      (ν := Measure.pi fun _ : Fin (k - 1) × Fin n × Fin n ⊕ Fin n => gaussianReal 0 1)).comp
    (measurePreserving_sumPiEquivProdPi (X := fun _ => ℝ) fun _ => gaussianReal 0 1))

variable (S : Setup k d)

private lemma xstar_in : xstar k (0, .sigma) = 0 := by simp [xstar, xstarQ]

private lemma cσ_zero : S.cσ 0 = S.c (0, .sigma) := by simp [Setup.cσ]

/-- h_0 at x*: `c (Z x)`. -/
private lemma hInit_zero (z : Par k d n → ℝ) (i : Fin n) :
    S.hInit (xstar k) z 0 i = S.cσ 0 * ∑ a, z (.inl (i, a)) * S.x a := by
  simp only [Setup.hInit, Setup.pre, Ops.linear_apply, mul_one, Setup.init, Finset.mul_sum, cσ_zero]
  refine Finset.sum_congr rfl fun a _ => ?_
  have : layer (.inl (i, a) : Par k d n) = 0 := rfl
  rw [this, xstar_in]
  simp
  ring

/-- The law of large numbers for h_0: its entries are `c ‖x‖` times standard Gaussians. -/
private lemma cvP_zero {F : ℝ → ℝ} (hF : PL1 F) :
    CvP (law k d) (fun n z => (∑ i, F (S.hInit (xstar k) z 0 i)) / n)
      (∫ y, F (S.scale 0 * y) ∂gaussianReal 0 1) := by
  set c := S.cσ 0 with hc
  set s := Real.sqrt (∑ a, S.x a ^ 2) with hs
  have hx0 : 0 ≤ ∑ a, S.x a ^ 2 := Finset.sum_nonneg fun a _ => sq_nonneg (S.x a)
  have hv : (∑ a, S.x a ^ 2).toNNReal = NNReal.mk (s ^ 2) (sq_nonneg s) * 1 := by
    ext
    simp [hs, Real.sq_sqrt hx0, max_eq_left hx0]
  have hresp : Measurable fun w : Fin d → ℝ => ∑ a, w a * S.x a := by fun_prop
  have hmap : (stdPi d).map (fun w => ∑ a, w a * S.x a) = gaussianReal 0 (∑ a, S.x a ^ 2).toNNReal :=
    Programs.Stab.map_sum_gaussian S.x
  have hgm : Measurable fun y : ℝ => F (c * y) :=
    (hF.continuous.comp (continuous_const.mul continuous_id)).measurable
  have hΨ : MemLp (fun w : Fin d → ℝ => F (c * ∑ a, w a * S.x a)) 2 (stdPi d) :=
    (memLp_map_measure_iff (g := fun y : ℝ => F (c * y)) hgm.aestronglyMeasurable hresp.aemeasurable).1
      (by rw [hmap]; exact hF.memLp_scale c _)
  have hlim : ∫ w, F (c * ∑ a, w a * S.x a) ∂(stdPi d) = ∫ y, F (S.scale 0 * y) ∂gaussianReal 0 1 := by
    have h1 : ∫ w, F (c * ∑ a, w a * S.x a) ∂(stdPi d) =
        ∫ y, F (c * y) ∂(gaussianReal 0 (∑ a, S.x a ^ 2).toNNReal) := by
      rw [← hmap, integral_map hresp.aemeasurable hgm.aestronglyMeasurable]
    have h2 : gaussianReal 0 (∑ a, S.x a ^ 2).toNNReal = (gaussianReal 0 1).map (fun y => s * y) := by
      rw [gaussianReal_map_const_mul, mul_zero, hv]
    rw [h1, h2, integral_map (by fun_prop) hgm.aestronglyMeasurable]
    simp [Setup.scale, hc, hs, mul_assoc]
  have h := CvP.transport (μ' := fun n => law k d n) (f := fun n z i a => z (.inl (i, a)))
    (fun n => (mp_rowsIn n).measurable) (fun n => (mp_rowsIn n).map_eq) (CvP.pi_mean (stdPi d) hΨ)
  refine CvP.congr (fun n z => ?_) (h.congr_lim hlim)
  simp only [hInit_zero]
  rfl

end Input

/-! ### One hidden layer -/

section Step

variable (S : Setup k d) (m : Fin (k - 1))

private lemma cσ_hid : S.cσ (m + 1) = S.c (hidL m, .sigma) := by
  have := m.isLt
  simp [Setup.cσ, hidL, show (m : ℕ) + 1 < k + 1 by omega]

private lemma xstar_hid : xstar k (hidL m, .sigma) = -(1 / 2) := by
  have := m.isLt
  have h0 : hidL m ≠ 0 := by simp [hidL, Fin.ext_iff]
  have h1 : hidL m ≠ Fin.last k := by
    simp only [hidL, ne_eq, Fin.ext_iff, Fin.val_last]
    omega
  simp [xstar, xstarQ, h0, h1]
  norm_num

private lemma rpow_neg_half (n : ℕ) : (n : ℝ) ^ (-(1 / 2) : ℝ) = (Real.sqrt n)⁻¹ := by
  rw [Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]

private lemma measurable_hidAsm_left (b : Fin n × Fin n → ℝ) :
    Measurable fun r : HidRest k d n m → ℝ => hidAsm m r b :=
  (hidSplit m).symm.measurable.comp (measurable_id.prodMk measurable_const)

variable {S} (p : Coord k → ℝ)

private lemma measurable_hidIn_apply (hφ : Continuous S.φ) (j : Fin n) :
    Measurable fun r : HidRest k d n m → ℝ => hidIn m S p r j :=
  hφ.measurable.comp ((measurable_hInit S hφ p m j).comp (measurable_hidAsm_left m 0))

private lemma measurable_hidIn (hφ : Continuous S.φ) :
    Measurable (hidIn m S p : (HidRest k d n m → ℝ) → Fin n → ℝ) :=
  measurable_pi_iff.2 fun j => measurable_hidIn_apply m p hφ j

/-- The activation feeding weight m, read off a split draw. -/
private lemma hidIn_split (z : Par k d n → ℝ) : hidIn m S p (hidSplit m z).1 = S.φ ∘ S.hInit p z m := by
  funext j
  have e : S.hInit p z m = S.hInit p (hidAsm m (hidSplit m z).1 0) m := by
    conv_lhs => rw [← hidAsm_hidSplit m z]
    exact hInit_hidAsm_le m S p _ _ _ le_rfl
  simp only [hidIn, Function.comp_apply, e]

/-- One hidden layer: if h_m is `scale m` times a Gaussian empirically, h_{m+1} is `scale (m+1)` times one. -/
private lemma cvP_succ (hS : Hyp S)
    (ih : ∀ {F : ℝ → ℝ}, PL1 F → CvP (law k d) (fun n z => (∑ i, F (S.hInit (xstar k) z m i)) / n)
      (∫ y, F (S.scale m * y) ∂gaussianReal 0 1))
    {F : ℝ → ℝ} (hF : PL1 F) :
    CvP (law k d) (fun n z => (∑ i, F (S.hInit (xstar k) z (m + 1) i)) / n)
      (∫ y, F (S.scale (m + 1) * y) ∂gaussianReal 0 1) := by
  have hφc : Continuous S.φ := hS.smooth.continuous
  set p := xstar k with hp
  set ρ := Real.sqrt (∫ y, S.φ (S.scale m * y) ^ 2 ∂gaussianReal 0 1) with hρ
  set c := S.c (hidL m, .sigma) with hc
  have hc0 : 0 ≤ c := (hS.consts _).le
  -- the activation feeding weight m has RMS → ρ
  have h1 : CvP (fun n => stdG (HidRest k d n m)) (fun n r => rms (hidIn m S p r)) ρ := by
    have hX : ∀ n, Measurable fun r : HidRest k d n m → ℝ => (∑ i, hidIn m S p r i ^ 2) / n := fun n =>
      (Finset.measurable_sum _ fun i _ => (measurable_hidIn_apply m p hφc i).pow_const 2).div_const _
    have hih : CvP (law k d) (fun n z => (∑ i, S.φ (S.hInit p z m i) ^ 2) / n)
        (∫ y, S.φ (S.scale m * y) ^ 2 ∂gaussianReal 0 1) :=
      ih (F := fun t => S.φ t ^ 2) (S.pl1_phi hS).sq
    have hcomp : CvP (law k d) (fun n z => (∑ i, hidIn m S p (hidSplit m z).1 i ^ 2) / n)
        (∫ y, S.φ (S.scale m * y) ^ 2 ∂gaussianReal 0 1) :=
      CvP.congr (fun n z => by simp only [hidIn_split, Function.comp_apply]) hih
    exact (cvP_of_mp (μ := fun n => stdG (HidRest k d n m)) (μ' := fun n => law k d n)
      (f := fun n z => (hidSplit m z).1) (fun n => measurePreserving_fst.comp (mp_hidSplit m n)) hX hcomp).sqrt
  -- the law of large numbers with the random scale `c rms (hidIn)`
  obtain ⟨K, hK, hK0, hlip⟩ := hF.lipschitz_scale hc0 ρ
  have h2 := lln_paramProd (fun n => stdG (HidRest k d n m)) (r := 1) (fun θ x => F (c * θ 0 * x))
    (fun _ => ρ) K (hF.memLp_scale (c * ρ) 1) hK (fun θ x hθ => ?_)
    (θ := fun n r _ => rms (hidIn m S p r)) (fun _ => h1)
  swap
  · have h0 : |θ 0 - ρ| ≤ ‖θ - fun _ => ρ‖ := by
      have := norm_le_pi_norm (θ - fun _ => ρ) 0
      rwa [Real.norm_eq_abs, Pi.sub_apply] at this
    exact (hlip (θ 0) x (h0.trans hθ)).trans (mul_le_mul_of_nonneg_right h0 (hK0 x))
  -- given the past, weight m's output is `rms · ζ` (`gaussLayer`)
  have hrms : ∀ n, Measurable fun r : HidRest k d n m → ℝ => rms (hidIn m S p r) := fun n => by
    refine Measurable.sqrt (Measurable.div_const (Finset.measurable_sum _ fun i _ => ?_) _)
    exact (measurable_hidIn_apply m p hφc i).pow_const 2
  have hT'm : ∀ n, Measurable fun q : (HidRest k d n m → ℝ) × (Fin n → ℝ) =>
      (q.1, fun i => rms (hidIn m S p q.1) * q.2 i) := fun n =>
    measurable_fst.prodMk (measurable_pi_iff.2 fun i =>
      ((hrms n).comp measurable_fst).mul ((measurable_pi_apply i).comp measurable_snd))
  have hTm : ∀ n, Measurable fun w : (HidRest k d n m → ℝ) × (Fin n × Fin n → ℝ) =>
      (w.1, fun i => (∑ j, w.2 (i, j) * hidIn m S p w.1 j) / Real.sqrt n) := fun n =>
    measurable_fst.prodMk (measurable_pi_iff.2 fun i =>
      (Finset.measurable_sum _ fun j _ => ((measurable_pi_apply (i, j)).comp measurable_snd).mul
        ((measurable_hidIn_apply m p hφc j).comp measurable_fst)).div_const _)
  have hGm : ∀ n, Measurable fun q : (HidRest k d n m → ℝ) × (Fin n → ℝ) => (∑ i, F (c * q.2 i)) / n :=
    fun n => (Finset.measurable_sum _ fun i _ => (hF.continuous.measurable.comp
      (measurable_const.mul ((measurable_pi_apply i).comp measurable_snd)))).div_const _
  have hν := cvP_of_mp (μ := fun n => ((stdG (HidRest k d n m)).prod (stdG (Fin n))).map fun q =>
      (q.1, fun i => rms (hidIn m S p q.1) * q.2 i))
    (μ' := fun n => (stdG (HidRest k d n m)).prod (stdG (Fin n)))
    (f := fun n q => (q.1, fun i => rms (hidIn m S p q.1) * q.2 i)) (fun n => ⟨hT'm n, rfl⟩) hGm
    (X := fun n q => (∑ i, F (c * q.2 i)) / n) (c := ∫ x, F (c * ρ * x) ∂gaussianReal 0 1)
    (CvP.congr (fun n q => by simp only [mul_assoc]) h2)
  have hμ := CvP.transport (μ' := fun n => (stdG (HidRest k d n m)).prod (stdG (Fin n × Fin n)))
    (f := fun n w => (w.1, fun i => (∑ j, w.2 (i, j) * hidIn m S p w.1 j) / Real.sqrt n)) hTm
    (fun n => gaussLayer (stdG (HidRest k d n m)) (hidIn m S p) (measurable_hidIn m p hφc)) hν
  -- reassemble the draw
  have hXm : ∀ n, Measurable fun z : Par k d n → ℝ => (∑ i, F (S.hInit p z (m + 1) i)) / n := fun n =>
    (Finset.measurable_sum _ fun i _ => hF.continuous.measurable.comp (measurable_hInit S hφc p _ i)).div_const _
  refine cvP_of_mp (μ := fun n => law k d n)
    (μ' := fun n => (stdG (HidRest k d n m)).prod (stdG (Fin n × Fin n)))
    (f := fun n w => hidAsm m w.1 w.2) (fun n => mp_hidAsm m n) hXm ?_
  have hlim : ∫ x, F (c * ρ * x) ∂gaussianReal 0 1 = ∫ y, F (S.scale (m + 1) * y) ∂gaussianReal 0 1 := by
    simp only [Setup.scale, cσ_hid, hc, hρ]
  refine CvP.congr (fun n w => ?_) (hμ.congr_lim hlim)
  simp only [hInit_hidAsm_succ, hidG, hp, xstar_hid, rpow_neg_half, hc]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  rw [div_eq_inv_mul]
  ring

end Step

/-! ### The init pre-activations -/

/-- Every init pre-activation h_m (m < k) at x*: the empirical mean of any pseudo-Lipschitz function of its entries
    tends to the Gaussian mean at the scale `S.scale m`. -/
theorem cvP_hInit (S : Setup k d) (hS : Hyp S) {m : ℕ} (hm : m < k) {F : ℝ → ℝ} (hF : PL1 F) :
    CvP (law k d) (fun n z => (∑ i, F (S.hInit (xstar k) z m i)) / n)
      (∫ y, F (S.scale m * y) ∂gaussianReal 0 1) := by
  induction m generalizing F with
  | zero => exact cvP_zero S hF
  | succ m ih => exact cvP_succ ⟨m, by omega⟩ hS (fun hF' => ih (by omega) hF') hF

/-- Forward init at x*, every depth. -/
theorem deepInit_all (k : ℕ) : DeepInit k := by
  intro d S hS m
  have hφ2 := (S.pl1_phi hS).sq
  have hφ4 : PL1 fun t => S.φ t ^ 4 := by
    simpa only [← pow_mul] using hφ2.sq
  have hq := S.integral_phi_pos hS (S.scale_pos hS hS.input m).ne'
  have h2 := cvP_hInit S hS m.isLt hφ2
  have h4 := cvP_hInit S hS m.isLt hφ4
  have hrms : CvP (law k d) (fun _ z => rms (S.φ ∘ S.hInit (xstar k) z m)) _ := h2.sqrt
  exact ⟨aboveP_of_cvP (Real.sqrt_pos.2 hq) hrms, tight_of_cvP (h4.comp₂ hrms (fun a b => a / b ^ 4)
    (continuousAt_fst.div (continuousAt_snd.pow 4) (pow_ne_zero 4 (Real.sqrt_pos.2 hq).ne')))⟩

end TensorEngine.Soundness
