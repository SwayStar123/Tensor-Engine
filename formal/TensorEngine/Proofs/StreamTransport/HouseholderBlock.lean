/- A nontrivial instance of the moving-frame theorem (`lintegral_sup_interval_block_transport_le`): its hypotheses are
   jointly satisfiable by a block that is not the identity, with a nondegenerate weight law and frame maps of mean in
   (0, 1).
   Block `F h w` = the reflection of `h` in the hyperplane orthogonal to the Gaussian weight `w`, a map `J h w` =
   `c(w)` times that reflection (`c(w) = 1 / (1 + ‖w‖²)`, so `J` is not the derivative of `F`), frame rotation `R h h'`
   = the reflection taking `h` to `h'` on the sphere. Equivariance of this block is proved, not tested; it is not the
   shipped block. -/
import TensorEngine.Proofs.StreamTransport.BlockFrame
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Probability.Independence.InfinitePi

open MeasureTheory ProbabilityTheory ContinuousLinearMap

namespace TensorEngine.StreamTransport

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The reflection in the hyperplane `v^⊥` (the identity for `v = 0`). -/
noncomputable def householder (v : E) : E →L[ℝ] E :=
  1 - (2 / ‖v‖ ^ 2) • (innerSL ℝ v).smulRight v

lemma householder_apply (v x : E) : householder v x = x - (2 * inner ℝ v x / ‖v‖ ^ 2) • v := by
  simp only [householder, sub_apply, one_apply_eq_self,
    smul_apply, ContinuousLinearMap.smulRight_apply, innerSL_apply_apply]
  module

lemma inner_householder (v x : E) : inner ℝ v (householder v x) = - inner ℝ v x := by
  by_cases hv : v = 0
  · simp [hv]
  · have : ‖v‖ ^ 2 ≠ 0 := by positivity
    rw [householder_apply, inner_sub_right, inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp
    ring

lemma householder_householder (v x : E) : householder v (householder v x) = x := by
  by_cases hv : v = 0
  · simp [hv, householder_apply]
  · have : ‖v‖ ^ 2 ≠ 0 := by positivity
    rw [householder_apply v (householder v x), inner_householder, householder_apply]
    module

lemma inner_householder_left (v x y : E) : inner ℝ (householder v x) y = inner ℝ x (householder v y) := by
  simp only [householder_apply, inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right,
    real_inner_comm v x]
  ring

lemma star_householder [CompleteSpace E] (v : E) : star (householder v) = householder v := by
  refine ContinuousLinearMap.ext fun x => ext_inner_right ℝ fun y => ?_
  rw [star_eq_adjoint, adjoint_inner_left, inner_householder_left]

lemma householder_mem_unitary [CompleteSpace E] (v : E) : householder v ∈ unitary (E →L[ℝ] E) := by
  have h : householder v * householder v = 1 :=
    ContinuousLinearMap.ext fun x => by simp [householder_householder]
  exact ⟨by rw [star_householder, h], by rw [star_householder, h]⟩

lemma householder_unitary_conj [CompleteSpace E] {U : E →L[ℝ] E} (hU : U ∈ unitary (E →L[ℝ] E)) (v : E) :
    householder (U v) = U * householder v * star U := by
  refine ContinuousLinearMap.ext fun x => ?_
  have hx := apply_star_apply_of_mem_unitary hU x
  have hi : inner ℝ (U v) x = inner ℝ v (star U x) := by
    conv_lhs => rw [← hx]
    exact inner_map_map_of_mem_unitary hU v (star U x)
  simp only [mul_def, comp_apply, householder_apply, hi, norm_map_of_mem_unitary hU, map_sub, map_smul, hx]

lemma householder_sub_apply {h h' : E} (hn : ‖h‖ = ‖h'‖) : householder (h - h') h = h' := by
  by_cases hv : h - h' = 0
  · rw [hv]
    simp [sub_eq_zero.1 hv, householder]
  · have h2 : 2 * inner ℝ (h - h') h = ‖h - h'‖ ^ 2 := by
      rw [norm_sub_sq_real, inner_sub_left, real_inner_self_eq_norm_sq, real_inner_comm h h', hn]
      ring
    have : ‖h - h'‖ ^ 2 ≠ 0 := by positivity
    rw [householder_apply, h2, div_self this, one_smul]
    abel

lemma householder_ne_one {w : E} (hw : w ≠ 0) : householder w ≠ 1 := fun h => by
  have := congrArg (fun A => inner ℝ w (A w)) h
  simp only [inner_householder, one_apply_eq_self] at this
  have h0 : inner ℝ w w = 0 := by linarith
  exact hw (inner_self_eq_zero.1 h0)

section Measurable

variable [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E]

lemma measurable_householder : Measurable (householder : E → E →L[ℝ] E) := by
  unfold householder
  have : Continuous fun v : E => (innerSL ℝ v).smulRight v :=
    (smulRightL ℝ E E).continuous₂.comp ((innerSL ℝ (E := E)).continuous.prodMk continuous_id)
  exact measurable_const.sub (((by fun_prop : Measurable fun v : E => 2 / ‖v‖ ^ 2)).smul this.measurable)

end Measurable

lemma householder_smul {t : ℝ} (ht : t ≠ 0) (v : E) : householder (t • v) = householder v := by
  refine ContinuousLinearMap.ext fun x => ?_
  simp only [householder_apply, inner_smul_left, norm_smul, smul_smul]
  by_cases hv : v = 0
  · simp [hv]
  · have : ‖v‖ ≠ 0 := norm_ne_zero_iff.2 hv
    simp only [conj_trivial, Real.norm_eq_abs, mul_pow, sq_abs]
    congr 2
    field_simp

/-- The frame rotation is the block's own reflection when the weight is not orthogonal to the state. -/
lemma householder_sub_householder {h w : E} (hw : inner ℝ h w ≠ 0) :
    householder (h - householder w h) = householder w := by
  have hw0 : w ≠ 0 := fun h0 => hw (by simp [h0])
  have hn : ‖w‖ ^ 2 ≠ 0 := by positivity
  have : h - householder w h = (2 * inner ℝ w h / ‖w‖ ^ 2) • w := by
    rw [householder_apply]
    abel
  rw [this, householder_smul]
  have : inner ℝ w h ≠ 0 := by rwa [real_inner_comm]
  positivity

/-- The weight-dependent scale of `J`. -/
noncomputable def tangentScale (w : E) : ℝ := 1 / (1 + ‖w‖ ^ 2)

omit [InnerProductSpace ℝ E] in
lemma tangentScale_pos (w : E) : 0 < tangentScale w := by
  unfold tangentScale
  positivity

omit [InnerProductSpace ℝ E] in
lemma tangentScale_le_one (w : E) : tangentScale w ≤ 1 := by
  unfold tangentScale
  rw [div_le_one (by positivity)]
  nlinarith [sq_nonneg ‖w‖]

omit [InnerProductSpace ℝ E] in
lemma tangentScale_lt_one {w : E} (hw : w ≠ 0) : tangentScale w < 1 := by
  unfold tangentScale
  rw [div_lt_one (by positivity)]
  nlinarith [norm_pos_iff.2 hw]

lemma tangentScale_unitary [CompleteSpace E] {U : E →L[ℝ] E} (hU : U ∈ unitary (E →L[ℝ] E)) (w : E) :
    tangentScale (U w) = tangentScale w := by
  simp [tangentScale, norm_map_of_mem_unitary hU]

lemma norm_householder_apply [CompleteSpace E] (v x : E) : ‖householder v x‖ = ‖x‖ :=
  norm_map_of_mem_unitary (householder_mem_unitary v) x

section Instance

variable [CompleteSpace E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

omit [InnerProductSpace ℝ E] [CompleteSpace E] [FiniteDimensional ℝ E] in
lemma measurable_tangentScale : Measurable (tangentScale : E → ℝ) := by
  unfold tangentScale
  fun_prop

omit [CompleteSpace E] in
/-- The coordinate `⟨a, w⟩` of a standard Gaussian vector along `a ≠ 0` is a nondegenerate real Gaussian. -/
lemma map_inner_stdGaussian {a : E} (ha : a ≠ 0) :
    ∃ m : ℝ, ∃ v : NNReal, v ≠ 0 ∧ (stdGaussian E).map (innerSL ℝ a) = gaussianReal m v := by
  refine ⟨_, _, ?_, IsGaussian.map_eq_gaussianReal (μ := stdGaussian E) (innerSL ℝ a)⟩
  rw [variance_dual_stdGaussian]
  simpa using ha

omit [CompleteSpace E] in
/-- A standard Gaussian vector is almost surely not orthogonal to a fixed nonzero vector. -/
lemma ae_inner_ne_zero_stdGaussian {a : E} (ha : a ≠ 0) : ∀ᵐ w ∂(stdGaussian E), inner ℝ a w ≠ 0 := by
  obtain ⟨m, v, hv, hmap⟩ := map_inner_stdGaussian ha
  have hnull := nullSingletonClass_gaussianReal (μ := m) hv
  rw [ae_iff]
  have : {w : E | ¬inner ℝ a w ≠ 0} = innerSL ℝ a ⁻¹' {0} := by ext w; simp
  rw [this, ← Measure.map_apply (innerSL ℝ a).continuous.measurable (measurableSet_singleton 0), hmap]
  exact measure_singleton 0

omit [CompleteSpace E] in
/-- The tangent scale of a standard Gaussian vector in a nontrivial `E` is not almost surely constant. -/
lemma not_ae_const_tangentScale [Nontrivial E] : ¬∃ c : ℝ, ∀ᵐ w ∂(stdGaussian E), tangentScale w = c := by
  rintro ⟨c, hc⟩
  obtain ⟨a, ha⟩ := exists_ne (0 : E)
  obtain ⟨m, v, hv, hmap⟩ := map_inner_stdGaussian ha
  -- where `c(w) = c`: `⟨a, w⟩ ≤ ‖a‖ ‖w‖ ≤ ‖a‖ (1 + ‖w‖²) = ‖a‖ / c`, but `⟨a, w⟩` is unbounded above
  have hle : ∀ᵐ w ∂(stdGaussian E), inner ℝ a w ≤ ‖a‖ / c := by
    filter_upwards [hc] with w hw
    rw [← hw, tangentScale, div_div_eq_mul_div, div_one]
    calc inner ℝ a w ≤ ‖a‖ * ‖w‖ := real_inner_le_norm a w
      _ ≤ ‖a‖ * (1 + ‖w‖ ^ 2) :=
        mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (‖w‖ - 1), norm_nonneg w]) (norm_nonneg a)
  have h0 : gaussianReal m v (Set.Ioi (‖a‖ / c)) = 0 := by
    rw [← hmap, Measure.map_apply (innerSL ℝ a).continuous.measurable measurableSet_Ioi]
    exact measure_mono_null (fun w hw => not_le.2 hw) (ae_iff.1 hle)
  simpa [Real.volume_Ioi] using gaussianReal_absolutelyContinuous' m hv h0

/-- The i.i.d. standard Gaussian weight sequence `w_j ∈ E`. -/
noncomputable abbrev gaussianWeights (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    [MeasurableSpace E] [BorelSpace E] : Measure (ℕ → E) :=
  Measure.infinitePi fun _ => stdGaussian E

/-- The block model's (state, frame) chain: block `F h w = H_w h`, rotation `R h h' = H_(h - h')`, from `(r e, 1)`. -/
noncomputable abbrev householderState (e : E) (r : ℝ) : ℕ → (ℕ → E) → E × (E →L[ℝ] E) :=
  blockState (fun h w => householder w h) (fun h h' => householder (h - h')) (r • e) 1 (fun j ω => ω j)

/-- **A nontrivial instance of the moving-frame theorem.** Gaussian weights `w_j ~ N(0, 1_E)` i.i.d., block
`F h w = H_w h`, a map `J h w = c(w) H_w`, frame rotation `R h h' = H_(h - h')` (`H_v` the reflection in `v^⊥`,
`c(w) = 1 / (1 + ‖w‖²)`), the state started at `r e` with the identity frame, `e ≠ 0` and `e^⊥ ≠ 0`. Every hypothesis of
`lintegral_sup_interval_block_transport_le` holds, and the mean `lam` of the frame maps is in `(0, 1)`, so the interval
Doob bound applies with a normalisation `|lam|^-(m-l)` that grows. The frame map at `j = 0` is almost surely
`c(w_0) 1` (`R H_w = 1` off a null set) with `c(w_0) < 1` almost surely, `c(w_0)` is not almost surely constant
(`not_ae_const_tangentScale`), and the frame map is not almost surely any fixed operator, so it is random (all four in
the conclusion). The frame maps are i.i.d., so each has that law. `F` is linear in `h`, so `J` does not depend on the
state, and `J` is not `F`'s derivative. Not the shipped block. -/
theorem householder_block_transport (e : E) {r : ℝ} (hr : r ≠ 0) (he : e ≠ 0) (hV : ∃ x, x ≠ 0 ∧ inner ℝ e x = 0) :
    ∃ lam : ℝ, 0 < lam ∧ lam < 1 ∧
      iIndepFun (fun j ω => frameMap (fun i => tangentScale (ω i) • householder (ω i))
        (fun i => (householderState e r i ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL) j) (gaussianWeights E) ∧
      (∀ j, IdentDistrib (fun ω => frameMap (fun i => tangentScale (ω i) • householder (ω i))
        (fun i => (householderState e r i ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL) j) (fun ω => frameMap
          (fun i => tangentScale (ω i) • householder (ω i))
          (fun i => (householderState e r i ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL) 0) (gaussianWeights E) (gaussianWeights E)) ∧
      (∀ j, ∫ ω, frameMap (fun i => tangentScale (ω i) • householder (ω i))
        (fun i => (householderState e r i ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL) j ∂(gaussianWeights E) =
          lam • 1) ∧
      (∀ᵐ ω ∂(gaussianWeights E), frameMap (fun i => tangentScale (ω i) • householder (ω i))
        (fun i => (householderState e r i ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL) 0 =
          tangentScale (ω 0) • (1 : (ℝ ∙ e)ᗮ →L[ℝ] (ℝ ∙ e)ᗮ)) ∧
      (∀ᵐ ω ∂(gaussianWeights E), tangentScale (ω 0) < 1) ∧
      (¬∃ c : ℝ, ∀ᵐ ω ∂(gaussianWeights E), tangentScale (ω 0) = c) ∧
      (¬∃ A : (ℝ ∙ e)ᗮ →L[ℝ] (ℝ ∙ e)ᗮ, ∀ᵐ ω ∂(gaussianWeights E), frameMap
        (fun i => tangentScale (ω i) • householder (ω i))
        (fun i => (householderState e r i ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL) 0 = A) ∧
      ∀ p : ℝ, 1 < p → ∀ L : ℕ,
        ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (((|lam| ^ (m - l))⁻¹ *
          ‖seg (fun i => tangentScale (ω i) • householder (ω i)) l (m - l) ∘L
            ((householderState e r l ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL)‖) ^ p) ∂(gaussianWeights E) ≤
        ENNReal.ofReal ((p / (p - 1)) ^ (2 * p)) * ∫⁻ ω, ENNReal.ofReal (((|lam| ^ L)⁻¹ *
          ‖seg (fun i => tangentScale (ω i) • householder (ω i)) 0 L ∘L
            ((householderState e r 0 ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL)‖) ^ p) ∂(gaussianWeights E) := by
  have hιe : ∀ x : (ℝ ∙ e)ᗮ, inner ℝ e ((ℝ ∙ e)ᗮ.subtypeL x) = 0 := fun x =>
    Submodule.mem_orthogonal_singleton_iff_inner_right.1 x.2
  have hW : ∀ j : ℕ, Measurable fun ω : ℕ → E => ω j := fun j => measurable_pi_apply j
  have hlaw : ∀ j : ℕ, (gaussianWeights E).map (fun ω => ω j) = stdGaussian E := fun j =>
    (measurePreserving_eval_infinitePi (fun _ : ℕ => stdGaussian E) j).map_eq
  have hJm : Measurable fun w : E => tangentScale w • householder w :=
    measurable_tangentScale.smul measurable_householder
  obtain ⟨lam, hind, hid, hmean, hdoob⟩ := lintegral_sup_interval_block_transport_le (act := fun U w => U w)
    (F := fun h w => householder w h) (J := fun _ w => tangentScale w • householder w)
    (R := fun h h' => householder (h - h')) (e := e)
    (ι := (ℝ ∙ e)ᗮ.subtypeL) (μ := gaussianWeights E) (W := fun j ω => ω j) (h0 := r • e) (O0 := 1)
    (by rw [Submodule.adjoint_subtypeL]; ext x; simp) hιe
    (fun y hy => by
      rw [Submodule.adjoint_subtypeL]
      simp [Submodule.starProjection_eq_self_iff.2 (Submodule.mem_orthogonal_singleton_iff_inner_right.2 hy)])
    (fun U hU h w => by
      simp [householder_unitary_conj hU, mul_def, star_apply_apply_of_mem_unitary hU])
    (fun U hU h w => by
      rw [tangentScale_unitary hU, householder_unitary_conj hU, mul_smul_comm, smul_mul_assoc])
    (fun U hU h h' => by simpa [← map_sub] using householder_unitary_conj hU (h - h'))
    (fun h h' => householder_mem_unitary _) hr
    (fun h w _ => householder_sub_apply (norm_householder_apply w h).symm)
    (fun h w x hx => by
      rw [smul_apply, real_inner_smul_right, inner_map_map_of_mem_unitary (householder_mem_unitary w), hx, mul_zero])
    (continuous_fst.clm_apply continuous_snd).measurable
    (((continuous_fst.clm_apply continuous_snd).measurable).comp
      ((measurable_householder.comp measurable_snd).prodMk measurable_fst))
    (hJm.comp measurable_snd)
    (measurable_householder.comp (measurable_fst.sub measurable_snd)) hW
    (iIndepFun_infinitePi (P := fun _ : ℕ => stdGaussian E) (X := fun _ x => x) fun _ => measurable_id)
    (fun j => ⟨(hW j).aemeasurable, (hW 0).aemeasurable, by rw [hlaw j, hlaw 0]⟩)
    (fun U hU => by
      rw [hlaw 0]
      exact stdGaussian_map (Unitary.linearIsometryEquiv ⟨U, hU⟩))
    (Integrable.of_bound (hJm.comp (hW 0)).aestronglyMeasurable 1
      (ae_of_all _ fun ω => by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (tangentScale_pos _)]
        exact (mul_le_of_le_one_left (norm_nonneg _) (tangentScale_le_one _)).trans
          (opNorm_le_bound _ zero_le_one fun x => by simp [norm_householder_apply])))
    (one_mem _) (by simp)
  have hιx : ∀ x : (ℝ ∙ e)ᗮ, adjoint (ℝ ∙ e)ᗮ.subtypeL (x : E) = x := fun x => by
    rw [Submodule.adjoint_subtypeL]
    simp
  -- the mean: the frame map is `c(w_0) 1` almost surely, so `lam = E c(w_0) > 0`
  have hs : r • e ≠ 0 := smul_ne_zero hr he
  have hae : ∀ᵐ ω ∂(gaussianWeights E), inner ℝ (r • e) (ω 0) ≠ 0 :=
    ae_of_ae_map (hW 0).aemeasurable (by rw [hlaw 0]; exact ae_inner_ne_zero_stdGaussian hs)
  have hfm : ∀ᵐ ω ∂(gaussianWeights E), frameMap (fun i => tangentScale (ω i) • householder (ω i))
      (fun i => (householderState e r i ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL) 0 = tangentScale (ω 0) • (1 : (ℝ ∙ e)ᗮ →L[ℝ] (ℝ ∙ e)ᗮ) := by
    filter_upwards [hae] with ω hω
    have hR : householder (r • e - r • householder (ω 0) e) = householder (ω 0) := by
      simpa [map_smul] using householder_sub_householder hω
    ext x
    simp [frameMap, householderState, blockState, chainState, blockStep, hR, adjoint_comp, ← star_eq_adjoint,
      star_householder, householder_householder, hιx]
  have h0 := hmean 0
  rw [integral_congr_ae hfm, integral_smul_const] at h0
  obtain ⟨x, hx0, hx⟩ := hV
  have hxV : x ∈ (ℝ ∙ e)ᗮ := Submodule.mem_orthogonal_singleton_iff_inner_right.2 hx
  have hlam : lam = ∫ ω, tangentScale (ω 0) ∂(gaussianWeights E) := by
    have := congrArg (fun A => A ⟨x, hxV⟩) h0
    simp only [smul_apply, one_apply_eq_self] at this
    have hx' : (⟨x, hxV⟩ : (ℝ ∙ e)ᗮ) ≠ 0 := fun h => hx0 (by simpa using congrArg Subtype.val h)
    exact (smul_left_injective ℝ hx' this).symm
  have hint : Integrable (fun ω : ℕ → E => tangentScale (ω 0)) (gaussianWeights E) :=
    Integrable.of_bound (measurable_tangentScale.comp (hW 0)).aestronglyMeasurable 1
      (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_of_pos (tangentScale_pos _)]
        exact tangentScale_le_one _)
  have hpos : 0 < lam := by
    rw [hlam]
    refine (integral_pos_iff_support_of_nonneg (fun ω => (tangentScale_pos _).le) hint).2 ?_
    rw [show Function.support (fun ω : ℕ → E => tangentScale (ω 0)) = Set.univ from
      Set.eq_univ_of_forall fun ω => (tangentScale_pos _).ne', measure_univ]
    exact one_pos
  -- `c(w_0) < 1` wherever `w_0 ≠ 0`, which holds almost surely, so `E (1 - c(w_0)) > 0`
  have hae1 : ∀ᵐ ω ∂(gaussianWeights E), tangentScale (ω 0) < 1 := by
    filter_upwards [hae] with ω hω
    exact tangentScale_lt_one fun h => hω (by simp [h])
  have hlt : lam < 1 := by
    have hf : 0 < ∫ ω, (1 - tangentScale (ω 0)) ∂(gaussianWeights E) := by
      refine (integral_pos_iff_support_of_nonneg (fun ω => sub_nonneg.2 (tangentScale_le_one _))
        ((integrable_const 1).sub hint)).2 ?_
      have hu : Function.support (fun ω : ℕ → E => 1 - tangentScale (ω 0)) ∪ {ω | ¬tangentScale (ω 0) < 1} =
          Set.univ :=
        Set.eq_univ_of_forall fun ω => by
          by_cases h : tangentScale (ω 0) < 1
          · exact Or.inl (sub_ne_zero.2 (ne_of_gt h))
          · exact Or.inr h
      have := measure_union_le (μ := gaussianWeights E) (Function.support fun ω : ℕ → E => 1 - tangentScale (ω 0))
        {ω | ¬tangentScale (ω 0) < 1}
      rw [hu, measure_univ, ae_iff.1 hae1, add_zero] at this
      exact one_pos.trans_le this
    rw [integral_sub (integrable_const 1) hint, integral_const] at hf
    rw [hlam]
    simp at hf
    linarith
  have : Nontrivial E := ⟨e, 0, he⟩
  have hnc : ¬∃ c : ℝ, ∀ᵐ ω ∂(gaussianWeights E), tangentScale (ω 0) = c := fun ⟨c, hc⟩ =>
    not_ae_const_tangentScale ⟨c, by
      rw [← hlaw 0]
      exact (ae_map_iff (hW 0).aemeasurable (measurableSet_eq_fun measurable_tangentScale measurable_const)).2 hc⟩
  have hnA : ¬∃ A : (ℝ ∙ e)ᗮ →L[ℝ] (ℝ ∙ e)ᗮ, ∀ᵐ ω ∂(gaussianWeights E), frameMap
      (fun i => tangentScale (ω i) • householder (ω i))
      (fun i => (householderState e r i ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL) 0 = A := fun ⟨A, hA⟩ => by
    have hx' : (⟨x, hxV⟩ : (ℝ ∙ e)ᗮ) ≠ 0 := fun h => hx0 (by simpa using congrArg Subtype.val h)
    refine hnc ⟨inner ℝ ⟨x, hxV⟩ (A ⟨x, hxV⟩) / ‖(⟨x, hxV⟩ : (ℝ ∙ e)ᗮ)‖ ^ 2, ?_⟩
    filter_upwards [hA, hfm] with ω h1 h2
    rw [h2] at h1
    rw [← h1]
    have hn : ‖x‖ ≠ 0 := norm_ne_zero_iff.2 hx0
    simp
    field_simp
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
  exact ⟨lam, hpos, hlt, hind, hid, hmean, hfm, hae1, hnc, hnA, fun p hp L => hdoob hpos.ne' p hp L⟩

omit [CompleteSpace E] in
/-- The instance is not degenerate: for `w ≠ 0` the block moves `w` (`F w w = -w ≠ w`), the reflection in `J`
and the frame rotation `R w (F w w) = H_(2 w)` are not the identity, and the weight law has positive variance along
`w`. Non-constancy of `c(w_0)`: `householder_block_transport` / `not_ae_const_tangentScale`. -/
theorem householder_block_nondegenerate {w : E} (hw : w ≠ 0) :
    householder w w ≠ w ∧ householder w ≠ 1 ∧ householder (w - householder w w) ≠ 1 ∧
      0 < variance (innerSL ℝ w) (stdGaussian E) := by
  have h : householder w w = -w := by
    simp only [householder_apply, real_inner_self_eq_norm_sq]
    have : ‖w‖ ^ 2 ≠ 0 := by positivity
    rw [show 2 * ‖w‖ ^ 2 / ‖w‖ ^ 2 = 2 by field_simp]
    module
  refine ⟨?_, householder_ne_one hw, ?_, ?_⟩
  · rw [h]
    intro h2
    have h3 : (2 : ℝ) • w = 0 := by
      rw [two_smul]
      nth_rw 1 [← h2]
      exact neg_add_cancel w
    exact hw ((smul_eq_zero.1 h3).resolve_left two_ne_zero)
  · refine householder_ne_one ?_
    rw [h, sub_neg_eq_add, ← two_smul ℝ]
    exact smul_ne_zero two_ne_zero hw
  · obtain ⟨m, v, hv, hmap⟩ := map_inner_stdGaussian hw
    rw [← variance_id_map (innerSL ℝ w).measurable.aemeasurable, hmap, variance_id_gaussianReal]
    exact_mod_cast pos_iff_ne_zero.2 hv

end Instance

end TensorEngine.StreamTransport
