/- A nontrivial instance of the moving-frame theorem (`lintegral_sup_interval_block_transport_le`): its hypotheses are
   jointly satisfiable by a block that is not the identity, with a nondegenerate weight law. Block `F h w` = the
   reflection of `h` in the hyperplane orthogonal to the Gaussian weight `w`, tangent map `J h w` that reflection,
   frame rotation `R h h'` = the reflection taking `h` to `h'` on the sphere. Equivariance of this block is proved, not
   tested; it is not the shipped block. -/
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

lemma norm_householder_apply [CompleteSpace E] (v x : E) : ‖householder v x‖ = ‖x‖ :=
  norm_map_of_mem_unitary (householder_mem_unitary v) x

section Instance

variable [CompleteSpace E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

/-- The i.i.d. standard Gaussian weight sequence `w_j ∈ E`. -/
noncomputable abbrev gaussianWeights (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    [MeasurableSpace E] [BorelSpace E] : Measure (ℕ → E) :=
  Measure.infinitePi fun _ => stdGaussian E

/-- The block model's (state, frame) chain: block `F h w = H_w h`, rotation `R h h' = H_(h - h')`, from `(r e, 1)`. -/
noncomputable abbrev householderState (e : E) (r : ℝ) : ℕ → (ℕ → E) → E × (E →L[ℝ] E) :=
  blockState (fun h w => householder w h) (fun h h' => householder (h - h')) (r • e) 1 (fun j ω => ω j)

/-- **A nontrivial instance of the moving-frame theorem.** Gaussian weights `w_j ~ N(0, 1_E)` i.i.d., block
`F h w = H_w h`, tangent map `J h w = H_w`, frame rotation `R h h' = H_(h - h')` (`H_v` the reflection in `v^⊥`), the
state started at `r e` with the identity frame. Every hypothesis of `lintegral_sup_interval_block_transport_le` holds, so
the interval Doob bound holds for this block: `F` is not the identity, the law is not a point mass, `R` and `J` are
not the identity; `F` is linear in `h` (so `J` does not depend on the state) and `lam` is not shown nonzero. -/
theorem householder_block_transport (e : E) {r : ℝ} (hr : r ≠ 0) :
    ∃ lam : ℝ, (∀ j, ∫ ω, frameMap (fun i => householder (ω i))
        (fun i => (householderState e r i ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL) j ∂(gaussianWeights E) =
          lam • 1) ∧
      (lam ≠ 0 → ∀ p : ℝ, 1 < p → ∀ L : ℕ,
        ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (((|lam| ^ (m - l))⁻¹ *
          ‖seg (fun i => householder (ω i)) l (m - l) ∘L ((householderState e r l ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL)‖) ^ p)
          ∂(gaussianWeights E) ≤
        ENNReal.ofReal ((p / (p - 1)) ^ (2 * p)) * ∫⁻ ω, ENNReal.ofReal (((|lam| ^ L)⁻¹ *
          ‖seg (fun i => householder (ω i)) 0 L ∘L ((householderState e r 0 ω).2 ∘L (ℝ ∙ e)ᗮ.subtypeL)‖) ^ p)
          ∂(gaussianWeights E)) := by
  have hιe : ∀ x : (ℝ ∙ e)ᗮ, inner ℝ e ((ℝ ∙ e)ᗮ.subtypeL x) = 0 := fun x =>
    Submodule.mem_orthogonal_singleton_iff_inner_right.1 x.2
  have hW : ∀ j : ℕ, Measurable fun ω : ℕ → E => ω j := fun j => measurable_pi_apply j
  have hlaw : ∀ j : ℕ, (gaussianWeights E).map (fun ω => ω j) = stdGaussian E := fun j =>
    (measurePreserving_eval_infinitePi (fun _ : ℕ => stdGaussian E) j).map_eq
  exact lintegral_sup_interval_block_transport_le (act := fun U w => U w) (F := fun h w => householder w h)
    (J := fun _ w => householder w) (R := fun h h' => householder (h - h')) (e := e)
    (ι := (ℝ ∙ e)ᗮ.subtypeL) (μ := gaussianWeights E) (W := fun j ω => ω j)
    (by rw [Submodule.adjoint_subtypeL]; ext x; simp) hιe
    (fun y hy => by
      rw [Submodule.adjoint_subtypeL]
      simp [Submodule.starProjection_eq_self_iff.2 (Submodule.mem_orthogonal_singleton_iff_inner_right.2 hy)])
    (fun U hU h w => by
      simp [householder_unitary_conj hU, mul_def, star_apply_apply_of_mem_unitary hU])
    (fun U hU h w => householder_unitary_conj hU w)
    (fun U hU h h' => by simpa [← map_sub] using householder_unitary_conj hU (h - h'))
    (fun h h' => householder_mem_unitary _) hr
    (fun h w _ => householder_sub_apply (norm_householder_apply w h).symm)
    (fun h w x hx => by
      rw [inner_map_map_of_mem_unitary (householder_mem_unitary w), hx])
    (continuous_fst.clm_apply continuous_snd).measurable
    (((continuous_fst.clm_apply continuous_snd).measurable).comp
      ((measurable_householder.comp measurable_snd).prodMk measurable_fst))
    (measurable_householder.comp measurable_snd)
    (measurable_householder.comp (measurable_fst.sub measurable_snd)) hW
    (iIndepFun_infinitePi (P := fun _ : ℕ => stdGaussian E) (X := fun _ x => x) fun _ => measurable_id)
    (fun j => ⟨(hW j).aemeasurable, (hW 0).aemeasurable, by rw [hlaw j, hlaw 0]⟩)
    (fun U hU => by
      rw [hlaw 0]
      exact stdGaussian_map (Unitary.linearIsometryEquiv ⟨U, hU⟩))
    (Integrable.of_bound (measurable_householder.comp (hW 0)).aestronglyMeasurable 1
      (ae_of_all _ fun ω => opNorm_le_bound _ zero_le_one fun x => by simp [norm_householder_apply]))
    (one_mem _) (by simp)

omit [CompleteSpace E] in
/-- The instance is not degenerate: for `w ≠ 0` the block moves `w` (`F w w = -w ≠ w`), its tangent map and the frame
rotation `R w (F w w) = H_(2 w)` are not the identity, and the weight law has positive variance along `w`. -/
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
  · rw [variance_dual_stdGaussian]
    have : innerSL ℝ w ≠ 0 := fun h0 => hw (by simpa using congrArg (fun L => L w) h0)
    positivity

end Instance

end TensorEngine.StreamTransport
