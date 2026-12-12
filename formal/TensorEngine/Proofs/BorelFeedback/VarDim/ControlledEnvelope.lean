import Mathlib.Probability.Distributions.Gaussian.Fernique
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowEnvelope
import TensorEngine.Proofs.Programs.Measurable.Moments
import TensorEngine.Proofs.Programs.Measurable.Subquad

open Filter MeasureTheory ProbabilityTheory Real
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

variable {d e L : ℕ} {μ : Measure (Row d)} {ν : Measure (Row e)} {θ : Row L}

def CtrlMoments (μ : Measure (Row d)) : Prop :=
  ∀ g, Measurable g → Controlled g → Integrable g μ

lemma CtrlMoments.map (h : CtrlMoments μ) {f : Row d → Row e}
    (hm : Measurable f) (hn : ∀ u, ‖f u‖ ≤ ‖u‖) : CtrlMoments (μ.map f) :=
  fun _ hg hc => (integrable_map_measure hg.aestronglyMeasurable hm.aemeasurable).2
    (h _ (hg.comp hm) (hc.comp _ hn))

lemma CtrlMoments.poly (h : CtrlMoments μ) : PolyMoments μ := by
  intro q
  apply h _ (by fun_prop)
  induction q with
  | zero => simpa only [pow_zero] using (controlled_const (k := d) 1)
  | succ q ih =>
    simp only [pow_succ]
    exact ih.mul ((controlled_const 1).add controlled_norm)

/-- Fernique supplies a quadratic exponent; Young's bound absorbs every smaller power. -/
lemma gaussian_ctrl_moments (μ : Measure (Row d)) [IsGaussian μ] : CtrlMoments μ := by
  intro g hm hg
  obtain ⟨C,hC,hI⟩ := IsGaussian.exists_integrable_exp_sq μ
  obtain ⟨β,hβ,hβ',hb⟩ := hg.exists_bound
  obtain ⟨A,B,hA,hB,h⟩ := hb β le_rfl
  let D := 4*C*youngY β (B/(4*C))
  refine (hI.const_mul (A*exp D)).mono' hm.aestronglyMeasurable (ae_of_all _ fun u => ?_)
  rw [Real.norm_eq_abs,mul_assoc,← Real.exp_add]
  refine (h u).trans (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hA)
  have ht := mul_le_mul_of_nonneg_left
    (mul_rpow_le_youngY hβ hβ' (show 0 ≤ B/(4*C) by positivity) (norm_nonneg u))
    (show 0 ≤ 4*C by positivity)
  rw [← mul_assoc,mul_div_cancel₀ _ (by positivity : 4*C ≠ 0)] at ht
  dsimp only [D]
  linarith

lemma controlled_majorant {g : Row d → ℝ} (h : Controlled g) :
    ∃ B, Measurable B ∧ Controlled B ∧ ∀ u, |g u| ≤ B u := by
  obtain ⟨β,hβ,hβ',hb⟩ := h.exists_bound
  obtain ⟨A,B,_,_,h⟩ := hb β le_rfl
  exact ⟨_,measurable_const.mul (measurable_const.mul
    (measurable_norm.pow_const β)).exp,(controlled_const A).mul (controlled_exp B hβ hβ'),h⟩

/-- Uniform integrability of the error times a controlled weight. -/
private lemma ctrl_weighted_limit (hμ : CtrlMoments μ) {H W : Row d → ℝ}
    (hm : Measurable H) (hH : Controlled H) (hw : Measurable W) (hW : Controlled W)
    (hn : ∀ u, 0 ≤ W u) {D : ℝ → Row d → ℝ} {a : ℝ} (ha : 0 < a)
    (hD : ∀ r, 0 < r → r ≤ a → Measurable (D r) ∧ Integrable (D r) μ ∧ ∀ u, 0 ≤ D r u ∧ D r u ≤ H u)
    (ht : Tendsto (fun r => ∫ u, D r u ∂μ) (𝓝[Set.Ioi 0] 0) (𝓝 0)) :
    Tendsto (fun r => ∫ u, W u * D r u ∂μ) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
  have hr : ∀ᶠ r in 𝓝[Set.Ioi 0] (0 : ℝ), 0 < r ∧ r ≤ a :=
    eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (Iic_mem_nhds ha))
  refine tendsto_order.2 ⟨fun b hb => hr.mono fun r hr => hb.trans_le
    (integral_nonneg fun u => mul_nonneg (hn _) (((hD r hr.1 hr.2).2.2 u).1)),?_⟩
  intro ε hε
  let Z (u : Row d) := W u * W u * H u
  have hZ : Integrable Z μ := hμ _ ((hw.mul hw).mul hm) ((hW.mul hW).mul hH)
  obtain ⟨δ,hδ,hδ'⟩ := exists_pos_mul_lt (half_pos hε) (∫ u, Z u ∂μ)
  have ht' := ht.const_mul δ⁻¹
  rw [mul_zero] at ht'
  filter_upwards [hr,ht'.eventually (gt_mem_nhds (half_pos hε))] with r hr hsmall
  obtain ⟨hm,hi,hb⟩ := hD r hr.1 hr.2
  have hd : Controlled (D r) := hH.of_abs_le fun u =>
    (abs_of_nonneg (hb u).1).trans_le ((hb u).2.trans (le_abs_self _))
  refine lt_of_le_of_lt (integral_mono (hμ _ (hw.mul hm) (hW.mul hd))
    ((hZ.mul_const δ).add (hi.const_mul δ⁻¹)) ?_) ?_
  · intro u
    have hu := hn u
    have hd := (hb u).1
    have hH := hd.trans (hb u).2
    change W u * D r u ≤ W u * W u * H u * δ + δ⁻¹ * D r u
    rcases le_total (W u) δ⁻¹ with h | h
    · exact (mul_le_mul_of_nonneg_right h hd).trans (le_add_of_nonneg_left (by positivity))
    refine le_trans ?_ (le_add_of_nonneg_right (by positivity))
    have ht : 1 ≤ W u * δ := (inv_le_iff_one_le_mul₀ hδ).1 h
    calc
      _ ≤ W u * H u := mul_le_mul_of_nonneg_left (hb u).2 hu
      _ ≤ W u * H u * (W u * δ) := le_mul_of_one_le_right (by positivity) ht
      _ = _ := by ring
  · simp only [Pi.add_apply,integral_add (hZ.mul_const δ) (hi.const_mul δ⁻¹),
      integral_mul_const,integral_const_mul]
    exact (add_lt_add hδ' hsmall).trans_eq (add_halves ε)

lemma HCtrl.pull {F : Row e × Row L → ℝ} (h : HCtrl ν θ F) {A : Row d → Row e}
    (hm : Measurable A) (hn : ∀ u, ‖A u‖ ≤ ‖u‖) (hA : μ.map A = ν) :
    HCtrl μ θ (fun x => F (A x.1,x.2)) := by
  obtain ⟨hf,r,hr,H,hH,hB,D,hD,ht,N,hN,hN₀,ho⟩ := h
  have hp : MeasurePreserving A μ ν := ⟨hm,hA⟩
  refine ⟨hf.comp ((hm.comp measurable_fst).prodMk measurable_snd),r,hr,_,hH.comp A hn,
    fun _ _ ht => hB _ _ ht,fun δ u => D δ (A u),?_,?_,A ⁻¹' N,hN.preimage hm,?_,?_⟩
  · intro δ hδ hδ'
    obtain ⟨hm',hi,hb⟩ := hD δ hδ hδ'
    exact ⟨hm'.comp hm,hp.integrable_comp_of_integrable hi,fun u => hb _⟩
  · apply ht.congr'
    have hpos : ∀ᶠ δ in 𝓝[Set.Ioi 0] (0 : ℝ), 0 < δ ∧ δ ≤ r :=
      eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (Iic_mem_nhds hr))
    filter_upwards [hpos] with δ hδ
    exact hA ▸ integral_map hm.aemeasurable (hD δ hδ.1 hδ.2).1.aestronglyMeasurable
  · rw [← Measure.map_apply hm hN,hA,hN₀]
  · exact fun δ hd hr u hu => ho δ hd hr _ hu

lemma HCtrl.mul {F G : Row d × Row L → ℝ} (h : HCtrl μ θ F) (h' : HCtrl μ θ G)
    (hμ : CtrlMoments μ) : HCtrl μ θ (fun x => F x * G x) := by
  obtain ⟨hf,r,hr,A,hA,hfB,D,hD,ht,N,hN,hN₀,ho⟩ := h
  obtain ⟨hg,s,hs,B,hB,hgB,E,hE,ht',M,hM,hM₀,ho'⟩ := h'
  obtain ⟨V,hVm,hV,hv⟩ := controlled_majorant hA
  obtain ⟨W,hWm,hW,hw⟩ := controlled_majorant hB
  have hV₀ u := (abs_nonneg _).trans (hv u)
  have hW₀ u := (abs_nonneg _).trans (hw u)
  have hd δ hδ hδ' := (hD δ hδ hδ').2.2
  have he δ hδ hδ' := (hE δ hδ hδ').2.2
  have hV' (u t) (ht : ‖t-θ‖ ≤ r) := (hfB u t ht).trans ((le_abs_self _).trans (hv u))
  have hW' (u t) (ht : ‖t-θ‖ ≤ s) := (hgB u t ht).trans ((le_abs_self _).trans (hw u))
  have hDV (δ) (hp : 0 < δ) (hl : δ ≤ r) : Measurable (D δ) ∧ Integrable (D δ) μ ∧
      ∀ u, 0 ≤ D δ u ∧ D δ u ≤ V u :=
    ⟨(hD δ hp hl).1,(hD δ hp hl).2.1,fun u => ⟨(hd δ hp hl u).1,
      (hd δ hp hl u).2.trans ((le_abs_self _).trans (hv u))⟩⟩
  have hEW (δ) (hp : 0 < δ) (hl : δ ≤ s) : Measurable (E δ) ∧ Integrable (E δ) μ ∧
      ∀ u, 0 ≤ E δ u ∧ E δ u ≤ W u :=
    ⟨(hE δ hp hl).1,(hE δ hp hl).2.1,fun u => ⟨(he δ hp hl u).1,
      (he δ hp hl u).2.trans ((le_abs_self _).trans (hw u))⟩⟩
  have hI δ (hp : 0 < δ) (hl : δ ≤ min r s) :
      Integrable (fun u => V u * E δ u) μ ∧ Integrable (fun u => W u * D δ u) μ := by
    obtain ⟨hr',hs'⟩ := le_min_iff.mp hl
    exact ⟨hμ _ (hVm.mul (hE δ hp hs').1) (hV.mul (hB.of_abs_le fun u =>
      (abs_of_nonneg (he δ hp hs' u).1).trans_le ((he δ hp hs' u).2.trans (le_abs_self _)))),
      hμ _ (hWm.mul (hD δ hp hr').1) (hW.mul (hA.of_abs_le fun u =>
      (abs_of_nonneg (hd δ hp hr' u).1).trans_le ((hd δ hp hr' u).2.trans (le_abs_self _))))⟩
  refine ⟨hf.mul hg,min r s,lt_min hr hs,_,(hV.mul hW).add (hW.mul hV),?_,
    fun δ u => V u*E δ u + W u*D δ u,?_,?_,N ∪ M,hN.union hM,measure_union_null hN₀ hM₀,?_⟩
  · intro u t h
    rw [abs_mul]
    exact (mul_le_mul (hV' u t (le_min_iff.mp h).1) (hW' u t (le_min_iff.mp h).2)
      (abs_nonneg _) (hV₀ _)).trans (le_add_of_nonneg_right (mul_nonneg (hW₀ _) (hV₀ _)))
  · intro δ hδ hl
    obtain ⟨hi,hj⟩ := hI δ hδ hl
    obtain ⟨hr,hs⟩ := le_min_iff.mp hl
    refine ⟨(hVm.mul (hE δ hδ hs).1).add (hWm.mul (hD δ hδ hr).1),hi.add hj,fun u => ?_⟩
    obtain ⟨hd,hv⟩ := (hDV δ hδ hr).2.2 u
    obtain ⟨he,hw⟩ := (hEW δ hδ hs).2.2 u
    exact ⟨add_nonneg (mul_nonneg (hV₀ _) he) (mul_nonneg (hW₀ _) hd),
      add_le_add (mul_le_mul_of_nonneg_left hw (hV₀ _)) (mul_le_mul_of_nonneg_left hv (hW₀ _))⟩
  · have hl := (ctrl_weighted_limit hμ hWm hW hVm hV hV₀ hs hEW ht').add
      (ctrl_weighted_limit hμ hVm hV hWm hW hW₀ hr hDV ht)
    rw [add_zero] at hl
    apply hl.congr'
    have hpos : ∀ᶠ δ in 𝓝[Set.Ioi 0] (0 : ℝ), 0 < δ ∧ δ ≤ min r s :=
      eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (Iic_mem_nhds (lt_min hr hs)))
    filter_upwards [hpos] with δ hδ
    exact (integral_add (hI δ hδ.1 hδ.2).1 (hI δ hδ.1 hδ.2).2).symm
  · intro δ hδ hl u hu t ht
    obtain ⟨hr',hs'⟩ := le_min_iff.mp hl
    rw [show F (u,t)*G (u,t)-F (u,θ)*G (u,θ) =
      F (u,t)*(G (u,t)-G (u,θ))+G (u,θ)*(F (u,t)-F (u,θ)) by ring]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,abs_mul]
    exact add_le_add (mul_le_mul (hV' u t (ht.trans hr'))
      (ho' δ hδ hs' u (fun h => hu (Or.inr h)) t ht) (abs_nonneg _) (hV₀ _))
      (mul_le_mul (hW' u θ (by simpa using hs.le))
      (ho δ hδ hr' u (fun h => hu (Or.inl h)) t ht) (abs_nonneg _) (hW₀ _))

end TensorEngine.BorelFeedback.VarDim
