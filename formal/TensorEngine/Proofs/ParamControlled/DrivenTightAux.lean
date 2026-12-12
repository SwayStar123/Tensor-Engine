-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.DrivenSplit
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.Programs.Stability.Perturb
import TensorEngine.Proofs.StableDegree.Domination
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

namespace DrivenTightAux

lemma prefixFree_rows {S : Set ℕ} (hf : PrefixFree e S) {a : ℕ} (ha : a < e.K) (haS : a ∈ S)
    (θ : Fin l → ℝ) {n k : ℕ} (hk : k ≤ a+1) (X : Idx M n → ℝ) :
    (e.atParam θ).rows k n X = e.limit.rows k n X := by
  refine StableDeg.gvarsT_congr_X e.mat e.tr _ _ n X k fun b hb G i => ?_
  have he := hf a ha haS b (Nat.lt_succ_iff.mp (hb.trans_le hk)) θ n G i
  simpa only [Stab.xin_self, ExtSpec.limit, ExtSpec.atParam] using he

lemma width_preimage (n : ℕ) {T : Set (Idx M n → ℝ)} (hm : MeasurableSet T) :
    P (W.weights n ⁻¹' T) = matsLaw M n T := by
  rw [← Measure.map_apply (W.measurable n) hm, W.marginal n]

lemma cvI_of_widths {Y : ∀ n, (Idx M n → ℝ) → ℝ} {c : ℝ}
    (hm : ∀ n, Measurable (Y n)) (h : CvI ProbRate (fun _ => P) (fun n ω => Y n (W.weights n ω)) c) :
    CvI ProbRate (matsLaw M) Y c := by
  intro ε hε
  have he (n : ℕ) : P {ω | ε ≤ |Y n (W.weights n ω) - c|} = matsLaw M n {X | ε ≤ |Y n X - c|} :=
    width_preimage W n (measurableSet_le measurable_const ((hm n).sub_const _).abs)
  simpa only [he] using h ε hε

lemma tight_of_widths {Y : ∀ n, (Idx M n → ℝ) → ℝ} (hm : ∀ n, Measurable (Y n))
    (h : Tight (fun _ => P) (fun n ω => Y n (W.weights n ω))) : Tight (matsLaw M) Y := by
  intro ε hε
  obtain ⟨B, hB⟩ := h ε hε
  refine ⟨B, hB.mono fun n hn => ?_⟩
  have he : P {ω | B < Y n (W.weights n ω)} = matsLaw M n {X | B < Y n X} :=
    width_preimage W n (measurableSet_lt measurable_const (hm n))
  exact he ▸ hn

lemma tight_off_tail {Y Z : ∀ n, Ω → ℝ} {E : ℕ → Set Ω}
    (hE : ProbRate (fun n => P (E n))) (hZ : Tight (fun _ => P) Z)
    (hle : ∀ n ω, ω ∉ E n → Y n ω ≤ Z n ω) : Tight (fun _ => P) Y := by
  intro ε hε
  obtain ⟨B, hB⟩ := hZ (ε/2) (ENNReal.half_pos hε.ne')
  refine ⟨B, ?_⟩
  filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 hE _ (ENNReal.half_pos hε.ne')] with n hB₀ hE₀
  refine (measure_mono (t := E n ∪ {ω | B < Z n ω}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hE₀ hB₀).trans (ENNReal.add_halves ε).le))
  intro ω hω
  by_cases he : ω ∈ E n
  · exact Or.inl he
  · exact Or.inr ((show B < Y n ω from hω).trans_le (hle n ω he))

lemma maskedNorm_restrict_le (S : Set ℕ) {b a : ℕ} (h : b ≤ a) (u : Fin a → ℝ) :
    maskedNorm S (restrRow h u) ≤ maskedNorm S u := by
  classical
  unfold maskedNorm restrRow
  exact norm_comp_castLE_le h (fun j : Fin a => if (j : ℕ) ∈ S then u j else 0)

lemma maskedNorm_le (S : Set ℕ) {a : ℕ} (u : Fin a → ℝ) : maskedNorm S u ≤ ‖u‖ := by
  classical
  unfold maskedNorm
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun j => ?_
  split_ifs
  · exact norm_le_pi_norm u j
  · simp

def scaledPrefixInput {a t : ℕ} (h : t ≤ a)
    (m : (Fin a → ℝ) × (Fin l → ℝ)) (u : Fin a → ℝ) : ℝ :=
  e.σ t * e.φ t (restrRow h m.1, m.2) (restrRow h u)

lemma scaledPrefixInput_local {a t : ℕ} (ht : t ≤ a) (htu : t < e.K) (he : ExtLocal e) :
    LocalRegAt (scaledPrefixInput e ht) ((fun b => e.limit.mstar b), e.center) (e.limit.row a) := by
  let z (x : ((Fin a → ℝ) × (Fin l → ℝ)) × (Fin a → ℝ)) :=
    ((restrRow ht x.1.1, x.1.2), restrRow ht x.2)
  have hr : Continuous (restrRow ht : (Fin a → ℝ) → (Fin t → ℝ)) :=
    continuous_pi fun j => continuous_apply (Fin.castLE ht j)
  have hz : Continuous z :=
    ((hr.comp (continuous_fst.comp continuous_fst)).prodMk (continuous_snd.comp continuous_fst)).prodMk
      (hr.comp continuous_snd)
  have hA := he.inputs t htu
  obtain ⟨δ, hδ, C, q, hC, hg⟩ := hA.growth
  refine ⟨measurable_const.mul (hA.measurable.comp hz.measurable), ?_, δ, hδ, |e.σ t| * C, q, by positivity, ?_⟩
  · have hrow (ξ : Fin a → ℝ) : restrRow ht (e.limit.row a ξ) = e.limit.row t (restrRow ht ξ) :=
      funext fun j => zG_stage e.mat e.tr e.σ e.limit.φ e.limit.ψ ht ξ j
    have hae : ∀ᵐ ξ ∂(stdPi a), ContinuousAt (Function.uncurry (e.φ t))
        (((fun b : Fin t => e.limit.mstar b), e.center), e.limit.row t (restrRow ht ξ)) :=
      ae_of_ae_map (p := fun ξ => ContinuousAt (Function.uncurry (e.φ t))
        (((fun b : Fin t => e.limit.mstar b), e.center), e.limit.row t ξ))
        (measurable_restrRow ht).aemeasurable (by rw [stdPi_map_restr]; exact hA.continuous)
    filter_upwards [hae] with ξ hξ
    let c : (Fin a → ℝ) × (Fin l → ℝ) := ((fun b => e.limit.mstar b), e.center)
    have hpt : z (c, e.limit.row a ξ) =
        (((fun b : Fin t => e.limit.mstar b), e.center), e.limit.row t (restrRow ht ξ)) := by
      dsimp only [z, c]
      rw [hrow] <;> rfl
    have hh : ContinuousAt (Function.uncurry (e.φ t)) (z (c, e.limit.row a ξ)) := by rw [hpt]; exact hξ
    exact continuousAt_const.mul (hh.comp (x := (c, e.limit.row a ξ)) hz.continuousAt)
  · intro m u hm
    have hn : ‖(restrRow ht m.1, m.2) - ((fun b : Fin t => e.limit.mstar b), e.center)‖ ≤ δ :=
      norm_prod_le_iff.2
        ⟨(norm_comp_castLE_le ht (m.1 - fun b : Fin a => e.limit.mstar b)).trans ((norm_fst_le _).trans hm),
         (norm_snd_le (m - ((fun b : Fin a => e.limit.mstar b), e.center))).trans hm⟩
    rw [scaledPrefixInput, abs_mul, mul_assoc]
    refine mul_le_mul_of_nonneg_left ((hg _ _ hn).trans ?_) (abs_nonneg _)
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (add_le_add le_rfl (norm_comp_castLE_le ht u)) q) hC

lemma scaledPrefixInput_pure {S : Set ℕ} {a t : ℕ} (ht : t ≤ a)
    (h : PureGrowth (e.φ t) ((fun b => e.limit.mstar b), e.center) S) :
    PureGrowth (scaledPrefixInput e ht) ((fun b => e.limit.mstar b), e.center) S := by
  obtain ⟨δ, hδ, C, q, hC, hg⟩ := h
  refine ⟨δ, hδ, |e.σ t| * C, q, by positivity, ?_⟩
  intro m u hm
  have hn : ‖(restrRow ht m.1, m.2) - ((fun b : Fin t => e.limit.mstar b), e.center)‖ ≤ δ :=
    norm_prod_le_iff.2
      ⟨(norm_comp_castLE_le ht (m.1 - fun b : Fin a => e.limit.mstar b)).trans ((norm_fst_le _).trans hm),
       (norm_snd_le (m - ((fun b : Fin a => e.limit.mstar b), e.center))).trans hm⟩
  rw [scaledPrefixInput, abs_mul, mul_assoc]
  refine mul_le_mul_of_nonneg_left ((hg _ _ hn).trans ?_) (abs_nonneg _)
  have hnonneg : 0 ≤ 1 + maskedNorm S (restrRow ht u) := by
    unfold maskedNorm
    positivity
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hnonneg
    (add_le_add le_rfl (maskedNorm_restrict_le S ht u)) q) hC

end DrivenTightAux

end TensorEngine.Programs.GenX.ParamControlled
