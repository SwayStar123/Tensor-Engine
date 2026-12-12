import Mathlib.Probability.Independence.InfinitePi
import TensorEngine.Proofs.VardimRate.BorelTails.Concentration
import TensorEngine.Proofs.VardimRate.BorelTails.Prefix

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {H : TailScale}

lemma Cheap.mono {f g : A.ι → ℝ≥0∞} (h : Cheap A H f) (hle : ∀ z, g z ≤ f z) :
    Cheap A H g := by
  obtain ⟨K,hK,a,ha,he⟩ := h
  exact ⟨K,hK,a,ha,he.mono fun z hz => (hle z).trans hz⟩

lemma Cheap.add {f g : A.ι → ℝ≥0∞} (hf : Cheap A H f) (hg : Cheap A H g) :
    Cheap A H fun z => f z + g z := by
  obtain ⟨K,hK,a,ha,he⟩ := hf
  obtain ⟨L,hL,b,hb,he'⟩ := hg
  refine ⟨K+L, by positivity, min a b, lt_min ha hb, ?_⟩
  filter_upwards [he,he'] with z hz hz'
  have hp := H.nonneg (Nat.cast_nonneg (α := ℝ) (A.m z))
  refine (add_le_add hz hz').trans ?_
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_mul]
  exact ENNReal.ofReal_le_ofReal (add_le_add
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
      (neg_le_neg (mul_le_mul_of_nonneg_right (min_le_left _ _) hp))) hK.le)
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
      (neg_le_neg (mul_le_mul_of_nonneg_right (min_le_right _ _) hp))) hL.le))

/-- Uniform integrability of a single integrable envelope at integer cutoffs. -/
lemma cutoff_mean {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω}
    {f : Ω → ℝ} (hf : Measurable f) (hi : Integrable f μ) {δ : ℝ} (hδ : 0 < δ) :
    ∀ᶠ n : ℕ in atTop, |∫ x, {y | (n:ℝ) < |f y|}.indicator f x ∂μ| < δ := by
  let S := fun n : ℕ => {y | (n:ℝ) < |f y|}
  have ht : Tendsto (fun n => ∫ x, (S n).indicator f x ∂μ) atTop (𝓝 0) := by
    rw [← integral_zero Ω ℝ (μ := μ)]
    refine tendsto_integral_of_dominated_convergence (fun y => |f y|)
      (fun _ => (hi.indicator (measurableSet_lt measurable_const hf.abs)).aestronglyMeasurable)
      hi.abs (fun n => ae_of_all _ fun x => ?_) (ae_of_all _ fun x => ?_)
    · by_cases hx : x ∈ S n
      · rw [Set.indicator_of_mem hx, Real.norm_eq_abs]
      · rw [Set.indicator_of_notMem hx, norm_zero]
        exact abs_nonneg _
    · refine tendsto_const_nhds.congr' ?_
      filter_upwards [tendsto_natCast_atTop_atTop.eventually_ge_atTop |f x|] with n hn
      exact (Set.indicator_of_notMem (show x ∉ S n from not_lt.mpr hn) f).symm
  simpa only [abs_zero] using ht.abs.eventually_lt_const (show |(0:ℝ)| < δ by simpa)

lemma cheap_window_tail (hH : H.Valid) {k : ℕ} (w : A.ι → ℕ)
    (hw : ∀ z, A.m z ≤ w z) (hn : ∀ z, w z ≤ A.N z)
    (Y : (Fin k → ℝ) → ℝ) (hY : Measurable Y) (hY₀ : ∀ e, 0 ≤ Y e)
    (htail : ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∀ t ≥ 0,
      stdPi k {z | t < Y z} ≤ ENNReal.ofReal (K * Real.exp (-(a * H.eval t))))
    (X : (Fin k → ℝ) → ℝ) (hX : Measurable X) (hXY : ∀ e, 0 ≤ X e ∧ X e ≤ Y e)
    (δ : ℝ) (hδ : 0 < δ) (hδ' : δ ≤ 1) :
    Cheap A H fun z => Limits.weightLaw (A.N z) k
      {E | (∫ e, X e ∂stdPi k) + δ < winAvg (w z) (fun i => X (E i))} := by
  obtain ⟨K,hK,a,ha,ht⟩ := htail
  obtain ⟨L,hL,b,hb,hs⟩ := dominated_iid_tail _ H hH Y hY hY₀ K a hK ha ht
  refine ⟨L,hL,b*δ^2,by positivity, Eventually.of_forall fun z => ?_⟩
  let r := w z
  let ι := Fin.castLE (hn z)
  let F := fun E : Fin (A.N z) → Fin k → ℝ => fun i => E (ι i)
  have hm : Measurable F := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hmap : (Limits.weightLaw (A.N z) k).map F = Limits.weightLaw r k := by
    simpa only [Measure.infinitePi_eq_pi, Fin.castLEEmb_apply, F, ι, r, Limits.weightLaw, stdPi] using Measure.map_infinitePi_infinitePi_of_inj
      (P := fun _ : Fin (A.N z) => stdPi k) (Fin.castLEEmb (hn z)).injective
  let S := {v : Fin r → Fin k → ℝ | (∫ e, X e ∂stdPi k) + δ < (∑ i, X (v i)) / r}
  have hS : MeasurableSet S := measurableSet_lt measurable_const
    ((Finset.measurable_sum _ fun i _ => hX.comp (measurable_pi_apply i)).div_const _)
  have he : {E : Fin (A.N z) → Fin k → ℝ | (∫ e, X e ∂stdPi k) + δ <
      winAvg (w z) (fun i => X (E i))} = F ⁻¹' S := by
    ext E
    simp only [Set.mem_ofPred, Set.mem_preimage, S, winAvg_eq (hn z), div_eq_inv_mul]
    rfl
  dsimp only
  rw [he, ← Measure.map_apply hm hS, hmap]
  exact (hs X hX hXY r ((A.m_pos z).trans_le (hw z)) δ hδ hδ').trans (ENNReal.ofReal_le_ofReal
    (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left
      (H.eval_mono hH (Nat.cast_nonneg _) (Nat.cast_le.2 (hw z))) (by positivity)))) hL.le))

end TensorEngine.Programs.Measurable
