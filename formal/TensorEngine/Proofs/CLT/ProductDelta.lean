/- A finite-product delta method on the actual finite iid sample spaces. -/
import TensorEngine.Proofs.CLT.IidVector

open MeasureTheory ProbabilityTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.CLT

/-- The polynomial extension of `(∏ᵢ (m + t zᵢ) - m^l) / t` at t = 0. -/
def productDelta (m : ℝ) : (l : ℕ) → (Fin l → ℝ) → ℝ → ℝ
  | 0, _, _ => 0
  | l + 1, z, t => productDelta m l (Fin.init z) t * (m + t * z (Fin.last l)) +
      m ^ l * z (Fin.last l)

lemma productDelta_identity (m : ℝ) (l : ℕ) (z : Fin l → ℝ) (t : ℝ) :
    (∏ i, (m + t * z i)) - m ^ l = t * productDelta m l z t := by
  induction l with
  | zero => simp [productDelta]
  | succ l ih =>
      rw [Fin.prod_univ_castSucc, pow_succ, productDelta]
      have h := ih (Fin.init z)
      simp only [Fin.init_def] at h
      rw [show (∏ i : Fin l, (m + t * z i.castSucc)) =
        m ^ l + t * productDelta m l (Fin.init z) t by exact sub_eq_iff_eq_add.mp h |>.trans (add_comm _ _)]
      ring

lemma productDelta_zero (m : ℝ) (l : ℕ) (z : Fin l → ℝ) :
    productDelta m l z 0 = m ^ (l - 1) * ∑ i, z i := by
  induction l with
  | zero => simp [productDelta]
  | succ l ih =>
      rw [productDelta, ih, Fin.sum_univ_castSucc]
      simp only [zero_mul, add_zero, Nat.add_sub_cancel]
      cases l with
      | zero => simp
      | succ l =>
          simp only [Nat.add_sub_cancel, pow_succ, Fin.init_def]
          ring

lemma continuous_productDelta (m : ℝ) (l : ℕ) :
    Continuous (fun p : (Fin l → ℝ) × ℝ => productDelta m l p.1 p.2) := by
  induction l with
  | zero => exact continuous_const
  | succ l ih =>
      change Continuous (fun p : (Fin (l + 1) → ℝ) × ℝ =>
        productDelta m l (Fin.init p.1) p.2 * (m + p.2 * p.1 (Fin.last l)) +
          m ^ l * p.1 (Fin.last l))
      have hc : Continuous (fun p : (Fin (l + 1) → ℝ) × ℝ => (Fin.init p.1, p.2)) :=
        (continuous_pi fun i => (continuous_apply i.castSucc).comp continuous_fst).prodMk continuous_snd
      exact ((ih.comp hc).mul (continuous_const.add
        (continuous_snd.mul ((continuous_apply _).comp continuous_fst)))).add
          (continuous_const.mul ((continuous_apply _).comp continuous_fst))

lemma sqrt_product_centered {n l : ℕ} (hn : 0 < n) (m : ℝ) (a : Fin l → ℝ) :
    Real.sqrt n * ((∏ i, a i) - m ^ l) =
      productDelta m l (fun i => Real.sqrt n * (a i - m)) (Real.sqrt n)⁻¹ := by
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.mpr (Nat.cast_pos.mpr hn)
  have ha : ∀ i, m + (Real.sqrt n)⁻¹ * (Real.sqrt n * (a i - m)) = a i := by
    intro i
    field_simp
    ring
  have h := productDelta_identity m l (fun i => Real.sqrt n * (a i - m)) (Real.sqrt n)⁻¹
  simp only [ha] at h
  rw [h]
  field_simp

/-- A finite product of empirical means has the linearized joint Gaussian fluctuation. -/
theorem iid_product_clt {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {l : ℕ} {ψ : Fin l → A → ℝ} (hm : ∀ i, Measurable (ψ i))
    (h2 : ∀ i, MemLp (ψ i) 2 ν) (m : ℝ) (hmean : ∀ i, ∫ z, ψ i z ∂ν = m) :
    TendstoInDistribution
      (fun n (y : Fin n → A) => Real.sqrt n * ((∏ i, (∑ j, ψ i (y j)) / n) - m ^ l))
      atTop (fun z : EuclideanSpace ℝ (Fin l) => m ^ (l - 1) * ∑ i, z i)
      (fun n => Measure.pi fun _ : Fin n => ν) (multivariateGaussian 0 (testCov ν ψ)) := by
  let P : Measure (ℕ → A) := Measure.infinitePi fun _ => ν
  let cut : (n : ℕ) → (ℕ → A) → (Fin n → A) := fun n y i => y i
  have hcut (n : ℕ) : Measurable (cut n) := measurable_pi_iff.2 fun i => measurable_pi_apply (i : ℕ)
  have hmap (n : ℕ) : P.map (cut n) = Measure.pi (fun _ : Fin n => ν) := by
    exact iid_prefix_law ν n
  have hfl (n : ℕ) : Measurable (jointFluctuation ν ψ n) := by
    apply (show Measurable (WithLp.toLp 2 : (Fin l → ℝ) → EuclideanSpace ℝ (Fin l)) by fun_prop).comp
    apply measurable_pi_iff.mpr
    intro i
    exact (Finset.measurable_sum _ (fun j _ => (hm i).comp (measurable_pi_apply j))).sub_const _ |>.const_mul _
  have hx : TendstoInDistribution (fun n => jointFluctuation ν ψ n ∘ cut n) atTop id
      (fun _ => P) (multivariateGaussian 0 (testCov ν ψ)) := by
    refine ⟨fun n => ((hfl n).comp (hcut n)).aemeasurable, aemeasurable_id, ?_⟩
    have h := (iid_joint_clt ν hm h2).tendsto
    refine h.congr' (Eventually.of_forall fun n => ?_)
    apply Subtype.ext
    change (Measure.pi fun _ : Fin n => ν).map (jointFluctuation ν ψ n) =
      P.map (jointFluctuation ν ψ n ∘ cut n)
    rw [← Measure.map_map (hfl n) (hcut n), hmap]
  have ht : Tendsto (fun n : ℕ => (Real.sqrt n)⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  have htm : TendstoInMeasure P (fun (n : ℕ) (_ : ℕ → A) => (Real.sqrt n)⁻¹) atTop (fun _ => (0 : ℝ)) :=
    tendstoInMeasure_of_tendsto_ae (fun _ => stronglyMeasurable_const.aestronglyMeasurable)
      (ae_of_all _ fun _ => ht)
  have hg : Continuous (fun p : EuclideanSpace ℝ (Fin l) × ℝ =>
      productDelta m l (WithLp.ofLp p.1) p.2) :=
    (continuous_productDelta m l).comp
      (((show Continuous (WithLp.ofLp : EuclideanSpace ℝ (Fin l) → (Fin l → ℝ)) by fun_prop).comp
        continuous_fst).prodMk continuous_snd)
  have hd := hx.continuous_comp_prodMk_of_tendstoInMeasure_const hg htm
    (fun _ => measurable_const.aemeasurable)
  have hy (n : ℕ) : Measurable (fun y : Fin n → A =>
      Real.sqrt n * ((∏ i, (∑ j, ψ i (y j)) / n) - m ^ l)) := by
    exact ((Finset.measurable_prod _ fun i _ =>
      (Finset.measurable_sum _ fun j _ => (hm i).comp (measurable_pi_apply j)).div_const _).sub_const _).const_mul _
  refine ⟨fun n => (hy n).aemeasurable, (by fun_prop), ?_⟩
  simp only [productDelta_zero] at hd
  refine hd.tendsto.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  apply Subtype.ext
  change P.map (fun y => productDelta m l (WithLp.ofLp (jointFluctuation ν ψ n (cut n y))) (Real.sqrt n)⁻¹) =
    (Measure.pi fun _ : Fin n => ν).map
      (fun y => Real.sqrt n * ((∏ i, (∑ j, ψ i (y j)) / n) - m ^ l))
  rw [← hmap n, Measure.map_map (hy n) (hcut n)]
  congr 1
  funext y
  simp only [Function.comp_def, jointFluctuation, WithLp.ofLp_toLp]
  rw [sqrt_product_centered hn]
  congr 2
  funext i
  rw [fluctuation_eq_sqrt_mean, hmean i]

#print axioms iid_product_clt

end TensorEngine.CLT
