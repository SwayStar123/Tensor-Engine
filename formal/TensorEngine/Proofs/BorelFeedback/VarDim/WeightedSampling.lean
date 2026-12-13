import TensorEngine.Proofs.Blocks.Exchangeable

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Blocks Programs

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Sampling one class, allowing a bounded weight depending on all the other classes. -/
private lemma weighted_sampling_error {n r : ℕ} (hn : 0 < n)
    (H : Ω → ℝ) (hm : Measurable H) (hb : ∀ x, |H x| ≤ 1)
    (f : Fin r → Fin n → Ω → ℝ) (hf : ∀ i j, Measurable (f i j))
    (hB : ∀ i j x, |f i j x| ≤ 1) (e : Fin r → Fin n) (he : Function.Injective e)
    (hperm : ∀ p : Equiv.Perm (Fin n),
      (∫ x, H x * ∏ i, f i (p (e i)) x ∂μ) = ∫ x, H x * ∏ i, f i (e i) x ∂μ) :
    |(∫ x, H x * ∏ i, ((∑ j, f i j x) / n) ∂μ) -
      (∫ x, H x * ∏ i, f i (e i) x ∂μ)| ≤
        2 * (1 - (n.descFactorial r : ℝ) / (n : ℝ) ^ r) := by
  let F (q : Fin r → Fin n) (x : Ω) := H x * ∏ i, f i (q i) x
  let J (q : Fin r → Fin n) := ∫ x, F q x ∂μ
  have hF (q : Fin r → Fin n) (x : Ω) : ‖F q x‖ ≤ 1 := by
    simp only [Real.norm_eq_abs,F,abs_mul]
    exact mul_le_one₀ (hb x) (abs_nonneg _) (abs_prod_le_one _ fun i => hB i _ _)
  have hI (q : Fin r → Fin n) : Integrable (F q) μ :=
    Integrable.of_bound (hm.mul (Finset.measurable_prod _ fun i _ => hf i (q i))).aestronglyMeasurable
      1 (ae_of_all _ (hF q))
  have hJ (q : Fin r → Fin n) : |J q| ≤ 1 := by
    simpa [Real.norm_eq_abs,J] using norm_integral_le_of_norm_le_const
      (μ := μ) (f := F q) (C := 1) (ae_of_all _ (hF q))
  have hEq (q : Fin r → Fin n) (hq : Function.Injective q) : J q = J e := by
    obtain ⟨p,hp⟩ := Equiv.Perm.exists_extending_pair e q he hq
    simpa only [hp] using hperm p
  have hprod (x : Ω) : H x * ∏ i, ((∑ j, f i j x) / n) =
      (∑ q : Fin r → Fin n, F q x) / (n : ℝ)^r := by
    rw [prod_div_distrib,Fintype.prod_sum,← mul_div_assoc,mul_sum]
    simp [F]
  simp_rw [hprod]
  rw [integral_div,integral_finsetSum _ (fun q _ => hI q)]
  exact sampling_error hn J (J e) hJ (hJ e) hEq

variable {Ξ : ℕ → Type} [∀ j, MeasurableSpace (Ξ j)]
  {ν : ∀ j, Measure (Ξ j)} [∀ j, IsProbabilityMeasure (ν j)]

/-- A random bounded weight need not have a deterministic limit. -/
private lemma weighted_expectation {H X : ∀ j, Ξ j → ℝ} {a b : ℝ}
    (hm : ∀ j, Measurable (H j)) (hb : ∀ j x, |H j x| ≤ 1)
    (hX : ∀ j, Measurable (X j)) (hB : ∀ j x, |X j x| ≤ 1)
    (hc : CvP ν X b) (hH : Tendsto (fun j => ∫ x, H j x ∂ν j) atTop (𝓝 a)) :
    Tendsto (fun j => ∫ x, H j x * X j x ∂ν j) atTop (𝓝 (a*b)) := by
  let D (j : ℕ) (x : Ξ j) := H j x * (X j x - b)
  have hd (j : ℕ) (x : Ξ j) : |D j x| ≤ |X j x-b| := by
    simp only [D,abs_mul]
    exact mul_le_of_le_one_left (abs_nonneg _) (hb _ _)
  have hD : CvP ν D 0 := by
    refine CvP.of_le (fun ε j => ν j {x | ε ≤ |X j x - b|}) hc (fun ε _ =>
      Eventually.of_forall fun j => measure_mono fun x hx => ?_)
    exact (show ε ≤ |D j x| by simpa using hx).trans (hd j x)
  have hE := integral_tendsto_of_cvp ν D
    (fun j => (hm j).mul ((hX j).sub measurable_const)) (B := 1+|b|) (by positivity)
    (fun j x => (hd j x).trans ((abs_sub _ _).trans (add_le_add_left (hB j x) _))) hD
  have ht := hE.add (hH.mul_const b)
  rw [zero_add] at ht
  apply ht.congr
  intro j
  have hi : Integrable (H j) (ν j) := Integrable.of_bound (hm j).aestronglyMeasurable 1
    (ae_of_all _ fun x => by rw [Real.norm_eq_abs]; exact hb j x)
  have hix : Integrable (fun x => H j x * X j x) (ν j) :=
    Integrable.of_bound ((hm j).mul (hX j)).aestronglyMeasurable 1
      (ae_of_all _ fun x => by
        rw [Real.norm_eq_abs,abs_mul]
        exact mul_le_one₀ (hb j x) (abs_nonneg _) (hB j x))
  simp only [D,mul_sub,integral_sub hix (hi.mul_const b),integral_mul_const,sub_add_cancel]

/-- Transfer a product of empirical limits to one injective sample, keeping the other classes fixed. -/
lemma weighted_product_limit {n : ℕ → ℕ} {r : ℕ} (hn : ∀ j, 0 < n j)
    (ht : Tendsto n atTop atTop) {H : ∀ j, Ξ j → ℝ} {a : ℝ}
    (hm : ∀ j, Measurable (H j)) (hb : ∀ j x, |H j x| ≤ 1)
    (hH : Tendsto (fun j => ∫ x, H j x ∂ν j) atTop (𝓝 a))
    (f : ∀ j, Fin r → Fin (n j) → Ξ j → ℝ)
    (hf : ∀ j i k, Measurable (f j i k)) (hB : ∀ j i k x, |f j i k x| ≤ 1)
    (b : Fin r → ℝ) (hc : ∀ i, CvP ν (fun j x => (∑ k, f j i k x) / n j) (b i))
    (e : ∀ j, Fin r → Fin (n j)) (he : ∀ᶠ j in atTop, Function.Injective (e j))
    (hperm : ∀ j (p : Equiv.Perm (Fin (n j))),
      (∫ x, H j x * ∏ i, f j i (p (e j i)) x ∂ν j) =
        ∫ x, H j x * ∏ i, f j i (e j i) x ∂ν j) :
    Tendsto (fun j => ∫ x, H j x * ∏ i, f j i (e j i) x ∂ν j) atTop (𝓝 (a * ∏ i, b i)) := by
  let A (j : ℕ) (x : Ξ j) := ∏ i, ((∑ k, f j i k x) / n j)
  have hA : CvP ν A (∏ i, b i) := cvp_finset_prod univ (fun i _ => hc i)
  have hE := weighted_expectation hm hb (fun j => Finset.measurable_prod _ fun i _ =>
    (Finset.measurable_sum _ fun k _ => hf j i k).div_const _)
    (fun j x => abs_prod_le_one _ fun i => abs_average_le_one _ fun k => hB j i k x) hA hH
  let T (j : ℕ) := ∫ x, H j x * ∏ i, f j i (e j i) x ∂ν j
  have hd : Tendsto (fun j => T j - ∫ x, H j x * A j x ∂ν j) atTop (𝓝 0) := by
    rw [tendsto_iff_norm_sub_tendsto_zero]
    simp only [sub_zero, Real.norm_eq_abs]
    refine squeeze_zero' (Eventually.of_forall fun _ => abs_nonneg _) ?_
      ((sampling_error_tendsto r).comp ht)
    filter_upwards [he] with j hj
    rw [abs_sub_comm]
    exact weighted_sampling_error (hn j) _ (hm j) (hb j) _ (hf j) (hB j) (e j) hj (hperm j)
  simpa only [A,sub_add_cancel,zero_add] using hd.add hE

end TensorEngine.BorelFeedback.VarDim
