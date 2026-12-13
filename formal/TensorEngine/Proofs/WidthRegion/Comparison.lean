import TensorEngine.Proofs.WidthRegion.Statement
import TensorEngine.Proofs.Programs.UsedOnce
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdG stdPi coefOf indepFun_linear stdG_map_comp)

noncomputable section

namespace TensorEngine.WidthRegion

/-- A narrower centred Gaussian is dominated by a constant times a wider one. -/
lemma gaussianReal_le_smul {v₁ v₂ : ℝ≥0} (h₂ : v₂ ≠ 0) (h : v₂ ≤ v₁) :
    gaussianReal 0 v₂ ≤ ENNReal.ofReal (√((v₁ : ℝ) / v₂)) • gaussianReal 0 v₁ := by
  have h₁ : v₁ ≠ 0 := fun h0 => h₂ (le_antisymm (h0 ▸ h) bot_le)
  rw [gaussianReal_of_var_ne_zero _ h₁, gaussianReal_of_var_ne_zero _ h₂,
    ← withDensity_smul' _ _ ENNReal.ofReal_ne_top]
  refine withDensity_mono (Filter.Eventually.of_forall fun x => ?_)
  simp only [gaussianPDF, gaussianPDFReal, Pi.smul_apply, smul_eq_mul]
  rw [← ENNReal.ofReal_mul (Real.sqrt_nonneg _)]
  refine ENNReal.ofReal_le_ofReal ?_
  have hv₂ : (0 : ℝ) < v₂ := NNReal.coe_pos.2 (pos_iff_ne_zero.2 h₂)
  have hv₁ : (0 : ℝ) < v₁ := NNReal.coe_pos.2 (pos_iff_ne_zero.2 h₁)
  have hle : (v₂ : ℝ) ≤ v₁ := h
  have hexp : Real.exp (-(x - 0) ^ 2 / (2 * v₂)) ≤ Real.exp (-(x - 0) ^ 2 / (2 * v₁)) := by
    apply Real.exp_le_exp.2
    have : -(x - 0) ^ 2 / (2 * (v₂ : ℝ)) ≤ -(x - 0) ^ 2 / (2 * v₁) := by
      rw [neg_div, neg_div, neg_le_neg_iff]
      exact div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (by linarith)
    exact this
  have hc : (√(2 * Real.pi * v₂))⁻¹ = √((v₁ : ℝ) / v₂) * (√(2 * Real.pi * v₁))⁻¹ := by
    have e1 : ∀ w : ℝ, 0 ≤ w → √(2 * Real.pi * w) = √(2 * Real.pi) * √w := fun w hw =>
      Real.sqrt_mul (by positivity) w
    rw [Real.sqrt_div hv₁.le, e1 _ hv₂.le, e1 _ hv₁.le]
    have : 0 < √(v₁ : ℝ) := Real.sqrt_pos.2 hv₁
    have : 0 < √(v₂ : ℝ) := Real.sqrt_pos.2 hv₂
    have : 0 < √(2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
    field_simp
  rw [hc, mul_assoc]
  exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hexp (by positivity)) (by positivity) |>.trans_eq (by ring)


/-- The first n coordinates of the centred vector z - mean z, for z ∈ ℝ^(n+1). -/
def centredHead (n : ℕ) (z : Fin (n + 1) → ℝ) : Fin n → ℝ :=
  fun j => z j.castSucc - (∑ k, z k) / ((n + 1 : ℕ) : ℝ)

private def headMat (n : ℕ) : Matrix (Fin n) (Fin (n + 1)) ℝ :=
  Matrix.of fun j p => (if p = j.castSucc then 1 else 0) - (if p.val < n then 1 / (n : ℝ) else 0)

private def lastMat (n : ℕ) : Matrix (Fin 2) (Fin (n + 1)) ℝ :=
  Matrix.of fun r p => if r = 0 then (if p.val < n then 1 / (n : ℝ) else 0)
    else (if p = Fin.last n then 1 else 0)

private lemma headMat_lastMat (hn : 0 < n) (j : Fin n) (r : Fin 2) :
    ∑ p, coefOf (headMat n).mulVecLin j p * coefOf (lastMat n).mulVecLin r p = 0 := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  simp only [coefOf_mulVecLin, headMat, lastMat, Matrix.of_apply]
  have hlt (x : Fin n) : (x : ℕ) ≠ n := x.isLt.ne
  rw [Fin.sum_univ_castSucc]
  fin_cases r
  · simp [Finset.sum_ite_eq, Fin.ext_iff, hlt, mul_sub, Finset.sum_sub_distrib, hn']
    rw [← Finset.sum_mul, Finset.sum_sub_distrib]
    simp [Fin.val_inj, hn']
  · simp [Fin.ext_iff, hlt, j.isLt.ne']


/-- The mean of the first n coordinates. -/
private def mHead (n : ℕ) (z : Fin (n + 1) → ℝ) : ℝ := (∑ k : Fin n, z k.castSucc) / n

/-- The shift between the head-centred and the fully centred head coordinates. -/
private def tauHead (n : ℕ) (z : Fin (n + 1) → ℝ) : ℝ :=
  (mHead n z - z (Fin.last n)) / ((n + 1 : ℕ) : ℝ)

private lemma lastMat_zero (n : ℕ) (z : Fin (n + 1) → ℝ) : (lastMat n).mulVecLin z 0 = mHead n z := by
  simp only [lastMat, Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct, Matrix.of_apply, mHead]
  rw [Fin.sum_univ_castSucc]
  simp [Finset.sum_div, div_eq_mul_inv, mul_comm]
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun x _ => mul_comm _ _

private lemma lastMat_one (n : ℕ) (z : Fin (n + 1) → ℝ) : (lastMat n).mulVecLin z 1 = z (Fin.last n) := by
  simp only [lastMat, Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct, Matrix.of_apply]
  simp

private lemma headMat_apply (n : ℕ) (z : Fin (n + 1) → ℝ) (j : Fin n) :
    (headMat n).mulVecLin z j = z j.castSucc - mHead n z := by
  simp only [headMat, Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct, Matrix.of_apply, sub_mul,
    Finset.sum_sub_distrib]
  have hA : ∑ p : Fin (n + 1), (if p = j.castSucc then (1 : ℝ) else 0) * z p = z j.castSucc := by simp
  have hB : ∑ p : Fin (n + 1), (if p.val < n then 1 / (n : ℝ) else 0) * z p = mHead n z := by
    rw [Fin.sum_univ_castSucc]
    simp only [mHead, Fin.coe_castSucc, Fin.is_lt, if_true, Fin.val_last, lt_self_iff_false, if_false,
      zero_mul, add_zero, Finset.sum_div, one_div]
    exact Finset.sum_congr rfl fun x _ => mul_comm _ _
  rw [hA, hB]


private lemma mHead_law (hn : 0 < n) :
    (stdPi (n + 1)).map (mHead n) = gaussianReal 0 (1 / (n : ℝ)).toNNReal := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  have h := TensorEngine.Programs.Stab.map_sum_gaussian (ι := Fin (n + 1))
    (fun p => if p.val < n then 1 / (n : ℝ) else 0)
  have hf : (fun z : Fin (n + 1) → ℝ => ∑ k, z k * (if k.val < n then 1 / (n : ℝ) else 0)) = mHead n := by
    funext z
    rw [Fin.sum_univ_castSucc]
    simp only [mHead, Fin.coe_castSucc, Fin.is_lt, if_true, Fin.val_last, lt_self_iff_false, if_false,
      mul_zero, add_zero, Finset.sum_div, one_div]
    exact Finset.sum_congr rfl fun x _ => (div_eq_mul_inv _ _).symm
  have hs : ∑ k : Fin (n + 1), (if k.val < n then 1 / (n : ℝ) else 0) ^ 2 = 1 / (n : ℝ) := by
    rw [Fin.sum_univ_castSucc]
    simp
    field_simp
  rw [hf, hs] at h
  exact h

private lemma tauHead_law (hn : 0 < n) :
    (stdPi (n + 1)).map (tauHead n) = gaussianReal 0 (1 / ((n : ℝ) * (n + 1))).toNNReal := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  have h := TensorEngine.Programs.Stab.map_sum_gaussian (ι := Fin (n + 1))
    (fun p => if p.val < n then 1 / ((n : ℝ) * (n + 1)) else -(1 / ((n : ℝ) + 1)))
  have hf : (fun z : Fin (n + 1) → ℝ => ∑ k, z k *
      (if k.val < n then 1 / ((n : ℝ) * (n + 1)) else -(1 / ((n : ℝ) + 1)))) = tauHead n := by
    funext z
    rw [Fin.sum_univ_castSucc]
    simp only [tauHead, mHead, Fin.coe_castSucc, Fin.is_lt, if_true, Fin.val_last, lt_self_iff_false,
      if_false, Nat.cast_add, Nat.cast_one]
    rw [← Finset.sum_mul]
    field_simp
    ring
  have hs : ∑ k : Fin (n + 1), (if k.val < n then 1 / ((n : ℝ) * (n + 1)) else -(1 / ((n : ℝ) + 1))) ^ 2 =
      1 / ((n : ℝ) * (n + 1)) := by
    rw [Fin.sum_univ_castSucc]
    simp
    field_simp
    ring
  rw [hf, hs] at h
  exact h


/-- Dropping the last centred coordinate makes the centred Gaussian vector absolutely continuous:
    its law is dominated by √(n+1) times the iid law. -/
lemma centredHead_dominated (hn : 0 < n) :
    (stdPi (n + 1)).map (centredHead n) ≤ ENNReal.ofReal (√((n : ℝ) + 1)) • stdPi n := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  let W : (Fin (n + 1) → ℝ) → (Fin n → ℝ) := (headMat n).mulVecLin
  let U : (Fin (n + 1) → ℝ) → (Fin 2 → ℝ) := (lastMat n).mulVecLin
  have hind : IndepFun W U (stdPi (n + 1)) := indepFun_linear _ _ (headMat_lastMat hn)
  have hWm : Measurable W := (LinearMap.continuous_of_finiteDimensional _).measurable
  have hmH : mHead n = (fun u : Fin 2 → ℝ => u 0) ∘ U := funext fun z => (lastMat_zero n z).symm
  have htH : tauHead n = (fun u : Fin 2 → ℝ => (u 0 - u 1) / ((n + 1 : ℕ) : ℝ)) ∘ U :=
    funext fun z => by simp [tauHead, U, lastMat_zero, lastMat_one]
  have hmm : Measurable (mHead n) := by
    rw [hmH]
    exact (measurable_pi_apply 0).comp (LinearMap.continuous_of_finiteDimensional _).measurable
  have htm : Measurable (tauHead n) := by
    rw [htH]
    exact (by fun_prop : Measurable fun u : Fin 2 → ℝ => (u 0 - u 1) / ((n + 1 : ℕ) : ℝ)).comp
      (LinearMap.continuous_of_finiteDimensional _).measurable
  have hIm : IndepFun W (mHead n) (stdPi (n + 1)) := by
    rw [hmH]
    exact hind.comp measurable_id (measurable_pi_apply 0)
  have hIt : IndepFun W (tauHead n) (stdPi (n + 1)) := by
    rw [htH]
    exact hind.comp measurable_id (by fun_prop)
  let Θ : (Fin n → ℝ) × ℝ → (Fin n → ℝ) := fun p j => p.1 j + p.2
  have hΘ : Measurable Θ := by fun_prop
  have hsum (z : Fin (n + 1) → ℝ) : ∑ k, z k = n * mHead n z + z (Fin.last n) := by
    rw [Fin.sum_univ_castSucc]
    unfold mHead
    field_simp
  have h1 : centredHead n = Θ ∘ (fun z => (W z, tauHead n z)) := by
    funext z j
    simp only [Function.comp, Θ, centredHead, W, headMat_apply, tauHead, hsum]
    push_cast
    field_simp
    ring
  have h2 : (fun (z : Fin (n + 1) → ℝ) (j : Fin n) => z j.castSucc) =
      Θ ∘ (fun z => (W z, mHead n z)) := by
    funext z j
    simp only [Function.comp, Θ, W, headMat_apply]
    ring
  have hdom := gaussianReal_le_smul (v₁ := (1 / (n : ℝ)).toNNReal)
    (v₂ := (1 / ((n : ℝ) * (n + 1))).toNNReal)
    (by rw [Ne, Real.toNNReal_eq_zero, not_le]; positivity) (by
      apply Real.toNNReal_le_toNNReal
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [Nat.cast_nonneg (α := ℝ) n])
  have hc : √(((1 / (n : ℝ)).toNNReal : ℝ) / ((1 / ((n : ℝ) * (n + 1))).toNNReal : ℝ)) =
      √((n : ℝ) + 1) := by
    rw [Real.coe_toNNReal _ (by positivity), Real.coe_toNNReal _ (by positivity)]
    congr 1
    field_simp
  rw [hc, ← mHead_law hn, ← tauHead_law hn] at hdom
  have hprodτ := hIt.map_prod_eq_prod_map_map hWm.aemeasurable htm.aemeasurable
  have hprodm := hIm.map_prod_eq_prod_map_map hWm.aemeasurable hmm.aemeasurable
  calc (stdPi (n + 1)).map (centredHead n)
      = ((stdPi (n + 1)).map (fun z => (W z, tauHead n z))).map Θ := by
        rw [Measure.map_map hΘ (hWm.prodMk htm), h1]
    _ = (((stdPi (n + 1)).map W).prod ((stdPi (n + 1)).map (tauHead n))).map Θ := by rw [hprodτ]
    _ ≤ (((stdPi (n + 1)).map W).prod
          (ENNReal.ofReal (√((n : ℝ) + 1)) • (stdPi (n + 1)).map (mHead n))).map Θ :=
        Measure.map_mono (Measure.prod_mono le_rfl hdom) hΘ
    _ = ENNReal.ofReal (√((n : ℝ) + 1)) •
          (((stdPi (n + 1)).map W).prod ((stdPi (n + 1)).map (mHead n))).map Θ := by
        rw [Measure.prod_smul_right, Measure.map_smul]
        exact hΘ.aemeasurable
    _ = ENNReal.ofReal (√((n : ℝ) + 1)) • stdPi n := by
        rw [← hprodm, Measure.map_map hΘ (hWm.prodMk hmm), ← h2]
        congr 1
        exact stdG_map_comp (g := Fin.castSucc) (Fin.castSucc_injective n)

end TensorEngine.WidthRegion
