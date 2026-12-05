/- The untruncated propagation estimate: use a squared operator-norm envelope only
   for the dependent input; the independent input retains its exact second moment. -/
import TensorEngine.Proofs.Composition3.ReuseMoments
import TensorEngine.Proofs.Composition3.Layer
import TensorEngine.Proofs.TrainedRules.GaussFields
import TensorEngine.Proofs.TrainedRules.SplitBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

theorem propagation_split_of_envelope {Ω : Type} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {m p : ℕ} (hm : 0 < m) (hp : 0 < p) (k : ℝ) (Z : Fin p → Fin m → Ω → ℝ) (b e : Fin m → Ω → ℝ)
    (hZm : ∀ i j, Measurable (Z i j)) (hZind : iIndepFun (fun q : Fin p × Fin m => Z q.1 q.2))
    (hZlaw : ∀ i j, HasLaw (Z i j) (gaussianReal 0 1)) (hb : ∀ j, MemLp (b j) 4) (he : ∀ j, MemLp (e j) 2)
    (hind : IndepFun (fun ω (q : Fin p × Fin m) => Z q.1 q.2 ω) (fun ω j => e j ω))
    (henv : ∃ G : Ω → ℝ, MemLp G 2 ∧ (∫ ω, G ω ^ 2) ≤ 1156 * ((m : ℝ) + p) ^ 2 ∧
      ∀ ω (u : Fin m → ℝ), ∑ i, (∑ j, Z i j ω * u j) ^ 2 ≤ G ω * ∑ j, u j ^ 2) :
    let B := fun ω => Ops.meanSquare m (fun j => b j ω)
    let E := fun ω => Ops.meanSquare m (fun j => e j ω)
    let Y := fun ω => Ops.meanSquare p (Ops.linear k (fun i j => Z i j ω) (fun j => b j ω + e j ω))
    Integrable Y ∧
    (∫ ω, Y ω) ≤ 68 * k ^ 2 * ((m : ℝ) + (m : ℝ) ^ 2 / p) * Real.sqrt (∫ ω, (B ω) ^ 2)
        + 2 * k ^ 2 * m * (∫ ω, E ω) ∧
    ∀ K : ℝ, 1 ≤ K → (∫ ω, (B ω) ^ 2) ≤ K * (∫ ω, B ω) ^ 2 →
      (∫ ω, Y ω) ≤ 68 * Real.sqrt K * k ^ 2 * ((m : ℝ) + (m : ℝ) ^ 2 / p) * (∫ ω, B ω)
        + 2 * k ^ 2 * m * (∫ ω, E ω) := by
  intro B E Y
  obtain ⟨G, hG2, hGs, hop⟩ := henv
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have hp' : (0 : ℝ) < p := by exact_mod_cast hp
  let C := fun ω => Ops.meanSquare p (Ops.linear k (fun i j => Z i j ω) (fun j => e j ω))
  have hZ2 := fun i j => memLp_of_stdGauss (hZlaw i j)
  have hrow : ∀ i, IndepFun (fun ω j => Z i j ω) (fun ω j => e j ω) := fun i =>
    hind.comp (φ := fun M : Fin p × Fin m → ℝ => fun j => M (i, j)) (ψ := id) (by fun_prop) measurable_id
  have hC2 (i) : MemLp (fun ω => (∑ j, Z i j ω * e j ω) * k) 2 :=
    Comp3.layer_memLp k (Z i) e (hZ2 i) he (hrow i)
  have hCi : Integrable C := by
    simp only [C, Ops.meanSquare_eq, Ops.linear_apply]
    exact (integrable_finsetSum _ fun i _ => (hC2 i).integrable_sq).div_const _
  have hCexp : (∫ ω, C ω) = k ^ 2 * m * (∫ ω, E ω) := by
    have hrowexp (i) : ∫ ω, ((∑ j, Z i j ω * e j ω) * k) ^ 2 = k ^ 2 * ∑ j, ∫ ω, e j ω ^ 2 := by
      have h := Comp3.layer_second_moment k 1 (Z i) e (hZ2 i) he (hrow i)
        (fun j j' hne => integral_mul_of_stdGauss (hZlaw i j) (hZlaw i j') <|
          hZind.indepFun (show ((i, j) : Fin p × Fin m) ≠ (i, j') by simpa using hne))
        (fun j => by simpa using integral_sq_of_stdGauss (hZlaw i j))
      simpa using h
    simp only [C, E, Ops.meanSquare_eq, Ops.linear_apply, integral_div,
      integral_finsetSum _ (fun i _ => (hC2 i).integrable_sq),
      integral_finsetSum _ (fun j _ => (he j).integrable_sq), hrowexp,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hB2 : MemLp B 2 := by
    simp only [B, Ops.meanSquare_eq, div_eq_mul_inv]
    apply MemLp.mul_const
    refine memLp_finsetSum _ fun j _ => ?_
    simp only [sq]
    exact (show MemLp (b j * b j) 2 from (hb j).mul (hb j))
  have hG0 (ω) : 0 ≤ G ω := by
    have h := hop ω (fun _ => 1)
    simp only [one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at h
    exact nonneg_of_mul_nonneg_left ((Finset.sum_nonneg fun _ _ => sq_nonneg _).trans h) hm'
  let a := k ^ 2 * m / p
  have ha : 0 ≤ a := by dsimp [a]; positivity
  have hpt (ω) : Y ω ≤ 2 * (a * (G ω * B ω) + C ω) := by
    dsimp only [Y]
    rw [linear_add_apply]
    refine (ms_add_le _ _ _).trans ?_
    gcongr 2 * (?_ + _)
    have h := hop ω (fun j => b j ω)
    simp only [Ops.meanSquare_eq, Ops.linear_apply, B, mul_pow, ← Finset.sum_mul]
    rw [div_le_iff₀ hp']
    calc (∑ i, (∑ j, Z i j ω * b j ω) ^ 2) * k ^ 2
        ≤ (G ω * ∑ j, b j ω ^ 2) * k ^ 2 := mul_le_mul_of_nonneg_right h (sq_nonneg _)
      _ = _ := by dsimp [a]; field_simp
  have hAB : Integrable (fun ω => a * (G ω * B ω)) := (hG2.integrable_mul hB2).const_mul a
  have hdom := hAB.add hCi
  have hYm : AEStronglyMeasurable Y := by
    simp only [Y, Ops.meanSquare_eq, Ops.linear_apply, div_eq_mul_inv]
    exact (Finset.aestronglyMeasurable_fun_sum _ fun i _ =>
      ((Finset.aestronglyMeasurable_fun_sum _ fun j _ => (hZm i j).aestronglyMeasurable.mul
        ((hb j).aestronglyMeasurable.add (he j).aestronglyMeasurable)).mul_const k).pow 2).mul_const _
  have hYi : Integrable Y := (hdom.const_mul 2).mono' hYm (ae_of_all _ fun ω => by
    rw [Real.norm_of_nonneg (show 0 ≤ Y ω from Ops.meanSquare_nonneg _ _)]
    exact hpt ω)
  have hholder := integral_mul_le_Lp_mul_Lq_of_nonneg Real.HolderConjugate.two_two
    (ae_of_all _ hG0) (ae_of_all _ fun ω => show 0 ≤ B ω from Ops.meanSquare_nonneg _ _)
    (by simpa using hG2) (by simpa using hB2)
  have hprod : (∫ ω, G ω * B ω) ≤ 34 * ((m : ℝ) + p) * Real.sqrt (∫ ω, B ω ^ 2) := by
    have hcs : (∫ ω, G ω * B ω) ≤ Real.sqrt (∫ ω, G ω ^ 2) * Real.sqrt (∫ ω, B ω ^ 2) := by
      simpa [Real.sqrt_eq_rpow, Real.rpow_two] using hholder
    refine hcs.trans (mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _))
    apply Real.sqrt_le_iff.mpr
    exact ⟨by positivity, hGs.trans_eq (by ring)⟩
  have hmain := integral_mono hYi (hdom.const_mul 2) hpt
  change (∫ ω, Y ω) ≤ ∫ ω, 2 * (a * (G ω * B ω) + C ω) at hmain
  rw [integral_const_mul, integral_add hAB hCi,
    integral_const_mul, hCexp] at hmain
  have halg : 2 * (a * (34 * ((m : ℝ) + p))) = 68 * k ^ 2 * ((m : ℝ) + (m : ℝ) ^ 2 / p) := by
    dsimp [a]
    field_simp
    ring
  have h := mul_le_mul_of_nonneg_left hprod ha
  refine ⟨hYi, ?_, ?_⟩
  · rw [← halg]; linarith only [hmain, h]
  · intro K hK hBK
    have hB0 : 0 ≤ ∫ ω, B ω := integral_nonneg fun ω => Ops.meanSquare_nonneg _ _
    have hs := Real.sqrt_le_sqrt hBK
    rw [Real.sqrt_mul (by linarith), Real.sqrt_sq hB0] at hs
    have hh := mul_le_mul_of_nonneg_left hs (show 0 ≤ 2 * (a * (34 * ((m : ℝ) + p))) by positivity)
    rw [halg] at hh
    linarith only [hmain, h, hh, congrArg (· * Real.sqrt (∫ ω, B ω ^ 2)) halg]

end TensorEngine.Rules.Trained
