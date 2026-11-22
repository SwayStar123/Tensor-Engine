import Mathlib.Analysis.Real.Pi.Bounds
import TensorEngine.Proofs.Programs.OuterAS.Counterexample
import TensorEngine.Proofs.Programs.OuterNG.Transport

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open Rate OuterAS OuterRate

/-- P74 §8, [TP4b:433]: outside summable exceptions the exact allowance is a deterministic subpower factor. -/
theorem completeOrder_iff_subpower_envelope {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] (a : ℝ) (X : ∀ n, Ω n → ℝ) :
    CompleteOrder μ a X ↔ ∃ (u : ℕ → ℝ) (B : ∀ n, Set (Ω n)),
      (∀ n, 0 < u n) ∧ (∀ ε : ℝ, 0 < ε →
        Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε) * u n) atTop (𝓝 0)) ∧
      (∀ n, MeasurableSet (B n)) ∧ SummableRate (fun n => μ n (B n)) ∧
      ∀ n, 0 < n → ∀ ω ∉ B n, |X n ω| ≤ (n : ℝ) ^ a * u n := by
  sorry

def logCopy (amplitude : CopySpace → ℝ) (n : ℕ) (ω : CopySpace) : ℝ :=
  (copyProgram 1 0 (0 : Fin 1)).avg (K := 1) copyTest
    (fun _ => amplitude ω * (Real.log ((n : ℝ) + 1) / Real.sqrt n)) (ω.2 n)

/-- P74 §8: scaled moments of this executed Avg diverge after every summable deletion [TP4b:433]. -/
theorem logCopy_scaled_moments (amplitude : CopySpace → ℝ) (hm : Measurable amplitude)
    (ha : ∀ᵐ ω ∂copyLaw, amplitude ω ∈ Set.Icc (1 : ℝ) 2) :
    RootRate (fun _ => copyLaw) (logCopy amplitude) ∧
      ∀ (k : ℕ), 0 < k → ∀ B : ℕ → Set CopySpace, (∀ n, MeasurableSet (B n)) →
        SummableRate (fun n => copyLaw (B n)) →
        Tendsto (fun n : ℕ => ∫ ω in (B n)ᶜ, |Real.sqrt n * logCopy amplitude n ω| ^ k ∂copyLaw)
          atTop atTop := by
  sorry

/-- The two empirical errors differ by at most the paired row error, P74 (V), [TP4b:lem:otimes_tp_comparison]. -/
theorem wasserstein_sampling_comparison {j n : ℕ} (A B : Fin n → Fin j → ℝ)
    (ν : Measure (Fin j → ℝ)) [IsProbabilityMeasure ν] :
    wasserstein 2 (empiricalLaw A) ν ≤ ENNReal.ofReal (traceDistance A B) +
      wasserstein 2 (empiricalLaw B) ν := by
  sorry

open ProbabilityTheory in
/-- The standard normal density is bounded by one half on every translated interval. -/
private lemma gaussian_interval_mass_le (a r : ℝ) :
    gaussianReal 0 1 (Set.Icc (a - r) (a + r)) ≤ ENNReal.ofReal r := by
  have hs : (2 : ℝ) ≤ Real.sqrt (2 * Real.pi) :=
    Real.le_sqrt_of_sq_le (by linarith [Real.pi_gt_three])
  have hpdf (x : ℝ) : gaussianPDF 0 1 x ≤ ENNReal.ofReal (1 / 2 : ℝ) := by
    rw [gaussianPDF]
    apply ENNReal.ofReal_le_ofReal
    rw [gaussianPDFReal_def]
    simp only [NNReal.coe_one, mul_one, sub_zero]
    have hExp : Real.exp (-(x ^ 2) / 2) ≤ 1 := by
      exact Real.exp_le_one_iff.mpr
        (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (sq_nonneg x)) (by norm_num))
    calc
      _ ≤ (Real.sqrt (2 * Real.pi))⁻¹ * 1 :=
        mul_le_mul_of_nonneg_left hExp (inv_nonneg.mpr (Real.sqrt_nonneg _))
      _ = 1 / Real.sqrt (2 * Real.pi) := by rw [mul_one, one_div]
      _ ≤ _ := div_le_div_of_nonneg_left zero_le_one (by norm_num) hs
  rw [gaussianReal_apply 0 (v := 1) one_ne_zero]
  calc
    _ ≤ ∫⁻ _ in Set.Icc (a - r) (a + r), ENNReal.ofReal (1 / 2 : ℝ) := lintegral_mono hpdf
    _ = _ := by
      rw [lintegral_const, Measure.restrict_apply_univ, Real.volume_Icc,
        ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 2)]
      exact congrArg ENNReal.ofReal (by ring)

/-- The iid Gaussian ket has an n⁻¹ᐟᵈ sampling floor for all q ≥ 1, P74 (V), [TP4b:1241-1246]. -/
theorem gaussian_quantization_floor {d n : ℕ} (hd : 0 < d) (hn : 0 < n)
    (A : Fin n → Fin d → ℝ) {q : ℝ} (hq : 1 ≤ q) :
    ENNReal.ofReal ((1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / (d : ℝ)))) ≤
      wasserstein q (empiricalLaw A) (stdPi d) := by
  classical
  have hnR : 0 < (n : ℝ) := by exact_mod_cast hn
  have hdR : 0 < (d : ℝ) := by exact_mod_cast hd
  have hq0 : 0 < q := lt_of_lt_of_le zero_lt_one hq
  let r : ℝ := (1 / 2) * (n : ℝ) ^ (-(1 / (d : ℝ)))
  have hr : 0 < r := mul_pos (by norm_num) (Real.rpow_pos_of_pos hnR _)
  have hscale : r / 2 = (1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / (d : ℝ))) := by
    dsimp [r]
    ring
  have hrpow : (n : ℝ) * r ^ d = (1 / 2 : ℝ) ^ d := by
    have hexp : -(1 / (d : ℝ)) * (d : ℝ) = -1 := by
      rw [one_div, neg_mul, inv_mul_cancel₀ hdR.ne']
    dsimp [r]
    rw [mul_pow, ← Real.rpow_natCast ((n : ℝ) ^ (-(1 / (d : ℝ)))) d,
      ← Real.rpow_mul hnR.le, hexp, Real.rpow_neg_one]
    calc
      _ = (1 / 2 : ℝ) ^ d * ((n : ℝ) * (n : ℝ)⁻¹) := by ring
      _ = _ := by rw [mul_inv_cancel₀ hnR.ne', mul_one]
  have hhalf_pow : (1 / 2 : ℝ) ^ d ≤ (1 / 2 : ℝ) := by
    have hd1 : (1 : ℝ) ≤ d := by exact_mod_cast (Nat.succ_le_of_lt hd)
    calc
      (1 / 2 : ℝ) ^ d = (1 / 2 : ℝ) ^ (d : ℝ) := (Real.rpow_natCast _ _).symm
      _ ≤ (1 / 2 : ℝ) ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_ge (by norm_num) (by norm_num) hd1
      _ = _ := Real.rpow_one _
  let half : ℝ≥0∞ := ENNReal.ofReal (1 / 2 : ℝ)
  have hhalf_le : half ≤ 1 := by
    rw [← ENNReal.ofReal_one]
    exact ENNReal.ofReal_le_ofReal (by norm_num)
  let cube (i : Fin n) : Set (Fin d → ℝ) :=
    Set.pi Set.univ (fun j => Set.Icc (A i j - r) (A i j + r))
  let covered : Set (Fin d → ℝ) := ⋃ i, cube i
  have hcovered : MeasurableSet covered :=
    MeasurableSet.iUnion fun i =>
      MeasurableSet.pi Set.countable_univ fun _ _ => measurableSet_Icc
  have hcube (i : Fin n) : stdPi d (cube i) ≤ ENNReal.ofReal r ^ d := by
    simp only [stdPi, cube, Measure.pi_pi]
    calc
      _ ≤ ∏ _ : Fin d, ENNReal.ofReal r :=
        Finset.prod_le_prod fun j _ => gaussian_interval_mass_le (A i j) r
      _ = _ := by simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  have hmass : stdPi d covered ≤ half := by
    calc
      stdPi d covered ≤ ∑ i, stdPi d (cube i) := by
        simpa only [tsum_fintype] using (measure_iUnion_le (μ := stdPi d) cube)
      _ ≤ ∑ _ : Fin n, ENNReal.ofReal r ^ d := Finset.sum_le_sum fun i _ => hcube i
      _ = (n : ℝ≥0∞) * ENNReal.ofReal r ^ d := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = ENNReal.ofReal ((n : ℝ) * r ^ d) := by
        rw [ENNReal.ofReal_mul hnR.le, ENNReal.ofReal_pow hr.le, ENNReal.ofReal_natCast]
      _ ≤ half := by
        rw [hrpow]
        exact ENNReal.ofReal_le_ofReal hhalf_pow
  rw [← hscale, wasserstein]
  refine le_iInf fun π => le_iInf fun hπ₁ => le_iInf fun hπ₂ => ?_
  have hRange : MeasurableSet (Set.range A) := (Set.finite_range A).measurableSet
  have hfirst : ∀ᵐ z ∂π, z.1 ∈ Set.range A := by
    rw [ae_iff]
    change π (Prod.fst ⁻¹' (Set.range A)ᶜ) = 0
    rw [← Measure.fst_apply hRange.compl, hπ₁, empiricalLaw, if_neg hn.ne']
    have hdirac (i : Fin n) : Measure.dirac (A i) (Set.range A)ᶜ = 0 := by
      have hi : A i ∉ (Set.range A)ᶜ := fun h => h ⟨i, rfl⟩
      rw [Measure.dirac_apply' _ hRange.compl, Set.indicator_of_notMem hi]
    simp only [Measure.smul_apply, smul_eq_mul, Measure.finsetSum_apply, hdirac,
      Finset.sum_const_zero, mul_zero]
  let far : Set ((Fin d → ℝ) × (Fin d → ℝ)) := Prod.snd ⁻¹' coveredᶜ
  have hfar : MeasurableSet far := measurable_snd hcovered.compl
  have hfar_mass : half ≤ π far := by
    change half ≤ π (Prod.snd ⁻¹' coveredᶜ)
    rw [← Measure.snd_apply hcovered.compl, hπ₂,
      measure_compl hcovered (measure_ne_top _ _), measure_univ]
    calc
      half = 1 - half := by
        dsimp [half]
        rw [← ENNReal.ofReal_one, ← ENNReal.ofReal_sub 1 (by norm_num : (0 : ℝ) ≤ 1 / 2)]
        exact congrArg ENNReal.ofReal (by norm_num)
      _ ≤ _ := tsub_le_tsub_left hmass _
  have hcost_far : ∀ᵐ z ∂π.restrict far, ENNReal.ofReal r ^ q ≤ rowDistance z.1 z.2 ^ q := by
    filter_upwards [ae_restrict_of_ae hfirst, ae_restrict_mem hfar] with z hzA hzfar
    apply ENNReal.rpow_le_rpow _ hq0.le
    by_contra hnot
    let x : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 z.1
    let y : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 z.2
    have hdist : dist x y < r := by
      by_contra h
      apply hnot
      change ENNReal.ofReal r ≤ edist x y
      rw [edist_dist]
      exact ENNReal.ofReal_le_ofReal (le_of_not_gt h)
    obtain ⟨i, hi⟩ := hzA
    change z.2 ∉ covered at hzfar
    apply hzfar
    refine Set.mem_iUnion.2 ⟨i, ?_⟩
    intro j _
    have hcoord : |A i j - z.2 j| ≤ dist x y := by
      rw [hi, ← Real.dist_eq]
      exact PiLp.dist_apply_le x y j
    have habs := abs_le.mp (hcoord.trans hdist.le)
    exact ⟨by linarith only [habs.2], by linarith only [habs.1]⟩
  have hcost : ENNReal.ofReal (r / 2) ^ q ≤ ∫⁻ z, rowDistance z.1 z.2 ^ q ∂π := by
    calc
      ENNReal.ofReal (r / 2) ^ q = ENNReal.ofReal r ^ q * half ^ q := by
        rw [show r / 2 = r * (1 / 2) by ring, ENNReal.ofReal_mul hr.le,
          ENNReal.mul_rpow_of_nonneg _ _ hq0.le]
      _ ≤ ENNReal.ofReal r ^ q * half := by
        exact mul_le_mul_left'
          ((ENNReal.rpow_le_rpow_of_exponent_ge hhalf_le hq).trans_eq (ENNReal.rpow_one _)) _
      _ ≤ ENNReal.ofReal r ^ q * π far := mul_le_mul_left' hfar_mass _
      _ = ∫⁻ _ in far, ENNReal.ofReal r ^ q ∂π := by
        rw [lintegral_const, Measure.restrict_apply_univ]
      _ ≤ ∫⁻ z in far, rowDistance z.1 z.2 ^ q ∂π := lintegral_mono_ae hcost_far
      _ ≤ ∫⁻ z, rowDistance z.1 z.2 ^ q ∂π :=
        lintegral_mono' Measure.restrict_le_self le_rfl
  have hroot : q * (1 / q) = 1 := by rw [one_div, mul_inv_cancel₀ hq0.ne']
  calc
    ENNReal.ofReal (r / 2) = (ENNReal.ofReal (r / 2) ^ q) ^ (1 / q) := by
      rw [← ENNReal.rpow_mul, hroot, ENNReal.rpow_one]
    _ ≤ _ := ENNReal.rpow_le_rpow hcost (by positivity)

-- P74 (V) couples to iid ket rows. Three initial vectors already have the joint input ket N(0,I₃) [TP4b:1101-1105].
/-- Pair the three actual Gaussian inputs with themselves at the same row index. -/
theorem gaussian_input_sampling_floor (M : ℕ) {n : ℕ} (hn : 0 < n) :
    MeasurePreserving (Prod.fst : PrimitiveDraw M 3 n → _) (primitiveLaw M 3 n)
      (Measure.pi fun _ : Fin n => stdPi 3) ∧
    ∀ x : PrimitiveDraw M 3 n, traceDistance x.1 x.1 = 0 ∧
      ENNReal.ofReal ((1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / 3 : ℝ))) ≤ wasserstein 2 (empiricalLaw x.1) (stdPi 3) := by
  refine ⟨measurePreserving_fst, fun x => ?_⟩
  constructor
  · simp [traceDistance, Stab.ms]
  · exact gaussian_quantization_floor (by decide : 0 < 3) hn x.1 (by norm_num)

end TensorEngine.Programs.OuterNG
