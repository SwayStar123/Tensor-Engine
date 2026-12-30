/- Going from empirical averages to one entry of the trained network requires uniform
   integrability. Use the actual clipping moment tables, not just tightness in probability. -/
import TensorEngine.Proofs.Programs.Outer.MomBdd
import TensorEngine.Proofs.ProgramsModes.RowLimits

open MeasureTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Outer

open ProgramsModes VardimReal ClipMom

variable {M K : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {r : ℕ → ℕ} {ψ : Kern r}

/-- The executed G-vars and registers, with their common limit row. -/
def rowModel (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (r : ℕ → ℕ) (ψ : Kern r) (K : ℕ) :
    RowModel (fun n => Idx M n → ℝ) (Fin K → ℝ) id (K + K) where
  law := matsLaw M
  row := exRows mat tr σ r ψ K
  noise := stdPi K
  limitRow := ket mat tr σ r ψ K K
  law_prob := fun _ => inferInstance
  noise_prob := inferInstance

variable (hψ : KernPL r ψ)
include hψ

private lemma exRows_measurable (n : ℕ) :
    Measurable (exRows mat tr σ r ψ K n) := by
  have hg : Measurable (exG mat tr σ r ψ n K) :=
    GenX.measurable_gvarsX mat tr (meas_xO σ hψ.meas) K
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
  refine Fin.addCases (fun c => ?_) (fun c => ?_) j
  · simp only [exRows, row, Fin.append_left]
    exact (measurable_pi_apply _).comp ((measurable_pi_apply _).comp hg)
  · simp only [exRows, row, Fin.append_right]
    exact (measurable_pi_apply _).comp ((measurable_reg hψ.meas c).comp hg)

private lemma exRows_exchangeable (n : ℕ) :
    Blocks.Exchangeable ((matsLaw M n).map (exRows mat tr σ r ψ K n)) := by
  intro π
  let R := exRows mat tr σ r ψ K n
  let S := S0 mat tr
  have hm : Measurable R := exRows_measurable hψ n
  have hp : Measurable (fun x : Fin n → Fin (K + K) → ℝ => fun i => x (π i)) :=
    measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hT : MeasurePreserving _ _ (matsLaw M n) := toIdx_measurePreserving S n
  have hP := permuteWeights_measurePreserving S (N := wd n) fun _ => π
  have he : (fun Ws i => R Ws (π i)) ∘ toIdx S n =
      (R ∘ toIdx S n) ∘ permuteWeights S (fun _ => π) := by
    funext W i
    change R (mats mat tr W) (π i) = R (mats mat tr (permuteWeights (S0 mat tr) (fun _ => π) W)) i
    simp only [R, exRows, row, exG, mats_permute, gvarsT_perm (xO_equiv ψ σ), reg_perm]
  rw [Measure.map_map hp hm]
  change (matsLaw M n).map (fun Ws i => R Ws (π i)) = (matsLaw M n).map R
  have hπ : Measurable (fun Ws i => R Ws (π i)) := hp.comp hm
  rw [← hT.map_eq, Measure.map_map hπ hT.measurable, he,
    ← Measure.map_map (hm.comp hT.measurable) hP.measurable, hP.map_eq, Measure.map_map hm hT.measurable]

/-- Every expected empirical power of the joint row is uniformly bounded in n. -/
theorem row_moment_bound (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (K q : ℕ) :
    ∃ B : ℝ, ∀ n, 1 ≤ n →
      Integrable (fun W => momA q (exRows mat tr σ r ψ K n W)) (matsLaw M n) ∧
      (∫ W, momA q (exRows mat tr σ r ψ K n W) ∂matsLaw M n) ≤ B := by
  obtain ⟨A, m, hA, hdom⟩ := momDom_row (a := K) hψ.unif K le_rfl q
  obtain ⟨Λ, P, hc⟩ := clippable_xO hψ.unif σ K
  let p := 2 * (m + 1)
  choose B hB using fun k : Fin K =>
    moment_tables (mat := mat) (tr := tr) hc k k.isLt p
  let c := A * 2 ^ (m + 1)
  refine ⟨c * (1 + ∑ k, max (B k) 0), fun n hn => ?_⟩
  let G := exG mat tr σ r ψ n K
  let Y (k : Fin K) (W : Idx M n → ℝ) := (∑ i, |G W i k| ^ p) / n
  have hg : Measurable G := GenX.measurable_gvarsX mat tr (meas_xO σ hψ.meas) K
  have hY (k : Fin K) : Integrable (Y k) (matsLaw M n) ∧
      (∫ W, Y k W ∂matsLaw M n) ≤ max (B k) 0 := by
    refine integrable_integral_le ?_ (fun _ => by
      unfold Y
      positivity) (le_max_right _ _) ?_
    · exact (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply k).comp
        ((measurable_pi_apply i).comp hg)).abs.pow_const _).div_const _
    · have hT := toIdx_measurePreserving (S0 mat tr) n
      refine le_trans ?_ (ENNReal.ofReal_le_ofReal (le_max_left _ _))
      refine le_trans (le_of_eq (hT.lintegral_comp_emb (toIdx_measurableEmbedding (S0 mat tr) n) _).symm) ?_
      refine (le_of_eq (lintegral_congr fun W => ?_)).trans (hB k n hn)
      simp only [Y, G, exG, stage_col]
  have hi := integrable_finsetSum univ fun k _ => (hY k).1
  have h := ((integrable_const (μ := matsLaw M n) (1 : ℝ)).add hi).const_mul c
  have hm := exRows_measurable (mat := mat) (tr := tr) (σ := σ) (K := K) hψ n
  have ha : Measurable fun W => momA q (exRows mat tr σ r ψ K n W) :=
    (Finset.measurable_sum _ fun i _ =>
      (((measurable_pi_apply i).comp hm).norm.const_add 1).pow_const q).div_const _
  have hb (W : Idx M n → ℝ) :
      momA q (exRows mat tr σ r ψ K n W) ≤ c * (1 + ∑ k, Y k W) := by
    refine (hdom n hn (G W)).trans ?_
    rw [show c = A * 2 ^ (m + 1) from rfl, mul_assoc]
    exact mul_le_mul_of_nonneg_left (momA_le_cols hn m (G W)) hA
  have hi' := h.mono' ha.aestronglyMeasurable (ae_of_all _ fun W => by
    rw [Real.norm_eq_abs, abs_of_nonneg (momA_nonneg _ _)]
    exact hb W)
  refine ⟨hi', (integral_mono hi' h hb).trans ?_⟩
  simp only [Pi.add_apply, integral_const_mul, integral_add (integrable_const _) hi, integral_const,
    probReal_univ, one_smul, integral_finsetSum _ fun k _ => (hY k).1]
  exact mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum fun k _ => (hY k).2)) (by
    unfold c
    positivity)

/-- Uniform integrability and symmetry turn the empirical master theorem into a
   statement about expected values at every coordinate, with no rank condition. -/
theorem mean_modes (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (K : ℕ) :
    (rowModel mat tr σ r ψ K).MeanModes.{0} := by
  let D := rowModel mat tr σ r ψ K
  have hm (n : ℕ) : Measurable (D.row n) := exRows_measurable hψ n
  have hg : GenX.Good D.row D.limitRow := (master_xO hψ K).2.2
  refine D.meanModes_of_estimates (plTests_testClass _) tendsto_id
    ⟨hm, (StableDeg.continuous_Z hg.1).measurable, ?_, fun n => exRows_exchangeable hψ n⟩ ?_ ?_
  · rintro f ⟨L, p, hf⟩
    exact StableDeg.integrable_comp_Z hg.1 hf
  · rintro f ⟨L, p, hf⟩ n i
    have hn : 1 ≤ n := Fin.pos i
    obtain ⟨_, hB⟩ := row_moment_bound hψ mat tr σ K (p + 1)
    refine (((hB n hn).1.const_mul (n : ℝ)).const_mul (|f 0| + |L|)).mono'
      (hf.continuous.measurable.comp ((measurable_pi_apply i).comp (hm n))).aestronglyMeasurable
      (ae_of_all _ fun W => ?_)
    rw [Real.norm_eq_abs]
    refine (hf.growth _).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
    change _ ≤ ((id n : ℕ) : ℝ) * momA (p + 1) (D.row n W)
    rw [momA, mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr (Fin.pos i).ne')]
    exact single_le_sum (f := fun j => (1 + ‖D.row n W j‖) ^ (p + 1)) (fun _ _ => by positivity) (mem_univ i)
  · rintro f ⟨L, p, hf⟩ q hq
    have hmeas := D.measurable_average hf.continuous.measurable
    let C := |f 0| + |L| + |D.expectation f|
    have hc : 0 ≤ C := by
      unfold C
      positivity
    obtain ⟨B, hB⟩ := row_moment_bound hψ mat tr σ K ((p + 1) * (2 * q))
    refine tendsto_integral_pow_of_cvp (μ := matsLaw M) (A := D.average f)
      (ℓ := D.expectation f) (hg.2 f L p hf) (fun n => hmeas n (hm n)) hq
      (Mb := C ^ (2 * q) * B) ?_
    filter_upwards [eventually_ge_atTop 1] with n hn
    have hb (W : Idx M n → ℝ) : |D.average f n W - D.expectation f| ^ (2 * q) ≤
        C ^ (2 * q) * momA ((p + 1) * (2 * q)) (D.row n W) := by
      refine le_trans ?_ (mul_le_mul_of_nonneg_left (momA_pow_le hn (p + 1) (2 * q) (D.row n W))
        (pow_nonneg hc _))
      rw [← mul_pow]
      refine pow_le_pow_left₀ (abs_nonneg _) ((abs_sub _ _).trans ?_) _
      rw [show C = _ + |D.expectation f| from rfl, add_mul]
      refine add_le_add ?_ (le_mul_of_one_le_right (abs_nonneg _) (one_le_momA hn _ _))
      change |(∑ i, f (D.row n W i)) / (n : ℝ)| ≤ _
      rw [abs_div, abs_of_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n), momA, ← mul_div_assoc, mul_sum]
      exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
        (sum_le_sum fun i _ => hf.growth _)) (Nat.cast_nonneg n)
    have hi := (hB n hn).1.const_mul (C ^ (2 * q))
    have hi' := hi.mono' (((hmeas n (hm n)).sub_const (D.expectation f)).abs.pow_const
      (2 * q)).aestronglyMeasurable (ae_of_all _ fun W => by
        rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) _)]
        exact hb W)
    refine ⟨hi', (integral_mono hi' hi hb).trans ?_⟩
    rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left (hB n hn).2 (pow_nonneg hc _)

end TensorEngine.Programs.Outer
