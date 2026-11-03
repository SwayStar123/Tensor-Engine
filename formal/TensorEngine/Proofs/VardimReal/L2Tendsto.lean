/- L² convergence of random variables with the facts the real-ratio stability proof uses: Lipschitz combinations,
   products, pseudo-Lipschitz images of variables dominated by a function with moments, the L² norm of a difference,
   and the Gram operator of a history. -/
import TensorEngine.Proofs.Limits.PseudoLipschitz
import TensorEngine.Proofs.VardimReal.IdentifyLemmas
import Mathlib.Algebra.Order.Chebyshev

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal

section L2

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- f j → g in L²(μ), every term square integrable. -/
def L2Tendsto (μ : Measure Ω) (f : ℕ → Ω → ℝ) (g : Ω → ℝ) : Prop :=
  (∀ j, MemLp (f j) 2 μ) ∧ MemLp g 2 μ ∧ Tendsto (fun j => ∫ ω, (f j ω - g ω) ^ 2 ∂μ) atTop (𝓝 0)

theorem L2Tendsto.of_lipschitz {n : ℕ} {u : Fin n → ℕ → Ω → ℝ} {v : Fin n → Ω → ℝ}
    (hu : ∀ i, L2Tendsto μ (u i) (v i)) {f : ℕ → Ω → ℝ} {g : Ω → ℝ} (hf : ∀ j, MemLp (f j) 2 μ)
    (hg : MemLp g 2 μ) {K : ℝ} (hb : ∀ j ω, |f j ω - g ω| ≤ K * ∑ i, |u i j ω - v i ω|) :
    L2Tendsto μ f g := by
  refine ⟨hf, hg, ?_⟩
  have hint : ∀ j i, Integrable (fun ω => (u i j ω - v i ω) ^ 2) μ :=
    fun j i => ((hu i).1 j |>.sub (hu i).2.1).integrable_sq
  have hle : ∀ j, ∫ ω, (f j ω - g ω) ^ 2 ∂μ ≤ K ^ 2 * n * ∑ i, ∫ ω, (u i j ω - v i ω) ^ 2 ∂μ := by
    intro j
    rw [← integral_finsetSum _ fun i _ => hint j i, ← integral_const_mul]
    refine integral_mono_of_nonneg (ae_of_all _ fun ω => sq_nonneg _)
      ((integrable_finsetSum _ fun i _ => hint j i).const_mul _) (ae_of_all _ fun ω => ?_)
    have h1 := hb j ω
    have h2 : (f j ω - g ω) ^ 2 ≤ (K * ∑ i, |u i j ω - v i ω|) ^ 2 := by
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) h1 2
    have h3 := sq_sum_le_card_mul_sum_sq (s := univ) (f := fun i => |u i j ω - v i ω|)
    simp only [card_univ, Fintype.card_fin, sq_abs] at h3
    calc
      _ ≤ (K * ∑ i, |u i j ω - v i ω|) ^ 2 := h2
      _ = K ^ 2 * (∑ i, |u i j ω - v i ω|) ^ 2 := by ring
      _ ≤ K ^ 2 * (n * ∑ i, (u i j ω - v i ω) ^ 2) := mul_le_mul_of_nonneg_left h3 (sq_nonneg K)
      _ = _ := by ring
  have hlim : Tendsto (fun j => K ^ 2 * n * ∑ i, ∫ ω, (u i j ω - v i ω) ^ 2 ∂μ) atTop (𝓝 0) := by
    simpa using (tendsto_finsetSum univ fun i _ => (hu i).2.2).const_mul (K ^ 2 * n)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim
    (fun j => integral_nonneg fun ω => sq_nonneg _) hle

theorem L2Tendsto.const {g : Ω → ℝ} (hg : MemLp g 2 μ) : L2Tendsto μ (fun _ => g) g :=
  ⟨fun _ => hg, hg, by simp⟩

theorem L2Tendsto.add {f f' : ℕ → Ω → ℝ} {g g' : Ω → ℝ} (hf : L2Tendsto μ f g)
    (hf' : L2Tendsto μ f' g') :
    L2Tendsto μ (fun j ω => f j ω + f' j ω) (fun ω => g ω + g' ω) := by
  refine L2Tendsto.of_lipschitz (u := ![f, f']) (v := ![g, g']) (K := 1) (fun i => ?_)
    (fun j => (hf.1 j).add (hf'.1 j)) (hf.2.1.add hf'.2.1) (fun j ω => ?_)
  · fin_cases i
    exacts [hf, hf']
  · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, one_mul]
    exact (abs_add_le _ _).trans_eq' (by ring_nf)

theorem norm_sub_sq_of_ae {F G : Lp ℝ 2 μ} {f g : Ω → ℝ} (hF : F =ᵐ[μ] f) (hG : G =ᵐ[μ] g) :
    ‖F - G‖ ^ 2 = ∫ ω, (f ω - g ω) ^ 2 ∂μ := by
  rw [← real_inner_self_eq_norm_sq, L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [Lp.coeFn_sub F G, hF, hG] with ω h1 h2 h3
  simp only [h1, Pi.sub_apply, h2, h3]
  simp [sq]

theorem norm_toLp_sub_sq {f g : Ω → ℝ} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ‖hf.toLp f - hg.toLp g‖ ^ 2 = ∫ ω, (f ω - g ω) ^ 2 ∂μ :=
  norm_sub_sq_of_ae hf.coeFn_toLp hg.coeFn_toLp

theorem inner_toLp {f g : Ω → ℝ} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    inner ℝ (hf.toLp f) (hg.toLp g) = ∫ ω, f ω * g ω ∂μ := by
  rw [L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [hf.coeFn_toLp, hg.coeFn_toLp] with ω h1 h2
  simp [h1, h2, mul_comm]

theorem L2Tendsto.tendsto_toLp {f : ℕ → Ω → ℝ} {g : Ω → ℝ} (h : L2Tendsto μ f g) :
    Tendsto (fun j => (h.1 j).toLp (f j)) atTop (𝓝 (h.2.1.toLp g)) := by
  rw [tendsto_iff_norm_sub_tendsto_zero]
  have hs : ∀ j, ‖(h.1 j).toLp (f j) - h.2.1.toLp g‖ = Real.sqrt (∫ ω, (f j ω - g ω) ^ 2 ∂μ) :=
    fun j => by rw [← norm_toLp_sub_sq, Real.sqrt_sq (norm_nonneg _)]
  simp_rw [hs]
  simpa [Function.comp_def] using (Real.continuous_sqrt.tendsto 0).comp h.2.2

theorem L2Tendsto.integral_mul {f f' : ℕ → Ω → ℝ} {g g' : Ω → ℝ} (hf : L2Tendsto μ f g)
    (hf' : L2Tendsto μ f' g') :
    Tendsto (fun j => ∫ ω, f j ω * f' j ω ∂μ) atTop (𝓝 (∫ ω, g ω * g' ω ∂μ)) := by
  simp_rw [← inner_toLp (hf.1 _) (hf'.1 _), ← inner_toLp hf.2.1 hf'.2.1]
  exact hf.tendsto_toLp.inner hf'.tendsto_toLp

theorem L2Tendsto.tendsto_integral [IsFiniteMeasure μ] {f : ℕ → Ω → ℝ} {g : Ω → ℝ}
    (h : L2Tendsto μ f g) :
    Tendsto (fun j => ∫ ω, f j ω ∂μ) atTop (𝓝 (∫ ω, g ω ∂μ)) := by
  simpa using h.integral_mul (L2Tendsto.const (memLp_const 1))

/-- Two L²-small differences chain. -/
theorem L2Tendsto.of_sub {f c : ℕ → Ω → ℝ} {g : Ω → ℝ} (hf : ∀ j, MemLp (f j) 2 μ)
    (hc : L2Tendsto μ c g)
    (hfc : Tendsto (fun j => ∫ ω, (f j ω - c j ω) ^ 2 ∂μ) atTop (𝓝 0)) : L2Tendsto μ f g := by
  refine ⟨hf, hc.2.1, ?_⟩
  have hle : ∀ j, ∫ ω, (f j ω - g ω) ^ 2 ∂μ ≤
      2 * ∫ ω, (f j ω - c j ω) ^ 2 ∂μ + 2 * ∫ ω, (c j ω - g ω) ^ 2 ∂μ := fun j => by
    have h1 : Integrable (fun ω => (f j ω - c j ω) ^ 2) μ := ((hf j).sub (hc.1 j)).integrable_sq
    have h2 : Integrable (fun ω => (c j ω - g ω) ^ 2) μ := ((hc.1 j).sub hc.2.1).integrable_sq
    rw [← integral_const_mul, ← integral_const_mul, ← integral_add (h1.const_mul 2) (h2.const_mul 2)]
    exact integral_mono_of_nonneg (ae_of_all _ fun _ => sq_nonneg _) ((h1.const_mul 2).add (h2.const_mul 2))
      (ae_of_all _ fun ω => by nlinarith [sq_nonneg (f j ω - 2 * c j ω + g ω)])
  have hlim := (hfc.const_mul 2).add (hc.2.2.const_mul 2)
  simp only [mul_zero, add_zero] at hlim
  exact squeeze_zero (fun j => integral_nonneg fun _ => sq_nonneg _) hle hlim

/-- G is a.e. measurable and nonnegative, and every power of 1 + G is integrable. -/
structure HasMoments (μ : Measure Ω) (G : Ω → ℝ) : Prop where
  aestronglyMeasurable : AEStronglyMeasurable G μ
  nonneg : ∀ ω, 0 ≤ G ω
  integrable : ∀ q : ℕ, Integrable (fun ω => (1 + G ω) ^ q) μ

theorem HasMoments.memLp {G : Ω → ℝ} (hG : HasMoments μ G) (q : ℕ) (c : ℝ) :
    MemLp (fun ω => c * (1 + G ω) ^ q) 2 μ := by
  have hm : AEStronglyMeasurable (fun ω => c * (1 + G ω) ^ q) μ :=
    ((hG.aestronglyMeasurable.const_add 1).pow q).const_mul c
  refine (memLp_two_iff_integrable_sq hm).2 (((hG.integrable (q * 2)).const_mul (c ^ 2)).congr
    (ae_of_all _ fun ω => ?_))
  simp only [mul_pow, ← pow_mul]

/-- A nonnegative function below a polynomial in G has moments. -/
theorem HasMoments.of_le {G H : Ω → ℝ} (hG : HasMoments μ G) (hH : AEStronglyMeasurable H μ)
    (hH0 : ∀ ω, 0 ≤ H ω) {c : ℝ} {r : ℕ} (hle : ∀ ω, H ω ≤ c * (1 + G ω) ^ r) : HasMoments μ H := by
  refine ⟨hH, hH0, fun q => ((hG.integrable (r * q)).const_mul ((1 + |c|) ^ q)).mono'
    ((hH.const_add 1).pow q) (ae_of_all _ fun ω => ?_)⟩
  have h1 : 1 ≤ (1 + G ω) ^ r := one_le_pow₀ (by linarith [hG.nonneg ω])
  rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (by linarith [hH0 ω]) q), pow_mul, ← mul_pow]
  refine pow_le_pow_left₀ (by linarith [hH0 ω]) ?_ q
  nlinarith [hle ω, le_abs_self c, abs_nonneg c]

/-- Pseudo-Lipschitz images, with common constants and pointwise-convergent maps, of L²-convergent variables
dominated by a function with moments converge in L². -/
theorem L2Tendsto.comp_pl [IsProbabilityMeasure μ] {n : ℕ} {u : ℕ → Ω → Fin n → ℝ}
    {v : Ω → Fin n → ℝ}
    {G : Ω → ℝ} (hu : ∀ t, L2Tendsto μ (fun j ω => u j ω t) fun ω => v ω t) (hG : HasMoments μ G)
    (huG : ∀ j ω, ‖u j ω‖ ≤ G ω) (hvG : ∀ ω, ‖v ω‖ ≤ G ω) {f : ℕ → (Fin n → ℝ) → ℝ}
    {g : (Fin n → ℝ) → ℝ} {L B : ℝ} {p : ℕ} (hf : ∀ j, Limits.PseudoLipschitz (f j) L p)
    (hb : ∀ j, |f j 0| ≤ B) (hfg : ∀ x, Tendsto (fun j => f j x) atTop (𝓝 (g x))) :
    L2Tendsto μ (fun j ω => f j (u j ω)) fun ω => g (v ω) := by
  have hg : Limits.PseudoLipschitz g L p := fun x y =>
    le_of_tendsto' ((hfg x).sub (hfg y)).abs fun j => hf j x y
  have hg0 : |g 0| ≤ B := le_of_tendsto' (hfg 0).abs hb
  have hum : ∀ j, AEStronglyMeasurable (u j) μ := fun j =>
    (AEMeasurable.of_eval fun t => ((hu t).1 j).aestronglyMeasurable.aemeasurable).aestronglyMeasurable
  have hvm : AEStronglyMeasurable v μ :=
    (AEMeasurable.of_eval fun t => (hu t).2.1.aestronglyMeasurable.aemeasurable).aestronglyMeasurable
  set c := B + |L|
  have hc0 : 0 ≤ c := add_nonneg ((abs_nonneg _).trans (hb 0)) (abs_nonneg L)
  have hgrow : ∀ {F : (Fin n → ℝ) → ℝ}, Limits.PseudoLipschitz F L p → |F 0| ≤ B → ∀ x
      (y : ℝ), ‖x‖ ≤ y →
      |F x| ≤ c * (1 + y) ^ (p + 1) := fun hF hF0 x y hx =>
    (hF.growth x).trans (mul_le_mul (add_le_add_left hF0 _) (pow_le_pow_left₀ (by positivity) (by linarith) _)
      (by positivity) hc0)
  have hmem : ∀ {F : (Fin n → ℝ) → ℝ}, Limits.PseudoLipschitz F L p → |F 0| ≤ B →
      ∀ {w : Ω → Fin n → ℝ}, AEStronglyMeasurable w μ → (∀ ω, ‖w ω‖ ≤ G ω) → MemLp
          (fun ω => F (w ω)) 2 μ :=
    fun hF hF0 w hw hwG => (hG.memLp (p + 1) c).of_le (hF.continuous.comp_aestronglyMeasurable hw)
      (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, Real.norm_eq_abs,
          abs_of_nonneg (mul_nonneg hc0 (pow_nonneg (by linarith [hG.nonneg ω]) _))]
        exact hgrow hF hF0 _ _ (hwG ω))
  have h2 : L2Tendsto μ (fun j ω => f j (v ω)) fun ω => g (v ω) := by
    refine ⟨fun j => hmem (hf j) (hb j) hvm hvG, hmem hg hg0 hvm hvG, ?_⟩
    have h := tendsto_integral_of_dominated_convergence (F := fun j ω => (f j (v ω) - g (v ω)) ^ 2)
      (f := fun _ => 0) (fun ω => (2 * c) ^ 2 * (1 + G ω) ^ ((p + 1) * 2))
          (fun j => (((hf j).continuous.comp_aestronglyMeasurable hvm).sub
        (hg.continuous.comp_aestronglyMeasurable hvm)).pow 2) ((hG.integrable _).const_mul _)
      (fun j => ae_of_all _ fun ω => ?_) (ae_of_all _ fun ω => ?_)
    · simpa using h
    · have h1 := hgrow (hf j) (hb j) _ _ (hvG ω)
      have h2 := hgrow hg hg0 _ _ (hvG ω)
      rw [Real.norm_eq_abs, abs_pow, pow_mul, ← mul_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) ((abs_sub _ _).trans (by linarith)) 2
    · simpa using ((hfg (v ω)).sub_const (g (v ω))).pow 2
  have hs : L2Tendsto μ (fun j ω => ∑ t, |u j ω t - v ω t|) fun _ => 0 :=
    L2Tendsto.of_lipschitz hu (K := 1) (fun j => memLp_finsetSum _ fun t _ => (((hu t).1 j).sub (hu t).2.1).abs)
      (memLp_const (0 : ℝ))
      fun j ω => by rw [sub_zero, one_mul, abs_of_nonneg (sum_nonneg fun _ _ => abs_nonneg _)]
  set c' : ℝ := 2 ^ (2 * p + 1) * |L| ^ 2
  have hpt : ∀ j ω, (f j (u j ω) - f j (v ω)) ^ 2 ≤ c' * (1 + G ω) ^
      (2 * p + 1) * ∑ t, |u j ω t - v ω t| := by
    intro j ω
    set d := ‖u j ω - v ω‖
    have hd : d ≤ ∑ t, |u j ω t - v ω t| := Limits.pi_norm_le_sum_abs _
    have hd2 : d ≤ 2 * (1 + G ω) := (norm_sub_le _ _).trans (by linarith [huG j ω, hvG ω, hG.nonneg ω])
    have hbase : (1 + ‖u j ω‖ + ‖v ω‖) ^ p ≤ 2 ^ p * (1 + G ω) ^ p := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ (by positivity) (by linarith [huG j ω, hvG ω, hG.nonneg ω]) p
    have h1 : |f j (u j ω) - f j (v ω)| ≤ |L| * (2 ^ p * (1 + G ω) ^ p) * d :=
      ((hf j).abs_const _ _).trans (mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left hbase (abs_nonneg L)) (norm_nonneg _))
    have hG0 : 0 ≤ 1 + G ω := by linarith [hG.nonneg ω]
    calc (f j (u j ω) - f j (v ω)) ^ 2 = |f j (u j ω) - f j (v ω)| ^ 2 := (sq_abs _).symm
      _ ≤ (|L| * (2 ^ p * (1 + G ω) ^ p) * d) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
      _ = |L| ^ 2 * 2 ^ (2 * p) * (1 + G ω) ^ (2 * p) * d * d := by ring
      _ ≤ |L| ^ 2 * 2 ^ (2 * p) * (1 + G ω) ^ (2 * p) * (2 * (1 + G ω)) * ∑ t, |u j ω t - v ω t| := by
        have := norm_nonneg (u j ω - v ω)
        gcongr
      _ = _ := by ring
  have hΦ := hG.memLp (2 * p + 1) c'
  have hlim := (L2Tendsto.const hΦ).integral_mul hs
  simp only [mul_zero, integral_zero] at hlim
  refine L2Tendsto.of_sub (fun j => hmem (hf j) (hb j) (hum j) (huG j)) h2 (squeeze_zero
    (fun j => integral_nonneg fun _ => sq_nonneg _) (fun j => integral_mono_of_nonneg
      (ae_of_all _ fun _ => sq_nonneg _) (hΦ.integrable_mul (hs.1 j)) (ae_of_all _ (hpt j))) hlim)

theorem coeFn_sum_smul_toLp {ι : Type*} (s : Finset ι) (c : ι → ℝ) {Y : ι → Ω → ℝ}
    (hY : ∀ i, MemLp (Y i) 2 μ) :
    ⇑(∑ i ∈ s, c i • (hY i).toLp (Y i)) =ᵐ[μ] fun ω => ∑ i ∈ s, c i * Y i ω := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp only [sum_empty]
    exact Lp.coeFn_zero ℝ 2 μ
  | insert a s ha ih =>
    simp only [sum_insert ha]
    filter_upwards [Lp.coeFn_add (c a • (hY a).toLp (Y a)) (∑ i ∈ s, c i • (hY i).toLp (Y i)),
      Lp.coeFn_smul (c a) ((hY a).toLp (Y a)), (hY a).coeFn_toLp, ih] with ω h1 h2 h3 h4
    simp only [h1, Pi.add_apply, h2, Pi.smul_apply, smul_eq_mul, h3, h4]

end L2

theorem historyGram_toLp {K : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] (Y : Fin K → H)
    (x : Fin K → ℝ) : Identify.historyGram Y (WithLp.toLp 2 x) = WithLp.toLp 2 (Matrix.gram ℝ Y *ᵥ x) := rfl

theorem continuous_toEuclideanLin_clm (K : ℕ) :
    Continuous fun M : Matrix (Fin K) (Fin K) ℝ => (Matrix.toEuclideanLin M).toContinuousLinearMap :=
  LinearMap.continuous_of_finiteDimensional (𝕜 := ℝ)
    ((LinearMap.toContinuousLinearMap : (EuclideanSpace ℝ (Fin K) →ₗ[ℝ] EuclideanSpace ℝ (Fin K)) ≃ₗ[ℝ]
        _).toLinearMap
      ∘ₗ (Matrix.toEuclideanLin (𝕜 := ℝ) (m := Fin K) (n := Fin K)).toLinearMap)

#print axioms L2Tendsto.comp_pl

end TensorEngine.VardimReal
