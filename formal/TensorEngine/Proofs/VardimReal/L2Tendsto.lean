/- L² convergence of random variables with the facts the real-ratio continuity proof uses: Lipschitz combinations,
   convergence of products, the L² norm of a difference, and the Gram operator of a history. -/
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

theorem L2Tendsto.add {f f' : ℕ → Ω → ℝ} {g g' : Ω → ℝ} (hf : L2Tendsto μ f g) (hf' : L2Tendsto μ f' g') :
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

theorem integral_inner_sq_stdGaussian {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (q : E) :
    ∫ g, inner ℝ q g ^ 2 ∂stdGaussian E = ‖q‖ ^ 2 := by
  have h := congrArg (fun B : E →L[ℝ] E →L[ℝ] ℝ => B q q) (covarianceBilin_stdGaussian (E := E))
  rw [covarianceBilin_apply IsGaussian.memLp_two_id] at h
  have h0 : ∫ x, id x ∂stdGaussian E = 0 := integral_id_stdGaussian
  simp only [h0, sub_zero, ← pow_two] at h
  rw [h, innerSL_apply_apply, real_inner_self_eq_norm_sq]

theorem historyGram_toLp {K : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] (Y : Fin K → H)
    (x : Fin K → ℝ) : Identify.historyGram Y (WithLp.toLp 2 x) = WithLp.toLp 2 (Matrix.gram ℝ Y *ᵥ x) := rfl

theorem continuous_toEuclideanLin_clm (K : ℕ) :
    Continuous fun M : Matrix (Fin K) (Fin K) ℝ => (Matrix.toEuclideanLin M).toContinuousLinearMap :=
  LinearMap.continuous_of_finiteDimensional (𝕜 := ℝ)
    ((LinearMap.toContinuousLinearMap : (EuclideanSpace ℝ (Fin K) →ₗ[ℝ] EuclideanSpace ℝ (Fin K)) ≃ₗ[ℝ] _).toLinearMap
      ∘ₗ (Matrix.toEuclideanLin (𝕜 := ℝ) (m := Fin K) (n := Fin K)).toLinearMap)

end TensorEngine.VardimReal
