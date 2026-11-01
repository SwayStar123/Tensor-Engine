/- Continuity of the real-ratio Z_VarDim limit in the class ratios ρ (p3b §5.6). Induction over instructions: the hat
   covariance is continuous, and rows converge in L² under any L²-convergent coupling of the hats. At a MatMul the
   Moore–Penrose coefficient is bounded through the Gaussian covariance lemma (5.1) and the dot term converges by the
   normal-equation estimate (5.10), through rank changes; the square-root coupling (5.11) feeds the covariance step. -/
import TensorEngine.Proofs.VardimReal.RealRecursionStep
import TensorEngine.Proofs.VardimReal.IdentifyLemmas
import Mathlib.Algebra.Order.Chebyshev

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C)

/-! ### L² convergence of random variables -/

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

theorem norm_toLp_sub_sq {f g : Ω → ℝ} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ‖hf.toLp f - hg.toLp g‖ ^ 2 = ∫ ω, (f ω - g ω) ^ 2 ∂μ := by
  rw [← MemLp.toLp_sub, ← real_inner_self_eq_norm_sq, L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [(hf.sub hg).coeFn_toLp] with ω hω
  simp [hω, sq]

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

theorem norm_sub_sq_of_ae {F G : Lp ℝ 2 μ} {f g : Ω → ℝ} (hF : F =ᵐ[μ] f) (hG : G =ᵐ[μ] g) :
    ‖F - G‖ ^ 2 = ∫ ω, (f ω - g ω) ^ 2 ∂μ := by
  rw [← real_inner_self_eq_norm_sq, L2.inner_def]
  refine integral_congr_ae ?_
  filter_upwards [Lp.coeFn_sub F G, hF, hG] with ω h1 h2 h3
  simp only [h1, Pi.sub_apply, h2, h3]
  simp [sq]

end L2

/-! ### Functions of Gaussian hats -/

section Hats

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- H is distributed as a centred Gaussian with covariance V. -/
structure HatLaw (μ : Measure Ω) {m : ℕ} (V : Matrix (Fin m) (Fin m) ℝ)
    (H : Ω → EuclideanSpace ℝ (Fin m)) : Prop where
  measurable : Measurable H
  map_eq : μ.map H = multivariateGaussian 0 V

theorem HatLaw.integral_eq {m : ℕ} {V : Matrix (Fin m) (Fin m) ℝ} {H : Ω → EuclideanSpace ℝ (Fin m)}
    (hH : HatLaw μ V H) {F : (ℕ → ℝ) → ℝ} (hF : Continuous fun v : EuclideanSpace ℝ (Fin m) => F (padHats v)) :
    ∫ ω, F (padHats (H ω)) ∂μ = ∫ v, F (padHats v) ∂multivariateGaussian 0 V := by
  rw [← hH.map_eq, integral_map hH.measurable.aemeasurable hF.aestronglyMeasurable]

theorem HatLaw.memLp {m : ℕ} {V : Matrix (Fin m) (Fin m) ℝ} {H : Ω → EuclideanSpace ℝ (Fin m)}
    (hH : HatLaw μ V H) {n : ℕ} {K : ℝ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixLip n K F) (hK : 0 ≤ K) :
    MemLp (fun ω => F (padHats (H ω))) 2 μ := by
  have h : MemLp (fun v : EuclideanSpace ℝ (Fin m) => F (padHats v)) 2 (μ.map H) := by
    rw [hH.map_eq]
    exact hF.memLp_gaussian hK _
  exact (memLp_map_measure_iff (hF.continuous hK m).aestronglyMeasurable hH.measurable.aemeasurable).mp h

theorem integral_inner_sq_stdGaussian {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E] (q : E) :
    ∫ g, inner ℝ q g ^ 2 ∂stdGaussian E = ‖q‖ ^ 2 := by
  have h := congrArg (fun B : E →L[ℝ] E →L[ℝ] ℝ => B q q) (covarianceBilin_stdGaussian (E := E))
  rw [covarianceBilin_apply IsGaussian.memLp_two_id] at h
  have h0 : ∫ x, id x ∂stdGaussian E = 0 := integral_id_stdGaussian
  simp only [h0, sub_zero, ← pow_two] at h
  rw [h, innerSL_apply_apply, real_inner_self_eq_norm_sq]

end Hats

/-! ### The quantities of one MatMul step -/

section Step

variable (ρ : C → ℝ)

/-- t of the reverse orientation of instruction k: ρ_out / ρ_source. -/
def Spec.revScale (k : ℕ) : ℝ := ρ (S.outputClass k) / ρ (S.source (S.mat k))

omit [DecidableEq C] in
theorem Spec.sameClass_iff_of_reverse {k i l : ℕ} (hi : S.reverse k i) :
    S.sameClass i l ↔ S.reverse k l := by
  obtain ⟨hm, ht⟩ := hi
  unfold Spec.sameClass Spec.reverse
  rw [hm]
  revert ht
  cases S.tr i <;> cases S.tr k <;> cases S.tr l <;> simp [eq_comm]

omit [DecidableEq C] in
theorem Spec.hatScale_of_reverse {k i : ℕ} (hi : S.reverse k i) : S.hatScale ρ i = S.revScale ρ k := by
  obtain ⟨hm, ht⟩ := hi
  unfold Spec.hatScale Spec.revScale Spec.inputClass Spec.outputClass
  rw [hm]
  revert ht
  cases S.tr i <;> cases S.tr k <;> simp

/-- The square-root coupling of N(0, V). -/
theorem hatLaw_sqrt {m : ℕ} (V : Matrix (Fin m) (Fin m) ℝ) :
    HatLaw (stdGaussian (EuclideanSpace ℝ (Fin m))) V (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V)) :=
  ⟨(Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V)).continuous.measurable, by simp [multivariateGaussian]⟩

/-- (5.4)–(5.5): the actual coefficient solves the normal equations and is bounded by t ℓ_x / γ. -/
theorem Spec.coef_normal {T : ℕ} {L M : ℝ} (P : LipschitzProgram S T L) (hρ : ∀ c, 0 < ρ c) {k : ℕ}
    (hk : k < T) (hM0 : 0 ≤ M) (hM : ∀ i < k, ∀ l < i, |(S.stage ρ k).coef i l| ≤ M) :
    S.gram ρ k *ᵥ S.coefVec ρ k = (S.aspect ρ k)⁻¹ • S.cross ρ k ∧
      ‖WithLp.toLp 2 (S.coefVec ρ k)‖ ≤ |(S.aspect ρ k)⁻¹ * S.revScale ρ k| * (L * rowLip L M k * k) ∧
      ∀ i : Fin k, ¬S.reverse k i → S.coefVec ρ k i = 0 := by
  set V := (S.stage ρ k).hatCov k
  have hV : V.PosSemidef := S.stage_posSemidef ρ P hρ hk.le
  set A := Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V)
  set X := S.stageInput ρ k k
  have hK : 0 ≤ L * rowLip L M k := mul_nonneg P.L_nonneg (rowLip_nonneg P.L_nonneg hM0 k)
  have hX : PrefixLip k (L * rowLip L M k) X := S.prefixLip_rowInput P hM0 hk.le hM le_rfl hk
  set F : EuclideanSpace ℝ (Fin k) → Unit → ℝ := fun v _ => X (padHats v)
  have hlaw := hatLaw_sqrt V
  have hXm : MemLp (fun g => X (padHats (A g))) 2 (stdGaussian _) := hlaw.memLp hX hK
  have hF : MemLp (fun p : EuclideanSpace ℝ (Fin k) × Unit => F (A p.1) p.2) 2
      ((stdGaussian _).prod (Measure.dirac ())) := hXm.comp_fst _
  obtain ⟨c, -, hc, hcn⟩ := Identify.gaussian_covariance_solution (Measure.dirac ()) A F _
    (fun _ => hX.lipschitzWith hK k) hF
  have hAA : A (A.adjoint c) = Matrix.toEuclideanCLM (𝕜 := ℝ) V c := by
    have hsa : IsSelfAdjoint A := (CFC.sqrt_nonneg V).isSelfAdjoint.map _
    rw [hsa.adjoint_eq, ← ContinuousLinearMap.comp_apply, ← ContinuousLinearMap.mul_def, ← map_mul,
      CFC.sqrt_mul_sqrt_self _ hV.nonneg]
  have hint : Integrable (fun g => X (padHats (A g)) • A g) (stdGaussian _) :=
    memLp_one_iff_integrable.mp (hXm.smul (A.comp_memLp' IsGaussian.memLp_two_id))
  have hgc : Identify.gaussianCovector (Measure.dirac ()) A F =
      ∫ g, X (padHats (A g)) • A g ∂stdGaussian _ := by
    rw [Identify.gaussianCovector, integral_fun_fst (fun g => X (padHats (A g)) • A g)]
    simp
  have hcross : ∀ i : Fin k, S.reverse k i → S.cross ρ k i = (V *ᵥ c.ofLp) i := by
    intro i hi
    have hcont : Continuous fun v : EuclideanSpace ℝ (Fin k) => padHats v i * X (padHats v) :=
      ((prefixLip_coord i.isLt).continuous zero_le_one k).mul (hX.continuous hK k)
    have hcomp := (EuclideanSpace.proj (𝕜 := ℝ) i).integral_comp_comm hint
    rw [← hgc, ← hc, hAA] at hcomp
    simp only [Spec.cross, hi, ↓reduceIte, Stage.expect]
    rw [← hlaw.integral_eq (F := fun h => h i * X h) hcont]
    simpa [padHats, mul_comm, A, X] using hcomp
  have hbc : S.cross ρ k = S.revScale ρ k • (S.gram ρ k *ᵥ c.ofLp) := by
    funext i
    by_cases hi : S.reverse k i
    · rw [hcross i hi]
      simp only [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul, mul_sum]
      refine sum_congr rfl fun l _ => ?_
      simp only [V, Stage.hatCov, Matrix.of_apply, S.stage_cov_eq ρ P hρ hk.le i.isLt l.isLt, Spec.gram,
        S.sameClass_iff_of_reverse hi, S.hatScale_of_reverse ρ hi, hi, true_and]
      split_ifs <;> ring
    · simp [Spec.cross, Spec.gram, hi, Matrix.mulVec, dotProduct]
  set G := S.gram ρ k
  have hG := S.gram_isSelfAdjoint ρ k
  have ha : S.coefVec ρ k = ((S.aspect ρ k)⁻¹ * S.revScale ρ k) • ((cfc (·⁻¹ : ℝ → ℝ) G * G) *ᵥ c.ofLp) := by
    rw [Spec.coefVec, hbc, Matrix.mulVec_smul, ← Matrix.mulVec_mulVec, smul_smul]
  refine ⟨?_, ?_, fun i hi => ?_⟩
  · exact mulVec_cfc_inv_normal hG (w := S.revScale ρ k • c.ofLp) (by rw [hbc, Matrix.mulVec_smul]) _
  · rw [ha, WithLp.toLp_smul, norm_smul, Real.norm_eq_abs]
    refine mul_le_mul_of_nonneg_left ((norm_cfc_inv_mul_mulVec_le G hG _).trans ?_) (abs_nonneg _)
    simpa [Real.coe_toNNReal _ (mul_nonneg hK (Nat.cast_nonneg k))] using hcn
  · rw [Spec.coefVec, Pi.smul_apply, cfc_inv_mulVec_eq_zero hG (S.gram_row_eq_zero ρ hi), smul_zero]

end Step

/-! ### Coefficient bounds, continuous in ρ -/

section Bounds

variable (L : ℝ)

/-- A bound on every coefficient of the first k instructions, adding the bound (5.4) of each. -/
def Spec.coefBound (ρ : C → ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => Spec.coefBound ρ k +
      |(S.aspect ρ k)⁻¹ * S.revScale ρ k| * (L * rowLip L (Spec.coefBound ρ k) k * k)

/-- The bound (5.4) on ‖a‖ at instruction k. -/
def Spec.coefNorm (ρ : C → ℝ) (k : ℕ) : ℝ :=
  |(S.aspect ρ k)⁻¹ * S.revScale ρ k| * (L * rowLip L (S.coefBound L ρ k) k * k)

omit [DecidableEq C] in
theorem Spec.coefBound_succ (ρ : C → ℝ) (k : ℕ) :
    S.coefBound L ρ (k + 1) = S.coefBound L ρ k + S.coefNorm L ρ k := rfl

omit [DecidableEq C] in
theorem Spec.coefNorm_nonneg (hL : 0 ≤ L) (ρ : C → ℝ) (k : ℕ) (hB : 0 ≤ S.coefBound L ρ k) :
    0 ≤ S.coefNorm L ρ k :=
  mul_nonneg (abs_nonneg _) (mul_nonneg (mul_nonneg hL (rowLip_nonneg hL hB k)) (Nat.cast_nonneg k))

omit [DecidableEq C] in
theorem Spec.coefBound_nonneg (hL : 0 ≤ L) (ρ : C → ℝ) (k : ℕ) : 0 ≤ S.coefBound L ρ k := by
  induction k with
  | zero => exact le_rfl
  | succ k ih => exact add_nonneg ih (S.coefNorm_nonneg L hL ρ k ih)

theorem Spec.norm_coefVec_le {T : ℕ} (P : LipschitzProgram S T L) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
    {k : ℕ} (hk : k ≤ T) :
    (∀ i < k, ∀ l, |(S.stage ρ k).coef i l| ≤ S.coefBound L ρ k) ∧
      (k < T → ‖WithLp.toLp 2 (S.coefVec ρ k)‖ ≤ S.coefNorm L ρ k) := by
  have hnorm : ∀ {k}, k < T → (∀ i < k, ∀ l, |(S.stage ρ k).coef i l| ≤ S.coefBound L ρ k) →
      ‖WithLp.toLp 2 (S.coefVec ρ k)‖ ≤ S.coefNorm L ρ k := fun hk hb =>
    (S.coef_normal ρ P hρ hk (S.coefBound_nonneg L P.L_nonneg ρ _) fun i hi l _ => hb i hi l).2.1
  induction k with
  | zero => exact ⟨fun i hi => absurd hi (Nat.not_lt_zero i), fun hk => hnorm hk fun i hi => absurd hi (Nat.not_lt_zero i)⟩
  | succ k ih =>
    have ih := (ih (by omega)).1
    have hb : ∀ i < k + 1, ∀ l, |(S.stage ρ (k + 1)).coef i l| ≤ S.coefBound L ρ (k + 1) := by
      intro i hi l
      have hN := S.coefNorm_nonneg L P.L_nonneg ρ k (S.coefBound_nonneg L P.L_nonneg ρ k)
      rw [S.stage_succ_coef, S.coefBound_succ]
      split_ifs with hik hl
      · refine le_add_of_nonneg_of_le (S.coefBound_nonneg L P.L_nonneg ρ k) ?_
        refine le_trans ?_ (hnorm (by omega) ih)
        simpa using PiLp.norm_apply_le (WithLp.toLp 2 (S.coefVec ρ k)) ⟨l, hl⟩
      · simpa using add_nonneg (S.coefBound_nonneg L P.L_nonneg ρ k) hN
      · exact (ih i (by omega) l).trans (le_add_of_nonneg_right hN)
    exact ⟨hb, fun hk => hnorm hk hb⟩

omit [DecidableEq C] in
theorem Spec.continuousAt_aspect_inv_revScale {ρ₀ : C → ℝ} (hρ₀ : ∀ c, 0 < ρ₀ c) (k : ℕ) :
    ContinuousAt (fun ρ => |(S.aspect ρ k)⁻¹ * S.revScale ρ k|) ρ₀ := by
  have hev : ∀ c, ContinuousAt (fun ρ : C → ℝ => ρ c) ρ₀ := fun c => (continuous_apply c).continuousAt
  unfold Spec.aspect Spec.revScale
  refine ((((hev _).div (hev _) (hρ₀ _).ne').inv₀ ?_).mul ((hev _).div (hev _) (hρ₀ _).ne')).abs
  exact div_ne_zero (hρ₀ _).ne' (hρ₀ _).ne'

omit [DecidableEq C] in
theorem Spec.continuousAt_coefBound {ρ₀ : C → ℝ} (hρ₀ : ∀ c, 0 < ρ₀ c) (k : ℕ) :
    ContinuousAt (fun ρ => S.coefBound L ρ k) ρ₀ ∧ ContinuousAt (fun ρ => S.coefNorm L ρ k) ρ₀ := by
  have hN : ∀ k, ContinuousAt (fun ρ => S.coefBound L ρ k) ρ₀ → ContinuousAt (fun ρ => S.coefNorm L ρ k) ρ₀ :=
    fun k hB => (S.continuousAt_aspect_inv_revScale hρ₀ k).mul
      ((continuousAt_const.mul ((continuous_rowLip L k).continuousAt.comp hB)).mul continuousAt_const)
  induction k with
  | zero => exact ⟨continuousAt_const, hN 0 continuousAt_const⟩
  | succ k ih =>
    have hB : ContinuousAt (fun ρ => S.coefBound L ρ (k + 1)) ρ₀ := by
      simp only [S.coefBound_succ]
      exact ih.1.add ih.2
    exact ⟨hB, hN _ hB⟩

end Bounds

/-! ### Couplings of the hats -/

section Coupling

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {T : ℕ} {L : ℝ}

/-- A product of two functions of the first k hats has its stage-k mean under any coupling of m ≥ k hats. -/
theorem Spec.integral_coupling_mul (P : LipschitzProgram S T L) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) {k m : ℕ}
    (hkm : k ≤ m) (hmT : m ≤ T) {H : Ω → EuclideanSpace ℝ (Fin m)}
    (hH : HatLaw μ ((S.stage ρ m).hatCov m) H) {F₁ F₂ : (ℕ → ℝ) → ℝ} {K₁ K₂ : ℝ}
    (h1 : PrefixLip k K₁ F₁) (h2 : PrefixLip k K₂ F₂) (hK₁ : 0 ≤ K₁) (hK₂ : 0 ≤ K₂) :
    ∫ ω, F₁ (padHats (H ω)) * F₂ (padHats (H ω)) ∂μ = (S.stage ρ k).expect k fun h => F₁ h * F₂ h := by
  rw [hH.integral_eq (F := fun h => F₁ h * F₂ h) ((h1.continuous hK₁ m).mul (h2.continuous hK₂ m))]
  exact S.expect_stage_of_le ρ (P.mono hmT) hρ hkm (fun h => F₁ h * F₂ h)
    (fun h h' hh => by simp only [h1.eq_of_agree hh, h2.eq_of_agree hh])
    ((h1.continuous hK₁ k).mul (h2.continuous hK₂ k)).aestronglyMeasurable

theorem Spec.prefixLip_stageInput (P : LipschitzProgram S T L) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) {k i : ℕ}
    (hk : k ≤ T) (hik : i ≤ k) (hi : i < T) :
    PrefixLip k (L * rowLip L (S.coefBound L ρ k) k) (S.stageInput ρ k i) :=
  S.prefixLip_rowInput P (S.coefBound_nonneg L P.L_nonneg ρ k) hk
    (fun i' hi' l _ => (S.norm_coefVec_le L P hρ hk).1 i' hi' l) hik hi

omit [DecidableEq C] in
theorem Spec.stageInput_const_nonneg (P : LipschitzProgram S T L) (ρ : C → ℝ) (k : ℕ) :
    0 ≤ L * rowLip L (S.coefBound L ρ k) k :=
  mul_nonneg P.L_nonneg (rowLip_nonneg P.L_nonneg (S.coefBound_nonneg L P.L_nonneg ρ k) k)

/-- Rows converging in L² carry the inputs X_i, i ≤ k, with them. -/
theorem Spec.inputs_conv [IsProbabilityMeasure μ] (P : LipschitzProgram S T L) {ρs : ℕ → C → ℝ}
    {ρ₀ : C → ℝ} (hρs : ∀ j c, 0 < ρs j c) (hρ₀ : ∀ c, 0 < ρ₀ c) {k m : ℕ} (hk : k ≤ T)
    {Vs : ℕ → Matrix (Fin m) (Fin m) ℝ} {V₀ : Matrix (Fin m) (Fin m) ℝ}
    {H : ℕ → Ω → EuclideanSpace ℝ (Fin m)} {H₀ : Ω → EuclideanSpace ℝ (Fin m)}
    (hH : ∀ j, HatLaw μ (Vs j) (H j)) (hH₀ : HatLaw μ V₀ H₀)
    (hrow : ∀ t : Fin k, L2Tendsto μ (fun j ω => S.row (S.stage (ρs j) k).coef (padHats (H j ω)) k t)
      (fun ω => S.row (S.stage ρ₀ k).coef (padHats (H₀ ω)) k t)) {i : ℕ} (hik : i ≤ k) (hi : i < T) :
    L2Tendsto μ (fun j ω => S.stageInput (ρs j) k i (padHats (H j ω))) fun ω => S.stageInput ρ₀ k i (padHats (H₀ ω)) :=
  L2Tendsto.of_lipschitz hrow
    (fun j => (hH j).memLp (S.prefixLip_stageInput P (hρs j) hk hik hi) (S.stageInput_const_nonneg P _ k))
    (hH₀.memLp (S.prefixLip_stageInput P hρ₀ hk hik hi) (S.stageInput_const_nonneg P _ k))
    fun _ _ => S.rowInput_lipschitz P hi hik _ _

/-- (5.12): square-root couplings of converging covariances converge in L², through rank changes. -/
theorem sqrt_coupling_conv {m : ℕ} {Vs : ℕ → Matrix (Fin m) (Fin m) ℝ} {V₀ : Matrix (Fin m) (Fin m) ℝ}
    (hVs : ∀ j, (Vs j).PosSemidef) (hV₀ : V₀.PosSemidef) (hlim : Tendsto Vs atTop (𝓝 V₀)) (i : ℕ) :
    L2Tendsto (stdGaussian (EuclideanSpace ℝ (Fin m)))
      (fun j g => padHats (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt (Vs j)) g) i)
      fun g => padHats (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V₀) g) i := by
  refine ⟨fun j => (hatLaw_sqrt _).memLp (prefixLip_coord (Nat.lt_succ_self i)) zero_le_one,
    (hatLaw_sqrt _).memLp (prefixLip_coord (Nat.lt_succ_self i)) zero_le_one, ?_⟩
  by_cases hi : i < m
  swap
  · simp [padHats, hi]
  set D : ℕ → Matrix (Fin m) (Fin m) ℝ := fun j => CFC.sqrt (Vs j) - CFC.sqrt V₀
  have hpt : ∀ j g, padHats (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt (Vs j)) g) i -
      padHats (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V₀) g) i =
      inner ℝ (WithLp.toLp 2 fun l => D j ⟨i, hi⟩ l) g := fun j g => by
    simp only [padHats, hi, dite_true, Matrix.ofLp_toEuclideanCLM, D, Matrix.mulVec, dotProduct,
      PiLp.inner_apply, RCLike.inner_apply, conj_trivial, ← sum_sub_distrib, ← sub_mul]
    exact sum_congr rfl fun _ _ => mul_comm _ _
  have hle : ∀ j, ∫ g, (padHats (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt (Vs j)) g) i -
      padHats (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V₀) g) i) ^ 2 ∂stdGaussian _ ≤
      Real.sqrt m * Identify.frobeniusNorm (Vs j - V₀) := fun j => by
    simp_rw [hpt, integral_inner_sq_stdGaussian, EuclideanSpace.real_norm_sq_eq]
    refine le_trans ?_ (Identify.psd_sqrt_coupling _ _ (hVs j) hV₀)
    rw [Identify.frobeniusNorm, Real.sq_sqrt (by positivity)]
    exact single_le_sum (f := fun a : Fin m => ∑ l, D j a l ^ 2) (fun _ _ => by positivity)
      (mem_univ (⟨i, hi⟩ : Fin m))
  have hfrob : Tendsto (fun j => Real.sqrt m * Identify.frobeniusNorm (Vs j - V₀)) atTop (𝓝 0) := by
    have hc : Continuous fun A : Matrix (Fin m) (Fin m) ℝ => Real.sqrt m * Identify.frobeniusNorm (A - V₀) := by
      unfold Identify.frobeniusNorm
      fun_prop
    simpa [Identify.frobeniusNorm, Function.comp_def] using (hc.tendsto V₀).comp hlim
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hfrob
    (fun j => integral_nonneg fun _ => sq_nonneg _) hle

theorem Spec.coefVec_normal (P : LipschitzProgram S T L) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) {k : ℕ}
    (hk : k < T) :
    S.gram ρ k *ᵥ S.coefVec ρ k = (S.aspect ρ k)⁻¹ • S.cross ρ k ∧
      ∀ i : Fin k, ¬S.reverse k i → S.coefVec ρ k i = 0 :=
  have h := S.coef_normal ρ P hρ hk (S.coefBound_nonneg L P.L_nonneg ρ k)
    fun i hi l _ => (S.norm_coefVec_le L P hρ hk.le).1 i hi l
  ⟨h.1, h.2.2⟩

/-- Under a coupling of m ≥ k hats, the Gram matrix of the masked inputs in L² is G. -/
theorem Spec.gram_coupling [IsProbabilityMeasure μ] (P : LipschitzProgram S T L) {ρ : C → ℝ}
    (hρ : ∀ c, 0 < ρ c) {k m : ℕ} (hk : k < T) (hkm : k ≤ m) (hmT : m ≤ T) {H : Ω → EuclideanSpace ℝ (Fin m)}
    (hH : HatLaw μ ((S.stage ρ m).hatCov m) H)
    (hY : ∀ i : Fin k, MemLp (fun ω => if S.reverse k i then S.stageInput ρ k i (padHats (H ω)) else 0) 2 μ) :
    Matrix.gram ℝ (fun i => (hY i).toLp _) = S.gram ρ k := by
  ext a b
  rw [Matrix.gram_apply, inner_toLp]
  simp only [Spec.gram, Matrix.of_apply]
  by_cases ha : S.reverse k a <;> by_cases hb : S.reverse k b <;> simp only [ha, hb, and_self, and_false,
    false_and, ↓reduceIte, mul_zero, zero_mul, integral_zero]
  exact S.integral_coupling_mul P hρ hkm hmT hH (S.prefixLip_stageInput P hρ hk.le a.isLt.le (by omega))
    (S.prefixLip_stageInput P hρ hk.le b.isLt.le (by omega)) (S.stageInput_const_nonneg P _ k)
    (S.stageInput_const_nonneg P _ k)

theorem Spec.cross_coupling [IsProbabilityMeasure μ] (P : LipschitzProgram S T L) {ρ : C → ℝ}
    (hρ : ∀ c, 0 < ρ c) {k m : ℕ} (hk : k < T) (hkm : k ≤ m) (hmT : m ≤ T) {H : Ω → EuclideanSpace ℝ (Fin m)}
    (hH : HatLaw μ ((S.stage ρ m).hatCov m) H) (i : Fin k) (hi : S.reverse k i) :
    S.cross ρ k i = ∫ ω, padHats (H ω) i * S.stageInput ρ k k (padHats (H ω)) ∂μ := by
  simp only [Spec.cross, hi, ↓reduceIte]
  exact (S.integral_coupling_mul P hρ hkm hmT hH (prefixLip_coord i.isLt)
    (S.prefixLip_stageInput P hρ hk.le le_rfl hk) zero_le_one (S.stageInput_const_nonneg P _ k)).symm

omit [DecidableEq C] in
theorem Spec.continuousAt_aspect_inv {ρ₀ : C → ℝ} (hρ₀ : ∀ c, 0 < ρ₀ c) (k : ℕ) :
    ContinuousAt (fun ρ => (S.aspect ρ k)⁻¹) ρ₀ := by
  have hev : ∀ c, ContinuousAt (fun ρ : C → ℝ => ρ c) ρ₀ := fun c => (continuous_apply c).continuousAt
  exact ((hev _).div (hev _) (hρ₀ _).ne').inv₀ (div_ne_zero (hρ₀ _).ne' (hρ₀ _).ne')

theorem historyGram_toLp {K : ℕ} {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] (Y : Fin K → H)
    (x : Fin K → ℝ) : Identify.historyGram Y (WithLp.toLp 2 x) = WithLp.toLp 2 (Matrix.gram ℝ Y *ᵥ x) := rfl

theorem continuous_toEuclideanLin_clm (K : ℕ) :
    Continuous fun M : Matrix (Fin K) (Fin K) ℝ => (Matrix.toEuclideanLin M).toContinuousLinearMap :=
  LinearMap.continuous_of_finiteDimensional (𝕜 := ℝ)
    ((LinearMap.toContinuousLinearMap : (EuclideanSpace ℝ (Fin K) →ₗ[ℝ] EuclideanSpace ℝ (Fin K)) ≃ₗ[ℝ] _).toLinearMap
      ∘ₗ (Matrix.toEuclideanLin (𝕜 := ℝ) (m := Fin K) (n := Fin K)).toLinearMap)

/-- (5.10) along the sequence: the dot term converges in L² without convergence of the coefficients. -/
theorem Spec.dot_conv [IsProbabilityMeasure μ] (P : LipschitzProgram S T L) {ρs : ℕ → C → ℝ} {ρ₀ : C → ℝ}
    (hρs : ∀ j c, 0 < ρs j c) (hρ₀ : ∀ c, 0 < ρ₀ c) (hlim : Tendsto ρs atTop (𝓝 ρ₀)) {k m : ℕ}
    (hk : k < T) (hkm : k ≤ m) (hmT : m ≤ T) {H : ℕ → Ω → EuclideanSpace ℝ (Fin m)}
    {H₀ : Ω → EuclideanSpace ℝ (Fin m)} (hH : ∀ j, HatLaw μ ((S.stage (ρs j) m).hatCov m) (H j))
    (hH₀ : HatLaw μ ((S.stage ρ₀ m).hatCov m) H₀)
    (hhat : ∀ i < k, L2Tendsto μ (fun j ω => padHats (H j ω) i) fun ω => padHats (H₀ ω) i)
    (hrow : ∀ t : Fin k, L2Tendsto μ (fun j ω => S.row (S.stage (ρs j) k).coef (padHats (H j ω)) k t)
      (fun ω => S.row (S.stage ρ₀ k).coef (padHats (H₀ ω)) k t)) :
    L2Tendsto μ (fun j ω => ∑ i : Fin k, S.coefVec (ρs j) k i * S.stageInput (ρs j) k i (padHats (H j ω)))
      fun ω => ∑ i : Fin k, S.coefVec ρ₀ k i * S.stageInput ρ₀ k i (padHats (H₀ ω)) := by
  have hX : ∀ i ≤ k, L2Tendsto μ (fun j ω => S.stageInput (ρs j) k i (padHats (H j ω)))
      fun ω => S.stageInput ρ₀ k i (padHats (H₀ ω)) := fun i hi =>
    S.inputs_conv P hρs hρ₀ hk.le hH hH₀ hrow hi (by omega)
  have hY : ∀ i : Fin k, L2Tendsto μ
      (fun j ω => if S.reverse k i then S.stageInput (ρs j) k i (padHats (H j ω)) else 0)
      fun ω => if S.reverse k i then S.stageInput ρ₀ k i (padHats (H₀ ω)) else 0 := fun i => by
    by_cases hi : S.reverse k i
    · simp only [hi, ↓reduceIte]
      exact hX i i.isLt.le
    · simp only [hi, ↓reduceIte]
      exact L2Tendsto.const (memLp_const 0)
  set Y : ℕ → Fin k → Ω → ℝ := fun j i ω =>
    if S.reverse k i then S.stageInput (ρs j) k i (padHats (H j ω)) else 0
  set Y₀ : Fin k → Ω → ℝ := fun i ω => if S.reverse k i then S.stageInput ρ₀ k i (padHats (H₀ ω)) else 0
  have hmask : ∀ {ρ : C → ℝ}, (∀ c, 0 < ρ c) → ∀ x : Fin k → ℝ,
      ∑ i, S.coefVec ρ k i * x i = ∑ i, S.coefVec ρ k i * (if S.reverse k i then x i else 0) :=
    fun hρ x => sum_congr rfl fun i _ => by
      by_cases hi : S.reverse k i
      · simp [hi]
      · simp [hi, (S.coefVec_normal P hρ hk).2 i hi]
  suffices key : L2Tendsto μ (fun j ω => ∑ i, S.coefVec (ρs j) k i * Y j i ω)
      fun ω => ∑ i, S.coefVec ρ₀ k i * Y₀ i ω by
    have e : (fun j ω => ∑ i : Fin k, S.coefVec (ρs j) k i * S.stageInput (ρs j) k i (padHats (H j ω))) =
        fun j ω => ∑ i, S.coefVec (ρs j) k i * Y j i ω := funext fun j => funext fun ω => hmask (hρs j) _
    have e₀ : (fun ω => ∑ i : Fin k, S.coefVec ρ₀ k i * S.stageInput ρ₀ k i (padHats (H₀ ω))) =
        fun ω => ∑ i, S.coefVec ρ₀ k i * Y₀ i ω := funext fun ω => hmask hρ₀ _
    rw [e, e₀]
    exact key
  set Yl : ℕ → Fin k → Lp ℝ 2 μ := fun j i => ((hY i).1 j).toLp (Y j i)
  set Yl₀ : Fin k → Lp ℝ 2 μ := fun i => (hY i).2.1.toLp (Y₀ i)
  set a : ℕ → EuclideanSpace ℝ (Fin k) := fun j => WithLp.toLp 2 (S.coefVec (ρs j) k)
  set a₀ : EuclideanSpace ℝ (Fin k) := WithLp.toLp 2 (S.coefVec ρ₀ k)
  set d : ℕ → EuclideanSpace ℝ (Fin k) := fun j => WithLp.toLp 2 ((S.aspect (ρs j) k)⁻¹ • S.cross (ρs j) k)
  set d₀ : EuclideanSpace ℝ (Fin k) := WithLp.toLp 2 ((S.aspect ρ₀ k)⁻¹ • S.cross ρ₀ k)
  set M : ℕ → ℝ := fun j => S.coefNorm L (ρs j) k + S.coefNorm L ρ₀ k
  have hN : ∀ ρ : C → ℝ, 0 ≤ S.coefNorm L ρ k := fun ρ =>
    S.coefNorm_nonneg L P.L_nonneg ρ k (S.coefBound_nonneg L P.L_nonneg ρ k)
  have hest : ∀ j, ‖∑ i, a j i • Yl j i - ∑ i, a₀ i • Yl₀ i‖ ≤
      M j * Real.sqrt (∑ i, ‖Yl j i - Yl₀ i‖ ^ 2) + Real.sqrt (2 * M j * (M j *
        ‖Identify.historyGram (Yl j) - Identify.historyGram Yl₀‖ + ‖d j - d₀‖)) := fun j =>
    Identify.normalEquations_L2 (Yl j) Yl₀ (d j) d₀ (a j) a₀ (M j) (add_nonneg (hN _) (hN _))
      (by rw [historyGram_toLp, S.gram_coupling P (hρs j) hk hkm hmT (hH j), (S.coefVec_normal P (hρs j) hk).1])
      (by rw [historyGram_toLp, S.gram_coupling P hρ₀ hk hkm hmT hH₀, (S.coefVec_normal P hρ₀ hk).1])
      (((S.norm_coefVec_le L P (hρs j) hk.le).2 hk).trans (le_add_of_nonneg_right (hN _)))
      (((S.norm_coefVec_le L P hρ₀ hk.le).2 hk).trans (le_add_of_nonneg_left (hN _)))
  have hM : Tendsto M atTop (𝓝 (S.coefNorm L ρ₀ k + S.coefNorm L ρ₀ k)) :=
    (((S.continuousAt_coefBound L hρ₀ k).2.tendsto.comp hlim).add tendsto_const_nhds)
  have hYn : ∀ i, Tendsto (fun j => ‖Yl j i - Yl₀ i‖) atTop (𝓝 0) := fun i =>
    tendsto_iff_norm_sub_tendsto_zero.1 (hY i).tendsto_toLp
  have hGn : Tendsto (fun j => ‖Identify.historyGram (Yl j) - Identify.historyGram Yl₀‖) atTop (𝓝 0) := by
    refine tendsto_iff_norm_sub_tendsto_zero.1 (((continuous_toEuclideanLin_clm k).tendsto _).comp ?_)
    refine tendsto_pi_nhds.2 fun x => tendsto_pi_nhds.2 fun y => ?_
    simp only [Matrix.gram_apply]
    exact (hY x).tendsto_toLp.inner (hY y).tendsto_toLp
  have hdn : Tendsto (fun j => ‖d j - d₀‖) atTop (𝓝 0) := by
    refine tendsto_iff_norm_sub_tendsto_zero.1 (((PiLp.continuous_toLp 2 _).tendsto _).comp ?_)
    refine tendsto_pi_nhds.2 fun i => ((S.continuousAt_aspect_inv hρ₀ k).tendsto.comp hlim).mul ?_
    by_cases hi : S.reverse k i
    · simp only [S.cross_coupling P (hρs _) hk hkm hmT (hH _) i hi, S.cross_coupling P hρ₀ hk hkm hmT hH₀ i hi]
      exact (hhat i i.isLt).integral_mul (hX k le_rfl)
    · simp [Spec.cross, hi]
  have hR := (hM.mul ((tendsto_finsetSum univ fun i _ => (hYn i).pow 2).sqrt)).add
    ((((tendsto_const_nhds (x := (2 : ℝ))).mul hM).mul ((hM.mul hGn).add hdn)).sqrt)
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_const_zero, Real.sqrt_zero,
    mul_zero, add_zero] at hR
  refine ⟨fun j => memLp_finsetSum _ fun i _ => ((hY i).1 j).const_mul _,
    memLp_finsetSum _ fun i _ => (hY i).2.1.const_mul _, ?_⟩
  have hsq : ∀ j, ∫ ω, ((∑ i, S.coefVec (ρs j) k i * Y j i ω) - ∑ i, S.coefVec ρ₀ k i * Y₀ i ω) ^ 2 ∂μ =
      ‖∑ i, a j i • Yl j i - ∑ i, a₀ i • Yl₀ i‖ ^ 2 := fun j =>
    (norm_sub_sq_of_ae (coeFn_sum_smul_toLp _ _ _) (coeFn_sum_smul_toLp _ _ _)).symm
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by simpa using hR.pow 2)
    (fun j => integral_nonneg fun _ => sq_nonneg _) fun j => ?_
  rw [hsq]
  exact pow_le_pow_left₀ (norm_nonneg _) (hest j) 2

end Coupling

/-! ### The continuity induction (§5.6) -/

section Induction

variable {T : ℕ} {L : ℝ}

/-- Invariant (1): the stage-k hat covariance converges along ρs. -/
def Spec.CovConv (ρs : ℕ → C → ℝ) (ρ₀ : C → ℝ) (k : ℕ) : Prop :=
  Tendsto (fun j => (S.stage (ρs j) k).hatCov k) atTop (𝓝 ((S.stage ρ₀ k).hatCov k))

/-- Invariant (2): under every L²-convergent coupling of m ≥ k hats with their laws, the first k rows converge
in L². -/
def Spec.RowConv (T : ℕ) (ρs : ℕ → C → ℝ) (ρ₀ : C → ℝ) (k : ℕ) : Prop :=
  ∀ {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] {m : ℕ}, k ≤ m → m ≤ T →
    ∀ (H : ℕ → Ω → EuclideanSpace ℝ (Fin m)) (H₀ : Ω → EuclideanSpace ℝ (Fin m)),
    (∀ j, HatLaw μ ((S.stage (ρs j) m).hatCov m) (H j)) → HatLaw μ ((S.stage ρ₀ m).hatCov m) H₀ →
    (∀ i < k, L2Tendsto μ (fun j ω => padHats (H j ω) i) fun ω => padHats (H₀ ω) i) →
    ∀ t : Fin k, L2Tendsto μ (fun j ω => S.row (S.stage (ρs j) k).coef (padHats (H j ω)) k t)
      fun ω => S.row (S.stage ρ₀ k).coef (padHats (H₀ ω)) k t

variable {ρs : ℕ → C → ℝ} {ρ₀ : C → ℝ}

/-- The covariance step: the canonical coupling (5.12) carries the stage-k moments E[X_i X_l]. -/
theorem Spec.expect_conv (P : LipschitzProgram S T L) (hρs : ∀ j c, 0 < ρs j c) (hρ₀ : ∀ c, 0 < ρ₀ c)
    {k : ℕ} (hk : k ≤ T) (hcov : S.CovConv ρs ρ₀ k) (hrow : S.RowConv T ρs ρ₀ k) {i l : ℕ} (hi : i ≤ k)
    (hl : l ≤ k) (hiT : i < T) (hlT : l < T) :
    Tendsto (fun j => (S.stage (ρs j) k).expect k fun h => S.stageInput (ρs j) k i h * S.stageInput (ρs j) k l h)
      atTop (𝓝 ((S.stage ρ₀ k).expect k fun h => S.stageInput ρ₀ k i h * S.stageInput ρ₀ k l h)) := by
  set H := fun j => Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt ((S.stage (ρs j) k).hatCov k))
  set H₀ := Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt ((S.stage ρ₀ k).hatCov k))
  have hH : ∀ j, HatLaw (stdGaussian _) ((S.stage (ρs j) k).hatCov k) (H j) := fun j => hatLaw_sqrt _
  have hH₀ : HatLaw (stdGaussian _) ((S.stage ρ₀ k).hatCov k) H₀ := hatLaw_sqrt _
  have hrows := hrow (stdGaussian _) le_rfl hk (fun j => H j) H₀ hH hH₀ fun i' _ =>
    sqrt_coupling_conv (fun j => S.stage_posSemidef (ρs j) P (hρs j) hk) (S.stage_posSemidef ρ₀ P hρ₀ hk) hcov i'
  have he : ∀ {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c), ∫ g, S.stageInput ρ k i (padHats
      (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt ((S.stage ρ k).hatCov k)) g)) * S.stageInput ρ k l (padHats
      (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt ((S.stage ρ k).hatCov k)) g)) ∂stdGaussian _ =
      (S.stage ρ k).expect k fun h => S.stageInput ρ k i h * S.stageInput ρ k l h := fun hρ =>
    S.integral_coupling_mul P hρ le_rfl hk (hatLaw_sqrt _) (S.prefixLip_stageInput P hρ hk hi hiT)
      (S.prefixLip_stageInput P hρ hk hl hlT) (S.stageInput_const_nonneg P _ k) (S.stageInput_const_nonneg P _ k)
  rw [← he hρ₀]
  exact ((S.inputs_conv P hρs hρ₀ hk hH hH₀ hrows hi hiT).integral_mul
    (S.inputs_conv P hρs hρ₀ hk hH hH₀ hrows hl hlT)).congr fun j => he (hρs j)

omit [DecidableEq C] in
theorem Spec.continuousAt_hatScale (hρ₀ : ∀ c, 0 < ρ₀ c) (i : ℕ) :
    ContinuousAt (fun ρ => S.hatScale ρ i) ρ₀ :=
  (continuous_apply _).continuousAt.div (continuous_apply _).continuousAt (hρ₀ _).ne'

theorem Spec.covConv_succ (P : LipschitzProgram S T L) (hρs : ∀ j c, 0 < ρs j c) (hρ₀ : ∀ c, 0 < ρ₀ c)
    (hlim : Tendsto ρs atTop (𝓝 ρ₀)) {k : ℕ} (hk : k < T) (hcov : S.CovConv ρs ρ₀ k)
    (hrow : S.RowConv T ρs ρ₀ k) : S.CovConv ρs ρ₀ (k + 1) := by
  refine tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun l => ?_
  simp only [Stage.hatCov, Matrix.of_apply]
  by_cases h : (i : ℕ) < k ∧ (l : ℕ) < k
  · simp only [S.stage_cov_of_le _ k.le_succ h.1 h.2]
    have := tendsto_pi_nhds.1 (tendsto_pi_nhds.1 hcov ⟨i, h.1⟩) ⟨l, h.2⟩
    simpa [Stage.hatCov] using this
  · have hij : ((i : ℕ) = k ∧ (l : ℕ) ≤ k) ∨ ((l : ℕ) = k ∧ (i : ℕ) ≤ k) := by omega
    simp only [S.stage_succ_cov_new _ k hij]
    split_ifs
    · exact ((S.continuousAt_hatScale hρ₀ i).tendsto.comp hlim).mul
        (S.expect_conv P hρs hρ₀ hk.le hcov hrow (by omega) (by omega) (by omega) (by omega))
    · exact tendsto_const_nhds

theorem Spec.rowConv_succ (P : LipschitzProgram S T L) (hρs : ∀ j c, 0 < ρs j c) (hρ₀ : ∀ c, 0 < ρ₀ c)
    (hlim : Tendsto ρs atTop (𝓝 ρ₀)) {k : ℕ} (hk : k < T) (hrow : S.RowConv T ρs ρ₀ k) :
    S.RowConv T ρs ρ₀ (k + 1) := by
  intro Ω _ μ _ m hkm hmT H H₀ hH hH₀ hhat t
  have hrowk := hrow μ (by omega) hmT H H₀ hH hH₀ fun i hi => hhat i (by omega)
  have hcongr : ∀ (ρ : C → ℝ) h, S.row (S.stage ρ (k + 1)).coef h k = S.row (S.stage ρ k).coef h k :=
    fun ρ h => S.row_congr (fun i hi j => by simp [S.stage_succ_coef, hi.ne]) fun _ _ => rfl
  have hnew : ∀ (ρ : C → ℝ) h, S.row (S.stage ρ (k + 1)).coef h (k + 1) (Fin.last k) =
      h k + ∑ i : Fin k, S.coefVec ρ k i * S.stageInput ρ k i h := fun ρ h => by
    simp only [Spec.row, Fin.snoc_last, hcongr, Spec.stageInput, S.stage_succ_coef, ↓reduceIte]
    exact congrArg _ (sum_congr rfl fun i _ => by simp [i.isLt])
  refine Fin.lastCases ?_ (fun t => ?_) t
  · simp only [hnew]
    exact (hhat k (lt_add_one k)).add
      (S.dot_conv P hρs hρ₀ hlim hk (by omega) hmT hH hH₀ (fun i hi => hhat i (by omega)) hrowk)
  · simp only [Spec.row, Fin.snoc_castSucc, hcongr]
    exact hrowk t

theorem Spec.conv_of_le (P : LipschitzProgram S T L) (hρs : ∀ j c, 0 < ρs j c) (hρ₀ : ∀ c, 0 < ρ₀ c)
    (hlim : Tendsto ρs atTop (𝓝 ρ₀)) {k : ℕ} (hk : k ≤ T) : S.CovConv ρs ρ₀ k ∧ S.RowConv T ρs ρ₀ k := by
  induction k with
  | zero =>
    refine ⟨tendsto_pi_nhds.2 fun i => i.elim0, fun _ _ _ _ _ _ _ _ _ _ t => t.elim0⟩
  | succ k ih =>
    have ih := ih (by omega)
    exact ⟨S.covConv_succ P hρs hρ₀ hlim (by omega) ih.1 ih.2, S.rowConv_succ P hρs hρ₀ hlim (by omega) ih.2⟩

end Induction

/-! ### Continuity of the limit -/

/-- The integrand of `realLimit` as a function of the padded hats. -/
theorem Spec.prefixLip_realTest {T : ℕ} {L Lψ : ℝ} (P : LipschitzProgram S T L) (hLψ : 0 ≤ Lψ) {ρ : C → ℝ}
    (hρ : ∀ c, 0 < ρ c) (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) :
    PrefixLip T (Lψ * rowLip L (S.coefBound L ρ T) T) fun h =>
      ψ fun t => if S.outputClass t = c then S.row (S.stage ρ T).coef h T t else 0 := fun h h' => by
  refine (hψ _ _).trans ?_
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left (le_trans (sum_le_sum fun t _ => ?_)
    (S.row_lipschitz P (S.coefBound_nonneg L P.L_nonneg ρ T) le_rfl
      (fun i hi l _ => (S.norm_coefVec_le L P hρ le_rfl).1 i hi l) h h')) hLψ
  split_ifs <;> simp

theorem Spec.realLimit_continuousAt [Fintype C] {T : ℕ} {L Lψ : ℝ} (P : LipschitzProgram S T L) (hLψ : 0 ≤ Lψ)
    (c : C) (ψ : (Fin T → ℝ) → ℝ) (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|)
    (ρ₀ : C → ℝ) (hρ₀ : ∀ c, 0 < ρ₀ c) :
    ContinuousAt (fun ρ => S.realLimit ρ c ψ) ρ₀ := by
  rw [ContinuousAt, tendsto_nhds_iff_seq_tendsto]
  intro u hu
  have hopen : IsOpen {ρ : C → ℝ | ∀ c, 0 < ρ c} := by
    simp only [Set.ofPred_forall]
    exact isOpen_iInter_of_finite fun c => isOpen_lt continuous_const (continuous_apply c)
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hu.eventually (hopen.mem_nhds hρ₀))
  rw [← tendsto_add_atTop_iff_nat N]
  set ρs : ℕ → C → ℝ := fun j => u (j + N)
  have hρs : ∀ j c, 0 < ρs j c := fun j => hN (j + N) (by omega)
  have hlim : Tendsto ρs atTop (𝓝 ρ₀) := (tendsto_add_atTop_iff_nat N).2 hu
  change Tendsto (fun j => S.realLimit (ρs j) c ψ) atTop (𝓝 (S.realLimit ρ₀ c ψ))
  obtain ⟨hcov, hrow⟩ := S.conv_of_le P hρs hρ₀ hlim le_rfl
  set A := fun ρ : C → ℝ => Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt ((S.stage ρ T).hatCov T))
  set F := fun (ρ : C → ℝ) (h : ℕ → ℝ) =>
    ψ fun t => if S.outputClass t = c then S.row (S.stage ρ T).coef h T t else 0
  have hK : ∀ ρ : C → ℝ, 0 ≤ Lψ * rowLip L (S.coefBound L ρ T) T := fun ρ =>
    mul_nonneg hLψ (rowLip_nonneg P.L_nonneg (S.coefBound_nonneg L P.L_nonneg ρ T) T)
  have hlimit : ∀ {ρ : C → ℝ}, (∀ c, 0 < ρ c) →
      S.realLimit ρ c ψ = ∫ g, F ρ (padHats (A ρ g)) ∂stdGaussian _ := fun {ρ} hρ =>
    ((hatLaw_sqrt ((S.stage ρ T).hatCov T)).integral_eq (F := F ρ)
      ((S.prefixLip_realTest P hLψ hρ c hψ).continuous (hK _) T)).symm
  have hrows := hrow (stdGaussian _) le_rfl le_rfl (fun j => A (ρs j)) (A ρ₀) (fun j => hatLaw_sqrt _)
    (hatLaw_sqrt _) fun i _ => sqrt_coupling_conv (fun j => S.stage_posSemidef (ρs j) P (hρs j) le_rfl)
      (S.stage_posSemidef ρ₀ P hρ₀ le_rfl) hcov i
  have hψconv : L2Tendsto (stdGaussian _) (fun j g => F (ρs j) (padHats (A (ρs j) g)))
      fun g => F ρ₀ (padHats (A ρ₀ g)) :=
    L2Tendsto.of_lipschitz hrows
      (fun j => (hatLaw_sqrt _).memLp (S.prefixLip_realTest P hLψ (hρs j) c hψ) (hK _))
      ((hatLaw_sqrt _).memLp (S.prefixLip_realTest P hLψ hρ₀ c hψ) (hK _)) fun j g => by
        refine (hψ _ _).trans (mul_le_mul_of_nonneg_left (sum_le_sum fun t _ => ?_) hLψ)
        split_ifs <;> simp
  rw [hlimit hρ₀]
  simpa only [mul_one, ← hlimit (hρs _)] using
    hψconv.integral_mul (L2Tendsto.const (memLp_const (1 : ℝ)))

end TensorEngine.VardimReal

#print axioms TensorEngine.VardimReal.Spec.realLimit_continuousAt
#print axioms TensorEngine.VardimReal.Spec.coef_normal
#print axioms TensorEngine.VardimReal.Spec.dot_conv
#print axioms TensorEngine.VardimReal.sqrt_coupling_conv
