/- p7 `vardim_pl_law_stability`: E ψ(Z_ρ) of a pseudo-Lipschitz program is stable when ρ, the nonlinearities and the
   test converge, by induction over instructions (hat covariances, bounded coefficients, L² convergence of rows). -/
import TensorEngine.Proofs.VardimReal.CfcPinv
import TensorEngine.Proofs.VardimReal.L2Tendsto
import TensorEngine.Proofs.VardimReal.RealRecursionStep

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

/-- A convergent real sequence and its limit have a common bound. -/
theorem exists_abs_le_of_tendsto {x : ℕ → ℝ} {a : ℝ} (h : Tendsto x atTop (𝓝 a)) :
    ∃ b, 0 ≤ b ∧ (∀ j, |x j| ≤ b) ∧ |a| ≤ b := by
  obtain ⟨b, hb⟩ := isBounded_iff_forall_norm_le.1 (Metric.isBounded_range_of_tendsto x h)
  have hj : ∀ j, |x j| ≤ b := fun j => hb _ ⟨j, rfl⟩
  exact ⟨max b 0, le_max_right _ _, fun j => (hj j).trans (le_max_left _ _),
    (le_of_tendsto' h.abs hj).trans (le_max_left _ _)⟩

variable {C : Type} [DecidableEq C] (S : Spec C)

/-! ### Bounds for convergent data -/

omit [DecidableEq C] in
/-- Pointwise convergent biases have a common bound. -/
theorem exists_bias_bound_of_tendsto {T : ℕ} (φs : ℕ → (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    (hφ : ∀ k < T, Tendsto (fun j => S.σ k * φs j k 0 0) atTop (𝓝 (S.σ k * S.φ k 0 0))) :
    ∃ B, 0 ≤ B ∧ (∀ j, ∀ i < T, |S.σ i * φs j i 0 0| ≤ B) ∧ ∀ i < T, |S.σ i * S.φ i 0 0| ≤ B := by
  choose b hb0 hb hb₀ using fun i : Fin T => exists_abs_le_of_tendsto (hφ i i.isLt)
  have hle : ∀ i : Fin T, b i ≤ ∑ i, b i := fun i => single_le_sum (fun i _ => hb0 i) (mem_univ i)
  exact ⟨∑ i, b i, sum_nonneg fun i _ => hb0 i, fun j i hi => (hb ⟨i, hi⟩ j).trans (hle _),
    fun i hi => (hb₀ ⟨i, hi⟩).trans (hle _)⟩

/-! ### Functions of Gaussian hats -/

section Hats

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- H is distributed as a centred Gaussian with covariance V. -/
structure HatLaw (μ : Measure Ω) {m : ℕ} (V : Matrix (Fin m) (Fin m) ℝ)
    (H : Ω → EuclideanSpace ℝ (Fin m)) : Prop where
  measurable : Measurable H
  map_eq : μ.map H = multivariateGaussian 0 V

/-- Expectations of continuous functions of the hats are Gaussian integrals. -/
theorem HatLaw.integral_eq {m : ℕ} {V : Matrix (Fin m) (Fin m) ℝ} {H : Ω → EuclideanSpace ℝ (Fin m)}
    (hH : HatLaw μ V H) {F : (ℕ → ℝ) → ℝ}
        (hF : Continuous fun v : EuclideanSpace ℝ (Fin m) => F (padHats v)) :
    ∫ ω, F (padHats (H ω)) ∂μ = ∫ v, F (padHats v) ∂multivariateGaussian 0 V := by
  rw [← hH.map_eq, integral_map hH.measurable.aemeasurable hF.aestronglyMeasurable]

/-- Prefix pseudo-Lipschitz functions of the hats are in `L²`. -/
theorem HatLaw.memLp {m : ℕ} {V : Matrix (Fin m) (Fin m) ℝ} {H : Ω → EuclideanSpace ℝ (Fin m)}
    (hH : HatLaw μ V H) {n : ℕ} {K : ℝ} {e : ℕ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixPL n K e F) :
    MemLp (fun ω => F (padHats (H ω))) 2 μ := by
  have h : MemLp (fun v : EuclideanSpace ℝ (Fin m) => F (padHats v)) 2 (μ.map H) := by
    rw [hH.map_eq]
    exact hF.memLp_gaussian _
  exact (memLp_map_measure_iff (hF.continuous m).aestronglyMeasurable hH.measurable.aemeasurable).mp h

/-- The square-root coupling of N(0, V). -/
theorem hatLaw_sqrt {m : ℕ} (V : Matrix (Fin m) (Fin m) ℝ) :
    HatLaw (stdGaussian (EuclideanSpace ℝ (Fin m))) V (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V)) :=
  ⟨(Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V)).continuous.measurable, by simp [multivariateGaussian]⟩

/-- Square-root couplings of converging covariances converge in L², through rank changes. -/
theorem sqrt_coupling_conv {m : ℕ} {Vs : ℕ → Matrix (Fin m) (Fin m) ℝ} {V₀ : Matrix (Fin m) (Fin m) ℝ}
    (hVs : ∀ j, (Vs j).PosSemidef) (hV₀ : V₀.PosSemidef) (hlim : Tendsto Vs atTop (𝓝 V₀)) (i : ℕ) :
    L2Tendsto (stdGaussian (EuclideanSpace ℝ (Fin m)))
      (fun j g => padHats (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt (Vs j)) g) i)
      fun g => padHats (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V₀) g) i := by
  refine ⟨fun j => (hatLaw_sqrt _).memLp (prefixPL_coord (Nat.lt_succ_self i)),
    (hatLaw_sqrt _).memLp (prefixPL_coord (Nat.lt_succ_self i)), ?_⟩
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
    simp_rw [hpt, Identify.integral_inner_sq_stdGaussian, EuclideanSpace.real_norm_sq_eq]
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

/-- Square-root couplings of converging covariances are dominated by one multiple of ‖g‖. -/
theorem sqrt_coupling_dom {m : ℕ} {Vs : ℕ → Matrix (Fin m) (Fin m) ℝ} {V₀ : Matrix (Fin m) (Fin m) ℝ}
    (hVs : ∀ j, (Vs j).PosSemidef) (hV₀ : V₀.PosSemidef) (hlim : Tendsto Vs atTop (𝓝 V₀)) :
    ∃ τ, 0 ≤ τ ∧ (∀ j g, ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt (Vs j)) g‖ ≤ τ * ‖g‖) ∧
      (∀ g, ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V₀) g‖ ≤ τ * ‖g‖) ∧
      HasMoments (stdGaussian (EuclideanSpace ℝ (Fin m))) fun g => τ * ‖g‖ := by
  have htr : Tendsto (fun j => ∑ i, Vs j i i) atTop (𝓝 (∑ i, V₀ i i)) :=
    tendsto_finsetSum _ fun i _ => tendsto_pi_nhds.1 (tendsto_pi_nhds.1 hlim i) i
  obtain ⟨θ, -, hθ, hθ₀⟩ := exists_abs_le_of_tendsto htr
  have hb : ∀ {V : Matrix (Fin m) (Fin m) ℝ}, V.PosSemidef → |∑ i, V i i| ≤ θ → ∀ g,
      ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V) g‖ ≤ Real.sqrt θ * ‖g‖ := fun hV h g =>
    (norm_sqrt_apply_le hV g).trans (mul_le_mul_of_nonneg_right
      (Real.sqrt_le_sqrt ((le_abs_self _).trans h)) (norm_nonneg g))
  refine ⟨Real.sqrt θ, Real.sqrt_nonneg _, fun j => hb (hVs j) (hθ j), hb hV₀ hθ₀,
    HasMoments.of_le (G := fun g => ‖g‖) ⟨continuous_norm.aestronglyMeasurable, fun _ => norm_nonneg _,
      Identify.integrable_one_add_norm_pow _⟩ (by fun_prop) (fun g => by positivity) (r := 1)
      (fun g => by simp only [pow_one]; nlinarith [Real.sqrt_nonneg θ, norm_nonneg g])⟩

end Hats

/-! ### One MatMul step of one program -/

section Step

variable (ρ : C → ℝ) {T : ℕ} {L : ℝ} {p : ℕ}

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

/-- The actual coefficient solves the normal equations and is bounded through the PL reflection bound. -/
theorem Spec.coef_normal (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c) {k : ℕ} (hk : k < T) {K τ : ℝ} {e : ℕ}
    (hX : PrefixPL k K e ((S.stage ρ k).input S k k)) (hτ : 0 ≤ τ)
    (hA : ∀ g, ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt ((S.stage ρ k).hatCov k)) g‖ ≤ τ * ‖g‖) :
    (S.stage ρ k).gram S k *ᵥ (S.stage ρ k).coefVec S ρ k = (S.aspect ρ k)⁻¹ • (S.stage ρ k).cross S k ∧
      ‖WithLp.toLp 2 ((S.stage ρ k).coefVec S ρ k)‖ ≤ |(S.aspect ρ k)⁻¹ * S.revScale ρ k| *
        (K * (1 + k) ^ (e + 1) * (1 + 2 * τ) ^ e *
          ∫ g, (1 + ‖g‖) ^ (e + 2) ∂stdGaussian (EuclideanSpace ℝ (Fin k))) ∧
      ∀ i : Fin k, ¬S.reverse k i → (S.stage ρ k).coefVec S ρ k i = 0 := by
  set V := (S.stage ρ k).hatCov k
  have hV : V.PosSemidef := S.stage_posSemidef ρ P hρ hk.le
  set A := Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt V)
  set X := (S.stage ρ k).input S k k
  have hK := hX.nonneg
  set F : EuclideanSpace ℝ (Fin k) → Unit → ℝ := fun v _ => X (padHats v)
  have hlaw := hatLaw_sqrt V
  have hXm : MemLp (fun g => X (padHats (A g))) 2 (stdGaussian _) := hlaw.memLp hX
  have hF : MemLp (fun p : EuclideanSpace ℝ (Fin k) × Unit => F (A p.1) p.2) 2
      ((stdGaussian _).prod (Measure.dirac ())) := hXm.comp_fst _
  obtain ⟨c, -, hc, hcn⟩ := Identify.gaussian_covariance_solution_pl (Measure.dirac ()) A F
    (mul_nonneg hK (by positivity)) hτ hA (fun _ v w => hX.euclid v w) hF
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
  have hcross : ∀ i : Fin k, S.reverse k i → (S.stage ρ k).cross S k i = (V *ᵥ c.ofLp) i := by
    intro i hi
    have hcont : Continuous fun v : EuclideanSpace ℝ (Fin k) => padHats v i * X (padHats v) :=
      ((prefixPL_coord i.isLt).continuous k).mul (hX.continuous k)
    have hcomp := (EuclideanSpace.proj (𝕜 := ℝ) i).integral_comp_comm hint
    rw [← hgc, ← hc, hAA] at hcomp
    simp only [Stage.cross, hi, ↓reduceIte, Stage.expect]
    rw [← hlaw.integral_eq (F := fun h => h i * X h) hcont]
    simpa [padHats, mul_comm, A, X] using hcomp
  have hbc : (S.stage ρ k).cross S k = S.revScale ρ k • ((S.stage ρ k).gram S k *ᵥ c.ofLp) := by
    funext i
    by_cases hi : S.reverse k i
    · rw [hcross i hi]
      simp only [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul, mul_sum]
      refine sum_congr rfl fun l _ => ?_
      simp only [V, Stage.hatCov, Matrix.of_apply, S.stage_cov_eq ρ P hρ hk.le i.isLt l.isLt, Stage.gram,
        S.sameClass_iff_of_reverse hi, S.hatScale_of_reverse ρ hi, hi, true_and]
      split_ifs <;> ring
    · simp [Stage.cross, Stage.gram, hi, Matrix.mulVec, dotProduct]
  set G := (S.stage ρ k).gram S k
  have hG := (S.stage ρ k).gram_isSelfAdjoint S k
  have ha : (S.stage ρ k).coefVec S ρ k =
      ((S.aspect ρ k)⁻¹ * S.revScale ρ k) • ((cfc (·⁻¹ : ℝ → ℝ) G * G) *ᵥ c.ofLp) := by
    rw [Stage.coefVec, hbc, Matrix.mulVec_smul, ← Matrix.mulVec_mulVec, smul_smul]
  refine ⟨?_, ?_, fun i hi => ?_⟩
  · exact mulVec_cfc_inv_normal hG (w := S.revScale ρ k • c.ofLp) (by rw [hbc, Matrix.mulVec_smul]) _
  · rw [ha, WithLp.toLp_smul, norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left ((norm_cfc_inv_mul_mulVec_le G hG _).trans hcn) (abs_nonneg _)
  · rw [Stage.coefVec, Pi.smul_apply, cfc_inv_mulVec_eq_zero hG ((S.stage ρ k).gram_row_eq_zero S hi), smul_zero]

theorem Spec.coefVec_normal (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c) {k : ℕ} (hk : k < T) :
    (S.stage ρ k).gram S k *ᵥ (S.stage ρ k).coefVec S ρ k = (S.aspect ρ k)⁻¹ • (S.stage ρ k).cross S k ∧
      ∀ i : Fin k, ¬S.reverse k i → (S.stage ρ k).coefVec S ρ k i = 0 := by
  obtain ⟨K, e, hX⟩ := S.exists_prefixPL_rowInput P (S.stage ρ k).coef hk.le le_rfl hk
  have h := S.coef_normal ρ P hρ hk hX (Real.sqrt_nonneg _)
    (norm_sqrt_apply_le (S.stage_posSemidef ρ P hρ hk.le))
  exact ⟨h.1, h.2.2⟩

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- A product of two functions of the first k hats has its stage-k mean under any coupling of m ≥ k hats. -/
theorem Spec.integral_coupling_mul (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c) {k m : ℕ} (hkm : k ≤ m)
    (hmT : m ≤ T) {H : Ω → EuclideanSpace ℝ (Fin m)} (hH : HatLaw μ ((S.stage ρ m).hatCov m) H)
    {F₁ F₂ : (ℕ → ℝ) → ℝ} {K₁ K₂ : ℝ} {e₁ e₂ : ℕ} (h1 : PrefixPL k K₁ e₁ F₁)
        (h2 : PrefixPL k K₂ e₂ F₂) :
    ∫ ω, F₁ (padHats (H ω)) * F₂ (padHats (H ω)) ∂μ = (S.stage ρ k).expect k fun h => F₁ h * F₂ h := by
  rw [hH.integral_eq (F := fun h => F₁ h * F₂ h) ((h1.continuous m).mul (h2.continuous m))]
  exact S.expect_stage_of_le ρ (P.mono hmT) hρ hkm (fun h => F₁ h * F₂ h)
    (fun h h' hh => by simp only [h1.eq_of_agree hh, h2.eq_of_agree hh])
    ((h1.continuous k).mul (h2.continuous k)).aestronglyMeasurable

/-- Under a coupling of m ≥ k hats, the Gram matrix of the masked inputs in L² is G. -/
theorem Spec.gram_coupling [IsProbabilityMeasure μ] (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c) {k m : ℕ}
    (hk : k < T) (hkm : k ≤ m) (hmT : m ≤ T) {H : Ω → EuclideanSpace ℝ (Fin m)}
    (hH : HatLaw μ ((S.stage ρ m).hatCov m) H)
    (hY : ∀ i : Fin k, MemLp (fun ω =>
        if S.reverse k i then (S.stage ρ k).input S k i (padHats (H ω)) else 0) 2 μ) :
    Matrix.gram ℝ (fun i => (hY i).toLp _) = (S.stage ρ k).gram S k := by
  ext a b
  rw [Matrix.gram_apply, inner_toLp]
  simp only [Stage.gram, Matrix.of_apply]
  by_cases ha : S.reverse k a <;> by_cases hb : S.reverse k b <;> simp only [ha, hb, and_self, and_false,
    false_and, ↓reduceIte, mul_zero, zero_mul, integral_zero]
  obtain ⟨K₁, e₁, h1⟩ := S.exists_prefixPL_rowInput P (S.stage ρ k).coef hk.le a.isLt.le (by omega)
  obtain ⟨K₂, e₂, h2⟩ := S.exists_prefixPL_rowInput P (S.stage ρ k).coef hk.le b.isLt.le (by omega)
  exact S.integral_coupling_mul ρ P hρ hkm hmT hH h1 h2

theorem Spec.cross_coupling (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c) {k m : ℕ} (hk : k < T) (hkm : k ≤ m)
    (hmT : m ≤ T) {H : Ω → EuclideanSpace ℝ (Fin m)} (hH : HatLaw μ ((S.stage ρ m).hatCov m) H) (i : Fin k)
    (hi : S.reverse k i) :
    (S.stage ρ k).cross S k i = ∫ ω, padHats (H ω) i * (S.stage ρ k).input S k k (padHats (H ω)) ∂μ := by
  simp only [Stage.cross, hi, ↓reduceIte]
  obtain ⟨K, e, hX⟩ := S.exists_prefixPL_rowInput P (S.stage ρ k).coef hk.le le_rfl hk
  exact (S.integral_coupling_mul ρ P hρ hkm hmT hH (prefixPL_coord i.isLt) hX).symm

end Step

omit [DecidableEq C] in
theorem Spec.continuousAt_aspect_inv {ρ₀ : C → ℝ} (hρ₀ : ∀ c, 0 < ρ₀ c) (k : ℕ) :
    ContinuousAt (fun ρ => (S.aspect ρ k)⁻¹) ρ₀ := by
  have hev : ∀ c, ContinuousAt (fun ρ : C → ℝ => ρ c) ρ₀ := fun c => (continuous_apply c).continuousAt
  exact ((hev _).div (hev _) (hρ₀ _).ne').inv₀ (div_ne_zero (hρ₀ _).ne' (hρ₀ _).ne')

omit [DecidableEq C] in
theorem Spec.continuousAt_aspect_inv_revScale {ρ₀ : C → ℝ} (hρ₀ : ∀ c, 0 < ρ₀ c) (k : ℕ) :
    ContinuousAt (fun ρ => (S.aspect ρ k)⁻¹ * S.revScale ρ k) ρ₀ :=
  (S.continuousAt_aspect_inv hρ₀ k).mul
    ((continuous_apply _).continuousAt.div (continuous_apply _).continuousAt (hρ₀ _).ne')

omit [DecidableEq C] in
theorem Spec.continuousAt_hatScale {ρ₀ : C → ℝ} (hρ₀ : ∀ c, 0 < ρ₀ c) (i : ℕ) :
    ContinuousAt (fun ρ => S.hatScale ρ i) ρ₀ :=
  (continuous_apply _).continuousAt.div (continuous_apply _).continuousAt (hρ₀ _).ne'

/-! ### Along a sequence of programs and ratios -/

section Along

variable (φs : ℕ → (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (ρs : ℕ → C → ℝ)
    (ρ₀ : C → ℝ)

/-- The program with the j-th nonlinearities. -/
abbrev Spec.along (j : ℕ) : Spec C := { S with φ := φs j }

/-- The hypotheses of the stability induction, with a common bias bound B. -/
structure Spec.Stable (T : ℕ) (L : ℝ) (p : ℕ) (B : ℝ) : Prop where
  P : PLProgram S T L p
  Ps : ∀ j, PLProgram (S.along φs j) T L p
  hφ : ∀ k < T, ∀ u, Tendsto (fun j => S.σ k * φs j k 0 u) atTop (𝓝 (S.σ k * S.φ k 0 u))
  hρs : ∀ j c, 0 < ρs j c
  hρ₀ : ∀ c, 0 < ρ₀ c
  hlim : Tendsto ρs atTop (𝓝 ρ₀)
  B_nonneg : 0 ≤ B
  bias : ∀ j, ∀ i < T, |S.σ i * φs j i 0 0| ≤ B
  bias₀ : ∀ i < T, |S.σ i * S.φ i 0 0| ≤ B

/-- Invariant (1): the stage-k hat covariance converges. -/
def Spec.CovConv (k : ℕ) : Prop :=
  Tendsto (fun j => ((S.along φs j).stage (ρs j) k).hatCov k) atTop (𝓝 ((S.stage ρ₀ k).hatCov k))

/-- Invariant (2): the coefficients of the first k instructions are bounded by M, along the sequence and at the
limit. -/
def Spec.CoefBdd (k : ℕ) (M : ℝ) : Prop :=
  (∀ j, ∀ i < k, ∀ l < i, |((S.along φs j).stage (ρs j) k).coef i l| ≤ M) ∧
    ∀ i < k, ∀ l < i, |(S.stage ρ₀ k).coef i l| ≤ M

/-- Invariant (3): under every L²-convergent coupling of m ≥ k hats with their laws, dominated by a function with
moments, the first k rows converge in L². -/
def Spec.RowConv (T k : ℕ) : Prop :=
  ∀ {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] {m : ℕ}, k ≤ m → m ≤ T →
    ∀ (H : ℕ → Ω → EuclideanSpace ℝ (Fin m)) (H₀ : Ω → EuclideanSpace ℝ (Fin m)) (D : Ω → ℝ),
    (∀ j, HatLaw μ (((S.along φs j).stage (ρs j) m).hatCov m) (H j)) → HatLaw μ
        ((S.stage ρ₀ m).hatCov m) H₀ →
    HasMoments μ D → (∀ j ω i, |padHats (H j ω) i| ≤ D ω) → (∀ ω i, |padHats (H₀ ω) i| ≤ D ω) →
    (∀ i < k, L2Tendsto μ (fun j ω => padHats (H j ω) i) fun ω => padHats (H₀ ω) i) →
    ∀ t : Fin k, L2Tendsto μ
      (fun j ω => (S.along φs j).row ((S.along φs j).stage (ρs j) k).coef (padHats (H j ω)) k t)
      fun ω => S.row (S.stage ρ₀ k).coef (padHats (H₀ ω)) k t

variable {S φs ρs ρ₀} {T : ℕ} {L : ℝ} {p : ℕ} {B : ℝ}

/-- Rows with coefficients at most M at hats at most d are at most K (1 + k)^(e+1) (1 + d)^(e+1). -/
theorem Spec.norm_row_le {S' : Spec C} (P' : PLProgram S' T L p) (hB : 0 ≤ B)
    (hb : ∀ i < T, |S'.σ i * S'.φ i 0 0| ≤ B) {M : ℝ} (hM0 : 0 ≤ M) {k : ℕ} (hk : k ≤ T)
        {a : ℕ → ℕ → ℝ}
    (ha : ∀ i < k, ∀ l < i, |a i l| ≤ M) {h : ℕ → ℝ} {d : ℝ} (hd0 : 0 ≤ d) (hd : ∀ s, |h s| ≤ d) :
    ‖fun t : Fin k => S'.row a h k t‖ ≤ rowK L B M p k * (1 + k) ^ (rowE p k + 1) * (1 + d) ^ (rowE p k + 1) :=
  (pi_norm_le_iff_of_nonneg (mul_nonneg (mul_nonneg (rowK_nonneg P'.L_nonneg hB hM0 p k) (by positivity))
    (by positivity))).2 fun t => PrefixPL.abs_le_of_dom ((S'.prefixPL_row P' hB hb hM0 hk ha).1 t) hd0 hd

section Family

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Rows converging in L² carry the inputs X_i, i ≤ k, with them. -/
theorem Spec.Stable.inputs_conv [IsProbabilityMeasure μ] (h : S.Stable φs ρs ρ₀ T L p B) {M : ℝ} (hM0 : 0 ≤ M)
    {k m : ℕ} (hk : k ≤ T) (hM : S.CoefBdd φs ρs ρ₀ k M) {H : ℕ → Ω → EuclideanSpace ℝ (Fin m)}
    {H₀ : Ω → EuclideanSpace ℝ (Fin m)} {D : Ω → ℝ} (hD : HasMoments μ D)
    (hHD : ∀ j ω i, |padHats (H j ω) i| ≤ D ω) (hH₀D : ∀ ω i, |padHats (H₀ ω) i| ≤ D ω)
    (hrow : ∀ t : Fin k, L2Tendsto μ
      (fun j ω => (S.along φs j).row ((S.along φs j).stage (ρs j) k).coef (padHats (H j ω)) k t)
      fun ω => S.row (S.stage ρ₀ k).coef (padHats (H₀ ω)) k t) {i : ℕ} (hi : i < T) :
    L2Tendsto μ (fun j ω => ((S.along φs j).stage (ρs j) k).input (S.along φs j) k i (padHats (H j ω)))
      fun ω => (S.stage ρ₀ k).input S k i (padHats (H₀ ω)) := by
  set c := rowK L B M p k * (1 + k) ^ (rowE p k + 1)
  have hG : HasMoments μ fun ω => c * (1 + D ω) ^ (rowE p k + 1) :=
    hD.of_le (((hD.aestronglyMeasurable.const_add 1).pow _).const_mul _)
      (fun ω => mul_nonneg (mul_nonneg (rowK_nonneg h.P.L_nonneg h.B_nonneg hM0 p k) (by positivity))
        (pow_nonneg (by linarith [hD.nonneg ω]) _)) fun ω => le_rfl
  exact L2Tendsto.comp_pl hrow hG
    (fun j ω => Spec.norm_row_le (h.Ps j) h.B_nonneg (h.bias j) hM0 hk (hM.1 j) (hD.nonneg ω) (hHD j ω))
    (fun ω => Spec.norm_row_le h.P h.B_nonneg h.bias₀ hM0 hk hM.2 (hD.nonneg ω) (hH₀D ω))
    (f := fun j z => (S.along φs j).rowInput z i) (g := fun z => S.rowInput z i)
    (fun j => (S.along φs j).rowInput_pseudoLipschitz (h.Ps j) hi k)
    (fun j => by rw [Spec.rowInput_zero]; exact h.bias j i hi) fun z => h.hφ i hi _

/-- The correction coefficients of instruction k are bounded along the sequence and at the limit. -/
theorem Spec.Stable.coefNorm_bdd (h : S.Stable φs ρs ρ₀ T L p B) {M : ℝ} (hM0 : 0 ≤ M) {k : ℕ} (hk : k < T)
    (hcov : S.CovConv φs ρs ρ₀ k) (hM : S.CoefBdd φs ρs ρ₀ k M) :
    ∃ M', 0 ≤ M' ∧
      (∀ j, ‖WithLp.toLp 2 (((S.along φs j).stage (ρs j) k).coefVec (S.along φs j) (ρs j) k)‖ ≤ M') ∧
      ‖WithLp.toLp 2 ((S.stage ρ₀ k).coefVec S ρ₀ k)‖ ≤ M' := by
  obtain ⟨τ, hτ, hτj, hτ₀, -⟩ := sqrt_coupling_dom
    (fun j => (S.along φs j).stage_posSemidef (ρs j) (h.Ps j) (h.hρs j) hk.le)
    (S.stage_posSemidef ρ₀ h.P h.hρ₀ hk.le) hcov
  obtain ⟨Γ, hΓ0, hΓ, hΓ₀⟩ :=
    exists_abs_le_of_tendsto ((S.continuousAt_aspect_inv_revScale h.hρ₀ k).tendsto.comp h.hlim)
  have hL := h.P.L_nonneg
  set Q := compK L B p (rowK L B M p k) * (1 + k) ^ (compE p (rowE p k) + 1) * (1 + 2 * τ) ^ compE p (rowE p k) *
    ∫ g, (1 + ‖g‖) ^ (compE p (rowE p k) + 2) ∂stdGaussian (EuclideanSpace ℝ (Fin k))
  have hC := compK_nonneg hL h.B_nonneg (rowK_nonneg hL h.B_nonneg hM0 p k) p
  have hQ : 0 ≤ Q := mul_nonneg (by positivity) (integral_nonneg fun _ => by positivity)
  refine ⟨Γ * Q, mul_nonneg hΓ0 hQ, fun j => ?_, ?_⟩
  · have hX := ((S.along φs j).prefixPL_row (h.Ps j) h.B_nonneg (h.bias j) hM0 hk.le (hM.1 j)).2 k le_rfl hk
    exact ((S.along φs j).coef_normal (ρs j) (h.Ps j) (h.hρs j) hk hX hτ (hτj j)).2.1.trans
      (mul_le_mul_of_nonneg_right (hΓ j) hQ)
  · have hX := (S.prefixPL_row h.P h.B_nonneg h.bias₀ hM0 hk.le hM.2).2 k le_rfl hk
    exact (S.coef_normal ρ₀ h.P h.hρ₀ hk hX hτ hτ₀).2.1.trans (mul_le_mul_of_nonneg_right hΓ₀ hQ)

/-- Adding instruction k keeps the coefficients bounded, by M plus the bound on its coefficient vector. -/
private theorem coef_succ_le (S' : Spec C) (ρ : C → ℝ) {k : ℕ} {M M' : ℝ} (hM0 : 0 ≤ M)
    (hM'0 : 0 ≤ M') (hM : ∀ i < k, ∀ l < i, |(S'.stage ρ k).coef i l| ≤ M)
    (hn : ‖WithLp.toLp 2 ((S'.stage ρ k).coefVec S' ρ k)‖ ≤ M') :
    ∀ i < k + 1, ∀ l < i, |(S'.stage ρ (k + 1)).coef i l| ≤ M + M' := by
  intro i hi l hl
  rw [S'.stage_succ_coef]
  split_ifs with hik hlk
  · have hl' : |(S'.stage ρ k).coefVec S' ρ k ⟨l, hlk⟩| ≤ ‖WithLp.toLp 2
      ((S'.stage ρ k).coefVec S' ρ k)‖ := by
      simpa using PiLp.norm_apply_le (WithLp.toLp 2 ((S'.stage ρ k).coefVec S' ρ k)) ⟨l, hlk⟩
    exact le_add_of_nonneg_of_le hM0 (hl'.trans hn)
  · omega
  · exact (hM i (by omega) l hl).trans (le_add_of_nonneg_right hM'0)

/-- Along the sequence the dot term converges in L² without convergence of the coefficients. -/
theorem Spec.Stable.dot_conv [IsProbabilityMeasure μ] (h : S.Stable φs ρs ρ₀ T L p B) {M M' : ℝ} (hM0 : 0 ≤ M)
    (hM'0 : 0 ≤ M') {k m : ℕ} (hk : k < T) (hkm : k ≤ m) (hmT : m ≤ T) (hM : S.CoefBdd φs ρs ρ₀ k M)
    (hn : ∀ j, ‖WithLp.toLp 2 (((S.along φs j).stage (ρs j) k).coefVec (S.along φs j) (ρs j) k)‖ ≤ M')
    (hn₀ : ‖WithLp.toLp 2 ((S.stage ρ₀ k).coefVec S ρ₀ k)‖ ≤ M')
        {H : ℕ → Ω → EuclideanSpace ℝ (Fin m)}
    {H₀ : Ω → EuclideanSpace ℝ (Fin m)} {D : Ω → ℝ}
    (hH : ∀ j, HatLaw μ (((S.along φs j).stage (ρs j) m).hatCov m) (H j))
    (hH₀ : HatLaw μ ((S.stage ρ₀ m).hatCov m) H₀) (hD : HasMoments μ D)
    (hHD : ∀ j ω i, |padHats (H j ω) i| ≤ D ω) (hH₀D : ∀ ω i, |padHats (H₀ ω) i| ≤ D ω)
    (hhat : ∀ i < k, L2Tendsto μ (fun j ω => padHats (H j ω) i) fun ω => padHats (H₀ ω) i)
    (hrow : ∀ t : Fin k, L2Tendsto μ
      (fun j ω => (S.along φs j).row ((S.along φs j).stage (ρs j) k).coef (padHats (H j ω)) k t)
      fun ω => S.row (S.stage ρ₀ k).coef (padHats (H₀ ω)) k t) :
    L2Tendsto μ
      (fun j ω => ∑ i : Fin k, ((S.along φs j).stage (ρs j) k).coefVec (S.along φs j) (ρs j) k i *
        ((S.along φs j).stage (ρs j) k).input (S.along φs j) k i (padHats (H j ω)))
      fun ω => ∑ i : Fin k, (S.stage ρ₀ k).coefVec S ρ₀ k i * (S.stage ρ₀ k).input S k i
          (padHats (H₀ ω)) := by
  set st := fun j => (S.along φs j).stage (ρs j) k
  set st₀ := S.stage ρ₀ k
  have hX : ∀ i ≤ k, L2Tendsto μ (fun j ω => (st j).input (S.along φs j) k i (padHats (H j ω)))
      fun ω => st₀.input S k i (padHats (H₀ ω)) := fun i hi =>
    h.inputs_conv hM0 hk.le hM hD hHD hH₀D hrow (by omega)
  set Y : ℕ → Fin k → Ω → ℝ := fun j i ω =>
    if S.reverse k i then (st j).input (S.along φs j) k i (padHats (H j ω)) else 0
  set Y₀ : Fin k → Ω → ℝ := fun i ω => if S.reverse k i then st₀.input S k i (padHats (H₀ ω)) else 0
  have hY : ∀ i : Fin k, L2Tendsto μ (fun j => Y j i) (Y₀ i) := fun i => by
    by_cases hi : S.reverse k i
    · simp only [Y, Y₀, hi, ↓reduceIte]
      exact hX i i.isLt.le
    · simp only [Y, Y₀, hi, ↓reduceIte]
      exact L2Tendsto.const (memLp_const 0)
  have hmask : ∀ {S' : Spec C} {ρ : C → ℝ}, PLProgram S' T L p → (∀ c, 0 < ρ c) →
      ∀ x : Fin k → ℝ, ∑ i, (S'.stage ρ k).coefVec S' ρ k i * x i =
        ∑ i, (S'.stage ρ k).coefVec S' ρ k i * (if S'.reverse k i then x i else 0) :=
    fun {S'} {ρ} P' hρ x => sum_congr rfl fun i _ => by
      by_cases hi : S'.reverse k i
      · simp [hi]
      · simp [hi, (Spec.coefVec_normal S' ρ P' hρ hk).2 i hi]
  suffices key : L2Tendsto μ (fun j ω => ∑ i, (st j).coefVec (S.along φs j) (ρs j) k i * Y j i ω)
      fun ω => ∑ i, st₀.coefVec S ρ₀ k i * Y₀ i ω by
    have e : (fun j ω => ∑ i : Fin k,
          (st j).coefVec (S.along φs j) (ρs j) k i * (st j).input (S.along φs j) k i (padHats (H j ω))) =
        fun j ω => ∑ i, (st j).coefVec (S.along φs j) (ρs j) k i * Y j i ω :=
      funext fun j => funext fun ω => hmask (h.Ps j) (h.hρs j) _
    have e₀ : (fun ω => ∑ i : Fin k, st₀.coefVec S ρ₀ k i * st₀.input S k i (padHats (H₀ ω))) =
        fun ω => ∑ i, st₀.coefVec S ρ₀ k i * Y₀ i ω := funext fun ω => hmask h.P h.hρ₀ _
    rw [e, e₀]
    exact key
  set Yl : ℕ → Fin k → Lp ℝ 2 μ := fun j i => ((hY i).1 j).toLp (Y j i)
  set Yl₀ : Fin k → Lp ℝ 2 μ := fun i => (hY i).2.1.toLp (Y₀ i)
  set a : ℕ → EuclideanSpace ℝ (Fin k) := fun j => WithLp.toLp 2 ((st j).coefVec (S.along φs j) (ρs j) k)
  set a₀ : EuclideanSpace ℝ (Fin k) := WithLp.toLp 2 (st₀.coefVec S ρ₀ k)
  set d : ℕ → EuclideanSpace ℝ (Fin k) :=
    fun j => WithLp.toLp 2 ((S.aspect (ρs j) k)⁻¹ • (st j).cross (S.along φs j) k)
  set d₀ : EuclideanSpace ℝ (Fin k) := WithLp.toLp 2 ((S.aspect ρ₀ k)⁻¹ • st₀.cross S k)
  have hest : ∀ j, ‖∑ i, a j i • Yl j i - ∑ i, a₀ i • Yl₀ i‖ ≤
      M' * Real.sqrt (∑ i, ‖Yl j i - Yl₀ i‖ ^ 2) + Real.sqrt (2 * M' * (M' *
        ‖Identify.historyGram (Yl j) - Identify.historyGram Yl₀‖ + ‖d j - d₀‖)) := fun j =>
    Identify.normalEquations_L2 (Yl j) Yl₀ (d j) d₀ (a j) a₀ M' hM'0
      (by
        have hg : Matrix.gram ℝ (Yl j) = (st j).gram (S.along φs j) k :=
          (S.along φs j).gram_coupling (ρs j) (h.Ps j) (h.hρs j) hk hkm hmT (hH j) fun i => (hY i).1 j
        rw [historyGram_toLp, hg, ((S.along φs j).coefVec_normal (ρs j) (h.Ps j) (h.hρs j) hk).1]
        rfl)
      (by rw [historyGram_toLp, S.gram_coupling ρ₀ h.P h.hρ₀ hk hkm hmT hH₀,
          (S.coefVec_normal ρ₀ h.P h.hρ₀ hk).1])
      (hn j) hn₀
  have hYn : ∀ i, Tendsto (fun j => ‖Yl j i - Yl₀ i‖) atTop (𝓝 0) := fun i =>
    tendsto_iff_norm_sub_tendsto_zero.1 (hY i).tendsto_toLp
  have hGn : Tendsto (fun j => ‖Identify.historyGram (Yl j) - Identify.historyGram Yl₀‖) atTop (𝓝 0) := by
    refine tendsto_iff_norm_sub_tendsto_zero.1 (((continuous_toEuclideanLin_clm k).tendsto _).comp ?_)
    refine tendsto_pi_nhds.2 fun x => tendsto_pi_nhds.2 fun y => ?_
    simp only [Matrix.gram_apply]
    exact (hY x).tendsto_toLp.inner (hY y).tendsto_toLp
  have hdn : Tendsto (fun j => ‖d j - d₀‖) atTop (𝓝 0) := by
    refine tendsto_iff_norm_sub_tendsto_zero.1 (((PiLp.continuous_toLp 2 _).tendsto _).comp ?_)
    refine tendsto_pi_nhds.2 fun i => ((S.continuousAt_aspect_inv h.hρ₀ k).tendsto.comp h.hlim).mul ?_
    by_cases hi : S.reverse k i
    · have e : ∀ j, (st j).cross (S.along φs j) k i =
          ∫ ω, padHats (H j ω) i * (st j).input (S.along φs j) k k (padHats (H j ω)) ∂μ := fun j =>
        (S.along φs j).cross_coupling (ρs j) (h.Ps j) (h.hρs j) hk hkm hmT (hH j) i hi
      have e₀ : st₀.cross S k i = ∫ ω, padHats (H₀ ω) i * st₀.input S k k (padHats (H₀ ω)) ∂μ :=
        S.cross_coupling ρ₀ h.P h.hρ₀ hk hkm hmT hH₀ i hi
      simp only [e, e₀]
      exact (hhat i i.isLt).integral_mul (hX k le_rfl)
    · simp [Stage.cross, hi, show ∀ j, ¬(S.along φs j).reverse k i from fun _ => hi]
  have hR := ((tendsto_const_nhds (x := M')).mul ((tendsto_finsetSum univ fun i _ => (hYn i).pow 2).sqrt)).add
    ((((tendsto_const_nhds (x := (2 : ℝ))).mul (tendsto_const_nhds (x := M'))).mul
      (((tendsto_const_nhds (x := M')).mul hGn).add hdn)).sqrt)
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_const_zero, Real.sqrt_zero,
    mul_zero, add_zero] at hR
  refine ⟨fun j => memLp_finsetSum _ fun i _ => ((hY i).1 j).const_mul _,
    memLp_finsetSum _ fun i _ => (hY i).2.1.const_mul _, ?_⟩
  have hsq : ∀ j, ∫ ω, ((∑ i, (st j).coefVec (S.along φs j) (ρs j) k i * Y j i ω) -
        ∑ i, st₀.coefVec S ρ₀ k i * Y₀ i ω) ^ 2 ∂μ =
      ‖∑ i, a j i • Yl j i - ∑ i, a₀ i • Yl₀ i‖ ^ 2 := fun j =>
    (norm_sub_sq_of_ae (coeFn_sum_smul_toLp _ _ _) (coeFn_sum_smul_toLp _ _ _)).symm
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by simpa using hR.pow 2)
    (fun j => integral_nonneg fun _ => sq_nonneg _) fun j => ?_
  rw [hsq]
  exact pow_le_pow_left₀ (norm_nonneg _) (hest j) 2

/-- The covariance step: the square-root coupling carries the stage-k moments E[X_i X_l]. -/
theorem Spec.Stable.expect_conv (h : S.Stable φs ρs ρ₀ T L p B) {M : ℝ} (hM0 : 0 ≤ M) {k : ℕ} (hk : k ≤ T)
    (hcov : S.CovConv φs ρs ρ₀ k) (hM : S.CoefBdd φs ρs ρ₀ k M) (hrow : S.RowConv φs ρs ρ₀ T k)
        {i l : ℕ}
    (hi : i ≤ k) (hl : l ≤ k) (hiT : i < T) (hlT : l < T) :
    Tendsto (fun j => ((S.along φs j).stage (ρs j) k).expect k fun x =>
        ((S.along φs j).stage (ρs j) k).input (S.along φs j) k i x *
          ((S.along φs j).stage (ρs j) k).input (S.along φs j) k l x)
      atTop (𝓝 ((S.stage ρ₀ k).expect k fun x => (S.stage ρ₀ k).input S k i x *
          (S.stage ρ₀ k).input S k l x)) := by
  have hVs := fun j => (S.along φs j).stage_posSemidef (ρs j) (h.Ps j) (h.hρs j) hk
  have hV₀ := S.stage_posSemidef ρ₀ h.P h.hρ₀ hk
  obtain ⟨τ, -, hτj, hτ₀, hD⟩ := sqrt_coupling_dom hVs hV₀ hcov
  set H := fun j => Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt (((S.along φs j).stage (ρs j) k).hatCov k))
  set H₀ := Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt ((S.stage ρ₀ k).hatCov k))
  have hHD : ∀ j g i, |padHats (H j g) i| ≤ τ * ‖g‖ := fun j g i => (abs_padHats_le _ i).trans (hτj j g)
  have hH₀D : ∀ g i, |padHats (H₀ g) i| ≤ τ * ‖g‖ := fun g i => (abs_padHats_le _ i).trans (hτ₀ g)
  have hrows := hrow (m := k) (stdGaussian _) le_rfl hk (fun j => H j) H₀ (fun g => τ * ‖g‖)
    (fun j => hatLaw_sqrt _) (hatLaw_sqrt _) hD hHD hH₀D fun i' _ => sqrt_coupling_conv hVs hV₀ hcov i'
  have he : ∀ {S' : Spec C} {ρ : C → ℝ}, PLProgram S' T L p → (∀ c, 0 < ρ c) →
      ∫ g, (S'.stage ρ k).input S' k i
          (padHats (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt ((S'.stage ρ k).hatCov k)) g))
        * (S'.stage ρ k).input S' k l
          (padHats (Matrix.toEuclideanCLM (𝕜 := ℝ) (CFC.sqrt ((S'.stage ρ k).hatCov k)) g)) ∂stdGaussian _ =
      (S'.stage ρ k).expect k fun x => (S'.stage ρ k).input S' k i x * (S'.stage ρ k).input S' k l x :=
    fun {S'} {ρ} P' hρ => by
      obtain ⟨K₁, e₁, h1⟩ := S'.exists_prefixPL_rowInput P' (S'.stage ρ k).coef hk hi hiT
      obtain ⟨K₂, e₂, h2⟩ := S'.exists_prefixPL_rowInput P' (S'.stage ρ k).coef hk hl hlT
      exact S'.integral_coupling_mul ρ P' hρ le_rfl hk (hatLaw_sqrt _) h1 h2
  rw [← he h.P h.hρ₀]
  exact ((h.inputs_conv hM0 hk hM hD hHD hH₀D hrows hiT).integral_mul
    (h.inputs_conv hM0 hk hM hD hHD hH₀D hrows hlT)).congr fun j => he (h.Ps j) (h.hρs j)

theorem Spec.Stable.covConv_succ (h : S.Stable φs ρs ρ₀ T L p B) {M : ℝ} (hM0 : 0 ≤ M) {k : ℕ} (hk : k < T)
    (hcov : S.CovConv φs ρs ρ₀ k) (hM : S.CoefBdd φs ρs ρ₀ k M) (hrow : S.RowConv φs ρs ρ₀ T k) :
    S.CovConv φs ρs ρ₀ (k + 1) := by
  refine tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun l => ?_
  simp only [Stage.hatCov, Matrix.of_apply]
  by_cases hc : (i : ℕ) < k ∧ (l : ℕ) < k
  · simp only [S.stage_cov_of_le _ k.le_succ hc.1 hc.2, (S.along φs _).stage_cov_of_le _ k.le_succ hc.1 hc.2]
    simpa [Stage.hatCov] using tendsto_pi_nhds.1 (tendsto_pi_nhds.1 hcov ⟨i, hc.1⟩) ⟨l, hc.2⟩
  · have hij : ((i : ℕ) = k ∧ (l : ℕ) ≤ k) ∨ ((l : ℕ) = k ∧ (i : ℕ) ≤ k) := by omega
    have hsc : ∀ j, (S.along φs j).sameClass i l = S.sameClass i l := fun _ => rfl
    simp only [S.stage_succ_cov_new _ k hij, (S.along φs _).stage_succ_cov_new _ k hij, hsc]
    split_ifs
    · exact ((S.continuousAt_hatScale h.hρ₀ i).tendsto.comp h.hlim).mul
        (h.expect_conv hM0 hk.le hcov hM hrow (by omega) (by omega) (by omega) (by omega))
    · exact tendsto_const_nhds

theorem Spec.Stable.rowConv_succ (h : S.Stable φs ρs ρ₀ T L p B) {M M' : ℝ} (hM0 : 0 ≤ M) (hM'0 : 0 ≤ M')
    {k : ℕ} (hk : k < T) (hM : S.CoefBdd φs ρs ρ₀ k M)
    (hn : ∀ j, ‖WithLp.toLp 2 (((S.along φs j).stage (ρs j) k).coefVec (S.along φs j) (ρs j) k)‖ ≤ M')
    (hn₀ : ‖WithLp.toLp 2 ((S.stage ρ₀ k).coefVec S ρ₀ k)‖ ≤ M') (hrow : S.RowConv φs ρs ρ₀ T k) :
    S.RowConv φs ρs ρ₀ T (k + 1) := by
  intro Ω _ μ _ m hkm hmT H H₀ D hH hH₀ hD hHD hH₀D hhat t
  have hrowk := hrow μ (by omega) hmT H H₀ D hH hH₀ hD hHD hH₀D fun i hi => hhat i (by omega)
  have hcongr : ∀ (S' : Spec C) (ρ : C → ℝ) x, S'.row (S'.stage ρ (k + 1)).coef x k = S'.row
      (S'.stage ρ k).coef x k :=
    fun S' ρ x => S'.row_congr (fun i hi j => by simp [S'.stage_succ_coef, hi.ne]) fun _ _ => rfl
  have hnew : ∀ (S' : Spec C) (ρ : C → ℝ) x, S'.row (S'.stage ρ (k + 1)).coef x (k + 1) (Fin.last k) =
      x k + ∑ i : Fin k, (S'.stage ρ k).coefVec S' ρ k i * (S'.stage ρ k).input S' k i x := fun S' ρ x => by
    simp only [Spec.row, Fin.snoc_last, hcongr, Stage.input, S'.stage_succ_coef, ↓reduceIte]
    exact congrArg _ (sum_congr rfl fun i _ => by simp [i.isLt])
  refine Fin.lastCases ?_ (fun t => ?_) t
  · simp only [hnew]
    exact (hhat k (lt_add_one k)).add (h.dot_conv hM0 hM'0 hk (by omega) hmT hM hn hn₀ hH hH₀ hD hHD hH₀D
      (fun i hi => hhat i (by omega)) hrowk)
  · simp only [Spec.row, Fin.snoc_castSucc, hcongr]
    exact hrowk t

theorem Spec.Stable.conv_of_le (h : S.Stable φs ρs ρ₀ T L p B) {k : ℕ} (hk : k ≤ T) :
    S.CovConv φs ρs ρ₀ k ∧ (∃ M, 0 ≤ M ∧ S.CoefBdd φs ρs ρ₀ k M) ∧ S.RowConv φs ρs ρ₀ T k := by
  induction k with
  | zero =>
    refine ⟨tendsto_pi_nhds.2 fun i => i.elim0, ⟨0, le_rfl, fun _ i hi => absurd hi (Nat.not_lt_zero i),
      fun i hi => absurd hi (Nat.not_lt_zero i)⟩, ?_⟩
    intro Ω _ μ _ m _ _ _ _ _ _ _ _ _ _ _ t
    exact t.elim0
  | succ k ih =>
    obtain ⟨hcov, ⟨M, hM0, hM⟩, hrow⟩ := ih (by omega)
    obtain ⟨M', hM'0, hn, hn₀⟩ := h.coefNorm_bdd hM0 (by omega) hcov hM
    exact ⟨h.covConv_succ hM0 (by omega) hcov hM hrow, ⟨M + M', add_nonneg hM0 hM'0,
      fun j => coef_succ_le _ _ hM0 hM'0 (hM.1 j) (hn j), coef_succ_le _ _ hM0 hM'0 hM.2 hn₀⟩,
      h.rowConv_succ hM0 hM'0 (by omega) hM hn hn₀ hrow⟩

/-- Law stability under the hypotheses `Spec.Stable`, for tests converging pointwise at common constants. -/
theorem Spec.Stable.realLimit_tendsto (h : S.Stable φs ρs ρ₀ T L p B) (c : C)
    {ψs : ℕ → (Fin T → ℝ) → ℝ}
    {ψ : (Fin T → ℝ) → ℝ} {Lψ Bψ : ℝ} {pψ : ℕ} (hψs : ∀ j, Limits.PseudoLipschitz (ψs j) Lψ pψ)
    (hψb : ∀ j, |ψs j 0| ≤ Bψ) (hψ : ∀ x, Tendsto (fun j => ψs j x) atTop (𝓝 (ψ x))) :
    Tendsto (fun j => (S.along φs j).realLimit (ρs j) c (ψs j)) atTop (𝓝 (S.realLimit ρ₀ c ψ)) := by
  obtain ⟨hcov, ⟨M, hM0, hM⟩, hrow⟩ := h.conv_of_le le_rfl
  have hVs := fun j => (S.along φs j).stage_posSemidef (ρs j) (h.Ps j) (h.hρs j) le_rfl
  have hV₀ := S.stage_posSemidef ρ₀ h.P h.hρ₀ le_rfl
  obtain ⟨τ, hτ, hτj, hτ₀, hD⟩ := sqrt_coupling_dom hVs hV₀ hcov
  set A := fun (S' : Spec C) (ρ : C → ℝ) => Matrix.toEuclideanCLM (𝕜 := ℝ)
      (CFC.sqrt ((S'.stage ρ T).hatCov T))
  set X := fun (S' : Spec C) (ρ : C → ℝ) (x : ℕ → ℝ) (t : Fin T) =>
    if S'.outputClass t = c then S'.row (S'.stage ρ T).coef x T t else 0
  have hlimit : ∀ {S' : Spec C} {ρ : C → ℝ} {f : (Fin T → ℝ) → ℝ} {Lf : ℝ}
      {pf : ℕ}, PLProgram S' T L p →
      Limits.PseudoLipschitz f Lf pf → S'.realLimit ρ c f = ∫ g, f
          (X S' ρ (padHats (A S' ρ g))) ∂stdGaussian _ :=
    fun {S'} {ρ} {f} _ _ P' hf => ((hatLaw_sqrt _).integral_eq (F := fun x => f (X S' ρ x))
      (hf.continuous.comp (continuous_pi fun t => continuous_if_const _ (fun _ => by
        obtain ⟨K, e, hF⟩ := S'.exists_prefixPL_row P' (S'.stage ρ T).coef le_rfl t
        exact hF.continuous T) fun _ => continuous_const))).symm
  have hψpl : Limits.PseudoLipschitz ψ Lψ pψ := fun x y =>
    le_of_tendsto' ((hψ x).sub (hψ y)).abs fun j => hψs j x y
  have hHD : ∀ j g i, |padHats (A (S.along φs j) (ρs j) g) i| ≤ τ * ‖g‖ := fun j g i =>
    (abs_padHats_le _ i).trans (hτj j g)
  have hH₀D : ∀ g i, |padHats (A S ρ₀ g) i| ≤ τ * ‖g‖ := fun g i => (abs_padHats_le _ i).trans (hτ₀ g)
  have hrows := hrow (m := T) (stdGaussian _) le_rfl le_rfl (fun j => A (S.along φs j) (ρs j)) (A S ρ₀)
    (fun g => τ * ‖g‖) (fun j => hatLaw_sqrt _)
        (hatLaw_sqrt _) hD hHD hH₀D fun i _ => sqrt_coupling_conv hVs hV₀ hcov i
  set c' := rowK L B M p T * (1 + T) ^ (rowE p T + 1)
  have hc' : 0 ≤ c' := mul_nonneg (rowK_nonneg h.P.L_nonneg h.B_nonneg hM0 p T) (by positivity)
  have hXle : ∀ {S' : Spec C} {ρ : C → ℝ}, PLProgram S' T L p → (∀ i < T, |S'.σ i * S'.φ i 0 0| ≤ B) →
      (∀ i < T, ∀ l < i, |(S'.stage ρ T).coef i l| ≤ M) → ∀ g,
          (∀ i, |padHats (A S' ρ g) i| ≤ τ * ‖g‖) →
      ‖X S' ρ (padHats (A S' ρ g))‖ ≤ c' * (1 + τ * ‖g‖) ^ (rowE p T + 1) :=
          fun {S'} {ρ} P' hb' ha g hg =>
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun t => by
      have hn := Spec.norm_row_le P' h.B_nonneg hb' hM0 le_rfl ha (by positivity) hg
      simp only [X]
      split_ifs
      · exact (norm_le_pi_norm (fun t : Fin T => S'.row (S'.stage ρ T).coef (padHats (A S' ρ g)) T t) t).trans hn
      · simpa using by positivity
  have hG : HasMoments (stdGaussian (EuclideanSpace ℝ (Fin T))) fun g => c' * (1 + τ * ‖g‖) ^ (rowE p T + 1) :=
    hD.of_le (by fun_prop) (fun g => by positivity) fun g => le_rfl
  refine Tendsto.congr (fun j => (hlimit (h.Ps j) (hψs j)).symm) ?_
  rw [hlimit h.P hψpl]
  refine (L2Tendsto.comp_pl (u := fun j g => X (S.along φs j) (ρs j) (padHats (A (S.along φs j) (ρs j) g)))
    (v := fun g => X S ρ₀ (padHats (A S ρ₀ g))) (fun t => ?_) hG
    (fun j g => hXle (h.Ps j) (h.bias j) (hM.1 j) g (hHD j g)) (fun g => hXle h.P h.bias₀ hM.2 g (hH₀D g))
    hψs hψb hψ).tendsto_integral
  by_cases ht : S.outputClass t = c
  · have ht' : ∀ j, (S.along φs j).outputClass t = c := fun _ => ht
    simp only [X, ht, ht', ↓reduceIte]
    exact hrows t
  · have ht' : ∀ j, ¬(S.along φs j).outputClass t = c := fun _ => ht
    simp only [X, ht, ht', ↓reduceIte]
    exact L2Tendsto.const (memLp_const 0)

end Family

end Along

/-- p7 Theorem `vardim_pl_law_stability`: along ρs → ρ, nonlinearities and tests converging pointwise at common
pseudo-Lipschitz constants, E ψ(Z_ρ) converges. -/
theorem Spec.realLimit_pl_stability {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ}
    (φs : ℕ → (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    (P : PLProgram S T L p) (Ps : ∀ j, PLProgram { S with φ := φs j } T L p)
    (hφ : ∀ k < T, ∀ u, Tendsto (fun j => S.σ k * φs j k 0 u) atTop (𝓝 (S.σ k * S.φ k 0 u)))
    (ψs : ℕ → (Fin T → ℝ) → ℝ) (ψ : (Fin T → ℝ) → ℝ)
    (hψs : ∀ j, Limits.PseudoLipschitz (ψs j) Lψ pψ) (hψ : ∀ x, Tendsto (fun j => ψs j x) atTop (𝓝 (ψ x)))
    {ρs : ℕ → C → ℝ} {ρ : C → ℝ} (hρs : ∀ j c, 0 < ρs j c) (hρ : ∀ c, 0 < ρ c)
    (hlim : Tendsto ρs atTop (𝓝 ρ)) (c : C) :
    Tendsto (fun j => ({ S with φ := φs j } : Spec C).realLimit (ρs j) c (ψs j)) atTop
      (𝓝 (S.realLimit ρ c ψ)) := by
  obtain ⟨B, hB, hb, hb₀⟩ := exists_bias_bound_of_tendsto S φs fun k hk => hφ k hk 0
  obtain ⟨Bψ, -, hψb, -⟩ := exists_abs_le_of_tendsto (hψ 0)
  exact Spec.Stable.realLimit_tendsto ⟨P, Ps, hφ, hρs, hρ, hlim, hB, hb, hb₀⟩ c hψs hψb hψ

omit [DecidableEq C] in
/-- A map of the ratios is continuous at a positive ρ₀ once it converges along every positive sequence ρs → ρ₀. -/
theorem continuousAt_of_pos_seq [Fintype C] {F : (C → ℝ) → ℝ} {ρ₀ : C → ℝ} (hρ₀ : ∀ c, 0 < ρ₀ c)
    (h : ∀ ρs : ℕ → C → ℝ, (∀ j c, 0 < ρs j c) → Tendsto ρs atTop (𝓝 ρ₀) →
      Tendsto (fun j => F (ρs j)) atTop (𝓝 (F ρ₀))) :
    ContinuousAt F ρ₀ := by
  rw [ContinuousAt, tendsto_nhds_iff_seq_tendsto]
  intro u hu
  have hopen : IsOpen {ρ : C → ℝ | ∀ c, 0 < ρ c} := by
    simp only [Set.ofPred_forall]
    exact isOpen_iInter_of_finite fun c => isOpen_lt continuous_const (continuous_apply c)
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hu.eventually (hopen.mem_nhds hρ₀))
  rw [← tendsto_add_atTop_iff_nat N]
  exact h (fun j => u (j + N)) (fun j => hN (j + N) (by omega)) ((tendsto_add_atTop_iff_nat N).2 hu)

/-- ρ ↦ E ψ(Z_ρ) is continuous at every positive ρ₀ for a pseudo-Lipschitz program and test. -/
theorem Spec.realLimit_pl_continuousAt [Fintype C] {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ} (P : PLProgram S T L p)
    (c : C) (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ρ₀ : C → ℝ)
    (hρ₀ : ∀ c, 0 < ρ₀ c) :
    ContinuousAt (fun ρ => S.realLimit ρ c ψ) ρ₀ :=
  continuousAt_of_pos_seq hρ₀ fun _ hρs hu => S.realLimit_pl_stability (fun _ => S.φ) P (fun _ => P)
    (fun _ _ _ => tendsto_const_nhds) (fun _ => ψ) ψ (fun _ => hψ) (fun _ => tendsto_const_nhds) hρs hρ₀ hu c

#print axioms Spec.realLimit_pl_stability
#print axioms Spec.realLimit_pl_continuousAt
#print axioms Spec.coef_normal

end TensorEngine.VardimReal
