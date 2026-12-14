import TensorEngine.Proofs.Core.HermiteDensity

/-! Mehler's formula: for `g ∈ L²(γ)`, `(X, Y)` standard Gaussians with correlation ρ (`Y = ρX + √(1-ρ²) W`, `X`,
`W` independent), `E[g(X) g(Y)] = Σ_k c_k² ρ^k / k!` (`mehler`). The correlation form is bilinear and bounded on L²,
equals `ρ^k k! δ_kl` on the Hermite polynomials (`ou_diag`), and the Hilbert basis (`hermiteBasis`) expands it. -/

open MeasureTheory ProbabilityTheory Finset Polynomial

noncomputable section

namespace TensorEngine.Core.HermiteGauss

/-- The second coordinate of a pair of standard Gaussians with correlation `ρ`. -/
def corr (ρ : ℝ) (p : ℝ × ℝ) : ℝ := ρ * p.1 + √(1 - ρ ^ 2) * p.2

lemma hasLaw_scale (c : ℝ) : HasLaw (fun x : ℝ => c * x) (gaussianReal 0 (NNReal.mk (c ^ 2) (sq_nonneg c))) γ where
  aemeasurable := by fun_prop
  map_eq := by
    rw [gaussianReal_map_const_mul]
    simp only [mul_zero, mul_one]

lemma measurePreserving_corr {ρ : ℝ} (hρ : |ρ| ≤ 1) : MeasurePreserving (corr ρ) (γ.prod γ) γ := by
  have h1 : 0 ≤ 1 - ρ ^ 2 := by nlinarith [abs_le.1 hρ]
  have hX : HasLaw (fun p : ℝ × ℝ => ρ * p.1) (gaussianReal 0 (NNReal.mk (ρ ^ 2) (sq_nonneg ρ))) (γ.prod γ) :=
    (hasLaw_scale ρ).fun_comp measurePreserving_fst.hasLaw
  have hW : HasLaw (fun p : ℝ × ℝ => √(1 - ρ ^ 2) * p.2) (gaussianReal 0 (NNReal.mk (√(1 - ρ ^ 2) ^ 2) (sq_nonneg _)))
      (γ.prod γ) := (hasLaw_scale _).fun_comp measurePreserving_snd.hasLaw
  have hind := indepFun_prod (μ := γ) (ν := γ) (X := fun x : ℝ => ρ * x) (Y := fun x : ℝ => √(1 - ρ ^ 2) * x)
    (by fun_prop) (by fun_prop)
  have hmap := gaussianReal_add_gaussianReal_of_indepFun hind hX hW
  have hv : ((NNReal.mk (ρ ^ 2) (sq_nonneg ρ)) + (NNReal.mk (√(1 - ρ ^ 2) ^ 2) (sq_nonneg _))) = 1 := by
    apply NNReal.eq
    rw [NNReal.coe_add]
    simp only [NNReal.coe_mk, NNReal.coe_one, Real.sq_sqrt h1]
    ring
  rw [hv, add_zero] at hmap
  have hm : Measurable (corr ρ) := by
    unfold corr
    fun_prop
  exact ⟨hm, hmap⟩

section Pairing

variable {ρ : ℝ} (hρ : |ρ| ≤ 1)
include hρ

/-- `E[F(X) H(Y)]` on L²(γ), as the inner product of the two pull-backs to the product space. -/
def pairForm (F H : Lp ℝ 2 γ) : ℝ :=
  inner ℝ (Lp.compMeasurePreservingₗᵢ ℝ Prod.fst measurePreserving_fst F)
    (Lp.compMeasurePreservingₗᵢ ℝ (corr ρ) (measurePreserving_corr hρ) H)

lemma continuous_pairForm : Continuous fun F : Lp ℝ 2 γ => pairForm hρ F F :=
  (Lp.compMeasurePreservingₗᵢ ℝ Prod.fst measurePreserving_fst).continuous.inner
    (Lp.compMeasurePreservingₗᵢ ℝ (corr ρ) (measurePreserving_corr hρ)).continuous

lemma pairForm_toLp {g h : ℝ → ℝ} (hg : MemLp g 2 γ) (hh : MemLp h 2 γ) :
    pairForm hρ (hg.toLp g) (hh.toLp h) = ∫ p, g p.1 * h (corr ρ p) ∂(γ.prod γ) := by
  unfold pairForm
  change inner ℝ (Lp.compMeasurePreserving Prod.fst measurePreserving_fst (hg.toLp g))
    (Lp.compMeasurePreserving (corr ρ) (measurePreserving_corr hρ) (hh.toLp h)) = _
  rw [Lp.toLp_compMeasurePreserving, Lp.toLp_compMeasurePreserving, inner_toLp]
  rfl

lemma pairForm_basisVec (k l : ℕ) : pairForm hρ (basisVec k) (basisVec l) = if k = l then ρ ^ k else 0 := by
  have hs : ρ ^ 2 + √(1 - ρ ^ 2) ^ 2 = 1 := by
    rw [Real.sq_sqrt (by nlinarith [abs_le.1 hρ])]
    ring
  set pk : ℝ[X] := C (1 / √(k.factorial : ℝ)) * hermiteR k
  set pl : ℝ[X] := C (1 / √(l.factorial : ℝ)) * hermiteR l
  have hdiag (x : ℝ) : ∫ w, pl.eval (ρ * x + √(1 - ρ ^ 2) * w) ∂γ = ρ ^ l * pl.eval x := by
    simp only [pl, eval_mul, eval_C]
    rw [integral_const_mul, ou_diag hs]
    ring
  have horth : ∫ x, pk.eval x * pl.eval x ∂γ = if k = l then 1 else 0 := by
    rw [← inner_toLp (memLp_poly pk) (memLp_poly pl)]
    exact basisVec_inner k l
  have hint : Integrable (fun p : ℝ × ℝ => pk.eval p.1 * pl.eval (corr ρ p)) (γ.prod γ) :=
    ((memLp_poly pk).comp_measurePreserving measurePreserving_fst).integrable_mul
      ((memLp_poly pl).comp_measurePreserving (measurePreserving_corr hρ))
  unfold basisVec
  rw [pairForm_toLp, integral_prod _ hint]
  simp only [corr, integral_const_mul]
  simp_rw [hdiag]
  have : ∀ x, pk.eval x * (ρ ^ l * pl.eval x) = ρ ^ l * (pk.eval x * pl.eval x) := fun x => by ring
  simp_rw [this]
  rw [integral_const_mul, horth]
  by_cases hkl : k = l
  · subst hkl
    simp
  · simp [hkl]

end Pairing

/-- **Mehler's formula.** For `g ∈ L²(γ)`, `|ρ| ≤ 1` and `(X, W) ∼ γ ⊗ γ`, `Y = ρX + √(1-ρ²) W`:
`E[g(X) g(Y)] = Σ_k c_k² ρ^k / k!`, `c_k = E[g(Z) He_k(Z)]`. -/
theorem hasSum_mehler {g : ℝ → ℝ} (hg : MemLp g 2 γ) {ρ : ℝ} (hρ : |ρ| ≤ 1) :
    HasSum (fun k => coef g k ^ 2 / k.factorial * ρ ^ k) (∫ p, g p.1 * g (corr ρ p) ∂(γ.prod γ)) := by
  have hrepr := hermiteBasis.hasSum_repr (hg.toLp g)
  simp_rw [HilbertBasis.repr_apply_apply, coe_hermiteBasis] at hrepr
  have hpair : ∀ n : ℕ, pairForm hρ (∑ i ∈ range n, inner ℝ (basisVec i) (hg.toLp g) • basisVec i)
      (∑ i ∈ range n, inner ℝ (basisVec i) (hg.toLp g) • basisVec i) =
        ∑ i ∈ range n, (inner ℝ (basisVec i) (hg.toLp g)) ^ 2 * ρ ^ i := fun n => by
    unfold pairForm
    simp only [map_sum, map_smul, sum_inner, inner_sum, real_inner_smul_left, real_inner_smul_right]
    have h : ∀ i j : ℕ, inner ℝ ((Lp.compMeasurePreservingₗᵢ ℝ Prod.fst measurePreserving_fst) (basisVec i))
        ((Lp.compMeasurePreservingₗᵢ ℝ (corr ρ) (measurePreserving_corr hρ)) (basisVec j)) =
          if i = j then ρ ^ i else 0 := fun i j => pairForm_basisVec hρ i j
    simp only [h, mul_ite, mul_zero, sum_ite_eq', mem_range]
    refine sum_congr rfl fun i hi => ?_
    simp only [mem_range.1 hi, ite_true]
    ring
  have ht := ((continuous_pairForm hρ).tendsto (hg.toLp g)).comp hrepr.tendsto_sum_nat
  simp_rw [Function.comp_def, hpair] at ht
  simp_rw [inner_basisVec_sq hg] at ht
  have hsum : Summable fun k => coef g k ^ 2 / k.factorial * ρ ^ k :=
    Summable.of_norm_bounded (hasSum_coef_sq hg).summable fun k => by
      rw [norm_mul, norm_pow, Real.norm_eq_abs, abs_of_nonneg (by positivity : 0 ≤ coef g k ^ 2 / k.factorial)]
      exact mul_le_of_le_one_right (by positivity) (pow_le_one₀ (abs_nonneg _) hρ)
  have := hsum.hasSum_iff_tendsto_nat.2 ht
  rwa [pairForm_toLp hρ hg hg] at this

end TensorEngine.Core.HermiteGauss
