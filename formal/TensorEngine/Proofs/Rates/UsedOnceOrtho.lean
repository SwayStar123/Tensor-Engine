import TensorEngine.Proofs.Rates.UsedOnceDefs
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Rates.Gaussian
import TensorEngine.OpsReal

/-! Martingale orthogonality of the columns Ξ_j: for Δ_j measurable functions of the earlier columns,
E ms(Σ_j a_j Δ_j Ξ_j) = Σ_j a_j² E Δ_j² (`lintegral_ms_mix`) and E Δ_j² ms(Ξ_j) = E Δ_j² (`lintegral_sq_mul_ms`).
Both are lower integrals, so no integrability hypothesis appears. -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Rates

variable {n : ℕ}

theorem xiLaw_isProbabilityMeasure (n : ℕ) : ∀ k, IsProbabilityMeasure (xiLaw n k)
  | 0 => @Measure.dirac.isProbabilityMeasure (XSpace n 0) _ ()
  | k + 1 => by
      have := xiLaw_isProbabilityMeasure n k
      constructor
      show (xiLaw n k).prod (Programs.stdPi n) Set.univ = 1
      rw [← Set.univ_prod_univ, Measure.prod_prod, measure_univ, measure_univ, mul_one]

instance (n k : ℕ) : IsProbabilityMeasure (xiLaw n k) := xiLaw_isProbabilityMeasure n k

/-- Column j of Ξ (the j-th standard vector of the nested product). -/
def XSpace.col : {k : ℕ} → Fin k → XSpace n k → (Fin n → ℝ)
  | k + 1, j => if h : j.val = k then fun ξ => ξ.2 else fun ξ => XSpace.col ⟨j, by omega⟩ ξ.1

@[simp] theorem XSpace.col_last (k : ℕ) (ξ : XSpace n (k + 1)) : XSpace.col (Fin.last k) ξ = ξ.2 := by
  simp [XSpace.col]

@[simp] theorem XSpace.col_castSucc {k : ℕ} (j : Fin k) (ξ : XSpace n (k + 1)) :
    XSpace.col j.castSucc ξ = XSpace.col j ξ.1 := by
  have h' : j.val ≠ k := j.isLt.ne
  simp [XSpace.col, h']

theorem XSpace.measurable_col {k : ℕ} (j : Fin k) : Measurable (XSpace.col (n := n) j) := by
  induction k with
  | zero => exact j.elim0
  | succ k ih =>
    induction j using Fin.lastCases with
    | last =>
      have : XSpace.col (n := n) (Fin.last k) = fun ξ => ξ.2 := funext (XSpace.col_last k)
      rw [this]
      exact measurable_snd
    | cast j =>
      have : XSpace.col (n := n) j.castSucc = fun ξ => XSpace.col j ξ.1 :=
        funext (XSpace.col_castSucc j)
      rw [this]
      exact (ih j).comp measurable_fst

/-- ∫ (s + c y)² dN(0, 1) = s² + c², as a lower integral. -/
theorem lintegral_affine_sq_gauss (s c : ℝ) :
    ∫⁻ y, ENNReal.ofReal ((s + c * y) ^ 2) ∂(gaussianReal 0 1) = ENNReal.ofReal (s ^ 2 + c ^ 2) := by
  have hy : Integrable (fun y : ℝ => y) (gaussianReal 0 1) :=
    (memLp_id_gaussianReal (μ := 0) (v := 1) 1).integrable le_rfl
  have hint : Integrable (fun y : ℝ => (s + c * y) ^ 2) (gaussianReal 0 1) := by
    have : (fun y : ℝ => (s + c * y) ^ 2) = fun y => (s ^ 2 + 2 * s * c * y) + c ^ 2 * y ^ 2 := by
      funext y
      ring
    rw [this]
    exact ((integrable_const _).add (hy.const_mul _)).add (integrable_sq_std.const_mul _)
  rw [← ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall fun y => sq_nonneg _)]
  congr 1
  have : (fun y : ℝ => (s + c * y) ^ 2) = fun y => (s ^ 2 + 2 * s * c * y) + c ^ 2 * y ^ 2 := by
    funext y
    ring
  have h1 : Integrable (fun y : ℝ => s ^ 2 + 2 * s * c * y) (gaussianReal 0 1) :=
    (integrable_const _).add (hy.const_mul _)
  rw [this, integral_add (f := fun y : ℝ => s ^ 2 + 2 * s * c * y) (g := fun y : ℝ => c ^ 2 * y ^ 2) h1
    (integrable_sq_std.const_mul _),
    integral_add (f := fun _ : ℝ => s ^ 2) (g := fun y : ℝ => 2 * s * c * y) (integrable_const _)
    (hy.const_mul _), integral_const_mul, integral_const_mul, integral_id_gaussianReal, integral_sq_gaussian]
  simp

/-- Under a standard vector z: E ms(s + c z) = ms(s) + c². -/
theorem lintegral_ms_affine (hn : 0 < n) (s : Fin n → ℝ) (c : ℝ) :
    ∫⁻ z, ENNReal.ofReal (Ops.meanSquare n fun i => s i + c * z i) ∂(Programs.stdPi n)
      = ENNReal.ofReal (Ops.meanSquare n s + c ^ 2) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have h1 : ∀ i : Fin n, ∫⁻ z, ENNReal.ofReal ((s i + c * z i) ^ 2 / n) ∂(Programs.stdPi n)
      = ENNReal.ofReal ((s i ^ 2 + c ^ 2) / n) := by
    intro i
    have hf : Measurable fun y : ℝ => ENNReal.ofReal ((s i + c * y) ^ 2 / n) := by fun_prop
    rw [Programs.stdPi, (measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i).lintegral_comp
      (f := fun y : ℝ => ENNReal.ofReal ((s i + c * y) ^ 2 / n)) hf]
    simp only [div_eq_mul_inv, ENNReal.ofReal_mul (sq_nonneg _)]
    rw [lintegral_mul_const _ (by fun_prop), lintegral_affine_sq_gauss, ← ENNReal.ofReal_mul (by positivity)]
  have hmeas : ∀ i : Fin n, Measurable fun z : Fin n → ℝ => ENNReal.ofReal ((s i + c * z i) ^ 2 / n) := by
    intro i
    fun_prop
  simp only [Ops.meanSquare_eq, Finset.sum_div]
  rw [show (fun z : Fin n → ℝ => ENNReal.ofReal (∑ i, (s i + c * z i) ^ 2 / n))
      = fun z => ∑ i, ENNReal.ofReal ((s i + c * z i) ^ 2 / n) from
        funext fun z => ENNReal.ofReal_sum_of_nonneg fun i _ => by positivity,
    lintegral_finsetSum _ fun i _ => hmeas i]
  simp only [h1]
  rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => by positivity]
  congr 1
  simp only [add_div, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  field_simp

theorem meanSquare_nonneg (v : Fin n → ℝ) : 0 ≤ Ops.meanSquare n v := by
  rw [Ops.meanSquare_eq]
  positivity

theorem measurable_meanSquare : Measurable fun v : Fin n → ℝ => Ops.meanSquare n v := by
  simp only [Ops.meanSquare_eq]
  fun_prop

/-- Δ is a function of the columns before j only. -/
def XSpace.DependsBefore {k : ℕ} (j : Fin k) (Δ : XSpace n k → ℝ) : Prop :=
  ∀ ξ ξ' : XSpace n k, (∀ i : Fin k, i < j → XSpace.col i ξ = XSpace.col i ξ') → Δ ξ = Δ ξ'

/-- The function of the first k columns that Δ is when it ignores the last one. -/
def XSpace.lower {k : ℕ} (Δ : XSpace n (k + 1) → ℝ) (ξ : XSpace n k) : ℝ := Δ (ξ, 0)

theorem XSpace.DependsBefore.eq_lower {k : ℕ} {j : Fin (k + 1)} {Δ : XSpace n (k + 1) → ℝ}
    (h : XSpace.DependsBefore j Δ) (ξ : XSpace n (k + 1)) : Δ ξ = XSpace.lower Δ ξ.1 := by
  refine h _ _ fun i hi => ?_
  have : i ≠ Fin.last k := fun e => by
    subst e
    exact absurd hi (not_lt.mpr (Fin.le_last j))
  obtain ⟨i', rfl⟩ := Fin.exists_castSucc_eq.mpr this
  rw [XSpace.col_castSucc]
  exact (XSpace.col_castSucc i' (ξ.1, 0)).symm

theorem XSpace.DependsBefore.lower {k : ℕ} {j : Fin k} {Δ : XSpace n (k + 1) → ℝ}
    (h : XSpace.DependsBefore j.castSucc Δ) : XSpace.DependsBefore j (XSpace.lower Δ) := by
  intro ξ ξ' hξ
  refine h _ _ fun i hi => ?_
  have : i ≠ Fin.last k := fun e => by
    subst e
    exact absurd hi (not_lt.mpr (Fin.le_last _))
  obtain ⟨i', rfl⟩ := Fin.exists_castSucc_eq.mpr this
  have hi' : i' < j := by simpa using hi
  exact (XSpace.col_castSucc i' (ξ, 0)).trans ((hξ i' hi').trans (XSpace.col_castSucc i' (ξ', 0)).symm)

theorem XSpace.measurable_lower {k : ℕ} {Δ : XSpace n (k + 1) → ℝ} (h : Measurable Δ) :
    Measurable (XSpace.lower Δ) :=
  h.comp (measurable_id.prodMk measurable_const)

/-- Peeling the last column. -/
theorem lintegral_xiLaw_succ {k : ℕ} {G : XSpace n (k + 1) → ENNReal} (hG : Measurable G) :
    ∫⁻ ξ, G ξ ∂(xiLaw n (k + 1)) = ∫⁻ ξ, ∫⁻ z, G (ξ, z) ∂(Programs.stdPi n) ∂(xiLaw n k) :=
  lintegral_prod _ hG.aemeasurable

/-- A function of the first k columns ignores the last one. -/
theorem lintegral_xiLaw_fst {k : ℕ} {H : XSpace n k → ENNReal} (hH : Measurable H) :
    ∫⁻ ξ, H ξ.1 ∂(xiLaw n (k + 1)) = ∫⁻ ξ, H ξ ∂(xiLaw n k) := by
  refine (lintegral_xiLaw_succ (G := fun ξ => H ξ.1) (hH.comp measurable_fst)).trans ?_
  simp

theorem XSpace.measurable_col_apply {k : ℕ} (j : Fin k) (i : Fin n) :
    Measurable fun ξ : XSpace n k => XSpace.col j ξ i :=
  (measurable_pi_apply i).comp (XSpace.measurable_col j)

/-- E Δ_j² ms(Ξ_j) = E Δ_j² for Δ_j a measurable function of the columns before j (Ξ_j is independent of
    them and E ms(Ξ_j) = 1). -/
theorem lintegral_sq_mul_ms (hn : 0 < n) :
    ∀ (k : ℕ) (j : Fin k) (Δ : XSpace n k → ℝ), Measurable Δ → XSpace.DependsBefore j Δ →
      ∫⁻ ξ, ENNReal.ofReal (Δ ξ ^ 2 * Ops.meanSquare n (XSpace.col j ξ)) ∂(xiLaw n k)
        = ∫⁻ ξ, ENNReal.ofReal (Δ ξ ^ 2) ∂(xiLaw n k)
  | 0, j, _, _, _ => j.elim0
  | k + 1, j, Δ, hΔ, hdep => by
    have hD := XSpace.measurable_lower hΔ
    have hms : Measurable fun z : Fin n → ℝ => ENNReal.ofReal (Ops.meanSquare n z) :=
      ENNReal.measurable_ofReal.comp measurable_meanSquare
    have hΔeq : ∀ (ξ : XSpace n k) (z : Fin n → ℝ), Δ (ξ, z) = XSpace.lower Δ ξ :=
      fun ξ z => hdep.eq_lower (ξ, z)
    have hrhs : ∫⁻ ξ, ENNReal.ofReal (Δ ξ ^ 2) ∂(xiLaw n (k + 1))
        = ∫⁻ ξ, ENNReal.ofReal (XSpace.lower Δ ξ ^ 2) ∂(xiLaw n k) := by
      rw [← lintegral_xiLaw_fst (H := fun ξ => ENNReal.ofReal (XSpace.lower Δ ξ ^ 2))
        (ENNReal.measurable_ofReal.comp (hD.pow_const 2))]
      exact lintegral_congr fun ξ => by rw [hdep.eq_lower ξ]
    rw [hrhs]
    induction j using Fin.lastCases with
    | last =>
      have h1 : ∫⁻ z, ENNReal.ofReal (Ops.meanSquare n z) ∂(Programs.stdPi n) = 1 := by
        have := lintegral_ms_affine hn 0 1
        simpa [Ops.meanSquare_eq] using this
      have hc : ∀ (ξ : XSpace n k) (z : Fin n → ℝ), XSpace.col (Fin.last k) (ξ, z) = z :=
        fun ξ z => XSpace.col_last k (ξ, z)
      have hG : Measurable fun ξ : XSpace n (k + 1) =>
          ENNReal.ofReal (Δ ξ ^ 2 * Ops.meanSquare n (XSpace.col (Fin.last k) ξ)) := by
        have : XSpace.col (n := n) (Fin.last k) = fun ξ => ξ.2 := funext (XSpace.col_last k)
        rw [this]
        exact ENNReal.measurable_ofReal.comp
          ((hΔ.pow_const 2).mul (measurable_meanSquare.comp measurable_snd))
      rw [lintegral_xiLaw_succ hG]
      refine lintegral_congr fun ξ => ?_
      simp only [hΔeq, hc, ENNReal.ofReal_mul (sq_nonneg _)]
      rw [lintegral_const_mul _ hms, h1, mul_one]
    | cast j =>
      have hc : ∀ (ξ : XSpace n k) (z : Fin n → ℝ), XSpace.col j.castSucc (ξ, z) = XSpace.col j ξ :=
        fun ξ z => XSpace.col_castSucc j (ξ, z)
      have hG : Measurable fun ξ : XSpace n (k + 1) =>
          ENNReal.ofReal (Δ ξ ^ 2 * Ops.meanSquare n (XSpace.col j.castSucc ξ)) := by
        have : XSpace.col (n := n) j.castSucc = fun ξ => XSpace.col j ξ.1 :=
          funext (XSpace.col_castSucc j)
        rw [this]
        exact ENNReal.measurable_ofReal.comp ((hΔ.pow_const 2).mul
          (measurable_meanSquare.comp ((XSpace.measurable_col j).comp measurable_fst)))
      rw [lintegral_xiLaw_succ hG]
      simp only [hΔeq, hc, lintegral_const, measure_univ, mul_one]
      exact lintegral_sq_mul_ms hn k j _ hD hdep.lower

/-- **Martingale orthogonality**: for Δ_j measurable functions of the columns before j,
    E ms(Σ_j a_j Δ_j Ξ_j) = Σ_j a_j² E Δ_j² (the cross terms vanish given the past). -/
theorem lintegral_ms_mix (hn : 0 < n) :
    ∀ (k : ℕ) (a : Fin k → ℝ) (Δ : Fin k → XSpace n k → ℝ), (∀ j, Measurable (Δ j)) →
      (∀ j, XSpace.DependsBefore j (Δ j)) →
      ∫⁻ ξ, ENNReal.ofReal (Ops.meanSquare n fun i => ∑ j, a j * Δ j ξ * XSpace.col j ξ i) ∂(xiLaw n k)
        = ∑ j, ENNReal.ofReal (a j ^ 2) * ∫⁻ ξ, ENNReal.ofReal (Δ j ξ ^ 2) ∂(xiLaw n k)
  | 0, a, Δ, _, _ => by simp [Ops.meanSquare_eq]
  | k + 1, a, Δ, hΔ, hdep => by
    set D : Fin (k + 1) → XSpace n k → ℝ := fun j => XSpace.lower (Δ j) with hDdef
    have hD : ∀ j, Measurable (D j) := fun j => XSpace.measurable_lower (hΔ j)
    have hΔeq : ∀ (j : Fin (k + 1)) (ξ : XSpace n k) (z : Fin n → ℝ), Δ j (ξ, z) = D j ξ :=
      fun j ξ z => (hdep j).eq_lower (ξ, z)
    have hc : ∀ (j : Fin k) (ξ : XSpace n k) (z : Fin n → ℝ),
        XSpace.col j.castSucc (ξ, z) = XSpace.col j ξ := fun j ξ z => XSpace.col_castSucc j (ξ, z)
    have hcl : ∀ (ξ : XSpace n k) (z : Fin n → ℝ), XSpace.col (Fin.last k) (ξ, z) = z :=
      fun ξ z => XSpace.col_last k (ξ, z)
    set S : XSpace n k → Fin n → ℝ := fun ξ i => ∑ j : Fin k, a j.castSucc * D j.castSucc ξ * XSpace.col j ξ i
      with hS
    set c : XSpace n k → ℝ := fun ξ => a (Fin.last k) * D (Fin.last k) ξ with hcdef
    have hvec : ∀ (ξ : XSpace n k) (z : Fin n → ℝ) (i : Fin n),
        ∑ j, a j * Δ j (ξ, z) * XSpace.col j (ξ, z) i = S ξ i + c ξ * z i := by
      intro ξ z i
      rw [Fin.sum_univ_castSucc]
      simp only [hΔeq, hc, hcl, hS, hcdef]
    have hSm : Measurable fun ξ => Ops.meanSquare n (S ξ) := by
      refine measurable_meanSquare.comp (measurable_pi_iff.mpr fun i => ?_)
      exact Finset.measurable_sum _ fun j _ =>
        (measurable_const.mul (hD _)).mul (XSpace.measurable_col_apply j i)
    have hcm : Measurable c := measurable_const.mul (hD _)
    have hG : Measurable fun ξ : XSpace n (k + 1) => ENNReal.ofReal
        (Ops.meanSquare n fun i => ∑ j, a j * Δ j ξ * XSpace.col j ξ i) := by
      refine ENNReal.measurable_ofReal.comp (measurable_meanSquare.comp (measurable_pi_iff.mpr fun i => ?_))
      exact Finset.measurable_sum _ fun j _ =>
        (measurable_const.mul (hΔ j)).mul (XSpace.measurable_col_apply j i)
    rw [lintegral_xiLaw_succ hG]
    simp only [hvec]
    have hint : ∀ j : Fin (k + 1), ∫⁻ ξ, ENNReal.ofReal (Δ j ξ ^ 2) ∂(xiLaw n (k + 1))
        = ∫⁻ ξ, ENNReal.ofReal (D j ξ ^ 2) ∂(xiLaw n k) := fun j => by
      rw [← lintegral_xiLaw_fst (H := fun ξ => ENNReal.ofReal (D j ξ ^ 2))
        (ENNReal.measurable_ofReal.comp ((hD j).pow_const 2))]
      exact lintegral_congr fun ξ => by rw [(hdep j).eq_lower ξ]
    simp only [hint]
    rw [lintegral_congr fun ξ => lintegral_ms_affine hn (S ξ) (c ξ), Fin.sum_univ_castSucc]
    simp only [ENNReal.ofReal_add (meanSquare_nonneg _) (sq_nonneg _)]
    have hSm' : Measurable fun ξ => ENNReal.ofReal (Ops.meanSquare n (S ξ)) :=
      ENNReal.measurable_ofReal.comp hSm
    rw [lintegral_add_left hSm']
    have ih := lintegral_ms_mix hn k (fun j => a j.castSucc) (fun j => D j.castSucc)
      (fun j => hD _) (fun j => (hdep j.castSucc).lower)
    rw [show (∫⁻ ξ, ENNReal.ofReal (Ops.meanSquare n (S ξ)) ∂(xiLaw n k)) = _ from ih]
    congr 1
    simp only [hcdef, mul_pow, ENNReal.ofReal_mul (sq_nonneg _)]
    exact lintegral_const_mul _ (ENNReal.measurable_ofReal.comp ((hD _).pow_const 2))

end TensorEngine.Rates
