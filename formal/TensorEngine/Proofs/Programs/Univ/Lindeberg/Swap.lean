/- Lindeberg replacement (task 41), step 5: swapping one coordinate of the weighted sum. For independent entries
   with the laws ν₁, ν₂ (equal except at coordinate j, where the first two moments agree) and a C³ test function
   ψ on ℝ^B with ‖D³ψ‖ ≤ C (1 + ‖u‖)^p, E ψ(Σ_i w_i X_i) changes by at most
   (C / 6) (E₁ + E₂)[|x|³ (1 + |x|)^p] ‖X_j‖³ 2^p (K + 1) (1 + Σ_i ‖X_i‖²)^p, K = `momentConst B p c`. -/
import TensorEngine.Proofs.Programs.Univ.Laws
import TensorEngine.Proofs.Programs.Univ.Lindeberg.One
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Moment
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Split

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ

variable {n B : ℕ}

lemma wsum_update_zero (X : Fin n → Fin B → ℝ) (w : Fin n → ℝ) (j : Fin n) :
    wsum X (Function.update w j 0) = wsum (Function.update X j 0) w := by
  funext b
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : i = j
  · subst h
    simp
  · simp [h]

lemma wsum_update (X : Fin n → Fin B → ℝ) (w : Fin n → ℝ) (j : Fin n) (x : ℝ) :
    wsum X (Function.update w j x) = wsum X (Function.update w j 0) + x • X j := by
  funext b
  have e : ∀ y : ℝ, ∑ i, Function.update w j y i * X i b
      = y * X j b + ∑ i ∈ Finset.univ.erase j, w i * X i b := fun y => by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
    simp only [Function.update_self]
    congr 1
    exact Finset.sum_congr rfl fun i hi => by simp [Finset.ne_of_mem_erase hi]
  simp only [wsum, Pi.add_apply, Pi.smul_apply, smul_eq_mul, e]
  ring

lemma hasSubgaussianMGF_dirac_zero (c : NNReal) : HasSubgaussianMGF id c (Measure.dirac (0 : ℝ)) :=
  ⟨fun t => integrable_dirac (by simp), fun t => by
    simp only [mgf, id, integral_dirac, mul_zero, Real.exp_zero]
    exact Real.one_le_exp (by positivity)⟩

lemma hasSubgaussianMGF_update_dirac {ν : Fin n → Measure ℝ} {c : NNReal} (hν : ∀ i, HasSubgaussianMGF id c (ν i))
    (j : Fin n) (i : Fin n) : HasSubgaussianMGF id c (Function.update ν j (Measure.dirac 0) i) := by
  by_cases h : i = j
  · subst h
    simpa using hasSubgaussianMGF_dirac_zero c
  · simpa [h] using hν i

lemma integrable_comp_wsum {ν : Fin n → Measure ℝ} [∀ i, IsProbabilityMeasure (ν i)] {c : NNReal}
    (hν : ∀ i, HasSubgaussianMGF id c (ν i)) {ψ : (Fin B → ℝ) → ℝ} (hψ : Continuous ψ) {A : ℝ} {q : ℕ}
    (hA : ∀ u, |ψ u| ≤ A * (1 + ‖u‖) ^ q) (X : Fin n → Fin B → ℝ) :
    Integrable (fun w => ψ (wsum X w)) (Measure.pi ν) := by
  refine ((moment_wsum hν q X).1.const_mul A).mono' (hψ.comp (continuous_wsum X)).aestronglyMeasurable
    (ae_of_all _ fun w => ?_)
  simpa [Real.norm_eq_abs] using hA (wsum X w)

lemma integrable_tailWeight {κ : Measure ℝ} [IsProbabilityMeasure κ] (h : SubG κ) (p : ℕ) :
    Integrable (tailWeight p) κ := by
  have := ((h.integrable_abs_pow 3).add (h.integrable_abs_pow (p + 3))).const_mul (2 ^ p)
  refine this.mono' ?_ (ae_of_all _ fun x => ?_)
  · unfold tailWeight
    fun_prop
  · have hx := abs_nonneg x
    have h1 : (1 + |x|) ^ p ≤ 2 ^ p * (1 + |x| ^ p) := by
      refine (add_pow_le zero_le_one hx p).trans ?_
      have : (2 : ℝ) ^ (p - 1) ≤ 2 ^ p := pow_le_pow_right₀ (by norm_num) (Nat.sub_le p 1)
      simp only [one_pow]
      gcongr
    rw [Real.norm_eq_abs, abs_of_nonneg (by unfold tailWeight; positivity)]
    unfold tailWeight
    calc |x| ^ 3 * (1 + |x|) ^ p ≤ |x| ^ 3 * (2 ^ p * (1 + |x| ^ p)) := by gcongr
      _ = 2 ^ p * (|x| ^ 3 + |x| ^ (p + 3)) := by ring

lemma integrable_id_of_subG {κ : Measure ℝ} [IsProbabilityMeasure κ] (h : SubG κ) :
    Integrable (fun x : ℝ => x) κ := by
  have h1 : Integrable (fun x : ℝ => ‖x‖) κ := by simpa using h.integrable_abs_pow 1
  exact (integrable_norm_iff aestronglyMeasurable_id).1 h1

lemma integrable_sq_of_subG {κ : Measure ℝ} [IsProbabilityMeasure κ] (h : SubG κ) :
    Integrable (fun x : ℝ => x ^ 2) κ := by
  simpa [sq_abs] using h.integrable_abs_pow 2

lemma norm_le_one_add_sum (X : Fin n → Fin B → ℝ) (j : Fin n) : ‖X j‖ ≤ 1 + ∑ i, ‖X i‖ ^ 2 := by
  have := Finset.single_le_sum (f := fun i => ‖X i‖ ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ j)
  nlinarith [norm_nonneg (X j), sq_nonneg (‖X j‖ - 1)]

lemma sum_sq_update_le (X : Fin n → Fin B → ℝ) (j : Fin n) :
    ∑ i, ‖Function.update X j 0 i‖ ^ 2 ≤ ∑ i, ‖X i‖ ^ 2 := by
  refine Finset.sum_le_sum fun i _ => ?_
  by_cases h : i = j
  · subst h
    simp
  · simp [h]

/-- **One-coordinate swap of the weighted sum.** -/
theorem swap_coord {ψ : (Fin B → ℝ) → ℝ} (hψ : ContDiff ℝ 3 ψ) {C : ℝ} {p : ℕ}
    (hC : ∀ u, ‖iteratedFDeriv ℝ 3 ψ u‖ ≤ C * (1 + ‖u‖) ^ p) {c : NNReal} {ν₁ ν₂ : Fin n → Measure ℝ}
    [∀ i, IsProbabilityMeasure (ν₁ i)] [∀ i, IsProbabilityMeasure (ν₂ i)]
    (h₁ : ∀ i, HasSubgaussianMGF id c (ν₁ i)) (h₂ : ∀ i, HasSubgaussianMGF id c (ν₂ i))
    (j : Fin n) (hrest : ∀ i, i ≠ j → ν₁ i = ν₂ i)
    (hmean : ∫ x, x ∂ν₁ j = ∫ x, x ∂ν₂ j) (hvar : ∫ x, x ^ 2 ∂ν₁ j = ∫ x, x ^ 2 ∂ν₂ j)
    (X : Fin n → Fin B → ℝ) :
    |∫ w, ψ (wsum X w) ∂Measure.pi ν₁ - ∫ w, ψ (wsum X w) ∂Measure.pi ν₂|
      ≤ C / 6 * (∫ x, tailWeight p x ∂ν₁ j + ∫ x, tailWeight p x ∂ν₂ j) * ‖X j‖ ^ 3
        * (2 ^ p * (momentConst B p c + 1)) * (1 + ∑ i, ‖X i‖ ^ 2) ^ p := by
  classical
  obtain ⟨A, hA⟩ := poly_growth hψ hC
  have hC0 := nonneg_of_deriv_bound hC
  set a := X j with ha
  set S := ∑ i, ‖X i‖ ^ 2 with hS
  set v := 1 + S with hv
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hv1 : 1 ≤ v := by linarith
  have hρ : restLaw ν₂ j = restLaw ν₁ j := by
    unfold restLaw
    congr 1
    funext i
    by_cases h : i = j
    · subst h
      simp
    · simp [h, hrest i h]
  obtain ⟨hI₁, he₁⟩ := split_coord ν₁ j (g := fun w => ψ (wsum X w)) (hψ.continuous.comp (continuous_wsum X))
    (integrable_comp_wsum h₁ hψ.continuous hA X)
  obtain ⟨hI₂, he₂⟩ := split_coord ν₂ j (g := fun w => ψ (wsum X w)) (hψ.continuous.comp (continuous_wsum X))
    (integrable_comp_wsum h₂ hψ.continuous hA X)
  rw [hρ] at hI₂ he₂
  rw [he₁, he₂, ← integral_sub hI₁ hI₂]
  set X' := Function.update X j 0 with hX'
  have hν'c : ∀ i, HasSubgaussianMGF id c (Function.update ν₁ j (Measure.dirac 0) i) :=
    hasSubgaussianMGF_update_dirac h₁ j
  obtain ⟨hmomint', hmom⟩ := moment_wsum hν'c p X'
  have hmomint : Integrable (fun w => (1 + ‖wsum X' w‖) ^ p) (restLaw ν₁ j) := hmomint'
  have hmom' : ∫ w, (1 + ‖wsum X' w‖) ^ p ∂restLaw ν₁ j ≤ momentConst B p c * v ^ p := by
    refine hmom.trans ?_
    have hK : 0 ≤ momentConst B p c := by unfold momentConst; positivity
    have := sum_sq_update_le X j
    gcongr
    linarith
  set T₁ := ∫ x, tailWeight p x ∂ν₁ j
  set T₂ := ∫ x, tailWeight p x ∂ν₂ j
  have hT₁ : 0 ≤ T₁ := integral_nonneg fun x => by unfold tailWeight; positivity
  have hT₂ : 0 ≤ T₂ := integral_nonneg fun x => by unfold tailWeight; positivity
  set coeff := C / 6 * (T₁ + T₂) * ‖a‖ ^ 3 * 2 ^ p with hcoeff
  have hcoeff0 : 0 ≤ coeff := by positivity
  have hpoint : ∀ w, |(∫ x, ψ (wsum X (Function.update w j x)) ∂ν₁ j)
      - ∫ x, ψ (wsum X (Function.update w j x)) ∂ν₂ j| ≤ coeff * ((1 + ‖wsum X' w‖) ^ p + v ^ p) := by
    intro w
    set y := wsum X' w with hy
    have hf : ContDiff ℝ 3 (fun t : ℝ => ψ (y + t • a)) :=
      hψ.comp (contDiff_const.add (contDiff_id.smul contDiff_const))
    have hswap := swap_one hf (ray_third_bound hψ hC y a) (μ := ν₁ j) (ν := ν₂ j)
      (integrable_id_of_subG ⟨c, h₁ j⟩) (integrable_sq_of_subG ⟨c, h₁ j⟩) (integrable_tailWeight ⟨c, h₁ j⟩ p)
      (integrable_id_of_subG ⟨c, h₂ j⟩) (integrable_sq_of_subG ⟨c, h₂ j⟩) (integrable_tailWeight ⟨c, h₂ j⟩ p)
      hmean hvar
    have hrw : ∀ x, ψ (wsum X (Function.update w j x)) = ψ (y + x • a) := fun x => by
      rw [wsum_update, wsum_update_zero]
    simp only [hrw]
    refine hswap.trans ?_
    have hpow : (1 + ‖y‖ + ‖a‖) ^ p ≤ 2 ^ p * ((1 + ‖y‖) ^ p + v ^ p) := by
      have hya : 1 + ‖y‖ + ‖a‖ ≤ (1 + ‖y‖) + v := by linarith [norm_le_one_add_sum X j]
      calc (1 + ‖y‖ + ‖a‖) ^ p ≤ ((1 + ‖y‖) + v) ^ p := pow_le_pow_left₀ (by positivity) hya p
        _ ≤ 2 ^ (p - 1) * ((1 + ‖y‖) ^ p + v ^ p) := add_pow_le (by positivity) (by linarith) p
        _ ≤ 2 ^ p * ((1 + ‖y‖) ^ p + v ^ p) :=
          mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by norm_num) (Nat.sub_le p 1)) (by positivity)
    calc C * ‖a‖ ^ 3 * (1 + ‖y‖ + ‖a‖) ^ p / 6 * (T₁ + T₂)
        = (C / 6 * (T₁ + T₂) * ‖a‖ ^ 3) * (1 + ‖y‖ + ‖a‖) ^ p := by ring
      _ ≤ (C / 6 * (T₁ + T₂) * ‖a‖ ^ 3) * (2 ^ p * ((1 + ‖y‖) ^ p + v ^ p)) := by gcongr
      _ = coeff * ((1 + ‖y‖) ^ p + v ^ p) := by rw [hcoeff]; ring
  have hGint : Integrable (fun w => coeff * ((1 + ‖wsum X' w‖) ^ p + v ^ p)) (restLaw ν₁ j) :=
    (hmomint.add (integrable_const _)).const_mul coeff
  refine (abs_integral_le_integral_abs).trans ((integral_mono_of_nonneg (ae_of_all _ fun w => abs_nonneg _)
    hGint (ae_of_all _ hpoint)).trans ?_)
  rw [integral_const_mul, integral_add hmomint (integrable_const _), integral_const]
  simp only [probReal_univ, one_smul]
  calc coeff * (∫ w, (1 + ‖wsum X' w‖) ^ p ∂restLaw ν₁ j + v ^ p)
      ≤ coeff * (momentConst B p c * v ^ p + v ^ p) := by gcongr
    _ = _ := by rw [hcoeff]; ring
