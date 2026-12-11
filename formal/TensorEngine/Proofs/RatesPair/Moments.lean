/- Moments of absolute linear forms t(z) = Σ_c α_c |z_c| (α ≥ 0) of a standard Gaussian z ∈ ℝ^K:
   integrability of t^p, E t ≤ Σα, E t² ≤ (Σα)², E t⁴ ≤ 3 (Σα)⁴, E t_α t_β ≤ (Σα)(Σβ). Used with α_c = the
   column sums Σ_a |M_ac| of a matrix, since ‖M z‖₁ ≤ Σ_c (Σ_a |M_ac|) |z_c|. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.RatesPair.Row

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.RatesPair

variable {K : ℕ}

/-- ‖y‖₁ = Σ_a |y_a|. -/
def l1 (y : Fin K → ℝ) : ℝ := ∑ a, |y a|

/-- The absolute linear form Σ_c α_c |z_c|. -/
def tz (α : Fin K → ℝ) (z : Fin K → ℝ) : ℝ := ∑ c, α c * |z c|

/-- The column sums Σ_a |M_ac|. -/
def colsum (M : Mat K) (c : Fin K) : ℝ := ∑ a, |M a c|

/-- The entrywise ℓ¹ norm Σ_ac |M_ac|. -/
def l1sum (M : Mat K) : ℝ := ∑ a, ∑ c, |M a c|

lemma l1_nonneg (y : Fin K → ℝ) : 0 ≤ l1 y := Finset.sum_nonneg fun _ _ => abs_nonneg _

lemma l1_zero : l1 (0 : Fin K → ℝ) = 0 := by simp [l1]

lemma l1_add_le (y y' : Fin K → ℝ) : l1 (y + y') ≤ l1 y + l1 y' := by
  unfold l1
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun a _ => abs_add_le _ _

lemma l1_sub_le (y y' : Fin K → ℝ) : l1 y ≤ l1 y' + l1 (y - y') := by
  have := l1_add_le y' (y - y')
  simpa using this

lemma colsum_nonneg (M : Mat K) (c : Fin K) : 0 ≤ colsum M c := Finset.sum_nonneg fun _ _ => abs_nonneg _

lemma l1sum_eq (M : Mat K) : l1sum M = ∑ c, colsum M c := by
  unfold l1sum colsum
  rw [Finset.sum_comm]

lemma l1sum_nonneg (M : Mat K) : 0 ≤ l1sum M := by
  rw [l1sum_eq]
  exact Finset.sum_nonneg fun c _ => colsum_nonneg M c

lemma tz_nonneg {α : Fin K → ℝ} (hα : ∀ c, 0 ≤ α c) (z : Fin K → ℝ) : 0 ≤ tz α z :=
  Finset.sum_nonneg fun c _ => mul_nonneg (hα c) (abs_nonneg _)

lemma l1_mulVec_le (M : Mat K) (z : Fin K → ℝ) : l1 (Matrix.mulVec M z) ≤ tz (colsum M) z := by
  unfold l1 tz colsum
  simp only [Matrix.mulVec, dotProduct]
  calc ∑ a, |∑ c, M a c * z c| ≤ ∑ a, ∑ c, |M a c| * |z c| := by
        refine Finset.sum_le_sum fun a _ => ?_
        refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
        exact Finset.sum_le_sum fun c _ => by rw [abs_mul]
    _ = ∑ c, (∑ a, |M a c|) * |z c| := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun c _ => by rw [Finset.sum_mul]

/-- (Σ|M_ac|)² ≤ K² Σ M_ac². -/
lemma l1sum_sq_le (M : Mat K) : l1sum M ^ 2 ≤ K ^ 2 * fro2 M := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K × Fin K)) (fun _ => (1 : ℝ))
    (fun p => |M p.1 p.2|)
  simp only [l1sum, fro2, Fintype.sum_prod_type, one_mul, one_pow, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_one, sq_abs] at h ⊢
  calc (∑ a, ∑ c, |M a c|) ^ 2 ≤ (K : ℝ) * K * ∑ a, ∑ c, M a c ^ 2 := by
        simpa [Finset.sum_const, nsmul_eq_mul, mul_assoc] using h
    _ = K ^ 2 * ∑ a, ∑ c, M a c ^ 2 := by ring

lemma l1sum_le (M : Mat K) : l1sum M ≤ K * Real.sqrt (fro2 M) := by
  have h := l1sum_sq_le M
  have h0 := l1sum_nonneg M
  calc l1sum M = Real.sqrt (l1sum M ^ 2) := (Real.sqrt_sq h0).symm
    _ ≤ Real.sqrt (K ^ 2 * fro2 M) := Real.sqrt_le_sqrt h
    _ = K * Real.sqrt (fro2 M) := by
        rw [Real.sqrt_mul (by positivity), Real.sqrt_sq (Nat.cast_nonneg K)]

/-! ### One coordinate of the standard Gaussian -/

lemma integral_coord_comp (g : ℝ → ℝ) (hg : Measurable g) (c : Fin K) :
    ∫ z, g (z c) ∂(stdK K) = ∫ x, g x ∂(gaussianReal 0 1) := by
  have h := integral_map (μ := stdK K) (φ := fun z : Fin K → ℝ => z c) (f := g)
    (measurable_pi_apply c).aemeasurable hg.aestronglyMeasurable
  rw [show (stdK K).map (fun z => z c) = gaussianReal 0 1 from
    (measurePreserving_eval (fun _ : Fin K => gaussianReal 0 1) c).map_eq] at h
  exact h.symm

lemma integrable_coord_comp {g : ℝ → ℝ} (hint : Integrable g (gaussianReal 0 1)) (c : Fin K) :
    Integrable (fun z : Fin K → ℝ => g (z c)) (stdK K) :=
  (measurePreserving_eval (fun _ : Fin K => gaussianReal 0 1) c).integrable_comp_of_integrable hint

lemma integrable_abs_pow_coord (p : ℕ) (c : Fin K) :
    Integrable (fun z : Fin K → ℝ => |z c| ^ p) (stdK K) :=
  integrable_coord_comp (g := fun x => |x| ^ p) (Limits.integrable_abs_pow_gaussian p 1) c

lemma integral_abs_sq_coord (c : Fin K) : ∫ z, |z c| ^ 2 ∂(stdK K) = 1 := by
  rw [integral_coord_comp (fun x => |x| ^ 2) (by fun_prop) c]
  simp only [sq_abs]
  rw [integral_sq_gaussianReal_zero]
  simp

lemma integral_abs_four_coord (c : Fin K) : ∫ z, |z c| ^ 4 ∂(stdK K) = 3 := by
  rw [integral_coord_comp (fun x => |x| ^ 4) (by fun_prop) c]
  have : ∀ x : ℝ, |x| ^ 4 = x ^ 4 := fun x => Even.pow_abs ⟨2, rfl⟩ x
  simp_rw [this]
  rw [Limits.integral_pow_four_gaussianReal]
  simp

/-! ### Weighted power mean -/

lemma lin_pow_le (α u : Fin K → ℝ) (hα : ∀ c, 0 ≤ α c) (hu : ∀ c, 0 ≤ u c) (p : ℕ) (hp : 1 ≤ p) :
    (∑ c, α c * u c) ^ p ≤ (∑ c, α c) ^ (p - 1) * ∑ c, α c * u c ^ p := by
  set S := ∑ c, α c with hS
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun c _ => hα c
  rcases hS0.lt_or_eq with hpos | hzero
  · set w : Fin K → ℝ := fun c => α c / S with hw
    have hw0 : ∀ c ∈ Finset.univ, 0 ≤ w c := fun c _ => div_nonneg (hα c) hpos.le
    have hw1 : ∑ c, w c = 1 := by
      simp only [hw, ← Finset.sum_div]
      exact div_self hpos.ne'
    have h := Real.pow_arith_mean_le_arith_mean_pow Finset.univ w u hw0 hw1 (fun c _ => hu c) p
    have e1 : ∑ c, α c * u c = S * ∑ c, w c * u c := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => ?_
      simp only [hw]
      field_simp
    have e2 : ∑ c, α c * u c ^ p = S * ∑ c, w c * u c ^ p := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => ?_
      simp only [hw]
      field_simp
    rw [e1, e2, mul_pow]
    have : S ^ p = S ^ (p - 1) * S := by
      rw [← pow_succ]
      congr 1
      omega
    rw [this, mul_assoc]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h hS0) (by positivity)
  · have hz : ∀ c, α c = 0 := by
      intro c
      have := (Finset.sum_eq_zero_iff_of_nonneg (fun c _ => hα c)).mp hzero.symm c (Finset.mem_univ c)
      exact this
    simp only [hz, zero_mul, Finset.sum_const_zero, mul_zero]
    rw [zero_pow (by omega)]

/-! ### Moments of t = Σ α_c |z_c| -/

section moments

variable {α : Fin K → ℝ}

lemma measurable_tz (α : Fin K → ℝ) : Measurable (tz α) := by
  unfold tz
  fun_prop

lemma integrable_tz_pow (hα : ∀ c, 0 ≤ α c) (p : ℕ) (hp : 1 ≤ p) :
    Integrable (fun z => tz α z ^ p) (stdK K) := by
  have hb : Integrable (fun z : Fin K → ℝ => (∑ c, α c) ^ (p - 1) * ∑ c, α c * |z c| ^ p) (stdK K) :=
    (integrable_finsetSum _ fun c _ => (integrable_abs_pow_coord p c).const_mul (α c)).const_mul _
  refine Integrable.mono' hb ((measurable_tz α).pow_const p).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (tz_nonneg hα z) p)]
  exact lin_pow_le α (fun c => |z c|) hα (fun c => abs_nonneg _) p hp

lemma integral_tz_pow_le (hα : ∀ c, 0 ≤ α c) (p : ℕ) (hp : 1 ≤ p) (m : ℝ)
    (hm : ∀ c, ∫ z, |z c| ^ p ∂(stdK K) = m) :
    ∫ z, tz α z ^ p ∂(stdK K) ≤ (∑ c, α c) ^ p * m := by
  have hb : Integrable (fun z : Fin K → ℝ => (∑ c, α c) ^ (p - 1) * ∑ c, α c * |z c| ^ p) (stdK K) :=
    (integrable_finsetSum _ fun c _ => (integrable_abs_pow_coord p c).const_mul (α c)).const_mul _
  calc ∫ z, tz α z ^ p ∂(stdK K)
      ≤ ∫ z, (∑ c, α c) ^ (p - 1) * ∑ c, α c * |z c| ^ p ∂(stdK K) :=
        integral_mono (integrable_tz_pow hα p hp) hb fun z =>
          lin_pow_le α (fun c => |z c|) hα (fun c => abs_nonneg _) p hp
    _ = (∑ c, α c) ^ (p - 1) * ∑ c, α c * m := by
        rw [integral_const_mul, integral_finsetSum _ fun c _ =>
          (integrable_abs_pow_coord p c).const_mul (α c)]
        congr 1
        refine Finset.sum_congr rfl fun c _ => ?_
        rw [integral_const_mul, hm c]
    _ = (∑ c, α c) ^ p * m := by
        rw [← Finset.sum_mul]
        have : (∑ c, α c) ^ p = (∑ c, α c) ^ (p - 1) * ∑ c, α c := by
          rw [← pow_succ]
          congr 1
          omega
        rw [this]
        ring

lemma integral_tz_sq_le (hα : ∀ c, 0 ≤ α c) : ∫ z, tz α z ^ 2 ∂(stdK K) ≤ (∑ c, α c) ^ 2 := by
  have := integral_tz_pow_le hα 2 (by norm_num) 1 integral_abs_sq_coord
  simpa using this

lemma integral_tz_four_le (hα : ∀ c, 0 ≤ α c) : ∫ z, tz α z ^ 4 ∂(stdK K) ≤ 3 * (∑ c, α c) ^ 4 := by
  have := integral_tz_pow_le hα 4 (by norm_num) 3 integral_abs_four_coord
  linarith

lemma integral_tz_le (hα : ∀ c, 0 ≤ α c) : ∫ z, tz α z ∂(stdK K) ≤ ∑ c, α c := by
  set S := ∑ c, α c with hS
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun c _ => hα c
  have hi1 : Integrable (fun z => tz α z) (stdK K) := by
    simpa using integrable_tz_pow hα 1 le_rfl
  rcases hS0.lt_or_eq with hpos | hzero
  · -- t ≤ (S + t²/S)/2
    have hb : Integrable (fun z => (S + tz α z ^ 2 / S) / 2) (stdK K) :=
      ((integrable_const S).add ((integrable_tz_pow hα 2 (by norm_num)).div_const S)).div_const 2
    calc ∫ z, tz α z ∂(stdK K) ≤ ∫ z, (S + tz α z ^ 2 / S) / 2 ∂(stdK K) := by
          refine integral_mono hi1 hb fun z => ?_
          have : 0 ≤ (tz α z - S) ^ 2 / S := by positivity
          have e : (S + tz α z ^ 2 / S) / 2 - tz α z = (tz α z - S) ^ 2 / S / 2 := by
            field_simp
            ring
          linarith
      _ ≤ (S + S ^ 2 / S) / 2 := by
          rw [integral_div, integral_add (integrable_const S) ((integrable_tz_pow hα 2 (by norm_num)).div_const S),
            integral_div, integral_const]
          simp only [probReal_univ, smul_eq_mul, one_mul]
          have := integral_tz_sq_le hα
          have : (∫ z, tz α z ^ 2 ∂(stdK K)) / S ≤ S ^ 2 / S := div_le_div_of_nonneg_right this hS0
          linarith
      _ = S := by field_simp; ring
  · have hz : ∀ c, α c = 0 := fun c =>
      (Finset.sum_eq_zero_iff_of_nonneg (fun c _ => hα c)).mp hzero.symm c (Finset.mem_univ c)
    simp [tz, hz, ← hzero]

lemma integrable_tz_mul {β : Fin K → ℝ} (hα : ∀ c, 0 ≤ α c) (hβ : ∀ c, 0 ≤ β c) :
    Integrable (fun z => tz α z * tz β z) (stdK K) := by
  have iα := integrable_tz_pow hα 2 (by norm_num)
  have iβ := integrable_tz_pow hβ 2 (by norm_num)
  refine Integrable.mono' ((iα.add iβ).div_const 2)
    (((measurable_tz α).mul (measurable_tz β)).aestronglyMeasurable) (Filter.Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (tz_nonneg hα z) (tz_nonneg hβ z))]
  simp only [Pi.add_apply]
  nlinarith [sq_nonneg (tz α z - tz β z)]

lemma integral_tz_mul_le {β : Fin K → ℝ} (hα : ∀ c, 0 ≤ α c) (hβ : ∀ c, 0 ≤ β c) :
    ∫ z, tz α z * tz β z ∂(stdK K) ≤ (∑ c, α c) * ∑ c, β c := by
  set Sα := ∑ c, α c
  set Sβ := ∑ c, β c
  have hSα : 0 ≤ Sα := Finset.sum_nonneg fun c _ => hα c
  have hSβ : 0 ≤ Sβ := Finset.sum_nonneg fun c _ => hβ c
  have h2α := integral_tz_sq_le hα
  have h2β := integral_tz_sq_le hβ
  have iα := integrable_tz_pow hα 2 (by norm_num)
  have iβ := integrable_tz_pow hβ 2 (by norm_num)
  have iαβ := integrable_tz_mul hα hβ
  rcases hSα.lt_or_eq with hpa | hza
  · rcases hSβ.lt_or_eq with hpb | hzb
    · set r := Sβ / Sα with hr
      have hr0 : 0 < r := div_pos hpb hpa
      have hb : Integrable (fun z => (r * tz α z ^ 2 + tz β z ^ 2 / r) / 2) (stdK K) :=
        ((iα.const_mul r).add (iβ.div_const r)).div_const 2
      calc ∫ z, tz α z * tz β z ∂(stdK K) ≤ ∫ z, (r * tz α z ^ 2 + tz β z ^ 2 / r) / 2 ∂(stdK K) := by
            refine integral_mono iαβ hb fun z => ?_
            have : 0 ≤ (r * tz α z - tz β z) ^ 2 / r := by positivity
            have e : (r * tz α z ^ 2 + tz β z ^ 2 / r) / 2 - tz α z * tz β z
                = (r * tz α z - tz β z) ^ 2 / r / 2 := by
              field_simp
              ring
            linarith
        _ ≤ (r * Sα ^ 2 + Sβ ^ 2 / r) / 2 := by
            rw [integral_div, integral_add (iα.const_mul r) (iβ.div_const r), integral_const_mul,
              integral_div]
            have h1 : r * ∫ z, tz α z ^ 2 ∂(stdK K) ≤ r * Sα ^ 2 := mul_le_mul_of_nonneg_left h2α hr0.le
            have h2 : (∫ z, tz β z ^ 2 ∂(stdK K)) / r ≤ Sβ ^ 2 / r :=
              div_le_div_of_nonneg_right h2β hr0.le
            linarith
        _ = Sα * Sβ := by
            rw [hr]
            field_simp
            ring
    · have hz : ∀ c, β c = 0 := fun c =>
        (Finset.sum_eq_zero_iff_of_nonneg (fun c _ => hβ c)).mp hzb.symm c (Finset.mem_univ c)
      simp [tz, hz, ← hzb]
  · have hz : ∀ c, α c = 0 := fun c =>
      (Finset.sum_eq_zero_iff_of_nonneg (fun c _ => hα c)).mp hza.symm c (Finset.mem_univ c)
    simp [tz, hz, ← hza]

end moments

end TensorEngine.RatesPair
