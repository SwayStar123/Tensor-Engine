/- The Adam step moves by O(r) in L² along the shift, free of e (`claims/adam_sde_limit.py`, D4 upper bound):
   u(r) − u(0) = r/(q_r + e) + m₀ (q₀ − q_r)/((q_r + e)(q₀ + e)) with |q₀ − q_r| ≤ |r|, so
   (u(r) − u(0))² ≤ r² (2/V_r + 2 m₀²/(V_r V₀)) ≤ r² (2/V_r + (2/3) m₀⁶ + (2/3)/V_r³ + (2/3)/V₀³) (AM–GM), and
   E(u(r) − u(0))² ≤ r² (2K₁ + 10 + (4/3) K₃). -/
import TensorEngine.Proofs.AdamSde.Moments
import TensorEngine.Proofs.AdamSde.ResponseUniform
import TensorEngine.Proofs.AdamSdeLimit.Lipschitz
import TensorEngine.Proofs.AdamSdeLimit.Slope

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSdeLimit

open AdamSde

variable {n : ℕ}

/-- Pathwise e-free bound on the squared increment, when both denominators are positive. -/
lemma sq_upd_shift_sub_le {a c : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (ha : ∑ l, a l = 1) (hc0 : ∀ l, 0 ≤ c l)
    (hc : ∑ l, c l = 1) {e : ℝ} (he : 0 < e) (y : Fin n → ℝ) (r : ℝ) (h0 : 0 < ∑ l, c l * y l ^ 2)
    (hr : 0 < ∑ l, c l * (r + y l) ^ 2) :
    (upd a c e (fun l => r + y l) - upd a c e y) ^ 2 ≤
      r ^ 2 * (2 * (1 / (∑ l, c l * (r + y l) ^ 2)) + 2 / 3 * ∑ l, a l * y l ^ 6 +
        2 / 3 * (1 / (∑ l, c l * (r + y l) ^ 2) ^ 3) + 2 / 3 * (1 / (∑ l, c l * y l ^ 2) ^ 3)) := by
  set m := ∑ l, a l * y l
  set Vr := ∑ l, c l * (r + y l) ^ 2
  set V0 := ∑ l, c l * y l ^ 2
  set qr := Real.sqrt Vr
  set q0 := Real.sqrt V0
  have hqr : 0 < qr := Real.sqrt_pos.2 hr
  have hq0 : 0 < q0 := Real.sqrt_pos.2 h0
  have hm : ∑ l, a l * (r + y l) = m + r := by
    simp only [add_comm r]
    exact sum_a_shift ha y r
  have h1 : qr ≤ q0 + |r| := sqrt_shift_le hc0 hc y r
  have h2 : q0 ≤ qr + |r| := by
    have := sqrt_shift_le hc0 hc (fun l => r + y l) (-r)
    simp only [neg_add_cancel_left, abs_neg] at this
    exact this
  have hd : |q0 - qr| ≤ |r| := abs_sub_le_iff.2 ⟨by linarith, by linarith⟩
  have hsplit : upd a c e (fun l => r + y l) - upd a c e y =
      r / (qr + e) + m * (q0 - qr) / ((qr + e) * (q0 + e)) := by
    unfold upd
    rw [hm]
    field_simp
    ring
  -- |Δ| ≤ |r| (1/qr + |m|/(qr q0))
  have hΔ : |upd a c e (fun l => r + y l) - upd a c e y| ≤ |r| * (1 / qr + |m| / (qr * q0)) := by
    rw [hsplit]
    refine (abs_add_le _ _).trans ?_
    have e1 : |r / (qr + e)| ≤ |r| / qr := by
      rw [abs_div, abs_of_pos (by positivity : 0 < qr + e)]
      exact div_le_div_of_nonneg_left (abs_nonneg r) hqr (by linarith)
    have e2 : |m * (q0 - qr) / ((qr + e) * (q0 + e))| ≤ |m| * |r| / (qr * q0) := by
      rw [abs_div, abs_mul, abs_of_pos (by positivity : 0 < (qr + e) * (q0 + e))]
      exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left hd (abs_nonneg m)) (by positivity)
        (mul_le_mul (by linarith) (by linarith) hq0.le (by linarith))
    calc |r / (qr + e)| + |m * (q0 - qr) / ((qr + e) * (q0 + e))| ≤ |r| / qr + |m| * |r| / (qr * q0) :=
          add_le_add e1 e2
      _ = |r| * (1 / qr + |m| / (qr * q0)) := by ring
  set ur := 1 / Vr
  set u0 := 1 / V0
  have hur : 0 < ur := by positivity
  have hu0 : 0 < u0 := by positivity
  have hqr2 : qr ^ 2 = Vr := Real.sq_sqrt hr.le
  have hq02 : q0 ^ 2 = V0 := Real.sq_sqrt h0.le
  -- Δ² ≤ r² (2 ur + 2 m² ur u0)
  have hsq : (upd a c e (fun l => r + y l) - upd a c e y) ^ 2 ≤ r ^ 2 * (2 * ur + 2 * (m ^ 2 * (ur * u0))) := by
    have hb := pow_le_pow_left₀ (abs_nonneg _) hΔ 2
    rw [sq_abs, mul_pow, sq_abs] at hb
    refine hb.trans (mul_le_mul_of_nonneg_left ?_ (sq_nonneg r))
    have hx : (1 / qr + |m| / (qr * q0)) ^ 2 ≤ 2 * (1 / qr) ^ 2 + 2 * (|m| / (qr * q0)) ^ 2 := by
      nlinarith [sq_nonneg (1 / qr - |m| / (qr * q0))]
    have e1 : (1 / qr) ^ 2 = ur := by simp only [ur]; rw [← hqr2]; field_simp
    have e2 : (|m| / (qr * q0)) ^ 2 = m ^ 2 * (ur * u0) := by
      simp only [ur, u0]
      rw [← hqr2, ← hq02, div_pow, sq_abs]
      field_simp
    linarith
  -- 2 ur u0 ≤ ur² + u0², and m² u² ≤ m⁶/3 + 2u³/3
  have hm6 : m ^ 6 ≤ ∑ l, a l * y l ^ 6 := by
    have h6 : ∀ x : ℝ, |x| ^ 6 = x ^ 6 := fun x => by
      rw [show (6 : ℕ) = 2 * 3 by norm_num, pow_mul, sq_abs, ← pow_mul]
    simpa only [h6] using pow_mix_le ha0 ha y 6
  have hA : ∀ u : ℝ, 0 ≤ u → 3 * (m ^ 2 * u ^ 2) ≤ m ^ 6 + 2 * u ^ 3 := fun u hu => by
    have := amgm3 (sq_nonneg m) hu
    calc 3 * (m ^ 2 * u ^ 2) = 3 * m ^ 2 * u ^ 2 := by ring
      _ ≤ (m ^ 2) ^ 3 + 2 * u ^ 3 := this
      _ = m ^ 6 + 2 * u ^ 3 := by ring
  have hkey : 2 * (m ^ 2 * (ur * u0)) ≤ 2 / 3 * m ^ 6 + 2 / 3 * ur ^ 3 + 2 / 3 * u0 ^ 3 := by
    have := hA ur hur.le
    have := hA u0 hu0.le
    nlinarith [mul_nonneg (sq_nonneg m) (sq_nonneg (ur - u0))]
  have hu3 : ∀ V : ℝ, (1 / V) ^ 3 = 1 / V ^ 3 := fun V => by rw [div_pow, one_pow]
  refine hsq.trans (mul_le_mul_of_nonneg_left ?_ (sq_nonneg r))
  rw [← hu3 Vr, ← hu3 V0]
  nlinarith

/-- E(u(r) − u(0))² ≤ r² (2K₁ + 10 + (4/3) K₃) for |r| ≤ 1, every e > 0. -/
lemma integral_sq_upd_shift_sub_le {a c : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (ha : ∑ l, a l = 1)
    (hc0 : ∀ l, 0 ≤ c l) (hc : ∑ l, c l = 1) {e : ℝ} (he : 0 < e) {K1 K3 : ℝ} (h1 : NegMomentLine c 1 K1)
    (h3 : NegMomentLine c 3 K3) {r : ℝ} (hr : |r| ≤ 1) :
    Integrable (fun x : Fin n → ℝ => (upd a c e (fun l => r + x l) - upd a c e x) ^ 2) (γ n) ∧
      ∫ x, (upd a c e (fun l => r + x l) - upd a c e x) ^ 2 ∂γ n ≤ r ^ 2 * (2 * K1 + 10 + 4 / 3 * K3) := by
  obtain ⟨l, hl⟩ : ∃ l, 0 < c l := by
    by_contra h
    push Not at h
    have : ∑ l, c l ≤ 0 := Finset.sum_nonpos fun l _ => h l
    linarith
  have hnull : ∀ s : ℝ, ∀ᵐ x ∂γ n, 0 < ∑ j, c j * (s + x j) ^ 2 := fun s => by
    have : ∀ᵐ x ∂γ n, x l ≠ -s := by
      have := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
      rw [ae_iff]
      simp only [ne_eq, not_not]
      exact Measure.pi_eval_preimage_null (μ := fun _ : Fin n => gaussianReal 0 1) (i := l) (s := {-s})
        (measure_singleton (-s))
    filter_upwards [this] with x hx
    have h0 : s + x l ≠ 0 := fun h0 => hx (by linarith)
    have hpos : 0 < c l * (s + x l) ^ 2 := mul_pos hl (by positivity)
    exact lt_of_lt_of_le hpos (Finset.single_le_sum (f := fun j => c j * (s + x j) ^ 2)
      (fun j _ => mul_nonneg (hc0 j) (sq_nonneg _)) (Finset.mem_univ l))
  set W : ℝ → ℕ → (Fin n → ℝ) → ℝ := fun s p x => 1 / (∑ j, c j * (s + x j) ^ 2) ^ p
  set G : (Fin n → ℝ) → ℝ := fun x =>
    r ^ 2 * (2 * W r 1 x + 2 / 3 * ∑ j, a j * x j ^ 6 + 2 / 3 * W r 3 x + 2 / 3 * W 0 3 x)
  have h6 : ∀ j, Integrable (fun x : Fin n → ℝ => x j ^ 6) (γ n) := fun j => integrable_coord_pow j 6
  have hG : Integrable G (γ n) :=
    ((((((h1 r hr).1.const_mul 2).add ((integrable_finsetSum _ fun j _ => (h6 j).const_mul (a j)).const_mul _)).add
      ((h3 r hr).1.const_mul _)).add ((h3 0 (by simp)).1.const_mul _))).const_mul _
  have hpt : ∀ᵐ x ∂γ n, (upd a c e (fun l => r + x l) - upd a c e x) ^ 2 ≤ G x := by
    filter_upwards [hnull 0, hnull r] with x hx0 hxr
    simp only [zero_add] at hx0
    have := sq_upd_shift_sub_le ha0 ha hc0 hc he x r hx0 hxr
    simpa only [G, W, zero_add, pow_one] using this
  have hmeas : Measurable fun x : Fin n → ℝ => (upd a c e (fun l => r + x l) - upd a c e x) ^ 2 :=
    (((measurable_upd a c e).comp (by fun_prop)).sub (measurable_upd a c e)).pow_const 2
  have hint : Integrable (fun x : Fin n → ℝ => (upd a c e (fun l => r + x l) - upd a c e x) ^ 2) (γ n) :=
    hG.mono' hmeas.aestronglyMeasurable (hpt.mono fun x hx => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact hx)
  refine ⟨hint, (integral_mono_ae hint hG hpt).trans ?_⟩
  have hx6 : ∀ j, ∫ x, x j ^ 6 ∂γ n = 15 := fun j =>
    (integral_coord j (by fun_prop : Measurable fun y : ℝ => y ^ 6)).trans moments.2.1
  have hs6 : ∫ x, ∑ j, a j * x j ^ 6 ∂γ n = 15 := by
    rw [integral_finsetSum _ fun j _ => (h6 j).const_mul (a j)]
    simp_rw [integral_const_mul, hx6, ← Finset.sum_mul, ha, one_mul]
  have hW03 : ∫ x, W 0 3 x ∂γ n ≤ K3 := by simpa [W] using (h3 0 (by simp)).2
  simp only [G]
  rw [integral_const_mul, integral_add (f := fun x => 2 * W r 1 x + 2 / 3 * ∑ j, a j * x j ^ 6 + 2 / 3 * W r 3 x)
      (g := fun x => 2 / 3 * W 0 3 x)
      ((((h1 r hr).1.const_mul 2).add ((integrable_finsetSum _ fun j _ => (h6 j).const_mul (a j)).const_mul _)).add
        ((h3 r hr).1.const_mul _)) ((h3 0 (by simp)).1.const_mul _),
    integral_add (f := fun x => 2 * W r 1 x + 2 / 3 * ∑ j, a j * x j ^ 6) (g := fun x => 2 / 3 * W r 3 x)
      (((h1 r hr).1.const_mul 2).add ((integrable_finsetSum _ fun j _ => (h6 j).const_mul (a j)).const_mul _))
      ((h3 r hr).1.const_mul _),
    integral_add (f := fun x => 2 * W r 1 x) (g := fun x => 2 / 3 * ∑ j, a j * x j ^ 6)
      ((h1 r hr).1.const_mul 2) ((integrable_finsetSum _ fun j _ => (h6 j).const_mul (a j)).const_mul _)]
  simp only [integral_const_mul, hs6]
  have := (h1 r hr).2
  have := (h3 r hr).2
  refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg r)
  simp only [W, pow_one] at *
  linarith

end TensorEngine.AdamSdeLimit
