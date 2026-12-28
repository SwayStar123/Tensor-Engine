/- Controlled Gaussian smoothing (gap G5a, for `netsor_controlled_master_rate`).

   For |f(u, y)| ≤ A e^{B_f(‖u‖ + |y|)^β} (0 < β < 2), ‖v(u)‖ ≤ V‖u‖, ‖a‖ ≤ B and s ∈ [0, S]:
   |f(u, ⟪a, v(u)⟫ + sx)| ≤ A e^{D‖u‖^β} e^{E|x|^β} with D = B_f c_β (1 + BV)^β, E = B_f c_β S^β, c_β = 2^{max(β−1, 0)}
   (`abs_ctrl_integrand_le`). Hence the order-r moment envelope H_f (6.11)–(6.12) (`ctrl_moment_le`), the bound (6.16)
   (`abs_smoothK_ctrl_le`) and, for s, s' ∈ [s₀, S], the Lipschitz envelope (6.13)–(6.14) (`abs_smoothK_ctrl_sub_le`,
   from `abs_gauss_affine_sub_le`). -/
import TensorEngine.Proofs.Programs.Measurable.Controlled
import TensorEngine.Proofs.Programs.Measurable.Smoothing
import TensorEngine.Proofs.Programs.Measurable.Subquad

open MeasureTheory ProbabilityTheory Real Filter Set
open scoped RealInnerProductSpace NNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- c_β = 2^{max(β−1, 0)}. -/
def cBeta (β : ℝ) : ℝ := 2 ^ max (β - 1) 0

lemma cBeta_nonneg (β : ℝ) : 0 ≤ cBeta β := rpow_nonneg zero_le_two _

/-- (x + y)^β ≤ c_β(x^β + y^β) for x, y, β ≥ 0. -/
lemma add_rpow_le_cBeta {x y β : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hβ : 0 ≤ β) :
    (x + y) ^ β ≤ cBeta β * (x ^ β + y ^ β) := by
  rcases le_total β 1 with h1 | h1
  · rw [cBeta, max_eq_right (by linarith), rpow_zero, one_mul]
    exact rpow_add_le_add_rpow hx hy hβ h1
  · rw [cBeta, max_eq_left (by linarith)]
    lift x to ℝ≥0 using hx
    lift y to ℝ≥0 using hy
    exact_mod_cast NNReal.rpow_add_le_mul_rpow_add_rpow x y h1

/-- A linear growth bound on the argument preserves the subquadratic exponent. -/
theorem Controlled.comp_growth {a b : ℕ} {f : (Fin b → ℝ) → ℝ} {r : (Fin a → ℝ) → Fin b → ℝ}
    (hf : Controlled f) {C : ℝ} (hC : 0 ≤ C)
    (hr : ∀ u, ‖r u‖ ≤ C * (1 + ‖u‖)) :
    Controlled (fun u => f (r u)) := by
  obtain ⟨β, h0, h2, hbound⟩ := hf.exists_bound
  obtain ⟨A, B, hA, hB, hb⟩ := hbound β le_rfl
  let D := B * C ^ β * cBeta β
  refine ⟨A * Real.exp D, D, β, h0, h2, fun u => ?_⟩
  have hp : ‖r u‖ ^ β ≤ C ^ β * (cBeta β * (1 + ‖u‖ ^ β)) := by
    calc
      ‖r u‖ ^ β ≤ (C * (1 + ‖u‖)) ^ β := Real.rpow_le_rpow (norm_nonneg _) (hr u) h0.le
      _ = C ^ β * (1 + ‖u‖) ^ β := Real.mul_rpow hC (by positivity)
      _ ≤ _ := mul_le_mul_of_nonneg_left
        (by simpa only [Real.one_rpow] using
          add_rpow_le_cBeta zero_le_one (norm_nonneg u) h0.le)
        (Real.rpow_nonneg hC β)
  calc
    |f (r u)| ≤ A * Real.exp (B * ‖r u‖ ^ β) := hb _
    _ ≤ A * Real.exp (D + D * ‖u‖ ^ β) := by
      apply mul_le_mul_of_nonneg_left _ hA
      apply Real.exp_le_exp.2
      apply (mul_le_mul_of_nonneg_left hp hB).trans_eq
      dsimp [D]
      ring
    _ = A * Real.exp D * Real.exp (D * ‖u‖ ^ β) := by
      rw [Real.exp_add]
      ring

variable {U H : Type*} [NormedAddCommGroup U] [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  {f : U → ℝ → ℝ} {v : U → H} {A Bf β B S V : ℝ}

/-- |f(u, ⟪a, v(u)⟫ + sx)| ≤ A e^{D‖u‖^β} e^{E|x|^β} (the pointwise form of (6.10)). -/
lemma abs_ctrl_integrand_le (hf : ∀ u y, |f u y| ≤ A * exp (Bf * (‖u‖ + |y|) ^ β)) (hBf : 0 ≤ Bf)
    (hβ : 0 ≤ β) (hV : 0 ≤ V) (hv : ∀ u, ‖v u‖ ≤ V * ‖u‖) {a : H} (ha : ‖a‖ ≤ B) {s : ℝ} (hs0 : 0 ≤ s) (hsS : s ≤ S)
    (u : U) (x : ℝ) :
    |f u (⟪a, v u⟫ + s * x)| ≤
      A * exp (Bf * cBeta β * (1 + B * V) ^ β * ‖u‖ ^ β) * exp (Bf * cBeta β * S ^ β * |x| ^ β) := by
  have hA : 0 ≤ A := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (hf u 0)) (exp_pos _)
  have hB : 0 ≤ B := (norm_nonneg _).trans ha
  have hS : 0 ≤ S := hs0.trans hsS
  have hy : ‖u‖ + |⟪a, v u⟫ + s * x| ≤ (1 + B * V) * ‖u‖ + S * |x| := by
    have h1 : |⟪a, v u⟫| ≤ B * V * ‖u‖ := by
      rw [mul_assoc]
      exact (abs_real_inner_le_norm _ _).trans (mul_le_mul ha (hv u) (norm_nonneg _) hB)
    have h2 : |s * x| ≤ S * |x| := by
      rw [abs_mul, abs_of_nonneg hs0]
      exact mul_le_mul_of_nonneg_right hsS (abs_nonneg x)
    linarith [abs_add_le ⟪a, v u⟫ (s * x)]
  have hpow : (‖u‖ + |⟪a, v u⟫ + s * x|) ^ β ≤
      cBeta β * ((1 + B * V) ^ β * ‖u‖ ^ β + S ^ β * |x| ^ β) := by
    rw [← mul_rpow (by positivity) (norm_nonneg u), ← mul_rpow hS (abs_nonneg x)]
    exact (rpow_le_rpow (by positivity) hy hβ).trans (add_rpow_le_cBeta (by positivity) (by positivity) hβ)
  refine (hf u _).trans ?_
  rw [mul_assoc, ← exp_add]
  gcongr
  nlinarith [mul_le_mul_of_nonneg_left hpow hBf]

variable {a : H} {s : ℝ}

/-- Smoothed moment at order r: E|f(u, ⟪a, v(u)⟫ + sN)|^r ≤ H_f(u) = A^r e^{rD‖u‖^β} M₀(rE, β). -/
theorem ctrl_moment_le (hf : ∀ u y, |f u y| ≤ A * exp (Bf * (‖u‖ + |y|) ^ β)) (hBf : 0 ≤ Bf)
    (hβ0 : 0 < β) (hβ2 : β < 2) (hV : 0 ≤ V) (hv : ∀ u, ‖v u‖ ≤ V * ‖u‖) (ha : ‖a‖ ≤ B) (hs0 : 0 ≤ s)
    (hsS : s ≤ S) (r : ℕ) (u : U) :
    ∫ x, |f u (⟪a, v u⟫ + s * x)| ^ r ∂gaussianReal 0 1 ≤
      A ^ r * exp (r * (Bf * cBeta β * (1 + B * V) ^ β) * ‖u‖ ^ β) *
        subquadM 0 (r * (Bf * cBeta β * S ^ β)) β := by
  have hE : 0 ≤ r * (Bf * cBeta β * S ^ β) :=
    mul_nonneg (Nat.cast_nonneg r) (mul_nonneg (mul_nonneg hBf (cBeta_nonneg β)) (rpow_nonneg (hs0.trans hsS) _))
  have hpt : ∀ x, |f u (⟪a, v u⟫ + s * x)| ^ r ≤ A ^ r * exp (r * (Bf * cBeta β * (1 + B * V) ^ β) * ‖u‖ ^ β) *
      (|x| ^ 0 * exp (r * (Bf * cBeta β * S ^ β) * |x| ^ β)) := fun x => by
    refine (pow_le_pow_left₀ (abs_nonneg _) (abs_ctrl_integrand_le hf hBf hβ0.le hV hv ha hs0 hsS u x) r).trans_eq ?_
    rw [mul_pow, mul_pow, ← exp_nat_mul, ← exp_nat_mul, pow_zero, one_mul]
    ring_nf
  refine (integral_mono_of_nonneg (Eventually.of_forall fun _ => by positivity)
    ((integrable_subquad 0 hE hβ0 hβ2).const_mul _) (Eventually.of_forall hpt)).trans_eq ?_
  rw [integral_const_mul, subquadM]

/-- Smoothed kernel bound: |K_f(a, s; u)| ≤ A e^{D‖u‖^β} M₀(E, β). -/
theorem abs_smoothK_ctrl_le (hf : ∀ u y, |f u y| ≤ A * exp (Bf * (‖u‖ + |y|) ^ β)) (hBf : 0 ≤ Bf)
    (hβ0 : 0 < β) (hβ2 : β < 2) (hV : 0 ≤ V) (hv : ∀ u, ‖v u‖ ≤ V * ‖u‖) (ha : ‖a‖ ≤ B) (hs0 : 0 ≤ s)
    (hsS : s ≤ S) (u : U) :
    |smoothK f v a s u| ≤ A * exp (Bf * cBeta β * (1 + B * V) ^ β * ‖u‖ ^ β) * subquadM 0 (Bf * cBeta β * S ^ β) β := by
  have hE : 0 ≤ Bf * cBeta β * S ^ β :=
    mul_nonneg (mul_nonneg hBf (cBeta_nonneg β)) (rpow_nonneg (hs0.trans hsS) _)
  refine abs_integral_le_integral_abs.trans ((integral_mono_of_nonneg
    (Eventually.of_forall fun _ => abs_nonneg _) ((integrable_subquad 0 hE hβ0 hβ2).const_mul
      (A * exp (Bf * cBeta β * (1 + B * V) ^ β * ‖u‖ ^ β)))
    (Eventually.of_forall fun x => (abs_ctrl_integrand_le hf hBf hβ0.le hV hv ha hs0 hsS u x).trans_eq
      (by simp))).trans_eq ?_)
  rw [integral_const_mul, subquadM]

/-- Smoothed kernel Lipschitz bound: |K_f(a, s; u) − K_f(a', s'; u)| ≤ L_f(u)(‖a − a'‖ + |s − s'|) with
    L_f(u) = A e^{D‖u‖^β}(V‖u‖M₁(E, β) + M₀(E, β) + M₂(E, β))/s₀. -/
theorem abs_smoothK_ctrl_sub_le (hf : ∀ u y, |f u y| ≤ A * exp (Bf * (‖u‖ + |y|) ^ β))
    (hfm : ∀ u, Measurable (f u)) (hBf : 0 ≤ Bf) (hβ0 : 0 < β) (hβ2 : β < 2) (hV : 0 ≤ V)
    (hv : ∀ u, ‖v u‖ ≤ V * ‖u‖) {a' : H}
    (ha : ‖a‖ ≤ B) (ha' : ‖a'‖ ≤ B) {s' s₀ : ℝ} (hs₀ : 0 < s₀) (hs : s₀ ≤ s) (hsS : s ≤ S) (hs' : s₀ ≤ s')
    (hs'S : s' ≤ S) (u : U) :
    |smoothK f v a s u - smoothK f v a' s' u| ≤
      A * exp (Bf * cBeta β * (1 + B * V) ^ β * ‖u‖ ^ β) * (V * ‖u‖ * subquadM 1 (Bf * cBeta β * S ^ β) β +
        subquadM 0 (Bf * cBeta β * S ^ β) β + subquadM 2 (Bf * cBeta β * S ^ β) β) / s₀ *
        (‖a - a'‖ + |s - s'|) := by
  set E := Bf * cBeta β * S ^ β
  set C := A * exp (Bf * cBeta β * (1 + B * V) ^ β * ‖u‖ ^ β)
  have hE : 0 ≤ E := mul_nonneg (mul_nonneg hBf (cBeta_nonneg β)) (rpow_nonneg (hs₀.le.trans (hs.trans hsS)) _)
  have hA : 0 ≤ A := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (hf u 0)) (exp_pos _)
  have hC : 0 ≤ C := mul_nonneg hA (exp_pos _).le
  have hMj : ∀ j, 0 ≤ subquadM j E β := fun j => integral_nonneg fun x => by positivity
  have hI : ∀ j, Integrable (fun x : ℝ => |x| ^ j * exp (E * |x| ^ β)) (gaussianReal 0 1) := fun j =>
    integrable_subquad j hE hβ0 hβ2
  have hball : ∀ t ∈ Icc (0 : ℝ) 1, ‖a' + t • (a - a')‖ ≤ B := fun t ht => by
    simpa using (convex_closedBall (0 : H) B).add_smul_sub_mem (by simpa using ha') (by simpa using ha) ht
  have hint : ∀ b : H, ‖b‖ ≤ B → ∀ σ, 0 ≤ σ → σ ≤ S →
      Integrable (fun x => f u (⟪b, v u⟫ + σ * x)) (gaussianReal 0 1) := fun b hb σ hσ0 hσS =>
    Integrable.mono' ((hI 0).const_mul C) ((hfm u).comp (by fun_prop)).aestronglyMeasurable
      (Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, pow_zero, one_mul]
        exact abs_ctrl_integrand_le hf hBf hβ0.le hV hv hb hσ0 hσS u x)
  set dm := ⟪a - a', v u⟫
  set ds := s - s'
  set M := C / s₀ * (|dm| * subquadM 1 E β + |ds| * (subquadM 2 E β + subquadM 0 E β))
  have hM0 : 0 ≤ M := mul_nonneg (div_nonneg hC hs₀.le) (by positivity [hMj 0, hMj 1, hMj 2])
  have e1 : ⟪a', v u⟫ + dm = ⟪a, v u⟫ := by
    simp only [dm, inner_sub_left]
    ring
  have e2 : s' + ds = s := by
    simp only [ds]
    ring
  have key := abs_gauss_affine_sub_le (hfm u) (m := ⟪a', v u⟫) (dm := dm) (M := M) (hs₀.trans_le hs')
    (by
      rw [e2]
      exact hs₀.trans_le hs) hM0 (hint a' ha' s' (hs₀.trans_le hs').le hs'S)
    (by
      rw [e1, e2]
      exact hint a ha s (hs₀.trans_le hs).le hsS) fun t ht => by
      have hst0 : s₀ ≤ s' + t * ds := by nlinarith [ht.1, ht.2]
      have hstS : s' + t * ds ≤ S := by nlinarith [ht.1, ht.2]
      have hmt : ⟪a', v u⟫ + t * dm = ⟪a' + t • (a - a'), v u⟫ := by
        rw [inner_add_left, real_inner_smul_left]
      have hg : ∀ x, 0 ≤ C / s₀ * (|dm| * (|x| ^ 1 * exp (E * |x| ^ β)) +
          |ds| * (|x| ^ 2 * exp (E * |x| ^ β) + |x| ^ 0 * exp (E * |x| ^ β))) := fun x =>
        mul_nonneg (div_nonneg hC hs₀.le) (by positivity)
      have hpt : ∀ x, ‖f u (⟪a', v u⟫ + t * dm + (s' + t * ds) * x) *
          ((x * dm + (x ^ 2 - 1) * ds) / (s' + t * ds))‖ₑ ≤ ENNReal.ofReal (C / s₀ *
            (|dm| * (|x| ^ 1 * exp (E * |x| ^ β)) +
              |ds| * (|x| ^ 2 * exp (E * |x| ^ β) + |x| ^ 0 * exp (E * |x| ^ β)))) := fun x => by
        rw [← ofReal_norm, Real.norm_eq_abs, abs_mul, hmt]
        refine ENNReal.ofReal_le_ofReal ?_
        have hσ : 0 < s' + t * ds := hs₀.trans_le hst0
        have hsc : |(x * dm + (x ^ 2 - 1) * ds) / (s' + t * ds)| ≤ (|x| * |dm| + (|x| ^ 2 + 1) * |ds|) / s₀ := by
          rw [abs_div, abs_of_pos hσ]
          refine div_le_div₀ (by positivity) ?_ hs₀ hst0
          refine (abs_add_le _ _).trans ?_
          rw [abs_mul, abs_mul]
          gcongr
          exact (abs_sub _ _).trans (by rw [abs_pow, abs_one])
        calc _ ≤ C * exp (E * |x| ^ β) * ((|x| * |dm| + (|x| ^ 2 + 1) * |ds|) / s₀) :=
              mul_le_mul (abs_ctrl_integrand_le hf hBf hβ0.le hV hv (hball t ht) hσ.le hstS u x) hsc
                (abs_nonneg _) (by positivity)
          _ = _ := by ring
      have h20 : Integrable (fun x : ℝ => |x| ^ 2 * exp (E * |x| ^ β) + |x| ^ 0 * exp (E * |x| ^ β))
          (gaussianReal 0 1) := (hI 2).add (hI 0)
      have hIsum : Integrable (fun x => C / s₀ * (|dm| * (|x| ^ 1 * exp (E * |x| ^ β)) +
          |ds| * (|x| ^ 2 * exp (E * |x| ^ β) + |x| ^ 0 * exp (E * |x| ^ β)))) (gaussianReal 0 1) :=
        (((hI 1).const_mul _).add (h20.const_mul _)).const_mul _
      refine (lintegral_mono hpt).trans_eq ?_
      rw [← ofReal_integral_eq_lintegral_ofReal hIsum (Eventually.of_forall hg),
        integral_const_mul, integral_add ((hI 1).const_mul _) (h20.const_mul _),
        integral_const_mul, integral_const_mul, integral_add (hI 2) (hI 0)]
      rfl
  rw [e1, e2] at key
  refine key.trans ?_
  have hdm : |dm| ≤ ‖a - a'‖ * (V * ‖u‖) :=
    (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left (hv u) (norm_nonneg _))
  have hsum : |dm| * subquadM 1 E β + |ds| * (subquadM 2 E β + subquadM 0 E β) ≤
      (V * ‖u‖ * subquadM 1 E β + subquadM 0 E β + subquadM 2 E β) * (‖a - a'‖ + |ds|) := by
    nlinarith [mul_le_mul_of_nonneg_right hdm (hMj 1), mul_nonneg (hMj 0) (norm_nonneg (a - a')),
      mul_nonneg (hMj 2) (norm_nonneg (a - a')),
      mul_nonneg (mul_nonneg (mul_nonneg hV (norm_nonneg u)) (hMj 1)) (abs_nonneg ds)]
  calc M ≤ C / s₀ * ((V * ‖u‖ * subquadM 1 E β + subquadM 0 E β + subquadM 2 E β) * (‖a - a'‖ + |ds|)) :=
        mul_le_mul_of_nonneg_left hsum (div_nonneg hC hs₀.le)
    _ = _ := by ring

end TensorEngine.Programs.Measurable
