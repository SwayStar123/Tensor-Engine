/- The scalar shift lemma: for a weight ψ of Gaussian-times-polynomial type and G̃(y, ζ) whose ζ-differences and
   y-derivative ζ-differences are bounded by w times a polynomial,
   |∫ [G̃(y, y + a + Δ) − G̃(y, y + a)] ψ(y) dy| ≤ C w |Δ| (1 + |a| + |Δ|)^(p + r). The proof translates the integration
   variable by Δ (so ζ-differences become y-differences, controlled by the y-derivative) and applies the mean value
   theorem to G̃ and to ψ; for |Δ| > 1 the two terms are bounded separately. -/
import TensorEngine.Proofs.Gaussian.PolyGauss

open MeasureTheory

noncomputable section

namespace TensorEngine.ShiftLemma

/-- G̃ and its y-derivative G̃' have ζ-differences bounded by w (1 + |y| + |ζ| + |ζ'|)^p. -/
def PolyDiff (G G' : ℝ → ℝ → ℝ) (w : ℝ) (p : ℕ) : Prop :=
  (∀ y ζ ζ', |G y ζ - G y ζ'| ≤ w * (1 + |y| + |ζ| + |ζ'|) ^ p) ∧
  (∀ y ζ, HasDerivAt (fun y => G y ζ) (G' y ζ) y) ∧
  ∀ y ζ ζ', |G' y ζ - G' y ζ'| ≤ w * (1 + |y| + |ζ| + |ζ'|) ^ p

/-- ψ and its derivative ψ' are bounded by C (1 + |y|)^r exp(−b y²): a polynomial times a Gaussian
(for instance φ_q(y − m) times a polynomial, with b < 1/(2q)). -/
def GaussWeight (ψ ψ' : ℝ → ℝ) (C b : ℝ) (r : ℕ) : Prop :=
  (∀ y, HasDerivAt ψ (ψ' y) y) ∧
  ∀ y, |ψ y| ≤ C * ((1 + |y|) ^ r * Real.exp (-b * y ^ 2)) ∧ |ψ' y| ≤ C * ((1 + |y|) ^ r * Real.exp (-b * y ^ 2))

/-- (1 + |y|)^n exp(−c y²). -/
def phi (c : ℝ) (n : ℕ) (y : ℝ) : ℝ := (1 + |y|) ^ n * Real.exp (-c * y ^ 2)

/-- The constant e^b 6^(n+1) ∫ (1 + |y|)^n exp(−(b/2) y²) dy. -/
def shiftConst (b : ℝ) (n : ℕ) : ℝ := Real.exp b * 6 ^ (n + 1) * ∫ y, phi (b / 2) n y

lemma shiftConst_nonneg (b : ℝ) (n : ℕ) : 0 ≤ shiftConst b n := by
  have : 0 ≤ ∫ y : ℝ, phi (b / 2) n y := integral_nonneg fun y => by
    unfold phi
    positivity
  unfold shiftConst
  positivity

private lemma exp_shift_le {b : ℝ} (hb : 0 ≤ b) {s y : ℝ} (h : |s - y| ≤ 1) :
    Real.exp (-b * s ^ 2) ≤ Real.exp b * Real.exp (-(b / 2) * y ^ 2) := by
  rw [← Real.exp_add]
  refine Real.exp_le_exp.2 ?_
  have h1 : (s - y) ^ 2 ≤ 1 := by
    rw [← sq_abs]
    nlinarith [abs_nonneg (s - y)]
  have h2 : y ^ 2 ≤ 2 + 2 * s ^ 2 := by nlinarith [sq_nonneg (2 * s - y)]
  nlinarith [mul_nonneg hb (sub_nonneg.2 h2)]

/-- A Gaussian-polynomial bound at s transfers to any y within 1 of s. -/
private lemma weight_shift_le {f : ℝ → ℝ} {C b : ℝ} {r : ℕ} (hC : 0 ≤ C) (hb : 0 ≤ b)
    (hf : ∀ s, |f s| ≤ C * ((1 + |s|) ^ r * Real.exp (-b * s ^ 2))) {s y : ℝ} (h : |s - y| ≤ 1) :
    |f s| ≤ C * Real.exp b * 2 ^ r * ((1 + |y|) ^ r * Real.exp (-(b / 2) * y ^ 2)) := by
  have hs : 1 + |s| ≤ 2 * (1 + |y|) := by
    have := abs_sub_abs_le_abs_sub s y
    linarith [abs_nonneg y]
  calc |f s| ≤ C * ((1 + |s|) ^ r * Real.exp (-b * s ^ 2)) := hf s
    _ ≤ C * (((2 * (1 + |y|)) ^ r) * (Real.exp b * Real.exp (-(b / 2) * y ^ 2))) := by
        gcongr
        exact exp_shift_le hb h
    _ = _ := by
        rw [mul_pow]
        ring

private lemma mvt_abs {g g' : ℝ → ℝ} {u v M : ℝ} (hd : ∀ s ∈ Set.uIcc u v, HasDerivAt g (g' s) s)
    (hM : ∀ s ∈ Set.uIcc u v, |g' s| ≤ M) : |g v - g u| ≤ M * |v - u| := by
  simpa [Real.norm_eq_abs] using (convex_uIcc u v).norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun s hs => (hd s hs).hasDerivWithinAt) (fun s hs => by simpa using hM s hs) Set.left_mem_uIcc
    Set.right_mem_uIcc

private lemma abs_sub_le_of_mem_uIcc {y Δ s : ℝ} (hs : s ∈ Set.uIcc (y - Δ) y) : |s - y| ≤ |Δ| := by
  rw [Set.mem_uIcc] at hs
  rcases hs with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [abs_le] <;> constructor <;> cases abs_cases Δ <;> linarith

/-- The test with its value at the fixed point `a` subtracted. -/
private def shiftK (G : ℝ → ℝ → ℝ) (a y ζ : ℝ) : ℝ := G y ζ - G y a

section Shift

variable {G G' : ℝ → ℝ → ℝ} {w : ℝ} {p : ℕ} {ψ ψ' : ℝ → ℝ} {C b : ℝ} {r : ℕ}

private lemma nonneg_consts (hP : PolyDiff G G' w p) (hψ : GaussWeight ψ ψ' C b r) : 0 ≤ w ∧ 0 ≤ C :=
  ⟨by simpa using (abs_nonneg _).trans (hP.1 0 0 0), by simpa using (abs_nonneg _).trans (hψ.2 0).1⟩

/-- Each term of the shifted difference is dominated by a multiple of `phi`. -/
private lemma shiftK_term_le (hP : PolyDiff G G' w p) (hψ : GaussWeight ψ ψ' C b r) (hb : 0 < b) (a Δ c y : ℝ)
    (hc : |c| ≤ |a| + |Δ|) :
    |shiftK G a y (y + c) * ψ y| ≤ w * C * 2 ^ p * (1 + |a| + |Δ|) ^ p * phi (b / 2) (p + r) y := by
  obtain ⟨hw, hC⟩ := nonneg_consts hP hψ
  have hexp : Real.exp (-b * y ^ 2) ≤ Real.exp (-(b / 2) * y ^ 2) :=
    Real.exp_le_exp.2 (by nlinarith [sq_nonneg y])
  have h1 : 1 + |y| + |y + c| + |a| ≤ 2 * (1 + |y|) * (1 + |a| + |Δ|) := by
    nlinarith [abs_add_le y c, abs_nonneg y, abs_nonneg a, abs_nonneg Δ, mul_nonneg (abs_nonneg y) (abs_nonneg a),
      mul_nonneg (abs_nonneg y) (abs_nonneg Δ)]
  have h2 : |shiftK G a y (y + c)| ≤ w * (2 ^ p * (1 + |a| + |Δ|) ^ p * (1 + |y|) ^ p) := by
    refine (hP.1 y (y + c) a).trans (mul_le_mul_of_nonneg_left ?_ hw)
    calc (1 + |y| + |y + c| + |a|) ^ p ≤ (2 * (1 + |y|) * (1 + |a| + |Δ|)) ^ p :=
          pow_le_pow_left₀ (by positivity) h1 p
      _ = _ := by
        rw [mul_pow, mul_pow]
        ring
  have h3 : |ψ y| ≤ C * ((1 + |y|) ^ r * Real.exp (-(b / 2) * y ^ 2)) :=
    (hψ.2 y).1.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hexp (by positivity)) hC)
  rw [abs_mul]
  calc |shiftK G a y (y + c)| * |ψ y| ≤ (w * (2 ^ p * (1 + |a| + |Δ|) ^ p * (1 + |y|) ^ p)) *
        (C * ((1 + |y|) ^ r * Real.exp (-(b / 2) * y ^ 2))) :=
        mul_le_mul h2 h3 (abs_nonneg _) (by positivity)
    _ = _ := by
      unfold phi
      ring

private lemma shiftK_term_integrable (hG : Measurable (Function.uncurry G)) (hP : PolyDiff G G' w p)
    (hψ : GaussWeight ψ ψ' C b r) (hb : 0 < b) (a Δ c : ℝ) (hc : |c| ≤ |a| + |Δ|) :
    Integrable fun y => shiftK G a y (y + c) * ψ y := by
  have hψm : Measurable ψ := (continuous_iff_continuousAt.2 fun y => (hψ.1 y).continuousAt).measurable
  have hKm : Measurable fun y => shiftK G a y (y + c) :=
    (hG.comp (measurable_id.prodMk (measurable_id.add_const c))).sub (hG.comp (measurable_id.prodMk measurable_const))
  obtain ⟨hw, hC⟩ := nonneg_consts hP hψ
  exact Integrable.mono' ((integrable_poly_gauss (p + r) (half_pos hb)).const_mul
    (w * C * 2 ^ p * (1 + |a| + |Δ|) ^ p)) (hKm.mul hψm).aestronglyMeasurable
    (Filter.Eventually.of_forall fun y => by
      rw [Real.norm_eq_abs]
      exact shiftK_term_le hP hψ hb a Δ c y hc)

/-- A shift of at most 1 translates the integration variable and applies the mean value theorem. -/
private lemma shift_small (hG : Measurable (Function.uncurry G)) (hP : PolyDiff G G' w p)
    (hψ : GaussWeight ψ ψ' C b r) (hb : 0 < b) (a Δ : ℝ) (hΔ : |Δ| ≤ 1) :
    |∫ y, (shiftK G a y (y + (a + Δ)) * ψ y - shiftK G a y (y + a) * ψ y)| ≤
      shiftConst b (p + r) * C * w * |Δ| * (1 + |a| + |Δ|) ^ (p + r) := by
  obtain ⟨hw, hC⟩ := nonneg_consts hP hψ
  have hb2 : 0 < b / 2 := by positivity
  have hΦi : Integrable (phi (b / 2) (p + r)) := integrable_poly_gauss _ hb2
  have hΦ0 : ∀ y, 0 ≤ phi (b / 2) (p + r) y := fun y => by
    unfold phi
    positivity
  have hJ0 : 0 ≤ ∫ y, phi (b / 2) (p + r) y := integral_nonneg hΦ0
  have hS1 : 1 ≤ 1 + |a| + |Δ| := by linarith [abs_nonneg a, abs_nonneg Δ]
  have hψ1 := fun s => (hψ.2 s).1
  have hψ2 := fun s => (hψ.2 s).2
  set K := shiftK G a with hKdef
  have hK1 : ∀ y ζ, |K y ζ| ≤ w * (1 + |y| + |ζ| + |a|) ^ p := fun y ζ => hP.1 y ζ a
  have hc1 : |a + Δ| ≤ |a| + |Δ| := abs_add_le a Δ
  have hc2 : |a| ≤ |a| + |Δ| := by linarith [abs_nonneg Δ]
  have h6 : (2 : ℝ) ^ (p + r + 1) ≤ 6 ^ (p + r + 1) := pow_le_pow_left₀ (by norm_num) (by norm_num) _
  have hSp : (1 + |a| + |Δ|) ^ p ≤ (1 + |a| + |Δ|) ^ (p + r) := pow_le_pow_right₀ hS1 (Nat.le_add_right p r)
  have hc1' := shiftK_term_integrable hG hP hψ hb a Δ _ hc1
  have hc2' := shiftK_term_integrable hG hP hψ hb a Δ _ hc2
  have e : ∀ y : ℝ, y - Δ + (a + Δ) = y + a := fun y => by ring
  have hI1 : Integrable fun y => K (y - Δ) (y + a) * ψ (y - Δ) := by
    simpa only [e] using hc1'.comp_sub_right Δ
  have htr : ∫ y, K y (y + (a + Δ)) * ψ y = ∫ y, K (y - Δ) (y + a) * ψ (y - Δ) := by
    have := integral_sub_right_eq_self (μ := volume) (fun y => K y (y + (a + Δ)) * ψ y) Δ
    simp only [e] at this
    exact this.symm
  have hmain : ∀ y, ‖K (y - Δ) (y + a) * ψ (y - Δ) - K y (y + a) * ψ y‖ ≤
      |Δ| * (w * C * Real.exp b * 2 ^ (p + r + 1) * (1 + |a| + |Δ|) ^ p) * phi (b / 2) (p + r) y := by
    intro y
    have hnear : ∀ s ∈ Set.uIcc (y - Δ) y, |s - y| ≤ 1 := fun s hs =>
      (abs_sub_le_of_mem_uIcc hs).trans hΔ
    set Q := 2 ^ p * ((1 + |y|) ^ p * (1 + |a|) ^ p) with hQ
    have hQ0 : 0 ≤ Q := by positivity
    have hpoly : ∀ X : ℝ, 0 ≤ X → X ≤ 2 * ((1 + |y|) * (1 + |a|)) → w * X ^ p ≤ w * Q :=
      fun X hX0 hX => by
        refine mul_le_mul_of_nonneg_left ?_ hw
        calc X ^ p ≤ (2 * ((1 + |y|) * (1 + |a|))) ^ p := pow_le_pow_left₀ hX0 hX p
          _ = Q := by rw [hQ, mul_pow, mul_pow]
    have hya : |y + a| ≤ |y| + |a| := abs_add_le y a
    have hbs : ∀ s ∈ Set.uIcc (y - Δ) y, 1 + |s| + |y + a| + |a| ≤ 2 * ((1 + |y|) * (1 + |a|)) := by
      intro s hs
      have h1 := hnear s hs
      have h2 := abs_sub_abs_le_abs_sub s y
      nlinarith [mul_nonneg (abs_nonneg y) (abs_nonneg a), abs_nonneg y, abs_nonneg a]
    have hA : |K y (y + a) - K (y - Δ) (y + a)| ≤ w * Q * |Δ| := by
      have := mvt_abs (g := fun s => K s (y + a)) (g' := fun s => G' s (y + a) - G' s a) (u := y - Δ) (v := y)
        (M := w * Q) (fun s _ => (hP.2.1 s (y + a)).sub (hP.2.1 s a))
        (fun s hs => (hP.2.2 s (y + a) a).trans (hpoly _ (by positivity) (hbs s hs)))
      simpa using this
    have hKy : |K y (y + a)| ≤ w * Q := (hK1 y (y + a)).trans (hpoly _ (by positivity) (by
      nlinarith [mul_nonneg (abs_nonneg y) (abs_nonneg a), abs_nonneg y, abs_nonneg a]))
    have hΔ' : |y - Δ - y| ≤ 1 := by
      rw [show y - Δ - y = -Δ by ring, abs_neg]
      exact hΔ
    have hψu := weight_shift_le hC hb.le hψ1 hΔ'
    have hB : |ψ y - ψ (y - Δ)| ≤ C * Real.exp b * 2 ^ r * ((1 + |y|) ^ r * Real.exp (-(b / 2) * y ^ 2)) *
        |Δ| := by
      have := mvt_abs (g := ψ) (g' := ψ') (u := y - Δ) (v := y)
        (M := C * Real.exp b * 2 ^ r * ((1 + |y|) ^ r * Real.exp (-(b / 2) * y ^ 2)))
        (fun s _ => hψ.1 s) (fun s hs => weight_shift_le hC hb.le hψ2 (hnear s hs))
      simpa using this
    have hdec : K (y - Δ) (y + a) * ψ (y - Δ) - K y (y + a) * ψ y =
        (K (y - Δ) (y + a) - K y (y + a)) * ψ (y - Δ) + K y (y + a) * (ψ (y - Δ) - ψ y) := by ring
    rw [Real.norm_eq_abs, hdec]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_sub_comm (K (y - Δ) (y + a)), abs_sub_comm (ψ (y - Δ))]
    have hs1 : |K y (y + a) - K (y - Δ) (y + a)| * |ψ (y - Δ)| + |K y (y + a)| * |ψ y - ψ (y - Δ)| ≤
        2 * |Δ| * w * Q * (C * Real.exp b * 2 ^ r * ((1 + |y|) ^ r * Real.exp (-(b / 2) * y ^ 2))) := by
      calc _ ≤ w * Q * |Δ| * (C * Real.exp b * 2 ^ r * ((1 + |y|) ^ r * Real.exp (-(b / 2) * y ^ 2))) +
            w * Q * (C * Real.exp b * 2 ^ r * ((1 + |y|) ^ r * Real.exp (-(b / 2) * y ^ 2)) * |Δ|) :=
            add_le_add (mul_le_mul hA hψu (abs_nonneg _) (by positivity))
              (mul_le_mul hKy hB (abs_nonneg _) (by positivity))
        _ = _ := by ring
    have h1 : (1 + |a|) ^ p ≤ (1 + |a| + |Δ|) ^ p :=
      pow_le_pow_left₀ (by positivity) (by linarith [abs_nonneg Δ]) p
    have hnn : 0 ≤ |Δ| * (w * C * Real.exp b * 2 ^ (p + r + 1)) := by positivity
    calc _ ≤ _ := hs1
      _ = (|Δ| * (w * C * Real.exp b * 2 ^ (p + r + 1))) * (1 + |a|) ^ p * phi (b / 2) (p + r) y := by
          simp only [hQ, phi]
          ring
      _ ≤ (|Δ| * (w * C * Real.exp b * 2 ^ (p + r + 1))) * (1 + |a| + |Δ|) ^ p * phi (b / 2) (p + r) y :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1 hnn) (hΦ0 y)
      _ = _ := by ring
  rw [integral_sub hc1' hc2', htr, ← integral_sub hI1 hc2']
  have h := norm_integral_le_of_norm_le
    (hΦi.const_mul (|Δ| * (w * C * Real.exp b * 2 ^ (p + r + 1) * (1 + |a| + |Δ|) ^ p)))
    (ae_of_all _ hmain)
  rw [integral_const_mul, Real.norm_eq_abs] at h
  refine h.trans ?_
  unfold shiftConst
  have h62 : 2 ^ (p + r + 1) * (1 + |a| + |Δ|) ^ p ≤ 6 ^ (p + r + 1) * (1 + |a| + |Δ|) ^ (p + r) :=
    mul_le_mul h6 hSp (by positivity) (by positivity)
  calc |Δ| * (w * C * Real.exp b * 2 ^ (p + r + 1) * (1 + |a| + |Δ|) ^ p) * ∫ y, phi (b / 2) (p + r) y
      = (|Δ| * w * C * Real.exp b * ∫ y, phi (b / 2) (p + r) y) *
          (2 ^ (p + r + 1) * (1 + |a| + |Δ|) ^ p) := by ring
    _ ≤ (|Δ| * w * C * Real.exp b * ∫ y, phi (b / 2) (p + r) y) *
          (6 ^ (p + r + 1) * (1 + |a| + |Δ|) ^ (p + r)) :=
        mul_le_mul_of_nonneg_left h62 (by positivity)
    _ = _ := by ring

/-- A shift of more than 1: the two terms are bounded separately. -/
private lemma shift_large (hP : PolyDiff G G' w p) (hψ : GaussWeight ψ ψ' C b r) (hb : 0 < b) (a Δ : ℝ)
    (hΔ : 1 < |Δ|) :
    |∫ y, (shiftK G a y (y + (a + Δ)) * ψ y - shiftK G a y (y + a) * ψ y)| ≤
      shiftConst b (p + r) * C * w * |Δ| * (1 + |a| + |Δ|) ^ (p + r) := by
  obtain ⟨hw, hC⟩ := nonneg_consts hP hψ
  have hb2 : 0 < b / 2 := by positivity
  have hΦi : Integrable (phi (b / 2) (p + r)) := integrable_poly_gauss _ hb2
  have hΦ0 : ∀ y, 0 ≤ phi (b / 2) (p + r) y := fun y => by
    unfold phi
    positivity
  have hJ0 : 0 ≤ ∫ y, phi (b / 2) (p + r) y := integral_nonneg hΦ0
  have hS1 : 1 ≤ 1 + |a| + |Δ| := by linarith [abs_nonneg a, abs_nonneg Δ]
  set K := shiftK G a with hKdef
  have hc1 : |a + Δ| ≤ |a| + |Δ| := abs_add_le a Δ
  have hc2 : |a| ≤ |a| + |Δ| := by linarith [abs_nonneg Δ]
  have h6 : (2 : ℝ) ^ (p + r + 1) ≤ 6 ^ (p + r + 1) := pow_le_pow_left₀ (by norm_num) (by norm_num) _
  have hSp : (1 + |a| + |Δ|) ^ p ≤ (1 + |a| + |Δ|) ^ (p + r) := pow_le_pow_right₀ hS1 (Nat.le_add_right p r)
  have h2p : 2 * (2 : ℝ) ^ p ≤ 2 ^ (p + r + 1) := by
    rw [pow_succ, mul_comm]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by norm_num) (Nat.le_add_right p r)) (by norm_num)
  have heb : 1 ≤ Real.exp b := Real.one_le_exp hb.le
  have hbd : ∀ y, ‖K y (y + (a + Δ)) * ψ y - K y (y + a) * ψ y‖ ≤
      2 * (w * C * 2 ^ p * (1 + |a| + |Δ|) ^ p) * phi (b / 2) (p + r) y := fun y => by
    rw [Real.norm_eq_abs]
    calc _ ≤ |K y (y + (a + Δ)) * ψ y| + |K y (y + a) * ψ y| := abs_sub _ _
      _ ≤ _ + _ := add_le_add (shiftK_term_le hP hψ hb a Δ _ y hc1) (shiftK_term_le hP hψ hb a Δ _ y hc2)
      _ = _ := by ring
  have h := norm_integral_le_of_norm_le (hΦi.const_mul (2 * (w * C * 2 ^ p * (1 + |a| + |Δ|) ^ p)))
    (ae_of_all _ hbd)
  rw [integral_const_mul, Real.norm_eq_abs] at h
  refine h.trans ?_
  unfold shiftConst
  have hnum : 2 * 2 ^ p * (1 + |a| + |Δ|) ^ p ≤ 6 ^ (p + r + 1) * |Δ| * (1 + |a| + |Δ|) ^ (p + r) := by
    calc 2 * 2 ^ p * (1 + |a| + |Δ|) ^ p ≤ 6 ^ (p + r + 1) * 1 * (1 + |a| + |Δ|) ^ (p + r) :=
          mul_le_mul (by linarith) hSp (by positivity) (by positivity)
      _ ≤ _ := by gcongr
  calc 2 * (w * C * 2 ^ p * (1 + |a| + |Δ|) ^ p) * ∫ y, phi (b / 2) (p + r) y
      = (w * C * ∫ y, phi (b / 2) (p + r) y) * (2 * 2 ^ p * (1 + |a| + |Δ|) ^ p) := by ring
    _ ≤ (w * C * ∫ y, phi (b / 2) (p + r) y) * (6 ^ (p + r + 1) * |Δ| * (1 + |a| + |Δ|) ^ (p + r)) :=
        mul_le_mul_of_nonneg_left hnum (by positivity)
    _ ≤ (w * C * ∫ y, phi (b / 2) (p + r) y) * (Real.exp b * 6 ^ (p + r + 1) * |Δ| *
          (1 + |a| + |Δ|) ^ (p + r)) := by
        gcongr
        exact le_mul_of_one_le_left (by positivity) heb
    _ = _ := by ring

end Shift

/-- The shift lemma. -/
theorem abs_integral_shift_le {G G' : ℝ → ℝ → ℝ} {w : ℝ} {p : ℕ} {ψ ψ' : ℝ → ℝ} {C b : ℝ} {r : ℕ}
    (hG : Measurable (Function.uncurry G)) (hP : PolyDiff G G' w p) (hψ : GaussWeight ψ ψ' C b r) (hb : 0 < b)
    (a Δ : ℝ) :
    |∫ y, (G y (y + a + Δ) - G y (y + a)) * ψ y| ≤
      shiftConst b (p + r) * C * w * |Δ| * (1 + |a| + |Δ|) ^ (p + r) := by
  have e : ∀ y, (G y (y + a + Δ) - G y (y + a)) * ψ y =
      shiftK G a y (y + (a + Δ)) * ψ y - shiftK G a y (y + a) * ψ y := fun y => by
    rw [← add_assoc]
    simp only [shiftK]
    ring
  simp only [e]
  rcases le_or_gt |Δ| 1 with hΔ | hΔ
  · exact shift_small hG hP hψ hb a Δ hΔ
  · exact shift_large hP hψ hb a Δ hΔ

end TensorEngine.ShiftLemma
