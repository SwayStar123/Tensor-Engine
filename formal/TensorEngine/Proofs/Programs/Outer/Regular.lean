/- Outer nonlinearities (Tensor Programs IVb), part 1: the regularity class, the limit map and its bounds.

   An outer nonlinearity of a width-n program acts on a vector by y_i = (1/n) Σ_j Q(R_i, R_j), with R_i the
   row i of a width-indexed random array (a function of rows i AND j, so not a coordinatewise map). Its limit is
   F(u) = ∫ Q(u, w) dμ(w), the expectation over the limit law μ of the rows (`outerLim`).

   The class used here (`Regular Q B L`, sup norms on ℝ^K):
     (bound)      |Q(u, w)| ≤ B (1 + ‖w‖)²                       (bounded in the outer argument u),
     (Lipschitz)  |Q(u, w) − Q(u', w)| ≤ L ‖u − u'‖ (1 + ‖w‖)²     (Lipschitz in u, weight growing in w),
     (PL in w)    for every fixed u, w ↦ Q(u, w) is pseudo-Lipschitz of degree 1 (the constant may depend on u;
                  degree 1 is what the master theorems' averages and the stability transfer lemmas provide).
   It contains Adam's accumulated update acting on a vector, Q(u, w) = U(u_a ⊙ w_b) · w_c with U bounded and
   Lipschitz (`elementwise_form_regular`: any bounded Lipschitz entrywise map of the gradient history, e.g. Adam's), and
   its transposed use (`elementwise_form_regular_T`).

   The limit map F is then bounded (|F| ≤ B Ω̄) and globally Lipschitz (constant L Ω̄), Ω̄ = ∫ (1 + ‖w‖)² dμ
   (`outerLim_abs_le`, `outerLim_sub_le`, `outerLim_pl`), so F ∘ g is pseudo-Lipschitz whenever every coordinate
   of g is (`pl_comp_lip`). -/
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.Limits.Netsor

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PseudoLipschitz)

variable {K : ℕ}

/-- The regularity class of outer nonlinearities Q(u, w) (u the outer row, w the summed row), sup norms:
    |Q(u, w)| ≤ B (1 + ‖w‖)², |Q(u, w) − Q(u', w)| ≤ L ‖u − u'‖ (1 + ‖w‖)², and every Q(u, ·) is
    pseudo-Lipschitz of degree 1 (the constant may depend on u). -/
def Regular (Q : (Fin K → ℝ) → (Fin K → ℝ) → ℝ) (B L : ℝ) : Prop :=
  (∀ u w, |Q u w| ≤ B * (1 + ‖w‖) ^ 2) ∧
  (∀ u u' w, |Q u w - Q u' w| ≤ L * ‖u - u'‖ * (1 + ‖w‖) ^ 2) ∧
  (∀ u, ∃ L' : ℝ, PseudoLipschitz (Q u) L' 1)

/-- The limit of the outer nonlinearity: F(u) = ∫ Q(u, Φ ξ) dν(ξ), i.e. E[Q(u, W)] for W ~ ν.map Φ (the limit
    law of the rows, written as the image of a base law ν under the limit row map Φ, as in the master
    theorems: ν = N(0, I_D), Φ the limit row map). -/
def outerLim {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (Φ : Ω → Fin K → ℝ)
    (Q : (Fin K → ℝ) → (Fin K → ℝ) → ℝ) (u : Fin K → ℝ) : ℝ :=
  ∫ ξ, Q u (Φ ξ) ∂ν

/-- The weight w ↦ (1 + ‖w‖)² is pseudo-Lipschitz (constant 2, degree 1). -/
lemma pl_wt : PseudoLipschitz (fun w : Fin K → ℝ => (1 + ‖w‖) ^ 2) 2 1 := by
  intro u u'
  have h1 : |‖u‖ - ‖u'‖| ≤ ‖u - u'‖ := abs_norm_sub_norm_le u u'
  have ha := norm_nonneg u
  have hb := norm_nonneg u'
  have hd := norm_nonneg (u - u')
  have heq : (1 + ‖u‖) ^ 2 - (1 + ‖u'‖) ^ 2 = (‖u‖ - ‖u'‖) * (2 + ‖u‖ + ‖u'‖) := by ring
  rw [heq, abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ 2 + ‖u‖ + ‖u'‖), pow_one]
  calc |‖u‖ - ‖u'‖| * (2 + ‖u‖ + ‖u'‖) ≤ ‖u - u'‖ * (2 + ‖u‖ + ‖u'‖) :=
        mul_le_mul_of_nonneg_right h1 (by positivity)
    _ ≤ 2 * (1 + ‖u‖ + ‖u'‖) * ‖u - u'‖ := by nlinarith

section Limit

variable {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (Φ : Ω → Fin K → ℝ)
  {Q : (Fin K → ℝ) → (Fin K → ℝ) → ℝ} {B L : ℝ}

lemma integrable_outer (hΦ : AEMeasurable Φ ν) (hmom : Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) ν)
    (hB : ∀ u w, |Q u w| ≤ B * (1 + ‖w‖) ^ 2) {u : Fin K → ℝ} (hc : Continuous (Q u)) :
    Integrable (fun ξ => Q u (Φ ξ)) ν :=
  Integrable.mono' (hmom.const_mul B) (hc.measurable.comp_aemeasurable hΦ).aestronglyMeasurable
    (ae_of_all _ fun ξ => by rw [Real.norm_eq_abs]; exact hB u (Φ ξ))

/-- |F(u)| ≤ B Ω̄. -/
lemma outerLim_abs_le (hmom : Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) ν)
    (hB : ∀ u w, |Q u w| ≤ B * (1 + ‖w‖) ^ 2) (u : Fin K → ℝ) :
    |outerLim ν Φ Q u| ≤ B * ∫ ξ, (1 + ‖Φ ξ‖) ^ 2 ∂ν := by
  rw [← Real.norm_eq_abs, ← integral_const_mul]
  exact norm_integral_le_of_norm_le (hmom.const_mul B)
    (ae_of_all _ fun ξ => by rw [Real.norm_eq_abs]; exact hB u (Φ ξ))

/-- |F(u) − F(u')| ≤ L ‖u − u'‖ Ω̄. -/
lemma outerLim_sub_le (hΦ : AEMeasurable Φ ν) (hmom : Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) ν)
    (hB : ∀ u w, |Q u w| ≤ B * (1 + ‖w‖) ^ 2)
    (hL : ∀ u u' w, |Q u w - Q u' w| ≤ L * ‖u - u'‖ * (1 + ‖w‖) ^ 2)
    (hPL : ∀ u, ∃ L' : ℝ, PseudoLipschitz (Q u) L' 1) (u u' : Fin K → ℝ) :
    |outerLim ν Φ Q u - outerLim ν Φ Q u'| ≤ L * ‖u - u'‖ * ∫ ξ, (1 + ‖Φ ξ‖) ^ 2 ∂ν := by
  obtain ⟨L1, h1⟩ := hPL u
  obtain ⟨L2, h2⟩ := hPL u'
  unfold outerLim
  rw [← integral_sub (integrable_outer ν Φ hΦ hmom hB h1.continuous)
    (integrable_outer ν Φ hΦ hmom hB h2.continuous), ← Real.norm_eq_abs, ← integral_const_mul]
  exact norm_integral_le_of_norm_le (hmom.const_mul _)
    (ae_of_all _ fun ξ => by rw [Real.norm_eq_abs]; exact hL u u' (Φ ξ))

/-- The limit map of a regular outer nonlinearity is globally Lipschitz: pseudo-Lipschitz of degree 0 with
    constant L Ω̄, Ω̄ = ∫ (1 + ‖Φ ξ‖)² dν. -/
lemma outerLim_pl (hΦ : AEMeasurable Φ ν) (hmom : Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) ν)
    (hQ : Regular Q B L) :
    PseudoLipschitz (outerLim ν Φ Q) (L * ∫ ξ, (1 + ‖Φ ξ‖) ^ 2 ∂ν) 0 := by
  intro u u'
  have := outerLim_sub_le ν Φ hΦ hmom hQ.1 hQ.2.1 hQ.2.2 u u'
  rw [pow_zero, mul_one]
  linarith

/-- The limit map of a regular outer nonlinearity is continuous. -/
lemma continuous_outerLim (hΦ : AEMeasurable Φ ν) (hmom : Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) ν)
    (hQ : Regular Q B L) : Continuous (outerLim ν Φ Q) :=
  (outerLim_pl ν Φ hΦ hmom hQ).continuous

end Limit

/-- Composition: F Lipschitz (pseudo-Lipschitz of degree 0) after g whose coordinates are pseudo-Lipschitz of
    degree p is pseudo-Lipschitz of degree p. (Used to make F ∘ (row map) a program nonlinearity.) -/
lemma pl_comp_lip {m : ℕ} {F : (Fin K → ℝ) → ℝ} {LF : ℝ} (hF : PseudoLipschitz F LF 0)
    {g : (Fin m → ℝ) → Fin K → ℝ} {Lg : ℝ} {p : ℕ} (hg : ∀ k, PseudoLipschitz (fun x => g x k) Lg p) :
    PseudoLipschitz (fun x => F (g x)) (|LF| * |Lg|) p := by
  intro x y
  have hng : ‖g x - g y‖ ≤ |Lg| * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖ := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun k => ?_
    rw [Pi.sub_apply, Real.norm_eq_abs]
    refine (hg k x y).trans ?_
    gcongr
    exact le_abs_self Lg
  have h1 := hF (g x) (g y)
  rw [pow_zero, mul_one] at h1
  calc |F (g x) - F (g y)| ≤ LF * ‖g x - g y‖ := h1
    _ ≤ |LF| * ‖g x - g y‖ := by gcongr; exact le_abs_self LF
    _ ≤ |LF| * (|Lg| * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖) := by gcongr
    _ = |LF| * |Lg| * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖ := by ring

/-! ### Adam's accumulated update is regular -/

/-- ‖(u_a(s) w_b(s))_s − (u'_a(s) w_b(s))_s‖ ≤ ‖u − u'‖ ‖w‖, and the same with the roles of u and w swapped. -/
lemma norm_prod_sub_le {t : ℕ} (a b : Fin t → Fin K) (u u' w : Fin K → ℝ) :
    ‖(fun s => u (a s) * w (b s)) - (fun s => u' (a s) * w (b s))‖ ≤ ‖u - u'‖ * ‖w‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun s => ?_
  rw [Pi.sub_apply, ← sub_mul, norm_mul]
  have h1 : ‖u (a s) - u' (a s)‖ ≤ ‖u - u'‖ := by
    rw [← Pi.sub_apply]; exact norm_le_pi_norm (u - u') (a s)
  exact mul_le_mul h1 (norm_le_pi_norm w (b s)) (norm_nonneg _) (norm_nonneg _)

lemma norm_prod_sub_le' {t : ℕ} (a b : Fin t → Fin K) (u w w' : Fin K → ℝ) :
    ‖(fun s => u (a s) * w (b s)) - (fun s => u (a s) * w' (b s))‖ ≤ ‖u‖ * ‖w - w'‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun s => ?_
  rw [Pi.sub_apply, ← mul_sub, norm_mul]
  have h1 : ‖w (b s) - w' (b s)‖ ≤ ‖w - w'‖ := by
    rw [← Pi.sub_apply]; exact norm_le_pi_norm (w - w') (b s)
  exact mul_le_mul (norm_le_pi_norm u (a s)) h1 (norm_nonneg _) (norm_nonneg _)

/-- **Adam's update acting on a vector is a regular outer nonlinearity.** For U : ℝ^t → ℝ bounded by B_U and
    L_U-Lipschitz (sup norm; L_U ≥ 0) — the shipped Adam map m̂/(√v̂ + ε) of the t per-step gradient entries is
    such a map for fixed t when 0 < β2 < 1 and ε > 0 (Lipschitz constant of order 1/ε; the condition β1² < β2
    only matters for constants uniform in t) — and coordinate selections a, b : Fin t → Fin K, c : Fin K,
    Q(u, w) = U((u_(a s) · w_(b s))_s) · w_c is `Regular` with constants B_U, L_U. (Forward use: u carries the
    backward signals a_i = (δ_i^(1..t)), w the layer inputs b_j = (x_j^(1..t)) and the vector v_j = w_c; the
    transposed use is the same with a and b exchanged, the product being commutative.) -/
lemma elementwise_form_regular {t : ℕ} (U : (Fin t → ℝ) → ℝ) {BU LU : ℝ} (hLU : 0 ≤ LU)
    (hUB : ∀ x, |U x| ≤ BU) (hUL : ∀ x y, |U x - U y| ≤ LU * ‖x - y‖)
    (a b : Fin t → Fin K) (c : Fin K) :
    Regular (fun u w => U (fun s => u (a s) * w (b s)) * w c) BU LU := by
  have hBU : 0 ≤ BU := (abs_nonneg _).trans (hUB 0)
  have hwc : ∀ w : Fin K → ℝ, |w c| ≤ ‖w‖ := fun w => by
    rw [← Real.norm_eq_abs]; exact norm_le_pi_norm w c
  have hw2 : ∀ w : Fin K → ℝ, ‖w‖ ≤ (1 + ‖w‖) ^ 2 := fun w => by nlinarith [norm_nonneg w]
  refine ⟨fun u w => ?_, fun u u' w => ?_, fun u => ⟨LU * ‖u‖ + BU, fun w w' => ?_⟩⟩
  · rw [abs_mul]
    calc |U _| * |w c| ≤ BU * ‖w‖ := mul_le_mul (hUB _) (hwc w) (abs_nonneg _) hBU
      _ ≤ BU * (1 + ‖w‖) ^ 2 := mul_le_mul_of_nonneg_left (hw2 w) hBU
  · rw [← sub_mul, abs_mul]
    have h1 := hUL (fun s => u (a s) * w (b s)) (fun s => u' (a s) * w (b s))
    have h2 := norm_prod_sub_le a b u u' w
    have hn := norm_nonneg w
    have hd := norm_nonneg (u - u')
    calc |U _ - U _| * |w c| ≤ (LU * (‖u - u'‖ * ‖w‖)) * ‖w‖ :=
          mul_le_mul (h1.trans (mul_le_mul_of_nonneg_left h2 hLU)) (hwc w) (abs_nonneg _) (by positivity)
      _ = LU * ‖u - u'‖ * (‖w‖ * ‖w‖) := by ring
      _ ≤ LU * ‖u - u'‖ * (1 + ‖w‖) ^ 2 := by
          apply mul_le_mul_of_nonneg_left _ (by positivity); nlinarith
  · show |U (fun s => u (a s) * w (b s)) * w c - U (fun s => u (a s) * w' (b s)) * w' c|
      ≤ (LU * ‖u‖ + BU) * (1 + ‖w‖ + ‖w'‖) ^ 1 * ‖w - w'‖
    have h1 := hUL (fun s => u (a s) * w (b s)) (fun s => u (a s) * w' (b s))
    have h2 := norm_prod_sub_le' a b u w w'
    have hc : |w c - w' c| ≤ ‖w - w'‖ := by
      rw [← Real.norm_eq_abs, ← Pi.sub_apply]; exact norm_le_pi_norm (w - w') c
    have hsplit : U (fun s => u (a s) * w (b s)) * w c - U (fun s => u (a s) * w' (b s)) * w' c
        = (U (fun s => u (a s) * w (b s)) - U (fun s => u (a s) * w' (b s))) * w c
          + U (fun s => u (a s) * w' (b s)) * (w c - w' c) := by ring
    have hnu := norm_nonneg u
    have hnw := norm_nonneg w
    have hnw' := norm_nonneg w'
    have hd := norm_nonneg (w - w')
    have hA : |(U (fun s => u (a s) * w (b s)) - U (fun s => u (a s) * w' (b s))) * w c|
        ≤ LU * ‖u‖ * ‖w - w'‖ * ‖w‖ := by
      rw [abs_mul]
      calc _ ≤ (LU * (‖u‖ * ‖w - w'‖)) * ‖w‖ :=
            mul_le_mul (h1.trans (mul_le_mul_of_nonneg_left h2 hLU)) (hwc w) (abs_nonneg _) (by positivity)
        _ = LU * ‖u‖ * ‖w - w'‖ * ‖w‖ := by ring
    have hB' : |U (fun s => u (a s) * w' (b s)) * (w c - w' c)| ≤ BU * ‖w - w'‖ := by
      rw [abs_mul]; exact mul_le_mul (hUB _) hc (abs_nonneg _) hBU
    rw [hsplit, pow_one]
    have hLnu : 0 ≤ LU * ‖u‖ := mul_nonneg hLU hnu
    calc _ ≤ |(U (fun s => u (a s) * w (b s)) - U (fun s => u (a s) * w' (b s))) * w c|
          + |U (fun s => u (a s) * w' (b s)) * (w c - w' c)| := abs_add_le _ _
      _ ≤ LU * ‖u‖ * ‖w - w'‖ * ‖w‖ + BU * ‖w - w'‖ := add_le_add hA hB'
      _ ≤ (LU * ‖u‖ + BU) * (1 + ‖w‖ + ‖w'‖) * ‖w - w'‖ := by
          nlinarith [mul_nonneg hLnu hd, mul_nonneg (mul_nonneg hLnu hd) hnw',
            mul_nonneg (mul_nonneg hBU hd) hnw, mul_nonneg (mul_nonneg hBU hd) hnw']


/-- The transposed use of Adam's update, (ΔWᵀ v)_j = (1/n) Σ_i U(a_i ⊙ b_j) v_i: outer row u carries b_j, the
    summed row w carries a_i and v_i. Q(u, w) = U((w_(a s) · u_(b s))_s) · w_c is `Regular` with constants
    B_U, L_U (`elementwise_form_regular` with a and b exchanged; the product commutes). -/
lemma elementwise_form_regular_T {t : ℕ} (U : (Fin t → ℝ) → ℝ) {BU LU : ℝ} (hLU : 0 ≤ LU)
    (hUB : ∀ x, |U x| ≤ BU) (hUL : ∀ x y, |U x - U y| ≤ LU * ‖x - y‖)
    (a b : Fin t → Fin K) (c : Fin K) :
    Regular (fun u w => U (fun s => w (a s) * u (b s)) * w c) BU LU := by
  have h : (fun (u w : Fin K → ℝ) => U (fun s => w (a s) * u (b s)) * w c)
      = fun u w => U (fun s => u (b s) * w (a s)) * w c := by
    funext u w
    rw [show (fun s => w (a s) * u (b s)) = fun s => u (b s) * w (a s) from funext fun s => mul_comm _ _]
  rw [h]
  exact elementwise_form_regular U hLU hUB hUL b a c

@[deprecated elementwise_form_regular (since := "2026-10-02")]
alias adam_form_regular := elementwise_form_regular

@[deprecated elementwise_form_regular_T (since := "2026-10-02")]
alias adam_form_regular_T := elementwise_form_regular_T

end TensorEngine.Programs.Outer
