/- The covariance of one Adam step with an innovation moves slowly along the shift, free of e
   (`claims/adam_sde_limit.py`, D4 lower bound): g(s) = E[ξ_k u(ξ + s𝟙)] has g'(s) = E[ξ_k D(ξ + s𝟙)] (the pathwise
   Taylor bound times ξ_k), |g'(s)| ≤ E slopeB(ξ + s𝟙) ≤ a_k K₁ + c_k (320 + 9K₃/8) on |s| ≤ 1 (`Coord.lean`, with
   E[1/V(s)] ≤ K₁ and E[1/V(s)³] ≤ K₃ for |s| ≤ 1, `NegMomentLine`), so |g(r) − g(0)| ≤ |r| (a_k K₁ + c_k (320 + 9K₃/8)). -/
import TensorEngine.Proofs.AdamSde.Moments
import TensorEngine.Proofs.AdamSde.ResponseUniform
import TensorEngine.Proofs.AdamSdeLimit.Coord

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSdeLimit

open AdamSde

variable {n : ℕ}

/-- 4 (y + s)² + 2 (y + s)⁶ as a degree-8 polynomial in y. -/
def polyShift (s : ℝ) : Fin 9 → ℝ :=
  ![2 * s ^ 6 + 4 * s ^ 2, 12 * s ^ 5 + 8 * s, 30 * s ^ 4 + 4, 40 * s ^ 3, 30 * s ^ 2, 12 * s, 2, 0, 0]

lemma polyShift_eq (s y : ℝ) : 4 * (y + s) ^ 2 + 2 * (y + s) ^ 6 = ∑ i : Fin 9, polyShift s i * y ^ (i : ℕ) := by
  simp [polyShift, Fin.sum_univ_succ]
  ring

lemma integrable_polyShift (l : Fin n) (s : ℝ) :
    Integrable (fun x : Fin n → ℝ => 4 * (x l + s) ^ 2 + 2 * (x l + s) ^ 6) (γ n) := by
  simp_rw [polyShift_eq]
  exact integrable_coord_comp l (integrable_poly8 _)

/-- E[4 (ξ_l + s)² + 2 (ξ_l + s)⁶] = 2s⁶ + 30s⁴ + 94s² + 34 ≤ 160 for |s| ≤ 1. -/
lemma integral_polyShift_le (l : Fin n) {s : ℝ} (hs : |s| ≤ 1) :
    ∫ x, 4 * (x l + s) ^ 2 + 2 * (x l + s) ^ 6 ∂γ n ≤ 160 := by
  rw [integral_coord l (by fun_prop : Measurable fun y : ℝ => 4 * (y + s) ^ 2 + 2 * (y + s) ^ 6)]
  simp_rw [polyShift_eq]
  rw [integral_poly8]
  have h2 : s ^ 2 ≤ 1 := by nlinarith [abs_nonneg s, sq_abs s]
  have h4 : s ^ 4 ≤ 1 := by nlinarith [sq_nonneg s]
  have h6 : s ^ 6 ≤ 1 := by nlinarith [sq_nonneg s, pow_le_one₀ (sq_nonneg s) h2 (n := 3)]
  simp [polyShift]
  nlinarith

/-- E slopeB(ξ + s𝟙) ≤ a_k K₁ + c_k (320 + 9K₃/8) for |s| ≤ 1. -/
lemma integral_slopeB_le {a c : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (ha : ∑ l, a l = 1) (hc0 : ∀ l, 0 ≤ c l)
    (k : Fin n) {K1 K3 : ℝ} (h1 : NegMomentLine c 1 K1) (h3 : NegMomentLine c 3 K3) {s : ℝ} (hs : |s| ≤ 1) :
    Integrable (fun x : Fin n → ℝ => slopeB a c k (fun l => x l + s)) (γ n) ∧
      ∫ x, slopeB a c k (fun l => x l + s) ∂γ n ≤ a k * K1 + c k * (320 + 9 / 8 * K3) := by
  set W : ℕ → (Fin n → ℝ) → ℝ := fun p x => 1 / (∑ l, c l * (s + x l) ^ 2) ^ p
  set P : Fin n → (Fin n → ℝ) → ℝ := fun l x => 4 * (x l + s) ^ 2 + 2 * (x l + s) ^ 6
  have hsl : (fun x : Fin n → ℝ => slopeB a c k (fun l => x l + s)) =
      fun x => a k * W 1 x + c k * (P k x + ∑ l, a l * P l x + 9 / 8 * W 3 x) := funext fun x => by
    have hV : ∑ l, c l * (x l + s) ^ 2 = ∑ l, c l * (s + x l) ^ 2 :=
      Finset.sum_congr rfl fun l _ => by ring
    simp only [slopeB, W, P, hV, pow_one]
    ring
  have hP : ∀ l, Integrable (P l) (γ n) := fun l => integrable_polyShift l s
  have hsum : Integrable (fun x => ∑ l, a l * P l x) (γ n) :=
    integrable_finsetSum _ fun l _ => (hP l).const_mul _
  have hint : Integrable (fun x => a k * W 1 x + c k * (P k x + ∑ l, a l * P l x + 9 / 8 * W 3 x)) (γ n) :=
    ((h1 s hs).1.const_mul _).add ((((hP k).add hsum).add ((h3 s hs).1.const_mul (9 / 8))).const_mul _)
  rw [hsl]
  refine ⟨hint, ?_⟩
  rw [integral_add (f := fun x => a k * W 1 x) (g := fun x => c k * (P k x + ∑ l, a l * P l x + 9 / 8 * W 3 x))
      ((h1 s hs).1.const_mul _) ((((hP k).add hsum).add ((h3 s hs).1.const_mul (9 / 8))).const_mul _),
    integral_const_mul, integral_const_mul,
    integral_add (f := fun x => P k x + ∑ l, a l * P l x) (g := fun x => 9 / 8 * W 3 x) ((hP k).add hsum)
      ((h3 s hs).1.const_mul (9 / 8)),
    integral_add (f := P k) (g := fun x => ∑ l, a l * P l x) (hP k) hsum, integral_const_mul,
    integral_finsetSum _ fun l _ => (hP l).const_mul _]
  simp_rw [integral_const_mul]
  have hPl : ∀ l, ∫ x, P l x ∂γ n ≤ 160 := fun l => integral_polyShift_le l hs
  have hsP : ∑ l, a l * ∫ x, P l x ∂γ n ≤ 160 := by
    calc ∑ l, a l * ∫ x, P l x ∂γ n ≤ ∑ l, a l * 160 :=
          Finset.sum_le_sum fun l _ => mul_le_mul_of_nonneg_left (hPl l) (ha0 l)
      _ = 160 := by rw [← Finset.sum_mul, ha, one_mul]
  have := mul_le_mul_of_nonneg_left (h1 s hs).2 (ha0 k)
  have := mul_le_mul_of_nonneg_left (show ∫ x, P k x ∂γ n + ∑ l, a l * ∫ x, P l x ∂γ n + 9 / 8 * ∫ x, W 3 x ∂γ n ≤
    320 + 9 / 8 * K3 by linarith [hPl k, (h3 s hs).2]) (hc0 k)
  linarith

/-- |u| ≤ Λ = √(Σ a²/c) pathwise, every e > 0. -/
lemma abs_upd_le_lambda {a c : Fin n → ℝ} (hc0 : ∀ l, 0 ≤ c l) (hac : ∀ l, c l = 0 → a l = 0) {e : ℝ}
    (he : 0 < e) (y : Fin n → ℝ) : |upd a c e y| ≤ Real.sqrt (∑ l, a l ^ 2 / c l) := by
  have h := abs_sum_le_lambda a c y hc0 hac
  have hq := Real.sqrt_nonneg (∑ l, c l * y l ^ 2)
  have hΛ := Real.sqrt_nonneg (∑ l, a l ^ 2 / c l)
  unfold upd
  rw [abs_div, abs_of_pos (by positivity : 0 < Real.sqrt (∑ l, c l * y l ^ 2) + e), div_le_iff₀ (by positivity)]
  nlinarith

lemma integrable_coord_mul_upd {a c : Fin n → ℝ} (hc0 : ∀ l, 0 ≤ c l) (hac : ∀ l, c l = 0 → a l = 0) {e : ℝ}
    (he : 0 < e) (k : Fin n) (r : ℝ) :
    Integrable (fun x : Fin n → ℝ => x k * upd a c e (fun l => x l + r)) (γ n) :=
  ((integrable_coord_abs (by simpa using integrable_pow_gauss 1) k).mul_const
    (Real.sqrt (∑ l, a l ^ 2 / c l))).mono'
    ((measurable_pi_apply k).mul ((measurable_upd a c e).comp (by fun_prop))).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_mul_of_nonneg_left (abs_upd_le_lambda hc0 hac he _) (abs_nonneg _))

/-- g(r) = E[ξ_k u(ξ + r𝟙)] has derivative E[ξ_k D(ξ + s𝟙)] at s. -/
lemma hasDerivAt_coord_mean {a c : Fin n → ℝ} (hc0 : ∀ l, 0 ≤ c l) (hac : ∀ l, c l = 0 → a l = 0)
    (ha : ∑ l, a l = 1) (hc : ∑ l, c l = 1) {e : ℝ} (he : 0 < e) (k : Fin n) (s : ℝ) :
    HasDerivAt (fun r => ∫ x, x k * upd a c e (fun l => x l + r) ∂γ n)
      (∫ x, x k * stepD a c e (fun l => x l + s) ∂γ n) s := by
  have h1 : Integrable (fun y : ℝ => y) N1 := by simpa using integrable_pow_gauss 1
  set Λ := Real.sqrt (∑ l, a l ^ 2 / c l)
  set L := (1 + 2 * Λ) / e ^ 2
  have iU : ∀ r, Integrable (fun x : Fin n → ℝ => x k * upd a c e (fun l => x l + r)) (γ n) := fun r =>
    integrable_coord_mul_upd hc0 hac he k r
  have iD : Integrable (fun x : Fin n → ℝ => x k * stepD a c e (fun l => x l + s)) (γ n) :=
    ((integrable_coord_abs h1 k).mul_const ((1 + Λ) / e)).mono'
      ((measurable_pi_apply k).mul ((measurable_stepD a c e).comp (by fun_prop))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_mul]
        exact mul_le_mul_of_nonneg_left (abs_stepD_le he hc0 hac ha hc _) (abs_nonneg _))
  have hpi : Real.sqrt (2 / Real.pi) ≤ 1 := Real.sqrt_le_one.2 <| (div_le_one Real.pi_pos).2
    (by linarith [Real.pi_gt_three])
  have hq : ∀ h, |(∫ x, x k * upd a c e (fun l => x l + (s + h)) ∂γ n) -
      ∫ x, x k * upd a c e (fun l => x l + (s + 0)) ∂γ n - h * ∫ x, x k * stepD a c e (fun l => x l + s) ∂γ n|
      ≤ L * h ^ 2 := fun h => by
    have heq : (∫ x, x k * upd a c e (fun l => x l + (s + h)) ∂γ n) -
        ∫ x, x k * upd a c e (fun l => x l + s) ∂γ n - h * ∫ x, x k * stepD a c e (fun l => x l + s) ∂γ n =
        ∫ x, (x k * upd a c e (fun l => x l + (s + h)) - x k * upd a c e (fun l => x l + s) -
          h * (x k * stepD a c e (fun l => x l + s))) ∂γ n := by
      have iF : Integrable (fun x : Fin n → ℝ => x k * upd a c e (fun l => x l + (s + h)) -
          x k * upd a c e (fun l => x l + s)) (γ n) := (iU _).sub (iU _)
      have iH : Integrable (fun x : Fin n → ℝ => h * (x k * stepD a c e (fun l => x l + s))) (γ n) :=
        iD.const_mul h
      rw [integral_sub iF iH, integral_sub (iU _) (iU _), integral_const_mul]
    rw [add_zero, heq]
    have hpt : ∀ x : Fin n → ℝ, ‖x k * upd a c e (fun l => x l + (s + h)) - x k * upd a c e (fun l => x l + s) -
        h * (x k * stepD a c e (fun l => x l + s))‖ ≤ |x k| * (L * h ^ 2) := fun x => by
      have hT := step_taylor he hc0 hac ha hc (fun l => x l + s) h
      have he1 : (fun l => x l + s + h) = fun l => x l + (s + h) := funext fun l => by ring
      rw [he1] at hT
      rw [Real.norm_eq_abs, show x k * upd a c e (fun l => x l + (s + h)) - x k * upd a c e (fun l => x l + s) -
        h * (x k * stepD a c e (fun l => x l + s)) = x k * (upd a c e (fun l => x l + (s + h)) -
          upd a c e (fun l => x l + s) - h * stepD a c e (fun l => x l + s)) by ring, abs_mul]
      exact mul_le_mul_of_nonneg_left hT (abs_nonneg _)
    refine (norm_integral_le_of_norm_le ((integrable_coord_abs h1 k).mul_const _)
      (Filter.Eventually.of_forall hpt)).trans ?_
    rw [integral_mul_const, integral_abs_coord]
    have : 0 ≤ L * h ^ 2 := by positivity
    nlinarith
  have hd : HasDerivAt (fun h => ∫ x, x k * upd a c e (fun l => x l + (s + h)) ∂γ n)
      (∫ x, x k * stepD a c e (fun l => x l + s) ∂γ n) (s - s) := by
    rw [sub_self]
    exact hasDerivAt_of_sq_bound hq
  convert hd.comp_sub_const s s using 1
  funext r
  simp only [add_sub_cancel]

/-- |E[ξ_k u(ξ + r𝟙)] − E[ξ_k u(ξ)]| ≤ |r| (a_k K₁ + c_k (320 + 9K₃/8)) for |r| ≤ 1, every e > 0. -/
theorem coord_increment_le {a c : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (ha : ∑ l, a l = 1) (hc0 : ∀ l, 0 ≤ c l)
    (hc : ∑ l, c l = 1) (hac : ∀ l, c l = 0 → a l = 0) {e : ℝ} (he : 0 < e) {k : Fin n}
    (hl : ∃ l, l ≠ k ∧ 0 < c l) {K1 K3 : ℝ} (h1 : NegMomentLine c 1 K1) (h3 : NegMomentLine c 3 K3) {r : ℝ} (hr : |r| ≤ 1) :
    |∫ x, x k * upd a c e (fun l => x l + r) ∂γ n - ∫ x, x k * upd a c e x ∂γ n| ≤
      |r| * (a k * K1 + c k * (320 + 9 / 8 * K3)) := by
  set g := fun r => ∫ x, x k * upd a c e (fun l => x l + r) ∂γ n
  have hg0 : ∫ x, x k * upd a c e x ∂γ n = g 0 := by simp [g]
  rw [hg0]
  show |g r - g 0| ≤ _
  have hmem : ∀ {t : ℝ}, |t| ≤ 1 → t ∈ Set.Icc (-1 : ℝ) 1 := fun ht => abs_le.1 ht
  have hb := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := g)
    (f' := fun s => ∫ x, x k * stepD a c e (fun l => x l + s) ∂γ n) (s := Set.Icc (-1) 1)
    (C := a k * K1 + c k * (320 + 9 / 8 * K3))
    (fun s _ => (hasDerivAt_coord_mean hc0 hac ha hc he k s).hasDerivWithinAt)
    (fun s hs => by
      have hs' : |s| ≤ 1 := abs_le.2 hs
      obtain ⟨hi, hle⟩ := integral_slopeB_le ha0 ha hc0 k h1 h3 hs'
      rw [Real.norm_eq_abs]
      exact (abs_integral_coord_mul_stepD_le ha0 ha hc0 hc hac he hl s hi).trans hle)
    (convex_Icc _ _) (hmem (t := 0) (by simp)) (hmem hr)
  rw [Real.norm_eq_abs, Real.norm_eq_abs, sub_zero] at hb
  linarith

end TensorEngine.AdamSdeLimit
