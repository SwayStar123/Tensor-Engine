/- Tools for the Adam step under independent innovations (`claims/adam_sde.py`): the canonical space ⊗ μ_k and the
   transfer from an independent family on any probability space; for sign-symmetric laws μ_k (not nec. identical),
   coordinate sign flips preserve ⊗ μ_k, so odd terms vanish (for a common μ: E[x_k β(x²)] = 0 and
   E[(Σ_k x_k β_k(x²)) (Σ_l x_l β'_l(x²))] = Σ_k E[x_k² β_k β'_k]); for μ = N(0, 1) (γ n), the moments E y^p,
   p ≤ 4 and E|y| = √(2/π). -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.HasLaw
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Moments.IntegrableExpMul
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.UpdatesBasic

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSde

/-- N(0, 1). -/
abbrev N1 : Measure ℝ := gaussianReal 0 1

/-- iid N(0, 1) on Fin n. -/
abbrev γ (n : ℕ) : Measure (Fin n → ℝ) := Measure.pi fun _ => gaussianReal 0 1

variable {n : ℕ} {μ : Measure ℝ} [IsProbabilityMeasure μ]

/-! ### Transfer from an iid family -/

lemma hasLaw_vec {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {μ : Fin n → Measure ℝ} {ξ : Fin n → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) (μ k)) :
    HasLaw (fun ω k => ξ k ω) (Measure.pi μ) := hind.hasLaw_pi hlaw

lemma integral_vec {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {μ : Fin n → Measure ℝ} {ξ : Fin n → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) (μ k))
    {F : (Fin n → ℝ) → ℝ} (hF : Measurable F) :
    ∫ ω, F (fun k => ξ k ω) = ∫ x, F x ∂Measure.pi μ :=
  (hasLaw_vec hind hlaw).integral_comp hF.aestronglyMeasurable

lemma integrable_vec {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {μ : Fin n → Measure ℝ} {ξ : Fin n → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) (μ k))
    {F : (Fin n → ℝ) → ℝ} (hF : Integrable F (Measure.pi μ)) :
    Integrable (fun ω => F (fun k => ξ k ω)) :=
  (hasLaw_vec hind hlaw).integrable_comp hF

omit [IsProbabilityMeasure μ] in
lemma integrable_of_vec {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {ξ : Fin n → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) μ)
    {F : (Fin n → ℝ) → ℝ} (hF : Measurable F) (h : Integrable (fun ω => F (fun k => ξ k ω))) :
    Integrable F (Measure.pi fun _ : Fin n => μ) := by
  have hX := hasLaw_vec hind hlaw
  rw [← hX.map_eq]
  exact (integrable_map_measure hF.aestronglyMeasurable hX.aemeasurable).2 h

/-! ### Coordinates of μ^n -/

lemma indep_coords : iIndepFun (fun k (x : Fin n → ℝ) => x k) (Measure.pi fun _ : Fin n => μ) :=
  iIndepFun_pi (X := fun _ (y : ℝ) => y) (fun _ => aemeasurable_id)

lemma integral_coord (k : Fin n) {f : ℝ → ℝ} (hf : Measurable f) :
    ∫ x, f (x k) ∂(Measure.pi fun _ : Fin n => μ) = ∫ y, f y ∂μ := by
  have hm := (measurePreserving_eval (fun _ : Fin n => μ) k).map_eq
  have h := integral_map (μ := Measure.pi fun _ : Fin n => μ) (φ := fun x : Fin n → ℝ => x k) (f := f)
    (measurable_pi_apply k).aemeasurable (by rw [hm]; exact hf.aestronglyMeasurable)
  rw [hm] at h
  exact h.symm

/-- One coordinate of ⊗ μ_k (laws not nec. identical). -/
lemma integrable_coord_comp_pi {μ : Fin n → Measure ℝ} [∀ k, IsProbabilityMeasure (μ k)] (k : Fin n) {f : ℝ → ℝ}
    (hf : Integrable f (μ k)) : Integrable (fun x : Fin n → ℝ => f (x k)) (Measure.pi μ) :=
  (measurePreserving_eval μ k).integrable_comp_of_integrable hf

lemma integrable_coord_comp (k : Fin n) {f : ℝ → ℝ} (hf : Integrable f μ) :
    Integrable (fun x : Fin n → ℝ => f (x k)) (Measure.pi fun _ : Fin n => μ) :=
  integrable_coord_comp_pi (μ := fun _ => μ) k hf

lemma integrable_coord_abs (h1 : Integrable (fun y : ℝ => y) μ) (k : Fin n) :
    Integrable (fun x : Fin n → ℝ => |x k|) (Measure.pi fun _ : Fin n => μ) :=
  (integrable_coord_comp k h1).abs

lemma integrable_id_of_sq (h2 : Integrable (fun y : ℝ => y ^ 2) μ) : Integrable (fun y : ℝ => y) μ := by
  refine Integrable.mono' (h2.add (integrable_const 1)) (by fun_prop) (Filter.Eventually.of_forall fun y => ?_)
  rw [Real.norm_eq_abs, Pi.add_apply]
  nlinarith [sq_abs y, abs_nonneg y, sq_nonneg (|y| - 1)]

/-- x_k x_l φ(x) is integrable for a bounded measurable φ when E y² < ∞. -/
lemma integrable_coord_mul (h2 : Integrable (fun y : ℝ => y ^ 2) μ) {φ : (Fin n → ℝ) → ℝ} (hφ : Measurable φ)
    {B : ℝ} (hB : ∀ x, |φ x| ≤ B) (k l : Fin n) :
    Integrable (fun x => x k * x l * φ x) (Measure.pi fun _ : Fin n => μ) := by
  refine Integrable.mono' (g := fun x => B * (x k ^ 2 + x l ^ 2)) ?_ (by fun_prop) ?_
  · exact ((integrable_coord_comp k h2).add (integrable_coord_comp l h2)).const_mul B
  · refine Filter.Eventually.of_forall fun x => ?_
    rw [Real.norm_eq_abs, abs_mul, abs_mul]
    have h1 : |x k| * |x l| ≤ x k ^ 2 + x l ^ 2 := by
      nlinarith [sq_nonneg (|x k| - |x l|), sq_abs (x k), sq_abs (x l), abs_nonneg (x k), abs_nonneg (x l)]
    have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB x)
    calc |x k| * |x l| * |φ x| ≤ (x k ^ 2 + x l ^ 2) * B :=
          mul_le_mul h1 (hB x) (abs_nonneg _) (by positivity)
      _ = B * (x k ^ 2 + x l ^ 2) := by ring

/-! ### Sign flips of a symmetric law -/

/-- Negate the coordinates in `p`. -/
def flip (p : Fin n → Prop) [DecidablePred p] : (Fin n → ℝ) ≃ᵐ (Fin n → ℝ) :=
  MeasurableEquiv.piCongrRight fun j => if p j then MeasurableEquiv.neg ℝ else MeasurableEquiv.refl ℝ

lemma flip_apply (p : Fin n → Prop) [DecidablePred p] (x : Fin n → ℝ) (j : Fin n) :
    flip p x j = if p j then -x j else x j := by
  unfold flip
  by_cases h : p j <;> simp [MeasurableEquiv.piCongrRight, h]

lemma integral_flip {μ : Fin n → Measure ℝ} [∀ k, IsProbabilityMeasure (μ k)]
    (hs : ∀ k, (μ k).map (fun y => -y) = μ k) (p : Fin n → Prop) [DecidablePred p]
    (F : (Fin n → ℝ) → ℝ) : ∫ x, F (flip p x) ∂(Measure.pi μ) = ∫ x, F x ∂(Measure.pi μ) := by
  have h := measurePreserving_pi μ μ (f := fun j => if p j then fun x : ℝ => -x else id)
    (fun j => by
      by_cases hj : p j <;>
        simp [hj, MeasurePreserving.id, show MeasurePreserving (fun x : ℝ => -x) (μ j) (μ j) from
          ⟨measurable_neg, hs j⟩])
  have hmp : MeasurePreserving (flip p) (Measure.pi μ) (Measure.pi μ) := by
    convert h using 1
    funext x j
    rw [flip_apply]
    by_cases hj : p j <;> simp [hj]
  exact hmp.integral_comp' F

/-- Coordinatewise squares. -/
def sqv (x : Fin n → ℝ) : Fin n → ℝ := fun k => x k ^ 2

lemma measurable_sqv : Measurable (sqv (n := n)) := by
  unfold sqv
  fun_prop

lemma sqv_flip (p : Fin n → Prop) [DecidablePred p] (x : Fin n → ℝ) : sqv (flip p x) = sqv x := by
  funext j
  simp only [sqv, flip_apply]
  split_ifs <;> ring

/-- E[x_k β(x²)] = 0. -/
lemma integral_odd (hs : μ.map (fun y => -y) = μ) (β : (Fin n → ℝ) → ℝ) (k : Fin n) :
    ∫ x, x k * β (sqv x) ∂(Measure.pi fun _ : Fin n => μ) = 0 := by
  have h := integral_flip (fun _ => hs) (fun j => j = k) (fun x => x k * β (sqv x))
  simp only [sqv_flip, flip_apply, ite_true, neg_mul, integral_neg] at h
  linarith

/-- E[x_i x_j φ(x²)] = 0 for i ≠ j. -/
lemma integral_cross (hs : μ.map (fun y => -y) = μ) (φ : (Fin n → ℝ) → ℝ) {i j : Fin n} (hij : i ≠ j) :
    ∫ x, x i * x j * φ (sqv x) ∂(Measure.pi fun _ : Fin n => μ) = 0 := by
  have h := integral_flip (fun _ => hs) (fun k => k = i) (fun x => x i * x j * φ (sqv x))
  simp only [sqv_flip, flip_apply, ite_true, hij.symm, ite_false, neg_mul, integral_neg] at h
  linarith

lemma integrable_odd (h1 : Integrable (fun y : ℝ => y) μ) (β : (Fin n → ℝ) → ℝ) (hβ : Measurable β) {M : ℝ}
    (hM : ∀ y, |β y| ≤ M) (k : Fin n) : Integrable (fun x => x k * β (sqv x)) (Measure.pi fun _ : Fin n => μ) := by
  refine Integrable.mono' ((integrable_coord_abs h1 k).mul_const M)
    ((measurable_pi_apply k).mul (hβ.comp measurable_sqv)).aestronglyMeasurable ?_
  exact Filter.Eventually.of_forall fun x => by
    rw [Real.norm_eq_abs, abs_mul]
    exact mul_le_mul_of_nonneg_left (hM _) (abs_nonneg _)

/-- E[Σ_k x_k β_k(x²)] = 0. -/
lemma integral_odd_sum (hs : μ.map (fun y => -y) = μ) (h1 : Integrable (fun y : ℝ => y) μ)
    (β : Fin n → (Fin n → ℝ) → ℝ) (hβ : ∀ k, Measurable (β k)) {M : ℝ} (hM : ∀ k y, |β k y| ≤ M) :
    ∫ x, ∑ k, x k * β k (sqv x) ∂(Measure.pi fun _ : Fin n => μ) = 0 := by
  rw [integral_finsetSum _ fun k _ => integrable_odd h1 _ (hβ k) (hM k) k]
  exact Finset.sum_eq_zero fun k _ => integral_odd hs _ k

/-- E[(Σ_k x_k β_k(x²)) (Σ_l x_l β'_l(x²))] = Σ_k E[x_k² β_k β'_k]: the cross terms vanish. -/
lemma integral_odd_mul (hs : μ.map (fun y => -y) = μ) (h2 : Integrable (fun y : ℝ => y ^ 2) μ)
    (β β' : Fin n → (Fin n → ℝ) → ℝ) (hβ : ∀ k, Measurable (β k))
    (hβ' : ∀ k, Measurable (β' k)) {M M' : ℝ} (hM : ∀ k y, |β k y| ≤ M) (hM' : ∀ k y, |β' k y| ≤ M') :
    ∫ x, (∑ k, x k * β k (sqv x)) * (∑ l, x l * β' l (sqv x)) ∂(Measure.pi fun _ : Fin n => μ) =
      ∑ k, ∫ x, x k ^ 2 * (β k (sqv x) * β' k (sqv x)) ∂(Measure.pi fun _ : Fin n => μ) := by
  have hm : ∀ k l, Measurable fun x : Fin n → ℝ => β k (sqv x) * β' l (sqv x) := fun k l =>
    ((hβ k).comp measurable_sqv).mul ((hβ' l).comp measurable_sqv)
  have hb : ∀ k l (x : Fin n → ℝ), |β k (sqv x) * β' l (sqv x)| ≤ M * M' := fun k l x => by
    rw [abs_mul]
    exact mul_le_mul (hM k _) (hM' l _) (abs_nonneg _) ((abs_nonneg _).trans (hM k (sqv x)))
  have hexp : ∀ x : Fin n → ℝ, (∑ k, x k * β k (sqv x)) * (∑ l, x l * β' l (sqv x)) =
      ∑ k, ∑ l, x k * x l * (β k (sqv x) * β' l (sqv x)) := fun x => by
    rw [Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring
  simp_rw [hexp]
  rw [integral_finsetSum _ fun k _ => integrable_finsetSum _ fun l _ =>
    integrable_coord_mul h2 (hm k l) (hb k l) k l]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [integral_finsetSum _ fun l _ => integrable_coord_mul h2 (hm k l) (hb k l) k l,
    Finset.sum_eq_single k (fun l _ hlk => integral_cross hs (fun y => β k y * β' l y) (Ne.symm hlk))
      (by simp)]
  congr 1
  funext x
  ring

/-! ### N(0, 1) -/

lemma gauss_symm : N1.map (fun y => -y) = N1 := by
  simpa using gaussianReal_map_neg (μ := 0) (v := 1)

lemma integrable_pow_gauss (p : ℕ) : Integrable (fun y : ℝ => y ^ p) N1 :=
  integrable_pow_of_mem_interior_integrableExpSet (by simp [integrableExpSet_fun_id_gaussianReal]) p

lemma moment1 : ∫ y, y ∂N1 = 0 := integral_id_gaussianReal

lemma moment2 : ∫ y, y ^ 2 ∂N1 = 1 := by
  have h := variance_eq_integral (μ := N1) (X := fun x : ℝ => x) measurable_id.aemeasurable
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at h
  simpa using h.symm

lemma moment3 : ∫ y, y ^ 3 ∂N1 = 0 := by
  have := integral_map (μ := N1) (φ := fun z : ℝ => -z) (f := fun y => y ^ 3) measurable_neg.aemeasurable
    (by fun_prop)
  rw [gaussianReal_map_neg, neg_zero] at this
  simp only [Odd.neg_pow (by decide : Odd 3), integral_neg] at this
  linarith

lemma moment4 : ∫ y, y ^ 4 ∂N1 = 3 := by
  simpa using Limits.integral_pow_four_gaussianReal 1

lemma integrable_poly (A B C D E : ℝ) :
    Integrable (fun y => A * y ^ 4 + B * y ^ 3 + C * y ^ 2 + D * y + E) N1 := by
  have i1 : Integrable (fun y : ℝ => D * y) N1 := by simpa using (integrable_pow_gauss 1).const_mul D
  exact (((((integrable_pow_gauss 4).const_mul A).add ((integrable_pow_gauss 3).const_mul B)).add
    ((integrable_pow_gauss 2).const_mul C)).add i1).add (integrable_const E)

/-- E of a quartic polynomial under N(0, 1). -/
lemma integral_poly (A B C D E : ℝ) :
    ∫ y, (A * y ^ 4 + B * y ^ 3 + C * y ^ 2 + D * y + E) ∂N1 = 3 * A + C + E := by
  have i4 : Integrable (fun y : ℝ => A * y ^ 4) N1 := (integrable_pow_gauss 4).const_mul A
  have i3 : Integrable (fun y : ℝ => B * y ^ 3) N1 := (integrable_pow_gauss 3).const_mul B
  have i2 : Integrable (fun y : ℝ => C * y ^ 2) N1 := (integrable_pow_gauss 2).const_mul C
  have i1 : Integrable (fun y : ℝ => D * y) N1 := by simpa using (integrable_pow_gauss 1).const_mul D
  have j2 : Integrable (fun y : ℝ => A * y ^ 4 + B * y ^ 3) N1 := i4.add i3
  have j3 : Integrable (fun y : ℝ => A * y ^ 4 + B * y ^ 3 + C * y ^ 2) N1 := j2.add i2
  have j4 : Integrable (fun y : ℝ => A * y ^ 4 + B * y ^ 3 + C * y ^ 2 + D * y) N1 := j3.add i1
  rw [integral_add j4 (integrable_const E), integral_add j3 i1, integral_add j2 i2, integral_add i4 i3]
  have hD : ∫ y, D * y ∂N1 = 0 := by rw [integral_const_mul, moment1, mul_zero]
  simp only [integral_const_mul, hD, moment2, moment3, moment4, integral_const, probReal_univ]
  simp
  ring

lemma integral_abs_coord (k : Fin n) : ∫ x, |x k| ∂γ n = Real.sqrt (2 / Real.pi) := by
  rw [integral_coord k (by fun_prop : Measurable fun y : ℝ => |y|)]
  simpa using Updates.integral_abs_gaussianReal (w := 1) one_ne_zero

lemma integrable_coord_pow (k : Fin n) (p : ℕ) : Integrable (fun x : Fin n → ℝ => x k ^ p) (γ n) :=
  integrable_coord_comp k (integrable_pow_gauss p)

lemma integral_coord_sq (k : Fin n) : ∫ x, x k ^ 2 ∂γ n = 1 :=
  (integral_coord k (by fun_prop : Measurable fun y : ℝ => y ^ 2)).trans moment2

lemma integrable_sq_mul_bdd (k : Fin n) {φ : (Fin n → ℝ) → ℝ} (hφ : Measurable φ) {B : ℝ}
    (hB : ∀ x, |φ x| ≤ B) : Integrable (fun x => x k ^ 2 * φ x) (γ n) := by
  simpa [sq] using integrable_coord_mul (integrable_pow_gauss 2) hφ hB k k

/-! ### The update closed form -/

/-- ψ_e(Σ_k c_k y_k) = 1 / (√(Σ c y) + e), as a function of the squares y. -/
def psi (c : Fin n → ℝ) (e : ℝ) (y : Fin n → ℝ) : ℝ := 1 / (Real.sqrt (∑ k, c k * y k) + e)

lemma measurable_psi (c : Fin n → ℝ) (e : ℝ) : Measurable (psi c e) := by
  unfold psi
  fun_prop

lemma psi_pos (c : Fin n → ℝ) {e : ℝ} (he : 0 < e) (y : Fin n → ℝ) : 0 < psi c e y := by
  unfold psi
  positivity

lemma psi_le (c : Fin n → ℝ) {e : ℝ} (he : 0 < e) (y : Fin n → ℝ) : psi c e y ≤ 1 / e := by
  unfold psi
  exact one_div_le_one_div_of_le he (by linarith [Real.sqrt_nonneg (∑ k, c k * y k)])

lemma abs_psi_le (c : Fin n → ℝ) {e : ℝ} (he : 0 < e) (y : Fin n → ℝ) : |psi c e y| ≤ 1 / e := by
  rw [abs_of_pos (psi_pos c he y)]
  exact psi_le c he y

/-- One coordinate of the Adam step at normalised gradients x: (Σ a x) / (√(Σ c x²) + e). -/
def upd (a c : Fin n → ℝ) (e : ℝ) (x : Fin n → ℝ) : ℝ :=
  (∑ k, a k * x k) / (Real.sqrt (∑ k, c k * x k ^ 2) + e)

lemma measurable_upd (a c : Fin n → ℝ) (e : ℝ) : Measurable (upd a c e) := by
  unfold upd
  fun_prop

lemma abs_upd_le (a c : Fin n → ℝ) {e : ℝ} (he : 0 < e) (x : Fin n → ℝ) :
    |upd a c e x| ≤ (∑ k, |a k| * |x k|) / e := by
  unfold upd
  rw [abs_div, abs_of_pos (by positivity : 0 < Real.sqrt (∑ k, c k * x k ^ 2) + e)]
  have hnum : |∑ k, a k * x k| ≤ ∑ k, |a k| * |x k| :=
    (Finset.abs_sum_le_sum_abs _ _).trans_eq (by simp [abs_mul])
  calc |∑ k, a k * x k| / (Real.sqrt (∑ k, c k * x k ^ 2) + e)
      ≤ (∑ k, |a k| * |x k|) / (Real.sqrt (∑ k, c k * x k ^ 2) + e) :=
        div_le_div_of_nonneg_right hnum (by positivity)
    _ ≤ (∑ k, |a k| * |x k|) / e :=
        div_le_div_of_nonneg_left (by positivity) he (by linarith [Real.sqrt_nonneg (∑ k, c k * x k ^ 2)])

lemma integrable_upd_shift_pi {n : ℕ} {μ : Fin n → Measure ℝ} [∀ k, IsProbabilityMeasure (μ k)]
    (h1 : ∀ k, Integrable (fun y : ℝ => y) (μ k)) (a c : Fin n → ℝ) {e : ℝ} (he : 0 < e) (r : ℝ) :
    Integrable (fun x : Fin n → ℝ => upd a c e (fun k => r + x k)) (Measure.pi μ) := by
  refine Integrable.mono' (g := fun x => (∑ k, |a k| * (|r| + |x k|)) / e) ?_
    ((measurable_upd a c e).comp (by fun_prop)).aestronglyMeasurable ?_
  · exact (integrable_finsetSum _ fun k _ =>
      ((integrable_const |r|).add (integrable_coord_comp_pi k (h1 k)).abs).const_mul _).div_const e
  · refine Filter.Eventually.of_forall fun x => ?_
    rw [Real.norm_eq_abs]
    refine (abs_upd_le a c he _).trans (div_le_div_of_nonneg_right ?_ he.le)
    exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (abs_add_le _ _) (abs_nonneg _)

lemma integrable_upd_shift {n : ℕ} {μ : Measure ℝ} [IsProbabilityMeasure μ]
    (h1 : Integrable (fun y : ℝ => y) μ) (a c : Fin n → ℝ) {e : ℝ} (he : 0 < e) (r : ℝ) :
    Integrable (fun x : Fin n → ℝ => upd a c e (fun k => r + x k)) (Measure.pi fun _ : Fin n => μ) :=
  integrable_upd_shift_pi (μ := fun _ => μ) (fun _ => h1) a c he r

end TensorEngine.AdamSde
