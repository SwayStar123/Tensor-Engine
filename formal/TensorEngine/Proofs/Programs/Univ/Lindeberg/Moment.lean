/- Lindeberg replacement (task 41), step 3: polynomial moments of a weighted sum of independent entries of the class
   `InClass m` (mean 0, every absolute moment ≤ m k). `integral_wsum_pow_le`: E (Σ_j a_j w_j)^(2q) ≤ C (Σ_j a_j²)^q,
   by expanding the power over index tuples (a tuple with a value met once has mean 0 by independence; the others are
   bounded by the weighted counting bound `sum_prod_image_le`). `moment_wsum`: for X : Fin n → ℝ^B (sup norm),
   E (1 + ‖Σ_j w_j X_j‖)^q ≤ `momentConst B q m` (1 + Σ_j ‖X_j‖²)^q. -/
import TensorEngine.Proofs.Programs.Univ.Apriori.Count
import TensorEngine.Proofs.Programs.Univ.Defs
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Count

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Univ

/-- The ℝ^B-valued weighted sum Σ_j w_j X_j. -/
def wsum {n B : ℕ} (X : Fin n → Fin B → ℝ) (w : Fin n → ℝ) : Fin B → ℝ := fun b => ∑ j, w j * X j b

/-- A common bound on the absolute moments of order ≤ t (as a power of itself) of a law of the class. -/
def momBound (m : ℕ → ℝ) (t : ℕ) : ℝ := 1 + ∑ j ∈ Finset.range (t + 1), |m j|

/-- The constant of `moment_wsum`. -/
def momentConst (B q : ℕ) (m : ℕ → ℝ) : ℝ :=
  2 ^ q * (1 + B * (2 * q).factorial * momBound m (2 * q) ^ (2 * q))

lemma one_le_momBound (m : ℕ → ℝ) (t : ℕ) : 1 ≤ momBound m t := by
  have : 0 ≤ ∑ j ∈ Finset.range (t + 1), |m j| := Finset.sum_nonneg fun _ _ => abs_nonneg _
  unfold momBound
  linarith

lemma momentConst_nonneg (B q : ℕ) (m : ℕ → ℝ) : 0 ≤ momentConst B q m := by
  have := one_le_momBound m (2 * q)
  unfold momentConst
  positivity

lemma integral_abs_pow_le_momBound {m : ℕ → ℝ} {ν : Measure ℝ} (h : InClass m ν) {j t : ℕ} (hj : j ≤ t) :
    ∫ x, |x| ^ j ∂ν ≤ momBound m t ^ j := by
  have := h.prob
  rcases Nat.eq_zero_or_pos j with rfl | hpos
  · simp
  have h1 := one_le_momBound m t
  calc ∫ x, |x| ^ j ∂ν ≤ m j := (h.mom j).2
    _ ≤ |m j| := le_abs_self _
    _ ≤ ∑ i ∈ Finset.range (t + 1), |m i| :=
        Finset.single_le_sum (f := fun i => |m i|) (fun _ _ => abs_nonneg _) (Finset.mem_range.2 (by omega))
    _ ≤ momBound m t := by unfold momBound; linarith
    _ ≤ momBound m t ^ j := le_self_pow₀ h1 hpos.ne'

/-! ### Product moments over an index tuple -/

section Tuple

variable {n t : ℕ}

/-- How often the tuple f takes the value β. -/
def mult (f : Fin t → Fin n) (β : Fin n) : ℕ := (Finset.univ.filter (f · = β)).card

lemma mult_le (f : Fin t → Fin n) (β : Fin n) : mult f β ≤ t := by
  simpa [mult] using Finset.card_le_univ (Finset.univ.filter (f · = β))

/-- Grouping the factors of a product over the tuple by value. -/
lemma prod_comp_mult (f : Fin t → Fin n) (F : Fin n → ℝ) : ∏ l, F (f l) = ∏ β, F β ^ mult f β := by
  rw [Finset.prod_comp F f]
  refine Finset.prod_subset (Finset.subset_univ _) fun β _ hβ => ?_
  have : mult f β = 0 := by
    simpa [mult, Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem] using hβ
  change F β ^ mult f β = 1
  rw [this, pow_zero]

variable {ν : Fin n → Measure ℝ} {m : ℕ → ℝ}

lemma integrable_pow_of_class {κ : Measure ℝ} (h : InClass m κ) (k : ℕ) : Integrable (fun x : ℝ => x ^ k) κ := by
  have := (h.mom k).1
  refine (integrable_norm_iff (by fun_prop)).1 ?_
  simpa using this

lemma integrable_prod_tuple (hν : ∀ i, InClass m (ν i)) (f : Fin t → Fin n) :
    Integrable (fun w : Fin n → ℝ => ∏ l, w (f l)) (Measure.pi ν) := by
  have := fun i => (hν i).prob
  have e : (fun w : Fin n → ℝ => ∏ l, w (f l)) = fun w => ∏ β, (fun β (x : ℝ) => x ^ mult f β) β (w β) :=
    funext fun w => prod_comp_mult f w
  rw [e]
  exact Integrable.fintype_prod fun β => integrable_pow_of_class (hν β) _

lemma integral_prod_tuple [∀ i, IsProbabilityMeasure (ν i)] (f : Fin t → Fin n) :
    ∫ w, ∏ l, w (f l) ∂Measure.pi ν = ∏ β, ∫ x, x ^ mult f β ∂ν β := by
  have e : (fun w : Fin n → ℝ => ∏ l, w (f l)) = fun w => ∏ β, (fun β (x : ℝ) => x ^ mult f β) β (w β) :=
    funext fun w => prod_comp_mult f w
  rw [e]
  exact integral_fintype_prod_eq_prod (f := fun β (x : ℝ) => x ^ mult f β)

/-- A tuple with a value met exactly once has mean 0 (independence and mean 0 of that coordinate). -/
lemma integral_prod_tuple_eq_zero (hν : ∀ i, InClass m (ν i)) {f : Fin t → Fin n} {β : Fin n}
    (hβ : mult f β = 1) : ∫ w, ∏ l, w (f l) ∂Measure.pi ν = 0 := by
  have := fun i => (hν i).prob
  rw [integral_prod_tuple]
  exact Finset.prod_eq_zero (Finset.mem_univ β) (by rw [hβ]; simpa using (hν β).mean)

/-- The product moment of a tuple is at most `momBound m t ^ t`. -/
lemma abs_integral_prod_tuple_le (hν : ∀ i, InClass m (ν i)) (f : Fin t → Fin n) :
    |∫ w, ∏ l, w (f l) ∂Measure.pi ν| ≤ momBound m t ^ t := by
  have := fun i => (hν i).prob
  rw [integral_prod_tuple, Finset.abs_prod]
  calc ∏ β, |∫ x, x ^ mult f β ∂ν β| ≤ ∏ β, momBound m t ^ mult f β := by
        refine Finset.prod_le_prod₀ (fun _ _ => abs_nonneg _) fun β _ => ?_
        refine (abs_integral_le_integral_abs).trans ?_
        simp_rw [abs_pow]
        exact integral_abs_pow_le_momBound (hν β) (mult_le f β)
    _ = momBound m t ^ t := by
        rw [← prod_comp_mult f fun _ => momBound m t]
        simp
/-! ### Tuples without a singleton value -/

lemma pow_le_mul_div {a s : ℝ} (hs : 0 ≤ s) (ha : |a| ≤ s) {c : ℕ} (hc : 2 ≤ c) :
    |a| ^ c ≤ s ^ c * (a ^ 2 / s ^ 2) := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le' hc
  rcases hs.eq_or_lt with rfl | hpos
  · have : a = 0 := abs_nonpos_iff.1 ha
    simp [this]
  calc |a| ^ (d + 2) = |a| ^ d * a ^ 2 := by rw [pow_add, sq_abs]
    _ ≤ s ^ d * a ^ 2 := by gcongr
    _ = s ^ (d + 2) * (a ^ 2 / s ^ 2) := by
      field_simp
      ring

/-- A tuple whose values are all met at least twice: Π_l |a_{f l}| ≤ (Σ a²)^(t/2) Π_{β ∈ range f} a_β² / Σ a². -/
lemma prod_abs_le (a : Fin n → ℝ) {f : Fin t → Fin n} (hf : ∀ β, mult f β ≠ 1) :
    ∏ l, |a (f l)| ≤ √(∑ j, a j ^ 2) ^ t * ∏ β ∈ Finset.univ.image f, a β ^ 2 / ∑ j, a j ^ 2 := by
  classical
  set A := ∑ j, a j ^ 2 with hA
  have hA0 : 0 ≤ A := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hsq : √A ^ 2 = A := Real.sq_sqrt hA0
  have hprod : ∀ F : Fin n → ℝ, ∏ l, F (f l) = ∏ β ∈ Finset.univ.image f, F β ^ mult f β :=
    fun F => Finset.prod_comp F f
  calc ∏ l, |a (f l)| = ∏ β ∈ Finset.univ.image f, |a β| ^ mult f β := hprod fun β => |a β|
    _ ≤ ∏ β ∈ Finset.univ.image f, (√A ^ mult f β * (a β ^ 2 / A)) := by
      refine Finset.prod_le_prod₀ (fun _ _ => by positivity) fun β hβ => ?_
      obtain ⟨l, -, hl⟩ := Finset.mem_image.1 hβ
      have h1 : 0 < mult f β := Finset.card_pos.2 ⟨l, by simp [hl]⟩
      have h2 := hf β
      have hab : |a β| ≤ √A := Real.abs_le_sqrt (Finset.single_le_sum (f := fun j => a j ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ β))
      have := pow_le_mul_div (Real.sqrt_nonneg A) hab (c := mult f β) (by omega)
      rwa [hsq] at this
    _ = √A ^ t * ∏ β ∈ Finset.univ.image f, a β ^ 2 / A := by
      rw [Finset.prod_mul_distrib, ← hprod fun _ => √A]
      simp

/-- **Moments of a weighted sum of independent entries (scalar).** -/
theorem integral_wsum_pow_le (hν : ∀ i, InClass m (ν i)) (q : ℕ) (a : Fin n → ℝ) :
    Integrable (fun w : Fin n → ℝ => (∑ j, a j * w j) ^ (2 * q)) (Measure.pi ν) ∧
      ∫ w, (∑ j, a j * w j) ^ (2 * q) ∂Measure.pi ν
        ≤ (2 * q).factorial * momBound m (2 * q) ^ (2 * q) * (∑ j, a j ^ 2) ^ q := by
  have := fun i => (hν i).prob
  set A := ∑ j, a j ^ 2 with hA
  have hA0 : 0 ≤ A := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hexp : ∀ w : Fin n → ℝ, (∑ j, a j * w j) ^ (2 * q)
      = ∑ f : Fin (2 * q) → Fin n, (∏ l, a (f l)) * ∏ l, w (f l) := fun w => by
    rw [sum_pow_eq_sum_prod]
    simp_rw [Finset.prod_mul_distrib]
  simp_rw [hexp]
  have hint := fun f : Fin (2 * q) → Fin n => (integrable_prod_tuple hν f).const_mul (∏ l, a (f l))
  refine ⟨integrable_finsetSum _ fun f _ => hint f, ?_⟩
  rw [integral_finsetSum _ fun f _ => hint f]
  have hp : ∀ β, 0 ≤ a β ^ 2 / A := fun β => by positivity
  have hps : ∑ β, a β ^ 2 / A ≤ 1 := by
    rw [← Finset.sum_div]
    exact div_le_one_of_le₀ le_rfl hA0
  have hM := one_le_momBound m (2 * q)
  have hterm : ∀ f : Fin (2 * q) → Fin n, ∫ w, (∏ l, a (f l)) * ∏ l, w (f l) ∂Measure.pi ν
      ≤ momBound m (2 * q) ^ (2 * q) * √A ^ (2 * q) * ∏ β ∈ Finset.univ.image f, a β ^ 2 / A := fun f => by
    rw [integral_const_mul]
    by_cases hf : ∀ β, mult f β ≠ 1
    · calc _ ≤ |(∏ l, a (f l)) * ∫ w, ∏ l, w (f l) ∂Measure.pi ν| := le_abs_self _
        _ = (∏ l, |a (f l)|) * |∫ w, ∏ l, w (f l) ∂Measure.pi ν| := by rw [abs_mul, Finset.abs_prod]
        _ ≤ (√A ^ (2 * q) * ∏ β ∈ Finset.univ.image f, a β ^ 2 / A) * momBound m (2 * q) ^ (2 * q) :=
          mul_le_mul (prod_abs_le a hf) (abs_integral_prod_tuple_le hν f) (abs_nonneg _)
            (mul_nonneg (by positivity) (Finset.prod_nonneg fun β _ => hp β))
        _ = _ := by ring
    · push Not at hf
      obtain ⟨β, hβ⟩ := hf
      rw [integral_prod_tuple_eq_zero hν hβ, mul_zero]
      exact mul_nonneg (by positivity) (Finset.prod_nonneg fun β _ => hp β)
  calc _ ≤ ∑ f : Fin (2 * q) → Fin n, momBound m (2 * q) ^ (2 * q) * √A ^ (2 * q) *
          ∏ β ∈ Finset.univ.image f, a β ^ 2 / A := Finset.sum_le_sum fun f _ => hterm f
    _ = momBound m (2 * q) ^ (2 * q) * √A ^ (2 * q) *
          ∑ f : Fin (2 * q) → Fin n, ∏ β ∈ Finset.univ.image f, a β ^ 2 / A := by rw [Finset.mul_sum]
    _ ≤ momBound m (2 * q) ^ (2 * q) * √A ^ (2 * q) * (2 * q).factorial :=
        mul_le_mul_of_nonneg_left (sum_prod_image_le hp hps _) (by positivity)
    _ = _ := by
        rw [pow_mul √A, Real.sq_sqrt hA0]
        ring

end Tuple

/-! ### The ℝ^B-valued weighted sum -/

section Vector

variable {n B : ℕ} {ν : Fin n → Measure ℝ} {m : ℕ → ℝ}

lemma continuous_wsum (X : Fin n → Fin B → ℝ) : Continuous (wsum X) :=
  continuous_pi fun _ => continuous_finsetSum _ fun j _ => (continuous_apply j).mul continuous_const

lemma norm_pi_cases (Y : Fin B → ℝ) : ‖Y‖ = 0 ∨ ∃ b, ‖Y‖ = |Y b| := by
  rcases isEmpty_or_nonempty (Fin B) with h | h
  · left
    exact norm_eq_zero.2 (Subsingleton.elim _ _)
  · obtain ⟨b, -, hb⟩ := Finset.exists_max_image Finset.univ (fun b => ‖Y b‖) Finset.univ_nonempty
    right
    refine ⟨b, le_antisymm ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun b' => hb b' (Finset.mem_univ _)) ?_⟩
    simpa using norm_le_pi_norm Y b

lemma one_add_pow_le {y : ℝ} (hy : 0 ≤ y) (q : ℕ) : (1 + y) ^ q ≤ 2 ^ q * (1 + y ^ (2 * q)) := by
  have h2 : 0 ≤ y ^ (2 * q) := by positivity
  rcases le_total y 1 with h | h
  · calc (1 + y) ^ q ≤ 2 ^ q := pow_le_pow_left₀ (by linarith) (by linarith) q
      _ ≤ 2 ^ q * (1 + y ^ (2 * q)) := le_mul_of_one_le_right (by positivity) (by linarith)
  · calc (1 + y) ^ q ≤ (2 * y) ^ q := pow_le_pow_left₀ (by linarith) (by linarith) q
      _ = 2 ^ q * y ^ q := mul_pow _ _ _
      _ ≤ 2 ^ q * (1 + y ^ (2 * q)) := by
        refine mul_le_mul_of_nonneg_left ?_ (by positivity)
        have := pow_le_pow_right₀ h (show q ≤ 2 * q by omega)
        linarith

/-- Pointwise: (1 + ‖Y‖)^q ≤ 2^q (1 + Σ_b Y_b^(2q)). -/
lemma one_add_norm_pow_le (Y : Fin B → ℝ) (q : ℕ) : (1 + ‖Y‖) ^ q ≤ 2 ^ q * (1 + ∑ b, Y b ^ (2 * q)) := by
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · simp
  refine (one_add_pow_le (norm_nonneg Y) q).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
  have hev : ∀ b, 0 ≤ Y b ^ (2 * q) := fun b => (even_two_mul q).pow_nonneg _
  rcases norm_pi_cases Y with h | ⟨b, h⟩
  · rw [h, zero_pow (by omega)]
    linarith [Finset.sum_nonneg fun b (_ : b ∈ Finset.univ) => hev b]
  · rw [h, pow_mul, sq_abs, ← pow_mul]
    linarith [Finset.single_le_sum (f := fun b => Y b ^ (2 * q)) (fun b _ => hev b) (Finset.mem_univ b)]

/-- Coordinate b of the weighted sum, as a scalar weighted sum with weights X_j b. -/
lemma wsum_apply_eq (X : Fin n → Fin B → ℝ) (b : Fin B) (w : Fin n → ℝ) :
    wsum X w b = ∑ j, X j b * w j :=
  Finset.sum_congr rfl fun _ _ => mul_comm _ _

/-- **Moments of the weighted sum.** -/
theorem moment_wsum (hν : ∀ i, InClass m (ν i)) (q : ℕ) (X : Fin n → Fin B → ℝ) :
    Integrable (fun w => (1 + ‖wsum X w‖) ^ q) (Measure.pi ν) ∧
      ∫ w, (1 + ‖wsum X w‖) ^ q ∂Measure.pi ν ≤ momentConst B q m * (1 + ∑ j, ‖X j‖ ^ 2) ^ q := by
  have := fun i => (hν i).prob
  set S := ∑ j, ‖X j‖ ^ 2 with hSdef
  have hS : 0 ≤ S := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hcoord : ∀ b, Integrable (fun w => wsum X w b ^ (2 * q)) (Measure.pi ν) ∧
      ∫ w, wsum X w b ^ (2 * q) ∂Measure.pi ν
        ≤ (2 * q).factorial * momBound m (2 * q) ^ (2 * q) * (1 + S) ^ q := fun b => by
    have h := integral_wsum_pow_le hν q (fun j => X j b)
    simp_rw [wsum_apply_eq X b]
    refine ⟨h.1, h.2.trans ?_⟩
    have hsum : ∑ j, X j b ^ 2 ≤ 1 + S := by
      have : ∑ j, X j b ^ 2 ≤ S := Finset.sum_le_sum fun j _ => by
        have := norm_le_pi_norm (X j) b
        rw [Real.norm_eq_abs] at this
        simpa using sq_le_sq' (by linarith [abs_nonneg (X j b), neg_abs_le (X j b)]) (by linarith [le_abs_self (X j b)])
      linarith
    have := one_le_momBound m (2 * q)
    gcongr
  have hdom : Integrable (fun w => 2 ^ q * (1 + ∑ b, wsum X w b ^ (2 * q))) (Measure.pi ν) :=
    ((integrable_const 1).add (integrable_finsetSum _ fun b _ => (hcoord b).1)).const_mul _
  have hint : Integrable (fun w => (1 + ‖wsum X w‖) ^ q) (Measure.pi ν) := by
    refine hdom.mono' ((continuous_const.add (continuous_norm.comp (continuous_wsum X))).pow q).aestronglyMeasurable
      (ae_of_all _ fun w => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    exact one_add_norm_pow_le _ q
  refine ⟨hint, (integral_mono hint hdom fun w => one_add_norm_pow_le _ q).trans ?_⟩
  rw [integral_const_mul, integral_add (integrable_const _) (integrable_finsetSum _ fun b _ => (hcoord b).1),
    integral_finsetSum _ fun b _ => (hcoord b).1, integral_const]
  simp only [probReal_univ, one_smul]
  have hsum : ∑ b, ∫ w, wsum X w b ^ (2 * q) ∂Measure.pi ν
      ≤ B * ((2 * q).factorial * momBound m (2 * q) ^ (2 * q) * (1 + S) ^ q) := by
    refine (Finset.sum_le_sum fun b _ => (hcoord b).2).trans ?_
    simp
  have hK : 0 ≤ (2 * q).factorial * momBound m (2 * q) ^ (2 * q) := by
    have := one_le_momBound m (2 * q)
    positivity
  have h1 : (1 : ℝ) ≤ (1 + S) ^ q := one_le_pow₀ (by linarith)
  unfold momentConst
  set K := (2 * q).factorial * momBound m (2 * q) ^ (2 * q) with hKdef
  have hBK : 0 ≤ B * K := by positivity
  calc 2 ^ q * (1 + ∑ b, ∫ w, wsum X w b ^ (2 * q) ∂Measure.pi ν)
      ≤ 2 ^ q * (1 + B * K * (1 + S) ^ q) := by
        rw [← mul_assoc]
        gcongr
        linarith
    _ ≤ 2 ^ q * ((1 + B * K) * (1 + S) ^ q) := by
        gcongr
        nlinarith
    _ = _ := by
        rw [hKdef]
        ring

end Vector

end TensorEngine.Programs.Univ
