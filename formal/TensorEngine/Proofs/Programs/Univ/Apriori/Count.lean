/- SMC counting (task 41, Golikov-Yang I.4): the weighted bound `Σ_{f : Fin t → Fin n} Π_{β ∈ range f} p_β ≤ t!` for
   weights p ≥ 0 of total mass ≤ 1, its case `Σ_f n^{-|range f|} ≤ q!`, the resulting moment bound
   `E(Σ_β x_β)^q ≤ C q!` from the product-moment bound `C n^{-|range f|}`, and `2|range f| ≤ q + #{β : |f⁻¹ β| = 1}`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Univ

section Weighted

variable {n : ℕ} {p : Fin n → ℝ}

/-- Prepending a value to a tuple whose range is S costs at most a factor |S| + 1 ≤ t + 1. -/
private lemma sum_cons_prod_image_le (hp : ∀ β, 0 ≤ p β) (hs : ∑ β, p β ≤ 1) (t : ℕ) (g : Fin t → Fin n) :
    ∑ v : Fin n, ∏ β ∈ Finset.univ.image (Fin.cons v g : Fin (t + 1) → Fin n), p β
      ≤ (t + 1) * ∏ β ∈ Finset.univ.image g, p β := by
  classical
  set S := Finset.univ.image g with hS
  have himg : ∀ v : Fin n, Finset.univ.image (Fin.cons v g : Fin (t + 1) → Fin n) = insert v S := fun v => by
    ext b
    simp only [hS, Finset.mem_image, Finset.mem_univ, true_and, Finset.mem_insert, Fin.exists_fin_succ,
      Fin.cons_zero, Fin.cons_succ]
    exact or_congr_left eq_comm
  have hcard : (S.card : ℝ) ≤ t := by exact_mod_cast Finset.card_image_le.trans (by simp)
  have hS0 : 0 ≤ ∏ β ∈ S, p β := Finset.prod_nonneg fun β _ => hp β
  have hterm : ∀ v : Fin n, ∏ β ∈ Finset.univ.image (Fin.cons v g : Fin (t + 1) → Fin n), p β
      ≤ ((if v ∈ S then 1 else 0) + p v) * ∏ β ∈ S, p β := fun v => by
    rw [himg]
    have h : ∏ β ∈ insert v S, p β = (if v ∈ S then 1 else p v) * ∏ β ∈ S, p β := by
      by_cases h : v ∈ S
      · simp [Finset.insert_eq_of_mem h, h]
      · simp [Finset.prod_insert h, h]
    rw [h]
    refine mul_le_mul_of_nonneg_right ?_ hS0
    split_ifs <;> linarith [hp v]
  calc _ ≤ ∑ v : Fin n, ((if v ∈ S then 1 else 0) + p v) * ∏ β ∈ S, p β := Finset.sum_le_sum fun v _ => hterm v
    _ = (S.card + ∑ v, p v) * ∏ β ∈ S, p β := by
      rw [← Finset.sum_mul, Finset.sum_add_distrib, Finset.sum_boole]
      simp
    _ ≤ (t + 1) * ∏ β ∈ S, p β := mul_le_mul_of_nonneg_right (by linarith) hS0

/-- **Weighted counting bound.** -/
theorem sum_prod_image_le (hp : ∀ β, 0 ≤ p β) (hs : ∑ β, p β ≤ 1) (t : ℕ) :
    ∑ f : Fin t → Fin n, ∏ β ∈ Finset.univ.image f, p β ≤ t.factorial := by
  induction t with
  | zero => simp
  | succ t ih =>
    have hequiv : ∑ f : Fin (t + 1) → Fin n, ∏ β ∈ Finset.univ.image f, p β
        = ∑ g : Fin t → Fin n, ∑ v : Fin n, ∏ β ∈ Finset.univ.image (Fin.cons v g : Fin (t + 1) → Fin n), p β := by
      rw [← (Fin.consEquiv fun _ : Fin (t + 1) => Fin n).sum_comp, Fintype.sum_prod_type, Finset.sum_comm]
      rfl
    rw [hequiv, Nat.factorial_succ, Nat.cast_mul]
    calc _ ≤ ∑ g : Fin t → Fin n, ((t : ℝ) + 1) * ∏ β ∈ Finset.univ.image g, p β :=
          Finset.sum_le_sum fun g _ => sum_cons_prod_image_le hp hs t g
      _ = ((t : ℝ) + 1) * ∑ g : Fin t → Fin n, ∏ β ∈ Finset.univ.image g, p β := by rw [Finset.mul_sum]
      _ ≤ ((t + 1 : ℕ) : ℝ) * (t.factorial : ℝ) := by
          push_cast
          exact mul_le_mul_of_nonneg_left ih (by positivity)

end Weighted

/-- The SMC counting bound: `Σ_f n^{-|range f|} ≤ q!` (the weights `p β = 1/n`). -/
theorem sum_inv_pow_card_image_le {n : ℕ} (hn : 1 ≤ n) (q : ℕ) :
    ∑ f : Fin q → Fin n, ((n : ℝ)⁻¹) ^ (Finset.univ.image f).card ≤ q.factorial := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  simpa using sum_prod_image_le (p := fun _ : Fin n => (n : ℝ)⁻¹) (fun _ => inv_nonneg.2 hn0.le)
    (by simp [hn0.ne']) q

/-- The power of a sum as the sum over all index tuples of the products. -/
theorem sum_pow_eq_sum_prod {n : ℕ} {R : Type*} [CommSemiring R] (x : Fin n → R) (q : ℕ) :
    (∑ β, x β) ^ q = ∑ f : Fin q → Fin n, ∏ l, x (f l) := by
  rw [← Fin.prod_const, Finset.prod_univ_sum]
  simp [Fintype.piFinset_univ]

/-- A product-moment bound `C n^{-|range f|}` on every index tuple bounds the `q`-th moment of the sum by `C q!`. -/
theorem integral_sum_pow_le {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {n : ℕ} (hn : 1 ≤ n)
    (x : Fin n → Ω → ℝ) (q : ℕ) (C : ℝ) (hint : ∀ f : Fin q → Fin n, Integrable (fun ω => ∏ l, x (f l) ω) P)
    (h : ∀ f : Fin q → Fin n, |∫ ω, ∏ l, x (f l) ω ∂P| ≤ C * ((n : ℝ)⁻¹) ^ (Finset.univ.image f).card) :
    ∫ ω, (∑ β, x β ω) ^ q ∂P ≤ C * q.factorial := by
  simp_rw [sum_pow_eq_sum_prod]
  rw [integral_finsetSum _ fun f _ => hint f]
  calc ∑ f : Fin q → Fin n, ∫ ω, ∏ l, x (f l) ω ∂P
      ≤ ∑ f : Fin q → Fin n, C * ((n : ℝ)⁻¹) ^ (Finset.univ.image f).card :=
        Finset.sum_le_sum fun f _ => (le_abs_self _).trans (h f)
    _ = C * ∑ f : Fin q → Fin n, ((n : ℝ)⁻¹) ^ (Finset.univ.image f).card := by rw [Finset.mul_sum]
    _ ≤ C * q.factorial := by
        refine mul_le_mul_of_nonneg_left (sum_inv_pow_card_image_le hn q) ?_
        have h0 := (abs_nonneg _).trans (h fun _ => ⟨0, hn⟩)
        have hpos : (0 : ℝ) < ((n : ℝ)⁻¹) ^ (Finset.univ.image fun _ : Fin q => (⟨0, hn⟩ : Fin n)).card :=
          pow_pos (inv_pos.mpr (by exact_mod_cast hn)) _
        exact nonneg_of_mul_nonneg_left h0 hpos

/-- Every value met once or at least twice: `2|range f| ≤ q + #{singletons}`. -/
theorem two_mul_card_image_le {q n : ℕ} (f : Fin q → Fin n) :
    2 * (Finset.univ.image f).card
      ≤ q + (Finset.univ.filter fun β => (Finset.univ.filter (f · = β)).card = 1).card := by
  set A := Finset.univ.filter fun β => (Finset.univ.filter (f · = β)).card = 1 with hA
  set I := Finset.univ.image f with hI
  have hAI : A ⊆ I := by
    intro β hβ
    have h1 : (Finset.univ.filter (f · = β)).card = 1 := (Finset.mem_filter.mp hβ).2
    obtain ⟨a, ha⟩ := Finset.card_eq_one.mp h1
    have : a ∈ Finset.univ.filter (f · = β) := by simp [ha]
    simpa [hI] using ⟨a, (Finset.mem_filter.mp this).2⟩
  have hq : q = ∑ β ∈ I, (Finset.univ.filter (f · = β)).card := by
    simpa using Finset.card_eq_sum_card_image f (Finset.univ : Finset (Fin q))
  have hsplit : ∑ β ∈ I, (Finset.univ.filter (f · = β)).card
      = ∑ β ∈ A, (Finset.univ.filter (f · = β)).card + ∑ β ∈ I \ A, (Finset.univ.filter (f · = β)).card := by
    rw [← Finset.sum_sdiff hAI, add_comm]
  have hA1 : ∑ β ∈ A, (Finset.univ.filter (f · = β)).card = A.card := by
    rw [Finset.card_eq_sum_ones]
    exact Finset.sum_congr rfl fun β hβ => (Finset.mem_filter.mp hβ).2
  have hrest : 2 * (I \ A).card ≤ ∑ β ∈ I \ A, (Finset.univ.filter (f · = β)).card := by
    rw [mul_comm, ← smul_eq_mul]
    apply Finset.card_nsmul_le_sum
    intro β hβ
    obtain ⟨hβI, hβA⟩ := Finset.mem_sdiff.mp hβ
    obtain ⟨a, -, ha⟩ := Finset.mem_image.mp hβI
    have hpos : 0 < (Finset.univ.filter (f · = β)).card :=
      Finset.card_pos.mpr ⟨a, by simp [ha]⟩
    have hne : (Finset.univ.filter (f · = β)).card ≠ 1 := fun h => hβA (by simp [hA, h])
    omega
  have hcard : I.card = A.card + (I \ A).card := by
    rw [Finset.card_sdiff_of_subset hAI]
    have := Finset.card_le_card hAI
    omega
  omega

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

end TensorEngine.Programs.Univ
