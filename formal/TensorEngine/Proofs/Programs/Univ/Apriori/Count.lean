/- SMC counting (task 41, Golikov-Yang I.4): `Σ_{f : Fin q → Fin n} n^{-|range f|} ≤ q!`, the resulting moment bound
   `E(Σ_β x_β)^q ≤ C q!` from the product-moment bound `C n^{-|range f|}`, and `2|range f| ≤ q + #{β : |f⁻¹ β| = 1}`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Univ

/-- Inductive step of `sum_inv_pow_card_image_le`: prepending a value costs at most a factor `q + 1`. -/
private theorem sum_cons_inv_pow_le {n : ℕ} (hn : 1 ≤ n) (q : ℕ) (g : Fin q → Fin n) :
    ∑ v : Fin n, ((n : ℝ)⁻¹) ^ (Finset.univ.image (Fin.cons v g : Fin (q + 1) → Fin n)).card
      ≤ (q + 1) * ((n : ℝ)⁻¹) ^ (Finset.univ.image g).card := by
  set S := Finset.univ.image g with hS
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have himg : ∀ v : Fin n, Finset.univ.image (Fin.cons v g : Fin (q + 1) → Fin n) = insert v S := by
    intro v
    ext b
    simp only [hS, Finset.mem_image, Finset.mem_univ, true_and, Finset.mem_insert, Fin.exists_fin_succ,
      Fin.cons_zero, Fin.cons_succ]
    exact or_congr_left eq_comm
  have hcard : S.card ≤ q := Finset.card_image_le.trans (by simp)
  have hterm : ∀ v : Fin n,
      ((n : ℝ)⁻¹) ^ (Finset.univ.image (Fin.cons v g : Fin (q + 1) → Fin n)).card
        = if v ∈ S then ((n : ℝ)⁻¹) ^ S.card else ((n : ℝ)⁻¹) ^ S.card * (n : ℝ)⁻¹ := by
    intro v
    rw [himg]
    split_ifs with h
    · rw [Finset.insert_eq_of_mem h]
    · rw [Finset.card_insert_of_notMem h, pow_succ]
  simp_rw [hterm]
  rw [Finset.sum_ite, Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul]
  have hfilt : (Finset.univ.filter fun v : Fin n => v ∈ S) = S := by
    ext; simp
  have hfilt' : (Finset.univ.filter fun v : Fin n => v ∉ S).card = n - S.card := by
    rw [Finset.filter_not, Finset.card_sdiff_of_subset (Finset.subset_univ _), hfilt]
    simp [Finset.card_univ]
  rw [hfilt, hfilt']
  have hSn : S.card ≤ n := (Finset.card_le_univ S).trans (by simp)
  have hsub : ((n - S.card : ℕ) : ℝ) = n - S.card := Nat.cast_sub hSn
  rw [hsub]
  have hpos : (0 : ℝ) < ((n : ℝ)⁻¹) ^ S.card := pow_pos (inv_pos.mpr hnpos) _
  have hq : (S.card : ℝ) ≤ q := by exact_mod_cast hcard
  have hrest : (n - (S.card : ℝ)) * (n : ℝ)⁻¹ ≤ 1 := by
    rw [← div_eq_mul_inv, div_le_one hnpos]
    linarith [(Nat.cast_nonneg S.card : (0 : ℝ) ≤ S.card)]
  have hrest0 : 0 ≤ (n - (S.card : ℝ)) * (n : ℝ)⁻¹ := by
    refine mul_nonneg ?_ (inv_pos.mpr hnpos).le
    have : (S.card : ℝ) ≤ n := by exact_mod_cast hSn
    linarith
  calc (S.card : ℝ) * ((n : ℝ)⁻¹) ^ S.card + (n - (S.card : ℝ)) * (((n : ℝ)⁻¹) ^ S.card * (n : ℝ)⁻¹)
      = ((S.card : ℝ) + (n - (S.card : ℝ)) * (n : ℝ)⁻¹) * ((n : ℝ)⁻¹) ^ S.card := by ring
    _ ≤ ((q : ℝ) + 1) * ((n : ℝ)⁻¹) ^ S.card := by
      apply mul_le_mul_of_nonneg_right _ hpos.le
      linarith

/-- The SMC counting bound: `Σ_f n^{-|range f|} ≤ q!`. -/
theorem sum_inv_pow_card_image_le {n : ℕ} (hn : 1 ≤ n) (q : ℕ) :
    ∑ f : Fin q → Fin n, ((n : ℝ)⁻¹) ^ (Finset.univ.image f).card ≤ q.factorial := by
  induction q with
  | zero => simp
  | succ q ih =>
    have hequiv : ∑ f : Fin (q + 1) → Fin n, ((n : ℝ)⁻¹) ^ (Finset.univ.image f).card
        = ∑ g : Fin q → Fin n, ∑ v : Fin n,
            ((n : ℝ)⁻¹) ^ (Finset.univ.image (Fin.cons v g : Fin (q + 1) → Fin n)).card := by
      rw [← (Fin.consEquiv fun _ : Fin (q + 1) => Fin n).sum_comp, Fintype.sum_prod_type, Finset.sum_comm]
      rfl
    rw [hequiv, Nat.factorial_succ, Nat.cast_mul]
    calc ∑ g : Fin q → Fin n, ∑ v : Fin n,
            ((n : ℝ)⁻¹) ^ (Finset.univ.image (Fin.cons v g : Fin (q + 1) → Fin n)).card
        ≤ ∑ g : Fin q → Fin n, ((q : ℝ) + 1) * ((n : ℝ)⁻¹) ^ (Finset.univ.image g).card :=
          Finset.sum_le_sum fun g _ => sum_cons_inv_pow_le hn q g
      _ = ((q : ℝ) + 1) * ∑ g : Fin q → Fin n, ((n : ℝ)⁻¹) ^ (Finset.univ.image g).card := by
          rw [Finset.mul_sum]
      _ ≤ ((q + 1 : ℕ) : ℝ) * (q.factorial : ℝ) := by
          push_cast
          exact mul_le_mul_of_nonneg_left ih (by positivity)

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

end TensorEngine.Programs.Univ
