/- A nondegenerate NE⊗OR⊤ witness: one matrix W used forward, transposed, forward (K = 3, σ ≡ 1), κ(t) = 1/(1 + t²):
     h⁰ = 1, g⁰ = W h⁰/√n;   h¹_α = n⁻¹ Σ_β κ(g⁰_α − g⁰_β), g¹ = Wᵀ h¹/√n;
     h²_α = n⁻² Σ_(β,γ) κ(g¹_α − g¹_β) κ(g⁰_β − g¹_γ), g² = W h²/√n.
   Registers 1 and 2 couple every pair (triple) of rows. The kernels are pseudo-Lipschitz (`kernW_pl`) with values in
   (0, 1], so every frozen register is positive (`frz_kernW_pos`). -/
import TensorEngine.Proofs.Programs.Outer.Embed
import TensorEngine.Proofs.Programs.Outer.Limit

open Finset

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PLn)

/-- κ(t) = 1/(1 + t²). -/
def kap (t : ℝ) : ℝ := 1 / (1 + t ^ 2)

lemma kap_pos (t : ℝ) : 0 < kap t := by
  unfold kap
  positivity

lemma kap_le_one (t : ℝ) : kap t ≤ 1 :=
  (div_le_one (by positivity)).2 (by nlinarith [sq_nonneg t])

/-- κ is 1-Lipschitz. -/
lemma abs_kap_sub_le (s t : ℝ) : |kap s - kap t| ≤ |s - t| := by
  have hs : 0 < 1 + s ^ 2 := by positivity
  have ht : 0 < 1 + t ^ 2 := by positivity
  have key : |s + t| ≤ (1 + s ^ 2) * (1 + t ^ 2) := by
    nlinarith [abs_add_le s t, sq_abs s, sq_abs t, sq_nonneg (|s| - 1), sq_nonneg (|t| - 1),
      mul_nonneg (sq_nonneg s) (sq_nonneg t)]
  have e : kap s - kap t = -((s - t) * (s + t)) / ((1 + s ^ 2) * (1 + t ^ 2)) := by
    unfold kap
    field_simp
    ring
  rw [e, abs_div, abs_neg, abs_mul, abs_of_pos (mul_pos hs ht), div_le_iff₀ (mul_pos hs ht)]
  exact mul_le_mul_of_nonneg_left key (abs_nonneg _)

lemma abs_kap_sub_sub_le (a c a' c' : ℝ) : |kap (a - c) - kap (a' - c')| ≤ |a - a'| + |c - c'| := by
  refine (abs_kap_sub_le _ _).trans ?_
  rw [show a - c - (a' - c') = (a - a') - (c - c') by ring]
  exact abs_sub _ _

lemma abs_mul_sub_mul_le {a a' c c' : ℝ} (hc : |c| ≤ 1) (ha' : |a'| ≤ 1) :
    |a * c - a' * c'| ≤ |a - a'| + |c - c'| := by
  rw [show a * c - a' * c' = (a - a') * c + a' * (c - c') by ring]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) hc
  · rw [abs_mul]
    exact mul_le_of_le_one_left (abs_nonneg _) ha'

/-- Coordinate i of summed row l (0 out of range). -/
def rdr {r m : ℕ} (v : Fin r → Fin m → ℝ) (l i : ℕ) : ℝ := if h : l < r then rd (v ⟨l, h⟩) i else 0

lemma abs_rd_le {m : ℕ} (u : Fin m → ℝ) (i : ℕ) : |rd u i| ≤ ‖u‖ := by
  unfold rd
  split_ifs with h
  · exact (Real.norm_eq_abs _).symm.le.trans (norm_le_pi_norm u _)
  · simp

lemma rd_sub {m : ℕ} (u u' : Fin m → ℝ) (i : ℕ) : rd u i - rd u' i = rd (u - u') i := by
  unfold rd
  split_ifs <;> simp

section Reads

variable {m r : ℕ} (x y : (Fin m → ℝ) × (Fin r → Fin m → ℝ))

lemma abs_rd_fst_sub (i : ℕ) : |rd x.1 i - rd y.1 i| ≤ ‖x - y‖ := by
  rw [rd_sub]
  exact (abs_rd_le _ _).trans (norm_fst_le (x - y))

lemma abs_rdr_snd_sub (l i : ℕ) : |rdr x.2 l i - rdr y.2 l i| ≤ ‖x - y‖ := by
  unfold rdr
  split_ifs with h
  · rw [rd_sub]
    exact (abs_rd_le _ _).trans ((norm_le_pi_norm (x.2 - y.2) ⟨l, h⟩).trans (norm_snd_le (x - y)))
  · simp

end Reads

/-- Orders of the witness: line 1 has one summed row, line 2 two. -/
def ordW (b : ℕ) : ℕ := if b = 1 then 1 else if b = 2 then 2 else 0

/-- Kernels of the witness (1 on line 0 and beyond line 2); in R = (g^(<b), h^(<b)), g⁰ is coordinate 0, g¹ is 1. -/
def kernW : Kern ordW := fun b u v =>
  if b = 1 then kap (rd u 0 - rdr v 0 0)
  else if b = 2 then kap (rd u 1 - rdr v 0 1) * kap (rdr v 0 0 - rdr v 1 1)
  else 1

/-- Orientations of the witness: line 1 uses Wᵀ. -/
def trW (b : ℕ) : Bool := decide (b = 1)

lemma kernW_mem (b : ℕ) (u : Fin (b + b) → ℝ) (v : Fin (ordW b) → Fin (b + b) → ℝ) :
    0 < kernW b u v ∧ kernW b u v ≤ 1 := by
  unfold kernW
  split_ifs
  · exact ⟨kap_pos _, kap_le_one _⟩
  · exact ⟨mul_pos (kap_pos _) (kap_pos _),
      (mul_le_mul (kap_le_one _) (kap_le_one _) (kap_pos _).le zero_le_one).trans_eq (one_mul 1)⟩
  · exact ⟨one_pos, le_rfl⟩

lemma abs_kap_le_one (t : ℝ) : |kap t| ≤ 1 := by
  rw [abs_of_pos (kap_pos t)]
  exact kap_le_one t

lemma kernW_pl : KernPL ordW kernW := fun b => by
  by_cases h1 : b = 1
  · refine ⟨2, 0, fun x y => ?_⟩
    simp only [kernW, ite_eq_left h1, pow_zero, mul_one]
    have := abs_rd_fst_sub x y 0
    have := abs_rdr_snd_sub x y 0 0
    linarith [abs_kap_sub_sub_le (rd x.1 0) (rdr x.2 0 0) (rd y.1 0) (rdr y.2 0 0)]
  by_cases h2 : b = 2
  · refine ⟨4, 0, fun x y => ?_⟩
    simp only [kernW, ite_eq_right h1, ite_eq_left h2, pow_zero, mul_one]
    have := abs_mul_sub_mul_le (a := kap (rd x.1 1 - rdr x.2 0 1)) (a' := kap (rd y.1 1 - rdr y.2 0 1))
      (c := kap (rdr x.2 0 0 - rdr x.2 1 1)) (c' := kap (rdr y.2 0 0 - rdr y.2 1 1)) (abs_kap_le_one _)
      (abs_kap_le_one _)
    have := abs_rd_fst_sub x y 1
    have := abs_rdr_snd_sub x y 0 1
    have := abs_rdr_snd_sub x y 0 0
    have := abs_rdr_snd_sub x y 1 1
    linarith [abs_kap_sub_sub_le (rd x.1 1) (rdr x.2 0 1) (rd y.1 1) (rdr y.2 0 1),
      abs_kap_sub_sub_le (rdr x.2 0 0) (rdr x.2 1 1) (rdr y.2 0 0) (rdr y.2 1 1)]
  · exact ⟨0, 0, fun x y => by simp [kernW, h1, h2]⟩

/-- **The witness is nondegenerate**: every frozen register lies in (0, 1]. -/
theorem frz_kernW_pos (K b : ℕ) (u : Fin b → ℝ) :
    0 < frz (fun _ => (0 : Fin 1)) trW (fun _ => 1) ordW kernW K b u ∧
      frz (fun _ => (0 : Fin 1)) trW (fun _ => 1) ordW kernW K b u ≤ 1 :=
  frz_pos ordW kernW kernW_pl K (kernW_mem b) u

/-! ### The registers -/

variable {n a : ℕ}

lemma rd_row (G : Fin n → Fin a → ℝ) {b : ℕ} (hb : b ≤ a) {i : ℕ} (hi : i < b) (γ : Fin n) :
    rd (row ordW kernW G b hb γ) i = rd (G γ) i := by
  rw [row, rd_append_left _ _ hi, rd_of_lt _ (hi.trans_le hb)]
  rfl

lemma rdr_row (G : Fin n → Fin a → ℝ) {b : ℕ} (hb : b ≤ a) (β : Fin (ordW b) → Fin n) {l : ℕ} (hl : l < ordW b)
    (i : ℕ) : rdr (fun l => row ordW kernW G b hb (β l)) l i = rd (row ordW kernW G b hb (β ⟨l, hl⟩)) i :=
  dite_eq_left hl

lemma sum_fin_two {m : ℕ} (hm : m = 2) (F : Fin n → Fin n → ℝ) :
    ∑ β : Fin m → Fin n, F (β ⟨0, by omega⟩) (β ⟨1, by omega⟩) = ∑ i, ∑ j, F i j := by
  subst hm
  rw [← Fintype.sum_prod_type']
  exact Fintype.sum_equiv (piFinTwoEquiv fun _ => Fin n) _ _ fun β => rfl

/-- Register 1 is n⁻¹ Σ_β κ(g⁰_α − g⁰_β). -/
lemma reg_kernW_one (G : Fin n → Fin a → ℝ) (ha : 1 ≤ a) (α : Fin n) :
    reg ordW kernW G 1 α = (∑ β, kap (rd (G α) 0 - rd (G β) 0)) / n := by
  have ho : ordW 1 = 1 := ite_eq_left rfl
  have e : ∀ β : Fin (ordW 1) → Fin n, kernW 1 (row ordW kernW G 1 ha α) (fun l => row ordW kernW G 1 ha (β l))
      = kap (rd (G α) 0 - rd (G (β ⟨0, by omega⟩)) 0) := fun β => by
    rw [kernW, ite_eq_left rfl, rdr_row G ha β (by omega), rd_row G ha one_pos, rd_row G ha one_pos]
  rw [reg_of_le ordW kernW G ha α, sum_congr rfl fun β _ => e β,
    sum_fin_one ho (fun γ => kap (rd (G α) 0 - rd (G γ) 0)), ho, pow_one]

/-- Register 2 is n⁻² Σ_(β,γ) κ(g¹_α − g¹_β) κ(g⁰_β − g¹_γ). -/
lemma reg_kernW_two (G : Fin n → Fin a → ℝ) (ha : 2 ≤ a) (α : Fin n) :
    reg ordW kernW G 2 α
      = (∑ β, ∑ γ, kap (rd (G α) 1 - rd (G β) 1) * kap (rd (G β) 0 - rd (G γ) 1)) / n ^ 2 := by
  have ho : ordW 2 = 2 := by decide
  have e : ∀ β : Fin (ordW 2) → Fin n, kernW 2 (row ordW kernW G 2 ha α) (fun l => row ordW kernW G 2 ha (β l))
      = kap (rd (G α) 1 - rd (G (β ⟨0, by omega⟩)) 1)
        * kap (rd (G (β ⟨0, by omega⟩)) 0 - rd (G (β ⟨1, by omega⟩)) 1) := fun β => by
    rw [kernW, ite_eq_right (by decide), ite_eq_left rfl, rdr_row G ha β (by omega), rdr_row G ha β (by omega),
      rdr_row G ha β (by omega), rd_row G ha (by omega), rd_row G ha (by omega), rd_row G ha (by omega),
      rd_row G ha (by omega)]
  rw [reg_of_le ordW kernW G ha α, sum_congr rfl fun β _ => e β,
    sum_fin_two ho (fun β γ => kap (rd (G α) 1 - rd (G β) 1) * kap (rd (G β) 0 - rd (G γ) 1)), ho]

end TensorEngine.Programs.Outer
