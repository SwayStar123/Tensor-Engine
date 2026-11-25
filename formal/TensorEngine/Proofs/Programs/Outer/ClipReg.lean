/- NE⊗OR⊤ programs, registers under clipping: registers are row-equivariant for every kernel (`reg_perm`); a
   V-statistic averages each summed row uniformly (`sum_coord`), so register gaps between two kernels and two
   arrays are controlled by the G-var gaps and the kernel gaps when one kernel is globally Lipschitz
   (`vn_reg_sub_le`: registers of a Lipschitz kernel are Lipschitz in Euclidean norm); with a bounded kernel they
   are bounded (`abs_reg_le`). -/
import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.Programs.ClipMom.Profile
import TensorEngine.Proofs.Programs.Outer.Lang
import TensorEngine.Proofs.Programs.Outer.Vstat

open Finset

noncomputable section

namespace TensorEngine.Programs.Outer

open ClipMom (vn vn_nonneg)

variable {r : ℕ → ℕ} {n : ℕ}

/-- **Row equivariance of registers**, any kernel. -/
lemma reg_perm (ψ : Kern r) {a : ℕ} (π : Equiv.Perm (Fin n)) (G : Fin n → Fin a → ℝ) :
    ∀ b, reg r ψ (fun i => G (π i)) b = fun i => reg r ψ G b (π i) := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  by_cases h : b ≤ a
  · have hrow : ∀ γ, row r ψ (fun i => G (π i)) b h γ = row r ψ G b h (π γ) := fun γ => by
      unfold row
      congr 1
      funext c
      rw [ih c c.isLt]
    funext α
    rw [reg_of_le r ψ _ h, reg_of_le r ψ G h]
    simp only [hrow]
    congr 1
    exact Fintype.sum_equiv (Equiv.arrowCongr (Equiv.refl _) π) _ _ fun β => rfl
  · funext α
    rw [reg_eq, dite_eq_right h, reg_eq, dite_eq_right h]
    rfl

/-- Each summed row of a V-statistic is uniform: Σ_β g(β_l) = n^(r-1) Σ_γ g(γ). -/
lemma sum_coord (g : Fin n → ℝ) : ∀ (m : ℕ) (l : Fin m), ∑ β : Fin m → Fin n, g (β l) = (n : ℝ) ^ (m - 1) * ∑ γ, g γ
  | 0, l => l.elim0
  | m + 1, l => by
    rw [← (Fin.consEquiv fun _ => Fin n).sum_comp, Fintype.sum_prod_type]
    refine Fin.cases ?_ (fun l' => ?_) l
    · simp only [Fin.consEquiv_apply, Fin.cons_zero, sum_const, card_univ, Fintype.card_fun, Fintype.card_fin,
        nsmul_eq_mul, Nat.cast_pow, Nat.add_sub_cancel, mul_sum]
    · simp only [Fin.consEquiv_apply, Fin.cons_succ]
      rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, sum_coord g m l']
      have hm : m - 1 + 1 = m := Nat.sub_add_cancel (Nat.one_le_iff_ne_zero.2 fun h => (h ▸ l').elim0)
      rw [Nat.add_sub_cancel, ← mul_assoc, ← pow_succ', hm]

/-- The joint norm is at most the sum of the parts' norms. -/
lemma norm_joint_le {m k : ℕ} (u : Fin m → ℝ) (w : Fin k → Fin m → ℝ) : ‖(u, w)‖ ≤ ‖u‖ + ∑ l, ‖w l‖ := by
  rw [Prod.norm_def]
  have hs : 0 ≤ ∑ l, ‖w l‖ := sum_nonneg fun _ _ => norm_nonneg _
  refine max_le (by linarith) ((pi_norm_le_iff_of_nonneg (by positivity)).2 fun l => ?_)
  exact (single_le_sum (fun l _ => norm_nonneg (w l)) (mem_univ l)).trans (by linarith [norm_nonneg u])

/-- Rows of two arrays (and two kernels) differ by the G-var gaps and the earlier register gaps. -/
lemma norm_row_sub_le (ψ ψ' : Kern r) {a b : ℕ} (G G' : Fin n → Fin a → ℝ) (h : b ≤ a) (γ : Fin n) :
    ‖row r ψ G b h γ - row r ψ' G' b h γ‖ ≤
      ∑ c, |G γ c - G' γ c| + ∑ c ∈ range b, |reg r ψ G c γ - reg r ψ' G' c γ| := by
  have h1 : 0 ≤ ∑ c, |G γ c - G' γ c| := sum_nonneg fun _ _ => abs_nonneg _
  have h2 : 0 ≤ ∑ c ∈ range b, |reg r ψ G c γ - reg r ψ' G' c γ| := sum_nonneg fun _ _ => abs_nonneg _
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.addCases (fun c => ?_) (fun c => ?_) i
  · simp only [row, Pi.sub_apply, Fin.append_left, Real.norm_eq_abs]
    exact (single_le_sum (f := fun c => |G γ c - G' γ c|) (fun _ _ => abs_nonneg _) (mem_univ _)).trans
      (by linarith)
  · simp only [row, Pi.sub_apply, Fin.append_right, Real.norm_eq_abs]
    exact (single_le_sum (f := fun c => |reg r ψ G c γ - reg r ψ' G' c γ|) (fun _ _ => abs_nonneg _)
      (mem_range.2 c.isLt)).trans (by linarith)

/-- Average of Σ_l D(β_l) over β: r times the average of D. -/
lemma avg_sum_coord (D : Fin n → ℝ) (m : ℕ) (hn : 1 ≤ n) :
    (∑ β : Fin m → Fin n, ∑ l, D (β l)) / (n : ℝ) ^ m = m * ((∑ γ, D γ) / n) := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
  rw [sum_comm]
  simp only [sum_coord D m]
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · simp
  · have e : (n : ℝ) ^ m = n ^ (m - 1) * n := by rw [← pow_succ, Nat.sub_add_cancel hm]
    rw [e]
    field_simp

/-- A term of a sum over b ≤ a. -/
lemma le_sum_fin {a : ℕ} (f : ∀ b, b ≤ a → ℝ) (hf : ∀ b h, 0 ≤ f b h) {b : ℕ} (hb : b ≤ a) :
    f b hb ≤ ∑ b' : Fin (a + 1), f b' (Nat.lt_succ_iff.1 b'.isLt) :=
  single_le_sum (f := fun b' : Fin (a + 1) => f b' (Nat.lt_succ_iff.1 b'.isLt)) (fun _ _ => hf _ _)
    (mem_univ (⟨b, Nat.lt_succ_of_le hb⟩ : Fin (a + 1)))

/-- The gap between kernels ψ and ψ' at the rows of (ψ, G), averaged over the summed rows. -/
def kgap (ψ ψ' : Kern r) {a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) (h : b ≤ a) (α : Fin n) : ℝ :=
  vstat (fun w => |ψ b (row r ψ G b h α) w - ψ' b (row r ψ G b h α) w|) (row r ψ G b h)

/-- **Register gaps** (two kernels, two arrays, ψ' ℓ-Lipschitz): the gap of register a is at most the G-var gaps
    and the kernel gaps of the registers up to a, amplified by (1 + ℓ (1 + ρ))^a. With ψ = ψ' the registers are
    Lipschitz in the G-vars in Euclidean norm. -/
lemma vn_reg_sub_le {ψ ψ' : Kern r} {ℓ : ℝ} (hℓ : 0 ≤ ℓ) {a ρ : ℕ} (hr : ∀ b ≤ a, r b ≤ ρ)
    (hL : ∀ b ≤ a, ∀ x y : (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ),
      |ψ' b x.1 x.2 - ψ' b y.1 y.2| ≤ ℓ * ‖x - y‖) (G G' : Fin n → Fin a → ℝ) :
    vn (reg r ψ G a - reg r ψ' G' a) ≤
      (ℓ * (1 + ρ) * ∑ c, vn (fun i => G i c - G' i c) +
        ∑ b : Fin (a + 1), vn (kgap ψ ψ' G b (Nat.lt_succ_iff.1 b.isLt))) * (1 + ℓ * (1 + ρ)) ^ a := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · rw [ClipMom.vn_fin_zero]
    have := sum_nonneg fun c (_ : c ∈ univ) => vn_nonneg fun i : Fin 0 => G i c - G' i c
    have := sum_nonneg fun (b : Fin (a + 1)) (_ : b ∈ univ) =>
      vn_nonneg (kgap ψ ψ' G b (Nat.lt_succ_iff.1 b.isLt))
    positivity
  set SG := ∑ c, vn fun i => G i c - G' i c
  have hSG : 0 ≤ SG := sum_nonneg fun _ _ => vn_nonneg _
  set Sφ := ∑ b : Fin (a + 1), vn (kgap ψ ψ' G b (Nat.lt_succ_iff.1 b.isLt))
  refine ClipMom.rec_bound (e := fun b => vn (reg r ψ G b - reg r ψ' G' b)) (by positivity) fun b hb => ?_
  set D : Fin n → ℝ := fun γ => ‖row r ψ G b hb γ - row r ψ' G' b hb γ‖
  have hD0 : ∀ γ, 0 ≤ D γ := fun γ => norm_nonneg _
  have hpt : ∀ α, |reg r ψ G b α - reg r ψ' G' b α| ≤ kgap ψ ψ' G b hb α + ℓ * (D α + r b * ((∑ γ, D γ) / n)) :=
    fun α => by
    set z : (Fin (r b) → Fin n) → (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ) := fun β =>
      (row r ψ G b hb α, fun l => row r ψ G b hb (β l))
    set z' : (Fin (r b) → Fin n) → (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ) := fun β =>
      (row r ψ' G' b hb α, fun l => row r ψ' G' b hb (β l))
    have hpos : (0 : ℝ) < (n : ℝ) ^ r b := by positivity
    have hβ : ∀ β, |ψ b (z β).1 (z β).2 - ψ' b (z' β).1 (z' β).2| ≤
        |ψ b (z β).1 (z β).2 - ψ' b (z β).1 (z β).2| + ℓ * (D α + ∑ l, D (β l)) := fun β => by
      refine (abs_sub_le _ (ψ' b (z β).1 (z β).2) _).trans (add_le_add le_rfl ?_)
      exact (hL b hb (z β) (z' β)).trans (mul_le_mul_of_nonneg_left (norm_joint_le _ _) hℓ)
    have e1 : kgap ψ ψ' G b hb α = (∑ β, |ψ b (z β).1 (z β).2 - ψ' b (z β).1 (z β).2|) / (n : ℝ) ^ r b := rfl
    have e2 : ℓ * (D α + r b * ((∑ γ, D γ) / n)) = (∑ β : Fin (r b) → Fin n, ℓ * (D α + ∑ l, D (β l))) /
        (n : ℝ) ^ r b := by
      rw [← mul_sum, sum_add_distrib, sum_const, card_univ, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin,
        nsmul_eq_mul, mul_div_assoc, add_div, ← avg_sum_coord D (r b) hn, Nat.cast_pow,
        mul_div_cancel_left₀ _ hpos.ne']
    rw [e1, e2, ← add_div, ← sum_add_distrib, reg_of_le r ψ G hb, reg_of_le r ψ' G' hb, ← sub_div,
      ← sum_sub_distrib, abs_div, abs_of_pos hpos]
    exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun β _ => hβ β)) hpos.le
  have hD : vn D ≤ SG + ∑ c ∈ range b, vn (reg r ψ G c - reg r ψ' G' c) := by
    have hle : ∀ γ, |D γ| ≤ (∑ c, (fun i => |G i c - G' i c|) + ∑ c ∈ range b,
        fun i => |reg r ψ G c i - reg r ψ' G' c i|) γ := fun γ => by
      rw [abs_of_nonneg (hD0 γ)]
      simpa [Finset.sum_apply] using norm_row_sub_le ψ ψ' G G' hb γ
    refine (ClipMom.vn_le_of_abs_le_vn hle).trans ((ClipMom.vn_add_le _ _).trans (add_le_add ?_ ?_))
    · refine (ClipMom.vn_sum_le _ _).trans (le_of_eq (sum_congr rfl fun c _ => ?_))
      exact ClipMom.vn_abs fun i => G i c - G' i c
    · refine (ClipMom.vn_sum_le _ _).trans (le_of_eq (sum_congr rfl fun c _ => ?_))
      exact ClipMom.vn_abs fun i => reg r ψ G c i - reg r ψ' G' c i
  have hm : r b * ((∑ γ, D γ) / n) * Real.sqrt n ≤ r b * vn D := by
    have h1 := ClipMom.sum_abs_le_vn D
    simp only [abs_of_nonneg (hD0 _)] at h1
    rw [mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
    rw [div_mul_eq_mul_div, div_le_iff₀ (by exact_mod_cast hn)]
    calc (∑ γ, D γ) * Real.sqrt n ≤ Real.sqrt n * vn D * Real.sqrt n := by gcongr
      _ = vn D * n := by rw [mul_comm (Real.sqrt n), mul_assoc, Real.mul_self_sqrt (Nat.cast_nonneg n)]
  have hφ : vn (kgap ψ ψ' G b hb) ≤ Sφ := le_sum_fin (fun b h => vn (kgap ψ ψ' G b h)) (fun _ _ => vn_nonneg _) hb
  have hvn : vn (reg r ψ G b - reg r ψ' G' b) ≤ vn (kgap ψ ψ' G b hb) + ℓ * (1 + ρ) * vn D := by
    have hc : vn (reg r ψ G b - reg r ψ' G' b) ≤
        vn (kgap ψ ψ' G b hb + ℓ • (D + fun _ => r b * ((∑ γ, D γ) / n))) :=
      ClipMom.vn_le_of_abs_le_vn fun α => by simpa [mul_add] using hpt α
    refine hc.trans ((ClipMom.vn_add_le _ _).trans (add_le_add le_rfl ?_))
    rw [ClipMom.vn_smul, abs_of_nonneg hℓ, mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ hℓ
    refine (ClipMom.vn_add_le _ _).trans ?_
    rw [ClipMom.vn_const, abs_of_nonneg (by positivity)]
    have hrb : (r b : ℝ) ≤ ρ := by exact_mod_cast hr b hb
    nlinarith [vn_nonneg D]
  show vn (reg r ψ G b - reg r ψ' G' b) ≤ ℓ * (1 + ρ) * SG + Sφ +
    ℓ * (1 + ρ) * ∑ c ∈ range b, vn (reg r ψ G c - reg r ψ' G' c)
  have := mul_le_mul_of_nonneg_left hD (by positivity : (0 : ℝ) ≤ ℓ * (1 + ρ))
  linarith

/-- **Registers of a bounded kernel are bounded.** -/
lemma abs_reg_le {ψ' : Kern r} {B : ℝ} {a b : ℕ} (hb : b ≤ a)
    (hB : ∀ x : (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ), |ψ' b x.1 x.2| ≤ B) (G : Fin n → Fin a → ℝ)
    (α : Fin n) : |reg r ψ' G b α| ≤ B := by
  have hn : 1 ≤ n := Nat.one_le_iff_ne_zero.2 fun h => (h ▸ α).elim0
  have hpos : (0 : ℝ) < (n : ℝ) ^ r b := by positivity
  rw [reg_of_le r ψ' G hb, abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun β _ =>
    hB (row r ψ' G b hb α, fun l => row r ψ' G b hb (β l))).trans (le_of_eq ?_))
  rw [sum_const, card_univ, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, mul_comm]

end TensorEngine.Programs.Outer
