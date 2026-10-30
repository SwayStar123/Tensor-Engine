/- The outer nonlinearities of the NormAdam program are the Adam forms of `AdamMlp` (`QF`, `QG` of `c.adam`) on the
   normalised rows: the forward row (δh2_r)_(r<t), (x1_r)_(r<t), x1_t (`rowF`) and the transposed row with δh2_t last
   (`rowG`), x1 now the normalised activation γ act(h1) s(μ). -/
import TensorEngine.Proofs.NormAdam.IdealPL
import TensorEngine.Proofs.Programs.Adam.OuterDefs

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits AdamMlp

variable (c : Cfg)

/-- The forward row of step t: (δh2_r)_(r<t), (x1_r)_(r<t), x1_t. -/
def rowF (t : ℕ) (u z : ℕ → ℝ) : Fin (t + t + 1) → ℝ := fun d =>
  if (d : ℕ) < t then dd c u z d else if (d : ℕ) < t + t then x1 c u z (d - t) else x1 c u z t

/-- The transposed row of step t: (δh2_r)_(r<t), (x1_r)_(r<t), δh2_t. -/
def rowG (t : ℕ) (u z : ℕ → ℝ) : Fin (t + t + 1) → ℝ := fun d =>
  if (d : ℕ) < t then dd c u z d else if (d : ℕ) < t + t then x1 c u z (d - t) else dd c u z t

variable {c}

/-! ### The trained rows as accumulated Adam updates -/

lemma Uf_succ (t : ℕ) (p : Fin (t + 1) → ℝ) :
    Uf c.adam (t + 1) p = Uf c.adam t (fun r => p (Fin.castSucc r)) + adS c (fun r : Fin (t + 1) => p r) := by
  unfold Uf
  rw [Fin.sum_univ_castSucc]
  rfl

lemma h1_eq_Uf (u z : ℕ → ℝ) (t : ℕ) :
    h1 c u z t = u 0 - c.η * Uf c.adam t (fun r => c.dact (h1 c u z r) * dA c u z r) := by
  induction t with
  | zero => simp [h1_zero, Uf]
  | succ t ih =>
      rw [h1_succ, ih, Uf_succ]
      simp only [Fin.coe_castSucc]
      ring

lemma gm_eq_Uf (u z : ℕ → ℝ) (t : ℕ) : gm c u z t = c.γ - c.ηG * Uf c.adam t (fun r => gG c u z r) := by
  induction t with
  | zero => simp [gm_zero, Uf]
  | succ t ih =>
      rw [gm_succ, ih, Uf_succ]
      simp only [Fin.coe_castSucc]
      ring

/-- The gain stays bounded: Adam's updates are. -/
lemma gm_bound (hc : Reg c) (t : ℕ) : ∃ B, 0 ≤ B ∧ ∀ u z, |gm c u z t| ≤ B := by
  obtain ⟨B, hB0, hB⟩ := Uf_bound hc.adam.regA t
  refine ⟨|c.γ| + |c.ηG| * B, by positivity, fun u z => ?_⟩
  rw [gm_eq_Uf]
  refine (abs_sub _ _).trans (add_le_add_right ?_ _)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)

lemma rowF_iA (t : ℕ) (u z : ℕ → ℝ) (s : Fin t) : rowF c t u z (iA t s) = dd c u z s := by
  unfold rowF iA; simp [s.isLt]
lemma rowF_iB (t : ℕ) (u z : ℕ → ℝ) (s : Fin t) : rowF c t u z (iB t s) = x1 c u z s := by
  unfold rowF iB; simp
lemma rowF_iC (t : ℕ) (u z : ℕ → ℝ) : rowF c t u z (iC t) = x1 c u z t := by
  unfold rowF iC; simp
lemma rowG_iA (t : ℕ) (u z : ℕ → ℝ) (s : Fin t) : rowG c t u z (iA t s) = dd c u z s := by
  unfold rowG iA; simp [s.isLt]
lemma rowG_iB (t : ℕ) (u z : ℕ → ℝ) (s : Fin t) : rowG c t u z (iB t s) = x1 c u z s := by
  unfold rowG iB; simp
lemma rowG_iC (t : ℕ) (u z : ℕ → ℝ) : rowG c t u z (iC t) = dd c u z t := by
  unfold rowG iC; simp

/-- The accumulated W update of entry (i, j) is Uf of the products δh2_r,i x1_r,j. -/
lemma sum_qW {n : ℕ} (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (t : ℕ) :
    ∑ s : Fin t, qW c A Z i j s
      = Uf c.adam t (fun s => rowF c t (A i) (Z i) (iA t s) * rowF c t (A j) (Z j) (iB t s)) := by
  unfold Uf qW
  simp only [rowF_iA, rowF_iB]

lemma sum_qW' {n : ℕ} (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (t : ℕ) :
    ∑ s : Fin t, qW c A Z i j s
      = Uf c.adam t (fun s => rowG c t (A i) (Z i) (iA t s) * rowG c t (A j) (Z j) (iB t s)) := by
  unfold Uf qW
  simp only [rowG_iA, rowG_iB]

section PlRow

variable (hc : Reg c) {m : ℕ} {U Zs : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b)
  (hZ : ∀ e, Plx fun v => Zs v e)
include hc hU hZ

lemma plx_rowF (t : ℕ) (d : Fin (t + t + 1)) : Plx fun v => rowF c t (U v) (Zs v) d := by
  unfold rowF
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]; exact plx_dd hc hU (E := 5 * t + 3) (fun e _ => hZ e) (by omega)
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]; exact plx_x1 hc hU (E := 5 * t + 1) (fun e _ => hZ e) (by omega)
  simp only [if_neg h2]; exact plx_x1 hc hU (E := 5 * t + 1) (fun e _ => hZ e) (by omega)

lemma plx_rowG (t : ℕ) (d : Fin (t + t + 1)) : Plx fun v => rowG c t (U v) (Zs v) d := by
  unfold rowG
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]; exact plx_dd hc hU (E := 5 * t + 3) (fun e _ => hZ e) (by omega)
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]; exact plx_x1 hc hU (E := 5 * t + 1) (fun e _ => hZ e) (by omega)
  simp only [if_neg h2]; exact plx_dd hc hU (E := 5 * t + 3) (fun e _ => hZ e) (by omega)

end PlRow

end TensorEngine.Programs.NormAdamExec
