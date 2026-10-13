/- The outer nonlinearities of the Adam MLP program in the form of `Outer.outer_lln`.

   Step t: rows R ∈ ℝ^(t + t + 1) (`rowF`: δh2_0..δh2_(t-1), x1_0..x1_(t-1), x1_t; `rowG`: the same with δh2_t
   last). The forward outer term at row i is (1/n) Σ_j QF(R_i, R_j) with QF(u, w) = Uf(u_a ⊙ w_b) w_c, the
   transposed one at row j is (1/n) Σ_l QG(R_j, R_l) with QG(u, w) = Uf(w_a ⊙ u_b) w_c, where
   Uf(p) = Σ_(s<t) adS(p_0, ..., p_s) is the accumulated Adam update of an entry of W (`Uf_bound`, `Uf_lip`:
   bounded and Lipschitz), so both are `Outer.Regular` (`regular_QF`, `regular_QG`). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Adam.IdealPL
import TensorEngine.Proofs.Programs.Outer.Basic

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX Limits

variable (c : Cfg)

/-! ### The accumulated Adam update of an entry of W -/

/-- Uf_t(p) = Σ_(s<t) adS(p_0, ..., p_s). -/
def Uf (t : ℕ) (p : Fin t → ℝ) : ℝ := ∑ s : Fin t, adS c (fun r : Fin (s + 1) => p ⟨r, by omega⟩)

variable {c}

lemma Uf_bound (hc : Reg c) (t : ℕ) : ∃ B, 0 ≤ B ∧ ∀ p : Fin t → ℝ, |Uf c t p| ≤ B := by
  choose B hB0 hB using fun s : ℕ => adS_bound hc.β₂pos hc.β₂lt hc.εpos (c := c) (s + 1)
  refine ⟨∑ s : Fin t, B s, sum_nonneg fun s _ => hB0 s, fun p => ?_⟩
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => hB s _)

lemma norm_restrict_le {t : ℕ} (s : Fin t) (p p' : Fin t → ℝ) :
    ‖(fun r : Fin (s + 1) => p ⟨r, by omega⟩) - (fun r : Fin (s + 1) => p' ⟨r, by omega⟩)‖ ≤ ‖p - p'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun r => ?_
  rw [Pi.sub_apply, ← Pi.sub_apply p p']
  exact norm_le_pi_norm (p - p') _

lemma Uf_lip (hc : Reg c) (t : ℕ) : ∃ L, 0 ≤ L ∧ ∀ p p' : Fin t → ℝ, |Uf c t p - Uf c t p'| ≤ L * ‖p - p'‖ := by
  choose L hL0 hL using fun s : ℕ => adS_lip hc.β₂pos hc.β₂lt hc.εpos (c := c) (s + 1)
  refine ⟨∑ s : Fin t, L s, sum_nonneg fun s _ => hL0 s, fun p p' => ?_⟩
  unfold Uf
  rw [← sum_sub_distrib, sum_mul]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => ?_)
  exact (hL s _ _).trans (mul_le_mul_of_nonneg_left (norm_restrict_le s p p') (hL0 s))

/-! ### Rows and outer nonlinearities -/

variable (c)

/-- Coordinates of the rows of step t. -/
def iA (t : ℕ) (s : Fin t) : Fin (t + t + 1) := ⟨s, by omega⟩
def iB (t : ℕ) (s : Fin t) : Fin (t + t + 1) := ⟨t + s, by omega⟩
def iC (t : ℕ) : Fin (t + t + 1) := ⟨t + t, by omega⟩

/-- The forward row: (δh2_r)_(r<t), (x1_r)_(r<t), x1_t. -/
def rowF (t : ℕ) (u z : ℕ → ℝ) : Fin (t + t + 1) → ℝ := fun d =>
  if (d : ℕ) < t then dd c u z d else if (d : ℕ) < t + t then x1 c u z (d - t) else x1 c u z t

/-- The transposed row: (δh2_r)_(r<t), (x1_r)_(r<t), δh2_t. -/
def rowG (t : ℕ) (u z : ℕ → ℝ) : Fin (t + t + 1) → ℝ := fun d =>
  if (d : ℕ) < t then dd c u z d else if (d : ℕ) < t + t then x1 c u z (d - t) else dd c u z t

/-- QF(u, w) = Uf(u_a ⊙ w_b) w_c (forward: outer row u, summed row w). -/
def QF (t : ℕ) (u w : Fin (t + t + 1) → ℝ) : ℝ := Uf c t (fun s => u (iA t s) * w (iB t s)) * w (iC t)

/-- QG(u, w) = Uf(w_a ⊙ u_b) w_c (transposed: outer row u, summed row w). -/
def QG (t : ℕ) (u w : Fin (t + t + 1) → ℝ) : ℝ := Uf c t (fun s => w (iA t s) * u (iB t s)) * w (iC t)

variable {c}

lemma regular_QF (hc : Reg c) (t : ℕ) : ∃ B L, 0 ≤ L ∧ Outer.Regular (QF c t) B L := by
  obtain ⟨B, -, hB⟩ := Uf_bound hc t
  obtain ⟨L, hL0, hL⟩ := Uf_lip hc t
  exact ⟨B, L, hL0, Outer.elementwise_form_regular (Uf c t) hL0 hB hL (iA t) (iB t) (iC t)⟩

lemma regular_QG (hc : Reg c) (t : ℕ) : ∃ B L, 0 ≤ L ∧ Outer.Regular (QG c t) B L := by
  obtain ⟨B, -, hB⟩ := Uf_bound hc t
  obtain ⟨L, hL0, hL⟩ := Uf_lip hc t
  exact ⟨B, L, hL0, Outer.elementwise_form_regular_T (Uf c t) hL0 hB hL (iA t) (iB t) (iC t)⟩

/-- QF reads the outer row through its first t coordinates only. -/
lemma QF_congr (t : ℕ) {u u' : Fin (t + t + 1) → ℝ} (h : ∀ s, u (iA t s) = u' (iA t s)) (w : Fin (t + t + 1) → ℝ) :
    QF c t u w = QF c t u' w := by
  unfold QF; simp only [h]

/-- QG reads the outer row through its middle t coordinates only. -/
lemma QG_congr (t : ℕ) {u u' : Fin (t + t + 1) → ℝ} (h : ∀ s, u (iB t s) = u' (iB t s)) (w : Fin (t + t + 1) → ℝ) :
    QG c t u w = QG c t u' w := by
  unfold QG; simp only [h]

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
    ∑ s : Fin t, qW c A Z i j s = Uf c t (fun s => rowF c t (A i) (Z i) (iA t s) * rowF c t (A j) (Z j) (iB t s)) := by
  unfold Uf qW
  simp only [rowF_iA, rowF_iB]

lemma sum_qW' {n : ℕ} (A Z : Fin n → ℕ → ℝ) (i j : Fin n) (t : ℕ) :
    ∑ s : Fin t, qW c A Z i j s = Uf c t (fun s => rowG c t (A i) (Z i) (iA t s) * rowG c t (A j) (Z j) (iB t s)) := by
  unfold Uf qW
  simp only [rowG_iA, rowG_iB]

/-! ### Rows with pseudo-Lipschitz coordinates -/

section PlRow

variable (hc : Reg c) {m : ℕ} {U Zs : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b)
  (hZ : ∀ e, Plx fun v => Zs v e)
include hc hU hZ

lemma plx_rowF (t : ℕ) (d : Fin (t + t + 1)) : Plx fun v => rowF c t (U v) (Zs v) d := by
  unfold rowF
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]; exact plx_dd hc hU (E := 3 * t + 2) (fun e _ => hZ e) (by omega)
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]; exact plx_x1 hc hU (E := 3 * t) (fun e _ => hZ e) (by omega)
  simp only [if_neg h2]; exact plx_x1 hc hU (E := 3 * t) (fun e _ => hZ e) le_rfl

lemma plx_rowG (t : ℕ) (d : Fin (t + t + 1)) : Plx fun v => rowG c t (U v) (Zs v) d := by
  unfold rowG
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]; exact plx_dd hc hU (E := 3 * t + 2) (fun e _ => hZ e) (by omega)
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]; exact plx_x1 hc hU (E := 3 * t) (fun e _ => hZ e) (by omega)
  simp only [if_neg h2]; exact plx_dd hc hU (E := 3 * t + 2) (fun e _ => hZ e) (by omega)

end PlRow

/-- A Gaussian limit row map with pseudo-Lipschitz coordinates is continuous with a finite second moment. -/
lemma gauss_row_regular {D K : ℕ} (Φ : (Fin D → ℝ) → Fin K → ℝ)
    (hΦ : ∀ k, ∃ (LΦ : ℝ) (pΦ : ℕ), PseudoLipschitz (fun ξ => Φ ξ k) LΦ pΦ) :
    Continuous Φ ∧ Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) (stdPi D) := by
  choose LΦ pΦ hpl using hΦ
  have hc : Continuous Φ := continuous_pi fun k => (hpl k).continuous
  refine ⟨hc, Outer.integrable_moment_of_growth Φ hc (C := ∑ k, (|Φ 0 k| + |LΦ k|))
    (q := ∑ k, (pΦ k + 1)) fun ξ => ?_⟩
  have h1 : 1 ≤ 1 + ‖ξ‖ := by linarith [norm_nonneg ξ]
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun k => ?_
  rw [Real.norm_eq_abs]
  refine ((hpl k).growth ξ).trans ?_
  gcongr
  · exact Finset.single_le_sum (f := fun k => |Φ 0 k| + |LΦ k|) (fun _ _ => by positivity) (Finset.mem_univ k)
  · exact Finset.single_le_sum (f := fun k => pΦ k + 1) (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)

end TensorEngine.Programs.AdamMlp
