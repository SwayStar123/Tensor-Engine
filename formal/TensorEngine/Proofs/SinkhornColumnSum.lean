/- The executed Sinkhorn column-sum sensitivity (S5b, `docs/research/spectral_view.md` §1.5): with logits bounded by
   `H`, `0 < ε` and `4 exp (8 H) ε ≤ 1`, every column sum of `Ops.sinkhorn (K + 1) ε` moves by at most
   `ε C ρ^K v` under a logit change of size `v`, with `C` and `ρ < 1` depending only on `n` and `H`.

   Route: the column sums are `1 - ε exp y_K` (`y` the column increments); the increments `(x_t, y_t)` of one
   trajectory follow a round of weighted log-exponential means of the previous ones (`col_rec`, `row_rec`) whose
   weights have the executed entry floors, and a mass identity (`pin_identity`) forces them to take both signs, so
   they decay at the contraction rate of `SinkhornMeans.round_spread`. Between two logits the state ratios
   `(α, β)` follow the same kind of round with a `2 v` forcing (uniformly `O(v)`), and the increment differences
   follow the tilted round plus a weight change of size `O(v) λ^t`, so they decay like `v ρ^t`. -/
import TensorEngine.Ops.Sinkhorn
import TensorEngine.OpsReal.Sinkhorn
import TensorEngine.Proofs.SinkhornMeans
import TensorEngine.Proofs.StreamMix

open Finset

namespace TensorEngine

namespace SinkhornColumnSum

open Ops SinkhornMeans

variable {n : ℕ}

/-! ### One trajectory -/

/-- The iterate after the `t`-th column normalisation. -/
noncomputable def post (ε : ℝ) (Z : Fin n → Fin n → ℝ) (t : ℕ) : Fin n → Fin n → ℝ := Ops.sinkhorn (t + 1) ε Z

/-- The matrix the `t`-th column normalisation reads. -/
noncomputable def pre (ε : ℝ) (Z : Fin n → Fin n → ℝ) : ℕ → Fin n → Fin n → ℝ
  | 0 => sinkhornSoftmax ε Z
  | t + 1 => sinkhornRows ε (post ε Z t)

/-- The row increment `log (r + ε)` of iterate `t` (its row sums `r`). -/
noncomputable def rowInc (ε : ℝ) (Z : Fin n → Fin n → ℝ) (t : ℕ) (i : Fin n) : ℝ :=
  Real.log (∑ j, post ε Z t i j + ε)

/-- The column increment `-log (s + ε)` of the `t`-th column normalisation (`s` the column sums it reads). -/
noncomputable def colInc (ε : ℝ) (Z : Fin n → Fin n → ℝ) (t : ℕ) (j : Fin n) : ℝ :=
  -Real.log (∑ i, pre ε Z t i j + ε)

/-- The column-step weights: the iterate's column, and `ε exp y` on the column's own increment. -/
noncomputable def colW (ε : ℝ) (Z : Fin n → Fin n → ℝ) (t : ℕ) (j : Fin n) : Option (Fin n) → ℝ :=
  opt (ε * Real.exp (colInc ε Z t j)) (fun i => post ε Z t i j)

/-- The row-step weights: the row-normalised row, and `ε exp (-x)` on the row's own increment. -/
noncomputable def rowW (ε : ℝ) (Z : Fin n → Fin n → ℝ) (t : ℕ) (i : Fin n) : Option (Fin n) → ℝ :=
  opt (ε * Real.exp (-rowInc ε Z t i)) (fun j => pre ε Z (t + 1) i j)

section Trajectory

variable {ε : ℝ} (Z : Fin n → Fin n → ℝ)

lemma post_def (t : ℕ) : post ε Z t = sinkhornRounds ε t (sinkhornCols ε (sinkhornSoftmax ε Z)) := rfl

lemma post_eq_cols (t : ℕ) : post ε Z t = sinkhornCols ε (pre ε Z t) := by
  cases t with
  | zero => rfl
  | succ t => rw [post_def, sinkhornRounds_succ_last, ← post_def]; rfl

variable (hε : 0 ≤ ε)
include hε

lemma post_pos (t : ℕ) (i j : Fin n) : 0 < post ε Z t i j := (sinkhorn_exec_defect ε hε (t + 1) Z).1 i j

lemma pre_pos (t : ℕ) (i j : Fin n) : 0 < pre ε Z t i j := by
  cases t with
  | zero => exact (softmax_start ε hε Z).1 i j
  | succ t =>
      simp only [pre, sinkhornRows_apply]
      exact div_pos (post_pos Z hε t i j) (by
        linarith [Finset.sum_pos (fun k _ => post_pos Z hε t i k) ⟨j, Finset.mem_univ j⟩])

lemma rowSum_pos (t : ℕ) (i : Fin n) (j : Fin n) : 0 < ∑ k, post ε Z t i k :=
  Finset.sum_pos (fun k _ => post_pos Z hε t i k) ⟨j, Finset.mem_univ j⟩

lemma colSum_pos (t : ℕ) (j : Fin n) : 0 < ∑ k, pre ε Z t k j :=
  Finset.sum_pos (fun k _ => pre_pos Z hε t k j) ⟨j, Finset.mem_univ j⟩

lemma exp_rowInc (t : ℕ) (i : Fin n) : Real.exp (rowInc ε Z t i) = ∑ j, post ε Z t i j + ε :=
  Real.exp_log (by linarith [rowSum_pos Z hε t i i])

lemma exp_neg_colInc (t : ℕ) (j : Fin n) : Real.exp (-colInc ε Z t j) = ∑ i, pre ε Z t i j + ε := by
  rw [colInc, neg_neg]
  exact Real.exp_log (by linarith [colSum_pos Z hε t j])

lemma post_eq (t : ℕ) (i j : Fin n) : post ε Z t i j = pre ε Z t i j * Real.exp (colInc ε Z t j) := by
  rw [post_eq_cols, sinkhornCols_apply, div_eq_mul_inv, ← exp_neg_colInc Z hε, ← Real.exp_neg, neg_neg]

lemma pre_succ_eq (t : ℕ) (i j : Fin n) :
    pre ε Z (t + 1) i j = post ε Z t i j * Real.exp (-rowInc ε Z t i) := by
  rw [pre, sinkhornRows_apply, div_eq_mul_inv, ← exp_rowInc Z hε, ← Real.exp_neg]

lemma colsum_post (t : ℕ) (j : Fin n) : ∑ i, post ε Z t i j = 1 - ε * Real.exp (colInc ε Z t j) := by
  have hpos := colSum_pos Z hε t j
  have he : Real.exp (colInc ε Z t j) * (∑ i, pre ε Z t i j + ε) = 1 := by
    rw [← exp_neg_colInc Z hε, ← Real.exp_add]
    simp
  simp_rw [post_eq Z hε, ← Finset.sum_mul]
  linear_combination he

/-- The mass identity: the increments of one iterate take both signs. -/
lemma pin_identity (t : ℕ) :
    ∑ i, (Real.exp (rowInc ε Z t i) - 1) + ε * ∑ j, (Real.exp (colInc ε Z t j) - 1) = 0 := by
  simp_rw [exp_rowInc Z hε]
  have htot : ∑ i, ∑ j, post ε Z t i j = ∑ j, (1 - ε * Real.exp (colInc ε Z t j)) := by
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => colsum_post Z hε t j
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, htot, ← Finset.mul_sum, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

lemma colW_prob (t : ℕ) (j : Fin n) : IsProb (colW ε Z t j) := by
  refine ⟨fun o => ?_, ?_⟩
  · cases o with
    | none => exact mul_nonneg hε (Real.exp_pos _).le
    | some i => exact (post_pos Z hε t i j).le
  · rw [sum_opt]
    simp only [colW, opt_none, opt_some, colsum_post Z hε]
    ring

lemma rowW_prob (t : ℕ) (i : Fin n) : IsProb (rowW ε Z t i) := by
  refine ⟨fun o => ?_, ?_⟩
  · cases o with
    | none => exact mul_nonneg hε (Real.exp_pos _).le
    | some j => exact (pre_pos Z hε (t + 1) i j).le
  · rw [sum_opt]
    simp only [rowW, opt_none, opt_some, pre_succ_eq Z hε, ← Finset.sum_mul]
    rw [← add_mul, add_comm, ← exp_rowInc Z hε, ← Real.exp_add]
    simp

/-- The column step: the next column increment is the harmonic-type mean of the row increments and its own. -/
lemma col_rec (t : ℕ) (j : Fin n) :
    colInc ε Z (t + 1) j = mean (-1) (colW ε Z t j) (opt (colInc ε Z t j) (rowInc ε Z t)) := by
  rw [mean_neg_one, colInc, lse, sum_opt]
  congr 2
  simp only [colW, opt_none, opt_some, pre_succ_eq Z hε]
  rw [mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one, add_comm]

/-- The row step: the next row increment is the arithmetic-type mean of the new column increments and its own. -/
lemma row_rec (t : ℕ) (i : Fin n) :
    rowInc ε Z (t + 1) i = mean 1 (rowW ε Z t i) (opt (rowInc ε Z t i) (colInc ε Z (t + 1))) := by
  rw [mean_one, rowInc, lse, sum_opt]
  congr 1
  simp only [rowW, opt_none, opt_some, post_eq Z hε (t + 1)]
  rw [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one, add_comm]

end Trajectory

/-! ### Constants, depending on `n` and `H` only -/

/-- A ceiling for every row and column sum plus `ε` (`8 e^{16H}` bounds the later ones, `(n + 1)^2 + 1` the
    softmax start). -/
noncomputable def ceil (n : ℕ) (H : ℝ) : ℝ := 8 * Real.exp (16 * H) + ((n : ℝ) + 1) ^ 2 + 1

/-- The bound `log ceil` on every increment. -/
noncomputable def theta (n : ℕ) (H : ℝ) : ℝ := Real.log (ceil n H)

/-- The floor of the column-step weight on one coordinate (after tilting). -/
noncomputable def gam (n : ℕ) (H : ℝ) : ℝ :=
  1 / (4 * Real.exp (8 * H) * n) / ceil n H * Real.exp (-(2 * theta n H))

/-- The floor of the row-step bulk weight (after tilting). -/
noncomputable def eta (n : ℕ) (H : ℝ) : ℝ := Real.exp (-(2 * theta n H)) / 2

/-- A bound on every spread the proof contracts. -/
noncomputable def rad (n : ℕ) (H : ℝ) : ℝ := 4 * theta n H + 8 * H

/-- The contraction factor of one round. -/
noncomputable def lam (n : ℕ) (H : ℝ) : ℝ := 1 - eta n H * gam n H * Real.exp (-rad n H)

lemma one_le_ceil (n : ℕ) (H : ℝ) : 1 ≤ ceil n H := by
  have := Real.exp_pos (16 * H)
  unfold ceil
  nlinarith [sq_nonneg ((n : ℝ) + 1)]

lemma theta_nonneg (n : ℕ) (H : ℝ) : 0 ≤ theta n H := Real.log_nonneg (one_le_ceil n H)

lemma gam_pos (n : ℕ) (H : ℝ) (hn : 1 ≤ n) : 0 < gam n H := by
  have : (0 : ℝ) < n := by exact_mod_cast hn
  have := one_le_ceil n H
  unfold gam
  positivity

lemma eta_pos (n : ℕ) (H : ℝ) : 0 < eta n H := by unfold eta; positivity

lemma eta_le_one (n : ℕ) (H : ℝ) : eta n H ≤ 1 := by
  have : Real.exp (-(2 * theta n H)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith [theta_nonneg n H])
  unfold eta
  linarith

lemma gam_le_one (n : ℕ) (H : ℝ) (hn : 1 ≤ n) (hH : 0 ≤ H) : gam n H ≤ 1 := by
  have he : Real.exp (-(2 * theta n H)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith [theta_nonneg n H])
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have h4 : 1 ≤ 4 * Real.exp (8 * H) * n := by
    nlinarith [Real.one_le_exp_iff.mpr (by linarith : (0 : ℝ) ≤ 8 * H)]
  have hc := one_le_ceil n H
  have h1 : 1 / (4 * Real.exp (8 * H) * n) / ceil n H ≤ 1 := by
    rw [div_div, div_le_one (by positivity)]
    nlinarith
  unfold gam
  calc 1 / (4 * Real.exp (8 * H) * n) / ceil n H * Real.exp (-(2 * theta n H)) ≤ 1 * 1 :=
        mul_le_mul h1 he (Real.exp_pos _).le zero_le_one
    _ = 1 := one_mul 1

lemma lam_mem (n : ℕ) (H : ℝ) (hn : 1 ≤ n) (hH : 0 ≤ H) : 0 ≤ lam n H ∧ lam n H < 1 := by
  have hηγ : 0 < eta n H * gam n H * Real.exp (-rad n H) :=
    mul_pos (mul_pos (eta_pos n H) (gam_pos n H hn)) (Real.exp_pos _)
  have hR : Real.exp (-rad n H) ≤ 1 := Real.exp_le_one_iff.mpr (by
    unfold rad
    linarith [theta_nonneg n H])
  have h1 : eta n H * gam n H ≤ 1 := by
    nlinarith [eta_le_one n H, gam_le_one n H hn hH, eta_pos n H, gam_pos n H hn]
  have h2 : eta n H * gam n H * Real.exp (-rad n H) ≤ 1 := by
    nlinarith [mul_pos (eta_pos n H) (gam_pos n H hn)]
  unfold lam
  constructor <;> linarith

lemma abs_exp_sub_one_le {a θ : ℝ} (ha : |a| ≤ θ) : |Real.exp a - 1| ≤ Real.exp θ * |a| := by
  have hθ : Real.exp |a| ≤ Real.exp θ := Real.exp_le_exp.mpr ha
  rcases le_total 0 a with h | h
  · have h1 := Real.add_one_le_exp (-a)
    have hmul : Real.exp a * Real.exp (-a) = 1 := by rw [← Real.exp_add]; simp
    have h2 : Real.exp a - 1 ≤ a * Real.exp a := by
      nlinarith [mul_le_mul_of_nonneg_left h1 (Real.exp_pos a).le]
    rw [abs_of_nonneg (by linarith [Real.add_one_le_exp a]), abs_of_nonneg h]
    rw [abs_of_nonneg h] at hθ
    nlinarith
  · have h1 := Real.add_one_le_exp a
    have h2 : 1 ≤ Real.exp θ := Real.one_le_exp_iff.mpr ((abs_nonneg a).trans ha)
    rw [abs_of_nonpos (by linarith [Real.exp_le_one_iff.mpr h]), abs_of_nonpos h]
    nlinarith

/-! ### Bounded logits -/

section Bounded

variable {ε H : ℝ} (Z : Fin n → Fin n → ℝ) (hn : 1 ≤ n) (hZ : ∀ i j, |Z i j| ≤ H) (hε : 0 < ε)
  (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1)

lemma eps_le (hH : 0 ≤ H) (hε : 0 < ε) (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1) :
    ε ≤ 1 / (4 * Real.exp (8 * H)) ∧ ε ≤ 1 := by
  have he : 1 ≤ Real.exp (8 * H) := Real.one_le_exp_iff.mpr (by linarith)
  exact ⟨by rw [le_div_iff₀ (by positivity)]; linarith, by nlinarith⟩

/-- `|log y| ≤ theta` for `1 / (4 e^{8H}) ≤ y ≤ ceil`. -/
lemma abs_log_le_theta {y : ℝ} (hH : 0 ≤ H) (hlo : 1 / (4 * Real.exp (8 * H)) ≤ y) (hhi : y ≤ ceil n H) :
    |Real.log y| ≤ theta n H := by
  have hy : 0 < y := lt_of_lt_of_le (by positivity) hlo
  have h4 : 4 * Real.exp (8 * H) ≤ ceil n H := by
    have : Real.exp (8 * H) ≤ Real.exp (16 * H) := Real.exp_le_exp.mpr (by linarith)
    unfold ceil
    nlinarith [sq_nonneg ((n : ℝ) + 1), Real.exp_pos (8 * H)]
  have hup := Real.log_le_log hy hhi
  have hdown : Real.log (1 / (4 * Real.exp (8 * H))) ≤ Real.log y := Real.log_le_log (by positivity) hlo
  rw [one_div, Real.log_inv] at hdown
  have := Real.log_le_log (by positivity) h4
  rw [abs_le, theta]
  constructor <;> linarith

include hn hZ hε hsmall

omit hε hsmall in
lemma H_nonneg : 0 ≤ H := (abs_nonneg _).trans (hZ ⟨0, hn⟩ ⟨0, hn⟩)

lemma post_bounds (t : ℕ) (i j : Fin n) :
    1 / (4 * Real.exp (8 * H) * n) ≤ post ε Z t i j ∧ post ε Z t i j ≤ 2 * Real.exp (8 * H) / n :=
  sinkhorn_entries_uniform (t + 1) ε H Z hn (by omega) hZ hε.le hsmall i j

lemma rowSum_bounds (t : ℕ) (i : Fin n) :
    1 / (4 * Real.exp (8 * H)) ≤ ∑ j, post ε Z t i j ∧ ∑ j, post ε Z t i j ≤ 2 * Real.exp (8 * H) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hb := post_bounds Z hn hZ hε hsmall t i
  constructor
  · calc 1 / (4 * Real.exp (8 * H)) = ∑ _j : Fin n, 1 / (4 * Real.exp (8 * H) * n) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          field_simp
      _ ≤ _ := Finset.sum_le_sum fun j _ => (hb j).1
  · calc ∑ j, post ε Z t i j ≤ ∑ _j : Fin n, 2 * Real.exp (8 * H) / n :=
          Finset.sum_le_sum fun j _ => (hb j).2
      _ = 2 * Real.exp (8 * H) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          field_simp

lemma colSum_floor (t : ℕ) (j : Fin n) : 1 / (4 * Real.exp (8 * H)) ≤ ∑ i, pre ε Z t i j := by
  cases t with
  | zero =>
      have hH := H_nonneg Z hn hZ
      refine le_trans ?_ (sinkhornSoftmax_col_floor ε H Z hε.le hZ j)
      have : Real.exp (2 * H) ≤ Real.exp (8 * H) := Real.exp_le_exp.mpr (by linarith)
      exact one_div_le_one_div_of_le (Real.exp_pos _) (by nlinarith [Real.exp_pos (8 * H)])
  | succ t => exact sinkhorn_prefinal_floor t ε H Z hn hZ hε.le hsmall j

lemma colSum_ceil (t : ℕ) (j : Fin n) : ∑ i, pre ε Z t i j + ε ≤ ceil n H := by
  have hH := H_nonneg Z hn hZ
  have hε1 := (eps_le hH hε hsmall).2
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have he : 0 < Real.exp (16 * H) := Real.exp_pos _
  cases t with
  | zero =>
      obtain ⟨hpos, htot⟩ := softmax_start ε hε.le Z
      have hcol : ∑ i, pre ε Z 0 i j ≤ ∑ i, ∑ l, pre ε Z 0 i l := Finset.sum_le_sum fun i _ =>
        Finset.single_le_sum (fun l _ => (hpos i l).le) (Finset.mem_univ j)
      have htot' : ∑ i, ∑ l, pre ε Z 0 i l = n * (1 + n * ε) := htot
      unfold ceil
      nlinarith [mul_le_mul_of_nonneg_left hε1 (mul_nonneg hn'.le hn'.le)]
  | succ t =>
      have hrow := rowSum_bounds Z hn hZ hε hsmall t
      have hb := post_bounds Z hn hZ hε hsmall t
      have hentry : ∀ i, pre ε Z (t + 1) i j ≤ 8 * Real.exp (16 * H) / n := fun i => by
        simp only [pre, sinkhornRows_apply]
        have hr : 1 / (4 * Real.exp (8 * H)) ≤ ∑ k, post ε Z t i k + ε := by linarith [(hrow i).1]
        rw [div_le_iff₀ (lt_of_lt_of_le (by positivity) hr)]
        have h16 : Real.exp (16 * H) = Real.exp (8 * H) * Real.exp (8 * H) := by
          rw [← Real.exp_add]; ring_nf
        calc post ε Z t i j ≤ 2 * Real.exp (8 * H) / n := (hb i j).2
          _ = 8 * Real.exp (16 * H) / n * (1 / (4 * Real.exp (8 * H))) := by
              rw [h16]; field_simp; ring
          _ ≤ _ := mul_le_mul_of_nonneg_left hr (by positivity)
      have hsum : ∑ i, pre ε Z (t + 1) i j ≤ 8 * Real.exp (16 * H) := by
        calc ∑ i, pre ε Z (t + 1) i j ≤ ∑ _i : Fin n, 8 * Real.exp (16 * H) / n :=
              Finset.sum_le_sum fun i _ => hentry i
          _ = 8 * Real.exp (16 * H) := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
              field_simp
      unfold ceil
      nlinarith [sq_nonneg ((n : ℝ) + 1)]

lemma rowInc_abs (t : ℕ) (i : Fin n) : |rowInc ε Z t i| ≤ theta n H := by
  have hH := H_nonneg Z hn hZ
  have hrow := rowSum_bounds Z hn hZ hε hsmall t i
  have hε1 := (eps_le hH hε hsmall).2
  have he : 1 ≤ Real.exp (8 * H) := Real.one_le_exp_iff.mpr (by linarith)
  refine abs_log_le_theta hH (by linarith [hrow.1]) ?_
  have : Real.exp (8 * H) ≤ Real.exp (16 * H) := Real.exp_le_exp.mpr (by linarith)
  unfold ceil
  nlinarith [sq_nonneg ((n : ℝ) + 1)]

lemma colInc_abs (t : ℕ) (j : Fin n) : |colInc ε Z t j| ≤ theta n H := by
  have hH := H_nonneg Z hn hZ
  rw [colInc, abs_neg]
  exact abs_log_le_theta hH (by linarith [colSum_floor Z hn hZ hε hsmall t j])
    (colSum_ceil Z hn hZ hε hsmall t j)

lemma colW_floor (t : ℕ) (j k : Fin n) : gam n H ≤ colW ε Z t j (some k) * Real.exp (-(2 * theta n H)) := by
  have hc := one_le_ceil n H
  have hb := (post_bounds Z hn hZ hε hsmall t k j).1
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  unfold gam
  refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
  simp only [colW, opt_some]
  exact (div_le_self (by positivity) hc).trans hb

lemma rowW_floor (t : ℕ) (i k : Fin n) : gam n H ≤ rowW ε Z t i (some k) * Real.exp (-(2 * theta n H)) := by
  have hc := one_le_ceil n H
  have hb := (post_bounds Z hn hZ hε hsmall t i k).1
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hr : 0 < ∑ l, post ε Z t i l + ε := by linarith [rowSum_pos Z hε.le t i k]
  have hrc : ∑ l, post ε Z t i l + ε ≤ ceil n H := by
    have hH := H_nonneg Z hn hZ
    have := (rowSum_bounds Z hn hZ hε hsmall t i).2
    have hε1 := (eps_le hH hε hsmall).2
    have : Real.exp (8 * H) ≤ Real.exp (16 * H) := Real.exp_le_exp.mpr (by linarith)
    unfold ceil
    nlinarith [sq_nonneg ((n : ℝ) + 1), Real.exp_pos (8 * H)]
  unfold gam
  refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
  simp only [rowW, opt_some, pre, sinkhornRows_apply]
  exact div_le_div₀ (post_pos Z hε.le t i k).le hb hr hrc

lemma rowW_bulk (t : ℕ) (i : Fin n) : 1 / 2 ≤ ∑ j, rowW ε Z t i (some j) := by
  have hH := H_nonneg Z hn hZ
  have hr := (rowSum_bounds Z hn hZ hε hsmall t i).1
  have hεf := (eps_le hH hε hsmall).1
  simp only [rowW, opt_some, pre, sinkhornRows_apply, ← Finset.sum_div]
  rw [le_div_iff₀ (by linarith)]
  linarith

lemma colW_bulk (t : ℕ) (j : Fin n) : 1 / 2 ≤ ∑ i, colW ε Z t j (some i) := by
  have hH := H_nonneg Z hn hZ
  have hs := colSum_floor Z hn hZ hε hsmall t j
  have hεf := (eps_le hH hε hsmall).1
  simp only [colW, opt_some, post_eq_cols, sinkhornCols_apply, ← Finset.sum_div]
  rw [le_div_iff₀ (by linarith)]
  linarith

/-- One trajectory's increments contract: spread `2 θ λ^t`. -/
lemma inc_spread (t : ℕ) : Spread (rowInc ε Z t) (colInc ε Z t) (2 * theta n H * lam n H ^ t) := by
  have hH := H_nonneg Z hn hZ
  have hlam := lam_mem n H hn hH
  have hθ := theta_nonneg n H
  induction t with
  | zero =>
      rw [pow_zero, mul_one]
      exact spread_of_abs (rowInc_abs Z hn hZ hε hsmall 0) (colInc_abs Z hn hZ hε hsmall 0)
  | succ t ih =>
      have hpow : lam n H ^ t ≤ 1 := pow_le_one₀ hlam.1 hlam.2.le
      have he1 : Real.exp (-(2 * theta n H)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
      have hcol : colInc ε Z (t + 1) = fun j => mean (-1) (colW ε Z t j) (opt (colInc ε Z t j) (rowInc ε Z t)) :=
        funext (col_rec Z hε.le t)
      have h := round_spread (Or.inr rfl) (Or.inl rfl) (colW ε Z t) (rowW ε Z t) (rowInc ε Z t) (colInc ε Z t)
        (rowInc ε Z (t + 1)) (colInc ε Z (t + 1)) ⟨0, hn⟩ (γ := gam n H) (η := eta n H)
        (o := 2 * theta n H * lam n H ^ t) (R := rad n H) (δ := 0)
        (colW_prob Z hε.le t) (rowW_prob Z hε.le t) (gam_pos n H hn).le (eta_pos n H).le (eta_le_one n H)
        (fun j => (colW_floor Z hn hZ hε hsmall t j _).trans
          (mul_le_of_le_one_right ((colW_prob Z hε.le t j).1 _) he1))
        (fun i => le_trans (by unfold eta; linarith) (rowW_bulk Z hn hZ hε hsmall t i))
        (mul_nonneg (mul_nonneg zero_le_two hθ) (pow_nonneg hlam.1 _)) (by unfold rad; nlinarith) ih
        (fun j => by rw [col_rec Z hε.le t j, sub_self, abs_zero])
        (fun i => by rw [← hcol, row_rec Z hε.le t i, sub_self, abs_zero])
      convert h using 1
      unfold lam
      ring

/-- One trajectory's increments decay: `|x_t|, |y_t| ≤ 2 θ λ^t`. -/
lemma inc_abs (t : ℕ) :
    (∀ i, |rowInc ε Z t i| ≤ 2 * theta n H * lam n H ^ t) ∧
      ∀ j, |colInc ε Z t j| ≤ 2 * theta n H * lam n H ^ t :=
  pinned_zero ⟨0, hn⟩ hε.le (pin_identity Z hε.le t) (inc_spread Z hn hZ hε hsmall t)

end Bounded

/-! ### Two logits -/

/-- The log-ratio of the two softmax-plus-ε starts. -/
noncomputable def lg (ε : ℝ) (Z Z' : Fin n → Fin n → ℝ) (i j : Fin n) : ℝ :=
  Real.log (sinkhornSoftmax ε Z' i j) - Real.log (sinkhornSoftmax ε Z i j)

/-- The row potential ratio: `Σ_{τ < t}` of the row-increment changes. -/
noncomputable def alpha (ε : ℝ) (Z Z' : Fin n → Fin n → ℝ) : ℕ → Fin n → ℝ
  | 0 => fun _ => 0
  | t + 1 => fun i => alpha ε Z Z' t i + (rowInc ε Z' t i - rowInc ε Z t i)

/-- The column potential ratio: `Σ_{τ ≤ t}` of the column-increment changes. -/
noncomputable def beta (ε : ℝ) (Z Z' : Fin n → Fin n → ℝ) : ℕ → Fin n → ℝ
  | 0 => fun j => colInc ε Z' 0 j - colInc ε Z 0 j
  | t + 1 => fun j => beta ε Z Z' t j + (colInc ε Z' (t + 1) j - colInc ε Z (t + 1) j)

section Pair

variable {ε : ℝ} (Z Z' : Fin n → Fin n → ℝ) (hε : 0 ≤ ε)
include hε

lemma soft_eq (i j : Fin n) : sinkhornSoftmax ε Z' i j = sinkhornSoftmax ε Z i j * Real.exp (lg ε Z Z' i j) := by
  rw [lg, Real.exp_sub, Real.exp_log ((softmax_start ε hε Z').1 i j), Real.exp_log ((softmax_start ε hε Z).1 i j)]
  field_simp [((softmax_start ε hε Z).1 i j).ne']

/-- The iterates differ by a diagonal scaling: `post' = post exp (lg + β - α)`. -/
lemma scaling (t : ℕ) (i j : Fin n) :
    post ε Z' t i j = post ε Z t i j * Real.exp (lg ε Z Z' i j + beta ε Z Z' t j - alpha ε Z Z' t i) := by
  induction t with
  | zero =>
      rw [post_eq Z' hε, post_eq Z hε]
      simp only [pre, alpha, beta]
      rw [soft_eq Z Z' hε, mul_assoc, mul_assoc, ← Real.exp_add, ← Real.exp_add]
      congr 2
      ring
  | succ t ih =>
      rw [post_eq Z' hε (t + 1), pre_succ_eq Z' hε, ih, post_eq Z hε (t + 1), pre_succ_eq Z hε]
      simp only [alpha, beta, mul_assoc, ← Real.exp_add]
      congr 2
      ring

lemma pre_scaling (t : ℕ) (i j : Fin n) :
    pre ε Z' (t + 1) i j =
      pre ε Z (t + 1) i j * Real.exp (lg ε Z Z' i j + beta ε Z Z' t j - alpha ε Z Z' (t + 1) i) := by
  rw [pre_succ_eq Z' hε, scaling Z Z' hε, pre_succ_eq Z hε]
  simp only [alpha, mul_assoc, ← Real.exp_add]
  congr 2
  ring

/-- The row-potential step: the arithmetic-type mean of `β + lg` and the old `α`. -/
lemma alpha_rec (t : ℕ) (i : Fin n) :
    alpha ε Z Z' (t + 1) i =
      mean 1 (rowW ε Z t i) (opt (alpha ε Z Z' t i) (fun j => beta ε Z Z' t j + lg ε Z Z' i j)) := by
  rw [mean_one, lse, ← Real.log_exp (alpha ε Z Z' (t + 1) i)]
  congr 1
  rw [sum_opt]
  simp only [rowW, opt_none, opt_some, pre_succ_eq Z hε]
  have he : Real.exp (alpha ε Z Z' (t + 1) i) =
      Real.exp (alpha ε Z Z' t i) * Real.exp (rowInc ε Z' t i) * Real.exp (-rowInc ε Z t i) := by
    simp only [alpha, ← Real.exp_add]
    congr 1
    ring
  rw [he, exp_rowInc Z' hε]
  simp_rw [scaling Z Z' hε t i]
  rw [mul_add, add_mul, Finset.mul_sum, Finset.sum_mul, add_comm]
  congr 1
  · ring
  · refine Finset.sum_congr rfl fun j _ => ?_
    have h : Real.exp (alpha ε Z Z' t i) * Real.exp (lg ε Z Z' i j + beta ε Z Z' t j - alpha ε Z Z' t i) =
        Real.exp (beta ε Z Z' t j + lg ε Z Z' i j) := by
      rw [← Real.exp_add]
      congr 1
      ring
    linear_combination (post ε Z t i j * Real.exp (-rowInc ε Z t i)) * h

/-- The column-potential step: the harmonic-type mean of `α - lg` and the old `β`. -/
lemma beta_rec (t : ℕ) (j : Fin n) :
    beta ε Z Z' (t + 1) j =
      mean (-1) (colW ε Z (t + 1) j) (opt (beta ε Z Z' t j) (fun i => alpha ε Z Z' (t + 1) i - lg ε Z Z' i j)) := by
  rw [mean_neg_one, lse]
  have hS : ∑ o, colW ε Z (t + 1) j o *
      Real.exp (-opt (beta ε Z Z' t j) (fun i => alpha ε Z Z' (t + 1) i - lg ε Z Z' i j) o) =
      Real.exp (-beta ε Z Z' (t + 1) j) := by
    have he : Real.exp (-beta ε Z Z' (t + 1) j) =
        Real.exp (-beta ε Z Z' t j) * Real.exp (-colInc ε Z' (t + 1) j) * Real.exp (colInc ε Z (t + 1) j) := by
      simp only [beta, ← Real.exp_add]
      congr 1
      ring
    rw [he, exp_neg_colInc Z' hε, sum_opt]
    simp only [colW, opt_none, opt_some, post_eq Z hε (t + 1)]
    simp_rw [pre_scaling Z Z' hε t]
    have hsum : ∑ i, pre ε Z (t + 1) i j * Real.exp (colInc ε Z (t + 1) j) *
        Real.exp (-(alpha ε Z Z' (t + 1) i - lg ε Z Z' i j)) =
        Real.exp (-beta ε Z Z' t j) * (∑ i, pre ε Z (t + 1) i j *
          Real.exp (lg ε Z Z' i j + beta ε Z Z' t j - alpha ε Z Z' (t + 1) i)) *
          Real.exp (colInc ε Z (t + 1) j) := by
      rw [Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      have h : Real.exp (-beta ε Z Z' t j) *
          Real.exp (lg ε Z Z' i j + beta ε Z Z' t j - alpha ε Z Z' (t + 1) i) =
          Real.exp (-(alpha ε Z Z' (t + 1) i - lg ε Z Z' i j)) := by
        rw [← Real.exp_add]
        congr 1
        ring
      linear_combination (-(pre ε Z (t + 1) i j * Real.exp (colInc ε Z (t + 1) j))) * h
    rw [hsum]
    ring
  rw [hS, Real.log_exp, neg_neg]

/-- The two iterates' increments satisfy the difference of their mass identities. -/
lemma pin_pair (t : ℕ) :
    ∑ i, (Real.exp (rowInc ε Z' t i) - Real.exp (rowInc ε Z t i)) +
      ε * ∑ j, (Real.exp (colInc ε Z' t j) - Real.exp (colInc ε Z t j)) = 0 := by
  have h1 := pin_identity Z' hε t
  have h2 := pin_identity Z hε t
  simp only [Finset.sum_sub_distrib] at h1 h2 ⊢
  linear_combination h1 - h2

end Pair

lemma abs_exp_sub_one_le_exp {u ℓ : ℝ} (hu : |u| ≤ ℓ) : |Real.exp u - 1| ≤ Real.exp ℓ - 1 := by
  have hℓ : Real.exp |u| ≤ Real.exp ℓ := Real.exp_le_exp.mpr hu
  rcases le_total 0 u with h | h
  · rw [abs_of_nonneg h] at hℓ
    rw [abs_of_nonneg (by linarith [Real.add_one_le_exp u])]
    linarith
  · rw [abs_of_nonpos h] at hℓ
    rw [abs_of_nonpos (by linarith [Real.exp_le_one_iff.mpr h])]
    have hmul : Real.exp u * Real.exp (-u) = 1 := by rw [← Real.exp_add]; simp
    nlinarith [Real.add_one_le_exp u, Real.add_one_le_exp (-u), Real.exp_pos u, Real.exp_pos (-u)]

/-- Two entries in the executed band differ by a factor `exp u` with `|u| ≤ theta`. -/
lemma ratio_abs_le {a b u H : ℝ} (hn : (0 : ℝ) < n)
    (ha : 1 / (4 * Real.exp (8 * H) * n) ≤ a ∧ a ≤ 2 * Real.exp (8 * H) / n)
    (hb : 1 / (4 * Real.exp (8 * H) * n) ≤ b ∧ b ≤ 2 * Real.exp (8 * H) / n) (hab : b = a * Real.exp u) :
    |u| ≤ theta n H := by
  have ha0 : 0 < a := lt_of_lt_of_le (by positivity) ha.1
  have hb0 : 0 < b := lt_of_lt_of_le (by positivity) hb.1
  have hratio : ∀ x y : ℝ, 1 / (4 * Real.exp (8 * H) * n) ≤ x → y ≤ 2 * Real.exp (8 * H) / n →
      y ≤ x * ceil n H := fun x y hx hy => by
    have h16 : Real.exp (16 * H) = Real.exp (8 * H) * Real.exp (8 * H) := by rw [← Real.exp_add]; ring_nf
    have hc : 8 * Real.exp (16 * H) ≤ ceil n H := by unfold ceil; nlinarith [sq_nonneg ((n : ℝ) + 1)]
    have hx' : 2 * Real.exp (8 * H) / n ≤ x * (8 * Real.exp (16 * H)) := by
      have := mul_le_mul_of_nonneg_right hx (by positivity : (0 : ℝ) ≤ 8 * Real.exp (16 * H))
      refine le_trans (le_of_eq ?_) this
      rw [h16]
      field_simp
      ring
    nlinarith [lt_of_lt_of_le (by positivity) hx]
  have hup : Real.exp u ≤ ceil n H := by
    have := hratio a b ha.1 hb.2
    rw [hab] at this
    exact le_of_mul_le_mul_left (by linarith) ha0
  have hdown : Real.exp (-u) ≤ ceil n H := by
    have := hratio b a hb.1 ha.2
    have he : a = b * Real.exp (-u) := by
      rw [hab, mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one]
    rw [he] at this
    exact le_of_mul_le_mul_left (by linarith) hb0
  have h1 := Real.log_le_log (Real.exp_pos _) hup
  have h2 := Real.log_le_log (Real.exp_pos _) hdown
  rw [Real.log_exp] at h1 h2
  rw [abs_le, theta]
  constructor <;> linarith

/-- The uniform bound `8 v / (1 - λ)` on the potential spread. -/
noncomputable def omg (n : ℕ) (H v : ℝ) : ℝ := 8 * v / (1 - lam n H)

/-- The row-increment change. -/
noncomputable def dRow (ε : ℝ) (Z Z' : Fin n → Fin n → ℝ) (t : ℕ) (i : Fin n) : ℝ :=
  rowInc ε Z' t i - rowInc ε Z t i

/-- The column-increment change. -/
noncomputable def dCol (ε : ℝ) (Z Z' : Fin n → Fin n → ℝ) (t : ℕ) (j : Fin n) : ℝ :=
  colInc ε Z' t j - colInc ε Z t j

section BoundedPair

variable {ε H v : ℝ} (Z Z' : Fin n → Fin n → ℝ) (hn : 1 ≤ n) (hZ : ∀ i j, |Z i j| ≤ H)
  (hZ' : ∀ i j, |Z' i j| ≤ H) (hε : 0 < ε) (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1)
  (hv : ∀ i j, |Z' i j - Z i j| ≤ v)

omit hZ hZ' hsmall in
include hε hv in
lemma lg_abs (i j : Fin n) : |lg ε Z Z' i j| ≤ 2 * v := by
  have h := ratio_softmax v ε Z Z' hε.le (fun i j => by rw [abs_sub_comm]; exact hv i j) i j
  have hA := (softmax_start ε hε.le Z).1 i j
  have hA' := (softmax_start ε hε.le Z').1 i j
  rw [lg, abs_le]
  constructor
  · have := Real.log_le_log (by positivity) h.1
    rw [Real.log_mul (Real.exp_pos _).ne' hA.ne', Real.log_exp] at this
    linarith
  · have := Real.log_le_log hA' h.2
    rw [Real.log_mul (Real.exp_pos _).ne' hA.ne', Real.log_exp] at this
    linarith

omit hZ hZ' hsmall in
include hn hε hv in
lemma beta_zero_abs (j : Fin n) : |beta ε Z Z' 0 j| ≤ 2 * v := by
  have hv0 : 0 ≤ v := (abs_nonneg _).trans (hv ⟨0, hn⟩ ⟨0, hn⟩)
  have h := fun i => ratio_softmax v ε Z Z' hε.le (fun i j => by rw [abs_sub_comm]; exact hv i j) i j
  have hS := colSum_pos Z hε.le 0 j
  have hS' := colSum_pos Z' hε.le 0 j
  have he1 : 1 ≤ Real.exp (2 * v) := Real.one_le_exp_iff.mpr (by linarith)
  have he2 : Real.exp (-2 * v) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hup : ∑ i, pre ε Z' 0 i j + ε ≤ Real.exp (2 * v) * (∑ i, pre ε Z 0 i j + ε) := by
    rw [mul_add, Finset.mul_sum]
    exact add_le_add (Finset.sum_le_sum fun i _ => (h i).2) (le_mul_of_one_le_left hε.le he1)
  have hdown : Real.exp (-2 * v) * (∑ i, pre ε Z 0 i j + ε) ≤ ∑ i, pre ε Z' 0 i j + ε := by
    rw [mul_add, Finset.mul_sum]
    exact add_le_add (Finset.sum_le_sum fun i _ => (h i).1) (mul_le_of_le_one_left hε.le he2)
  have h1 := Real.log_le_log (by linarith) hup
  have h2 := Real.log_le_log (by positivity) hdown
  rw [Real.log_mul (Real.exp_pos _).ne' (by linarith), Real.log_exp] at h1 h2
  simp only [beta, colInc]
  rw [abs_le]
  constructor <;> linarith

include hn hZ hZ' hε hsmall hv

/-- The potentials stay `O(v)` apart, uniformly in the iteration count. -/
lemma ab_spread (hv2 : v ≤ 2 * H) (t : ℕ) : Spread (beta ε Z Z' t) (alpha ε Z Z' t) (omg n H v) := by
  have hH := H_nonneg Z hn hZ
  have hv0 : 0 ≤ v := (abs_nonneg _).trans (hv ⟨0, hn⟩ ⟨0, hn⟩)
  have hlam := lam_mem n H hn hH
  have hθ := theta_nonneg n H
  have hom : omg n H v * (1 - lam n H) = 8 * v := by
    unfold omg
    field_simp [(by linarith [hlam.2] : (0 : ℝ) < 1 - lam n H).ne']
  have hom0 : 0 ≤ omg n H v := by unfold omg; exact div_nonneg (by linarith) (by linarith [hlam.2])
  have hom8 : 8 * v ≤ omg n H v := by nlinarith
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hlg := lg_abs Z Z' hε hv
  induction t with
  | zero =>
      refine (spread_of_abs (b := 2 * v) (beta_zero_abs Z Z' hn hε hv) fun i => ?_).mono (by linarith)
      simp only [alpha, abs_zero]
      linarith
  | succ t ih =>
      have hcross : ∀ i j, |alpha ε Z Z' t j - beta ε Z Z' t i| ≤ theta n H + 2 * v := fun i j => by
        have hu := ratio_abs_le hn' (post_bounds Z hn hZ hε hsmall t j i)
          (post_bounds Z' hn hZ' hε hsmall t j i) (scaling Z Z' hε.le t j i)
        have := hlg j i
        rw [abs_le] at hu this ⊢
        constructor <;> linarith
      have hpri := spread_of_cross ⟨0, hn⟩ hcross
      set Qh := fun i => mean 1 (rowW ε Z t i) (opt (alpha ε Z Z' t i) (beta ε Z Z' t))
      have hα : ∀ i, |alpha ε Z Z' (t + 1) i - Qh i| ≤ 2 * v := fun i => by
        rw [alpha_rec Z Z' hε.le]
        refine mean_lipschitz (Or.inl rfl) (rowW_prob Z hε.le t i) fun k => ?_
        cases k with
        | none => simp; linarith
        | some j => simpa using hlg i j
      have he1 : Real.exp (-(2 * theta n H)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
      have h := round_spread (Or.inl rfl) (Or.inr rfl) (rowW ε Z t) (colW ε Z (t + 1)) (beta ε Z Z' t)
        (alpha ε Z Z' t) (beta ε Z Z' (t + 1)) (alpha ε Z Z' (t + 1)) ⟨0, hn⟩ (γ := gam n H) (η := eta n H)
        (o := min (omg n H v) (2 * (theta n H + 2 * v))) (R := rad n H) (δ := 4 * v)
        (rowW_prob Z hε.le t) (colW_prob Z hε.le (t + 1)) (gam_pos n H hn).le (eta_pos n H).le (eta_le_one n H)
        (fun i => (rowW_floor Z hn hZ hε hsmall t i _).trans
          (mul_le_of_le_one_right ((rowW_prob Z hε.le t i).1 _) he1))
        (fun j => le_trans (by unfold eta; linarith) (colW_bulk Z hn hZ hε hsmall (t + 1) j))
        (le_min hom0 (by linarith)) ((min_le_right _ _).trans (by unfold rad; linarith))
        (ih.min hpri) (fun i => (hα i).trans (by linarith)) (fun j => by
          rw [beta_rec Z Z' hε.le]
          refine mean_lipschitz (Or.inr rfl) (colW_prob Z hε.le (t + 1) j) fun k => ?_
          cases k with
          | none => simp; linarith
          | some i =>
              have h1 := hα i
              have h2 := hlg i j
              simp only [opt_some]
              rw [abs_le] at h1 h2 ⊢
              constructor <;> linarith)
      refine h.mono ?_
      have hmin : min (omg n H v) (2 * (theta n H + 2 * v)) ≤ omg n H v := min_le_left _ _
      have : 1 - eta n H * gam n H * Real.exp (-rad n H) = lam n H := rfl
      rw [this]
      nlinarith [mul_le_mul_of_nonneg_left hmin hlam.1]

/-- The kernel log-ratios of both steps are `O(v)`. -/
lemma ab_bounds (hv2 : v ≤ 2 * H) (t : ℕ) (i j : Fin n) :
    |lg ε Z Z' i j + beta ε Z Z' t j - alpha ε Z Z' t i| ≤ omg n H v + 4 * v ∧
      |lg ε Z Z' i j + beta ε Z Z' t j - alpha ε Z Z' (t + 1) i| ≤ omg n H v + 4 * v := by
  have hs := ab_spread Z Z' hn hZ hZ' hε hsmall hv hv2 t
  have hlg := lg_abs Z Z' hε hv i j
  have hQh := mean_mem (Or.inl rfl) (rowW_prob Z hε.le t i) (a := opt (alpha ε Z Z' t i) (beta ε Z Z' t))
    (lo := beta ε Z Z' t j - omg n H v) (hi := beta ε Z Z' t j + omg n H v) fun k => by
      cases k with
      | none => exact ⟨by simp only [opt_none]; linarith [hs.2.2.1 j i], by simp only [opt_none]; linarith [hs.2.2.2 j i]⟩
      | some k => exact ⟨by simp only [opt_some]; linarith [hs.1 j k], by simp only [opt_some]; linarith [hs.1 k j]⟩
  have hα : |alpha ε Z Z' (t + 1) i - mean 1 (rowW ε Z t i) (opt (alpha ε Z Z' t i) (beta ε Z Z' t))| ≤ 2 * v := by
    rw [alpha_rec Z Z' hε.le]
    refine mean_lipschitz (Or.inl rfl) (rowW_prob Z hε.le t i) fun k => ?_
    cases k with
    | none => simp; linarith [abs_nonneg (lg ε Z Z' i j)]
    | some j => simpa using lg_abs Z Z' hε hv i j
  rw [abs_le] at hlg hα ⊢
  rw [abs_le]
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · linarith [hs.2.2.2 j i]
  · linarith [hs.2.2.1 j i]
  · linarith [hQh.2]
  · linarith [hQh.1]

/-- One round of the increment changes: the tilted round of the previous changes, plus the weight changes
    (`O(v)` in total variation) acting on one trajectory's increments (`O(λ^t)`). -/
lemma d_step (hv2 : v ≤ 2 * H) (t : ℕ) {o : ℝ} (ho : 0 ≤ o) (hoR : o ≤ rad n H)
    (hs : Spread (dRow ε Z Z' t) (dCol ε Z Z' t) o) :
    Spread (dRow ε Z Z' (t + 1)) (dCol ε Z Z' (t + 1))
      (lam n H * o + 2 * (2 * (Real.exp (theta n H) * (2 * (Real.exp (omg n H v + 4 * v) - 1) *
        (Real.exp (theta n H) * (2 * theta n H * lam n H ^ t)))))) := by
  have hH := H_nonneg Z hn hZ
  have hlam := lam_mem n H hn hH
  have hθ := theta_nonneg n H
  have hv0 : 0 ≤ v := (abs_nonneg _).trans (hv ⟨0, hn⟩ ⟨0, hn⟩)
  have hom0 : 0 ≤ omg n H v := by unfold omg; exact div_nonneg (by linarith) (by linarith [hlam.2])
  set d := Real.exp (omg n H v + 4 * v) - 1 with hd
  set μ := Real.exp (theta n H) * (2 * theta n H * lam n H ^ t) with hμ
  set δ₁ := Real.exp (theta n H) * (2 * d * μ) with hδ₁
  have hd0 : 0 ≤ d := sub_nonneg.mpr (Real.one_le_exp_iff.mpr (by linarith))
  have hδ0 : 0 ≤ δ₁ := mul_nonneg (Real.exp_pos _).le (mul_nonneg (mul_nonneg zero_le_two hd0)
    (mul_nonneg (Real.exp_pos _).le (mul_nonneg (mul_nonneg zero_le_two hθ) (pow_nonneg hlam.1 _))))
  have hz := inc_abs Z hn hZ hε hsmall t
  have hz1 := inc_abs Z hn hZ hε hsmall (t + 1)
  have hpow : lam n H ^ (t + 1) ≤ lam n H ^ t := pow_le_pow_of_le_one hlam.1 hlam.2.le (Nat.le_succ t)
  have hexp : ∀ s b : ℝ, (s = 1 ∨ s = -1) → |b| ≤ theta n H → |b| ≤ 2 * theta n H * lam n H ^ t →
      |Real.exp (s * b) - 1| ≤ μ := fun s b hs hb hb' => by
    have hsb : |s * b| = |b| := by rcases hs with rfl | rfl <;> simp
    refine (abs_exp_sub_one_le (hsb ▸ hb)).trans ?_
    rw [hsb, hμ]
    exact mul_le_mul_of_nonneg_left hb' (Real.exp_pos _).le
  have hrel : ∀ x u : ℝ, 0 < x → |u| ≤ omg n H v + 4 * v → |x * Real.exp u - x| ≤ d * x :=
    fun x u hx hu => by
      rw [show x * Real.exp u - x = x * (Real.exp u - 1) by ring, abs_mul, abs_of_pos hx, mul_comm]
      exact mul_le_mul_of_nonneg_right (abs_exp_sub_one_le_exp hu) hx.le
  -- the column half
  have ha : ∀ j k, |opt (colInc ε Z t j) (rowInc ε Z t) k| ≤ theta n H ∧
      |opt (colInc ε Z t j) (rowInc ε Z t) k| ≤ 2 * theta n H * lam n H ^ t := fun j k => by
    cases k with
    | none => exact ⟨colInc_abs Z hn hZ hε hsmall t j, hz.2 j⟩
    | some i => exact ⟨rowInc_abs Z hn hZ hε hsmall t i, hz.1 i⟩
  have hcol : ∀ j, |dCol ε Z Z' (t + 1) j -
      mean (-1) (tilt (-1) (colW ε Z' t j) (opt (colInc ε Z t j) (rowInc ε Z t)))
        (opt (dCol ε Z Z' t j) (dRow ε Z Z' t))| ≤ δ₁ := fun j => by
    have hsub := mean_sub (Or.inr rfl) (colW_prob Z' hε.le t j) (opt (colInc ε Z t j) (rowInc ε Z t))
      (opt (colInc ε Z' t j) (rowInc ε Z' t))
    have hdiff : (fun k => opt (colInc ε Z' t j) (rowInc ε Z' t) k - opt (colInc ε Z t j) (rowInc ε Z t) k) =
        opt (dCol ε Z Z' t j) (dRow ε Z Z' t) := funext fun k => by cases k <;> rfl
    rw [hdiff] at hsub
    have hE := mean_weights (Or.inr rfl) (colW_prob Z hε.le t j) (colW_prob Z' hε.le t j)
      (fun k => (ha j k).1) (τ := 2 * d)
      (tv_opt (colW_prob Z hε.le t j) (colW_prob Z' hε.le t j) hd0 fun i => by
        simp only [colW, opt_some]
        rw [scaling Z Z' hε.le t i j]
        exact hrel _ _ (post_pos Z hε.le t i j)
          ((ab_bounds Z Z' hn hZ hZ' hε hsmall hv hv2 t i j).1.trans (by linarith)))
      fun k => hexp (-1) _ (Or.inr rfl) (ha j k).1 (ha j k).2
    have hdef : dCol ε Z Z' (t + 1) j =
        mean (-1) (colW ε Z' t j) (opt (colInc ε Z' t j) (rowInc ε Z' t)) -
          mean (-1) (colW ε Z t j) (opt (colInc ε Z t j) (rowInc ε Z t)) := by
      rw [dCol, col_rec Z' hε.le t j, col_rec Z hε.le t j]
    rw [hdef]
    have heq : mean (-1) (colW ε Z' t j) (opt (colInc ε Z' t j) (rowInc ε Z' t)) -
        mean (-1) (colW ε Z t j) (opt (colInc ε Z t j) (rowInc ε Z t)) -
        mean (-1) (tilt (-1) (colW ε Z' t j) (opt (colInc ε Z t j) (rowInc ε Z t)))
          (opt (dCol ε Z Z' t j) (dRow ε Z Z' t)) =
        mean (-1) (colW ε Z' t j) (opt (colInc ε Z t j) (rowInc ε Z t)) -
          mean (-1) (colW ε Z t j) (opt (colInc ε Z t j) (rowInc ε Z t)) := by linarith
    rw [heq]
    exact hE
  -- the row half
  have hb : ∀ i k, |opt (rowInc ε Z t i) (colInc ε Z (t + 1)) k| ≤ theta n H ∧
      |opt (rowInc ε Z t i) (colInc ε Z (t + 1)) k| ≤ 2 * theta n H * lam n H ^ t := fun i k => by
    cases k with
    | none => exact ⟨rowInc_abs Z hn hZ hε hsmall t i, hz.1 i⟩
    | some j => exact ⟨colInc_abs Z hn hZ hε hsmall (t + 1) j, (hz1.2 j).trans (by nlinarith)⟩
  have hrow : ∀ i, |dRow ε Z Z' (t + 1) i -
      mean 1 (tilt 1 (rowW ε Z' t i) (opt (rowInc ε Z t i) (colInc ε Z (t + 1))))
        (opt (dRow ε Z Z' t i) (fun j => mean (-1) (tilt (-1) (colW ε Z' t j)
          (opt (colInc ε Z t j) (rowInc ε Z t))) (opt (dCol ε Z Z' t j) (dRow ε Z Z' t))))| ≤ 2 * δ₁ :=
    fun i => by
    have hsub := mean_sub (Or.inl rfl) (rowW_prob Z' hε.le t i) (opt (rowInc ε Z t i) (colInc ε Z (t + 1)))
      (opt (rowInc ε Z' t i) (colInc ε Z' (t + 1)))
    have hdiff : (fun k => opt (rowInc ε Z' t i) (colInc ε Z' (t + 1)) k -
        opt (rowInc ε Z t i) (colInc ε Z (t + 1)) k) = opt (dRow ε Z Z' t i) (dCol ε Z Z' (t + 1)) :=
      funext fun k => by cases k <;> rfl
    rw [hdiff] at hsub
    have hE := mean_weights (Or.inl rfl) (rowW_prob Z hε.le t i) (rowW_prob Z' hε.le t i)
      (fun k => (hb i k).1) (τ := 2 * d)
      (tv_opt (rowW_prob Z hε.le t i) (rowW_prob Z' hε.le t i) hd0 fun j => by
        simp only [rowW, opt_some]
        rw [pre_scaling Z Z' hε.le t i j]
        exact hrel _ _ (pre_pos Z hε.le (t + 1) i j) (ab_bounds Z Z' hn hZ hZ' hε hsmall hv hv2 t i j).2)
      fun k => hexp 1 _ (Or.inl rfl) (hb i k).1 (hb i k).2
    have hlip := mean_lipschitz (Or.inl rfl) (tilt_isProb (rowW_prob Z' hε.le t i) 1
      (opt (rowInc ε Z t i) (colInc ε Z (t + 1))))
      (a := opt (dRow ε Z Z' t i) (dCol ε Z Z' (t + 1)))
      (b := opt (dRow ε Z Z' t i) (fun j => mean (-1) (tilt (-1) (colW ε Z' t j)
          (opt (colInc ε Z t j) (rowInc ε Z t))) (opt (dCol ε Z Z' t j) (dRow ε Z Z' t)))) (δ := δ₁)
      fun k => by
        cases k with
        | none => simpa using hδ0
        | some j => exact hcol j
    have hdef : dRow ε Z Z' (t + 1) i =
        mean 1 (rowW ε Z' t i) (opt (rowInc ε Z' t i) (colInc ε Z' (t + 1))) -
          mean 1 (rowW ε Z t i) (opt (rowInc ε Z t i) (colInc ε Z (t + 1))) := by
      rw [dRow, row_rec Z' hε.le t i, row_rec Z hε.le t i]
    rw [hdef]
    rw [abs_le] at hE hlip ⊢
    constructor <;> linarith [hE.1, hE.2, hlip.1, hlip.2]
  have he1 : Real.exp (-(2 * theta n H)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have h := round_spread (Or.inr rfl) (Or.inl rfl)
    (fun j => tilt (-1) (colW ε Z' t j) (opt (colInc ε Z t j) (rowInc ε Z t)))
    (fun i => tilt 1 (rowW ε Z' t i) (opt (rowInc ε Z t i) (colInc ε Z (t + 1))))
    (dRow ε Z Z' t) (dCol ε Z Z' t) (dRow ε Z Z' (t + 1)) (dCol ε Z Z' (t + 1)) ⟨0, hn⟩
    (γ := gam n H) (η := eta n H) (o := o) (R := rad n H) (δ := 2 * δ₁)
    (fun j => tilt_isProb (colW_prob Z' hε.le t j) _ _) (fun i => tilt_isProb (rowW_prob Z' hε.le t i) _ _)
    (gam_pos n H hn).le (eta_pos n H).le (eta_le_one n H)
    (fun j => (colW_floor Z' hn hZ' hε hsmall t j _).trans
      (tilt_ge (colW_prob Z' hε.le t j) (Or.inr rfl) (fun k => (ha j k).1) _))
    (fun i => by
      have hb2 := rowW_bulk Z' hn hZ' hε hsmall t i
      calc eta n H = 1 / 2 * Real.exp (-(2 * theta n H)) := by unfold eta; ring
        _ ≤ (∑ j, rowW ε Z' t i (some j)) * Real.exp (-(2 * theta n H)) :=
            mul_le_mul_of_nonneg_right hb2 (Real.exp_pos _).le
        _ = ∑ j, rowW ε Z' t i (some j) * Real.exp (-(2 * theta n H)) := Finset.sum_mul _ _ _
        _ ≤ _ := Finset.sum_le_sum fun j _ =>
            tilt_ge (rowW_prob Z' hε.le t i) (Or.inl rfl) (fun k => (hb i k).1) _)
    ho hoR hs (fun j => (hcol j).trans (by linarith)) hrow
  exact h

end BoundedPair

lemma abs_sub_le_of {a b c c' : ℝ} (ha : |a| ≤ c) (hb : |b| ≤ c') : |a - b| ≤ c + c' := by
  rw [abs_le] at ha hb ⊢
  constructor <;> linarith

/-- `omg + 4 v = kap v`. -/
noncomputable def kap (n : ℕ) (H : ℝ) : ℝ := 8 / (1 - lam n H) + 4

/-- The coefficient of `v λ^t` in a round's weight-change error. -/
noncomputable def cq (n : ℕ) (H : ℝ) : ℝ :=
  16 * theta n H * Real.exp (2 * theta n H) * (kap n H * Real.exp (2 * H * kap n H))

/-- The proved rate `(1 + λ) / 2`. -/
noncomputable def rate (n : ℕ) (H : ℝ) : ℝ := (1 + lam n H) / 2

/-- The constant of the increment-change bound. -/
noncomputable def mc (n : ℕ) (H : ℝ) : ℝ := max 8 (cq n H / (rate n H - lam n H))

section Decay

variable {ε H v : ℝ} (Z Z' : Fin n → Fin n → ℝ) (hn : 1 ≤ n) (hZ : ∀ i j, |Z i j| ≤ H)
  (hZ' : ∀ i j, |Z' i j| ≤ H) (hε : 0 < ε) (hsmall : 4 * Real.exp (8 * H) * ε ≤ 1)
  (hv : ∀ i j, |Z' i j - Z i j| ≤ v)

include hn hZ hZ' hε hsmall hv

/-- The increment changes decay: spread `mc v rate^t`. -/
lemma d_spread (hv2 : v ≤ 2 * H) (t : ℕ) :
    Spread (dRow ε Z Z' t) (dCol ε Z Z' t) (mc n H * v * rate n H ^ t) := by
  have hH := H_nonneg Z hn hZ
  have hlam := lam_mem n H hn hH
  have hθ := theta_nonneg n H
  have hv0 : 0 ≤ v := (abs_nonneg _).trans (hv ⟨0, hn⟩ ⟨0, hn⟩)
  have h1l : 0 < 1 - lam n H := by linarith [hlam.2]
  have hkap : 0 ≤ kap n H := by unfold kap; exact add_nonneg (div_nonneg (by norm_num) h1l.le) (by norm_num)
  have hrl : rate n H - lam n H = (1 - lam n H) / 2 := by unfold rate; ring
  have hrate0 : 0 ≤ rate n H := by unfold rate; linarith
  have hlr : lam n H ≤ rate n H := by unfold rate; linarith
  have hcq0 : 0 ≤ cq n H := by unfold cq; positivity
  have hmc : cq n H ≤ mc n H * (rate n H - lam n H) := by
    have := le_max_right 8 (cq n H / (rate n H - lam n H))
    rw [hrl] at this ⊢
    unfold mc
    rw [hrl]
    rwa [div_le_iff₀ (by linarith)] at this
  have hmc8 : 8 ≤ mc n H := le_max_left _ _
  -- the weight-change coefficient: `exp (omg + 4 v) - 1 ≤ kap exp (2 H kap) v`
  have hdv : Real.exp (omg n H v + 4 * v) - 1 ≤ kap n H * Real.exp (2 * H * kap n H) * v := by
    have heq : omg n H v + 4 * v = kap n H * v := by unfold omg kap; field_simp
    rw [heq]
    have h0 : 0 ≤ kap n H * v := mul_nonneg hkap hv0
    have h := abs_exp_sub_one_le (le_of_eq (abs_of_nonneg h0))
    rw [abs_of_nonneg (sub_nonneg.mpr (Real.one_le_exp_iff.mpr h0)), abs_of_nonneg h0] at h
    have he : Real.exp (kap n H * v) ≤ Real.exp (2 * H * kap n H) :=
      Real.exp_le_exp.mpr (by nlinarith)
    nlinarith [Real.exp_pos (kap n H * v)]
  induction t with
  | zero =>
      have hβ := beta_zero_abs Z Z' hn hε hv
      have hα : ∀ i, |dRow ε Z Z' 0 i| ≤ 4 * v := fun i => by
        have h := mean_mem (Or.inl rfl) (rowW_prob Z hε.le 0 i)
          (a := opt (alpha ε Z Z' 0 i) (fun j => beta ε Z Z' 0 j + lg ε Z Z' i j))
          (lo := -(4 * v)) (hi := 4 * v) fun k => by
            cases k with
            | none => simp only [opt_none, alpha]; constructor <;> linarith
            | some j =>
                have h1 := hβ j
                have h2 := lg_abs Z Z' hε hv i j
                simp only [opt_some]
                rw [abs_le] at h1 h2
                constructor <;> linarith
        rw [← alpha_rec Z Z' hε.le] at h
        have heq : alpha ε Z Z' 1 i = dRow ε Z Z' 0 i := by simp [alpha, dRow]
        rw [heq] at h
        exact abs_le.mpr ⟨h.1, h.2⟩
      refine (spread_of_abs hα fun j => (hβ j).trans (by linarith)).mono ?_
      rw [pow_zero, mul_one]
      nlinarith
  | succ t ih =>
      have hpri : Spread (dRow ε Z Z' t) (dCol ε Z Z' t) (2 * (2 * theta n H)) := spread_of_abs
        (fun i => (abs_sub_le_of (rowInc_abs Z' hn hZ' hε hsmall t i) (rowInc_abs Z hn hZ hε hsmall t i)).trans
          (by linarith))
        (fun j => (abs_sub_le_of (colInc_abs Z' hn hZ' hε hsmall t j) (colInc_abs Z hn hZ hε hsmall t j)).trans
          (by linarith))
      have ho : 0 ≤ min (mc n H * v * rate n H ^ t) (2 * (2 * theta n H)) :=
        le_min (mul_nonneg (mul_nonneg (by linarith) hv0) (pow_nonneg hrate0 _)) (by linarith)
      have h := d_step Z Z' hn hZ hZ' hε hsmall hv hv2 t ho
        ((min_le_right _ _).trans (by unfold rad; linarith)) (ih.min hpri)
      refine h.mono ?_
      have hmin := mul_le_mul_of_nonneg_left (min_le_left (mc n H * v * rate n H ^ t) (2 * (2 * theta n H)))
        hlam.1
      have hpow : lam n H ^ t ≤ rate n H ^ t := pow_le_pow_left₀ hlam.1 hlr t
      have herr : 2 * (2 * (Real.exp (theta n H) * (2 * (Real.exp (omg n H v + 4 * v) - 1) *
          (Real.exp (theta n H) * (2 * theta n H * lam n H ^ t))))) ≤ cq n H * v * rate n H ^ t := by
        have he2 : Real.exp (theta n H) * Real.exp (theta n H) = Real.exp (2 * theta n H) := by
          rw [← Real.exp_add]; ring_nf
        have hd0 : 0 ≤ Real.exp (omg n H v + 4 * v) - 1 := sub_nonneg.mpr (Real.one_le_exp_iff.mpr (by
          unfold omg; have := div_nonneg (by linarith : (0 : ℝ) ≤ 8 * v) h1l.le; linarith))
        calc 2 * (2 * (Real.exp (theta n H) * (2 * (Real.exp (omg n H v + 4 * v) - 1) *
              (Real.exp (theta n H) * (2 * theta n H * lam n H ^ t)))))
            = 16 * theta n H * (Real.exp (theta n H) * Real.exp (theta n H)) *
                (Real.exp (omg n H v + 4 * v) - 1) * lam n H ^ t := by ring
          _ ≤ 16 * theta n H * Real.exp (2 * theta n H) * (kap n H * Real.exp (2 * H * kap n H) * v) *
                rate n H ^ t := by
              rw [he2]
              have hA : 0 ≤ 16 * theta n H * Real.exp (2 * theta n H) := by positivity
              exact mul_le_mul (mul_le_mul_of_nonneg_left hdv hA) hpow (pow_nonneg hlam.1 _)
                (mul_nonneg hA (by positivity))
          _ = cq n H * v * rate n H ^ t := by unfold cq; ring
      have hfin : lam n H * (mc n H * v * rate n H ^ t) + cq n H * v * rate n H ^ t ≤
          mc n H * v * rate n H ^ (t + 1) := by
        rw [pow_succ]
        have := mul_le_mul_of_nonneg_right hmc (mul_nonneg hv0 (pow_nonneg hrate0 t))
        nlinarith
      linarith

end Decay

/-- **S5b.** The executed Sinkhorn column sums are ε-scaled, geometrically contracting functions of the logits:
    with `0 < ε`, `4 exp (8 H) ε ≤ 1` and logits bounded by `H`, every column sum of `Ops.sinkhorn (K + 1) ε` moves
    by at most `ε C ρ^K v` under a logit change of sup size `v`, with `C ≥ 0` and `ρ < 1` depending only on `n` and
    `H` (not on `ε`, `K`, the logits or `v`). -/
theorem sinkhorn_column_sum_sensitivity {n : ℕ} (hn : 1 ≤ n) (H : ℝ) :
    ∃ C ρ : ℝ, 0 ≤ C ∧ 0 ≤ ρ ∧ ρ < 1 ∧ ∀ ε : ℝ, 0 < ε → 4 * Real.exp (8 * H) * ε ≤ 1 →
      ∀ (K : ℕ) (Z Z' : Fin n → Fin n → ℝ), (∀ i j, |Z i j| ≤ H) → (∀ i j, |Z' i j| ≤ H) →
        ∀ v, 0 ≤ v → (∀ i j, |Z' i j - Z i j| ≤ v) → ∀ k,
          |∑ i, Ops.sinkhorn (K + 1) ε Z' i k - ∑ i, Ops.sinkhorn (K + 1) ε Z i k| ≤ ε * C * ρ ^ K * v := by
  rcases lt_or_ge H 0 with hH | hH
  · refine ⟨0, 0, le_rfl, le_rfl, zero_lt_one, fun ε _ _ K Z Z' hZ _ _ _ _ _ => ?_⟩
    exact absurd ((abs_nonneg _).trans (hZ ⟨0, hn⟩ ⟨0, hn⟩)) (not_le.mpr hH)
  have hlam := lam_mem n H hn hH
  have hθ := theta_nonneg n H
  refine ⟨Real.exp (3 * theta n H) * mc n H, rate n H, mul_nonneg (Real.exp_pos _).le
    ((by norm_num : (0 : ℝ) ≤ 8).trans (le_max_left _ _)), by unfold rate; linarith,
    by unfold rate; linarith, fun ε hε hsmall K Z Z' hZ hZ' v hv0 hv k => ?_⟩
  set w := min v (2 * H)
  have hw : ∀ i j, |Z' i j - Z i j| ≤ w := fun i j => le_min (hv i j) ((abs_sub_le_of (hZ' i j) (hZ i j)).trans
    (by linarith))
  have hs := d_spread Z Z' hn hZ hZ' hε hsmall hw (min_le_right _ _) K
  have hpin := (pinned (x := rowInc ε Z K) (x' := rowInc ε Z' K) (y := colInc ε Z K) (y' := colInc ε Z' K)
    ⟨0, hn⟩ hε.le (pin_pair Z Z' hε.le K) hs).2 k
  have hc := colInc_abs Z hn hZ hε hsmall K k
  have hc' := colInc_abs Z' hn hZ' hε hsmall K k
  have hsum : ∀ Y : Fin n → Fin n → ℝ, (∀ i j, |Y i j| ≤ H) →
      ∑ i, Ops.sinkhorn (K + 1) ε Y i k = 1 - ε * Real.exp (colInc ε Y K k) := fun Y _ =>
    colsum_post Y hε.le K k
  rw [hsum Z' hZ', hsum Z hZ, show ∀ a b : ℝ, 1 - ε * a - (1 - ε * b) = ε * (b - a) from fun a b => by ring,
    abs_mul, abs_of_pos hε, abs_sub_comm, mul_assoc, mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ hε.le
  have hdiff : |colInc ε Z' K k - colInc ε Z K k| ≤ 2 * theta n H :=
    (abs_sub_le_of hc' hc).trans (by linarith)
  have hexp : Real.exp (colInc ε Z' K k) - Real.exp (colInc ε Z K k) =
      Real.exp (colInc ε Z K k) * (Real.exp (colInc ε Z' K k - colInc ε Z K k) - 1) := by
    rw [mul_sub, ← Real.exp_add, mul_one]
    ring_nf
  have he3 : Real.exp (theta n H) * Real.exp (2 * theta n H) = Real.exp (3 * theta n H) := by
    rw [← Real.exp_add]; ring_nf
  have hcθ : Real.exp (colInc ε Z K k) ≤ Real.exp (theta n H) := Real.exp_le_exp.mpr (abs_le.mp hc).2
  have hwv : w ≤ v := min_le_left _ _
  have hmc0 : 0 ≤ mc n H := (by norm_num : (0 : ℝ) ≤ 8).trans (le_max_left _ _)
  have hρ0 : 0 ≤ rate n H := by unfold rate; linarith
  rw [hexp, abs_mul, abs_of_pos (Real.exp_pos _)]
  calc Real.exp (colInc ε Z K k) * |Real.exp (colInc ε Z' K k - colInc ε Z K k) - 1|
      ≤ Real.exp (theta n H) * (Real.exp (2 * theta n H) * |colInc ε Z' K k - colInc ε Z K k|) :=
        mul_le_mul hcθ (abs_exp_sub_one_le hdiff) (abs_nonneg _) (Real.exp_pos _).le
    _ ≤ Real.exp (theta n H) * (Real.exp (2 * theta n H) * (mc n H * w * rate n H ^ K)) := by
        gcongr
    _ ≤ Real.exp (3 * theta n H) * mc n H * (rate n H ^ K * v) := by
        rw [← he3]
        have := mul_le_mul_of_nonneg_left hwv (mul_nonneg hmc0 (pow_nonneg hρ0 K))
        have hA : 0 ≤ Real.exp (theta n H) * Real.exp (2 * theta n H) := by positivity
        nlinarith [mul_le_mul_of_nonneg_left this hA]

end SinkhornColumnSum

end TensorEngine
