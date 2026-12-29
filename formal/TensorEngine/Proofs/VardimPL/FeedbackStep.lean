/- Feedback stability (`outVec_outMoment_sub_le_with`), one instruction: a jointly `ℓ¹`-Lipschitz map of (moments,
   history row) moves an input vector by `Lm √n Σ|Δμ| + L Σ‖Δh‖` and a moment by `Lm (Σ|Δμ| + Σ‖Δh‖ / √n)`: averaging
   divides the history's Euclidean norms by `√n`, which cancels the `√n` of a moment's broadcast into a vector. -/
import TensorEngine.Proofs.VardimPL.Defs
import TensorEngine.Proofs.VardimReal.SwapMean

open Finset

noncomputable section

namespace TensorEngine.VardimReal

section RowMap

variable {n k : ℕ} {f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {L Lm : ℝ}

/-- A two-constant `ℓ¹`-Lipschitz map, row by row: the gap is at most `Lm √n Σ_b |Δμ_b| + L Σ_j ‖Δ column j‖`. -/
theorem norm_rowMap_sub_le (hL : 0 ≤ L) (hLm : 0 ≤ Lm)
    (hf : ∀ μ μ' u u', |f μ u - f μ' u'| ≤ Lm * ∑ b, |μ b - μ' b| + L * ∑ j, |u j - u' j|)
    (μ μ' : Fin k → ℝ) (u u' : Fin n → Fin k → ℝ) :
    ‖(WithLp.toLp 2 fun i => f μ (u i) - f μ' (u' i) : Vec n)‖ ≤
      Lm * (Real.sqrt n * ∑ b, |μ b - μ' b|) + L * ∑ j, ‖(WithLp.toLp 2 fun i => u i j - u' i j : Vec n)‖ := by
  set m := ∑ b, |μ b - μ' b|
  have hm : 0 ≤ m := sum_nonneg fun b _ => abs_nonneg _
  have hc : ∀ j, ‖(WithLp.toLp 2 fun i => L * (u i j - u' i j) : Vec n)‖ =
      L * ‖(WithLp.toLp 2 fun i => u i j - u' i j : Vec n)‖ := fun j => by
    have e : (WithLp.toLp 2 fun i => L * (u i j - u' i j) : Vec n) =
        L • (WithLp.toLp 2 fun i => u i j - u' i j : Vec n) := by
      ext i
      simp
    rw [e, norm_smul, Real.norm_eq_abs, abs_of_nonneg hL]
  let g : Fin (k + 1) → Vec n :=
    Fin.cons (WithLp.toLp 2 fun _ => Lm * m) fun j => WithLp.toLp 2 fun i => L * (u i j - u' i j)
  refine (norm_le_sum _ g zero_le_one fun i => ?_).trans_eq ?_
  · simpa only [g, one_mul, Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ, PiLp.toLp_apply, abs_mul,
      abs_of_nonneg hL, abs_of_nonneg hLm, abs_of_nonneg hm, ← mul_sum] using hf μ μ' (u i) (u' i)
  · simp only [g, one_mul, Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ, norm_const_vec,
      abs_of_nonneg (mul_nonneg hLm hm), hc, ← mul_sum]
    ring

/-- Averaged over the rows, the gap is at most `L (Σ_b |Δμ_b| + Σ_j ‖Δ column j‖ / √n)`. -/
theorem abs_rowMap_avg_sub_le (hn : 0 < n) (hL : 0 ≤ L)
    (hf : ∀ μ μ' u u', |f μ u - f μ' u'| ≤ L * (∑ b, |μ b - μ' b| + ∑ j, |u j - u' j|))
    (μ μ' : Fin k → ℝ) (u u' : Fin n → Fin k → ℝ) :
    |(∑ i, f μ (u i)) / n - (∑ i, f μ' (u' i)) / n| ≤
      L * (∑ b, |μ b - μ' b| + ∑ j, ‖(WithLp.toLp 2 fun i => u i j - u' i j : Vec n)‖ / Real.sqrt n) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h1 := norm_rowMap_sub_le hL hL (fun μ μ' u u' => (hf μ μ' u u').trans_eq (mul_add _ _ _)) μ μ' u u'
  have h2 := sum_abs_le_sqrt_mul_norm (WithLp.toLp 2 fun i => f μ (u i) - f μ' (u' i) : Vec n)
  set s := Real.sqrt (n : ℝ) with hsdef
  have hs : 0 < s := Real.sqrt_pos.2 hn'
  have hss : (n : ℝ) = s * s := (Real.mul_self_sqrt hn'.le).symm
  set m := ∑ b, |μ b - μ' b|
  set c := ∑ j, ‖(WithLp.toLp 2 fun i => u i j - u' i j : Vec n)‖
  rw [← sub_div, ← sum_sub_distrib, abs_div, abs_of_pos hn', div_le_iff₀ hn', ← sum_div]
  calc |∑ i, (f μ (u i) - f μ' (u' i))| ≤ ∑ i, |f μ (u i) - f μ' (u' i)| := abs_sum_le_sum_abs _ _
    _ ≤ s * (L * (s * m) + L * c) := h2.trans (by gcongr)
    _ = L * (m + c / s) * n := by
      rw [hss]
      field_simp

/-- Row by row, `‖f(μ, u)‖ ≤ √n |f(0, 0)| + Lm √n Σ_b |μ_b| + L Σ_j ‖column j‖`. -/
theorem norm_rowMap_le (hL : 0 ≤ L) (hLm : 0 ≤ Lm)
    (hf : ∀ μ μ' u u', |f μ u - f μ' u'| ≤ Lm * ∑ b, |μ b - μ' b| + L * ∑ j, |u j - u' j|)
    (μ : Fin k → ℝ) (u : Fin n → Fin k → ℝ) :
    ‖(WithLp.toLp 2 fun i => f μ (u i) : Vec n)‖ ≤
      Real.sqrt n * |f 0 0| + Lm * (Real.sqrt n * ∑ b, |μ b|) +
        L * ∑ j, ‖(WithLp.toLp 2 fun i => u i j : Vec n)‖ := by
  have h := norm_rowMap_sub_le hL hLm hf μ 0 u fun _ => 0
  simp only [Pi.zero_apply, sub_zero] at h
  have he : (WithLp.toLp 2 fun i => f μ (u i) : Vec n) =
      (WithLp.toLp 2 fun i => f μ (u i) - f 0 0 : Vec n) + WithLp.toLp 2 fun _ => f 0 0 := by
    ext i
    simp
  rw [he]
  refine (norm_add_le _ _).trans ?_
  rw [norm_const_vec]
  linarith

/-- Averaged over the rows, `|avg f(μ, u)| ≤ |f(0, 0)| + L (Σ_b |μ_b| + Σ_j ‖column j‖ / √n)`. -/
theorem abs_rowMap_avg_le (hn : 0 < n) (hL : 0 ≤ L)
    (hf : ∀ μ μ' u u', |f μ u - f μ' u'| ≤ L * (∑ b, |μ b - μ' b| + ∑ j, |u j - u' j|))
    (μ : Fin k → ℝ) (u : Fin n → Fin k → ℝ) :
    |(∑ i, f μ (u i)) / n| ≤
      |f 0 0| + L * (∑ b, |μ b| + ∑ j, ‖(WithLp.toLp 2 fun i => u i j : Vec n)‖ / Real.sqrt n) := by
  have h := abs_rowMap_avg_sub_le hn hL hf μ 0 u fun _ => 0
  simp only [Pi.zero_apply, sub_zero] at h
  have hc : (∑ _i : Fin n, f 0 0) / n = f 0 0 := by
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  rw [hc] at h
  have := abs_sub_abs_le_abs_sub ((∑ i, f μ (u i)) / n) (f 0 0)
  linarith

end RowMap

variable {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ}

/-- A history column gap is the vectors' gap in a matching class and zero otherwise. -/
theorem norm_history_sub_le {k : ℕ} (c : C) (H H' : Fin k → ℕ → ℝ) (j : Fin k) :
    ‖(WithLp.toLp 2 fun i : Fin (N c) => history S c H i j - history S c H' i j : Vec _)‖ ≤
      rowNorm N (S.outputClass j) (fun i => H j i - H' j i) := by
  by_cases hc : S.outputClass j = c
  · subst hc
    simp only [history, ite_true]
    rfl
  · simp only [history, hc, ite_false, sub_self]
    exact (norm_eq_zero.2 (WithLp.toLp_zero 2)).le.trans (norm_nonneg _)

/-- The `j`-th history entry of an execution is the `j`-th executed vector. -/
theorem rowVec_execute (W : WIdx S N → ℝ) {k : ℕ} (j : Fin k) :
    rowVec N (S.outputClass j) (execute S N W k j) = outVec S N W j := by
  rw [execute_at]
  rfl

/-- History differences of two executions are differences of executed vectors. -/
theorem rowVec_execute_sub (W W' : WIdx S N → ℝ) {k : ℕ} (j : Fin k) :
    rowVec N (S.outputClass j) (fun i => execute S N W k j i - execute S N W' k j i) =
      outVec S N W j - outVec S N W' j := by
  rw [execute_at, execute_at]
  rfl

/-- A history column of an execution has norm at most its executed vector's. -/
theorem norm_history_execute_le (W : WIdx S N → ℝ) {k : ℕ} (c : C) (j : Fin k) :
    ‖(WithLp.toLp 2 fun i : Fin (N c) => history S c (execute S N W k) i j : Vec _)‖ ≤ ‖outVec S N W j‖ := by
  have h := norm_history_sub_le S (N := N) c (execute S N W k) 0 j
  simp only [history, Pi.zero_apply, ite_self, sub_zero] at h
  simpa only [history, rowNorm, rowVec_execute] using h

section Moments

variable (ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- A history column gap of an execution and one with moment maps `ψ'` is at most their vectors' gap. -/
theorem norm_history_execute_sub_le_with (W W' : WIdx S N → ℝ) {k : ℕ} (c : C) (j : Fin k) :
    ‖(WithLp.toLp 2 fun i : Fin (N c) =>
      history S c (execute S N W k) i j - history S c (execute { S with ψ := ψ' } N W' k) i j : Vec _)‖ ≤
      rowNorm N (S.outputClass j)
        (next S N W (execute S N W j) - next { S with ψ := ψ' } N W' (execute { S with ψ := ψ' } N W' j)) := by
  have h := norm_history_sub_le S (N := N) c (execute S N W k) (execute { S with ψ := ψ' } N W' k) j
  rwa [execute_at, execute_at] at h

variable {S} {T : ℕ} {L Lm : ℝ}

/-- The input gap of an execution and one with moment maps `ψ'`: `Lm √n Σ_b |Δμ_b| + L Σ_j ‖Δh^j‖`. -/
theorem FeedbackLipProgram.inputE_execute_sub_le (P : FeedbackLipProgram S T L Lm) {k : ℕ} (hk : k < T)
    (W W' : WIdx S N → ℝ) :
    rowNorm N (S.inputClass k)
        (input S N (execute S N W k) - input { S with ψ := ψ' } N (execute { S with ψ := ψ' } N W' k)) ≤
      Lm * (Real.sqrt (N (S.inputClass k)) *
        ∑ b : Fin k, |outMoment S N W b - outMoment { S with ψ := ψ' } N W' b|) +
        L * ∑ j : Fin k, rowNorm N (S.outputClass j)
          (next S N W (execute S N W j) - next { S with ψ := ψ' } N W' (execute { S with ψ := ψ' } N W' j)) := by
  have he : rowNorm N (S.inputClass k)
        (input S N (execute S N W k) - input { S with ψ := ψ' } N (execute { S with ψ := ψ' } N W' k)) =
      ‖(WithLp.toLp 2 fun i : Fin (N (S.inputClass k)) =>
        S.σ k * S.φ k (fun b : Fin k => outMoment S N W b) (history S (S.inputClass k) (execute S N W k) i) -
          S.σ k * S.φ k (fun b : Fin k => outMoment { S with ψ := ψ' } N W' b)
            (history S (S.inputClass k) (execute { S with ψ := ψ' } N W' k) i) : Vec _)‖ := by
    simp only [rowNorm, rowVec, Pi.sub_apply, input_execute]
    rfl
  rw [he]
  refine (norm_rowMap_sub_le P.L_nonneg P.Lm_nonneg (P.input_lip k hk) _ _ _ _).trans ?_
  gcongr with j
  · exact P.L_nonneg
  · exact norm_history_execute_sub_le_with S ψ' W W' _ j

/-- The moment gap of an execution and one with moment maps `ψ'` within `e` of `ψ_b`:
    `e + Lm (Σ_a |Δμ_a| + Σ_j ‖Δh^j‖ / √n)`. -/
theorem FeedbackLipProgram.abs_outMoment_sub_le (P : FeedbackLipProgram S T L Lm) {b : ℕ} (hb : b < T)
    (hn : 0 < N (S.momentClass b)) {e : ℝ} (he : ∀ μ u, |S.ψ b μ u - ψ' b μ u| ≤ e) (W W' : WIdx S N → ℝ) :
    |outMoment S N W b - outMoment { S with ψ := ψ' } N W' b| ≤
      e + Lm * (∑ a : Fin b, |outMoment S N W a - outMoment { S with ψ := ψ' } N W' a| +
        ∑ j : Fin b, rowNorm N (S.outputClass j)
          (next S N W (execute S N W j) - next { S with ψ := ψ' } N W' (execute { S with ψ := ψ' } N W' j)) /
            Real.sqrt (N (S.momentClass b))) := by
  let μ' := fun a : Fin b => outMoment { S with ψ := ψ' } N W' a
  let u' (i : Fin (N (S.momentClass b))) := history S (S.momentClass b) (execute { S with ψ := ψ' } N W' b) i
  -- Swapping `ψ_b` for `ψ'_b` at the second execution's arguments costs at most `e` per row.
  have hswap :
      |(∑ i, S.ψ b μ' (u' i)) / N (S.momentClass b) - (∑ i, ψ' b μ' (u' i)) / N (S.momentClass b)| ≤ e := by
    rw [← sub_div, ← sum_sub_distrib, abs_div, Nat.abs_cast, div_le_iff₀ (Nat.cast_pos.2 hn)]
    refine (abs_sum_le_sum_abs _ _).trans ?_
    simpa only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm] using
      sum_le_sum fun i (_ : i ∈ univ) => he μ' (u' i)
  rw [outMoment_eq S N W b, outMoment_eq { S with ψ := ψ' } N W' b]
  refine (abs_sub_le _ ((∑ i, S.ψ b μ' (u' i)) / N (S.momentClass b)) _).trans ?_
  rw [add_comm e]
  refine add_le_add ((abs_rowMap_avg_sub_le hn P.Lm_nonneg (P.moment_lip b hb) _ _ _ _).trans ?_) hswap
  gcongr with j
  · exact P.Lm_nonneg
  · exact norm_history_execute_sub_le_with S ψ' W W' _ j

end Moments

/-- A history column gap of two executions has norm at most their vectors' gap. -/
theorem norm_history_execute_sub_le (W W' : WIdx S N → ℝ) {k : ℕ} (c : C) (j : Fin k) :
    ‖(WithLp.toLp 2 fun i : Fin (N c) =>
      history S c (execute S N W k) i j - history S c (execute S N W' k) i j : Vec _)‖ ≤
      ‖outVec S N W j - outVec S N W' j‖ :=
  norm_history_execute_sub_le_with S S.ψ W W' c j

variable {S} {T : ℕ} {L Lm : ℝ}

/-- The input of an execution: `√n (B + Lm Σ_b |μ_b|) + L Σ_j ‖h^j‖`. -/
theorem FeedbackLipProgram.inputE_execute_norm_le (P : FeedbackLipProgram S T L Lm) {B : ℝ}
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) {k : ℕ} (hk : k < T) (W : WIdx S N → ℝ) :
    ‖inputE S N (execute S N W k)‖ ≤
      Real.sqrt (N (S.inputClass k)) * (B + Lm * ∑ b : Fin k, |outMoment S N W b|) +
        L * ∑ j : Fin k, ‖outVec S N W j‖ := by
  have he : inputE S N (execute S N W k) = WithLp.toLp 2 fun i : Fin (N (S.inputClass k)) =>
      S.σ k * S.φ k (fun b : Fin k => outMoment S N W b) (history S (S.inputClass k) (execute S N W k) i) := by
    ext i
    simp [inputE, input_execute]
  rw [he]
  refine (norm_rowMap_le (f := fun μ u => S.σ k * S.φ k μ u) P.L_nonneg P.Lm_nonneg (P.input_lip k hk) _
    _).trans ?_
  have hs := Finset.sum_le_sum (s := univ) fun (j : Fin k) _ => norm_history_execute_le S W (S.inputClass k) j
  have := P.L_nonneg
  have h0 := Real.sqrt_nonneg (N (S.inputClass k))
  nlinarith [mul_le_mul_of_nonneg_left (hb k hk).1 h0, mul_le_mul_of_nonneg_left hs this]

/-- A moment of an execution: `B + Lm (Σ_a |μ_a| + Σ_j ‖h^j‖ / √n)`. -/
theorem FeedbackLipProgram.abs_outMoment_le (P : FeedbackLipProgram S T L Lm) {B : ℝ}
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) {b : ℕ} (hbT : b < T)
    (hn : 0 < N (S.momentClass b)) (W : WIdx S N → ℝ) :
    |outMoment S N W b| ≤ B + Lm * (∑ a : Fin b, |outMoment S N W a| +
      ∑ j : Fin b, ‖outVec S N W j‖ / Real.sqrt (N (S.momentClass b))) := by
  rw [outMoment_eq]
  refine (abs_rowMap_avg_le hn P.Lm_nonneg (P.moment_lip b hbT) _ _).trans ?_
  have hs : ∑ j : Fin b, ‖(WithLp.toLp 2 fun i : Fin (N (S.momentClass b)) =>
      history S (S.momentClass b) (execute S N W b) i j : Vec _)‖ / Real.sqrt (N (S.momentClass b)) ≤
      ∑ j : Fin b, ‖outVec S N W j‖ / Real.sqrt (N (S.momentClass b)) :=
    sum_le_sum fun j _ => div_le_div_of_nonneg_right (norm_history_execute_le S W _ j) (Real.sqrt_nonneg _)
  have := P.Lm_nonneg
  nlinarith [(hb b hbT).2, mul_le_mul_of_nonneg_left hs this]

end TensorEngine.VardimReal
