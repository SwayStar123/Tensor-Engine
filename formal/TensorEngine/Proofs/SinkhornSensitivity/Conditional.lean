import TensorEngine.Proofs.SinkhornSensitivity.Oscillation
import TensorEngine.Proofs.SinkhornSensitivity.Potential
import TensorEngine.Proofs.StreamMix

/-! Cross ratios and conditional total-variation bounds for potential states. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

variable {n : ℕ}

private lemma sinkhornSoftmax_pos (ε : ℝ) (Z : Fin n → Fin n → ℝ)
    (hn : 1 ≤ n) (hε : 0 ≤ ε) (i j : Fin n) :
    0 < Ops.sinkhornSoftmax ε Z i j := by
  simp only [Ops.sinkhornSoftmax, Ops.softmaxRow, Ops.exp_real, Ops.sumFin_eq_sum]
  have hs : 0 < ∑ k, Real.exp (Z i k - Ops.maxFin n (Z i)) :=
    Finset.sum_pos (fun _ _ ↦ Real.exp_pos _) ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  exact add_pos_of_pos_of_nonneg (div_pos (Real.exp_pos _) hs) hε

/-- Diagonal potential scalings leave the input cross ratio unchanged. -/
theorem scaled_cross_ratio (B : Fin n → Fin n → ℝ) (z : State n) :
    ∀ i k j l, scaled B z i j * scaled B z k l *
        (Real.exp (B i l) * Real.exp (B k j)) =
      scaled B z i l * scaled B z k j *
        (Real.exp (B i j) * Real.exp (B k l)) := by
  intro i k j l
  simp only [scaled, ← Real.exp_add]
  congr 1
  ring

/-- Bounded logits give the required cross-ratio bound for the logged input. -/
theorem logInput_cross_ratio (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hn : 1 ≤ n) (hε : 0 ≤ ε) (hZ : ∀ i j, |Z i j| ≤ H) :
    let B := logInput ε Z
    let R := Real.exp (2 * H)
    ∀ i k j l, Real.exp (B i j) * Real.exp (B k l) ≤
      R ^ 2 * (Real.exp (B i l) * Real.exp (B k j)) := by
  dsimp only
  have hinput (i j : Fin n) : Real.exp (logInput ε Z i j) =
      Ops.sinkhornSoftmax ε Z i j := by
    rw [logInput, Real.exp_log]
    exact sinkhornSoftmax_pos ε Z hn hε i j
  simp_rw [hinput]
  intro i k j l
  have hij := TensorEngine.sinkhornSoftmax_row_ratio ε H Z hε hZ i l j
  have hkl := TensorEngine.sinkhornSoftmax_row_ratio ε H Z hε hZ k j l
  have hR0 : 0 ≤ Real.exp (2 * H) := (Real.exp_pos _).le
  calc
    Ops.sinkhornSoftmax ε Z i j * Ops.sinkhornSoftmax ε Z k l ≤
        (Real.exp (2 * H) * Ops.sinkhornSoftmax ε Z i l) *
          (Real.exp (2 * H) * Ops.sinkhornSoftmax ε Z k j) :=
      mul_le_mul hij hkl (sinkhornSoftmax_pos ε Z hn hε k l).le
        (mul_nonneg hR0 (sinkhornSoftmax_pos ε Z hn hε i l).le)
    _ = Real.exp (2 * H) ^ 2 *
        (Ops.sinkhornSoftmax ε Z i l * Ops.sinkhornSoftmax ε Z k j) := by ring

/-- Every potential state's row conditionals obey the input TV bound. -/
theorem state_row_tv (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hn : 1 ≤ n) (hε : 0 ≤ ε) (hZ : ∀ i j, |Z i j| ≤ H) (z : State n) :
    let B := logInput ε Z
    let R := Real.exp (2 * H)
    let X := scaled B z
    ∀ i k, ∑ j, max (X i j / ∑ l, X i l - X k j / ∑ l, X k l) 0 ≤
      (R - 1) / (R + 1) := by
  dsimp only
  apply rowConditional_tv
  · intro i j
    exact Real.exp_pos _
  · have i : Fin n := ⟨0, hn⟩
    have hH : 0 ≤ H := (abs_nonneg (Z i i)).trans (hZ i i)
    exact Real.one_le_exp (by linarith)
  · intro i k j l
    have hcancel := scaled_cross_ratio (logInput ε Z) z i k j l
    have hbase := logInput_cross_ratio ε H Z hn hε hZ i k j l
    have hc : 0 < Real.exp (logInput ε Z i l) * Real.exp (logInput ε Z k j) :=
      mul_pos (Real.exp_pos _) (Real.exp_pos _)
    apply le_of_mul_le_mul_right
    · calc
      scaled (logInput ε Z) z i j * scaled (logInput ε Z) z k l *
          (Real.exp (logInput ε Z i l) * Real.exp (logInput ε Z k j)) =
          scaled (logInput ε Z) z i l * scaled (logInput ε Z) z k j *
            (Real.exp (logInput ε Z i j) * Real.exp (logInput ε Z k l)) := hcancel
      _ ≤ scaled (logInput ε Z) z i l * scaled (logInput ε Z) z k j *
            (Real.exp (2 * H) ^ 2 *
              (Real.exp (logInput ε Z i l) * Real.exp (logInput ε Z k j))) :=
        mul_le_mul_of_nonneg_left hbase
          (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)
      _ = Real.exp (2 * H) ^ 2 *
            (scaled (logInput ε Z) z i l * scaled (logInput ε Z) z k j) *
              (Real.exp (logInput ε Z i l) * Real.exp (logInput ε Z k j)) := by ring
    · exact hc

/-- Every potential state's column conditionals obey the input TV bound. -/
theorem state_col_tv (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hn : 1 ≤ n) (hε : 0 ≤ ε) (hZ : ∀ i j, |Z i j| ≤ H) (z : State n) :
    let B := logInput ε Z
    let R := Real.exp (2 * H)
    let X := scaled B z
    ∀ j k, ∑ i, max (X i j / ∑ l, X l j - X i k / ∑ l, X l k) 0 ≤
      (R - 1) / (R + 1) := by
  dsimp only
  apply colConditional_tv
  · intro i j
    exact Real.exp_pos _
  · have i : Fin n := ⟨0, hn⟩
    have hH : 0 ≤ H := (abs_nonneg (Z i i)).trans (hZ i i)
    exact Real.one_le_exp (by linarith)
  · intro i k j l
    have hcancel := scaled_cross_ratio (logInput ε Z) z i k j l
    have hbase := logInput_cross_ratio ε H Z hn hε hZ i k j l
    have hc : 0 < Real.exp (logInput ε Z i l) * Real.exp (logInput ε Z k j) :=
      mul_pos (Real.exp_pos _) (Real.exp_pos _)
    apply le_of_mul_le_mul_right
    · calc
      scaled (logInput ε Z) z i j * scaled (logInput ε Z) z k l *
          (Real.exp (logInput ε Z i l) * Real.exp (logInput ε Z k j)) =
          scaled (logInput ε Z) z i l * scaled (logInput ε Z) z k j *
            (Real.exp (logInput ε Z i j) * Real.exp (logInput ε Z k l)) := hcancel
      _ ≤ scaled (logInput ε Z) z i l * scaled (logInput ε Z) z k j *
            (Real.exp (2 * H) ^ 2 *
              (Real.exp (logInput ε Z i l) * Real.exp (logInput ε Z k j))) :=
        mul_le_mul_of_nonneg_left hbase
          (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)
      _ = Real.exp (2 * H) ^ 2 *
            (scaled (logInput ε Z) z i l * scaled (logInput ε Z) z k j) *
              (Real.exp (logInput ε Z i l) * Real.exp (logInput ε Z k j)) := by ring
    · exact hc

#print axioms scaled_cross_ratio
#print axioms logInput_cross_ratio
#print axioms state_row_tv
#print axioms state_col_tv

end TensorEngine.SinkhornSensitivity
