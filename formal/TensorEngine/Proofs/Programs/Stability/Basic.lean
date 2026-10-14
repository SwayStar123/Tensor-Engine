/- Stability of programs (round 3): basic facts on mean squares, operator norms and convergence in
   probability of mean squares (`MsApprox`, `BddInProb`). Statement list: `Stability/Perturb.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Stability.Defs

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Stab

variable {M : ℕ}

/-! ### Operator norms and the mean square of a matrix-vector product -/

/-- The bound with an explicit constant. -/
def OpNormBoundC (M : ℕ) (C : ℝ) : Prop :=
  ∀ w : Fin M, Tendsto (fun n => matsLaw M n
    {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) C}) atTop (nhds 0)

lemma opNormBound_iff : OpNormBound M ↔ ∃ C, OpNormBoundC M C := Iff.rfl

lemma ms_nonneg {n : ℕ} (v : Fin n → ℝ) : 0 ≤ ms v :=
  div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n)

lemma ms_neg {n : ℕ} (v : Fin n → ℝ) : ms (-v) = ms v := by
  simp [ms]

lemma ms_sub_comm {n : ℕ} (a b : Fin n → ℝ) : ms (a - b) = ms (b - a) := by
  rw [← neg_sub, ms_neg]

lemma ms_add_le {n : ℕ} (a b : Fin n → ℝ) : ms (a + b) ≤ 2 * ms a + 2 * ms b := by
  unfold ms
  rw [mul_div_assoc', mul_div_assoc', ← add_div]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  simp only [Pi.add_apply]
  nlinarith [sq_nonneg (a i - b i)]

/-- An operator-norm bound passes to the transpose: ‖Aᵀ‖ = ‖A‖. -/
lemma opNormLe_transpose {n : ℕ} {A : Fin n → Fin n → ℝ} {C : ℝ} (h : OpNormLe A C) :
    OpNormLe (fun i j => A j i) C := by
  intro v
  set w : Fin n → ℝ := fun i => ∑ j, A j i * v j with hw
  set S : ℝ := ∑ i, w i ^ 2 with hS
  show S ≤ C ^ 2 * ∑ j, v j ^ 2
  have hS0 : 0 ≤ S := sum_nonneg fun i _ => sq_nonneg _
  have hSeq : S = ∑ j, v j * ∑ i, A j i * w i := by
    calc S = ∑ i, (∑ j, A j i * v j) * w i := by simp only [hS, sq]; rfl
      _ = ∑ j, v j * ∑ i, A j i * w i := by
        simp only [sum_mul, mul_sum]
        rw [sum_comm]
        exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have hcs := sum_mul_sq_le_sq_mul_sq univ v (fun j => ∑ i, A j i * w i)
  rw [← hSeq] at hcs
  have hAw := h w
  have hv0 : 0 ≤ ∑ j, v j ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have h2 : S ^ 2 ≤ (∑ j, v j ^ 2) * (C ^ 2 * S) :=
    hcs.trans (mul_le_mul_of_nonneg_left hAw hv0)
  rcases hS0.eq_or_lt with h0 | hpos
  · rw [← h0]; positivity
  · have : S * S ≤ (C ^ 2 * ∑ j, v j ^ 2) * S := by nlinarith
    exact le_of_mul_le_mul_right this hpos

lemma opNormLe_transpose_iff {n : ℕ} {A : Fin n → Fin n → ℝ} {C : ℝ} :
    OpNormLe (fun i j => A j i) C ↔ OpNormLe A C :=
  ⟨fun h => opNormLe_transpose h, fun h => opNormLe_transpose h⟩

/-- ms((1/√n) W x − (1/√n) W x') ≤ C² ms(x − x') when ‖W/√n‖ ≤ C, for the forward (`Ops.linear`) and the
    transposed (`Ops.linearT`) use. -/
lemma ms_op_sub_le (b : Bool) {n : ℕ} (W : Fin n → Fin n → ℝ) (x x' : Fin n → ℝ) {C : ℝ}
    (h : OpNormLe (fun i j => W i j / Real.sqrt n) C) :
    ms (fun i => (if b then Ops.linearT (1 / Real.sqrt n) W x else Ops.linear (1 / Real.sqrt n) W x) i
        - (if b then Ops.linearT (1 / Real.sqrt n) W x' else Ops.linear (1 / Real.sqrt n) W x') i)
      ≤ C ^ 2 * ms (x - x') := by
  unfold ms
  rw [mul_div_assoc']
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)
  cases b
  · have he : ∀ i, (Ops.linear (1 / Real.sqrt n) W x i - Ops.linear (1 / Real.sqrt n) W x' i)
        = ∑ j, W i j / Real.sqrt n * (x - x') j := by
      intro i
      simp only [Ops.linear_apply, Pi.sub_apply, sum_mul, ← sum_sub_distrib]
      exact sum_congr rfl fun j _ => by ring
    simp only [Bool.false_eq_true, ite_false, he]
    exact h (x - x')
  · have he : ∀ i, (Ops.linearT (1 / Real.sqrt n) W x i - Ops.linearT (1 / Real.sqrt n) W x' i)
        = ∑ j, W j i / Real.sqrt n * (x - x') j := by
      intro i
      simp only [Ops.linearT_apply, Pi.sub_apply, sum_mul, ← sum_sub_distrib]
      exact sum_congr rfl fun j _ => by ring
    simp only [ite_true, he]
    exact opNormLe_transpose h (x - x')

/-! ### Convergence in probability of mean squares -/

/-- ms V ≤ η + o(1) in probability. -/
def MsApprox (η : ℝ) (V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | η + ε ≤ ms (V n Ws)}) atTop (nhds 0)

/-- A width-indexed random real is bounded in probability (tight). -/
def BddInProb (Y : (n : ℕ) → (Idx M n → ℝ) → ℝ) : Prop :=
  ∀ δ : ENNReal, 0 < δ → ∃ B : ℝ, ∀ᶠ n in atTop, matsLaw M n {Ws | B < Y n Ws} ≤ δ

/-- Squeeze: a bad set inside the union of two vanishing bad sets vanishes. -/
lemma tendsto_measure_zero_of_subset {S A B : (n : ℕ) → Set (Idx M n → ℝ)}
    (hs : ∀ n, S n ⊆ A n ∪ B n)
    (hA : Tendsto (fun n => matsLaw M n (A n)) atTop (nhds 0))
    (hB : Tendsto (fun n => matsLaw M n (B n)) atTop (nhds 0)) :
    Tendsto (fun n => matsLaw M n (S n)) atTop (nhds 0) := by
  have hAB : Tendsto (fun n => matsLaw M n (A n) + matsLaw M n (B n)) atTop (nhds 0) := by
    simpa using hA.add hB
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hAB (fun _ => zero_le) fun n => ?_
  exact (measure_mono (hs n)).trans (measure_union_le _ _)

lemma tendsto_measure_zero_of_subset' {S A : (n : ℕ) → Set (Idx M n → ℝ)} (hs : ∀ n, S n ⊆ A n)
    (hA : Tendsto (fun n => matsLaw M n (A n)) atTop (nhds 0)) :
    Tendsto (fun n => matsLaw M n (S n)) atTop (nhds 0) :=
  tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hA (fun _ => zero_le)
    fun n => measure_mono (hs n)

lemma msApprox_zero_iff {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} : MsApprox 0 V ↔ MsToZero V := by
  simp only [MsApprox, MsToZero, zero_add]

lemma MsApprox.mono {η η' : ℝ} {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} (h : MsApprox η V)
    (hη : η ≤ η') : MsApprox η' V := fun ε hε =>
  tendsto_measure_zero_of_subset' (fun n Ws (hw : η' + ε ≤ _) => (show η + ε ≤ _ by linarith)) (h ε hε)

lemma msToZero_of_msApprox {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} (h : ∀ η, 0 < η → MsApprox η V) :
    MsToZero V := fun ε hε =>
  tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ _) => (show ε / 2 + ε / 2 ≤ _ by linarith))
    (h (ε / 2) (by linarith) (ε / 2) (by linarith))

/-- Domination: if ms V ≤ c · ms U pointwise, U → 0 gives V → 0. -/
lemma msToZero_of_le {U V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} {c : ℝ}
    (hle : ∀ n Ws, ms (V n Ws) ≤ c * ms (U n Ws)) (hU : MsToZero U) : MsToZero V := by
  intro ε hε
  have hc : 0 < |c| + 1 := by positivity
  refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ ms (V n Ws)) => ?_) (hU (ε / (|c| + 1)) (by positivity))
  show ε / (|c| + 1) ≤ ms (U n Ws)
  rw [div_le_iff₀ hc]
  have h1 := hle n Ws
  have h2 : c * ms (U n Ws) ≤ ms (U n Ws) * (|c| + 1) := by
    have := ms_nonneg (U n Ws)
    nlinarith [le_abs_self c]
  linarith

lemma msToZero_neg {V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} (h : MsToZero V) :
    MsToZero (fun n Ws => -V n Ws) :=
  msToZero_of_le (c := 1) (fun n Ws => by rw [ms_neg, one_mul]) h

lemma msToZero_comm {A B : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} :
    MsToZero (fun n Ws => A n Ws - B n Ws) ↔ MsToZero (fun n Ws => B n Ws - A n Ws) :=
  ⟨fun h => msToZero_of_le (c := 1) (fun n Ws => by rw [ms_sub_comm, one_mul]) h,
   fun h => msToZero_of_le (c := 1) (fun n Ws => by rw [ms_sub_comm, one_mul]) h⟩

lemma msApprox_add {η η' : ℝ} {U V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} (hU : MsApprox η U)
    (hV : MsApprox η' V) : MsApprox (2 * η + 2 * η') (fun n Ws => U n Ws + V n Ws) := by
  intro ε hε
  refine tendsto_measure_zero_of_subset (A := fun n => {Ws | η + ε / 4 ≤ ms (U n Ws)})
    (B := fun n => {Ws | η' + ε / 4 ≤ ms (V n Ws)}) (fun n Ws hw => ?_) (hU _ (by linarith))
    (hV _ (by linarith))
  have hw' : 2 * η + 2 * η' + ε ≤ ms (U n Ws + V n Ws) := hw
  have := ms_add_le (U n Ws) (V n Ws)
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc
  linarith [hc.1, hc.2]

lemma msToZero_add {U V : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} (hU : MsToZero U) (hV : MsToZero V) :
    MsToZero (fun n Ws => U n Ws + V n Ws) := by
  have := msApprox_add (msApprox_zero_iff.2 hU) (msApprox_zero_iff.2 hV)
  rw [mul_zero, add_zero] at this
  exact msApprox_zero_iff.1 this

end TensorEngine.Programs.Stab
