-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.VarianceCenter
import TensorEngine.Proofs.VardimRate.BetaStar.FreshGain

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The written row at a variance-witness matrix multiplication. -/
def varianceEmit (c : C) (D p : ℕ) (T : ℝ) (terminal : Bool) (n : C → ℕ) (k : ℕ)
    (W : WIdx (varianceWitness c D p T terminal).spec n → ℝ) (i : Fin (n c)) : ℝ :=
  execute (varianceWitness c D p T terminal).spec n W (k+1) (Fin.last k) i

/-- The actual payload of the rank-free square readout. -/
def variancePayload (c : C) (D p : ℕ) (T : ℝ) (terminal : Bool) (n : C → ℕ) (k : ℕ)
    (W : WIdx (varianceWitness c D p T terminal).spec n → ℝ) (i : Fin (n c)) : ℝ :=
  input (varianceWitness c D p T terminal).spec n
    (execute (varianceWitness c D p T terminal).spec n W k) i

theorem varianceEmit_measurable (c : C) (D p : ℕ) (hD : 2 ≤ D) (T : ℝ) (terminal : Bool)
    (n : C → ℕ) (k : ℕ) (hk : k < D+1) :
    Measurable (varianceEmit c D p T terminal n k) := by
  obtain ⟨L,hL⟩ := (variance_program_valid c D p 0 hD T terminal).regularity
  refine Measurable.of_eval fun i => ?_
  exact (continuous_execute_feedback _ n (fun t ht => hL.continuous_input ht)
    (fun t ht => hL.continuous_moment ht) (k+1) hk (Fin.last k) i).measurable

/-- Redrawing a fresh matrix gives precisely the Gaussian matrix action on its unchanged payload. -/
theorem varianceEmit_replace (c : C) (D p : ℕ) (T : ℝ) (terminal : Bool) (n : C → ℕ)
    (k : ℕ) (hk : k < D) (hfresh : 2*(D/2)-1 ≤ k)
    (W : WIdx (varianceWitness c D p T terminal).spec n → ℝ)
    (A : Matrix (Fin (n c)) (Fin (n c)) ℝ) :
    let S := (varianceWitness c D p T terminal).spec
    varianceEmit c D p T terminal n k
      (replaceSquare S n c (fun _ => rfl) (fun _ => rfl) (S.mat k) W A) =
      ((1/Real.sqrt (n c:ℝ)) • A).mulVec (variancePayload c D p T terminal n k W) := by
  let S := (varianceWitness c D p T terminal).spec
  let W' := replaceSquare S n c (fun _ => rfl) (fun _ => rfl) (S.mat k) W A
  have hprior := replaceSquare_prefix S n c (fun _ => rfl) (fun _ => rfl) (S.mat k) W A k
    (variance_read_fresh c D p T terminal k hk hfresh)
  have hmat : matrix S W' (S.mat k) = A := by
    funext i j
    exact replaceSquare_block S n c (fun _ => rfl) (fun _ => rfl) (S.mat k) W A i j
  have htr : S.tr k = false := by simp [S,varianceWitness,square,not_lt_of_ge hfresh]
  funext i
  change execute S n W' (k+1) (Fin.last k) i = _
  rw [execute,Fin.snoc_last,next,htr]
  simp only [Bool.false_eq_true,if_false]
  let g : Fin (n c) → ℝ := variancePayload c D p T terminal n k W
  let M : Fin (n c) → Fin (n c) → ℝ := matrix S W' (S.mat k)
  have hM : M = A := hmat
  have hv : (fun j : Fin (n c) => input S n (execute S n W' k) j) = g := by
    rw [hprior]
    rfl
  change Programs.eg (Ops.linear (1/Real.sqrt (n c)) M
      (fun j : Fin (n c) => input S n (execute S n W' k) j)) i =
    ((1/Real.sqrt (n c)) • A).mulVec g i
  rw [hM,hv]
  calc
    _ = Ops.linear (1/Real.sqrt (n c)) (fun i j : Fin (n c) => A i j) g i := Programs.eg_of_lt _ i
    _ = _ := by
      rw [Ops.linear_apply,Matrix.mulVec_apply_eq_sum,sum_mul]
      exact sum_congr rfl fun j _ => by
        change (A i j * g j) * (1/Real.sqrt (n c)) = (1/Real.sqrt (n c)*A i j)*g j
        ring

theorem variancePayload_first (c : C) (D p : ℕ) (hD : 2 ≤ D) (T : ℝ) (terminal : Bool)
    (n : C → ℕ) (W : WIdx (varianceWitness c D p T terminal).spec n → ℝ) :
    let j := 2*(D/2)-1
    let base := chain c j p (fun x => reluPow p T x^2) false id
    variancePayload c D p T terminal n j W = fun i =>
      (Real.sqrt (base.center (fun _ => 1)))⁻¹*reluPow p T (varianceEmit c D p T terminal n (j-1) W i) := by
  let j := 2*(D/2)-1
  have hj : 0 < j := by unfold j; omega
  have hjD : j < D := by unfold j; omega
  have hj' : j-1 < j := by omega
  let S := (varianceWitness c D p T terminal).spec
  have hclass (l : Fin j) : S.outputClass l = S.inputClass j := by
    unfold Spec.inputClass Spec.outputClass
    split <;> split <;> rfl
  funext i
  have hh : history S (S.inputClass j) (execute S n W j) i =
      fun l => execute S n W j l i := funext (fun l => if_pos (hclass l))
  change input S n (execute S n W j) i = _
  unfold input
  rw [hh]
  have hjl : ¬j < 2*(D/2)-1 := lt_irrefl _
  have hje : j = 2*(D/2)-1 := rfl
  simp only [S,varianceWitness,square,if_pos hjD,one_mul,
    if_neg hj.ne',if_neg hjl,if_pos hje,readAt,dif_pos hj',varianceEmit,
    execute_at,Fin.val_last]
  have he : execute S n W j ⟨j-1,hj'⟩ i = varianceEmit c D p T terminal n (j-1) W i := by
    change _ = execute S n W (j-1+1) (Fin.last (j-1)) i
    simp only [execute_at,Fin.val_last,Fin.val_mk]
  exact congrArg (fun x => (Real.sqrt ((chain c j p (fun x => reluPow p T x^2) false id).center
    (fun _ => 1)))⁻¹ * reluPow p T x) he

theorem variancePayload_last (c : C) (D p : ℕ) (hD : 2 ≤ D) (T : ℝ) (terminal : Bool)
    (hnD : D%2 ≠ 0) (n : C → ℕ)
    (W : WIdx (varianceWitness c D p T terminal).spec n → ℝ) :
    let j := 2*(D/2)-1
    variancePayload c D p T terminal n (j+1) W = fun i =>
      clipUnit (varianceEmit c D p T terminal n j W i) := by
  let j := 2*(D/2)-1
  have hjD : j+1 < D := by unfold j; omega
  let S := (varianceWitness c D p T terminal).spec
  have hclass (l : Fin (j+1)) : S.outputClass l = S.inputClass (j+1) := by
    unfold Spec.inputClass Spec.outputClass
    split <;> split <;> rfl
  funext i
  have hh : history S (S.inputClass (j+1)) (execute S n W (j+1)) i =
      fun l => execute S n W (j+1) l i := funext (fun l => if_pos (hclass l))
  change input S n (execute S n W (j+1)) i = _
  unfold input
  rw [hh]
  have hn₁ : ¬j+1 < 2*(D/2)-1 := by change ¬j+1 < j; omega
  have hn₂ : j+1 ≠ 2*(D/2)-1 := by change j+1 ≠ j; omega
  simp only [S,varianceWitness,square,if_pos hjD,one_mul,Nat.succ_ne_zero,if_false,
    if_neg hn₁,if_neg hn₂,readAt,Nat.add_sub_cancel,dif_pos (Nat.lt_succ_self j),
    varianceEmit,execute_at,Fin.val_last,clipUnit]
  have he : execute S n W (j+1) (Fin.last j) i = varianceEmit c D p T terminal n j W i := rfl
  exact congrArg clipUnit he

end TensorEngine.VardimReal.BetaStar
