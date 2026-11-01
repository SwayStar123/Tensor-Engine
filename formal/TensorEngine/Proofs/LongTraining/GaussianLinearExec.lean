/- The full normalized matrix dynamics are exactly the repository's executed μP SGD. -/
import TensorEngine.Proofs.LongTraining.GaussianLinearStep
import TensorEngine.Proofs.LongTraining.GaussianStabilityInit

open MeasureTheory Filter Topology Finset

noncomputable section
namespace TensorEngine.LongTraining.GaussianLinear
open Programs Programs.GenX

lemma state_ext {n : ℕ} (s t : State n) (hu : s.u = t.u)
    (hA : s.A = t.A) (hv : s.v = t.v) : s = t := by
  cases s
  cases t
  cases hu
  cases hA
  cases hv
  rfl

def ofNetwork {n : ℕ} (θ : GaussianNetwork n) : State n where
  u := fun i => θ.1 i 0
  A := fun i j => θ.2.1 i j / Real.sqrt n
  v := θ.2.2

lemma mv_ofNetwork {n : ℕ} (θ : GaussianNetwork n) :
    mv (ofNetwork θ).A (ofNetwork θ).u = netH2 id θ.2.1 θ.1 ![1, 0] := by
  funext i
  simp only [mv, ofNetwork, netH2_apply, netH1_apply, Fin.sum_univ_two,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one,
    mul_one, mul_zero, add_zero, id_eq]
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro j _
  ring

lemma out_ofNetwork {n : ℕ} (θ : GaussianNetwork n) :
    out (ofNetwork θ) = netOut id θ.2.1 θ.1 θ.2.2 ![1, 0] := by
  rw [out, mv_ofNetwork, avgDot, netOut_apply]
  simp only [ofNetwork, id_eq, div_eq_mul_inv, one_mul]

lemma dx1_ofNetwork {n : ℕ} (θ : GaussianNetwork n) (y : ℝ) :
    netDx1 id (fun _ => 1) (fun f => f - y) θ.2.1 θ.1 θ.2.2 ![1, 0] =
      fun i => (out (ofNetwork θ) - y) * mv (tr (ofNetwork θ).A) (ofNetwork θ).v i := by
  funext i
  rw [out_ofNetwork]
  simp only [netDx1, netDelta2, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum,
    mul_one, mv, tr, ofNetwork, Finset.mul_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- Normalizing the hidden matrix commutes with every simultaneous executed SGD step. -/
theorem ofNetwork_step {n : ℕ} (hn : 0 < n) (θ : GaussianNetwork n) (y η : ℝ) :
    ofNetwork
      (netStepU id (fun _ => 1) (fun f => f - y) η θ.2.1 θ.1 θ.2.2 ![1, 0],
       netStepW id (fun _ => 1) (fun f => f - y) η θ.2.1 θ.1 θ.2.2 ![1, 0],
       netStepV id (fun f => f - y) η θ.2.1 θ.1 θ.2.2 ![1, 0]) =
      step y η (ofNetwork θ) := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.ne_of_gt hn)
  have hs : Real.sqrt (n : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 hn)
  have hs2 : Real.sqrt (n : ℝ) ^ 2 = n := Real.sq_sqrt (Nat.cast_nonneg n)
  apply state_ext
  · funext i
    change netStepU id (fun _ => 1) (fun f => f - y) η θ.2.1 θ.1 θ.2.2 ![1, 0] i 0 = _
    rw [netStepU, netGradU, dx1_ofNetwork]
    simp only [step, shift, ofNetwork, Matrix.cons_val_zero, mul_one]
    field_simp
    ring
  · funext i j
    change netStepW id (fun _ => 1) (fun f => f - y) η θ.2.1 θ.1 θ.2.2 ![1, 0] i j / Real.sqrt n = _
    simp only [netStepW, netGradW, netDelta2, netH1_apply, Fin.sum_univ_two,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one, mul_one, mul_zero, add_zero,
      id_eq, step, shift, outer]
    rw [out_ofNetwork]
    simp only [ofNetwork]
    field_simp
    linear_combination (η * (netOut id θ.2.1 θ.1 θ.2.2 ![1, 0] - y) *
      θ.2.2 i * θ.1 j 0) * hs2
  · funext i
    change netStepV id (fun f => f - y) η θ.2.1 θ.1 θ.2.2 ![1, 0] i = _
    simp only [netStepV, netGradV, id_eq, step, shift]
    rw [out_ofNetwork, mv_ofNetwork]
    simp only [ofNetwork]
    field_simp
    ring

end TensorEngine.LongTraining.GaussianLinear
