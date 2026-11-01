/- A structured, all-layer training witness inside the executed GenX MLP.
   This initialization is correlated and is not the iid Gaussian `matsLaw`. -/
import TensorEngine.Proofs.Programs.General.X.MlpTExec
import TensorEngine.Proofs.LongTraining.Contract

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

/-- Constant raw matrices realizing the balanced rank-one network at every positive width. -/
def balancedWs (T n : ℕ) (w : ℝ) : Idx (tK T + 1) n → ℝ :=
  fun _ => w / Real.sqrt n

lemma balancedWs_initial_row (act dact dl : ℝ → ℝ) (η : ℝ) (T n : ℕ)
    (hn : 0 < n) (w : ℝ) (i : Fin n) (k : ℕ) (hk : k < 2) :
    tRw act dact dl η T (balancedWs T n w) i k = w := by
  have hkK : k < tK T := by unfold tK bsz; omega
  have htr : tTr T k = false := by simp [tTr, show ¬ 2 ≤ k by omega]
  have hphi : ∀ m u, tPhi act dact dl η T k m u = 1 := by
    intro m u
    simp [tPhi, show ¬ 2 ≤ k by omega]
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hs : Real.sqrt (n : ℝ) ≠ 0 := Real.sqrt_ne_zero'.mpr (by exact_mod_cast hn)
  change eg (tG act dact dl η T (balancedWs T n w) i) k = w
  rw [eg, dif_pos hkK, tG_col act dact dl η T (balancedWs T n w) hkK i, htr]
  simp only [Bool.false_eq_true, ite_false, hphi, Ops.linear_apply, blk, balancedWs,
    mul_one, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hs2 := Real.sq_sqrt (Nat.cast_nonneg n)
  field_simp
  rw [hs2]
  ring

/-- The raw program arrays realize the balanced initialization without any state hypothesis. -/
theorem tState_balanced_zero {n : ℕ} (hn : 0 < n) (dl : ℝ → ℝ) (η w : ℝ) (T : ℕ) :
    tState id (fun _ => 1) dl η T (balancedWs T n w) 0 = balancedState n w := by
  unfold tState balancedState
  congr 1
  · funext i
    rw [balancedWs_initial_row id (fun _ => 1) dl η T n hn w i 0 (by omega)]
  · refine Prod.ext ?_ ?_
    · rfl
    · funext i
      exact balancedWs_initial_row id (fun _ => 1) dl η T n hn w i 1 (by omega)

/-- Every iterate is the repo's executed SGD state, with all three parameter groups updated. -/
theorem tState_balanced {n : ℕ} (hn : 0 < n) (dl : ℝ → ℝ) (η w : ℝ) (T t : ℕ) :
    tState id (fun _ => 1) dl η T (balancedWs T n w) t =
      balancedState n (balancedOrbit dl η w t) := by
  induction t with
  | zero => exact tState_balanced_zero hn dl η w T
  | succ t ih =>
    simp only [tState, ih, balancedOrbit, balanced_stepU hn, balanced_stepW hn, balanced_stepV hn]

/-- The exact output of the executed, feature-learning MLP on the balanced initialization. -/
theorem tState_balanced_out {n : ℕ} (hn : 0 < n) (dl : ℝ → ℝ) (η w : ℝ) (T t : ℕ) :
    netOut id (tState id (fun _ => 1) dl η T (balancedWs T n w) t).2.1
      (tState id (fun _ => 1) dl η T (balancedWs T n w) t).1
      (tState id (fun _ => 1) dl η T (balancedWs T n w) t).2.2 ![1, 0] =
      (balancedOrbit dl η w t) ^ 3 := by
  rw [tState_balanced hn dl η w T t]
  exact balanced_out hn _

#print axioms tState_balanced
#print axioms tState_balanced_out

end TensorEngine.LongTraining
