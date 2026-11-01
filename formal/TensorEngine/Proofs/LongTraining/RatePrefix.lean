/- Horizon consistency of the executed Gaussian network and its tensor-program limit. -/
import TensorEngine.Proofs.LongTraining.RateHorizon
import TensorEngine.Proofs.Programs.Restrict
import TensorEngine.Proofs.Programs.General.Special

open MeasureTheory Filter Topology

noncomputable section
namespace TensorEngine.LongTraining
open Programs Programs.GenX

lemma tK_monotone {S T : ℕ} (hST : S ≤ T) : tK S ≤ tK T := by
  unfold tK bsz
  nlinarith [Nat.mul_self_le_mul_self hST]

lemma tRw_initial_eq (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ}
    (Ws : Idx (tK T + 1) n → ℝ) (i : Fin n) {k : ℕ} (hk : k < 2) :
    tRw act dact dl η T Ws i k = (∑ j, blk Ws (tMat T k) i j) * (1 / Real.sqrt n) := by
  have hkK : k < tK T := by have := tK_ge T; omega
  have ht : tTr T k = false := by simp [tTr, show ¬2 ≤ k by omega]
  change eg (tG act dact dl η T Ws i) k = _
  simp only [eg, dite_eq_left hkK]
  rw [tG_col act dact dl η T Ws hkK i, ht]
  simp only [Bool.false_eq_true, ite_false, Ops.linear_apply,
    tPhi_lt_two act dact dl η T hk, mul_one]

lemma tRw_initial_restrict (act dact dl : ℝ → ℝ) (η : ℝ) {S T : ℕ} (hST : S ≤ T)
    {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) (i : Fin n) {k : ℕ} (hk : k < 2) :
    tRw act dact dl η S (resWs (Nat.add_le_add_right (tK_monotone hST) 1) Ws) i k =
      tRw act dact dl η T Ws i k := by
  rw [tRw_initial_eq act dact dl η S _ i hk, tRw_initial_eq act dact dl η T _ i hk]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  unfold blk resWs
  congr 2
  apply Fin.ext
  interval_cases k <;> simp only [tMat_zero, tMat_one, Fin.val_castLE, Fin.val_mk]

/-- Changing the program horizon does not change any executed SGD iterate. -/
theorem tState_restrict (act dact dl : ℝ → ℝ) (η : ℝ) {S T : ℕ} (hST : S ≤ T)
    {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    tState act dact dl η S (resWs (Nat.add_le_add_right (tK_monotone hST) 1) Ws) t =
      tState act dact dl η T Ws t := by
  induction t with
  | zero =>
    unfold tState
    congr 1
    · funext i
      rw [tRw_initial_restrict act dact dl η hST Ws i (by omega)]
    · refine Prod.ext ?_ ?_
      · rfl
      · funext i
        exact tRw_initial_restrict act dact dl η hST Ws i (k := 1) (by omega)
  | succ t ih => simp only [tState, ih]

lemma executedOutput_restrict (act dact dl : ℝ → ℝ) (η : ℝ) {S T : ℕ} (hST : S ≤ T)
    {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    executedOutput act dact dl η S n t (resWs (Nat.add_le_add_right (tK_monotone hST) 1) Ws) =
      executedOutput act dact dl η T n t Ws := by
  unfold executedOutput
  rw [tState_restrict act dact dl η hST Ws t]

/-- Both tensor-program formulas converge to the same executed observable, so their limits agree. -/
theorem limitOutput_prefix {act dact dl : ℝ → ℝ} {η : ℝ}
    (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hη : η ≠ 0)
    (hinj : Function.Injective act) (hdact : ∀ x, dact x ≠ 0)
    (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ f, dl f ≠ 0)
    (hbd : ∃ B, ∀ x, |act x| ≤ B) {S T t : ℕ} (ht : t ≤ S) (hST : S ≤ T) :
    limitOutput act dact dl η T t = limitOutput act dact dl η S t := by
  apply Programs.limit_unique (X := fun n => executedOutput act dact dl η T n t)
    (μ := fun n => matsLaw (tK T + 1) n)
  · exact tExec_out_limit ha hd hl hη hinj hdact hdact2 hdl hbd (ht.trans hST)
  · intro ε hε
    have hsmall := tExec_out_limit ha hd hl hη hinj hdact hdact2 hdl hbd ht ε hε
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsmall
      (fun _ => zero_le)
    intro n
    have hrestrict := matsLaw_restrict_le (n := n) (Nat.add_le_add_right (tK_monotone hST) 1)
      {Ws | ε ≤ |executedOutput act dact dl η S n t Ws - limitOutput act dact dl η S t|}
    change matsLaw (tK T + 1) n {Ws | ε ≤
      |executedOutput act dact dl η S n t
        (resWs (Nat.add_le_add_right (tK_monotone hST) 1) Ws) - limitOutput act dact dl η S t|} ≤ _ at hrestrict
    simp_rw [executedOutput_restrict act dact dl η hST] at hrestrict
    exact hrestrict

theorem tanh_logistic_limitOutput_prefix {η : ℝ} (hη : η ≠ 0) {T t : ℕ} (ht : t ≤ T) :
    limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T t =
      limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η t t := by
  obtain ⟨hinj, hdact, hdact2, hdl, hbd⟩ := tanh_logistic_T_hyps
  exact limitOutput_prefix lip_tanh lip_dtanh lip_dlogistic hη hinj hdact hdact2 hdl hbd le_rfl ht

/-- Diagonal convergence to the canonical time-t limit through the inverse-budget horizon.
    A constant learning rate gives one infinite limit path; no horizon growth rate follows here. -/
theorem tanh_logistic_growing_horizon_path (η : ℕ → ℝ) (hη : ∀ T, η T ≠ 0) :
    let H := trainingHorizon Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 η
    Tendsto H atTop atTop ∧ ∀ ε > 0,
      Tendsto (fun n => matsLaw (tK (H n) + 1) n {Ws | ∃ t ≤ H n, ε ≤
        |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic (η (H n)) (H n) n t Ws
          - limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic (η (H n)) t t|}) atTop (𝓝 0) := by
  intro H
  obtain ⟨hH, hlim⟩ := tanh_logistic_growing_horizon η hη
  refine ⟨hH, fun ε hε => (hlim ε hε).congr fun n => ?_⟩
  congr 1
  ext Ws
  constructor
  · rintro ⟨t, ht, he⟩
    refine ⟨t, ht, ?_⟩
    rwa [tanh_logistic_limitOutput_prefix (hη (H n)) ht] at he
  · rintro ⟨t, ht, he⟩
    refine ⟨t, ht, ?_⟩
    rwa [tanh_logistic_limitOutput_prefix (hη (H n)) ht]

#print axioms tanh_logistic_growing_horizon_path

#print axioms tState_restrict
#print axioms tanh_logistic_limitOutput_prefix

end TensorEngine.LongTraining
