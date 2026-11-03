/- Pointwise empirical uniform integrability of the executed T-step backward field. -/
import TensorEngine.Proofs.LearningRateTransfer.Equicontinuity
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp
import TensorEngine.Proofs.Programs.General.X.MlpTExec

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs Programs.GenX Programs.Stab

/-- Vanishing mean-square perturbations preserve empirical uniform integrability. -/
theorem empUI_of_msClose {M : ℕ}
    {A B : ∀ n, (Idx M n → ℝ) → Fin n → ℝ}
    (hA : EmpUI A) (hclose : MsToZero (fun n Ws i => B n Ws i - A n Ws i)) : EmpUI B := by
  intro ε hε
  obtain ⟨R, hR⟩ := hA (ε / 4) (by positivity)
  refine ⟨2 * |R|, tendsto_measure_zero_of_subset (fun n Ws hw => ?_)
    (hclose (ε / 8) (by positivity)) hR⟩
  by_contra h
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at h
  have hb := (empTail_compare (B n Ws) (A n Ws) (abs_nonneg R)).trans
    (add_le_add le_rfl (mul_le_mul_of_nonneg_left
      (empTail_antitone (A n Ws) (le_abs_self R)) (by norm_num : (0 : ℝ) ≤ 2)))
  have hw' : ε ≤ empTail (B n Ws) (2 * |R|) := hw
  change ms (fun i => B n Ws i - A n Ws i) < ε / 8 ∧ empTail (A n Ws) R < ε / 4 at h
  linarith [h.1, h.2]

/-- Any mean-square-stable observable of the executed program is empirically
    uniformly integrable; the frozen law supplies the tail control. -/
theorem executed_stable_empUI {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K : ℕ}
    (hφ : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψ : ∀ b ≤ K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c))
    {F : (Fin K → ℝ) → (Fin K → ℝ) → ℝ}
    (hF : MsStab F (fun c : Fin K => momStar mat tr σ φ ψ K c)) :
    EmpUI (fun n Ws i => F
      (fun c : Fin K => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) c)
      (gvarsT mat tr (xM σ φ ψ) n K Ws i)) := by
  obtain ⟨hcols, hm⟩ := frozen_close_stab mat tr σ (Stab.opNormBound_holds M) hφ hψ fun _ hk =>
    good_frozen mat tr σ hφ hψ hk
  have hGF := good_frozen mat tr σ hφ hψ (le_refl K)
  have hUI := (hGF.regAlong (LocPL.of_pl hF.1.choose_spec.choose_spec)).2
  have hclose := hF.2 _ _ hGF
    (fun n Ws => gvarsT mat tr (xM σ φ ψ) n K Ws)
    (fun n Ws (c : Fin K) => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) c)
    hcols (fun c => hm c c.isLt.le)
  exact empUI_of_msClose hUI hclose

section Backward

variable {act dact dl : ℝ → ℝ} {B : ℝ}
    (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)
    (η : ℝ) (T : ℕ)

/-- The backward field as a function of the program's moments and row. -/
def backwardRow {k : ℕ} (t : ℕ) (m u : Fin k → ℝ) : ℝ :=
  eg u (bIdx T t) - η * ∑ s : Fin t, eg m (qIdx T s t) *
    act (h1F act dact η T (eg u) (eg m) s)

include ha hd hB in
lemma msStab_backwardRow {k : ℕ} (m0 : Fin k → ℝ) (t : ℕ) :
    MsStab (backwardRow (act := act) (dact := dact) η T t) m0 :=
  msStab_sub (msStab_eg _) (msStab_smulc η (msStab_finset_sum univ fun s _ =>
    msStab_smul (c := fun m : Fin k → ℝ => eg m (qIdx T s t))
      (continuous_eg _).continuousAt (msStab_comp ha (msStab_h1F ha hd hB η T m0 s))))

lemma backwardRow_eq_dx1 {n t : ℕ} (ht : t < T) (Ws : Idx (tK T + 1) n → ℝ) (i : Fin n) :
    backwardRow (act := act) (dact := dact) η T t
      (fun c : Fin (tK T) => tMo act dact dl η T Ws c) (tG act dact dl η T Ws i) =
      netDx1 act dact dl (tState act dact dl η T Ws t).2.1
        (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0] i := by
  rw [tInv_dx1 ht (tInv_all t ht.le)]
  unfold backwardRow
  congr 2
  apply sum_congr rfl
  intro s _
  have hq : qIdx T s t < tK T :=
    (qIdx_lt_bIdx (s.isLt.trans ht)).trans (bIdx_lt_tK T ht.le)
  rw [eg_mom _ hq]
  congr 2
  apply h1F_congr2 _ _ _ _ s (s.isLt.trans ht).le
  · intro j hj
    rfl
  · intro b hb
    exact eg_mom _ ((hb.trans_le (bS_le_fIdx s)).trans
      (fIdx_lt_tK T (s.isLt.trans ht).le))

include ha hd hB hl in
/-- At every fixed learning rate, the actual T-step backward field has vanishing
    empirical squared tails. Gaussian initialization discharges all probabilistic premises. -/
theorem tState_dx1_empUI {t : ℕ} (ht : t < T) :
    EmpUI (fun n (Ws : Idx (tK T + 1) n → ℝ) =>
      netDx1 act dact dl (tState act dact dl η T Ws t).2.1
        (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]) := by
  have h := executed_stable_empUI (tMat T) (tTr T) (fun _ => 1)
    (fun k _ => msStab_tPhi ha hd hB hl.continuous η T
      (fun c : Fin k => momStar (tMat T) (tTr T) (fun _ => 1)
        (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) c))
    (fun k _ => avgStab_tPsi ha hd hB hl.continuous η T
      (fun c : Fin k => momStar (tMat T) (tTr T) (fun _ => 1)
        (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) c))
    (msStab_backwardRow ha hd hB η T
      (fun c : Fin (tK T) => momStar (tMat T) (tTr T) (fun _ => 1)
        (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) c) t)
  change EmpUI (fun n Ws i => backwardRow (act := act) (dact := dact) η T t
    (fun c : Fin (tK T) => tMo act dact dl η T Ws c) (tG act dact dl η T Ws i)) at h
  simpa only [backwardRow_eq_dx1 η T ht] using h

end Backward

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.executed_stable_empUI
#print axioms TensorEngine.LearningRateTransfer.tState_dx1_empUI
