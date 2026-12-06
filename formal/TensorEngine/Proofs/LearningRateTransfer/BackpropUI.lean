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
  obtain ⟨hcols, hm⟩ := frozen_close_stab mat tr σ (opNormBound_holds M) hφ hψ fun _ hk =>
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
    (T : ℕ) (U W V : LinearFilter)

/-- The backward field as a function of the program's moments and row. -/
def backwardRow {k : ℕ} (t : ℕ) (m u : Fin k → ℝ) : ℝ :=
  W.base t * eg u (bIdx T t) + ∑ s : Fin t, W.weight t s * (eg m (qIdx T s t) *
    act (filterH1 act dact T U W (eg u) (eg m) s))

include ha hd hB in
lemma msStab_backwardRow {k : ℕ} (m0 : Fin k → ℝ) (t : ℕ) :
    MsStab (backwardRow (act := act) (dact := dact) T U W t) m0 :=
  msStab_add (msStab_smulc _ (msStab_eg _)) (msStab_finset_sum univ fun s _ =>
    msStab_smulc _ (msStab_smul (c := fun m : Fin k → ℝ => eg m (qIdx T s t))
      (continuous_eg _).continuousAt
      (msStab_comp ha (msStab_filterH1 ha hd hB T _ _ (U.continuousAt_const m0) (W.continuousAt_const m0)
        eg (fun j => (continuous_eg j).continuousAt) s))))

lemma backwardRow_eq_dx1 {n t : ℕ} (ht : t < T) (Ws : Idx (tK T + 1) n → ℝ) (i : Fin n) :
    backwardRow (act := act) (dact := dact) T U W t
      (fun c : Fin (tK T) => filterMo act dact dl T U W V Ws c) (filterG act dact dl T U W V Ws i) =
      netDx1 act dact dl (filterState act dact dl T U W V Ws t).2.1
        (filterState act dact dl T U W V Ws t).1 (filterState act dact dl T U W V Ws t).2.2 ![1, 0] i := by
  rw [filterState_dx1 act dact dl T U W V Ws ht]
  unfold backwardRow
  congr 1
  apply sum_congr rfl
  intro s _
  have hq : qIdx T s t < tK T :=
    (qIdx_lt_bIdx (s.isLt.trans ht)).trans (bIdx_lt_tK T ht.le)
  rw [eg_mom _ hq]
  congr 3
  apply filterH1_congr _ _ _ _ s (s.isLt.trans ht).le
  · intro j hj
    rfl
  · intro b hb
    exact eg_mom _ ((hb.trans_le (bS_le_fIdx s)).trans
      (fIdx_lt_tK T (s.isLt.trans ht).le))

include ha hd hB hl in
/-- Pointwise empirical uniform integrability of the backward field. -/
theorem filterState_dx1_empUI {t : ℕ} (ht : t < T) :
    EmpUI (fun n (Ws : Idx (tK T + 1) n → ℝ) =>
      netDx1 act dact dl (filterState act dact dl T U W V Ws t).2.1
        (filterState act dact dl T U W V Ws t).1 (filterState act dact dl T U W V Ws t).2.2 ![1, 0]) := by
  let φ := filterPhi act dact dl T U W V
  let ψ := filterPsi act dact dl T U W V
  let m k (c : Fin k) := momStar (tMat T) (tTr T) (fun _ => 1) φ ψ (tK T) c
  have h := executed_stable_empUI (tMat T) (tTr T) (fun _ => 1)
    (fun k _ => msStab_filterPhi_fixed ha hd hB hl.continuous T U W V (m k))
    (fun k _ => avgStab_filterPsi_fixed ha hd hB hl.continuous T U W V (m k))
    (msStab_backwardRow ha hd hB T U W (m (tK T)) t)
  change EmpUI (fun n Ws i => backwardRow (act := act) (dact := dact) T U W t
    (fun c : Fin (tK T) => filterMo act dact dl T U W V Ws c) (filterG act dact dl T U W V Ws i)) at h
  simpa only [backwardRow_eq_dx1 T U W V ht] using h

include ha hd hB hl in
theorem filterState_readout_empUI {t : ℕ} (ht : t ≤ T) :
    EmpUI (fun n (Ws : Idx (tK T + 1) n → ℝ) =>
      (filterState act dact dl T U W V Ws t).2.2) := by
  let φ := filterPhi act dact dl T U W V
  let ψ := filterPsi act dact dl T U W V
  let m k (c : Fin k) := momStar (tMat T) (tTr T) (fun _ => 1) φ ψ (tK T) c
  have h := executed_stable_empUI (tMat T) (tTr T) (fun _ => 1)
    (fun k _ => msStab_filterPhi_fixed ha hd hB hl.continuous T U W V (m k))
    (fun k _ => avgStab_filterPsi_fixed ha hd hB hl.continuous T U W V (m k))
    (msStab_filterV (k := tK T) ha hd hB hl.continuous T _ _
      (W.continuousAt_const (m (tK T))) (V.continuousAt_const (m (tK T)))
      eg (fun j => (continuous_eg j).continuousAt) t)
  have he (n : ℕ) (Ws : Idx (tK T + 1) n → ℝ) (i : Fin n) :
      filterV act dact dl T W V (filterRow act dact dl T U W V Ws i)
        (eg fun c : Fin (tK T) => filterMo act dact dl T U W V Ws c) t =
      (filterState act dact dl T U W V Ws t).2.2 i :=
    (filterH2_congr (act := act) (dact := dact) (dl := dl) (W := W) (V := V)
      _ _ _ _ t ht (fun _ _ => rfl) (fun b hb => eg_mom _ (hb.trans (fIdx_lt_tK T ht)))).2
  change EmpUI (fun n Ws i => filterV act dact dl T W V (filterRow act dact dl T U W V Ws i)
    (eg fun c : Fin (tK T) => filterMo act dact dl T U W V Ws c) t) at h
  simpa only [he] using h

include ha hd hB hl in
/-- Pointwise empirical uniform integrability of the SGD backward field. -/
theorem tState_dx1_empUI (η : ℝ) {t : ℕ} (ht : t < T) :
    EmpUI (fun n (Ws : Idx (tK T + 1) n → ℝ) =>
      netDx1 act dact dl (tState act dact dl η T Ws t).2.1
        (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]) := by
  simpa only [sgd_filterState_eq ht.le] using filterState_dx1_empUI ha hd hB hl T
    (LinearFilter.sgd η) (LinearFilter.sgd η) (LinearFilter.sgd η) ht

end Backward

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.executed_stable_empUI
#print axioms TensorEngine.LearningRateTransfer.tState_dx1_empUI
