/- Mean-square stability of the training program jointly in its learning rate and
   moments. The scalar rate may be selected from the same random initialization. -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

section Param

variable {act dact dl : ℝ → ℝ} {B : ℝ} {a k : ℕ}
    (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Continuous dl)
    (T : ℕ) (m0 : Fin a → ℝ)
    (rate : (Fin a → ℝ) → ℝ) (hrate : ContinuousAt rate m0)
    (mom : (Fin a → ℝ) → ℕ → ℝ) (hmom : ∀ j, ContinuousAt (fun m => mom m j) m0)

include ha hd hB hrate hmom

lemma msStab_h1F_param : ∀ t,
    MsStab (fun (m : Fin a → ℝ) (u : Fin k → ℝ) =>
      h1F act dact (rate m) T (eg u) (mom m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero => exact msStab_congr (msStab_eg (k := k) 0) fun m u => by conv_rhs => rw [h1F]
  | succ t =>
      have hA : MsStab (fun (m : Fin a → ℝ) (u : Fin k → ℝ) => eg u (bIdx T t)
          - rate m * ∑ r : Fin t, mom m (qIdx T r t) *
            act (h1F act dact (rate m) T (eg u) (mom m) r)) m0 :=
        msStab_sub (msStab_eg _) (msStab_smul hrate (msStab_finset_sum _ fun r _ =>
          msStab_smul (hmom (qIdx T r t)) (msStab_comp ha (ih r (r.isLt.trans (Nat.lt_succ_self t))))))
      have hP := msStab_comp_bdd hd hB (ih t (Nat.lt_succ_self t)) hA
      refine msStab_congr (msStab_sub (ih t (Nat.lt_succ_self t)) (msStab_smul hrate hP)) fun m u => ?_
      conv_rhs => rw [h1F]
      ring

include hl

lemma msStab_h2F_param : ∀ t,
    MsStab (fun (m : Fin a → ℝ) (u : Fin k → ℝ) =>
      h2F act dact dl (rate m) T (eg u) (mom m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hterm : ∀ r : Fin t, MsStab (fun (m : Fin a → ℝ) (u : Fin k → ℝ) => mom m (pIdx T r t)
      * (dl (mom m (outIdx T r)) * (eg u 1 - rate m * ∑ s : Fin r, dl (mom m (outIdx T s))
          * act (h2F act dact dl (rate m) T (eg u) (mom m) s)) *
            dact (h2F act dact dl (rate m) T (eg u) (mom m) r))) m0 := by
    intro r
    have hv : MsStab (fun (m : Fin a → ℝ) (u : Fin k → ℝ) => eg u 1 - rate m * ∑ s : Fin r,
        dl (mom m (outIdx T s)) * act (h2F act dact dl (rate m) T (eg u) (mom m) s)) m0 :=
      msStab_sub (msStab_eg 1) (msStab_smul hrate (msStab_finset_sum _ fun s _ =>
        msStab_smul (hl.continuousAt.comp (hmom (outIdx T s)))
          (msStab_comp ha (ih s (s.isLt.trans r.isLt)))))
    refine msStab_congr (msStab_smul ((hmom (pIdx T r t)).mul (hl.continuousAt.comp (hmom (outIdx T r))))
      (msStab_comp_bdd hd hB (ih r r.isLt) hv)) fun m u => ?_
    simp only [Pi.mul_apply, Function.comp_apply]
    ring
  refine msStab_congr (msStab_sub (msStab_eg (fIdx T t))
    (msStab_smul hrate (msStab_finset_sum univ fun r _ => hterm r))) fun m u => ?_
  conv_rhs => rw [h2F]

lemma msStab_vF_param (t : ℕ) :
    MsStab (fun (m : Fin a → ℝ) (u : Fin k → ℝ) =>
      vF act dact dl (rate m) T (eg u) (mom m) t) m0 :=
  msStab_congr (msStab_sub (msStab_eg 1) (msStab_smul hrate (msStab_finset_sum univ fun (s : Fin t) _ =>
    msStab_smul (hl.continuousAt.comp (hmom (outIdx T s)))
      (msStab_comp ha (msStab_h2F_param ha hd hB hl T m0 rate hrate mom hmom s)))))
    fun m u => by
      rw [vF]
      rfl

lemma msStab_d2F_param (t : ℕ) :
    MsStab (fun (m : Fin a → ℝ) (u : Fin k → ℝ) =>
      d2F act dact dl (rate m) T (eg u) (mom m) t) m0 :=
  msStab_congr (msStab_smul (hl.continuousAt.comp (hmom (outIdx T t)))
    (msStab_comp_bdd hd hB (msStab_h2F_param ha hd hB hl T m0 rate hrate mom hmom t)
      (msStab_vF_param ha hd hB hl T m0 rate hrate mom hmom t)))
    fun m u => by
      rw [d2F]
      simp only [Function.comp_apply]
      ring

end Param

/-- The first coordinate stores η, and the remaining coordinates store moments. -/
def trainingParamMom {k : ℕ} (q : Fin (k + 1) → ℝ) : Fin k → ℝ := fun j => q j.succ

lemma continuous_trainingParamMom {k : ℕ} : Continuous (@trainingParamMom k) :=
  continuous_pi fun j => continuous_apply j.succ

section Program

variable {act dact dl : ℝ → ℝ} {B : ℝ}
    (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Continuous dl)
    (T : ℕ) {k : ℕ} (q0 : Fin (k + 1) → ℝ)

include ha hd hB hl

theorem msStab_tPhi_param :
    MsStab (fun (q : Fin (k + 1) → ℝ) u => tPhi act dact dl (q 0) T k (trainingParamMom q) u) q0 := by
  have hr : ContinuousAt (fun q : Fin (k + 1) → ℝ => q 0) q0 := (continuous_apply 0).continuousAt
  have hm : ∀ j, ContinuousAt (fun q : Fin (k + 1) → ℝ => eg (trainingParamMom q) j) q0 :=
    fun j => ((continuous_eg j).comp continuous_trainingParamMom).continuousAt
  by_cases h1 : 2 ≤ k ∧ posOf T k = T
  · refine msStab_congr (msStab_comp ha
      (msStab_h1F_param ha hd hB T q0 _ hr _ hm (stepOf T k))) fun q u => ?_
    simp only [tPhi, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T
  · refine msStab_congr (msStab_d2F_param ha hd hB hl T q0 _ hr _ hm (stepOf T k)) fun q u => ?_
    simp only [tPhi, if_neg h1, if_pos h2]
  · exact msStab_congr (msStab_const 1) fun q u => by simp only [tPhi, if_neg h1, if_neg h2]

theorem avgStab_tPsi_param :
    AvgStab (fun (q : Fin (k + 1) → ℝ) u => tPsi act dact dl (q 0) T k (trainingParamMom q) u) q0 := by
  have hr : ContinuousAt (fun q : Fin (k + 1) → ℝ => q 0) q0 := (continuous_apply 0).continuousAt
  have hm : ∀ j, ContinuousAt (fun q : Fin (k + 1) → ℝ => eg (trainingParamMom q) j) q0 :=
    fun j => ((continuous_eg j).comp continuous_trainingParamMom).continuousAt
  have h1 := msStab_h1F_param (k := k) ha hd hB T q0 _ hr _ hm
  have h2 := msStab_h2F_param (k := k) ha hd hB hl T q0 _ hr _ hm
  have hv := msStab_vF_param (k := k) ha hd hB hl T q0 _ hr _ hm
  have hd2 := msStab_d2F_param (k := k) ha hd hB hl T q0 _ hr _ hm
  by_cases hp : 2 ≤ k ∧ posOf T k < T ∧ posOf T k < stepOf T k
  · exact avgStab_congr (avgStab_mul (msStab_comp ha (h1 (posOf T k)))
      (msStab_comp ha (h1 (stepOf T k)))) fun q u => by simp only [tPsi, if_pos hp]
  by_cases ho : 2 ≤ k ∧ posOf T k = T + 1
  · exact avgStab_congr (avgStab_mul (hv (stepOf T k)) (msStab_comp ha (h2 (stepOf T k))))
      fun q u => by simp only [tPsi, if_neg hp, if_pos ho]
  by_cases hq : 2 ≤ k ∧ T + 2 ≤ posOf T k ∧ posOf T k < 2 * T + 2 ∧ posOf T k - (T + 2) < stepOf T k
  · exact avgStab_congr (avgStab_mul (hd2 (posOf T k - (T + 2))) (hd2 (stepOf T k)))
      fun q u => by simp only [tPsi, if_neg hp, if_neg ho, if_pos hq]
  · exact avgStab_congr avgStab_const_zero fun q u => by simp only [tPsi, if_neg hp, if_neg ho, if_neg hq]

end Program

end TensorEngine.Programs.GenX

#print axioms TensorEngine.Programs.GenX.msStab_tPhi_param
#print axioms TensorEngine.Programs.GenX.avgStab_tPsi_param
