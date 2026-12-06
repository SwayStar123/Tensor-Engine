/- The round-2 MLP training programs (one μP SGD step, `mlpPhi` / `mlpPsi`; T steps, `tPhi` / `tPsi`) have mean-square
   stable inputs and stable moment averages at EVERY moment vector, when act is Lipschitz, act' is bounded and
   Lipschitz, and ℓ' is continuous (`msStab_mlpPhi`, `avgStab_mlpPsi`, `msStab_tPhi`, `avgStab_tPsi`). So their
   master theorem holds with no nondegeneracy or rank hypothesis (`mlp_step_limit_free`, `mlpT_limit_free`), for
   test functions of degree 1 and every moment (the outputs along training). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.Programs.General.RowBasic
import TensorEngine.Proofs.Programs.General.X.MlpTDefs

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

/-! ### Building blocks -/

section Blocks

variable {a k : ℕ} {m0 : Fin a → ℝ}

lemma msStab_eg (j : ℕ) : MsStab (fun (_ : Fin a → ℝ) (u : Fin k → ℝ) => eg u j) m0 :=
  msStab_lip (eg_lip j)

lemma msStab_comp_bdd {g : ℝ → ℝ} (hg : Lip g) {B : ℝ} (hB : ∀ x, |g x| ≤ B)
    {h : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (s : MsStab h m0) {h2 : (Fin a → ℝ) → (Fin k → ℝ) → ℝ}
    (s2 : MsStab h2 m0) : MsStab (fun m u => g (h m u) * h2 m u) m0 :=
  msStab_mul_bdd (msStab_comp hg s) (fun _ _ => hB _) s2

end Blocks

variable {act dact dl : ℝ → ℝ} {B : ℝ}
variable (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Continuous dl)

/-! ### One SGD step -/

section OneStep

variable (ρ s η : ℝ)

include ha hd hB hl in
theorem msStab_mlpPhi {k : ℕ} (m0 : Fin k → ℝ) : MsStab (mlpPhi act dact dl ρ s η k) m0 := by
  by_cases h3 : k = 3
  · refine msStab_congr (msStab_comp ha (msStab_eg (k := k) 0)) fun m u => ?_
    simp only [mlpPhi, if_pos h3]
  by_cases h5 : k = 5
  · have hs : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => dl (eg m 4) * (dact (eg u 3) * eg u 2)) m0 :=
      msStab_smul (c := fun m : Fin k → ℝ => dl (eg m 4)) (hl.comp (continuous_eg 4)).continuousAt
      (msStab_comp_bdd hd hB (msStab_eg (k := k) (m0 := m0) 3) (msStab_eg (k := k) 2))
    refine msStab_congr hs fun m u => ?_
    simp only [mlpPhi, if_neg h3, if_pos h5]
    ring
  by_cases h6 : k = 6
  · have hin : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => hbarNew dact ρ s η (eg u 0) (eg u 1) (eg u 5)) m0 := by
      refine msStab_congr (msStab_sub (msStab_add (msStab_smulc ρ (msStab_eg (k := k) 0)) (msStab_smulc s (msStab_eg (k := k) 1)))
        (msStab_smulc (η * ρ) (msStab_comp_bdd hd hB (msStab_eg (k := k) 0) (msStab_eg (k := k) 5)))) fun m u => ?_
      simp only [hbarNew]
      ring
    refine msStab_congr (msStab_comp ha hin) fun m u => ?_
    simp only [mlpPhi, if_neg h3, if_neg h5, if_pos h6]
  · refine msStab_congr (msStab_const 1) fun m u => ?_
    simp only [mlpPhi, if_neg h3, if_neg h5, if_neg h6]

include ha hd hB hl in
theorem avgStab_mlpPsi {k : ℕ} (m0 : Fin k → ℝ) : AvgStab (mlpPsi act dact dl ρ s η k) m0 := by
  have d2 : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => dl (eg m 4) * eg u 2 * dact (eg u 3)) m0 :=
    msStab_congr (msStab_smul (c := fun m : Fin k → ℝ => dl (eg m 4)) (hl.comp (continuous_eg 4)).continuousAt
      (msStab_comp_bdd hd hB (msStab_eg (k := k) (m0 := m0) 3) (msStab_eg (k := k) 2))) fun m u => by ring
  by_cases h4 : k = 4
  · refine avgStab_congr (avgStab_mul (msStab_eg (k := k) 2) (msStab_comp ha (msStab_eg (k := k) 3))) fun m u => ?_
    simp only [mlpPsi, if_pos h4]
  by_cases h5 : k = 5
  · refine avgStab_congr (avgStab_mul d2 d2) fun m u => ?_
    simp only [mlpPsi, if_neg h4, if_pos h5]
  by_cases h6 : k = 6
  · have hin : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => hbarNew dact ρ s η (eg u 0) (eg u 1) (eg u 5)) m0 := by
      refine msStab_congr (msStab_sub (msStab_add (msStab_smulc ρ (msStab_eg (k := k) 0)) (msStab_smulc s (msStab_eg (k := k) 1)))
        (msStab_smulc (η * ρ) (msStab_comp_bdd hd hB (msStab_eg (k := k) 0) (msStab_eg (k := k) 5)))) fun m u => ?_
      simp only [hbarNew]
      ring
    refine avgStab_congr (avgStab_mul (msStab_comp ha (msStab_eg (k := k) 0)) (msStab_comp ha hin)) fun m u => ?_
    simp only [mlpPsi, if_neg h4, if_neg h5, if_pos h6]
  by_cases h7 : k = 7
  · have hF : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u 2 - η * dl (eg m 4) * act (eg u 3)) m0 :=
      msStab_congr (msStab_sub (msStab_eg (k := k) 2) (msStab_smul (c := fun m : Fin k → ℝ => η * dl (eg m 4))
        (continuous_const.mul (hl.comp (continuous_eg 4))).continuousAt (msStab_comp ha (msStab_eg (k := k) 3))))
        fun m u => by ring
    have hH : MsStab (fun (m : Fin k → ℝ) (u : Fin k → ℝ) =>
        act (eg u 6 - η * eg m 6 * dl (eg m 4) * eg u 2 * dact (eg u 3))) m0 := by
      refine msStab_comp ha (msStab_congr (msStab_sub (msStab_eg (k := k) 6)
        (msStab_smul (c := fun m : Fin k → ℝ => η * eg m 6 * dl (eg m 4))
          ((continuous_const.mul (continuous_eg 6)).mul (hl.comp (continuous_eg 4))).continuousAt
          (msStab_comp_bdd hd hB (msStab_eg (k := k) 3) (msStab_eg (k := k) 2)))) fun m u => by ring)
    refine avgStab_congr (avgStab_mul hF hH) fun m u => ?_
    simp only [mlpPsi, if_neg h4, if_neg h5, if_neg h6, if_pos h7]
  · refine avgStab_congr avgStab_const_zero fun m u => ?_
    simp only [mlpPsi, if_neg h4, if_neg h5, if_neg h6, if_neg h7]

end OneStep

/-! ### Joint stability of the filter program in external parameters and moments -/

section Filters

variable {a k : ℕ} (T : ℕ) {p : Fin a → ℝ}
    (U W V : (Fin a → ℝ) → LinearFilter)
    (hU : LinearFilter.ContinuousAt U p) (hW : LinearFilter.ContinuousAt W p)
    (hV : LinearFilter.ContinuousAt V p)
    (m : (Fin a → ℝ) → ℕ → ℝ) (hm : ∀ j, ContinuousAt (fun q => m q j) p)

include ha hd hB hU hW hm in
lemma msStab_filterH1 : ∀ t,
    MsStab (fun q (u : Fin k → ℝ) => filterH1 act dact T (U q) (W q) (eg u) (m q) t) p := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero => exact msStab_congr (msStab_eg (k := k) 0) fun q u => by rw [filterH1]
  | succ t =>
    let x := fun s q (u : Fin k → ℝ) => filterH1 act dact T (U q) (W q) (eg u) (m q) s
    have hback (s : Fin (t + 1)) : MsStab (fun q u =>
        (W q).base s * eg u (bIdx T s) +
          ∑ r : Fin s, (W q).weight s r * (m q (qIdx T r s) * act (x r q u))) p :=
      msStab_add (msStab_smul (hW.base s) (msStab_eg _))
        (msStab_finset_sum _ fun r _ =>
          msStab_smul (hW.weight s r) (msStab_smul (hm _) (msStab_comp ha (ih r (r.isLt.trans s.isLt)))))
    refine msStab_congr (msStab_add (msStab_smul (hU.decay t) (ih t (Nat.lt_succ_self t)))
      (msStab_finset_sum (univ : Finset (Fin (t + 1))) fun s _ =>
        msStab_smul (hU.tap t s) (msStab_comp_bdd hd hB (ih s s.isLt) (hback s)))) fun q u => ?_
    rw [filterH1, LinearFilter.ent]
    congr 1
    exact Finset.sum_congr rfl fun s _ => by simp only [x]; ring

include ha hd hB hl hW hV hm in
lemma msStab_filterH2 : ∀ t,
    MsStab (fun q (u : Fin k → ℝ) => filterH2 act dact dl T (W q) (V q) (eg u) (m q) t) p := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hv (r : Fin t) : MsStab (fun q (u : Fin k → ℝ) => filterV act dact dl T (W q) (V q) (eg u) (m q) r) p := by
    unfold filterV
    exact msStab_add (msStab_smul (hV.base r) (msStab_eg 1))
      (msStab_finset_sum univ fun s _ => msStab_smul (hV.weight r s)
        (msStab_smul (hl.continuousAt.comp (hm (outIdx T s))) (msStab_comp ha (ih s (s.isLt.trans r.isLt)))))
  have hd2 (r : Fin t) : MsStab (fun q (u : Fin k → ℝ) => filterD2 act dact dl T (W q) (V q) (eg u) (m q) r) p := by
    refine msStab_congr (msStab_smul (hl.continuousAt.comp (hm (outIdx T r)))
      (msStab_comp_bdd hd hB (ih r r.isLt) (hv r))) fun q u => ?_
    unfold filterD2
    simp only [Function.comp_apply]
    ring
  refine msStab_congr (msStab_add (msStab_smul (hW.base t) (msStab_eg (k := k) (fIdx T t)))
    (msStab_finset_sum (univ : Finset (Fin t)) fun r _ => msStab_smul (hW.weight t r)
      (msStab_smul (hm (pIdx T r t)) (hd2 r)))) fun q u => ?_
  rw [filterH2_eq] <;> rfl

include ha hd hB hl hW hV hm in
lemma msStab_filterV (t : ℕ) :
    MsStab (fun q (u : Fin k → ℝ) => filterV act dact dl T (W q) (V q) (eg u) (m q) t) p := by
  unfold filterV
  exact msStab_add (msStab_smul (hV.base t) (msStab_eg 1))
    (msStab_finset_sum univ fun s _ => msStab_smul (hV.weight t s)
      (msStab_smul (hl.continuousAt.comp (hm (outIdx T s)))
        (msStab_comp ha (msStab_filterH2 ha hd hB hl T W V hW hV m hm s))))

include ha hd hB hl hW hV hm in
lemma msStab_filterD2 (t : ℕ) :
    MsStab (fun q (u : Fin k → ℝ) => filterD2 act dact dl T (W q) (V q) (eg u) (m q) t) p := by
  refine msStab_congr (msStab_smul (hl.continuousAt.comp (hm (outIdx T t)))
    (msStab_comp_bdd hd hB (msStab_filterH2 ha hd hB hl T W V hW hV m hm t)
      (msStab_filterV ha hd hB hl T W V hW hV m hm t))) fun q u => ?_
  unfold filterD2
  simp only [Function.comp_apply]
  ring

end Filters

section FilterProgram

variable {a k : ℕ} (T : ℕ) {p : Fin a → ℝ}
    (U W V : (Fin a → ℝ) → LinearFilter)
    (hU : LinearFilter.ContinuousAt U p) (hW : LinearFilter.ContinuousAt W p)
    (hV : LinearFilter.ContinuousAt V p)
    (m : (Fin a → ℝ) → Fin k → ℝ) (hm : ContinuousAt m p)

include ha hd hB hl hU hW hV hm

theorem msStab_filterPhi :
    MsStab (fun q u => filterPhi act dact dl T (U q) (W q) (V q) k (m q) u) p := by
  have hm' (j : ℕ) : ContinuousAt (fun q => eg (m q) j) p := (continuous_eg j).continuousAt.comp hm
  by_cases h1 : 2 ≤ k ∧ posOf T k = T
  · exact msStab_congr (msStab_comp ha (msStab_filterH1 ha hd hB T U W hU hW _ hm' (stepOf T k)))
      fun q u => by simp only [filterPhi, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T
  · exact msStab_congr (msStab_filterD2 ha hd hB hl T W V hW hV _ hm' (stepOf T k))
      fun q u => by simp only [filterPhi, if_neg h1, if_pos h2]
  · exact msStab_congr (msStab_const 1) fun q u => by simp only [filterPhi, if_neg h1, if_neg h2]

theorem avgStab_filterPsi :
    AvgStab (fun q u => filterPsi act dact dl T (U q) (W q) (V q) k (m q) u) p := by
  have hm' (j : ℕ) : ContinuousAt (fun q => eg (m q) j) p := (continuous_eg j).continuousAt.comp hm
  have h1 := msStab_filterH1 (k := k) ha hd hB T U W hU hW _ hm'
  have h2 := msStab_filterH2 (k := k) ha hd hB hl T W V hW hV _ hm'
  have hv := msStab_filterV (k := k) ha hd hB hl T W V hW hV _ hm'
  have hd2 := msStab_filterD2 (k := k) ha hd hB hl T W V hW hV _ hm'
  by_cases hp : 2 ≤ k ∧ posOf T k < T ∧ posOf T k < stepOf T k
  · exact avgStab_congr (avgStab_mul (msStab_comp ha (h1 (posOf T k)))
      (msStab_comp ha (h1 (stepOf T k)))) fun q u => by simp only [filterPsi, if_pos hp]
  by_cases ho : 2 ≤ k ∧ posOf T k = T + 1
  · exact avgStab_congr (avgStab_mul (hv (stepOf T k)) (msStab_comp ha (h2 (stepOf T k))))
      fun q u => by simp only [filterPsi, if_neg hp, if_pos ho]
  by_cases hq : 2 ≤ k ∧ T + 2 ≤ posOf T k ∧ posOf T k < 2 * T + 2 ∧ posOf T k - (T + 2) < stepOf T k
  · exact avgStab_congr (avgStab_mul (hd2 (posOf T k - (T + 2))) (hd2 (stepOf T k)))
      fun q u => by simp only [filterPsi, if_neg hp, if_neg ho, if_pos hq]
  · exact avgStab_congr avgStab_const_zero fun q u => by simp only [filterPsi, if_neg hp, if_neg ho, if_neg hq]

end FilterProgram

section FixedFilters

variable (T : ℕ) (U W V : LinearFilter) {k : ℕ} (m : Fin k → ℝ)

include ha hd hB hl in
theorem msStab_filterPhi_fixed : MsStab (filterPhi act dact dl T U W V k) m :=
  msStab_filterPhi ha hd hB hl T _ _ _ (U.continuousAt_const m) (W.continuousAt_const m)
    (V.continuousAt_const m) id continuousAt_id

include ha hd hB hl in
theorem avgStab_filterPsi_fixed : AvgStab (filterPsi act dact dl T U W V k) m :=
  avgStab_filterPsi ha hd hB hl T _ _ _ (U.continuousAt_const m) (W.continuousAt_const m)
    (V.continuousAt_const m) id continuousAt_id

include ha hd hB hl in
theorem msStab_tPhi (η : ℝ) (T : ℕ) {k : ℕ} (m : Fin k → ℝ) :
    MsStab (tPhi act dact dl η T k) m :=
  msStab_filterPhi_fixed ha hd hB hl T (LinearFilter.sgd η) (LinearFilter.sgd η) (LinearFilter.sgd η) m

include ha hd hB hl in
theorem avgStab_tPsi (η : ℝ) (T : ℕ) {k : ℕ} (m : Fin k → ℝ) :
    AvgStab (tPsi act dact dl η T k) m :=
  avgStab_filterPsi_fixed ha hd hB hl T (LinearFilter.sgd η) (LinearFilter.sgd η) (LinearFilter.sgd η) m

end FixedFilters

end TensorEngine.Programs.GenX
