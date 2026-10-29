/- A degenerate witness of `rankStableG_pw`: g0 = A 1, g1 = W 1[g0 > 0], g2 = W 1[g0 ≥ 0], g3 = W 1. The inputs of g1
   and g2 are equal at every row with g0 ≠ 0 and differ at every row with g0 = 0 (`ae_inputs`); Z0 = ξ0 has no atom,
   so the limit pivot of g2 is zero and `NonDegenerateG` fails. The step inputs are not pseudo-Lipschitz, so the
   JointPL route (`rankStableG_of_momentFree`) does not apply; `KinksOK` holds and the program is moment free, so
   `rankStableG_pw` gives `RankStableG`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.MlpInit
import TensorEngine.Proofs.Programs.NonSmooth.RankPWExampleDefs
import TensorEngine.Proofs.Programs.NonSmooth.RankPWThm

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

local notation "θ*" => thetaStarG aeMat (fun _ => false) (fun _ => 1) (pwFun aePhiE) (pwFun mlpPsiE) 4

lemma pl_one_sub : PseudoLipschitz (fun v : Fin 1 → ℝ => 1 - v 0) 1 0 := fun u u' => by
  simpa [abs_sub_comm] using pseudoLipschitz_coord (0 : Fin 1) u u'

lemma pl_neg : PseudoLipschitz (fun v : Fin 1 → ℝ => -v 0) 1 0 := fun u u' => by
  simpa [neg_add_eq_sub, abs_sub_comm] using pseudoLipschitz_coord (0 : Fin 1) u u'

lemma aePhiE_wf : PWF aePhiE := by
  intro a
  unfold aePhiE
  split_ifs
  · exact wf_rowE _ _
  · exact ⟨⟨1, 0, pl_one_sub⟩, fun i => by
      fin_cases i
      exact ⟨⟨1, 0, pl_neg⟩, fun j => by fin_cases j; exact wf_rowE _ _⟩⟩
  · exact wf_cstE 1

lemma pwFun_aePhiE_one (m u : Fin 1 → ℝ) : pwFun aePhiE 1 m u = heav (u 0) := by
  simp [pwFun, aePhiE, PExpr.eval, eval_rowE]

lemma pwFun_aePhiE_two (m u : Fin 2 → ℝ) : pwFun aePhiE 2 m u = 1 - heav (-u 0) := by
  simp [pwFun, aePhiE, stepGeE, PExpr.eval, eval_rowE]

lemma aePhiE_momentFree : MomentFree (pwFun aePhiE) := by
  intro a m m' u
  by_cases h1 : a = 1
  · subst h1
    rw [pwFun_aePhiE_one, pwFun_aePhiE_one]
  by_cases h2 : a = 2
  · subst h2
    rw [pwFun_aePhiE_two, pwFun_aePhiE_two]
  simp [pwFun, aePhiE, h1, h2, eval_cstE]

lemma one_sub_heav_neg {x : ℝ} (hx : x ≠ 0) : 1 - heav (-x) = heav x := by
  unfold heav
  rcases hx.lt_or_gt with h | h
  · simp [h, h.not_gt]
  · simp [h.le.not_gt, h]

/-- The limit G-var of instruction 0 is ξ0 at every later stage. -/
lemma ae_z0 {u : ℕ} (hu : 0 < u) (ξ : Fin u → ℝ) :
    zG aeMat (fun _ => false) (fun _ => 1) (pwFun aePhiE) u (θ* u) ξ ⟨0, hu⟩ = ξ ⟨0, hu⟩ := by
  rw [zG_first_use _ _ _ _ (k := 0) (fun s hs => absurd hs (Nat.not_lt_zero s)) u hu,
    pivotStar_first _ _ _ _ _ hu (fun t ht => absurd ht (Nat.not_lt_zero t))]
  simp [gramG, inpM, pwFun, aePhiE, eval_cstE]

lemma ae_null {u : ℕ} (hu : 0 < u) : stdPi u {ξ | ξ ⟨0, hu⟩ = 0} = 0 :=
  stdPi_zero_null_of_affine ⟨0, hu⟩ (measurable_pi_apply _) fun ξ => ⟨1, 0, one_ne_zero, fun x => by simp⟩

/-- **The limit pivot of g2 is zero**: its input 1[Z0 ≥ 0] equals the input 1[Z0 > 0] of g1 off {Z0 = 0}. -/
lemma ae_pivot :
    cholRec (cls aeMat (fun _ => false)) (gramG aeMat (fun _ => false) (fun _ => 1) (pwFun aePhiE) 2 (θ* 2)) 2 2
      = 0 := by
  set Γ := gramG aeMat (fun _ => false) (fun _ => 1) (pwFun aePhiE) 2 (θ* 2)
  have hin : ∀ ξ : Fin 2 → ℝ, ξ 0 ≠ 0 → inpM (fun _ => 1) (pwFun aePhiE) (θ* 2) 2 2
      (zG aeMat (fun _ => false) (fun _ => 1) (pwFun aePhiE) 2 (θ* 2) ξ)
      = inpM (fun _ => 1) (pwFun aePhiE) (θ* 2) 2 1
        (zG aeMat (fun _ => false) (fun _ => 1) (pwFun aePhiE) 2 (θ* 2) ξ) := by
    intro ξ hξ
    unfold inpM
    have hz := ae_z0 two_pos ξ
    simp only [le_refl, one_le_two, ↓reduceDIte, pwFun_aePhiE_two, pwFun_aePhiE_one]
    simp only [Fin.castLE_zero, Fin.zero_eta] at hz ⊢
    rw [hz, one_sub_heav_neg hξ]
  have hae : ∀ᵐ ξ ∂(stdPi 2), ξ 0 ≠ 0 := by
    rw [ae_iff]
    simpa using ae_null (by norm_num : 0 < 2)
  have h22 : Γ 2 2 = Γ 1 1 := integral_congr_ae (hae.mono fun ξ hξ => by simp only [hin ξ hξ])
  have h21 : Γ 2 1 = Γ 1 1 := integral_congr_ae (hae.mono fun ξ hξ => by simp only [hin ξ hξ])
  have hnn : 0 ≤ Γ 1 1 := integral_nonneg fun ξ => mul_self_nonneg _
  have hc : ∀ t : ℕ, (cls aeMat (fun _ => false) t = cls aeMat (fun _ => false) 2) ↔ t ≠ 0 := by
    intro t
    rw [cls_eq_iff]
    by_cases ht : t = 0 <;> simp [aeMat, ht]
  rw [cholRec_diag, Fin.sum_univ_two]
  have h02 : ¬ cls aeMat (fun _ => false) 0 = cls aeMat (fun _ => false) 2 := fun h => (hc 0).1 h rfl
  simp only [Fin.val_zero, Fin.val_one, h02, (hc 1).2 one_ne_zero, ite_false, ite_true, zero_add]
  rw [cholRec_lt_same _ _ one_lt_two ((hc 1).2 one_ne_zero), cholRec_diag, h22, h21]
  have hc0 : ¬ cls aeMat (fun _ => false) 0 = cls aeMat (fun _ => false) 1 := by
    rw [cls_eq_iff]
    simp [aeMat]
  simp only [Fin.sum_univ_one, Fin.val_zero, hc0, h02, ite_false, sub_zero]
  rw [div_pow, Real.sq_sqrt hnn]
  rcases hnn.eq_or_lt with h | h
  · simp [← h]
  · rw [sq, mul_div_cancel_right₀ _ h.ne', sub_self, Real.sqrt_zero]

lemma ae_kinksOK : KinksOK aeMat (fun _ => false) (fun _ => 1) aePhiE mlpPsiE 4 := by
  refine ⟨fun a ha => ?_, fun b _ i => i.elim0⟩
  -- every kink reads Z0 = ξ0 (or −ξ0): no atom
  have hz : ∀ (ha : 0 < a) ξ, (rowE a 0).eval (limPt aeMat (fun _ => false) (fun _ => 1) aePhiE mlpPsiE 4 a ξ)
      = ξ ⟨0, ha⟩ := fun ha ξ => by
    unfold limPt
    rw [eval_rowE ha, ae_z0 ha]
  interval_cases a
  · exact fun i => i.elim0
  · show (PExpr.step (rowE 1 0)).NoKinkAtom _ _
    refine ⟨trivial, ?_⟩
    simp_rw [hz one_pos]
    exact ae_null one_pos
  · show (stepGeE (rowE 2 0)).NoKinkAtom _ _
    intro i
    fin_cases i
    refine ⟨fun j => by fin_cases j; trivial, ?_⟩
    simp only [PExpr.eval, Fin.isValue, Matrix.cons_val_fin_one, neg_eq_zero]
    simp_rw [hz two_pos]
    exact ae_null two_pos
  · exact fun i => i.elim0

/-- The inputs of g2 and g1 read from a row u of (g0, g1): equal iff g0 ≠ 0. -/
lemma ae_inputs (u : Fin 2 → ℝ) :
    pwFun aePhiE 2 0 u = pwFun aePhiE 1 0 (fun c => u (Fin.castLE one_le_two c)) ↔ u 0 ≠ 0 := by
  rw [pwFun_aePhiE_two, pwFun_aePhiE_one]
  simp only [Fin.castLE_zero]
  refine ⟨fun h h0 => ?_, one_sub_heav_neg⟩
  simp [h0, heav] at h

/-- **`rankStableG_pw` covers a program that `NonDegenerateG` excludes**, whose zero limit pivot comes from inputs
    equal only off {g0 = 0}: all hypotheses of `rankStableG_pw` hold, hence `RankStableG`. -/
theorem rankStableG_pw_ae :
    (∀ u : Fin 2 → ℝ, pwFun aePhiE 2 0 u = pwFun aePhiE 1 0 (fun c => u (Fin.castLE one_le_two c)) ↔ u 0 ≠ 0) ∧
    PWF aePhiE ∧ PWF mlpPsiE ∧ KinksOK aeMat (fun _ => false) (fun _ => 1) aePhiE mlpPsiE 4 ∧
    DegMomentFree aeMat (fun _ => false) (fun _ => 1) (pwFun aePhiE) (pwFun mlpPsiE) 4 ∧
    cholRec (cls aeMat (fun _ => false)) (gramG aeMat (fun _ => false) (fun _ => 1) (pwFun aePhiE) 2 (θ* 2)) 2 2
      = 0 ∧
    ¬ NonDegenerateG aeMat (fun _ => false) (fun _ => 1) (pwFun aePhiE) (pwFun mlpPsiE) 4 ∧
    RankStableG aeMat (fun _ => false) (fun _ => 1) (pwFun aePhiE) (pwFun mlpPsiE) 4 := by
  have hMF := degMomentFree_of_momentFree aeMat (fun _ => false) (fun _ => 1) _ (pwFun mlpPsiE)
    aePhiE_momentFree 4
  exact ⟨ae_inputs, aePhiE_wf, mlpPsiE_wf, ae_kinksOK, hMF, ae_pivot,
    fun h => h 2 3 (by norm_num) (by norm_num) (by simp [aeMat]) ae_pivot,
    rankStableG_pw aePhiE_wf mlpPsiE_wf ae_kinksOK hMF⟩

end TensorEngine.Programs.GenX.NonSmooth
