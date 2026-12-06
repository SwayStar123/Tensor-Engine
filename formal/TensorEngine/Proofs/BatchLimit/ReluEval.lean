/- The relu batch expressions (`ReluDefs.lean`) evaluate to the program's row functions (`pwFun c.tPhiE = c.tPhi`,
   `pwFun c.tPsiE = c.tPsi` when act = relu, act' = 1[· > 0]) and are well formed when every ℓ'_b is Lipschitz. -/
import TensorEngine.Proofs.BatchLimit.Defs
import TensorEngine.Proofs.BatchLimit.ReluDefs
import TensorEngine.Proofs.Programs.NonSmooth.TrainEval

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX.NonSmooth
open TensorEngine.Programs.GenX (Lip)

namespace Cfg

variable {c : Cfg} (hact : c.act = Ops.relu) (hdact : c.dact = heav)

section Row

variable (a : ℕ) (m u : Fin a → ℝ)

include hact hdact

lemma eval_h1E : ∀ s, (c.h1E a s).eval (Fin.append m u) = c.h1F (eg u) (eg m) s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  have hq : ∀ (r : Fin (c.cut s)) (q : Fin (c.cut r)), (c.h1E a q).eval (Fin.append m u) = c.h1F (eg u) (eg m) q :=
    fun r q => ih q (c.lt_of_cut2 q.isLt r.isLt)
  have hr : ∀ r : Fin (c.cut s), (c.h1E a r).eval (Fin.append m u) = c.h1F (eg u) (eg m) r :=
    fun r => ih r (c.lt_of_cut r.isLt)
  rw [h1E, h1F_eq]
  simp only [eval_sub2E, eval_mul2E, eval_smulE, eval_sumE, eval_step, eval_rowE_eg, eval_momE_eg, eval_reluE,
    hq, hr, hact, hdact]

lemma eval_h2E : ∀ s, (c.h2E a s).eval (Fin.append m u) = c.h2F (eg u) (eg m) s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  have hq : ∀ (r : Fin (c.cut s)) (q : Fin (c.cut r)), (c.h2E a q).eval (Fin.append m u) = c.h2F (eg u) (eg m) q :=
    fun r q => ih q (c.lt_of_cut2 q.isLt r.isLt)
  have hr : ∀ r : Fin (c.cut s), (c.h2E a r).eval (Fin.append m u) = c.h2F (eg u) (eg m) r :=
    fun r => ih r (c.lt_of_cut r.isLt)
  rw [h2E, h2F_eq]
  unfold d2F vF
  simp only [eval_sub2E, eval_mul2E, eval_smulE, eval_sumE, eval_step, eval_rowE_eg, eval_momE_eg, eval_reluE,
    eval_fnE, hq, hr, hact, hdact]

lemma eval_vE (s : ℕ) : (c.vE a s).eval (Fin.append m u) = c.vF (eg u) (eg m) s := by
  rw [vE, eval_sub2E, eval_rowE_eg, eval_smulE, eval_sumE]
  unfold vF
  congr 2
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [eval_smulE, eval_mul2E, eval_fnE, eval_momE_eg, eval_reluE, eval_h2E hact hdact, hact]

lemma eval_d2E (s : ℕ) : (c.d2E a s).eval (Fin.append m u) = c.d2F (eg u) (eg m) s := by
  rw [d2E, eval_mul2E, eval_mul2E, eval_fnE, eval_momE_eg, eval_vE hact hdact, eval_step, eval_h2E hact hdact]
  unfold d2F
  rw [hdact]

end Row

include hact hdact in
lemma pwFun_tPhiE : pwFun c.tPhiE = c.tPhi := by
  funext a m u
  unfold pwFun tPhiE tPhi
  split_ifs
  · rw [eval_reluE, eval_h1E hact hdact, hact]
  · rw [eval_d2E hact hdact]
  · rfl

include hact hdact in
lemma pwFun_tPsiE : pwFun c.tPsiE = c.tPsi := by
  funext a m u
  unfold pwFun tPsiE tPsi
  split_ifs
  · rw [eval_mul2E, eval_reluE, eval_reluE, eval_h1E hact hdact, eval_h1E hact hdact, hact]
  · rw [eval_mul2E, eval_vE hact hdact, eval_reluE, eval_h2E hact hdact, hact]
  · rw [eval_mul2E, eval_d2E hact hdact, eval_d2E hact hdact]
  · rfl

/-! ### Well formed -/

section WF

variable (a : ℕ)

lemma wf_h1E : ∀ s, (c.h1E a s).WF := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  rw [h1E]
  exact wf_sub2E (wf_sumE fun j => wf_smulE _ (wf_rowE _ _)) (wf_smulE c.η (wf_sumE fun r => wf_smulE _ (wf_smulE _
    (wf_mul2E (wf_sub2E (wf_rowE _ _) (wf_smulE c.η (wf_sumE fun q => wf_smulE _ (wf_mul2E (wf_momE _ _)
      (wf_reluE (ih q (c.lt_of_cut2 q.isLt r.isLt))))))) (ih r (c.lt_of_cut r.isLt))))))

variable (hl : ∀ b, Lip (c.dl b))
include hl

lemma wf_h2E : ∀ s, (c.h2E a s).WF := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  rw [h2E]
  exact wf_sub2E (wf_rowE _ _) (wf_smulE c.η (wf_sumE fun r => wf_smulE _ (wf_mul2E (wf_momE _ _) (wf_mul2E
    (wf_mul2E (wf_fnE (hl _) (wf_momE _ _)) (wf_sub2E (wf_rowE _ _) (wf_smulE c.η (wf_sumE fun q => wf_smulE _
      (wf_mul2E (wf_fnE (hl _) (wf_momE _ _)) (wf_reluE (ih q (c.lt_of_cut2 q.isLt r.isLt))))))))
    (ih r (c.lt_of_cut r.isLt))))))

lemma wf_vE (s : ℕ) : (c.vE a s).WF :=
  wf_sub2E (wf_rowE _ _) (wf_smulE c.η (wf_sumE fun q => wf_smulE _ (wf_mul2E (wf_fnE (hl _) (wf_momE _ _))
    (wf_reluE (wf_h2E a hl q)))))

lemma wf_d2E (s : ℕ) : (c.d2E a s).WF :=
  wf_mul2E (wf_mul2E (wf_fnE (hl _) (wf_momE _ _)) (wf_vE a hl s)) (wf_h2E a hl s)

lemma tPhiE_wf : PWF c.tPhiE := by
  intro a
  unfold tPhiE
  split_ifs
  · exact wf_reluE (wf_h1E a _)
  · exact wf_d2E a hl _
  · exact wf_cstE 1

lemma tPsiE_wf : PWF c.tPsiE := by
  intro a
  unfold tPsiE
  split_ifs
  · exact wf_mul2E (wf_reluE (wf_h1E a _)) (wf_reluE (wf_h1E a _))
  · exact wf_mul2E (wf_vE a hl _) (wf_reluE (wf_h2E a hl _))
  · exact wf_mul2E (wf_d2E a hl _) (wf_d2E a hl _)
  · exact wf_cstE 0

end WF

end Cfg

end TensorEngine.BatchLimit
