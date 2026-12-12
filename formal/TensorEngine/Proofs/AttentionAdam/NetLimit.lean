/- The attention Adam limit from the generic AdamNet limit of `net c`: the executed outputs, scores, attention weights
   and attendBackP converge to the net's limit moments, and every degree-1 pseudo-Lipschitz average of the executed
   fields to its expectation over the net's limit rows (`mom_limit`, `avg_limit`, through `exec_weights`). -/
import TensorEngine.Proofs.AdamNet.Limit
import TensorEngine.Proofs.AdamNet.Meas
import TensorEngine.Proofs.AttentionAdam.NetRun

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.AsNet

open AdamNet GenX InProb AttnNet Ops
open Limits (PseudoLipschitz)

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

/-- The net's limit moment of tag a at step t. -/
def momLim (c : Cfg S d) (T t : ℕ) (a : Tg S) : ℝ := (net c).momR ((net c).mStar T ((net c).Ostar T)) t a

/-- **The limit outer functions are Lipschitz and consistent.** -/
theorem outer_consistent (hc : Reg c) : (net c).OuterPL ((net c).Ostar T) ∧ (net c).Consistent T ((net c).Ostar T) :=
  ⟨Net.outerPL_star T (net_reg hc).pw, Net.consistent_star T net_wf⟩

section Limit

variable (hc : Reg c) {t : ℕ}
include hc

/-- An observable that is an executed moment is measurable and, for t ≤ T, converges to the limit moment. -/
lemma obs_mom (a : Tg S) {Y : RV ((net c).nMat T)}
    (hY : ∀ n Ws, Y n Ws = (net c).momW ((net c).exRun T Ws t).W ((net c).exRun T Ws t).w a) :
    (∀ n, Measurable (Y n)) ∧ (t ≤ T → ToConst Y (momLim c T t a)) := by
  rw [show Y = fun n Ws => (net c).momW ((net c).exRun T Ws t).W ((net c).exRun T Ws t).w a from
    funext fun n => funext (hY n)]
  exact ⟨fun _ => Net.measurable_exMom (net_reg hc).pw T t a, fun ht =>
    Net.mom_limit (net_reg hc).pw net_wf (Net.NoAtom.of_reg (net_reg hc) T _) ht a⟩

lemma obs_f (p : Fin S) :
    (∀ n, Measurable fun Ws : Idx ((net c).nMat T) n → ℝ => nF (exec c T Ws t).weights (Htok c T Ws) p) ∧
      (t ≤ T → ToConst (M := (net c).nMat T) (fun _ Ws => nF (exec c T Ws t).weights (Htok c T Ws) p)
        (momLim c T t (.f p))) :=
  obs_mom hc (.f p) fun _ Ws => by
    rw [exec_weights, ← exec_tok]
    exact (momW_f _ _ p).symm

lemma obs_sc (p q : Fin S) :
    (∀ n, Measurable fun Ws : Idx ((net c).nMat T) n → ℝ => nSc (exec c T Ws t).weights (Htok c T Ws) p q) ∧
      (t ≤ T → ToConst (M := (net c).nMat T) (fun _ Ws => nSc (exec c T Ws t).weights (Htok c T Ws) p q)
        (momLim c T t (.s p q))) :=
  obs_mom hc (.s p q) fun _ Ws => by
    rw [exec_weights, ← exec_tok]
    exact (momW_s _ _ p q).symm

lemma obs_dp (p q : Fin S) :
    (∀ n, Measurable fun Ws : Idx ((net c).nMat T) n → ℝ => bPm c.dl (exec c T Ws t).weights (Htok c T Ws) p q) ∧
      (t ≤ T → ToConst (M := (net c).nMat T) (fun _ Ws => bPm c.dl (exec c T Ws t).weights (Htok c T Ws) p q)
        (momLim c T t (.dp p q))) :=
  obs_mom hc (.dp p q) fun _ Ws => by
    rw [exec_weights, ← exec_tok]
    exact (momW_dp _ _ p q).symm

/-- The attention weights: the causal softmax of the executed scores. -/
lemma obs_P (p q : Fin S) :
    (∀ n, Measurable fun Ws : Idx ((net c).nMat T) n → ℝ => nP (exec c T Ws t).weights (Htok c T Ws) p q) ∧
      (t ≤ T → ToConst (M := (net c).nMat T) (fun _ Ws => nP (exec c T Ws t).weights (Htok c T Ws) p q)
        (causalSoftmaxRow p (fun k => momLim c T t (.s p k)) q)) := by
  have hs := fun j => obs_sc hc (T := T) (t := t) p j
  refine ⟨fun n => ?_, fun ht => GenX.cvp_comp_vec (fun j => (hs j).2 ht)
    (c := fun s => causalSoftmaxRow p s q) (softmaxRow_pl p q).continuous.continuousAt⟩
  have e : (fun Ws : Idx ((net c).nMat T) n → ℝ => nP (exec c T Ws t).weights (Htok c T Ws) p q) =
      fun Ws => causalSoftmaxRow p (fun j => nSc (exec c T Ws t).weights (Htok c T Ws) p j) q := rfl
  rw [e]
  exact (softmaxRow_pl p q).continuous.measurable.comp (measurable_pi_iff.2 fun j => (hs j).1 n)

/-- **The attention Adam limit**: under `Reg`, the executed outputs, scores, attention weights and attendBackP after
    t ≤ T steps converge in probability to the net's limit moments (the weights to the causal softmax of the limit
    scores). -/
theorem limits (ht : t ≤ T) :
    (∀ p, ToConst (M := (net c).nMat T) (fun _ Ws => nF (exec c T Ws t).weights (Htok c T Ws) p)
      (momLim c T t (.f p))) ∧
    (∀ p q, ToConst (M := (net c).nMat T) (fun _ Ws => nSc (exec c T Ws t).weights (Htok c T Ws) p q)
      (momLim c T t (.s p q))) ∧
    (∀ p q, ToConst (M := (net c).nMat T) (fun _ Ws => nP (exec c T Ws t).weights (Htok c T Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c T t (.s p k)) q)) ∧
    (∀ p q, ToConst (M := (net c).nMat T) (fun _ Ws => bPm c.dl (exec c T Ws t).weights (Htok c T Ws) p q)
      (momLim c T t (.dp p q))) :=
  ⟨fun p => (obs_f hc p).2 ht, fun p q => (obs_sc hc p q).2 ht, fun p q => (obs_P hc p q).2 ht,
    fun p q => (obs_dp hc p q).2 ht⟩

end Limit

/-! ### Fields -/

/-- The trained row fields: Q, K, V, the attention output A, Y = W_O A/√n, the readout v (position ignored), and n
    times the backward signals ∂L/∂Y, ∂L/∂A, ∂L/∂V, ∂L/∂Q, ∂L/∂K. -/
inductive Fld
  | Q | K | V | A | Y | v | gY | gA | gV | gQ | gK

/-- A field of the network with weights W on the tokens H, at neuron i. -/
def fldW (c : Cfg S d) {n : ℕ} (W : NW n) (H : Fin S → Fin n → ℝ) : Fld → Fin S → Fin n → ℝ
  | .Q, p, i => nQ W H p i
  | .K, p, i => nK W H p i
  | .V, p, i => nV W H p i
  | .A, p, i => nA W H p i
  | .Y, p, i => nY W H p i
  | .v, _, i => W.v i
  | .gY, p, i => n * bY c.dl W H p i
  | .gA, p, i => n * bA c.dl W H p i
  | .gV, p, i => n * bV c.dl W H p i
  | .gQ, p, i => n * bQ c.dl W H p i
  | .gK, p, i => n * bK c.dl W H p i

/-- A field as a row expression of the net. -/
def fldRE : Fld → Fin S → RE (Tg S) (Vc d)
  | .Q, p => .row (.q p)
  | .K, p => .row (.k p)
  | .V, p => .row (.v p)
  | .A, p => .row (.A p)
  | .Y, p => .row (.Y p)
  | .v, _ => .vpar rdV
  | .gY, p => .row (.bY p)
  | .gA, p => .row (.bA p)
  | .gV, p => .row (.bV p)
  | .gQ, p => .row (.bQ p)
  | .gK, p => .row (.bK p)

lemma fldRE_reg (f : Fld) (p : Fin S) : (fldRE f p : RE (Tg S) (Vc d)).Reg (net c).Bdd := by
  cases f <;> trivial

/-- The net's row of a field is the network's field. -/
lemma fldW_eq {n : ℕ} (W : Mt → Fin n → Fin n → ℝ) (w : Vc d → Fin n → ℝ) (f : Fld) (p : Fin S) (i : Fin n) :
    fldW c (wNW W w) (wTok c w) f p i = (net c).reW W w (fldRE f p) i := by
  cases f
  · exact (congrFun (reW_q W w p) i).symm
  · exact (congrFun (reW_k W w p) i).symm
  · exact (congrFun (reW_v W w p) i).symm
  · exact (reW_A W w p i).symm
  · exact (congrFun (reW_Y W w p) i).symm
  · rfl
  · exact (reW_bY W w p i).symm
  · exact (reW_bA W w p i).symm
  · exact (reW_bV W w p i).symm
  · exact (reW_bQ W w p i).symm
  · exact (reW_bK W w p i).symm

lemma fldW_exec {n : ℕ} (Ws : Idx ((net c).nMat T) n → ℝ) (t : ℕ) (f : Fld) (p : Fin S) (i : Fin n) :
    fldW c (exec c T Ws t).weights (Htok c T Ws) f p i =
      (net c).reW ((net c).exRun T Ws t).W ((net c).exRun T Ws t).w (fldRE f p) i := by
  rw [exec_weights, ← exec_tok]
  exact fldW_eq _ _ f p i

/-- The limit of a field average: the expectation of f over the net's limit rows. -/
def fldLim (c : Cfg S d) (T : ℕ) {D : ℕ} (sel : Fin D → Fld × ℕ × Fin S) (f : (Fin D → ℝ) → ℝ) : ℝ :=
  ∫ ξ, f (fun k => (net c).reR ((net c).uStar T ((net c).Ostar T) ξ) ((net c).zStar T ((net c).Ostar T) ξ)
    (sel k).2.1 (fldRE (sel k).1 (sel k).2.2)) ∂(stdPi ((net c).K T))

/-- **Every degree-1 pseudo-Lipschitz average of the executed fields converges in probability** to its expectation
    over the net's limit rows. -/
theorem avg_limit (hc : Reg c) {D : ℕ} (sel : Fin D → Fld × ℕ × Fin S) (hsel : ∀ k, (sel k).2.1 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := (net c).nMat T)
      (fun n Ws => (∑ i, f fun k => fldW c (exec c T Ws (sel k).2.1).weights (Htok c T Ws) (sel k).1 (sel k).2.2 i) / n)
      (fldLim c T sel f) :=
  toConst_congr (fun n _ Ws => congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ =>
      congrArg f (funext fun k => fldW_exec Ws _ _ _ i)))
    (Net.avg_limit (net_reg hc).pw net_wf (Net.NoAtom.of_reg (net_reg hc) T _)
      (sel := fun k => (fldRE (sel k).1 (sel k).2.2, (sel k).2.1)) (fun k => ⟨fldRE_reg _ _, hsel k⟩) hf)

lemma measurable_fld (hc : Reg c) {D : ℕ} (sel : Fin D → Fld × ℕ × Fin S) {f : (Fin D → ℝ) → ℝ}
    (hf : Continuous f) (n : ℕ) :
    Measurable fun Ws : Idx ((net c).nMat T) n → ℝ =>
      (∑ i, f fun k => fldW c (exec c T Ws (sel k).2.1).weights (Htok c T Ws) (sel k).1 (sel k).2.2 i) / n := by
  refine (Finset.measurable_sum _ fun i _ => hf.measurable.comp (measurable_pi_iff.2 fun k => ?_)).div_const _
  simp only [fldW_exec]
  exact Net.measurable_exRow (net_reg hc).pw T (sel k).2.1 (fldRE_reg _ _).pw i

end TensorEngine.Programs.AttentionAdam.AsNet
