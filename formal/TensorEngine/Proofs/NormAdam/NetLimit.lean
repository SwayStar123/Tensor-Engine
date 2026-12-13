/- The NormAdam limit from the generic AdamNet limit of `net c e` (ε_norm > 0): the executed output and every
   degree-1 pseudo-Lipschitz average of the trained fields converge to the net's limit moment and its expectation over
   the net's limit rows (`mom_limit`, `avg_limit_sites`), from the net's own arrays (`exRun`), which are the executed
   run of `stateOf` (`toIR_run`). -/
import TensorEngine.Proofs.AdamNet.Limit
import TensorEngine.Proofs.AdamNet.Meas
import TensorEngine.Proofs.AdamNet.Unique
import TensorEngine.Proofs.NormAdam.NetRun

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec.AsNet

open AdamNet GenX InProb
open Limits (PseudoLipschitz)

variable {c : Cfg} {e : NonSmooth.PExpr 1} {T : ℕ}

/-- The executed network read from the net's arrays: U's column 0 and v from the placeholder rows, W from its block. -/
def stateOf (c : Cfg) (e : NonSmooth.PExpr 1) (T : ℕ) {n : ℕ} (Ws : Idx ((net c e).nMat T) n → ℝ) : NormAdam.Net n :=
  netState c (fun i => ![(net c e).g0 T Ws .u i, 0], (net c e).W0 T Ws (), (net c e).g0 T Ws .v)

/-- **The net's run from its arrays is the executed run of `stateOf`.** -/
theorem exRun_stateOf (he : ∀ x, e.eval ![x] = c.dact x) {n : ℕ} (Ws : Idx ((net c e).nMat T) n → ℝ) (t : ℕ) :
    toIR (run c (stateOf c e T Ws) t) = (net c e).exRun T Ws t := by
  rw [stateOf, toIR_run he]
  have hi : (net c e).init (fun _ => (net c e).W0 T Ws ()) (initV (c := c)
      (fun i => ![(net c e).g0 T Ws .u i, 0]) ((net c e).g0 T Ws .v)) =
      (net c e).init ((net c e).W0 T Ws) ((net c e).g0 T Ws) := by
    refine congrArg₂ AdamNet.State.mk (funext fun k => rfl) (funext fun w => ?_)
    cases w <;> rfl
  induction t with
  | zero => exact hi
  | succ t ih => exact congrArg ((net c e).step t) ih

/-- The net's limit moment of tag a at step t. -/
def momLim (c : Cfg) (e : NonSmooth.PExpr 1) (T t : ℕ) (a : Tg) : ℝ :=
  (net c e).momR ((net c e).mStar T ((net c e).Ostar T)) t a

/-- **The limit outer functions are Lipschitz and consistent.** -/
theorem outer_consistent (hc : AdamMlp.RegA c.adam) (hε : 0 < c.εNorm) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B)
    (hl : e.LipWF) (hde : ∀ x, e.eval ![x] = c.dact x) :
    (net c e).OuterPL ((net c e).Ostar T) ∧ (net c e).Consistent T ((net c e).Ostar T) :=
  ⟨Net.outerPL_star T (net_reg (ker := fun _ => True) hc hε hdb hl trivial hde), Net.consistent_star T net_wf⟩

/-- The trained fields: h1, x1, h2, v, δh2 and the gain g. -/
inductive Fld
  | h1 | x1 | h2 | v | d2 | g

/-- A field of the executed network at neuron i. -/
def fldS (c : Cfg) {n : ℕ} (S : NormAdam.Net n) : Fld → Fin n → ℝ
  | .h1 => fun i => S.U i 0
  | .x1 => x1N c S
  | .h2 => h2N c S
  | .v => S.v
  | .d2 => delta2N c S
  | .g => S.g

/-- A field as a row expression of the net. -/
def fldRE (c : Cfg) (e : NonSmooth.PExpr 1) : Fld → RE Tg Vc
  | .h1 => .vpar .u
  | .x1 => X1 c
  | .h2 => .row .h2
  | .v => .vpar .v
  | .d2 => DD c e
  | .g => .vpar .g

lemma reW_fld (he : ∀ x, e.eval ![x] = c.dact x) {n : ℕ} (S : NormAdam.Net n) (f : Fld) (i : Fin n) :
    (net c e).reW (toIR S).W (toIR S).w (fldRE c e f) i = fldS c S f i := by
  cases f
  · rfl
  · exact reW_x1 S i
  · exact congrFun (reW_h2 S) i
  · rfl
  · exact reW_dd S he i
  · rfl

section Limit

variable (hc : AdamMlp.RegA c.adam) (hε : 0 < c.εNorm) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hl : e.LipWF)
  (hde : ∀ x, e.eval ![x] = c.dact x) (hno : (net c e).NoAtom T ((net c e).Ostar T))
include hc hε hdb hl hde hno

omit hno in
lemma regFld (f : Fld) : (fldRE c e f).RegPW (net c e).Bdd := by
  cases f
  · trivial
  · exact regX1 hc hε
  · trivial
  · trivial
  · exact regDD (ker := fun _ => True) hc hdb hl trivial hde
  · trivial

/-- **The executed output converges** to the limit moment of the output tag, for t ≤ T. -/
theorem out_limit {t : ℕ} (ht : t ≤ T) :
    ToConst (M := (net c e).nMat T) (fun _ Ws => outN c (run c (stateOf c e T Ws) t)) (momLim c e T t .f) := by
  refine toConst_congr (fun n _ Ws => ?_) (Net.mom_limit (net_reg (ker := fun _ => True) hc hε hdb hl trivial hde).pw net_wf hno ht .f)
  rw [← exRun_stateOf hde, momW_f]

/-- **Every degree-1 pseudo-Lipschitz average of the trained fields converges** to its expectation over the net's
    limit rows. -/
theorem avg_limit {D : ℕ} (sel : Fin D → Fld × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) {f : (Fin D → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L 1) :
    ToConst (M := (net c e).nMat T)
      (fun n Ws => (∑ i, f fun d => fldS c (run c (stateOf c e T Ws) (sel d).2) (sel d).1 i) / n)
      (∫ ξ, f (fun d => (net c e).reR ((net c e).uStar T ((net c e).Ostar T) ξ)
        ((net c e).zStar T ((net c e).Ostar T) ξ) (sel d).2 (fldRE c e (sel d).1)) ∂(stdPi ((net c e).K T))) := by
  have hs : ∀ d, (fldRE c e (sel d).1).Sites ((net c e).SiteNA T ((net c e).Ostar T) (sel d).2) := fun d => by
    cases h : (sel d).1
    · trivial
    · trivial
    · trivial
    · trivial
    · exact ⟨(hno.1 (sel d).2 (hsel d) .d1).1, trivial, trivial⟩
    · trivial
  refine toConst_congr (fun n _ Ws => ?_) (Net.avg_limit_sites (net_reg (ker := fun _ => True) hc hε hdb hl trivial hde).pw net_wf hno
    (fun d => (fldRE c e (sel d).1, (sel d).2)) (fun d => ⟨regFld hc hε hdb hl hde _, hsel d⟩) hs hf)
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => congrArg f (funext fun d => ?_))
  rw [← exRun_stateOf hde, reW_fld hde]

end Limit

end TensorEngine.Programs.NormAdamExec.AsNet
