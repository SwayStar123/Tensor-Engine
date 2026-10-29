/- The ideal relu Adam program as a NETSOR⊤+ program with piecewise nonlinearities.

   For a pair (Fs, Gs) of Lipschitz limit outer functions, the frozen ideal program of `Programs/Adam/IdealProg.lean`
   has inputs `idPhi` (the events read the limit moments m*) and moments `idealPsi`. Under the no-atom hypothesis
   `NullTop` on the limit pre-activations h1*_r, h2*_r (r ≤ T) they are evaluations of well-formed piecewise
   expressions `eφ`, `eψ` (`exists_phi`, `exists_psi`, from `RowPW.lean`), with every kink free of atoms at the
   limit point (`ptI`), so that the program `(pwFun eφ, pwFun eψ)` satisfies `KinksOK` (`kinksOK_ideal`), and agrees
   with the frozen ideal program on the first K T instructions (`pwFun_eφ`, `pwFun_eψ`; the G-vars of the two
   programs coincide: `gvarsT_congrX`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamRelu.RowPW
import TensorEngine.Proofs.Programs.Adam.IdealProg

open MeasureTheory ProbabilityTheory Finset Filter Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### Causality of the program in its nonlinearities -/

section Congr

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

lemma momF_congr {ψ ψ' : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {n a : ℕ} (G : Fin n → Fin a → ℝ) :
    ∀ b, (∀ j ≤ b, ψ j = ψ' j) → GenX.momF ψ G b = GenX.momF ψ' G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro h
  rw [GenX.momF, GenX.momF]
  by_cases hb : b ≤ a
  · simp only [dif_pos hb]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [h b le_rfl]
    congr 1
    funext c
    exact ih c c.isLt fun j hj => h j (by have := c.isLt; omega)
  · simp only [dif_neg hb]

lemma xin_congrX {X X' : GenX.InMap} {n k : ℕ} (G : Fin n → Fin k → ℝ) {a : ℕ} (ha : a ≤ k)
    (h : ∀ (G' : Fin n → Fin a → ℝ), X a G' = X' a G') : GenX.xin X G a = GenX.xin X' G a := by
  unfold GenX.xin
  rw [dif_pos ha, dif_pos ha]
  exact h _

lemma gvarsT_congrX {X X' : GenX.InMap} {n : ℕ} :
    ∀ k, (∀ a < k, ∀ (G : Fin n → Fin a → ℝ), X a G = X' a G) → ∀ Ws : Idx M n → ℝ,
      GenX.gvarsT mat tr X n k Ws = GenX.gvarsT mat tr X' n k Ws
  | 0, _, _ => rfl
  | k + 1, h, Ws => by
      have ih := gvarsT_congrX (X := X) (X' := X') k (fun a ha => h a (by omega)) Ws
      have hx : GenX.xin X (GenX.gvarsT mat tr X n k Ws) k = GenX.xin X' (GenX.gvarsT mat tr X n k Ws) k :=
        xin_congrX _ le_rfl (h k (Nat.lt_succ_self k))
      funext i
      show Fin.snoc (α := fun _ => ℝ) (GenX.gvarsT mat tr X n k Ws i)
          ((if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k)
            else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k)) i)
        = Fin.snoc (α := fun _ => ℝ) (GenX.gvarsT mat tr X' n k Ws i)
          ((if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) (GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k)
            else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) (GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k)) i)
      rw [← ih, ← hx]

end Congr

/-! ### The limit point of stage a, at the top-stage Gaussian row -/

section Setup

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

/-- The point (stored limit moments m*_(<a), limit G-vars Z_(<a)) of stage a, at the top-stage row ξ. -/
def ptI (a : ℕ) (ξ : Fin (K T) → ℝ) : Fin (a + a) → ℝ :=
  Fin.append (fun b : Fin a => mStar c T Fs Gs b) (fun j : Fin a => uStar c T Fs Gs ξ j)

/-- **The no-atom hypothesis**: the limit pre-activations h1*_r and h2*_r (r ≤ T) have no atom at 0 (the kinks
    of relu'). -/
def NullTop : Prop := ∀ r ≤ T,
  stdPi (K T) {ξ | h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r = 0} = 0 ∧
  stdPi (K T) {ξ | h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r = 0} = 0

variable {c T Fs Gs}

lemma rv_ptI_lt {a b : ℕ} (hb : b < a) (ξ : Fin (K T) → ℝ) : rv (ptI c T Fs Gs a ξ) b = uStar c T Fs Gs ξ b := by
  unfold rv eg ptI
  simp only [dif_pos hb, Fin.append_right]

lemma mv_ptI_lt {a b : ℕ} (hb : b < a) (ξ : Fin (K T) → ℝ) : mv (ptI c T Fs Gs a ξ) b = mStar c T Fs Gs b := by
  unfold mv eg ptI
  simp only [dif_pos hb, Fin.append_left]

/-- At the stage-a point, the ideal events with moments M equal to m* below a are the limit events. -/
lemma idealZ_ptI {a e : ℕ} {M : (Fin (a + a) → ℝ) → ℕ → ℝ}
    (hM : ∀ ξ, ∀ b < a, M (ptI c T Fs Gs a ξ) b = mStar c T Fs Gs b) (he : e + 3 ≤ a) (ξ : Fin (K T) → ℝ) :
    idealZ c Fs Gs (rv (ptI c T Fs Gs a ξ)) (M (ptI c T Fs Gs a ξ)) e = zStar c T Fs Gs ξ e := by
  unfold zStar
  exact idealZ_congr Fs Gs _ _ _ _ e (fun b hb => rv_ptI_lt (by omega) ξ) (fun b hb => hM ξ b (by omega))

lemma nullsAt_ptI (hn : NullTop c T Fs Gs) {a : ℕ} (ha : a ≤ K T) {M : (Fin (a + a) → ℝ) → ℕ → ℝ}
    (hM : ∀ ξ, ∀ b < a, M (ptI c T Fs Gs a ξ) b = mStar c T Fs Gs b) :
    NullsAt c Fs Gs M (stdPi (K T)) (ptI c T Fs Gs a) := by
  intro r hr
  have hrT : r ≤ T := by unfold K at ha; omega
  obtain ⟨n1, n2⟩ := hn r hrT
  refine ⟨?_, ?_⟩
  · have e : ∀ ξ, h1 c (rv (ptI c T Fs Gs a ξ)) (idealZ c Fs Gs (rv (ptI c T Fs Gs a ξ)) (M (ptI c T Fs Gs a ξ))) r
        = h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r := fun ξ =>
      h1_congr _ _ _ _ r (fun i hi => rv_ptI_lt (by unfold fI at hi; omega) ξ)
        (fun e he => idealZ_ptI hM (by omega) ξ)
    show stdPi (K T) {ξ | h1 c (rv (ptI c T Fs Gs a ξ))
      (idealZ c Fs Gs (rv (ptI c T Fs Gs a ξ)) (M (ptI c T Fs Gs a ξ))) r = 0} = 0
    simpa only [e] using n1
  · have e : ∀ ξ, h2 c (rv (ptI c T Fs Gs a ξ)) (idealZ c Fs Gs (rv (ptI c T Fs Gs a ξ)) (M (ptI c T Fs Gs a ξ))) r
        = h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r := fun ξ =>
      h2_congr _ _ _ _ r (fun i hi => rv_ptI_lt (by unfold oI at hi; omega) ξ)
        (fun e he => idealZ_ptI hM (by omega) ξ)
    show stdPi (K T) {ξ | h2 c (rv (ptI c T Fs Gs a ξ))
      (idealZ c Fs Gs (rv (ptI c T Fs Gs a ξ)) (M (ptI c T Fs Gs a ξ))) r = 0} = 0
    simpa only [e] using n2

lemma rv_append {a : ℕ} (m u : Fin a → ℝ) : rv (Fin.append m u) = eg u := by
  funext b
  unfold rv eg
  by_cases h : b < a
  · simp only [dif_pos h, Fin.append_right]
  · simp only [dif_neg h]

lemma mv_append {a : ℕ} (m u : Fin a → ℝ) : mv (Fin.append m u) = eg m := by
  funext b
  unfold mv eg
  by_cases h : b < a
  · simp only [dif_pos h, Fin.append_left]
  · simp only [dif_neg h]

/-- The hypotheses of the ideal program: relu configuration, Lipschitz limit outer functions, no atoms. -/
structure IdealHyp (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) : Prop where
  hc : RegR c
  hF : OuterPL Fs
  hG : OuterPL Gs
  hn : NullTop c T Fs Gs

variable (H : IdealHyp c T Fs Gs)
include H

/-- The frozen input of instruction a (the events read the limit moments m*) is piecewise. -/
theorem exists_phi (a : ℕ) (ha : a ≤ K T) :
    ∃ e : PExpr (a + a), e.WF ∧ e.NoKinkAtom (stdPi (K T)) (ptI c T Fs Gs a) ∧
      ∀ v, e.eval v = phiRow c a (rv v) (idealZ c Fs Gs (rv v) (mStar c T Fs Gs)) := by
  have hN := nullsAt_ptI H.hn ha (M := fun _ => mStar c T Fs Gs) fun _ _ _ => rfl
  exact pw_phiRow H.hc (U := fun v => rv v) (Zs := fun v => idealZ c Fs Gs (rv v) (mStar c T Fs Gs)) pw_rv
    (E := a) (fun e he => pw_idealZ H.hc H.hF H.hG (M := fun _ => mStar c T Fs Gs) (fun _ => PW.const _) hN e he.le)
    a (by omega) hN

theorem exists_psi (b : ℕ) (hb : b ≤ K T) :
    ∃ e : PExpr (b + b), e.WF ∧ e.NoKinkAtom (stdPi (K T)) (ptI c T Fs Gs b) ∧
      ∀ v, e.eval v = psiRow c b (rv v) (zv c Fs Gs v) := by
  have hN := nullsAt_ptI H.hn hb (M := mv) fun ξ b' hb' => mv_ptI_lt hb' ξ
  exact pw_psiRow H.hc (U := fun v => rv v) (Zs := fun v => zv c Fs Gs v) pw_rv (E := b)
    (fun e he => pw_idealZ H.hc H.hF H.hG pw_mv hN e he.le) b (by omega)

/-- The piecewise expressions of the frozen ideal program's nonlinearities (the first K T instructions). -/
def eφ (a : ℕ) : PExpr (a + a) :=
  if h : a ≤ K T then Classical.choose (exists_phi H a h) else cstE 1

/-- The piecewise expressions of the ideal program's moment functions (b ≤ K T). -/
def eψ (b : ℕ) : PExpr (b + b) :=
  if h : b ≤ K T then Classical.choose (exists_psi H b h) else cstE 0

lemma eφ_spec {a : ℕ} (ha : a ≤ K T) :
    (eφ H a).WF ∧ (eφ H a).NoKinkAtom (stdPi (K T)) (ptI c T Fs Gs a) ∧
      ∀ v, (eφ H a).eval v = phiRow c a (rv v) (idealZ c Fs Gs (rv v) (mStar c T Fs Gs)) := by
  unfold eφ
  rw [dif_pos ha]
  exact Classical.choose_spec (exists_phi H a ha)

lemma eψ_spec {b : ℕ} (hb : b ≤ K T) :
    (eψ H b).WF ∧ (eψ H b).NoKinkAtom (stdPi (K T)) (ptI c T Fs Gs b) ∧
      ∀ v, (eψ H b).eval v = psiRow c b (rv v) (zv c Fs Gs v) := by
  unfold eψ
  rw [dif_pos hb]
  exact Classical.choose_spec (exists_psi H b hb)

lemma pwF_eφ : PWF (eφ H) := fun a => by
  by_cases ha : a ≤ K T
  · exact (eφ_spec H ha).1
  · unfold eφ
    rw [dif_neg ha]
    exact wf_cstE 1

lemma pwF_eψ : PWF (eψ H) := fun b => by
  by_cases hb : b ≤ K T
  · exact (eψ_spec H hb).1
  · unfold eψ
    rw [dif_neg hb]
    exact wf_cstE 0

lemma pwFun_eφ {a : ℕ} (ha : a < K T) : pwFun (eφ H) a = idPhi c T Fs Gs a := by
  funext m u
  unfold pwFun idPhi GenX.phiFrozen
  rw [(eφ_spec H ha.le).2.2, if_pos ha, rv_append]
  unfold idealPhi
  exact phiRow_congr a _ _ _ _ (fun _ _ => rfl) fun e he =>
    idealZ_congr Fs Gs _ _ _ _ e (fun _ _ => rfl) fun b hb => (GenX.eg_momStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) ha.le (by omega)).symm

lemma pwFun_eψ {b : ℕ} (hb : b ≤ K T) : pwFun (eψ H) b = idealPsi c Fs Gs b := by
  funext m u
  unfold pwFun
  rw [(eψ_spec H hb).2.2]
  simp only [zv, rv_append, mv_append]
  rfl

end Setup

end TensorEngine.Programs.AdamRelu
