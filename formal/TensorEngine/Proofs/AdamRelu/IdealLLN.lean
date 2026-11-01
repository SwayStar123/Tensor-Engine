/- The ideal relu Adam program satisfies the hypotheses of the piecewise master theorem, and the law of large numbers
   for piecewise row functionals of the ideal rows follows.

   * `kinksOK_ideal`: `KinksOK` of the program (eφ, eψ), from the no-atom hypothesis `NullTop` on the limit
     pre-activations (the kinks of every nonlinearity are steps of h1*_r, h2*_r evaluated at stage-a restrictions
     of the top-stage limit row: `noKink_lift_iff`, `ptAt_pw`);
   * the program (pwFun eφ, pwFun eψ) and the frozen ideal program agree on the first K T instructions: the
     limit parameters of the moment-reading ideal program (`thetaStar_pw`, via `GenX.thetaStar_frozen`), the
     G-vars of the frozen one (`gvars_pw`);
   * `ideal_lln_pw`: (1/n) Σ_i f(q(row i)) → E f(q(limit row)) for pseudo-Lipschitz f of piecewise row functionals
     q (`PW` at the top-stage limit point, through the frozen events), under `NonDegenerateG` of the ideal
     program. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamRelu.IdealSetup
import TensorEngine.Proofs.AdamRelu.MasterMom

open MeasureTheory ProbabilityTheory Finset Filter Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### The kinks of a stage-a nonlinearity from the top-stage restriction -/

section Lift

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {eφ eψ : (a : ℕ) → PExpr (a + a)}

lemma noKink_lift_iff (hφ : PWF eφ) {K a : ℕ} {ex : PExpr (a + a)} (hex : ex.WF) :
    ∀ k (h : a ≤ k), ex.NoKinkAtom (stdPi k)
        (ptAt mat tr σ eφ (GenX.thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) a h)
      ↔ ex.NoKinkAtom (stdPi a) (limPt mat tr σ eφ eψ K a) := by
  intro k h
  induction k, h using Nat.le_induction with
  | base =>
      have e : ptAt mat tr σ eφ (GenX.thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K a) a le_rfl
          = limPt mat tr σ eφ eψ K a := by
        funext ξ
        simp [ptAt, limPt]
      rw [e]
  | succ k hak ih =>
      have e : ptAt mat tr σ eφ (GenX.thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1)) a
            (hak.trans (Nat.le_succ k))
          = ptAt mat tr σ eφ (GenX.thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) a hak
            ∘ fun e => Fin.init e := by
        funext e
        rw [Function.comp_apply, ptAt_restP mat tr σ _ a hak e]
        exact congrArg (fun θ => ptAt mat tr σ eφ θ a hak (Fin.init e))
          (show GenX.restP (GenX.thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1))
            = GenX.thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k from GenX.restP_growP _ _)
      rw [e]
      exact (PExpr.noKinkAtom_comp (Programs.measurable_init k) (Programs.stdPi_map_init k)
        (measurable_ptAt mat tr σ hφ _ a hak) ex hex).trans ih

/-- `KinksOK` from the no-atom condition of every nonlinearity at the stage-a restriction of the top-stage row. -/
lemma kinksOK_of_top (hφ : PWF eφ) (hψ : PWF eψ) (K : ℕ)
    (h1 : ∀ a (ha : a < K), (eφ a).NoKinkAtom (stdPi K)
      (ptAt mat tr σ eφ (GenX.thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) a ha.le))
    (h2 : ∀ b (hb : b ≤ K), (eψ b).NoKinkAtom (stdPi K)
      (ptAt mat tr σ eφ (GenX.thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K K) b hb)) :
    KinksOK mat tr σ eφ eψ K :=
  ⟨fun a ha => (noKink_lift_iff mat tr σ hφ (K := K) (hφ a) K ha.le).1 (h1 a ha),
    fun b hb => (noKink_lift_iff mat tr σ hφ (K := K) (hψ b) K hb).1 (h2 b hb)⟩

end Lift

/-! ### The program (eφ, eψ) is the ideal program -/

section Prog

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H : IdealHyp c T Fs Gs)

lemma heqφ {j : ℕ} (hj : j < K T) : pwFun (eφ H) j = idPhi c T Fs Gs j := pwFun_eφ H hj

lemma heqψ {j : ℕ} (hj : j < K T) : pwFun (eψ H) j = idealPsi c Fs Gs j := pwFun_eψ H hj.le

lemma thetaStar_pw {k : ℕ} (hk : k ≤ K T) :
    GenX.thetaStarG (aMat T) aTr (fun _ => 1) (pwFun (eφ H)) (pwFun (eψ H)) (K T) k
      = GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) k :=
  (GenX.thetaStarG_congr (aMat T) aTr (fun _ => 1) (K T) k (fun j hj => heqφ H (by omega))
    (fun j hj => heqψ H (by omega))).trans (GenX.thetaStar_frozen _ _ _ _ _ k hk)

/-- The stage-u limit moments are the limit moments m*. -/
lemma pg_star4 {u b : ℕ} (hb : b < u) :
    GenX.pg (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u) 4 b b
      = GenX.momStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) b :=
  GenX.pg_star4_eq _ _ _ _ _ hb

lemma zG_pw : GenX.zG (aMat T) aTr (fun _ => 1) (pwFun (eφ H)) (K T)
      (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (K T))
    = GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T)
      (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (K T)) := by
  rw [GenX.zG_congrφ (aMat T) aTr (fun _ => 1) (K T) (fun j hj => heqφ H hj)]
  exact GenX.zG_frozen _ _ _ _ _ le_rfl _ fun b hb => pg_star4 hb

lemma uStar_castLE {a : ℕ} (ha : a ≤ K T) (ξ : Fin (K T) → ℝ) (j : Fin a) :
    uStar c T Fs Gs ξ j = GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T)
      (thStar c T Fs Gs) ξ (Fin.castLE ha j) := by
  unfold uStar eg
  rw [dif_pos (j.isLt.trans_le ha)]
  rfl

lemma ptAt_pw {a : ℕ} (ha : a ≤ K T) :
    ptAt (aMat T) aTr (fun _ => 1) (eφ H)
      (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (pwFun (eφ H)) (pwFun (eψ H)) (K T) (K T)) a ha
      = ptI c T Fs Gs a := by
  funext ξ
  unfold ptAt ptI
  rw [thetaStar_pw H le_rfl, zG_pw H]
  congr 1
  funext j
  exact (uStar_castLE ha ξ j).symm

lemma limPt_pw : limPt (aMat T) aTr (fun _ => 1) (eφ H) (eψ H) (K T) (K T) = ptI c T Fs Gs (K T) := by
  funext ξ
  unfold limPt ptI
  rw [thetaStar_pw H le_rfl, zG_pw H]
  congr 1
  funext j
  exact (uStar_castLE le_rfl ξ j).symm

/-- **`KinksOK` for the relu Adam program**, from the no-atom hypothesis `NullTop`. -/
theorem kinksOK_ideal : KinksOK (aMat T) aTr (fun _ => 1) (eφ H) (eψ H) (K T) := by
  refine kinksOK_of_top (aMat T) aTr (fun _ => 1) (pwF_eφ H) (pwF_eψ H) (K T) (fun a ha => ?_) (fun b hb => ?_)
  · rw [ptAt_pw H ha.le]
    exact (eφ_spec H ha.le).2.1
  · rw [ptAt_pw H hb]
    exact (eψ_spec H hb).2.1

lemma nonDegenerate_pw
    (hND : GenX.NonDegenerateG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T)) :
    GenX.NonDegenerateG (aMat T) aTr (fun _ => 1) (pwFun (eφ H)) (pwFun (eψ H)) (K T) := by
  intro u j huj hj hm
  have h := hND u j huj hj hm
  rw [GenX.gramG_congrφ (aMat T) aTr (fun _ => 1) u (fun j hj => heqφ H (by omega)),
    thetaStar_pw H (by omega), GenX.gramG_frozen _ _ _ _ _ (by omega) _ fun b hb => pg_star4 hb]
  exact h

lemma pX_eq {a : ℕ} (ha : a < K T) {n : ℕ} (G : Fin n → Fin a → ℝ) :
    GenX.xM (fun _ => 1) (pwFun (eφ H)) (pwFun (eψ H)) a G = idX c T Fs Gs a G := by
  have hm : (fun b : Fin a => GenX.momF (pwFun (eψ H)) G b)
      = fun b : Fin a => GenX.momF (idealPsi c Fs Gs) G b :=
    funext fun b => momF_congr G b (fun j hj => heqψ H (by have := b.isLt; omega))
  funext j
  simp only [GenX.xM, heqφ H ha, hm]

lemma gvars_pw {n : ℕ} (Ws : Idx (K T + 1) n → ℝ) :
    GenX.gvarsT (aMat T) aTr (GenX.xM (fun _ => 1) (pwFun (eφ H)) (pwFun (eψ H))) n (K T) Ws
      = idG c T Fs Gs Ws :=
  gvarsT_congrX (aMat T) aTr (K T) (fun a ha G => pX_eq H ha G) Ws

lemma rv_ptI_top (ξ : Fin (K T) → ℝ) : rv (ptI c T Fs Gs (K T) ξ) = uStar c T Fs Gs ξ := by
  funext b
  unfold rv ptI uStar eg
  by_cases hb : b < K T
  · simp only [dif_pos hb, Fin.append_right]
  · simp only [dif_neg hb]

lemma mv_ptI_top (ξ : Fin (K T) → ℝ) : mv (ptI c T Fs Gs (K T) ξ) = mStar c T Fs Gs := by
  funext b
  unfold mv ptI eg
  by_cases hb : b < K T
  · simp only [dif_pos hb, Fin.append_left]
  · simp only [dif_neg hb]
    unfold mStar GenX.pg
    rw [dif_neg hb]

lemma zv_ptI_top (ξ : Fin (K T) → ℝ) : zv c Fs Gs (ptI c T Fs Gs (K T) ξ) = zStar c T Fs Gs ξ := by
  unfold zv zStar
  rw [rv_ptI_top, mv_ptI_top]

/-! ### The law of large numbers for piecewise row functionals of the ideal rows -/

/-- A row functional q is piecewise-expressible at the top-stage limit point, through the frozen events (the
    hypothesis of the LLN). -/
def GenPW (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) : Prop :=
  PW (stdPi (K T)) (ptI c T Fs Gs (K T)) fun v => q (rv v) (idealZ c Fs Gs (rv v) (mStar c T Fs Gs))

include H in
/-- **LLN for piecewise row functionals of the ideal rows**: for q_d with `GenPW` and f pseudo-Lipschitz,
    (1/n) Σ_i f(q(row i)) → E f(q(limit row)). Under `NonDegenerateG` of the ideal program and `IdealHyp`. -/
theorem ideal_lln_pw
    (hND : GenX.NonDegenerateG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))
    {D : ℕ} {q : Fin D → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : ∀ d, GenPW c T Fs Gs (q d))
    {f : (Fin D → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ} (hf : PseudoLipschitz f Lf pf) :
    InProb.ToConst (M := K T + 1) (fun n Ws => (∑ i, f (fun d => q d (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))) / n)
      (∫ ξ, f (fun d => q d (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K T))) := by
  obtain ⟨e, hwf, hk, heq⟩ := PW.comp (μ := stdPi (K T)) (pt := ptI c T Fs Gs (K T))
    (h := f) ⟨Lf, pf, hf⟩ (F := fun d v => q d (rv v) (idealZ c Fs Gs (rv v) (mStar c T Fs Gs))) hq
  have hRS := rankStable_of_nonDegenerate _ _ _ (nonDegenerate_pw H hND)
  have hKO := kinksOK_ideal H
  have hfk : e.NoKinkAtom (stdPi (K T)) (limPt (aMat T) aTr (fun _ => 1) (eφ H) (eψ H) (K T) (K T)) := by
    rw [limPt_pw H]
    exact hk
  have h := netsorPW_master_mom (aMat T) aTr (fun _ => 1) (pwF_eφ H) (pwF_eψ H) (K T) hRS hKO e hwf hfk
  intro ε hε
  refine (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  have e1 : ∀ Ws : Idx (K T + 1) n → ℝ, ∀ i, e.eval (Fin.append (fun b : Fin (K T) =>
      GenX.momF (pwFun (eψ H)) (GenX.gvarsT (aMat T) aTr (GenX.xM (fun _ => 1) (pwFun (eφ H)) (pwFun (eψ H)))
        n (K T) Ws) b) (GenX.gvarsT (aMat T) aTr (GenX.xM (fun _ => 1) (pwFun (eφ H)) (pwFun (eψ H))) n (K T) Ws i))
      = f (fun d => q d (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i)) := by
    intro Ws i
    have hu : GenX.gvarsT (aMat T) aTr (GenX.xM (fun _ => 1) (pwFun (eφ H)) (pwFun (eψ H))) n (K T) Ws i
        = idG c T Fs Gs Ws i := congrFun (gvars_pw H Ws) i
    rw [hu, heq]
    simp only [rv_append]
  have e2 : ∫ ξ, e.eval (limPt (aMat T) aTr (fun _ => 1) (eφ H) (eψ H) (K T) (K T) ξ) ∂(stdPi (K T))
      = ∫ ξ, f (fun d => q d (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K T)) := by
    congr 1
    funext ξ
    rw [limPt_pw H, heq]
    simp only [rv_ptI_top]
    rfl
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq, e1, e2]

end Prog

end TensorEngine.Programs.AdamRelu
