/- Piecewise block nonlinearities in the block master theorem (round 4, T10).

   A block nonlinearity may be a piecewise pseudo-Lipschitz expression (`NonSmooth.PExpr`: pseudo-Lipschitz function
   nodes and unit steps 1[κ > 0]) of the block variables (moments, then the channels of the earlier blocks) — top-k
   selections, relu', sign, ... (`BlockPW`). The embedded square program's nonlinearities are the block expressions
   with the coordinate-sum map `asmMap` substituted for the variables (`eE`, `pwFun_eE`: exactly the embedded
   `eφ`), so the piecewise master theorem `NonSmooth.netsorPW_master_pw` applies to the embedded program. Its no-atom
   hypothesis `KinksOK` is derived from a BLOCK-level one (`BlockKinksOK`: every step of every block expression has no
   atom at 0 when evaluated at the limit block moments and the limit block rows `blockPt`), by marginalisation of the
   limit row map (`kink_lift_iff`) and the identity asmMap ∘ ptAt = blockPt (`asmMap_ptAt`).

   Result (`block_master_pw`): for a piecewise test expression f of the K block rows whose kinks have no atom under the
   limit law, (1/m) Σ_j f(block j) → E f(blockZ) in probability, under rank stability of the embedded program (which
   holds with no hypothesis when no matrix is used twice before the horizon: `SingleUse.lean`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Block
import TensorEngine.Proofs.Blocks.PLx
import TensorEngine.Proofs.Programs.NonSmooth.Thm

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### Substitution in piecewise expressions -/

/-- Substitute expressions for the variables of a piecewise expression. -/
def psubst {d d' : ℕ} : PExpr d → (Fin d → PExpr d') → PExpr d'
  | .var j, s => s j
  | .comp g args, s => .comp g (fun i => psubst (args i) s)
  | .step κ, s => .step (psubst κ s)

lemma eval_psubst {d d' : ℕ} (s : Fin d → PExpr d') (x : Fin d' → ℝ) :
    ∀ e : PExpr d, (psubst e s).eval x = e.eval (fun j => (s j).eval x)
  | .var _ => rfl
  | .comp g args => by
      simp only [psubst, PExpr.eval]
      congr 1
      funext i
      exact eval_psubst s x (args i)
  | .step κ => by
      simp only [psubst, PExpr.eval]
      rw [eval_psubst s x κ]

lemma wf_psubst {d d' : ℕ} (s : Fin d → PExpr d') (hs : ∀ j, (s j).WF) :
    ∀ e : PExpr d, e.WF → (psubst e s).WF
  | .var j, _ => hs j
  | .comp _ args, h => ⟨h.1, fun i => wf_psubst s hs (args i) (h.2 i)⟩
  | .step κ, h => wf_psubst s hs κ h

lemma noKink_psubst {d d' : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin d' → ℝ)
    (s : Fin d → PExpr d') (hs : ∀ j, (s j).NoKinkAtom μ u) :
    ∀ e : PExpr d, e.NoKinkAtom μ (fun ω j => (s j).eval (u ω)) → (psubst e s).NoKinkAtom μ u
  | .var j, _ => hs j
  | .comp _ args, h => fun i => noKink_psubst μ u s hs (args i) (h i)
  | .step κ, h => by
      refine ⟨noKink_psubst μ u s hs κ h.1, ?_⟩
      have e : {ω | (psubst κ s).eval (u ω) = 0} = {ω | κ.eval (fun j => (s j).eval (u ω)) = 0} := by
        ext ω
        simp only [Set.mem_setOf_eq, eval_psubst]
      rw [e]
      exact h.2

/-- Coordinate i of a map A as an expression with one function node. -/
def coordE {d n : ℕ} (A : (Fin d → ℝ) → Fin n → ℝ) (i : Fin n) : PExpr d :=
  .comp (fun v => A v i) PExpr.var

lemma eval_coordE {d n : ℕ} (A : (Fin d → ℝ) → Fin n → ℝ) (i : Fin n) (x : Fin d → ℝ) :
    (coordE A i).eval x = A x i := rfl

lemma noKink_coordE {d n : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin d → ℝ)
    (A : (Fin d → ℝ) → Fin n → ℝ) (i : Fin n) : (coordE A i).NoKinkAtom μ u := fun _ => trivial

lemma wf_coordE {d n : ℕ} (A : (Fin d → ℝ) → Fin n → ℝ) (i : Fin n) {L : ℝ} {p : ℕ}
    (h : PseudoLipschitz (fun v => A v i) L p) : (coordE A i).WF := ⟨⟨L, p, h⟩, fun _ => trivial⟩

/-- The constant 0 as an expression. -/
def zeroE {d : ℕ} : PExpr d := .comp (fun _ : Fin 0 → ℝ => 0) Fin.elim0

lemma wf_zeroE {d : ℕ} : (zeroE : PExpr d).WF := ⟨⟨0, 0, pl_const 0⟩, fun i => i.elim0⟩

lemma noKink_zeroE {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin d → ℝ) :
    (zeroE : PExpr d).NoKinkAtom μ u := fun i => i.elim0

/-! ### Block programs with piecewise nonlinearities -/

variable {D : ℕ} (S : Spec D)

/-- Piecewise expressions for the block nonlinearities and moments: Φ_k(viewM v; viewB v)_b = (E k b)(v) and
    Ψ_k(viewM v; viewB v) = (EΨ k)(v), v = (moments, channels of the earlier blocks). -/
structure BlockPW where
  E : (k : ℕ) → Fin D → PExpr (k + k * D)
  EΨ : (k : ℕ) → PExpr (k + k * D)
  wf : ∀ k b, (E k b).WF
  wfΨ : ∀ k, (EΨ k).WF
  hΦ : ∀ k (v : Fin (k + k * D) → ℝ) b, S.Φ k (viewM v) (viewB v) b = (E k b).eval v
  hΨ : ∀ k (v : Fin (k + k * D) → ℝ), S.Ψ k (viewM v) (viewB v) = (EΨ k).eval v

variable {S}

/-- The embedded input expression of square instruction a: the block expression with the coordinate-sum map
    substituted (0 outside the block sizes). -/
def eE (P : BlockPW S) (a : ℕ) : PExpr (a + a) :=
  if (S.sub a).1.val < S.outD (a / (D * D)) ∧ (S.sub a).2.val < S.inD (a / (D * D)) then
    psubst (P.E (a / (D * D)) (S.sub a).2) (coordE (asmMap (D := D) (a / (D * D)) a))
  else zeroE

/-- The embedded moment expression of stage b. -/
def eEψ (P : BlockPW S) (b : ℕ) : PExpr (b + b) :=
  if b % (D * D) = 0 then psubst (P.EΨ (b / (D * D))) (coordE (asmMap (D := D) (b / (D * D)) b)) else zeroE

lemma asmMap_append {k a : ℕ} (m' u' : Fin a → ℝ) :
    viewM (asmMap (D := D) k a (Fin.append m' u')) = mrect D m' k ∧
      viewB (asmMap (D := D) k a (Fin.append m' u')) = fun t : Fin k => asmRow D u' t := by
  rw [asmMap_viewM, asmMap_viewB]
  constructor
  · congr 1
    funext b
    exact Fin.append_left m' u' b
  · funext t
    congr 1
    funext c
    exact Fin.append_right m' u' c

/-- **The embedded expressions compute the embedded nonlinearities exactly.** -/
lemma pwFun_eE (P : BlockPW S) : pwFun (eE P) = eφ S := by
  funext a m' u'
  simp only [pwFun, eE, eφ]
  split_ifs with hv
  · rw [eval_psubst]
    simp only [eval_coordE]
    rw [← P.hΦ, (asmMap_append m' u').1, (asmMap_append m' u').2]
  · rfl

lemma pwFun_eEψ (P : BlockPW S) : pwFun (eEψ P) = eψ S := by
  funext b m' u'
  simp only [pwFun, eEψ, eψ]
  split_ifs with hv
  · rw [eval_psubst]
    simp only [eval_coordE]
    rw [← P.hΨ, (asmMap_append m' u').1, (asmMap_append m' u').2]
  · rfl

lemma pl_asmMap_coord (k a : ℕ) (i : Fin (k + k * D)) (hD : 0 < D) :
    PseudoLipschitz (fun v => asmMap (D := D) k a v i) (|1| * (D : ℝ) ^ (0 + 1)) 0 :=
  pl_comp_lin (pl_coord i) (asmMap (D := D) k a) D (by exact_mod_cast hD) (asmMap_zero hD k a) (asmMap_lip hD k a)

lemma pwf_eE (P : BlockPW S) : PWF (eE P) := by
  intro a
  unfold eE
  split_ifs
  · exact wf_psubst _ (fun i => wf_coordE _ i (pl_asmMap_coord _ _ i S.hD)) _ (P.wf _ _)
  · exact wf_zeroE

lemma pwf_eEψ (P : BlockPW S) : PWF (eEψ P) := by
  intro b
  unfold eEψ
  split_ifs
  · exact wf_psubst _ (fun i => wf_coordE _ i (pl_asmMap_coord _ _ i S.hD)) _ (P.wfΨ _)
  · exact wf_zeroE

/-! ### The block-level no-atom hypothesis -/

variable (S)

/-- The limit parameters of the embedded program at the horizon K (blocks). -/
abbrev thetaB (K : ℕ) : GenX.ParG (K * (D * D)) :=
  thetaStarG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (K * (D * D))

/-- The limit evaluation point of the block nonlinearity of instruction k (horizon K): the limit block moments
    m*_t and the limit block rows Z_t (t < k) at the Gaussian ξ. -/
def blockPt (K k : ℕ) (ξ : Fin (K * (D * D)) → ℝ) : Fin (k + k * D) → ℝ :=
  Fin.append (fun t : Fin k => pg (thetaB S K) 4 ((t : ℕ) * (D * D)) ((t : ℕ) * (D * D)))
    (fun q : Fin (k * D) => asmRow D (zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (thetaB S K) ξ)
      (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm q).2)

variable {S}

/-- **Block-level no-atom hypothesis (horizon K).** Every step of the expression of every block nonlinearity
    k < K (input channels b < dI) and of every block moment k ≤ K has no atom at 0 when evaluated at the limit block
    point `blockPt`, under ξ ~ N(0, I). -/
def BlockKinksOK (P : BlockPW S) (K : ℕ) : Prop :=
  (∀ k < K, ∀ b : Fin D, b.val < S.inD k → (P.E k b).NoKinkAtom (stdPi (K * (D * D))) (blockPt S K k)) ∧
    ∀ k ≤ K, (P.EΨ k).NoKinkAtom (stdPi (K * (D * D))) (blockPt S K k)

/-- The no-atom condition at the stage-a limit point is the no-atom condition at the evaluation point on every
    later stage (the limit row maps are marginals of each other). -/
lemma kink_lift_iff {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {eφ' eψ' : (a : ℕ) → PExpr (a + a)}
    (hφ : PWF eφ') {K a : ℕ} {ex : PExpr (a + a)} (hex : ex.WF) :
    ∀ k (h : a ≤ k), (ex.NoKinkAtom (stdPi a) (limPt mat tr σ eφ' eψ' K a) ↔ ex.NoKinkAtom (stdPi k)
      (ptAt mat tr σ eφ' (thetaStarG mat tr σ (pwFun eφ') (pwFun eψ') K k) a h)) := by
  intro k h
  induction k, h using Nat.le_induction with
  | base =>
      have e : ptAt mat tr σ eφ' (thetaStarG mat tr σ (pwFun eφ') (pwFun eψ') K a) a le_rfl
          = limPt mat tr σ eφ' eψ' K a := by
        funext ξ
        simp [ptAt, limPt]
      rw [e]
  | succ k hak ih =>
      have e : ptAt mat tr σ eφ' (thetaStarG mat tr σ (pwFun eφ') (pwFun eψ') K (k + 1)) a (hak.trans (Nat.le_succ k))
          = ptAt mat tr σ eφ' (thetaStarG mat tr σ (pwFun eφ') (pwFun eψ') K k) a hak ∘ fun e => Fin.init e := by
        funext e
        rw [Function.comp_apply, ptAt_restP mat tr σ _ a hak e]
        exact congrArg (fun θ => ptAt mat tr σ eφ' θ a hak (Fin.init e))
          (show restP (thetaStarG mat tr σ (pwFun eφ') (pwFun eψ') K (k + 1))
            = thetaStarG mat tr σ (pwFun eφ') (pwFun eψ') K k from restP_growP _ _)
      rw [e]
      exact ih.trans (PExpr.noKinkAtom_comp (Programs.measurable_init k) (Programs.stdPi_map_init k)
        (measurable_ptAt mat tr σ hφ _ a hak) ex hex).symm

lemma mul_DD_le_of_div {a : ℕ} : a / (D * D) * (D * D) ≤ a := Nat.div_mul_le_self a (D * D)

/-- The coordinate-sum map of the evaluation point on the horizon stage is the limit block point. -/
lemma asmMap_ptAt (P : BlockPW S) (K a : ℕ) (h : a ≤ K * (D * D)) (ξ : Fin (K * (D * D)) → ℝ) :
    asmMap (D := D) (a / (D * D)) a (ptAt (eMat S) (eTr S) (eσ S) (eE P)
        (thetaStarG (eMat S) (eTr S) (eσ S) (pwFun (eE P)) (pwFun (eEψ P)) (K * (D * D)) (K * (D * D))) a h ξ)
      = blockPt S K (a / (D * D)) ξ := by
  have hk : a / (D * D) * (D * D) ≤ a := mul_DD_le_of_div
  funext i
  refine Fin.addCases (fun t => ?_) (fun q => ?_) i
  · simp only [asmMap, Fin.addCases_left, blockPt, Fin.append_left, ptAt, pwFun_eE, pwFun_eEψ]
    have ht : (t : ℕ) * (D * D) < a := by
      have := Nat.mul_lt_mul_of_pos_right t.isLt (Nat.mul_pos S.hD S.hD)
      omega
    rw [rd, dif_pos ht]
  · simp only [asmMap, Fin.addCases_right, blockPt, Fin.append_right, ptAt, pwFun_eE, pwFun_eEψ, asmRow]
    refine Finset.sum_congr rfl fun b _ => ?_
    have hq := (finProdFinEquiv.symm q).1.isLt
    have hc := (finProdFinEquiv.symm q).2.isLt
    have hb := b.isLt
    have hlt : (b : ℕ) + D * ((finProdFinEquiv.symm q).2 : ℕ) < D * D := by
      calc (b : ℕ) + D * ((finProdFinEquiv.symm q).2 : ℕ) < D + D * ((finProdFinEquiv.symm q).2 : ℕ) := by omega
        _ = D * (((finProdFinEquiv.symm q).2 : ℕ) + 1) := by ring
        _ ≤ D * D := Nat.mul_le_mul_left D hc
    have hidx : ((finProdFinEquiv.symm q).1 : ℕ) * (D * D) + ((b : ℕ) + D * ((finProdFinEquiv.symm q).2 : ℕ)) < a := by
      have h1 : (((finProdFinEquiv.symm q).1 : ℕ) + 1) * (D * D) ≤ a / (D * D) * (D * D) :=
        Nat.mul_le_mul_right _ hq
      nlinarith
    exact rd_castLE h _ hidx

/-- **The block-level no-atom hypothesis implies the embedded one.** -/
lemma kinksOK_of_block (P : BlockPW S) {K : ℕ} (hKO : BlockKinksOK P K) :
    KinksOK (eMat S) (eTr S) (eσ S) (eE P) (eEψ P) (K * (D * D)) := by
  have hφ := pwf_eE P
  have hDD := Nat.mul_pos S.hD S.hD
  refine ⟨fun a ha => ?_, fun b hb => ?_⟩
  · refine (kink_lift_iff (eMat S) (eTr S) (eσ S) hφ (hφ a) (K * (D * D)) ha.le).2 ?_
    have hk : a / (D * D) < K := by
      rw [Nat.div_lt_iff_lt_mul hDD]
      exact ha
    by_cases hv : (S.sub a).1.val < S.outD (a / (D * D)) ∧ (S.sub a).2.val < S.inD (a / (D * D))
    · rw [show eE P a = psubst (P.E (a / (D * D)) (S.sub a).2) (coordE (asmMap (D := D) (a / (D * D)) a)) from
        if_pos hv]
      refine noKink_psubst _ _ _ (fun i => noKink_coordE _ _ _ i) _ ?_
      have e := asmMap_ptAt P K a ha.le
      convert hKO.1 _ hk _ hv.2 using 2
      exact e _
    · rw [show eE P a = zeroE from if_neg hv]
      exact noKink_zeroE _ _
  · refine (kink_lift_iff (eMat S) (eTr S) (eσ S) hφ (pwf_eEψ P b) (K * (D * D)) hb).2 ?_
    by_cases hv : b % (D * D) = 0
    · rw [show eEψ P b = psubst (P.EΨ (b / (D * D))) (coordE (asmMap (D := D) (b / (D * D)) b)) from if_pos hv]
      refine noKink_psubst _ _ _ (fun i => noKink_coordE _ _ _ i) _ ?_
      have hk : b / (D * D) ≤ K := Nat.div_le_of_le_mul (by rw [Nat.mul_comm]; exact hb)
      have e := asmMap_ptAt P K b hb
      convert hKO.2 _ hk using 2
      exact e _
    · rw [show eEψ P b = zeroE from if_neg hv]
      exact noKink_zeroE _ _

/-! ### The master theorem for block programs with piecewise nonlinearities -/

/-- Flat view of K block rows (coordinate (t, c) at `finProdFinEquiv (t, c)`). -/
def flatB {K : ℕ} (x : Fin K → Fin D → ℝ) : Fin (K * D) → ℝ := fun q =>
  x (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm q).2

lemma measurable_flatB {K : ℕ} : Measurable (flatB (D := D) (K := K)) :=
  measurable_pi_iff.2 fun _ => (measurable_pi_apply _).comp (measurable_pi_apply _)

lemma pl_asmMapT_coord (hD : 0 < D) (K : ℕ) (q : Fin (K * D)) :
    PseudoLipschitz (fun u => asmMapT (D := D) K u q) (|1| * (D : ℝ) ^ (0 + 1)) 0 :=
  pl_comp_lin (pl_coord q) (asmMapT (D := D) K) D (by exact_mod_cast hD) (asmMapT_zero K) (asmMapT_lip K)

lemma asmMapT_eq (K : ℕ) (u : Fin (K * (D * D)) → ℝ) (q : Fin (K * D)) :
    asmMapT (D := D) K u q = asmRow D u (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm q).2 := rfl

variable (S)

/-- **The master theorem for block programs with piecewise nonlinearities.** Block nonlinearities and moments given
    by piecewise pseudo-Lipschitz expressions (`BlockPW`), rank stability of the embedded program, and no atoms at the
    kinks in the limit (`BlockKinksOK`): for every well-formed piecewise test expression f of the K block rows whose
    kinks have no atom under the limit law, (1/m) Σ_j f(block j) → E f(blockZ) in probability. -/
theorem block_master_pw (P : BlockPW S) (K : ℕ)
    (hRS : RankStableG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)))
    (hKO : BlockKinksOK P K) (f : PExpr (K * D)) (hf : f.WF)
    (hfk : f.NoKinkAtom (stdPi (K * (D * D))) (fun ξ => flatB (blockZ S K ξ))) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw S m {Wd | ε ≤ |(∑ j, f.eval (flatB (bvars S m Wd K j))) / m
        - ∫ ξ, f.eval (flatB (blockZ S K ξ)) ∂(stdPi (K * (D * D)))|}) atTop (𝓝 0) := by
  have hφ := pwf_eE P
  have hψ := pwf_eEψ P
  have he := pwFun_eE P
  have heψ := pwFun_eEψ P
  set fe : PExpr (K * (D * D)) := psubst f (coordE (asmMapT (D := D) K)) with hfe
  have hfeW : fe.WF := wf_psubst _ (fun q => wf_coordE _ q (pl_asmMapT_coord S.hD K q)) f hf
  have hfeval : ∀ u, fe.eval u = f.eval (fun q => asmRow D u (finProdFinEquiv.symm q).1 (finProdFinEquiv.symm q).2) :=
    fun u => by rw [hfe, eval_psubst]; rfl
  have hRS' : RankStableG (eMat S) (eTr S) (eσ S) (pwFun (eE P)) (pwFun (eEψ P)) (K * (D * D)) := by
    rw [he, heψ]; exact hRS
  have hfek : fe.NoKinkAtom (stdPi (K * (D * D))) (zG (eMat S) (eTr S) (eσ S) (pwFun (eE P)) (K * (D * D))
      (thetaStarG (eMat S) (eTr S) (eσ S) (pwFun (eE P)) (pwFun (eEψ P)) (K * (D * D)) (K * (D * D)))) := by
    refine noKink_psubst _ _ _ (fun q => noKink_coordE _ _ _ q) f ?_
    rw [he, heψ]
    exact hfk
  have h := netsorPW_master_pw (eMat S) (eTr S) (eσ S) hφ hψ (K * (D * D)) hRS' (kinksOK_of_block P hKO) fe hfeW
    hfek ε hε
  rw [he, heψ] at h
  have hX : Meas (xM (eσ S) (eφ S) (eψ S)) := by
    have := meas_xM_pw (eσ S) hφ hψ
    rwa [he, heψ] at this
  have hlim : ∫ ξ, fe.eval (zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (thetaB S K) ξ) ∂(stdPi (K * (D * D)))
      = ∫ ξ, f.eval (flatB (blockZ S K ξ)) ∂(stdPi (K * (D * D))) := by
    congr 1
    funext ξ
    rw [hfeval]
    rfl
  rw [hlim] at h
  refine h.congr fun m => ?_
  symm
  refine dense_event S _ _ (fun Ws => ?_) ?_ _ _
  · have : ∀ j, bvars S m (restrictW S Ws) K j = fun t : Fin K => asmRow D (emb S m Ws K j) t := fun j =>
      (congrFun (emb_eq_dense S m Ws K) j).symm
    simp only [this, hfeval]
    rfl
  · refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
    exact (PExpr.measurable_eval f hf).comp (measurable_flatB.comp ((measurable_pi_apply j).comp
      (measurable_bvars S hX m K)))

end TensorEngine.Blocks
