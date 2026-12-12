/- The width limit of the executed transformer under the shipped Adam: `transformer_adam_limit_program`
   (the network read from the program's arrays converges to the IR's Tensor Programs limit: `momR` of `mStar`, the
   integral over `stdPi` of the limit rows, `ownStar`) and `transformer_adam_limit` (G1, `LimitStatement`, under the
   network's own iid N(0, 1) entries, by the law transport of `Law.lean`).

   Program side, at the program array of T + 1 ≥ steps: outputs, scores, ms of the stream by `Net.mom_limit` and the
   executed identity (`transformer_adam_executed`), attention weights by continuity of the causal softmax, field
   averages by `Net.avg_limit`, own updates by `Net.own_limit` (matrices), `Net.vown_limit` (embedding: columns with
   constant rows x_pa; gains: the norm scale row) and `Net.vown_mean_limit` (readout rows, then the finite mean over
   o). -/
import TensorEngine.Proofs.AdamNet.Limit
import TensorEngine.Proofs.AdamNet.Meas
import TensorEngine.Proofs.Transformer.Law

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX InProb Ops
open Limits (PseudoLipschitz)

variable {c : Cfg}

local notation "φ" => FNet.fw (tfF c)

/-- The instruction of matrix m's forward use at position p. -/
def useTag : Mat c.L c.H → Fin c.S → FTag c.L c.H c.S c.O
  | .q l h, p => .q l h p
  | .k l h, p => .k l h p
  | .v l h, p => .v l h p
  | .o l h, p => .o l h p
  | .up l, p => .hid l p
  | .down l, p => .dn l p

lemma ins_useTag (m : Mat c.L c.H) (p : Fin c.S) : (tfF c).net.ins ((tfF c).fw (useTag m p)) = .fwd m (matInRE m p) :=
  by
  cases m <;> rfl

variable (c)

/-- The IR's limit moment of instruction a at step t, from the program array of T + 1 slots. -/
def momLim (T t : ℕ) (a : FTag c.L c.H c.S c.O) : ℝ :=
  (tfF c).net.momR ((tfF c).net.mStar T ((tfF c).net.Ostar T)) t ((tfF c).fw a)

/-- The IR's limit of a field average: the expectation of f over the limit rows. -/
def fldLim (T : ℕ) {D : ℕ} (sel : Fin D → Fld c.L c.H c.S c.O × ℕ) (f : (Fin D → ℝ) → ℝ) : ℝ :=
  ∫ ξ, f (fun d => (tfF c).net.reR ((tfF c).net.uStar T ((tfF c).net.Ostar T) ξ) ((tfF c).net.zStar T ((tfF
    c).net.Ostar T) ξ)
    (sel d).2 (fldRE (sel d).1)) ∂(stdPi ((tfF c).net.K T))

/-- The IR's limit of ms of group g's own update at step t + 1, position p, on the network N: `ownStar` for a matrix,
    `vownStar` for the embedding and the gains, the mean over o of the squared `vownMean` for the readout. -/
def ownLimOf (N : Net (tfF c).GTag (Mat c.L c.H) (Vec c.L c.d c.O)) (T t : ℕ) : (g : Group c.L c.H) → Fin c.S → ℝ
  | .embed, p => N.vownStar T (fun a : Fin c.d => Vec.emb a) (fun a => RE.cst (c.x p a)) t
  | .mat m, p => N.ownStar T m (matInRE m p) t
  | .gainA l, p => N.vownStar T (fun _ : Fin 1 => Vec.gA l)
      (fun _ => nrm c.εN (φ (.msx l.castSucc p)) (.row (φ (.x l.castSucc p)))) t
  | .gainM l, p => N.vownStar T (fun _ : Fin 1 => Vec.gM l) (fun _ => nrm c.εN (φ (.msy l p)) (.row (φ (.y l p)))) t
  | .gainF, p => N.vownStar T (fun _ : Fin 1 => Vec.gF)
      (fun _ => nrm c.εN (φ (.msx (Fin.last c.L) p)) (.row (φ (.x (Fin.last c.L) p)))) t
  | .readout, p => (∑ o, N.vownMean T (fun _ : Fin 1 => Vec.rd o) (fun _ => RE.row (φ (.z p))) t ^ 2) / c.O

/-- The limit own update of the network itself. -/
abbrev ownLim (T t : ℕ) (g : Group c.L c.H) (p : Fin c.S) : ℝ := ownLimOf c (tfF c).net T t g p

variable {c}

lemma continuous_meanSq (O : ℕ) : Continuous fun v : Fin O → ℝ => (∑ o, v o ^ 2) / O :=
  (continuous_finsetSum _ fun o _ => (continuous_apply o).pow 2).div_const _

section Program

variable (hc : Reg c) {T t : ℕ}
include hc

/-! ### Outputs, scores, attention weights, ms of the stream: measurable, and convergent for t ≤ T -/

/-- An observable that is an executed moment. -/
lemma obs_mom (a : FTag c.L c.H c.S c.O) {Y : RV ((tfF c).net.nMat T)} (hY : ∀ n Ws, Y n Ws = exMom c T Ws t a) :
    (∀ n, Measurable (Y n)) ∧ (t ≤ T → ToConst Y (momLim c T t a)) := by
  rw [show Y = fun _ Ws => exMom c T Ws t a from funext fun n => funext (hY n)]
  exact ⟨fun _ => Net.measurable_exMom (FNet.net_reg (tfF_reg hc)) T t ((tfF c).fw a), fun ht => Net.mom_limit
    (FNet.net_reg (tfF_reg hc)).pw (FNet.net_wf tfF_wf) (Net.NoAtom.of_reg (FNet.net_reg (tfF_reg hc)) T _) ht
        ((tfF c).fw a)⟩

lemma obs_f (p : Fin c.S) (o : Fin c.O) :
    (∀ n, Measurable fun Ws : Idx ((tfF c).net.nMat T) n → ℝ => (runW c T Ws t).f p o) ∧
      (t ≤ T → ToConst (M := (tfF c).net.nMat T) (fun _ Ws => (runW c T Ws t).f p o) (momLim c T t (.f p o))) :=
  obs_mom hc _ fun _ Ws => (transformer_adam_executed c t Ws).2.1 p o

lemma obs_sc (l : Fin c.L) (h : Fin c.H) (p q : Fin c.S) :
    (∀ n, Measurable fun Ws : Idx ((tfF c).net.nMat T) n → ℝ => ((runW c T Ws t).fwd l).sc h p q) ∧
      (t ≤ T → ToConst (M := (tfF c).net.nMat T) (fun _ Ws => ((runW c T Ws t).fwd l).sc h p q)
        (momLim c T t (.s l h p q))) :=
  obs_mom hc _ fun _ Ws => (transformer_adam_executed c t Ws).2.2.1 l h p q

lemma obs_msx (l : Fin (c.L + 1)) (p : Fin c.S) :
    (∀ n, Measurable fun Ws : Idx ((tfF c).net.nMat T) n → ℝ => Stab.ms ((runW c T Ws t).x l p)) ∧
      (t ≤ T → ToConst (M := (tfF c).net.nMat T) (fun _ Ws => Stab.ms ((runW c T Ws t).x l p))
        (momLim c T t (.msx l p))) :=
  obs_mom hc _ fun _ Ws => (transformer_adam_executed c t Ws).2.2.2.2 l p

/-- The attention weights: the causal softmax of the executed scores. -/
lemma obs_P (l : Fin c.L) (h : Fin c.H) (p q : Fin c.S) :
    (∀ n, Measurable fun Ws : Idx ((tfF c).net.nMat T) n → ℝ => ((runW c T Ws t).fwd l).P h p q) ∧
      (t ≤ T → ToConst (M := (tfF c).net.nMat T) (fun _ Ws => ((runW c T Ws t).fwd l).P h p q)
        (causalSoftmaxRow p (fun j => momLim c T t (.s l h p j)) q)) := by
  have hs := fun j => obs_mom hc (T := T) (t := t) (.s l h p j) fun _ _ => rfl
  have e : ∀ n (Ws : Idx ((tfF c).net.nMat T) n → ℝ), ((runW c T Ws t).fwd l).P h p q =
      causalSoftmaxRow p (fun j => exMom c T Ws t (.s l h p j)) q :=
    fun _ Ws => (transformer_adam_executed c t Ws).2.2.2.1 l h p q
  refine ⟨fun n => ?_, fun ht => toConst_congr (fun _ _ => e _) (GenX.cvp_comp_vec (fun j => (hs j).2 ht)
    (c := fun s => causalSoftmaxRow p s q) (AttnNet.softmaxRow_pl p q).continuous.continuousAt)⟩
  rw [funext (e n)]
  exact (AttnNet.softmaxRow_pl p q).continuous.measurable.comp (measurable_pi_iff.2 fun j => (hs j).1 n)

/-! ### Field averages -/

omit hc in
lemma fldRE_reg (F : Fld c.L c.H c.S c.O) : (fldRE F).Reg (tfF c).net.Bdd := by
  cases F <;> trivial

lemma fld_program {D : ℕ} (sel : Fin D → Fld c.L c.H c.S c.O × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := (tfF c).net.nMat T)
      (fun n Ws => (∑ i, f fun d => (runW c T Ws (sel d).2).fld (sel d).1 i) / n) (fldLim c T sel f) :=
  toConst_congr (fun n _ Ws => congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => congrArg f (funext fun d =>
    (transformer_adam_executed c (sel d).2 Ws).1 _ i)))
    (Net.avg_limit (net := (tfF c).net) (FNet.net_reg (tfF_reg hc)).pw (FNet.net_wf tfF_wf)
      (Net.NoAtom.of_reg (FNet.net_reg (tfF_reg hc)) T _) (sel := fun d => (fldRE (sel
      d).1, (sel d).2))
      (fun d => ⟨fldRE_reg _, hsel d⟩) hf)

lemma measurable_fld {D : ℕ} (sel : Fin D → Fld c.L c.H c.S c.O × ℕ) {f : (Fin D → ℝ) → ℝ} (hf : Continuous f)
    (n : ℕ) :
    Measurable fun Ws : Idx ((tfF c).net.nMat T) n → ℝ =>
      (∑ i, f fun d => (runW c T Ws (sel d).2).fld (sel d).1 i) / n := by
  refine (Finset.measurable_sum _ fun i _ => hf.measurable.comp (measurable_pi_iff.2 fun d => ?_)).div_const _
  have e : (fun Ws : Idx ((tfF c).net.nMat T) n → ℝ => (runW c T Ws (sel d).2).fld (sel d).1 i) =
      fun Ws => exRow c T Ws (sel d).2 (fldRE (sel d).1) i :=
    funext fun Ws => (transformer_adam_executed c (sel d).2 Ws).1 _ i
  rw [e]
  exact Net.measurable_exRow (FNet.net_reg (tfF_reg hc)) T (sel d).2 (fldRE_reg _) i

end Program

/-! ### Own updates -/

lemma matInRE_reg (hc : Reg c) (m : Mat c.L c.H) (p : Fin c.S) : (matInRE m p).Reg (tfF c).net.Bdd := by
  cases m <;> first | trivial | exact ⟨hc.act, trivial⟩

section OwnEq

variable {T : ℕ}

variable {n : ℕ} (Ws : Idx ((tfF c).net.nMat T) n → ℝ) (t)

lemma own_mat_eq (m : Mat c.L c.H) (p : Fin c.S) :
    Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) (.mat m) p) =
      (∑ i, (Ops.linear (1 / Real.sqrt n)
        (fun i j => ((tfF c).net.exRun T Ws (t + 1)).W m i j - ((tfF c).net.exRun T Ws t).W m i j)
        ((tfF c).net.reW ((tfF c).net.exRun T Ws (t + 1)).W ((tfF c).net.exRun T Ws (t + 1)).w (matInRE m p)) i) ^ 2) /
        n := by
  show (∑ i : Fin n, ((runW c T Ws t).own (runW c T Ws (t + 1)) (.mat m) p i) ^ 2) / (n : ℝ) = _
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [(transformer_own_executed c t Ws).2.1 m p i, linear_apply]
  rfl

lemma own_embed_eq (p : Fin c.S) :
    Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) .embed p) =
      (∑ i, (∑ d : Fin c.d, (((tfF c).net.exRun T Ws (t + 1)).w (.emb d) i - ((tfF c).net.exRun T Ws t).w (.emb d) i) *
        (tfF c).net.reW ((tfF c).net.exRun T Ws (t + 1)).W ((tfF c).net.exRun T Ws (t + 1)).w (.cst (c.x p d)) i) ^ 2) /
        n := by
  show (∑ i : Fin n, ((runW c T Ws t).own (runW c T Ws (t + 1)) .embed p i) ^ 2) / (n : ℝ) = _
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [(transformer_own_executed c t Ws).1 p i]
  rfl

lemma own_gainA_eq (l : Fin c.L) (p : Fin c.S) :
    Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) (.gainA l) p) =
      (∑ i, (∑ _d : Fin 1, (((tfF c).net.exRun T Ws (t + 1)).w (.gA l) i - ((tfF c).net.exRun T Ws t).w (.gA l) i) *
        (tfF c).net.reW ((tfF c).net.exRun T Ws (t + 1)).W ((tfF c).net.exRun T Ws (t + 1)).w
          (nrm c.εN (φ (.msx l.castSucc p)) (.row (φ (.x l.castSucc p)))) i) ^ 2) / n := by
  show (∑ i : Fin n, ((runW c T Ws t).own (runW c T Ws (t + 1)) (.gainA l) p i) ^ 2) / (n : ℝ) = _
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [(transformer_own_executed c t Ws).2.2.1 l p i, Fin.sum_univ_one]
  rfl

lemma own_gainM_eq (l : Fin c.L) (p : Fin c.S) :
    Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) (.gainM l) p) =
      (∑ i, (∑ _d : Fin 1, (((tfF c).net.exRun T Ws (t + 1)).w (.gM l) i - ((tfF c).net.exRun T Ws t).w (.gM l) i) *
        (tfF c).net.reW ((tfF c).net.exRun T Ws (t + 1)).W ((tfF c).net.exRun T Ws (t + 1)).w
          (nrm c.εN (φ (.msy l p)) (.row (φ (.y l p)))) i) ^ 2) / n := by
  show (∑ i : Fin n, ((runW c T Ws t).own (runW c T Ws (t + 1)) (.gainM l) p i) ^ 2) / (n : ℝ) = _
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [(transformer_own_executed c t Ws).2.2.2.1 l p i, Fin.sum_univ_one]
  rfl

lemma own_gainF_eq (p : Fin c.S) :
    Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) .gainF p) =
      (∑ i, (∑ _d : Fin 1, (((tfF c).net.exRun T Ws (t + 1)).w .gF i - ((tfF c).net.exRun T Ws t).w .gF i) *
        (tfF c).net.reW ((tfF c).net.exRun T Ws (t + 1)).W ((tfF c).net.exRun T Ws (t + 1)).w
          (nrm c.εN (φ (.msx (Fin.last c.L) p)) (.row (φ (.x (Fin.last c.L) p)))) i) ^ 2) / n := by
  show (∑ i : Fin n, ((runW c T Ws t).own (runW c T Ws (t + 1)) .gainF p i) ^ 2) / (n : ℝ) = _
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [(transformer_own_executed c t Ws).2.2.2.2.1 p i, Fin.sum_univ_one]
  rfl

lemma own_readout_eq (p : Fin c.S) (o : Fin c.O) :
    (runW c T Ws t).own (runW c T Ws (t + 1)) .readout p o =
      (∑ i, ∑ _d : Fin 1, (((tfF c).net.exRun T Ws (t + 1)).w (.rd o) i - ((tfF c).net.exRun T Ws t).w (.rd o) i) *
        (tfF c).net.reW ((tfF c).net.exRun T Ws (t + 1)).W ((tfF c).net.exRun T Ws (t + 1)).w (.row (φ (.z p))) i) / n
          := by
  rw [(transformer_own_executed c t Ws).2.2.2.2.2 p o, mul_one_div]
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [Fin.sum_univ_one]
  rfl

end OwnEq

section Program

variable (hc : Reg c) {T t : ℕ}
include hc

/-- **The own-update limits of every group.** -/
theorem own_program (ht : t + 1 ≤ T) (g : Group c.L c.H) (p : Fin c.S) :
    ToConst (M := (tfF c).net.nMat T) (fun _ Ws => Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) g p))
      (ownLim c T t g p) := by
  have hreg := FNet.net_reg (tfF_reg hc)
  cases g with
  | embed =>
    exact toConst_congr (fun _ _ Ws => own_embed_eq Ws t p) (Net.vown_limit hreg.pw (FNet.net_wf tfF_wf)
        (Net.NoAtom.of_reg hreg T _) ht
      (fun d : Fin c.d => Vec.emb d) (rs := fun d => RE.cst (c.x p d)) fun _ => trivial)
  | mat m =>
    exact toConst_congr (fun _ _ Ws => own_mat_eq Ws t m p) (Net.own_limit hreg.pw (FNet.net_wf tfF_wf)
        (Net.NoAtom.of_reg hreg T _) ht (ins_useTag m
      p))
  | gainA l =>
    exact toConst_congr (fun _ _ Ws => own_gainA_eq Ws t l p) (Net.vown_limit hreg.pw (FNet.net_wf tfF_wf)
        (Net.NoAtom.of_reg hreg T _) ht
      (fun _ : Fin 1 => Vec.gA l) (rs := fun _ => nrm c.εN (φ (.msx l.castSucc p)) (.row (φ (.x l.castSucc p))))
      fun _ => ⟨pl_sN hc.εN, trivial⟩)
  | gainM l =>
    exact toConst_congr (fun _ _ Ws => own_gainM_eq Ws t l p) (Net.vown_limit hreg.pw (FNet.net_wf tfF_wf)
        (Net.NoAtom.of_reg hreg T _) ht
      (fun _ : Fin 1 => Vec.gM l) (rs := fun _ => nrm c.εN (φ (.msy l p)) (.row (φ (.y l p))))
      fun _ => ⟨pl_sN hc.εN, trivial⟩)
  | gainF =>
    exact toConst_congr (fun _ _ Ws => own_gainF_eq Ws t p) (Net.vown_limit hreg.pw (FNet.net_wf tfF_wf)
        (Net.NoAtom.of_reg hreg T _) ht
      (fun _ : Fin 1 => Vec.gF) (rs := fun _ => nrm c.εN (φ (.msx (Fin.last c.L) p)) (.row (φ (.x (Fin.last c.L) p))))
      fun _ => ⟨pl_sN hc.εN, trivial⟩)
  | readout =>
    have ho : ∀ o : Fin c.O, ToConst (M := (tfF c).net.nMat T)
        (fun _ Ws => (runW c T Ws t).own (runW c T Ws (t + 1)) .readout p o)
        ((tfF c).net.vownMean T (fun _ : Fin 1 => Vec.rd o) (fun _ => RE.row (φ (.z p))) t) := fun o =>
      toConst_congr (fun _ _ Ws => own_readout_eq Ws t p o) (Net.vown_mean_limit hreg.pw (FNet.net_wf tfF_wf)
          (Net.NoAtom.of_reg hreg T _) ht
        (fun _ : Fin 1 => Vec.rd o) (rs := fun _ => RE.row (φ (.z p))) fun _ => trivial)
    exact GenX.cvp_comp_vec ho (c := fun v : Fin c.O → ℝ => (∑ o, v o ^ 2) / c.O)
      (continuous_meanSq c.O).continuousAt

omit hc in
/-- A mean square of measurable coordinates is measurable. -/
lemma measurable_meanSq {M n : ℕ} {Y : (Idx M n → ℝ) → ℝ} {Z : Fin n → (Idx M n → ℝ) → ℝ}
    (hZ : ∀ i, Measurable (Z i)) (h : ∀ Ws, Y Ws = (∑ i, Z i Ws ^ 2) / n) : Measurable Y := by
  rw [show Y = fun Ws => (∑ i, Z i Ws ^ 2) / n from funext h]
  exact (Finset.measurable_sum _ fun i _ => (hZ i).pow_const 2).div_const _

theorem measurable_own (g : Group c.L c.H) (p : Fin c.S) (n : ℕ) :
    Measurable fun Ws : Idx ((tfF c).net.nMat T) n → ℝ =>
      Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) g p) := by
  have hreg := FNet.net_reg (tfF_reg hc)
  cases g with
  | embed =>
    exact measurable_meanSq (fun i => Net.measurable_exVown hreg T t (fun d : Fin c.d => Vec.emb d)
      (rs := fun d => RE.cst (c.x p d)) (fun _ => trivial) i) fun Ws => own_embed_eq Ws t p
  | mat m =>
    exact measurable_meanSq (fun i => Net.measurable_exOwn hreg T t m (matInRE_reg hc m p) i)
      fun Ws => own_mat_eq Ws t m p
  | gainA l =>
    exact measurable_meanSq (fun i => Net.measurable_exVown hreg T t (fun _ : Fin 1 => Vec.gA l)
      (rs := fun _ => nrm c.εN (φ (.msx l.castSucc p)) (.row (φ (.x l.castSucc p)))) (fun _ => ⟨pl_sN hc.εN, trivial⟩)
        i)
      fun Ws => own_gainA_eq Ws t l p
  | gainM l =>
    exact measurable_meanSq (fun i => Net.measurable_exVown hreg T t (fun _ : Fin 1 => Vec.gM l)
      (rs := fun _ => nrm c.εN (φ (.msy l p)) (.row (φ (.y l p)))) (fun _ => ⟨pl_sN hc.εN, trivial⟩) i)
      fun Ws => own_gainM_eq Ws t l p
  | gainF =>
    exact measurable_meanSq (fun i => Net.measurable_exVown hreg T t (fun _ : Fin 1 => Vec.gF)
      (rs := fun _ => nrm c.εN (φ (.msx (Fin.last c.L) p)) (.row (φ (.x (Fin.last c.L) p))))
      (fun _ => ⟨pl_sN hc.εN, trivial⟩) i) fun Ws => own_gainF_eq Ws t p
  | readout =>
    have ho : ∀ o : Fin c.O, Measurable fun Ws : Idx ((tfF c).net.nMat T) n → ℝ =>
        (runW c T Ws t).own (runW c T Ws (t + 1)) .readout p o := fun o => by
      rw [funext fun Ws => own_readout_eq Ws t p o]
      exact (Finset.measurable_sum _ fun i _ => Net.measurable_exVown hreg T t (fun _ : Fin 1 => Vec.rd o)
        (rs := fun _ => RE.row (φ (.z p))) (fun _ => trivial) i).div_const _
    exact (Finset.measurable_sum _ fun o _ => (ho o).pow_const 2).div_const _

end Program

/-- **The executed transformer read from the program's arrays converges to the IR's Tensor Programs limit.** For the
    network of `Net.lean` trained by the shipped Adam from the entries `readOff c T n Ws` (embedding columns and
    readout rows the IR's Gaussian columns, matrices its blocks, gains 1), under `Reg` only: at every step t ≤ T the
    outputs, scores and ms of the stream converge in probability to the IR's limit moments (`momR` of `mStar`), the
    attention weights to the causal softmax of the limit scores, every degree-1 pseudo-Lipschitz average of the fields
    at steps ≤ T to its expectation over the limit rows (the integral over `stdPi` of the rows `uStar`, `zStar`), and,
    for t + 1 ≤ T, ms of every group's own update at step t + 1 to `ownLim` (`ownStar`, `vownStar`, `vownMean`). -/
theorem transformer_adam_limit_program (hc : Reg c) (T : ℕ) :
    (∀ t ≤ T,
      (∀ p o, ToConst (M := (tfF c).net.nMat T) (fun _ Ws => (runW c T Ws t).f p o) (momLim c T t (.f p o))) ∧
      (∀ l h p q, ToConst (M := (tfF c).net.nMat T) (fun _ Ws => ((runW c T Ws t).fwd l).sc h p q)
        (momLim c T t (.s l h p q))) ∧
      (∀ l h p q, ToConst (M := (tfF c).net.nMat T) (fun _ Ws => ((runW c T Ws t).fwd l).P h p q)
        (causalSoftmaxRow p (fun j => momLim c T t (.s l h p j)) q)) ∧
      (∀ l p, ToConst (M := (tfF c).net.nMat T) (fun _ Ws => Stab.ms ((runW c T Ws t).x l p))
        (momLim c T t (.msx l p))) ∧
      (t + 1 ≤ T → ∀ g p, ToConst (M := (tfF c).net.nMat T)
        (fun _ Ws => Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) g p)) (ownLim c T t g p))) ∧
    ∀ {D : ℕ} (sel : Fin D → Fld c.L c.H c.S c.O × ℕ), (∀ d, (sel d).2 ≤ T) →
      ∀ (F : (Fin D → ℝ) → ℝ) (K : ℝ), PseudoLipschitz F K 1 → ToConst (M := (tfF c).net.nMat T)
        (fun n Ws => (∑ i, F fun d => (runW c T Ws (sel d).2).fld (sel d).1 i) / n) (fldLim c T sel F) :=
  ⟨fun _ ht => ⟨fun p o => (obs_f hc p o).2 ht, fun l h p q => (obs_sc hc l h p q).2 ht,
    fun l h p q => (obs_P hc l h p q).2 ht, fun l p => (obs_msx hc l p).2 ht, fun ht' => own_program hc ht'⟩,
    fun sel hsel _ _ hF => fld_program hc sel hsel hF⟩

/-- **(G1) The width limit exists** (`LimitStatement`): under `Reg` only, for the executed transformer trained by the
    shipped Adam from the network's own iid N(0, 1) entries, the outputs, scores, attention weights, ms of the stream,
    ms of every group's own update and every degree-1 pseudo-Lipschitz field average converge in probability. The
    constants are the IR's limit (`transformer_adam_limit_program`): the program-array limits transport to `law c`
    since `readOff` pushes the array law forward to it and the observables are measurable (`cvP_of_toConst`). -/
theorem transformer_adam_limit : LimitStatement := by
  intro c hc
  refine ⟨fun t => ?_, fun {D} sel F K hF => ?_⟩
  · have h := (transformer_adam_limit_program hc (t + 1)).1 t (Nat.le_succ t)
    refine ⟨fun p o => ⟨_, cvP_of_toConst c (t + 1) (obs_f hc p o).1 (fun _ _ => rfl) (h.1 p o)⟩,
      fun l h' p q => ⟨_, cvP_of_toConst c (t + 1) (obs_sc hc l h' p q).1 (fun _ _ => rfl) (h.2.1 l h' p q)⟩,
      fun l h' p q => ⟨_, cvP_of_toConst c (t + 1) (obs_P hc l h' p q).1 (fun _ _ => rfl) (h.2.2.1 l h' p q)⟩,
      fun l p => ⟨_, cvP_of_toConst c (t + 1) (obs_msx hc l p).1 (fun _ _ => rfl) (h.2.2.2.1 l p)⟩,
      fun g p => ⟨_, cvP_of_toConst c (t + 1) (measurable_own hc g p) (fun _ _ => rfl)
        (h.2.2.2.2 le_rfl g p)⟩⟩
  · have hT : ∀ d, (sel d).2 ≤ univ.sup fun k => (sel k).2 := fun d =>
      Finset.le_sup (f := fun k => (sel k).2) (mem_univ d)
    exact ⟨_, cvP_of_toConst c (univ.sup fun k => (sel k).2) (measurable_fld hc sel hF.continuous) (fun _ _ => rfl)
      ((transformer_adam_limit_program hc _).2 sel hT F K hF)⟩

end TensorEngine.Programs.Transformer
