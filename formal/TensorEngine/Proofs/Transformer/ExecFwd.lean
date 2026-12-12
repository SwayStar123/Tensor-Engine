/- The forward half of the executed identity (`ExecEq.lean`): at any matrices W and vector parameters w that agree
   with the network's weights V (`Agree`), every forward row, moment and field of the generated AdamNet `(tfF c).net`
   read at width n is the `Net.lean` quantity (`fwdBlock` by rank order inside a block, `fwd` by induction on the
   stream). -/
import TensorEngine.Proofs.AdamNet.FwdGrad
import TensorEngine.Proofs.Transformer.Net

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet Ops

variable {c : Cfg} {n : ℕ}

namespace Weights

variable (V : Weights c n)

lemma x_succ (l : Fin c.L) : V.x l.succ = (V.fwd l).out := rfl

lemma fwd_a (l : Fin c.L) (p : Fin c.S) : (V.fwd l).a p = rmsnormGain c.εN (V.gA l) (V.x l.castSucc p) := rfl

lemma fwd_q (l : Fin c.L) (h : Fin c.H) (p : Fin c.S) :
    (V.fwd l).q h p = linear (1 / Real.sqrt n) (V.W (.q l h)) ((V.fwd l).a p) := rfl

lemma fwd_k (l : Fin c.L) (h : Fin c.H) (p : Fin c.S) :
    (V.fwd l).k h p = linear (1 / Real.sqrt n) (V.W (.k l h)) ((V.fwd l).a p) := rfl

lemma fwd_v (l : Fin c.L) (h : Fin c.H) (p : Fin c.S) :
    (V.fwd l).v h p = linear (1 / Real.sqrt n) (V.W (.v l h)) ((V.fwd l).a p) := rfl

lemma fwd_sc (l : Fin c.L) (h : Fin c.H) :
    (V.fwd l).sc h = contract (1 / (n : ℝ)) ((V.fwd l).q h) ((V.fwd l).k h) := rfl

lemma fwd_P (l : Fin c.L) (h : Fin c.H) : (V.fwd l).P h = causalSoftmax ((V.fwd l).sc h) := rfl

lemma fwd_A (l : Fin c.L) (h : Fin c.H) : (V.fwd l).A h = attendMap ((V.fwd l).P h) ((V.fwd l).v h) := rfl

lemma fwd_y (l : Fin c.L) (p : Fin c.S) (i : Fin n) : (V.fwd l).y p i =
    residualAdd (V.x l.castSucc p i) (∑ h, linear (1 / Real.sqrt n) (V.W (.o l h)) ((V.fwd l).A h p) i) c.res := rfl

lemma fwd_b (l : Fin c.L) (p : Fin c.S) : (V.fwd l).b p = rmsnormGain c.εN (V.gM l) ((V.fwd l).y p) := rfl

lemma fwd_hid (l : Fin c.L) (p : Fin c.S) :
    (V.fwd l).hid p = linear (1 / Real.sqrt n) (V.W (.up l)) ((V.fwd l).b p) := rfl

lemma fwd_out (l : Fin c.L) (p : Fin c.S) (i : Fin n) : (V.fwd l).out p i = residualAdd ((V.fwd l).y p i)
    (linear (1 / Real.sqrt n) (V.W (.down l)) (fun j => c.act ((V.fwd l).hid p j)) i) c.res := rfl

end Weights


/-- V is the network with the IR's matrices W and vector parameters w. -/
structure Agree (V : Weights c n) (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) :
    Prop where
  E : ∀ i a, V.E i a = w (.emb a) i
  W : V.W = W
  gA : ∀ l, V.gA l = w (.gA l)
  gM : ∀ l, V.gM l = w (.gM l)
  gF : V.gF = w .gF
  R : ∀ o, V.R o = w (.rd o)

lemma agree_ofIR (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) :
    Agree (Weights.ofIR W w) W w :=
  ⟨fun _ _ => rfl, rfl, fun _ => rfl, fun _ => rfl, rfl, fun _ => rfl⟩

lemma Agree.vec {V : Weights c n} {W : Mat c.L c.H → Fin n → Fin n → ℝ} {w : Vec c.L c.d c.O → Fin n → ℝ}
    (hV : Agree V W w) : V.vec = w := by
  funext v i
  cases v with
  | emb a => exact hV.E i a
  | rd o => exact congrFun (hV.R o) i
  | gA l => exact congrFun (hV.gA l) i
  | gM l => exact congrFun (hV.gM l) i
  | gF => exact congrFun hV.gF i

section Fwd

variable (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) (V : Weights c n)

local notation "φ" => FNet.fw (tfF c)
local notation "ℛ" => Net.reW (FNet.net (tfF c)) W w
local notation "ℳ" => Net.momW (FNet.net (tfF c)) W w

lemma momW_ms {a b : FTag c.L c.H c.S c.O} (h : (tfF c).net.ins (φ a) = .mom (.row (φ b)) (.row (φ b)))
    {x : Fin n → ℝ} (hx : ∀ i, ℛ (.row (φ b)) i = x i) : ℳ (φ a) = meanSquare n x := by
  rw [Net.momW_mom W w (FNet.net_wf tfF_wf) h, meanSquare_eq]
  simp only [hx, sq]

lemma gnorm_eq {ms : (tfF c).GTag} {e : RE (tfF c).GTag (Vec c.L c.d c.O)} (γ : Vec c.L c.d c.O)
    {x : Fin n → ℝ} (hx : ∀ i, ℛ e i = x i) (hm : ℳ ms = meanSquare n x) (i : Fin n) :
    ℛ (gnorm c.εN γ ms e) i = rmsnormGain c.εN (w γ) x i := by
  show w γ i * (NormNet.sN c.εN (ℳ ms) * ℛ e i) = _
  rw [hm, hx, rmsnormGain_apply, NormNet.sN_of_nonneg _ (meanSquare_nonneg n x)]
  ring

lemma nrm_eq {ms : (tfF c).GTag} {e : RE (tfF c).GTag (Vec c.L c.d c.O)}
    {x : Fin n → ℝ} (hx : ∀ i, ℛ e i = x i) (hm : ℳ ms = meanSquare n x) (i : Fin n) :
    ℛ (nrm c.εN ms e) i = rmsnorm c.εN x i := by
  show NormNet.sN c.εN (ℳ ms) * ℛ e i = _
  rw [hm, hx, rmsnorm_apply, NormNet.sN_of_nonneg _ (meanSquare_nonneg n x)]
  ring

lemma reW_fwd_eq {a : FTag c.L c.H c.S c.O} {k : Mat c.L c.H} {e : RE (tfF c).GTag (Vec c.L c.d c.O)}
    (h : (tfF c).net.ins (φ a) = .fwd k e) {x : Fin n → ℝ} (hx : ∀ i, ℛ e i = x i) (i : Fin n) :
    ℛ (.row (φ a)) i = linear (1 / Real.sqrt n) (W k) x i := by
  rw [Net.reW_row_fwd W w (FNet.net_wf tfF_wf) h, funext hx]

/-- The forward facts of block l: its rows and moments are the network's, given the stream x_l. -/
structure FwdBlock (l : Fin c.L) : Prop where
  a : ∀ p i, ℛ (.row (φ (.a l p))) i = (V.fwd l).a p i
  q : ∀ h p i, ℛ (.row (φ (.q l h p))) i = (V.fwd l).q h p i
  k : ∀ h p i, ℛ (.row (φ (.k l h p))) i = (V.fwd l).k h p i
  v : ∀ h p i, ℛ (.row (φ (.v l h p))) i = (V.fwd l).v h p i
  s : ∀ h p r, ℳ (φ (.s l h p r)) = (V.fwd l).sc h p r
  A : ∀ h p i, ℛ (.row (φ (.A l h p))) i = (V.fwd l).A h p i
  y : ∀ p i, ℛ (.row (φ (.y l p))) i = (V.fwd l).y p i
  msy : ∀ p, ℳ (φ (.msy l p)) = meanSquare n ((V.fwd l).y p)
  b : ∀ p i, ℛ (.row (φ (.b l p))) i = (V.fwd l).b p i
  hid : ∀ p i, ℛ (.row (φ (.hid l p))) i = (V.fwd l).hid p i
  x : ∀ p i, ℛ (.row (φ (.x l.succ p))) i = V.x l.succ p i

/-- The forward facts of the network: the stream, the blocks, the final norm output and the readout moments. -/
structure Fwd : Prop where
  x : ∀ l p i, ℛ (.row (φ (.x l p))) i = V.x l p i
  msx : ∀ l p, ℳ (φ (.msx l p)) = meanSquare n (V.x l p)
  block : ∀ l, FwdBlock W w V l
  z : ∀ p i, ℛ (.row (φ (.z p))) i = V.z p i
  f : ∀ p o, ℳ (φ (.f p o)) = V.f p o

variable {W w V} (hV : Agree V W w)
include hV

lemma fwdBlock (l : Fin c.L) (hx : ∀ p i, ℛ (.row (φ (.x l.castSucc p))) i = V.x l.castSucc p i) :
    FwdBlock W w V l := by
  have hwf := FNet.net_wf (tfF_wf (c := c))
  have hmx : ∀ p, ℳ (φ (.msx l.castSucc p)) = meanSquare n (V.x l.castSucc p) := fun p =>
    momW_ms W w rfl (hx p)
  have ha : ∀ p i, ℛ (.row (φ (.a l p))) i = (V.fwd l).a p i := fun p i => by
    rw [Net.reW_row_row W w hwf (FNet.ins_fw_row rfl), Weights.fwd_a, hV.gA]
    exact gnorm_eq W w _ (hx p) (hmx p) i
  have hq : ∀ h p i, ℛ (.row (φ (.q l h p))) i = (V.fwd l).q h p i := fun h p i => by
    rw [reW_fwd_eq W w rfl (ha p) i, Weights.fwd_q, hV.W]
  have hk : ∀ h p i, ℛ (.row (φ (.k l h p))) i = (V.fwd l).k h p i := fun h p i => by
    rw [reW_fwd_eq W w rfl (ha p) i, Weights.fwd_k, hV.W]
  have hv : ∀ h p i, ℛ (.row (φ (.v l h p))) i = (V.fwd l).v h p i := fun h p i => by
    rw [reW_fwd_eq W w rfl (ha p) i, Weights.fwd_v, hV.W]
  have hs : ∀ h p r, ℳ (φ (.s l h p r)) = (V.fwd l).sc h p r := fun h p r => by
    rw [Net.momW_mom W w hwf (show (tfF c).net.ins (φ (.s l h p r)) =
        .mom (.row (φ (.q l h p))) (.row (φ (.k l h r))) from rfl),
      Weights.fwd_sc, contract_apply, div_eq_mul_one_div]
    simp only [hq, hk]
  have hA : ∀ h p i, ℛ (.row (φ (.A l h p))) i = (V.fwd l).A h p i := fun h p i => by
    rw [Net.reW_row_row W w hwf (FNet.ins_fw_row rfl)]
    simp only [FE.toRE]
    rw [Net.reW_sum, Weights.fwd_A, attendMap_apply]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Net.reW_scl, hv h r i, Weights.fwd_P]
    show causalSoftmaxRow p (fun j => ℳ (φ (.s l h p j))) r * _ = causalSoftmaxRow p ((V.fwd l).sc h p) r * _
    simp only [hs]
  have hy : ∀ p i, ℛ (.row (φ (.y l p))) i = (V.fwd l).y p i := fun p i => by
    rw [Net.reW_row_row W w hwf (FNet.ins_fw_row rfl)]
    rw [FE.toRE_sum_vec2]
    simp only [FE.toRE, fsmul]
    rw [Net.reW_sum2, hx p i, Weights.fwd_y]
    show _ + c.res * ℛ (.sum fun h => .row (φ (.o l h p))) i = _
    rw [Net.reW_sum]
    simp only [residualAdd]
    refine congrArg _ (congrArg _ (Finset.sum_congr rfl fun h _ => ?_))
    rw [reW_fwd_eq W w rfl (hA h p) i, hV.W]
  have hmy : ∀ p, ℳ (φ (.msy l p)) = meanSquare n ((V.fwd l).y p) := fun p => momW_ms W w rfl (hy p)
  have hb : ∀ p i, ℛ (.row (φ (.b l p))) i = (V.fwd l).b p i := fun p i => by
    rw [Net.reW_row_row W w hwf (FNet.ins_fw_row rfl), Weights.fwd_b, hV.gM]
    exact gnorm_eq W w _ (hy p) (hmy p) i
  have hh : ∀ p i, ℛ (.row (φ (.hid l p))) i = (V.fwd l).hid p i := fun p i => by
    rw [reW_fwd_eq W w rfl (hb p) i, Weights.fwd_hid, hV.W]
  refine ⟨ha, hq, hk, hv, hs, hA, hy, hmy, hb, hh, fun p i => ?_⟩
  rw [Net.reW_row_row W w hwf (FNet.ins_fw_row rfl)]
  rw [FE.toRE_sum_vec2]
  simp only [FE.toRE, fsmul]
  rw [Net.reW_sum2, hy p i, Weights.x_succ, Weights.fwd_out]
  show _ + c.res * ℛ (.row (φ (.dn l p))) i = _
  rw [reW_fwd_eq W w rfl (x := fun j => c.act ((V.fwd l).hid p j)) (fun j => by
    show c.act (ℛ (.row (φ (.hid l p))) j) = _
    rw [hh p j]) i, hV.W]
  rfl

theorem fwd : Fwd W w V := by
  have hwf := FNet.net_wf (tfF_wf (c := c))
  have hx : ∀ (l : Fin (c.L + 1)) p i, ℛ (.row (φ (.x l p))) i = V.x l p i := by
    intro l
    induction l using Fin.induction with
    | zero =>
        intro p i
        rw [Net.reW_row_row W w hwf (FNet.ins_fw_row rfl)]
        simp only [FE.toRE, fsmul]
        rw [Net.reW_sum]
        show _ = linear 1 V.E (c.x p) i
        rw [linear_apply, mul_one]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [hV.E, mul_comm]
        rfl
    | succ l ih => exact (fwdBlock hV l ih).x
  have hmx : ∀ l p, ℳ (φ (.msx l p)) = meanSquare n (V.x l p) := fun l p => momW_ms W w rfl (hx l p)
  have hz : ∀ p i, ℛ (.row (φ (.z p))) i = V.z p i := fun p i => by
    rw [Net.reW_row_row W w hwf (FNet.ins_fw_row rfl), Weights.z, hV.gF]
    exact gnorm_eq W w _ (hx _ p) (hmx _ p) i
  refine ⟨hx, hmx, fun l => fwdBlock hV l (hx _), hz, fun p o => ?_⟩
  rw [Net.momW_mom W w hwf
    (show (tfF c).net.ins (φ (.f p o)) = .mom (.vpar (.rd o)) (.row (φ (.z p))) from rfl), Weights.f,
    linear_apply, div_eq_mul_one_div]
  simp only [hz, hV.R]
  rfl

end Fwd

end TensorEngine.Programs.Transformer
