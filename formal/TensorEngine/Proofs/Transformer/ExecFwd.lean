/- The forward half of the executed identity (plan §4 T3): at any matrices W and vector parameters w that agree with the
   network's weights V (`Agree`), every forward row, moment and field of the AdamNet `tfNet c` read at width n is the
   `Net.lean` quantity (`fwdBlock` by rank order inside a block, `fwd` by induction on the stream). The generic
   `Net.reW_*` lemmas unfold a row expression read at width n. -/
import TensorEngine.Proofs.Transformer.Spec
import TensorEngine.Proofs.Transformer.Net

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

variable {Tag Mat Vec : Type} [Fintype Tag] {net : Net Tag Mat Vec} {n : ℕ} (W : Mat → Fin n → Fin n → ℝ)
  (w : Vec → Fin n → ℝ)

lemma reW_sum {k : ℕ} (es : Fin k → RE Tag Vec) (i : Fin n) :
    net.reW W w (.sum es) i = ∑ j, net.reW W w (es j) i := rfl

lemma reW_sum2 (e₁ e₂ : RE Tag Vec) (i : Fin n) :
    net.reW W w (.sum ![e₁, e₂]) i = net.reW W w e₁ i + net.reW W w e₂ i := by
  rw [reW_sum, Fin.sum_univ_two]
  rfl

lemma reW_sum3 (e₁ e₂ e₃ : RE Tag Vec) (i : Fin n) :
    net.reW W w (.sum ![e₁, e₂, e₃]) i = net.reW W w e₁ i + net.reW W w e₂ i + net.reW W w e₃ i := by
  rw [reW_sum, Fin.sum_univ_three]
  rfl

lemma reW_scl {k : ℕ} (σ : (Fin k → ℝ) → ℝ) (ms : Fin k → Tag) (e : RE Tag Vec) (i : Fin n) :
    net.reW W w (.scl σ ms e) i = σ (fun j => net.momW W w (ms j)) * net.reW W w e i := rfl

lemma reW_lip (g : ℝ → ℝ) (e : RE Tag Vec) (i : Fin n) : net.reW W w (.lip g e) i = g (net.reW W w e i) := rfl

lemma reW_bmul (g : ℝ → ℝ) (e e' : RE Tag Vec) (i : Fin n) :
    net.reW W w (.bmul g e e') i = g (net.reW W w e i) * net.reW W w e' i := rfl

lemma reW_vmul (v : Vec) (e : RE Tag Vec) (i : Fin n) : net.reW W w (.vmul v e) i = w v i * net.reW W w e i := rfl

lemma reW_vpar (v : Vec) (i : Fin n) : net.reW W w (.vpar v) i = w v i := rfl

lemma reW_cst (r : ℝ) (i : Fin n) : net.reW W w (.cst r) i = r := rfl

variable (hwf : net.WF) {a : Tag}
include hwf

lemma reW_row_row {e : RE Tag Vec} (h : net.ins a = .row e) (i : Fin n) :
    net.reW W w (.row a) i = net.reW W w e i :=
  rowVal_row hwf h _ _ _

lemma reW_row_fwd {k : Mat} {e : RE Tag Vec} (h : net.ins a = .fwd k e) :
    net.reW W w (.row a) = Ops.linear (1 / Real.sqrt n) (W k) (net.reW W w e) := by
  funext i
  show net.rowVal _ _ _ a = _
  rw [rowVal, h]
  show net.fbW W w a i = _
  rw [fbW, pass_fwd hwf W w h]

lemma reW_row_bwd {k : Mat} {e : RE Tag Vec} (h : net.ins a = .bwd k e) :
    net.reW W w (.row a) = Ops.linearT (1 / Real.sqrt n) (W k) (net.reW W w e) := by
  funext i
  show net.rowVal _ _ _ a = _
  rw [rowVal, h]
  show net.fbW W w a i = _
  rw [fbW, pass_bwd hwf W w h]

lemma momW_mom {e e' : RE Tag Vec} (h : net.ins a = .mom e e') :
    net.momW W w a = (∑ i, net.reW W w e i * net.reW W w e' i) / n := by
  rw [momW, pass_mom hwf W w h]

end TensorEngine.Programs.AdamNet.Net

namespace TensorEngine.Programs.Transformer

open AdamNet Ops

variable {c : Cfg} {n : ℕ}

/-- The width-n weights of the network with the IR's matrices W and vector parameters w. -/
def Weights.ofIR (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) : Weights c n :=
  ⟨fun i a => w (.emb a) i, W, fun l => w (.gA l), fun l => w (.gM l), w .gF, fun o => w (.rd o)⟩

namespace Weights

variable (V : Weights c n)

lemma x_zero : V.x 0 = fun p => linear 1 V.E (c.x p) := rfl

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

section Fwd

variable (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) (V : Weights c n)

local notation "ℛ" => Net.reW (tfNet c) W w
local notation "ℳ" => Net.momW (tfNet c) W w

lemma momW_ms {a b : Tag c.L c.H c.S c.O} (h : (tfNet c).ins a = .mom (.row b) (.row b))
    {x : Fin n → ℝ} (hx : ∀ i, ℛ (.row b) i = x i) : ℳ a = meanSquare n x := by
  rw [Net.momW_mom W w tfNet_wf h, meanSquare_eq]
  simp only [hx, sq]

lemma gnorm_eq {ms : Tag c.L c.H c.S c.O} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)} (γ : Vec c.L c.d c.O)
    {x : Fin n → ℝ} (hx : ∀ i, ℛ e i = x i) (hm : ℳ ms = meanSquare n x) (i : Fin n) :
    ℛ (gnorm c.εN γ ms e) i = rmsnormGain c.εN (w γ) x i := by
  show w γ i * (NormNet.sN c.εN (ℳ ms) * ℛ e i) = _
  rw [hm, hx, rmsnormGain_apply, NormNet.sN_of_nonneg _ (meanSquare_nonneg n x)]
  ring

lemma nrm_eq {ms : Tag c.L c.H c.S c.O} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    {x : Fin n → ℝ} (hx : ∀ i, ℛ e i = x i) (hm : ℳ ms = meanSquare n x) (i : Fin n) :
    ℛ (nrm c.εN ms e) i = rmsnorm c.εN x i := by
  show NormNet.sN c.εN (ℳ ms) * ℛ e i = _
  rw [hm, hx, rmsnorm_apply, NormNet.sN_of_nonneg _ (meanSquare_nonneg n x)]
  ring

lemma reW_fwd_eq {a : Tag c.L c.H c.S c.O} {k : Mat c.L c.H} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfNet c).ins a = .fwd k e) {x : Fin n → ℝ} (hx : ∀ i, ℛ e i = x i) (i : Fin n) :
    ℛ (.row a) i = linear (1 / Real.sqrt n) (W k) x i := by
  rw [Net.reW_row_fwd W w tfNet_wf h, funext hx]

lemma reW_bwd_eq {a : Tag c.L c.H c.S c.O} {k : Mat c.L c.H} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfNet c).ins a = .bwd k e) {x : Fin n → ℝ} (hx : ∀ i, ℛ e i = x i) (i : Fin n) :
    ℛ (.row a) i = linearT (1 / Real.sqrt n) (W k) x i := by
  rw [Net.reW_row_bwd W w tfNet_wf h, funext hx]

/-- The forward facts of block l: its rows and moments are the network's, given the stream x_l. -/
structure FwdBlock (l : Fin c.L) : Prop where
  a : ∀ p i, ℛ (.row (.a l p)) i = (V.fwd l).a p i
  q : ∀ h p i, ℛ (.row (.q l h p)) i = (V.fwd l).q h p i
  k : ∀ h p i, ℛ (.row (.k l h p)) i = (V.fwd l).k h p i
  v : ∀ h p i, ℛ (.row (.v l h p)) i = (V.fwd l).v h p i
  s : ∀ h p r, ℳ (.s l h p r) = (V.fwd l).sc h p r
  A : ∀ h p i, ℛ (.row (.A l h p)) i = (V.fwd l).A h p i
  y : ∀ p i, ℛ (.row (.y l p)) i = (V.fwd l).y p i
  msy : ∀ p, ℳ (.msy l p) = meanSquare n ((V.fwd l).y p)
  b : ∀ p i, ℛ (.row (.b l p)) i = (V.fwd l).b p i
  hid : ∀ p i, ℛ (.row (.hid l p)) i = (V.fwd l).hid p i
  x : ∀ p i, ℛ (.row (.x l.succ p)) i = V.x l.succ p i

/-- The forward facts of the network: the stream, the blocks, the final norm output and the readout moments. -/
structure Fwd : Prop where
  x : ∀ l p i, ℛ (.row (.x l p)) i = V.x l p i
  msx : ∀ l p, ℳ (.msx l p) = meanSquare n (V.x l p)
  block : ∀ l, FwdBlock W w V l
  z : ∀ p i, ℛ (.row (.z p)) i = V.z p i
  f : ∀ p o, ℳ (.f p o) = V.f p o

variable {W w V} (hV : Agree V W w)
include hV

lemma fwdBlock (l : Fin c.L) (hx : ∀ p i, ℛ (.row (.x l.castSucc p)) i = V.x l.castSucc p i) :
    FwdBlock W w V l := by
  have hwf := tfNet_wf (c := c)
  have hmx : ∀ p, ℳ (.msx l.castSucc p) = meanSquare n (V.x l.castSucc p) := fun p =>
    momW_ms W w rfl (hx p)
  have ha : ∀ p i, ℛ (.row (.a l p)) i = (V.fwd l).a p i := fun p i => by
    rw [Net.reW_row_row W w hwf rfl, Weights.fwd_a, hV.gA]
    exact gnorm_eq W w _ (hx p) (hmx p) i
  have hq : ∀ h p i, ℛ (.row (.q l h p)) i = (V.fwd l).q h p i := fun h p i => by
    rw [reW_fwd_eq W w rfl (ha p) i, Weights.fwd_q, hV.W]
  have hk : ∀ h p i, ℛ (.row (.k l h p)) i = (V.fwd l).k h p i := fun h p i => by
    rw [reW_fwd_eq W w rfl (ha p) i, Weights.fwd_k, hV.W]
  have hv : ∀ h p i, ℛ (.row (.v l h p)) i = (V.fwd l).v h p i := fun h p i => by
    rw [reW_fwd_eq W w rfl (ha p) i, Weights.fwd_v, hV.W]
  have hs : ∀ h p r, ℳ (.s l h p r) = (V.fwd l).sc h p r := fun h p r => by
    rw [Net.momW_mom W w hwf (show (tfNet c).ins (.s l h p r) = .mom (.row (.q l h p)) (.row (.k l h r)) from rfl),
      Weights.fwd_sc, contract_apply, div_eq_mul_one_div]
    simp only [hq, hk]
  have hA : ∀ h p i, ℛ (.row (.A l h p)) i = (V.fwd l).A h p i := fun h p i => by
    rw [Net.reW_row_row W w hwf rfl, Net.reW_sum, Weights.fwd_A, attendMap_apply]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Net.reW_scl, hv h r i, Weights.fwd_P]
    show causalSoftmaxRow p (fun j => ℳ (.s l h p j)) r * _ = causalSoftmaxRow p ((V.fwd l).sc h p) r * _
    simp only [hs]
  have hy : ∀ p i, ℛ (.row (.y l p)) i = (V.fwd l).y p i := fun p i => by
    rw [Net.reW_row_row W w hwf rfl, Net.reW_sum2, hx p i, Weights.fwd_y]
    show _ + c.res * ℛ (.sum fun h => .row (.o l h p)) i = _
    rw [Net.reW_sum]
    simp only [residualAdd]
    refine congrArg _ (congrArg _ (Finset.sum_congr rfl fun h _ => ?_))
    rw [reW_fwd_eq W w rfl (hA h p) i, hV.W]
  have hmy : ∀ p, ℳ (.msy l p) = meanSquare n ((V.fwd l).y p) := fun p => momW_ms W w rfl (hy p)
  have hb : ∀ p i, ℛ (.row (.b l p)) i = (V.fwd l).b p i := fun p i => by
    rw [Net.reW_row_row W w hwf rfl, Weights.fwd_b, hV.gM]
    exact gnorm_eq W w _ (hy p) (hmy p) i
  have hh : ∀ p i, ℛ (.row (.hid l p)) i = (V.fwd l).hid p i := fun p i => by
    rw [reW_fwd_eq W w rfl (hb p) i, Weights.fwd_hid, hV.W]
  refine ⟨ha, hq, hk, hv, hs, hA, hy, hmy, hb, hh, fun p i => ?_⟩
  rw [Net.reW_row_row W w hwf rfl, Net.reW_sum2, hy p i, Weights.x_succ, Weights.fwd_out]
  show _ + c.res * ℛ (.row (.dn l p)) i = _
  rw [reW_fwd_eq W w rfl (x := fun j => c.act ((V.fwd l).hid p j)) (fun j => by
    show c.act (ℛ (.row (.hid l p)) j) = _
    rw [hh p j]) i, hV.W]
  rfl

theorem fwd : Fwd W w V := by
  have hwf := tfNet_wf (c := c)
  have hx : ∀ (l : Fin (c.L + 1)) p i, ℛ (.row (.x l p)) i = V.x l p i := by
    intro l
    induction l using Fin.induction with
    | zero =>
        intro p i
        rw [Net.reW_row_row W w hwf rfl, Net.reW_sum]
        show _ = linear 1 V.E (c.x p) i
        rw [linear_apply, mul_one]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [hV.E, mul_comm]
        rfl
    | succ l ih => exact (fwdBlock hV l ih).x
  have hmx : ∀ l p, ℳ (.msx l p) = meanSquare n (V.x l p) := fun l p => momW_ms W w rfl (hx l p)
  have hz : ∀ p i, ℛ (.row (.z p)) i = V.z p i := fun p i => by
    rw [Net.reW_row_row W w hwf rfl, Weights.z, hV.gF]
    exact gnorm_eq W w _ (hx _ p) (hmx _ p) i
  refine ⟨hx, hmx, fun l => fwdBlock hV l (hx _), hz, fun p o => ?_⟩
  rw [Net.momW_mom W w hwf (show (tfNet c).ins (.f p o) = .mom (.vpar (.rd o)) (.row (.z p)) from rfl), Weights.f,
    linear_apply, div_eq_mul_one_div]
  simp only [hz, hV.R]
  rfl

end Fwd

end TensorEngine.Programs.Transformer
