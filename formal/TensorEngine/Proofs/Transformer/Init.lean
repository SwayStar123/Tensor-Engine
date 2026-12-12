/- The transformer's frozen limit at zero lr, on the generated network `(tfF c).net`: which step-0 rows read the
   readout, and the loss gradient's correlation with a readout row (the backward signal).

   The adjoint rows `ad a` of the rows that no other row reads (`FTag.Free`: a, b, A) are sums of transposed uses,
   and every other step-0 row (forward rows, transposed uses, pair moments, moment adjoints) is independent of R's
   free init (`integral_rd_mul_row0`, from `AdamNet.FNet.reR0_indep_fw`: a transposed use's limit G-var reads its own
   matrix's coordinates and forward directions). The remaining adjoint rows (`FTag.Back`) are the rows `GBack`.
   Hence the stream adjoint at every layer correlates with R_o exactly as at the top:
   E[ξ_(R_o) ad x_lp] = sN(ms_Lp) ℓ'_p(f_p)_o (`integral_rd_mul_dx`), and the limit outputs vanish (`fStar_zero`). -/
import TensorEngine.Proofs.AdamNet.Close
import TensorEngine.Proofs.AdamNet.Support
import TensorEngine.Proofs.AdamNet.FwdTags
import TensorEngine.Proofs.Transformer.Fwd

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX
open Limits (PseudoLipschitz)

variable {L H S O : ℕ}

namespace FTag

/-- The adjoint rows that read the readout: the loss gradient rows. -/
def Back : FTag L H S O → Prop
  | .z _ | .x _ _ | .y _ _ | .hid _ _ | .v _ _ _ | .q _ _ _ | .k _ _ _ | .dn _ _ | .o _ _ _ => True
  | _ => False

/-- The rows only forward uses read: their adjoints are sums of transposed uses. -/
def Free : FTag L H S O → Prop
  | .a _ _ | .b _ _ | .A _ _ _ => True
  | _ => False

end FTag

variable (c : Cfg)

/-- The tags whose step-0 rows read the readout. -/
def GBack : (tfF c).GTag → Prop
  | .inl (.ad a) => a.Back
  | _ => False

lemma last_ne_castSucc {L : ℕ} (l : Fin L) : Fin.last L ≠ l.castSucc := (Fin.castSucc_lt_last l).ne'

/-- The step-0 adjoint of a row: the pushes of every instruction's cotangents to it. -/
local macro "adj_simp" : tactic => `(tactic| simp [FNet.cots, tfF_ins_eq, tfFins, fgnorm, fnrm, fsmul, FE.vjpRow,
  Function.comp_def, RE.map, FE.toRE, ite_and, Finset.sum_add_distrib, Net.reR_cst, Net.reR_sum, Net.reR_scl,
  Net.reR_ite, Net.reR_vmul, Net.reR_bmul, Net.reR_lip, Net.reR_vpar, last_ne_castSucc])

local macro "ins_tac" : tactic => `(tactic| (
  simp [tfF, tfFins, FE.NoVpar, FE.Reads, fgnorm, fnrm, fsmul, FTag.Free, FTag.Back, Fin.forall_fin_succ] at *))

variable {c}

lemma noRd (o : Fin c.O) {a : FTag c.L c.H c.S c.O} {e : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfF c).ins a = .row e ∨ ∃ k, (tfF c).ins a = .fwd k e) : e.NoVpar (.rd o) := by
  cases a
  case x l p => cases l using Fin.cases <;> rcases h with h | ⟨k, h⟩ <;> simp [tfF, tfFins] at h <;>
    (try obtain ⟨-, rfl⟩ := h) <;> ins_tac
  all_goals rcases h with h | ⟨k, h⟩ <;> simp [tfF, tfFins] at h <;>
    (try obtain ⟨-, rfl⟩ := h) <;> ins_tac

lemma reads_free {a : FTag c.L c.H c.S c.O} (ha : a.Free) (b : FTag c.L c.H c.S c.O) :
    (∀ e, (tfF c).ins b = .row e → e.Reads (· ≠ a)) ∧
      ∀ e e', (tfF c).ins b = .mom e e' → e.Reads (· ≠ a) ∧ e'.Reads (· ≠ a) := by
  cases a <;> try exact ha.elim
  all_goals
    cases b
    case x l p => cases l using Fin.cases <;> refine ⟨fun e h => ?_, fun e e' h => ?_⟩ <;> simp [tfF, tfFins] at h <;>
      (try obtain ⟨rfl, rfl⟩ := h) <;> ins_tac
    all_goals refine ⟨fun e h => ?_, fun e e' h => ?_⟩ <;> simp [tfF, tfFins] at h <;>
      (try obtain ⟨rfl, rfl⟩ := h) <;> ins_tac

/-- Every group has lr 0. -/
lemma zeroLr (hz : ∀ g, c.lr g = 0) : (tfF c).net.ZeroLr := ⟨fun _ => hz _, fun _ => hz _⟩

lemma free_of {a : FTag c.L c.H c.S c.O} (hb : ¬ a.Back) (hm : ∀ e e', (tfF c).ins a ≠ .mom e e') : a.Free := by
  cases a <;> first | trivial | exact (hb trivial).elim | exact (hm _ _ rfl).elim

/-- The rows outside `GBack` read rows outside `GBack` and no readout. -/
lemma rowClosed (o : Fin c.O) : (tfF c).net.RowClosed (fun b => ¬ GBack c b) (· ≠ .rd o) := by
  intro b e hb he
  rcases FNet.ins_row_eq he with ⟨a, e₀, rfl, h, rfl⟩ | ⟨a, rfl, hm, rfl⟩ | ⟨a, rfl, rfl⟩
  · exact ⟨FE.toRE_reads_all _ (fun _ => id) e₀, FE.toRE_readsV _ (noRd o (Or.inl h))⟩
  · have := free_of hb hm
    exact FNet.adRow_closed (fun _ => id) (fun _ => id) a (fun b _ h => (reads_free this b).1 _ h)
      (fun b _ _ h => (reads_free this b).2 _ _ h) (fun _ _ _ h => noRd o (Or.inr ⟨_, h⟩))
  · exact ⟨trivial, trivial⟩

/-! ### The frozen limit rows at step 0 -/

/-- Row expressions of the generated network. -/
abbrev GRE (c : Cfg) : Type := RE (tfF c).GTag (Vec c.L c.d c.O)

variable (c) (T : ℕ)

/-- The step-0 limit row of e at the Gaussian row ξ. -/
abbrev row0 (e : GRE c) (ξ : Fin ((tfF c).net.K T) → ℝ) : ℝ :=
  (tfF c).net.reR ((tfF c).net.uStar T ((tfF c).net.Ostar T) ξ) ((tfF c).net.zStar T ((tfF c).net.Ostar T) ξ) 0 e

/-- The Gaussian coordinate of a free vector init. -/
abbrev xiV (v : Vec c.L c.d c.O) (ξ : Fin ((tfF c).net.K T) → ℝ) : ℝ :=
  ξ ⟨(tfF c).net.vslot v, Net.vslot_lt_K T v⟩

/-- The limit moment of instruction b. -/
abbrev ms0 (b : (tfF c).GTag) : ℝ := (tfF c).net.mStar T ((tfF c).net.Ostar T) ((tfF c).net.slot b 0)

variable {c} (hc : Reg c) (hz : ∀ g, c.lr g = 0)
include hc hz

omit hz in
/-- A step-0 limit row is pseudo-Lipschitz in ξ. -/
lemma pl_row0 {e : GRE c} (hre : e.Reg (tfF c).net.Bdd) : ∃ L p, PseudoLipschitz (row0 c T e) L p :=
  Net.pl_reR0 (tfF_netReg hc) (Net.outerPL_star T (tfF_netReg hc)) hre

omit hc in
/-- A step-0 row outside `GBack` that reads no readout row does not move with a readout row's init ξ_(R_o) (zero
    lr). -/
lemma row0_update_rd (o : Fin c.O) {e : GRE c} (he : e.Reads fun b => ¬ GBack c b) (heV : e.ReadsV (· ≠ .rd o))
    (ξ : Fin ((tfF c).net.K T) → ℝ) (x : ℝ) :
    row0 c T e (Function.update ξ ⟨(tfF c).net.vslot (.rd o), Net.vslot_lt_K T _⟩ x) = row0 c T e ξ :=
  FNet.reR0_indep_fw (zeroLr hz) (.rd o) (rowClosed o) (fun _ => id)
    (fun _ _ _ h => noRd o (Or.inr ⟨_, h⟩)) he heV fun j hj => by
      rw [Function.update_of_ne (fun h => hj (congrArg Fin.val h))]

/-- **A step-0 row outside `GBack` is uncorrelated with a readout row's init.** -/
theorem integral_rd_mul_row0 (o : Fin c.O) {e : GRE c} (he : e.Reads fun b => ¬ GBack c b)
    (heV : e.ReadsV (· ≠ .rd o)) (hre : e.Reg (tfF c).net.Bdd) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T e ξ ∂(stdPi ((tfF c).net.K T)) = 0 := by
  obtain ⟨L, p, hpl⟩ := pl_row0 T hc hre
  exact integral_coord_mul_eq_zero _ hpl fun ξ x => row0_update_rd T hz o he heV ξ x

omit hz in
lemma integrable_xi_mul_row0 (v : Vec c.L c.d c.O) {e : GRE c} (hre : e.Reg (tfF c).net.Bdd) :
    Integrable (fun ξ => xiV c T v ξ * row0 c T e ξ) (stdPi ((tfF c).net.K T)) := by
  obtain ⟨L, p, hpl⟩ := pl_row0 T hc hre
  exact integrable_coord_mul_pl _ hpl

omit hz in
lemma integrable_xi_mul_row (v : Vec c.L c.d c.O) (b : (tfF c).GTag) :
    Integrable (fun ξ => xiV c T v ξ * row0 c T (.row b) ξ) (stdPi ((tfF c).net.K T)) :=
  integrable_xi_mul_row0 T hc v (e := .row b) trivial

/-! ### The adjoint rows at step 0 -/

omit hc hz in
lemma vpar0_free {v : Vec c.L c.d c.O} (hv : (tfF c).vinit v = none) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    (tfF c).net.vparR ((tfF c).net.uStar T ((tfF c).net.Ostar T) ξ) ((tfF c).net.zStar T ((tfF c).net.Ostar T) ξ) v 0
      = xiV c T v ξ := by
  rw [Net.vparR_zero]
  unfold Net.initR
  rw [show (tfF c).net.vinit v = none from hv]
  exact Net.uStar_vslot v ξ

omit hc hz in
lemma vpar0_gain {v : Vec c.L c.d c.O} (hv : (tfF c).vinit v = some 1) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    (tfF c).net.vparR ((tfF c).net.uStar T ((tfF c).net.Ostar T) ξ) ((tfF c).net.zStar T ((tfF c).net.Ostar T) ξ) v 0
      = 1 := by
  rw [Net.vparR_zero]
  unfold Net.initR
  rw [show (tfF c).net.vinit v = some 1 from hv]

omit hc hz in
lemma ne_mom {a : FTag c.L c.H c.S c.O} (h : a.Back ∨ a.Free) (e e' : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)) :
    (tfF c).ins a ≠ .mom e e' := by
  cases a
  case x l p => cases l using Fin.cases <;> simp [tfF_ins_eq, tfFins]
  all_goals simp_all [tfF_ins_eq, tfFins, FTag.Back, FTag.Free]

omit hc hz in
/-- n ∂L/∂z_p = Σ_o (adjoint of f_po) R_o. -/
lemma row0_ad_z (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.z p)))) ξ = ∑ o, ms0 c T (.inl (.ad (.f p o))) * xiV c T (.rd o) ξ := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .z p) (Or.inl trivial)), FTag.sum_univ_succ]
  adj_simp
  exact sum_congr rfl fun o _ => by rw [Net.momR_zStar (FNet.ins_ad_mom (F := tfF c) (a := .f p o) rfl), vpar0_free T rfl]

omit hz in
/-- **The limit adjoint of an output is the loss partial**: ms(ad f_po) = ℓ_p'(f_p)_o. -/
lemma ms0_ad_f (p : Fin c.S) (o : Fin c.O) :
    ms0 c T (.inl (.ad (.f p o))) = c.dl p (fun o' => ms0 c T ((tfF c).fw (.f p o'))) o := by
  have hr : ∀ b : FTag c.L c.H c.S c.O, ((tfF c).ins b).Reads (· ≠ FTag.f p o) := fun b => by
    cases b
    case x l p => cases l using Fin.cases <;> simp [tfF_ins_eq, tfFins, FIns.Reads, FE.Reads, fsmul]
    all_goals simp [tfF_ins_eq, tfFins, FIns.Reads, FE.Reads, fgnorm, fnrm, fsmul]
  rw [ms0, FNet.mStar_ad (tfF_netReg hc) tfF_wf T (e := .vpar (.rd o)) (e' := .row (.z p)) rfl
    (FNet.term_b_ne hr) fun _ => ⟨_, _, rfl⟩]
  change ∑ q : Fin (c.S * c.O), (if FTag.f ((lossIdx c).symm q).1 ((lossIdx c).symm q).2 = FTag.f p o then
    c.dl ((lossIdx c).symm q).1 (fun o' => ms0 c T ((tfF c).fw (FTag.f ((lossIdx c).symm
      (lossIdx c (((lossIdx c).symm q).1, o'))).1 ((lossIdx c).symm (lossIdx c (((lossIdx c).symm q).1, o'))).2)))
      ((lossIdx c).symm q).2 else 0) = _
  refine (Equiv.sum_comp (lossIdx c) _).symm.trans ?_
  simp [Fintype.sum_prod_type, ite_and]

omit hc hz in
lemma row0_ad_xL (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.x (Fin.last c.L) p)))) ξ =
      NormNet.sN c.εN (ms0 c T ((tfF c).fw (.msx (Fin.last c.L) p))) * row0 c T (.row (.inl (.ad (.z p)))) ξ +
        2 * ms0 c T (.inl (.ad (.msx (Fin.last c.L) p))) * row0 c T (.row ((tfF c).fw (.x (Fin.last c.L) p))) ξ := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .x (Fin.last c.L) p) (Or.inl trivial))]
  rw [FTag.sum_univ_succ]
  adj_simp
  rw [Net.momR_zStar (FNet.ins_ad_mom (F := tfF c) (a := .msx (Fin.last c.L) p) rfl),
    Net.momR_zStar (FNet.ins_fw_mom (F := tfF c) (a := .msx (Fin.last c.L) p) rfl), vpar0_gain T (v := .gF) rfl]
  ring

omit hc hz in
lemma row0_ad_xs (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.x l.castSucc p)))) ξ = row0 c T (.row (.inl (.ad (.y l p)))) ξ +
      (NormNet.sN c.εN (ms0 c T ((tfF c).fw (.msx l.castSucc p))) * row0 c T (.row (.inl (.ad (.a l p)))) ξ +
        2 * ms0 c T (.inl (.ad (.msx l.castSucc p))) * row0 c T (.row ((tfF c).fw (.x l.castSucc p))) ξ) := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .x l.castSucc p) (Or.inl trivial))]
  rw [FTag.sum_univ_succ]
  adj_simp
  rw [Net.momR_zStar (FNet.ins_ad_mom (F := tfF c) (a := .msx l.castSucc p) rfl),
    Net.momR_zStar (FNet.ins_fw_mom (F := tfF c) (a := .msx l.castSucc p) rfl), vpar0_gain T (v := .gA l) rfl]
  ring

omit hc hz in
lemma row0_ad_y (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.y l p)))) ξ = row0 c T (.row (.inl (.ad (.x l.succ p)))) ξ +
      (NormNet.sN c.εN (ms0 c T ((tfF c).fw (.msy l p))) * row0 c T (.row (.inl (.ad (.b l p)))) ξ +
        2 * ms0 c T (.inl (.ad (.msy l p))) * row0 c T (.row ((tfF c).fw (.y l p))) ξ) := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .y l p) (Or.inl trivial))]
  rw [FTag.sum_univ_succ]
  adj_simp
  rw [Net.momR_zStar (FNet.ins_ad_mom (F := tfF c) (a := .msy l p) rfl),
    Net.momR_zStar (FNet.ins_fw_mom (F := tfF c) (a := .msy l p) rfl), vpar0_gain T (v := .gM l) rfl]
  ring

omit hc hz in
lemma row0_ad_o (l : Fin c.L) (h : Fin c.H) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.o l h p)))) ξ = c.res * row0 c T (.row (.inl (.ad (.y l p)))) ξ := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .o l h p) (Or.inl trivial))]
  rw [FTag.sum_univ_succ]
  adj_simp

omit hc hz in
lemma row0_ad_dn (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.dn l p)))) ξ = c.res * row0 c T (.row (.inl (.ad (.x l.succ p)))) ξ := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .dn l p) (Or.inl trivial))]
  rw [FTag.sum_univ_succ]
  adj_simp

/-! ### The stream adjoint's correlation with a readout row -/

lemma integral_rd_mul_aux (o : Fin c.O) (e f g : (tfF c).GTag) (hf : ¬ GBack c f) (hg : ¬ GBack c g) (a b : ℝ) :
    ∫ ξ, xiV c T (.rd o) ξ * (row0 c T (.row e) ξ + (a * row0 c T (.row f) ξ + b * row0 c T (.row g) ξ))
        ∂(stdPi ((tfF c).net.K T)) = ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row e) ξ ∂(stdPi ((tfF c).net.K T)) := by
  have h0 := integral_rd_mul_row0 T hc hz o (e := .row f) hf trivial trivial
  have h1 := integral_rd_mul_row0 T hc hz o (e := .row g) hg trivial trivial
  have ie := integrable_xi_mul_row T hc (.rd o) e
  have if' := (integrable_xi_mul_row T hc (.rd o) f).const_mul a
  have ig := (integrable_xi_mul_row T hc (.rd o) g).const_mul b
  have ifg : Integrable (fun ξ => a * (xiV c T (.rd o) ξ * row0 c T (.row f) ξ)
      + b * (xiV c T (.rd o) ξ * row0 c T (.row g) ξ)) (stdPi ((tfF c).net.K T)) := if'.add ig
  have : ∀ ξ, xiV c T (.rd o) ξ * (row0 c T (.row e) ξ + (a * row0 c T (.row f) ξ + b * row0 c T (.row g) ξ)) =
      xiV c T (.rd o) ξ * row0 c T (.row e) ξ + (a * (xiV c T (.rd o) ξ * row0 c T (.row f) ξ)
        + b * (xiV c T (.rd o) ξ * row0 c T (.row g) ξ)) := fun ξ => by ring
  simp_rw [this]
  rw [integral_add ie ifg, integral_add if' ig, integral_const_mul, integral_const_mul, h0, h1]
  ring

/-- The residual-branch adjoint dy correlates with R_o as the stream adjoint above it. -/
lemma integral_rd_mul_dy_step (o : Fin c.O) (l : Fin c.L) (p : Fin c.S) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.inl (.ad (.y l p)))) ξ ∂(stdPi ((tfF c).net.K T)) =
      ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.inl (.ad (.x l.succ p)))) ξ ∂(stdPi ((tfF c).net.K T)) := by
  simp_rw [row0_ad_y T l p]
  exact integral_rd_mul_aux T hc hz o _ _ _ (by simp [GBack, FTag.Back]) (by simp [GBack]) _ _

/-- **One block does not change the correlation**: the norm backward terms of a block are outside `GBack`. -/
lemma integral_rd_mul_dx_step (o : Fin c.O) (l : Fin c.L) (p : Fin c.S) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.inl (.ad (.x l.castSucc p)))) ξ ∂(stdPi ((tfF c).net.K T)) =
      ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.inl (.ad (.x l.succ p)))) ξ ∂(stdPi ((tfF c).net.K T)) := by
  simp_rw [row0_ad_xs T l p]
  rw [integral_rd_mul_aux T hc hz o _ _ _ (by simp [GBack, FTag.Back]) (by simp [GBack]) _ _,
    integral_rd_mul_dy_step T hc hz]

omit hc hz in
lemma integral_xiV_mul_xiV (v v' : Vec c.L c.d c.O) :
    ∫ ξ, xiV c T v ξ * xiV c T v' ξ ∂(stdPi ((tfF c).net.K T)) = if v = v' then 1 else 0 := by
  rw [integral_coord_mul]
  by_cases h : v = v'
  · simp [h]
  · have : ¬ (⟨(tfF c).net.vslot v, Net.vslot_lt_K T v⟩ : Fin ((tfF c).net.K T)) =
        ⟨(tfF c).net.vslot v', Net.vslot_lt_K T v'⟩ :=
      fun h' => h ((Fintype.equivFin _).injective (Fin.ext (Fin.mk.inj_iff.1 h')))
    simp only [this, h, ↓reduceIte]

/-- The top correlation: E[ξ_(R_o) ad x_Lp] = sN(ms_Lp) ℓ_p'(f_p)_o. -/
lemma integral_rd_mul_dxL (o : Fin c.O) (p : Fin c.S) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.inl (.ad (.x (Fin.last c.L) p)))) ξ ∂(stdPi ((tfF c).net.K T)) =
      NormNet.sN c.εN (ms0 c T ((tfF c).fw (.msx (Fin.last c.L) p))) *
        c.dl p (fun j => ms0 c T ((tfF c).fw (.f p j))) o := by
  set sx := NormNet.sN c.εN (ms0 c T ((tfF c).fw (.msx (Fin.last c.L) p)))
  have hx0 := integral_rd_mul_row0 T hc hz o (e := .row ((tfF c).fw (.x (Fin.last c.L) p))) (by simp [RE.Reads, GBack])
    trivial trivial
  have e : ∀ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.inl (.ad (.x (Fin.last c.L) p)))) ξ =
      ∑ o', sx * c.dl p (fun j => ms0 c T ((tfF c).fw (.f p j))) o' * (xiV c T (.rd o) ξ * xiV c T (.rd o') ξ)
        + 2 * ms0 c T (.inl (.ad (.msx (Fin.last c.L) p))) *
          (xiV c T (.rd o) ξ * row0 c T (.row ((tfF c).fw (.x (Fin.last c.L) p))) ξ) := fun ξ => by
    rw [row0_ad_xL T p, row0_ad_z T p, mul_add, mul_sum, mul_sum]
    simp_rw [ms0_ad_f T hc]
    congr 1
    · exact sum_congr rfl fun o' _ => by ring
    · ring
  have hint : ∀ o' : Fin c.O, Integrable (fun ξ => xiV c T (.rd o) ξ * xiV c T (.rd o') ξ)
      (stdPi ((tfF c).net.K T)) := fun o' => integrable_mul_plx (plx_coord _) (plx_coord _)
  simp_rw [e]
  rw [integral_add (integrable_finsetSum _ fun o' _ => (hint o').const_mul _)
    ((integrable_xi_mul_row T hc _ _).const_mul _), integral_const_mul, hx0, mul_zero, add_zero,
    integral_finsetSum _ fun o' _ => (hint o').const_mul _]
  simp_rw [integral_const_mul, integral_xiV_mul_xiV T]
  simp

/-- **The stream adjoint at every layer correlates with R_o as at the top.** -/
theorem integral_rd_mul_dx (o : Fin c.O) (l : Fin (c.L + 1)) (p : Fin c.S) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.inl (.ad (.x l p)))) ξ ∂(stdPi ((tfF c).net.K T)) =
      NormNet.sN c.εN (ms0 c T ((tfF c).fw (.msx (Fin.last c.L) p))) *
        c.dl p (fun j => ms0 c T ((tfF c).fw (.f p j))) o := by
  induction l using Fin.reverseInduction with
  | last => exact integral_rd_mul_dxL T hc hz o p
  | cast i ih => rw [integral_rd_mul_dx_step T hc hz o i p, ih]

/-- The residual-branch adjoint at every layer correlates with R_o as at the top. -/
theorem integral_rd_mul_dy (o : Fin c.O) (l : Fin c.L) (p : Fin c.S) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.inl (.ad (.y l p)))) ξ ∂(stdPi ((tfF c).net.K T)) =
      NormNet.sN c.εN (ms0 c T ((tfF c).fw (.msx (Fin.last c.L) p))) *
        c.dl p (fun j => ms0 c T ((tfF c).fw (.f p j))) o := by
  rw [integral_rd_mul_dy_step T hc hz, integral_rd_mul_dx T hc hz]

/-- **The limit outputs vanish at init**: f_po = E[R_o z_p] = 0 (z_p does not read the readout). -/
theorem fStar_zero (p : Fin c.S) (o : Fin c.O) : ms0 c T ((tfF c).fw (.f p o)) = 0 := by
  have h : (tfF c).net.ins ((tfF c).fw (.f p o)) = .mom (.vpar (.rd o)) (.row ((tfF c).fw (.z p))) :=
    FNet.ins_fw_mom (F := tfF c) (a := .f p o) rfl
  rw [ms0, Net.mStar_int _ (tfF_netReg hc) tfF_netWf T (Net.outerPL_star T (tfF_netReg hc))
    (Net.slot_lt_K (Nat.zero_le T) _)]
  simp_rw [Net.psiR_mom h]
  rw [← integral_rd_mul_row0 T hc hz o (e := .row ((tfF c).fw (.z p))) (by simp [RE.Reads, GBack]) trivial trivial]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  show (tfF c).net.reR _ _ 0 (.vpar (.rd o)) * _ = _
  rw [Net.reR_vpar, vpar0_free T rfl]

end TensorEngine.Programs.Transformer
