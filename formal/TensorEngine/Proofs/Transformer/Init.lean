/- The transformer's frozen limit at zero lr: which step-0 rows read the readout, and the loss gradient's correlation
   with a readout row (plan §3.4 E, backward signal).

   The tags `Back` (dz, dx, dh, dy, dv, dq, dk) are the step-0 rows that read the readout R; every other step-0 row
   (forward rows, transposed uses, norm moments) is independent of R's free init (`integral_rd_mul_row0`, from
   `AdamNet.reR0_indep`: a transposed use's limit G-var reads its own matrix's coordinates and forward directions).
   Hence the stream gradient at every layer correlates with R_o exactly as at the top:
   E[ξ_(R_o) dx_lp] = sN(ms_Lp) ℓ'_p(f_p)_o (`integral_rd_mul_dx`), and the limit outputs vanish (`fStar_zero`). -/
import TensorEngine.Proofs.AdamNet.Close
import TensorEngine.Proofs.AdamNet.Support
import TensorEngine.Proofs.Transformer.Spec

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX
open Limits (PseudoLipschitz)

variable {L H S O : ℕ}

namespace Tag

/-- The step-0 rows that read the readout: the loss gradient rows. -/
def Back : Tag L H S O → Prop
  | dz _ => True
  | dx _ _ => True
  | dh _ _ => True
  | dy _ _ => True
  | dv _ _ _ => True
  | dq _ _ _ => True
  | dk _ _ _ => True
  | _ => False

/-- The forward matrix uses. -/
def FwdUse : Tag L H S O → Prop
  | q _ _ _ => True
  | k _ _ _ => True
  | v _ _ _ => True
  | o _ _ _ => True
  | hid _ _ => True
  | dn _ _ => True
  | _ => False

end Tag

variable (c : Cfg)

/-- Unfold an instruction of the table. -/
local macro "ins_tac" : tactic => `(tactic| (
  simp [tfNet, tfIns, Tag.Back, Tag.FwdUse, RE.Reads, RE.ReadsV, gnorm, normBack, nrm, smul, Fin.forall_fin_succ,
    Fin.forall_fin_add, Fin.append_left, Fin.append_right, Tag.rk, Tag.bw, -Fin.natAdd_eq_addNat] at *))

/-- Every group has lr 0. -/
lemma zeroLr (hz : ∀ g, c.lr g = 0) : (tfNet c).ZeroLr :=
  ⟨fun _ => hz _, fun _ => hz _⟩

/-- The rows outside `Back` read rows outside `Back` and no readout. -/
lemma rowClosed (o : Fin c.O) : (tfNet c).RowClosed (fun b => ¬ b.Back) (· ≠ .rd o) := by
  intro b e hb he
  cases b
  case x l p => cases l using Fin.cases <;> ins_tac <;> subst he <;> ins_tac
  case dx l p => cases l using Fin.lastCases <;> ins_tac
  all_goals ins_tac <;> subst he <;> ins_tac


variable {c}

lemma fwdUse_of {b : Tag c.L c.H c.S c.O} {k : Mat c.L c.H} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfNet c).ins b = .fwd k e) : b.FwdUse := by
  cases b
  case x l p => cases l using Fin.cases <;> ins_tac
  case dx l p => cases l using Fin.lastCases <;> ins_tac
  all_goals ins_tac

lemma not_bwd_of_fwdUse {b : Tag c.L c.H c.S c.O} (hb : b.FwdUse) {k : Mat c.L c.H}
    {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)} : (tfNet c).ins b ≠ .bwd k e := by
  cases b <;> ins_tac

lemma rk_fwd {b : Tag c.L c.H c.S c.O} {k : Mat c.L c.H} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfNet c).ins b = .fwd k e) : b.rk < 12 * c.L := by
  cases b
  case x l p => cases l using Fin.cases <;> ins_tac
  case dx l p => cases l using Fin.lastCases <;> ins_tac
  all_goals ins_tac <;> omega

lemma rk_bwd {b : Tag c.L c.H c.S c.O} {k : Mat c.L c.H} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfNet c).ins b = .bwd k e) : 12 * c.L + 7 ≤ b.rk := by
  cases b
  case x l p => cases l using Fin.cases <;> ins_tac
  case dx l p => cases l using Fin.lastCases <;> ins_tac
  all_goals ins_tac <;> omega

/-- The inputs of the forward uses are rows outside `Back` reading no readout. -/
lemma fwd_input (o : Fin c.O) {b : Tag c.L c.H c.S c.O} (hb : b.FwdUse) {k : Mat c.L c.H}
    {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfNet c).ins b = .fwd k e ∨ (tfNet c).ins b = .bwd k e) :
    ¬ b.Back ∧ e.Reads (fun b => ¬ b.Back) ∧ e.ReadsV (· ≠ .rd o) := by
  rcases h with h | h
  · cases b <;> ins_tac <;> obtain ⟨rfl, rfl⟩ := h <;> ins_tac
  · exact absurd h (not_bwd_of_fwdUse hb)

lemma use_not_back {b : Tag c.L c.H c.S c.O} {k : Mat c.L c.H} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfNet c).ins b = .fwd k e ∨ (tfNet c).ins b = .bwd k e) : ¬ b.Back := by
  cases b
  case x l p => cases l using Fin.cases <;> ins_tac
  case dx l p => cases l using Fin.lastCases <;> ins_tac
  all_goals ins_tac


/-! ### The frozen limit rows at step 0 -/

variable (c) (T : ℕ)

/-- The step-0 limit row of e at the Gaussian row ξ. -/
abbrev row0 (e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)) (ξ : Fin ((tfNet c).K T) → ℝ) : ℝ :=
  (tfNet c).reR ((tfNet c).uStar T ((tfNet c).Ostar T) ξ) ((tfNet c).zStar T ((tfNet c).Ostar T) ξ) 0 e

/-- The Gaussian coordinate of a free vector init. -/
abbrev xiV (v : Vec c.L c.d c.O) (ξ : Fin ((tfNet c).K T) → ℝ) : ℝ :=
  ξ ⟨(tfNet c).vslot v, Net.vslot_lt_K T v⟩

/-- The limit moment of instruction b. -/
abbrev ms0 (b : Tag c.L c.H c.S c.O) : ℝ := (tfNet c).mStar T ((tfNet c).Ostar T) ((tfNet c).slot b 0)

variable {c} (hc : Reg c) (hz : ∀ g, c.lr g = 0)
include hc hz

omit hz in
/-- A step-0 limit row is pseudo-Lipschitz in ξ. -/
lemma pl_row0 {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)} (hre : e.Reg (tfNet c).Bdd) :
    ∃ L p, PseudoLipschitz (row0 c T e) L p :=
  Net.pl_reR0 (tfNet_reg hc) (Net.outerPL_star T (tfNet_reg hc)) hre

omit hc in
/-- A step-0 row outside `Back` that reads no readout row does not move with a readout row's init ξ_(R_o) (zero
    lr). -/
lemma row0_update_rd (o : Fin c.O) {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (he : e.Reads fun b => ¬ b.Back) (heV : e.ReadsV (· ≠ .rd o)) (ξ : Fin ((tfNet c).K T) → ℝ) (x : ℝ) :
    row0 c T e (Function.update ξ ⟨(tfNet c).vslot (.rd o), Net.vslot_lt_K T _⟩ x) = row0 c T e ξ := by
  refine Net.reR0_indep (zeroLr c hz) (.rd o) (rowClosed c o) (fun b k e hb h => fwd_input o hb h)
    (fun b b' k e e' hb h _ => ?_) (fun b b' k e e' _ h hidx => ?_) he heV fun j hj => ?_
  · rcases h with ⟨-, h'⟩ | ⟨h, -⟩
    · exact fwdUse_of h'
    · exact absurd h (not_bwd_of_fwdUse hb)
  · rcases h with ⟨h, h'⟩ | ⟨-, h'⟩
    · have := (tfNet c).N.mono b b' (by
        have h1 := rk_fwd h
        have h2 := rk_bwd h'
        simp only [tfNet, numbering_rk]
        omega)
      omega
    · exact fwdUse_of h'
  · rw [Function.update_of_ne (fun h => hj (congrArg Fin.val h))]

/-- **A step-0 row outside `Back` is uncorrelated with a readout row's init.** -/
theorem integral_rd_mul_row0 (o : Fin c.O) {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (he : e.Reads fun b => ¬ b.Back) (heV : e.ReadsV (· ≠ .rd o)) (hre : e.Reg (tfNet c).Bdd) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T e ξ ∂(stdPi ((tfNet c).K T)) = 0 := by
  obtain ⟨L, p, hpl⟩ := pl_row0 T hc hre
  exact integral_coord_mul_eq_zero _ hpl fun ξ x => row0_update_rd T hz o he heV ξ x

omit hz in
lemma integrable_xi_mul_row0 (v : Vec c.L c.d c.O) {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hre : e.Reg (tfNet c).Bdd) : Integrable (fun ξ => xiV c T v ξ * row0 c T e ξ) (stdPi ((tfNet c).K T)) := by
  obtain ⟨L, p, hpl⟩ := pl_row0 T hc hre
  exact integrable_coord_mul_pl _ hpl

omit hz in
lemma integrable_xi_mul_row (v : Vec c.L c.d c.O) (b : Tag c.L c.H c.S c.O) :
    Integrable (fun ξ => xiV c T v ξ * row0 c T (.row b) ξ) (stdPi ((tfNet c).K T)) :=
  integrable_xi_mul_row0 T hc v (e := .row b) trivial


/-! ### The backward rows at step 0 -/

omit hc hz in
lemma reg_normBack {ε : ℝ} (hε : 0 < ε) {ms τ : Tag c.L c.H c.S c.O} {γ : Vec c.L c.d c.O}
    (hγ : (tfNet c).Bdd γ) {g e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)} (hg : g.Reg (tfNet c).Bdd)
    (he : e.Reg (tfNet c).Bdd) : (normBack ε ms τ γ g e).Reg (tfNet c).Bdd := by
  simp [normBack, nrm, RE.Reg, Fin.forall_fin_two, pl_sN hε, pl_nbScale hε, hγ, hg, he]

omit hc hz in
lemma momR_zStar0 {b : Tag c.L c.H c.S c.O} {e e' : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfNet c).ins b = .mom e e') (ξ : Fin ((tfNet c).K T) → ℝ) :
    (tfNet c).momR ((tfNet c).zStar T ((tfNet c).Ostar T) ξ) 0 b = ms0 c T b := by
  unfold Net.momR
  rw [h]
  exact Net.zStar_mom h 0 ξ

omit hc hz in
lemma vpar0_free {v : Vec c.L c.d c.O} (hv : (tfNet c).vinit v = none) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.vpar v) ξ = xiV c T v ξ := by
  rw [row0, Net.reR_vpar, Net.vparR_zero]
  unfold Net.initR
  rw [hv]
  exact Net.uStar_vslot v ξ

omit hc hz in
lemma vpar0_gain {v : Vec c.L c.d c.O} (hv : (tfNet c).vinit v = some 1) (ξ : Fin ((tfNet c).K T) → ℝ) :
    (tfNet c).vparR ((tfNet c).uStar T ((tfNet c).Ostar T) ξ) ((tfNet c).zStar T ((tfNet c).Ostar T) ξ) v 0 = 1 := by
  rw [Net.vparR_zero]
  unfold Net.initR
  rw [hv]

omit hc hz in
/-- The stream gradient below the top: dx_lp = dy_lp + the attention norm's backward of da_lp. -/
lemma row0_dx (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.dx l.castSucc p)) ξ = row0 c T (.row (.dy l p)) ξ + row0 c T
      (normBack c.εN (.msx l.castSucc p) (.rA l p) (.gA l) (.row (.da l p)) (.row (.x l.castSucc p))) ξ := by
  have h : (tfNet c).ins (.dx l.castSucc p) = .row (.sum ![.row (.dy l p),
      normBack c.εN (.msx l.castSucc p) (.rA l p) (.gA l) (.row (.da l p)) (.row (.x l.castSucc p))]) := by
    simp [tfNet, tfIns]
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h, Net.reR_sum, Fin.sum_univ_two]
  rfl

omit hc hz in
/-- dy_lp = dx_(l+1)p + the MLP norm's backward of db_lp. -/
lemma row0_dy (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.dy l p)) ξ = row0 c T (.row (.dx l.succ p)) ξ + row0 c T
      (normBack c.εN (.msy l p) (.rM l p) (.gM l) (.row (.db l p)) (.row (.y l p))) ξ := by
  have h : (tfNet c).ins (.dy l p) = .row (.sum ![.row (.dx l.succ p),
      normBack c.εN (.msy l p) (.rM l p) (.gM l) (.row (.db l p)) (.row (.y l p))]) := rfl
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h, Net.reR_sum, Fin.sum_univ_two]
  rfl

omit hc hz in
/-- n ∂L/∂z_p = Σ_o ℓ_p'(f_p)_o R_o. -/
lemma row0_dz (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.dz p)) ξ = ∑ o, c.dl p (fun j => ms0 c T (.f p j)) o * xiV c T (.rd o) ξ := by
  have h : (tfNet c).ins (.dz p) = .row (.sum fun o => .scl (fun u => c.dl p u o) (Tag.f p) (.vpar (.rd o))) := rfl
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h, Net.reR_sum]
  refine sum_congr rfl fun o _ => ?_
  rw [Net.reR_scl]
  simp only [momR_zStar0 T (b := .f p _) rfl]
  rw [← row0, vpar0_free T rfl]

omit hc hz in
/-- The top stream gradient: dx_Lp = sN(ms_Lp) dz_p − τ_p sN(ms_Lp)³ x_Lp (the final gain is 1). -/
lemma row0_dxL (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.dx (Fin.last c.L) p)) ξ = NormNet.sN c.εN (ms0 c T (.msx (Fin.last c.L) p))
      * row0 c T (.row (.dz p)) ξ + nbScale c.εN ![ms0 c T (.msx (Fin.last c.L) p), ms0 c T (.rF p)]
      * row0 c T (.row (.x (Fin.last c.L) p)) ξ := by
  have h : (tfNet c).ins (.dx (Fin.last c.L) p) = .row (normBack c.εN (.msx (Fin.last c.L) p) (.rF p) .gF
      (.row (.dz p)) (.row (.x (Fin.last c.L) p))) := by
    simp [tfNet, tfIns]
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h]
  simp only [normBack, nrm, Net.reR_sum, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_fin_one, Net.reR_scl, Net.reR_vmul, vpar0_gain T (v := .gF) rfl, one_mul,
    momR_zStar0 T (b := .msx (Fin.last c.L) p) rfl]
  congr 3
  funext j
  fin_cases j
  · exact momR_zStar0 T rfl ξ
  · exact momR_zStar0 T rfl ξ


/-! ### The stream gradient's correlation with a readout row -/

/-- **One block does not change the correlation**: the norm backward terms of a block are outside `Back`. -/
lemma integral_rd_mul_dx_step (o : Fin c.O) (l : Fin c.L) (p : Fin c.S) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.dx l.castSucc p)) ξ ∂(stdPi ((tfNet c).K T)) =
      ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.dx l.succ p)) ξ ∂(stdPi ((tfNet c).K T)) := by
  set eA : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O) :=
    normBack c.εN (.msx l.castSucc p) (.rA l p) (.gA l) (.row (.da l p)) (.row (.x l.castSucc p))
  set eB : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O) :=
    normBack c.εN (.msy l p) (.rM l p) (.gM l) (.row (.db l p)) (.row (.y l p))
  have hA : eA.Reg (tfNet c).Bdd := reg_normBack (c := c) hc.εN (γ := .gA l) rfl trivial trivial
  have hB : eB.Reg (tfNet c).Bdd := reg_normBack (c := c) hc.εN (γ := .gM l) rfl trivial trivial
  have hA0 := integral_rd_mul_row0 T hc hz o (e := eA)
    (by simp [eA, normBack, nrm, RE.Reads, Tag.Back, Fin.forall_fin_two])
    (by simp [eA, normBack, nrm, RE.ReadsV, Fin.forall_fin_two]) hA
  have hB0 := integral_rd_mul_row0 T hc hz o (e := eB)
    (by simp [eB, normBack, nrm, RE.Reads, Tag.Back, Fin.forall_fin_two])
    (by simp [eB, normBack, nrm, RE.ReadsV, Fin.forall_fin_two]) hB
  have e : ∀ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.dx l.castSucc p)) ξ =
      xiV c T (.rd o) ξ * row0 c T (.row (.dx l.succ p)) ξ + xiV c T (.rd o) ξ * row0 c T eB ξ
        + xiV c T (.rd o) ξ * row0 c T eA ξ := fun ξ => by
    rw [row0_dx T l p, row0_dy T l p]
    ring
  have i1 := integrable_xi_mul_row T hc (.rd o) (.dx l.succ p)
  have iA := integrable_xi_mul_row0 T hc (.rd o) hA
  have iB := integrable_xi_mul_row0 T hc (.rd o) hB
  have i2 : Integrable (fun ξ => xiV c T (.rd o) ξ * row0 c T (.row (.dx l.succ p)) ξ
      + xiV c T (.rd o) ξ * row0 c T eB ξ) (stdPi ((tfNet c).K T)) := i1.add iB
  simp_rw [e]
  rw [integral_add i2 iA, integral_add i1 iB, hA0, hB0, add_zero, add_zero]

omit hc hz in
lemma integral_xiV_mul_xiV (v v' : Vec c.L c.d c.O) :
    ∫ ξ, xiV c T v ξ * xiV c T v' ξ ∂(stdPi ((tfNet c).K T)) = if v = v' then 1 else 0 := by
  rw [integral_coord_mul]
  by_cases h : v = v'
  · simp [h]
  · have : ¬ (⟨(tfNet c).vslot v, Net.vslot_lt_K T v⟩ : Fin ((tfNet c).K T)) =
        ⟨(tfNet c).vslot v', Net.vslot_lt_K T v'⟩ :=
      fun h' => h ((Fintype.equivFin _).injective (Fin.ext (Fin.mk.inj_iff.1 h')))
    simp only [this, h, ↓reduceIte]

/-- The top correlation: E[ξ_(R_o) dx_Lp] = sN(ms_Lp) ℓ_p'(f_p)_o. -/
lemma integral_rd_mul_dxL (o : Fin c.O) (p : Fin c.S) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.dx (Fin.last c.L) p)) ξ ∂(stdPi ((tfNet c).K T)) =
      NormNet.sN c.εN (ms0 c T (.msx (Fin.last c.L) p)) * c.dl p (fun j => ms0 c T (.f p j)) o := by
  set sx := NormNet.sN c.εN (ms0 c T (.msx (Fin.last c.L) p))
  set nb := nbScale c.εN ![ms0 c T (.msx (Fin.last c.L) p), ms0 c T (.rF p)]
  have hx0 := integral_rd_mul_row0 T hc hz o (e := .row (.x (Fin.last c.L) p)) (by simp [RE.Reads, Tag.Back])
    trivial trivial
  have e : ∀ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.dx (Fin.last c.L) p)) ξ =
      ∑ o', sx * c.dl p (fun j => ms0 c T (.f p j)) o' * (xiV c T (.rd o) ξ * xiV c T (.rd o') ξ)
        + nb * (xiV c T (.rd o) ξ * row0 c T (.row (.x (Fin.last c.L) p)) ξ) := fun ξ => by
    rw [row0_dxL T p, row0_dz T p, mul_add, mul_sum, mul_sum]
    congr 1
    · exact sum_congr rfl fun o' _ => by ring
    · ring
  have hint : ∀ o' : Fin c.O, Integrable (fun ξ => xiV c T (.rd o) ξ * xiV c T (.rd o') ξ)
      (stdPi ((tfNet c).K T)) := fun o' =>
    integrable_mul_plx (plx_coord _) (plx_coord _)
  simp_rw [e]
  rw [integral_add (integrable_finsetSum _ fun o' _ => (hint o').const_mul _)
    ((integrable_xi_mul_row T hc _ _).const_mul _), integral_const_mul, hx0, mul_zero, add_zero,
    integral_finsetSum _ fun o' _ => (hint o').const_mul _]
  simp_rw [integral_const_mul, integral_xiV_mul_xiV T]
  simp

/-- **The stream gradient at every layer correlates with R_o as at the top.** -/
theorem integral_rd_mul_dx (o : Fin c.O) (l : Fin (c.L + 1)) (p : Fin c.S) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T (.row (.dx l p)) ξ ∂(stdPi ((tfNet c).K T)) =
      NormNet.sN c.εN (ms0 c T (.msx (Fin.last c.L) p)) * c.dl p (fun j => ms0 c T (.f p j)) o := by
  induction l using Fin.reverseInduction with
  | last => exact integral_rd_mul_dxL T hc hz o p
  | cast i ih => rw [integral_rd_mul_dx_step T hc hz o i p, ih]

/-- **The limit outputs vanish at init**: f_po = E[R_o z_p] = 0 (z_p does not read the readout). -/
theorem fStar_zero (p : Fin c.S) (o : Fin c.O) : ms0 c T (.f p o) = 0 := by
  have hreg := tfNet_reg hc
  have h : (tfNet c).ins (.f p o) = .mom (.vpar (.rd o)) (.row (.z p)) := rfl
  rw [ms0, Net.mStar_int (tfNet c) hreg tfNet_wf T (Net.outerPL_star T hreg) (Net.slot_lt_K (Nat.zero_le T) _)]
  simp_rw [Net.psiR_mom h]
  rw [← integral_rd_mul_row0 T hc hz o (e := .row (.z p)) (by simp [RE.Reads, Tag.Back]) trivial trivial]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  show row0 c T (.vpar (.rd o)) ξ * _ = _
  rw [vpar0_free T rfl]

end TensorEngine.Programs.Transformer
