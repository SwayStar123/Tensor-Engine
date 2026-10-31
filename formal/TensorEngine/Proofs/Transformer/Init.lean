/- The transformer's frozen limit at zero lr: which step-0 rows read the readout, and the loss gradient's correlation
   with a readout row (plan §3.4 E, backward signal).

   The tags `Back` (dz, dx, dh, dy, dv, dq, dk) are the step-0 rows that read the readout R; every other step-0 row
   (forward rows, transposed uses, norm moments) is independent of R's free init (`integral_rd_mul_row0`, from
   `AdamNet.reR0_indep`: a transposed use's limit G-var reads its own matrix's coordinates and forward directions).
   Hence the stream gradient at every layer correlates with R_o exactly as at the top:
   E[ξ_(R_o) dx_lp] = sN(ms_Lp) ℓ'_p(f_p)_o (`integral_rd_mul_dx`), and the limit outputs vanish (`fStar_zero`). -/
import TensorEngine.Proofs.AdamNet.SupportGram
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
  simp [tfNet, ins, Tag.Back, Tag.FwdUse, RE.Reads, RE.ReadsV, gnorm, normBack, nrm, smul, Fin.forall_fin_succ,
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

/-- **A step-0 row outside `Back` is uncorrelated with a readout row's init.** -/
theorem integral_rd_mul_row0 (o : Fin c.O) {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (he : e.Reads fun b => ¬ b.Back) (heV : e.ReadsV (· ≠ .rd o)) (hre : e.Reg (tfNet c).Bdd) :
    ∫ ξ, xiV c T (.rd o) ξ * row0 c T e ξ ∂(stdPi ((tfNet c).K T)) = 0 := by
  have hreg := tfNet_reg hc
  refine Net.integral_vslot_mul_reR0 hreg (Net.outerPL_star T hreg) (zeroLr c hz) (.rd o) (rowClosed c o)
    (fun b k e hb h => fwd_input o hb h) (fun b b' k e e' hb h _ => ?_) (fun b b' k e e' _ h hidx => ?_) he heV hre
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


omit hz in
/-- A step-0 limit row is pseudo-Lipschitz in ξ. -/
lemma pl_row0 {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)} (hre : e.Reg (tfNet c).Bdd) :
    ∃ L p, PseudoLipschitz (row0 c T e) L p :=
  Net.pl_reR0 (tfNet_reg hc) (Net.outerPL_star T (tfNet_reg hc)) hre

omit hz in
lemma integrable_xi_mul_row0 (v : Vec c.L c.d c.O) {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hre : e.Reg (tfNet c).Bdd) : Integrable (fun ξ => xiV c T v ξ * row0 c T e ξ) (stdPi ((tfNet c).K T)) := by
  obtain ⟨L, p, hpl⟩ := pl_row0 T hc hre
  exact integrable_coord_mul_pl _ hpl

end TensorEngine.Programs.Transformer
