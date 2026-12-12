/- Init positivity of the step-0 gradient Grams of the transformer in the frozen limit at zero lr:
   0 < Σ_pq E[L_p L_q] E[R_p R_q] for the gradient factors L, R of W_O, W_down (every layer and head), the embedding
   (some column), the readout and the final gain. This is Align's criterion for a nonzero step-1 own update
   (`AdamNet.Net.exists_ownVec_sq_pos`).

   Route (`AdamNet.gram_pos_of_corr`): the left factors (the generated adjoints `ad a`) correlate with a readout row's
   init, E[L_p ξ_(R_o)] = b_p ≠ 0 (`integral_rd_mul_dx`), so the Gram is at least E[(Σ_p b_p R_p)²]; this is positive since
   Σ_p b_p R_p moves with the coordinate of its last use: W_O: Σ_p b_p A_p = Σ_r d_r V_r with d = Pᵀ b ≠ 0 (causal
   softmax, lower triangular with a positive diagonal) and the W_V pivots nonzero (`pivot_v`); W_down:
   Σ_p b_p act(h_p) with the W_up pivots nonzero (`pivot_up`) and act nonconstant; the vector parameters through
   Gram(x_L) ⪰ I and the orthonormal tokens. -/
import Mathlib.Analysis.SpecialFunctions.Artanh
import TensorEngine.Proofs.Transformer.InitGram
import TensorEngine.Proofs.Transformer.Witness

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX Ops
open Limits (PseudoLipschitz)

variable {c : Cfg} (T : ℕ) (hc : Reg c) (hz : ∀ g, c.lr g = 0)

local notation "φ" => FNet.fw (tfF c)

/-- The Gram criterion of a step-0 gradient (factors l, r). -/
abbrev GramPos (g : Outer (tfF c).GTag (Vec c.L c.d c.O)) : Prop :=
  0 < ∑ p, ∑ q, (∫ ξ, (tfF c).net.rowsAt T ((tfF c).net.Ostar T) 0 g.l ξ p *
      (tfF c).net.rowsAt T ((tfF c).net.Ostar T) 0 g.l ξ q ∂(stdPi ((tfF c).net.K T))) *
    ∫ ξ, (tfF c).net.rowsAt T ((tfF c).net.Ostar T) 0 g.r ξ p * (tfF c).net.rowsAt T ((tfF c).net.Ostar T) 0 g.r ξ q
      ∂(stdPi ((tfF c).net.K T))

omit c in
lemma GramPos.swap {c : Cfg} {T : ℕ} {g : Outer (tfF c).GTag (Vec c.L c.d c.O)}
    (h : GramPos T (⟨g.P, g.r, g.l⟩ : Outer (tfF c).GTag (Vec c.L c.d c.O))) : GramPos T g := by
  exact h.trans_eq (sum_congr rfl fun p _ => sum_congr rfl fun q _ => mul_comm _ _)

/-! ### The sums over the gradient pairs of one parameter -/

set_option hygiene false in
local macro "gm_tac" : tactic => `(tactic| (
  change ∑ i : Fin (Fintype.card (FTag c.L c.H c.S c.O)), f (((tfF c).gmgrad _).l i) (((tfF c).gmgrad _).r i) = _
  rw [FNet.sum_gmgrad _ _ hf, FTag.sum_univ_succ]
  simp [tfF_ins_eq, tfFins, FE.toRE, ite_and]))

set_option hygiene false in
local macro "gv_tac" : tactic => `(tactic| (
  change ∑ i : Fin (((tfF c).vpairs _).length), f (((tfF c).vpairs _).get i).1 (((tfF c).vpairs _).get i).2 = _
  rw [FNet.sum_gvgrad, FTag.sum_univ_succ]
  simp [FNet.cots, tfF_ins_eq, tfFins, FE.vjpVec, FE.toRE, fgnorm, fnrm, fsmul, RE.map, Function.comp_def,
    List.sum_ofFn]))

section Sums

variable {M : Type} [AddCommMonoid M] (f : GRE c → GRE c → M)

lemma sum_gm_o (l : Fin c.L) (h : Fin c.H) (hf : ∀ r, f (.cst 0) r = 0) :
    ∑ i, f (((tfF c).net.mgrad (.o l h)).l i) (((tfF c).net.mgrad (.o l h)).r i) =
      ∑ p, f (.row (.inl (.ad (.o l h p)))) (.row (φ (.A l h p))) := by
  gm_tac

lemma sum_gm_down (l : Fin c.L) (hf : ∀ r, f (.cst 0) r = 0) :
    ∑ i, f (((tfF c).net.mgrad (.down l)).l i) (((tfF c).net.mgrad (.down l)).r i) =
      ∑ p, f (.row (.inl (.ad (.dn l p)))) (.lip c.act (.row (φ (.hid l p)))) := by
  gm_tac

lemma sum_gm_v (l : Fin c.L) (h : Fin c.H) (hf : ∀ r, f (.cst 0) r = 0) :
    ∑ i, f (((tfF c).net.mgrad (.v l h)).l i) (((tfF c).net.mgrad (.v l h)).r i) =
      ∑ p, f (.row (.inl (.ad (.v l h p)))) (.row (φ (.a l p))) := by
  gm_tac

lemma sum_gm_up (l : Fin c.L) (hf : ∀ r, f (.cst 0) r = 0) :
    ∑ i, f (((tfF c).net.mgrad (.up l)).l i) (((tfF c).net.mgrad (.up l)).r i) =
      ∑ p, f (.row (.inl (.ad (.hid l p)))) (.row (φ (.b l p))) := by
  gm_tac

lemma sum_gv_emb (a : Fin c.d) :
    ∑ i, f (((tfF c).net.vgrad (.emb a)).l i) (((tfF c).net.vgrad (.emb a)).r i) =
      ∑ p, f (.bmul (fun _ => c.x p a) (.vpar (.emb a)) (.row (.inl (.ad (.x 0 p))))) (.cst 1) := by
  gv_tac
  refine sum_congr rfl fun p _ => ?_
  rw [Finset.sum_eq_single a] <;> simp (config := {contextual := true})

lemma sum_gv_gF :
    ∑ i, f (((tfF c).net.vgrad .gF).l i) (((tfF c).net.vgrad .gF).r i) =
      ∑ p, f (.row (.inl (.ad (.z p))))
        (.scl (fun u : Fin 1 → ℝ => NormNet.sN c.εN (u 0)) (fun _ => φ (.msx (Fin.last c.L) p))
          (.row (φ (.x (Fin.last c.L) p)))) := by
  gv_tac

lemma sum_gv_gA (l : Fin c.L) :
    ∑ i, f (((tfF c).net.vgrad (.gA l)).l i) (((tfF c).net.vgrad (.gA l)).r i) =
      ∑ p, f (.row (.inl (.ad (.a l p))))
        (.scl (fun u : Fin 1 → ℝ => NormNet.sN c.εN (u 0)) (fun _ => φ (.msx l.castSucc p))
          (.row (φ (.x l.castSucc p)))) := by
  gv_tac
  rw [Finset.sum_eq_single l] <;> simp (config := {contextual := true})

lemma sum_gv_gM (l : Fin c.L) :
    ∑ i, f (((tfF c).net.vgrad (.gM l)).l i) (((tfF c).net.vgrad (.gM l)).r i) =
      ∑ p, f (.row (.inl (.ad (.b l p))))
        (.scl (fun u : Fin 1 → ℝ => NormNet.sN c.εN (u 0)) (fun _ => φ (.msy l p)) (.row (φ (.y l p)))) := by
  gv_tac
  rw [Finset.sum_eq_single l] <;> simp (config := {contextual := true})

lemma sum_gv_rd (o : Fin c.O) :
    ∑ i, f (((tfF c).net.vgrad (.rd o)).l i) (((tfF c).net.vgrad (.rd o)).r i) =
      ∑ p, f (.scl (fun u : Fin 1 → ℝ => u 0) (fun _ => .inl (.ad (.f p o))) (.row (φ (.z p)))) (.cst 1) := by
  gv_tac
  refine sum_congr rfl fun p _ => ?_
  rw [Finset.sum_eq_single o] <;> simp (config := {contextual := true})

end Sums

/-- The pairs of g are (Lr p, Rr p) up to zero left factors. -/
abbrev PairsAre (g : Outer (tfF c).GTag (Vec c.L c.d c.O)) (Lr Rr : Fin c.S → GRE c) : Prop :=
  ∀ (f : GRE c → GRE c → ℝ), (∀ r, f (.cst 0) r = 0) → ∑ i, f (g.l i) (g.r i) = ∑ p, f (Lr p) (Rr p)

/-- The Gram criterion of the pairs (fl p, fr p). -/
abbrev GramPosP (fl fr : Fin c.S → GRE c) : Prop :=
  0 < ∑ p, ∑ q, (∫ ξ, row0 c T (fl p) ξ * row0 c T (fl q) ξ ∂(stdPi ((tfF c).net.K T))) *
    ∫ ξ, row0 c T (fr p) ξ * row0 c T (fr q) ξ ∂(stdPi ((tfF c).net.K T))

omit c in
/-- The criterion on g is the criterion on its nonzero pairs. -/
lemma GramPos.iff_pairs {c : Cfg} {T : ℕ} {g : Outer (tfF c).GTag (Vec c.L c.d c.O)} {Lr Rr : Fin c.S → GRE c}
    (hs : PairsAre g Lr Rr) : GramPos T g ↔ GramPosP T Lr Rr := by
  have e : ∑ i, ∑ j, (∫ ξ, row0 c T (g.l i) ξ * row0 c T (g.l j) ξ ∂(stdPi ((tfF c).net.K T))) *
      ∫ ξ, row0 c T (g.r i) ξ * row0 c T (g.r j) ξ ∂(stdPi ((tfF c).net.K T)) =
      ∑ p, ∑ q, (∫ ξ, row0 c T (Lr p) ξ * row0 c T (Lr q) ξ ∂(stdPi ((tfF c).net.K T))) *
        ∫ ξ, row0 c T (Rr p) ξ * row0 c T (Rr q) ξ ∂(stdPi ((tfF c).net.K T)) := by
    refine (hs (fun L R => ∑ j, (∫ ξ, row0 c T L ξ * row0 c T (g.l j) ξ ∂(stdPi ((tfF c).net.K T))) *
      ∫ ξ, row0 c T R ξ * row0 c T (g.r j) ξ ∂(stdPi ((tfF c).net.K T))) fun r => by simp [row0, Net.reR_cst]).trans ?_
    refine sum_congr rfl fun p _ => ?_
    exact hs (fun L R => (∫ ξ, row0 c T (Lr p) ξ * row0 c T L ξ ∂(stdPi ((tfF c).net.K T))) *
      ∫ ξ, row0 c T (Rr p) ξ * row0 c T R ξ ∂(stdPi ((tfF c).net.K T))) fun r => by simp [row0, Net.reR_cst]
  exact ⟨fun h => lt_of_lt_of_eq h e, fun h => lt_of_lt_of_eq h e.symm⟩

include hc

/-- **Gram positivity from a correlation with g** (g a readout init or 1): with b_p = E[L_p g], it suffices that
    E[(Σ_p b_p R_p)²] > 0. -/
lemma gramPos_of {g : Outer (tfF c).GTag (Vec c.L c.d c.O)} (hg : g.Reg (tfF c).net.Bdd)
    {gf : (Fin ((tfF c).net.K T) → ℝ) → ℝ} (hgm : Measurable gf)
    (hgL : MemLp gf 2 (stdPi ((tfF c).net.K T))) (hg1 : ∫ ξ, gf ξ * gf ξ ∂(stdPi ((tfF c).net.K T)) = 1)
    (hpos : 0 < ∫ ξ, (∑ p, (∫ ξ', row0 c T (g.l p) ξ' * gf ξ' ∂(stdPi ((tfF c).net.K T))) * row0 c T (g.r p) ξ) ^ 2
      ∂(stdPi ((tfF c).net.K T))) : GramPos T g := by
  have hreg := tfF_netReg hc
  exact gram_pos_of_corr (Net.l2Vec_rows hreg (Net.outerPL_star T hreg) 0 fun p => (hg p).1)
    (Net.l2Vec_rows hreg (Net.outerPL_star T hreg) 0 fun p => (hg p).2) hgm hgL hg1 hpos

omit hc hz in
lemma row0_cst_zero (r : GRE c) (gf : (Fin ((tfF c).net.K T) → ℝ) → ℝ) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    (∫ ξ', row0 c T (.cst 0) ξ' * gf ξ' ∂(stdPi ((tfF c).net.K T))) * row0 c T r ξ = 0 := by
  simp [row0, Net.reR_cst]

/-- **Gram positivity from a correlation with a readout row's init**, for gradient pairs (Lr p, Rr p). -/
lemma gramPos_rd (o : Fin c.O) {g : Outer (tfF c).GTag (Vec c.L c.d c.O)} (hg : g.Reg (tfF c).net.Bdd)
    {Lr Rr : Fin c.S → GRE c} (hs : PairsAre g Lr Rr)
    (hpos : 0 < ∫ ξ, (∑ p, (∫ ξ', row0 c T (Lr p) ξ' * xiV c T (.rd o) ξ' ∂(stdPi ((tfF c).net.K T)))
      * row0 c T (Rr p) ξ) ^ 2 ∂(stdPi ((tfF c).net.K T))) : GramPos T g :=
  gramPos_of T hc hg (measurable_pi_apply _) (memLp_coord (A := Fin ((tfF c).net.K T)) _)
    (by simp [integral_xiV_mul_xiV]) (hpos.trans_eq (integral_congr_ae (Filter.Eventually.of_forall fun ξ =>
      congrArg (· ^ 2) (hs (fun L R => (∫ ξ', row0 c T L ξ' * xiV c T (.rd o) ξ' ∂(stdPi ((tfF c).net.K T))) *
        row0 c T R ξ) fun r => row0_cst_zero T r _ ξ).symm)))

/-- Gram positivity from the means (g = 1). -/
lemma gramPos_one {g : Outer (tfF c).GTag (Vec c.L c.d c.O)} (hg : g.Reg (tfF c).net.Bdd)
    {Lr Rr : Fin c.S → GRE c} (hs : PairsAre g Lr Rr)
    (hpos : 0 < ∫ ξ, (∑ p, (∫ ξ', row0 c T (Lr p) ξ' * 1 ∂(stdPi ((tfF c).net.K T)))
      * row0 c T (Rr p) ξ) ^ 2 ∂(stdPi ((tfF c).net.K T))) : GramPos T g :=
  gramPos_of T hc hg measurable_const (memLp_const 1) (by simp) (hpos.trans_eq (integral_congr_ae
    (Filter.Eventually.of_forall fun ξ => congrArg (· ^ 2) (hs (fun L R => (∫ ξ', row0 c T L ξ' * 1
      ∂(stdPi ((tfF c).net.K T))) * row0 c T R ξ) fun r => row0_cst_zero T r _ ξ).symm)))

omit hc in
/-- A pseudo-Lipschitz function taking two values has a positive Gaussian second moment. -/
lemma pos_of_moves {F : (Fin ((tfF c).net.K T) → ℝ) → ℝ} (hF : Plx F) (h : ∃ ζ ζ', F ζ ≠ F ζ') :
    0 < ∫ ζ, F ζ ^ 2 ∂(stdPi ((tfF c).net.K T)) := by
  obtain ⟨L, p, hpl⟩ := hF.pl
  obtain ⟨ζ, ζ', hne⟩ := h
  exact integral_sq_pos_of_ne_pair hpl hne

omit hc in
lemma slot0_inj {a b : (tfF c).GTag} (h : (tfF c).net.slot a 0 = (tfF c).net.slot b 0) : a = b :=
  (tfF c).net.N.inj (by simpa [Net.slot] using h)

omit hc in
/-- The causal softmax mixes a nonzero b into a nonzero d = Pᵀ b (P is lower triangular with a positive
    diagonal). -/
lemma exists_causal_ne {S : ℕ} {b : Fin S → ℝ} (hb : ∃ p, b p ≠ 0) (s : Fin S → Fin S → ℝ) :
    ∃ r, ∑ p, b p * causalSoftmaxRow p (s p) r ≠ 0 := by
  classical
  obtain ⟨p₁, hp₁⟩ := hb
  obtain ⟨p₀, hp₀, hmax⟩ := Finset.exists_max_image (univ.filter fun p => b p ≠ 0) id ⟨p₁, by simp [hp₁]⟩
  refine ⟨p₀, ?_⟩
  have hb₀ : b p₀ ≠ 0 := (Finset.mem_filter.1 hp₀).2
  rw [sum_eq_single p₀ (fun p _ hne => ?_) (by simp)]
  · have hpos : 0 < causalSoftmaxRow p₀ (s p₀) p₀ := by
      rw [causalSoftmaxRow_eq]
      simp only [le_refl, ↓reduceIte]
      exact div_pos (Real.exp_pos _) (lt_of_lt_of_le (by simpa using Real.exp_pos (s p₀ p₀))
        (single_le_sum (f := fun j => if j ≤ p₀ then Real.exp (s p₀ j) else 0)
          (fun j _ => by split_ifs <;> positivity) (mem_univ p₀)))
    exact mul_ne_zero hb₀ hpos.ne'
  · by_cases h : b p = 0
    · rw [h, zero_mul]
    · have hle : p ≤ p₀ := hmax p (Finset.mem_filter.2 ⟨mem_univ _, h⟩)
      rw [causalSoftmaxRow_masked p (s p) p₀ (fun h' => hne (le_antisymm hle h')), mul_zero]

/-- The top correlation vector: b_p = E[ad x_Lp ξ_(R_o)] = sN(ms_Lp) ℓ_p'(f_p)_o. -/
abbrev bTop (o : Fin c.O) (p : Fin c.S) : ℝ :=
  NormNet.sN c.εN (ms0 c T (φ (.msx (Fin.last c.L) p))) * c.dl p (fun j => ms0 c T (φ (.f p j))) o

include hz

lemma integral_dy_mul_rd (o : Fin c.O) (l : Fin c.L) (p : Fin c.S) :
    ∫ ξ, row0 c T (.row (.inl (.ad (.y l p)))) ξ * xiV c T (.rd o) ξ ∂(stdPi ((tfF c).net.K T)) = bTop T o p := by
  simp_rw [mul_comm (row0 c T _ _)]
  exact integral_rd_mul_dy T hc hz o l p

lemma integral_dx_mul_rd (o : Fin c.O) (l : Fin (c.L + 1)) (p : Fin c.S) :
    ∫ ξ, row0 c T (.row (.inl (.ad (.x l p)))) ξ * xiV c T (.rd o) ξ ∂(stdPi ((tfF c).net.K T)) = bTop T o p := by
  simp_rw [mul_comm (row0 c T _ _)]
  exact integral_rd_mul_dx T hc hz o l p

lemma integral_ado_mul_rd (o : Fin c.O) (l : Fin c.L) (h : Fin c.H) (p : Fin c.S) :
    ∫ ξ, row0 c T (.row (.inl (.ad (.o l h p)))) ξ * xiV c T (.rd o) ξ ∂(stdPi ((tfF c).net.K T)) =
      c.res * bTop T o p := by
  simp_rw [row0_ad_o T, mul_assoc]
  rw [integral_const_mul, integral_dy_mul_rd T hc hz o l p]

lemma integral_adn_mul_rd (o : Fin c.O) (l : Fin c.L) (p : Fin c.S) :
    ∫ ξ, row0 c T (.row (.inl (.ad (.dn l p)))) ξ * xiV c T (.rd o) ξ ∂(stdPi ((tfF c).net.K T)) =
      c.res * bTop T o p := by
  simp_rw [row0_ad_dn T, mul_assoc]
  rw [integral_const_mul, integral_dx_mul_rd T hc hz o l.succ p]

/-! ### The matrices W_O and W_down -/

variable (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) {o : Fin c.O} (hb : ∃ p, bTop T o p ≠ 0)
  (hres : c.res ≠ 0)
include htok hb hres

/-- **W_O^{lh}: the step-0 gradient Gram is positive.** -/
theorem gramPos_o (l : Fin c.L) (h : Fin c.H) : GramPos T ((tfF c).net.mgrad (.o l h)) := by
  refine gramPos_rd T hc o ((tfF_netReg hc).mgrad _) (fun f hf => sum_gm_o f l h hf) ?_
  simp_rw [integral_ado_mul_rd T hc hz o l h]
  obtain ⟨r₀, hr₀⟩ := exists_causal_ne (b := fun p => c.res * bTop T o p)
    (hb.imp fun _ hp => mul_ne_zero hres hp) fun p j => ms0 c T (φ (.s l h p j))
  refine pos_of_moves T (plx_wsum_row T hc _ fun p => .A l h p) ?_
  have hrow : ∀ ζ, ∑ p, c.res * bTop T o p * row0 c T (.row (φ (.A l h p))) ζ = ∑ r, (∑ p, c.res * bTop T o p
      * causalSoftmaxRow p (fun j => ms0 c T (φ (.s l h p j))) r) * id (us0 T (φ (.v l h r)) ζ) := fun ζ => by
    simp_rw [row0_A T hz, mul_sum, sum_mul]
    rw [sum_comm]
    refine sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => ?_
    simp only [id]
    ring
  simp_rw [hrow]
  exact Net.exists_ne_sum_uStar (s := fun r => (tfF c).net.slot (φ (.v l h r)) 0)
    (fun r r' e => by simpa using slot0_inj e) (fun r => Net.slot_lt_K (Nat.zero_le T) _)
    (fun r => pivot_v T hc hz htok l h r) ⟨r₀, hr₀⟩ fun y => ⟨y + 1, by simp⟩

/-- **W_down^l: the step-0 gradient Gram is positive** (act nonconstant). -/
theorem gramPos_down (hact : ∀ y, ∃ y', c.act y' ≠ c.act y) (l : Fin c.L) :
    GramPos T ((tfF c).net.mgrad (.down l)) := by
  refine gramPos_rd T hc o ((tfF_netReg hc).mgrad _) (fun f hf => sum_gm_down f l hf) ?_
  simp_rw [integral_adn_mul_rd T hc hz o l]
  refine pos_of_moves T (AdamMlp.Plx.sum _ fun p _ => (plx_const _).mul
    (plx_row0 T hc (e := .lip c.act (.row (φ (.hid l p)))) ⟨hc.act, trivial⟩)) ?_
  have hrow : ∀ ζ, ∑ p, c.res * bTop T o p * row0 c T (.lip c.act (.row (φ (.hid l p)))) ζ
      = ∑ p, c.res * bTop T o p * c.act (us0 T (φ (.hid l p)) ζ) := fun ζ =>
    sum_congr rfl fun p _ => by
      rw [row0, Net.reR_lip, ← row0, row0_use T hz (b := φ (.hid l p)) (Or.inl (FNet.ins_fw_fwd rfl))]
  simp_rw [hrow]
  obtain ⟨p, hp⟩ := hb
  exact Net.exists_ne_sum_uStar (s := fun p => (tfF c).net.slot (φ (.hid l p)) 0)
    (fun r r' e => by simpa using slot0_inj e) (fun r => Net.slot_lt_K (Nat.zero_le T) _)
    (fun r => pivot_up T hc hz htok l r) ⟨p, mul_ne_zero hres hp⟩ hact

omit hc hz htok hb hres in
/-- The final norm output: z_p = sN(ms_Lp) x_Lp (the final gain is 1). -/
lemma row0_z (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (φ (.z p))) ξ = NormNet.sN c.εN (ms0 c T (φ (.msx (Fin.last c.L) p)))
      * row0 c T (.row (φ (.x (Fin.last c.L) p))) ξ := by
  row_tac
  rw [Net.reR_vmul, Net.reR_scl, vpar0_gain T (v := .gF) rfl, one_mul]
  simp only [Function.comp_apply, Net.momR_zStar (FNet.ins_fw_mom (F := tfF c) (a := .msx (Fin.last c.L) p) rfl)]

/-! ### The vector parameters -/

omit hres in
/-- **The embedding: some column's step-0 gradient Gram is positive** (the tokens are orthonormal). -/
theorem gramPos_emb : ∃ a, GramPos T ((tfF c).net.vgrad (.emb a)) := by
  have hne : ∃ a, ∑ p, bTop T o p * c.x p a ≠ 0 := by
    by_contra h0
    simp only [not_exists, not_not] at h0
    obtain ⟨q, hq⟩ := hb
    refine hq ?_
    have : ∑ p, bTop T o p * (if p = q then 1 else 0) = ∑ a, c.x q a * ∑ p, bTop T o p * c.x p a := by
      simp_rw [← htok, mul_sum]
      rw [sum_comm]
      exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
    simpa [h0] using this
  obtain ⟨a, ha⟩ := hne
  refine ⟨a, gramPos_rd T hc o ((tfF_netReg hc).vgrad _) (fun f _ => sum_gv_emb f a) ?_⟩
  have hL : ∀ p, ∫ ξ', row0 c T (.bmul (fun _ => c.x p a) (.vpar (.emb a)) (.row (.inl (.ad (.x 0 p))))) ξ' *
      xiV c T (.rd o) ξ' ∂(stdPi ((tfF c).net.K T)) = c.x p a * bTop T o p := fun p => by
    simp only [row0, Net.reR_bmul]
    simp_rw [mul_assoc]
    rw [integral_const_mul]
    exact congrArg _ (integral_dx_mul_rd T hc hz o 0 p)
  simp_rw [hL, row0, Net.reR_cst]
  simp only [integral_const, probReal_univ, one_smul, mul_one]
  rw [show (∑ p, c.x p a * bTop T o p) = ∑ p, bTop T o p * c.x p a from sum_congr rfl fun _ _ => mul_comm _ _]
  positivity

omit hz htok hb hres in
lemma integral_dz_mul_rd (o' : Fin c.O) (p : Fin c.S) :
    ∫ ξ, row0 c T (.row (.inl (.ad (.z p)))) ξ * xiV c T (.rd o') ξ ∂(stdPi ((tfF c).net.K T)) =
      c.dl p (fun j => ms0 c T (φ (.f p j))) o' := by
  have hint : ∀ o'' : Fin c.O, Integrable (fun ξ => xiV c T (.rd o'') ξ * xiV c T (.rd o') ξ)
      (stdPi ((tfF c).net.K T)) := fun _ => integrable_mul_plx (plx_coord _) (plx_coord _)
  simp_rw [row0_ad_z T, sum_mul, mul_assoc]
  rw [integral_finsetSum _ fun o'' _ => (hint o'').const_mul _]
  simp_rw [integral_const_mul, integral_xiV_mul_xiV T, ms0_ad_f T hc]
  simp

omit hb hres in
/-- **The final gain: the step-0 gradient Gram is positive** when some ℓ_p'(f_p)_o ≠ 0. -/
theorem gramPos_gF (hdl : ∃ p, c.dl p (fun j => ms0 c T (φ (.f p j))) o ≠ 0) :
    GramPos T ((tfF c).net.vgrad .gF) := by
  refine gramPos_rd T hc o ((tfF_netReg hc).vgrad _) (fun f _ => sum_gv_gF f) ?_
  simp_rw [integral_dz_mul_rd T hc o]
  obtain ⟨p, hp⟩ := hdl
  have := pos_of_gram T (fun w => gram_x T hc hz htok (Fin.last c.L) w)
    (fun p => sN_pos hc.εN (ms0 c T (φ (.msx (Fin.last c.L) p)))) p (w := fun p => c.dl p (fun j => ms0 c T (φ (.f p j))) o) hp
  refine this.trans_eq (integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_))
  simp only [row0, Net.reR_scl, Net.momR_zStar (FNet.ins_fw_mom (F := tfF c) (a := .msx (Fin.last c.L) _) rfl)]

omit hb hres in
/-- **The readout row o: the step-0 gradient Gram is positive** when some ℓ_p'(f_p)_o ≠ 0. -/
theorem gramPos_rd_vec (hdl : ∃ p, c.dl p (fun j => ms0 c T (φ (.f p j))) o ≠ 0) :
    GramPos T ((tfF c).net.vgrad (.rd o)) := by
  refine GramPos.swap (gramPos_one T hc (g := ⟨_, ((tfF c).net.vgrad (.rd o)).r, ((tfF c).net.vgrad (.rd o)).l⟩)
    (fun p => ((tfF_netReg hc).vgrad _ p).symm) (fun f _ => sum_gv_rd (fun L R => f R L) o) ?_)
  obtain ⟨p, hp⟩ := hdl
  have hrow : ∀ ζ, ∑ q, (∫ ξ', row0 c T (.cst 1) ξ' * 1 ∂(stdPi ((tfF c).net.K T))) *
      row0 c T (.scl (fun u : Fin 1 → ℝ => u 0) (fun _ => .inl (.ad (.f q o))) (.row (φ (.z q)))) ζ =
      ∑ q, c.dl q (fun j => ms0 c T (φ (.f q j))) o * (NormNet.sN c.εN (ms0 c T (φ (.msx (Fin.last c.L) q))) *
        row0 c T (.row (φ (.x (Fin.last c.L) q))) ζ) := fun ζ => sum_congr rfl fun q _ => by
    have e1 : row0 c T (.scl (fun u : Fin 1 → ℝ => u 0) (fun _ => .inl (.ad (.f q o))) (.row (φ (.z q)))) ζ =
        ms0 c T (.inl (.ad (.f q o))) * row0 c T (.row (φ (.z q))) ζ := by
      rw [row0, Net.reR_scl, ← row0]
      simp only [Net.momR_zStar (FNet.ins_ad_mom (F := tfF c) (a := .f q o) rfl)]
    rw [e1, ms0_ad_f T hc, row0_z T]
    simp [row0, Net.reR_cst]
  simp_rw [hrow]
  have := pos_of_gram T (fun w => gram_x T hc hz htok (Fin.last c.L) w)
    (fun p => sN_pos hc.εN (ms0 c T (φ (.msx (Fin.last c.L) p)))) p (w := fun p => c.dl p (fun j => ms0 c T (φ (.f p j))) o) hp
  refine this.trans_eq (integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_))
  exact congrArg (· ^ 2) (sum_congr rfl fun q _ => by ring)

/-! ### The witness -/

omit hc hz htok hb hres in
/-- The witness activations are nonconstant. -/
lemma Witness.act_moves {c : Cfg} (hw : Witness c) (y : ℝ) : ∃ y', c.act y' ≠ c.act y := by
  rcases hw.act with ⟨ha, -⟩ | ⟨ha, -⟩
  · rw [ha]
    by_cases h0 : Ops.gelu y = 0
    · refine ⟨1, ?_⟩
      rw [h0, Gelu.gelu_eq, one_mul]
      exact (Gelu.normCdf_pos 1).ne'
    · exact ⟨0, by simpa [Gelu.gelu_eq] using Ne.symm h0⟩
  · rw [ha]
    exact ⟨y + 1, fun h => by simpa using Real.tanh_injective h⟩

omit hc hz htok hb hres in
/-- The witness at zero lr: regular, every lr zero, and some readout row has a nonzero loss derivative, hence a nonzero
    top correlation, at some position. -/
lemma Witness.zeroLr {c : Cfg} (hw : Witness c) (T : ℕ) : Reg (c.scaleLr 0) ∧ (∀ g, (c.scaleLr 0).lr g = 0) ∧
    ∃ o p, (c.scaleLr 0).dl p (fun j => ms0 (c.scaleLr 0) T ((tfF (c.scaleLr 0)).fw (.f p j))) o ≠ 0 ∧
      bTop (c := c.scaleLr 0) T o p ≠ 0 := by
  have hr := hw.reg
  have hc' : Reg (c.scaleLr 0) :=
    ⟨hr.dl, hr.act, hr.dact, hr.dactB, hr.εN, hr.β₂pos, hr.β₂lt, hr.eps⟩
  have hz' : ∀ g, (c.scaleLr 0).lr g = 0 := fun _ => zero_mul _
  obtain ⟨p, o, hdl⟩ := hw.loss.ne
  have hdl' : (c.scaleLr 0).dl p (fun j => ms0 (c.scaleLr 0) T ((tfF (c.scaleLr 0)).fw (.f p j))) o ≠ 0 := by
    have h0 : (fun j => ms0 (c.scaleLr 0) T ((tfF (c.scaleLr 0)).fw (.f p j))) = fun _ => 0 :=
      funext fun j => fStar_zero T hc' hz' p j
    rw [h0]
    exact hdl
  exact ⟨hc', hz', o, p, hdl', mul_ne_zero (sN_pos hr.εN _).ne' hdl'⟩

omit hc hz htok hb hres in
/-- **Init positivity at the witness** (zero lr, any horizon T): the step-0 gradient Grams of W_O and W_down in every
    layer and head, of some embedding column, of the final gain and of some readout row are positive. -/
theorem witness_gramPos {c : Cfg} (hw : Witness c) (T : ℕ) :
    (∀ l h, GramPos (c := c.scaleLr 0) T ((tfF (c.scaleLr 0)).net.mgrad (.o l h))) ∧
    (∀ l, GramPos (c := c.scaleLr 0) T ((tfF (c.scaleLr 0)).net.mgrad (.down l))) ∧
    (∃ a, GramPos (c := c.scaleLr 0) T ((tfF (c.scaleLr 0)).net.vgrad (.emb a))) ∧
    GramPos (c := c.scaleLr 0) T ((tfF (c.scaleLr 0)).net.vgrad .gF) ∧
    ∃ o, GramPos (c := c.scaleLr 0) T ((tfF (c.scaleLr 0)).net.vgrad (.rd o)) := by
  obtain ⟨hc', hz', o, p, hdl', hb⟩ := hw.zeroLr T
  have hres : ∀ l : Fin c.L, (c.scaleLr 0).res ≠ 0 := fun l =>
    div_ne_zero hw.c₀ (Nat.cast_ne_zero.2 l.pos.ne')
  exact ⟨fun l h => gramPos_o T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) l h,
    fun l => gramPos_down T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) hw.act_moves l, gramPos_emb T hc' hz' hw.tokens ⟨p, hb⟩,
    gramPos_gF T hc' hz' hw.tokens ⟨p, hdl'⟩, o, gramPos_rd_vec T hc' hz' hw.tokens ⟨p, hdl'⟩⟩

end TensorEngine.Programs.Transformer
