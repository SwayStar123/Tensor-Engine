/- Init positivity of the step-0 gradient Grams of the transformer in the frozen limit at zero lr:
   0 < Σ_pq E[L_p L_q] E[R_p R_q] for the gradient factors L, R of W_O, W_down (every layer and head), the embedding
   (some column), the readout and the final gain. This is Align's criterion for a nonzero step-1 own update
   (`AdamNet.Net.exists_ownVec_sq_pos`).

   Route (`AdamNet.gram_pos_of_corr`): the left factors (stream gradients, dz) correlate with a readout row's init,
   E[L_p ξ_(R_o)] = b_p ≠ 0 (`integral_rd_mul_dx`), so the Gram is at least E[(Σ_p b_p R_p)²]; this is positive since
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

/-- The Gram criterion of the step-0 gradient factors fl, fr. -/
abbrev GramPos (fl fr : Fin c.S → RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)) : Prop :=
  0 < ∑ p, ∑ q, (∫ ξ, (tfNet c).rowsAt T ((tfNet c).Ostar T) 0 fl ξ p * (tfNet c).rowsAt T ((tfNet c).Ostar T) 0 fl ξ q
      ∂(stdPi ((tfNet c).K T))) *
    ∫ ξ, (tfNet c).rowsAt T ((tfNet c).Ostar T) 0 fr ξ p * (tfNet c).rowsAt T ((tfNet c).Ostar T) 0 fr ξ q
      ∂(stdPi ((tfNet c).K T))

include hc

/-- **Gram positivity from a correlation with g** (g a readout init or 1): with b_p = E[L_p g], it suffices that
    E[(Σ_p b_p R_p)²] > 0. -/
lemma gramPos_of {fl fr : Fin c.S → RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hfl : ∀ p, (fl p).Reg (tfNet c).Bdd) (hfr : ∀ p, (fr p).Reg (tfNet c).Bdd)
    {gf : (Fin ((tfNet c).K T) → ℝ) → ℝ} (hgm : Measurable gf)
    (hgL : MemLp gf 2 (stdPi ((tfNet c).K T))) (hg1 : ∫ ξ, gf ξ * gf ξ ∂(stdPi ((tfNet c).K T)) = 1)
    (hpos : 0 < ∫ ξ, (∑ p, (∫ ξ', row0 c T (fl p) ξ' * gf ξ' ∂(stdPi ((tfNet c).K T))) * row0 c T (fr p) ξ) ^ 2
      ∂(stdPi ((tfNet c).K T))) : GramPos T fl fr := by
  have hreg := tfNet_reg hc
  exact gram_pos_of_corr (Net.l2Vec_rows hreg (Net.outerPL_star T hreg) 0 hfl)
    (Net.l2Vec_rows hreg (Net.outerPL_star T hreg) 0 hfr) hgm hgL hg1 hpos


/-- Gram positivity from the correlation with a readout row's init. -/
lemma gramPos_rd (o : Fin c.O) {fl fr : Fin c.S → RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hfl : ∀ p, (fl p).Reg (tfNet c).Bdd) (hfr : ∀ p, (fr p).Reg (tfNet c).Bdd)
    (hpos : 0 < ∫ ξ, (∑ p, (∫ ξ', row0 c T (fl p) ξ' * xiV c T (.rd o) ξ' ∂(stdPi ((tfNet c).K T)))
      * row0 c T (fr p) ξ) ^ 2 ∂(stdPi ((tfNet c).K T))) : GramPos T fl fr :=
  gramPos_of T hc hfl hfr (measurable_pi_apply _) (memLp_coord (A := Fin ((tfNet c).K T)) _)
    (by simp [integral_xiV_mul_xiV]) hpos

/-- Gram positivity from the means (g = 1). -/
lemma gramPos_one {fl fr : Fin c.S → RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hfl : ∀ p, (fl p).Reg (tfNet c).Bdd) (hfr : ∀ p, (fr p).Reg (tfNet c).Bdd)
    (hpos : 0 < ∫ ξ, (∑ p, (∫ ξ', row0 c T (fl p) ξ' * 1 ∂(stdPi ((tfNet c).K T)))
      * row0 c T (fr p) ξ) ^ 2 ∂(stdPi ((tfNet c).K T))) : GramPos T fl fr :=
  gramPos_of T hc hfl hfr measurable_const (memLp_const 1) (by simp) hpos

omit hc in
/-- A pseudo-Lipschitz function taking two values has a positive Gaussian second moment. -/
lemma pos_of_moves {F : (Fin ((tfNet c).K T) → ℝ) → ℝ} (hF : Plx F) (h : ∃ ζ ζ', F ζ ≠ F ζ') :
    0 < ∫ ζ, F ζ ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  obtain ⟨L, p, hpl⟩ := hF.pl
  obtain ⟨ζ, ζ', hne⟩ := h
  exact integral_sq_pos_of_ne_pair hpl hne

omit hc in
lemma slot0_inj {a b : Tag c.L c.H c.S c.O} (h : (tfNet c).slot a 0 = (tfNet c).slot b 0) : a = b :=
  (tfNet c).N.inj (by simpa [Net.slot] using h)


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

/-- The top correlation vector: b_p = E[dx_Lp ξ_(R_o)] = sN(ms_Lp) ℓ_p'(f_p)_o. -/
abbrev bTop (o : Fin c.O) (p : Fin c.S) : ℝ :=
  NormNet.sN c.εN (ms0 c T (.msx (Fin.last c.L) p)) * c.dl p (fun j => ms0 c T (.f p j)) o

include hz

lemma integral_dy_mul_rd (o : Fin c.O) (l : Fin c.L) (p : Fin c.S) :
    ∫ ξ, row0 c T (.row (.dy l p)) ξ * xiV c T (.rd o) ξ ∂(stdPi ((tfNet c).K T)) = bTop T o p := by
  set eB : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O) :=
    normBack c.εN (.msy l p) (.rM l p) (.gM l) (.row (.db l p)) (.row (.y l p))
  have hB : eB.Reg (tfNet c).Bdd := reg_normBack (c := c) hc.εN (γ := .gM l) rfl trivial trivial
  have hB0 := integral_rd_mul_row0 T hc hz o (e := eB)
    (by simp [eB, normBack, nrm, RE.Reads, Tag.Back, Fin.forall_fin_two])
    (by simp [eB, normBack, nrm, RE.ReadsV, Fin.forall_fin_two]) hB
  have e : ∀ ξ, row0 c T (.row (.dy l p)) ξ * xiV c T (.rd o) ξ =
      xiV c T (.rd o) ξ * row0 c T (.row (.dx l.succ p)) ξ + xiV c T (.rd o) ξ * row0 c T eB ξ := fun ξ => by
    rw [row0_dy T l p]
    ring
  simp_rw [e]
  rw [integral_add (integrable_xi_mul_row T hc _ _) (integrable_xi_mul_row0 T hc _ hB), hB0, add_zero,
    integral_rd_mul_dx T hc hz]

lemma integral_dx_mul_rd (o : Fin c.O) (l : Fin (c.L + 1)) (p : Fin c.S) :
    ∫ ξ, row0 c T (.row (.dx l p)) ξ * xiV c T (.rd o) ξ ∂(stdPi ((tfNet c).K T)) = bTop T o p := by
  simp_rw [mul_comm (row0 c T _ _)]
  exact integral_rd_mul_dx T hc hz o l p

/-! ### The matrices W_O and W_down -/

variable (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) {o : Fin c.O} (hb : ∃ p, bTop T o p ≠ 0)
  (hres : c.res ≠ 0)
include htok hb hres

/-- **W_O^{lh}: the step-0 gradient Gram is positive.** -/
theorem gramPos_o (l : Fin c.L) (h : Fin c.H) :
    GramPos T ((tfNet c).mgrad (.o l h)).l ((tfNet c).mgrad (.o l h)).r := by
  have hreg := tfNet_reg hc
  show GramPos T (fun p => smul c.res (.row (.dy l p))) (fun p => .row (.A l h p))
  refine gramPos_rd T hc o (fun p => ⟨lip_const_mul _, trivial⟩) (fun _ => trivial) ?_
  have hL : ∀ p, ∫ ξ', row0 c T (smul c.res (.row (.dy l p))) ξ' * xiV c T (.rd o) ξ' ∂(stdPi ((tfNet c).K T))
      = c.res * bTop T o p := fun p => by
    simp only [row0, smul, Net.reR_lip]
    simp_rw [mul_assoc]
    rw [integral_const_mul]
    exact congrArg _ (integral_dy_mul_rd T hc hz o l p)
  simp_rw [hL]
  obtain ⟨r₀, hr₀⟩ := exists_causal_ne (b := fun p => c.res * bTop T o p)
    (hb.imp fun _ hp => mul_ne_zero hres hp) fun p j => ms0 c T (.s l h p j)
  refine pos_of_moves T (plx_wsum_row T hc _ _) ?_
  have hrow : ∀ ζ, ∑ p, c.res * bTop T o p * row0 c T (.row (.A l h p)) ζ = ∑ r, (∑ p, c.res * bTop T o p
      * causalSoftmaxRow p (fun j => ms0 c T (.s l h p j)) r) * id (us0 T (.v l h r) ζ) := fun ζ => by
    simp_rw [row0_A T hz, mul_sum, sum_mul]
    rw [sum_comm]
    refine sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => ?_
    simp only [id]
    ring
  simp_rw [hrow]
  exact Net.exists_ne_sum_uStar (s := fun r => (tfNet c).slot (.v l h r) 0)
    (fun r r' e => by simpa using slot0_inj e) (fun r => Net.slot_lt_K (Nat.zero_le T) _)
    (fun r => pivot_v T hc hz htok l h r) ⟨r₀, hr₀⟩ fun y => ⟨y + 1, by simp⟩

/-- **W_down^l: the step-0 gradient Gram is positive** (act nonconstant). -/
theorem gramPos_down (hact : ∀ y, ∃ y', c.act y' ≠ c.act y) (l : Fin c.L) :
    GramPos T ((tfNet c).mgrad (.down l)).l ((tfNet c).mgrad (.down l)).r := by
  show GramPos T (fun p => smul c.res (.row (.dx l.succ p))) (fun p => .lip c.act (.row (.hid l p)))
  refine gramPos_rd T hc o (fun p => ⟨lip_const_mul _, trivial⟩) (fun _ => ⟨hc.act, trivial⟩) ?_
  have hL : ∀ p, ∫ ξ', row0 c T (smul c.res (.row (.dx l.succ p))) ξ' * xiV c T (.rd o) ξ'
      ∂(stdPi ((tfNet c).K T)) = c.res * bTop T o p := fun p => by
    simp only [row0, smul, Net.reR_lip]
    simp_rw [mul_assoc]
    rw [integral_const_mul]
    exact congrArg _ (integral_dx_mul_rd T hc hz o l.succ p)
  simp_rw [hL]
  refine pos_of_moves T (AdamMlp.Plx.sum _ fun p _ => (plx_const _).mul
    (plx_row0 T hc (e := .lip c.act (.row (.hid l p))) ⟨hc.act, trivial⟩)) ?_
  have hrow : ∀ ζ, ∑ p, c.res * bTop T o p * row0 c T (.lip c.act (.row (.hid l p))) ζ
      = ∑ p, c.res * bTop T o p * c.act (us0 T (.hid l p) ζ) := fun ζ =>
    sum_congr rfl fun p _ => by rw [row0, Net.reR_lip, ← row0, row0_use T hz (Or.inl rfl)]
  simp_rw [hrow]
  obtain ⟨p, hp⟩ := hb
  exact Net.exists_ne_sum_uStar (s := fun p => (tfNet c).slot (.hid l p) 0)
    (fun r r' e => by simpa using slot0_inj e) (fun r => Net.slot_lt_K (Nat.zero_le T) _)
    (fun r => pivot_up T hc hz htok l r) ⟨p, mul_ne_zero hres hp⟩ hact


omit hc hz htok hb hres in
lemma momR_msx (l : Fin (c.L + 1)) (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    (tfNet c).momR ((tfNet c).zStar T ((tfNet c).Ostar T) ξ) 0 (.msx l p) = ms0 c T (.msx l p) :=
  momR_zStar0 T rfl ξ

omit hc hz htok hb hres in
lemma momR_f (p : Fin c.S) (o' : Fin c.O) (ξ : Fin ((tfNet c).K T) → ℝ) :
    (tfNet c).momR ((tfNet c).zStar T ((tfNet c).Ostar T) ξ) 0 (.f p o') = ms0 c T (.f p o') :=
  momR_zStar0 T rfl ξ

omit hc hz htok hb hres in
/-- The final norm output: z_p = sN(ms_Lp) x_Lp (the final gain is 1). -/
lemma row0_z (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.z p)) ξ = NormNet.sN c.εN (ms0 c T (.msx (Fin.last c.L) p))
      * row0 c T (.row (.x (Fin.last c.L) p)) ξ := by
  have h : (tfNet c).ins (.z p) = .row (gnorm c.εN .gF (.msx (Fin.last c.L) p) (.row (.x (Fin.last c.L) p))) := rfl
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h, gnorm, nrm, Net.reR_vmul, Net.reR_scl, vpar0_gain T (v := .gF) rfl,
    one_mul, momR_zStar0 T rfl]

/-! ### The vector parameters -/

omit hres in
/-- **The embedding: some column's step-0 gradient Gram is positive** (the tokens are orthonormal). -/
theorem gramPos_emb : ∃ a, GramPos T ((tfNet c).vgrad (.emb a)).l ((tfNet c).vgrad (.emb a)).r := by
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
  refine ⟨a, ?_⟩
  show GramPos T (fun p => .row (.dx 0 p)) (fun p => .cst (c.x p a))
  refine gramPos_rd T hc o (fun _ => trivial) (fun _ => trivial) ?_
  simp_rw [integral_dx_mul_rd T hc hz o 0, row0, Net.reR_cst]
  simp only [integral_const, probReal_univ, one_smul]
  positivity

omit hc hz htok hb hres in
lemma integral_dz_mul_rd (o' : Fin c.O) (p : Fin c.S) :
    ∫ ξ, row0 c T (.row (.dz p)) ξ * xiV c T (.rd o') ξ ∂(stdPi ((tfNet c).K T)) =
      c.dl p (fun j => ms0 c T (.f p j)) o' := by
  have hint : ∀ o'' : Fin c.O, Integrable (fun ξ => xiV c T (.rd o'') ξ * xiV c T (.rd o') ξ)
      (stdPi ((tfNet c).K T)) := fun _ => integrable_mul_plx (plx_coord _) (plx_coord _)
  simp_rw [row0_dz T, sum_mul, mul_assoc]
  rw [integral_finsetSum _ fun o'' _ => (hint o'').const_mul _]
  simp_rw [integral_const_mul, integral_xiV_mul_xiV T]
  simp

omit hb hres in
/-- **The final gain: the step-0 gradient Gram is positive** when some ℓ_p'(f_p)_o ≠ 0. -/
theorem gramPos_gF (hdl : ∃ p, c.dl p (fun j => ms0 c T (.f p j)) o ≠ 0) :
    GramPos T ((tfNet c).vgrad .gF).l ((tfNet c).vgrad .gF).r := by
  show GramPos T (fun p => .row (.dz p)) (fun p => nrm c.εN (.msx (Fin.last c.L) p) (.row (.x (Fin.last c.L) p)))
  refine gramPos_rd T hc o (fun _ => trivial) (fun _ => ⟨pl_sN hc.εN, trivial⟩) ?_
  simp_rw [integral_dz_mul_rd T o]
  obtain ⟨p, hp⟩ := hdl
  have := pos_of_gram T (fun w => gram_x T hc hz htok (Fin.last c.L) w)
    (fun p => sN_pos hc.εN (ms0 c T (.msx (Fin.last c.L) p))) p (w := fun p => c.dl p (fun j => ms0 c T (.f p j)) o) hp
  refine this.trans_eq (integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_))
  simp only [nrm, row0, Net.reR_scl, momR_msx]

omit hb hres in
/-- **The readout row o: the step-0 gradient Gram is positive** when some ℓ_p'(f_p)_o ≠ 0. -/
theorem gramPos_rd_vec (hdl : ∃ p, c.dl p (fun j => ms0 c T (.f p j)) o ≠ 0) :
    GramPos T ((tfNet c).vgrad (.rd o)).l ((tfNet c).vgrad (.rd o)).r := by
  show GramPos T (fun p => .scl (fun u => c.dl p u o) (Tag.f p) (.cst 1)) (fun p => .row (.z p))
  refine gramPos_one T hc (fun p => ⟨pl_dl hc p o, trivial⟩) (fun _ => trivial) ?_
  have hL : ∀ p, ∫ ξ', row0 c T (.scl (fun u => c.dl p u o) (Tag.f p) (.cst 1)) ξ' * 1 ∂(stdPi ((tfNet c).K T))
      = c.dl p (fun j => ms0 c T (.f p j)) o := fun p => by
    simp only [row0, Net.reR_scl, Net.reR_cst, momR_f, mul_one]
    simp
  simp_rw [hL, row0_z T]
  obtain ⟨p, hp⟩ := hdl
  exact pos_of_gram T (fun w => gram_x T hc hz htok (Fin.last c.L) w)
    (fun p => sN_pos hc.εN (ms0 c T (.msx (Fin.last c.L) p))) p hp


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
/-- The witness loss has a nonzero derivative at the zero output. -/
lemma Witness.dl_ne {c : Cfg} (hw : Witness c) : ∃ p o, c.dl p (fun _ => 0) o ≠ 0 := by
  obtain ⟨ℓ, y, ⟨p, o, hy⟩, hdl⟩ := hw.loss
  refine ⟨p, o, ?_⟩
  rw [hdl]
  cases ℓ
  · simpa [Loss.deriv] using hy
  · simp [Loss.deriv, GenX.ylogistic, GenX.dlogistic, hy]

omit hc hz htok hb hres in
/-- The witness at zero lr: regular, every lr zero, and some readout row has a nonzero loss derivative, hence a nonzero
    top correlation, at some position. -/
lemma Witness.zeroLr {c : Cfg} (hw : Witness c) (T : ℕ) : Reg (c.scaleLr 0) ∧ (∀ g, (c.scaleLr 0).lr g = 0) ∧
    ∃ o p, (c.scaleLr 0).dl p (fun j => ms0 (c.scaleLr 0) T (.f p j)) o ≠ 0 ∧ bTop (c := c.scaleLr 0) T o p ≠ 0 := by
  have hr := hw.reg
  have hc' : Reg (c.scaleLr 0) :=
    ⟨hr.dl, hr.act, hr.dact, hr.dactB, hr.εN, hr.β₁nonneg, hr.β₁lt, hr.β₂pos, hr.β₂lt, hr.eps⟩
  have hz' : ∀ g, (c.scaleLr 0).lr g = 0 := fun _ => zero_mul _
  obtain ⟨p, o, hdl⟩ := hw.dl_ne
  have hdl' : (c.scaleLr 0).dl p (fun j => ms0 (c.scaleLr 0) T (.f p j)) o ≠ 0 := by
    have h0 : (fun j => ms0 (c.scaleLr 0) T (.f p j)) = fun _ => 0 := funext fun j => fStar_zero T hc' hz' p j
    rw [h0]
    exact hdl
  exact ⟨hc', hz', o, p, hdl', mul_ne_zero (sN_pos hr.εN _).ne' hdl'⟩

omit hc hz htok hb hres in
/-- **Init positivity at the witness** (zero lr, any horizon T): the step-0 gradient Grams of W_O and W_down in every
    layer and head, of some embedding column, of the final gain and of some readout row are positive. -/
theorem witness_gramPos {c : Cfg} (hw : Witness c) (T : ℕ) :
    (∀ l h, GramPos (c := c.scaleLr 0) T ((tfNet (c.scaleLr 0)).mgrad (.o l h)).l
      ((tfNet (c.scaleLr 0)).mgrad (.o l h)).r) ∧
    (∀ l, GramPos (c := c.scaleLr 0) T ((tfNet (c.scaleLr 0)).mgrad (.down l)).l
      ((tfNet (c.scaleLr 0)).mgrad (.down l)).r) ∧
    (∃ a, GramPos (c := c.scaleLr 0) T ((tfNet (c.scaleLr 0)).vgrad (.emb a)).l
      ((tfNet (c.scaleLr 0)).vgrad (.emb a)).r) ∧
    GramPos (c := c.scaleLr 0) T ((tfNet (c.scaleLr 0)).vgrad .gF).l ((tfNet (c.scaleLr 0)).vgrad .gF).r ∧
    ∃ o, GramPos (c := c.scaleLr 0) T ((tfNet (c.scaleLr 0)).vgrad (.rd o)).l
      ((tfNet (c.scaleLr 0)).vgrad (.rd o)).r := by
  obtain ⟨hc', hz', o, p, hdl', hb⟩ := hw.zeroLr T
  have hres : ∀ l : Fin c.L, (c.scaleLr 0).res ≠ 0 := fun l =>
    div_ne_zero hw.c₀ (Nat.cast_ne_zero.2 l.pos.ne')
  exact ⟨fun l h => gramPos_o T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) l h,
    fun l => gramPos_down T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) hw.act_moves l, gramPos_emb T hc' hz' hw.tokens ⟨p, hb⟩,
    gramPos_gF T hc' hz' hw.tokens ⟨p, hdl'⟩, o, gramPos_rd_vec T hc' hz' hw.tokens ⟨p, hdl'⟩⟩

end TensorEngine.Programs.Transformer
