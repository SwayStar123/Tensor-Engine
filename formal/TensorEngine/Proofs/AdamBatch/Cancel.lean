/- Classes whose signed labels cancel kill a pivot. Without consistent labels a signed expanded tanh / logistic batch
   still deduplicates exactly (`dedup_tanh_agg`), to `aggTanhCfg`, whose class u has the loss derivative
   (B' / B) Σ_(σ b = u) ℓ'_(s_b y_b)(f); at f = 0 this is (B' / B) ℓ'_1(0) Σ_(σ b = u) s_b y_b, which vanishes exactly
   when the signed labels of the class cancel (e.g. (x, 1), (−x, 1) or (x, 1), (x, −1); `aggTanhCfg_dl_zero`). For ANY
   configuration, every step-0 limit output is f*_(0,b) = E[ξ_d act(Z_(0,b) − η F_(0,b))] = 0 (`mom_out0`): the
   forward use fI(0, b) reads the first-layer coordinates only, so its Ż coefficients on the earlier transposed uses
   vanish (`cxU_fI0`), Z_(0,b) is linear in the forward coordinates, and the integrand is odd in the readout coordinate
   ξ_d (`Programs.integral_odd_zero`). So if ℓ'_b(0) = 0 the limit input δh2_(0,b) = ℓ'_b(f*) v_0 act'(h2) of bI(0, b)
   is identically 0 and its pivot is 0 (`bI0_pivot_zero`): the pivot hypothesis of `adam_batch_limit`
   fails. Inconsistent classes whose labels do not cancel (e.g. (x, 1), (x, 1), (−x, 1)) have a derivative nonzero at
   0 that crosses 0 at some f; if it avoids 0 at every limit output f*_(t,u), all pivots are nonzero (`agg_pivots`) and
   the expanded batch has s_b times the aggregated limit (`agg_out_limit`). Eight copies of (x, 1) and one (−x, 1)
   (`wS`) give such a class for every T when |η| is small: its derivative vanishes only at log 8 > 2, and every limit
   output is at most 1 + |η| B_t (`wS_avoid`). -/
import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.AdamBatch.DedupThm
import TensorEngine.Proofs.AdamBatch.LimOut
import TensorEngine.Proofs.AdamBatch.SepThm

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-- The forward outer event of a step-0 slot reads an empty history: a constant. -/
lemma idealZ_eF0 (u m : ℕ → ℝ) {b : ℕ} (hb : b < c.B) : idealZ c Fs Gs u m (eF c.B 0 b) = Fs 0 b (fun _ => 0) := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_pos (by unfold eF; omega), show eF c.B 0 b / 3 = 0 * c.B + b by unfold eF; omega, tOf_slot hb, bOf_slot hb]
  have : IsEmpty (Fin (0 * c.B)) := by rw [zero_mul]; infer_instance
  congr 1
  funext i
  exact (IsEmpty.false i).elim

/-- The input of a step-0 forward use: x1_(0,b) = act(Σ_j x_b,j ξ_j), the first-layer coordinates only. -/
lemma inp_fI0 {u b : ℕ} (hb : b < c.B) (hk : fI c.B d 0 b < u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u (fI c.B d 0 b)
        (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) ξ)
      = c.act (∑ j : Fin d, c.xs b j * eg ξ j) := by
  have hkd : d + 1 ≤ fI c.B d 0 b := by unfold fI; omega
  unfold GenX.inpM
  rw [dif_pos hk.le, one_mul]
  unfold idealPhi
  rw [phiRow_fI c hb]
  simp only [x1, h1, h1of, hh_zero]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have hju : (j : ℕ) < u := by omega
  rw [show eg ξ j = ξ ⟨j, hju⟩ from dif_pos hju, ← piv_row_first c T Fs Gs (k := j) (by omega) hju ξ]
  simp only [eg, dif_pos hju, dif_pos (show (j : ℕ) < fI c.B d 0 b by omega)]
  rfl

variable (hc : Reg c)
include hc

/-- **The Ż coefficients of a step-0 forward use vanish**: its input reads ξ_0, ..., ξ_(d−1) only, so
    E[ξ_t x1_(0,b)] = 0 for every later coordinate t, in particular every earlier transposed use. -/
lemma cxU_fI0 {u b t : ℕ} (hb : b < c.B) (hk : fI c.B d 0 b < u) (ht : d ≤ t) (htu : t < u) :
    GenX.cxU (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) u
      (fI c.B d 0 b) t = 0 := by
  unfold GenX.cxU
  set r : Fin u := ⟨t, htu⟩
  rw [show (fun ζ : Fin u → ℝ => eg ζ t * GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u
      (fI c.B d 0 b) (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) ζ))
      = fun ζ => ζ r * c.act (∑ j : Fin d, c.xs b j * eg ζ j) from
    funext fun ζ => by rw [inp_fI0 hb hk, show eg ζ t = ζ r from dif_pos htu]]
  refine Programs.integral_odd_zero {r} ((continuous_apply r).mul (hc.act.continuous.comp
    (continuous_finsetSum _ fun j _ => continuous_const.mul (continuous_eg j)))) fun ζ => ?_
  have hj : ∀ j : Fin d, eg (Programs.flipA {r} ζ) j = eg ζ j := fun j =>
    eg_flipA_ne r ζ (by simp only [r]; omega)
  simp only [hj]
  simp [Programs.flipA, r]

/-- **The step-0 limit outputs vanish**: f*_(0,b) = E[ξ_d act(Z_(0,b) − η F_(0,b))], where Z_(0,b) is linear in the
    forward coordinates (its Ż terms vanish, `cxU_fI0`), so the integrand is odd in the readout coordinate ξ_d. -/
lemma mom_out0 (hF : OuterPL Fs) (hG : OuterPL Gs) {u b : ℕ} (hb : b < c.B) (hu : oI c.B d 0 b < u) :
    (limP c T Fs Gs).pMom u (oI c.B d 0 b) = 0 := by
  have hφ := jointPL_idealPhi hc hF hG
  set k := oI c.B d 0 b with hk
  set kf := fI c.B d 0 b with hkf
  have hkv : k = d + 2 + 3 * b := by simp only [hk, oI]; omega
  have hkfv : kf = d + 1 + 3 * b := by simp only [hkf, fI]; omega
  have hkfk : kf < k := by omega
  have hdk : d < k := by omega
  have hkK : k ≤ K c.B d T := (oI_lt_K (T := T) (Nat.zero_le T) hb).le
  set r0 : Fin k := ⟨d, hdk⟩
  simp only [eg, dif_pos hu]
  rw [show (limP c T Fs Gs).star u = GenX.thetaStarG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs)
    (idealPsi c Fs Gs) (K c.B d T) u from rfl,
    GenX.momStar_eq (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) hu]
  -- the G-var of the forward use: its Gaussian part, in the forward coordinates
  set L : (Fin k → ℝ) → ℝ := fun ξ => (∑ s : Fin kf, if cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) kf
      then GenX.pg ((limP c T Fs Gs).star k) 0 kf s * eg ξ s else 0) + GenX.pg ((limP c T Fs Gs).star k) 0 kf kf * eg ξ kf with hL
  have hZ : ∀ ξ, (limP c T Fs Gs).pRow k ξ kf = L ξ := fun ξ => by
    simp only [eg, dif_pos hkfk]
    show GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k (GenX.thetaStarG (aMat c.B d T) (aTr d)
      (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) k) ξ ⟨kf, hkfk⟩ = L ξ
    rw [GenX.zG_decomp _ _ _ _ _ hφ hkK hkfk ξ]
    refine (add_eq_left.2 (Finset.sum_eq_zero fun t _ => ?_)).trans rfl
    split_ifs with h
    · have := le_of_aMat_zero (((cls_eq_opp_iff _ _).1 h).1.trans (aMat_fI 0 b))
      rw [cxU_fI0 hc hb hkfk (by omega) (t.isLt.trans hkfk), zero_mul]
    · rfl
  have hLf : ∀ ξ, L (Programs.flipA {r0} ξ) = L ξ := fun ξ => by
    simp only [hL]
    congr 1
    · refine Finset.sum_congr rfl fun s _ => ?_
      split_ifs with hs
      · rw [eg_flipA_ne r0 ξ (fun e => by
          have := le_of_aMat_zero (((cls_eq_iff _ _).1 hs).1.trans (aMat_fI 0 b))
          simp only [r0] at e
          omega)]
      · rfl
    · rw [eg_flipA_ne r0 ξ (by simp only [r0]; omega)]
  set G : (Fin k → ℝ) → ℝ := fun ξ => ξ r0 * c.act (L ξ - c.η * Fs 0 b (fun _ => 0))
  have hrow : ∀ ξ : Fin k → ℝ, idealPsi c Fs Gs k (fun b : Fin k => GenX.pg ((limP c T Fs Gs).star k) 4 b b)
      (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k ((limP c T Fs Gs).star k) ξ) = G ξ := by
    intro ξ
    have hv : (limP c T Fs Gs).pRow k ξ d = ξ r0 := piv_row_first c T Fs Gs (by omega) hdk ξ
    unfold idealPsi
    rw [psiRow_oI c hb]
    unfold vv h2
    rw [idealZ_eF0 _ _ hb]
    simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
    change (limP c T Fs Gs).pRow k ξ d * c.act ((limP c T Fs Gs).pRow k ξ kf - c.η * Fs 0 b (fun _ => 0)) = G ξ
    rw [hv, hZ]
  rw [show (fun ξ => idealPsi c Fs Gs k (fun b : Fin k => GenX.pg ((limP c T Fs Gs).star k) 4 b b)
      (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) k ((limP c T Fs Gs).star k) ξ)) = G from funext hrow]
  have hLc : Continuous L := by
    simp only [hL]
    refine (continuous_finsetSum _ fun s _ => ?_).add (continuous_const.mul (continuous_eg _))
    split_ifs
    · exact continuous_const.mul (continuous_eg _)
    · exact continuous_const
  refine Programs.integral_odd_zero {r0} ((continuous_apply r0).mul (hc.act.continuous.comp
    (hLc.sub continuous_const))) fun ξ => ?_
  simp only [hLf]
  simp [Programs.flipA]

/-- **A loss derivative of class b vanishing at 0 makes the pivot of bI(0, b) 0**: its limit input is
    ℓ'_b(f*_(0,b)) v_0 act'(h2) with f*_(0,b) = 0 (`mom_out0`), so it vanishes at every row. -/
theorem bI0_pivot_zero (hF : OuterPL Fs) (hG : OuterPL Gs) {b : ℕ} (hb : b < c.B) (h0 : c.dl b 0 = 0) :
    ¬ (limP c T Fs Gs).piv (bI c.B d 0 b) := by
  set u := bI c.B d 0 b with hu
  have huv : u = d + 3 + 3 * b := by simp only [hu, bI]; omega
  have hou : oI c.B d 0 b < u := by simp only [hu, oI, bI]; omega
  intro hp
  apply hp
  refine GenX.pivot_zero_of_comb (aMat c.B d T) (aTr d) (fun _ => 1) (jointPL_idealPhi hc hF hG)
    ((limP c T Fs Gs).star u) Fin.elim0 (fun i => i.elim0) (fun i => i.elim0) Fin.elim0 fun ξ => ?_
  rw [Finset.univ_eq_empty, Finset.sum_empty, piv_inp, phiRow_bI c hb]
  unfold dd
  rw [idealZ_eO _ _ hb, mom_out0 hc hF hG hb hou, h0, zero_mul, zero_mul]

/-- **Otherwise the first transposed pivot is nonzero** (act' never 0): bI(0, 0) is the first use of its class, and
    its limit input ℓ'_0(0) v_0 act'(h2) is nonzero at a row with v_0 = 1 (`GenX.pivot_first_ne`). -/
theorem bI00_pivot_ne (hF : OuterPL Fs) (hG : OuterPL Gs) (hd : ∀ z, c.dact z ≠ 0) (h0 : c.dl 0 0 ≠ 0) :
    (limP c T Fs Gs).piv (bI c.B d 0 0) := by
  set u := bI c.B d 0 0 with hu
  have huv : u = d + 3 := by simp only [hu, bI]; omega
  have hou : oI c.B d 0 0 < u := by simp only [hu, oI, bI]; omega
  have hfirst : ∀ t < u, cls (aMat c.B d T) (aTr d) t ≠ cls (aMat c.B d T) (aTr d) u := fun t ht h => by
    have htr := ((cls_eq_iff _ _).1 h).2
    rw [hu, aTr_bI] at htr
    unfold aTr at htr
    simp only [decide_eq_true_eq] at htr
    omega
  refine GenX.pivot_first_ne _ _ _ _ _ (jointPL_idealPhi hc hF hG) hfirst (fun i => if (i : ℕ) = d then 1 else 0) ?_
  rw [piv_inp, phiRow_bI c c.Bpos]
  unfold dd
  rw [idealZ_eO _ _ c.Bpos, mom_out0 hc hF hG c.Bpos hou]
  unfold vv
  simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
  rw [piv_row_first c T Fs Gs (by omega) (by omega)]
  exact mul_ne_zero (mul_ne_zero h0 (by simp)) (hd _)

/-! ### Classes whose signed labels cancel -/

/-- The aggregated configuration of the signed expanded batch `expCfg`, without consistency: class u has the loss
    derivative (B' / B) Σ_(σ b = u) ℓ'_(s_b y_b)(f), the deduplicated s_b ℓ'_(y_b)(s_b f). -/
def aggTanhCfg (B : ℕ) {B' : ℕ} (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) :
    Cfg d :=
  ⟨B', hB', Real.tanh, fun y => 1 - Real.tanh y ^ 2,
    fun u f => (B' : ℝ) / B * ∑ b ∈ (range B).filter (fun b => σ b = u), GenX.ylogistic (s b * ys b) f, xs, η,
    β₁, β₂, ε⟩

omit hc in
/-- **Every signed expanded tanh / logistic batch trains exactly like `aggTanhCfg`**, consistent labels or not. -/
theorem dedup_tanh_agg {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ)
    (η β₁ β₂ ε : ℝ) (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0) :
    Dedup (expCfg hB σ s ys xs η β₁ β₂ ε) (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) σ s where
  act := rfl
  dact := rfl
  η := rfl
  β₁ := rfl
  β₂ := rfl
  ε := rfl
  agg := ⟨hmap, fun u _ f => by
    simp only [aggTanhCfg, tanhCfg, GenX.ylogistic_smul]⟩
  act_s := fun b hb z => GenX.tanh_sign (hsgn b hb) z
  dact_s := fun b hb h0 z => GenX.dtanh_sign (hsgn b hb) h0 z
  xs := fun _ _ => rfl

omit hc in
lemma reg_aggTanhCfg {B B' : ℕ} (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) {η β₁ β₂ ε : ℝ}
    (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) : Reg (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) := by
  have h := reg_tanhCfg (B := B') (hB := hB') (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  exact ⟨h.act, h.dact, fun u _ => GenX.lip_const_mul_sum _ _ fun b => GenX.lip_ylogistic (s b * ys b), h.actB,
    h.dactB, hβ₂, hβ₂', hε⟩

omit hc in
/-- **A class whose signed labels cancel has an aggregated loss derivative vanishing at 0**: ℓ'_y(0) = y ℓ'_1(0), so
    the class's derivative at 0 is (B' / B) ℓ'_1(0) Σ_(σ b = u) s_b y_b. -/
lemma aggTanhCfg_dl_zero {B B' : ℕ} (hB' : 0 < B') (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ)
    {u : ℕ} (hcan : ∑ b ∈ (range B).filter (fun b => σ b = u), s b * ys b = 0) :
    (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε).dl u 0 = 0 := by
  simp only [aggTanhCfg, GenX.ylogistic, mul_zero, ← Finset.sum_mul, hcan, zero_mul]

/-! ### Inconsistent classes: the pivots when the derivative avoids 0 at the limit outputs, the limit always -/

section Avoid

open InProb

variable {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B') {σ : ℕ → ℕ} {s ys : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {η β₁ β₂ ε : ℝ}
  (T : ℕ) (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0)
  (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (hη : η ≠ 0) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hx : SignDistinct B' xs)
  (hfl : ∀ t ≤ T, ∀ u < B', (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε).dl u
    (fLim (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T (Fstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T)
      (Gstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T) t u) ≠ 0)

omit hc in
include hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx hfl in
/-- **Every pivot of the aggregated configuration is nonzero when its class derivatives avoid 0 at the limit
    outputs**, consistent labels or not. -/
theorem agg_pivots : ∀ t ≤ T, ∀ u < B',
    (limP (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T (Fstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T)
      (Gstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T)).piv (fI B' d t u) ∧
    (limP (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T (Fstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T)
      (Gstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T)).piv (bI B' d t u) := by
  obtain ⟨-, hd, hd2, -, -⟩ := tanh_logistic_T_hyps
  have hreg := reg_aggTanhCfg (B := B) hB' σ s ys xs (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  exact sep_pivots hreg (hreg.outerPL_star T).1 (hreg.outerPL_star T).2 (ridgeSep_tanh xs hx) hasDerivAt_tanh hη
    hd hd2 hfl hβ₁ hβ₁'

omit hc in
include hB hmap hsgn hβ₂ hβ₂' hε in
/-- **Every signed expanded batch has s_b times the aggregated limit**, cancelling classes included (no pivot
    hypothesis, `adam_out_limit`): its executed output on sample b after t ≤ T μP Adam steps converges in probability
    to s_b E[v*_t tanh(h2*_(t,σ b))] of `aggTanhCfg` (B' ≤ B). -/
theorem agg_out_limit (hle : B' ≤ B) {t b : ℕ} (ht : t ≤ T) (hb : b < B) :
    CvP (matsLaw (K B d T + 1))
      (fun n Ws => BatchLimit.netOut Real.tanh
        (run (expCfg hB σ s ys xs η β₁ β₂ ε) (init (expCfg hB σ s ys xs η β₁ β₂ ε) T Ws) t).W
        (run (expCfg hB σ s ys xs η β₁ β₂ ε) (init (expCfg hB σ s ys xs η β₁ β₂ ε) T Ws) t).U
        (run (expCfg hB σ s ys xs η β₁ β₂ ε) (init (expCfg hB σ s ys xs η β₁ β₂ ε) T Ws) t).v
        (fun j => s b * xs (σ b) j))
      (s b * ∫ ξ, vv (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε)
          (uStar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T (Fstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T)
            (Gstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T) ξ)
          (zStar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T (Fstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T)
            (Gstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T) ξ) t
        * Real.tanh (h2 (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε)
          (uStar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T (Fstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T)
            (Gstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T) ξ)
          (zStar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T (Fstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T)
            (Gstar (aggTanhCfg B hB' σ s ys xs η β₁ β₂ ε) T) ξ) t (σ b))
        ∂(stdPi (K B' d T))) := by
  have hreg := reg_aggTanhCfg (B := B) hB' σ s ys xs (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  exact (dedup_tanh_agg hB hB' σ s ys xs η β₁ β₂ ε hmap hsgn).toConst hle T t hb
    (adam_out_limit hreg.regA hreg.dactB hreg.dact ht (hmap b hb))

end Avoid

/-! ### A non-cancelling inconsistent class whose derivative avoids 0 at every limit output (small η) -/

/-- The signs of eight copies of x and one antipode −x, all labelled 1. -/
def wS (b : ℕ) : ℝ := if b = 8 then -1 else 1

omit hc in
/-- The class of `wS` has the aggregated derivative (e^f − 8) / (9 (1 + e^f)), nonzero for f ≤ 2 (e² < 8). -/
lemma wS_dl_ne (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) {f : ℝ} (hf : f ≤ 2) :
    (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε).dl 0 f ≠ 0 := by
  have he : Real.exp f < 8 := by
    have h1 := Real.exp_one_lt_d9
    have h2 : Real.exp f ≤ Real.exp 1 * Real.exp 1 := by
      rw [← Real.exp_add]
      exact Real.exp_le_exp.2 (by linarith)
    nlinarith [Real.exp_pos 1]
  have hpos := Real.exp_pos f
  have e : (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε).dl 0 f
      = (Real.exp f - 8) / (9 * (1 + Real.exp f)) := by
    show ((1 : ℕ) : ℝ) / ((9 : ℕ) : ℝ) * ∑ b ∈ (range 9).filter (fun _ => (0 : ℕ) = 0),
      GenX.ylogistic (wS b * 1) f = _
    rw [Finset.filter_true_of_mem (fun _ _ => rfl)]
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, wS, GenX.ylogistic, GenX.dlogistic]
    norm_num
    rw [Real.exp_neg]
    field_simp
    ring
  rw [e]
  exact div_ne_zero (by linarith) (by positivity)

omit hc in
/-- **For every T and small |η| the `wS` class derivative is nonzero at every limit output f*_(t,0)** (t ≤ T):
    |f*_t| ≤ 1 + |η| B_t (`abs_outLim_le`), so f*_t ≤ 2. -/
theorem wS_avoid (xs : ℕ → Fin d → ℝ) {β₁ β₂ ε : ℝ} (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (T : ℕ) :
    ∃ η₀ > 0, ∀ η : ℝ, |η| ≤ η₀ → ∀ t ≤ T, ∀ u < 1,
      (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε).dl u
        (∫ ξ, vv (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε)
          (uStar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T
            (Fstar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T)
            (Gstar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T) ξ)
          (zStar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T
            (Fstar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T)
            (Gstar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T) ξ) t
          * Real.tanh (h2 (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε)
            (uStar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T
              (Fstar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T)
              (Gstar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T) ξ)
            (zStar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T
              (Fstar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T)
              (Gstar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T) ξ) t u)
          ∂(stdPi (K 1 d T))) ≠ 0 := by
  have hreg1 := reg_aggTanhCfg (B := 9) one_pos (fun _ => 0) wS (fun _ => 1) xs (η := 1) (β₁ := β₁) hβ₂ hβ₂' hε
  choose B hB0 hB using fun t => AdamMlp.Uf_bound hreg1.regA.ad t
  set S := 1 + ∑ s ∈ range (T + 1), B s with hS
  have hS0 : 0 < S := by
    have := sum_nonneg fun s (_ : s ∈ range (T + 1)) => hB0 s
    linarith
  refine ⟨1 / S, by positivity, fun η hη t ht u hu => ?_⟩
  obtain rfl : u = 0 := by omega
  apply wS_dl_ne
  have h1 : ∀ x, |Real.tanh x| ≤ 1 := fun x =>
    abs_le.2 ⟨by nlinarith [GenX.tanh_sq_le_one x], by nlinarith [GenX.tanh_sq_le_one x]⟩
  have hd : d < K 1 d T := by unfold K; omega
  have hbd := abs_outLim_le (c := aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) (T := T)
    (Fs := Fstar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T)
    (Gs := Gstar (aggTanhCfg 9 one_pos (fun _ => 0) wS (fun _ => 1) xs η β₁ β₂ ε) T) (b := 0) h1
    (fun p => hB t p) hd
  have hBt : B t ≤ S := by
    have := single_le_sum (fun s (_ : s ∈ range (T + 1)) => hB0 s) (mem_range.2 (Nat.lt_succ_of_le ht))
    linarith
  have hηB : |η| * B t ≤ 1 := by
    calc |η| * B t ≤ 1 / S * S := mul_le_mul hη hBt (hB0 t) (by positivity)
      _ = 1 := by field_simp
  refine (le_abs_self _).trans (hbd.trans ?_)
  show 1 + |η| * B t ≤ 2
  linarith

end TensorEngine.Programs.AdamBatch
