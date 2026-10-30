/- Nonzero limit pivots of the relu batch Adam program under disjoint input supports (every use of W of every slot):
   the slopes of the no-atom proofs (`ReluNull.lean`).

   As for one input (`AdamRelu/PivRelu.lean`) a pivot is the L² norm of the Gram-Schmidt residual
   (`NonSmooth.piv_of_resid_pos`), nonzero as soon as the residual is nonzero on a set of positive Gaussian measure,
   which Fubini reduces to sections along one coordinate of the driving row:
   * forward use of slot (0, b): along a coordinate j0 of the support of x_b; x1_(0,b) = relu(⟨x_b, ξ_<d⟩) is the only
     forward input before it that reads ξ_j0 (the other samples have x_(b',j0) = 0: disjoint supports);
   * forward use of slot (t, b), t ≥ 1: along the coordinate ξ_(bI(t−1,b)). The earlier forward inputs of the class that
     come after that coordinate (the samples b' < b of step t) read only the data of their own sample (the one-row
     recursion, `h1_congr_disj`), so none of them moves (`resStar_update_inp`: the Gram-Schmidt directions of the class
     do not move when their inputs do not). On {h1_(t−1,b) > R} (positive measure, `pos_h1_R`) h1_(t,b) stays positive and
     the input relu(h1_(t,b)) is a continuous function of the coordinate that is not constant: the weighted update
     separates a newest gradient entry from its negative (`adSw_newest_ne`);
   * transposed use of slot (t, b): along the coordinate of the forward use of the slot, the input
     ℓ'_b(f_(t,b)) v_t relu'(h2_(t,b)) jumps (h2_(t,b) affine in it with slope the forward pivot) on {v_t ≠ 0}, which
     has positive measure (v_t ≥ ξ_d − |η| · bound); the earlier transposed uses come before that coordinate.
   Hypotheses: every input nonzero, disjoint supports (a proof device of unknown necessity, forcing B ≤ d), ℓ'_b never
   0, η ≠ 0, 0 ≤ β₁ < 1. -/
import TensorEngine.Proofs.AdamBatch.ReluRow
import TensorEngine.Proofs.AdamBatch.Diag
import TensorEngine.Proofs.AdamBatch.RowPW
import TensorEngine.Proofs.Programs.NonSmooth.StagePW
import TensorEngine.Proofs.Programs.NonSmooth.TrainPiv

open MeasureTheory Finset Filter

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX GenX.NonSmooth

variable {d : ℕ}

/-! ### The stage-a quantities of the driving row -/

section Stage

variable (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B) (a : ℕ)

/-- The ideal events of the stage-a driving row ξ. -/
abbrev sEv (ξ : Fin a → ℝ) : ℕ → ℝ := idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)

/-- h1_(t,b) of the stage-a driving row. -/
abbrev sh1 (t b : ℕ) (ξ : Fin a → ℝ) : ℝ := h1 c (pRow c T Fs Gs a ξ) (sEv c T Fs Gs a ξ) t b

/-- d1_(t,b) of the stage-a driving row. -/
abbrev sd1 (t b : ℕ) (ξ : Fin a → ℝ) : ℝ := d1 c (pRow c T Fs Gs a ξ) (sEv c T Fs Gs a ξ) t b

variable {c T Fs Gs a}

lemma sEv_update_lt (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) {e : ℕ} (he : d + 1 + e ≤ j) :
    sEv c T Fs Gs a (Function.update ξ j x) e = sEv c T Fs Gs a ξ e :=
  idealZ_congr Fs Gs _ _ _ _ e (fun b hb => piv_row_update_lt ξ j x (by omega)) fun _ _ => rfl

/-- h1_(t,b) does not move when a coordinate j ≥ sI t of the driving row moves. -/
lemma sh1_update_ge (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) (t b : ℕ) (hj : sI c.B d t ≤ j) :
    sh1 c T Fs Gs a t b (Function.update ξ j x) = sh1 c T Fs Gs a t b ξ :=
  h1_congr _ _ _ _ t b (fun i hi => piv_row_update_lt ξ j x (hi.trans_le hj))
    fun e he => sEv_update_lt ξ j x (by unfold sI at hj; omega)

/-- d1_(r,b) does not move when a coordinate j > bI r b of the driving row moves. -/
lemma sd1_update_lt (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) {r b : ℕ} (hj : bI c.B d r b < j) :
    sd1 c T Fs Gs a r b (Function.update ξ j x) = sd1 c T Fs Gs a r b ξ := by
  unfold sd1 d1
  rw [piv_row_update_lt ξ j x hj, sEv_update_lt ξ j x (e := eB c.B r b) (by unfold bI eB at *; omega)]

/-- d1_(r,b) moves affinely with the coordinate j = bI r b, with the pivot as slope. -/
lemma sd1_update_self (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) {r b : ℕ} (hj : (j : ℕ) = bI c.B d r b) :
    sd1 c T Fs Gs a r b (Function.update ξ j x)
      = sd1 c T Fs Gs a r b ξ + GenX.pg (pTh c T Fs Gs a) 0 j j * (x - ξ j) := by
  unfold sd1 d1
  have hself := piv_row_update_self (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ j x
  rw [hj] at hself
  rw [hj, hself, sEv_update_lt ξ j x (e := eB c.B r b) (by unfold bI eB at *; omega)]
  rw [hj] at *
  ring

variable (hdact : c.dact = heav) (hdisj : DisjSupp c)
include hdact hdisj

/-- Under disjoint supports h1_(t,b) does not move when a coordinate j ≥ d, above every bI r b (r < t), moves. -/
lemma sh1_update_disj {b : ℕ} (hb : b < c.B) (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) (hjd : d ≤ j) {t : ℕ}
    (hj : ∀ r < t, bI c.B d r b < j) :
    sh1 c T Fs Gs a t b (Function.update ξ j x) = sh1 c T Fs Gs a t b ξ :=
  h1_congr_disj hdact hdisj hb _ _ _ _ (fun i hi => piv_row_update_lt ξ j x (by omega)) t
    (fun r hr => piv_row_update_lt ξ j x (hj r hr))
    fun r hr => sEv_update_lt ξ j x (by have := hj r hr; unfold bI eB at *; omega)

end Stage

/-! ### Measurability, and the first-layer pre-activation moves a bounded distance per step -/

section Meas

variable {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B} {e : PExpr 1} (H : PairHyp c e Fs Gs) (a : ℕ)
include H

lemma meas_sh1 (t b : ℕ) : Measurable (sh1 c T Fs Gs a t b) :=
  meas_row H.prog (Ev := idealZ c Fs Gs) (q := fun u z => h1 c u z t b)
    (pw_h1 H.hc H.he H.hde AdamMlp.pw_rowV (E := 3 * (t * c.B)) (fun e' _ => H.pw0Z e') b le_rfl
      fun r _ b' hb' => (kinksBelow_zero (c := c) (e := e) (sI c.B d (r + 1)) r b' hb').1 le_rfl)

lemma meas_sd1 (t b : ℕ) : Measurable (sd1 c T Fs Gs a t b) :=
  meas_row H.prog (Ev := idealZ c Fs Gs) (q := fun u z => d1 c u z t b)
    (pw_d1 AdamMlp.pw_rowV (E := eB c.B t b + 1) (fun e' _ => H.pw0Z e') (by omega))

lemma meas_sh2 (t b : ℕ) : Measurable fun ξ : Fin a → ℝ =>
    h2 c (pRow c T Fs Gs a ξ) (sEv c T Fs Gs a ξ) t b :=
  meas_row H.prog (Ev := idealZ c Fs Gs) (q := fun u z => h2 c u z t b)
    (pw_h2 AdamMlp.pw_rowV (E := eF c.B t b + 1) (fun e' _ => H.pw0Z e') (by omega))

end Meas

lemma h1_succ_dev {c : Cfg d} {Bd : ℝ} {t : ℕ} (hBd : ∀ g : Fin (t + 1) → ℝ, |AdamMlp.adS c.ad g| ≤ Bd)
    (u z : ℕ → ℝ) (b : ℕ) :
    |h1 c u z (t + 1) b - h1 c u z t b| ≤ |c.η| * ((∑ j, |c.xs b j|) * Bd) := by
  unfold h1 h1of
  simp only [hh_succ, mul_sub, sum_sub_distrib]
  rw [sub_sub_cancel_left, abs_neg]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ j, |c.xs b j * (c.η * AdamMlp.adS c.ad fun r : Fin (t + 1) =>
          (∑ b' ∈ range c.B, d1 c u z r b' * c.dact (h1of c (hh c u z r) b') * c.xs b' j) / c.B)|
      ≤ ∑ j, |c.xs b j| * (|c.η| * Bd) := by
        refine sum_le_sum fun j _ => ?_
        rw [abs_mul, abs_mul]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hBd _) (abs_nonneg _)) (abs_nonneg _)
    _ = |c.η| * ((∑ j, |c.xs b j|) * Bd) := by
        rw [← sum_mul]
        ring

section Pos

variable {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B} {e : PExpr 1} (H : PairHyp c e Fs Gs) {a : ℕ}

lemma sh1_zero (b : ℕ) (hda : d ≤ a) (ξ : Fin a → ℝ) :
    sh1 c T Fs Gs a 0 b ξ = ∑ k : Fin d, c.xs b k * ξ ⟨k, lt_of_lt_of_le k.isLt hda⟩ := by
  unfold sh1 h1 h1of
  refine sum_congr rfl fun k _ => ?_
  rw [hh_zero, piv_row_first c T Fs Gs (k := k) (by omega) (lt_of_lt_of_le k.isLt hda)]

/-- Along a coordinate j of the first layer, h1_(0,b) is affine with slope x_(b,j). -/
lemma sh1_zero_affine (b : ℕ) (hda : d ≤ a) (ξ : Fin a → ℝ) (j : Fin d) :
    ∃ α : ℝ, ∀ x, sh1 c T Fs Gs a 0 b (Function.update ξ ⟨j, lt_of_lt_of_le j.isLt hda⟩ x) = α + c.xs b j * x := by
  refine ⟨∑ k : Fin d, c.xs b k * (if k = j then 0 else ξ ⟨k, lt_of_lt_of_le k.isLt hda⟩), fun x => ?_⟩
  rw [sh1_zero b hda]
  have hterm : ∀ k : Fin d, c.xs b k * Function.update ξ ⟨j, lt_of_lt_of_le j.isLt hda⟩ x
      ⟨k, lt_of_lt_of_le k.isLt hda⟩
      = c.xs b k * (if k = j then 0 else ξ ⟨k, lt_of_lt_of_le k.isLt hda⟩) + if k = j then c.xs b k * x else 0 := by
    intro k
    rw [Function.update_apply]
    by_cases hkj : k = j
    · subst hkj
      simp
    · have : (⟨k, lt_of_lt_of_le k.isLt hda⟩ : Fin a) ≠ ⟨j, lt_of_lt_of_le j.isLt hda⟩ := fun h =>
        hkj (Fin.ext (Fin.mk.inj h))
      simp [hkj, this]
  rw [sum_congr rfl fun k _ => hterm k, sum_add_distrib, sum_ite_eq' (univ : Finset (Fin d)) j]
  simp

include H in
/-- **P(h1_(s,b) > R) > 0** at any stage that reads the coordinates bI s' b, s' < s. -/
lemma pos_h1_R {b : ℕ} (hx : ∃ j : Fin d, c.xs b j ≠ 0) (hda : d ≤ a) :
    ∀ s, (∀ s' < s, bI c.B d s' b < a) → ∀ R : ℝ, stdPi a {ξ | R < sh1 c T Fs Gs a s b ξ} ≠ 0 := by
  intro s
  induction s with
  | zero =>
      intro _ R
      obtain ⟨j0, hj0⟩ := hx
      refine stdPi_pos_of_sections ⟨j0, lt_of_lt_of_le j0.isLt hda⟩
        (measurableSet_lt measurable_const (meas_sh1 H a 0 b)) MeasurableSet.univ (fun _ _ => by simp) (by simp)
        fun ξ _ => ?_
      obtain ⟨α, hα⟩ := sh1_zero_affine (T := T) (Fs := Fs) (Gs := Gs) b hda ξ j0
      have e' : {x : ℝ | Function.update ξ ⟨j0, lt_of_lt_of_le j0.isLt hda⟩ x ∈ {ξ | R < sh1 c T Fs Gs a 0 b ξ}}
          = {x : ℝ | 0 < c.xs b j0 * x + (α - R)} := by
        ext x
        change R < sh1 c T Fs Gs a 0 b (Function.update ξ _ x) ↔ 0 < c.xs b j0 * x + (α - R)
        rw [hα]
        constructor <;> intro hx <;> linarith
      rw [e']
      exact volume_affine_pos_ne hj0
  | succ s ih =>
      intro hp R
      have hjlt : bI c.B d s b < a := hp s (Nat.lt_succ_self s)
      obtain ⟨Bd, hBd0, hBd⟩ := AdamMlp.adS_bound H.hc.ad.β₂pos H.hc.ad.β₂lt H.hc.ad.εpos (c := c.ad) (s + 1)
      set j : Fin a := ⟨bI c.B d s b, hjlt⟩
      set M : ℝ := |c.η| * ((∑ k, |c.xs b k|) * Bd) with hM
      have hA := ih (fun s' hs' => hp s' (Nat.lt_succ_of_lt hs')) (R + M)
      refine stdPi_pos_of_sections j (measurableSet_lt measurable_const (meas_sh1 H a (s + 1) b))
        (measurableSet_lt measurable_const (meas_sh1 H a s b)) (fun ξ x => ?_) hA fun ξ hξ => ?_
      · change R + M < sh1 c T Fs Gs a s b (Function.update ξ j x) ↔ R + M < sh1 c T Fs Gs a s b ξ
        rw [sh1_update_ge ξ j x s b (by show sI c.B d s ≤ bI c.B d s b; unfold sI bI; omega)]
      · replace hξ : R + M < sh1 c T Fs Gs a s b ξ := hξ
        have hall : {x : ℝ | Function.update ξ j x ∈ {ξ | R < sh1 c T Fs Gs a (s + 1) b ξ}} = Set.univ := by
          refine Set.eq_univ_of_forall fun x => ?_
          have h0 := sh1_update_ge ξ j x s b (by show sI c.B d s ≤ bI c.B d s b; unfold sI bI; omega) (c := c) (T := T)
            (Fs := Fs) (Gs := Gs)
          have := (abs_le.1 (h1_succ_dev (c := c) (t := s) hBd (pRow c T Fs Gs a (Function.update ξ j x))
            (sEv c T Fs Gs a (Function.update ξ j x)) b)).1
          change R < h1 c _ _ (s + 1) b
          change _ = h1 c _ _ s b at h0
          linarith
        rw [hall]
        simp

end Pos

/-! ### The hypotheses and the layout of the classes -/

/-- The hypotheses of the relu no-atom discharge: relu, act' = heav, ℓ'_b Lipschitz and never 0, η ≠ 0, 0 ≤ β₁ < 1,
    0 < β₂ < 1, ε > 0, every input nonzero, disjoint supports. The disjointness is a proof device of unknown
    necessity; with the inputs nonzero it forces B ≤ d. -/
structure ReluDisj (c : Cfg d) : Prop where
  act : c.act = Ops.relu
  dact : c.dact = heav
  dl : ∀ b < c.B, Lip (c.dl b)
  ne : ∀ b < c.B, ∀ f, c.dl b f ≠ 0
  η : c.η ≠ 0
  β₁0 : 0 ≤ c.β₁
  β₁lt : c.β₁ < 1
  β₂pos : 0 < c.β₂
  β₂lt : c.β₂ < 1
  εpos : 0 < c.ε
  x : ∀ b < c.B, c.xs b ≠ 0
  disj : DisjSupp c

section Relu

variable {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

lemma ReluDisj.regA (R : ReluDisj c) : RegA c := ⟨R.act ▸ lip_relu, R.dl, R.β₂pos, R.β₂lt, R.εpos⟩

/-- relu' = 1[· > 0] is the expression step(var 0). -/
lemma ReluDisj.hde (R : ReluDisj c) (x : ℝ) : (PExpr.step (.var 0) : PExpr 1).eval ![x] = c.dact x := by
  rw [R.dact]
  rfl

/-- The Lipschitz pair with act' = step(var 0). -/
lemma ReluDisj.pair (R : ReluDisj c) (hF : OuterPL Fs) (hG : OuterPL Gs) :
    PairHyp c (.step (.var 0)) Fs Gs := ⟨R.regA, trivial, R.hde, hF, hG⟩

lemma ReluDisj.supp (R : ReluDisj c) {b : ℕ} (hb : b < c.B) : ∃ j : Fin d, c.xs b j ≠ 0 := by
  by_contra h
  push Not at h
  exact R.x b hb (funext h)

lemma inp_fI' (R : ReluDisj c) {t b u : ℕ} (hb : b < c.B) (hu : u = fI c.B d t b) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
        (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
      = Ops.relu (sh1 c T Fs Gs u t b ξ) := by
  rw [piv_inp]
  have h := phiRow_fI c hb t (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u))
  rw [← hu] at h
  rw [h]
  unfold x1
  rw [R.act]

lemma inp_bI' {t b u : ℕ} (hb : b < c.B) (hu : u = bI c.B d t b) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
        (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
      = dd c (pRow c T Fs Gs u ξ) (sEv c T Fs Gs u ξ) t b := by
  rw [piv_inp]
  have h := phiRow_bI c hb t (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u))
  rw [← hu] at h
  exact h

/-! ### The transposed use of a slot -/

/-- **The transposed use of slot (t, b) has a nonzero pivot** when the forward use of the slot and every earlier
    transposed use have (ℓ'_b never 0). -/
theorem relu_piv_bwd (R : ReluDisj c) (H : PairHyp c (.step (.var 0)) Fs Gs) {t b : ℕ} (htT : t ≤ T) (hb : b < c.B)
    (hF : pPiv c T Fs Gs (fI c.B d t b))
    (hprevT : ∀ t' ≤ T, ∀ b' < c.B, t' * c.B + b' < t * c.B + b → pPiv c T Fs Gs (bI c.B d t' b')) :
    pPiv c T Fs Gs (bI c.B d t b) := by
  have hBK : bI c.B d t b < K c.B d T := bI_lt_K htT hb
  have hjlt : fI c.B d t b < bI c.B d t b := by unfold fI bI; omega
  set u := bI c.B d t b with hu
  have hdu : d < u := by rw [hu]; unfold bI; omega
  set j : Fin u := ⟨fI c.B d t b, hjlt⟩ with hjdef
  have hL : GenX.pg (pTh c T Fs Gs u) 0 (fI c.B d t b) (fI c.B d t b) ≠ 0 := piv_slope_pw H.prog hjlt hF
  have hcls : ∀ s < u, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) u →
      ∃ t' b', t' ≤ T ∧ b' < c.B ∧ s = bI c.B d t' b' ∧ t' * c.B + b' < t * c.B + b := by
    intro s hs hcl
    obtain ⟨-, htr⟩ := (cls_eq_iff (aMat c.B d T) (aTr d)).1 hcl
    rw [aTr_bI] at htr
    obtain ⟨t', b', ht', hb', hst⟩ := tr_decomp (hs.trans hBK) htr
    refine ⟨t', b', ht', hb', hst, ?_⟩
    have hs' : s < bI c.B d t b := hs
    unfold bI at hs' hst
    omega
  have hprev : ∀ s < u, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) u →
      cholRec (cls (aMat c.B d T) (aTr d)) (GenX.gramG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) s
        (pTh c T Fs Gs s)) s s ≠ 0 := by
    intro s hs hcl
    obtain ⟨t', b', ht', hb', hst, hlt⟩ := hcls s hs hcl
    rw [hst]
    exact hprevT t' ht' b' hb' hlt
  have hj : ∀ s < u, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) u → s < j := by
    intro s hs hcl
    obtain ⟨t', b', ht', hb', hst, hlt⟩ := hcls s hs hcl
    show s < fI c.B d t b
    unfold bI at hst
    unfold fI
    omega
  obtain ⟨Bv, hBv0, hBv⟩ := AdamMlp.Uf_bound H.hc.ad t
  have hne1 : (⟨d, hdu⟩ : Fin u) ≠ j := by
    intro h
    have := congrArg Fin.val h
    simp only [hjdef] at this
    unfold fI at this
    omega
  refine piv_of_resid_pos H.prog hBK hprev ?_
  have hAm : MeasurableSet {ξ : Fin u → ℝ | |c.η| * Bv < ξ ⟨d, hdu⟩} :=
    measurableSet_lt measurable_const (measurable_pi_apply _)
  have hApos : stdPi u {ξ : Fin u → ℝ | |c.η| * Bv < ξ ⟨d, hdu⟩} ≠ 0 := by
    refine stdPi_pos_of_sections (⟨d, hdu⟩ : Fin u) hAm MeasurableSet.univ (fun _ _ => by simp) (by simp)
      fun ξ _ => ?_
    have e : {x : ℝ | Function.update ξ (⟨d, hdu⟩ : Fin u) x ∈ {ξ : Fin u → ℝ | |c.η| * Bv < ξ ⟨d, hdu⟩}}
        = {x : ℝ | 0 < 1 * x + (-(|c.η| * Bv))} := by
      ext x
      change |c.η| * Bv < Function.update ξ (⟨d, hdu⟩ : Fin u) x ⟨d, hdu⟩ ↔ 0 < 1 * x + (-(|c.η| * Bv))
      rw [Function.update_self]
      constructor <;> intro hx <;> linarith
    rw [e]
    exact volume_affine_pos_ne one_ne_zero
  refine stdPi_pos_of_sections j ((meas_res H.prog u) (measurableSet_singleton 0).compl) hAm
    (fun ξ x => ?_) hApos fun ξ hξ => ?_
  · change |c.η| * Bv < Function.update ξ j x ⟨d, hdu⟩ ↔ |c.η| * Bv < ξ ⟨d, hdu⟩
    rw [Function.update_of_ne hne1]
  · replace hξ : |c.η| * Bv < ξ ⟨d, hdu⟩ := hξ
    have hone : pRow c T Fs Gs u ξ d = ξ ⟨d, hdu⟩ := piv_row_first c T Fs Gs (k := d) (by omega) hdu ξ
    have hv0 : vv c (pRow c T Fs Gs u ξ) (sEv c T Fs Gs u ξ) t ≠ 0 := by
      have hvv : vv c (pRow c T Fs Gs u ξ) (sEv c T Fs Gs u ξ) t
          = pRow c T Fs Gs u ξ d - c.η * AdamMlp.Uf c.ad t (fun r : Fin t => gV c (pRow c T Fs Gs u ξ)
              (sEv c T Fs Gs u ξ) r) := rfl
      rw [hvv, hone]
      have hb' : |c.η * AdamMlp.Uf c.ad t (fun r : Fin t => gV c (pRow c T Fs Gs u ξ) (sEv c T Fs Gs u ξ) r)|
          ≤ |c.η| * Bv := by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (hBv _) (abs_nonneg _)
      have := (abs_le.1 hb').2
      intro h0
      linarith
    set r0 := pRow c T Fs Gs u ξ
    set mo := pMom c T Fs Gs u
    set L := GenX.pg (pTh c T Fs Gs u) 0 (fI c.B d t b) (fI c.B d t b) with hLdef
    have hdd : ∀ x : ℝ, dd c (pRow c T Fs Gs u (Function.update ξ j x)) (sEv c T Fs Gs u (Function.update ξ j x)) t b
        = c.dl b (idealZ c Fs Gs r0 mo (eO c.B t b)) * vv c r0 (idealZ c Fs Gs r0 mo) t
          * heav (L * x + (h2 c r0 (idealZ c Fs Gs r0 mo) t b - L * ξ j)) := by
      intro x
      have hsh := piv_shift_fI (c := c) (Fs := Fs) (Gs := Gs) r0 (pRow c T Fs Gs u (Function.update ξ j x)) mo t b
        (L * (x - ξ j)) (fun i hi => (piv_row_update_lt ξ j x hi).symm) (piv_row_update_self ξ j x)
      unfold dd sEv
      rw [hsh.1, hsh.2.1, hsh.2.2, R.dact]
      congr 2
      ring
    have e : {x : ℝ | Function.update ξ j x ∈ {ξ | resStar (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs)
        (idealPsi c Fs Gs) (K c.B d T) u ξ ≠ 0}}
        = {x : ℝ | c.dl b (idealZ c Fs Gs r0 mo (eO c.B t b)) * vv c r0 (idealZ c Fs Gs r0 mo) t
            * heav (L * x + (h2 c r0 (idealZ c Fs Gs r0 mo) t b - L * ξ j))
          - (GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
            (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
          - resStar (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) u ξ)
            ≠ 0} := by
      ext x
      change resStar _ _ _ _ _ _ u (Function.update ξ j x) ≠ 0 ↔ _
      rw [resStar_update (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) j hj ξ x,
        inp_bI' hb hu (Function.update ξ j x), hdd x]
      exact Iff.rfl
    rw [e]
    have hdl0 : c.dl b (idealZ c Fs Gs r0 mo (eO c.B t b)) ≠ 0 := R.ne b hb _
    exact vol_heav_ne (mul_ne_zero hdl0 hv0) hL

/-! ### The forward use of a slot -/

/-- The inputs of the earlier forward uses of the class do not move with a coordinate j of the driving row when the
    pre-activations h1_(t',b') of the earlier slots do not. -/
lemma fwd_inputs_fixed {t b u : ℕ} (htT : t ≤ T) (hb : b < c.B) (hu : u = fI c.B d t b) (ξ : Fin u → ℝ)
    (j : Fin u) (x : ℝ)
    (hfix : ∀ t' b', b' < c.B → t' * c.B + b' < t * c.B + b →
      sh1 c T Fs Gs u t' b' (Function.update ξ j x) = sh1 c T Fs Gs u t' b' ξ) :
    ∀ s < u, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) u →
      GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u s
          (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u)
            (Function.update ξ j x))
        = GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u s
          (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ) := by
  intro s hs hcl
  obtain ⟨hm, htr⟩ := (cls_eq_iff (aMat c.B d T) (aTr d)).1 hcl
  rw [hu, aMat_fI] at hm
  rw [hu, aTr_fI] at htr
  have hFK : u < K c.B d T := by rw [hu]; exact fI_lt_K htT hb
  obtain ⟨t', b', ht', hb', hst⟩ := fw_decomp (hs.trans hFK) hm htr
  have hlt : t' * c.B + b' < t * c.B + b := by
    have hs' : s < fI c.B d t b := hu ▸ hs
    unfold fI at hs' hst
    omega
  have hle : fI c.B d t' b' ≤ u := by
    rw [hu]
    unfold fI
    omega
  subst hst
  rw [inp_fwd c.Bpos hb' hle, inp_fwd c.Bpos hb' hle]
  change c.act (sh1 c T Fs Gs u t' b' (Function.update ξ j x)) = c.act (sh1 c T Fs Gs u t' b' ξ)
  rw [hfix t' b' hb' hlt]

/-- **h1_(t'+1,b) along the coordinate j = bI t' b of the driving row** (on {h1_(t',b) > 0}): the one-row recursion
    with the newest gradient entry affine in the coordinate. -/
lemma sh1_succ_update (R : ReluDisj c) {a b t' : ℕ} (hb : b < c.B) (ξ : Fin a → ℝ) (j : Fin a)
    (hj : (j : ℕ) = bI c.B d t' b) (hpos : 0 < sh1 c T Fs Gs a t' b ξ) (x : ℝ) :
    sh1 c T Fs Gs a (t' + 1) b (Function.update ξ j x)
      = sh1 c T Fs Gs a t' b ξ - c.η * AdamMlp.adSw c.ad (c.xs b)
        (fun r : Fin (t' + 1) => if (r : ℕ) = t' then
            (sd1 c T Fs Gs a t' b ξ + GenX.pg (pTh c T Fs Gs a) 0 j j * (x - ξ j)) / c.B
          else AdamMlp.gEnt (fun r => sh1 c T Fs Gs a r b ξ) (fun r => sd1 c T Fs Gs a r b ξ / c.B) r) := by
  have hsI : ∀ r ≤ t', sI c.B d r ≤ j := fun r hr => by
    have := sI_mono (B := c.B) (d := d) hr
    have := sI_le_fI (B := c.B) (d := d) t' b
    unfold fI bI at *
    omega
  have e : (fun r : Fin (t' + 1) => AdamMlp.gEnt (fun r => sh1 c T Fs Gs a r b (Function.update ξ j x))
        (fun r => sd1 c T Fs Gs a r b (Function.update ξ j x) / c.B) r)
      = fun r : Fin (t' + 1) => if (r : ℕ) = t' then
            (sd1 c T Fs Gs a t' b ξ + GenX.pg (pTh c T Fs Gs a) 0 j j * (x - ξ j)) / c.B
          else AdamMlp.gEnt (fun r => sh1 c T Fs Gs a r b ξ) (fun r => sd1 c T Fs Gs a r b ξ / c.B) r := by
    funext r
    have hr := r.isLt
    simp only [AdamMlp.gEnt]
    rw [sh1_update_ge ξ j x r b (hsI r (by omega))]
    split_ifs with hrt
    · rw [hrt] at *
      rw [sd1_update_self ξ j x hj]
      have : heav (sh1 c T Fs Gs a t' b ξ) = 1 := by simp [heav, hpos]
      rw [this, mul_one]
    · rw [sd1_update_lt ξ j x (by rw [hj]; unfold bI; have := slot_lt (B := c.B) (r := r) (t := t') (b := b) (by omega) hb; omega)]
  have h := h1_rec_disj R.dact R.disj hb (pRow c T Fs Gs a (Function.update ξ j x))
    (sEv c T Fs Gs a (Function.update ξ j x)) t'
  change h1 c _ _ (t' + 1) b = h1 c _ _ t' b - c.η * AdamMlp.adSw c.ad (c.xs b) _ at h
  change h1 c _ _ (t' + 1) b = _
  rw [h]
  change sh1 c T Fs Gs a t' b (Function.update ξ j x) - c.η * AdamMlp.adSw c.ad (c.xs b)
    (fun r : Fin (t' + 1) => AdamMlp.gEnt (fun r => sh1 c T Fs Gs a r b (Function.update ξ j x))
        (fun r => sd1 c T Fs Gs a r b (Function.update ξ j x) / c.B) r) = _
  rw [e, sh1_update_ge ξ j x t' b (hsI t' le_rfl)]

/-- **The forward use of slot (t, b) has a nonzero pivot** when the forward uses of the earlier slots and (t ≥ 1) the
    transposed use of the previous step of the same sample have. -/
theorem relu_piv_fwd (R : ReluDisj c) (H : PairHyp c (.step (.var 0)) Fs Gs) {t b : ℕ} (htT : t ≤ T) (hb : b < c.B)
    (hprevF : ∀ t' ≤ T, ∀ b' < c.B, t' * c.B + b' < t * c.B + b → pPiv c T Fs Gs (fI c.B d t' b'))
    (hslope : ∀ t0, t = t0 + 1 → pPiv c T Fs Gs (bI c.B d t0 b)) : pPiv c T Fs Gs (fI c.B d t b) := by
  have hFK : fI c.B d t b < K c.B d T := fI_lt_K htT hb
  set u := fI c.B d t b with hu
  have hcls : ∀ s < u, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) u →
      ∃ t' b', t' ≤ T ∧ b' < c.B ∧ s = fI c.B d t' b' ∧ t' * c.B + b' < t * c.B + b := by
    intro s hs hcl
    obtain ⟨hm, htr⟩ := (cls_eq_iff (aMat c.B d T) (aTr d)).1 hcl
    rw [hu, aMat_fI] at hm
    rw [hu, aTr_fI] at htr
    obtain ⟨t', b', ht', hb', hst⟩ := fw_decomp (hs.trans hFK) hm htr
    refine ⟨t', b', ht', hb', hst, ?_⟩
    have hs' : s < fI c.B d t b := hs
    unfold fI at hs' hst
    omega
  have hprev : ∀ s < u, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) u → pPiv c T Fs Gs s := by
    intro s hs hcl
    obtain ⟨t', b', ht', hb', hst, hlt⟩ := hcls s hs hcl
    rw [hst]
    exact hprevF t' ht' b' hb' hlt
  refine piv_of_resid_pos H.prog hFK hprev ?_
  have hmres : MeasurableSet {ξ : Fin u → ℝ | resStar (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs)
      (idealPsi c Fs Gs) (K c.B d T) u ξ ≠ 0} := (meas_res H.prog u) (measurableSet_singleton 0).compl
  rcases Nat.eq_zero_or_pos t with h0 | hpos
  · -- t = 0: along a coordinate j0 of the support of x_b
    subst h0
    obtain ⟨j0, hj0⟩ := R.supp hb
    have hju : (j0 : ℕ) < u := by have := j0.isLt; rw [hu]; unfold fI; omega
    have hda : d ≤ u := by rw [hu]; unfold fI; omega
    set j : Fin u := ⟨j0, hju⟩ with hjdef
    refine stdPi_pos_of_sections j hmres MeasurableSet.univ (fun _ _ => by simp) (by simp) fun ξ _ => ?_
    obtain ⟨α, hα⟩ := sh1_zero_affine (T := T) (Fs := Fs) (Gs := Gs) b hda ξ j0
    have hfix : ∀ x, ∀ t' b', b' < c.B → t' * c.B + b' < 0 * c.B + b →
        sh1 c T Fs Gs u t' b' (Function.update ξ j x) = sh1 c T Fs Gs u t' b' ξ := by
      intro x t' b' hb' hlt
      have ht0 : t' = 0 := by
        by_contra hne
        have := Nat.mul_le_mul_right c.B (Nat.pos_of_ne_zero hne)
        omega
      subst ht0
      have hbb : b' < b := by omega
      have hz : c.xs b' j0 = 0 := by
        have := R.disj b hb b' hb' (by omega) j0
        exact (mul_eq_zero.1 this).resolve_left hj0
      obtain ⟨α', hα'⟩ := sh1_zero_affine (T := T) (Fs := Fs) (Gs := Gs) b' hda ξ j0
      have h1 := hα' x
      have h2 := hα' (ξ ⟨j0, hju⟩)
      rw [Function.update_eq_self] at h2
      rw [h1, hz, zero_mul, add_zero]
      rw [h2, hz, zero_mul, add_zero]
    have e : {x : ℝ | Function.update ξ j x ∈ {ξ : Fin u → ℝ | resStar (aMat c.B d T) (aTr d) (fun _ => 1)
        (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) u ξ ≠ 0}}
        = {x : ℝ | Ops.relu (c.xs b j0 * x + α) - (GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
            (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
          - resStar (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) u ξ)
            ≠ 0} := by
      ext x
      change resStar _ _ _ _ _ _ u (Function.update ξ j x) ≠ 0 ↔ _
      rw [resStar_update_inp ξ j x (fwd_inputs_fixed htT hb hu ξ j x (hfix x)),
        inp_fI' R hb hu (Function.update ξ j x)]
      rw [hα x, add_comm α]
      exact Iff.rfl
    rw [e]
    exact vol_relu_ne hj0
  · -- t = t0 + 1: along the coordinate of the transposed use bI t0 b of the same sample
    obtain ⟨t0, rfl⟩ : ∃ t0, t = t0 + 1 := ⟨t - 1, by omega⟩
    have hmul : (t0 + 1) * c.B = t0 * c.B + c.B := Nat.succ_mul t0 c.B
    have hjlt : bI c.B d t0 b < u := by rw [hu]; unfold bI fI; have := c.Bpos; omega
    have hda : d ≤ u := by rw [hu]; unfold fI; omega
    set j : Fin u := ⟨bI c.B d t0 b, hjlt⟩ with hjdef
    have hL : GenX.pg (pTh c T Fs Gs u) 0 (bI c.B d t0 b) (bI c.B d t0 b) ≠ 0 :=
      piv_slope_pw H.prog hjlt (hslope t0 rfl)
    obtain ⟨Bd, hBd0, hBd⟩ := AdamMlp.adS_bound H.hc.ad.β₂pos H.hc.ad.β₂lt H.hc.ad.εpos (c := c.ad) (t0 + 1)
    set M : ℝ := |c.η| * ((∑ k, |c.xs b k|) * Bd) with hM
    have hM0 : 0 ≤ M := by positivity
    have hsI : ∀ r ≤ t0, sI c.B d r ≤ bI c.B d t0 b := fun r hr => by
      have := sI_mono (B := c.B) (d := d) hr
      have := sI_le_fI (B := c.B) (d := d) t0 b
      unfold fI bI at *
      omega
    have hA := pos_h1_R (T := T) H (R.supp hb) hda t0 (fun s' hs' => by
      rw [hu]
      unfold bI fI
      have := slot_lt (B := c.B) (r := s') (t := t0 + 1) (b := b) (by omega) hb
      omega) M
    refine stdPi_pos_of_sections j hmres (measurableSet_lt measurable_const (meas_sh1 H u t0 b))
      (fun ξ x => ?_) hA fun ξ hξ => ?_
    · change M < sh1 c T Fs Gs u t0 b (Function.update ξ j x) ↔ M < sh1 c T Fs Gs u t0 b ξ
      rw [sh1_update_ge ξ j x t0 b (hsI t0 le_rfl)]
    · replace hξ : M < sh1 c T Fs Gs u t0 b ξ := hξ
      have hpos0 : 0 < sh1 c T Fs Gs u t0 b ξ := lt_of_le_of_lt hM0 hξ
      set L := GenX.pg (pTh c T Fs Gs u) 0 (bI c.B d t0 b) (bI c.B d t0 b) with hLdef
      set g0 : Fin (t0 + 1) → ℝ := fun r => AdamMlp.gEnt (fun r => sh1 c T Fs Gs u r b ξ)
        (fun r => sd1 c T Fs Gs u r b ξ / c.B) r with hg0
      set hist : ℝ → Fin (t0 + 1) → ℝ := fun y r => if (r : ℕ) = t0 then y else g0 r with hhist
      set hY : ℝ → ℝ := fun y => sh1 c T Fs Gs u t0 b ξ - c.η * AdamMlp.adSw c.ad (c.xs b) (hist y) with hYdef
      set y : ℝ → ℝ := fun x => (sd1 c T Fs Gs u t0 b ξ + L * (x - ξ j)) / c.B with hy
      have hh : ∀ x, sh1 c T Fs Gs u (t0 + 1) b (Function.update ξ j x) = hY (y x) := fun x =>
        sh1_succ_update R hb ξ j rfl hpos0 x
      have hYc : Continuous hY := by
        have hhc : Continuous hist := continuous_pi fun r => by
          simp only [hhist]
          split_ifs
          · exact continuous_id
          · exact continuous_const
        exact continuous_const.sub (continuous_const.mul ((continuous_adSw (c.xs b) H.hc.ad (t0 + 1)).comp hhc))
      have hYpos : ∀ y, 0 < hY y := fun y => by
        have hb' : |c.η * AdamMlp.adSw c.ad (c.xs b) (hist y)| ≤ M := by
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (adSw_abs_le (c.xs b) hBd _) (abs_nonneg _)
        have := (abs_le.1 hb').2
        simp only [hYdef]
        linarith
      have hne : hY 1 ≠ hY (-1) := by
        intro h
        refine adSw_newest_ne (c.xs b) H.hc.ad R.β₁0 R.β₁lt (by
          obtain ⟨j0, hj0⟩ := R.supp hb
          exact ⟨j0, hj0⟩) g0 (a := 1) one_ne_zero ?_
        have h' : c.η * AdamMlp.adSw c.ad (c.xs b) (hist 1) = c.η * AdamMlp.adSw c.ad (c.xs b) (hist (-1)) := by
          simp only [hYdef] at h
          linarith
        exact mul_left_cancel₀ R.η h'
      have hB0 : (0 : ℝ) < c.B := Nat.cast_pos.2 c.Bpos
      have hx1 : y (ξ j + (c.B - sd1 c T Fs Gs u t0 b ξ) / L) = 1 := by
        simp only [hy]
        field_simp
        ring
      have hx2 : y (ξ j + (-c.B - sd1 c T Fs Gs u t0 b ξ) / L) = -1 := by
        simp only [hy]
        field_simp
        ring
      have hc2 : Continuous fun x : ℝ => hY (y x) := hYc.comp (by simp only [hy]; fun_prop)
      have hne' : hY (y (ξ j + (c.B - sd1 c T Fs Gs u t0 b ξ) / L))
          ≠ hY (y (ξ j + (-c.B - sd1 c T Fs Gs u t0 b ξ) / L)) := by
        rw [hx1, hx2]
        exact hne
      have hfix : ∀ x, ∀ t' b', b' < c.B → t' * c.B + b' < (t0 + 1) * c.B + b →
          sh1 c T Fs Gs u t' b' (Function.update ξ j x) = sh1 c T Fs Gs u t' b' ξ := by
        intro x t' b' hb' hlt
        have ht' : t' ≤ t0 + 1 := slot_le_of_lt hb hlt
        rcases Nat.lt_or_ge t' (t0 + 1) with h | h
        · exact sh1_update_ge ξ j x t' b' (le_trans (sI_mono (B := c.B) (d := d) (by omega)) (hsI t0 le_rfl))
        · have h' : t' = t0 + 1 := by omega
          subst h'
          refine sh1_update_disj R.dact R.disj hb' ξ j x (by show d ≤ bI c.B d t0 b; unfold bI; omega) fun r hr => ?_
          have := slot_aux (B := c.B) (b := b) hb' hr ht' hlt
          show bI c.B d r b' < bI c.B d t0 b
          unfold bI
          omega
      have e : {x : ℝ | Function.update ξ j x ∈ {ξ : Fin u → ℝ | resStar (aMat c.B d T) (aTr d) (fun _ => 1)
          (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) u ξ ≠ 0}}
          = {x : ℝ | (fun x : ℝ => hY (y x)) x - (GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
              (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
            - resStar (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) u ξ)
              ≠ 0} := by
        ext x
        change resStar _ _ _ _ _ _ u (Function.update ξ j x) ≠ 0 ↔ _
        rw [resStar_update_inp ξ j x (fwd_inputs_fixed htT hb hu ξ j x (hfix x)),
          inp_fI' R hb hu (Function.update ξ j x), hh x, Ops.relu_real, max_eq_left (hYpos _).le]
        exact Iff.rfl
      rw [e]
      exact vol_ne_of_cont hc2 hne' _

/-- **Every pivot of W used in a slot is nonzero** (forward and transposed use of every slot t ≤ T, b < B). -/
theorem relu_piv_all (R : ReluDisj c) (H : PairHyp c (.step (.var 0)) Fs Gs) :
    ∀ t ≤ T, ∀ b < c.B, pPiv c T Fs Gs (fI c.B d t b) ∧ pPiv c T Fs Gs (bI c.B d t b) := by
  have key : ∀ p t b, t * c.B + b = p → t ≤ T → b < c.B →
      pPiv c T Fs Gs (fI c.B d t b) ∧ pPiv c T Fs Gs (bI c.B d t b) := by
    intro p
    induction p using Nat.strong_induction_on with
    | _ p ih =>
    intro t b hp htT hb
    have hF : pPiv c T Fs Gs (fI c.B d t b) :=
      relu_piv_fwd R H htT hb (fun t' ht' b' hb' hlt => (ih _ (hp ▸ hlt) t' b' rfl ht' hb').1)
        fun t0 ht0 => (ih (t0 * c.B + b) (by subst ht0; rw [Nat.succ_mul] at hp; have := c.Bpos; omega) t0 b rfl
          (by omega) hb).2
    exact ⟨hF, relu_piv_bwd R H htT hb hF fun t' ht' b' hb' hlt => (ih _ (hp ▸ hlt) t' b' rfl ht' hb').2⟩
  exact fun t htT b hb => key _ t b rfl htT hb

end Relu

end TensorEngine.Programs.AdamBatch
