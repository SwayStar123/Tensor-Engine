/- The limit pivots of the uses of W in the ideal Adam program (`idealPhi`, `idealPsi`), by the argument
   of `General/X/MlpT.lean` (`t_pivots`): the first forward use fI 0 and the first transposed use bI 0 are
   first-of-class pivots (`GenX.pivot_first_ne`); from step 1 on they are later-use pivots (`pivot_ne_of_dep`). -/
import TensorEngine.Proofs.Programs.Adam.Consistent
import TensorEngine.Proofs.Programs.Adam.IdealPL
import TensorEngine.Proofs.Programs.Adam.Exec
import TensorEngine.Proofs.Programs.General.X.MPivot

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX

/-! ### Classes and first uses -/

section Cls

variable (T : ℕ)

lemma piv_aMat_ne_zero {k : ℕ} (hk : k < K T) (h : ¬ IsW k) : (aMat T k : ℕ) = k + 1 := by
  unfold aMat
  rw [if_neg h]
  simp only
  unfold K at hk ⊢
  omega

lemma piv_K_ge (T : ℕ) : 4 ≤ K T := by unfold K; omega

/-- The class of instruction k (< K T) equals that of bI t iff k is a transposed use of W. -/
lemma piv_cls_bI {k t : ℕ} (hk : k < K T) (hc : cls (aMat T) aTr k = cls (aMat T) aTr (bI t)) :
    2 ≤ k ∧ (k - 2) % 3 = 2 := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff (aMat T) aTr).1 hc
  rw [aMat_bI, aTr_bI] at *
  by_cases hW : IsW k
  · unfold aTr at htr
    simp only [decide_eq_true_eq] at htr
    exact htr
  · have := piv_aMat_ne_zero T hk hW
    rw [hm] at this
    simp at this

/-- The class of instruction k (< K T) equals that of fI t iff k is a forward use of W. -/
lemma piv_cls_fI {k t : ℕ} (hk : k < K T) (hc : cls (aMat T) aTr k = cls (aMat T) aTr (fI t)) :
    2 ≤ k ∧ (k - 2) % 3 = 0 := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff (aMat T) aTr).1 hc
  rw [aMat_fI, aTr_fI] at *
  by_cases hW : IsW k
  · unfold aTr at htr
    unfold IsW at hW
    simp only [decide_eq_false_iff_not, not_and] at htr
    have := htr hW.1
    omega
  · have := piv_aMat_ne_zero T hk hW
    rw [hm] at this
    simp at this

lemma piv_first_two {k : ℕ} (hk : k < 2) : ∀ s < k, cls (aMat T) aTr s ≠ cls (aMat T) aTr k := by
  intro s hs hc
  obtain ⟨hm, -⟩ := (cls_eq_iff (aMat T) aTr).1 hc
  have h1 := piv_aMat_ne_zero T (show s < K T by have := piv_K_ge T; omega) (by unfold IsW; omega)
  have h2 := piv_aMat_ne_zero T (show k < K T by have := piv_K_ge T; omega) (by unfold IsW; omega)
  rw [hm] at h1
  omega

end Cls

/-! ### Rows of the limit at a stage -/

section Stage

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

/-- The limit parameters at stage u. -/
abbrev pTh (u : ℕ) : GenX.ParG u :=
  GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u

/-- The G-var row at stage u, by index. -/
abbrev pRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ :=
  eg fun i : Fin u => GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ i

/-- The stored limit moments at stage u, by index. -/
abbrev pMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => GenX.pg (pTh c T Fs Gs u) 4 b b

lemma piv_inp (u : ℕ) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u u
        (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ)
      = phiRow c u (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) := by
  unfold GenX.inpM
  rw [dif_pos le_rfl, one_mul]
  rfl

lemma piv_phi_lt_two {k : ℕ} (hk : k < 2) (m u : Fin k → ℝ) : idealPhi c Fs Gs k m u = 1 := by
  unfold idealPhi phiRow
  rw [if_neg (fun h => by omega), if_neg (fun h => by omega)]

lemma piv_gram_one {k : ℕ} (hk : k < 2) :
    GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) k (pTh c T Fs Gs k) k k = 1 := by
  unfold GenX.gramG GenX.inpM
  simp only [dif_pos le_rfl, piv_phi_lt_two c Fs Gs hk, mul_one]
  simp

/-- The first two G-vars (h1_0 = U_0 x0 and v_0) are the Gaussian coordinates ξ_0, ξ_1 at every later stage. -/
lemma piv_row_first {u k : ℕ} (hk : k < 2) (hu : k < u) (ξ : Fin u → ℝ) :
    pRow c T Fs Gs u ξ k = ξ ⟨k, hu⟩ := by
  simp only [eg, dif_pos hu]
  have hfirst : ∀ s < k, aMat T s ≠ aMat T k := fun s hs hm =>
    piv_first_two T hk s hs ((cls_eq_iff _ _).2 ⟨hm, by unfold aTr; simp only [decide_eq_decide]; omega⟩)
  rw [show (⟨k, hu⟩ : Fin u) = ⟨k, Nat.succ_le_of_lt hu⟩ from rfl,
    GenX.zG_first_use (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) hfirst u (Nat.succ_le_of_lt hu),
    GenX.pivotStar_first _ _ _ _ _ hu (piv_first_two T hk), piv_gram_one c T Fs Gs hk, Real.sqrt_one, one_mul]

end Stage

/-! ### The first transposed use: bI 0 -/

section First

variable {c : Cfg} (hc : Reg c) {T : ℕ} {Fs Gs : OuterFns} (hF : OuterPL Fs) (hG : OuterPL Gs)
include hc hF hG

/-- **The pivot of the first transposed use of W is nonzero** (ℓ' and act' never 0): its limit input
    δh2_0 = ℓ'(f*_0) v_0 act'(h2_0) with v_0 = ξ_1 is not a.e. 0. -/
theorem pivot_bI_zero (hdact : ∀ x, c.dact x ≠ 0) (hdl : ∀ f, c.dl f ≠ 0) (hT : 0 < T) :
    cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (bI 0)
      (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (bI 0))) (bI 0) (bI 0)
      ≠ 0 := by
  have hφ := jointPL_idealPhi hc hF hG
  have hfirst : ∀ s < bI 0, cls (aMat T) aTr s ≠ cls (aMat T) aTr (bI 0) := by
    intro s hs hcl
    have := piv_cls_bI T (show s < K T by unfold bI at hs; unfold K; omega) hcl
    unfold bI at hs
    omega
  refine GenX.pivot_first_ne _ _ _ _ _ hφ hfirst (fun _ => 1) ?_
  rw [piv_inp, phiRow_bI]
  unfold dd vv
  simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
  rw [piv_row_first c T Fs Gs (k := 1) (by norm_num) (by unfold bI; omega)]
  exact mul_ne_zero (mul_ne_zero (hdl _) one_ne_zero) (hdact _)

end First

/-- **The pivot of bI 0 for the consistent pair (Fstar, Gstar)**: T = 1 needs no pivot hypothesis. -/
theorem pivot_bI_zero_star {c : Cfg} (hc : Reg c) {T : ℕ} (hT : 0 < T) (hdact : ∀ x, c.dact x ≠ 0)
    (hdl : ∀ f, c.dl f ≠ 0) :
    cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T)) (bI 0)
      (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T)) (idealPsi c (Fstar c T) (Gstar c T))
        (K T) (bI 0))) (bI 0) (bI 0) ≠ 0 :=
  pivot_bI_zero hc (outerPL_star T hc).1 (outerPL_star T hc).2 hdact hdl hT

/-! ### Shifting one G-var of an ideal row -/

section Shift

variable {c : Cfg} {Fs Gs : OuterFns}

/-- Shifting the G-var of the forward use at step t (the earlier G-vars kept) shifts h2_t by δ and keeps v_t and the
    output event f_t. -/
lemma piv_shift_fI (u u' m : ℕ → ℝ) (t : ℕ) (δ : ℝ) (hu : ∀ i < fI t, u i = u' i)
    (hj : u' (fI t) = u (fI t) + δ) :
    h2 c u' (idealZ c Fs Gs u' m) t = h2 c u (idealZ c Fs Gs u m) t + δ ∧
    vv c u' (idealZ c Fs Gs u' m) t = vv c u (idealZ c Fs Gs u m) t ∧
    idealZ c Fs Gs u' m (3 * t + 1) = idealZ c Fs Gs u m (3 * t + 1) := by
  have hz : ∀ e < 3 * t + 1, idealZ c Fs Gs u m e = idealZ c Fs Gs u' m e := fun e he =>
    idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by unfold fI; omega)) (fun _ _ => rfl)
  refine ⟨?_, ?_, ?_⟩
  · unfold h2
    rw [hj, ← hz (3 * t) (by omega)]
    ring
  · exact (vv_congr _ _ _ _ t hu fun e he => hz e (by omega)).symm
  · rw [idealZ_eq, idealZ_eq]
    unfold evIdeal
    simp only [if_neg (show ¬ ((3 * t + 1) % 3 = 0) by omega), if_pos (show (3 * t + 1) % 3 = 1 by omega)]

/-- With the G-vars below the transposed use at step t kept, h1_(t+1) is h1_t − η adS of the earlier gradient history
    with the newest entry (u'(bI t) − η yB_t) act'(h1_t) (yB_t and h1_t read the kept G-vars only). -/
lemma piv_h1_succ (u u' m : ℕ → ℝ) (t : ℕ) (hu : ∀ i < bI t, u i = u' i) :
    h1 c u' (idealZ c Fs Gs u' m) (t + 1) = h1 c u (idealZ c Fs Gs u m) t
      - c.η * adS c (fun r : Fin (t + 1) => if (r : ℕ) = t then
          (u' (bI t) - c.η * idealZ c Fs Gs u m (3 * t + 2)) * c.dact (h1 c u (idealZ c Fs Gs u m) t)
        else d1 c u (idealZ c Fs Gs u m) r * c.dact (h1 c u (idealZ c Fs Gs u m) r)) := by
  have hz : ∀ e < 3 * t + 3, idealZ c Fs Gs u m e = idealZ c Fs Gs u' m e := fun e he =>
    idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by unfold bI; omega)) (fun _ _ => rfl)
  have hh : ∀ r ≤ t, h1 c u (idealZ c Fs Gs u m) r = h1 c u' (idealZ c Fs Gs u' m) r := fun r hr =>
    h1_congr _ _ _ _ r (fun i hi => hu i (by unfold fI bI at *; omega)) (fun e he => hz e (by omega))
  rw [h1_succ, ← hh t le_rfl]
  congr 2
  congr 1
  funext r
  have hr := r.isLt
  rw [← hh r (by omega)]
  split_ifs with h
  · unfold d1
    rw [show (r : ℕ) = t from h, hz _ (by omega)]
  · unfold d1
    rw [hu (bI r) (by unfold bI; omega), hz _ (by omega)]

end Shift

/-! ### Adam's update separates the sign of the newest gradient entry -/

lemma piv_ema_split (β : ℝ) {t : ℕ} (g : Fin (t + 1) → ℝ) :
    ema β g = (∑ r : Fin t, (1 - β) * β ^ (t - (r : ℕ)) * g (Fin.castSucc r)) + (1 - β) * g (Fin.last t) := by
  unfold ema
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last, show t + 1 - 1 - t = 0 by omega, pow_zero, mul_one,
    show ∀ r : ℕ, t + 1 - 1 - r = t - r from fun r => by omega]

/-- For 0 ≤ β₁ < 1 (and Reg), Adam's update of a history differs when the newest entry a ≠ 0 is replaced by −a. -/
lemma piv_adS_flip {c : Cfg} (hc : Reg c) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) {t : ℕ} (g : Fin (t + 1) → ℝ)
    {a : ℝ} (ha : a ≠ 0) :
    adS c (fun r => if (r : ℕ) = t then a else g r) ≠ adS c (fun r => if (r : ℕ) = t then -a else g r) := by
  unfold adS Training.adamUpd
  rw [piv_ema_split, piv_ema_split, piv_ema_split, piv_ema_split]
  have hlt : ∀ r : Fin t, ((r : ℕ) = t) = False := fun r => by simp [Nat.ne_of_lt r.isLt]
  simp only [Fin.val_castSucc, Fin.val_last, hlt, if_false, ite_true, neg_mul_neg]
  set A := ∑ r : Fin t, (1 - c.β₁) * c.β₁ ^ (t - (r : ℕ)) * g (Fin.castSucc r)
  set D := Real.sqrt ((∑ r : Fin t, (1 - c.β₂) * c.β₂ ^ (t - (r : ℕ)) * (g (Fin.castSucc r) * g (Fin.castSucc r))
    + (1 - c.β₂) * (a * a)) / (1 - c.β₂ ^ (t + 1))) + c.ε
  have hD : 0 < D := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hc.εpos
  have hp : c.β₁ ^ (t + 1) < 1 := pow_lt_one₀ hβ0 hβ1 (by omega)
  have hb : 1 - c.β₁ ^ (t + 1) ≠ 0 := by linarith
  intro h
  rw [div_left_inj' hD.ne', div_left_inj' hb] at h
  have h1 : (1 - c.β₁) * a = 0 := by linarith
  exact ha ((mul_eq_zero.1 h1).resolve_left (by linarith))

/-! ### The pivots of all uses of W -/

section Piv

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns}

/-- The pivot of instruction u at its own stage. -/
abbrev pPiv (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (u : ℕ) : Prop :=
  cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u)) u u ≠ 0

lemma piv_stage (hφ : JointPL (idealPhi c Fs Gs)) {s u : ℕ} (hsu : s < u) :
    cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u)) s s
      = cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) s (pTh c T Fs Gs s))
        s s :=
  cholRec_congr (cls (aMat T) aTr) s
    (fun _ _ hc hd => gramGM_stage (aMat T) aTr (fun _ => 1) hφ hsu.le hc hd) s

lemma piv_slope_ne (hφ : JointPL (idealPhi c Fs Gs)) {j u : ℕ} (hju : j < u) (hp : pPiv c T Fs Gs j) :
    GenX.pg (pTh c T Fs Gs u) 0 j j ≠ 0 := by
  rw [pg_star_chol (aMat T) aTr (fun _ => 1) (idealPsi c Fs Gs) hφ hju le_rfl, piv_stage hφ hju]
  exact hp

lemma piv_row_update_lt {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) {i : ℕ} (hi : i < j) :
    pRow c T Fs Gs u (Function.update ξ j x) i = pRow c T Fs Gs u ξ i := by
  have hiu : i < u := hi.trans j.isLt
  simp only [eg, dif_pos hiu]
  exact stG_update_lt _ _ _ _ _ ξ j x ⟨i, hiu⟩ hi 0

lemma piv_row_update_self {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    pRow c T Fs Gs u (Function.update ξ j x) j
      = pRow c T Fs Gs u ξ j + GenX.pg (pTh c T Fs Gs u) 0 j j * (x - ξ j) := by
  simp only [eg, dif_pos j.isLt]
  exact zG_update_self _ _ _ _ _ ξ j x

lemma piv_fI_le {s t : ℕ} (h : s ≤ t) : fI s ≤ fI t := by unfold fI; omega
lemma piv_bI_le {s t : ℕ} (h : s ≤ t) : bI s ≤ bI t := by unfold bI; omega

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs) (hη : c.η ≠ 0) (hinj : Function.Injective c.act)
  (hdact : ∀ x, c.dact x ≠ 0) (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2) (hdl : ∀ f, c.dl f ≠ 0)
  (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hc hF hG hη hinj hdact hdact2 hdl hβ0 hβ1

/-- **Every needed pivot is nonzero**: the forward use of W at step t and its transposed use (t < T). -/
theorem piv_all : ∀ t < T, pPiv c T Fs Gs (fI t) ∧ pPiv c T Fs Gs (bI t) := by
  have hφ := jointPL_idealPhi hc hF hG
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT
  have hFK : fI t < K T := by unfold fI K; omega
  have hBK : bI t < K T := by unfold bI K; omega
  -- the forward use
  have hF' : pPiv c T Fs Gs (fI t) := by
    have hprev : ∀ s < fI t, cls (aMat T) aTr s = cls (aMat T) aTr (fI t) →
        cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (fI t)
          (pTh c T Fs Gs (fI t))) s s ≠ 0 := by
      intro s hs hcl
      have hcs := piv_cls_fI T (hs.trans hFK) hcl
      have hst : s = fI ((s - 2) / 3) := by unfold fI; omega
      have ht' : (s - 2) / 3 < t := by unfold fI at hs; omega
      rw [piv_stage hφ hs, hst]
      exact (ih _ ht' (ht'.trans htT)).1
    cases t with
    | zero =>
        obtain ⟨x0, hx0⟩ : ∃ x, c.act x ≠ 0 := by
          by_cases h0 : c.act 0 = 0
          · exact ⟨1, fun h1 => one_ne_zero (hinj (h1.trans h0.symm))⟩
          · exact ⟨0, h0⟩
        refine GenX.pivot_first_ne _ _ _ _ _ hφ (fun s hs hcl => absurd hs (by
          have := piv_cls_fI T (hs.trans hFK) hcl; unfold fI; omega)) (fun _ => x0) ?_
        rw [piv_inp, phiRow_fI]
        unfold x1
        rw [h1_zero, piv_row_first c T Fs Gs (k := 0) (by norm_num) (by unfold fI; omega)]
        exact hx0
    | succ t' =>
        have hj : bI t' < fI (t' + 1) := by unfold bI fI; omega
        have hBp : pPiv c T Fs Gs (bI t') := (ih t' (Nat.lt_succ_self t') ((Nat.lt_succ_self t').trans htT)).2
        set u := fI (t' + 1) with hu
        set L := GenX.pg (pTh c T Fs Gs u) 0 (bI t') (bI t') with hL
        have hLne : L ≠ 0 := piv_slope_ne hφ hj hBp
        set ξ0 : Fin u → ℝ := fun _ => 0
        set mo := pMom c T Fs Gs u
        set r0 := pRow c T Fs Gs u ξ0
        set a0 := r0 (bI t')
        set Z := idealZ c Fs Gs r0 mo (3 * t' + 2)
        set Dh := c.dact (h1 c r0 (idealZ c Fs Gs r0 mo) t')
        -- the row with the G-var of bI t' moved to y
        have hrow : ∀ y : ℝ, let ξ := Function.update ξ0 ⟨bI t', hj⟩ (ξ0 ⟨bI t', hj⟩ + (y - a0) / L)
            h1 c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) mo) (t' + 1)
              = h1 c r0 (idealZ c Fs Gs r0 mo) t' - c.η * adS c (fun r : Fin (t' + 1) => if (r : ℕ) = t' then
                  (y - c.η * Z) * Dh else d1 c r0 (idealZ c Fs Gs r0 mo) r * c.dact (h1 c r0 (idealZ c Fs Gs r0 mo) r)) := by
          intro y
          simp only
          rw [piv_h1_succ r0 _ mo t' fun i hi => (piv_row_update_lt _ _ _ hi).symm]
          have hval : pRow c T Fs Gs u (Function.update ξ0 ⟨bI t', hj⟩ (ξ0 ⟨bI t', hj⟩ + (y - a0) / L)) (bI t') = y := by
            have := piv_row_update_self (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ0 ⟨bI t', hj⟩
              (ξ0 ⟨bI t', hj⟩ + (y - a0) / L)
            simp only at this
            rw [this]
            show a0 + L * (ξ0 ⟨bI t', hj⟩ + (y - a0) / L - ξ0 ⟨bI t', hj⟩) = y
            field_simp
            ring
          rw [hval]
        refine GenX.pivot_ne_of_dep (aMat T) aTr (fun _ => 1) (idealPsi c Fs Gs) hφ hFK hj hprev
          (fun s hs hcl => by
            have hcs := piv_cls_fI T (hs.trans hFK) hcl
            unfold fI bI at *; omega)
          ⟨Function.update ξ0 ⟨bI t', hj⟩ (ξ0 ⟨bI t', hj⟩ + (c.η * Z - 1 - a0) / L),
            ξ0 ⟨bI t', hj⟩ + (c.η * Z + 1 - a0) / L, ?_⟩
        rw [Function.update_idem, piv_inp, piv_inp, phiRow_fI, phiRow_fI]
        unfold x1
        intro h
        have h2 := hinj h
        rw [hrow (c.η * Z + 1), hrow (c.η * Z - 1)] at h2
        have hDh : Dh ≠ 0 := hdact _
        have h3 : adS c (fun r : Fin (t' + 1) => if (r : ℕ) = t' then Dh
              else d1 c r0 (idealZ c Fs Gs r0 mo) r * c.dact (h1 c r0 (idealZ c Fs Gs r0 mo) r))
            = adS c (fun r : Fin (t' + 1) => if (r : ℕ) = t' then -Dh
              else d1 c r0 (idealZ c Fs Gs r0 mo) r * c.dact (h1 c r0 (idealZ c Fs Gs r0 mo) r)) := by
          have h4 := mul_left_cancel₀ hη (sub_right_injective h2)
          have e1 : (fun r : Fin (t' + 1) => if (r : ℕ) = t' then (c.η * Z + 1 - c.η * Z) * Dh
              else d1 c r0 (idealZ c Fs Gs r0 mo) r * c.dact (h1 c r0 (idealZ c Fs Gs r0 mo) r))
              = fun r : Fin (t' + 1) => if (r : ℕ) = t' then Dh
              else d1 c r0 (idealZ c Fs Gs r0 mo) r * c.dact (h1 c r0 (idealZ c Fs Gs r0 mo) r) :=
            funext fun r => by split_ifs <;> ring
          have e2 : (fun r : Fin (t' + 1) => if (r : ℕ) = t' then (c.η * Z - 1 - c.η * Z) * Dh
              else d1 c r0 (idealZ c Fs Gs r0 mo) r * c.dact (h1 c r0 (idealZ c Fs Gs r0 mo) r))
              = fun r : Fin (t' + 1) => if (r : ℕ) = t' then -Dh
              else d1 c r0 (idealZ c Fs Gs r0 mo) r * c.dact (h1 c r0 (idealZ c Fs Gs r0 mo) r) :=
            funext fun r => by split_ifs <;> ring
          rw [e1, e2] at h4
          exact h4
        exact piv_adS_flip hc hβ0 hβ1 (fun r : Fin (t' + 1) =>
          d1 c r0 (idealZ c Fs Gs r0 mo) r * c.dact (h1 c r0 (idealZ c Fs Gs r0 mo) r)) hDh h3
  refine ⟨hF', ?_⟩
  -- the transposed use
  have hj : fI t < bI t := by unfold fI bI; omega
  have hprev : ∀ s < bI t, cls (aMat T) aTr s = cls (aMat T) aTr (bI t) →
      cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (bI t)
        (pTh c T Fs Gs (bI t))) s s ≠ 0 := by
    intro s hs hcl
    have hcs := piv_cls_bI T (hs.trans hBK) hcl
    have hst : s = bI ((s - 2) / 3) := by unfold bI; omega
    have ht' : (s - 2) / 3 < t := by unfold bI at hs; omega
    rw [piv_stage hφ hs, hst]
    exact (ih _ ht' (ht'.trans htT)).2
  have hjs : ∀ s < bI t, cls (aMat T) aTr s = cls (aMat T) aTr (bI t) → s < fI t := by
    intro s hs hcl
    have hcs := piv_cls_bI T (hs.trans hBK) hcl
    unfold fI bI at *; omega
  obtain ⟨B, hB0, hB⟩ := Uf_bound hc t
  set u := bI t with hu
  set mo := pMom c T Fs Gs u
  set R : ℝ := 1 + |c.η| * B with hR
  set ξ0 : Fin u → ℝ := fun i => if (i : ℕ) = 1 then R else 0 with hξ0
  set L := GenX.pg (pTh c T Fs Gs u) 0 (fI t) (fI t) with hL
  have hLne : L ≠ 0 := piv_slope_ne hφ hj hF'
  set r0 := pRow c T Fs Gs u ξ0
  set a := h2 c r0 (idealZ c Fs Gs r0 mo) t with ha
  obtain ⟨y1, y2, hy⟩ := hdact2
  obtain ⟨y, hya⟩ : ∃ y, c.dact y ≠ c.dact a := by
    by_cases h1 : c.dact y1 = c.dact a
    · exact ⟨y2, fun h2 => hy (h1.trans h2.symm)⟩
    · exact ⟨y1, h1⟩
  have hone : r0 1 = R := by
    show pRow c T Fs Gs u ξ0 1 = R
    rw [piv_row_first c T Fs Gs (k := 1) (by norm_num) (show 1 < u by rw [hu]; unfold bI; omega)]
    simp [hξ0]
  have hv0 : vv c r0 (idealZ c Fs Gs r0 mo) t ≠ 0 := by
    have hvv : vv c r0 (idealZ c Fs Gs r0 mo) t
        = r0 1 - c.η * Uf c t (fun r : Fin t => gV c r0 (idealZ c Fs Gs r0 mo) r) := rfl
    rw [hvv, hone]
    have hb : |c.η * Uf c t (fun r : Fin t => gV c r0 (idealZ c Fs Gs r0 mo) r)| ≤ |c.η| * B := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)
    have := (abs_le.1 hb).2
    intro h0
    rw [hR] at h0
    linarith
  set ξ1 := Function.update ξ0 ⟨fI t, hj⟩ (ξ0 ⟨fI t, hj⟩ + (y - a) / L)
  have hagree : ∀ i < fI t, r0 i = pRow c T Fs Gs u ξ1 i :=
    fun i hi => (piv_row_update_lt ξ0 ⟨fI t, hj⟩ _ hi).symm
  have hsh := piv_shift_fI (c := c) (Fs := Fs) (Gs := Gs) r0 (pRow c T Fs Gs u ξ1) mo t
    (L * (ξ0 ⟨fI t, hj⟩ + (y - a) / L - ξ0 ⟨fI t, hj⟩)) hagree
    (piv_row_update_self ξ0 ⟨fI t, hj⟩ _)
  refine GenX.pivot_ne_of_dep (aMat T) aTr (fun _ => 1) (idealPsi c Fs Gs) hφ hBK hj hprev hjs
    ⟨ξ0, ξ0 ⟨fI t, hj⟩ + (y - a) / L, ?_⟩
  rw [piv_inp, piv_inp, phiRow_bI, phiRow_bI]
  unfold dd
  rw [hsh.1, hsh.2.1, hsh.2.2, ← ha]
  have hval : a + L * (ξ0 ⟨fI t, hj⟩ + (y - a) / L - ξ0 ⟨fI t, hj⟩) = y := by
    field_simp
    ring
  rw [hval]
  intro h
  exact hya (mul_left_cancel₀ (mul_ne_zero (hdl _) hv0) h)

/-- **The pivots of the transposed uses of W**, every t < T. -/
theorem pivot_bI (t : ℕ) (ht : t < T) : pPiv c T Fs Gs (bI t) :=
  (piv_all hc hF hG hη hinj hdact hdact2 hdl hβ0 hβ1 t ht).2

end Piv

/-- **The pivots of the transposed uses of W for the consistent pair (Fstar, Gstar)**, in the form of `hP` of
    `rankStable_of_pivots`. Hypotheses: Reg c; act injective; act' never 0 and not constant; ℓ' never 0; η ≠ 0;
    0 ≤ β₁ < 1. -/
theorem pivot_bI_star {c : Cfg} (hc : Reg c) {T : ℕ} (hη : c.η ≠ 0) (hinj : Function.Injective c.act)
    (hdact : ∀ x, c.dact x ≠ 0) (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2) (hdl : ∀ f, c.dl f ≠ 0)
    (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) :
    ∀ t < T, cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T))
      (bI t) (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c (Fstar c T) (Gstar c T))
        (idealPsi c (Fstar c T) (Gstar c T)) (K T) (bI t))) (bI t) (bI t) ≠ 0 :=
  fun t ht => pivot_bI hc (outerPL_star T hc).1 (outerPL_star T hc).2 hη hinj hdact hdact2 hdl hβ0 hβ1 t ht

end TensorEngine.Programs.AdamMlp
