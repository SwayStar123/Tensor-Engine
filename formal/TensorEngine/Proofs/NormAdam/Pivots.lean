/- The limit pivots of the uses of W in the ideal NormAdam program, by the argument of `AdamMlp.Pivots`: the first
   forward use fI 0 and the first transposed use bI 0 are first-of-class pivots (`GenX.pivot_first_ne`); from then
   on they are later-use pivots (`GenX.pivot_ne_of_dep`). The norm adds requirements: the forward input
   x1_t = g_t act(h1_t) s(μ_t) must depend on act(h1_t), so the gain must not reach 0 (s(μ) > 0 for ε > 0); and
   since a trained gain moves with the same coordinate as h1_t, the later forward pivots are taken at a row where
   act(h1_(t-1)) = 0 (by the intermediate value theorem: h1 moves its first coordinate by a bounded amount), which
   freezes the gain's newest update. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.NormAdam.Consistent
import TensorEngine.Proofs.NormAdam.Exec
import TensorEngine.Proofs.NormAdam.Rank
import TensorEngine.Proofs.Programs.Adam.Pivots

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

/-! ### Classes and first uses -/

section Cls

variable (T : ℕ)

/-- The class of instruction k (< K T) equals that of bI t iff k is a transposed use of W. -/
lemma piv_cls_bI {k t : ℕ} (hk : k < K T) (hc : cls (aMat T) aTr k = cls (aMat T) aTr (bI t)) :
    2 ≤ k ∧ (k - 2) % 5 = 3 := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff (aMat T) aTr).1 hc
  rw [aMat_bI, aTr_bI] at *
  by_cases hW : IsW k
  · unfold aTr at htr
    simp only [decide_eq_true_eq] at htr
    exact htr
  · have := aMat_notW hk hW
    rw [hm] at this
    simp at this

/-- The class of instruction k (< K T) equals that of fI t iff k is a forward use of W. -/
lemma piv_cls_fI {k t : ℕ} (hk : k < K T) (hc : cls (aMat T) aTr k = cls (aMat T) aTr (fI t)) :
    2 ≤ k ∧ (k - 2) % 5 = 1 := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff (aMat T) aTr).1 hc
  rw [aMat_fI, aTr_fI] at *
  by_cases hW : IsW k
  · unfold aTr at htr
    unfold IsW at hW
    simp only [decide_eq_false_iff_not, not_and] at htr
    have := htr hW.1
    omega
  · have := aMat_notW hk hW
    rw [hm] at this
    simp at this

lemma piv_first_two {k : ℕ} (hk : k < 2) : ∀ s < k, cls (aMat T) aTr s ≠ cls (aMat T) aTr k := by
  intro s hs hc
  obtain ⟨hm, -⟩ := (cls_eq_iff (aMat T) aTr).1 hc
  have h1 := aMat_notW (T := T) (show s < K T by unfold K; omega) (by unfold IsW; omega)
  have h2 := aMat_notW (T := T) (show k < K T by unfold K; omega) (by unfold IsW; omega)
  rw [hm] at h1
  omega

end Cls

/-! ### Rows of the limit at a stage -/

section Stage

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

abbrev pTh (u : ℕ) : GenX.ParG u :=
  GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u

abbrev pRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ :=
  eg fun i : Fin u => GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) ξ i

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

/-- The first two G-vars (h1_0 and v_0) are the Gaussian coordinates ξ_0, ξ_1 at every later stage. -/
lemma piv_row_first {u k : ℕ} (hk : k < 2) (hu : k < u) (ξ : Fin u → ℝ) :
    pRow c T Fs Gs u ξ k = ξ ⟨k, hu⟩ := by
  simp only [eg, dif_pos hu]
  have hfirst : ∀ s < k, aMat T s ≠ aMat T k := fun s hs hm =>
    piv_first_two T hk s hs ((cls_eq_iff _ _).2 ⟨hm, by unfold aTr; simp only [decide_eq_decide]; omega⟩)
  rw [show (⟨k, hu⟩ : Fin u) = ⟨k, Nat.succ_le_of_lt hu⟩ from rfl,
    GenX.zG_first_use (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) hfirst u (Nat.succ_le_of_lt hu),
    GenX.pivotStar_first _ _ _ _ _ hu (piv_first_two T hk), piv_gram_one c T Fs Gs hk, Real.sqrt_one, one_mul]

end Stage

/-! ### The moment events of an ideal row do not read the row -/

section Mom

variable {c : Cfg} (Fs Gs : OuterFns) (u m : ℕ → ℝ) (t : ℕ)

lemma idealZ_mu : idealZ c Fs Gs u m (5 * t) = m (muI t) := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_pos (by omega), show 5 * t / 5 = t by omega]

lemma idealZ_out : idealZ c Fs Gs u m (5 * t + 2) = m (oI t) := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by omega), if_neg (by omega), if_pos (by omega), show (5 * t + 2) / 5 = t by omega]

lemma idealZ_tau : idealZ c Fs Gs u m (5 * t + 4) = m (tauI t) := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    show (5 * t + 4) / 5 = t by omega]

end Mom

lemma sN_pos {ε : ℝ} (hε : 0 < ε) (m : ℝ) : 0 < NormNet.sN ε m :=
  one_div_pos.2 (Real.sqrt_pos.2 (add_pos_of_nonneg_of_pos (le_max_right _ _) hε))

/-! ### Shifting one G-var of an ideal row -/

section Shift

variable {c : Cfg} {Fs Gs : OuterFns}

/-- Shifting the G-var of the forward use at step t (the earlier G-vars kept) shifts h2_t by δ and keeps v_t and the
    output event f_t. -/
lemma piv_shift_fI (u u' m : ℕ → ℝ) (t : ℕ) (δ : ℝ) (hu : ∀ i < fI t, u i = u' i)
    (hj : u' (fI t) = u (fI t) + δ) :
    h2 c u' (idealZ c Fs Gs u' m) t = h2 c u (idealZ c Fs Gs u m) t + δ ∧
    vv c u' (idealZ c Fs Gs u' m) t = vv c u (idealZ c Fs Gs u m) t ∧
    idealZ c Fs Gs u' m (5 * t + 2) = idealZ c Fs Gs u m (5 * t + 2) := by
  have hz : ∀ e < 5 * t + 2, idealZ c Fs Gs u m e = idealZ c Fs Gs u' m e := fun e he =>
    idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by unfold fI; omega)) (fun _ _ => rfl)
  refine ⟨?_, ?_, by rw [idealZ_out, idealZ_out]⟩
  · unfold h2
    rw [hj, ← hz (5 * t + 1) (by omega)]
    ring
  · exact (vv_congr _ _ _ _ t (fun i hi => hu i (by unfold muI fI at *; omega)) fun e he => hz e (by omega)).symm

/-- With the G-vars below the transposed use at step t kept, h1_(t+1) is h1_t − η adS of the earlier gradient history
    with the newest entry act'(h1_t) (g_t (u'(bI t) − η yB_t) s(μ_t) − act(h1_t) τ_t s(μ_t)³). -/
lemma piv_h1_succ (u u' m : ℕ → ℝ) (t : ℕ) (hu : ∀ i < bI t, u i = u' i) :
    h1 c u' (idealZ c Fs Gs u' m) (t + 1) = h1 c u (idealZ c Fs Gs u m) t
      - c.η * adS c (fun r : Fin (t + 1) => if (r : ℕ) = t then
          c.dact (h1 c u (idealZ c Fs Gs u m) t) * (gm c u (idealZ c Fs Gs u m) t
            * (u' (bI t) - c.η * idealZ c Fs Gs u m (5 * t + 3))
            * sc c (idealZ c Fs Gs u m) t - aa c u (idealZ c Fs Gs u m) t * idealZ c Fs Gs u m (5 * t + 4)
            * sc c (idealZ c Fs Gs u m) t ^ 3)
        else c.dact (h1 c u (idealZ c Fs Gs u m) r) * dA c u (idealZ c Fs Gs u m) r) := by
  have hz : ∀ e < 5 * t + 5, idealZ c Fs Gs u m e = idealZ c Fs Gs u' m e := by
    intro e he
    by_cases h4 : e = 5 * t + 4
    · rw [h4, idealZ_tau, idealZ_tau]
    · exact idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by unfold bI; omega)) (fun _ _ => rfl)
  have hh : ∀ r ≤ t, h1 c u (idealZ c Fs Gs u m) r = h1 c u' (idealZ c Fs Gs u' m) r := fun r hr =>
    h1_congr _ _ _ _ r (fun i hi => hu i (by unfold muI bI at *; omega)) (fun e he => hz e (by omega))
  rw [h1_succ, ← hh t le_rfl]
  congr 2
  congr 1
  funext r
  have hr := r.isLt
  split_ifs with h
  · rw [h, ← hh t le_rfl]
    unfold dA dx
    rw [← hz (5 * t + 3) (by omega), ← hz (5 * t + 4) (by omega),
      sc_congr _ (idealZ c Fs Gs u m) t (fun e he => (hz e (by omega)).symm),
      aa_congr u' u _ (idealZ c Fs Gs u m) t (fun i hi => (hu i (by unfold muI bI at *; omega)).symm)
        (fun e he => (hz e (by omega)).symm),
      gm_congr u' u _ (idealZ c Fs Gs u m) t (fun i hi => (hu i (by unfold muI bI at *; omega)).symm)
        (fun e he => (hz e (by omega)).symm)]
  · rw [hh r (by omega), dA_congr u' u _ (idealZ c Fs Gs u m) r
      (fun i hi => (hu i (by unfold tauI bI at *; omega)).symm) (fun e he => (hz e (by omega)).symm)]

/-- With the G-vars below the transposed use at step t kept, the gain g_(t+1) does not move when its newest update
    is frozen: ηG = 0, or act(h1_t) = 0 (the newest gain gradient δx1_t act(h1_t) s(μ_t) vanishes). -/
lemma piv_gm_succ (u u' m : ℕ → ℝ) (t : ℕ) (hu : ∀ i < bI t, u i = u' i)
    (h0 : c.ηG = 0 ∨ aa c u (idealZ c Fs Gs u m) t = 0) :
    gm c u' (idealZ c Fs Gs u' m) (t + 1) = gm c u (idealZ c Fs Gs u m) (t + 1) := by
  have hz : ∀ e < 5 * t + 5, idealZ c Fs Gs u m e = idealZ c Fs Gs u' m e := by
    intro e he
    by_cases h4 : e = 5 * t + 4
    · rw [h4, idealZ_tau, idealZ_tau]
    · exact idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by unfold bI; omega)) (fun _ _ => rfl)
  rw [gm_succ, gm_succ, gm_congr u' u _ (idealZ c Fs Gs u m) t
    (fun i hi => (hu i (by unfold muI bI at *; omega)).symm) (fun e he => (hz e (by omega)).symm)]
  rcases h0 with h | h
  · rw [h, zero_mul, zero_mul]
  congr 2
  congr 1
  funext r
  have hr := r.isLt
  have ha : aa c u' (idealZ c Fs Gs u' m) t = aa c u (idealZ c Fs Gs u m) t :=
    aa_congr u' u _ _ t (fun i hi => (hu i (by unfold muI bI at *; omega)).symm) (fun e he => (hz e (by omega)).symm)
  rcases (show (r : ℕ) < t ∨ (r : ℕ) = t by omega) with hlt | heq
  · exact gG_congr u' u _ _ r (fun i hi => (hu i (by unfold tauI bI at *; omega)).symm)
      (fun e he => (hz e (by omega)).symm)
  · rw [heq]
    unfold gG
    rw [ha, h, mul_zero, zero_mul, mul_zero, zero_mul]

end Shift

/-! ### The pivots of all uses of W -/

section Piv

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns}

lemma piv_stage (hφ : JointPL (idealPhi c Fs Gs)) {s u : ℕ} (hsu : s < u) :
    cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u)) s s
      = cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) s (pTh c T Fs Gs s))
        s s :=
  cholRec_congr (cls (aMat T) aTr) s
    (fun _ _ hc hd => gramGM_stage (aMat T) aTr (fun _ => 1) hφ hsu.le hc hd) s

lemma piv_slope_ne (hφ : JointPL (idealPhi c Fs Gs)) {j u : ℕ} (hju : j < u) (hp : Piv c T Fs Gs j) :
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

/-- The gain is still γ when its gradient rows vanished (or ηG = 0). -/
lemma gm_eq_init {u z : ℕ → ℝ} {t : ℕ} (h : c.ηG = 0 ∨ ∀ r < t, gG c u z r = 0) : gm c u z t = c.γ := by
  rw [gm_eq_Uf]
  rcases h with h | h
  · rw [h, zero_mul, sub_zero]
  have h0 : (fun r : Fin t => gG c u z r) = fun _ => 0 := funext fun r => h r r.isLt
  rw [h0]
  simp [AdamMlp.Uf, AdamMlp.adS, AdamMlp.ema, Training.adamUpd]

/-- A stage-u row with h1_0 = l whose δx1_r vanish for r < t: coordinate bI r is moved so that its row value
    g^(bI r) equals η yB_r (affine in the coordinate with the pivot slope). -/
def zeroRow (u : ℕ) (l : ℝ) : ℕ → Fin u → ℝ
  | 0 => fun i => if (i : ℕ) = 0 then l else 0
  | r + 1 => if h : bI r < u then Function.update (zeroRow u l r) ⟨bI r, h⟩ (zeroRow u l r ⟨bI r, h⟩ +
      (c.η * idealZ c Fs Gs (pRow c T Fs Gs u (zeroRow u l r)) (pMom c T Fs Gs u) (5 * r + 3)
        - pRow c T Fs Gs u (zeroRow u l r) (bI r)) / GenX.pg (pTh c T Fs Gs u) 0 (bI r) (bI r))
    else zeroRow u l r

variable (hc : Reg c) (hF : AdamMlp.OuterPL Fs) (hG : AdamMlp.OuterPL Gs)
include hc hF hG

lemma plx_pRow (u b : ℕ) : Plx fun ξ : Fin u → ℝ => pRow c T Fs Gs u ξ b := by
  unfold pRow eg
  by_cases hK : b < u
  · simp only [dif_pos hK]
    obtain ⟨L, p, hpl⟩ := LocPL.pl_at (locPL_comp_zGM (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs)
      (jointPL_idealPhi hc hF hG) (pTh c T Fs Gs u) (Programs.pseudoLipschitz_coord ⟨b, hK⟩))
    exact LocPL.of_pl hpl
  · simp only [dif_neg hK]
    exact plx_const 0

lemma plx_idealZ_stage (u e : ℕ) :
    Plx fun ξ : Fin u → ℝ => idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u) e :=
  plx_idealZ hc hF hG (U := fun ξ => pRow c T Fs Gs u ξ) (M := fun _ => pMom c T Fs Gs u)
    (plx_pRow hc hF hG u) (fun _ => plx_const _) e

/-- `zeroRow` keeps h1_0 = l, zeroes δx1_r for r < t and is continuous in l. -/
lemma zeroRow_spec {u t : ℕ} (hu : muI t ≤ u) (hP : ∀ r < t, Piv c T Fs Gs (bI r)) :
    (∀ l, zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t ⟨0, by unfold muI at hu; omega⟩ = l) ∧
    (∀ l r, r < t → dx c (pRow c T Fs Gs u (zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t))
      (idealZ c Fs Gs (pRow c T Fs Gs u (zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t))
        (pMom c T Fs Gs u)) r = 0) ∧
    Continuous fun l => zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t := by
  have hφ := jointPL_idealPhi hc hF hG
  set mo := pMom c T Fs Gs u
  induction t with
  | zero =>
      refine ⟨fun l => by simp [zeroRow], fun l r hr => absurd hr (Nat.not_lt_zero r), ?_⟩
      exact continuous_pi fun i => by
        simp only [zeroRow]
        split_ifs
        · exact continuous_id
        · exact continuous_const
  | succ t ih =>
      have hbt : bI t < u := by unfold bI muI at *; omega
      obtain ⟨h0, hdx, hcont⟩ := ih (by unfold muI at *; omega) fun r hr => hP r (by omega)
      have hL := piv_slope_ne (T := T) hφ hbt (hP t (by omega))
      set j : Fin u := ⟨bI t, hbt⟩
      have hstep : ∀ l, zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l (t + 1) =
          Function.update (zeroRow u l t) j (zeroRow u l t j + (c.η * idealZ c Fs Gs (pRow c T Fs Gs u
            (zeroRow u l t)) mo (5 * t + 3) - pRow c T Fs Gs u (zeroRow u l t) (bI t))
            / GenX.pg (pTh c T Fs Gs u) 0 (bI t) (bI t)) := fun l => by
        rw [zeroRow, dif_pos hbt]
      refine ⟨fun l => ?_, fun l r hr => ?_, ?_⟩
      · rw [hstep, Function.update_of_ne (by simp [j, Fin.ext_iff]; unfold bI; omega)]
        exact h0 l
      · have hlt : ∀ i < bI t, pRow c T Fs Gs u (zeroRow u l t) i = pRow c T Fs Gs u (zeroRow u l (t + 1)) i :=
          fun i hi => by
            rw [hstep]
            exact (piv_row_update_lt _ j _ hi).symm
        have hz : ∀ e < 5 * t + 4, idealZ c Fs Gs (pRow c T Fs Gs u (zeroRow u l t)) mo e =
            idealZ c Fs Gs (pRow c T Fs Gs u (zeroRow u l (t + 1))) mo e := fun e he =>
          idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hlt b (by unfold bI; omega)) (fun _ _ => rfl)
        rcases (show r < t ∨ r = t by omega) with hr | rfl
        · rw [← hdx l r hr]
          exact (dx_congr _ _ _ _ r (fun i hi => hlt i (by unfold tauI bI at *; omega))
            (fun e he => hz e (by omega))).symm
        · unfold dx
          rw [← hz _ (by omega), hstep, show bI r = (j : ℕ) from rfl, piv_row_update_self]
          have hL' : GenX.pg (pTh c T Fs Gs u) 0 (j : ℕ) (j : ℕ) ≠ 0 := hL
          field_simp
          ring
      · have hb : Continuous fun l => pRow c T Fs Gs u (zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t)
            (bI t) := (plx_pRow hc hF hG u (bI t)).pl.choose_spec.choose_spec.continuous.comp hcont
        have hzc : Continuous fun l => idealZ c Fs Gs (pRow c T Fs Gs u
            (zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t)) mo (5 * t + 3) :=
          (plx_idealZ_stage hc hF hG u _).pl.choose_spec.choose_spec.continuous.comp hcont
        simp only [hstep]
        exact hcont.update j (((continuous_apply j).comp hcont).add
          (((continuous_const.mul hzc).sub hb).div_const _))

/-- A stage-u row at which the gain is still γ at steps t and t + 1: δx1_r = 0 for r < t (`zeroRow`) and, unless
    ηG = 0, act(h1_t) = 0, by the intermediate value theorem in h1_0, which h1_t moves by at most |η| sup |Uf_t|. -/
lemma piv_base (hzero : c.ηG = 0 ∨ ∃ z, c.act z = 0) {u t : ℕ} (hu : muI t ≤ u)
    (hP : ∀ r < t, Piv c T Fs Gs (bI r)) :
    ∃ ξ : Fin u → ℝ, gm c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) t = c.γ ∧
      (c.ηG = 0 ∨ aa c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) t = 0) ∧
      gm c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) (pMom c T Fs Gs u)) (t + 1) = c.γ := by
  obtain ⟨h0, hdx, hcont⟩ := zeroRow_spec hc hF hG hu hP
  set mo := pMom c T Fs Gs u
  set ξl : ℝ → Fin u → ℝ := fun l => zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t
  have hgG : ∀ l, ∀ r < t, gG c (pRow c T Fs Gs u (ξl l)) (idealZ c Fs Gs (pRow c T Fs Gs u (ξl l)) mo) r = 0 :=
    fun l r hr => by unfold gG; rw [hdx l r hr, zero_mul, zero_mul]
  have hfin : ∀ l, (c.ηG = 0 ∨ aa c (pRow c T Fs Gs u (ξl l)) (idealZ c Fs Gs (pRow c T Fs Gs u (ξl l)) mo) t = 0) →
      ∃ ξ : Fin u → ℝ, gm c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) mo) t = c.γ ∧
        (c.ηG = 0 ∨ aa c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) mo) t = 0) ∧
        gm c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) mo) (t + 1) = c.γ := fun l ha =>
    ⟨ξl l, gm_eq_init (Or.inr (hgG l)), ha, gm_eq_init (ha.imp_right fun ha r hr => by
      rcases (show r < t ∨ r = t by omega) with hr | rfl
      · exact hgG l r hr
      · unfold gG; rw [ha, mul_zero, zero_mul])⟩
  rcases hzero with h | ⟨z, hz⟩
  · exact hfin 0 (Or.inl h)
  set F : ℝ → ℝ := fun l => h1 c (pRow c T Fs Gs u (ξl l)) (idealZ c Fs Gs (pRow c T Fs Gs u (ξl l)) mo) t
  have hU := plx_pRow (c := c) (T := T) hc hF hG u
  have hZ := plx_idealZ hc hF hG (U := fun ξ => pRow c T Fs Gs u ξ) (M := fun _ => mo) hU (fun _ => plx_const _)
  obtain ⟨L, p, hpl⟩ := (plx_h1 hc hU (E := 5 * t) (fun e _ => hZ e) t le_rfl).pl
  have hFc : Continuous F := hpl.continuous.comp hcont
  obtain ⟨B, hB0, hB⟩ := AdamMlp.Uf_bound hc.adam t
  have hu0 : 0 < u := by unfold muI at hu; omega
  have hFl : ∀ l, |F l - l| ≤ |c.η| * B := by
    intro l
    have h1 : pRow c T Fs Gs u (ξl l) 0 = l := by
      rw [piv_row_first c T Fs Gs (k := 0) (by norm_num) hu0]
      exact h0 l
    simp only [F]
    rw [h1_eq_Uf, h1, sub_sub_cancel_left, abs_neg, abs_mul]
    exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)
  set M := |c.η| * B
  have ha := (abs_le.1 (hFl (z - M))).2
  have hb := (abs_le.1 (hFl (z + M))).1
  have hM : 0 ≤ M := mul_nonneg (abs_nonneg _) hB0
  obtain ⟨l, -, hl⟩ := intermediate_value_Icc (show z - M ≤ z + M by linarith) hFc.continuousOn
    (show z ∈ Set.Icc (F (z - M)) (F (z + M)) from ⟨by linarith, by linarith⟩)
  refine hfin l (Or.inr ?_)
  unfold aa
  rw [show h1 c _ _ t = F l from rfl, hl, hz]

variable (hη : c.η ≠ 0) (hγ : c.γ ≠ 0)
  (hzero : c.ηG = 0 ∨ ∃ z, c.act z = 0) (hinj : Function.Injective c.act) (hdact : ∀ x, c.dact x ≠ 0)
  (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2) (hdl : ∀ f, c.dl f ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hη hγ hzero hinj hdact hdact2 hdl hβ0 hβ1

/-- **Every pivot of a use of W is nonzero**: the forward use at step t ≤ T and the transposed one (t < T). -/
theorem piv_all : ∀ t ≤ T, Piv c T Fs Gs (fI t) ∧ (t < T → Piv c T Fs Gs (bI t)) := by
  have hφ := jointPL_idealPhi hc hF hG
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT
  have hFK : fI t < K T := fI_lt_K htT
  -- the forward use
  have hF' : Piv c T Fs Gs (fI t) := by
    have hprev : ∀ s < fI t, cls (aMat T) aTr s = cls (aMat T) aTr (fI t) →
        cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (fI t)
          (pTh c T Fs Gs (fI t))) s s ≠ 0 := by
      intro s hs hcl
      have hcs := piv_cls_fI T (hs.trans hFK) hcl
      have hst : s = fI ((s - 2) / 5) := by unfold fI; omega
      have ht' : (s - 2) / 5 < t := by unfold fI at hs; omega
      rw [piv_stage hφ hs, hst]
      exact (ih _ ht' (by omega)).1
    cases t with
    | zero =>
        obtain ⟨x0, hx0⟩ : ∃ x, c.act x ≠ 0 := by
          by_cases h0 : c.act 0 = 0
          · exact ⟨1, fun h1 => one_ne_zero (hinj (h1.trans h0.symm))⟩
          · exact ⟨0, h0⟩
        refine GenX.pivot_first_ne _ _ _ _ _ hφ (fun s hs hcl => absurd hs (by
          have := piv_cls_fI T (hs.trans hFK) hcl; unfold fI; omega)) (fun _ => x0) ?_
        rw [piv_inp, phiRow_fI]
        unfold x1 aa
        rw [h1_zero, gm_zero, piv_row_first c T Fs Gs (k := 0) (by norm_num) (by unfold fI; omega)]
        exact mul_ne_zero (mul_ne_zero hγ hx0) (sN_pos hc.εNorm _).ne'
    | succ t' =>
        have hj : bI t' < fI (t' + 1) := by unfold bI fI; omega
        have hBp : Piv c T Fs Gs (bI t') := (ih t' (Nat.lt_succ_self t') (by omega)).2 (by omega)
        set u := fI (t' + 1) with hu
        set L := GenX.pg (pTh c T Fs Gs u) 0 (bI t') (bI t') with hL
        have hLne : L ≠ 0 := piv_slope_ne hφ hj hBp
        set mo := pMom c T Fs Gs u
        obtain ⟨ξ0, hG0e, hξ0, hG1e⟩ := piv_base hc hF hG hzero (show muI t' ≤ u by rw [hu]; unfold muI fI; omega)
          fun r hr => (ih r (by omega) (by omega)).2 (by omega)
        set r0 := pRow c T Fs Gs u ξ0
        set Z0 := idealZ c Fs Gs r0 mo
        set a0 := r0 (bI t')
        set s := sc c Z0 t'
        have hs : s ≠ 0 := (sN_pos hc.εNorm _).ne'
        set G0 := gm c r0 Z0 t'
        have hG0 : G0 ≠ 0 := by rw [hG0e]; exact hγ
        set C := aa c r0 Z0 t' * Z0 (5 * t' + 4) * s ^ 3
        set Dh := c.dact (h1 c r0 Z0 t')
        set g : Fin (t' + 1) → ℝ := fun r => c.dact (h1 c r0 Z0 r) * dA c r0 Z0 r
        -- the row with the G-var of bI t' moved to y
        have hrow : ∀ y : ℝ, let ξ := Function.update ξ0 ⟨bI t', hj⟩ (ξ0 ⟨bI t', hj⟩ + (y - a0) / L)
            h1 c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) mo) (t' + 1)
              = h1 c r0 Z0 t' - c.η * adS c (fun r : Fin (t' + 1) => if (r : ℕ) = t' then
                  Dh * (G0 * (y - c.η * Z0 (5 * t' + 3)) * s - C) else g r) := by
          intro y
          simp only
          rw [piv_h1_succ r0 _ mo t' fun i hi => (piv_row_update_lt _ _ _ hi).symm]
          have hval : pRow c T Fs Gs u (Function.update ξ0 ⟨bI t', hj⟩ (ξ0 ⟨bI t', hj⟩ + (y - a0) / L)) (bI t')
              = y := by
            have := piv_row_update_self (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ0 ⟨bI t', hj⟩
              (ξ0 ⟨bI t', hj⟩ + (y - a0) / L)
            simp only at this
            rw [this]
            show a0 + L * (ξ0 ⟨bI t', hj⟩ + (y - a0) / L - ξ0 ⟨bI t', hj⟩) = y
            field_simp
            ring
          rw [hval]
        -- the gain of step t' + 1 does not move with y
        have hgm : ∀ y : ℝ, let ξ := Function.update ξ0 ⟨bI t', hj⟩ (ξ0 ⟨bI t', hj⟩ + (y - a0) / L)
            gm c (pRow c T Fs Gs u ξ) (idealZ c Fs Gs (pRow c T Fs Gs u ξ) mo) (t' + 1) = gm c r0 Z0 (t' + 1) :=
          fun y => piv_gm_succ r0 _ mo t' (fun i hi => (piv_row_update_lt _ _ _ hi).symm) hξ0
        set yp := c.η * Z0 (5 * t' + 3) + (C + 1) / (G0 * s)
        set ym := c.η * Z0 (5 * t' + 3) + (C - 1) / (G0 * s)
        refine GenX.pivot_ne_of_dep (aMat T) aTr (fun _ => 1) (idealPsi c Fs Gs) hφ hFK hj hprev
          (fun s hs hcl => by
            have hcs := piv_cls_fI T (hs.trans hFK) hcl
            unfold fI bI at *; omega)
          ⟨Function.update ξ0 ⟨bI t', hj⟩ (ξ0 ⟨bI t', hj⟩ + (ym - a0) / L),
            ξ0 ⟨bI t', hj⟩ + (yp - a0) / L, ?_⟩
        rw [Function.update_idem, piv_inp, piv_inp, phiRow_fI, phiRow_fI]
        unfold x1 aa sc
        rw [idealZ_mu, idealZ_mu, hgm yp, hgm ym]
        intro h
        have hs1 : NormNet.sN c.εNorm (mo (muI (t' + 1))) ≠ 0 := (sN_pos hc.εNorm _).ne'
        have hG1 : gm c r0 Z0 (t' + 1) ≠ 0 := by rw [hG1e]; exact hγ
        have h2 := hinj (mul_left_cancel₀ hG1 (mul_right_cancel₀ hs1 h))
        rw [hrow yp, hrow ym] at h2
        have hDh : Dh ≠ 0 := hdact _
        have e1 : (fun r : Fin (t' + 1) => if (r : ℕ) = t' then Dh * (G0 * (yp - c.η * Z0 (5 * t' + 3)) * s - C)
            else g r) = fun r : Fin (t' + 1) => if (r : ℕ) = t' then Dh else g r :=
          funext fun r => by split_ifs <;> first | rfl | (simp only [yp]; field_simp; ring)
        have e2 : (fun r : Fin (t' + 1) => if (r : ℕ) = t' then Dh * (G0 * (ym - c.η * Z0 (5 * t' + 3)) * s - C)
            else g r) = fun r : Fin (t' + 1) => if (r : ℕ) = t' then -Dh else g r :=
          funext fun r => by split_ifs <;> first | rfl | (simp only [ym]; field_simp; ring)
        have h4 := mul_left_cancel₀ hη (sub_right_injective h2)
        rw [e1, e2] at h4
        exact AdamMlp.piv_adS_flip hc.adam hβ0 hβ1 g hDh h4
  refine ⟨hF', fun htT' => ?_⟩
  -- the transposed use
  have hBK : bI t < K T := bI_lt_K htT'
  have hj : fI t < bI t := by unfold fI bI; omega
  have hprev : ∀ s < bI t, cls (aMat T) aTr s = cls (aMat T) aTr (bI t) →
      cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (bI t)
        (pTh c T Fs Gs (bI t))) s s ≠ 0 := by
    intro s hs hcl
    have hcs := piv_cls_bI T (hs.trans hBK) hcl
    have hst : s = bI ((s - 2) / 5) := by unfold bI; omega
    have ht' : (s - 2) / 5 < t := by unfold bI at hs; omega
    rw [piv_stage hφ hs, hst]
    exact (ih _ ht' (by omega)).2 (by omega)
  have hjs : ∀ s < bI t, cls (aMat T) aTr s = cls (aMat T) aTr (bI t) → s < fI t := by
    intro s hs hcl
    have hcs := piv_cls_bI T (hs.trans hBK) hcl
    unfold fI bI at *; omega
  obtain ⟨B, hB0, hB⟩ := AdamMlp.Uf_bound hc.adam t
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
        = r0 1 - c.η * AdamMlp.Uf c.adam t (fun r : Fin t => gV c r0 (idealZ c Fs Gs r0 mo) r) := rfl
    rw [hvv, hone]
    have hb : |c.η * AdamMlp.Uf c.adam t (fun r : Fin t => gV c r0 (idealZ c Fs Gs r0 mo) r)| ≤ |c.η| * B := by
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

end Piv

/-- **The pivots of every use of W for the consistent pair (Fstar, Gstar)**, the hypothesis of
    `rankStable_of_pivots`. Hypotheses: Reg c; η ≠ 0; γ ≠ 0; ηG = 0 or act has a zero (a sufficient proof device:
    the forward pivots are taken at a row with act(h1_t) = 0); act injective; act' never 0 and not constant;
    ℓ' never 0; 0 ≤ β₁ < 1. -/
theorem allPivots_star {c : Cfg} (hc : Reg c) (T : ℕ) (hη : c.η ≠ 0) (hγ : c.γ ≠ 0)
    (hzero : c.ηG = 0 ∨ ∃ z, c.act z = 0)
    (hinj : Function.Injective c.act) (hdact : ∀ x, c.dact x ≠ 0) (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2)
    (hdl : ∀ f, c.dl f ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) : AllPivots c T (Fstar c T) (Gstar c T) :=
  have h := piv_all hc (outerPL_star T hc).1 (outerPL_star T hc).2 hη hγ hzero hinj hdact hdact2 hdl hβ0 hβ1
  ⟨fun t ht => (h t ht).1, fun t ht => (h t ht.le).2 ht⟩

end TensorEngine.Programs.NormAdamExec
