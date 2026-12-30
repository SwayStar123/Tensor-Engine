/- The limit pivots of the uses of W in the ideal NormAdam program, by the argument of `AdamMlp.Pivots`: the first
   forward use fI 0 and the first transposed use bI 0 are first-of-class pivots (`GenX.pivot_first_ne`); from then
   on they are later-use pivots (`GenX.pivot_ne_of_dep`). The norm adds requirements: the forward input
   x1_t = g_t act(h1_t) s(μ_t) must depend on the coordinate of bI (t − 1), which moves both act(h1_t) and, for a
   trained gain, g_t. A frozen gain (η_G = 0, value γ ≠ 0) leaves act(h1_t), moved by Adam's newest U-gradient
   entry. A trained gain is taken at a row whose earlier gain gradients vanish (`zeroRow`) and whose h1 lies where the bounded injective
   act is nearly a nonzero constant (`window_of_inj`): there the newest gain update separates two row values. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.NormAdam.IdealPL
import TensorEngine.Proofs.NormAdam.NetLimit
import TensorEngine.Proofs.NormAdam.PivDefs
import TensorEngine.Proofs.Programs.Adam.Pivots

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

/-! ### Classes and first uses -/

section Cls

variable (T : ℕ)

/-- The class of instruction k (< K T) equals that of bI t iff k is a transposed use of W. -/
lemma piv_cls_bI {k t : ℕ} (hk : k < K T) (hc : cls (aMat T) aTr k = cls (aMat T) aTr (bI t)) :
    3 ≤ k ∧ (k - 3) % 5 = 3 := by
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
    3 ≤ k ∧ (k - 3) % 5 = 1 := by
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

lemma piv_first_init {k : ℕ} (hk : k < 3) : ∀ s < k, aMat T s ≠ aMat T k := by
  intro s hs hm
  have h1 := aMat_notW (T := T) (show s < K T by unfold K; omega) (by unfold IsW; omega)
  have h2 := aMat_notW (T := T) (show k < K T by unfold K; omega) (by unfold IsW; omega)
  rw [hm] at h1
  omega

end Cls

/-! ### Two real facts -/

section Real

/-- A strictly monotone bounded function is within ε of a nonzero constant (its sup or its inf) on a window of any
    half-width. -/
lemma window_of_strictMono {f : ℝ → ℝ} (hf : StrictMono f) {B : ℝ} (hB : ∀ x, |f x| ≤ B) :
    ∃ A ≠ 0, ∀ ε > 0, ∀ M, ∃ l, ∀ x, |x - l| ≤ M → |f x - A| < ε := by
  have ha : BddAbove (Set.range f) := ⟨B, fun _ ⟨x, hx⟩ => hx ▸ (abs_le.1 (hB x)).2⟩
  have hb : BddBelow (Set.range f) := ⟨-B, fun _ ⟨x, hx⟩ => hx ▸ (abs_le.1 (hB x)).1⟩
  have hIS : ⨅ x, f x < ⨆ x, f x := ((ciInf_le hb 0).trans_lt (hf zero_lt_one)).trans_le (le_ciSup ha 1)
  by_cases hS : ⨆ x, f x = 0
  · refine ⟨⨅ x, f x, by linarith, fun ε hε M => ?_⟩
    obtain ⟨N, hN⟩ := exists_lt_of_ciInf_lt (show ⨅ x, f x < (⨅ x, f x) + ε by linarith)
    refine ⟨N - M, fun x hx => abs_lt.2 ⟨by linarith [ciInf_le hb x], ?_⟩⟩
    linarith [hf.monotone (show x ≤ N by linarith [(abs_le.1 hx).2])]
  · refine ⟨⨆ x, f x, hS, fun ε hε M => ?_⟩
    obtain ⟨N, hN⟩ := exists_lt_of_lt_ciSup (show (⨆ x, f x) - ε < ⨆ x, f x by linarith)
    refine ⟨N + M, fun x hx => abs_lt.2 ⟨?_, by linarith [le_ciSup ha x]⟩⟩
    linarith [hf.monotone (show N ≤ x by linarith [(abs_le.1 hx).1])]

/-- A continuous, injective, bounded function is within ε of a nonzero constant on a window of any half-width
    (near its nonzero limit at +∞ or −∞). -/
lemma window_of_inj {f : ℝ → ℝ} (hc : Continuous f) (hi : Function.Injective f) {B : ℝ} (hB : ∀ x, |f x| ≤ B) :
    ∃ A ≠ 0, ∀ ε > 0, ∀ M, ∃ l, ∀ x, |x - l| ≤ M → |f x - A| < ε := by
  rcases hc.strictMono_of_inj hi with h | h
  · exact window_of_strictMono h hB
  · obtain ⟨A, hA, hw⟩ := window_of_strictMono (f := fun x => f (-x)) (fun x y hxy => h (neg_lt_neg hxy))
      fun x => hB _
    refine ⟨A, hA, fun ε hε M => ?_⟩
    obtain ⟨l, hl⟩ := hw ε hε M
    refine ⟨-l, fun x hx => ?_⟩
    have := hl (-x) (by rwa [show -x - l = -(x - -l) by ring, abs_neg])
    simpa using this

/-- g X ≠ g' Y when g ≠ g' and X, Y are close enough to the same nonzero A. -/
lemma sep_aux {A X Y g g' : ℝ} (hg : g ≠ g') (hA : A ≠ 0)
    (hX : |X - A| < |g - g'| * |A| / (|g - g'| + 2 * |g| + 1))
    (hY : |Y - A| < |g - g'| * |A| / (|g - g'| + 2 * |g| + 1)) : g * X ≠ g' * Y := by
  set k := |g - g'|
  have hk : 0 < k := abs_pos.2 (sub_ne_zero.2 hg)
  have hD : 0 < k + 2 * |g| + 1 := by positivity
  set ε := k * |A| / (k + 2 * |g| + 1)
  have hεD : ε * (k + 2 * |g| + 1) = k * |A| := div_mul_cancel₀ _ hD.ne'
  intro h
  have he : k * |Y| = |g| * |Y - X| := by
    rw [← abs_mul, ← abs_mul, show (g - g') * Y = g * (Y - X) by linarith]
  have hYX : |Y - X| < 2 * ε := by
    calc |Y - X| = |(Y - A) - (X - A)| := by ring_nf
      _ ≤ |Y - A| + |X - A| := abs_sub _ _
      _ < 2 * ε := by linarith
  have hYA : |A| - ε < |Y| := by
    have := abs_sub_abs_le_abs_sub A Y
    rw [abs_sub_comm] at this
    linarith
  have h1 : k * (|A| - ε) < k * |Y| := mul_lt_mul_of_pos_left hYA hk
  have h2 : |g| * |Y - X| ≤ |g| * (2 * ε) := mul_le_mul_of_nonneg_left hYX.le (abs_nonneg _)
  have hε : 0 < ε := by positivity
  nlinarith [abs_nonneg g]

end Real

/-! ### Rows of the limit at a stage -/

section Stage

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

/-- The limit output f*_t, as the transposed use bI t reads it. -/
abbrev fLim (t : ℕ) : ℝ := (limP c T Fs Gs).pMom (bI t) (oI t)

/-- The output event of an ideal row is the moment f_t it reads. -/
lemma idealZ_oI (u m : ℕ → ℝ) (t : ℕ) : idealZ c Fs Gs u m (5 * t + 2) = m (oI t) := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), show (5 * t + 2) / 5 = t by omega]

lemma piv_inp (u : ℕ) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).pTh u) u u
        (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).pTh u) ξ)
      = phiRow c u ((limP c T Fs Gs).pRow u ξ) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ξ) ((limP c T Fs Gs).pMom u)) := by
  unfold GenX.inpM
  rw [dite_eq_left le_rfl, one_mul]
  rfl

lemma piv_phi_lt_three {k : ℕ} (hk : k < 3) (m u : Fin k → ℝ) : idealPhi c Fs Gs k m u = 1 := by
  unfold idealPhi phiRow
  rw [ite_eq_right (fun h => by omega), ite_eq_right (fun h => by omega)]

/-- The first G-vars (h1_0, v_0 and the gain's unused input) are the Gaussian coordinates ξ_0, ξ_1, ξ_2 at every
    later stage. -/
lemma piv_row_first {u k : ℕ} (hk : k < 3) (hu : k < u) (ξ : Fin u → ℝ) :
    (limP c T Fs Gs).pRow u ξ k = ξ ⟨k, hu⟩ :=
  (limP c T Fs Gs).pRow_first hu (piv_phi_lt_three c Fs Gs hk) (piv_first_init T hk) ξ

end Stage

/-! ### The moment events of an ideal row do not read the row -/

section Mom

variable {c : Cfg} (Fs Gs : OuterFns) (u m : ℕ → ℝ) (t : ℕ)

lemma idealZ_mu : idealZ c Fs Gs u m (5 * t) = m (muI t) := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [ite_eq_left (by omega), show 5 * t / 5 = t by omega]

lemma idealZ_out : idealZ c Fs Gs u m (5 * t + 2) = m (oI t) := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), show (5 * t + 2) / 5 = t by omega]

lemma idealZ_tau : idealZ c Fs Gs u m (5 * t + 4) = m (tauI t) := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
    show (5 * t + 4) / 5 = t by omega]

end Mom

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

/-- With the G-vars below the transposed use at step t kept, g_(t+1) is g_t − ηG adS of the earlier gain gradients
    with the newest entry (u'(bI t) − η yB_t) act(h1_t) s(μ_t). -/
lemma piv_gm_succ (u u' m : ℕ → ℝ) (t : ℕ) (hu : ∀ i < bI t, u i = u' i) :
    gm c u' (idealZ c Fs Gs u' m) (t + 1) = gm c u (idealZ c Fs Gs u m) t
      - c.ηG * adS c (fun r : Fin (t + 1) => if (r : ℕ) = t then
          (u' (bI t) - c.η * idealZ c Fs Gs u m (5 * t + 3)) * aa c u (idealZ c Fs Gs u m) t
            * sc c (idealZ c Fs Gs u m) t
        else gG c u (idealZ c Fs Gs u m) r) := by
  have hz : ∀ e < 5 * t + 5, idealZ c Fs Gs u m e = idealZ c Fs Gs u' m e := by
    intro e he
    by_cases h4 : e = 5 * t + 4
    · rw [h4, idealZ_tau, idealZ_tau]
    · exact idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by unfold bI; omega)) (fun _ _ => rfl)
  rw [gm_succ, gm_congr u' u _ (idealZ c Fs Gs u m) t
    (fun i hi => (hu i (by unfold muI bI at *; omega)).symm) (fun e he => (hz e (by omega)).symm)]
  congr 2
  congr 1
  funext r
  have hr := r.isLt
  split_ifs with h
  · unfold gG dx
    rw [h, ← hz (5 * t + 3) (by omega), sc_congr _ (idealZ c Fs Gs u m) t (fun e he => (hz e (by omega)).symm),
      aa_congr u' u _ (idealZ c Fs Gs u m) t (fun i hi => (hu i (by unfold muI bI at *; omega)).symm)
        (fun e he => (hz e (by omega)).symm)]
  · exact gG_congr u' u _ _ r (fun i hi => (hu i (by unfold tauI bI at *; omega)).symm)
      (fun e he => (hz e (by omega)).symm)

end Shift

/-! ### The pivots of all uses of W -/

section Piv

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns}

/-- h1_t stays within |η| sup |Uf_t| of h1_0. -/
lemma h1_near {u z : ℕ → ℝ} {t : ℕ} {B : ℝ} (hB : ∀ p : Fin t → ℝ, |AdamMlp.Uf c.adam t p| ≤ B) :
    |h1 c u z t - u 0| ≤ |c.η| * B := by
  rw [h1_eq_Uf, sub_sub_cancel_left, abs_neg, abs_mul]
  exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)

/-- The gain is still γ when its gradient rows vanished (or ηG = 0). -/
lemma gm_eq_init {u z : ℕ → ℝ} {t : ℕ} (h : c.ηG = 0 ∨ ∀ r < t, gG c u z r = 0) : gm c u z t = c.γ := by
  rw [gm_eq_Uf]
  rcases h with h | h
  · rw [h, zero_mul, sub_zero]
  have h0 : (fun r : Fin t => gG c u z r) = fun _ => 0 := funext fun r => h r r.isLt
  rw [h0]
  simp [AdamMlp.Uf, AdamMlp.adS, AdamMlp.ema, Training.adamUpd]

/-- A stage-u row with h1_0 = l whose δx1_r vanish for r < t: coordinate bI r is moved so that its row value
    g^(bI r) equals η yB_r. -/
def zeroRow (u : ℕ) (l : ℝ) : ℕ → Fin u → ℝ
  | 0 => fun i => if (i : ℕ) = 0 then l else 0
  | r + 1 => if h : bI r < u then (limP c T Fs Gs).mvRow ⟨bI r, h⟩ (zeroRow u l r)
      (c.η * idealZ c Fs Gs ((limP c T Fs Gs).pRow u (zeroRow u l r)) ((limP c T Fs Gs).pMom u) (5 * r + 3))
    else zeroRow u l r

variable (hc : Reg c) (hF : AdamMlp.OuterPL Fs) (hG : AdamMlp.OuterPL Gs)
include hc hF hG

/-- `zeroRow` keeps h1_0 = l and zeroes δx1_r for r < t. -/
lemma zeroRow_spec {u t : ℕ} (hu : muI t ≤ u) (hP : ∀ r < t, (limP c T Fs Gs).piv (bI r)) :
    (∀ l, zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t ⟨0, by unfold muI at hu; omega⟩ = l) ∧
    (∀ l r, r < t → dx c ((limP c T Fs Gs).pRow u (zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t))
      (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t))
        ((limP c T Fs Gs).pMom u)) r = 0) := by
  have hφ := jointPL_idealPhi hc hF hG
  set mo := (limP c T Fs Gs).pMom u
  induction t with
  | zero =>
      exact ⟨fun l => by simp [zeroRow], fun l r hr => absurd hr (Nat.not_lt_zero r)⟩
  | succ t ih =>
      have hbt : bI t < u := by unfold bI muI at *; omega
      obtain ⟨h0, hdx⟩ := ih (by unfold muI at *; omega) fun r hr => hP r (by omega)
      have hL := slope_ne _ _ _ _ hφ hbt (hP t (by omega))
      have hstep : ∀ l, zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l (t + 1) = (limP c T Fs Gs).mvRow ⟨bI t, hbt⟩
          (zeroRow u l t) (c.η * idealZ c Fs Gs ((limP c T Fs Gs).pRow u (zeroRow u l t)) mo (5 * t + 3)) := fun l => by
        rw [zeroRow, dite_eq_left hbt]
      refine ⟨fun l => ?_, fun l r hr => ?_⟩
      · have hne : (⟨0, by unfold bI at hbt; omega⟩ : Fin u) ≠ ⟨bI t, hbt⟩ := by
          simp only [ne_eq, Fin.mk.injEq]
          unfold bI
          omega
        rw [hstep, LimProg.mvRow_ne _ _ _ hne]
        exact h0 l
      · have hlt : ∀ i < bI t, (limP c T Fs Gs).pRow u (zeroRow u l t) i = (limP c T Fs Gs).pRow u (zeroRow u l (t + 1)) i :=
          fun i hi => by rw [hstep, LimProg.mvRow_lt _ _ _ hi]
        have hz : ∀ e < 5 * t + 4, idealZ c Fs Gs ((limP c T Fs Gs).pRow u (zeroRow u l t)) mo e =
            idealZ c Fs Gs ((limP c T Fs Gs).pRow u (zeroRow u l (t + 1))) mo e := fun e he =>
          idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hlt b (by unfold bI; omega)) (fun _ _ => rfl)
        rcases (show r < t ∨ r = t by omega) with hr | rfl
        · rw [← hdx l r hr]
          exact (dx_congr _ _ _ _ r (fun i hi => hlt i (by unfold tauI bI at *; omega))
            (fun e he => hz e (by omega))).symm
        · unfold dx
          rw [← hz _ (by omega), hstep, LimProg.mvRow_self _ hL]
          exact sub_self _

variable (hη : c.η ≠ 0) (hγ : c.γ ≠ 0)
  (hinj : Function.Injective c.act) (hdact : ∀ x, c.dact x ≠ 0) (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2)
  (hdl : ∀ t < T, c.dl (fLim c T Fs Gs t) ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hη hγ hinj hdact hdact2 hdl hβ0 hβ1

/-- **Every pivot of a use of W is nonzero**: the forward use at step t ≤ T and the transposed one (t < T). -/
theorem piv_all : ∀ t ≤ T, (limP c T Fs Gs).piv (fI t) ∧ (t < T → (limP c T Fs Gs).piv (bI t)) := by
  have hφ := jointPL_idealPhi hc hF hG
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT
  have hFK : fI t < K T := fI_lt_K htT
  -- the forward use
  have hF' : (limP c T Fs Gs).piv (fI t) := by
    have hprev : ∀ s < fI t, cls (aMat T) aTr s = cls (aMat T) aTr (fI t) →
        cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (fI t)
          ((limP c T Fs Gs).pTh (fI t))) s s ≠ 0 := by
      intro s hs hcl
      have hcs := piv_cls_fI T (hs.trans hFK) hcl
      have hst : s = fI ((s - 3) / 5) := by unfold fI; omega
      have ht' : (s - 3) / 5 < t := by unfold fI at hs; omega
      rw [chol_stage _ _ _ _ hφ hs, hst]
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
        exact mul_ne_zero (mul_ne_zero hγ hx0) (hc.scalePos _).ne'
    | succ t' =>
        have hj : bI t' < fI (t' + 1) := by unfold bI fI; omega
        have hBp : (limP c T Fs Gs).piv (bI t') := (ih t' (Nat.lt_succ_self t') (by omega)).2 (by omega)
        set u := fI (t' + 1) with hu
        have hLne : GenX.pg ((limP c T Fs Gs).pTh u) 0 (bI t') (bI t') ≠ 0 := slope_ne _ _ _ _ hφ hj hBp
        set mo := (limP c T Fs Gs).pMom u
        -- x1_(t'+1) = g_(t'+1) act(h1_(t'+1)) s(μ_(t'+1)) moves with the row value y of bI t' at some row
        suffices key : ∃ (ξ : Fin u → ℝ) (y1 y2 : ℝ),
            gm c ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y1))
                (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y1)) mo) (t' + 1)
              * aa c ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y1))
                (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y1)) mo) (t' + 1)
            ≠ gm c ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y2))
                (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y2)) mo) (t' + 1)
              * aa c ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y2))
                (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y2)) mo) (t' + 1) by
          obtain ⟨ξ, y1, y2, hne⟩ := key
          refine GenX.pivot_ne_of_dep (aMat T) aTr (fun _ => 1) (idealPsi c Fs Gs) hφ hFK hj hprev
            (fun s hs hcl => by
              have hcs := piv_cls_fI T (hs.trans hFK) hcl
              unfold fI bI at *; omega)
            ⟨(limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y1, ξ ⟨bI t', hj⟩ + (y2 - (limP c T Fs Gs).pRow u ξ (bI t'))
              / GenX.pg ((limP c T Fs Gs).pTh u) 0 (bI t') (bI t'), ?_⟩
          rw [show Function.update ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y1) _ _ = (limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ y2 from
            Function.update_idem _ _ _, piv_inp, piv_inp, phiRow_fI, phiRow_fI]
          unfold x1 sc
          rw [idealZ_mu, idealZ_mu]
          exact fun h => hne (mul_right_cancel₀ (hc.scalePos _).ne' h).symm
        by_cases hG0 : c.ηG = 0
        · -- a frozen gain: Adam's newest U-gradient entry takes opposite values at two row values
          set ξ : Fin u → ℝ := fun _ => 0
          set r0 := (limP c T Fs Gs).pRow u ξ
          set Z0 := idealZ c Fs Gs r0 mo
          set s := sc c Z0 t'
          have hs : s ≠ 0 := (hc.scalePos _).ne'
          set C := aa c r0 Z0 t' * Z0 (5 * t' + 4) * s ^ 3
          set Dh := c.dact (h1 c r0 Z0 t')
          set g : Fin (t' + 1) → ℝ := fun r => c.dact (h1 c r0 Z0 r) * dA c r0 Z0 r
          set yp := c.η * Z0 (5 * t' + 3) + (C + 1) / (c.γ * s)
          set ym := c.η * Z0 (5 * t' + 3) + (C - 1) / (c.γ * s)
          refine ⟨ξ, yp, ym, ?_⟩
          rw [gm_eq_init (Or.inl hG0), gm_eq_init (Or.inl hG0)]
          unfold aa
          intro h
          have h2 := hinj (mul_left_cancel₀ hγ h)
          rw [piv_h1_succ r0 _ mo t' (fun i hi => (LimProg.mvRow_lt ⟨_, hj⟩ ξ yp hi).symm),
            piv_h1_succ r0 _ mo t' (fun i hi => (LimProg.mvRow_lt ⟨_, hj⟩ ξ ym hi).symm), LimProg.mvRow_self ⟨_, hj⟩ hLne,
            LimProg.mvRow_self ⟨_, hj⟩ hLne, gm_eq_init (Or.inl hG0)] at h2
          have hDh : Dh ≠ 0 := hdact _
          have e1 : (fun r : Fin (t' + 1) => if (r : ℕ) = t' then
              Dh * (c.γ * (yp - c.η * Z0 (5 * t' + 3)) * s - C) else g r)
              = fun r : Fin (t' + 1) => if (r : ℕ) = t' then Dh else g r :=
            funext fun r => by split_ifs <;> first | rfl | (simp only [yp]; field_simp; ring)
          have e2 : (fun r : Fin (t' + 1) => if (r : ℕ) = t' then
              Dh * (c.γ * (ym - c.η * Z0 (5 * t' + 3)) * s - C) else g r)
              = fun r : Fin (t' + 1) => if (r : ℕ) = t' then -Dh else g r :=
            funext fun r => by split_ifs <;> first | rfl | (simp only [ym]; field_simp; ring)
          have h4 := mul_left_cancel₀ hη (sub_right_injective h2)
          rw [e1, e2] at h4
          exact AdamMlp.piv_adS_flip hc.adam.regA hβ0 hβ1 g hDh h4
        · -- a trained gain: at a row whose earlier gain gradients vanish (`zeroRow`) and whose h1 stays in a window
          -- where act is nearly a nonzero constant A, the newest gain update takes two values gp ≠ gq while
          -- act(h1_(t'+1)) ≈ A at both row values
          obtain ⟨Ba, hBa⟩ := hc.actB
          obtain ⟨A, hA, hwin⟩ := window_of_inj hc.act.continuous hinj hBa
          set e : ℝ → Fin (t' + 1) → ℝ := fun q r => if (r : ℕ) = t' then q else 0 with he
          set gp := c.γ - c.ηG * adS c (e 1)
          set gq := c.γ - c.ηG * adS c (e (-1))
          have hgpq : gp ≠ gq := fun h => AdamMlp.piv_adS_flip hc.adam.regA hβ0 hβ1 (fun _ => 0) one_ne_zero
            (mul_left_cancel₀ hG0 (sub_right_injective h))
          have hk : 0 < |gp - gq| := abs_pos.2 (sub_ne_zero.2 hgpq)
          obtain ⟨B1, hB10, hB1⟩ := AdamMlp.Uf_bound hc.adam.regA t'
          obtain ⟨B2, hB20, hB2⟩ := AdamMlp.Uf_bound hc.adam.regA (t' + 1)
          set ε := |gp - gq| * |A| / (|gp - gq| + 2 * |gp| + 1)
          have hεlt : ε < |A| := by
            rw [div_lt_iff₀ (by positivity)]
            nlinarith [abs_pos.2 hA, abs_nonneg gp]
          obtain ⟨l, hl⟩ := hwin ε (by positivity) (|c.η| * B1 + |c.η| * B2)
          obtain ⟨h0, hdx⟩ := zeroRow_spec hc hF hG (show muI t' ≤ u by rw [hu]; unfold muI fI; omega)
            fun r hr => (ih r (by omega) (by omega)).2 (by omega)
          have hu0 : 0 < u := by rw [hu]; unfold fI; omega
          set ξ := zeroRow (c := c) (T := T) (Fs := Fs) (Gs := Gs) u l t'
          set r0 := (limP c T Fs Gs).pRow u ξ
          set Z0 := idealZ c Fs Gs r0 mo
          have hr0 : r0 0 = l := by
            show (limP c T Fs Gs).pRow u ξ 0 = l
            rw [piv_row_first c T Fs Gs (k := 0) (by norm_num) hu0]
            exact h0 l
          have hgG : ∀ r < t', gG c r0 Z0 r = 0 := fun r hr => by
            unfold gG
            rw [hdx l r hr, zero_mul, zero_mul]
          set a0 := aa c r0 Z0 t'
          have ha0 : a0 ≠ 0 := by
            have hn := h1_near (u := r0) (z := Z0) hB1
            rw [hr0] at hn
            have := hl _ (hn.trans (le_add_of_nonneg_right (mul_nonneg (abs_nonneg _) hB20)))
            intro h0'
            rw [show c.act (h1 c r0 Z0 t') = a0 from rfl, h0', zero_sub, abs_neg] at this
            linarith
          set s := sc c Z0 t'
          have hs : s ≠ 0 := (hc.scalePos _).ne'
          set y : ℝ → ℝ := fun q => c.η * Z0 (5 * t' + 3) + q / (a0 * s)
          have hgm : ∀ q, gm c ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ (y q)))
              (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ (y q))) mo) (t' + 1)
              = c.γ - c.ηG * adS c (e q) := by
            intro q
            rw [piv_gm_succ r0 _ mo t' (fun i hi => (LimProg.mvRow_lt ⟨_, hj⟩ ξ (y q) hi).symm), LimProg.mvRow_self ⟨_, hj⟩ hLne,
              gm_eq_init (Or.inr hgG)]
            congr 2
            congr 1
            funext r
            simp only [he]
            split_ifs with h
            · simp only [y]
              field_simp
              ring
            · exact hgG r (by omega)
          have hnear : ∀ q, |h1 c ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ (y q)))
              (idealZ c Fs Gs ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ (y q))) mo) (t' + 1) - l|
              ≤ |c.η| * B1 + |c.η| * B2 := fun q => by
            have hn := h1_near (u := (limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ (y q)))
              (z := idealZ c Fs Gs ((limP c T Fs Gs).pRow u ((limP c T Fs Gs).mvRow ⟨bI t', hj⟩ ξ (y q))) mo) hB2
            rw [LimProg.mvRow_lt ⟨_, hj⟩ ξ (y q) (show 0 < bI t' by unfold bI; omega)] at hn
            rw [show (limP c T Fs Gs).pRow u ξ 0 = l from hr0] at hn
            exact hn.trans (le_add_of_nonneg_left (mul_nonneg (abs_nonneg _) hB10))
          refine ⟨ξ, y 1, y (-1), ?_⟩
          rw [hgm, hgm]
          exact sep_aux hgpq hA (hl _ (hnear 1)) (hl _ (hnear (-1)))
  refine ⟨hF', fun htT' => ?_⟩
  -- the transposed use
  have hBK : bI t < K T := bI_lt_K htT'
  have hj : fI t < bI t := by unfold fI bI; omega
  have hprev : ∀ s < bI t, cls (aMat T) aTr s = cls (aMat T) aTr (bI t) →
      cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (bI t)
        ((limP c T Fs Gs).pTh (bI t))) s s ≠ 0 := by
    intro s hs hcl
    have hcs := piv_cls_bI T (hs.trans hBK) hcl
    have hst : s = bI ((s - 3) / 5) := by unfold bI; omega
    have ht' : (s - 3) / 5 < t := by unfold bI at hs; omega
    rw [chol_stage _ _ _ _ hφ hs, hst]
    exact (ih _ ht' (by omega)).2 (by omega)
  have hjs : ∀ s < bI t, cls (aMat T) aTr s = cls (aMat T) aTr (bI t) → s < fI t := by
    intro s hs hcl
    have hcs := piv_cls_bI T (hs.trans hBK) hcl
    unfold fI bI at *
    omega
  obtain ⟨B, hB0, hB⟩ := AdamMlp.Uf_bound hc.adam.regA t
  set u := bI t with hu
  set mo := (limP c T Fs Gs).pMom u
  set R : ℝ := 1 + |c.η| * B with hR
  set ξ0 : Fin u → ℝ := fun i => if (i : ℕ) = 1 then R else 0 with hξ0
  set L := GenX.pg ((limP c T Fs Gs).pTh u) 0 (fI t) (fI t) with hL
  have hLne : L ≠ 0 := slope_ne _ _ _ _ hφ hj hF'
  set r0 := (limP c T Fs Gs).pRow u ξ0
  set a := h2 c r0 (idealZ c Fs Gs r0 mo) t with ha
  obtain ⟨y1, y2, hy⟩ := hdact2
  obtain ⟨y, hya⟩ : ∃ y, c.dact y ≠ c.dact a := by
    by_cases h1 : c.dact y1 = c.dact a
    · exact ⟨y2, fun h2 => hy (h1.trans h2.symm)⟩
    · exact ⟨y1, h1⟩
  have hone : r0 1 = R := by
    show (limP c T Fs Gs).pRow u ξ0 1 = R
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
  have hagree : ∀ i < fI t, r0 i = (limP c T Fs Gs).pRow u ξ1 i :=
    fun i hi => (LimProg.pRow_update_lt ξ0 ⟨fI t, hj⟩ _ hi).symm
  have hsh := piv_shift_fI (c := c) (Fs := Fs) (Gs := Gs) r0 ((limP c T Fs Gs).pRow u ξ1) mo t
    (L * (ξ0 ⟨fI t, hj⟩ + (y - a) / L - ξ0 ⟨fI t, hj⟩)) hagree
    (LimProg.pRow_update_self ξ0 ⟨fI t, hj⟩ _)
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
  have hl : c.dl (idealZ c Fs Gs r0 mo (5 * t + 2)) ≠ 0 := by
    rw [idealZ_oI]
    exact hdl t htT'
  exact hya (mul_left_cancel₀ (mul_ne_zero hl hv0) h)

end Piv

/-- **The pivots of every use of W the run reads for the consistent pair (Fstar, Gstar)** are nonzero (`AllPivots`).
    Hypotheses: Reg c; η ≠ 0; γ ≠ 0; act injective; act' never 0 and not constant; ℓ' ≠ 0 at the limit outputs;
    0 ≤ β₁ < 1. -/
theorem allPivots_star {c : Cfg} (hc : Reg c) (T : ℕ) (hη : c.η ≠ 0) (hγ : c.γ ≠ 0)
    (hinj : Function.Injective c.act) (hdact : ∀ x, c.dact x ≠ 0) (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2)
    (hdl : ∀ t < T, c.dl (fLim c T (Fstar c T) (Gstar c T) t) ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) :
    AllPivots c T (Fstar c T) (Gstar c T) :=
  have hF := AsNet.outerPL_star (e := NonSmooth.fnE c.dact (.var 0)) (T := T) hc.regA hc.dactB
    (AdamMlp.lipWF_fnE hc.dact) (fun _ => rfl)
  have h := piv_all hc hF.1 hF.2 hη hγ hinj hdact hdact2 hdl hβ0 hβ1
  ⟨fun t ht => (h t ht).1, fun t ht => (h t ht.le).2 ht⟩

end TensorEngine.Programs.NormAdamExec
