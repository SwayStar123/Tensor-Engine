/- τ*_w > 0 for every step w < T (the limit Frobenius moment of Muon's Nesterov input), for any normalisation map
   under which the program is jointly pseudo-Lipschitz (`tau_pos`), and then for the executed program (`tau_exec_pos`,
   by induction on w: τ*_w reads only the cores of steps w' < w, so a clip below τ*_(<w) is inactive there).

   Route: τ*_w = Σ_(s,r) c_s c_r P_sr Q_sr with P = (E δ_r δ_s), Q = (E x_r x_s) the limit Gram matrices of the
   inputs of the transposed and forward uses of W_0 (`mom_q_gram`, `mom_p_gram`). At nonzero pivots (`mu_pivots`)
   they are ℓ ℓᵀ and m mᵀ with ℓ, m the limit Cholesky factors (`chol_identity`), lower triangular, so
   τ*_w = Σ_(t,t') (Σ_s c_s ℓ_st m_st')² ≥ (c_w ℓ_ww m_ww)² > 0 (c_w = 1 + μ ≠ 0, ℓ_ww and m_ww the pivots). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Muon.Final
import TensorEngine.Proofs.Programs.Muon.TauGen

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

/-! ### The classes of the forward and transposed uses of W, by step -/

section Cls

variable (T : ℕ)

lemma bIdx_inj {a b : ℕ} (h : bIdx T a = bIdx T b) : a = b := by
  unfold bIdx at h
  exact Nat.eq_of_mul_eq_mul_left (bsz_pos T) (by omega)

lemma fIdx_inj {a b : ℕ} (h : fIdx T a = fIdx T b) : a = b := by
  unfold fIdx at h
  exact Nat.eq_of_mul_eq_mul_left (bsz_pos T) (by omega)

lemma bIdx_le_bIdx {a b : ℕ} (h : a ≤ b) : bIdx T a ≤ bIdx T b := by
  rcases h.lt_or_eq with h | rfl
  · exact (bIdx_lt_bIdx T h).le
  · exact le_rfl

lemma fIdx_le_fIdx {a b : ℕ} (h : a ≤ b) : fIdx T a ≤ fIdx T b := by
  rcases h.lt_or_eq with h | rfl
  · exact (fIdx_lt_fIdx T h).le
  · exact le_rfl

/-- The members of the transposed class up to bIdx s are bIdx t, t ≤ s. -/
lemma sum_cls_bwd {w s : ℕ} (hw : w < T) (hs : s ≤ w) (f : ℕ → ℝ) :
    (∑ t : Fin (bIdx T s + 1), if cls (tMat T) (tTr T) t = cls (tMat T) (tTr T) (bIdx T w) then f t else 0)
      = ∑ t : Fin (s + 1), f (bIdx T t) := by
  rw [Fin.sum_univ_eq_sum_range (fun t => if cls (tMat T) (tTr T) t = cls (tMat T) (tTr T) (bIdx T w) then f t else 0),
    Fin.sum_univ_eq_sum_range (fun t => f (bIdx T t)), ← Finset.sum_filter]
  have himg : (range (bIdx T s + 1)).filter (fun t => cls (tMat T) (tTr T) t = cls (tMat T) (tTr T) (bIdx T w))
      = (range (s + 1)).image (bIdx T) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_image]
    constructor
    · rintro ⟨hx, hc⟩
      have hxK : x < tK T := lt_of_lt_of_le hx (Nat.succ_le_of_lt (bIdx_lt_tK T (hs.trans hw.le)))
      obtain ⟨t', -, rfl⟩ := cls_eq_bwd T hw hxK hc
      refine ⟨t', ?_, rfl⟩
      by_contra h
      exact absurd hx (not_lt.2 (Nat.succ_le_of_lt (bIdx_lt_bIdx T (by omega))))
    · rintro ⟨t, ht, rfl⟩
      refine ⟨Nat.lt_succ_of_le (bIdx_le_bIdx T (Nat.lt_succ_iff.1 ht)), (cls_eq_iff _ _).2 ⟨?_, ?_⟩⟩
      · rw [tMat_bIdx T (by omega), tMat_bIdx T hw]
      · rw [tTr_bIdx T (by omega), tTr_bIdx T hw]
  rw [himg, Finset.sum_image fun a _ b _ h => bIdx_inj T h]

/-- The members of the forward class up to fIdx s are fIdx t, t ≤ s. -/
lemma sum_cls_fwd {w s : ℕ} (hw : w ≤ T) (hs : s ≤ w) (f : ℕ → ℝ) :
    (∑ t : Fin (fIdx T s + 1), if cls (tMat T) (tTr T) t = cls (tMat T) (tTr T) (fIdx T w) then f t else 0)
      = ∑ t : Fin (s + 1), f (fIdx T t) := by
  rw [Fin.sum_univ_eq_sum_range (fun t => if cls (tMat T) (tTr T) t = cls (tMat T) (tTr T) (fIdx T w) then f t else 0),
    Fin.sum_univ_eq_sum_range (fun t => f (fIdx T t)), ← Finset.sum_filter]
  have himg : (range (fIdx T s + 1)).filter (fun t => cls (tMat T) (tTr T) t = cls (tMat T) (tTr T) (fIdx T w))
      = (range (s + 1)).image (fIdx T) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_image]
    constructor
    · rintro ⟨hx, hc⟩
      have hxK : x < tK T := lt_of_lt_of_le hx (Nat.succ_le_of_lt (fIdx_lt_tK T (hs.trans hw)))
      obtain ⟨t', rfl⟩ := cls_eq_fwd T hxK hc
      refine ⟨t', ?_, rfl⟩
      by_contra h
      exact absurd hx (not_lt.2 (Nat.succ_le_of_lt (fIdx_lt_fIdx T (by omega))))
    · rintro ⟨t, ht, rfl⟩
      refine ⟨Nat.lt_succ_of_le (fIdx_le_fIdx T (Nat.lt_succ_iff.1 ht)), (cls_eq_iff _ _).2 ⟨?_, ?_⟩⟩
      · rw [tMat_fIdx, tMat_fIdx]
      · rw [tTr_fIdx, tTr_fIdx]
  rw [himg, Finset.sum_image fun a _ b _ h => fIdx_inj T h]

/-- A sum over t ≤ a of terms vanishing for t > a equals the sum over t ≤ w (a ≤ w). -/
lemma sum_extend {a w : ℕ} (haw : a ≤ w) (g : ℕ → ℝ) (hg : ∀ t, a < t → g t = 0) :
    ∑ t : Fin (a + 1), g t = ∑ t : Fin (w + 1), g t := by
  rw [Fin.sum_univ_eq_sum_range g, Fin.sum_univ_eq_sum_range g]
  refine Finset.sum_subset (Finset.range_mono (Nat.succ_le_succ haw)) fun t _ hn => hg t ?_
  rw [Finset.mem_range] at hn
  omega

end Cls

/-! ### Continuity of the row functions in the row -/

lemma continuous_append_const {q : ℕ} (c : Fin q → ℝ) : Continuous fun v : Fin q → ℝ => Fin.append c v := by
  refine continuous_pi fun i => ?_
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i
  · simp only [Fin.append_left]
    exact continuous_const
  · simp only [Fin.append_right]
    exact continuous_apply i

lemma eg_append_left {q : ℕ} (c v : Fin q → ℝ) :
    eg (fun b : Fin q => (Fin.append c v : Fin (q + q) → ℝ) (Fin.castAdd q b)) = eg c := by
  simp only [Fin.append_left]

lemma eg_append_right {q : ℕ} (c v : Fin q → ℝ) :
    eg (fun b : Fin q => (Fin.append c v : Fin (q + q) → ℝ) (Fin.natAdd q b)) = eg v := by
  simp only [Fin.append_right]

/-! ### The limit Gram matrices of the inputs of W's uses are limit moments -/

section Gram

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact dl : ℝ → ℝ} {η lam : ℝ}

/-- The limit moments of the program, by index. -/
local notation "MN" => muMomStar T μ ks nz act dact dl η lam

lemma eg_MN {q b : ℕ} (hb : b < q) : (eg fun c : Fin q => MN c) b = MN b := by
  simp only [eg, dif_pos hb]

/-- The stored limit moment b at stage j > b is the limit moment. -/
lemma pg_mom {j b : ℕ} (hb : b < j) :
    eg (fun c : Fin j => pg (muTh T μ ks nz act dact dl η lam j) 4 c c) b = MN b := by
  simp only [eg, dif_pos hb]
  exact momStar_eq (tMat T) (tTr T) (fun _ => 1) _ _ hb

lemma muPsi_q {r s : ℕ} (hrs : r ≤ s) (hr : r < T) (m u : Fin (qIdx T r s) → ℝ) :
    muPsi T μ ks nz act dact dl η lam (qIdx T r s) m u
      = d2M T μ ks nz act dact dl η lam (eg u) (eg m) r * d2M T μ ks nz act dact dl η lam (eg u) (eg m) s := by
  have hp : posOf T (qIdx T r s) = T + 2 + r := posOf_eq T (by unfold bsz; omega)
  have hst : stepOf T (qIdx T r s) = s := stepOf_eq T (by unfold bsz; omega)
  unfold muPsi
  rw [hp, hst, if_neg (by omega), if_neg (by omega), if_pos ⟨by unfold qIdx; omega, by omega, by omega,
    by omega⟩, show T + 2 + r - (T + 2) = r by omega]

lemma muPsi_p {r s : ℕ} (hrs : r ≤ s) (hr : r < T) (m u : Fin (pIdx T r s) → ℝ) :
    muPsi T μ ks nz act dact dl η lam (pIdx T r s) m u
      = act (h1M T μ ks nz act dact η lam (eg u) (eg m) r) * act (h1M T μ ks nz act dact η lam (eg u) (eg m) s) := by
  have hp : posOf T (pIdx T r s) = r := posOf_eq T (by unfold bsz; omega)
  have hst : stepOf T (pIdx T r s) = s := stepOf_eq T (by unfold bsz; omega)
  unfold muPsi
  rw [hp, hst, if_pos ⟨by unfold pIdx; omega, hr, hrs⟩]

variable (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hnz : Lip nz)
include ha hd hl hnz

lemma continuous_d2M_row {q : ℕ} (t : ℕ) :
    Continuous fun v : Fin q → ℝ => d2M T μ ks nz act dact dl η lam (eg v) (eg fun b : Fin q => MN b) t := by
  obtain ⟨L, p, h⟩ := (plx_d2M (T := T) (μ := μ) (ks := ks) (η := η) (lam := lam) (a := q) ha hd hl hnz t).pl
  have := h.continuous.comp (continuous_append_const (fun b : Fin q => MN b))
  refine this.congr fun v => ?_
  simp only [Function.comp, eg_append_left, eg_append_right]

omit hl in
lemma continuous_h1M_row {q : ℕ} (t : ℕ) :
    Continuous fun v : Fin q → ℝ => act (h1M T μ ks nz act dact η lam (eg v) (eg fun b : Fin q => MN b) t) := by
  obtain ⟨L, p, h⟩ := ((plx_h1M (T := T) (μ := μ) (ks := ks) (η := η) (lam := lam) (a := q) ha hd hnz t).comp ha).pl
  have := h.continuous.comp (continuous_append_const (fun b : Fin q => MN b))
  refine this.congr fun v => ?_
  simp only [Function.comp, eg_append_left, eg_append_right]

/-- ⟨δ_r, δ_s⟩* (r ≤ s ≤ w < T) is the limit Gram entry of the inputs of the transposed uses at stage bIdx w. -/
lemma mom_q_gram {r s w : ℕ} (hrs : r ≤ s) (hsw : s ≤ w) (hw : w < T) :
    MN (qIdx T r s) = gramG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (bIdx T w)
      (muTh T μ ks nz act dact dl η lam (bIdx T w)) (bIdx T s) (bIdx T r) := by
  have hφ := jointPL_muPhi (T := T) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  set q := qIdx T r s with hq
  set j := bIdx T s with hj
  have hqj : q ≤ j := by rw [hq, hj]; unfold qIdx bIdx; omega
  rw [gramGM_stage (tMat T) (tTr T) (fun _ => 1) (GramCont.of_jointPL hφ) (bIdx_le_bIdx T hsw) le_rfl (bIdx_le_bIdx T hrs)]
  set F : (Fin q → ℝ) → ℝ := fun v => d2M T μ ks nz act dact dl η lam (eg v) (eg fun b : Fin q => MN b) s
    * d2M T μ ks nz act dact dl η lam (eg v) (eg fun b : Fin q => MN b) r with hF
  have hFc : Continuous F := (continuous_d2M_row ha hd hl hnz s).mul (continuous_d2M_row ha hd hl hnz r)
  have hfs : fIdx T s < q := by rw [hq]; unfold fIdx qIdx; omega
  have hos : outIdx T s < q := by rw [hq]; unfold outIdx qIdx; omega
  have hfr : fIdx T r ≤ fIdx T s := fIdx_le_fIdx T hrs
  have hor : outIdx T r ≤ outIdx T s := by unfold outIdx; have := Nat.mul_le_mul_left (bsz T) hrs; omega
  -- the gram integrand at stage j is F of the first q coordinates
  have hgram : ∀ ξ : Fin j → ℝ,
      inpM (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (muTh T μ ks nz act dact dl η lam j) j (bIdx T s)
          (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) j
            (muTh T μ ks nz act dact dl η lam j) ξ)
        * inpM (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (muTh T μ ks nz act dact dl η lam j) j (bIdx T r)
          (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) j
            (muTh T μ ks nz act dact dl η lam j) ξ)
        = F (fun c : Fin q => zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) j
            (muTh T μ ks nz act dact dl η lam j) ξ (Fin.castLE hqj c)) := by
    intro ξ
    have hinp : ∀ t ≤ s, inpM (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (muTh T μ ks nz act dact dl η lam j) j
        (bIdx T t) (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) j
          (muTh T μ ks nz act dact dl η lam j) ξ)
        = d2M T μ ks nz act dact dl η lam (eg fun c : Fin q => zG (tMat T) (tTr T) (fun _ => 1)
            (muPhi T μ ks nz act dact dl η lam) j (muTh T μ ks nz act dact dl η lam j) ξ (Fin.castLE hqj c))
            (eg fun b : Fin q => MN b) t := by
      intro t hts
      have hbt : bIdx T t ≤ j := by rw [hj]; exact bIdx_le_bIdx T hts
      unfold inpM
      rw [dif_pos hbt, one_mul, muPhi_bIdx T μ ks nz act dact dl η lam (by omega)]
      have hft : fIdx T t ≤ fIdx T s := fIdx_le_fIdx T hts
      have hot : outIdx T t ≤ outIdx T s := by unfold outIdx; have := Nat.mul_le_mul_left (bsz T) hts; omega
      refine d2M_congr2 _ _ _ _ (by omega) (fun i hi => ?_) (fun b hb => ?_)
      · have hi1 : i < bIdx T t := lt_of_le_of_lt hi (fIdx_lt_bIdx T t)
        have hi2 : i < q := lt_of_le_of_lt (hi.trans hft) hfs
        simp only [eg, dif_pos hi1, dif_pos hi2]
        rfl
      · have hb1 : b < bIdx T t := lt_of_le_of_lt hb (outIdx_lt_bIdx T t)
        rw [eg_MN (lt_of_le_of_lt (hb.trans hot) hos)]
        simp only [eg, dif_pos hb1]
        exact momStar_eq (tMat T) (tTr T) (fun _ => 1) _ _ (lt_of_lt_of_le hb1 hbt)
    rw [hinp s le_rfl, hinp r hrs]
  unfold gramG
  symm
  refine (integral_congr_ae (ae_of_all _ fun ξ => hgram ξ)).trans ?_
  rw [integral_stage (tMat T) (tTr T) (fun _ => 1) (muPsi T μ ks nz act dact dl η lam) hφ (tK T) q F hFc j hqj]
  -- the moment integrand at stage q is F
  unfold muMomStar
  refine integral_congr_ae (ae_of_all _ fun ξ => ?_)
  show F _ = muPsi T μ ks nz act dact dl η lam (qIdx T r s) _ _
  rw [muPsi_q hrs (by omega), hF, mul_comm]
  have hm : ∀ b ≤ outIdx T s, (eg fun c : Fin q => pg (muTh T μ ks nz act dact dl η lam q) 4 c c) b
      = (eg fun c : Fin q => MN c) b := fun b hb => by
    rw [pg_mom (T := T) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam)
      (lt_of_le_of_lt hb hos), eg_MN (lt_of_le_of_lt hb hos)]
  rw [d2M_congr2 _ _ _ _ (by omega) (fun i _ => rfl) hm,
    d2M_congr2 _ _ _ _ (by omega) (fun i _ => rfl) fun b hb => hm b (hb.trans hor)]

/-- ⟨x_r, x_s⟩* (r ≤ s ≤ w < T) is the limit Gram entry of the inputs of the forward uses at stage fIdx w. -/
lemma mom_p_gram {r s w : ℕ} (hrs : r ≤ s) (hsw : s ≤ w) (hw : w < T) :
    MN (pIdx T r s) = gramG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (fIdx T w)
      (muTh T μ ks nz act dact dl η lam (fIdx T w)) (fIdx T s) (fIdx T r) := by
  have hφ := jointPL_muPhi (T := T) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  set q := pIdx T r s with hq
  set j := fIdx T s with hj
  have hqj : q ≤ j := by rw [hq, hj]; unfold pIdx fIdx; omega
  have hbq : bS T s ≤ q := by rw [hq]; unfold bS pIdx; omega
  rw [gramGM_stage (tMat T) (tTr T) (fun _ => 1) (GramCont.of_jointPL hφ) (fIdx_le_fIdx T hsw) le_rfl (fIdx_le_fIdx T hrs)]
  set F : (Fin q → ℝ) → ℝ := fun v => act (h1M T μ ks nz act dact η lam (eg v) (eg fun b : Fin q => MN b) s)
    * act (h1M T μ ks nz act dact η lam (eg v) (eg fun b : Fin q => MN b) r) with hF
  have hFc : Continuous F := (continuous_h1M_row ha hd hnz s).mul (continuous_h1M_row ha hd hnz r)
  have hgram : ∀ ξ : Fin j → ℝ,
      inpM (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (muTh T μ ks nz act dact dl η lam j) j (fIdx T s)
          (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) j
            (muTh T μ ks nz act dact dl η lam j) ξ)
        * inpM (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (muTh T μ ks nz act dact dl η lam j) j (fIdx T r)
          (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) j
            (muTh T μ ks nz act dact dl η lam j) ξ)
        = F (fun c : Fin q => zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) j
            (muTh T μ ks nz act dact dl η lam j) ξ (Fin.castLE hqj c)) := by
    intro ξ
    have hinp : ∀ t ≤ s, inpM (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (muTh T μ ks nz act dact dl η lam j) j
        (fIdx T t) (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) j
          (muTh T μ ks nz act dact dl η lam j) ξ)
        = act (h1M T μ ks nz act dact η lam (eg fun c : Fin q => zG (tMat T) (tTr T) (fun _ => 1)
            (muPhi T μ ks nz act dact dl η lam) j (muTh T μ ks nz act dact dl η lam j) ξ (Fin.castLE hqj c))
            (eg fun b : Fin q => MN b) t) := by
      intro t hts
      have hft : fIdx T t ≤ j := by rw [hj]; exact fIdx_le_fIdx T hts
      have hbt : bS T t ≤ bS T s := bS_le_bS hts
      unfold inpM
      rw [dif_pos hft, one_mul, muPhi_fIdx]
      congr 1
      refine h1M_congr2 _ _ _ _ t (by omega) (fun i hi => ?_) (fun b hb => ?_)
      · have hi1 : i < fIdx T t := lt_of_lt_of_le hi (bS_le_fIdx t)
        have hi2 : i < q := lt_of_lt_of_le hi (hbt.trans hbq)
        simp only [eg, dif_pos hi1, dif_pos hi2]
        rfl
      · have hb1 : b < fIdx T t := lt_of_lt_of_le hb (bS_le_fIdx t)
        rw [eg_MN (lt_of_lt_of_le hb (hbt.trans hbq))]
        simp only [eg, dif_pos hb1]
        exact momStar_eq (tMat T) (tTr T) (fun _ => 1) _ _ (lt_of_lt_of_le hb1 hft)
    rw [hinp s le_rfl, hinp r hrs]
  unfold gramG
  symm
  refine (integral_congr_ae (ae_of_all _ fun ξ => hgram ξ)).trans ?_
  rw [integral_stage (tMat T) (tTr T) (fun _ => 1) (muPsi T μ ks nz act dact dl η lam) hφ (tK T) q F hFc j hqj]
  unfold muMomStar
  refine integral_congr_ae (ae_of_all _ fun ξ => ?_)
  show F _ = muPsi T μ ks nz act dact dl η lam (pIdx T r s) _ _
  rw [muPsi_p hrs (by omega), hF, mul_comm]
  have hm : ∀ b < bS T s, (eg fun c : Fin q => pg (muTh T μ ks nz act dact dl η lam q) 4 c c) b
      = (eg fun c : Fin q => MN c) b := fun b hb => by
    rw [pg_mom (T := T) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam)
      (lt_of_lt_of_le hb hbq), eg_MN (lt_of_lt_of_le hb hbq)]
  rw [h1M_congr2 _ _ _ _ s (by omega) (fun i _ => rfl) hm,
    h1M_congr2 _ _ _ _ r (by omega) (fun i _ => rfl) fun b hb => hm b (lt_of_lt_of_le hb (bS_le_bS hrs))]

end Gram

/-! ### τ*_w > 0 -/

lemma gramTr_diag {K : ℕ} (P Q : Matrix (Fin K) (Fin K) ℝ) (d : Fin K → ℝ) :
    gramTr P Q (Matrix.diagonal d) = ∑ s, ∑ r, d s * d r * P s r * Q r s := by
  unfold gramTr
  rw [Matrix.diagonal_transpose]
  have h : Matrix.diagonal d * P * Matrix.diagonal d = Matrix.of fun i j => d i * P i j * d j := by
    ext i j
    simp [Matrix.mul_diagonal, Matrix.diagonal_mul]
  rw [h]
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.of_apply]
  exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun r _ => by ring

section Tau

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact dl : ℝ → ℝ} {η lam : ℝ}

/-- The limit moments of the program, by index. -/
local notation "MN" => muMomStar T μ ks nz act dact dl η lam

variable (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hnz : Lip nz) (hη : η ≠ 0) (hinj : Function.Injective act)
  (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ f, dl f ≠ 0)
  (hbd : ∃ B, ∀ x, |act x| ≤ B)
include ha hd hl hnz hη hinj hdact hdact2 hdl hbd

/-- **τ*_w > 0** for every step w < T (μ ≠ −1), for any Lipschitz normalisation map. -/
theorem tau_pos (hμ : μ ≠ -1) {w : ℕ} (hw : w < T) : 0 < tauM T μ MN w := by
  have hφ := jointPL_muPhi (T := T) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  have hpiv := mu_pivots hφ hη hinj hdact hdact2 hdl hbd
  set Γb := gramG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (bIdx T w)
    (muTh T μ ks nz act dact dl η lam (bIdx T w)) with hΓb
  set Γf := gramG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz act dact dl η lam) (fIdx T w)
    (muTh T μ ks nz act dact dl η lam (fIdx T w)) with hΓf
  set c := cls (tMat T) (tTr T) with hc
  -- the pivots at the stages bIdx w and fIdx w
  have hpb : ∀ t ≤ w, cholRec c Γb (bIdx T t) (bIdx T t) ≠ 0 := by
    intro t ht
    rcases ht.lt_or_eq with h | rfl
    · rw [hΓb, mu_piv_stage hφ (bIdx_lt_bIdx T h)]
      exact (hpiv t (h.trans hw)).2
    · exact (hpiv t hw).2
  have hpf : ∀ t ≤ w, cholRec c Γf (fIdx T t) (fIdx T t) ≠ 0 := by
    intro t ht
    rcases ht.lt_or_eq with h | rfl
    · rw [hΓf, mu_piv_stage hφ (fIdx_lt_fIdx T h)]
      exact (hpiv t (h.trans hw)).1
    · exact (hpiv t hw).1
  -- the Gram matrices as ℓ ℓᵀ and m mᵀ
  have hP : ∀ a b : ℕ, a ≤ b → b ≤ w → muMomStar T μ ks nz act dact dl η lam (qIdx T a b)
      = ∑ t : Fin (w + 1), cholRec c Γb (bIdx T a) (bIdx T t) * cholRec c Γb (bIdx T b) (bIdx T t) := by
    intro a b hab hbw
    rw [mom_q_gram ha hd hl hnz hab hbw hw, ← hΓb]
    have hcl : c (bIdx T a) = c (bIdx T b) := (cls_eq_iff _ _).2
      ⟨by rw [tMat_bIdx T (by omega), tMat_bIdx T (by omega)], by rw [tTr_bIdx T (by omega), tTr_bIdx T (by omega)]⟩
    have hcw : c (bIdx T b) = c (bIdx T w) := (cls_eq_iff _ _).2
      ⟨by rw [tMat_bIdx T (by omega), tMat_bIdx T hw], by rw [tTr_bIdx T (by omega), tTr_bIdx T hw]⟩
    rw [chol_identity c Γb (bIdx_le_bIdx T hab) hcl (hpb a (hab.trans hbw)), hcw,
      sum_cls_bwd T hw (hab.trans hbw) (fun t => cholRec c Γb (bIdx T a) t * cholRec c Γb (bIdx T b) t)]
    exact sum_extend (hab.trans hbw)
      (fun t => cholRec c Γb (bIdx T a) (bIdx T t) * cholRec c Γb (bIdx T b) (bIdx T t))
      fun t ht => by rw [cholRec_gt c Γb (bIdx_lt_bIdx T ht), zero_mul]
  have hQ : ∀ a b : ℕ, a ≤ b → b ≤ w → muMomStar T μ ks nz act dact dl η lam (pIdx T a b)
      = ∑ t : Fin (w + 1), cholRec c Γf (fIdx T a) (fIdx T t) * cholRec c Γf (fIdx T b) (fIdx T t) := by
    intro a b hab hbw
    rw [mom_p_gram ha hd hl hnz hab hbw hw, ← hΓf]
    have hcl : c (fIdx T a) = c (fIdx T b) := (cls_eq_iff _ _).2
      ⟨by rw [tMat_fIdx, tMat_fIdx], by rw [tTr_fIdx, tTr_fIdx]⟩
    have hcw : c (fIdx T b) = c (fIdx T w) := (cls_eq_iff _ _).2
      ⟨by rw [tMat_fIdx, tMat_fIdx], by rw [tTr_fIdx, tTr_fIdx]⟩
    rw [chol_identity c Γf (fIdx_le_fIdx T hab) hcl (hpf a (hab.trans hbw)), hcw,
      sum_cls_fwd T hw.le (hab.trans hbw) (fun t => cholRec c Γf (fIdx T a) t * cholRec c Γf (fIdx T b) t)]
    exact sum_extend (hab.trans hbw)
      (fun t => cholRec c Γf (fIdx T a) (fIdx T t) * cholRec c Γf (fIdx T b) (fIdx T t))
      fun t ht => by rw [cholRec_gt c Γf (fIdx_lt_fIdx T ht), zero_mul]
  set ℓ : Fin (w + 1) → Fin (w + 1) → ℝ := fun s t => cholRec c Γb (bIdx T s) (bIdx T t) with hℓ
  set mm : Fin (w + 1) → Fin (w + 1) → ℝ := fun s t => cholRec c Γf (fIdx T s) (fIdx T t) with hmm
  have hgd : ∀ s r : Fin (w + 1), gd T MN w s r = ∑ t, ℓ s t * ℓ r t := by
    intro s r
    simp only [gd, Matrix.of_apply, hℓ]
    rcases le_total (s : ℕ) r with h | h
    · rw [min_eq_left h, max_eq_right h, hP s r h (by omega)]
    · rw [min_eq_right h, max_eq_left h, hP r s h (by omega)]
      exact Finset.sum_congr rfl fun t _ => mul_comm _ _
  have hgx : ∀ s r : Fin (w + 1), gx T MN w r s = ∑ t, mm s t * mm r t := by
    intro s r
    simp only [gx, Matrix.of_apply, hmm]
    rcases le_total (s : ℕ) r with h | h
    · rw [min_eq_right h, max_eq_left h, hQ s r h (by omega)]
    · rw [min_eq_left h, max_eq_right h, hQ r s h (by omega)]
      exact Finset.sum_congr rfl fun t _ => mul_comm _ _
  set d : Fin (w + 1) → ℝ := fun s => if (s : ℕ) = w then 1 + μ else μ ^ (w - s + 1) with hd'
  have hτ : tauM T μ MN w = ∑ t, ∑ t', (∑ s, d s * ℓ s t * mm s t') ^ 2 := by
    unfold tauM nest
    rw [gramTr_diag, ← sum_sq_form]
    refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun r _ => ?_
    rw [hgd, hgx]
  rw [hτ]
  -- the (w, w) term
  have hlast : ∑ s, d s * ℓ s (Fin.last w) * mm s (Fin.last w)
      = (1 + μ) * ℓ (Fin.last w) (Fin.last w) * mm (Fin.last w) (Fin.last w) := by
    rw [Finset.sum_eq_single (Fin.last w)]
    · simp [hd']
    · intro s _ hs
      have hsw : (s : ℕ) < w := by
        have := s.isLt
        have : (s : ℕ) ≠ w := fun h => hs (Fin.ext (by simp [h]))
        omega
      simp only [hℓ, Fin.val_last]
      rw [cholRec_gt c Γb (bIdx_lt_bIdx T hsw)]
      ring
    · simp
  have hterm : 0 < (∑ s, d s * ℓ s (Fin.last w) * mm s (Fin.last w)) ^ 2 := by
    rw [hlast]
    have h1 : (1 + μ) ≠ 0 := fun h => hμ (by linarith)
    have h2 : ℓ (Fin.last w) (Fin.last w) ≠ 0 := by simp only [hℓ, Fin.val_last]; exact hpb w le_rfl
    have h3 : mm (Fin.last w) (Fin.last w) ≠ 0 := by simp only [hmm, Fin.val_last]; exact hpf w le_rfl
    positivity
  refine lt_of_lt_of_le hterm ?_
  refine le_trans ?_ (Finset.single_le_sum (f := fun t => ∑ t', (∑ s, d s * ℓ s t * mm s t') ^ 2)
    (fun t _ => Finset.sum_nonneg fun t' _ => sq_nonneg _) (Finset.mem_univ (Fin.last w)))
  exact Finset.single_le_sum (f := fun t' => (∑ s, d s * ℓ s (Fin.last w) * mm s t') ^ 2)
    (fun t' _ => sq_nonneg _) (Finset.mem_univ (Fin.last w))

end Tau

/-! ### The executed program: τ*_w > 0 by induction on w, and the limit without a τ hypothesis -/

lemma stepOf_le_of_lt_bS {T a w : ℕ} (h : a < bS T (w + 1)) : stepOf T a ≤ w := by
  have hp : 0 < bsz T * (w + 1) := Nat.mul_pos (bsz_pos T) (Nat.succ_pos w)
  unfold stepOf
  unfold bS at h
  have : a - 2 < bsz T * (w + 1) := by omega
  have := Nat.div_lt_of_lt_mul this
  omega

section Exec

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {act dact dl : ℝ → ℝ} {η lam ε0 : ℝ}

/-- The limit moments of the executed program. -/
local notation "MS" => muMomStar T μ ks (nzExec ε0) act dact dl η lam

variable (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hε : 0 ≤ ε0) (hη : η ≠ 0) (hinj : Function.Injective act)
  (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ f, dl f ≠ 0)
  (hbd : ∃ B, ∀ x, |act x| ≤ B)
include ha hd hl hε hη hinj hdact hdact2 hdl hbd

/-- **τ*_w > 0 for the executed program**, every w < T (μ ≠ −1). By induction on w: with κ below τ*_(w') for all
    w' < w, the clipped program agrees with the executed one on the moments τ*_w reads, and its τ*_w > 0
    (`tau_pos`). -/
theorem tau_exec_pos (hμ : μ ≠ -1) : ∀ w < T, 0 < tauM T μ MS w := by
  intro w
  induction w using Nat.strong_induction_on with
  | _ w ih =>
  intro hw
  obtain ⟨κ, hκ, hlt⟩ := exists_pos_lt (fun w' => tauM T μ MS w') w fun w' hw' => ih w' hw' (hw'.trans hw)
  have hbK : bS T (w + 1) ≤ tK T := by
    have := Nat.mul_le_mul_left (bsz T) (show w + 1 ≤ T + 1 by omega)
    unfold bS tK; omega
  have hmom : ∀ b < bS T (w + 1), MS b = muMomStar T μ ks (nzClip κ ε0) act dact dl η lam b := fun b hb =>
    (momStar_clip_eq κ (lt_of_lt_of_le hb hbK) fun a ha w' hw' =>
      (hlt w' (lt_of_lt_of_le hw' (stepOf_le_of_lt_bS (lt_of_le_of_lt ha hb)))).le).symm
  rw [tauM_congr _ _ hw.le hmom]
  exact tau_pos ha hd hl (lip_nzClip hκ hε) hη hinj hdact hdact2 hdl hbd hμ hw

/-- **T executed Muon steps in the limit**, with no hypothesis on the limit: round 2's hypotheses on act, act', ℓ',
    η ≠ 0, ε0 ≥ 0 and μ ≠ −1. -/
theorem muon_exec_limit_full (hμ : μ ≠ -1) :
    (∀ w < T, 0 < tauM T μ MS w) ∧
    (∀ b < tK T, ∀ ε > 0, Filter.Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤
        |muMo T μ ks (nzExec ε0) act dact dl η lam Ws b - MS b|}) Filter.atTop (nhds 0)) ∧
    (∀ (f : (Fin (tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ ε > 0,
      Filter.Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤
        |(∑ i, f (muG T μ ks (nzExec ε0) act dact dl η lam Ws i)) / n
        - ∫ ξ, f (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam) (tK T)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks (nzExec ε0) act dact dl η lam)
              (muPsi T μ ks (nzExec ε0) act dact dl η lam) (tK T) (tK T)) ξ) ∂(stdPi (tK T))|})
        Filter.atTop (nhds 0)) ∧
    (∀ t ≤ T, ∀ ε > 0, Filter.Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |netOut act
        (muState T μ ks act dact dl η lam Ws ε0 t).2.1 (muState T μ ks act dact dl η lam Ws ε0 t).1
        (muState T μ ks act dact dl η lam Ws ε0 t).2.2.1 ![1, 0] - MS (outIdx T t)|}) Filter.atTop (nhds 0)) := by
  have hτ := tau_exec_pos (T := T) (ks := ks) (lam := lam) ha hd hl hε hη hinj hdact hdact2 hdl hbd hμ
  exact ⟨hτ, muon_exec_limit_final ha hd hl hε hη hinj hdact hdact2 hdl hbd hμ fun w _ hw => hτ w hw⟩

end Exec

end TensorEngine.Programs.GenX.Muon
