/- The limit Gram matrices of the inputs of W's uses are limit moments (batch Muon program): ⟨δ_a, δ_b⟩* is the limit
   Gram entry of the inputs of the transposed uses at stage bIdx c (a ≤ b ≤ c < S) and ⟨x_a, x_b⟩* that of the
   forward uses at stage fIdx c (a ≤ b ≤ c < nb, a < S). Round 3's `Muon/TauPos.lean` with columns instead of steps. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.MuonBatch.PL
import TensorEngine.Proofs.MuonBatch.PivotsMu
import TensorEngine.Proofs.Programs.Muon.TauPos

set_option linter.deprecated false

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (integral_stage continuous_append_const eg_append_left eg_append_right)

/-! ### The classes of the forward and transposed uses of W, by column -/

section Cls

variable (C : Cfg)

lemma sum_cls_bwd {w s : ℕ} (hw : w < C.lay.S) (hs : s ≤ w) (f : ℕ → ℝ) :
    (∑ t : Fin (C.lay.bIdx s + 1),
        if cls C.lay.tMat C.lay.tTr t = cls C.lay.tMat C.lay.tTr (C.lay.bIdx w) then f t else 0)
      = ∑ t : Fin (s + 1), f (C.lay.bIdx t) := by
  have hwn : w < C.lay.nb := lt_of_lt_of_le hw (S_le_nb C)
  rw [Fin.sum_univ_eq_sum_range (fun t => if cls C.lay.tMat C.lay.tTr t = cls C.lay.tMat C.lay.tTr (C.lay.bIdx w)
      then f t else 0), Fin.sum_univ_eq_sum_range (fun t => f (C.lay.bIdx t)), ← Finset.sum_filter]
  have himg : (range (C.lay.bIdx s + 1)).filter
      (fun t => cls C.lay.tMat C.lay.tTr t = cls C.lay.tMat C.lay.tTr (C.lay.bIdx w))
      = (range (s + 1)).image C.lay.bIdx := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_image]
    constructor
    · rintro ⟨hx, hc⟩
      have hxK : x < C.lay.tK := lt_of_lt_of_le hx (Nat.succ_le_of_lt (C.lay.bIdx_lt_tK (lt_of_le_of_lt hs hwn)))
      obtain ⟨t', -, rfl⟩ := C.lay.cls_eq_bwd hw hxK hc
      refine ⟨t', ?_, rfl⟩
      by_contra h
      exact absurd hx (not_lt.2 (Nat.succ_le_of_lt (C.lay.bIdx_lt_bIdx (by omega))))
    · rintro ⟨t, ht, rfl⟩
      refine ⟨Nat.lt_succ_of_le (C.lay.bIdx_le_bIdx (Nat.lt_succ_iff.1 ht)), (cls_eq_iff _ _).2 ⟨?_, ?_⟩⟩
      · rw [C.lay.tMat_bIdx (by omega), C.lay.tMat_bIdx hw]
      · rw [C.lay.tTr_bIdx (by omega), C.lay.tTr_bIdx hw]
  rw [himg, Finset.sum_image fun a _ b _ h => C.lay.bIdx_inj h]

lemma sum_cls_fwd {w s : ℕ} (hw : w < C.lay.nb) (hs : s ≤ w) (f : ℕ → ℝ) :
    (∑ t : Fin (C.lay.fIdx s + 1),
        if cls C.lay.tMat C.lay.tTr t = cls C.lay.tMat C.lay.tTr (C.lay.fIdx w) then f t else 0)
      = ∑ t : Fin (s + 1), f (C.lay.fIdx t) := by
  rw [Fin.sum_univ_eq_sum_range (fun t => if cls C.lay.tMat C.lay.tTr t = cls C.lay.tMat C.lay.tTr (C.lay.fIdx w)
      then f t else 0), Fin.sum_univ_eq_sum_range (fun t => f (C.lay.fIdx t)), ← Finset.sum_filter]
  have himg : (range (C.lay.fIdx s + 1)).filter
      (fun t => cls C.lay.tMat C.lay.tTr t = cls C.lay.tMat C.lay.tTr (C.lay.fIdx w))
      = (range (s + 1)).image C.lay.fIdx := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_image]
    constructor
    · rintro ⟨hx, hc⟩
      have hxK : x < C.lay.tK := lt_of_lt_of_le hx (Nat.succ_le_of_lt (C.lay.fIdx_lt_tK (lt_of_le_of_lt hs hw)))
      obtain ⟨t', rfl⟩ := C.lay.cls_eq_fwd hxK hc
      refine ⟨t', ?_, rfl⟩
      by_contra h
      exact absurd hx (not_lt.2 (Nat.succ_le_of_lt (C.lay.fIdx_lt_fIdx (by omega))))
    · rintro ⟨t, ht, rfl⟩
      refine ⟨Nat.lt_succ_of_le (C.lay.fIdx_le_fIdx (Nat.lt_succ_iff.1 ht)), (cls_eq_iff _ _).2 ⟨?_, ?_⟩⟩
      · rw [C.lay.tMat_fIdx, C.lay.tMat_fIdx]
      · rw [C.lay.tTr_fIdx, C.lay.tTr_fIdx]
  rw [himg, Finset.sum_image fun a _ b _ h => C.lay.fIdx_inj h]

/-- A sum over t ≤ a of terms vanishing beyond a equals the sum over the first N terms (a < N). -/
lemma sum_fin_ext {a N : ℕ} (haN : a < N) (g : ℕ → ℝ) (hg : ∀ t, a < t → g t = 0) :
    ∑ t : Fin (a + 1), g t = ∑ t : Fin N, g t := by
  rw [Fin.sum_univ_eq_sum_range g, Fin.sum_univ_eq_sum_range g]
  refine Finset.sum_subset (Finset.range_mono (Nat.succ_le_of_lt haN)) fun t _ hn => hg t ?_
  rw [Finset.mem_range] at hn
  omega

end Cls

/-! ### The limit Gram matrices of the inputs of W's uses are limit moments -/

section Gram

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

/-- The limit moments of the program, by index. -/
local notation "MN" => muMomStar C μ ks nz act dact dl η lam

lemma eg_MN {q b : ℕ} (hb : b < q) : (eg fun c : Fin q => MN c) b = MN b := by
  simp only [eg, dif_pos hb]

/-- The stored limit moment b at stage j > b is the limit moment. -/
lemma pg_mom {j b : ℕ} (hb : b < j) :
    eg (fun c : Fin j => pg (muTh C μ ks nz act dact dl η lam j) 4 c c) b = MN b := by
  simp only [eg, dif_pos hb]
  exact momStar_eq C.lay.tMat C.lay.tTr (fun _ => 1) _ _ hb

lemma muPsi_q {r s : ℕ} (hrs : r ≤ s) (hr : r < C.lay.S) (m u : Fin (C.lay.qIdx r s) → ℝ) :
    muPsi C μ ks nz act dact dl η lam (C.lay.qIdx r s) m u
      = d2B C μ ks nz act dact dl η lam (eg u) (eg m) r * d2B C μ ks nz act dact dl η lam (eg u) (eg m) s := by
  have hp : C.lay.posOf (C.lay.qIdx r s) = C.lay.S + 2 + r := C.lay.posOf_eq (pos2_lt_bsz hr)
  have hst : C.lay.stepOf (C.lay.qIdx r s) = s := C.lay.stepOf_eq (pos2_lt_bsz hr)
  unfold muPsi
  rw [hp, hst, if_neg (by omega), if_neg (by omega), if_pos ⟨C.lay.e_le_qIdx r s, by omega, by omega, by omega⟩,
    show C.lay.S + 2 + r - (C.lay.S + 2) = r by omega]

lemma muPsi_p {r s : ℕ} (hrs : r ≤ s) (hr : r < C.lay.S) (m u : Fin (C.lay.pIdx r s) → ℝ) :
    muPsi C μ ks nz act dact dl η lam (C.lay.pIdx r s) m u
      = act (h1B C μ ks nz act dact η lam (eg u) (eg m) r) * act (h1B C μ ks nz act dact η lam (eg u) (eg m) s) := by
  have hp : C.lay.posOf (C.lay.pIdx r s) = r := C.lay.posOf_eq (pos_lt_bsz hr)
  have hst : C.lay.stepOf (C.lay.pIdx r s) = s := C.lay.stepOf_eq (pos_lt_bsz hr)
  unfold muPsi
  rw [hp, hst, if_pos ⟨C.lay.e_le_pIdx r s, hr, hrs⟩]

variable (ha : Lip act) (hd : Lip dact) (hl : ∀ b, Lip (dl b)) (hnz : Lip nz)
include ha hd hl hnz

lemma continuous_d2B_row {q : ℕ} (t : ℕ) :
    Continuous fun v : Fin q → ℝ => d2B C μ ks nz act dact dl η lam (eg v) (eg fun b : Fin q => MN b) t := by
  obtain ⟨L, p, h⟩ := (plx_d2B (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) (a := q) ha hd hl hnz t).pl
  have := h.continuous.comp (continuous_append_const (fun b : Fin q => MN b))
  refine this.congr fun v => ?_
  simp only [Function.comp, eg_append_left, eg_append_right]

omit hl in
lemma continuous_h1B_row {q : ℕ} (t : ℕ) :
    Continuous fun v : Fin q → ℝ => act (h1B C μ ks nz act dact η lam (eg v) (eg fun b : Fin q => MN b) t) := by
  obtain ⟨L, p, h⟩ := ((plx_h1B (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) (a := q) ha hd hnz t).comp ha).pl
  have := h.continuous.comp (continuous_append_const (fun b : Fin q => MN b))
  refine this.congr fun v => ?_
  simp only [Function.comp, eg_append_left, eg_append_right]

/-- ⟨δ_a, δ_b⟩* (a ≤ b ≤ c < S) is the limit Gram entry of the inputs of the transposed uses at stage bIdx c. -/
lemma mom_q_gram {a b c : ℕ} (hab : a ≤ b) (hbc : b ≤ c) (hc : c < C.lay.S) :
    MN (C.lay.qIdx a b) = gramG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (C.lay.bIdx c)
      (muTh C μ ks nz act dact dl η lam (C.lay.bIdx c)) (C.lay.bIdx b) (C.lay.bIdx a) := by
  have hφ := jointPL_muPhi (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  have haS : a < C.lay.S := by omega
  have hbS : b < C.lay.S := by omega
  have hSn := S_le_nb C
  set q := C.lay.qIdx a b with hq
  set j := C.lay.bIdx b with hj
  have hqj : q ≤ j := by rw [hq, hj]; unfold Lay.qIdx Lay.bIdx; omega
  rw [gramGM_stage C.lay.tMat C.lay.tTr (fun _ => 1) (GramCont.of_jointPL hφ) (C.lay.bIdx_le_bIdx hbc) le_rfl (C.lay.bIdx_le_bIdx hab)]
  set F : (Fin q → ℝ) → ℝ := fun v => d2B C μ ks nz act dact dl η lam (eg v) (eg fun b : Fin q => MN b) b
    * d2B C μ ks nz act dact dl η lam (eg v) (eg fun b : Fin q => MN b) a with hF
  have hFc : Continuous F := (continuous_d2B_row ha hd hl hnz b).mul (continuous_d2B_row ha hd hl hnz a)
  have hfb : C.lay.fIdx b < q := by rw [hq]; unfold Lay.fIdx Lay.qIdx; omega
  have hob : C.lay.outIdx b < q := by rw [hq]; unfold Lay.outIdx Lay.qIdx; omega
  have hfa : C.lay.fIdx a ≤ C.lay.fIdx b := C.lay.fIdx_le_fIdx hab
  have hoa : C.lay.outIdx a ≤ C.lay.outIdx b := by
    unfold Lay.outIdx; have := Nat.mul_le_mul_left C.lay.bsz hab; omega
  have hgram : ∀ ξ : Fin j → ℝ,
      inpM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (muTh C μ ks nz act dact dl η lam j) j (C.lay.bIdx b)
          (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) j
            (muTh C μ ks nz act dact dl η lam j) ξ)
        * inpM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (muTh C μ ks nz act dact dl η lam j) j (C.lay.bIdx a)
          (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) j
            (muTh C μ ks nz act dact dl η lam j) ξ)
        = F (fun c : Fin q => zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) j
            (muTh C μ ks nz act dact dl η lam j) ξ (Fin.castLE hqj c)) := by
    intro ξ
    have hinp : ∀ t ≤ b, inpM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam)
        (muTh C μ ks nz act dact dl η lam j) j (C.lay.bIdx t)
        (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) j
          (muTh C μ ks nz act dact dl η lam j) ξ)
        = d2B C μ ks nz act dact dl η lam (eg fun c : Fin q => zG C.lay.tMat C.lay.tTr (fun _ => 1)
            (muPhi C μ ks nz act dact dl η lam) j (muTh C μ ks nz act dact dl η lam j) ξ (Fin.castLE hqj c))
            (eg fun b : Fin q => MN b) t := by
      intro t htb
      have hbt : C.lay.bIdx t ≤ j := by rw [hj]; exact C.lay.bIdx_le_bIdx htb
      unfold inpM
      rw [dif_pos hbt, one_mul, muPhi_bIdx C μ ks nz act dact dl η lam (by omega)]
      have hft : C.lay.fIdx t ≤ C.lay.fIdx b := C.lay.fIdx_le_fIdx htb
      have hot : C.lay.outIdx t ≤ C.lay.outIdx b := by
        unfold Lay.outIdx; have := Nat.mul_le_mul_left C.lay.bsz htb; omega
      refine d2B_congr2 _ _ _ _ (by omega) (fun i hi => ?_) (fun b' hb' => ?_)
      · have hi1 : i < C.lay.bIdx t := lt_of_le_of_lt hi (C.lay.fIdx_lt_bIdx t)
        have hi2 : i < q := lt_of_le_of_lt (hi.trans hft) hfb
        simp only [eg, dif_pos hi1, dif_pos hi2]
        rfl
      · have hb1 : b' < C.lay.bIdx t := lt_of_le_of_lt hb' (C.lay.outIdx_lt_bIdx t)
        rw [eg_MN (lt_of_le_of_lt (hb'.trans hot) hob)]
        simp only [eg, dif_pos hb1]
        exact momStar_eq C.lay.tMat C.lay.tTr (fun _ => 1) _ _ (lt_of_lt_of_le hb1 hbt)
    rw [hinp b le_rfl, hinp a hab]
  unfold gramG
  symm
  refine (integral_congr_ae (ae_of_all _ fun ξ => hgram ξ)).trans ?_
  rw [integral_stage C.lay.tMat C.lay.tTr (fun _ => 1) (muPsi C μ ks nz act dact dl η lam) hφ C.lay.tK q F hFc j hqj]
  unfold muMomStar
  refine integral_congr_ae (ae_of_all _ fun ξ => ?_)
  show F _ = muPsi C μ ks nz act dact dl η lam (C.lay.qIdx a b) _ _
  rw [muPsi_q hab haS, hF, mul_comm]
  have hm : ∀ b' ≤ C.lay.outIdx b, (eg fun c : Fin q => pg (muTh C μ ks nz act dact dl η lam q) 4 c c) b'
      = (eg fun c : Fin q => MN c) b' := fun b' hb' => by
    rw [pg_mom (C := C) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam)
      (lt_of_le_of_lt hb' hob), eg_MN (lt_of_le_of_lt hb' hob)]
  rw [d2B_congr2 _ _ _ _ (by omega) (fun i _ => rfl) hm,
    d2B_congr2 _ _ _ _ (by omega) (fun i _ => rfl) fun b' hb' => hm b' (hb'.trans hoa)]

/-- ⟨x_a, x_b⟩* (a ≤ b ≤ c < nb, a < S) is the limit Gram entry of the inputs of the forward uses at stage
    fIdx c. -/
lemma mom_p_gram {a b c : ℕ} (hab : a ≤ b) (hbc : b ≤ c) (hc : c < C.lay.nb) (haS : a < C.lay.S) :
    MN (C.lay.pIdx a b) = gramG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (C.lay.fIdx c)
      (muTh C μ ks nz act dact dl η lam (C.lay.fIdx c)) (C.lay.fIdx b) (C.lay.fIdx a) := by
  have hφ := jointPL_muPhi (C := C) (μ := μ) (ks := ks) (η := η) (lam := lam) ha hd hl hnz
  have hbn : b < C.lay.nb := by omega
  set q := C.lay.pIdx a b with hq
  set j := C.lay.fIdx b with hj
  have hqj : q ≤ j := by rw [hq, hj]; unfold Lay.pIdx Lay.fIdx; omega
  have hbq : C.lay.bS b ≤ q := by rw [hq]; unfold Lay.bS Lay.pIdx; omega
  rw [gramGM_stage C.lay.tMat C.lay.tTr (fun _ => 1) (GramCont.of_jointPL hφ) (C.lay.fIdx_le_fIdx hbc) le_rfl (C.lay.fIdx_le_fIdx hab)]
  set F : (Fin q → ℝ) → ℝ := fun v =>
    act (h1B C μ ks nz act dact η lam (eg v) (eg fun b : Fin q => MN b) b)
      * act (h1B C μ ks nz act dact η lam (eg v) (eg fun b : Fin q => MN b) a) with hF
  have hFc : Continuous F := (continuous_h1B_row ha hd hnz b).mul (continuous_h1B_row ha hd hnz a)
  have hgram : ∀ ξ : Fin j → ℝ,
      inpM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (muTh C μ ks nz act dact dl η lam j) j (C.lay.fIdx b)
          (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) j
            (muTh C μ ks nz act dact dl η lam j) ξ)
        * inpM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) (muTh C μ ks nz act dact dl η lam j) j (C.lay.fIdx a)
          (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) j
            (muTh C μ ks nz act dact dl η lam j) ξ)
        = F (fun c : Fin q => zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) j
            (muTh C μ ks nz act dact dl η lam j) ξ (Fin.castLE hqj c)) := by
    intro ξ
    have hinp : ∀ t ≤ b, inpM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam)
        (muTh C μ ks nz act dact dl η lam j) j (C.lay.fIdx t)
        (zG C.lay.tMat C.lay.tTr (fun _ => 1) (muPhi C μ ks nz act dact dl η lam) j
          (muTh C μ ks nz act dact dl η lam j) ξ)
        = act (h1B C μ ks nz act dact η lam (eg fun c : Fin q => zG C.lay.tMat C.lay.tTr (fun _ => 1)
            (muPhi C μ ks nz act dact dl η lam) j (muTh C μ ks nz act dact dl η lam j) ξ (Fin.castLE hqj c))
            (eg fun b : Fin q => MN b) t) := by
      intro t htb
      have hft : C.lay.fIdx t ≤ j := by rw [hj]; exact C.lay.fIdx_le_fIdx htb
      have hbt : C.lay.bS t ≤ C.lay.bS b := C.lay.bS_le_bS htb
      unfold inpM
      rw [dif_pos hft, one_mul, muPhi_fIdx]
      congr 1
      refine h1B_congr2 _ _ _ _ t (by omega) (fun i hi => ?_) (fun b' hb' => ?_)
      · have hi1 : i < C.lay.fIdx t := lt_of_lt_of_le hi (C.lay.bS_le_fIdx t)
        have hi2 : i < q := lt_of_lt_of_le hi (hbt.trans hbq)
        simp only [eg, dif_pos hi1, dif_pos hi2]
        rfl
      · have hb1 : b' < C.lay.fIdx t := lt_of_lt_of_le hb' (C.lay.bS_le_fIdx t)
        rw [eg_MN (lt_of_lt_of_le hb' (hbt.trans hbq))]
        simp only [eg, dif_pos hb1]
        exact momStar_eq C.lay.tMat C.lay.tTr (fun _ => 1) _ _ (lt_of_lt_of_le hb1 hft)
    rw [hinp b le_rfl, hinp a hab]
  unfold gramG
  symm
  refine (integral_congr_ae (ae_of_all _ fun ξ => hgram ξ)).trans ?_
  rw [integral_stage C.lay.tMat C.lay.tTr (fun _ => 1) (muPsi C μ ks nz act dact dl η lam) hφ C.lay.tK q F hFc j hqj]
  unfold muMomStar
  refine integral_congr_ae (ae_of_all _ fun ξ => ?_)
  show F _ = muPsi C μ ks nz act dact dl η lam (C.lay.pIdx a b) _ _
  rw [muPsi_p hab haS, hF, mul_comm]
  have hm : ∀ b' < C.lay.bS b, (eg fun c : Fin q => pg (muTh C μ ks nz act dact dl η lam q) 4 c c) b'
      = (eg fun c : Fin q => MN c) b' := fun b' hb' => by
    rw [pg_mom (C := C) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam)
      (lt_of_lt_of_le hb' hbq), eg_MN (lt_of_lt_of_le hb' hbq)]
  rw [h1B_congr2 _ _ _ _ b hbn (fun i _ => rfl) hm,
    h1B_congr2 _ _ _ _ a (by omega) (fun i _ => rfl) fun b' hb' => hm b' (lt_of_lt_of_le hb' (C.lay.bS_le_bS hab))]

end Gram

end TensorEngine.Programs.GenX.MuonBatch
