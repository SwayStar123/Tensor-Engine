/- The row functions of the batch Muon program (`Defs.lean`): equations, and that each reads only the G-vars and
   moments of earlier stages (congruence). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.Defs

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (coreIter nsCore gramTr gramN nzExec)

section Arith

variable {C : Cfg}

lemma div_le_T {p : ℕ} (hp : p < C.lay.nb) : p / C.B ≤ C.T := by
  have h : p < C.B * (C.T + 1) := by
    have : p < C.T * C.B + C.B := hp
    nlinarith
  have := Nat.div_lt_of_lt_mul h
  omega

lemma N_le_S {p w : ℕ} (hp : p < C.lay.nb) (hw : w < p / C.B) : (w + 1) * C.B ≤ C.lay.S := by
  have h1 := div_le_T hp
  have : (w + 1) * C.B ≤ C.T * C.B := Nat.mul_le_mul_right _ (by omega)
  exact this

lemma lt_S_of {p w r : ℕ} (hp : p < C.lay.nb) (hw : w < p / C.B) (hr : r < (w + 1) * C.B) : r < C.lay.S :=
  lt_of_lt_of_le hr (N_le_S hp hw)

lemma pos_lt_bsz {r : ℕ} (hr : r < C.lay.S) : r < C.lay.bsz := by unfold Lay.bsz; omega

lemma pos2_lt_bsz {r : ℕ} (hr : r < C.lay.S) : C.lay.S + 2 + r < C.lay.bsz := by unfold Lay.bsz; omega

end Arith

section RowFns

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

lemma h1B_eq (u m : ℕ → ℝ) (p : ℕ) :
    h1B C μ ks nz act dact η lam u m p = (∑ k : Fin C.d, C.x (p % C.B) k * u k)
      - η / C.B * ∑ w : Fin (p / C.B), ∑ a : Fin C.B, C.ker a (p % C.B) *
        ((u (C.lay.bIdx (w * C.B + a)) - lam * ∑ w' : Fin w, ∑ r : Fin ((w' + 1) * C.B),
            (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (w * C.B + a)))
              * act (h1B C μ ks nz act dact η lam u m r))
          * dact (h1B C μ ks nz act dact η lam u m (w * C.B + a))) := by
  rw [h1B]

lemma h2B_eq (u m : ℕ → ℝ) (p : ℕ) :
    h2B C μ ks nz act dact dl η lam u m p = u (C.lay.fIdx p) - lam * ∑ w : Fin (p / C.B), ∑ s : Fin ((w + 1) * C.B),
      (∑ r : Fin ((w + 1) * C.B), coreB C μ ks nz m w s r * m (C.lay.pIdx r p))
        * d2B C μ ks nz act dact dl η lam u m s := by
  rw [h2B]
  rfl

/-- The core of step w reads the moments below the start of block (w + 1) B only. -/
lemma coreB_congr (m m' : ℕ → ℝ) {w : ℕ} (hw : (w + 1) * C.B ≤ C.lay.S)
    (h : ∀ b < C.lay.bS ((w + 1) * C.B), m b = m' b) :
    coreB C μ ks nz m w = coreB C μ ks nz m' w := by
  have hgx : gxB C m ((w + 1) * C.B) = gxB C m' ((w + 1) * C.B) := by
    ext r s
    simp only [gxB, Matrix.of_apply]
    have hr := r.isLt
    have hs := s.isLt
    exact h _ (C.lay.lt_bS' (pos_lt_bsz (by omega)) (by omega))
  have hgd : gdB C m ((w + 1) * C.B) = gdB C m' ((w + 1) * C.B) := by
    ext r s
    simp only [gdB, Matrix.of_apply]
    have hr := r.isLt
    have hs := s.isLt
    exact h _ (C.lay.lt_bS' (pos2_lt_bsz (by omega)) (by omega))
  unfold coreB
  rw [hgx, hgd]

lemma bS_mono_col {C : Cfg} {N p : ℕ} (h : N ≤ p) : C.lay.bS N ≤ C.lay.bS p := C.lay.bS_le_bS h

/-- h1 of column p < nb reads the G-vars and moments below the start of block p only. -/
lemma h1B_congr2 (u u' m m' : ℕ → ℝ) :
    ∀ p < C.lay.nb, (∀ i < C.lay.bS p, u i = u' i) → (∀ b < C.lay.bS p, m b = m' b) →
      h1B C μ ks nz act dact η lam u m p = h1B C μ ks nz act dact η lam u' m' p := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hp hu hm
  rw [h1B_eq, h1B_eq]
  have hd : ∀ k : Fin C.d, u k = u' k := fun k => hu k (by
    have := k.isLt; have : C.lay.e ≤ C.lay.bS p := by unfold Lay.bS; omega
    have : C.lay.e = C.d + 1 := rfl
    omega)
  congr 1
  · exact Finset.sum_congr rfl fun k _ => by rw [hd k]
  · congr 1
    refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun a _ => ?_
    have hwp := w.isLt
    have hq : (w : ℕ) * C.B + a < p := col_lt' w.isLt a.isLt
    have hbq : C.lay.bIdx (w * C.B + a) < C.lay.bS p := C.lay.bIdx_lt_bS hq
    have hdd : h1B C μ ks nz act dact η lam u m (w * C.B + a)
        = h1B C μ ks nz act dact η lam u' m' (w * C.B + a) :=
      ih _ hq (hq.trans hp) (fun i hi => hu i (lt_of_lt_of_le hi (C.lay.bS_le_bS hq.le)))
        (fun b hb => hm b (lt_of_lt_of_le hb (C.lay.bS_le_bS hq.le)))
    have hS : (∑ w' : Fin w, ∑ r : Fin ((w' + 1) * C.B),
          (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (w * C.B + a)))
            * act (h1B C μ ks nz act dact η lam u m r))
        = ∑ w' : Fin w, ∑ r : Fin ((w' + 1) * C.B),
          (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m' w' s r * m' (C.lay.qIdx s (w * C.B + a)))
            * act (h1B C μ ks nz act dact η lam u' m' r) := by
      refine Finset.sum_congr rfl fun w' _ => Finset.sum_congr rfl fun r _ => ?_
      have hw' := w'.isLt
      have hr := r.isLt
      have hrp : (r : ℕ) < p := col_lt w.isLt w'.isLt r.isLt
      have hNp : (w' + 1) * C.B ≤ p := by
        have h1 : (w' + 1) * C.B ≤ w * C.B := Nat.mul_le_mul_right C.B (Nat.succ_le_of_lt w'.isLt)
        have h2 := step_bound (B := C.B) (p := p) w.isLt
        have h3 : w * C.B ≤ (w + 1) * C.B := Nat.mul_le_mul_right C.B (Nat.le_succ w)
        omega
      have hNS : (w' + 1) * C.B ≤ C.lay.S := N_le_S hp (w.isLt.trans' w'.isLt)
      have hc : coreB C μ ks nz m w' = coreB C μ ks nz m' w' :=
        coreB_congr m m' hNS fun b hb => hm b (lt_of_lt_of_le hb (C.lay.bS_le_bS hNp))
      have hsum : (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (w * C.B + a)))
          = ∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m' w' s r * m' (C.lay.qIdx s (w * C.B + a)) := by
        refine Finset.sum_congr rfl fun s _ => ?_
        have hsS : (s : ℕ) < C.lay.S := lt_of_lt_of_le s.isLt hNS
        rw [hc, hm _ (lt_trans (C.lay.qIdx_lt_bIdx hsS) hbq)]
      rw [hsum, ih r hrp (hrp.trans hp) (fun i hi => hu i (lt_of_lt_of_le hi (C.lay.bS_le_bS hrp.le)))
        (fun b hb => hm b (lt_of_lt_of_le hb (C.lay.bS_le_bS hrp.le)))]
    rw [hdd, hu _ hbq, hS]

lemma h2B_congr2 (u u' m m' : ℕ → ℝ) :
    ∀ p < C.lay.nb, (∀ i ≤ C.lay.fIdx p, u i = u' i) → (∀ b < C.lay.fIdx p, m b = m' b) →
      h2B C μ ks nz act dact dl η lam u m p = h2B C μ ks nz act dact dl η lam u' m' p ∧
        vB C μ ks nz act dact dl η lam u m p = vB C μ ks nz act dact dl η lam u' m' p := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hp hu hm
  have hd : u C.d = u' C.d := hu _ (by
    have : C.d ≤ C.lay.fIdx p := by unfold Lay.fIdx; have : C.lay.e = C.d + 1 := rfl; omega
    exact this)
  have ih' : ∀ r < p, h2B C μ ks nz act dact dl η lam u m r = h2B C μ ks nz act dact dl η lam u' m' r ∧
      vB C μ ks nz act dact dl η lam u m r = vB C μ ks nz act dact dl η lam u' m' r := fun r hr =>
    ih r hr (hr.trans hp) (fun i hi => hu i (hi.trans (C.lay.fIdx_lt_fIdx hr).le))
      (fun b hb => hm b (hb.trans (C.lay.fIdx_lt_fIdx hr)))
  have hv : vB C μ ks nz act dact dl η lam u m p = vB C μ ks nz act dact dl η lam u' m' p := by
    unfold vB
    rw [hd]
    congr 2
    refine Finset.sum_congr rfl fun q _ => ?_
    have hq : (q : ℕ) < p := lt_of_lt_of_le q.isLt (Nat.div_mul_le_self p C.B)
    rw [(ih' q hq).1, hm _ (C.lay.outIdx_lt_fIdx hq)]
  refine ⟨?_, hv⟩
  rw [h2B_eq, h2B_eq, hu _ le_rfl]
  congr 2
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun s _ => ?_
  have hw := w.isLt
  have hsp : (s : ℕ) < p := col_lt''' w.isLt s.isLt
  have hNS := N_le_S hp w.isLt
  have hc : coreB C μ ks nz m w = coreB C μ ks nz m' w :=
    coreB_congr m m' hNS fun b hb => hm b (lt_of_lt_of_le hb
      ((C.lay.bS_le_bS (step_bound w.isLt)).trans (C.lay.bS_le_fIdx p)))
  have hd2 : d2B C μ ks nz act dact dl η lam u m s = d2B C μ ks nz act dact dl η lam u' m' s := by
    unfold d2B
    rw [hm _ (C.lay.outIdx_lt_fIdx hsp), (ih' s hsp).1, (ih' s hsp).2]
  rw [hc, hd2]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [hm _ (C.lay.pIdx_lt_fIdx (lt_S_of hp w.isLt r.isLt))]

lemma d2B_congr2 (u u' m m' : ℕ → ℝ) {p : ℕ} (hp : p < C.lay.nb) (hu : ∀ i ≤ C.lay.fIdx p, u i = u' i)
    (hm : ∀ b ≤ C.lay.outIdx p, m b = m' b) :
    d2B C μ ks nz act dact dl η lam u m p = d2B C μ ks nz act dact dl η lam u' m' p := by
  have h := h2B_congr2 (C := C) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (dl := dl) (η := η)
    (lam := lam) u u' m m' p hp hu (fun b hb => hm b (hb.trans (C.lay.fIdx_lt_outIdx p)).le)
  unfold d2B
  rw [hm _ le_rfl, h.1, h.2]

end RowFns

end TensorEngine.Programs.GenX.MuonBatch
