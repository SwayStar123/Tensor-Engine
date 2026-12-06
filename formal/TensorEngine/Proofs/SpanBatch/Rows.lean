import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.SpanBatch.Defs

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch

/-- A step core reads only the moments of its own history. -/
def Causal (C : Cfg) (K : Core C.B) : Prop :=
  ∀ m m' w, w < C.T →
    (∀ b < C.lay.bS ((w + 1) * C.B), m b = m' b) → K m w = K m' w

section RowFns

variable {C : Cfg} {c : ℕ → ℝ} {K : Core C.B} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}
  (hK : Causal C K)
lemma h1_expand (u m : ℕ → ℝ) (p : ℕ) :
    h1 C c K act dact η lam u m p = (∑ k : Fin C.d, C.x (p % C.B) k * u k)
      - η / C.B * ∑ w : Fin (p / C.B), ∑ a : Fin C.B, C.ker a (p % C.B) *
        ((decay c 0 w * u (C.lay.bIdx (w * C.B + a)) - lam * ∑ w' : Fin w, decay c (w' + 1) w * ∑ r : Fin ((w' + 1) * C.B),
            (∑ s : Fin ((w' + 1) * C.B), K m w' s r * m (C.lay.qIdx s (w * C.B + a)))
              * act (h1 C c K act dact η lam u m r))
          * dact (h1 C c K act dact η lam u m (w * C.B + a))) := by
  rw [h1]

lemma h2_eq_delta (u m : ℕ → ℝ) (p : ℕ) :
    h2 C c K act dact dl η lam u m p = decay c 0 (p / C.B) * u (C.lay.fIdx p)
      - lam * ∑ w : Fin (p / C.B), decay c (w + 1) (p / C.B) * ∑ s : Fin ((w + 1) * C.B),
        (∑ r : Fin ((w + 1) * C.B), K m w s r * m (C.lay.pIdx r p)) *
          delta C c K act dact dl η lam u m s := by
  rw [h2]


include hK

/-- h1 of column p < nb reads the G-vars and moments below the start of block p only. -/
lemma h1_congr (u u' m m' : ℕ → ℝ) :
    ∀ p < C.lay.nb, (∀ i < C.lay.bS p, u i = u' i) → (∀ b < C.lay.bS p, m b = m' b) →
      h1 C c K act dact η lam u m p = h1 C c K act dact η lam u' m' p := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hp hu hm
  rw [h1, h1]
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
    have hdd : h1 C c K act dact η lam u m (w * C.B + a)
        = h1 C c K act dact η lam u' m' (w * C.B + a) :=
      ih _ hq (hq.trans hp) (fun i hi => hu i (lt_of_lt_of_le hi (C.lay.bS_le_bS hq.le)))
        (fun b hb => hm b (lt_of_lt_of_le hb (C.lay.bS_le_bS hq.le)))
    have hS : (∑ w' : Fin w, decay c (w' + 1) w * ∑ r : Fin ((w' + 1) * C.B),
          (∑ s : Fin ((w' + 1) * C.B), K m w' s r * m (C.lay.qIdx s (w * C.B + a)))
            * act (h1 C c K act dact η lam u m r))
        = ∑ w' : Fin w, decay c (w' + 1) w * ∑ r : Fin ((w' + 1) * C.B),
          (∑ s : Fin ((w' + 1) * C.B), K m' w' s r * m' (C.lay.qIdx s (w * C.B + a)))
            * act (h1 C c K act dact η lam u' m' r) := by
      refine Finset.sum_congr rfl fun w' _ => congrArg (decay c (w' + 1) w * ·) (Finset.sum_congr rfl fun r _ => ?_)
      have hw' := w'.isLt
      have hr := r.isLt
      have hrp : (r : ℕ) < p := col_lt w.isLt w'.isLt r.isLt
      have hNp : (w' + 1) * C.B ≤ p := by
        have h1 : (w' + 1) * C.B ≤ w * C.B := Nat.mul_le_mul_right C.B (Nat.succ_le_of_lt w'.isLt)
        have h2 := step_bound (B := C.B) (p := p) w.isLt
        have h3 : w * C.B ≤ (w + 1) * C.B := Nat.mul_le_mul_right C.B (Nat.le_succ w)
        omega
      have hNS : (w' + 1) * C.B ≤ C.lay.S := N_le_S hp (w.isLt.trans' w'.isLt)
      have hc : K m w' = K m' w' :=
        hK m m' _ (by have := div_le_T hp; omega) fun b hb => hm b (lt_of_lt_of_le hb (C.lay.bS_le_bS hNp))
      have hsum : (∑ s : Fin ((w' + 1) * C.B), K m w' s r * m (C.lay.qIdx s (w * C.B + a)))
          = ∑ s : Fin ((w' + 1) * C.B), K m' w' s r * m' (C.lay.qIdx s (w * C.B + a)) := by
        refine Finset.sum_congr rfl fun s _ => ?_
        have hsS : (s : ℕ) < C.lay.S := lt_of_lt_of_le s.isLt hNS
        rw [hc, hm _ (lt_trans (C.lay.qIdx_lt_bIdx hsS) hbq)]
      rw [hsum, ih r hrp (hrp.trans hp) (fun i hi => hu i (lt_of_lt_of_le hi (C.lay.bS_le_bS hrp.le)))
        (fun b hb => hm b (lt_of_lt_of_le hb (C.lay.bS_le_bS hrp.le)))]
    rw [hdd, hu _ hbq, hS]

lemma h2_congr (u u' m m' : ℕ → ℝ) :
    ∀ p < C.lay.nb, (∀ i ≤ C.lay.fIdx p, u i = u' i) → (∀ b < C.lay.fIdx p, m b = m' b) →
      h2 C c K act dact dl η lam u m p = h2 C c K act dact dl η lam u' m' p ∧
        readout C c K act dact dl η lam u m p = readout C c K act dact dl η lam u' m' p := by
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hp hu hm
  have hd : u C.d = u' C.d := hu _ (by
    have : C.d ≤ C.lay.fIdx p := by unfold Lay.fIdx; have : C.lay.e = C.d + 1 := rfl; omega
    exact this)
  have ih' : ∀ r < p, h2 C c K act dact dl η lam u m r = h2 C c K act dact dl η lam u' m' r ∧
      readout C c K act dact dl η lam u m r = readout C c K act dact dl η lam u' m' r := fun r hr =>
    ih r hr (hr.trans hp) (fun i hi => hu i (hi.trans (C.lay.fIdx_lt_fIdx hr).le))
      (fun b hb => hm b (hb.trans (C.lay.fIdx_lt_fIdx hr)))
  have hv : readout C c K act dact dl η lam u m p = readout C c K act dact dl η lam u' m' p := by
    unfold readout
    rw [hd]
    congr 2
    refine Finset.sum_congr rfl fun q _ => ?_
    have hq : (q : ℕ) < p := lt_of_lt_of_le q.isLt (Nat.div_mul_le_self p C.B)
    rw [(ih' q hq).1, hm _ (C.lay.outIdx_lt_fIdx hq)]
  refine ⟨?_, hv⟩
  rw [h2_eq_delta, h2_eq_delta, hu _ le_rfl]
  congr 2
  refine Finset.sum_congr rfl fun w _ => congrArg (decay c (w + 1) (p / C.B) * ·) (Finset.sum_congr rfl fun s _ => ?_)
  have hw := w.isLt
  have hsp : (s : ℕ) < p := col_lt''' w.isLt s.isLt
  have hNS := N_le_S hp w.isLt
  have hc : K m w = K m' w :=
    hK m m' _ (by have := div_le_T hp; omega) fun b hb => hm b (lt_of_lt_of_le hb
      ((C.lay.bS_le_bS (step_bound w.isLt)).trans (C.lay.bS_le_fIdx p)))
  have hd2 : delta C c K act dact dl η lam u m s = delta C c K act dact dl η lam u' m' s := by
    unfold delta
    rw [hm _ (C.lay.outIdx_lt_fIdx hsp), (ih' s hsp).1, (ih' s hsp).2]
  rw [hc, hd2]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [hm _ (C.lay.pIdx_lt_fIdx (lt_S_of hp w.isLt r.isLt))]

lemma delta_congr (u u' m m' : ℕ → ℝ) {p : ℕ} (hp : p < C.lay.nb) (hu : ∀ i ≤ C.lay.fIdx p, u i = u' i)
    (hm : ∀ b ≤ C.lay.outIdx p, m b = m' b) :
    delta C c K act dact dl η lam u m p = delta C c K act dact dl η lam u' m' p := by
  have h := h2_congr (C := C) (c := c) (K := K) (act := act) (dact := dact) (dl := dl) (η := η)
    (lam := lam) hK u u' m m' p hp hu (fun b hb => hm b (hb.trans (C.lay.fIdx_lt_outIdx p)).le)
  unfold delta
  rw [hm _ le_rfl, h.1, h.2]

end RowFns

end TensorEngine.Programs.GenX.SpanBatch
