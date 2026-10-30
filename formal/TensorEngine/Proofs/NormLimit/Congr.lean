/- The row functions of the normalised MLP program read the G-vars and moments of earlier instructions only
   (congruence lemmas), so evaluating them on the truncated arrays the program's nonlinearities see gives the same value as
   on the full arrays. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.Idx

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

lemma bSN_lt_bSN (T : ℕ) {r t : ℕ} (h : r < t) : bSN T r < bSN T t := by
  have := bzN_mul_lt T h
  have := bzN_pos T
  unfold bSN
  omega

section Congr

variable {act dact dl : ℝ → ℝ} {s : ℝ → ℝ} {η γ : ℝ} {T : ℕ}

lemma h1N_succ' (u m : ℕ → ℝ) (t : ℕ) :
    h1N act dact s η γ T u m (t + 1) = h1N act dact s η γ T u m t - η * dact (h1N act dact s η γ T u m t) *
      (γ * (u (bI T t) - η * ∑ r : Fin t, m (qI T r t) * (γ * act (h1N act dact s η γ T u m r) * s (m (muI T r))))
          * s (m (muI T t))
        - act (h1N act dact s η γ T u m t) * m (tauI T t) * s (m (muI T t)) ^ 3) := by
  rw [h1N]

lemma h1N_congr (u u' m m' : ℕ → ℝ) :
    ∀ t ≤ T, (∀ i < bSN T t, u i = u' i) → (∀ b < bSN T t, m b = m' b) →
      h1N act dact s η γ T u m t = h1N act dact s η γ T u' m' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT hu hm
  cases t with
  | zero => rw [h1N_zero, h1N_zero]; exact hu 0 (by unfold bSN; omega)
  | succ t =>
      have hu' : ∀ i < bSN T t, u i = u' i := fun i hi => hu i (lt_of_lt_of_le hi (bSN_le_bSN T (Nat.le_succ t)))
      have hm' : ∀ b < bSN T t, m b = m' b := fun b hb => hm b (lt_of_lt_of_le hb (bSN_le_bSN T (Nat.le_succ t)))
      have hr : ∀ r : Fin t, h1N act dact s η γ T u m r = h1N act dact s η γ T u' m' r := fun r =>
        ih r (Nat.lt_succ_of_lt r.isLt) (by have := r.isLt; omega)
          (fun i hi => hu i (lt_of_lt_of_le hi (bSN_le_bSN T (by omega))))
          (fun b hb => hm b (lt_of_lt_of_le hb (bSN_le_bSN T (by omega))))
      have hmu : ∀ r : Fin t, m (muI T r) = m' (muI T r) := fun r =>
        hm _ (idx_lt_bSN T (by unfold bzN; omega) (lt_trans r.isLt (Nat.lt_succ_self t)))
      have hq : ∀ r : Fin t, m (qI T r t) = m' (qI T r t) := fun r =>
        hm _ (idx_lt_bSN T (by unfold bzN; have := r.isLt; omega) (Nat.lt_succ_self t))
      have hsum : (∑ r : Fin t, m (qI T r t) * (γ * act (h1N act dact s η γ T u m r) * s (m (muI T r))))
          = ∑ r : Fin t, m' (qI T r t) * (γ * act (h1N act dact s η γ T u' m' r) * s (m' (muI T r))) :=
        Finset.sum_congr rfl fun r _ => by rw [hr r, hq r, hmu r]
      have hbu : u (bI T t) = u' (bI T t) :=
        hu (bI T t) (idx_lt_bSN T (p := 2 * T + 3) (by unfold bzN; omega) (Nat.lt_succ_self t))
      have hbm : m (muI T t) = m' (muI T t) :=
        hm (muI T t) (idx_lt_bSN T (p := 0) (by unfold bzN; omega) (Nat.lt_succ_self t))
      have hbt : m (tauI T t) = m' (tauI T t) :=
        hm (tauI T t) (idx_lt_bSN T (p := 2 * T + 4) (by unfold bzN; omega) (Nat.lt_succ_self t))
      rw [h1N_succ', h1N_succ', ih t (Nat.lt_succ_self t) (by omega) hu' hm', hsum, hbu, hbm, hbt]

lemma x1N_congr (u u' m m' : ℕ → ℝ) {t : ℕ} (htT : t ≤ T) (hu : ∀ i < bSN T t, u i = u' i)
    (hm : ∀ b ≤ bSN T t, m b = m' b) :
    x1N act dact s η γ T u m t = x1N act dact s η γ T u' m' t := by
  unfold x1N
  rw [h1N_congr (act := act) (dact := dact) (s := s) (η := η) (γ := γ) u u' m m' t htT hu
    (fun b hb => hm b hb.le), hm (muI T t) (by rw [muI_eq])]

lemma dxN_congr (u u' m m' : ℕ → ℝ) {t : ℕ} (htT : t ≤ T) (hu : ∀ i ≤ bI T t, u i = u' i)
    (hm : ∀ b < bI T t, m b = m' b) :
    dxN act dact s η γ T u m t = dxN act dact s η γ T u' m' t := by
  unfold dxN
  rw [hu _ le_rfl]
  congr 2
  refine Finset.sum_congr rfl fun r _ => ?_
  have hr : (r : ℕ) < t := r.isLt
  have hrT : (r : ℕ) < T := lt_of_lt_of_le hr htT
  have hb : bSN T r < bI T t :=
    lt_of_lt_of_le (bSN_lt_bSN T hr) (bSN_le_idx T t _)
  rw [hm _ (qI_lt_bI T t hrT), x1N_congr (act := act) (dact := dact) (s := s) (η := η) (γ := γ) u u' m m'
    (hrT.le) (fun i hi => hu i (lt_of_lt_of_le hi hb.le |>.le)) (fun b hbb => hm b (lt_of_le_of_lt hbb hb))]

lemma dAN_congr (u u' m m' : ℕ → ℝ) {t : ℕ} (htT : t ≤ T) (hu : ∀ i ≤ bI T t, u i = u' i)
    (hm : ∀ b ≤ tauI T t, m b = m' b) :
    dAN act dact s η γ T u m t = dAN act dact s η γ T u' m' t := by
  unfold dAN
  have hbs : bSN T t ≤ bI T t := bSN_le_idx T t _
  rw [dxN_congr (act := act) (dact := dact) (s := s) (η := η) (γ := γ) u u' m m' htT hu
      (fun b hb => hm b (hb.le.trans (bI_lt_tauI T t).le)),
    h1N_congr (act := act) (dact := dact) (s := s) (η := η) (γ := γ) u u' m m' t htT
      (fun i hi => hu i (lt_of_lt_of_le hi hbs).le)
      (fun b hb => hm b ((lt_of_lt_of_le hb hbs).le.trans (bI_lt_tauI T t).le)),
    hm (tauI T t) le_rfl, hm (muI T t) (by rw [muI_eq]; exact hbs.trans (bI_lt_tauI T t).le)]

lemma h2N_congr (u u' m m' : ℕ → ℝ) :
    ∀ t ≤ T, (∀ i ≤ fI T t, u i = u' i) → (∀ b < fI T t, m b = m' b) →
      h2N act dact dl η T u m t = h2N act dact dl η T u' m' t ∧
        vN act dact dl η T u m t = vN act dact dl η T u' m' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT hu hm
  have ih' : ∀ r < t, h2N act dact dl η T u m r = h2N act dact dl η T u' m' r ∧
      vN act dact dl η T u m r = vN act dact dl η T u' m' r := fun r hr =>
    ih r hr (by omega) (fun i hi => hu i (hi.trans (fI_lt_fI T hr).le))
      (fun b hb => hm b (hb.trans (fI_lt_fI T hr)))
  have h1 : u 1 = u' 1 := hu 1 (one_lt_fI T t).le
  have hv : vN act dact dl η T u m t = vN act dact dl η T u' m' t := by
    unfold vN
    rw [h1]
    congr 2
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [(ih' s s.isLt).1, hm _ (oI_lt_fI T s.isLt)]
  refine ⟨?_, hv⟩
  unfold h2N
  rw [hu _ le_rfl]
  congr 2
  refine Finset.sum_congr rfl fun r _ => ?_
  have hrT : (r : ℕ) < T := lt_of_lt_of_le r.isLt htT
  have e1 := ih' r r.isLt
  have e2 : vN act dact dl η T u m r = vN act dact dl η T u' m' r := e1.2
  have e3 : h2N act dact dl η T u m r = h2N act dact dl η T u' m' r := e1.1
  have e4 : u 1 = u' 1 := h1
  have e5 : m (oI T r) = m' (oI T r) := hm _ (oI_lt_fI T r.isLt)
  have e6 : m (pI T r t) = m' (pI T r t) := hm _ (pI_lt_fI T hrT)
  have e7 : (∑ q : Fin r, dl (m (oI T q)) * act (h2N act dact dl η T u m q))
      = ∑ q : Fin r, dl (m' (oI T q)) * act (h2N act dact dl η T u' m' q) :=
    Finset.sum_congr rfl fun q _ => by
      rw [(ih' q (q.isLt.trans r.isLt)).1, hm _ (oI_lt_fI T (q.isLt.trans r.isLt))]
  rw [e6, e5, e3, e4, e7]

lemma d2N_congr (u u' m m' : ℕ → ℝ) {t : ℕ} (htT : t ≤ T) (hu : ∀ i ≤ fI T t, u i = u' i)
    (hm : ∀ b ≤ oI T t, m b = m' b) :
    d2N act dact dl η T u m t = d2N act dact dl η T u' m' t := by
  have h := h2N_congr (act := act) (dact := dact) (dl := dl) (η := η) u u' m m' t htT hu
    (fun b hb => hm b (hb.le.trans (fI_lt_oI T t).le))
  unfold d2N
  rw [hm _ le_rfl, h.1, h.2]

end Congr

end TensorEngine.Programs.NormNet
