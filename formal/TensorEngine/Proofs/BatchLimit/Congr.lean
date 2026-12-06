/- The batch row functions read the G-vars and moments of earlier instructions only. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.BatchLimit.Idx
import TensorEngine.Proofs.BatchLimit.Defs

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs

namespace Cfg

variable (c : Cfg)

lemma cut_lt_nb {r s : ℕ} (h : r < c.cut s) (hs : s < c.nb) : r < c.nb := by
  have := c.cut_le s
  omega

lemma qlt_N {q r : ℕ} (hq : q < c.cut r) (hr : r < c.nb) : q < c.N := by
  have := c.cut_le_N hr
  omega

lemma rlt_N {r s : ℕ} (hr : r < c.cut s) (hs : s < c.nb) : r < c.N := by
  have := c.cut_le_N hs
  omega

lemma h1F_congr2 (u u' m m' : ℕ → ℝ) :
    ∀ s < c.nb, (∀ i < c.bS s, u i = u' i) → (∀ b < c.bS s, m b = m' b) →
      c.h1F u m s = c.h1F u' m' s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs hu hm
  rw [h1F_eq, h1F_eq]
  have hsum1 : (∑ j : Fin c.d, c.X (c.ex s) j * u j) = ∑ j : Fin c.d, c.X (c.ex s) j * u' j :=
    Finset.sum_congr rfl fun j _ => by rw [hu j (c.j_lt_bS j.isLt s)]
  have hsum2 : (∑ r : Fin (c.cut s), c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
        ((u (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (m (c.qIdx q r) * c.act (c.h1F u m q)))
          * c.dact (c.h1F u m r))))
      = ∑ r : Fin (c.cut s), c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
        ((u' (c.bIdx r) - c.η * ∑ q : Fin (c.cut r), c.wt (c.ex q) * (m' (c.qIdx q r) * c.act (c.h1F u' m' q)))
          * c.dact (c.h1F u' m' r))) := by
    refine Finset.sum_congr rfl fun r _ => ?_
    have hrs : (r : ℕ) < s := c.lt_of_cut r.isLt
    have hrnb : (r : ℕ) < c.nb := c.cut_lt_nb r.isLt hs
    have hbs : (r : ℕ) + 1 ≤ s := hrs
    have hS : c.bS r ≤ c.bS s := c.bS_le_bS hrs.le
    have hinner : (∑ q : Fin (c.cut r), c.wt (c.ex q) * (m (c.qIdx q r) * c.act (c.h1F u m q)))
        = ∑ q : Fin (c.cut r), c.wt (c.ex q) * (m' (c.qIdx q r) * c.act (c.h1F u' m' q)) := by
      refine Finset.sum_congr rfl fun q _ => ?_
      have hq : (q : ℕ) < c.N := c.qlt_N q.isLt hrnb
      have hqs : (q : ℕ) < s := c.lt_of_cut2 q.isLt r.isLt
      rw [hm _ ((c.qIdx_lt_bIdx hq r).trans (c.bIdx_lt_bS hrs)),
        ih q hqs (hqs.trans hs) (fun i hi => hu i (hi.trans_le (c.bS_le_bS hqs.le)))
          (fun b hb => hm b (hb.trans_le (c.bS_le_bS hqs.le)))]
    rw [hinner, hu _ (c.bIdx_lt_bS hrs),
      ih r hrs (hrs.trans hs) (fun i hi => hu i (hi.trans_le hS)) (fun b hb => hm b (hb.trans_le hS))]
  rw [hsum1, hsum2]

lemma h2F_congr2 (u u' m m' : ℕ → ℝ) :
    ∀ s < c.nb, (∀ i ≤ c.fIdx s, u i = u' i) → (∀ b < c.fIdx s, m b = m' b) →
      c.h2F u m s = c.h2F u' m' s ∧ c.vF u m s = c.vF u' m' s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs hu hm
  have ih' : ∀ r < s, c.h2F u m r = c.h2F u' m' r ∧ c.vF u m r = c.vF u' m' r := fun r hr =>
    ih r hr (hr.trans hs) (fun i hi => hu i (hi.trans (c.fIdx_lt_fIdx hr).le))
      (fun b hb => hm b (hb.trans (c.fIdx_lt_fIdx hr)))
  have h1 : u c.d = u' c.d := hu c.d (c.d_lt_fIdx s).le
  have hv : c.vF u m s = c.vF u' m' s := by
    unfold vF
    rw [h1]
    congr 2
    refine Finset.sum_congr rfl fun q _ => ?_
    have hqs : (q : ℕ) < s := c.lt_of_cut q.isLt
    rw [(ih' q hqs).1, hm _ (c.outIdx_lt_fIdx hqs)]
  refine ⟨?_, hv⟩
  rw [h2F_eq, h2F_eq, hu _ le_rfl]
  congr 2
  refine Finset.sum_congr rfl fun r _ => ?_
  have hrs : (r : ℕ) < s := c.lt_of_cut r.isLt
  have hrN : (r : ℕ) < c.N := c.rlt_N r.isLt hs
  unfold d2F
  rw [hm _ (c.pIdx_lt_fIdx hrN s), hm _ (c.outIdx_lt_fIdx hrs), (ih' r hrs).1, (ih' r hrs).2]

lemma d2F_congr2 (u u' m m' : ℕ → ℝ) {s : ℕ} (hs : s < c.nb) (hu : ∀ i ≤ c.fIdx s, u i = u' i)
    (hm : ∀ b ≤ c.outIdx s, m b = m' b) : c.d2F u m s = c.d2F u' m' s := by
  have h := c.h2F_congr2 u u' m m' s hs hu (fun b hb => hm b (hb.trans (c.fIdx_lt_outIdx s)).le)
  unfold d2F
  rw [hm _ le_rfl, h.1, h.2]

end Cfg

end TensorEngine.BatchLimit
