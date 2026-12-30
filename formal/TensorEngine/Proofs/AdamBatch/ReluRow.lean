/- The one-row recursion of the first-layer pre-activation of the relu batch Adam program under DISJOINT input
   supports.

   With act' = relu' = heav and x_b j · x_b' j = 0 for b ≠ b', every first-layer coordinate j of the support of x_b is
   fed by sample b only: its gradient entry is x_(b,j) γ_r with the common scalar γ_r = d1_(r,b) heav(h1_(r,b))/B.
   Adam acts per coordinate, so h1_(s+1,b) = h1_(s,b) − η adSw_(x_b)(γ_≤s) (`h1_rec_disj`) with the weighted map
   `AdamMlp.adSw`: a ONE-ROW recursion in the sample's own data. Consequences: h1_(t,b) reads only the columns
   of the first layer, the G-vars bI(r,b) and the events eB(r,b), r < t (`h1_congr_disj`).

   The disjointness hypothesis is a PROOF DEVICE of unknown necessity; with nonzero inputs it forces B ≤ d. -/
import TensorEngine.Proofs.AdamBatch.Layout
import TensorEngine.Proofs.Programs.Adam.Traj

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX GenX.NonSmooth AdamMlp

variable {d : ℕ}

/-- The inputs of the batch have pairwise disjoint supports. -/
def DisjSupp (c : Cfg d) : Prop := ∀ b < c.B, ∀ b' < c.B, b ≠ b' → ∀ j, c.xs b j * c.xs b' j = 0

variable {c : Cfg d}

lemma d1_congr (u u' z z' : ℕ → ℝ) (s b : ℕ) (hu : u (bI c.B d s b) = u' (bI c.B d s b))
    (hz : z (eB c.B s b) = z' (eB c.B s b)) : d1 c u z s b = d1 c u' z' s b := by
  unfold d1
  rw [hu, hz]

/-- **The one-row recursion** (disjoint supports, act' = heav). -/
lemma h1_rec_disj (hdact : c.dact = heav) (hdisj : DisjSupp c) {b : ℕ} (hb : b < c.B) (u z : ℕ → ℝ) (t : ℕ) :
    h1 c u z (t + 1) b = h1 c u z t b - c.η * adSw c.ad (c.xs b)
      (fun r : Fin (t + 1) => gEnt (fun r => h1 c u z r b) (fun r => d1 c u z r b / c.B) r) := by
  unfold h1 h1of
  simp only [hh_succ, mul_sub, sum_sub_distrib]
  rw [show ∑ j, c.xs b j * (c.η * adS c _) = c.η * ∑ j, c.xs b j * adS c _ from by
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by ring]
  congr 2
  unfold adSw
  refine sum_congr rfl fun j _ => ?_
  by_cases hj : c.xs b j = 0
  · simp [hj]
  · refine congrArg (fun y => c.xs b j * y) ?_
    show AdamMlp.adS c.ad _ = AdamMlp.adS c.ad _
    congr 1
    funext r
    rw [sum_eq_single b]
    · simp only [gEnt, hdact]
      change _ = c.xs b j * (d1 c u z r b / c.B * heav (h1of c (hh c u z r) b))
      ring
    · intro b' hb' hne
      have := hdisj b hb b' (mem_range.1 hb') (Ne.symm hne) j
      rw [(mul_eq_zero.1 this).resolve_left hj, mul_zero]
    · exact fun h => absurd (mem_range.2 hb) h

/-- **h1_(t,b) reads only the first-layer columns and the G-vars / events of the sample's own earlier slots.** -/
lemma h1_congr_disj (hdact : c.dact = heav) (hdisj : DisjSupp c) {b : ℕ} (hb : b < c.B) (u u' z z' : ℕ → ℝ)
    (hu0 : ∀ i < d, u i = u' i) :
    ∀ t, (∀ r < t, u (bI c.B d r b) = u' (bI c.B d r b)) → (∀ r < t, z (eB c.B r b) = z' (eB c.B r b)) →
      h1 c u z t b = h1 c u' z' t b := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hu hz
  cases t with
  | zero =>
      unfold h1 h1of
      exact sum_congr rfl fun j _ => by rw [hh_zero, hh_zero, hu0 j j.isLt]
  | succ t =>
      have e : (fun r : Fin (t + 1) => gEnt (fun r => h1 c u z r b) (fun r => d1 c u z r b / c.B) r)
          = fun r : Fin (t + 1) => gEnt (fun r => h1 c u' z' r b) (fun r => d1 c u' z' r b / c.B) r := by
        funext r
        have hr := r.isLt
        simp only [gEnt]
        rw [d1_congr u u' z z' r b (hu r (by omega)) (hz r (by omega)),
          ih r (by omega) (fun r' hr' => hu r' (by omega)) (fun r' hr' => hz r' (by omega))]
      rw [h1_rec_disj hdact hdisj hb, h1_rec_disj hdact hdisj hb, e,
        ih t (Nat.lt_succ_self t) (fun r hr => hu r (by omega)) (fun r hr => hz r (by omega))]

end TensorEngine.Programs.AdamBatch
