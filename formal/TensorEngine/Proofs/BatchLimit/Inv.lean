/- The batch program IS T executed batch SGD steps (induction on the one-step identification).

   Executed network (`Net.lean`): inputs x_b = (X b j)_(j<d), weights U : n × d, W : n × n, v : n; one SGD step =
   (`stepU`, `stepW`, `stepV`): learning rate η n, the mean over the B batch examples of the per-example gradients.
   Starting from the program's arrays as weights (U = [g_0, ..., g_(d-1)], W = W_0, v = g_d), after t ≤ T executed
   steps (`tState`), for every example b < B + E (batch or evaluation) the first layer on x_b is h1 at sub-step
   t·P + b, the second layer is h2 there, the readout weights are v there, W_t acts as
   W_0 − η Σ_(r<tP) wt_r δh2_r act(h1_r)ᵀ/√n, and the output on x_b is the program moment f_(tP+b). Every width,
   every weight value. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.BatchLimit.Prog

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (n_ne_zero_of)

lemma sum_step1 {d B : ℕ} (a x : Fin d → ℝ) (p : Fin B → Fin d → ℝ) (q : Fin B → ℝ) (κ : ℝ) :
    ∑ j, (a j - κ * ∑ b, q b * p b j) * x j = ∑ j, a j * x j - κ * ∑ b, q b * ∑ j, p b j * x j := by
  simp only [sub_mul, Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun j _ => by ring

lemma sum_step2 {n B : ℕ} (y a : Fin n → ℝ) (q : Fin B → Fin n → ℝ) (p : Fin B → ℝ) (κ : ℝ) :
    ∑ l, y l * (a l - κ * ∑ b, q b l * p b) = ∑ l, y l * a l - κ * ∑ b, p b * ∑ l, y l * q b l := by
  simp only [mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun j _ => by ring

namespace Cfg

variable (c : Cfg)

/-! ### Sub-steps of a step -/

lemma cut_add {t b : ℕ} (hb : b < c.P) : c.cut (t * c.P + b) = t * c.P := by
  unfold cut
  rw [Nat.mul_comm t c.P, Nat.mul_add_div c.P_pos, Nat.div_eq_of_lt hb, add_zero, Nat.mul_comm]

lemma ex_add {t b : ℕ} (hb : b < c.P) : c.ex (t * c.P + b) = b := by
  unfold ex
  rw [Nat.mul_comm t c.P, Nat.mul_add_mod, Nat.mod_eq_of_lt hb]

lemma sub_lt_nb {t b : ℕ} (ht : t ≤ c.T) (hb : b < c.P) : t * c.P + b < c.nb := by
  have := Nat.mul_le_mul_right c.P ht
  unfold nb N
  omega

lemma sub_lt_N {t b : ℕ} (ht : t < c.T) (hb : b < c.P) : t * c.P + b < c.N := by
  have := Nat.mul_le_mul_right c.P (Nat.succ_le_of_lt ht)
  rw [Nat.succ_mul] at this
  unfold N
  omega

lemma wt_of_lt {b : ℕ} (hb : b < c.B) : c.wt b = 1 / (c.B : ℝ) := by simp [wt, hb]

lemma wt_of_ge {b : ℕ} (hb : c.B ≤ b) : c.wt b = 0 := by simp [wt, not_lt.2 hb]

/-- The batch mean as a weighted sum over the P sub-steps of a step (evaluation examples have weight 0). -/
lemma sum_range_wt (f : ℕ → ℝ) :
    ∑ b ∈ Finset.range c.P, c.wt b * f b = (1 / (c.B : ℝ)) * ∑ b : Fin c.B, f b := by
  have hP : c.P = c.B + c.E := rfl
  rw [hP, Finset.sum_range_add]
  have h0 : ∑ x ∈ Finset.range c.E, c.wt (c.B + x) * f (c.B + x) = 0 :=
    Finset.sum_eq_zero fun x _ => by rw [c.wt_of_ge (Nat.le_add_right _ _), zero_mul]
  rw [h0, add_zero, Finset.mul_sum, ← Finset.sum_range (fun b => 1 / (c.B : ℝ) * f b)]
  exact Finset.sum_congr rfl fun b hb => by rw [c.wt_of_lt (Finset.mem_range.1 hb)]

/-! ### Range forms of the row functions -/

lemma h1F_range (u m : ℕ → ℝ) (s : ℕ) :
    c.h1F u m s = (∑ j : Fin c.d, c.X (c.ex s) j * u j)
      - c.η * ∑ r ∈ Finset.range (c.cut s), c.wt (c.ex r) * (c.gram (c.ex r) (c.ex s) *
          ((u (c.bIdx r) - c.η * ∑ q ∈ Finset.range (c.cut r), c.wt (c.ex q) * (m (c.qIdx q r) * c.act (c.h1F u m q)))
            * c.dact (c.h1F u m r))) := by
  rw [h1F_eq]
  simp only [Finset.sum_range]

lemma h2F_range (u m : ℕ → ℝ) (s : ℕ) :
    c.h2F u m s = u (c.fIdx s) - c.η * ∑ r ∈ Finset.range (c.cut s), c.wt (c.ex r) * (m (c.pIdx r s) * c.d2F u m r) := by
  rw [h2F_eq]
  simp only [Finset.sum_range]

lemma vF_range (u m : ℕ → ℝ) (s : ℕ) :
    c.vF u m s = u c.d - c.η * ∑ q ∈ Finset.range (c.cut s),
      c.wt (c.ex q) * (c.dl (c.ex q) (m (c.outIdx q)) * c.act (c.h2F u m q)) := by
  unfold vF
  simp only [Finset.sum_range]

variable {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ)

/-- The invariant after t executed steps. -/
def tInv (t : ℕ) : Prop :=
  (∀ b < c.P, ∀ i, netH1 (c.tState Ws t).1 (c.inp b) i
      = c.h1F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b)) ∧
  (∀ b < c.P, ∀ i, (c.tState Ws t).2.2 i = c.vF (c.tRw Ws i) (c.tMo Ws) (t * c.P + b)) ∧
  (∀ (x : Fin n → ℝ) i, (∑ j, (c.tState Ws t).2.1 i j * x j) * (1 / Real.sqrt n)
      = (∑ j, blk Ws 0 i j * x j) * (1 / Real.sqrt n)
        - c.η * ∑ r ∈ Finset.range (t * c.P), c.wt (c.ex r) *
            (((∑ j, c.act (c.h1F (c.tRw Ws j) (c.tMo Ws) r) * x j) / n) * c.d2F (c.tRw Ws i) (c.tMo Ws) r)) ∧
  (∀ (y : Fin n → ℝ) j, (∑ l, y l * (c.tState Ws t).2.1 l j) * (1 / Real.sqrt n)
      = (∑ l, y l * blk Ws 0 l j) * (1 / Real.sqrt n)
        - c.η * ∑ r ∈ Finset.range (t * c.P), c.wt (c.ex r) *
            (((∑ l, c.d2F (c.tRw Ws l) (c.tMo Ws) r * y l) / n) * c.act (c.h1F (c.tRw Ws j) (c.tMo Ws) r)))

lemma tInv_zero : c.tInv Ws 0 := by
  refine ⟨fun b hb i => ?_, fun b hb i => ?_, fun x i => by simp [tState], fun y j => by simp [tState]⟩
  · rw [netH1_apply, h1F_range, c.cut_add hb, c.ex_add hb]
    simp only [tState, inp, zero_mul, Finset.range_zero, Finset.sum_empty, mul_zero, sub_zero]
    exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  · rw [vF_range, c.cut_add hb]
    simp [tState]

variable {c Ws}

/-- What the network computes on example b at step t (t ≤ T), given the invariant: its second layer. -/
lemma tInv_h2 {t : ℕ} (ht : t ≤ c.T) (hI : c.tInv Ws t) {b : ℕ} (hb : b < c.P) (i : Fin n) :
    netH2 c.act (c.tState Ws t).2.1 (c.tState Ws t).1 (c.inp b) i
      = c.h2F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b) := by
  have hs := c.sub_lt_nb ht hb
  obtain ⟨h1, -, h3, -⟩ := hI
  rw [netH2_apply]
  simp_rw [h1 b hb]
  rw [h3 (fun j => c.act (c.h1F (c.tRw Ws j) (c.tMo Ws) (t * c.P + b))) i, h2F_range, c.cut_add hb,
    c.tG_fIdx Ws hs i]
  congr 2
  refine Finset.sum_congr rfl fun r hr => ?_
  rw [c.tMo_p Ws (by rw [c.cut_add hb]; exact Finset.mem_range.1 hr) hs]

lemma tInv_out {t : ℕ} (ht : t ≤ c.T) (hI : c.tInv Ws t) {b : ℕ} (hb : b < c.P) :
    netOut c.act (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      = c.tMo Ws (c.outIdx (t * c.P + b)) := by
  rw [netOut_apply, c.tMo_out Ws (c.sub_lt_nb ht hb), mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hI.2.1 b hb i, tInv_h2 ht hI hb i]

lemma tInv_delta2 {t : ℕ} (ht : t ≤ c.T) (hI : c.tInv Ws t) {b : ℕ} (hb : b < c.P) (i : Fin n) :
    netDelta2 c.act c.dact (c.dl b) (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b) i
      = c.d2F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b) := by
  unfold netDelta2 d2F
  rw [tInv_out ht hI hb, hI.2.1 b hb i, tInv_h2 ht hI hb i, c.ex_add hb]

lemma tInv_dx1 {t : ℕ} (ht : t < c.T) (hI : c.tInv Ws t) {b : ℕ} (hb : b < c.P) (hbB : b < c.B) (i : Fin n) :
    netDx1 c.act c.dact (c.dl b) (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b) i
      = c.tRw Ws i (c.bIdx (t * c.P + b)) - c.η * ∑ q ∈ Finset.range (t * c.P), c.wt (c.ex q) *
          (c.tMo Ws (c.qIdx q (t * c.P + b)) * c.act (c.h1F (c.tRw Ws i) (c.tMo Ws) q)) := by
  have hsN := c.sub_lt_N ht hb
  have hs := c.sub_lt_nb ht.le hb
  rw [netDx1_apply]
  simp_rw [tInv_delta2 ht.le hI hb]
  rw [hI.2.2.2 (fun l => c.d2F (c.tRw Ws l) (c.tMo Ws) (t * c.P + b)) i, c.tG_bIdx Ws hsN (by rw [c.ex_add hb]; exact hbB) i]
  congr 2
  refine Finset.sum_congr rfl fun q hq => ?_
  rw [c.tMo_q Ws (by rw [c.cut_add hb]; exact Finset.mem_range.1 hq) hs]

end Cfg

end TensorEngine.BatchLimit
