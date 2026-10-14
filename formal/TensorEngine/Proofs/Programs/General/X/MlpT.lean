/- T μP SGD steps of an MLP with an n x n hidden matrix (`MlpTDefs.lean`): the program is jointly pseudo-Lipschitz,
   nondegenerate (every needed pivot by the later-use pivot lemma `pivot_ne_of_dep`: the forward use of W at step t
   depends on the Gaussian coordinate of the transposed use at step t − 1, the transposed use at step t on that of
   the forward use at step t), so the NETSOR⊤+ master theorem and moment convergence apply (`mlpT_limit`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MPivot
import TensorEngine.Proofs.Programs.General.X.MlpTDefs
import TensorEngine.Proofs.Programs.General.X.MlpTanh

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

/-! ### Index arithmetic -/

section Idx

variable (T : ℕ)

lemma bsz_pos : 0 < bsz T := by unfold bsz; omega

lemma posOf_eq {r t : ℕ} (hr : r < bsz T) : posOf T (2 + (r + bsz T * t)) = r := by
  unfold posOf
  rw [show 2 + (r + bsz T * t) - 2 = r + bsz T * t by omega, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr]

lemma stepOf_eq {r t : ℕ} (hr : r < bsz T) : stepOf T (2 + (r + bsz T * t)) = t := by
  unfold stepOf
  rw [show 2 + (r + bsz T * t) - 2 = r + bsz T * t by omega, Nat.add_mul_div_left _ _ (bsz_pos T),
    Nat.div_eq_of_lt hr, zero_add]

lemma decode {k : ℕ} (hk : 2 ≤ k) : k = 2 + (posOf T k + bsz T * stepOf T k) := by
  unfold posOf stepOf
  have := Nat.mod_add_div (k - 2) (bsz T)
  omega

lemma posOf_lt (k : ℕ) : posOf T k < bsz T := Nat.mod_lt _ (bsz_pos T)

lemma bsz_mul_succ (t : ℕ) : bsz T * (t + 1) = bsz T * t + (2 * T + 3) := by
  rw [Nat.mul_succ]; rfl

lemma bsz_mul_lt {s t : ℕ} (h : s < t) : bsz T * s + (2 * T + 3) ≤ bsz T * t := by
  have := Nat.mul_le_mul_left (bsz T) (Nat.succ_le_of_lt h)
  rw [bsz_mul_succ] at this
  exact this

lemma posOf_fIdx (t : ℕ) : posOf T (fIdx T t) = T := posOf_eq T (by unfold bsz; omega)
lemma stepOf_fIdx (t : ℕ) : stepOf T (fIdx T t) = t := stepOf_eq T (by unfold bsz; omega)
lemma posOf_bIdx (t : ℕ) : posOf T (bIdx T t) = 2 * T + 2 := posOf_eq T (by unfold bsz; omega)
lemma stepOf_bIdx (t : ℕ) : stepOf T (bIdx T t) = t := stepOf_eq T (by unfold bsz; omega)
lemma posOf_outIdx (t : ℕ) : posOf T (outIdx T t) = T + 1 := posOf_eq T (by unfold bsz; omega)
lemma stepOf_outIdx (t : ℕ) : stepOf T (outIdx T t) = t := stepOf_eq T (by unfold bsz; omega)

lemma fIdx_lt_bIdx (t : ℕ) : fIdx T t < bIdx T t := by unfold fIdx bIdx; omega
lemma outIdx_lt_bIdx (t : ℕ) : outIdx T t < bIdx T t := by unfold outIdx bIdx; omega
lemma fIdx_lt_outIdx (t : ℕ) : fIdx T t < outIdx T t := by unfold fIdx outIdx; omega
lemma bIdx_lt_fIdx_succ (t : ℕ) : bIdx T t < fIdx T (t + 1) := by
  unfold bIdx fIdx; rw [bsz_mul_succ]; omega
lemma bIdx_lt_fIdx {s t : ℕ} (h : s < t) : bIdx T s < fIdx T t := by
  have := bsz_mul_lt T h; unfold bIdx fIdx; omega
lemma fIdx_lt_fIdx {s t : ℕ} (h : s < t) : fIdx T s < fIdx T t := by
  have := bsz_mul_lt T h; unfold fIdx; omega
lemma bIdx_lt_bIdx {s t : ℕ} (h : s < t) : bIdx T s < bIdx T t := by
  have := bsz_mul_lt T h; unfold bIdx; omega
lemma fIdx_lt_bIdx_of_le {s t : ℕ} (h : s ≤ t) : fIdx T s < bIdx T t := by
  rcases h.lt_or_eq with h | rfl
  · exact (fIdx_lt_fIdx T h).trans (fIdx_lt_bIdx T t)
  · exact fIdx_lt_bIdx T s
lemma two_le_fIdx (t : ℕ) : 2 ≤ fIdx T t := by unfold fIdx; omega
lemma two_le_bIdx (t : ℕ) : 2 ≤ bIdx T t := by unfold bIdx; omega
lemma one_lt_fIdx (t : ℕ) : 1 < fIdx T t := by unfold fIdx; omega
lemma zero_lt_bIdx (t : ℕ) : 0 < bIdx T t := by unfold bIdx; omega
lemma fIdx_lt_tK {t : ℕ} (h : t ≤ T) : fIdx T t < tK T := by
  have : bsz T * t + (2 * T + 3) ≤ bsz T * (T + 1) := by
    rw [bsz_mul_succ]; have := Nat.mul_le_mul_left (bsz T) h; omega
  unfold fIdx tK; unfold bsz at this ⊢; omega
lemma bIdx_lt_tK {t : ℕ} (h : t ≤ T) : bIdx T t < tK T := by
  have : bsz T * t + (2 * T + 3) ≤ bsz T * (T + 1) := by
    rw [bsz_mul_succ]; have := Nat.mul_le_mul_left (bsz T) h; omega
  unfold bIdx tK; unfold bsz at this ⊢; omega

/-- The uses of W are exactly the forward uses at steps t ≤ (any) and the transposed uses at steps t < T. -/
lemma isW_iff {k : ℕ} : isW T k ↔ (∃ t, k = fIdx T t) ∨ (∃ t, t < T ∧ k = bIdx T t) := by
  constructor
  · rintro ⟨hk, h | ⟨h1, h2⟩⟩
    · left
      refine ⟨stepOf T k, ?_⟩
      conv_lhs => rw [decode T hk, h]
      rfl
    · right
      refine ⟨stepOf T k, h2, ?_⟩
      conv_lhs => rw [decode T hk, h1]
      rfl
  · rintro (⟨t, rfl⟩ | ⟨t, ht, rfl⟩)
    · exact ⟨two_le_fIdx T t, Or.inl (posOf_fIdx T t)⟩
    · exact ⟨two_le_bIdx T t, Or.inr ⟨posOf_bIdx T t, by rw [stepOf_bIdx]; exact ht⟩⟩

lemma tTr_fIdx (t : ℕ) : tTr T (fIdx T t) = false := by
  unfold tTr
  rw [posOf_fIdx]
  simp only [decide_eq_false_iff_not, not_and]
  intro _ h
  omega

lemma tTr_bIdx {t : ℕ} (ht : t < T) : tTr T (bIdx T t) = true := by
  unfold tTr
  rw [posOf_bIdx, stepOf_bIdx]
  simp [two_le_bIdx T t, ht]

lemma tMat_fIdx (t : ℕ) : tMat T (fIdx T t) = 0 := by
  unfold tMat; rw [if_pos ((isW_iff T).2 (Or.inl ⟨t, rfl⟩))]
lemma tMat_bIdx {t : ℕ} (ht : t < T) : tMat T (bIdx T t) = 0 := by
  unfold tMat; rw [if_pos ((isW_iff T).2 (Or.inr ⟨t, ht, rfl⟩))]

lemma tMat_ne_zero {k : ℕ} (hk : k < tK T) (h : ¬ isW T k) : tMat T k ≠ 0 := by
  unfold tMat; rw [if_neg h]
  intro h0
  have := congrArg Fin.val h0
  simp at this
  omega

lemma tMat_inj {k k' : ℕ} (hk : k < tK T) (hk' : k' < tK T) (h : ¬ isW T k) (h' : ¬ isW T k')
    (he : tMat T k = tMat T k') : k = k' := by
  unfold tMat at he; rw [if_neg h, if_neg h'] at he
  have := congrArg Fin.val he
  simp only at this
  omega

end Idx

/-! ### The row functions read few G-vars -/

section RowFns

variable {act dact dl : ℝ → ℝ} {η : ℝ} {T : ℕ}

lemma h1F_succ (u m : ℕ → ℝ) (t : ℕ) :
    h1F act dact η T u m (t + 1) = h1F act dact η T u m t
      - η * (u (bIdx T t) - η * ∑ r : Fin t, m (qIdx T r t) * act (h1F act dact η T u m r))
        * dact (h1F act dact η T u m t) := by
  rw [h1F]

lemma h1F_zero (u m : ℕ → ℝ) : h1F act dact η T u m 0 = u 0 := by rw [h1F]

lemma h2F_eq (u m : ℕ → ℝ) (t : ℕ) :
    h2F act dact dl η T u m t = u (fIdx T t)
      - η * ∑ r : Fin t, m (pIdx T r t) * d2F act dact dl η T u m r := by
  rw [h2F]
  rfl

/-- h1_r for r ≤ s reads the G-vars below bIdx s only. -/
lemma h1F_congr (u u' m : ℕ → ℝ) (s : ℕ) (h : ∀ i, i < bIdx T s → u i = u' i) :
    ∀ r ≤ s, h1F act dact η T u m r = h1F act dact η T u' m r := by
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
  intro hr
  cases r with
  | zero => rw [h1F_zero, h1F_zero]; exact h 0 (zero_lt_bIdx T s)
  | succ r =>
      have hsum : (∑ q : Fin r, m (qIdx T q r) * act (h1F act dact η T u m q))
          = ∑ q : Fin r, m (qIdx T q r) * act (h1F act dact η T u' m q) :=
        Finset.sum_congr rfl fun q _ => by
          rw [ih q (Nat.lt_succ_of_lt q.isLt) (q.isLt.le.trans (Nat.le_of_succ_le hr))]
      rw [h1F_succ, h1F_succ, ih r (Nat.lt_succ_self r) (Nat.le_of_succ_le hr),
        h (bIdx T r) (bIdx_lt_bIdx T (Nat.lt_of_succ_le hr)), hsum]

/-- Shifting the G-var of the transposed use at step s shifts h1_(s+1) by −η δ act'(h1_s). -/
lemma h1F_shift (u u' m : ℕ → ℝ) (s : ℕ) (δ : ℝ) (h : ∀ i, i < bIdx T s → u i = u' i)
    (hj : u' (bIdx T s) = u (bIdx T s) + δ) :
    h1F act dact η T u' m (s + 1) = h1F act dact η T u m (s + 1) - η * δ * dact (h1F act dact η T u m s) := by
  rw [h1F_succ, h1F_succ, hj, ← h1F_congr u u' m s h s le_rfl]
  have hsum : (∑ r : Fin s, m (qIdx T r s) * act (h1F act dact η T u' m r))
      = ∑ r : Fin s, m (qIdx T r s) * act (h1F act dact η T u m r) :=
    Finset.sum_congr rfl fun r _ => by rw [← h1F_congr u u' m s h r r.isLt.le]
  rw [hsum]
  ring

/-- h2_r for r < s reads the G-vars below fIdx s only. -/
lemma h2F_congr (u u' m : ℕ → ℝ) (s : ℕ) (h : ∀ i, i < fIdx T s → u i = u' i) :
    ∀ r < s, h2F act dact dl η T u m r = h2F act dact dl η T u' m r := by
  intro r
  induction r using Nat.strong_induction_on with
  | _ r ih =>
  intro hr
  have hsum : (∑ q : Fin r, m (pIdx T q r) * d2F act dact dl η T u m q)
      = ∑ q : Fin r, m (pIdx T q r) * d2F act dact dl η T u' m q := by
    refine Finset.sum_congr rfl fun q _ => ?_
    unfold d2F vF
    have hin : (∑ s : Fin q, dl (m (outIdx T s)) * act (h2F act dact dl η T u m s))
        = ∑ s : Fin q, dl (m (outIdx T s)) * act (h2F act dact dl η T u' m s) :=
      Finset.sum_congr rfl fun s' _ => by
        rw [ih s' (s'.isLt.trans q.isLt) ((s'.isLt.trans q.isLt).trans hr)]
    rw [ih q q.isLt (q.isLt.trans hr), hin, h 1 (one_lt_fIdx T s)]
  rw [h2F_eq, h2F_eq, hsum, h (fIdx T r) (fIdx_lt_fIdx T hr)]

/-- v_r for r ≤ s reads the G-vars below fIdx s only. -/
lemma vF_congr (u u' m : ℕ → ℝ) (s : ℕ) (h : ∀ i, i < fIdx T s → u i = u' i) :
    ∀ r ≤ s, vF act dact dl η T u m r = vF act dact dl η T u' m r := by
  intro r hr
  unfold vF
  have hin : (∑ q : Fin r, dl (m (outIdx T q)) * act (h2F act dact dl η T u m q))
      = ∑ q : Fin r, dl (m (outIdx T q)) * act (h2F act dact dl η T u' m q) :=
    Finset.sum_congr rfl fun q _ => by rw [h2F_congr u u' m s h q (lt_of_lt_of_le q.isLt hr)]
  rw [hin, h 1 (one_lt_fIdx T s)]

lemma d2F_congr (u u' m : ℕ → ℝ) (s : ℕ) (h : ∀ i, i < fIdx T s → u i = u' i) :
    ∀ r < s, d2F act dact dl η T u m r = d2F act dact dl η T u' m r := by
  intro r hr
  unfold d2F
  rw [h2F_congr u u' m s h r hr, vF_congr u u' m s h r hr.le]

/-- Shifting the G-var of the forward use at step s shifts h2_s by δ. -/
lemma h2F_shift (u u' m : ℕ → ℝ) (s : ℕ) (δ : ℝ) (h : ∀ i, i < fIdx T s → u i = u' i)
    (hj : u' (fIdx T s) = u (fIdx T s) + δ) :
    h2F act dact dl η T u' m s = h2F act dact dl η T u m s + δ := by
  rw [h2F_eq, h2F_eq, hj]
  have hsum : (∑ r : Fin s, m (pIdx T r s) * d2F act dact dl η T u' m r)
      = ∑ r : Fin s, m (pIdx T r s) * d2F act dact dl η T u m r :=
    Finset.sum_congr rfl fun r _ => by rw [d2F_congr u u' m s h r r.isLt]
  rw [hsum]
  ring

end RowFns

/-! ### Joint pseudo-Lipschitz regularity -/

section PL

variable {act dact dl : ℝ → ℝ} {η : ℝ} {T : ℕ}

lemma plx_sum {m s : ℕ} (f : Fin s → (Fin m → ℝ) → ℝ) (h : ∀ r, Plx (f r)) : Plx fun v => ∑ r, f r v :=
  LocPL.finset_sum (F := fun r _ v => f r v) _ fun r _ => h r

variable (ha : Lip act) (hd : Lip dact) (hl : Lip dl)
include ha hd

lemma plx_h1F {a : ℕ} : ∀ t, Plx fun v : Fin (a + a) → ℝ =>
    h1F act dact η T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero =>
      simp only [h1F_zero]
      exact plx_eg_right 0
  | succ t =>
      simp only [h1F_succ]
      have hsum := plx_sum (fun (r : Fin t) (v : Fin (a + a) → ℝ) =>
          eg (fun b : Fin a => v (Fin.castAdd a b)) (qIdx T r t) * act (h1F act dact η T
            (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) r))
        fun r => (plx_eg_left _).mul ((ih r (Nat.lt_succ_of_lt r.isLt)).comp ha)
      exact (ih t (Nat.lt_succ_self t)).sub (((plx_const η).mul ((plx_eg_right _).sub
        ((plx_const η).mul hsum))).mul ((ih t (Nat.lt_succ_self t)).comp hd))

include hl in
lemma plx_h2F {a : ℕ} : ∀ t, Plx fun v : Fin (a + a) → ℝ =>
    h2F act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have he : (fun v : Fin (a + a) → ℝ =>
      h2F act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t)
      = fun v => (eg fun c : Fin a => v (Fin.natAdd a c)) (fIdx T t) - η * ∑ r : Fin t,
          (eg fun b : Fin a => v (Fin.castAdd a b)) (pIdx T r t)
            * (dl ((eg fun b : Fin a => v (Fin.castAdd a b)) (outIdx T r))
              * ((eg fun c : Fin a => v (Fin.natAdd a c)) 1 - η * ∑ s : Fin r,
                  dl ((eg fun b : Fin a => v (Fin.castAdd a b)) (outIdx T s))
                    * act (h2F act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c))
                      (eg fun b : Fin a => v (Fin.castAdd a b)) s))
              * dact (h2F act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c))
                (eg fun b : Fin a => v (Fin.castAdd a b)) r)) :=
    funext fun v => by rw [h2F]
  rw [he]
  exact (plx_eg_right _).sub ((plx_const η).mul (plx_sum _ fun r => (plx_eg_left _).mul
    ((((plx_eg_left _).comp hl).mul ((plx_eg_right 1).sub ((plx_const η).mul (plx_sum _ fun s =>
      ((plx_eg_left _).comp hl).mul ((ih s (s.isLt.trans r.isLt)).comp ha))))).mul ((ih r r.isLt).comp hd))))

include hl in
lemma plx_vF {a : ℕ} (t : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    vF act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  unfold vF
  exact (plx_eg_right 1).sub ((plx_const η).mul (plx_sum _ fun s =>
    ((plx_eg_left _).comp hl).mul ((plx_h2F ha hd hl s).comp ha)))

include hl in
lemma plx_d2F {a : ℕ} (t : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    d2F act dact dl η T (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  unfold d2F
  exact (((plx_eg_left _).comp hl).mul (plx_vF ha hd hl t)).mul ((plx_h2F ha hd hl t).comp hd)

include hl

lemma jointPL_tPhi : JointPL (tPhi act dact dl η T) := by
  intro a
  apply Plx.pl
  unfold tPhi
  by_cases h1 : 2 ≤ a ∧ posOf T a = T
  · simp only [if_pos h1]
    exact (plx_h1F ha hd _).comp ha
  · by_cases h2 : 2 ≤ a ∧ posOf T a = 2 * T + 2 ∧ stepOf T a < T
    · simp only [if_neg h1, if_pos h2]
      exact plx_d2F ha hd hl _
    · simp only [if_neg h1, if_neg h2]
      exact plx_const 1

lemma jointPL_tPsi : JointPL (tPsi act dact dl η T) := by
  intro a
  apply Plx.pl
  unfold tPsi
  by_cases h1 : 2 ≤ a ∧ posOf T a < T ∧ posOf T a < stepOf T a
  · simp only [if_pos h1]
    exact ((plx_h1F ha hd _).comp ha).mul ((plx_h1F ha hd _).comp ha)
  · by_cases h2 : 2 ≤ a ∧ posOf T a = T + 1
    · simp only [if_neg h1, if_pos h2]
      exact (plx_vF ha hd hl _).mul ((plx_h2F ha hd hl _).comp ha)
    · by_cases h3 : 2 ≤ a ∧ T + 2 ≤ posOf T a ∧ posOf T a < 2 * T + 2 ∧ posOf T a - (T + 2) < stepOf T a
      · simp only [if_neg h1, if_neg h2, if_pos h3]
        exact (plx_d2F ha hd hl _).mul (plx_d2F ha hd hl _)
      · simp only [if_neg h1, if_neg h2, if_neg h3]
        exact plx_const 0

end PL

/-! ### Rows, inputs and first uses at a stage -/

section Stage

variable (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ)

/-- The limit parameters at stage u. -/
abbrev tTh (u : ℕ) : ParG u :=
  thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) u

/-- The pivot of instruction u is nonzero. -/
abbrev tPiv (u : ℕ) : Prop :=
  cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) u
    (tTh act dact dl η T u)) u u ≠ 0

/-- The G-var row at stage u, by index. -/
abbrev tRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ :=
  eg fun c : Fin u => zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) u (tTh act dact dl η T u) ξ c

/-- The stored limit moments at stage u, by index. -/
abbrev tMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => pg (tTh act dact dl η T u) 4 b b

lemma t_inp (u : ℕ) (ξ : Fin u → ℝ) :
    inpM (fun _ => 1) (tPhi act dact dl η T) (tTh act dact dl η T u) u u
        (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) u (tTh act dact dl η T u) ξ)
      = tPhi act dact dl η T u (fun b : Fin u => pg (tTh act dact dl η T u) 4 b b)
          (fun c => zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) u (tTh act dact dl η T u) ξ c) := by
  unfold inpM
  rw [dif_pos le_rfl, one_mul]
  rfl

lemma tPhi_fIdx (t : ℕ) (m u : Fin (fIdx T t) → ℝ) :
    tPhi act dact dl η T (fIdx T t) m u = act (h1F act dact η T (eg u) (eg m) t) := by
  unfold tPhi
  rw [if_pos ⟨two_le_fIdx T t, posOf_fIdx T t⟩, stepOf_fIdx]

lemma tPhi_bIdx {t : ℕ} (ht : t < T) (m u : Fin (bIdx T t) → ℝ) :
    tPhi act dact dl η T (bIdx T t) m u = d2F act dact dl η T (eg u) (eg m) t := by
  unfold tPhi
  rw [if_neg (by rw [posOf_bIdx]; omega), if_pos ⟨two_le_bIdx T t, posOf_bIdx T t, by rw [stepOf_bIdx]; exact ht⟩,
    stepOf_bIdx]

lemma tRow_update_lt {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) {i : ℕ} (hi : i < j) :
    tRow act dact dl η T u (Function.update ξ j x) i = tRow act dact dl η T u ξ i := by
  have hiu : i < u := hi.trans j.isLt
  simp only [eg, dif_pos hiu]
  exact stG_update_lt _ _ _ _ _ ξ j x ⟨i, hiu⟩ hi 0

lemma tRow_update_self {u : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ) :
    tRow act dact dl η T u (Function.update ξ j x) j
      = tRow act dact dl η T u ξ j + pg (tTh act dact dl η T u) 0 j j * (x - ξ j) := by
  simp only [eg, dif_pos j.isLt]
  exact zG_update_self _ _ _ _ _ ξ j x

lemma tK_ge : 2 + (2 * T + 3) ≤ tK T := by
  unfold tK bsz
  have : 2 * T + 3 ≤ (2 * T + 3) * (T + 1) := Nat.le_mul_of_pos_right _ (by omega)
  omega

lemma tMat_zero : tMat T 0 = ⟨1, by have := tK_ge T; omega⟩ := by
  unfold tMat
  rw [if_neg (fun h => by have := h.1; omega)]
  ext
  simp only
  have := tK_ge T
  omega

lemma tMat_one : tMat T 1 = ⟨2, by have := tK_ge T; omega⟩ := by
  unfold tMat
  rw [if_neg (fun h => by have := h.1; omega)]
  ext
  simp only
  have := tK_ge T
  omega

lemma tPhi_lt_two {k : ℕ} (hk : k < 2) (m u : Fin k → ℝ) : tPhi act dact dl η T k m u = 1 := by
  unfold tPhi
  rw [if_neg (fun h => by omega), if_neg (fun h => by omega)]

lemma gramG_t_one {k : ℕ} (hk : k < 2) :
    gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) k (tTh act dact dl η T k) k k = 1 := by
  unfold gramG inpM
  simp only [dif_pos le_rfl, tPhi_lt_two act dact dl η T hk, mul_one]
  simp

lemma cls_t_first {k : ℕ} (hk : k < 2) : ∀ t < k, cls (tMat T) (tTr T) t ≠ cls (tMat T) (tTr T) k := by
  intro t ht hc
  have hm := ((cls_eq_iff (tMat T) (tTr T)).1 hc).1
  interval_cases k
  · omega
  · interval_cases t
    rw [tMat_zero, tMat_one] at hm
    exact absurd (congrArg Fin.val hm) (by simp)

/-- The first two G-vars (A 1 and C 1) are the Gaussian coordinates ξ_0, ξ_1 at every later stage. -/
lemma tRow_first {u k : ℕ} (hk : k < 2) (hu : k < u) (ξ : Fin u → ℝ) :
    tRow act dact dl η T u ξ k = ξ ⟨k, hu⟩ := by
  simp only [eg, dif_pos hu]
  have hfirst : ∀ s < k, tMat T s ≠ tMat T k := fun s hs hm =>
    cls_t_first T hk s hs ((cls_eq_iff _ _).2 ⟨hm, by
      unfold tTr; simp only [decide_eq_decide]; constructor <;> (intro h; omega)⟩)
  rw [show (⟨k, hu⟩ : Fin u) = ⟨k, Nat.succ_le_of_lt hu⟩ from rfl,
    zG_first_use (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) hfirst u (Nat.succ_le_of_lt hu),
    pivotStar_first _ _ _ _ _ hu (cls_t_first T hk), gramG_t_one act dact dl η T hk, Real.sqrt_one, one_mul]

lemma tL00 {u : ℕ} (hu : 0 < u) : pg (tTh act dact dl η T u) 0 0 0 = 1 := by
  rw [pivotStar_first _ _ _ _ _ hu (cls_t_first T (by norm_num)),
    gramG_t_one act dact dl η T (by norm_num), Real.sqrt_one]

end Stage

/-! ### Classes of the uses of W -/

section Cls

variable (T : ℕ)

lemma cls_eq_fwd {s t : ℕ} (hs : s < tK T)
    (hc : cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (fIdx T t)) : ∃ t', s = fIdx T t' := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hc
  rw [tMat_fIdx, tTr_fIdx] at *
  have hW : isW T s := by
    by_contra h
    exact tMat_ne_zero T hs h hm
  rcases (isW_iff T).1 hW with h | ⟨t', ht', rfl⟩
  · exact h
  · rw [tTr_bIdx T ht'] at htr
    exact absurd htr (by simp)

lemma cls_eq_bwd {s t : ℕ} (ht : t < T) (hs : s < tK T)
    (hc : cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (bIdx T t)) : ∃ t' < T, s = bIdx T t' := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hc
  rw [tMat_bIdx T ht, tTr_bIdx T ht] at *
  have hW : isW T s := by
    by_contra h
    exact tMat_ne_zero T hs h hm
  rcases (isW_iff T).1 hW with ⟨t', rfl⟩ | h
  · rw [tTr_fIdx] at htr
    exact absurd htr (by simp)
  · exact h

end Cls

/-! ### The pivots -/

section Piv

variable {act dact dl : ℝ → ℝ} {η : ℝ} {T : ℕ}

lemma piv_stage (hφ : JointPL (tPhi act dact dl η T)) {s u : ℕ} (hsu : s < u) :
    cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) u
        (tTh act dact dl η T u)) s s
      = cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) s
        (tTh act dact dl η T s)) s s :=
  cholRec_congr (cls (tMat T) (tTr T)) s
    (fun c d hc hd => gramGM_stage (tMat T) (tTr T) (fun _ => 1) hφ hsu.le hc hd) s

/-- The slope of the G-var of instruction j at stage u is its pivot (nonzero when the stage-j pivot is). -/
lemma slope_ne (hφ : JointPL (tPhi act dact dl η T)) {j u : ℕ} (hju : j < u) (hp : tPiv act dact dl η T j) :
    pg (tTh act dact dl η T u) 0 j j ≠ 0 := by
  rw [pg_star_chol (tMat T) (tTr T) (fun _ => 1) (tPsi act dact dl η T) hφ hju le_rfl, piv_stage hφ hju]
  exact hp

variable (hφ : JointPL (tPhi act dact dl η T)) (hη : η ≠ 0) (hinj : Function.Injective act)
  (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2) (hdl : ∀ f, dl f ≠ 0)
  (hbd : ∃ B, ∀ x, |act x| ≤ B)
include hφ hη hinj hdact hdact2 hdl hbd

/-- **Every needed pivot is nonzero**: the forward use of W at step t (t < T) and its transposed use. -/
theorem t_pivots : ∀ t < T, tPiv act dact dl η T (fIdx T t) ∧ tPiv act dact dl η T (bIdx T t) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT
  have hFK : fIdx T t < tK T := fIdx_lt_tK T htT.le
  have hBK : bIdx T t < tK T := bIdx_lt_tK T htT.le
  -- the forward use
  have hF : tPiv act dact dl η T (fIdx T t) := by
    -- the earlier forward uses and the coordinate the input depends on
    have hprev : ∀ s < fIdx T t, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (fIdx T t) →
        cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (fIdx T t)
          (tTh act dact dl η T (fIdx T t))) s s ≠ 0 := by
      intro s hs hc
      obtain ⟨t', rfl⟩ := cls_eq_fwd T (hs.trans hFK) hc
      have ht' : t' < t := by
        by_contra h
        exact absurd hs (not_lt.2 (by
          rcases (not_lt.1 h).lt_or_eq with h | h
          · exact (fIdx_lt_fIdx T h).le
          · rw [h]))
      rw [piv_stage hφ hs]
      exact (ih t' ht' (ht'.trans htT)).1
    cases t with
    | zero =>
        refine pivot_ne_of_dep (tMat T) (tTr T) (fun _ => 1) (tPsi act dact dl η T) hφ hFK
          (show 0 < fIdx T 0 by unfold fIdx; omega) hprev
          (fun s hs hc => absurd hs (by
            obtain ⟨t', rfl⟩ := cls_eq_fwd T (hs.trans hFK) hc
            unfold fIdx
            omega)) ⟨fun _ => 0, 1, ?_⟩
        rw [t_inp, t_inp, tPhi_fIdx, tPhi_fIdx, h1F_zero, h1F_zero]
        intro h
        have h2 := hinj h
        have h3 := tRow_update_self act dact dl η T (fun _ => (0 : ℝ)) ⟨0, show 0 < fIdx T 0 by unfold fIdx; omega⟩ 1
        rw [tL00 act dact dl η T (show 0 < fIdx T 0 by unfold fIdx; omega)] at h3
        simp only at h3
        have : tRow act dact dl η T (fIdx T 0) (Function.update (fun _ => (0 : ℝ))
            ⟨0, show 0 < fIdx T 0 by unfold fIdx; omega⟩ 1) 0
            = tRow act dact dl η T (fIdx T 0) (fun _ => 0) 0 := h2
        rw [h3] at this
        norm_num at this
    | succ t' =>
        have hj : bIdx T t' < fIdx T (t' + 1) := bIdx_lt_fIdx_succ T t'
        have hBp : tPiv act dact dl η T (bIdx T t') := (ih t' (Nat.lt_succ_self t') ((Nat.lt_succ_self t').trans htT)).2
        refine pivot_ne_of_dep (tMat T) (tTr T) (fun _ => 1) (tPsi act dact dl η T) hφ hFK hj hprev
          (fun s hs hc => by
            obtain ⟨t'', rfl⟩ := cls_eq_fwd T (hs.trans hFK) hc
            have : t'' < t' + 1 := by
              by_contra h
              exact absurd hs (not_lt.2 (by
                rcases (not_lt.1 h).lt_or_eq with h | h
                · exact (fIdx_lt_fIdx T h).le
                · rw [h]))
            exact fIdx_lt_bIdx_of_le T (Nat.lt_succ_iff.1 this)) ⟨fun _ => 0, 1, ?_⟩
        rw [t_inp, t_inp, tPhi_fIdx, tPhi_fIdx]
        set L := pg (tTh act dact dl η T (fIdx T (t' + 1))) 0 (bIdx T t') (bIdx T t') with hL
        have hLne : L ≠ 0 := slope_ne hφ hj hBp
        have hsh := h1F_shift (act := act) (dact := dact) (η := η) (T := T)
          (tRow act dact dl η T (fIdx T (t' + 1)) (fun _ => 0))
          (tRow act dact dl η T (fIdx T (t' + 1)) (Function.update (fun _ => (0 : ℝ)) ⟨bIdx T t', hj⟩ 1))
          (tMom act dact dl η T (fIdx T (t' + 1))) t' (L * (1 - 0))
          (fun i hi => (tRow_update_lt act dact dl η T (fun _ => (0 : ℝ)) ⟨bIdx T t', hj⟩ 1 hi).symm)
          (tRow_update_self act dact dl η T (fun _ => (0 : ℝ)) ⟨bIdx T t', hj⟩ 1)
        intro h
        have h2 := hinj h
        change h1F act dact η T (tRow act dact dl η T (fIdx T (t' + 1))
            (Function.update (fun _ => (0 : ℝ)) ⟨bIdx T t', hj⟩ 1)) (tMom act dact dl η T (fIdx T (t' + 1))) (t' + 1)
          = h1F act dact η T (tRow act dact dl η T (fIdx T (t' + 1)) (fun _ => 0))
            (tMom act dact dl η T (fIdx T (t' + 1))) (t' + 1) at h2
        rw [hsh] at h2
        have : η * (L * (1 - 0)) * dact (h1F act dact η T (tRow act dact dl η T (fIdx T (t' + 1)) (fun _ => 0))
            (tMom act dact dl η T (fIdx T (t' + 1))) t') = 0 := by linarith
        rw [sub_zero, mul_one] at this
        exact mul_ne_zero (mul_ne_zero hη hLne) (hdact _) this
  refine ⟨hF, ?_⟩
  -- the transposed use
  have hj : fIdx T t < bIdx T t := fIdx_lt_bIdx T t
  have hprev : ∀ s < bIdx T t, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (bIdx T t) →
      cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (bIdx T t)
        (tTh act dact dl η T (bIdx T t))) s s ≠ 0 := by
    intro s hs hc
    obtain ⟨t', ht'T, rfl⟩ := cls_eq_bwd T htT (hs.trans hBK) hc
    have ht' : t' < t := by
      by_contra h
      exact absurd hs (not_lt.2 (by
        rcases (not_lt.1 h).lt_or_eq with h | h
        · exact (bIdx_lt_bIdx T h).le
        · rw [h]))
    rw [piv_stage hφ hs]
    exact (ih t' ht' ht'T).2
  have hjs : ∀ s < bIdx T t, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (bIdx T t) → s < fIdx T t := by
    intro s hs hc
    obtain ⟨t', ht'T, rfl⟩ := cls_eq_bwd T htT (hs.trans hBK) hc
    have ht' : t' < t := by
      by_contra h
      exact absurd hs (not_lt.2 (by
        rcases (not_lt.1 h).lt_or_eq with h | h
        · exact (bIdx_lt_bIdx T h).le
        · rw [h]))
    exact bIdx_lt_fIdx T ht'
  -- a base row with ξ_1 = R large (so v_t ≠ 0: act is bounded), and a value of ξ_j that moves act'(h2_t)
  obtain ⟨B, hB⟩ := hbd
  set u := bIdx T t with hu
  set mo := tMom act dact dl η T u with hmo
  set R : ℝ := 1 + |η| * ∑ s : Fin t, |dl (mo (outIdx T s))| * B with hR
  set ξ0 : Fin u → ℝ := fun i => if (i : ℕ) = 1 then R else 0 with hξ0
  set L := pg (tTh act dact dl η T u) 0 (fIdx T t) (fIdx T t) with hL
  have hLne : L ≠ 0 := slope_ne hφ hj hF
  set a := h2F act dact dl η T (tRow act dact dl η T u ξ0) mo t with ha
  obtain ⟨y1, y2, hy⟩ := hdact2
  obtain ⟨y, hya⟩ : ∃ y, dact y ≠ dact a := by
    by_cases h1 : dact y1 = dact a
    · exact ⟨y2, fun h2 => hy (h1.trans h2.symm)⟩
    · exact ⟨y1, h1⟩
  have hone : tRow act dact dl η T u ξ0 1 = R := by
    rw [tRow_first act dact dl η T (by norm_num) (show 1 < u by rw [hu]; unfold bIdx; omega)]
    simp [hξ0]
  have hv0 : vF act dact dl η T (tRow act dact dl η T u ξ0) mo t ≠ 0 := by
    unfold vF
    rw [hone]
    have hb : |η * ∑ s : Fin t, dl (mo (outIdx T s)) * act (h2F act dact dl η T (tRow act dact dl η T u ξ0) mo s)|
        ≤ |η| * ∑ s : Fin t, |dl (mo (outIdx T s))| * B := by
      rw [abs_mul]
      refine mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans
        (Finset.sum_le_sum fun s _ => ?_)) (abs_nonneg η)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)
    have := (abs_le.1 hb).2
    intro h0
    rw [hR] at h0
    linarith
  refine pivot_ne_of_dep (tMat T) (tTr T) (fun _ => 1) (tPsi act dact dl η T) hφ hBK hj hprev hjs
    ⟨ξ0, ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L, ?_⟩
  rw [t_inp, t_inp, tPhi_bIdx act dact dl η T htT, tPhi_bIdx act dact dl η T htT]
  have hagree : ∀ i, i < fIdx T t → tRow act dact dl η T u ξ0 i
      = tRow act dact dl η T u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L)) i :=
    fun i hi => (tRow_update_lt act dact dl η T ξ0 ⟨fIdx T t, hj⟩ _ hi).symm
  have hsh := h2F_shift (act := act) (dact := dact) (dl := dl) (η := η) (T := T)
    (tRow act dact dl η T u ξ0)
    (tRow act dact dl η T u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L)))
    mo t (L * (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L - ξ0 ⟨fIdx T t, hj⟩)) hagree
    (tRow_update_self act dact dl η T ξ0 ⟨fIdx T t, hj⟩ _)
  have hval : h2F act dact dl η T
      (tRow act dact dl η T u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L))) mo t = y := by
    rw [hsh, ← ha]
    field_simp
    ring
  have hvsame : vF act dact dl η T
      (tRow act dact dl η T u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L))) mo t
      = vF act dact dl η T (tRow act dact dl η T u ξ0) mo t :=
    (vF_congr _ _ mo t hagree t le_rfl).symm
  change dl (mo (outIdx T t))
      * vF act dact dl η T
        (tRow act dact dl η T u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L))) mo t
      * dact (h2F act dact dl η T
        (tRow act dact dl η T u (Function.update ξ0 ⟨fIdx T t, hj⟩ (ξ0 ⟨fIdx T t, hj⟩ + (y - a) / L))) mo t)
    ≠ dl (mo (outIdx T t)) * vF act dact dl η T (tRow act dact dl η T u ξ0) mo t
      * dact (h2F act dact dl η T (tRow act dact dl η T u ξ0) mo t)
  rw [hval, hvsame, ← ha]
  intro h
  exact hya (mul_left_cancel₀ (mul_ne_zero (hdl _) hv0) h)

end Piv

/-! ### Nondegeneracy and the limit of T SGD steps -/

section Limit

variable {act dact dl : ℝ → ℝ} (η : ℝ) (T : ℕ)

lemma tK_le_fIdx {t : ℕ} (h : T < t) : tK T ≤ fIdx T t := by
  have := Nat.mul_le_mul_left (bsz T) (show T + 1 ≤ t from h)
  unfold tK fIdx
  omega

variable {η T}

theorem mlpT_nonDegenerate (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hη : η ≠ 0)
    (hinj : Function.Injective act) (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2)
    (hdl : ∀ f, dl f ≠ 0) (hbd : ∃ B, ∀ x, |act x| ≤ B) :
    NonDegenerateG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) := by
  have hφ := jointPL_tPhi (η := η) (T := T) ha hd hl
  have hpiv := t_pivots hφ hη hinj hdact hdact2 hdl hbd
  intro u j huj hj hm
  have hu : u < tK T := huj.trans hj
  by_cases hWu : isW T u
  · rcases (isW_iff T).1 hWu with ⟨t, rfl⟩ | ⟨t, ht, rfl⟩
    · have htT : t < T := by
        by_contra hT
        have hWj : isW T j := by
          by_contra h
          rw [tMat_fIdx] at hm
          exact tMat_ne_zero T hj h hm.symm
        rcases (isW_iff T).1 hWj with ⟨t2, rfl⟩ | ⟨t2, ht2, rfl⟩
        · have h12 : t < t2 := by
            by_contra h
            rcases (not_lt.1 h).lt_or_eq with h | h
            · exact absurd huj (not_lt.2 (fIdx_lt_fIdx T h).le)
            · rw [h] at huj; exact lt_irrefl _ huj
          exact absurd hj (not_lt.2 (tK_le_fIdx T (lt_of_le_of_lt (not_lt.1 hT) h12)))
        · exact absurd huj (not_lt.2 (bIdx_lt_fIdx T (lt_of_lt_of_le ht2 (not_lt.1 hT))).le)
      exact (hpiv t htT).1
    · exact (hpiv t ht).2
  · exfalso
    by_cases hWj : isW T j
    · have h0 : tMat T j = 0 := by unfold tMat; rw [if_pos hWj]
      exact tMat_ne_zero T hu hWu (hm.trans h0)
    · exact absurd (tMat_inj T hu hj hWu hWj hm) huj.ne

/-- **T μP SGD steps of an MLP with an n x n hidden matrix, in the limit.** For act, act', ℓ' Lipschitz, act
    injective, act' never 0 and not constant, ℓ' never 0 and η ≠ 0 (e.g. tanh and the logistic loss), the T-step
    program is nondegenerate, so every pseudo-Lipschitz average of its G-vars and every moment (the outputs f_t,
    the inner products of the weight updates) converge in probability to their limits. -/
theorem mlpT_limit (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hη : η ≠ 0)
    (hinj : Function.Injective act) (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2)
    (hdl : ∀ f, dl f ≠ 0) (hbd : ∃ B, ∀ x, |act x| ≤ B) :
    NonDegenerateG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) ∧
    (∀ (f : (Fin (tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |(∑ i, f (gvarsT (tMat T) (tTr T)
          (xM (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)) n (tK T) Ws i)) / n
        - ∫ ξ, f (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tK T)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) (tK T)) ξ)
          ∂(stdPi (tK T))|}) atTop (𝓝 0)) ∧
    (∀ b ≤ tK T, ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |momF (tPsi act dact dl η T)
        (gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)) n (tK T) Ws) b
        - ∫ ξ, tPsi act dact dl η T b
            (fun c : Fin b => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
              (tPsi act dact dl η T) (tK T) b) 4 c c)
            (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) b
              (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) b) ξ)
          ∂(stdPi b)|}) atTop (𝓝 0)) := by
  have hφ := jointPL_tPhi (η := η) (T := T) ha hd hl
  have hψ := jointPL_tPsi (η := η) (T := T) ha hd hl
  have hND := mlpT_nonDegenerate (T := T) ha hd hl hη hinj hdact hdact2 hdl hbd
  exact ⟨hND, netsorGenM_master (tMat T) (tTr T) (fun _ => 1) hφ hψ (tK T) hND,
    fun b hb => netsorGenM_moments (tMat T) (tTr T) (fun _ => 1) hφ hψ (tK T) hND hb⟩

end Limit

/-- tanh and the logistic loss satisfy the extra hypotheses of `mlpT_limit` (with `tanh_logistic_hyps`). -/
theorem tanh_logistic_T_hyps :
    Function.Injective Real.tanh ∧ (∀ x, 1 - Real.tanh x ^ 2 ≠ 0) ∧
    (∃ y1 y2, 1 - Real.tanh y1 ^ 2 ≠ 1 - Real.tanh y2 ^ 2) ∧ (∀ f, dlogistic f ≠ 0) ∧
    (∃ B, ∀ x, |Real.tanh x| ≤ B) := by
  refine ⟨Real.tanh_injective, fun x => ?_, ⟨0, 1, ?_⟩, fun f => ?_, ⟨1, fun x => (Real.abs_tanh_lt_one x).le⟩⟩
  · have := Real.abs_tanh_lt_one x
    have h2 : Real.tanh x ^ 2 < 1 := by nlinarith [abs_nonneg (Real.tanh x), sq_abs (Real.tanh x)]
    linarith
  · obtain ⟨x, hx⟩ := tanh_ne_zero_somewhere
    rw [Real.tanh_zero]
    intro h
    have h1 : Real.tanh 1 ≠ 0 := fun h0 => one_ne_zero (Real.tanh_injective (h0.trans Real.tanh_zero.symm))
    have : Real.tanh 1 ^ 2 = 0 := by linarith
    exact h1 (pow_eq_zero_iff (two_ne_zero) |>.1 this)
  · unfold dlogistic
    have : 0 < 1 + Real.exp f := by positivity
    exact neg_ne_zero.2 (inv_ne_zero this.ne')

end TensorEngine.Programs.GenX
