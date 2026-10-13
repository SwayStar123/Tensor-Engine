/- The part of `Proofs/RuleCheck/Lower.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import TensorEngine.Proofs.RuleCheck.ChannelGraphBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-! ### lower bounds, generically -/

theorem lower_of_val_eq {q : ℝ → ℝ} {e f : Exp} (h : Lower A r q e) (hv : val A r f = val A r e) : Lower A r q f := by
  obtain ⟨c, hc, hC⟩ := h
  exact ⟨c, hc, fun N hN => by rw [hv]; exact hC N hN⟩

theorem lower_pos {q : ℝ → ℝ} {e : Exp} (h : Lower A r q e) : ∀ N : ℝ, 1 ≤ N → 0 < q N := by
  obtain ⟨c, hc, hC⟩ := h
  intro N hN
  exact lt_of_lt_of_le (mul_pos hc (Real.rpow_pos_of_pos (by linarith) _)) (hC N hN)

theorem lower_of_le {q q' : ℝ → ℝ} {e : Exp} (h : Lower A r q' e) {c : ℝ} (hc : 0 < c)
    (hle : ∀ N : ℝ, 1 ≤ N → c * q' N ≤ q N) : Lower A r q e := by
  obtain ⟨c', hc', hC⟩ := h
  refine ⟨c * c', mul_pos hc hc', fun N hN => ?_⟩
  calc c * c' * N ^ (2 * val A r e) = c * (c' * N ^ (2 * val A r e)) := by ring
    _ ≤ c * q' N := mul_le_mul_of_nonneg_left (hC N hN) hc.le
    _ ≤ q N := hle N hN

theorem lower_mul {q1 q2 : ℝ → ℝ} {e1 e2 : Exp} (h1 : Lower A r q1 e1) (h2 : Lower A r q2 e2) :
    Lower A r (fun N => q1 N * q2 N) (e1.add e2) := by
  obtain ⟨c1, hc1, hC1⟩ := h1
  obtain ⟨c2, hc2, hC2⟩ := h2
  refine ⟨c1 * c2, mul_pos hc1 hc2, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have p1 : 0 ≤ c1 * N ^ (2 * val A r e1) := (mul_pos hc1 (Real.rpow_pos_of_pos hN0 _)).le
  have p2 : 0 ≤ c2 * N ^ (2 * val A r e2) := (mul_pos hc2 (Real.rpow_pos_of_pos hN0 _)).le
  calc c1 * c2 * N ^ (2 * val A r (e1.add e2))
      = (c1 * N ^ (2 * val A r e1)) * (c2 * N ^ (2 * val A r e2)) := by
        rw [val_add, mul_add, Real.rpow_add hN0]; ring
    _ ≤ q1 N * q2 N := mul_le_mul (hC1 N hN) (hC2 N hN) p2 (p1.trans (hC1 N hN))

/-- A size n = N^(val e), read as an amplitude (n itself, not n²): exponent e/2. -/
theorem lower_size {n : ℝ → ℝ} {e : Exp} (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r e) :
    Lower A r n (smul (1 / 2) e) :=
  ⟨1, one_pos, fun N hN => by
    rw [hn N hN, one_mul]
    apply le_of_eq
    congr 1
    simp only [val_smul]
    push_cast
    ring⟩

/-- The max of two exponents, one dominating the other on every axis, is that one. -/
theorem val_max_of_le {a b : Exp} (h : b.le a = true) : val A r (a.max b) = val A r a := by
  rw [le_true_iff] at h
  unfold val
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [get_max, max_eq_left (h x)]

/-! ### the bridge: per op, which lower claim -/

/-- The dominance a max-of-two forward rule needs to be attained, on the computed inputs `xs`: an add's first input
    dominates its second, a zero-initialised bias's input dominates its grown part (a computable check). -/
def addOK : List Exp → Bool
  | x :: y :: _ => y.le x
  | _ => true

/-! ### through the sweep -/

theorem mapM_getElem_lower (env : List ChangeVal) (qF : Nat → ℝ → ℝ)
    (henv : ∀ i (hi : i < env.length), Lower A r (qF i) env[i].1) :
    ∀ (ins : List Nat) (vs : List ChangeVal), ins.mapM (env[·]?) = some vs →
      List.Forall₂ (fun q e => Lower A r q e) (ins.map qF) (vs.map (·.1)) := by
  intro ins vs h
  exact List.forall₂_map_right_iff.mpr
    (mapM_getElem_forall₂V (fun (q : ℝ → ℝ) (v : ChangeVal) => Lower A r q v.1) env qF henv ins vs h)

end TensorEngine.Rules
