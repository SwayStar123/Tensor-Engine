/- The part of `Proofs/RuleCheck/Backward3.lean` with the results that evaluate the rule model (`forwardPrim`,
   `delta`, `backward`). -/
import TensorEngine.Proofs.RuleCheck.Backward2Basic
import TensorEngine.Proofs.RuleCheck.Backward3
import TensorEngine.Proofs.RuleCheck.Concat
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic
import TensorEngine.Rules.Backward

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A kind with a generated backward rule runs it. -/
theorem backward_of_gen {op : OpInfo} {rs : RuleSet} (h : Gen.backwardRules op.kind = some rs) (xs : List Exp)
    (g : Exp) (p : Option ParamScales) (f : Option Exp) (a : Assumptions) :
    backward op xs g p f a = rs.runBackward op xs g p f a := by
  simp only [backward, h, bind_pure]

theorem backward_concat {op : OpInfo} (hk : op.kind = "concat") (xs : List Exp) (g : Exp) (p : Option ParamScales)
    (f : Option Exp) (a : Assumptions) : backward op xs g p f a = Gen.concat.runBackward op xs g p f a :=
  backward_of_gen (by rw [hk]; rfl) xs g p f a

/-- Each concat part has the incoming gradient's upper exponent under the uniform count ratio in
    `CONCAT_BACKWARD_SLICE`. -/
theorem backward_concat_init_sound (op : OpInfo) (hk : op.kind = "concat") (a : Assumptions)
    (htr : a.gradientScale ≠ "training") (hslice : op.concatSliceCounts = true)
    (xs : List Exp) (g : Exp) (p : Option ParamScales) (f : Option Exp)
    (s : Effects) (out : List (Option Exp)) (s' : Effects) (h : (backward op xs g p f a).run s = .ok (out, s'))
    (qg : ℝ → ℝ) (hg : Upper A r qg g) (h0 : Nonneg qg) :
    ∀ o ∈ out, ∃ e, o = some e ∧ ∀ (qi : ℝ → ℝ) (K : ℝ), (∀ N : ℝ, 1 ≤ N → qi N ≤ K * qg N) → Upper A r qi e := by
  rw [backward_concat hk, concat_backward_init_eq op xs g p f a htr hslice] at h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  intro o ho
  obtain ⟨_, _, rfl⟩ := List.mem_map.mp ho
  exact ⟨_, rfl, fun qi K hid => upper_of_val_eq (upper_of_single hg K hid h0) (by simp)⟩

/-- `backward` of `concat`, at "training" scale: slice i is max(g, g + x_i - cat): g's slice plus the part a
    downstream grown weight adds in proportion to the forward activation cat(xs), of relative scale x_i - cat
    (claims.CONCAT_FORWARD). `hid`: q_i ≤ K (qg + qg qx_i / qcat), with a LOWER bound on the concatenation `hcatq`;
    `hconcat`, `hcat`: the model's concatenation scale. -/
theorem backward_concat_training_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "concat") (a : Assumptions)
    (htr : a.gradientScale = "training") (hslice : op.concatSliceCounts = true)
    (xs : List Exp) (g cat : Exp) (cts : List Exp)
    (hconcat : concat op (xs.map some) = pure cts) (hcat : maxList cts = some cat)
    (p : Option ParamScales) (f : Option Exp) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op xs g p f a).run s = .ok (out, s'))
    (qg qc : ℝ → ℝ) (hg : Upper A r qg g) (hcatq : Lower A r qc cat) (h0 : Nonneg qg)
    (qs : List ((ℝ → ℝ) × (ℝ → ℝ))) (K : ℝ)
    (hqs : ∀ pq ∈ xs.zip qs, Upper A r pq.2.2 pq.1 ∧ Nonneg pq.2.2 ∧
      ∀ N : ℝ, 1 ≤ N → pq.2.1 N ≤ K * (qg N + qg N * pq.2.2 N / qc N)) :
    ∀ t ∈ (out.zip (xs.zip qs)), ∃ e, t.1 = some e ∧ Upper A r t.2.2.1 e := by
  rw [backward_concat hk, concat_backward_training_eq op xs g p f a htr hslice cts cat hconcat hcat] at h
  split at h
  swap
  · cases h
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
  intro t ht
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht
  simp only [List.length_zip, List.length_map, List.length_replicate] at hi
  have hxq := hqs (xs[i]'(by omega), qs[i]'(by omega)) (by
    rw [List.mem_iff_getElem]; exact ⟨i, by simp; omega, by simp⟩)
  obtain ⟨hx, nx, hid⟩ := hxq
  refine ⟨(one.add g).max (((one.add g).add (xs[i]'(by omega))).sub cat), by simp, ?_⟩
  simp only [List.getElem_zip]
  refine upper_max2 hr (q2 := fun N => max K 0 * (fun N => qg N * (qs[i]'(by omega)).2 N / qc N) N)
    (upper_of_val_eq (upper_const_mul hg K h0) (by simp)) ?_ (fun N hN => ?_)
  · have := upper_const_mul (upper_div_lower (upper_mul hg hx h0 nx) hcatq (nonneg_mul h0 nx)) K
      (fun N hN => div_nonneg (mul_nonneg (h0 N hN) (nx N hN)) (by
        obtain ⟨c, hc, hcq⟩ := hcatq
        exact le_trans (mul_nonneg hc.le (Real.rpow_nonneg (by linarith) _)) (hcq N hN)))
    exact upper_of_val_eq this (by simp <;> ring)
  · have hqc : 0 < qc N := by
      obtain ⟨c, hc, hcq⟩ := hcatq
      exact lt_of_lt_of_le (mul_pos hc (Real.rpow_pos_of_pos (by linarith) _)) (hcq N hN)
    have := hid N hN
    have a1 := h0 N hN
    have a2 : 0 ≤ qg N * (qs[i]'(by omega)).2 N / qc N := div_nonneg (mul_nonneg (h0 N hN) (nx N hN)) hqc.le
    simp only
    nlinarith [le_max_left K 0, le_max_right K 0]

end TensorEngine.Rules
