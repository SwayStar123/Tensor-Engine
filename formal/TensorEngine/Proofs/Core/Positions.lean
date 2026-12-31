/- Soundness of the P_eff the core reads as fixed (`Trust.fixedPositions`, which `Trust.ops` puts in place of the
   wire's `positions` as `1`). Premises, not proved here: a fixed monomial's size is bounded along the ray (the meaning
   of `[]`), and the use's P_eff is a count at least one and at most its declared P_eff bound (`peffOf`: the builder's
   declaration or `Graph.positions`, stated as `declared`) times its traced prefix count (`pprefix`, the trace's).
   Under them a fixed reading bounds P_eff along the ray: exponent zero, the `1` the rules read. -/
import Mathlib.Basic.Real.Basic
import TensorEngine.Core.Trust

namespace TensorEngine.Core.Trust

open TensorEngine.Rules

theorem fixedPositions_sound {f : Protocol.Fields} (h : fixedPositions f = true) (size : Exp → ℕ → ℝ)
    (hone : ∃ K, ∀ n, 0 ≤ size [] n ∧ size [] n ≤ K) (P : ℕ → ℝ)
    (hP : ∀ peff along, Protocol.parseMono (peffOf f) = .ok peff →
      Protocol.parseMono (Protocol.str f "pprefix" "_") = .ok along → ∀ n, 1 ≤ P n ∧ P n ≤ size peff n * size along n) :
    ∃ K, ∀ n, 1 ≤ P n ∧ P n ≤ K := by
  have hm : ∀ m, (Protocol.parseMono m).toOption = some [] → Protocol.parseMono m = .ok [] := by
    intro m hm
    cases hp : Protocol.parseMono m <;> simp_all [Except.toOption]
  simp only [fixedPositions, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨K, hK⟩ := hone
  refine ⟨K * K, fun n => ⟨(hP [] [] (hm _ h.1) (hm _ h.2) n).1, ?_⟩⟩
  obtain ⟨h0, h1⟩ := hK n
  exact (hP [] [] (hm _ h.1) (hm _ h.2) n).2.trans (mul_le_mul h1 h1 h0 (h0.trans h1))

end TensorEngine.Core.Trust
