/- `scaling_reading`: the proof of a claim's exponent reading that is power arithmetic over positive bases. -/
import TensorEngine.Proofs.Common

namespace TensorEngine

/-- Closes an exponent reading: merges the real powers of each base (positivity read from the hypotheses) and
    compares the exponents with `ring`, conjunct by conjunct. -/
macro "scaling_reading" : tactic => `(tactic| (
  repeat intro _
  try simp (disch := assumption) only [rpow_sq_eq, ← Real.rpow_add, ← Real.rpow_sub]
  repeat' apply And.intro
  all_goals first | ring1 | (congr 1 <;> ring1) | (congr 2 <;> ring1)))

end TensorEngine
