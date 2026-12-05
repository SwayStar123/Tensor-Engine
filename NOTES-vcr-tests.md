# Verified-core reads test notes

- The rewritten read tests found no Lean/Python disagreement. Whole slice, concat and lag reads can now lose `some` in the unit tests because the full transfer checks the input's minimum extent; the old helper assertions ran before that check.
- On `mlp2_relu` with Adam, the fallback retains all core statements and adds `verified core unavailable` and `eps-damped onset`. Init, step and gradient scales and multiplier factors are unchanged, but the fallback loses the epsilon sizing gradients and marks the affected parameters' reads unproven.
- The only remaining references to the retired helpers in the read-analysis tooling are in `tools/core_reads_differential.py`, which intentionally calls the Python implementation loaded from the historical Git revision.
