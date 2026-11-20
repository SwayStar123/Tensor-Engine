# P150 — The last 6 uncertified transformer coefficients

You are a senior engineer and research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean, derivations or training: this PC is memory-limited. Read the code, git history, `tests/file_times.json`, `tests/file_memory.json`, the goldens and the docs.
- Write the complete answer in your reply.
- Label claims **proved**, **measured from repo data** or **heuristic**.
- The answer must be directly actionable: give file:line-level changes, the exact tests that would show they are correct, and an estimate of the effect in hours or GB saved, or coefficients changed.
- Never propose loosening a test, a tolerance or a check: cut cost only by principled means (CLAUDE.md "Attack the bottleneck").

## Context
- `results/pro_answers/nondeg-fable.txt` and `verify/nondeg.md` certify 10 of the 16 open coefficients.
- Still open:
  - **SGD `mu[q_norm]`, `mu[k_norm]`:** these start at step 2, because at init the shared-gain gradient has mean 0 over a growing number of heads and is about n^-½.
  - **The four `alpha[res_attn]`, `alpha[res_mlp]`** (DeepTransformerAdam / DeepTransformerSgd): a route only. The finite-η₀ remainder and the finite-width version are open.
- Also open: the first-block restriction (orthonormal keys at block 0 only; deeper blocks have correlated keys).
- Read `docs/formalization.md` (Nondegeneracy, P0.3) and the certificate reports.

## Targets
1. Prove the step-2 lower bound for SGD q/k-norm gains, and say how the engine's onset reading should state it.
2. Certify `alpha[res_*]`: the finite-η₀ remainder and the finite-width version of the descent pairing.
3. Extend Theorems A and K from the first block to correlated keys in deeper blocks.
4. The Lean statements and route for each.
