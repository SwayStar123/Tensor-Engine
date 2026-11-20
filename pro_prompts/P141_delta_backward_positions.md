# P141 — The hybrid token-embedding κ: delta-rule backward at positions 1–3

You are a research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean or training. Tiny numpy sanity checks of a formula are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces.
- The givens are refereed; take them as given. Answers are under `results/pro_answers/` and referee reports under `results/pro_answers/verify/`.

## Givens
- `deltakernel-fable.txt` + `verify/deltakernel.md`, `delta2-fable.txt` + `verify/delta2.md`, `row0-fable.txt` + `verify/row0.md`, and `kappaexact-fable.txt` + `verify/kappaexact.md`.
- The cross-architecture demos (todo R2, arm (d)) need tok.weight's κ on GDN/KDA hybrids. It is refused because the delta rule's backward at positions 1–3 (orders 2–4) is not covered. See P79/P85, `tensor_engine/primitives/delta_rule.py` and `tensor_engine/tp/`.
- The shipped head is normalize(silu(short_conv(linear))) (`experiments/models/llama.py`), which is not rotation-invariant.

## Targets
1. Derive the delta rule's Jacobian-Gram (backward) contribution at positions 1, 2 and 3 at init, for the shipped head, at the engine's ε, in the width limit: its exact form, its ε dependence, and which coordinate laws it needs.
2. A sampling-free or certified-quadrature computation of it, with its dimension and cost. If it can't be done, prove what is irreducible and give the cheapest unbiased bounded estimator.
3. What it unblocks: can arm (d)'s hybrid tok.weight κ then be computed, and which stated assumptions remain?
