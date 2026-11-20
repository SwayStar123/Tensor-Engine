# P153 — Which assumptions does one coefficient actually rest on? A proved narrowing from the exact LP's certificates

You are a research mathematician and engineer with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean, derivations or training. Tiny numpy/sympy/fractions checks on hand-built LPs are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and algorithm, not the next increment.
- Tie it to the shipped code at file:line, and say exactly what the engine would compute and which Lean statements would certify it.

## Why this matters
The owner wants every emitted coefficient labelled proved / derived / stated / conformance-failed / undetermined. Branch `cl-verify-status` (`tensor_engine/verification.py`, `tools/formalization_map.py`, `docs/formalization.md` "Credit order") does this, but with no narrowing: every coefficient of a derivation is charged with every claim and every `Stated` assumption the whole derivation reads (`verification.charged`), because "the LP couples every row and every row reads the scales upstream". So all four release models (Llama dense / GDN / KDA, DeepSeek-V4.1) show 0 proved, 0 derived, 100% stated, and removing any one assumption moves nothing. A first attempt (commit `16d432fb0`, `cone`: a parameter rests on the ops downstream of its uses) was rejected by review as stronger than the evidence: the lexicographic desiderata couple all rows.

## The setting (read the code)
- `tensor_engine/solve.py`: exact-rational LP over scale exponents per scaling axis; desiderata (stability rows, maximal-update objectives) solved lexicographically; envelopes, couplings and case splits; `_lexicographic_max` (~:2766); solver certificates (`tensor_engine/claims/solver_certificates.py`, `coefficient_certificates.py`, generated Lean certificates under `formal/TensorEngine/`).
- Rows come from per-primitive rules (`tensor_engine/primitives/`, `rules.py`), each resting on claims (`tensor_engine/claims/`) and `Stated` assumptions (`tensor_engine/assumptions.py`; `Derivation.stated`, `param_stated`, `Rule.assumes`). An assumption typically selects a row's form or coefficient (e.g. an aligned LLN vs a CLT term), not just whether a row exists.
- Coefficients (init, multiplier, lr, eps, wd, residual factors) are read off the lexicographic optimum, then rendered (`parameterization.py`), with closed-form factors on top (`sde`, depth factors).

## Targets
1. **Semantics.** Define precisely what "coefficient c rests on assumption A" must mean for the status to be honest: e.g. c's value is unchanged under every admissible replacement of the rows A produces (its alternative forms, or the rows being merely valid inequalities), with the rest of the derivation fixed. Give the definition the engine should use, and show the naive ones (row-presence, the downstream cone, dual support alone) are unsound or vacuous, with counterexamples on small LPs.
2. **A sound, computable narrowing.** From the exact LP solution and its certificates (primal witnesses, dual multipliers per lexicographic stage, optimal-basis sensitivity / parametric ranges, case-split leaves), give an algorithm that returns for each coefficient a set of rows (hence claims and assumptions) such that c provably depends on no others under target 1's semantics. Handle: lexicographic stages (a later stage's optimum is constrained by earlier stages' optimal values), degenerate optima and ties, case splits / envelopes / min-over-run sizing, closed-form factors on top of the LP, and coefficients read in several places. Prove soundness. Say whether it is also tight (minimal), or give the gap.
3. **Cost.** Its cost relative to one derivation (V4.1 derives in ~100 s), and whether it can reuse the certificates the engine already computes.
4. **Expected effect.** From the structure of the rules and assumptions (read the goldens' `stated=[...]` lines under `tests/golden/derivation/` and the rules), which assumptions would plausibly drop out of most coefficients (e.g. assumptions that only shape rows binding for other parameters), and which are genuinely universal (e.g. gradient independence `RANDOM_BACKWARD_INDEPENDENCE`, alignment)? Estimate how far the release models' status could move.
5. **Lean.** The statement shape a certificate of "c depends only on rows R" would take (a Farkas/duality lemma per stage), naming existing Lean solver-certificate declarations to reuse.
