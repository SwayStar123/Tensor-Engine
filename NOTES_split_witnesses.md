# Batch: nondegenerate witnesses for the split theorems (task 107 goal 2)

Repo: Tensor Engine (read CLAUDE.md; its rules bind). Git worktree on D:. Do NOT commit, and do NOT run lake or any
Lean/Python build or test: the lead builds your file and sends you the errors. Write carefully against the Mathlib in
`formal/.lake/packages/mathlib` (grep it for exact lemma names; do not guess).

## Goal
Append to `formal/TensorEngine/Proofs/RuleCheck/SplitClaims.lean` (do not change anything already there) one corollary
per theorem that instantiates it on a concrete, nondegenerate family (docs/cloud_tasks.md "Statement quality bar":
not a one-point space, no zero noise, the split actually matters):

1. `splitHyp_residual_means_signs`: `splitHyp_residual_means_of_claim` with Ω N := (Fin (L N) → Bool) under the
   uniform probability measure (e.g. a local `MeasureSpace` instance from `PMF.uniformOfFintype`, or `Measure.pi` of
   the uniform measure on Bool; one small definition, reused), L N := ⌈N⌉₊, ξ N l ω := if ω l then 1 else -1 (s = 1),
   x0 constant 1, kf and mean arbitrary functions. Keep as hypotheses only what is about exponents (`SizeTheta A r
   (fun N => ⌈N⌉₊) d`, `hk2`, `hc`) and the op / context facts; discharge every probabilistic hypothesis (MemLp,
   pairwise orthogonality, mean zero, second moment) by proof.
2. `splitHyp_linear_own_signs`: `splitHyp_linear_own_of_claim` with one row (m = 1, i = 0), nn N := ⌈N⌉₊,
   Ω N := (Fin (nn N) → Bool) × (Fin (nn N) → Bool) uniform (product of the above), W N 0 j ω := sd N * sign(ω.1 j),
   z N j ω := sign(ω.2 j), c arbitrary, m4 = sd⁴ (so M = 1). Discharge every probabilistic hypothesis, including
   `IndepFun` of the row and the remainder (independence of the two product coordinates). Keep as hypotheses only the
   exponent facts (`SizeTheta`, `hs`, `hk2`, `ho`) and op / context facts.
If 2 is much harder than 1, finish 1 first and report precisely what blocks 2.

## Rules
No `sorry`, no `axiom`, no `native_decide`; never derive False from a sorry. One-line docstrings; helper lemmas only
where needed. Final message: the statements you added and anything you are unsure compiles.
