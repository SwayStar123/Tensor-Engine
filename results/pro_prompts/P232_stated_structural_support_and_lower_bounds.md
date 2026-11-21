# P232 — Stated sweep, batch 3: structural support and lower bounds (non-lazy, dense support, nondegenerate reads, attained divisors)

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law; checks on the user's module are allowed, fits are not).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine (small torch CPU probes ≤ 1024 wide, ≤ 1 min, if indispensable). Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given and do not re-derive them. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (stated-assumption sweep)
Every coefficient of a release model is charged with every `Stated` its derivation lists (`tensor_engine/verification.py` on
`origin/cl-verify-status`; `results/pro_answers/verify/P153.md` explains why no per-coefficient narrowing is proved yet), so the
release models read 0 proved / 0 derived coefficients (PR #368: Llama 273, GDN 420, KDA 441, V4.1 565 stated). A name moves off
"stated" only when it is (D) derived from graph structure, (P) proved under the engine's declared laws, or (C) replaced by a
condition the engine checks on the user's module or data (`tensor_engine/validate.py`, `assumptions.CHECKS`), with a negative
control on which the check refutes. Reach data: `results/sweeps/stated_rank.txt` (release coefficient reads, golden grid
sections). Per-name inventory (readers, existing checks, prior work, route guess): `results/sweeps/P201_stated_inventory.md`,
the blocks named below. P201 is an unrefereed extraction: re-check its file:line claims; the refereed reports it cites are the
givens.

## The names in this batch
- `non-lazy tensors` (2), `dense gradient support` (3) and `... beyond the sample` (5), `nondegenerate reads` (10), `attained divisors` (27),
  `symmetric activation input` (35), `attained change not cancelled` (58).
- Reach: 2, 3, 5, 10 on every release derivation and 140-165 grid sections; 27 GDN / KDA / V4.1; 35 GDN / KDA; 58 V4.1.

## Givens and prior work
- todo O13 (`docs/todo.md:152-163`): derive primitive facts from executable definitions; phase 2 shipped (`structural`, index-level
  gradient zero support, a dense-support refutation needs a liveness proof); phase 3 open (op-local probe for `backward_zero`,
  `gradient_support`, `forward_zero`, `constants`, `changes`). O11 (fused qkv bias key slice refuted). P150 (`verify/P150.md`,
  nondegeneracy), P166 (`verify/P166.md`: minimum support NP-hard, inclusion-minimal only), `verify/nondeg.md`;
  `docs/formalization.md:803-824`; paired activation lower bounds formalised.

## Targets
1. **Soundness theorem for the abstract interpreter.** Define the abstract domain (per index slice: zero / nonzero-generic /
   unknown, plus a protected-projection summary) over each primitive's executable definition (`formal/TensorEngine/Ops/`,
   `torch_ops.py`) and prove it composes to a sound lower witness (a surviving term on every covered slice and ray) or
   returns unknown, including absorption and co-leading terms. Say which primitives' transfer functions need a proof and which
   are mechanical.
2. **Generic nonvanishing.** For the "beyond the sample" remainder of dense support: when is "nonzero at one random base draw"
   a proof of "nonzero almost surely at every width" (polynomial / analytic in the init draw, Schwartz–Zippel / identity
   theorem; which primitives break analyticity: ReLU, top-k, masks)? That would make the sampled check a proof.
3. Attained divisors (delta rule), symmetric activation input and attained change not cancelled: derive each from structure
   or give the check.

Final targets for every name in the batch:
- **Verdict per name**: DERIVABLE / PROVABLE (theorem + hypotheses the engine can certify) / CHECKABLE (the exact test on the
  user's module or data, its null, its negative control) / STAYS STATED (why, with the counterexample showing no structural
  answer exists). A partial result names the sub-case it settles (e.g. init only, one primitive family) and what the engine
  should then state for the rest.
- **Engine change** per settled name: file:line, what replaces the `Stated` (a `Decided`, a claim, a check in validate.py),
  which derivations stop listing it (count on the release renderings `results/pro_answers/P156-engine-9ca8e43e5.txt`,
  `P157-{llama,gdn,kda}-engine.txt` and on the goldens `tests/golden/derivation/`), and an executed test with a negative control.
- **Lean**: the statements worth formalising, tied to the engine computation, with the repo declarations to reuse.

