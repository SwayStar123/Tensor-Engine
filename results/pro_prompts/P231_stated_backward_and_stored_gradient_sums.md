# P231 — Stated sweep, batch 2: backward and stored-gradient sums (noncancellation, alignment, copies)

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
- `summed backward noncancellation` (rank 1), `backward alignment` (6), `use-sum noncancellation` (21) and `... beyond the sample`
  (20), `common part of copy sum at scaled_dot_product_attention_key_shared / value_shared` (33, 34), `uncorrelated copy
  gradients` (56), `coefficient-gradient independence` (57).
- Reach: 1, 6, 20, 21 on every release derivation (3 052 reads) and 110-165 grid sections; 33-34 Llama / GDN / KDA; 56-57 V4.1.

## Givens and prior work
- **Out of scope: `random backward independence` / `trained random backward independence`** — the TP Master Theorem (task 136).
  Per-use event bounds are linear in the query cap (P51 Theorem 1B, `verify/` P51 reports, `Proofs/TransposeBounds.lean:24`);
  do not re-derive or re-attempt that. Only a genuinely new route counts: e.g. a property of the **sum** that does not need
  per-vector independence (exchangeability across iid examples in the batch, a sign-flip / symmetrisation argument, a
  martingale over positions), or a check on the user's module.
- P48 (forward alignment does not imply backward overlap), P51, P60-retry (restricted independent innovations),
  `docs/todo.md:420-430`, `docs/findings.md:25-30`; `use_sum_noncancellation` check (`assumptions.py:1323`, sign-flip null).

## Targets
1. **Batch sums for free?** Prove or refute: for the batch part of a stored gradient sum (iid examples, the init weights
   shared), noncancellation of the summed Z-dot parts against the summed CLT parts follows from exchangeability / independence
   across examples given the per-example statement, with no TP input; and what the position / shared-use / depth-tied parts
   need beyond it.
2. **Backward alignment as a structural fact.** `backward alignment` says an update acts on the backward signal g as on its
   tested input, fans swapped (`claims.LINEAR_BACKWARD_ALIGNED`). Derive it per update structure (aligned / sign / flat) from
   the update's construction (dW built from (g, x) pairs), or give the structure where it fails and a check.
3. **Copies.** The copy-sum common part at a shared-K/V attention and uncorrelated copy gradients: derive the common part's
   share from the graph (number of copies, the shared op), or a check.
4. sol's batch target: an init stored-gradient sum theorem for a finite ordered Gaussian program with weighted positions and
   copies, preserving a quantitative independent innovation after the sum — only if it avoids the per-use cap linearity.

Final targets for every name in the batch:
- **Verdict per name**: DERIVABLE / PROVABLE (theorem + hypotheses the engine can certify) / CHECKABLE (the exact test on the
  user's module or data, its null, its negative control) / STAYS STATED (why, with the counterexample showing no structural
  answer exists). A partial result names the sub-case it settles (e.g. init only, one primitive family) and what the engine
  should then state for the rest.
- **Engine change** per settled name: file:line, what replaces the `Stated` (a `Decided`, a claim, a check in validate.py),
  which derivations stop listing it (count on the release renderings `results/pro_answers/P156-engine-9ca8e43e5.txt`,
  `P157-{llama,gdn,kda}-engine.txt` and on the goldens `tests/golden/derivation/`), and an executed test with a negative control.
- **Lean**: the statements worth formalising, tied to the engine computation, with the repo declarations to reuse.

