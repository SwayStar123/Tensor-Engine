You are implementing one group of the Tensor Engine generality audit (task 108) in this worktree. Read CLAUDE.md
("Design principles", "Theory-only engine") and docs/cloud_leads/README.md ("How the user works") first; they bind:

- Fully general, no special cases: knowledge lives only in per-primitive and per-transform rules; nothing keyed on a
  name, a role, an architecture or an optimizer. Prefer reading what existing per-primitive / per-transform
  declarations already say over adding a new hook; a hook that only one family implements is the warning sign.
- Theory first: where a fix changes what the engine derives, write the one-paragraph derivation (why the new exponent
  is right) into the finding's entry in docs/research/generality_audit_detail.md (replace "narrow"/"replacement" with
  a short "fixed:" line), and into docs/findings.md + docs/findings_log.md (newest first) if a prediction changes.
- Tests test what they claim: turn each listed strict xfail into a passing test by removing its xfail marker (keep its
  assertions; never weaken an assert, loosen a tolerance, change an input to hide a failure, or add a silent opt-out).
  Expected values come from the engine's own derivation (a control graph), never hand-written exponents. If a finding
  cannot be fixed honestly, leave its xfail and write a precise open record (what is missing, why) in
  docs/research/generality_audit.md and docs/todo.md instead of a fake fix.
- Lean code: no dead code, no duplication, no shims/aliases/back-compat (update every caller), no `;`-chained lines,
  docstrings that don't restate signatures, one-line comments. Docs entries as short as their content allows.
- No silent fallbacks: where the engine cannot decide, it refuses with a reason or states an assumption (`Stated`).
- Never regenerate tests/golden/execution.txt or tests/golden/execution_rules.json. If behaviour changes,
  regenerate the derivation golden (`python tools/behaviour_dump.py derivation --update`) and explain every changed
  line in your final notes. Regenerate other generated files when needed: `python -m tensor_engine.claims --write`,
  `python -m tensor_engine.claims.solver_certificates --write`, `python -m tensor_engine.claims.coefficient_certificates
  --write`, `python -m tests.gen_rulecheck_claims`, `python -m tensor_engine.rulelang --write`.
- Do not run lake / Lean builds. If a generated Lean file changes, list it in your notes.
- Python: C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe, env PYTHONUTF8=1. Run only the test files
  you touch plus the listed ones: `python -m pytest -q -p no:cacheprovider --basetemp=.pytest-tmp <files>` (never the
  full suite, never more than `-n 2`). Also run tests/test_behaviour_golden*.py or whichever test checks the derivation
  golden, and the staleness tests of any generator you ran (tests/test_claims*.py fast parts).
- Do not commit (the lead commits). Do not touch files outside this worktree.

Finish with a notes file NOTES_AUDIT.md at the worktree root (the lead deletes it before merging) holding: per finding,
what changed and why it is general; the derivation-golden diff explained line by line; which execution-golden lines
you expect to change and why (do not regenerate it; say "none expected" with a reason if none); the exact pytest
summary lines you ran; anything left open with the reason.


# Group 3: optimizer state and rank (findings O-1a, O-1b, O-1c, O-3, O-7, A2-2; O-2 already closed by task 77)

Read: docs/research/generality_audit.md and generality_audit_detail.md entries O-1a, O-1b, O-1c, O-3, O-7, A2-2;
tests/test_generality_audit_calculus.py (GA2-O-1a / O-1b / O-1c / O-3 xfails; GA2-O-4 belongs to task 79: leave it);
calculus.py (`second_moment_normalised` at :123, :430, :679, :1114, :2101, :2293, :2511, :2801, :3147; `TransformRuleData`;
`lag_response` at :536 and Orthogonal's at :1988), relative.py:85, update_norms.py (:401-420, :483, :579),
torch_precond.py, sde.py (:850-900), compounding.py:250, precision/range.py:170, bounds.py (:12, :42, :108-121),
assumptions.py (`Stated.rank_one_lift`), tests/test_conformance.py (`_lifts`, :189).

## O-1a / O-1b / O-1c: one flag, two meanings (fix together)
`second_moment_normalised` answers both "the executed step keeps a running second moment v (state)" and "v sets the
step's size". On a fixed-radius manifold (Sphere, including step="raw") and in normalised Relative (LAMB) the first is
true while the second is false (or, for a raw sphere, the step IS the inner's step, so both hold). Split it into two
properties declared per transform and composed by the wrappers from their parts:
- the executed state (which moments the transform tree keeps: a declaration on each leaf transform, composed by
  Chain / Relative / Manifold / Sphere wrappers by union, never by name), read by precision/range.py (stored tensors:
  the executed v must be listed: GA2-O-1a for Sphere(ADAM, raw), Sphere(ADAM), LAMB), compounding.py:250 (check
  which meaning it needs) and anything else reading the flag for "state";
- "v sets the step size" (the second-moment-normalised step), read by sde.py (MOVING_BETA_STEP_BOUND, beta2's clock,
  the hybrid memory refusal, bias correction). A raw sphere step is the inner transform's own step (Manifold
  docstring), so it inherits the inner's value: GA2-O-1b (the moving-beta bound is stated) and GA2-O-1c (hybrid Adam on
  a raw sphere schedules exactly like hybrid Adam) follow. A retracted / projected sphere step and normalised Relative
  keep false (check each with the theory: does v still set the step's size there? state the reason in one line).
Fix the false `:2641` comment the detail doc mentions (if still present). Every reader of the old flag must be moved
to the right one of the two; the old name disappears (no alias).

## O-3: lag response reads the executed filter
`Orthogonal.lag_response` filters with `self.momentum` (0.95 fixed momentum); under slow memory the executed beta1 is
the emitted one (`Orthogonal._mu`, the schedule's). Make lag_response take the executed betas (or return None when the
executed filter is not determined at that point, which the xfail accepts) and update every caller (`LAG_LIFT` readers,
rank "auto"); the generic base hook signature changes for all transforms (no per-family branch).

## A2-2: rank_one_lift derived, not a hand flag
`Stated.rank_one_lift` is a hand flag set only on update_norms' SIGN_FULL_RANK; `bounds._rank_one_lift` reads it, and
`bounds(...)` returns {} for Shampoo2 at mlp batch 1. Replace it by the derived quantity: per transform, the lift is
(the update gain at rank "one") minus (the gain at the resolved rank) along the axis (both from the transform's own
gain reading, e.g. `update_gains` with rank set), so bounds.py computes the first one-use step's lift for every
rank-reading transform (Adam / sign, Shampoo2, Muon / Orthogonal, ...) from its rule; remove the `rank_one_lift` field
and the hand flag; update tests/test_conformance.py `_lifts` to read the derived lift. Add a test that Shampoo2 at mlp
batch 1 now gets its lift bound (expected value from the derivation: compute it from the transform's gains at
rank "one" vs resolved, not a hand exponent), and that the sign/Adam case is unchanged.

## O-7: dead or duplicate code
`SignOrthogonal.execute` (update_norms.py ~:483) duplicates `Orthogonal.execute`: delete it if identical (inherit);
torch_precond.py:11 re-exports: remove and repoint importers; test-only `KINDS` / `chain_direction` and
`Chain.normalises_gradient`: delete if unused outside tests (repoint those tests to the real API) or justify keeping
in the notes. grep the whole repo (tensor_engine/, tests/, tools/, experiments/) for each before deleting.

## Acceptance
- GA2-O-1a (3 params), O-1b, O-1c, O-3 xfail markers removed, asserts unchanged, passing; GA2-O-4 stays xfail.
- Run: tests/test_generality_audit_calculus.py, tests/test_calculus*.py, tests/test_sde*.py, tests/test_bounds*.py,
  tests/test_precision*.py / range tests, tests/test_update_norms*.py, tests/test_optimizer_state*.py,
  tests/test_torch_optim*.py, tests/test_compounding*.py (whichever exist; grep for importers of each touched symbol and
  run those files too), the derivation-golden test. Do NOT run tests/test_conformance.py in full (slow): run only the
  cases that read `_lifts` (`-k` on them).
- docs: generality_audit.md moves these findings to "Closed" with a one-line reason each; docs/done.md one entry;
  findings if a schedule or range prediction changes.
