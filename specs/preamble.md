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

