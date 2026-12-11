# assumption_calculus swarm brief (2026-12-11, master c2b094b52a, read-only)

Question: can a coefficient's stated premises be derived by construction (an effect / provenance calculus in which
every rule application carries the hypotheses of the theorem it instantiates), so under-statement is impossible and
over-statement is discharged by a uniform rule? Precedent format: `git show origin/pro-answers:results/research/primitive_calculus/RESULT.md`.

## Local rules (binding on every agent)
- Repo: D:/MyStuff/Programming/Python/AI/projects/Tensor Engine (on master). Read its CLAUDE.md first: theory-only;
  assumptions explicit; formal work verifies the engine; verified core single source (Lean compiled into the core, no
  Python twin); certified derivations; proofs replace tests; fully general, no special cases.
- The PC is fragile. Read and think only: read files, grep, `git show` / `git log` / `git grep` (other branches via
  `git show origin/<branch>:<path>`). NEVER run pytest, lean, lake, builds, derivations, or any Python that imports
  tensor_engine or torch. No `git checkout`, no commit, no edits to tracked files, never kill processes.
- Write only your own output file under results/research/assumption_calculus/.
- Label every claim QUOTED (path:line), PROVED (argued fully in your text) or CONJECTURE.
- Out of scope (sibling swarms): limit calculus, moment calculus (claims), time calculus (steps/batch/beta/eps/onset
  schedules), axis calculus. Touch those only as consumers of premises.
- Never propose generating tests. The goal is a calculus whose implementation makes classes of hand work and tests
  redundant (deleted).

## Facts already established by the lead (do not re-derive; cite and build on them)
- `Stated` (`tensor_engine/assumptions.py:222`): name, statement, consequence (claims resting on it), special_cases,
  entails ((child, claim) pairs), trained/summed/remainder/family (identity-excluded), evidence: references (claims
  that discharge it) | check (validate fn) | irreducible (user input). `Rung` (:165) = STATED/REFERENCED/CHECKABLE/IRREDUCIBLE.
  `deduplicates`/`reports` (:299-318) drop a child beside an entailing parent.
- `Claim` (`tensor_engine/claims/core.py:~462`): used_by, regime, identity_under, conditional_on, discharges, entails;
  `Claim.premises` (:520) = regime + identity_under closed under entails. `Claim.exponent` logs every read in contextvars
  `_USED` / `_READS` / `_REGIMES` (`claims_used`, `regimes_read`, core.py:26-270).
- Direction of the claim->premise link is inverted: premises name the claims resting on them (`Stated.consequence`);
  `tensor_engine/claims/rests.py` reads them statically into `formal/TensorEngine/Generated/Rests.lean` (`rests`,
  `restsAt` per-op family). A computed name/consequence is a gap (`rests.computed`).
- Derivation.stated / param_stated (`tensor_engine/solve.py:429-432`) are assembled by many appends across solve.py
  (e.g. 1515-1560, 2709-2800 `_premises_by_rule` premise export, 3852 `regimes.added_to`, 3886 EPS_DAMPED_ONSET,
  4011-4155, 4164 deduplication) plus primitives' `stated()` hooks.
- Certificate route: `tensor_engine/certificate.py` writes bound lines incl. `stated` and `decided`; the core checker
  `formal/TensorEngine/Core/Cert.lean` rejects a replayed row whose claims rest (per `Generated.rests` / `restsAt`) on a
  premise not stated, or decided by Python (`unstated`, Cert.lean:474-491); blocker families `familyOf` (:105),
  `cert-whatif` accepts families (:80-91); `tools/cert_whatif.py`, `tools/derivation_certificate.py`.
- Dispositions: `tools/formalization_map.py:233` `ASSUMPTION_DISPOSITIONS` (hand-audited per assumption name; tests
  require complete coverage) -> `docs/formalization_map.md`.
- Structural discharge precedent: `objectives.seed_attained` on origin/cl-p448-interval-upper (objectives.py:49):
  a premise replaced by a decided graph fact.
- Derivation goldens list each graph's stated set: tests/golden/derivation/*.txt (`stated=[...]`); the Llama-like
  one is transformer_heads_qk_glu.txt; traced llama graphs are in tests/golden/execution.txt (graph only).
