F200-B08 | DONE | No entry shown to hide an engine bug; no entry removable; 3 stale reasons, 1 dangling todo reference, and three structural ways the lists can hide a wrong coefficient

# Audit of the tolerated-miss lists (master bbf02df)

Scope: `tests/known_misses.py` (79 entries, 16 groups), `tests/generality_known_failures.txt` (17 lines),
allowlists found by grep (`tests/primitive_hooks.json`, `tools/code_check_allow.py`, the eps "allowlist" in
`solve.size_eps`). No engine, test or doc file was changed.

## What was executed

- **Generality refusals: 17 / 17 re-run, all refuse with exactly the listed first line.** Each is a refusal before
  any coefficient is produced, so none can hide a wrong coefficient. (Conformance was skipped in my script: only the
  refusal path was exercised.)
- **Known-miss consumers: 20 test items started (`-n 4`), 18 finished in the 25 min I allowed: 13 passed, 5 xfailed,
  0 failed, 0 XPASS.** The run was cut by my timeout before pytest printed its summary, so there is no summary line
  and I cannot say which two items did not finish (candidates: `test_first_step_shared_scores` at 800 seeds,
  `test_tp_primitives::test_expand_over_growing_heads_limit`). Items: `test_known_misses.py` (4),
  `test_primitive_case_misses_are_listed`, gradient peak (2), sink attend (4), beta-half read, lineage (3), shared key
  bias, lookup growth (3), TP expand-over.
- Not executed: second moment, dropout, dual, recurrence, transformer width head, the first-step mHC pins, the
  TP hyper-residual entry, and every `primitive deviations` measurement (only the list-equals-cases check ran).
- Every todo item, findings title and code symbol the entries cite was grepped: all exist on master.

## Entries that can be removed

None found. Nothing XPASSed in what ran, and the generality lines all still refuse.

## Entries whose stated reason or record is wrong or stale

1. `sequence beta half read` / `rms attn`: measured says "not recorded (behind the strict xfail's first assert)".
   The test (`tests/test_sequence.py:424`) no longer has a first assert: it computes both keys in one set. The value
   is simply unrecorded.
2. `score row law sink attend` (1.0): owner is "docs/todo.md (cited by the xfail; no item names it)". No todo item
   names it; the entry is ownerless by its own admission. Same for `feature_reduce` W_mean / W_sum and
   `lookup growth sparse offsets` embed / pos_embed ("none"). Five entries no one is assigned to close.
3. `hyper_residual` depth grad A / W_pre / S_pre: cause "first order in copy deviation, which the bound keeps" and the
   cited finding ("mixing-only gradients are upper bounds") describe an upper bound, but the case declares the open
   side `lower` (measured **above** the engine's exponent, `hyper_residual.py:364`). The reason does not explain a
   measurement above an upper bound. Not diagnosed further.
4. Dangling: `docs/todo.md` O20 cites `tests/known_misses.py` 'unit gauge refusals'; no such group exists.

## Ways an entry could hide a wrong coefficient (not shown to, in any case)

- **Uncapped open sides.** 23 of the 25 `primitive deviations` entries have no cap (`value=None`): the miss must be
  seen once (`stale`) but may grow without bound on its open side. 15 of them record no number at all ("not
  recorded"). The exposed ones that matter most are open on `lower` (measured above the engine): the 13
  `feature_softmax` experts rows and the 3 `hyper_residual` depth gradients, the latter a release primitive (mHC).
- **Unpinned strict xfails.** `expected_miss` xfails on any miss of any size or sign. Gradient peak W_r, sink attend,
  beta-half read (2), lineage (2), dropout attention seq and the three shared-key-bias rows are tolerated at whatever
  they measure today; only the first-step mHC pins (1e-3) and the capped / offset groups would see a regression.
- **Release replica entries are not measured by the suite.** The 8 `deepseek_v41 replica width coverage` entries are
  read only by `experiments/release/replica_gate.py` (an experiment); the suite test checks parameter names only.
  They can go stale either way unnoticed, and Llama / Kimi K3 having no entries is not checked by any test (todo R9
  already says the Kimi K3 gate fails unlisted).

## Other allowlists

`primitive_hooks.json` (65 hooks, 14 dispatch files) and `code_check_allow.py` are code-shape lists, shrink-only by
test; they excuse no measurement. `solve.size_eps`'s "allowlist" is a docstring word, not a list.
