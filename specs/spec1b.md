
# Continue group 1 (your previous run was killed by a PC crash)

Your previous run's work is committed as HEAD (d74726e9d, "WIP audit group 1"): per-tensor position counts
(tensor_engine/positions.py, `Primitive.position_count`, readers in rules.py / solve.py, pool offsets removed, Q-1 / Q-2
xfails removed, tests/test_position_counts.py). The spec you worked from is below the line. Review your own diff
first (`git show HEAD`), then fix the following and finish.

## Must fix: the counts overrode the declared P_eff
The derivation golden now changes every rule of `attention_block()` (attn_plain: sgd / adam / muon / hyperp / ngpt,
default and init_grads; e.g. W_q Adam lr seq^(1/2) -> seq, unembed grad_out 1 -> seq^(-1/2)). That model has no op that
changes the number of positions: every parameter is used at the loss's positions, so P_use / P_loss = 1 and NOTHING
may change. The cause: `positions.count` starts graph inputs at `graph.seq` and the absolute count is then read as the
noise P_eff, replacing the user-declared `Graph.positions` (P_eff: effective independent positions, default fixed; a
statement about correlation, not the number of slots). The rule must only ever use RATIOS of counts:
- coherent per-use factor: P_use / P_loss (as before);
- noise P_eff of a use: `graph.positions` (or the op's declared positions) times P_use / P_loss — the declared P_eff
  is the loss level's, and a use at r times fewer positions averages over r times fewer independent terms.
So a graph whose counts are uniform derives exactly as on master. After the fix the derivation golden must differ
from master (`git diff origin/master -- tests/golden/derivation.txt`) only in models containing a position-changing op
(pool, position_reduce, spatial pool, unfold, ...); explain every remaining changed line in NOTES_AUDIT.md, or say there
are none. Also reconsider the reordered `stated` list in that golden ('attainment step undetermined' moved): no
reordering unless it comes from a real change.

Also: the attention-sink note from your last run (sinks sum over keys, so their uses count queries) — finish its control
regression if not done. Keep all other spec rules. Write NOTES_AUDIT.md at the end. Load limit on this PC: pytest at
`-n 2` at most; run only the touched / listed test files.

---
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


# Group 1: position counts (findings Q-1, Q-2; fuzzer A2 already closed by task 77)

Read: docs/research/generality_audit.md and generality_audit_detail.md entries Q-1 and Q-2; docs/todo.md
"Per-position lineage"; tests/test_generality_audit_primitives_b.py (the two GA2-Q xfails); `rules.param_activation`'s
docstring (the gradient convention); `Graph.__init__` (`seq`, `positions`, `uses`); primitives/pool.py
(`conformance_case`: its hand offsets `before` / `pooled` are exactly this missing lineage), position_reduce.py,
score_bias.py, spatial_pool.py.

## The theory (state it in the detail doc)
Convention today: tensor gradients are the position-summed loss's (O(1) per output entry); a parameter's step gradient
is read as the mean over its uses of one use's gradient. The executed step is the gradient of the loss averaged over
the LOSS tensor's P_loss positions. For a parameter used at a tensor with P_use positions per sample:
  dL/dW = (1/P_loss) Σ_{uses} (summed-loss tensor gradient) ⊗ act = (P_use / P_loss) · mean_{uses}(...).
So the correct per-use reading carries the factor P_use / P_loss. Before a pool with block r (P_use = T,
P_loss = T/r) each upstream tensor gradient entry is 1/r of the output's, and the factor r restores compression^0
(the executed value; the xfail measures it). For a mean over a growing sequence with keepdim (P_loss = 1, P_use = T)
the tensor gradient is 1/T per entry and the factor T restores seq^0. The incoherent (noise) part of a parameter's
gradient averages over its own use's position count: P_eff for that parameter is its use tensor's count, not the
graph's single `positions` (this is pool's `pooled` offset +1/2: a parameter used only at the T/r pooled positions).

## The general fix (one rule, no special cases)
1. Give every tensor a position count (a Mono per sample, along the scaling axes), derived per primitive: by default an
   op's output inherits its input's count; a primitive that changes the number of positions declares it in its own
   rule (pool: / block (×2 with overlap only if that is what the executed op does — check `pool`), position_reduce:
   reduced growing axes drop out, keepdim or not; spatial_pool likewise; anything else that maps positions — check
   every primitive with a `position_map`, `physical_layout` or position-axis handling, e.g. gather / expand / concat /
   window ops — either inherits correctly or declares). Prefer deriving it from what the IR already records
   (`Tensor.physical_layout` Mono position extents, `Graph.position_extents`, `Primitive.position_map`) over a new
   hook; if a hook is needed, one method on the Primitive base with an inheriting default, overridden only where the
   op really changes the count. Graph inputs start at the graph's `positions` default (or their declared extent).
2. Each parameter use reads its own count: the per-use gradient factor P_use / P_loss (P_loss = the loss input's
   count; if several loss inputs have different counts, derive per loss input or refuse with a reason — no silent
   choice) and the noise P_eff of that use. Put this where the gradient convention lives (`rules.param_activation` /
   the weight-gradient reading in `rules.py` / `solve.py`, the `uses` / `positions` reads), not in pool.
3. Remove pool's hand offsets (`before`, `pooled` deviations in `conformance_case`) now that the engine derives them;
   the conformance case must still pass on the derived values (tests/test_conformance.py for pool; it is slow: run
   just the pool case, e.g. `-k pool`). If a deviation remains that the theory does not explain, keep it with its
   measured reason and record why in the detail doc.
4. Q-2: `position_reduce`'s refusal of a growing mean with upstream parameters (`fixed_reduction_dims(...,
   allow_growing=...)` and the related raises) goes away for means / sums whose count the lineage now carries. The
   xfail `test_a_mean_pooled_readout_over_a_growing_sequence_derives` must pass with `issues == []`; also check the
   derived W_in / W_out exponents against a control (an equivalent graph at fixed seq) in that test or a new one, so
   it tests correctness, not just non-refusal. `score_bias`'s refusal of a table over growing positions ("needs its
   row-exposure law") is the same missing lineage only if a table row's exposure (how many (query, key) pairs read
   each relative-position row, per sample) follows from the counts; derive it if it does (each row of a relative
   table is read by ~P_query pairs), else keep the refusal and record precisely what is missing.
5. Fuzzer A2 is closed (docs/research/theory_fuzzer.md "Open after task 77"); confirm its regression test still passes.

## Acceptance
- Both GA2-Q xfails pass (markers removed, asserts unchanged) and tests/test_generality_audit_primitives_b.py passes.
- Run: tests/test_generality_audit_primitives_b.py, the pool / position_reduce / score_bias / spatial_pool tests
  (grep tests/ for them), tests/test_graph*.py, tests/test_rules*.py, the conformance cases for the touched primitives,
  and the derivation-golden test. Any other test you see break from this change: fix the code, or update the test only
  if its old expected value was this very bug (say so in the notes).
- docs: generality_audit.md moves Q-1 / Q-2 to "Closed" with a one-line reason; todo "Per-position lineage" shrunk to
  what remains (the Lean-side composition theorem stays open); docs/done.md one short entry; findings entry if a
  prediction changed (pool upstream gradients, mean-pooled classifiers).
