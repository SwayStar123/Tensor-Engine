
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
