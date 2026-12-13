# Handoff: blind differential campaign (P470) and the zero-gradient read fix

**Goal.** Frontier models derive scaling coefficients blind and are compared with the engine. Each cell the engine loses
gets a root cause, then a fix or a todo entry. Never tune the engine to an answer. Results go to the gitignored
`results/blind/` (`astra63/`, `P470_scoreboard.md`, `fixpass/`). New blind cells are paused.

## Merged
- 054b5b7664: actionable refusals (mixed-growth splits, masked exp, dynamic hyper-connection mixing).
- baa2a30d20: routed schedules in the rule's gradient units (MoE routed ε; V41 gains experts^-1/2).
- 6f4ec5b8d4: permutations link features by placement (Mamba-2's copy sum decided at init).
- cf9867d576: replica goldens after #519, plus P470 todo and findings entries.
- **68dd2335e0 + 1ddbbc9149: certain reads at two levels.** The engine no longer certifies a gradient that executes to
  zero. On a fixed grid, master had 14 false certificates; it now has 0.

### The bug (the design note's counterexamples), all fixed and on the grid (`tests/read_levels_grid.py`)
Each of these certified that q gets a gradient, while the executed gradient was exactly 0:
- `cat([p,q],-1)[:,1:][:,0,:w]`
- roll
- negative `F.pad`
- `cat.reshape(B,-1,2,w)[:,:,:1]` and its `unbind(2)[0]`
- `stack([p,q],2)[:,:,:1]`
- the position fold `cat([p.mean(1,k),q.mean(1,k)],1).flatten(1)[:,:w]`
- BHWF `adaptive_avg_pool2d`, pad and roll

Cause: a certain read kept its claim through a map that loses its feature restriction. The old `Allowed` hypothesis
treated "unrelated" as "read whole".

### The change
- **Core** (`Core/Reads.lean`):
  - `Flat.every` gives two levels: EVERY (each coordinate read at some position) and SOMEWHERE (some entry read).
  - `Map.whole`, `moves`, `covers` (point level), and `regroups` (joint, major, minor, cells, split, scaled).
  - `leveled` decides each input's level. Empty feature parts clear the claims.
  - A lag is allowed only on identity or prefix maps. The regroup output-dim guard is kept.
- **Proofs:** in `Proofs/Core/Reads.lean`, `ReadsLevels.lean`, `ReadsTransfer.lean`, `ReadsRegroup.lean` and
  `ReadsJoin.lean`. They are stated against a support model (View, Declared, Shows, ShowsBy). No sorry; standard axioms
  only. `Allowed` and `Covers` are deleted.
- **Python:**
  - `index_maps.py` protocol; `unsure` whenever keys is part or top.
  - Per-op declarations in reshape, expand, concat, mul (the structural-zero gate), grouped, contract, softmax,
    sink_softmax and residual.
  - Stateds: SCALED_REGROUP_DIVISIBLE, READER_TOUCHES_SHOWN, DROPOUT_EVAL_SUPPORT, EXTENTS_AT_LEAST_ONE.
  - The point-level torch oracle `soundness.check_index_map` / `_covers`, plus plants.
- **Release coefficients:** byte-identical. Nine replica shards differ in their `stated` line only.

## Open, in priority order
1. **Grid gaps:** a key-axis stack slot, `stack(..., -1)[..., 0]`, a masked case and `where`, built through `Graph`
   directly (the frontend refuses some of them).
2. **A Lean theorem for Term's `wholeDims` / `cut`.** `Core/Term.lean` belongs to the primitive-calc lead
   (`local_b7af77d5`), who will port it into wave1.
3. **The other P470 items** (todo, P470 entry):
   - routed ε in the sparse regime (E^0 B^-1, stated as a crossover);
   - Kimi K3's local-init cells (referee: undetermined);
   - five frontend replay bugs (notes `blind-p470-frontend-bugs.md`).
4. **Blind cells resume** when Codex is back. Never run two workers on one question.

## Recorded for the operation calculus (todo R10, "cases the derivation must get right")
- **Mamba-2** (g-mamba, Adam), ε:

  | parameter | shipped | correct |
  |---|---|---|
  | `in_bc.weight` | L^-1 | L^-1 n^-1/2 |
  | `conv_bc.bias` | L^-1 | L^-1 n^-1/2 |
  | `conv_bc.weight` | L^-1 | L^-1 n^-1 |

  The causal conv's `[..., :T]` crop must be derived to pass a gradient.
- **Reference Mamba-2** needs:
  - a projection split into blocks of different growth;
  - `masked_fill(-inf).exp()`;
  - the sign of a causal prefix-sum difference.

## Ownership agreements
- I owned `Core/Reads*.lean`, `ReadsApi.lean` (record and protocol), the `Proofs/Core/Reads*` files,
  `index_maps.py` and `soundness.py`.
- primitive-calc owns `tensor_engine/defn/*`, `Core/Term*.lean` and `Core/Scalar*.lean`, and resolves its own rebase.
  Its Defn reads must emit `whole` (with the cut), `moves`, `covers` and `regroups`.

## Traps
- A new or deleted file needs `tools/release_files.txt` updated, or the release-tree test fails.
- Master moves fast, and the nine replica golden `stated` lines conflict on every merge. Regenerate only those lines
  and check that their coefficients equal master's.
- The gate script's rerun on master must build master's own core (`gate_branch2.sh` on the box). A copied branch core
  breaks master's decoder.
- Failing on master as of 2026-12-13: code_check (`test_lean_cache` duplicates, frontend numerics), formalization_map
  `lean_dump`, the Lean-claims tests in a fresh gate worktree, and release-tree for `Power.lean` / `data_domains.py`.
- Box `bx_nwnav35q` (lead-78eca677) is stopped; its disk is kept.
