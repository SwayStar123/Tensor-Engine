# Batch: the forward split in the rule-check differential (task 107 goal 2)

Repo: Tensor Engine (read CLAUDE.md first; its rules bind). You are in a git worktree on D:. Do NOT commit (the sandbox
cannot create git's index.lock); leave the changes in the working tree.

## Context
`tensor_engine/solve.py`'s `_forward` (~line 5402) splits an op's forward reading: an init-coherent use reading its
weight's own rows (#151: own scales `_own_scales`, remainder `_incoherent`) and a stream update's writes with a part
identical in every block (#154: `_write_means`, `_one_vector`). The Lean rule model now has it:
`formal/TensorEngine/Rules/Split.lean` (`Split`, `readings`, `splitForward`), `GOp.split`
(`Rules/Graph.lean`), and `Rules/Sweep.lean`'s `nodeRun` takes the split (`nodeRun strict sp op p ctx vs`). The
soundness statements are `Proofs/RuleCheck/SplitBasic.lean` (`SplitHyp`, `splitForward_sound`, `splitForward_nil`),
proved in parallel by another run: use them as they are (their `sorry` is being filled elsewhere; do not touch those
two files or `SplitClaims.lean`).

## Goal
1. Lean wiring, so everything builds again:
   - `Proofs/RuleCheck/SweepHyp.lean`: `NodeHyp`'s forward part becomes `SplitHyp A r o.split o.op o.p o.ctx
     (qIn.map (·.1)) qOut.1`; `nodeRun_sound` (Sweep.lean) takes `SplitHyp` and uses `splitForward_sound`.
   - Every other caller of `nodeRun` (grep: AbsInt/Step.lean, Proofs/RuleCheck/Lower.lean, Violated.lean,
     SweepConv*.lean, Proofs/TrainedAttention/ModelHdRule.lean, ...) passes the split. Theorems about concrete op lists
     (`Concrete*.lean`, `Rules/Examples*.lean`, PreNormStack, AttnHeadDim) keep the default split: close them with
     `splitForward_nil` / `rfl`. Where a theorem genuinely needs a no-split op (lower bounds through `nodeRun_forward`,
     AbsInt steps), add the explicit hypothesis `o.split = {}` (or `sp = {}`) rather than weakening anything, and list
     every such theorem in your final message.
   - `Rules/Protocol.lean`: `parseGOp` reads two new fields: `own` (the own scales, `;`-separated monos as `parseOpt`
     reads them, `_` none) and `means` (`i>m|m;i>m`, input index and its scales, `_` none). Document both in the
     header's key list, one line each.
   - Builds (thin, never a full build): `lake build rulecheck` and the modules you touched plus
     `python tools/lean_import_graph.py --changed <module>`'s importers if few; run
     `python tools/lean_imports.py --write` if you moved declarations.
2. Python (`tests/rulecheck_differential_shared.py`):
   - `_sweep_query` encodes per op the split solve USED in the recorded last `_propagate` call: record the `own`
     (`Own.scales`) and `means` arguments of `solve._forward` per op during `_propagate_calls`'s spy (do not recompute
     them), and send `own=` / `means=` (`_` when absent). Rays (`_along_args`) must carry them too.
   - The grid must contain graphs where the split changes the swept values (today it changes nothing on the grid):
     a tied readout with own fraction below 1 (`tests/tp_models.py`'s `diluted_tied_head`; check its derivation's
     `own_fractions`) and writes with a part identical in every block (`tests/test_depth_tied.py`'s
     `_added_every_block`, or `test_coherent_writes_finite.py`'s E[token] + W norm(stream) case). Move a builder into a
     shared module if needed (tests import it from one place; no copies).
   - Tests, in the style of `test_sweep_carries_the_copy_deviations`: on each such graph the queries carry the split
     fields, Lean and solve agree exactly, the split changes solve's values against the plain reading (show it), and
     dropping the fields from the query makes Lean disagree.
3. Run (Windows, this PC): Python is `C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe`; set
   `PYTHONUTF8=1`; pytest with `-p no:cacheprovider --basetemp=C:/Users/ASUS/.ccpool/worktrees/2ba2586a/.scratch/pt`
   and `-n 4 --dist loadfile`. Run `tests/test_rulecheck.py` and every `tests/test_rulecheck_differential_*.py`
   (`-m "not slow"` first, then in full), plus `tests/test_lean_import_graph.py`. Report the raw pytest summary lines.

## Rules
- Prefix every lake and pytest command with
  `"C:/Users/ASUS/AppData/Local/Python/pythoncore-3.15-64/python.exe" "C:/Users/ASUS/ccpool/ccpool.py" heavy --`.
  Lean env: `export ELAN_HOME='D:\Lean\elan' PATH="/d/Lean/locked:/d/Lean/elan/bin:$PATH" LEAN_NUM_THREADS=6`;
  always `/d/Lean/locked/lake`, never `/d/Lean/elan/bin/lake`.
- No `sorry` of your own, no new axioms, no `native_decide`; never weaken a test or loosen a comparison; no
  name-based special cases; never regenerate `tests/golden/execution.txt`.
- Lean code lean and readable, docstrings short. No dead code.
- Final message: what changed per file, theorems that gained an `o.split = {}` hypothesis, raw test summary lines.
