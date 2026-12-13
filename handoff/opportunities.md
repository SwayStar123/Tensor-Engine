# Handoff: opportunities lead (2026-12-13)

**Goal.** Work down `docs/todo.md`'s Opportunities section (O-items). Each item ends merged or as a precise todo
update. Binding rules: `results/codex_lead_common.md` (Codex budget: ≤3 workers, hard maths / Lean / blind derivations
only; Claude subagents do everything else).

## Merged to master
O17(d) fd9f558d57 · O27 c2c6387ba3 · O29 682091aa05 + 80089d2d4e · O1 Mix.index_map cb7da2fc93 · O17(g) ed8213b82c ·
O1 summed_links cd51f3cb64 · todo 87919af67d · feature_reduce rulecheck witnesses (init coherence canonicalised once, at
resolve) 4cfb35f150. The O1 cross-entropy seed was reverted (d4656082d1 → bb58d78160): six tests outside its verified set.

## Open branches, in landing order
1. **o/train-2 1387dfbeab** (on master 79c64a0086). Contents: O26(c) effective graph for zero-init overrides; native
   abs; the moment parser proved; Gram copies (−263 lines); exact softmax pair moments; core lineage; core ray plus
   midpoint; spectral first steps (mc-drawn: Muon / SOAP embedding constants up to 2× off under Zipf); scalar laws
   (mc-scalars: moments after dropout or a kinked activation were misread as Gaussian); core lag rank; abs-moment fix;
   Protocol.integer proof fix; frozen records carry `status`. Every piece has been approved by two reviewers.
   - Verified on 1387dfbeab: full Lean build exit 0. The whole suite gave "95 failed, 25998 passed, 13 skipped,
     32 xfailed, 9 errors" (104 red nodes). Rerun on unmodified 79c64a0086: 71 are red on master. The other **33 are train-2 regressions**
     (branch `reds-list`, `results/master_reds_79c64a0.txt`, second section):
     - deepseek_v41 replica goldens and coverage (12);
     - hf_gemma3 / mistral_sliding corpus (4);
     - typed_refusals parallel_block × 5 optimizers;
     - update_row ×2, tp_parity ×2, and singles in disk_cache, formalization_map, module_conformance,
       nonfinite_readings, rulecheck corpus[11], stream_sweeps, tp_reference;
     - file_times row (skipped on master).

     Not yet diagnosed. Fix these before landing.
   - **To land:** fix the 33, then merge current master (abd41f8fb7: 24 conflicts). The real one is master 4e402363c4 (activation
     moments certified by the core quad; float Gauss-Legendre deleted) against the train's moment work. It touches
     `Core/Gauss.lean`, `Core/GaussApi.lean`, `Core/Program.lean`, `Core/Queries.lean`, `Proofs/Core/{Axioms,Gauss,Program}.lean`,
     `activations.py`, `constants.py`, `gauss_quad.py`, `quad_table.json`, `step_constants.py` and their tests and plants.
   - Also conflicting: O34 31d7de4e23 (`Program.lean`) and the AdamNet routes c9285765ac / 4445fba143 (`Jet4*.lean`).
   - After the merge: full Lean build, refreeze `tests/golden/execution_rules.json` if rules moved
     (`behaviour_dump.freeze_rules()`, never the execution golden), run the whole suite, and diff its reds against
     master's own.
2. **o/train-3-rebuild 3b22860922** (on train 2's d4d38d762f) = O14 (o/o14-stream 0aaee74b70: no sweep caps) + the O1 CE
   seed (o/o1-broadcast-mean-impl 1ed8985407: dense class axis, peak bound charged by default). Not yet suite-verified.
   - Rebase onto master after train 2 lands. Expected conflicts: `docs/findings.md` and one `assumptions.py` statement
     text (the selector CE reading).
   - Acceptance (CTO): the engine must predict the CE seed's −½ width shift on every gradient. Measured: the output
     gradient's slope is −0.490 ± 0.001 at widths 16–256 over 3 seeds (findings_log 2026-12-12, the fixed-grid attention
     entry; 2026-11-08).
   - Make that an execution check, drop the "still open" wording, and run every loss-seed test and the golden dump.
   - The referee upheld the routed eps t^−3/2 change. The SGD class-readout lr gain bug (classes^½) was fixed with the
     peak reading.
3. Dropped: o/mc-rgrid (superseded by master 495204559b). ecdab71d0d (stable short Gaussian moments) lands only if it
   fixes something master still gets wrong (e.g. tanh at r=10, ρ=0.9 refused).

The other o/* branches (core-*, mc-*, ray-midpoint, abs-moment-fix, o26c-*, train2-fix-*, o29-*, o17*-rescue,
o1-*-astra/sol) are folded into train 2 or 3, merged, or abandoned. Delete them once train 3 lands.

## Parked / reported
- O1 pairwise join (#718 draft) moves to the axis-calculus track. O28 is a todo witness or blocker.
- Master's own reds are with pool lead 482c35cd. The list on 79c64a0 is on branch `reds-list`
  (`results/master_reds_79c64a0.txt`).
- Routed eps findings (for #519's owner, not yet executed):
  - With `training=`, the derivation gives E^½ and the schedule multiplies by (BE)^−½, which leaves an E^½ missing.
  - As P grows, a routed eps reads √(K/N)·s, above both the aligned mean and the noise.

## Traps
- GitHub squash-merge fails on `docs/done.md` (merge=union): squash locally in a temp worktree, then `git push origin HEAD:master`.
- Boat `/tmp` is wiped when a box stops (auto-stop lost one baseline run): keep logs under `/home/user`.
- A 14-worker suite OOMs unless run in memory-capped slices. A full box disk (worktrees) makes pytest exit 120.
- The train's `int` parser is decimal-first and master's #748 proof assumed hex-first; 449298de16 re-proved
  `Protocol.integer`. Recheck after the merge.
- The no-core check in `test_closed_forms` needs `_abs_bound.cache_clear()`, or a cache hit passes falsely.
- Box helpers (memory-capped `t.sh`, `lean.sh`, `capped.sh`, `suite.sh`) are copied in `handoff/box/` (paths assume
  `/home/user/{lead,w,venv}`). The boat-guard hook ties a box to its session, so a new lead runs them on its own box.
  Box worktrees `train2`, `train3` and `base-79c6` (Lean built) persist on the stopped bx_2ygxmdr8, but only this
  session can resume it.

## File ownership
The moment modules in the conflict list (Gauss / quad, `activations.py`, `constants.py`) are R10 calculus territory
(4e402363c4). Agree the merge with that lead before resolving them.
