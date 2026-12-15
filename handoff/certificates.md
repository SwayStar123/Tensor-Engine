# Handoff: R0 certified derivations (certificates lead)

## State (master 0e6ecb9bfd)
- Strict (`python -m tools.cert_whatif --strict`): all 15/355 (update attained 80, across overlap 75, depth tying 74,
  desideratum coverage 57, depth 38, unstated premise 11); gpt 0/57 (desideratum coverage); llama-dense 0/78 (75 across
  overlap, 3 unstated premise). gpt rejected desideratum rows 67: 36 no attained gradient path, 2 wte/wpe update
  attained, 18 equicorrelated_sum, 9 add_bound upper only, 2 attend_mean_plus_noise.
- gpt's "desideratum coverage" (True = one rejected desideratum row blocks every coefficient) is 122 rejected rows:
  55 union piece, 36 no attained gradient path, 18 equicorrelated_sum premises, 9 add_bound proved upper only,
  2 attend_mean_plus_noise conditional, 2 wte/wpe own change "no core fact checker". Measure with
  `r = certificate.check(tools.cert_whatif.emit("gpt"))[0]; r.rejected`.
- Landed this session: f2e55ed18e (limit/discharge union), da9717b8ce (guards: lower change replays keep attained roles
  on stated noncancellation), ad8a4e8aba (claims read with arguments route by result slots; attend keeps dx0·dx1),
  bb502313db (conditional lower credits; mul_delta_lower). The R0 branch equals master.

## Open branches
- Landed `union2` (0e6ecb9bfd): union rows are emitted disjunctions the core rebuilds; gpt's 55 union rows gone.
- `gradpath` (in progress, worktree /home/user/te-ovfix): attained gradient paths (`Core/Gradient.lean`, `gradNode`).
- `ownpaths` (te-plaw 20044e5a89), `gramsum` (te-plaw2 a39e102d90, needs a scale-tie plant): wte/wpe coverage, old base.

## Next, by measured lever (gpt rows)
1. attained gradient paths (36 on gpt, 80 first blockers; `Core/Gradient.lean`, "solve.unattained_gradients"). 2.
equicorrelated_sum (18): derive position-reduction init independence and trained-change coherence in the core. 3.
add_bound lower credit (9): reuse `LowerCredit` like mul_delta. 4. across overlap (75: llama-dense's wall). Then passthroughs (`ln_f` gain), wte/wpe.

## Workflow (docs/cloud_leads/README.md at 902b83dd61)
One review, one re-review of fixes; then only soundness bugs block, the rest goes to todo. Land each lever once
verified; if master moves after, rerun only test files shared with master's delta.

## Traps
- Master's own failures: test_release_tree (3 unlisted ray_restriction files), test_claims_positivity 3
  sign_update_coherence cases, coefficient_certificates generator rewrites 6 Proofs/Coefficients files (comment drift),
  test_plants SignAction.moments plant (may be fixed), test_code_check read-recording, formalization_map .olean errors.
- Squash-merged branches conflict on files master took via the squash: cherry-pick only a branch's own commits.
- Run tests with lake on PATH, else Lean-selecting files exit 4 with 0 run. Long commands: nohup setsid, poll the log
  (background shells die after 30 min). Box: 4 CPU / 15 GB / ~8 GB disk free; Lean via the flock lock.
- Lowered replays with no terms must stay desideratum gaps (refusing them breaks 15 certificate tests).
