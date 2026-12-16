# Handoff: R0 certified derivations (certificates lead)

## State (master 7857af31e1)
- Strict (`python -m tools.cert_whatif --strict`, at 28cb3b6741; later lands moved rejected rows, not strict counts):
  all 15/355; mlp 9/9; lookup_mlp 6/6; gpt 0/57 (57 desideratum coverage); llama-dense 0/78 (75 across overlap,
  3 unstated premise); attention_block 0/51.
- Landed this stretch: win-align 28cb3b6741 (H2), gradpath 55710e1bde (norm backward on a growing group), addlower
  a4bd35b9d3 (`add_bound` lower credit), witness 8e153f1910 (no partial defs in the core; `reach_isSome`).
- gpt rejected desideratum rows: 122 -> 61 (gradpath) -> 38 (addlower) -> 2 with qkpath + positions (both
  `attend_mean_plus_noise: conditional on value independence`, rows 99 and 325). Those 2 still block all 57.

## Open branches
- `positions` (worktree /home/user/te-ovfix, includes `qkpath`): reviewed (both), no blocker. Being verified on its
  merged head (script scratchpad pos.sh, log pos.log: core, Axioms/CertAxioms/CreditCheck, test_core,
  test_derivation_certificate, test_plants, test_rules_data, test_behaviour_dump). Land as two squash commits or one
  ("qkpath + positions"). test_rules_data: 2 failures reported pre-existing (check vs master).
- `kstring` (te-base, 7a87ecd46b, NOT landed, not reviewed): kernel-reducible text (Rules/Text.lean), mergeSort
  replaced in closure / joinRoles, `closure_isSome`. `compiles` conjunct passes `decide +kernel` (3 s); `Accepted`
  exceeds 10 GB (no sharing in `lazyOf` / replay). Held pending the user's W decision (below); it slows request parsing.

## W witness (end-to-end target)
mlp3_tanh_nobias / SGD meets every conjunct of `Accepted ∧ Scope` by evaluation (compiled core: parse, Accepted, ray,
depth, given, targets, live, plain, compiles incl. trainCheck). A kernel proof is out of reach without restructuring
the checker for sharing. Options for the user: (a) `native_decide` witness (trusts the compiled core, which the engine
already trusts at runtime) in a module outside the standard-axiom soundness list; (b) restructure lazyOf / replay for
the kernel (large); (c) leave W evaluated-only.

## Next
1. Land positions (+qkpath). 2. gpt's last 2 rows: `attend_mean_plus_noise` lower credit under value independence.
3. llama-dense across overlap (75). 4. W decision. 5. todo items from reviews (R0 lines in docs/todo.md).

## Traps
- Master moves every few hours with overlapping core files: merge right before the final run, rerun shared files.
- Workers may detach the main worktree (happened once): check `git branch --show-current` before merging there.
- Memory: 15 GB box; one pytest file at a time at -n 2 when a worker also runs; test_claims OOMs alongside builds.
- Master's own failures: test_core::test_without_the_core_a_non_norm_kind_with_a_radial_term_has_no_floor,
  test_claims_positivity (4), test_release_tree (ray_restriction), coefficient_certificates drift (never commit).
- After merging master, rebuild changed Lean targets before test_core's axioms test (stale .olean = unknown constant).
- Lean via flock /tmp/claude-0/s/342070328369/lean.lock; `export PATH=$HOME/.elan/bin:$PATH PYTHONPATH=.`; long jobs
  `nohup setsid`.
