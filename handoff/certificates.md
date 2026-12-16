# Handoff: R0 certified derivations (certificates lead)

## State (master ebbdb9239d)
- Strict, Adam, width axis: gpt 57/57; transformer 40/40; mlp 9/9; lookup_mlp 6/6; attention_block 16/51 (29 unstated
  `attained divisors at attn`, 5 credit init_coherent=#averaged, 1 given); llama-dense 0/78 (across overlap);
  prenorm_mlp_stack 0/27, deep_transformer 0/87 (depth: out of scope).
- Landed this stretch: divisors c1d5109c64, witness ac6821bb95 (W: evaluated, `witness_sound`, test), kindm 4406de3967
  (M free and read by nothing; `changeWitness`), end_to_end B3m e9cd40f5f3 (cost of dropping M rows), pins ecb7604958
  (39daafdcfc is a mislabelled todo-only commit that also carried passes' first round), passes ebbdb9239d (decided in
  the core; Python decider deleted; first instance of the structure-field route, interface in todo R0 for a32a0e18).
- Audit (`audit-gpt-cert`, `audit/`): 0 false certificates on gpt; item 2 (`exactOf` trust list) and item 4 (call lines:
  the core ties replayed fields to digested lines; 0 wrong in 30 forged attacks) open. Run its attack scripts on each
  newly certified model.

## Open branches
- `hdgrow` (te-base, worker): nondegenerate regime read over-refuses when head_dim grows with width (gpt variant 0/57);
  re-measure after `changeWitness`, fix generally, run the audit attacks on the variant.
- `across` (te-ovfix, worker): llama's undecided score-value overlap stated as a per-op premise the core checks
  (derivation is out of reach: rope and qk-norm need new claims; prompt `results/pro_prompts/attention_overlap_rotated_normalised_keys.md`).
- Remote `kstring` still exists: the proxy refuses ref deletes; the owner deletes it.

## Next
1. Land hdgrow, then across. 2. llama-dense next blockers (update attained 28 rows; refused `other` at op 24; score
remainder premise). 3. attention_block: attn's exact scale, credit init_coherent=#averaged. 4. Audit item 2. 5. R0 todo.

## Traps
- Never commit or land from a worktree a worker uses: land from a fresh `git worktree add --detach` of origin/master.
- Master's own plant failures (2026-12-16): defn.laws checks without plants, Dropout/Scale.predict, EngineOptimizer._validate, Traced.check_multiplier, weight_gradient.
- `cert_whatif` without `--strict` re-duals (exact LP) per accept set: hours on gpt. A global fixpoint with plain
  `certificate.check(es, accept)` is ~2 min per level. "unstated premise" is a refused family; to look past it split it
  per premise in a scratch core (CertData `unstated`).
- Master moves every few hours with overlapping core files: merge right before the final run, rerun shared files.
- Workers may detach the main worktree: check `git branch --show-current` before merging there.
- Memory: 15 GB box; one pytest file at a time at -n 2 when a worker also runs.
- Master's own failures: test_core::test_without_the_core_a_non_norm_kind_with_a_radial_term_keeps_its_floor
  (teardown, act.defn), test_claims_positivity (4), test_rules_data (2), test_release_tree (ray_restriction),
  coefficient_certificates drift (never commit).
- After merging master, rebuild changed Lean targets before test_core's axioms test (stale .olean = unknown constant).
- Lean via flock /tmp/claude-0/s/342070328369/lean.lock; `export PATH=$HOME/.elan/bin:$PATH PYTHONPATH=.`; long jobs
  `nohup setsid`.
