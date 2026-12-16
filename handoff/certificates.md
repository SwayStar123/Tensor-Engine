# Handoff: R0 certified derivations (certificates lead)

## State (master ac6821bb95)
- Strict at c1d5109c64: all 72/355; mlp 9/9; lookup_mlp 6/6; gpt 57/57; llama-dense 0/78 (across overlap);
  attention_block 0/51 (29 unstated `attained divisors at attn`, 16 kind M, 5 credit init_coherent=#averaged, 1 given);
  transformer 0/40 (kind M); prenorm_mlp_stack 0/27 and deep_transformer 0/87 (depth: out of scope).
- Landed: divisors c1d5109c64 (gpt 0 -> 57); witness ac6821bb95 (W row (c): Core/Witness deciders, witness_sound, test).
- llama-dense blockers in order (what-if fixpoint, `/tmp/claude-0/s/342070328369/scratchpad/fixpoint.py`): across
  overlap (78) -> update attained (28 rows) -> refused `other` (no call of op 24 in channel shared reads its inputs as
  variable 36's rows do) -> 20 no-replayed-term rows, 4 `score remainder` unstated, 4 attained change, 4 desideratum.
- across overlap cause: neither the engine nor the core decides llama's overlap: reshape (head split), rope and expand
  declare no overlap carry, so the engine reads the absent arm (an engine decision with no checker).

## Open branches
- `across` (te-base, worker): carries through regrouping reshape and expand in Core/Overlap with proofs; rope analysed
  (fresh Gaussian map then per-position rotation) and implemented only if the proof is clean. Changes llama's
  derivation: goldens move, each change a finding.
- `kindm` (te-ovfix, worker): rebuild exact-minimum `M` rows in the core; diagnose transformer's `x* violates a row the
  recipe imposes (nondegenerate read of scores0 at probs0)` seen under the kind-M what-if (possible engine bug).
- Remote `kstring` still exists: this session's proxy refuses ref deletes; the owner deletes it.

## Next
1. Land across, kindm. 2. attention_block: attn's exact scale (divisor), credit init_coherent=#averaged. 3. llama's
next blockers. 4. R0 todo items from reviews.

## Traps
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
