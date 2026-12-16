# Handoff: R0 certified derivations (certificates lead)

## State (master d805ef0b99; `divisors` under review, about to land)
- Strict (`python -m tools.cert_whatif --strict`): on the `divisors` head gpt is 57/57 certified (from 0/57);
  llama-dense 0/78 (78 `across overlap`: attend's forward rule reads across overlap, no core fact checker; 61 rejected
  rows); attention_block 0/51 (29 `attained divisors at attn` unstated: core does not decide attn's exact scale; 16
  `kind M`; 5 `credit init_coherent=#averaged`; 1 given). mlp 9/9, lookup_mlp 6/6 (at 28cb3b6741).
- Landed this stretch: win-align 28cb3b6741, gradpath 55710e1bde, addlower a4bd35b9d3, witness step 1 8e153f1910,
  qkpath + positions 21703c1d1f, attendnoise 5b928f6c43, nonlazy 3577b020a8. gpt rejected rows 122 -> 0.
- `divisors` (f37db207ea): `Divisor.exactScale` reads a divisor attained where `exacts c` decides its exact scale and
  its premise-free forward terms peak at that value (`exactScale_attained`); caching in `Lazy.matched` / `unions` and
  `readsOf(ds)` (gpt strict check 20+ min -> 13 s).

## W witness (decided: (c), evaluated only, plus a test)
Worker on `witness-test` (te-ovfix, based on `divisors`): Bool deciders per conjunct of `Accepted ∧ Scope` in the core
with soundness lemmas, an Api `witness` request, a pytest asserting every conjunct true for mlp3_tanh_nobias / SGD,
row W in docs/research/end_to_end.md. No native_decide, no kernel restructuring. `kstring` dropped (remote branch could
not be deleted from this session: the proxy refuses ref deletes; the owner deletes it).

## Next
1. Land divisors, then witness-test. 2. llama-dense `across overlap` (78). 3. attention_block: attn exact scale,
`kind M`. 4. Pool's convex_mean_plus_noise premise (todo). 5. R0 todo items from reviews.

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
