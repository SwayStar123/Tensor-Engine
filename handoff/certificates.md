# Handoff: R0 certified derivations (certificates lead)

## State (master 10287e1a2e + win-align 28cb3b6741)
- Strict (`python -m tools.cert_whatif --strict`, at 28cb3b6741): all 15/355 (update attained 80, across overlap 75,
  depth tying 74, desideratum coverage 57, depth 38, certified 15, unstated premise 11); mlp 9/9; lookup_mlp 6/6;
  gpt 0/57 (57 desideratum coverage); llama-dense 0/78 (75 across overlap, 3 unstated premise); attention_block 0/51
  (45 update attained, 3 unstated premise, 1 given, 2 credit).
- Landed: guards (da9717b8ce), muldelta (ad8a4e8aba), mulcredit (bb502313db: `LowerCredit`, `mul_delta_lower`),
  union2 (0e6ecb9bfd: union rows as emitted disjunctions), win-align (28cb3b6741, H2: update-input alignment stated
  wherever the aligned reading is used; mlp3_tanh_nobias / mlp2_relu under SGD fully certified).
- End-to-end target (`formal/TensorEngine/EndToEnd.lean`, `docs/research/end_to_end.md`): mlp under plain SGD on
  width first to meet `Accepted ∧ Scope`. `Accepted` holds now (on the stated alignment premise: the certificate has
  no batch configuration, so it cannot be derived). `Scope` open: row W (MLP with biases fails `trainCheck`; S7
  refuses biases with zero law), C1b (tanh outputs outside `limitOps_sound`), T1.

## Open branches
- Landed gradpath (55710e1bde: norm backward on a growing group, field `grp`) and addlower (a4bd35b9d3:
  `add_bound` lower credit). gpt rejected rows 122 -> 61 -> 38 on master; strict count unchanged.
- `qkpath` (2b61884a5c, reviewed, no blocker; not landed alone): softmax backward row conditional on `spread attention
  beyond the sample`; `injective selection` decided in the core (`Core/Selection.lean`, op field `mv`). Clears the 8
  V-path rows. Review todo: delete Python's twin discharge (`measurable.selects_once`), `repeats_positions` ignores
  pad, crop's zero fill in `once_injective`, docs.
- `positions` (worktree te-ovfix, on qkpath + master): `equicorrelated_sum`'s position premise
  (INDEPENDENT_POSITIONS) wrongly reaches attend/contract backward (8 q/k rows); move it to position_reduce's
  readings if the claim is premise-free. Land qkpath then positions from its verified head.

## Next
1. Land qkpath + positions.
2. `equicorrelated_sum` (18 gpt rows). 4. across overlap (llama-dense's 75). 5. mlp `Scope` (row W, C1b).

## Traps
- Master's own failures: test_release_tree (ray_restriction files), test_claims_positivity sign_update_coherence,
  coefficient_certificates generator drift (6 Proofs/Coefficients files + TP4Class/MlpSgdSolve.lean: never commit),
  test_code_check read-recording, test_formalization_map missing .oleans.
- After merging master, rebuild changed Lean targets before test_core's axioms test (stale .olean = unknown constant).
- Goldens: after merging master, regenerate only the shards the branch touched (`behaviour_dump.py derivation
  --update --only ...`), then run the whole behaviour_dump: other shards may change order too (pretrained_mlp did).
- Run tests with `export PATH=$HOME/.elan/bin:$PATH PYTHONPATH=.`; box 4 CPU / 15 GB; Lean via flock
  /tmp/claude-0/s/342070328369/lean.lock, threads <= 4; long jobs `nohup setsid` (background shells die at 30 min).
- Lowered replays with no terms must stay gaps (refusing them breaks 15 certificate tests).
