# Verified coverage of the release coefficients (Phase 1 audit)

Master `c9e8fcc`. The release path of `tools/formalization_map.release_rules`: reduced replicas, Adam, multiplier-free
gauge, `arms.engine_training`. Kimi K3 is also run under HyperP with its own gauge. The O6 stack's top (#649 `a2ddf2a`)
is traced too, for section 3. The tool is `tools/verified_coverage.py`, and its JSON goes to `results/coverage/`.

**Method.** `sys.monitoring` records every Python function that starts, per phase: import, trace, derive and
`parameterize`. Each engine function is put in one class:
- (a) the core's ctypes `request`;
- (b) the rule-language evaluator, its vocabulary, `rules.py` and the rule sets;
- (c) `claims/`;
- (e) everything else in `tensor_engine/`, except `__repr__`/`__str__`/`errors.py`.

The other inputs:
- claims read come from `claims_computed`, with the credit from `credit.BRIDGES`;
- (d) is `Verification.stated`;
- decided premises come from `Derivation.decided`, with the deciding function captured at `Decided` construction.

Every coefficient is charged with every procedure, in every phase. `verification.verified` charges the same way,
because no narrowing to a coefficient's LP rows is proved. A value computed at import or during tracing can feed the
derivation, so all phases count.

**Omission check** (`break`, on K3):

| perturbation | coefficients moved | the trace lists it as |
|---|---:|---|
| `calculus.horizon_power` returns `None` | 180 of 415 | (parameterize, e) |
| `validate.misses` returns `None` (control) | 0 of 415 | not listed |

## 1. Coverage

| | DeepSeek-V4.1 (Adam) | Kimi K3 (Adam) | Kimi K3 (HyperP) |
|---|---:|---:|---:|
| coefficients (parameter × coefficient) | 565 | 415 | 378 |
| × 6 axes (width, depth, experts, granularity, B, D) | 3390 | 2490 | 2268 |
| **with no (e) dependency** | **0 (0%)** | **0 (0%)** | **0 (0%)** |
| engine's own level (`Rule.verification`) | 565 stated | 415 stated | 304 stated, 74 undetermined |
| (a) verified-core decisions | 0 | 0 | 0 |
| (b) op kinds evaluated through rule sets (all directions) | 25 | 19 | 19 |
| (c) claims read: rule / conditional / one-sided / undeclared | 28 / 38 / 10 / 5 | 25 / 39 / 9 / 5 | 26 / 40 / 11 / 7 |
| (d) stated assumptions per coefficient | 132 | 116 | 126 |
| (e) obligations decided in Python (`Derivation.decided`) | 12 | 11 | 9 |
| (e) procedures while deriving and rendering / in any phase | 2170 / 3501 | 1889 / 3173 | 2015 / 3284 |
| (e) of which frontend (trace phase) | 1283 | 1113 | 1113 |
| third-party decisions inside the derivation | HiGHS, scipy, numpy | same | same |

Every coefficient has the same breakdown, because the charge covers the whole derivation.

- **(a) is empty.** On master the core's `le`, `witness`, `scale_max` and `scale_add` have no engine caller; only
  `core.available()` runs. The same decisions run in Python in `exponents.py`: `Mono.le`, `Envelope.le` / `max`,
  `_powers_le` and the `_search` witness. Building the core here would only drop `verified core unavailable` from (d),
  leaving 131 / 115 / 125.
- **(b) is narrower than it reads.** The rule model is tied to `rules.py` by the differential test. That test runs on
  the behaviour-dump graphs at concrete `Mono` points, not on these graphs. The LP's symbolic (`Affine`/`Envelope`)
  evaluation of the same rule sets is Python-only.
- The LP is solved in floating point by HiGHS (C++). It is then reconstructed and verified exactly by `lp.verify`,
  which is Python.

## 2. Unverified procedures, ranked (port order)

Every module below runs in all three derivations, so each one is charged with all 1358 coefficients. That ranking key is
flat. The table breaks ties by decision surface: the procedures run while deriving and rendering. PR markers mean the
PR's diff deletes or rewrites lines inside that module's procedures. #632 and #635 are counted net of #602; #635 also
carries #556.

| # | module | coefficients | procedures run deriving | in any phase | open port PR |
|---:|---|---:|---:|---:|---|
| 1 | `solve.py` | 1358 | 358 | 398 | #602, #632, #635 |
| 2 | `calculus.py` | 1358 | 185 | 240 | — |
| 3 | `primitives/base.py` | 1358 | 157 | 206 | #635 |
| 4 | `provenance.py` | 1358 | 111 | 124 | #602, #632, #635 |
| 5 | `exponents.py` | 1358 | 86 | 98 | — (the merged core PoC covers its order, max and sum, unwired) |
| 6 | `primitives/route.py` | 1358 | 56 | 69 | #635 |
| 7 | `onset.py` | 1358 | 49 | 61 | — |
| 8 | `primitives/norm.py` | 1358 | 48 | 57 | #635 |
| 9 | `roles.py` | 1358 | 45 | 52 | #632 |
| 10 | `graph.py` | 1358 | 43 | 71 | #602 |
| 11 | `primitives/linear.py` | 1358 | 40 | 52 | #602, #635 |
| 12 | `primitives/reshape.py` | 1358 | 39 | 46 | #635 |
| 13 | `assumptions.py` | 1358 | 38 | 67 | — |
| 14 | `copies.py` | 1358 | 38 | 42 | — |
| 15 | `primitives/act.py` | 1358 | 36 | 46 | #635 |
| 16 | `sde.py` | 1358 | 35 | 47 | — |
| 17 | `fixpoint.py` | 1358 | 35 | 43 | — |
| 18 | `rule_memo.py` | 1358 | 33 | 39 | — |
| 19 | `lp.py` | 1358 | 31 | 39 | — |
| 20 | `primitives/hyper_residual.py` | 1358 | 29 | 37 | #635 |
| 23 | `index_maps.py` (read analysis) | 1358 | 28 | 35 | #602 |
| 27 | `grades.py` | 1358 | 26 | 36 | — |
| 30 | `primitives/keymask.py` (hidden keys, with `Primitive.hidden_after`) | 1358 | 23 | 35 | none |
| 44 | `bound_types.py` (bound kinds) | 1358 | 18 | 24 | none |

There are 153 modules in all; 152 of them run in all three derivations. The open port PRs are:
- #602, read analysis;
- #632, mean-zero writes, stacked on #602;
- #635, the init-draw decisions `distinct`, `copies`, `disjoint` and `fresh`, carrying #602 and #556;
- #630, the verified slope decision. It touches `validate` and `linting` only, which no release derivation runs.

No open or closed PR ports bound kinds or hidden keys. #643 (merged) fixed the keymask hidden diagonal in Python.

Within the flat key, I would port in this order (a judgement, not a measured ranking):
1. Wire `exponents`' order, max and sum to the core. This is the cheapest step: the Lean exists and every scale
   comparison flows through these functions.
2. `lp.verify`. It is small, and it is the only check on HiGHS's answer.
3. `fixpoint`.
4. `bound_types`.
5. The `calculus` step decisions.
6. `solve`'s row generation last.

## 3. Credit stronger than its use (mechanical, `credit` and `report`)

**3a. Rule credit read outside the rule model.** These claims are credited `rule` while a reader is a Python method,
not a rule set or `rules.py`. The claim's Lean does not cover what the method composes it with.

| claim | Python readers (✓: ran in a release derivation) | master | #649 |
|---|---|---|---|
| `key_position_null` | `Contract.invariance` ✓, `Softmax.invariance` ✓ (K3), composed by `onset.invariances` ✓ | undeclared | rule |
| `keymask_visible_counts`, `keymask_attending_counts` | `Keymask.keymask` (did not run in these derivations) | undeclared | rule |
| `act_relu_forward`, `act_abs_forward` | `Act.base_value` ✓, `constants.act_rms` ✓ (K3 #649) | rule | rule |
| `adam_damping` | `calculus.Elementwise.eps` ✓ | undeclared | rule |
| `sign_step` | `calculus.Elementwise.entry` ✓ | undeclared | rule |
| `sde_decay_displacement`, `sde_horizon_response`, `sde_step_rms` | `sde.schedule` ✓ | rule | rule |
| `sde_transform_response` | `sde.schedule` ✓, `_readout_response` ✓, `_shared_damping` ✓ | rule | rule |
| `sde_filter_partial_sum` / `sde_fixed_matching` | `sde._run_sum` ✓ / `sde._has_joint_scaling` ✓ | rule | rule |
| `fixpoint_bekic` / `fixpoint_least_candidate` | `fixpoint._eliminated` ✓ / `fixpoint._least` ✓ | rule | rule |

Not run by these derivations, but rule-credited the same way on #649:
- `entry_frobenius`, `graft_norm`, `max_norm_step`;
- `first_layer_rate`, `mlp_init_rate`, `mlp_init_rate_homogeneous`, `used_once_init_rate`;
- `orthogonal_damping`, `orthogonal_full_rank_rms`;
- `quintic_divided_difference`, `step_first_order_gain`;
- `sgd_momentum`, `unit_rms_rescale`;
- `round_nearest_stall`.

**3b. Rule credit whose Lean statement has a premise that no `Stated` links** (`conditions()` is empty). The detection
is textual, over the generated Lean, so it is a candidate list for statement review. "Law" means moments or
independence of the inputs. "Bound" means an inequality, a nonvanishing, an existence or a monotonicity. Premises that
are equations or regularity conditions are counted, but not listed here.

| claim (#649 credit `rule`) | law | bound | read here | example premise |
|---|---:|---:|---|---|
| `independent_update_action` | 2 | 0 | yes | `∀ j, ∫ ω, D i j ω = 0` |
| `shortconv_window` | 2 | 0 | yes | `∀ j j', j ≠ j' → ∫ ω, w j ω * w j' ω = 0` |
| `contract_self_diagonal` | 4 | 0 | rule set ran | `∀ c, ∫ ω, x q c ω ^ 2 = s ^ 2` |
| `rms_norm_output`, `l2_norm_output` | 0 | 1 | yes | `∀ i, lo ≤ g i ^ 2` |
| `act_backward` | 0 | 1 | yes | `∀ i, x i ≠ 0` |
| `act_bounded_forward` | 0 | 1 | yes | `∀ i, \|x i\| ≤ R` |
| `normalized_update_operator` | 0 | 2 | yes | `∃ u, ‖u‖ = 1 ∧ m ≤ ‖U u‖²` |
| `linear_lookup` | 0 | 1 | yes | `ρ ≤ C N^s ∨ ρ ≤ C N^-u` |
| `sparse_rms` | 0 | 1 | yes | `∀ i, i ∉ T → a i = 0` |
| `key_position_null` | 0 | 4 | reader ran | `∀ i, ∑ j, p i j = 1`, `∀ j, x_j · v = c` |
| `fixpoint_bekic`, `fixpoint_least_candidate` | 0 | 4, 9 | reader ran | `Monotone F` |

Not read here, but flagged the same way:
- `hyper_depth_sum_coherent`, `max_norm_step`, `mlp_init_rate`, `mlp_init_rate_homogeneous`;
- `normalized_residual_forward`, `used_once_init_rate`.

On master, besides the shared rows, `residual_forward` (law), `weighted_sum_orthogonal` (law) and `delta_rule_unroll`
(bound) are flagged too. All three are rule-credited on master and not on #649.

**3c. Premises decided in Python** (class e, `Derivation.decided`, decision DERIVED). The law-reach check follows module
functions from the deciding site into an evaluation at an assumed input law (`predict`, quadrature, `_law`).

| obligation | decided by | rests on a law (mechanical) |
|---|---|---|
| `erasure within its contraction` (#649, K3; consequence `delta_rule_contraction`) | `DeltaRule.decided` | **yes**: `_erasure_contracts → _gauged_bounds → predict`, the unit gauge's constant at a unit-RMS Gaussian input, which no `Stated` names |
| `random backward independence`, `trained …` | `backward_scale.decided` | no |
| `grown update operator`, `crossed-fan inits held` | `solve.decide` | no |
| `multiplier scale bounds` (consequence `gain_forward`, `gain_backward`) | `Scale.decided` | no |
| `expert contrast`, `route crossing` | `Route.decided` | no |
| `re-selection bounded by the held change` (DeepSeek) | `Keymask.post_solve_premises` | no |
| `grown response unchecked` | `solve._latent_decided` | no |

**The brief's three cases:**
- `key_position_null` is caught by 3a. 3d adds that it is never charged.
- The keymask counts are caught by 3a. That the proof covers only part of the queries is a statement-coverage fact.
  The check sees only that the composition is Python.
- The delta-rule erasure premise is caught by 3c.

**3d. Claims a release derivation reads but never charges.** The claim's Python reader ran, but `claims_computed` did
not log the claim. It logs computing readings only, so a decision on `Claim.facts` is missed, and the claim never
enters `Derivation.claims_read` or `Verification.uncredited`.
- On master: `key_position_null` (undeclared, read via `.facts` in `Contract.invariance`), `norm_sign_equivariant`,
  `rope_pair_zero_cross_moment`, `slice_flip_zero_cross_moment`, `flat_singular_value` (HyperP) and `sign_step`. All
  of these are undeclared.
- Credited ones: `fixpoint_bekic`, `fixpoint_least_candidate`, `act_abs_forward`.
- Method-level only: the reader ran, but whether the branch that reads the claim ran is not checked.

## 4. Where the trace could not reach

- **Per-coefficient attribution.** Nothing maps a coefficient to the procedures or claims that decided it.
  `verification.verified` charges the whole derivation, and so does this trace. What is missing is a proved slicing:
  which LP rows and dual multipliers fix each coefficient, and which procedures produced those rows. Until that exists,
  every port moves all coefficients or none.
- **Branch granularity.** A function that starts is recorded, not the branch inside it that decided.
- **Native and generated code.** The trace does not see inside:
  - HiGHS, numpy and scipy;
  - `decimal` in `certified.py`;
  - torch and fx inside the frontend;
  - dataclass-generated `__eq__`/`__hash__`/`__init__` (`<string>`), which decide equality of exponent values.
- **Import-time values.** 213 engine functions run only at import, for example optimizer descriptors' memory classes.
  They are charged as a superset; the trace cannot tell which of them feed the derivation.
- **Claim reads.** Only `claims_computed`'s computing readings are logged (see 3d). Static readers come from
  `claim_readers`, which has an "unresolved" category for reads it loses.
- **Lean premises.** These are parsed from the generated Lean text, not elaborated. Only train runs record
  `credit.TOTAL`.
- **Port mapping.** It is from diff hunks, not semantics.
- **Not checked here:**
  - the full replicas;
  - the Llama proxies in `RELEASE_MODELS`;
  - the full-tier release (`--replicas full`).
- **Forks.** There were none (`os.register_at_fork` counted 0). Threads are covered, because `sys.monitoring` is
  global.

## Commands

Run from the repository root (the O6 rows from a #649 worktree, with `PYTHONPATH=.`):

```
python -m tools.verified_coverage trace deepseek_v41 --out results/coverage/deepseek_v41_adam.json
python -m tools.verified_coverage trace kimi_k3 --out results/coverage/kimi_k3_adam.json
python -m tools.verified_coverage trace kimi_k3 --optimizer hyperp --out results/coverage/kimi_k3_hyperp.json
python -m tools.verified_coverage break kimi_k3 tensor_engine/calculus.py:horizon_power --returns None --baseline results/coverage/kimi_k3_adam.json
python -m tools.verified_coverage break kimi_k3 tensor_engine/validate.py:misses --returns None --baseline results/coverage/kimi_k3_adam.json
python -m tools.verified_coverage credit --out results/coverage/credit_master.json
python -m tools.verified_coverage report --traces results/coverage/*_adam.json results/coverage/kimi_k3_hyperp.json --credits results/coverage/credit_master.json --ported results/coverage/ported_unique.json --out results/coverage/report.json
```

`ported_unique.json` maps each port PR's diff hunks to master functions, using the GitHub API. The one-off script that
builds it is not committed.
