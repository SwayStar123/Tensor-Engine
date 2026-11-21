# Round 2 Lean: the alpha = 1/2 multiplier is unstable under a coherent own channel

Scope follows the replaced target (BRIEF.md UPDATE, item 5): one headline about the engine's model `PNNet`, the
converse of `stream_half` / `prenorm_trained_half`. The round-1 Gram algebra (rho, HDEPTH iff, HORTH, split) was
dropped; the superseded draft is `WriteGram_v1_superseded.lean` in this folder (compiled, not delivered).

## Files (all under the repo, compared with 10d3cc7)

| File | Change |
|---|---|
| `formal/TensorEngine/Proofs/TrainedDeep/HalfUnstable.lean` | new, 766 lines |
| `tensor_engine/claims/trained_deep.py` | claim `prenorm_half_unstable_coherent_own`, 3 `EXTRA_THEOREMS`, 1 `LEAN_IMPORTS` entry |
| `formal/TensorEngine/Generated/TrainedDeep.lean` | regenerated (`python -m tensor_engine.claims --write`) |
| `formal/TensorEngine/Axioms/TrainedDeep.lean` | regenerated |
| `formal/TensorEngine/Proofs/TrainedDeep.lean` | `prenorm_half_unstable_coherent_own_identity_holds` |

`git status --short` at the end (the coordinator committed WIP snapshots of the rest, last one 142418f):
```
 M formal/TensorEngine/Axioms/TrainedDeep.lean
 M formal/TensorEngine/Proofs/TrainedDeep/HalfUnstable.lean
 M tensor_engine/claims/trained_deep.py
```
`git diff 10d3cc7 --stat`: Axioms +4, Generated +55, Proofs/TrainedDeep.lean +7, HalfUnstable.lean +766,
trained_deep.py +93 -2.

## What is proved (namespace `TensorEngine.Rules.TrainedDeep`)

Model: `PNNet` (Net.lean). `propFam l = db l 2` (through the init map, read independent by `rules.depth_coherence`),
`ownFam l = db l 0 + db l 1 + db l 3` (read aligned). `ss_sub`: s_j - s_0 = k Σ_(l<j) (prop_l + own_l).
Pooled over E: `poolQ` = E[1_E ms(Σ v_l)], `poolD` = Σ E[1_E ms v_l], `poolX` = Σ_(l≠l') E[1_E cross(v_l, v_l')].

- `equicorrelated_coord`, `equicorrelated_ms`, `pool_gram`: Q = D + X and X ≤ (j-1) D, by applying the generated
  `equicorrelated_sum_identity` (claims.EQUICORRELATED_SUM) per coordinate. Used by the headline.
- `pool_sum_ge`: Q_a ≤ κ D_a and X_b ≥ F give Q_(a+b) ≥ F/2 - κ D_a.
- **`stream_change_ge`** (one size): HDEPTH's inequality for prop (κ) and X_own ≥ F give
  k² (F/2 - κ D_prop) ≤ E[1_E ms(s_L - s_0)] ≤ 2 E[1_E ms s_L] + 2 E[1_E ms s_0].
- **`half_unstable`** (along the sizes): HDEPTH (the literal body of `PNHalf0.hdepth` with its κ), k² κ D_prop ≤ P,
  and k² X_own unbounded give `¬ ∃ C, ∀ N ≥ 1, EQT E (ss (Lb N)) N ≤ C ∧ EQT E (ss 0) N ≤ C`.
- `scaled_own_ge`: k² L ≥ k0², D_own ≥ d L, X_own ≥ ρ0 (L-1) D_own give k² X_own ≥ ρ0 k0² d (L-1).
- `stream_proj_ge` (one draw, projection form from HORIZON.md Lemma W): cross(w, prop_l + own_l) ≥ a ≥ 0 for all
  l < L gives k² (L a)² ≤ ms w · ms(s_L - s_0). No pooling, no HDEPTH.
- `own_of_zero_last`: second layer W0 = 0, G = 0, ΔW = -η σ τᵀ gives prop_l = 0 and
  own_l = (η k_B Σ_j τ_j relu(a_l + da_l,S)_j) · (-σ).
- `pool_parallel`: v_l = c_l σ on E with κmin ≤ c_l ≤ κmax gives X ≥ κmin² s L (L-1), κmin² s L ≤ D ≤ κmax² s L,
  X ≥ (κmin/κmax)² (L-1) D, s = E[1_E ms σ].
- **`zero_last_stream_ge`**: the two combined on `PNNet`:
  k² κmin² s L (L-1) / 2 ≤ 2 E[1_E ms s_L] + 2 E[1_E ms s_0].
- **`zl_unstable`**: `zlNet` (width 1, deterministic, zero last maps, step -1) on any depth ray with k² L ≥ k0² > 0
  and unbounded depth has no uniform bound on E ms s_L.

The claim `prenorm_half_unstable_coherent_own` is the conjunction of `stream_change_ge`, `half_unstable`,
`zero_last_stream_ge`, `zl_unstable`. `scaled_own_ge`, `poolReg_of_bound`, `stream_proj_ge` are `EXTRA_THEOREMS`
(axiom-scanned, not in the generated statement: see "Limits", import-graph budget).

No contradiction with `prenorm_trained_half`: there the own changes carry depth^(-1/2) (`valsHalf`), so D_own per
block shrinks and k² X_own stays bounded. The theorem says a depth-independent own step with a correlation floor
breaks it.

## Build lines and raw output

```
cd /home/user/Tensor-Engine && export PATH="$HOME/.elan/bin:$PATH"
LEAN_NUM_THREADS=3 python tools/lean_cache.py build TensorEngine.Axioms.TrainedDeep
```
Full log: `build_part1.log` (this folder). Tail:
```
Build completed successfully (3490 jobs).
lean cache: uploaded 6 objects, 118973 bytes (156s)
lean cache: 2807 modules fetched, 6 objects uploaded
real	3m18.597s
exit 0
```
Dependencies were first unpacked with
`python tools/lean_cache.py build TensorEngine.Proofs.TrainedDeep.ThmHalf TensorEngine.Proofs.Sums
TensorEngine.Proofs.RuleBundles.Residual TensorEngine.Proofs.TrainedDeep.ThmHalfSym` (`build_deps.log`:
"Build completed successfully (3307 jobs)", exit 0). The file alone:
`cd formal && lake env lean TensorEngine/Proofs/TrainedDeep/HalfUnstable.lean` prints nothing (no warnings).
`grep -c sorry HalfUnstable.lean` = 0. Note: `lean_cache.py build` uploads the built modules to the shared cache
(R2 variables are set in this VM); three targeted builds did so.

## `#print axioms` (from `build_part1.log`, lines 688-745)

```
'TensorEngine.prenorm_half_unstable_coherent_own_identity_holds' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.scaled_own_ge' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.poolReg_of_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.stream_proj_ge' depends on axioms: [propext, Classical.choice, Quot.sound]
```
The claim's proof term applies `stream_change_ge`, `half_unstable`, `zero_last_stream_ge`, `zl_unstable`, so their
axioms are covered by the first line. All other lines of `Axioms/TrainedDeep.lean` are unchanged and standard.

## Statement quality table

| Theorem | Bounds what | Hypotheses; which can fail | Witness nondegenerate? | Prose overstates? |
|---|---|---|---|---|
| `stream_change_ge` | the engine's model (`PNNet` channel decomposition of the change), lower bound on E[1_E ms(s_L - s_0)], on an event | `PoolReg` for prop and own, integrable 1_E ms s_L, 1_E ms s_0: regularity, hold for measurable vectors bounded on E (`poolReg_of_bound`). HDEPTH at j = L: holds under the sign symmetry, open for real training. **X_own ≥ F: a hypothesis, not proved for a Gaussian init or real training** (for a trained net it is Theorem A's content in the width limit). F is any real, so the statement is never vacuous, only uninformative when F/2 ≤ κ D_prop | `zero_last_stream_ge` meets every hypothesis with F > 0 | No. It is a statement about the model's `ss`, not the executed trained stream |
| `half_unstable` | the model, along sizes: no uniform bound on `EQT E ss(Lb N)`, the quantity `prenorm_trained_half` bounds (entry 7, prop_grown, of `M.q`) | as above for every N ≥ 1; k² κ D_prop ≤ P (the engine's own alpha = 1/2 conclusion gives it); `hgrow`: k² X_own unbounded. `hgrow` is about the own channel's pair sum, the conclusion about the stream: different objects, linked by `pool_gram` and Cauchy-Schwarz. `hgrow` fails under `PNBase` at `muHalf` (own changes shrink), as it must | `zl_unstable` (growing depth ray), which goes through `zero_last_stream_ge` | "the conclusion of `prenorm_trained_half` for the stream fails" is exact only in the sense "no constant bounds both E ms s_L and E ms s_0"; stated with a constant, not with `UB _ 0` (equivalent at exponent 0) |
| `scaled_own_ge` | closed form linking the three depth-free premises to `hgrow` | all three are hypotheses | n/a (algebra) | No. Not a headline |
| `stream_proj_ge` | the model at one draw, every width and depth | cross(w, total_l) ≥ a for every block: a hypothesis, measurable on a run; true exactly in the zero-last-map instance with w = -σ | not instantiated in Lean (the instance uses the pooled route) | No |
| `own_of_zero_last` | the model's block: exact formula | W0_B = 0, G_B = 0 (first step), ΔW_B = -η σ τᵀ. The rank-one sign form is what a sign step on one example gives when the stream Jacobian is the identity; that derivation (backward pass, `adamDir`) is **not** formalised: `PNNet` takes ΔW as data | yes (`zlNet`) | The header says "a sign step on one example": the Lean hypothesis is the matrix form only |
| `zero_last_stream_ge` | the model, finite width, no limit | the three matrix conditions on E, κmin ≤ c_l ≤ κmax with κmin > 0 (needs Σ_j τ_j relu(...)_j bounded below: fails if a block's units are all dead), regularity | `zlNet` | No |
| `zl_unstable` | an explicit `PNNet` on any depth ray | k² L ≥ k0² > 0, depth unbounded | **Deterministic and width 1**: every draw gives the same network, E = univ. Honest reason: the instability is pathwise, randomness plays no part; a Gaussian-init instance needs the width limit (target 1), not attempted. Depth grows, the history is nonzero (step -1) | No, the docstring says deterministic, width 1 |
| `pool_gram` / `equicorrelated_ms` | closed form: claims.EQUICORRELATED_SUM for vectors, pooled on an event | L² entries | n/a | Same content as `residual_depth_sums` (1)-(2); kept because the headline uses it and it consumes the generated statement |

Statements whose hypothesis is their conclusion: none kept (`offdiag_floor_pooled`-style lemmas are gone).

## Tests run

```
python -m pytest -n 2 --dist loadfile --basetemp=<dir> -q tests/test_claims.py tests/test_lean_imports.py \
  tests/test_lean_import_graph.py tests/test_formalization_map.py tests/test_claims_trained_deep.py \
  tests/test_claims_trained_deep_sym.py -k "not lake_build_everything and not lean_proofs_check and not other_libraries"
2 failed, 368 passed, 5 errors in 240.16s (0:04:00)
```
Log: `pytest_part1.log`. The failures and errors:
- `test_formalization_map.py::test_every_symbol_a_disposition_names_exists` (`selected_rms`): fails on master 3e44c25
  too (checked in a clean worktree: `1 failed in 5.62s`). Not from this change.
- `test_lean_import_graph.py::test_project_imports_are_what_modules_use` and the 5 `test_lean_dump_*` errors: they run
  `lake env lean` over every module of the library and need all of it built. Only the closure of
  `Axioms.TrainedDeep` is built here; a whole-library build was refused by the session's permission layer (and the
  brief says not to build it). **Not verified.**
- Passing and relevant: `test_generated_lean_is_current`, `test_no_stale_generated_files`,
  `test_every_lean_file_is_reachable_from_a_lake_root`, `test_used_by_references_resolve`,
  `test_edit_rebuilds_only_its_users[*]`, `test_lean_files_use_narrow_mathlib_imports`, the claims' prose nets.

## Limits and things not done

- `python tools/lean_imports.py --write` was not run to completion (same whole-library requirement). Imports were
  minimised by hand: `Mathlib.MeasureTheory.Integral.Bochner.Basic`, `Mathlib.Probability.Moments.Basic`,
  `TensorEngine.Proofs.Sums`, `TensorEngine.Proofs.TrainedDeep.Net`. Run the tool on a full build before merging.
- The `lean`-marked claim tests (`test_lean_proofs_check_against_the_generated_statements[TrainedDeep]`) were not run:
  their fixture scans every area. The build log above is the evidence for this area.
- Import-graph budget: `test_edit_rebuilds_only_its_users[TensorEngine.Rules.Delta]` has budget 33000 lines; master is
  at 32933, this change brings it to **32999**. To fit, `scaled_own_ge` and `stream_proj_ge` are not in the generated
  claim statement. One more line downstream of `Rules.Delta` breaks that test.
- No numerical test was added for the new claim (no `tests/test_claims_trained_deep_unstable.py`).
- PART 2 (bridge to PR #372's Flow.lean) not done: optional after the re-scope, and Flow's content (HDEPTH from an
  init Hölder bound) is on the upper-bound side.
- Theorem A's network version and the backward-pass derivation of the rank-one sign step are not formalised.
- The model caveat stands: `db`, `ss` are the engine's channel decomposition, which drops second-order terms; nothing
  here is about the executed trained activations.
- `docs/formalization.md` / `docs/todo.md` / `docs/done.md` not edited.
