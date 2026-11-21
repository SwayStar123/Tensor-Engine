# Round 2 Lean: a necessary condition for `prenorm_trained_half`'s stream bound (after the second referee)

Scope: BRIEF.md UPDATE item 5, then REFEREE2.md M9-M12. The round-1 Gram algebra is dropped; an earlier draft is
`WriteGram_v1_superseded.lean` in this folder (not delivered).

## Changes after REFEREE2

- M9: `half_unstable` is described as a necessary condition (given HDEPTH and k² κ D_prop ≤ P, a bounded stream has
  k² X_own bounded), not a converse; "the instability is formalised" is gone from the file header, docstrings and the
  claim's `statement`. The claim text's necessary condition is now the product ρ_own · (D_own / L) = O(1/L).
- M10: new `zero_last_pool` and `zero_last_half_unstable`, the latter proved **by applying `half_unstable`**
  (κ = 0, P = 0) on a class of `PNNet`s of any width with random first layers. It replaces `zero_last_stream_ge` and
  `zl_unstable` in the claim's conjunction. `zero_last_stream_ge` is deleted. `zl_unstable` is kept as a sanity
  instance of `zero_last_half_unstable` (so of `half_unstable`), in `EXTRA_THEOREMS` only.
- M11: `stream_proj_ge` is called a per-block-floor variant of the Cauchy-Schwarz step; no mention of Lemma W.
- M12: header and `used_by` say "consistent with `rules.depth_coherence`'s readings; it verifies no engine
  computation".
- S10: the unformalised sentence about the stream Jacobian is replaced by "that a sign step on one example produces
  it is not formalised". `bounds` stays undeclared (no engine credit), which is intended.

## Files (compared with 10d3cc7)

| File | Change |
|---|---|
| `formal/TensorEngine/Proofs/TrainedDeep/HalfUnstable.lean` | new, 766 lines |
| `tensor_engine/claims/trained_deep.py` | claim `prenorm_half_unstable_coherent_own`, 4 `EXTRA_THEOREMS`, 1 `LEAN_IMPORTS` entry |
| `formal/TensorEngine/Generated/TrainedDeep.lean`, `formal/TensorEngine/Axioms/TrainedDeep.lean` | regenerated (`python -m tensor_engine.claims --write`) |
| `formal/TensorEngine/Proofs/TrainedDeep.lean` | `prenorm_half_unstable_coherent_own_identity_holds` |

`git status --short` (against HEAD ba0a6de):
```
 M formal/TensorEngine/Axioms/TrainedDeep.lean
 M formal/TensorEngine/Generated/TrainedDeep.lean
 M formal/TensorEngine/Proofs/TrainedDeep.lean
 M formal/TensorEngine/Proofs/TrainedDeep/HalfUnstable.lean
 M tensor_engine/claims/trained_deep.py
```

## What is proved (namespace `TensorEngine.Rules.TrainedDeep`)

Model: `PNNet`. `propFam l = db l 2`, `ownFam l = db l 0 + db l 1 + db l 3`, s_j - s_0 = k Σ (prop_l + own_l)
(`ss_sub`). Pooled over E: `poolQ`, `poolD`, `poolX` (off-diagonal cross sum).

- `equicorrelated_coord`, `equicorrelated_ms`, `pool_gram`: Q = D + X, X ≤ (j-1) D, from the generated
  `equicorrelated_sum_identity` per coordinate. The headline uses only Q = D + X and D ≥ 0.
- `pool_sum_ge`, `stream_change_ge` (one size): Q_prop ≤ κ D_prop and X_own ≥ F give
  k² (F/2 - κ D_prop) ≤ E[1_E ms(s_L - s_0)] ≤ 2 E[1_E ms s_L] + 2 E[1_E ms s_0].
- `half_unstable`: HDEPTH's inequality at every prefix (constant κ), k² κ D_prop ≤ P, k² X_own unbounded give
  `¬ ∃ C, ∀ N ≥ 1, EQT E (ss (Lb N)) N ≤ C ∧ EQT E (ss 0) N ≤ C`.
- `scaled_own_ge`: k² L ≥ k0², D_own ≥ d L, X_own ≥ ρ0 (L-1) D_own give k² X_own ≥ ρ0 k0² d (L-1).
- `own_of_zero_last`, `pool_parallel`, `zero_last_pool`: second layers with W0 = 0, G = 0, ΔW = -η σ τ_lᵀ on E and
  amplitudes in [κmin, κmax]: prop = 0 (regular, every prefix sum 0), X_own ≥ κmin² E[1_E ms σ] L (L-1).
- `zero_last_half_unstable`: the above at every size, E[1_E ms σ] ≥ s0 > 0, k² L ≥ k0² > 0, depth unbounded:
  conclusion of `half_unstable`, obtained from `half_unstable`.
- `zl_unstable`: `zlNet` satisfies the hypotheses of `zero_last_half_unstable` (sanity instance).
- `stream_proj_ge` (one draw): cross(w, prop_l + own_l) ≥ a ≥ 0 for l < L gives k² (L a)² ≤ ms w · ms(s_L - s_0).

Claim conjunction: `stream_change_ge`, `half_unstable`, `zero_last_half_unstable`. `EXTRA_THEOREMS`:
`scaled_own_ge`, `poolReg_of_bound`, `stream_proj_ge`, `zl_unstable`.

## Build line and raw tail

```
cd /home/user/Tensor-Engine && export PATH="$HOME/.elan/bin:$PATH"
LEAN_NUM_THREADS=3 python tools/lean_cache.py build TensorEngine.Axioms.TrainedDeep
```
`build_part1.log` tail:
```
Build completed successfully (3490 jobs).
lean cache: uploaded 8 objects, 151617 bytes (179s)
lean cache: 2807 modules fetched, 8 objects uploaded
real	3m44.913s
exit 0
```
`cd formal && lake env lean TensorEngine/Proofs/TrainedDeep/HalfUnstable.lean` prints nothing. No `sorry`.
The cache tool uploads the built modules to the shared R2 cache (variables are set in this VM).

## `#print axioms` (`build_part1.log`, lines 688-746)

```
'TensorEngine.prenorm_half_unstable_coherent_own_identity_holds' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.scaled_own_ge' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.poolReg_of_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.stream_proj_ge' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Rules.TrainedDeep.zl_unstable' depends on axioms: [propext, Classical.choice, Quot.sound]
```

## Statement quality table

| Theorem | Bounds what | Hypotheses that can fail | Witness: what the Lean does | Prose overstates? |
|---|---|---|---|---|
| `stream_change_ge` | the engine's model (`PNNet` channel decomposition), on an event, one size | HDEPTH's inequality with the given κ (holds under the sign symmetry, open for real training); **X_own ≥ F** (a hypothesis; uninformative when F/2 ≤ κ D_prop); regularity (`PoolReg`, integrable 1_E ms s_L, s_0) | used by `half_unstable`; no separate instance | no |
| `half_unstable` | the model along sizes: no constant bounds `EQT E ss(Lb N)` (entry 7, prop_grown, of `M.q`, the quantity `prenorm_trained_half` bounds) | **HDEPTH at every prefix with a size-independent κ**; **hP: k² κ D_prop ≤ P**; **hgrow: k² X_own unbounded** (all of the coherence is here; false under `PNBase` at `muHalf`); regularity at every size | instantiated by `zero_last_half_unstable` (κ = 0, P = 0: HDEPTH and hP are met trivially, not exercised with κ > 0) | no: stated as a necessary condition; the proof is Q = D + X, D ≥ 0 and two parallelogram steps |
| `zero_last_half_unstable` | the model, a class of nets of any width | zero second init matrix and no grown part on E; **rank-one step -η σ τ_lᵀ (a hypothesis on `PNNet`'s data, the backward pass is not formalised)**; amplitude band with κmin > 0 (fails if a block's units are all dead on E); E[1_E ms σ] ≥ s0; k² L ≥ k0²; depth unbounded; regularity | `zl_unstable`: a member of the class, but width 1 and constant in ω (one point in law; at width 1 parallelism is automatic). **No Gaussian or width > 1 member is constructed**, so the class is shown nonempty only by a degenerate member | no, the docstring and the claim say so |
| `zl_unstable` | one explicit `PNNet` on any depth ray | k² L ≥ k0² > 0, depth unbounded | is itself the instance; degenerate as above | labelled a sanity instance; not in the claim's conjunction |
| `scaled_own_ge` | closed form | its three premises | none (algebra) | not a headline |
| `stream_proj_ge` | the model at one draw | the per-block floor cross(w, total_l) ≥ a | none in Lean | no: not Lemma W (no D, no J, model stream, per-block hypothesis) |
| `pool_gram` / `equicorrelated_ms` | closed form (claims.EQUICORRELATED_SUM for vectors, pooled) | L² entries | none needed | same content as `residual_depth_sums` (1)-(2) |

## Tests

```
python -m pytest -n 2 --dist loadfile --basetemp=<dir> -q tests/test_claims.py tests/test_claims_trained_deep.py \
  tests/test_claims_trained_deep_sym.py tests/test_lean_imports.py tests/test_lean_import_graph.py \
  -k "not lake_build_everything and not lean_proofs_check and not other_libraries and not project_imports_are_what_modules_use"
328 passed in 213.50s (0:03:33)
```
Log: `pytest_part1.log`. This includes `test_edit_rebuilds_only_its_users[TensorEngine.Rules.Delta]` (budget 33000;
`python tools/lean_import_graph.py --changed TensorEngine.Rules.Delta` gives 32993, master 32933).

Deselected, not verified (they need every module of the library built; a whole-library build was refused here):
`test_project_imports_are_what_modules_use`, `test_lean_proofs_check_against_the_generated_statements[*]`,
`test_lake_build_everything`, the other-library tests. `tests/test_formalization_map.py` was run in the previous
round: `test_every_symbol_a_disposition_names_exists` fails on master too (`selected_rms`), and its 5
`test_lean_dump_*` tests need the whole library.

## Limits

- `python tools/lean_imports.py --write` not run (whole library needed). Imports minimised by hand:
  `Mathlib.MeasureTheory.Integral.Bochner.Basic`, `Mathlib.Probability.Moments.Basic`, `TensorEngine.Proofs.Sums`,
  `TensorEngine.Proofs.TrainedDeep.Net`.
- No nondegenerate (Gaussian, width > 1) member of the zero-last-map class is constructed.
- The rank-one sign step is assumed as data; Theorem A's network version is not formalised.
- No numerical test for the claim; docs not edited; PART 2 (PR #372 bridge) not done.
