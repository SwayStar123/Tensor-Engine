# Round 3 Lean (target 4), after the independent review (REVIEW_LEAN3.md)

Base `origin/cl-train-v43` (10bb50f). Nothing committed or pushed by me. Logs are in this folder.

## Review items

| Item | Done | How |
|---|---|---|
| M1 witness sign | yes | `cohNet`'s step is now -(1/m) σ τ_lᵀ with σ = the signs of the readout's Gaussian row (`sg`, from `Zo`); `cohNet_data`, `coh_own`, `cohNet_unbounded`, `cohNet_base0` re-derived. The header of `Witness8.lean`, `HalfUnstable.lean` and the claim text say the model drops ΔW · (relu's change through the moved stream), that the theorem is about the model, and what the executed network does (numbers below) |
| M2 Adam ε | yes | `cohNet_base0`: b1 = 0, b2 = 1/2, **ε = 1**, t = 1, learning rate 2/m on the gradient σ τ_lᵀ (direction γ / (\|γ\| + 1) ∈ {±1/2, 0}; no 0/0). `mB = 2/m`, still `Upper … (width (-1))` |
| M3 test | yes | `test_independent_end_witness_stream_grows_with_depth` builds the stepped witness, runs it forward (executed) and computes the model's value; fails for σ = 1 (asserted as the negative control) |
| M4 wording, table | yes | claim's first sentence: "In the model `PNNet`, …"; table below is the reviewer's with the bold rows updated |
| S1 `evaluate_ind_aligned_eq` | removed | Lean-only strict-mode fact with no Python tie. (Reviewer's check, not mine: unstrict, the engine's default reading gives `res` change L^(1/2) at these scales, the witness's rate.) |
| S2 text | yes | statement 3478 → 2243 characters, `used_by` 532 → 302; `docs/formalization.md` bullet 7 → 4 lines |
| S3 duplicate test | removed | `test_independent_end_evaluation_is_the_lean_models`; the `_BUILTIN_SWEEPS` entry stays |
| S4 dead Lean | yes | removed `integrable_ind_ms`, `crossN_self`, `cast_sub_one_pos`, `ms_sub_le` (now `TrainedAttn.ms_sub`), the X ≤ (j - 1) D halves; `pool_gram` is Q = D + X only, proved directly (`sq_sum_integral`, `ms_sum_integral`; no longer through the generated EQUICORRELATED_SUM statement). `EXTRA_THEOREMS`: only `PNHDepth.toAdd` added |
| S5 comment | yes | one sentence, current figures |
| S6 threshold | yes | claim text: "below 1/4 from about N = 300; the Lean proof uses 12800" |
| S7 `PNHDepth.toAdd` | dropped from the conjunction, kept as an extra | Not the preferred option. Stating the headline under `PNHDepth` would leave the headline with no instance: the witness meets `PNHDepthAdd` directly and has no `Gs` (that needs the operator-norm event). Say if you want it the other way |

## Executed against model on the new witness

N = L - 1, width = depth = L, k = N^(-1/2); means over 3 seeds (my run; the reviewer's `sim.py` single seed gave executed
4.8 / 19.7 / 30.8 for random signs):

| L | model ms(s_L) | executed ms(x_L - x_0), σ = readout signs | executed, σ = 1 (old witness) |
|---|---|---|---|
| 32 | 2.76 | 2.72 | 0.79 |
| 64 | 5.15 | 4.71 | 0.91 |
| 128 | 10.5 | 9.18 | 0.98 |
| 256 | 20.7 | 18.2 | 1.00 |
| 512 | 41.2 | 34.4 | 1.00 |

Numerical only. Smallest block amplitude 0.16-0.23 (event floor 1/64).

## Files (`git diff --stat 10bb50f -- formal tensor_engine tests docs tools`)

```
 docs/formalization.md                              |   4 +
 formal/TensorEngine/Axioms/TrainedDeep.lean        |   2 +
 formal/TensorEngine/Generated/TrainedDeep.lean     |  30 ++
 formal/TensorEngine/Proofs/TrainedDeep.lean        |   7 +
 .../Proofs/TrainedDeep/HalfUnstable.lean           | 175 ++++++++
 .../TensorEngine/Proofs/TrainedDeep/ModelInd.lean  |  18 +
 .../TensorEngine/Proofs/TrainedDeep/ReluTail.lean  | 125 ++++++
 .../Proofs/TrainedDeep/StreamGram.lean             | 414 +++++++++++++++++++
 .../TensorEngine/Proofs/TrainedDeep/Witness8.lean  | 444 +++++++++++++++++++++
 formal/TensorEngine/Rules/PreNormInd.lean          |  20 +
 formal/TensorEngine/Rules/Protocol.lean            |   8 +-
 tensor_engine/claims/trained_deep.py               |  71 +++-
 tests/rulecheck_differential_shared.py             |   6 +-
 tests/test_claims_trained_deep.py                  |  53 ++-
 tests/test_lean_import_graph.py                    |  11 +-
 15 files changed, 1374 insertions(+), 14 deletions(-)
```
`git status --short` (against the orchestrator's latest snapshot):
```
 M docs/formalization.md
 M formal/TensorEngine/Axioms/TrainedDeep.lean
 M formal/TensorEngine/Generated/TrainedDeep.lean
 M formal/TensorEngine/Proofs/TrainedDeep.lean
 M formal/TensorEngine/Proofs/TrainedDeep/HalfUnstable.lean
 M formal/TensorEngine/Proofs/TrainedDeep/ModelInd.lean
 M formal/TensorEngine/Proofs/TrainedDeep/Witness8.lean
 M tensor_engine/claims/trained_deep.py
 M tests/test_claims_trained_deep.py
 M tests/test_lean_import_graph.py
```

## The claim: `prenorm_independent_end_coherent_own`

`conditional_on=(DEPTH_SUM,)`, `witness=History.DRAW_DEPENDENT`, `terms=()`, `bounds` undeclared, `used_by` "No rule
reads it: research on the independent end …". Conjuncts:
1. `half_unstable`: `PoolReg` for the prop and own families, integrable 1_E ms s_L and 1_E ms s_0, `PNHDepthAdd M Lb E`,
   k² X_own unbounded along the sizes ⟹ `¬ ∃ C, ∀ N ≥ 1, EQT E ss_L N ≤ C ∧ EQT E ss_0 N ≤ C`.
2. `EvaluatesTo 1 PreNorm.opsInd PreNorm.valsInd` and `valsInd[7]? = some (one, none, none, some one, some one)`.
3. `PNBase0 cohNet Lb A r (width (-1)) (depth (-1/2))`.
4. `cohNet_data`: W0_A = N^(-1/2) Z_a; W0_B = 0, G_B = 0, ΔW_B = -(1/m) (if 0 ≤ Zo_0,i then 1 else -1) 1[a_l,j > 0].
5. P(cohEventᶜ) ≤ L exp(-m/40) for N ≥ 1.
6. For every measurable E' with P(E'ᶜ) ≤ 1/4 from N = 12800 on:
   `∃ v, valsInd[7]? = some v ∧ ¬ ChangeR A r (cohNet.q E' Lb 7) v`.

Extra: `PNHDepth.toAdd` (`Gs`, uS ≤ 0, 0 ≤ ε, `UB (k² L) 0`, `PNHDepth` ⟹ `PNHDepthAdd`; uses `ms_db_prop_le`:
ms prop_l ≤ 36 gB (gA + tA)). No `hP`, no alpha = 1/2 gains.

Engine tie: `derive_for(prenorm_mlp_stack(None), ADAM, Assumptions(depth_coherence=Coherence.INDEPENDENT))` gives
res factor L^(-1/2), `W_a` / `W_b` lr n^-1, final `res` = [1, None, None, 1, 1]; `PreNorm.opsInd` reproduces it
(`evaluates_ind`, `decide +kernel`); `sweep_builtin name=prenorm_stack_ind_adam` answers exactly the shared
machinery's expected string (`builtin_check.py`, rerun on the final exe).

## Build lines and raw tails

```
cd /home/user/Tensor-Engine && export PATH="$HOME/.elan/bin:$PATH"
LEAN_NUM_THREADS=3 python tools/lean_cache.py build                       # build_full3.log
LEAN_NUM_THREADS=3 python tools/lean_cache.py build rulecheck TwoStepCert
```
`build_full3.log` tail:
```
Build completed successfully (6359 jobs).
lean cache: uploaded 14 objects, 156635 bytes (158s)
lean cache: 2822 modules fetched, 14 objects uploaded

real	3m38.603s
```
exe / TwoStepCert: `Build completed successfully (3777 jobs).`

From source (`from_source3.log`):
```
lake env lean TensorEngine/Rules/PreNormInd.lean: exit 0, 1 s, 0 output lines
lake env lean TensorEngine/Proofs/TrainedDeep/StreamGram.lean: exit 0, 4 s, 0 output lines
lake env lean TensorEngine/Proofs/TrainedDeep/HalfUnstable.lean: exit 0, 4 s, 0 output lines
lake env lean TensorEngine/Proofs/TrainedDeep/ReluTail.lean: exit 0, 4 s, 0 output lines
lake env lean TensorEngine/Proofs/TrainedDeep/ModelInd.lean: exit 0, 4 s, 0 output lines
lake env lean TensorEngine/Proofs/TrainedDeep/Witness8.lean: exit 0, 5 s, 0 output lines
```
`grep -c "sorry\|native_decide"` on the six files: 0 each. Not run: `--no-cache`.

## `#print axioms` (`build_full3.log`, lines 14770-14772, 14842)

```
'TensorEngine.prenorm_independent_end_coherent_own_identity_holds' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
'TensorEngine.Rules.TrainedDeep.PNHDepth.toAdd' depends on axioms: [propext, Classical.choice, Quot.sound]
```
The claim's proof term is `⟨half_unstable, evaluates_ind, rfl, cohNet_base0, cohNet_data, cohEvent_compl_le,
cohNet_not_changeR⟩`, so `zero_last_half_unstable`, `stream_change_ge`, `stdPi_relu_tail`, `amp_tail`,
`cohNet_unbounded` are covered by the first line.

## Statement quality table (PR body; the reviewer's, with the rows M1/M2 changed)

| Statement | Bounds what | Hypotheses that can fail | Witness nondegenerate? | Prose overstates? |
|---|---|---|---|---|
| `half_unstable` (1) | the model `PNNet`, along sizes | k² X_own unbounded (all the content; false at the alpha = 1/2 rule); `PNHDepthAdd` (unproved for a depth-free step); L² regularity | only `cohNet`, prop = 0: HDEPTH never exercised with prop ≠ 0 | no |
| `evaluates_ind`, `valsInd[7]` (2) | the Lean rule model's evaluation, equal to `derive_for`'s by the differential test | none | n/a | no |
| `cohNet_base0` (3) | the witness's data against upper-bound scales | none | random through Z_a (L m n coordinates) and the readout row's signs; width ⌈N⌉ + 1; ray width = depth, so width^-1 and depth^-1 are the same function of N; W_B init 0; lr 0 on three of four groups; Adam with ε = 1, lr 2/m | no |
| `cohNet_data` (4) | definitions | none | the gradient σ τ_lᵀ is data: no loss, no backward pass | no |
| `cohEvent_compl_le` (5) | P(some block's mean relu ≤ 1/64) ≤ L exp(-m/40) | none | below 1 from N ≈ 220, below 1/4 from N ≈ 290 (reviewer's figures); Lean's 1/4 threshold 12800 is loose, not astronomical | no |
| `cohNet_not_changeR` (6) | the model's stream entry of `cohNet` against entry 7, on any measurable event of probability ≥ 3/4 from 12800 on | none beyond that | **model only: the model drops ΔW · d relu. On this witness the executed stream change grows too (4.7 / 18 / 34 against the model's 5.2 / 21 / 41 at L = 64 / 256 / 512, numerical, not proved); with σ = 1 it stays below 1 while the model grows the same.** Not instantiated at `PNEvent`; one step | no: first sentence says "in the model `PNNet`" |
| `PNHDepth.toAdd` (extra) | the model: k² D_prop = O(1) under a pre-norm | `Gs` on E, k² L = O(1) | no instance; nothing else in the claim uses it | no, the text says so |
| `zero_last_half_unstable` (not listed, in the proof) | the model, zero-last class | rank-one step as data; amplitude floor on E for every block | `cohNet` | no |

Remaining objections: HDEPTH is not exercised with prop ≠ 0 (needs HDEPTH for depth-free forcings; `hdepth_of_flow`
needs `hLU`, false there); the step is data (for a zero last init map the true first sign step has left factor
sign(δ), common to the blocks; taking it to be the readout row's signs is prose); everything is about the model;
the embedding is constant, so the witness is not `PNIsGauss`; the claim moves no coefficient (it shows the stated
"asserted depth coherence" assumption is load-bearing).

## Tests

```
python -m pytest -n 2 --dist loadfile --basetemp=<dir> -q tests/test_claims.py tests/test_claims_trained_deep.py \
  tests/test_claims_trained_deep_sym.py tests/test_lean_imports.py tests/test_lean_import_graph.py \
  tests/test_formalization_map.py
7 failed, 482 passed in 259.15s (0:04:19)
```
Log `pytest_all3.log`, on the full build, nothing deselected. Failures:
- six in `tests/test_formalization_map.py` (five `KeyError: 'kappa limit readout'`,
  `test_every_symbol_a_disposition_names_exists` on `'selected_rms'`): fail on a clean v43 worktree (reviewer's run);
- `tests/test_lean_import_graph.py::test_project_imports_are_what_modules_use`:
  `{'TensorEngine.Proofs.Fixpoint.Defs': ([], [], ['Mathlib.Order.CompleteLattice.Basic'])}`; `Proofs/Fixpoint` is
  untouched (attribution by diff: the test needs a build, nobody ran it on clean v43).
`test_edit_rebuilds_only_its_users[TensorEngine.Rules.Delta]` passes only because of the budget raise (below).

New tests in `tests/test_claims_trained_deep.py`: `test_independent_end_scales_are_the_derived_rules`,
`test_independent_end_witness_stream_grows_with_depth` (alone: `2 passed, 6 deselected in 2.58s`). The second asserts:
amplitudes > 1/64; the model's slope in L within 0.15 of 1 (the Lean bound's rate at k² L = 1); executed > half the
model's at each depth and executed slope > 0.7; with σ = 1 executed < 1.05 while the model > 2.

Not run: the rulecheck differential suites that consume `_BUILTIN_SWEEPS`, the full pytest, behaviour dumps.

## Imports and budgets

`python tools/lean_imports.py --write` on the final full build (`lean_imports3.log`): no change; exits 1 on v43's
report-only `Proofs.Fixpoint.Defs` line.

| Module | clean v43 | this tree | budget |
|---|---|---|---|
| `Rules.Delta` | 33046 | 33105 | 33000 on v43 (exceeded there); 34000 here |
| `Rules.Model` | 29748 | 29807 | 30000 |
| `Rules.Forward` | 32329 | 32388 | 33000 |
| `Rules.Backward` | 2496 | 2498 | 3000 |
| `Ops.Norm` | 48209 | 48867 | 49000 |
| `Generated.Norm` | 26096 | 26754 | 27000 |

The Delta raise belongs to the train: drop the hunk if the train fixes its baseline first.

## Not done

- No instance with prop ≠ 0; no backward pass; no Gaussian embedding; no instance at `PNEvent`; `PNHDepth.toAdd` has
  no instance.
- The executed network's growth on the witness is numerical only.
- `--no-cache` build; full pytest; rulecheck differential suites.
- A second independent review of this revision.
