# Review: `prenorm_independent_end_coherent_own` (HEAD 7b4a8ed on cl-train-v43 10bb50f)

Verdict: builds, no `sorry`, not vacuous, the engine tie is real. **Not fit to merge**: the witness is the one
choice of sign for which the executed network does the opposite of what the claim's headline says, and its "Adam
step" rests on Lean's 0/0 = 0. Both are fixed by small edits. Fit for a draft PR once the table below replaces the
author's.

## MUST-FIX

**M1. On the witness the executed network satisfies the bound the claim says is violated.**
`Witness8.lean:39-46` (`layE1`, `layB0`, `cohNet`): stream x_0 = +1, step ΔW_B = -(1/m) 1 τ_lᵀ, so every block pushes
the stream along -1, against itself.
- The model `PNNet` evaluates the own change at the base point: `linChg` channel 0 is `k ΔW x + k ΔW dx_S + k G dx_S`
  (`Net.lean:36`). The term ΔW · (change of relu through the moved stream) is in no channel. In `cohNet` that dropped
  term is the whole dynamics: the trained network is x_(l+1) = x_l - k amp_l √2 x_l / √(x_l² + 1) (for x_l > 0), which
  decays to 0 and stops.
- Measured (`sim.py`, the stepped network run forward, W_B = ΔW_B):

  | L | model ms(s_L) | executed ms(x_L - x_0), witness sign | executed, step +(1/m) 1 τᵀ | executed, σ = random signs |
  |---|---|---|---|---|
  | 64 | 5.3 | 0.91 | 8.6 | 4.8 |
  | 256 | 20.3 | 0.996 | 36.0 | 19.7 |
  | 512 | 41.3 | 1.000 | 74.9 | 30.8 |

- So `cohNet_unbounded` / `cohNet_not_changeR` are true of the model and false of the network the model stands for:
  the executed stream change is ≤ 1 at every size, inside entry 7 of the evaluation. The claim's "Scope: the model's
  channel decomposition, not the executed network" does not say this; a reader takes the witness as an example of the
  unsafe case. Under the bar this is a degenerate witness, and a non-degenerate one is reachable.
- Fix: change the step's left factor so the stream does not move against itself. Either ΔW_B = +(1/m) 1 τ_lᵀ (gradient
  -1 τᵀ; one sign in `layB0`, `coh_own`, `cohNet_data`, `cohNet_base0`), or better σ = sign of the readout row
  (`Zo`, d3 = 1): that is the true first sign step's left factor for a zero last init map (δ is the same for every
  block), it is random, and it is not parallel to x_0. `zero_last_half_unstable` already takes a general σ with
  E[1_E ms σ] ≥ s0. State in the claim text that the model drops ΔW · d relu, and that the witness is chosen so the
  executed network grows too (numerical, not proved).

**M2. The witness's "Adam step with ε = 0" uses 0/0 = 0.**
`Witness8.lean:386-397`: `PNAdam` is given ε = 0 and gradient g_ij = τ_l,j ∈ {0, 1}; `adamDir_frozen` gives
γ / (|γ| + ε), which at an inactive unit is 0 / 0, closed by `split_ifs <;> simp` (`div_zero`). Real Adam at ε = 0 on
a zero gradient entry is NaN, not 0. About half of the entries are in this case.
- Fix: ε = 1 and ηB = 2/m (direction τ / 2, same ΔW, `mB` still width^-1). Then drop "(eps = 0, learning rate 1/m)"
  from the claim text, `Witness8.lean:1-9` and `cohNet_base0`'s docstring.

**M3. `test_independent_end_witness_stream_grows_with_depth` does not test the witness.**
`tests/test_claims_trained_deep.py:101-112` computes `amp.sum() ** 2 / L` from fresh Gaussians: the closed form the
Lean proof already has, a reimplementation (CLAUDE.md: validate the shipped path; tests must test what they claim). A
forward pass of the stepped network fails this test's claim for the witness as written (M1).
- Fix: after M1, build the stepped stack (the test file already has `PrenormStack`), run it, and assert the executed
  stream change's slope; keep the amplitude floor check.

**M4. Statement-quality table and prose must carry M1/M2** (table below). The headline "The independent reading of a
depth-free own channel is unsafe when the own changes are coherent" is proved for the model only; say "in the model
`PNNet`" in the first sentence, not in a scope note 3000 characters later.

## SHOULD-FIX

- S1. `evaluate_ind_aligned_eq` prose ("the same scales have no evaluation", docs: "ALIGNED refuses these scales") is
  strict-mode wording. The Lean statement is `evaluateStreams true … = none`. The engine, unstrict, evaluates these
  scales under the default reading and gives `res` = [1, None, None, 1, L^(1/2)] (checked: `solve._evaluated` on the
  derived graph with `depth_coherence` reset to the default). That is the witness's rate (ms ~ L). Say "the strict
  evaluation fails; unstrict, the coherent reading gives depth^1/2, the rate the witness has". Nothing ties the Lean
  `none` to Python; either add the unstrict value as a kernel fact covered by a builtin, or say it is Lean-only.
- S2. The claim text is 3478 characters plus a 532-character `used_by` (the area's longest `used_by`; neighbours of
  the same kind, the witness claims, are 1400-1900). It repeats the proof route ("two parallelogram steps",
  "E exp(-relu g)"-style detail, lemma names). Cut to: what is proved (model), the four parts in one sentence each,
  the witness's data, the scope. `docs/formalization.md`'s bullet (7 lines) can lose its second half likewise.
- S3. `tests/test_claims_trained_deep.py::test_independent_end_evaluation_is_the_lean_models` duplicates what the new
  `_BUILTIN_SWEEPS` entry already checks in the rulecheck differential suite (the full answer string, not only
  `vals`). Keep one. The author did not run that suite; I ran the exe by hand (VERIFIED), not the suite.
- S4. Dead / duplicated Lean:
  - `StreamGram.lean:225` `integrable_ind_ms`: no use anywhere;
  - `pool_gram`'s second conjunct (X ≤ (j - 1) D), and with it `equicorrelated_coord`'s and `equicorrelated_ms`'s
    second halves and `cast_sub_one_pos`: only `.1` is ever used (`pool_sum_ge`). `pool_gram` is in
    `EXTRA_THEOREMS`, so the unused half is published;
  - `ms_sub_le` restates `ms_add_le` (`Proofs/TrainedRules/SplitBasic.lean:26`) with a sign;
  - `EXTRA_THEOREMS` lists `zero_last_half_unstable`, `amp_tail`, `stdPi_relu_tail`, `cohNet_unbounded`, all of which
    the claim's proof term already depends on through `cohNet_not_changeR` / `cohEvent_compl_le`. They add four
    `#print axioms` lines and no information.
- S5. `tests/test_lean_import_graph.py` comment: Ops.Norm is 48855 on this tree, not 48856. The comment block is now
  nine lines of measurement history; the last sentence is enough.
- S6. The 12800 threshold. The bound L exp(-m/40) is real and below 1 from N ≈ 220, below 1/4 from N ≈ 290; only the
  Lean route (`quadratic_le_exp_of_nonneg`) needs 12800. Not astronomical, and the conclusion is asymptotic, so it
  passes the bar; the claim text should say "the bound is below 1/4 from about N = 300; the Lean proof uses 12800".
- S7. `PNHDepth.toAdd` has no instance and `half_unstable`'s HDEPTH hypothesis is met only with prop = 0. Conjunct 2 is
  then a lemma nothing in the claim uses. Either move it to `EXTRA_THEOREMS` or keep it and say so (the text does).

## The referee's seven items

| # | Item | Verdict |
|---|---|---|
| 1 | Rebase on a train holding #372, regenerate, re-measure, imports | **MET.** Stated on v43's `PNHDepth` / `PNHDepthAdd`; staleness tests pass; `test_lean_imports.py` passes; budgets re-measured (section "Budget") |
| 2 | Restate against `PNHDepth` / `PNHDepthAdd`, no `hP`, no "literal body" | **MET.** `half_unstable` takes `PNHDepthAdd M Lb E`; `PNHDepth.toAdd` derives k² D_prop = O(1) from `ms_db_prop_le` (sound: du_2 = 0, ms du_3 ≤ 4); no `hP`; the phrase is gone |
| 3 | Gaussian width-n member of the zero-last class | **MET in form, NOT MET in substance.** `cohNet` is random (the L m n entries of Z_a enter through amp_l; everything else is constant in ω) and of width ⌈N⌉ + 1. But see M1 (the executed network is bounded on it) and M2 |
| 4 | Engine computation in `terms` / `bounds`, or say no rule reads it | **MET** by the second branch: `used_by` starts "No rule reads it: research …", `terms=()`, `bounds` undeclared. The added tie (`opsInd`, builtin) is genuine, see "Engine bridge" |
| 5 | Headline wording | **MET** as asked; **OVERSTATED** as it now stands (M4) |
| 6 | Remove `stream_proj_ge` | **MET.** No occurrence of it, `zlNet`, `zl_unstable`, `scaled_own_ge`, `poolReg_of_bound` in the tree |
| 7 | Committed `__pycache__` | **MET.** `git ls-files` has no `.pyc` |

## Statement review, conjunct by conjunct (generated statement)

1. `∀ Ω … M Lb E, PoolReg prop → PoolReg own → Integrable 1_E ms s_L → Integrable 1_E ms s_0 → PNHDepthAdd M Lb E →
   (∀ B, ∃ N ≥ 1, B ≤ k² poolX own own) → ¬ ∃ C, ∀ N ≥ 1, EQT ss_L ≤ C ∧ EQT ss_0 ≤ C`. Correct, not vacuous (the
   witness meets the hypotheses), and one step from its hypothesis, as the text says. Model only.
2. `Gs … → uS ≤ 0 → 0 ≤ eps → UB (k² L) 0 → PNHDepth → PNHDepthAdd`. Correct. No instance (S7).
3. `EvaluatesTo 1 opsInd valsInd` and `valsInd[7]? = some (one, none, none, some one, some one)`. Correct; `valsInd`
   is an `abbrev` of `valsAligned`.
4. `PNBase0 cohNet Lb A r (width (-1)) (depth (-1/2))`. Correct, with three caveats the table must carry: every scale
   in `PNBase0` is an upper bound (W_B's init sd is 0, W_e / W_a / W_out have learning rate 0); the ray is
   width = depth = N, so width^-1 and depth^-1 are the same function of N and "depth-free" is not something this
   witness can tell apart; ε = 0 (M2). The exponents themselves match the engine: `derive_for(prenorm_mlp_stack(None),
   ADAM, Assumptions(depth_coherence=INDEPENDENT))` gives `factors = {res: L^(-1/2)}`, lr W_e 1, W_a n^-1, W_b n^-1,
   W_out n^-1, `unresolved = []`.
5. `cohNet_data`: correct, definitional.
6. `∀ N ≥ 1, P(cohEventᶜ) ≤ L exp(-m/40)`. Correct. `act_law` is applied to the fixed vector u0 = (1/√2) 1, which is
   deterministic because the embedding is constant and the second init maps are 0; with |u0|² = n/2 ≥ N/2 the
   preactivations are N(0, n/(2N)), variance ≥ 1/2. The Gaussian law is right. A real bound from N ≈ 220 (S6).
7. `∀ E' measurable, (∀ N ≥ 12800, P(E'ᶜ) ≤ 1/4) → ∃ v, valsInd[7]? = some v ∧ ¬ ChangeR A r (cohNet.q E' Lb 7) v`.
   Correct and proved as one conjunct: `valsInd`'s entry and the witness are connected inside the statement, not by
   prose. Only the prop_grown component of `ChangeR` is refuted (`rintro ⟨-, -, -, -, C, hC⟩`), which is the right
   one. E' = univ satisfies the hypothesis. Model only (M1).

No natural-number subtraction (`(L : ℝ) - 1` is real), no coercion trap, no contradictory hypotheses. The one junk
value is M2.

## Engine bridge

- Same kind of tie as `prenorm_stack_adam` / `prenorm_stack_half_adam`: a named op list in Lean core, a `rulecheck`
  builtin, an entry in `_BUILTIN_SWEEPS` that compares the exe's answer with the evaluation `derive_for` ends with.
  `evaluates_ind` is `evaluatesTo_of_run … (by decide +kernel)`, as `evaluates_half`.
- The exe's answer (`strict=0` and `strict=1` alike):
  `ok iters=2 conv=1 vals=1~_~_~_~_;1~1~_~_~_;1~_~_~1~1;1~_~_~1~1;1~1~_~1~1;1~1~_~1~1;1~1~1~1~1;1~_~_~1~1;1~_~_~1~1;width:-1/2~1~_~1~1 streams=stream>1~1`
  equals `final_values(...)`: x, W_e, stream, ln, W_a, act, W_b, res = [1, None, None, 1, 1], ln_f, W_out.
- What the claim then says of the engine: the evaluation the engine ends with at the INDEPENDENT end has stream-change
  exponent 0, and a model member at those upper-bound scales exceeds it. The engine itself lists the assumption this
  member breaks (`Stated` "asserted depth coherence": "The user asserts the blocks' update-built changes add over depth
  as `Assumptions.depth_coherence` reads them"). So the claim shows a stated assumption is load-bearing; it finds no
  engine error and moves no coefficient. "Research, no rule reads it" is the right label.
- `opsInd`'s literals (-1/2, `width (-1)`) and `PNBase0`'s arguments are the same numbers written twice, as in the
  existing claims (`opsHalf` / `muHalf`).

## Budget (`tests/test_lean_import_graph.py`)

Measured with `tools/lean_import_graph.py --changed` on a clean worktree of 10bb50f: `Rules.Delta` 33046 (budget
33000), and `test_edit_rebuilds_only_its_users[TensorEngine.Rules.Delta]` fails there. This tree: 33124. v43 is over on
its own; raising to 34000 follows the file's rule (next thousand). Right call, but it belongs to the train: if the
train fixes its baseline first, drop this hunk.

## Failing tests the author attributes to v43

- Clean v43, pure Python: `7 failed, 77 passed, 6 skipped` for `test_formalization_map.py` + `test_lean_import_graph.py`:
  six `test_formalization_map` tests (the five `KeyError` ones and `test_every_symbol_a_disposition_names_exists`) and
  the Delta budget. **Attribution confirmed.**
- `test_project_imports_are_what_modules_use` needs a build, so it is skipped on the clean worktree. On this tree it
  fails with `{'TensorEngine.Proofs.Fixpoint.Defs': ([], [], ['Mathlib.Order.CompleteLattice.Basic'])}`; the change
  does not touch `Proofs/Fixpoint`. Attribution by diff, not by a v43 run.

## Statement-quality table (as I would sign it, after M1-M3 the two bold rows change)

| Statement | Bounds what | Hypotheses that can fail | Witness nondegenerate? | Prose overstates? |
|---|---|---|---|---|
| `half_unstable` (1) | the model `PNNet`, along sizes | k² X_own unbounded (all the content; false at the alpha = 1/2 rule); `PNHDepthAdd` (unproved for a depth-free step); L² regularity | only `cohNet`, prop = 0: HDEPTH never exercised with prop ≠ 0 | no |
| `PNHDepth.toAdd` (2) | the model | `Gs` on E, k² L = O(1) | no instance | no; it is unused by the rest of the claim |
| `evaluates_ind`, `valsInd[7]` (3) | the Lean rule model's evaluation, equal to `derive_for`'s by the differential test | none | n/a | no |
| `evaluate_ind_aligned_eq` | the Lean rule model, strict mode | none | n/a | **yes**: "no evaluation" is strict-mode; unstrict the engine gives depth^1/2 at entry 7. Lean-only, no Python check |
| `cohNet_base0` (4) | the witness's data against upper-bound scales | none | random only through Z_a; width ⌈N⌉ + 1; ray width = depth; W_B init 0; lr 0 on three of four groups; **ε = 0 with zero gradient entries: 0/0 = 0** | **yes**: "Adam's first step (eps = 0)" |
| `cohEvent_compl_le` (4) | P(some block's mean relu ≤ 1/64) ≤ L exp(-m/40) | none | real from N ≈ 220; Lean's 1/4 threshold 12800 is loose, not astronomical | no |
| `cohNet_not_changeR` (4) | the model's stream entry of `cohNet` vs entry 7 | measurable E', P ≥ 3/4 from 12800 | **no: the executed network's stream change on this witness is ≤ 1 at every size (the step pushes the stream against itself; the model drops ΔW · d relu). With the opposite sign or a random-sign σ the executed change grows like the model's** | **yes**: "unsafe" holds for the model, and the witness is a case where the network is safe |
| `zero_last_half_unstable` (extra) | the model, zero-last class | rank-one step as data; amplitude floor on E for every block | `cohNet` | no |
| `stream_change_ge` (extra) | the model, one size | none to satisfy | n/a | no |

## VERIFIED (how)

- Build: `LEAN_NUM_THREADS=3 python tools/lean_cache.py build` → `Build completed successfully (6359 jobs).` then
  `lean cache: 2829 modules fetched, 0 objects uploaded` (`build.log`). Served from the cache, so also from source:
  `lake env lean` on `Rules/PreNormInd`, `StreamGram`, `HalfUnstable`, `ReluTail`, `ModelInd`, `Witness8`,
  `Proofs/TrainedDeep.lean`: exit 0 each (`from_source.log`; the last prints one unused-variable warning that is
  v43's).
- `#print axioms` (`build.log`): `prenorm_independent_end_coherent_own_identity_holds`, `evaluate_ind_aligned_eq`,
  `pool_gram`, `stream_change_ge`, `PNNet.ms_db_prop_le`, `zero_last_half_unstable`, `stdPi_relu_tail`,
  `Witness.amp_tail`, `Witness.cohNet_unbounded`: each `[propext, Classical.choice, Quot.sound]`. So `decide +kernel`
  adds no axiom (no `Lean.ofReduceBool`). `grep` for `sorry`, `native_decide`, `axiom`, `admit` in the six new files:
  none. `sorryAx` in the build log: 0.
- Tests: `tests/test_claims_trained_deep.py tests/test_lean_import_graph.py tests/test_lean_imports.py` at `-n 2`:
  `1 failed, 77 passed in 37.16s`, the failure being `test_project_imports_are_what_modules_use` (above), lean skips 0
  (`pytest.log`).
- Engine: the `derive_for` call above; `final_values`; the exe by hand at both strict settings; `_evaluated` with the
  default coherence.
- Witness numerics: `sim.py` in this folder (model's s_L and the executed forward pass, three choices of σ).
- Not run: `--no-cache`, the full pytest suite, the rulecheck differential suites, `tools/lean_imports.py --write`.
