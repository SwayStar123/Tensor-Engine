# Narrowing.lean: soundness of per-coefficient narrowing over the solver's LP model

File: `<scratchpad>/nar/lean/Narrowing.lean`
(imports `TensorEngine.Proofs.Solver`; namespace `TensorEngine.Solver.Narrowing`). No `sorry`, no axiom, no
`native_decide` (kernel `decide +kernel` only, as the shipped certificate files). No tracked file touched, nothing
added under `formal/`. `nar/theory/THEORY.md` appeared after the file compiled; the mapping to its §4 is at the end.

## Compile line and raw output

```
cd /home/user/Tensor-Engine/formal && export PATH="$HOME/.elan/bin:$PATH" && \
  time LEAN_NUM_THREADS=3 lake env lean <scratchpad>/nar/lean/Narrowing.lean
```

Exit code 0, no errors, no warnings. Full output (the `#print axioms` lines are all of it):

```
'TensorEngine.Solver.Narrowing.lexMaxS_prefix_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.readout_invariant' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.readout_invariant_of_proofs' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.readout_invariant_of_duals' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.boundOk_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.proofOkR_of_lexOk' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.narrowOk_sound' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.corner_prefix' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.corner_prefix_of_lexMax' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.corner_prefix_box' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.lexMaxS_shiftWorld' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.Row16.row16_readout' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.Row16.row16_lexMax' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.Row16.row16_solution' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.Row16.row16_sigma_invariant' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.Row16.row16_mu_moves' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.Row16.row16_mu_weakening' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.Row16.row16_corner' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.Coupling.solution' depends on axioms: [propext, Classical.choice, Quot.sound]
'TensorEngine.Solver.Narrowing.Coupling.dual_support_is_not_a_support' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
'TensorEngine.Solver.Narrowing.Coupling.y_invariant_on_tightenings' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]

real	0m7.985s
user	0m9.247s
sys	0m2.188s
```

## What is proved

A world is a `Uniqueness` (`FeasibleS` / `LexMaxS` read only `lp.rows` and `disjunctions`). `fixed` = pins.

General (model: `LexMaxS`, `Check.lean:511`):
- `lexMaxS_take`, `lexMaxS_agree`, `lexMaxS_prefix_eq`: a `LexMaxS` point of `order` is one of `order.take K`; two
  `LexMaxS` points agreeing on `fixed` agree on every objective; so a prefix-maximal witness fixes the first `K`
  objectives of every full-order `LexMaxS` point (ties included).
- **T1** `readout_invariant`: worlds `W i`, witnesses `x i` feasible, per stage `k < K` an upper bound over the world's
  points agreeing with `x i` on `fixed ++ order.take k`, readout `r` reading only `order.take K`, constant along
  `i ↦ x i`. Conclusion: (existence half) each `x i` is `LexMaxS (W i) fixed (order.take K)`; and for every `i`, every
  `y` with `LexMaxS (W i) fixed order y` and `y = x i` on `fixed` has `r y = r (x i₀)`.
- `readout_invariant_of_proofs`: the same with hypothesis (ii) replaced by the solver's bound-proof objects checked at
  a real witness (`ProofOkR`: leaf multipliers / empty case / split over a disjunction; soundness `proofOkR_sound`).
  `readout_invariant_of_duals`: the leaf special case (common-row multipliers).
- `shapeOk`, `Tight`, `shape_tight_sound`, `boundOk_iff`, `shapeOk_congr`: the shipped `boundOk` is exactly
  `shapeOk` (nonnegativity and cancellation off `fixed`: reads no right-hand side, equal in all worlds with the same
  normals) plus `Tight` (aggregate complementary slackness at the witness: the only part that moves with a RHS).
  `proofOkR_of_proofOk`, `proofOkR_of_lexOk`: what the shipped `lexOk` accepts is a `ProofOkR` at the engine's point.
- `narrowOk` / `narrowOk_sound`: executable check for a FINITE list of worlds, built from the shipped `lexOk`,
  `holdsAt`, `disjOk`: every `LexMaxS` point of every listed world has readout value `v` (uses `lexMaxS_of_lexOk`).
- **T2** `corner_prefix` (tight corner needs only a feasible point with the loose corner's prefix),
  `corner_prefix_of_lexMax` (P166's form), `feasibleS_mono` (nestedness from `WorldLE`: same normals, RHS pointwise
  below, rows and disjunction alternatives), `corner_prefix_box`.
- P305 translation: `lexMaxS_translate`, `lexMaxS_shiftWorld` (`b' = b + A d` on rows and alternatives:
  `LexMaxS (shiftWorld d u) fixed order (y + d) ↔ LexMaxS u fixed order y`).

**T3a**, shipped MLP-Adam solve 0 (`MlpAdam.u0`, all 54 rows, all 9 disjunctions), `W z` = `u0` with row 16's RHS `z`
(`W (-1) = u0` by `rfl`), every `z : ℚ`:
- `Row16.row16_lexMax`: `wit z` (shipped point, variable 21 at `min z (-1)`) is `LexMaxS (W z) u0.lp.pins u0.lp.order`.
- `Row16.row16_solution`: every `LexMaxS` point has sigma[W_in] = 0, mu[W_in] = 0, mu[b_in] = 0, sigma[W_h1] = -1/2,
  mu[W_h1] = min(z, -1), mu[b_h1] = 0, sigma[W_out] = -1, mu[W_out] = -1, mu[b_out] = 0.
- `Row16.row16_sigma_invariant` (positive, all `z`, through `readout_invariant_of_duals`), `Row16.row16_mu_moves`
  (negative control: at `z = -2` a maximum exists and all have mu[W_h1] = -2; shipped world: -1),
  `Row16.row16_mu_weakening` (`z ≥ -1`: mu[W_h1] = -1), `Row16.row16_corner` (corner test on `[-1, u]`, tight corner =
  the shipped `Solver.MlpAdam.lex_max`), `Row16.dual_shipped` (for `z ≥ -1` the stage multipliers are the shipped
  `u0.lex` leaves; for `z < -1` stage 4 uses rows 5, 10, 16, 18), `narrowOk_accepts` / `narrowOk_rejects`.

**T3b**, P153 coupling `x ≤ a, x + y ≤ 1, y ≤ 1`, order `[x, y]`:
- `Coupling.solution`: every `LexMaxS` point has `x = a`, `y = min(1, 1 - a)`.
- `Coupling.dual_support_is_not_a_support`: `a = 0 → 1` (a WEAKENING of row 0) moves `y` from 1 to 0 although
  `y ≤ 1` is certified by row 2 alone in every world (`Coupling.y_bound_shape`).
- `Coupling.y_invariant_on_tightenings`: on `a ≤ 0` stage 0 moves (`x = a`) and `y = 1` in every world, through
  `readout_invariant_of_duals`: the later-field case the corner test cannot certify.

## Statement quality table

| Theorem | Bounds what | Hypotheses that can fail | Witness nondegenerate? | Overstates? |
|---|---|---|---|---|
| `readout_invariant` (T1) | the engine's LP model: all `LexMaxS` points of each world, any rows / disjunctions / pins / order | (i) no feasible witness in some world; (ii) a stage bound fails (the box leaves the cell); `hconst` fails (the field does move); the pins of `y` differ from the witness's. `i₀ : ι` forces a nonempty family | instantiated on `u0` (all `z`) and the coupling family; a world with no full-order `LexMaxS` point makes its conclusion empty (later stage unbounded): the first component still gives the prefix maximum, and with `K = order.length` it is the full one | It is uniqueness of lex-max prefix values plus bookkeeping; no completeness. Says nothing about `Stated` premises: the map premise → family of worlds is an input. Readouts of non-objective variables are not covered |
| `readout_invariant_of_proofs` / `_of_duals` | same, with (ii) from certificate objects | a leaf's `shapeOk` fails (wrong multipliers); `Tight` fails at the witness (a used row slack in that world); a split's alternative count mismatches | `Row16` uses the shipped `u0.lex` multipliers on 8 stages and both cells of stage 4 | `Tight` / `ProofOkR` are `Prop`s per world: for an infinite family nothing executable checks them yet |
| `boundOk_iff`, `proofOkR_of_lexOk` | the shipped checker `boundOk` / `lexOk` | none (iff; implication) | applies to every shipped certificate | no |
| `narrowOk_sound` | `LexMaxS` of every listed certified world | `narrowOk` false; pins of `y` not at the world's values | accepts on `[u0, W 0]`, rejects a wrong value | finite lists only; each world needs its own certified solve (the brute-force oracle, not a saving) |
| `corner_prefix`, `_of_lexMax`, `_box` (T2) | `LexMaxS` at any world between two nested corners | nesting (the desideratum fallback and guards break it for the engine's actual problem, P166 (b)); prefixes at the corners differ | `row16_corner` on `[-1, u]` with the shipped certified corner | certifies only a constant prefix; not the engine's outcome without the fallback / guard checks |
| `lexMaxS_shiftWorld` | `LexMaxS` under a common translation | every alternative of every disjunction must shift too | no instance (Muon / SGD from Adam not done) | no |
| `Row16.row16_solution`, `_sigma_invariant`, `_lexMax` | `LexMaxS` of the shipped `u0` data with one RHS free | none (all `z : ℚ`) | existence proved in every world; `W (-1) = u0` | `z` rational (`Row.bound : ℚ`). Row 16 is an LP row, not a `Stated` occurrence. Mathematical union maximum, not the engine's outcome under fallback / unbounded-leaf policy |
| `Row16.row16_mu_moves` | same, `z = -2` vs `-1` | none | both worlds have a maximum | no |
| `Coupling.*` | `LexMaxS` of a 3-row synthetic world | none | existence in both worlds | synthetic; not engine data |

Checked against the listed traps: (ii) is a bound over all feasible points and is derived from row combinations in the
corollaries; no hypothesis is the conclusion (the conclusion quantifies over all lex-max points, the hypotheses over
one witness per world); `z` is universally quantified but the conclusion depends on it (`min z (-1)`); families are
nonempty; `row r` past the end reads `0 ≤ 0` (repo convention), not used by the instances (all indices < 54).

## Where it would live

- General part: `formal/TensorEngine/Proofs/Solver/Narrowing.lean` (needs `evalR_neg`, `lexMaxS_of_lexOk` from
  `Proofs/Solver.lean`, so it imports that file, or those lemmas move next to `Pruning.lean`). `shapeOk`, `ProofOkR`,
  `narrowOk` are checker-side definitions and belong in `Proofs/Solver/Check.lean`.
- Claim: a new `narrowing_certificate_identity` in `tensor_engine/claims/solver.py` (statement: `narrowOk_sound`
  now; the box version once its checker exists), proved by `narrowOk_sound` / `readout_invariant_of_proofs`, next to
  `uniqueness_certificate_identity` (`uniqueOk_sound`). It attaches to `verification.supports` (P166 item 2) and to
  the parametric certificate prototype (P166 item 4).
- Instances: `Row16` beside `Proofs/Solver/MlpAdam/Unique0.lean`, generated by `claims/solver_certificates` once it
  emits parametric certificates (today hand-written: witness, two stage-4 multiplier sets).
- `corner_prefix_box`: the soundness of P166 item 2's corner check (with its fallback guard outside the model).
- `lexMaxS_shiftWorld`: P305's translation item (MlpMuon / MlpSgd `Solve0` from MlpAdam).

## Not done

- No executable checker for an infinite (box) family: `Tight` / `ProofOkR` are hypotheses for every world. Missing: an
  affine witness `x(θ)`, tightness and feasibility checked over a box (affine in θ), cell splitting, and P305's
  `BoxTreeOK ∧ RegionalCertsOK ∧ NoBadCell` soundness.
- The engine bridge: desideratum fallback, guards reading solved values, the unbounded-explored-leaf policy, fixed-point
  sweeps and pins from earlier solves moving with the premise (the theorems take the pins' values as given per world).
- Premise → worlds: no occurrence binding, so no theorem about a `Stated` name; the instances vary an LP row.
- Rendered coefficients beyond a form over the first `K` objectives (closed-form factors, variables outside the order).
- The six-group box of P166 (a) (supports {P,B}, {T,V}, {T,U}); rows 3/9/13 at +1/2 and row 19 controls: only the
  row-16 family is formalised.
- Translation instance (MlpMuon / MlpSgd); the `Row16` parameter over ℝ (the row type is rational).
- Adversarial statement review by a separate agent.

## Alignment with THEORY.md §4 (read after compiling; no statement changed)

| THEORY.md | Narrowing.lean |
|---|---|
| `lexMaxS_unique` | `lexMaxS_agree` (and `lexMaxS_prefix_eq` for a prefix) |
| Thm 2.9 / 2.10 at a fixed θ: structural checks inherited, last conjunct of `boundOk` / `emptyOk` re-checked | `shapeOk` + `Tight` (`boundOk_iff`, `shapeOk_congr`), `EmptyR`, `ProofOkR`, `proofOkR_sound`, `proofOkR_of_lexOk` |
| `field_invariant` (conclusion `y t = nominal`) | `readout_invariant_of_proofs` with `r = fun a => a t`; instance `Row16.row16_sigma_invariant` |
| `paramLexOk_sound` first half (witness is `LexMaxS`, all maxima share the objectives) | first component of `readout_invariant*` + `lexMaxS_agree`; instance `row16_lexMax`, `row16_solution` |
| first instance "row 16 free, `q` piecewise in `z`, two polytopes" | `Row16.*` (one witness `min z (-1)`, two stage-4 multiplier sets), for all `z : ℚ` |
| `PUniqueness`, `InBox`, `affMax_le`, `paramLexOk` (the executable box checker) | NOT DONE: here the per-world conditions are hypotheses; `paramLexOk_sound` would discharge them and then apply `readout_invariant_of_proofs` |
| `Supports`, `status_sound`, `supports_mono`, `supports_comp` (abstract layer) | NOT DONE |
| `u.face` for non-objective readouts | NOT DONE (readouts read objectives only) |
