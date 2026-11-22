Referee: Claude, cloud session, with four read-only sub-reviewers (theory, Lean statements, prototype, anatomy).
HARD_narrowing. One answer: `HARD_narrowing-claude.txt` + `HARD_narrowing-claude.d/` on `claude/sweet-hypatia-bju5ag`
@ 33da3ea. Engine code: `cl-train-v43` @ 10bb50f (contained in the answer branch; `S` = `tensor_engine/solve.py`).
Executed here on a 15 GB cloud VM, scripts and logs in `verify/HARD_narrowing.d/`:
- `taint.py` + `taint_summary.txt`, `release_observe.log`: the (NF) taint check, by intervention on the backward pass.
- `flip_shipped.py` / `.log`: the Llama-dense knob flips through `derive_for`, at vocab 50304.
- `narrowing_lean.log`: `Narrowing.lean` compiled against the repo library (built through `tools/lean_cache.py`).
- Re-runs of `theory/run_mlp.py`, `proto/toys.py`, `proto/theory_diff.py`, `proto/run_mlp.py`: identical to the saved
  outputs up to timings. `maxcut_toy.py`: the exact check of the new hardness reduction.
Not run: pytest, `--no-cache` Lean release build, the fuzz at full length, Kimi K3, L on any release solve.

## Verdict

**Accept the definition and the theory with corrections; reject the L1 phase rule as stated; reject three headline
claims of the executed part as worded.** The central negative result stands and is stronger than the answer says:
no release coefficient can leave "stated" today, and the dataflow layer the answer leans on for `init_std` is unsound
on the shipped engine, MLP-Adam included.

| # | Claim | Verdict |
|---|---|---|
| 1 | Support definition; status soundness (Thm 1.2) | CORRECT. FA reduces to "every premise outside R has a correct content in its family"; "FA(X) weaker than X" holds |
| 2 | Converse, "true exactly of supports", "a theorem, not a choice" | CORRECT ONLY under an unstated scenario model: every world of the product is an admissible truth, each slot has exactly one correct content (the sharp reading), and "wrong" means c(w0) ≠ D(true world). Under the valid (one-sided) reading it fails: max x s.t. x ≤ b [X], A(X) = {1, 0}: 1 is correct whenever 0 is, so R = ∅ satisfies the sentence and is not a support. It is Definition 1.1 restated. D must be total on the family (refusal, caps as values) |
| 3 | Lattice facts 1.2, union rule 1.3, "never intersect slice and family support", stable vs exact 1.4 | CORRECT. "Every guard constant on the box" must cover every control decision (loop counts, memo hits, exception paths). CLT-family adequacy (Prop 1.7) not checked |
| 4 | L1 phase rule (2.2) and hypothesis (NF) | **(NF) IS FALSE, executed.** See "Taint check". (NA) is false by reading. The table `init_std: Q_1 ∪ Q_4` is unsound as shipped |
| 5 | L2 exact enumeration proposition | CORRECT. Costs: Llama dense 2.3 s/world on the answer's path, **3.0 s/world on the shipped path** (67 worlds); V4.1 141 s per derive (answer: 139). Peak RSS 5.9 GB at vocab 50304 |
| 6 | L soundness (Thm 2.11) | CORRECT, re-derived line by line (later stages certified over the envelope are exact because the true prefix lies in it; unions via λ ≥ 0 on common rows and a fixed arm; w-cancellation sound). Gaps: +∞ (row deletion) is not covered by the theorem though 3.3 lists it as proved; pins must be affine; hypothesis H-a (one exact upper cut per lifted stage) is not enforced in `theory/staged.py:64-95` |
| 7 | "L is polynomial per run" (V2, 3.3) | FALSE on unions as implemented: `staged.py:9-36` recurses over disjunction arms (product of arm counts). True on one leaf or with arms fixed from the nominal point. The 3.4 supports took 2^6 runs (one per subset) |
| 8 | Cell claims; order of tests | CORRECT except: "corner ≤ re-validation" is FALSE for the engine's own certificate (max x, x ≤ 0, x ≤ θ, θ ∈ [0,1], nominal 0: nominal dual e_2 fails at θ = 1, the corner test certifies); "one cell ⇒ least support" holds for the full box only; the HEURISTIC at THEORY:631-633 (sep iii "constant on the graph, not on its hull") is false, L ⊊ exact still holds by a direct argument. The prototype's "re-validation" is a syntactic row check (`proto/param.py:459-491`), not affine maxima |
| 9 | co-NP-hardness, first field (PARTITION, "weakly", "the engine's normals are small") | Reduction CORRECT; the qualifier is WRONG. **Strongly co-NP-hard**: MAX-CUT, one group θ_v ∈ [-1,1] per vertex, rows y ≤ 0, y + Σ z_e ≤ C, -z_e ≤ ±(θ_u - θ_v); y* = min(0, C - Σ|θ_u - θ_v|) is invariant iff 2·maxcut ≤ C; all data in {0, ±1} and C. Checked exactly (triangle 3/4, C5 7/8, K4 7/8). What it needs is a non-nested group (rows moving in opposite directions) |
| 10 | co-NP-hardness, later field (3-SAT, tent chain, one nested group) | CORRECT, strongly. An instance of the abstract box model: no traced graph is shown to produce tent rows |
| 11 | "No strongest polynomial test exists" | CORRECT only as "unless P = NP" (sound polynomial tests are closed under finite union and each invariant instance has its own). co-NP membership holds on one leaf, not on unions |
| 12 | V4 "on the shipped path none of the seven knobs moves any of 273 coefficients" | NUMBER CONFIRMED at vocab 50304, wording REJECTED. See "Executed claim" |
| 13 | 51 names, 39 uncredited claims, 13,923 name-reads on Llama dense | CONFIRMED on the shipped path at vocab 50304 (one `Verification` object for all 273). GDN/KDA/V4.1/K3 arithmetic consistent with `numbers.json`, not re-run |
| 14 | 3.1 "only `norm eps dominance` and `activation alignment` are read inside LP-build rule calls" | WRONG. `activation alignment` is not among the 51 (executed). The count is of logged `read_under` calls; the build also runs backward rules (S:1443 → 1169, 1178), and P_eff, structure, rank and the built share enter forward rows with no logged read |
| 15 | "42 of 51 have no R11D verdict"; 3780 vs 3906 | 41 (P356 rules on `backward alignment`). The two counts are different populations; neither confirms the other |
| 16 | 3.4 MLP six-group table; "caught 120 times per box variant" | REPRODUCED. But the box is hand-typed (`proto/mlp_box.py:19-23`), the P153 pair is printed not asserted (`proto/run_mlp.py:133-139`), 120 counts supersets of the same O, and the cell oracle is the code under test |
| 17 | 3.5 "executed here: `_solve_axis` raises `Unbounded`" | NOT EXECUTED: a hard-coded string (`proto/toys.py:80-81`); ANATOMY:433 says "not executed" |
| 18 | 3.6 costs 0.06 s, 0.25 s; "72 of 972"; fuzz 2,864 / 1,013 / 67,475 | NO LOG. `0.55 s, 12 LPs` is the 64-corner run; `0.75 s` is per subset call. `fuzz_L.py:47` drops cases silently |
| 19 | Lean: compiles, no `sorry`, standard axioms | CONFIRMED: exit 0, 7.8 s, 21 `#print axioms` lines, each `[propext, Classical.choice, Quot.sound]`, no warning; only `decide +kernel`. Not a `--no-cache` build |
| 20 | V5 "the soundness theorem of the certificate tests ... on the shipped MLP-Adam solve, P153's failure as a proved negative control" | OVERCLAIM. See "Lean" |
| 21 | 4.2 shortest path | INCOMPLETE and one step is impossible. See "Corrected shortest path" |

## Taint check: (NF) is false

Method: wrap `solve._backward` and `solve._attained_by_order`, perturb what they return, compare the final
sigma / mu / alpha and the sequence of `_solve_axis` calls with the unperturbed run.

- **E3, built shares: an `init_std` moves.** `provenance.built_parts` (provenance.py:1600, 1626) runs `_backward`
  with seeds; the ratio to the whole gradient becomes the built share, which the next solve's rows read
  (`rules.built_share`, rules.py:459). Shifting the seeded pass by width^-1:

  | graph | solves | moved |
  |---|---|---|
  | `mlp()` Adam | 9 → 12 | sigma[W_out] n^-1 → n^-1/2 |
  | grid transformer / deep / attn_scaled | 17 → 20 / 49 → 61 / 27 → 33 | sigma[unembed] n^-1 → n^-1/2 |
  | grid moe | 153 → 54 | sigma[W_router], sigma[unembed] |
  | Llama dense (vocab 50304) | 33 → 36 | sigma[out.weight] n^-1 → n^-1/2 |

  So a backward-pass value is an input of the solve block on every graph with a contraction. The edge is in how
  shares are derived; it cannot be guarded away.
- **E1, attainment inside `settle()`** (the earlier referee's candidate; S:6724 → 6746-6752 → `attained_delta` →
  desiderata.py:66 → `violated` → mode, S:4999-5006). Forcing `_attained_by_order`'s sets: violated desiderata 0 → 18
  and solves 17 → 35 on the transformer, 0 → 96 and 153 → 291 on moe, 201 → 144 / 278 on readout_stack. The solve
  block's control flow depends on it. Final sigma / mu did not move in these runs.
  It reads gradients only where `unattained_paths` returns edges: 0 of 24 grid graphs, not Llama dense / GDN / KDA,
  **yes on V4.1** (4 reads inside `settle`, 28 after; no refinement on the nominal run) and on the copy-sum graphs of
  `tests/test_copy_sum.py:273` (refined on the nominal run).
- **E2** (`_backward` can unsettle the evaluation, S:8208; `solved()` then returns at S:4995): by reading only.
- The plain loss-seeded gradient shifted uniformly moves nothing but `grad` (shares are ratios).

Consequences: `Q_2` (backward readings) belongs to `Q_1` for every field. Under dataflow alone only the schedule and
renderer names can leave `init_std`, and only given (NA), which is false as shipped (refusal sites: `parameterize`
P:165-187, sde.py:78-99, `clip_binds` calculus.py:3251). The clocks row is also wrong: `parameter_schedules` reads
`d.trained_uses` (sde.py:81), a backward product.

## Executed claim (V4)

Re-run at the real vocabulary (the cut was unnecessary: the anatomy's own Llama run used 50304 at 5.9 GB).
- Like for like (`flip_enum.py`, vocab 50304): 273 coefficients, 64 worlds over 6 knobs, 0 moved, both gauges.
- Shipped path (`flip_shipped.py`: trace → `derive_for(graph, ADAM, a)` → `parameterize`, the nominal checked equal to
  `arms.derived(cfg)[2]`): 67 worlds (10 single values, all 57 joint combinations of 6 knobs), 0 moved, 0 refused.

Rejected wording:
- "on the shipped path": `flip_enum.py:64` calls `derive`, not `derive_for`, and never compares with the shipped rules.
- "seven knobs": six. `broadcast_means` resolves to the nominal assumptions. `structures` is overwritten by `_for` on
  the shipped path; the user-level knob is `update_alignment` (5 values run here, 0 moved).
- "Under that family those names are premises of no Llama-dense coefficient": the flips change **nothing** in the
  derivation except one tensor gradient under `gradient_scale` (no stated name, forward, delta, sigma or mu). This is
  a positive control that did not fire: the run cannot tell "read and inert" from "never read". And none of these six
  knobs is among the 51 names charged, so the result removes no name from any coefficient.

## L: ready to implement?

**No.** Sound as mathematics; not ready as an engine feature.
1. Nothing binds a `Stated` to rows, so no box exists to run it on. The one rule proposed for building boxes
   (`Under(S, e, over=K)` → `[0, K/2]`) is justified nowhere, and all three single-branch `over` sites are backward rules.
2. It was run on one problem (the hand-typed MLP box, 5 of 12 fields), never on a release solve, and its supports
   needed 2^G runs and, for the full box, 64 corner cuts. A polynomial cut generator is open.
3. On the shipped engine the LP is not the derivation: built shares, attainment, order choices and outer fixed
   points sit between rows and coefficients. L certifies one LP at fixed rows.
4. H-a unchecked, +∞ and lifted pins uncovered, no Lean checker.

L2 (enumeration through `derive_for`) is ready today and exact; it needs declared finite families, which do not exist
for the names that matter.

## Corrected shortest path to the first coefficient leaving "stated"

The answer's (i)-(iv) does not get there. (iv) cannot be "settled" in its favour, and after (i)-(iii) every
Llama-dense `init_std` still carries the optimizer-descriptor names, `operand coordinates uncorrelated`, `readout
coherence, generic constants`, `canonical built part`, `unit crossover constant` and the whole backward road.
"Parameters early in the lexicographic order" has no basis: position is irrelevant to dataflow, and the rows come
from outer fixed points.

1. Gauge level for convention fields (`multiplier` under `MultiplierFree`; `init_std` under `UnitInit`). The only
   level change available now; a convention, not a proof.
2. Remove what needs no narrowing: scope `unit crossover constant` off every coefficient (it affects no exponent,
   crossover.py:21-25); apply R11D's copy-sum removal after re-checking the 8 v43 sites.
3. **Prove `norm eps dominance`, do not give it a family.** The norm identities hold for every eps ≥ 0, so the
   nominal readings are upper bounds with no premise; exactness is "the norm input's moment exponent is ≥ 0", which
   the engine already decides exactly (`eps_moment`, `_eps_crossovers` S:7270-7285). A family costs 86 minimum
   variables and disjunctions.
4. Make the dataflow sound instead of assuming it: log every stated read with its pipeline step (build, LP,
   evaluation forward, backward, shares, renderer), memo hits replaying their reads; then charge `init_std` with
   Q(build) ∪ Q(shares) ∪ Q(attainment) ∪ Q(forward), not Q_1. Shares and build-time backward rules stay; E1 and E2
   leave only if `solved()` stops reading backward-derived fields for mode and pins, or under the per-run guard
   "`unattained_paths` has no edge and no cut".
5. Give each remaining name on that set (the four forward op-level names, the backward names reached through
   shares, the optimizer-descriptor names) a proof or a declared finite family, and enumerate through `derive_for`.
   `bounded radial share` is a backward premise, not a forward one. Classifying names as "not truth-apt" helps
   little: only `declared P_eff` is arguably a declaration.

No count is claimed. Until 3-5 are done no `init_std` leaves "stated".

## Engine work items

| # | Item | Where | Test | Negative control |
|---|---|---|---|---|
| 1 | Step-tagged read log: each `Stated` read carries its step; logged in the build and the backward pass too | `claims/core.py:241-266` (`read_under` logs only under an open `regimes_read`), S:6649 (wraps `_propagate` only), S:1443, provenance.py:1600 | every name in `Derivation.stated` has ≥ 1 tagged read on the grid graphs | a rule read with the tag stripped fails the test |
| 2 | Taint test for the field → step-set table | new `tests/test_narrowing_dataflow.py`, from `verify/HARD_narrowing.d/taint.py` | perturbing a step outside a field's set leaves the field unchanged, on every grid graph | the seeded-backward shift must move sigma of the readout on `mlp()` (it does: n^-1 → n^-1/2); a table that omits shares must fail |
| 3 | Attainment guard | S:1187-1210 | where `unattained_paths` has no edge and no cut, `_attained_by_order` reads no gradient | `tests/test_copy_sum.py:273`'s graph must report the read |
| 4 | Enumeration narrowing through the shipped path | new, calling `derive_for`; families from `rules_data._alternatives` | nominal equals the shipped rules; reported supports equal brute force on `mlp()`, `transformer()` | a knob that changes nothing in the derivation is reported "not read", not "inert"; transformer's 4 eps under `activation_alignment` must be found |
| 5 | Scope `unit crossover constant` off coefficients | crossover.py:21-25, verification.py:66-71 | the name is on no coefficient; derivation golden otherwise unchanged | none needed beyond the golden |
| 6 | Decide `norm eps dominance` per site from `_eps_crossovers` | S:7270-7285, assumptions.py:1752-1758, norm.py:144, 288 | decided where the moment exponent is ≥ 0; stated otherwise | a norm fed a vanishing input keeps the name |
| 7 | L, only after 1 and 4 | - | differential against item 4's enumeration, with H-a asserted | P153's two failures, rows located through `RowLog` and asserted by value |

The answer's test spec (section 5) needs: an engine function under test named; an oracle not built from the code
under test, shown to catch a violation between grid points; the P153 pairs asserted; the budget control asserting
open cells > 0; L included; the `[0, K/2]` rule and the RowLog-box assertion dropped or derived.

## Lean items

Build: `python tools/lean_cache.py build TensorEngine.Proofs.Solver` (3156 jobs, from cache), then
`lake env lean Narrowing.lean`: exit 0, no `sorry`, no `native_decide`, no axiom beyond the three standard ones.

Statement review:
- It reuses the shipped `Uniqueness`, `FeasibleS`, `LexMaxS`, `boundOk`, `proofOk`, `lexOk`; `Row16.U0` is the
  generated `MlpAdam.u0` itself. `boundOk_iff`, `shapeOk_congr`, `proofOkR_of_lexOk`, the corner lemmas,
  `lexMaxS_shiftWorld` and `Coupling.solution` are faithful.
- THIN: `readout_invariant` and its two corollaries. The hypotheses are that each witness is a prefix lex max; the
  conclusion is uniqueness of lex-max prefix values. Section 6 says so, V5 does not.
- WEAKER THAN CLAIMED: `narrowOk_sound` checks a finite list of worlds each carrying its own certificate. It is not
  the enumeration oracle's soundness: L2 produces no per-world certificate and nothing ties the list to a family.
- **Row 16.** Row, index, nominal RHS -1, order and empty pins match P153; z = -2 is its tightening; existence holds
  for every rational z; `row16_solution` covers all lex-max points. Two defects:
  1. It is a theorem about the certified union problem (54 rows, 9 disjunctions), not the 52-row LP the engine
     solves. No bridge is proved. Checked numerically here: the engine's own `_solve_axis` with row 16 at
     z ∈ {-3, -2, -3/2, -1, -1/2, 0, 1, 5} gives mu[W_h1] = min(z, -1), sigma[W_in] = 0, sigma[W_h1] = -1/2 at all 8.
  2. `row16_mu_moves` proves that mu moves. It does not state that row 16 is outside the stage's dual support
     {8, 12, 17, 18} nor that this dual still passes `shapeOk` for every z, which is P153's point.

Must-fix before any move under `formal/`:
1. V5: "a per-world reduction and the corner lemma; L and the box checker are not formalised", and "the certified
   union problem `MlpAdam.u0`".
2. Add the zero-dual conjunct to `row16_mu_moves` (L713); conjoin `y_bound_shape` to
   `Coupling.dual_support_is_not_a_support` (L812) or rename it.
3. Generate `Row16` from `claims/solver_certificates` (indices 16 and 21 are hard-coded, 55 boilerplate lemmas); add
   the claim in `tensor_engine/claims/solver.py`, regenerate, run `tools/lean_imports.py --write`.
4. Remove duplication with `Check.lean` (`boundOk` as `shapeOk` + tightness; `narrowOk` repeats `uniqueOk`'s first
   three conjuncts). 20 lines exceed 120 characters; L651 disables a lint.
5. Header L10-11 names `MlpAdam.row16_*`; the declarations are `Row16.row16_*`.

## Rejected claims

1. (NF) "not established": it is false, and `init_std: Q_1 ∪ Q_4` with it. F3 should say so.
2. "Schedule and backward names leave `init_std` under L1": backward names never do; schedule names need (NA).
3. V4's "shipped path", "seven knobs" and "premises of no Llama-dense coefficient".
4. "Vocabulary cut for memory": 5.9 GB at 50304.
5. "First-field hardness is weak; the engine's small normals mitigate it".
6. "L is polynomial per run" on unions; "corner ≤ re-validation" for the engine's certificate.
7. "Executed: `_solve_axis` raises `Unbounded`"; the unlogged numbers of row 18.
8. "Two independent implementations" and "independent oracle" for the MLP table.
9. V5 as worded; "P153's failure as a proved negative control".
10. "Only `norm eps dominance` and `activation alignment` reach the LP"; "ANATOMY 0.3: every backward premise is
    LP-free".
11. The shortest path (i)-(iv) and "init_std early in the lexicographic order is the first candidate".

## Not checked

Theory 2.5, 2.8.2-4, 2.9, 2.10, 2.13, 2.14 and section 3 (status semantics, conformance suspects); the CLT-family
adequacy; ANATOMY C.4 certificate timings; GDN / KDA / V4.1 / K3 name counts by re-run; edge E2 by execution.
