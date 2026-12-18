# Tagging claim hypotheses (O36 ledger migration)

You take one batch of claim theorems (a Lean area, below) and give every hypothesis of their statements a binder tag,
so their lines in `tools/hypothesis_ledger.txt` shrink or go. Read `CLAUDE.md` first: its rules bind. Where this
brief and the code disagree, the code wins; say so in your report.

## What the gate checks

`tools/formalization_map.check_hypotheses` reads the Lean dump of every claim theorem
(`TensorEngine.<claim>_identity_holds`, `_scaling_holds`, `_<fact>_holds`, `_lower_holds`). Each hypothesis (dump kind
`input` for a `Prop` binder, `bundle@<head>` for an instance binder or a binder bundling a proof) must either carry a tag in its binder name or be
counted in the ledger (`<theorem> <count>`, untagged hypotheses allowed). The ledger only shrinks: a count above the
real one fails as stale, below fails as unmapped. Exempt without a tag: `0 < N` (kind `base`) in the claim's scaling theorem
only, an
unused index of a type with a global `Nonempty` instance (kind `inhabited`), and a data binder whose type head is in
`DATA_TYPES` (kind `bundle@<head>`: `Measure`, `MeasurableSpace`). The dump prints each hypothesis as
`hypothesis <theorem> <kind> <binder> <leaves> <text>`; `bundle@-` is a binder whose type carries a proof or a
restriction (`ℝ≥0`, a project structure with `Prop` fields, a function with such a domain): judgement work.

Claim statements live in `tensor_engine/claims/<module>.py` as `lean_identity`, `lean_scaling` and `facts` strings;
`python -m tensor_engine.claims --write` generates them into `formal/TensorEngine/Generated/<Area>.lean`, and the
proofs in `formal/TensorEngine/Proofs/` prove them. You edit the Python strings, never `Generated/`. Exceptions,
where `lean_identity` (or a fact) is a bare Lean name and the statement is not a Python string: `AbsInt.obl_<id>`
(edit `tensor_engine/claims/obligations.py`, then also run `python -m tensor_engine.claims.obligations --write`), and
`Rules.Actions.*`, `Programs.Transformer.*`, `Soundness.*` (edit that hand-written Lean file under
`formal/TensorEngine/`).

## The four tags

Write `P → body` as `∀ (hX_key : P), body`, and `[C x]` as `[hX_key : C x]`. Same type, so proofs keep working.

| Tag | Meaning | Key must be in |
|---|---|---|
| `hp_<key>` | the hypothesis is the content of a premise the engine **states** wherever it reads this side of the claim | `tag_key(premise name)` of a premise in `side_premises(claim)[side]` for every side the hypothesis guards |
| `hd_<key>` | part of the statement's own setting: it defines or names a quantity, fixes the probability space or index type, or is a side condition of the conclusion's form | `DEFINITION_TAGS` (key → one-line reason) |
| `hr_<key>` | regularity every executed op and traced graph meets by construction | `REGULARITY_TAGS` (key → one-line reason) |
| `hf_<key>` | a fact the engine decides: a function that refuses or derives otherwise | `FACT_TAGS` (key → `module.function`, which must exist) |

Reuse existing keys (read the three dicts first). Add a key only when none fits; its reason is one line. A key you add
to `DEFINITION_TAGS`, `REGULARITY_TAGS` or `FACT_TAGS` that no hypothesis uses fails the gate, so add keys in the same
change that uses them (a `FACT_TAGS` function's existence is checked by the test file, not by `check_hypotheses`).
List a claim's `hp_` keys per side: `python -c "import tools.formalization_map as fm; from tensor_engine.claims import
CLAIMS; print(fm.side_premises(CLAIMS['<claim>']))"`.

### How to tell them apart

- `hd_` (definition). Examples: `∑ j, ∫ X j ^ 2 = K * v` (defines v); `c.cfg.width = n` (names a config field);
  `[IsProbabilityMeasure volume]`; `[Nonempty C]`; `0 < ε` in "for every ε > 0, P(|…| ≥ ε) → 0"; `t ≤ T` where the
  conclusion is about steps up to a horizon T; `1 ≤ N` / `N0 ≤ N` in an "eventually, for every large N" statement.
  Test: if the hypothesis fails, the conclusion's own wording stops making sense or is about nothing; the engine never
  supplies a value that violates it.
- `hr_` (regularity). Examples: `MemLp (X j) 2` of executed float tensors; `Measurable f` of an executed op;
  `Continuous Ops.silu`; `1 ≤ K` for a traced count; `0 < n` for a tensor width. Test: true of every graph the tracer
  accepts and every op as executed, with no assumption about data, training or user settings.
- `hp_` (premise). Examples: `0 ≤ c` in `equicorrelated_sum` (premise "summed terms not anticorrelated");
  `ξ ≤ 0` where the claim's reads state "bounded input range at <op>". Test: the engine states this premise by name
  where the claim is read (`Claim.rests`, `regime`, `identity_under`, `conditional_on`, `Claim.lower.conditions`,
  `positivity.READINGS`); `side_premises` lists them per side.
- `hf_` (fact). Example: `c ≤ v` ↔ `rules._effective_count` refuses K_eff < 1. Test: name the function; it must refuse
  or exclude every violating input the engine can see.

### Sides

A conclusion serves the upper side, the lower side or both (an exact claim's unmarked conjunct). Conjuncts wrapped in
`Serves.upper` / `Serves.lower` serve one side. An `hp_` tag passes only if its premise is available on every side of
every conjunct it guards. If a premise is lower-only but the hypothesis guards a two-sided conjunct, do not restructure
the statement yourself: send it back.

## Send these back instead of guessing (leave them in the ledger)

List each in your report as `theorem | hypothesis | why`:
1. A sign, range or law condition on a quantity the engine computes or the user sets (exponents, betas, eps, lr,
   decay, widths' ratios, correlations, independence, Gaussianity, moment bounds) that no premise or fact names.
   These are candidate unstated premises: the most valuable output of your batch.
2. A regularity condition on a generic function (`PseudoLipschitz φ`, `Lip f`, polynomial bounds) where the claim is
   read for ops that may not meet it.
3. Anything whose tag would need a new premise in `rests`, a new `Serves` split, or a statement or proof change beyond
   naming a binder.
4. A hypothesis you would tag `hd_` only with a reason that is not purely definitional.
5. A `bundle@-` binder, or any data binder used in the body (renaming it means rewriting the body). For a project
   structure (`Cfg`, `Spec`, `Cert`, `Program`, ...) list which of its `Prop` fields are premises.

## Mechanics

1. Branch from `origin/master`: `git checkout -b tag-<area> origin/master`. Setup per `CLAUDE.md` (venv,
   `python tools/build_core.py`, elan, `python tools/lean_cache.py build TensorEngine TwoStepCert`).
2. Edit the claim strings of your batch's modules; never shared prefixes (`claims/core.py` constants): those are done.
3. `python -m tensor_engine.claims --write`, then `python tools/lean_cache.py build TensorEngine TwoStepCert` (only
   the touched area rebuilds: `python tools/lean_import_graph.py --changed TensorEngine.Generated.<Area>`). If a proof
   breaks on a binder name, the only allowed fix is an `intro`/argument rename; anything else goes back (item 3).
4. Lower or delete your theorems' ledger lines to the new untagged counts (never raise one; delete a line at 0).
5. Verify: `TE_REQUIRE_LEAN=1 python -m pytest tests/test_formalization_map.py tests/test_claims.py -n 4` — the
   gate test is `test_every_claim_hypothesis_is_mapped`; paste the real summary line. Both files pass on master, so
   any failure is yours.
6. One commit with explicit paths (`git commit -- <paths>`), push the branch, report: hypotheses tagged per tag kind,
   ledger total before → after, keys added, the send-back list.

### Seeing your hypotheses, and checking without pytest

After a build, from the repo root with `lake` on PATH (`~/.elan/bin`), dump every claim theorem's statement (a few
minutes) and read your batch's lines:

```
python -c "from pathlib import Path; import tools.formalization_map as fm; fm.run_lean(fm.roots(frozenset()), Path('deps.txt').resolve(), None)"
grep -E '^hypothesis TensorEngine\.(thm_a|thm_b) ' deps.txt
python -c "from pathlib import Path; import tools.formalization_map as fm; print('\n'.join(fm.check_hypotheses(fm.read_statements(Path('deps.txt')), fm.read_ledger())) or 'OK')"
```

The last line is the gate itself: `OK`, or one line per unmapped hypothesis, stale ledger count or unused key.

## Batches

Start from `origin/master` at or after 7d40c5471e (ledger 12,097 then). Run batches 1–8 first:
they hold all 1,220 hypotheses of claims a shipped rule reads, and their send-backs can be real unstated premises.

A batch's theorems are the ledger lines whose theorem `formal/TensorEngine/Axioms/<Area>.lean` prints; a "part" is
the alphabetical range shown. A theorem's claim is the one whose `.theorems()` lists it
(suffix stripping is ambiguous for fact theorems): `python -c "from tensor_engine.claims import CLAIMS; print(next(c.name
for c in CLAIMS.values() if '<theorem>' in c.theorems()))"`, then `grep -rn 'name="<claim>"' tensor_engine/claims/`;
claims built in loops (`obl_*`, `act_*_lower`, `smooth_readout_bracket_*`, `absint_witness_*`) are found by their
f-string instead (`grep -n 'f"obl_' tensor_engine/claims/absint.py`).

Batches touch disjoint lines and can run in parallel. On a merge conflict in the ledger or the tag dicts, keep both
sides (dict keys alphabetical) and rerun `check_hypotheses`.

| Batch | Areas (theorems in the ledger) | Hypotheses | In shipped-read claims |
|---|---|---|---|
| 1 | Calculus (24) | 318 | 231 |
| 2 | Elementwise (41), RouteFlips (7) | 371 | 234 |
| 3 | StreamMix (9), Recurrence (12), Lipschitz (4), Attention (9), SignFlip (7) | 326 | 312 |
| 4 | Schedules (7), StepConstants (10), Compression (8), Linear (7), Fixpoint (5), Routing (12), Updates (6), Norm (11), UpdateNorms (5), Dropout (4) | 380 | 310 |
| 5 | TransposeBounds (8), AttentionScale (1), Rates (10) | 160 | 46 |
| 6 | NoRank (22), MuonBatch (9) | 323 | 24 |
| 7 | TrainedRules (19), Limits (4), RuleBundles (14) | 280 | 29 |
| 8 | Composition (7), Sums (2), DepthMix (2), GrownMap (4), Precision (2), Capture (9) | 194 | 34 |
| 9 | AbsInt part 1 (21: absint_deps_run_identity_holds … obl_bias_random_init_identity_holds) | 342 | 0 |
| 10 | AbsInt part 2 (11: obl_bias_zero_init_identity_holds … obl_grouped_batched_identity_holds) | 361 | 0 |
| 11 | AbsInt part 3 (12: obl_grouped_fresh_gaussian_identity_holds … obl_linear_step_unchanged_input_identity_holds) | 374 | 0 |
| 12 | AbsInt part 4 (12: obl_linear_zero_init_identity_holds … obl_scale_step_identity_holds) | 357 | 0 |
| 13 | AbsInt part 5 (8: obl_shortconv_random_taps_identity_holds … obl_zero_step_identity_holds), ActLower (28) | 333 | 0 |
| 14 | UpdateActions (12) | 253 | 0 |
| 15 | AdamBatch (18) | 218 | 0 |
| 16 | NetLaw (22), AdamLimit (9), TP4bMu (12) | 339 | 0 |
| 17 | Pairing (13), PositionPairing (8), StableDegree (9), AdamNet (11), AdamRelu (6) | 341 | 0 |
| 18 | AdamSde (22), AdamSdeLimit (5), AdamSdeVariants (7), Coefficients (16), UniformInTime (4), VardimPL (16) | 372 | 0 |
| 19 | Gaussian (6), Readouts (1) | 33 | 0 |
| 20 | TrainedStack (26) | 374 | 0 |
| 21 | ProgramsAS (25), Positivity (23) | 377 | 0 |
| 22 | AttentionAdam (10), AttentionLimit (11), AttnBall (19) | 201 | 0 |
| 23 | DepthRay (23) | 238 | 0 |
| 24 | BatchLimit (16) | 210 | 0 |
| 25 | Blocks (43), BlockDepthTwo (7) | 377 | 0 |
| 26 | ProgramsMeasurable part 1 (36: borel_feedback_constant_identity_holds … vardim_feedback_ratio_modes_identity_holds) | 371 | 0 |
| 27 | ProgramsMeasurable part 2 (7: vardim_hybrid_box_identity_holds … vardim_rankfree_box_identity_holds), ZeroPivotExec (1), ZeroPivotNoGo (1), CharSupport (1), BPLikePlus (3) | 174 | 0 |
| 28 | Vardim part 1 (54: cdc_bplike_plus_master_real_ratios_identity_holds … vardim_feedback_initial_as_of_ratio_identity_holds) | 375 | 0 |
| 29 | Vardim part 2 (19: vardim_feedback_initial_as_of_summable_identity_holds … vardim_unbalanced_transpose_not_prob_identity_holds), GateLevel (14), VardimZdot (2), VardimUniform (9) | 254 | 0 |
| 30 | Outer (46), ProgramsModes (10), StepShare (5) | 329 | 0 |
| 31 | Decay (5), DyckTracking (18), DyckRegion (3), Universality (16), Solver (4), ErfBridge (5), VardimModes (4) | 369 | 0 |
| 32 | SignStein (6), VardimStretched (32), VardimPoincare (4) | 234 | 0 |
| 33 | Programs (37), TPCor (13), HeadScores (2) | 350 | 0 |
| 34 | AttentionHeads (9), CLT (25), HyperFeedback (3), LoraOnset (2), RatesPair (3), RatesGeneral (6), MuonLimit (8) | 327 | 0 |
| 35 | NonSmooth (35) | 335 | 0 |
| 36 | NormLimit (9), NormAdam (13), AdamPositions (6), PostFilter (8), TrainedDeep (11) | 362 | 0 |
| 37 | PreNormLimit (12), Stability (3), RoutedCount (2), ResidualLimit (7), RuleCheck (7) | 296 | 0 |
| 38 | TrainedAttention (13), FilterStates (2), FilterKernels (2), Steps (6), ShiftExp (5), SignLaws (1), FilterWitnesses (1), SinkhornSensitivity (2), HyperDepth (5), SpreadAttention (4) | 350 | 0 |
| 39 | Soundness (4), LrTransfer (6), StreamTransport (4), TPRMT (9), TP4Class (40), TP4ClassCert (1), TP4bDich (26) | 349 | 0 |
| 40 | TrainingNoAtom (7), TransformerAdam (11), WidthRegion (1), DyckTower (5), DyckConverse (4) | 170 | 0 |
