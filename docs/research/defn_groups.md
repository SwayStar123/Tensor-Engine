# Defn: deriving hooks from the term, by hook family

The countdown is the O38 allowlist (`tests/primitive_hooks.json`): 1,421 entries over 178 hooks and 44 kinds on master
(69327d0dcd), headline first; hook-free kinds second (0/44). Porting kind by kind cannot make a kind hook-free: five
hooks (`carried`, `dependence`, `init_parity`, `limit`, `lipschitz`) are hand-written in all 44 kinds and the top 20
hooks hold 48% of the entries. So work splits by hook, across all kinds:

- **Terms** (operation-calculus lead): the Defn terms of the 24 kinds still without one land from `pc/wave1`
  (af9dcc3717) in small pieces (G2 matrices, G4 depth, G5 moves, G3 attention), each in `tests/test_defn.py`'s
  term-vs-kernel check, deleting only hooks the existing term-derived defaults already compute. `run` (24) and
  `forward_sums` (17) fall only as these land.
- **H1 structural/algebraic**: zeros, sums, affine/homogeneity, index maps and layouts, equivariance, liveness, traces.
- **H2 dependence/law**: dependence, capture law, init parity, own stated premises.
- **H3 moments, first step and limits**: predict, own gains, base value, tails, first step, TP limit, Lipschitz.

A hook family moves into the calculus once for every kind (CLAUDE.md "Calculus first"); its allowlist entries go in
the same change. A derived answer that differs from a hand rule is the fix, unless it is a soundness loss.

## The top 34 hooks (936 of 1,421 entries)

Status: **A** derivable now (base.py has a term-derived default; remaining entries are kinds without a term or
overrides to reconcile), **B** needs a term annotation, **C** needs new calculus. `tk`: allowlisted kinds with a term.

| hook | entries (tk) | needs | lead |
|---|---|---|---|
| carried | 44 (20) | A: from `reads.axis_links` (an input feature axis linked to the output, not to the parameter); no default yet | H1 |
| dependence | 44 (20) | C: dependence calculus; structural pairs from `structure.multiplied`, averaging from `contractions.mixture_axis`; the rest are stated modelling premises | H2 |
| init_parity | 44 (20) | C: parity over the term (`ACTIVATIONS[fn].odd`, product parity, symmetric draws) | H2 |
| limit | 44 (20) | C: term-to-TP-tape compiler | H3 |
| lipschitz | 44 (20) | C: Lipschitz calculus over the term (per-fn claims exist: `act.lipschitz_claim`) | H3 |
| constants | 41 (19) | C (small): constant propagation through the term (`scalar.uniform` is the one-value case) | H1 |
| predict | 41 (17) | A: `laws.predict`/`evaluate`; extend `evaluate` where kinds still override | H3 |
| gradient_order | 23 (0) | A: `diff.tangent` of the value (through a stop-gradient), inf where `reads_value` is false; derived | H1 |
| capture_law | 34 (20) | C: capture-law calculus (none in defn) | H2 |
| rescaling | 34 (18) | C (small): homogeneity reader (`structure._degree` + `ACTIVATIONS.scale`, degree 0 for norms) | H1 |
| first_step | 32 (18) | C: first-step calculus | H3 |
| forward_zero | 31 (7) | A: `scalar.jet(...).zero` | H1 |
| changes | 30 (6) | A: `jet(...).changes` | H1 |
| own_gains | 29 (14) | A: `structure.own_gains`; extend for the 14 kinds with a term | H3 |
| backward_zero | 28 (4) | A: `jet(...).dead` | H1 |
| keeps_entries | 25 (1) | A: `scalar(...).keeps`; open: reshape (its physical term names a repeated batch axis twice: the core rejects it) | H1 |
| axis_links | 26 (2) | A: `reads.axis_links` | H1 |
| index_map | 26 (2) | A: `reads` index map; open: mul's zero-gate unsure (graph-level), reshape's regroups, folds, origins | H1 |
| invariance | 26 (11) | C: invariance transfer over the term (only SCALE is derived, via `rescaling`) | H1 |
| run | 24 (0) | A: `executes_as`; falls as terms land | H1 |
| sum_rule | 24 (9) | A: `accumulate.sites`/`coherence`; 9 termed kinds hit `undeclared` sites | H1 |
| affine | 23 (12) | C (small): affine variant of `structure._degree` | H1 |
| lipschitz_layouts | 22 (16) | A (partial): entrywise via `pointwise.same_coordinates`; the rest follow lipschitz | H1 |
| own_stated | 21 (8) | A (partial): wire the per-node premise readers (`matrix.stated`, `normalise._stated`, `fold._stated`, `scan._stated`, `key_sum._stated`, `rules._activation_stated`) | H2 |
| equivariant | 19 (12) | C (small): from moves, fixed tables and mixing labels (`position_map`, `axis_links`); the core's `Ties` trusts it | H1 |
| first_step_profile | 18 (16) | A (partial): CARRIES from `elementwise`/`plain_sum`; MAPS goes with first_step | H3 |
| forward_sums | 17 (0) | A: `counts.forward_sums`; falls as terms land | H1 |
| trace | 16 (4) | B: a torch-function surface annotation (callable, argument-to-input/attr map) | H1 |
| traced | 16 (4) | B: the same annotation | H1 |
| entry_tail | 15 (11) | C: tail calculus (only the `keeps_entries` case is derived) | H3 |
| local_along | 15 (1) | A: `reads` | H1 |
| base_value | 14 (10) | A (partial): `queries.base_value` covers activation and radial only | H3 |
| capture_inputs | 14 (6) | C: with capture_law | H2 |
| first_step_excluded | 14 (2) | C: goes when first_step covers the kind | H3 |

Totals: A 18 (6 partial), B 2, C 14 (4 small); H1 20 hooks, H2 5, H3 9.

**Lessons from G0:** a term that disagrees with a hand-written hook it does not replace crashes (`index_map` vs a
derived layout): derive both or neither. The verified-core cross-checks (`reads.covers_members`, …) now run on every
kind with a term; a refusal there that master did not raise is usually a master bug (G0: a row-major regroup into a
route was read dense), not a reason to bypass the core. The linear rule set's parts live once, in `defn.matrix` (read them as `matrix.X`;
`primitives.linear` only binds them for the generated Lean). `RuleSet.source` marks instruction transfers only: setting
it on a hand rule set breaks every op of that kind. Run every generator (`claims`, `rulelang`, `solver_certificates`,
`coefficient_certificates`, `gen_rulecheck_claims`) on the landing head: a changed derivation renumbers certificate
witness rows. What an instruction needs beyond its rules (`stated`, `decided`) goes on its `defn.rules.Transfer`, not on
the kind (G0 moved delta_rule's `decided` there). Run heavy jobs one at a time on a 15 GB box: two pytest runs, or a lake
build beside one, OOM-kill workers.
