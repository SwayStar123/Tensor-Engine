# AbsInt send-backs — batches 9 and 10

None of these claims has a shipped read or a premise key on either side. The mathematical
conditions below are hypotheses of conditional lemmas, not evidence that a shipped rule
silently assumes them. Counts are untagged Lean dump occurrences, including used data:
323 of 342 in batch 9 and all 361 in batch 10. The batch boundary is between random and zero bias.

## Composition and witnesses (batch 9)

Theorem | Hypothesis | Why
--- | --- | ---
`absint_deps_run_identity_holds` (3) | `env`, `nodes`, `final` | Used data; the conclusion relates their sources.
`absint_of_kinds_identity_holds` (11) | `∀ a, 0 ≤ r a`; inputs satisfy `ConcF`; every node has a sound kind with satisfied precondition; `∀ v ∈ final, ∃ c, v = .ok c`; `A`, `r`, `asm`, `S`, `nodes`, `env`, `final` | The ray sign, input bounds/laws and local soundness are not definitions. Even a successful run can return UNKNOWN entries; the all-known condition guards the exponent comparison only. Remaining binders are used data.
`absint_step_of_kinds_identity_holds` (14) | `∀ a, 0 ≤ r a`; `d.MomentSat`; `CrossBound` for every declared pair; inputs satisfy `StepConc`; each node has a sound step kind with satisfied precondition; `A`, `r`, `asm`, `S`, `d`, `U`, `nodes`, `env`, `final` | No mapped ray, moment, joint change, input certificate or local soundness premise. Declaring bounds does not establish them. Remaining binders are used data.
`absint_step_sweep_identity_holds` (6) | `∀ v ∈ final, ∃ c, v = .ok c`; `d`, `nodes`, `env`, `final`, `S` | The step run can also return UNKNOWN; success alone does not ensure every value is available for comparison. Remaining binders are used data.
`absint_reduce_witness_identity_holds` (2) | `asm`, `S` | Used interpretation and source family, not hypotheses asserting independence.
`absint_witness_identity_holds`, `absint_witness_attn_prefix_identity_holds`, `absint_witness_catnorm_identity_holds`, `absint_witness_mlp2_identity_holds`, `absint_witness_parallel_identity_holds` (1 each) | `asm` | Used interpretation of named assumptions in `ConcE`.
`absint_step_witness_identity_holds`, `absint_step_witness_aligned_identity_holds`, `absint_step_witness_chain_identity_holds`, `absint_step_witness_hidden_identity_holds` (1 each) | `asm` | Used interpretation of named assumptions in `StepConc`.

## Shared obligation binders (both batches)

The generator in `tensor_engine/claims/obligations.py` applies `KindSound` or `StepKindSound`; it does not bind the
hypotheses inside them. Tagging these in place changes other batches (11–13), while spelling
out the predicates in just these obligations would change more than binder names. This is
why even index and threshold conditions remain here. Apply the shared rows once per kind (twice for each
bias theorem) to the obligations listed in the next section.

Scope | Hypothesis | Why
--- | --- | ---
Both | `∀ a, 0 ≤ r a`; `n.op.op.kind = kind`; `pre …` | No mapped ray condition. Dispatch equality and the entire local precondition are shared binders.
Both | `List.Forall₂ … cs` | The inputs must satisfy their certificates (`ConcF` at init, `StepConc` at step); not guaranteed by giving them names.
Both | `n.missingFact cs = none` / `n.missing d cs = none`; `n.certify cs = some c` / `n.certify d cs = some c` | Local transfer requires no missing fact or moment and a successful certificate; the run admits UNKNOWN instead.
Step | `d.MomentSat A r μ U`; `d.CrossSat A r μ ins` | Requires actual moment bounds and cross terms, not just declarations.
Init | `∀ s ∈ c.stated, asm s` twice | Assumes the certificate's named conditions in `Conc` and `Facts`; their names vary with c.
Init | `1 ≤ N`, `c.N0 ≤ N` for integrability and again for the bounds; `c.lo = some l` twice | Thresholds and optional lower-bound branch in `Conc` and `Within`.
Init | `c.law.m4 = some M`, `c.law.gmix = some T`, `c.law.rows = some w`, each with `1 ≤ N` and `c.N0 ≤ N`; `ρ < w.R N`, `k < w.K N` | Optional fact branches, thresholds and row indices in `LawHolds`.
Init | `1 ≤ N` | Domain of entry measurability in `VecMeas`.
Both | `A`, `r`, `asm`, `S`, `n`, `cs`, `c` | Used axes, rates, interpretation, sources, node and certificates. The first four and `cs` are also `bundle@-`.
Init | `ω : Ω` | `bundle@-`: the row-position bound does not use this draw, but the row-value assertions do. No global inhabitant of arbitrary Ω.
Step | `d`, `U` | Used update declaration and update values.

Thus an init block has 26 proposition and 8 data binders; a step block has 8 and 9.
The step blocks are `obl_concat_step_identity_holds`, `obl_expand_step_identity_holds` and
`obl_gain_step_identity_holds`. All others below are init.

Apart from the activation witnesses below, the project data here have **no premise fields**.
`Node`/`StepNode` and their op records describe the computation; `Cert`, `DCert`, `Law`,
`RowLayout`, `UpdateDecl`, `Update` and `CatPart` contain data, not proofs of the corresponding
bounds. `StepCert` is a pair; `Streams` and `Exp` are list aliases. Renaming used data would
require rewriting the body. The same applies to the data in the composition table.

## Obligation-specific inputs

Each row names the `pre` input in the common block above. The precondition is one binder, not a
set of separately taggable fields. Examples of its restrictions follow; no side lists a premise
covering the whole precondition. Counts include the common block(s) and any extra binders named here.

Theorem | Hypothesis | Why
--- | --- | ---
`obl_act_exec_identity_holds` (36) | `Pre.actExec w`; `fn`, `w : ActMoments fn` | Fixes the activation execution and certificate maps. The witness requires Gaussian and pointwise bounds.
`obl_act_offset_identity_holds` (36) | `Pre.actOffsetExec w`; `fn`, `w : ActOffsetMoments fn` | Execution, probability and positive sizes; the witness requires a quadratic envelope and paired lower bound.
`obl_act_range_identity_holds` (36) | `Pre.actRangeExec w`; `fn`, `w : ActRangeMoments fn` | Every input entry must lie almost surely in the witness's bounded interval for every N ≥ 1.
`obl_add_dominant_identity_holds` (34) | `Pre.addDominant` | Equal sizes, specified addition, constants and law maps, no pretrained part. Cannot name these separately.
`obl_add_orthogonal_identity_holds` (34) | `Pre.addOrthogonal` | Includes `Sources S μ`: independence for disjoint source sets, not just addition's shape.
`obl_attend_coherent_identity_holds` (34) | `Pre.attendFixed CK` | Fixed key exponent, key count ≤ CK, row checks, discharge of spread attention.
`obl_bias_random_init_identity_holds` (68) | `Pre.biasRandom C` for bias and score_bias | Independent sources, centered draw and two-sided second-moment scaling with positive lower constant.
`obl_bias_zero_init_identity_holds` (68) | `Pre.biasZero` for bias and score_bias | No init scale, a grown part, and exactly zero bias at every entry and draw.
`obl_concat_parts_identity_holds` (36) | `Pre.concatParts ps tot ct Ct N0`; `ps`, `tot` | Bijection and two-sided size bounds for every part and the total. Both data parameters are used.
`obl_concat_step_identity_holds` (19) | `Pre.concatStep ps tot ct Ct N0`; `ps`, `tot` | Includes concatParts, unchanged execution, order gap and positive order. Both data parameters are used.
`obl_contract_self_diagonal_identity_holds` (34) | `Pre.contractCoherent C` | Same inputs or matching coherence declaration, fan and multiplier bounds, fourth-moment check.
`obl_depth_push_append_identity_holds` (34) | `Pre.depthPushAppend L N0` | Positive L, stack size ≥ L times entry size past threshold and nonnegative depth exponent.
`obl_depth_read_convex_identity_holds` (34) | `Pre.depthReadFixed load` | Nonnegative loads bounding input/output size ratios, fixed stack depth exponent and source measurability.
`obl_expand_copies_identity_holds` (34) | `Pre.expandRepeat` | Positive copy count and bijection with input × copies, in the same binder as execution.
`obl_expand_step_identity_holds` (17) | `Pre.expandStep` | Includes expandRepeat, unchanged execution and matching positive moment order.
`obl_gain_bounded_identity_holds` (34) | `Pre.gainBounded w cHi cLo N0` | Every squared gain lies between scaled bounds with a strictly positive lower constant.
`obl_gain_step_identity_holds` (17) | `Pre.gainStep w cHi cLo N0` | Includes gainBounded and ProductStep: specific update scales, order two needing order four, measurability and broadcast shape.
`obl_grouped_batched_identity_holds` (34) | `Pre.groupedBatched C` | Independent sources, within-row zero cross products and common second moments, two-sided fan, draw-scale and multiplier bounds.

The three activation witnesses are **used data**, as are their function names. Their proof fields are:

- `ActMoments`: `exec` identifies the op, `meas` requires measurability; `upper`, `lip_nonneg`, `lip_sq` and `lower` impose the moment, growth and conditional mixture bounds.
- `ActOffsetMoments`: `exec`, `meas` as above; `a_nonneg`, `b_nonneg`, `c_nonneg`, `sq_le`, `lo_pos`, `pair` are the envelope and lower-bound premises.
- `ActRangeMoments`: `exec`, `meas` as above; `M_nonneg`, `lo_pos`, `range` require a nonnegative radius and positive two-sided bound within it. The input-range restriction itself is in the precondition, not the witness.
