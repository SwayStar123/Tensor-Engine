# Core init coherence, stage 2: the core decides the contraction part

Stage 1 (`origin/cl-core-coherence:results/core_coherence_stage1.md`) found the following. `provenance.coherent_at_init`
decides init CLT/LLN. `Core/Coherence.decide` runs only in certificate replay. On the grid, the core never contradicts
an LLN verdict but misses 25 CLT verdicts: pretrained parameters (18) and exactly-zero sums (7). This branch closes all
25 and makes `coherent_at_init`'s contraction part read the core.

## 1. Core (Lean, `formal/TensorEngine/Core/`)

- **Per summed component.**
  - `Coherence.read` gives each op a `Reading`.
  - `clt` / `exact` are the certificate's readings, unchanged in meaning.
  - `zero`: every term is odd in a parameter that is zero at init.
  - `comps`: one flag per summed coordinate (`Node.sums`), CLT by a fresh draw, a slice (`Slices.slicedComp`, new) or
    zero.
- **Zero case.**
  - `zeroAt` is `psum ∧ pzero`, where `pzero` means the op's parameter is not a `sigma` variable (`CertData.GOp.node`).
  - It is reported only through the new `coherence` request, never in the certificate's `clt`. A zero sum is not
    exact, and `coreUpperOnly` would block lower witnesses.
  - The stage-1 "zero output" variant (`vanish`) was dropped. `psum` says nothing about the sums inside an averaging
    op's output, so a zero output proves nothing there. The 7 zero cases close by the zero-parameter case or by a draw.
- **Premised draw.**
  - A node may carry `premise` (field `pre`). `readings` reads the graph again with each premised parameter as a draw,
    and tags a changed reading with the premises.
  - `readings_sound` states that the reading either is the plain one with no premises, or is the premised graph's
    reading tagged with every premise. `premised_eq` shows that premising changes no unpremised node.
- **Request.**
  - `Api` `coherence` → `Cert.coherenceAnswer`.
  - One row per op with a CLT or zero coordinate: `<output> <all 0|1> <premises|_> <slot>.<axis>;..|-`.
- **Certificate replay.**
  - The override is defined once as `Rules.coreDecided` and used by `Cert.replay` and by `initCoherent_decided`.
  - It now keeps the averaged-count entry. The core does not decide that entry, so an averaging op (`depth_read`)
    passes `psum`: `certificate._param_sums` admits an op whose only count is the averaged one.
- **Proofs** (`Proofs/Core/Coherence.lean`, `Proofs/Core/Slices.lean`; printed in `Proofs/Core/Axioms.lean`, no
  `sorryAx`):
  - `clt_sound`, `exact_sound`, `zero_sound`, `comp_sound`, `decide_sound`, `decide_exact_sound`, `premised_eq`,
    `readings_sound`, `initCoherent_decided`, `slicedComp_sound` (`slicedSum_sound` now follows from it).
  - Trusted, as listed in `Core/Coherence.lean`'s header: the bound graph, slice-flip symmetry (`draw`), parameter
    pairing (`psum`: each summed coordinate has a parameter axis and each term is odd in it), zero parameters, premise
    names and the slice facts' per-op inputs.

## 2. Engine (Python)

- `core.coherence(lines)` binding (`@verified`; fallback `{}`: no sum is read CLT, so it is conservative, and the
  derivation states `UNAVAILABLE`).
- `provenance._init_provenance` asks the core once per graph through `certificate.overlap_lines`, which now:
  - carries `pre`, the `PRETRAINED_SOURCES` premise of a pretrained parameter the engine would otherwise draw (not a
    constant-init gain or bias);
  - drops a stream with no block.
- `core_clt` maps the core's coordinates to the op's dims and premises.
- `primitives/linear._contraction`:
  - A pretrained weight is no longer special-cased: its own source is dropped like any other pretrained source.
  - The core's CLT dims (with their premise) are removed from the coherent ones.
- `provenance._sum_decisions`: the zero and pretrained parameter-side branches are deleted. The core decides what no
  `Contraction` record decides.
- `primitives/depth_read.init_parity` still records its logits sum (`coherent_at_init(every=True)`, the ablation
  set, reads it), but the core now sets its CLT dims and premise. The hand-written zero/random-query verdict is
  deleted. The record names no operands, so the (stack, partial) correlation stays recorded when the logits read
  coherent.
- Kept in provenance, all outside the core's reach today:
  - the parity / own-values verdict (tied heads);
  - the TP Gaussian-product rule. An nn sign-symmetric matrix is CLT even when its input reads it, absent a Wᵀ path.
    This is a limit fact the finite core cannot prove;
  - lineage `apart` reads, diluted reads and `INDEPENDENT_DATA` flips.

## 3. Agreement (re-measured, `results/core_coherence_stage2_measure.py`)

Core reading vs master's provenance, per kind:

| graphs | kind | provenance | core CLT | core not CLT |
|---|---|---|---|---|
| grid | linear | CLT | 215 (16 under `PRETRAINED_SOURCES`) | 0 |
| grid | linear | LLN | 0 | 1 |
| grid | contract | CLT | 20 | 0 |
| grid | grouped | CLT | 9 | 0 |
| grid | depth_read | CLT | 5 | 0 |
| replicas | linear | CLT | 91 | 0 |
| replicas | grouped | CLT | 32 | 0 |
| replicas | contract | CLT | 5 | 8 |
| replicas | depth_read | CLT | 5 | 0 |
| replicas | mix | CLT | 4 | 12 |
| replicas | expand | CLT | 0 | 18 |
| replicas | delta_rule | CLT | 0 | 1 |

- Grid: all 249 CLT verdicts are now core CLT, so the stage-1 disagreements (25) are closed. No LLN verdict is
  contradicted.
- Replicas (`deepseek_v41`, `deepseek_v41_headwise`, `kimi_k3`, reduced): the 39 remaining disagreements are
  parameter-free contractions (`contract`, `mix`, `expand`, `delta_rule`). Provenance reads them CLT through lineage
  `apart` reads, which is the Lean lineage decider's scope (§5).
- This branch's `coherent_at_init` and `premised_sums` equal master's on every grid and replica op. Hence no verdict
  moved.

## 4. Verification

- Build (fresh VM, R2 cache): `python tools/build_core.py` succeeded. `python tools/lean_cache.py build
  TensorEngine.Proofs.Core.Axioms TensorEngine.Proofs.Core.CertAxioms TensorEngine.Core.Api` → `Build completed
  successfully (3829 jobs).`, no `sorryAx`.
- Tests (`-n 4`, one run over test_core, test_provenance, test_lineage, test_claims_attention, test_shared_mean,
  test_streammix, test_derivation_certificate, test_behaviour_dump [the derivation golden], test_plants):
  `5 failed, 2510 passed, 1 skipped, 2 xfailed, 226 warnings in 4218.11s (1:10:18)`.
  - All 5 also fail on master's tree with master's core lib:
    - `test_streammix::test_sinkhorn_defect_bound_reads_the_matrix_size_from_structure`;
    - `test_provenance::test_unrecorded_order_keeps_its_canonical_feature_permutation`;
    - `test_derivation_certificate::test_a_transformer_certifies_strictly_with_a_norms_exact_minimum_and_a_trained_witness`;
    - `test_derivation_certificate::test_the_backward_route_names_its_bounds_rejection`;
    - `test_derivation_certificate::test_an_added_zero_init_parameter_passes_its_input_exact_scale[None]`.
  - The derivation golden passes in full, so no coefficient moved. No certified coefficient became uncertified: the
    golden and the certificate tests pass, and the three certificate failures are master's.
  - After the last binding trim (`core.coherence` inlined): test_core, test_provenance and the core/provenance plants
    give `1 failed, 416 passed, 1 skipped` (the failure is master's `test_unrecorded_order…`).

- Line budget (production, proofs and tests excluded; `git diff master --numstat`):
  - the core decider: Lean +63 (`Coherence` +32, `Chain` +13, `CertData` +5, `Slices` +4, `Rules/Read` +5, `Api` +2,
    `Dependence` +2);
  - its binding and input: `core.py` +18, `certificate.py` +9 (`pre`, the block-less stream, `psum`'s counts);
  - the rest of the Python: +8 (`linear` +3, `provenance` +4, `depth_read` +1). Little Python went: the deleted
    branches (`_sum_decisions`' zero/pretrained cases, depth_read's verdict) were short, and what remains is the
    lineage half that stage 1 already scoped out.
  - Net +98. That is above the Lean decider alone (+63) and 3 above the decider with its binding and input (+95).
    Against the kill condition this is borderline, depending on whether the binding counts as part of the decider.
    The Python shrinks when the lineage decider (§5.1) replaces `Contraction` records.
  - Proofs +96, tests +23.
- Reviews:
  - Statement review. Must-fixes:
    - zero kept out of the certificate's `clt`;
    - `vanish` dropped;
    - the replay override defined once;
    - comments.
  - Code review. Fixed:
    - `_param_sums` refuses unanchored summed dims, so the core cannot grant a reduction it never examined;
    - `pre` is limited to pretrained parameters the engine would draw;
    - the core is asked once per graph, not per sweep;
    - `zero_sound`'s doc names the trusted oddness;
    - long lines.
    - Re-review: the restored depth_read record hid the stack/partial correlation from `correlated_operands` when the
      logits read coherent. Fixed (`operands=()`). Test (fails without the fix):
      `test_a_depth_read_left_coherent_keeps_its_stack_and_partial_correlated`.

## 5. Follow-ups (for `docs/todo.md`)

1. **Lean lineage decider.** It would let `product_coherence` and the primitives' `Contraction` records be deleted.
   - It decides when two operands of a parameter-free contraction (`contract`, `mix`, `expand`, `delta_rule`) or of a
     matrix use read independent sources along a summed axis (`lineage.bounded_along`, `apart_read`,
     `distinct_uses`).
   - It also covers diluted reads (`DILUTED_READS`, `Contraction.diluted`) and data flips read CLT under
     `INDEPENDENT_DATA`.
   - The parity / own-values verdict (a Gaussian leaf read twice, tied heads) and the TP Gaussian-product rule would
     need a limit fact the core cannot prove at finite width. They stay stated or move to a proved limit lemma.
2. `core_clt` maps core coordinates to `Dim` values. Matching by (input, axis) would keep two summed axes of one dim
   apart.
3. The certificate's `graph_lines` still sends a stream with no block, so `wellFormed` fails and replay reads every
   `fresh` false there. It is conservative, not unsound. Move the rewrite into `node_fields`, then re-measure the
   certified set.
4. The premise tag covers a whole `Contraction`, including parity-derived dims. It overstates and never loses a
   premise.
