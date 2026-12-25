# Census stage 1 (core as the source of init coherence; one Ein visitor): stopped on kill condition (iii)

Lead report, branch `cl-core-coherence`, from master `bbf02df8` (2026-12-25). No production code changed: the kill
condition holds for the visitor before any edit, and item 1 alone does not meet the goal's net-lines and
single-source bar without porting more of provenance than the census estimated (section 3). The measurement below
used a throwaway core request (`coherence`, patch in section 4), not on the branch.

## 1. Kill condition (iii) holds for the generic Ein visitor (item 2)

The visitor is to read only (size from the summed labels, `how` from the core verdict at init or a named Stated
premise in training) and emit `SumGains` / `coherent_split`. Each in-scope rule set reads facts that are neither:

| kind | rule-set reads beyond (size, how, premise) | where read today |
|---|---|---|
| linear (`defn/matrix.py`) | zero-init grown branch with `UpdateGains(fan_in, fan_out, structure, positions, rank)` (optimizer structure and rank: Muon vs Adam differ); `PropagationGain(share)` (dx built through W^T, `matrix.delta`); routed blocks (`support`, `SPARSE_ALIGNED_SUM`); lookup rows (`selects`, `read_share`, `matrix.window` / `matches_lookup`); broadcast prefix sums | matrix.window, param geometry, propagation shares, route support |
| contract (`primitives/contract.py`) | backward over visible / attending key counts (`softmax.VISIBLE`, `ATTENDING`); self-diagonal `same_inputs` | softmax readers, `key_count` attrs |
| mix (`primitives/mix.py`) | delta through `FixedSums` / `DeviatingAlong` / `OnCopies` channels (weights with fixed sums along the axis) | `Primitive.fixed_sums`, copy flow |
| key_sum (attend) | simplex weights (`ATTEND_MEAN_PLUS_NOISE` over visible keys), across-overlap (`ATTENTION_SCORE_SCALE_MOMENT`), coherent average | `key_sum.score_sizes`, `softmax.softmax_of`, `Overlap` |
| `laws._ein` | moment law with constants (`sqrt(numel)` times RMS product, Gram rho per sort): a first-step constant, not an exponent | first-step evaluator |

Reading these from the visitor needs per-shape readers (the ones it was meant to delete) or base-class hooks to expose
them: (iii). Dropping them changes coefficients: (i). Only `feature_reduce` / `position_reduce` (`linear_reduction`)
and the init-forward branches of linear / contract / mix are pure `SumGains` instantiations, and they already are
(`coherent_split`, `LINEAR_INIT_FORWARD`, `CONTRACT_INIT_FORWARD`, `WEIGHTED_SUM_ORTHOGONAL`): no lines to save there.
The reductions are mostly `Red` nodes, not two-operand `Ein`s, so an `Ein` visitor would not reach them anyway.
An independent read-only subagent check (not given this conclusion) found the same: only the reductions reproduce
exactly; matrix, mix, key_sum and grouped do not; contract only once (c) carries assumption values and the adjoint's
key counts.

## 2. Kill condition (ii) does not hold on the grid: measurement

Per op whose rules read `init_coherent` (`rules.reads_init_coherence`) or that provenance records: provenance's
`coherent_at_init` dims vs `Core/Coherence.decide` (`cltAt || slicedSum`) on `certificate.overlap_lines`.

Grid (`tests/derivation_grid.GRAPHS`), 250 ops:

| kind | agree: both CLT | agree: prov LLN, core not CLT | prov CLT, core not CLT | prov LLN, core CLT |
|---|---|---|---|---|
| linear | 197 | 1 | 18 | 0 |
| contract | 18 | 0 | 2 | 0 |
| grouped | 9 | 0 | 0 | 0 |
| depth_read | 0 | 0 | 5 | 0 |

The core never contradicts an LLN verdict (it has no LLN claim; an LLN read is an upper bound by the triangle
inequality). All 25 disagreements are CLT provenance derives and the core does not prove, in two classes:

- **Pretrained parameters (18):** `pretrained_mlp` W_h1, W_out; `pretrained_deep` / `pretrained_ngpt` W_q, W_k, W_v,
  scores, W_o, W_up, W_down, unembed. Provenance reads them CLT under `PRETRAINED_SOURCES` (a premise). The core's
  `cltAt` needs a sign-symmetric draw (`draw`), which a pretrained value is not. Fix: a premised-draw flag on the
  node, the verdict tagged with the premise it rests on.
- **Exactly zero sums (7):** `readout_stack*` mid.down (zero-init weight), `attnres` read_* ("a zero query: exactly
  zero logits"). Provenance reads a zero sum CLT; the core requires a nonzero draw. Fix: `cltAt` also where the
  node's output is exactly zero at init (`Node.zero`); trivially sound.

Release replicas: section 5.

## 3. Why item 1 alone was not done in this change

The grid-clean core extensions (premised draw, zero output) are small. Deleting provenance's init-coherence path is
not, because provenance decides verdicts the core cannot, outside the grid:

- per-dim (mixed) verdicts: the core answers per op; `coherent_split` / `COHERENT_SIZE` need per summed coordinate
  (the Slices facts are already per component, so this is an interface change);
- lineage "apart" reads (`provenance.apart_read`, `distinct_uses`: one source at distinct coordinates, e.g. rotation
  halves) and diluted reads (`DILUTED_READS`): ~70 test assertions over `init_coherence` (`test_lineage.py`,
  `test_provenance.py`, `test_claims_attention.py`, `test_shared_mean.py`, `test_streammix.py`, ...);
- data flips under `INDEPENDENT_DATA` (a premise on the input law);
- consumers of `Contraction` beyond `coherent_at_init`: `correlated_operands`, `laws.py:272` moments,
  `solve.py:9507` diluted sites, `delta_rule`'s intermediate score sums (`of_output=False`).

Porting the parity / lineage algebra into Lean with soundness proofs is the real size of item 1 (J: well above the
census's 300-600 Lean lines). Switching without it reads those graphs coherent (sound from above, but a capability
loss on every lineage-decided CLT).

## 4. Scoped next steps (follow-ups for `docs/todo.md`)

1. Core: `Coherence.decide` per summed component, plus the zero-output and premised-draw cases, with soundness
   proofs; expose a `coherence` request (the measurement used this patch to `Core/Chain.lean` / `Core/Api.lean`):

   ```lean
   def coherenceAnswer (text : String) : Except String String := do
     let c ← parse text
     pure ("\n".intercalate (c.ops.zipIdx.filterMap fun (g, j) =>
       if c.clt.getD j false then some s!"{Protocol.pctEncode g.out} {if c.exact.getD j false then 1 else 0}" else none))
   -- Api.call:  | "coherence" :: lines => Cert.coherenceAnswer ("\n".intercalate lines)
   ```
2. Then make `coherent_at_init`'s contraction part read the core where it decides and keep provenance only for the
   lineage / diluted / data-flip classes; measure the golden. That is a partial single source, worth it only as a
   step toward a Lean lineage decider.
3. A Lean lineage decider (apart reads, diluted reads) before deleting `product_coherence` and the primitives'
   `Contraction` records.
4. Drop the "one Ein visitor" target: the in-scope rule sets already use `SumGains`; what is per-kind is facts
   (update structure, propagation share, simplex, fixed sums), each its own core fact if wanted.

## 5. Release replicas
`tools/behaviour_dump.REPLICA_GOLDENS`' models at `experiments.models.frontier.REDUCED`, same comparison:

| kind | both CLT | prov CLT, core not CLT |
|---|---|---|
| linear | 91 | 0 |
| grouped | 32 | 0 |
| contract | 5 | 8 |
| mix | 4 | 12 |
| expand | 0 | 18 |
| delta_rule | 0 | 1 |
| depth_read | 0 | 5 |

Every disagreement but depth_read sums only fixed-size dims (head_dim `f16`, `f4`, at exponent 0; `rules.summed_dims`
with `provenance.grows` false) or no feature dim (expand: copies, outside this scope), so it moves no exponent. The 5
`kimi_k3` depth_read ops are the zero-query class above. No disagreement where provenance reads LLN: (ii) does not
hold on the release models either.

Reproduce: `results/core_coherence_measure.py` (needs the section 4 patch built into the core).
