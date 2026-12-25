# F200-G18: breaking the prototype index-map reader (origin/cl-smarter-index-map 971cd31, master bbf02df)

Verdict: **NEGATIVE for the probe as a reader.** 19 of 55 adversarial cases give a wrong role on the final node, and
6 more give right roles with a wrong relation or support. Every failure is silent: a fresh `feat` label or a
confident relation, never `unknown`. The map language itself held (crops, pads, flips, windows, causal masks, fused
regroups all read correctly). The report's design (symbolic table, core decides, `unknown` otherwise) survives, with
the additions in "What a final reader must handle".

Setup: torch 2.16.0, GMP 6.3.0. `build_core` was not run (no Lean toolchain installed in the 45 min budget), so
`experiments.index_map.compare` and the frontend do not import here; the reader is driven directly
(`harness.py`: `fx.symbolic_trace`, a recording interpreter, `Reader.run`). No frontend comparison was made.

Repro (the reader is not on this branch):

    git checkout origin/cl-smarter-index-map -- experiments/index_map
    python -m fleet.G18.verdicts        # verdicts.txt: reader vs true roles per case
    python -m fleet.G18.cases [prefix]  # output.txt: every node's roles and relations

True roles in `verdicts.py` are stated by hand from each op's definition. Input is `x` (B=2, T=6, F=8), layout BTF.

## Results (reader vs truth on the final node)

| case | reader | truth | cause |
|---|---|---|---|
| 1a sliding `as_strided`, 1e unfold | window, roles right | same | ok |
| 1b `as_strided` bleeding batch rows into positions | axis 1 = (fresh, pos) | (batch, pos) mixed | digit fit hides the batch source |
| 1c `as_strided` of a crop (reads base storage) | not replayed -> feat, feat, feat | batch, pos, feat | replay failure falls back to fresh labels |
| 1d `as_strided` of an expand | axis 1 a copy (feat) | pos: the base's real positions | the probe clones the operand, losing its storage |
| 2a, 2b write into `zeros_like` (slice, transposed view) | feat, feat, feat | batch, pos, feat | mutation invisible: labels come from the creating node |
| 2c `mul_` | roles right, every relation `whole` | identity | the probe's own replays mutate the shared operand |
| 2d `y[:, 2:].zero_()`, 2e write through a view | identity, full coverage | positions 2.. constant; one row a stored tensor | same as 2a |
| 3a, 3b gather by argsort (3b: recorded index is the identity) | batch, **batch**, feat | batch, pos, feat | partial sensitivity of argsort reads as `window` from the batch axis |
| 3c per-row index gather | batch, feat, feat | batch, pos, feat | relation `other` -> fresh |
| 3d batch gather by data | `affine[1, -1]` (a flip) | data-dependent permutation | one recorded index, B = 2 |
| 3e topk over positions | feat, with a bogus radix digit | selected positions | data dependence read as `digits` |
| 4a causal `masked_fill` (bool), 4d | prefix / suffix, table | same | ok |
| 4b float 0/1 mask, 4c additive -inf mask | identity, full coverage | positions 3.. dead; causal | `generic` redraws float buffers, erasing the mask |
| 4e hardtanh, 4f clamp(max=1), 4g sign | `none` -> feat, feat, feat (propagates) | batch, pos, feat | probe point in [1, 2], perturbed upward: saturated |
| 5a-5c, 5e, 5f shift, causal conv, cumsum, tril, crop | right | same | ok |
| 5d `x[:, :F]` with T == F | identity | crop bound by F | coinciding extents (the report's known class) |
| 6a-6f fused blocks, [D \| 4] split, regroup across the seam | roles right | same | ok; the labels carry no growth rate, so no rate fact exists to be wrong |
| 7a, 7b, 7f batch crop, concat with flip, fold and back | right | same | ok |
| 7c batch concat with a stored tensor | batch | batch plus 3 fixed rows | `preferred` keeps the declared label |
| 7d batch roll then product, 7e centre over the batch | clean batch axis (roll read as flip) | rows coupled across the batch | labels drop `whole`; B = 2 |
| 7g `stack([x[0], x[1]], 1)` | pos, **feat**, feat | pos, batch, feat | `part` relations carry no label |
| 7h batch of one | feat | batch | a unit axis keeps no label |
| 7i `x.transpose(0, 1) + x`, B == T | batch, pos | both axes batch-and-pos | `preferred` picks one of two declared labels silently |
| 7j, 9f index or flip of a flattened (B*T) axis, unflattened | batch, **batch**, feat | batch, pos, feat | `via` collapses a multi-digit label to one digit |
| 8a, 8c-8e keepdim/expand, outer pair, size-1 broadcast | right | same | ok |
| 8b stored (1, T, D) table + (B, 1, D) | feat | pos | stored axes have no lineage (the report's open "convention" item) |
| 9a-9e flip, flip + strided crop, palindrome, reversed index | affine, step -1, roles right | same | ok (torch has no negative strides; flip is the only form) |

## Would a wrong fact reach a coefficient?

Today no: the prototype is not wired into the engine. Under the report's migration (not tested, inferred from the
frontend's use of `Axis.role`):

- Step 1 (cross-check against `Value.axes`): a wrong reading is a spurious `FrontendError` where the frontend is
  right. Sound, but 4e-4g would refuse any model with a saturating activation.
- Steps 2-6 (reader is the authority): batch or pos read as feat (1c, 1d, 2a, 2b, 3c, 3e, 4e-4g, 7g, 7h, 8b) turns a
  data axis into a width axis, so fan-in and the scaling axis change: this reaches coefficients. Pos read as batch
  (3a, 3b, 7j, 9f) would more likely hit the frontend's more-than-one-batch-axis refusal. The silent ones are the
  dangerous ones: 7c, 7d, 7e, 7i (batch purity) and 2d, 4b, 4c (coverage) raise nothing.

## What a final reader must handle (minimal cases)

1. **No value probing as the source of facts.** Saturation (4e), redrawn float masks (4b), one recorded index (3d),
   coinciding extents (5d, 7d, 7i). Minimal: `hardtanh(x)`; `x * keep`; `x[:, :x.shape[2]]` at T == F.
2. **Failure is `unknown`, never a fresh label** (1c, 3c, 3e, 7g). A fresh label is a positive claim of a feature axis.
3. **Storage, not values, for view ops.** `as_strided` reads the base (1c, 1d) and can mix axes (1b): either the map
   is taken on the base storage with the operand's offset and strides, or the op is `unknown`.
4. **Aliasing and in-place writes.** A write through any view relabels every alias from then on (2a, 2b, 2d, 2e).
   Minimal: `y = zeros_like(x)`, `y[:, 1:].copy_(x[:, :-1])`.
5. **Data-dependent indices are `gather` with an unknown table**, lineage kept, order and bijection not (3a-3e).
6. **Order-keeping maps act on the whole multi-digit label** (7j, 9f): a flip or index of a flattened (B*T) axis
   keeps both digits or is `unknown`.
7. **Joins keep every source.** Concat along batch with a non-batch operand (7c), stack of batch selections (7g),
   two declared axes lined up by broadcast (7i) are a mixed axis or a refusal, not the preferred label.
8. **Batch purity is a fact of its own.** Roll, flip, gather or reduction over the batch (7d, 7e) leaves the role
   and breaks independence of examples.
9. **Supports compose across nodes.** Causal and mask supports (4a-4c, 2d) are per-node relations today and are lost
   at the next `whole` (softmax), so "coverage of positions" is not yet a function of the labels.
10. **Extents as `Size`, per block.** Fused blocks (6a) need `dim` against `lit` on each part; unit axes (7h, 8b)
    need a stated lineage rule.
