F200-G14 | DONE | All 49 disagreeing axes triaged: 16 reader wrong, 0 shipped coefficient bugs, 33 comparison gaps; one shipped labelling hole (batch `arange`) found; the probed reader cannot replace the tracking

Reran `python -m experiments.index_map.compare` on `origin/cl-smarter-index-map` (971cd31, on master bbf02df), pinned
corpus versions (torch 2.14.1), verified core built. Its report's numbers reproduce exactly: 4,538 axes compared,
4,489 agree, 49 differ. Verdict: no shipped coefficient is wrong on the corpus. The reader is wrong on 16 axes
(probe resolution), so the probe cannot be the authority; the comparison covers only 53% of axes. The batch
`arange` label is a real shipped hole, silent outside the corpus (minimal model below), width rules unaffected,
batch-axis rules not checked.

## Run

- `tools/build_core.py` first failed on missing GMP headers; after `apt-get install libgmp-dev libuv1-dev` it built.
  Without the core the comparison does not start (`tests/test_lint.py` raises at import).
- 26 cases, 20 traced, 6 refused by the frontend (same six as the prototype's report), 3,180 nodes, 0 not replayed.

## Triage of the 49 differing axes

Verdict: (a) reader wrong, (b) shipped tracking wrong, (c) comparison gap.

| # | axes | where | frontend | reader | verdict |
|---|---|---|---|---|---|
| 1 | 20 | `batch_arange*` = `arange(x.shape[0])`, 16 cases (t5 x3, gemma3 x2) | pos | batch | (c) on the corpus: the node has no users in any case, so no coefficient reads it. The frontend's label is wrong (`arange` is always `Axis("pos")`, frontend.py:7668): see "Shipped hole" |
| 2 | 4 | `hf_whisper*`: `all_positions` = `arange(4)`, its `embedding` axis 0 | pos | feat | (c) the frontend is right (a position table added along T); the reader has no role for an axis with no input lineage and `compare.role_of` calls every non-input root `feat` |
| 3 | 4 | `hf_vit`: `arange_2`, `q_arange`, `arange_3`, `kv_arange` (`arange(5)`) | pos | feat | (c) as row 2; they feed a fixed mask (`attention_mask`, kind const) |
| 4 | 1 | `hf_vit` `q_indices` axis 2 (`[1,1,5,1]`) | pos | feat | (c) as row 2 |
| 5 | 2 | `diffusers_sd3_mmdit` `arange` (128), `diffusers_unet` `arange` (4): sinusoidal timestep frequencies | pos | feat | (c) neither is a position; the frontend's label is a convention for every index axis, and the consumer is a fixed table (`exponent`, kind const), so nothing reads the role |
| 6 | 2 | `diffusers_sd3_mmdit` `output` axes 2, 3 (unpatchify reshape to `[2,4,8,8]`) | pos | (pos, feat) | (c) the reader is finer and literally right (H = patches x patch-size digit of the projection's feature axis); the frontend keeps one role per non-batch axis. Model output, no rule reads it |
| 7 | 10 | `torchvision_resnet` `layer1_0_conv2` .. `layer1_0_bn3`, axes 2, 3 (2x2 maps) | pos | feat | (a) probe resolution: a 3x3 same-padded conv on a 2x2 map moves every output slab, read as `whole`, label lost until the residual add. Checked: the same conv reads `window 3` on 4x4 and 7x7 |
| 8 | 6 | `diffusers_unet` `hidden_states_27` (group_norm), `_28` (silu), `mid_block.resnets.0.conv1`, axes 2, 3 (`[2,16,4,4]`) | pos | feat | (a) the loss starts at the group_norm (its input reads pos, pos), not at a 3x3 window as the prototype's report says: the relation is `whole` and the equivariance rescue does not keep the axis in the graph, though the same probe on an isolated `group_norm` does. Not root-caused; all 27 width-unstable readings are in this case |

Totals: (a) rows 7, 8 = 16 axes; (b) 0; (c) rows 1-6 = 33 axes.

Outside the 49, also comparison gaps:
- 312 unit axes with different roles are not counted as disagreements (a size-1 axis's role is a label).
- 3,639 of 8,617 axes are not compared at all (the frontend keeps no layout for constants, parameters, masks).
- `Axis.keys`, `inserted` and `merged` beyond role order are not compared; six refused cases contribute nothing.
- Corpus extents coincide (B = heads = 2, T = head_dim = 4), which hides and causes misreadings.

## Shipped hole (not a corpus coefficient bug)

Minimal model, `{"x": "BTF"}`, widths (8, 16), MSE:

    h = read(x) + table(torch.arange(x.shape[0]))[:, None, :]    # nn.Embedding(64, w): a row per batch index
    y = write(h)

`frontend.trace` accepts it at B = 2 and B = 3 with no refusal and no stated assumption, lowering the table as a
position table, and `derive_for(..., ADAM)` gives rules identical to the positional twin
(`table(arange(x.shape[1]))[None]`). The width exponents shown are the same for both readings, so no wrong width
coefficient is demonstrated; batch-axis rules (a per-sample row sees one sample per step, a positional row sees B)
were not derived here. A sibling path already refuses this ("a fixed table read at indices built from the batch
extent would be frozen at the traced batch size", `reads_batch_arange`), so the embedding path is an unguarded
hole. The reader's `batch` label is the fact that would close it.

## Verdict on replacement

- The probed reader cannot replace the shipped tracking: 16 wrong axes on feature maps (it would turn H/W into
  features in a ResNet block), and readings that change with width in `diffusers_unet`. Its own report says the
  shipped reader must be symbolic; this triage supports that and adds one unexplained miss (row 8).
- Nothing here shows the shipped tracking producing a wrong coefficient on the corpus.
- Before any replacement: a role rule for axes with no input lineage (rows 2-5, 11 axes), a decision on flattened
  non-batch digits (row 6), and a comparison at distinct prime extents that also covers `keys`, unit axes and the
  47% of axes now skipped.
- Worth taking now, independent of the reader: label `arange` by its bound's extent roles and refuse or model the
  batch-indexed table read above.
