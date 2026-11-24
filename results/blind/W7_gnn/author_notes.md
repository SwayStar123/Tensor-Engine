# gnn author notes (not shown to blind agents)

Frozen at 36fae2e31 (`engine/commit.txt`), one runner job, exit=0. `table.txt` covers all 22 per-base-build
parameters; deeper builds' `layers.*` map to `layers.0` by block-relative path.

## Trace

- `trace(build, lambda m: example(4), None, {"nodes": "BTF", "edges": "BTSF", "adj": "BTS"},
  axes={"width": (32, 64), "depth": (1, 2)})`, `derive_for(graph, ADAM)`, `parameterize(derivation, ADAM)`;
  default assumptions, no geometry, no `free=`. AdamW = the `ADAM` descriptor (wd column).
- Graphs are the batch (B), nodes a position axis (T), the receiver x sender grid two position axes (T, S). The
  depth stack `layers` was found from the builds. The masked neighbour sum `(m * adj[..., None]).sum(2)` traced
  as-is (adj a dense float data input).
- torch names = engine names (`engine/names.json` identity).

## Refusals

All clean `FrontendError`s; no Python crash. Logs in `engine/<repro>.log`.

1. `repro_edge_index_input.py` — the reference PyG formulation (edge list as a per-batch input, gather at senders,
   `index_add_` at receivers):
   `FrontendError: getitem: the index table is computed from the input's values or runtime position extents (a
   data-dependent gather or map is not modelled); only a fixed table is`.
   Expected by design (only fixed index tables are modelled); but it means the PyG / DGL form of a batch of distinct
   graphs cannot be traced at all. (A first attempt passing `edge_index` as one (2, E) tensor failed earlier with
   `integer indexing of a feature axis is not supported` because no layout letter fits the leading 2: an
   authoring artefact, but there is no layout that describes an edge-index tensor.)
2. `repro_index_select_buffer.py` — even a FIXED edge list (buffer) written with `h.index_select(0, src)`, as PyG's
   `MessagePassing.__lift__` gathers, is refused:
   `FrontendError: index_select: operation index_select does not handle non-token physical layout`.
   `index_select` is listed in `INDEX_READS`, and `h[src]` (getitem) at the same table traces
   (`tests/test_frontend_gather.py`); looks like a gap, not a design refusal.
3. `repro_pairwise_cat.py` — the message MLP's input `cat([x_i broadcast over j, e_ij])` (a node tensor expanded /
   repeated onto the pair grid concatenated with a genuine two-position tensor):
   `FrontendError: cat: contraction requires 1 position axes` (misleading wording: it is a concatenation; the
   expanded axis is not read as a position, so the parts' position counts differ). `probe_variants.py` shows
   `expand` and `repeat` both fail, while the blockwise sum `W_r x_i[:, :, None] + W_s x_j[:, None] + W_e e_ij`
   traces.
4. `repro_param_split.py` — writing the concatenated Linear blockwise by splitting ONE weight
   (`self.message_in.weight.split(width, dim=1)` + `F.linear`):
   `FrontendError: getitem_1: split of parameter 'pair.weight' is not supported: a parameter view is selected by
   indexing`.

## Concessions

- Dense-adjacency form instead of the edge-list form (refusals 1, 2); this is what the CASES brief specifies. Node
  count fixed at 6, every ordered pair gets a message, masked by the 0/1 adjacency, summed (sum aggregation; mean
  would need a division by the data-dependent degree, a tensor division).
- The first message layer on `[x_i, x_j, e_ij]` is stored as three Linear blocks (`message_in.receiver` with the
  bias, `.sender`, `.edge`), each initialised N(0, 1/(3 width)) = the concatenated Linear's 1/sqrt(fan_in) law
  (refusals 3, 4). Same function and same init law as one `nn.Linear(3 width, width)`; only the parameter grouping
  differs (the blind solver may give the three blocks per-block rules; they are one tensor in the reference).
  The update MLP's `cat([x_i, a_i])` (two node tensors) traces unchanged.
- Edge features are encoded once and shared by all layers (not updated per layer, as in GINE / many MPNNs; a
  Graph-Network-style edge update would add an edge residual stream).
- Pre-LayerNorm residual layers (DeeperGCN "res+" order) rather than post-norm / BatchNorm.

## Knobs

None: `derivation.factors` is empty, every multiplier column is 1. The residual L^-1 is carried by
`update.2` (init L^-1 n^-1/2, lr L^-1 n^-1).

## Engine output worth a look

- `edge_encoder.*` eps L^(-1/2) n^-1 with lr 1 (depth-free): the encoded edges are read by every layer, and the
  engine reads the L per-layer gradient contributions (each ~L^-1 through `update.2`) as adding incoherently
  (L^-1/2), while elsewhere (`trained depth coherence`) the blocks' writes are read as adding coherently. A blind
  solver may well say eps L^0 (coherent) here; check this cell.
- In-block parameters (`norm`, `message_in.*`, `message_out`, `update.0`): lr depth-free, eps L^-1 n^-1 (gradients
  ~L^-1 behind `update.2`'s L^-1 init); `update.2` eps n^-1 (no L).
- Stated `independent data coordinates`: dense data inputs are read as independent and sign-symmetric; here `adj`
  is a 0/1 mask (mean ~1/2, not sign-symmetric). With a fixed node count it should not move a width / depth
  exponent, but the assumption is violated by this case's data.
- Lint `gauge`: 5 + 2 rescaling symmetries (e.g. edge encoder vs `message_in.edge`), and `non-lazy tensors: open`
  on nearly every tensor; `readout coherence` lists `mul`, `position_reduce`, `concat` etc. with no sign rule.
