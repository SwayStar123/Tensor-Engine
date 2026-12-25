F200-S11 | DONE | 1 finding: a dilated grouped/depthwise conv at stride 1 is certified to read every input position; torch leaves positions unread (no refusal). Extents, window tables, pool coverage and the other layout ops are clean or refused.

# F200-S11: layout primitives and index maps vs torch (labelled tensors)

Master bbf02df, verified core built (`tools/build_core.py`, exit 0). Oracle: unique ids per input entry (one-hot
channels through a ones kernel, `probe_pure.py`) and, on the traced module, the gradient support of the tensor feeding
the layout op (`probe_trace.py`). Engine side: `graph.count_value`, `dependence.windows`, `spatial_pool.covers`,
`index_maps.reads` through `trace`. Raw outputs: `probe_pure.out`, `probe_trace.out`, `probe_dead.out`.

## Finding 1 (medium; unsound certain read, coefficient change not demonstrated)

`primitives/linear.py:94-96` `covers(op)` = "no `stride` recorded", used by `primitives/grouped.py:66`
(`Map(("window", covers(op)))`). Stride 1 covers only undilated windows: with dilation d the taps' input intervals
`[t*d - p, t*d - p + m - 1]` (m = output extent) are contiguous only when `m >= d` (or k = 1).

```python
nn.Conv2d(w, w, 2, dilation=3, groups=w, bias=False)   # (also groups=2) on a 5 x 5 map, after a 1x1 stem
# index_maps.reads(graph)[stem output]: got  must=None (every position proven read), may=None
# torch gradient support:               expected 16/25; row/col 2 unread (flat 2,7,10..14,17,22)
```

Pure grid (stride 1, n<=12, k<=4, p<=2, d<=3): 24 of 368 shapes leave positions unread, all with d > 1
(e.g. k=3, d=2, p=1, n=3 reads only the centre: 1/9). The ungrouped `nn.Conv2d` path is conservative (`must=[]`) on the
same shapes, so only the grouped/depthwise path claims it.

Consequence probe (`probe_dead.py`): `b(F.pad(a(x), (2,2,2,2)))` with `b` depthwise k=2, d=3 on the 5 x 5 map:
`a.weight.grad` is exactly 0 in torch; the engine reports the pad's output as read at every position
(`must=None`) and returns the same coefficient table as for d=1, with no refusal and no stated premise. `a.weight`'s
own read stays unproven (`must=[]`, the pad's transfer is conservative), so I did not exhibit an exponent that moves;
the false fact is a certain read (`solve.unproven_edges` and the floors in `index_maps._floors` consume it).

General fix: `covers` reads the recorded spatial attributes per axis, as `spatial_pool.covers` already does
(`(d == 1 or k == 1) and s <= k and` the end-remainder test), i.e. one coverage rule for every windowed op, taken from
the op's `Aff` term (lo, hi, stride, dilation, kernel) rather than from the absence of a key; a plant with d > 1.

## Checked and clean

- `conv_extent` vs `F.conv2d` output size: 1472 shapes (n<=12, k<=4, s<=4, p<=2, d<=3), 0 disagree.
- `("pool", ...)` extent vs `avg_pool2d` (970 shapes) and `max_pool2d` with dilation (930), floor and ceil mode,
  including the dropped last window: 0 disagree.
- `dependence.windows` (per-output read sets) vs labelled conv: 1472 shapes, 0 disagree.
- `spatial_pool.covers` (fixed extent and unknown extent) never claims coverage torch lacks: 970 shapes each.
- Traced reads sound (no unread position in `must`, no read one outside `may`): conv k3 / p1 / s2 / k2 s2 / dilated
  ungrouped / n=1; avg pool floor, ceil, padded, s>k, k=1; max pool (incl. dilation, ceil); adaptive avg; unfold with
  dilation and stride; `flatten(-2)`, `flatten(2).transpose(-1,-2)`, `mean(-1)`, `mean((-2,-1), keepdim=True)`,
  `narrow(-1,1,2)`, negative `F.pad`, `roll(1,-1)`, `interpolate(scale_factor=2)`.
- Refused (FrontendError, no coefficient): `h[..., -1]`, `h[..., -2:]`, strided position slices, `select(-2,0)`,
  `squeeze(-1)` of a size-1 axis, `unsqueeze(-1)` (graph check: shape differs), `flip`, `permute`+index,
  `pixel_unshuffle`, `interpolate(size=)`, `chunk/split/unbind` along positions, `index_select` (graph check).

## Not covered (time)

Feature-axis reads (`Map.features`, groups' channel parts), 1d/3d convs, transposed conv, fold, `padding="same"` with
even kernels, non-zero padding modes, token-layout (BT) slices, extents at shapes other than the traced one through
`Traced.check_forward`. The grouped claim was not chased to a moved exponent.
