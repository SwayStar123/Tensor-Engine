# F200-S15: lineage soundness through slice / view / copy / concat

F200-S15 | NEGATIVE | no slice/view/copy/concat path found that reads one source as independent; 3 conservative (W) over-reads

Master bbf02df, torch 2.16.0, verified core built (`tools/build_core.py`). Static read of `lineage.py`,
`defn/images.py`, `defn/stochastic.py`, `provenance.py` (sweep, `product_coherence`, `met_sources`, `apart*`), plus 25
public-API probes (`trace` -> `provenance.init_coherence` -> `derive_for`). Raw output: `probes.log`.
Not run: the test suite, any Lean build. Not read in depth: `onset.py`, `capture.py`, `copies.py`, `seeded.py`
(docstrings only; none of them reads `lineage` pieces).

Setup: `pip install -e '.[torch,dev]'`, `apt-get update && apt-get install libgmp-dev libuv1-dev`, elan with
`formal/lean-toolchain`, `python tools/build_core.py`. Run `python fleet/S15/repro_lineage_probes.py` and
`..._basic.py` (each prints `expected` and `got` per case).

Probe shape: `h = fc2(tanh(fc1(x)))`, operands `a, b` cut from `h`, read by `softmax(a @ b^T / n)`; the contraction's
record is the verdict. Truth is by construction (same entries: E[a.b] != 0, LLN; disjoint rows of fc2: CLT).

## Findings

No finding above W. The unsound direction (CLT verdict on operands that share entries) was not produced by any probe.

### W1. A pick out of a regrouped view is spread: disjoint reads are read coherent
- Snippet (`repro_lineage_probes.py` case d): `a = h.view(B,T,2,w/2)[:,:,1]`, `b = h[..., :w/2]`.
  got `coherent (LLN): operands share fc1.weight, fc2.weight`; expected `independent (CLT)` (second half vs first half).
  Same for `h.view(B,T,w/2,2)[...,0]` vs `[...,1]` (basic case 7). `h.view(B,T,2,w/2)[:,:,0]` vs `[:,:,1]` is read CLT.
- Where: `tensor_engine/lineage.py:143-166` (`regrouped`) gives the view the frame `after`; the slice of `h` keeps frame
  `(n,)`; `lineage.py:252-257` (`read_overlap`) and `:260-270` (`meet`) do not compare different frames of overlapping
  blocks. A trailing-axis pick is not the leading-axis block `regrouped` keeps, so it is spread.
- General fix: one canonical frame per source. Express every own piece as a flat row-major block (offset, stride,
  count per axis) in the source's stored frame, and decide overlap of two such strided boxes in the verified core.
- Sound as is: the coherent reading is the upper size and is reported with its reason; no refusal needed.

### W2. `repeat_interleave` halves read coherent
- Case g1: `r = h.repeat_interleave(2,-1)`, `a = r[..., :w]`, `b = r[..., w:]`. got `coherent (LLN): odd only under
  sources terms differing along n8 share`; expected CLT (a reads h[:w/2], b reads h[w/2:]). Case g3
  (`r.view(B,T,2,w)[:,:,0]` vs `[:,:,1]`, the same two halves) likewise.
- Where: `lineage.py:319-321` (`shared`): a repeat spanning the summed axis marks the source shared along it, and
  `provenance.py:309-315` drops that source's oddness before the `apart` rename is read.
- General fix: within-operand repeats bound each term's sharers (two here); treat a repeat of fixed count as
  `bounded_along` (`lineage.py:283-289`) when the two operands' `read_entries` are disjoint.
- Sound as is (over-read, stated reason).

### W3. mul -> mean of disjoint halves read coherent with a misleading reason
- `(h[:, :w/2] * h[:, w/2:]).mean(-1)` on a `BF` input: got `feature_reduce coherent (LLN): no flip of fc2.weight, x
  makes its entries odd`; expected CLT. The `Correlated` record for the `mul` lists only `x`, so fc2.weight was found
  apart, yet the reason names it.
- Where: not located. Presumed (unconfirmed): `mul`'s output parity goes generic once its operands share the
  fixed-size input, so the reduce has no odd source left; start at `provenance.py:1007` (`_correlated_operands`).
- General fix: carry the `apart` rename through `mul`'s output parity as `contract` does (`provenance.py:876-897`, `apart` / `apart_read`).
- Sound as is.

## Static notes (no reachable trigger found)

- `defn/images.py:194-195`: the fallback hands a `carried` input of equal dims on coordinate by coordinate. It is
  reached when `defn is None` or a `Move` carries an `Aff` tap. A same-dims move that permutes feature entries and
  lands here would keep identity lineage and could make `x . perm(x)` read LLN (over-read) or two reads of one entry
  read as one coordinate. Checked: roll goes through `movement` (`images.py:79-121`), where a feature `Mod` returns
  "spread"; `flip` is refused by the frontend. Suggested guard: the fallback carries only when the core certifies the
  term is entrywise (no `Move` on a feature label); otherwise spread.
- `defn/images.py:16-38` (`_placements`) and `:79-140` (`movement`) are unverified Python encoders of core requests
  (`transport.project place`, `transport.axes`). An encoding slip there is outside the core's proofs; covered only by
  differential tests. Concat with one part per operand and equal growth was the only shape probed.
- `lineage.py:307-309` (`one_read`): two spread pieces of equal region and coupling are read as one. Safe only because
  a spanning spread piece is already `shared`; a sub-entry region (`spans` false) with two different images is the
  corner, not reachable from a growing axis.

## Checked and clean (got = expected)

| case | expected | got |
|---|---|---|
| `h` vs `h` | LLN | LLN |
| `h[:w/2]` vs `h[w/2:]` | CLT | CLT |
| `cat[h,h][:w]` vs `[w:]` | LLN | LLN |
| `cat[h,h][w/2:3w/2]` vs `h` | CLT | CLT |
| `cat[h1,h1]` vs `cat[h2,h1]` | LLN | LLN |
| `cat[h,h].view(2,w)[0]` vs `[1]` | LLN | LLN |
| `h.view(2,w/2)[0]` vs `[1]` | CLT | CLT |
| `h.view(2,w/2)[0]` vs `h[:w/2]` | LLN | LLN |
| `h` vs `h.detach()` | LLN | LLN |
| `pad(h[:w/2],(0,w/2))` vs `h` | LLN | LLN |
| `pad(h[:w/2],(w/2,0))` vs `h` | CLT | CLT |
| `repeat_interleave.view(w,2)[0]` vs `h` | LLN | LLN |
| `cat[h1,h1]` vs `h` | LLN | LLN |
| mul->mean: `h*h`, `h*h.clone()`, `h*h.detach()`, `stack[h,h]` rows, `cat` halves | LLN | LLN |

Refused before any lineage is read (sound): `Tensor.repeat` tile of a feature axis, `expand` to an ambiguous copy axis,
strided feature slice, `flip`, feature-axis `transpose`, tuple `chunk[::-1]`, `F.linear` with a buffer weight (a frozen
copy of a parameter), a width-dependent slice or view of a parameter, `clone` of a parameter.

## Limits of this read

About 45 minutes, most of it setup. Every probe used one topology (dense, tanh, Adam, widths 8/16). Not probed:
position / key axes, gathers and lookups (`Frame.gathered`), `paired` (rope), tied or transposed weights, conv taps,
MoE routing, stacks, the no-core path beyond seeing it refuse (`cannot track broadcast copies`).
