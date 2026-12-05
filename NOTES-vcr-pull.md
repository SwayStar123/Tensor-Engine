# ReadsPull soundness blockers

No changes to executable Core or the semantic definitions. The statements of
`pullAt_sound` and `pullEventually_sound` are false as written. Neither the prefix nor the table counterexample below depends on the count
theorems or joins.

## Prefix: the model permits sparse causal support

Use `ns = [2]`, `nOut = 2`, both spans `.expr (.const 2)`, input floor
`some (.const 2)`, and empty dim lists. The sole input has map `{rel := .pfx}`.
Take `ρ := fun _ => 1`, `E e := (e.eval ρ).getD 0`, and floors constant 1.
Set `D o e := o.1 < 2 ∧ e.1 = o.1`, so the position relation is diagonal.
This satisfies `Allowed`: the `.pfx` family requires self-dependence and
forbids positions above the output position, but does not require the rest
of the prefix.

Take `out := Reads.ofFlat {ALL with missing := [0]}` for
`Eout := {o | o.1 = 1}`. This is a valid output coverage: its only certain
position is 1, every point is read there, and both positions are possible.
In `caused`, `run [0] 0 = 1`, and the comparison certifies that the extent
is at least 2. Thus the missing list becomes empty, for both `pullAt` and
`pullEventually`. The latter records no thresholds above 1. The input record
is ALL, but position 0 is not read.

**Local Core fix:** In `caused`, keep `found.missing` unchanged when
`found.must = none`. Continue using `before found.may` for the upper bound.
Only a stronger relation than the stated `.pfx` could justify restoring
certain positions below another certain position.

## Table: negative supports are not anchors

* Input: `⟨{ rel := .table [[-1]] }, .expr (.const 1), some (.const 1), []⟩`.
  It is the only input. Output span is `.expr (.const 1)`, output dims are
  `[]`, and the extents are `ns = [1]`, `nOut = 1`.
* Shape: `ρ := fun _ => 1`, `E e := (e.eval ρ).getD 0`. Use floors
  `fun _ => 1`, `ev = false`, and input index `0`.
* Output: `Reads.ofFlat ALL` describes `Eout := {o | o.1 = 0}`. Its one position
  and every point of the empty dim list are read.
* Use `D := fun _ _ => False`. In `Allowed`, take `R := fun _ _ => False`.
  The sole row is well-sized and no natural input position, cast to Int,
  is in `[-1]`. Thus both implications about reads hold, the lower one
  vacuously. The extent, floor and map-WF checks all hold.
* `pullAt` returns the singleton unblocked record
  `⟨some [-1], some [-1], true, [], []⟩` (flat fields). `pullEventually`
  returns the same record and thresholds `[]`, hence the same floors.
  Both claim position 0 is certain since `anchor 1 (-1) = some 0`.
  The input box contains the all-zero point, but `pullSet D Eout = ∅`.

**Local Core fix:** Filter supports to nonnegative columns in `tabled.columns`
(before normalization). Anchor interpretation applies to the *row selectors*,
not the table's column values. This fixes both failures on these inputs;
the following independent counterexamples still remain.

## Concat: a failed lower-bound test does not establish that an index skips a part

Use the same shape, floors and empty dims; let
`a := .expr (.other "fixed" (some 2) [])`, `b := .expr (.const 1)`.
The inputs are `⟨{rel := .part 0}, a, some (.const 2), []⟩` and
`⟨{rel := .part 1}, b, some (.const 1), []⟩`. Use `ns = [2,1]`,
`nOut = 3`, `outSpan := .expr (.const 3)`, and
`out := Reads.ofFlat (exactly (some [0]))` for `Eout := {o | o.1 = 0}`.
For input `i`, use the relation `.part i` prescribes:
`D₀ o e := e.1 < 2 ∧ o.1 = e.1`,
`D₁ o e := e.1 < 1 ∧ o.1 = 2 + e.1`.
Both are allowed (no feature or lag constraints); the shape agrees with the
fixed extents and all floors.

For index `0` of the concat, `a.exact = some 2` but
`(lower a.bound).valueWith ρ = 0`. `place` fails its inside test, subtracts
2 and returns `some (1, -2, true)`. The first input is reported as NONE even
though it reads position 0.

**Local Core fix:** When there is a trusted exact extent, test the local
distance against it before subtracting. With no trusted exact extent, a
failed lower-bound test should still yield an unknown placement except for
the existing last-part fallback.

## Exact spans: a cached exact value need not be the model's extent

Use `e := .other "opaque" (some 1) [.leaf "n"]` and a shape with
`ρ := fun _ => 1`, `E e' := (e'.eval ρ).getD 2`.
For `e`, `exact = some 1` but `eval ρ = none`, so its extent may be 2.
Use the sole input `⟨{rel := .slice (.lit 1) .none .none}, .expr e,
some (.const 2), []⟩`, output span `.expr (.const 1)`, output dims `[]`,
and `ns = [2]`, `nOut = 1`. Use the same floors, output ALL and
`Eout := {o | o.1 = 0}` as in the table example.
The slice relation is exactly `D o i := o.1 = 0 ∧ i.1 = 1`, with no
feature constraints. The positive-start fast path sees `ex = 1 ≤ k`,
returns NONE, and misses input position 1.

**Local Core fix:** Make `Span.exact` return `none` for `.expr e` when
`e.free`, so that an exact answer is backed by `Shape.agrees`. This also
guards other exact-span consumers such as `Span.one` and `place`.

## Feature projection: repeated restrictions are conjunctions

Use `ns = [1]`, `nOut = 1`, both spans `.expr (.const 1)`, floor
`some (.const 1)`, input dims `["x"]`, output dims `["d"]`, and the same
shape and floors as in the table example. Use an identity map with one
feature `⟨"take", "d", "x", 0, 1⟩` and other fields at their defaults.
Set
`D o e := o.1 = 0 ∧ e.1 = 0 ∧ 0 ≤ e.2 "x" ∧ e.2 "x" < 1 ∧
e.2 "x" = o.2 "d"`. This satisfies `Allowed` with
`R p q := p = 0 ∧ q = 0`.

Use `out := Reads.ofFlat {ALL with features :=
[("d", [(0, 1/2)]), ("d", [(1/4, 3/4)])]}` and
`Eout := {o | o.1 = 0 ∧ 1/4 ≤ o.2 "d" ∧ o.2 "d" < 1/2}`.
`Flat.InBox` requires **both** entries, so this is a valid, nonempty
output product. However `features` uses `featDict`'s last value and reports
`[("x", [(1/4, 3/4)])]` with position 0 certain. No input point with
`x = 5/8` is read.

**Local Core fix:** For the feature pullback, intersect all output entries
for a dimension (and intersect with `[0,1)` on output dims) before applying
the feature relation. Alternatively discard lower claims when there are
duplicate output restrictions instead of taking their last value for both
bounds.

## Empty output boxes need not have an empty part list

Use a single identity input with no features, `passes = false`, empty input
dims, span `.expr (.const 1)`, floor `some (.const 1)`; output span is also
`.expr (.const 1)` and output dims are `["d"]`. Use the same shape, floors
and extents as in the table example. Let `D o e := o.1 = 0 ∧ e.1 = 0`.
Use `out := Reads.ofFlat {ALL with features := [("d", [(0,0)])]}` and
`Eout := ∅`. The output box is empty, so the two lower obligations hold
vacuously. But `out.unread = false`. Transferring drops the only feature
restriction, returning ALL for this input despite the empty pull set.

**Local Core fix:** In `pullFlat`, test whether the output box is empty and
return NONE before position/feature transfer. The test must check simultaneous
interval membership per listed dimension (including degenerate intervals,
inconsistent duplicate restrictions, and clipping to `[0,1)` for listed
output dims), not just whether a parts list is empty.
