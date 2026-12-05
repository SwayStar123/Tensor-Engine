# ReadsPull soundness blockers

## Resolution

The counterexamples below describe earlier revisions. The model change in
`f6616653e` excludes zero-position inputs to `.all`. The transparent
comparison in `c5c9cb3f0` removes the kernel opacity; its equality law
and both end-to-end pull soundness proofs now live in `ReadsPull.lean`.
No additional executable Core changes were made on this branch.

## Proof blocker on f6616653e: partial derived count comparison

This is **not a runtime counterexample**. Lean derives the comparison
`instBEqCExpr.beq` as a partial definition because `CExpr` is nested.
The imported declaration is opaque and has no kernel equations;
even the test `(CExpr.const 1 == CExpr.const 1) = true` does not close
by kernel reduction. `Span.expr` comparison calls this function.

The proof needs the comparison's soundness, not just a rewrite tactic.
For example, use the identity input with span `.expr (.leaf "n")` and
floor `.const 1`, a second positioned (detached) input of span `.none`,
`ns = [1,1]`, `nOut = 2`, `outSpan := .expr (.const 2)`, and
`ρ := fun _ => 1`, `E e := (e.eval ρ).getD 0`. Use no dims and read
only output position 1, with `must = may = some [1]` and `anyRead = true`.
The identity input broadcasts position 0. If the leaf/constant equality
test were true, both inputs being positioned leaves `alone = false` but
the equality shortcut copies output anchor 1, omitting the actual input
position 0. The conditional failure is checked in Lean without
`sorryAx`; the compiled comparison itself correctly returns false.

A behavior-preserving remedy is to replace the derived comparison
with explicit terminating structural recursion on `CExpr` and its child
lists and prove `a == b = true → a = b`. This was not applied: it is
a proof-facing Core refactor, not a confirmed executable soundness bug.

## Follow-up after the feature and slice fixes

### `.all` asserts existence for an empty input

Take floors constant 1 and the shape `ρ := fun _ => 1`,
`E e := (e.eval ρ).getD 0`. Use the single input
`⟨{ rel := .all }, .expr (.const 0), some (.const 0), []⟩`,
`outSpan := .expr (.const 1)`, `yDims := []`,
`ns = [0]`, and `nOut = 1`. The output is
`Reads.ofFlat ⟨some [0], some [0], true, [], []⟩`, describing
`Eout := {o | o.1 = 0}`.

Use `D := fun _ _ => False` and take the empty position relation in
`Allowed`. The `.all` family requires a relation to every input
position, but there are none. Extents, floors, and output coverage
all hold. In `positions`, the `.all` branch sees a listed
`must` and `anyRead = true` and returns SOME. `proven` only checks
cofinite `must`, so it leaves this claim unchanged. Both `pullAt false`
and `pullEventually` return the single record `Reads.ofFlat SOME`;
the eventual thresholds are `[]`. The all-zero point is in the input
box, but it is never read. Lean checks both refutations without any
use of `sorryAx`.

**Local Core fix:** In the listed-`must` branch of `.all`, return SOME
only when input extent at least 1 is certified, and TOP otherwise.
For example, use the stored input floor or the span's lower bound for
this test (the current `positions` signature already carries the span).
A position-free input independently has extent 1. This preserves the
listed branch everywhere its nonemptiness is provable and leaves the
other relation branches unchanged. No executable change applied here.

## Follow-up on 8a936b727

No further executable Core or model changes in this worker's follow-up.
`pullAt_length` and `seedEventually_sound` are proved. The two pull-soundness
statements still have counterexamples with the merged guards.

### Positive-start slice keeps an upper bound in output coordinates

Use floors constant 1 and a shape with `ρ := fun _ => 3`,
`E e := (e.eval ρ).getD 0`. Use the single input
`⟨{rel := .slice (.lit 1) .none .none}, .none, some (.const 3), []⟩`,
`outSpan := .none`, `yDims := []`, `ns = [3]`, and `nOut = 2`.
The dependence is exactly the literal slice,
`D o e := o.1 < 2 ∧ e.1 = o.1 + 1`.

Use `out := Reads.ofFlat {ALL with may := some [0], missing := [1],
anyRead := false}` and `Eout := {o | o.1 = 0}`. Its only certain and
possible position is 0, and all points there are read. Input floor 3
and both spans agree with the shape. The positive-start fast path sees
`must = none` and no exact extent. It shifts `missing` to `[0,2]`
but leaves `may = some [0]`. The pulled set reads position 1, which
the reported `may` excludes. This happens for `pullAt false` and
`pullEventually`; the latter returns no thresholds. Checked in Lean
without using the soundness statements.

**Local Core fix:** In both fast-path branches returning
`{out with missing := ...}`, also set `may := out.may.map moved`,
using the same map as the listed-`must` branch (positive anchors shift
by `k`, negative anchors stay unchanged). Clearing `may` to `none`
would be a more conservative fix.

### The new void guard drops a valid read on an untracked dim

Use floors constant 1, `ρ := fun _ => 1`,
`E e := (e.eval ρ).getD 0`, input
`⟨{rel := .identity}, .none, some (.const 1), []⟩`, `outSpan := .none`,
`yDims := []`, `ns = [1]`, `nOut = 1`,
and `D o e := o.1 = 0 ∧ e.1 = 0`.
Use `out := Reads.ofFlat {ALL with features := [("z", [(1,2)])]}` and
`Eout := {o | o.1 = 0 ∧ 1 ≤ o.2 "z" ∧ o.2 "z" < 2}`.
`Flat.InBox` checks the listed interval, but since `"z" ∉ yDims` it
does not impose the unit interval. The output covers this nonempty
product. `Flat.void` returns true anyway and both transfers return NONE.
The entry at input position 0 with all coordinates zero is read, e.g.
for the output with all coordinates one. Checked in Lean without using
the soundness statements.

**Local Core fix:** Make the `pullFlat` void check depend on `yDims`:
a feature interval can be discarded unconditionally if `hi ≤ lo`, and
for `d ∈ yDims` also if `hi ≤ 0` or `1 ≤ lo`. Keep the unread test.
Alternatively, return TOP rather than NONE for a box that is only
identified as void by the unit-interval test.

The same issue still refutes `join_sound`: use `dims = []`, `n = 1`,
`a = out` and `Ea = Eout` from this example, with
`b := Reads.ofFlat {TOP with features := [("z", [(0,1)])]}` and
`Eb := ∅`. Filtering drops `a` and returns `b`, whose upper bound
excludes the actual reads of `a`. Since `join` does not know `dims`,
do not drop non-unread blocks merely on the unit-interval test. A
conservative fix is TOP in that ambiguous case, keeping NONE or
dropping the block only when certainly empty for all dim lists.

### A feature and a passed dim can depend on the same output coordinate

Use `ns = [1]`, `nOut = 1`, both spans `.none`, input floor
`some (.const 1)`, and the same shape and floors as the void example.
Input dims are `["x","d"]`, output dims are `["d"]`, and the map is
`{rel := .identity, passes := true, features := [⟨"take", "d", "x", 0, 1⟩]}`.
Use output ALL for `Eout := {o | o.1 = 0 ∧ 0 ≤ o.2 "d" ∧ o.2 "d" < 1}`.
Choose the exact permitted dependence: both positions are 0, both input
coordinates lie in `[0,1)`, and the two input coordinates equal the
output's `"d"` coordinate. The single feature is well formed, and
`Map.Shared` includes `"d"` as it is not a feature input key.

The transfer lists the whole unit interval for `"x"` and leaves
`"d"` unrestricted, with position 0 certain. Its box includes
`y "x" = 0`, `y "d" = 1/2`, which is not read. This uses a canonical
output box and only valid feature bounds.

**Local Core fix:** If an active feature's output dim also passes
through (`Map.Shared`), preserve the upper bound but clear `must` and
`anyRead`. A product box cannot in general express these read constraints.

### An active feature projects parts outside the output dim's domain

Use the same shape, floors, spans and extents as the previous example.
Input dims are `["x"]`, output dims `["d"]`; use identity with feature
`⟨"take", "d", "x", 0, 1/2⟩` and `passes = false`. Use
`out := Reads.ofFlat {ALL with features := [("d", [(0,2)])]}` for
`Eout := {o | o.1 = 0 ∧ 0 ≤ o.2 "d" ∧ o.2 "d" < 1}`.
The exact allowed dependence has both positions 0 and
`e.2 "x" = o.2 "d" / 2`, with valid input points.
The reported input feature is `("x", [(0,1)])` and position 0 is certain.
But the point with `x = 3/4` is not read.

**Local Core fix:** Clip the output parts of each active feature to
`[0,1)` before transforming them. The output dimension is tracked by
definition of an active feature. The void guard alone only rejects
intervals *disjoint* from the domain, not those crossing its boundary.

## Historical counterexamples (before 8a936b727)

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
