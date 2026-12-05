# Reads soundness findings

In the examples, `ofFlat` means `Reads.ofFlat`. A record update leaves all other fields unchanged.

## `join_sound` is false as stated (Core join left unchanged)

1. **Unread inner block.** Take `dims = []`, `n = 1`, `Ea = Eb = ∅`,
   `a = { TOP with blocks := [{ NONE with anyRead := true }] }`, and
   `b = ofFlat TOP`. Both inputs cover the empty set. In particular, the
   inner block's `anyRead` premise in `Flat.Lower` is disabled by its
   `may = some []`. The top-level unread shortcuts do not fire.
   `absorb` merges the equal feature dictionaries, producing `ofFlat SOME`.
   Its full box contains the zero point, and it claims a read there.
   **Local fix:** filter unread flats out of both parts lists before absorbing
   (their upper bounds imply their concrete sets are empty); return
   `ofFlat NONE` if no flat remains.

2. **Repeated dimensions.** Take `dims = ["x"]`, `n = 1`, `Ea = Eb = ∅`.
   Let `a = ofFlat { ALL with features := [("x", [(0, 1/2)]), ("x", [(1/2, 1)])] }`
   and `b = ofFlat { TOP with features := [("x", [(1/2, 1)])] }`.
   The box of `a` is empty, so it covers the empty set despite `must = none`.
   The dictionaries are equal, so the join is an unblocked flat with
   `must = none` and only the last interval. At position 0 and `x = 1/2`
   the output's lower bound fails. **Local fix:** do not use last-wins on
   repeated keys when certifying a product's lower bound. A conservative
   check is to reject repeated keys in either input to `absorb` or `common`
   (for `common`, retain its upper fields and clear the lower ones).

3. **Vacuous product lower vs. nonvacuous projection.** Take `dims = ["x"]`,
   `n = 1`, `Ea = Eb = ∅`, `a = ofFlat { TOP with must := some [0],
   features := [("x", [(0, 0)])] }`, and `b = ofFlat TOP`.
   The box of `a` is empty, but its `unread` is false. No absorption fires.
   The blocked result's top-level `must = some [0]` requires an actual entry
   at position 0, even though neither block has one. **Local fix:** accumulate
   blocked lower projections only from flats with a certified box point.
   For distinct keys, checking for a nonempty intersection with `[0,1)`
   in at least one interval per key is sufficient, for any `dims`.

A small conservative repair covering all these cases without changing the model:
after the unread shortcuts, use `ofFlat TOP` if either parts list contains a flat
with an unread flag, repeated keys, or a feature lacking a nonempty interval
intersection with `[0,1)`. The checks are preserved by mergers of the remaining
flats. When computing `differing`, also count a key listed on just one side
regardless of its parts: an omitted key is unrestricted by `InBox`, even outside
`[0,1)` if it is not in `dims`. With that test, the at-most-one-dim check compares
the same coordinate restrictions that the product box actually uses.
The guard keeps the existing blocked representation and precision cap for the
certifiable case; the finer local fixes above need not fall back on the whole read.

## `combine_sound` (Core fixes applied)

- **Unread certificate:** `dims = []`, `n = 1`, `E = ∅`,
  `p = ofFlat TOP`, `c = ofFlat { NONE with anyRead := true }`.
  Both cover the empty set; `within` succeeds. Copying `anyRead` into an output
  with `p.may = none` turns the previously disabled premise into a claim of
  a read. **Fix:** retain `p` if `c.unread`.
- **Repeated keys:** `dims = ["x"]`, `n = 1`, `E = ∅`;
  `p = ofFlat { TOP with features := [("x", [(1/2, 1)])] }` and
  `c = ofFlat { ALL with features := [("x", [(0, 1/2)]), ("x", [(1/2, 1)])] }`.
  Both cover the empty set and `within` succeeds by looking only at the last
  parts in `c`. Copying `c.must` claims position 0 at `x = 1/2`.
  **Fix:** retain `p` unless `c`'s keys are distinct. No uniqueness check is
  needed on `p`: an `InBox` point satisfies its last entry too.

These two guards in `combine` are the only Core changes.

## Seeds

`seedAt_sound` uses `floorCmp_atLeast` from `ReadsCount.lean` (declaration
`TensorEngine.Core.Reads.floorCmp_atLeast`). The axiom audit is conditional on
that lemma's proof landing. The eventual seed's original declaration lives in
`ReadsPull.lean`, outside this worker's file. Its body can be replaced with
`exact seedEventually_sound_of_seedAt hF hl` when integrating this branch.

The branch audit reports `sorryAx` on both seed proofs through the base Count
stub. In an isolated rebuild with the Count worker's monotonicity proof
(fixing one positive-step simplification in the scratch copy), both seeds,
including the exact public eventual declaration, report only `propext`,
`Classical.choice`, and `Quot.sound`. `combine_sound` has those axioms on the
branch itself.

## After integration at `8a936b727`

The new `void` filter removes a real read when a listed feature is not in
`dims`. Take `dims = []`, `n = 1`, `a = b = ofFlat { TOP with may := some [0],
features := [("x", [(1, 2)])] }`, and `Ea = Eb = {(0, fun _ => 1)}`.
Each input covers its singleton: position 0 is possible and the point satisfies
the listed interval. The `[0,1)` bound applies only to tracked dims, and there
are none. Neither flat is unread or repeats a key, but both are void by the
new test; the join drops both and returns `NONE`.

**Core fix:** return `ofFlat TOP` when a part is void but not proven unread.
That test cannot certify an empty read for arbitrary `dims`, but it can detect
a block for which the join cannot construct a box point uniformly. The existing
void filter now removes only genuinely unread flats on the non-fallback path.

Lean checked this counterexample without `sorryAx`. With the fix, `join_sound`
is proved for the unchanged statement, including the block-cap fallback.
On the integrated Count proofs, the join, combine, and both seed proofs
depend only on `propext`, `Classical.choice`, and `Quot.sound`.
