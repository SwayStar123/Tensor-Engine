# Statement audit: Core Fold / Transport / AxisImage / Projection / Selection / Lookup / Chain / Divisor

Base: origin/master b7a039b1a9. Read-only (no build, no tests). `Core/DepthRead*.lean` and `Core/DepthTie*.lean` do
not exist on origin/master; nothing to audit there.

Trusted path: no `sorry`, `axiom`, `native_decide`, `implemented_by`, `partial`, `unsafe` in the 16 files. Every
theorem named in `Core/Queries.lean::proved` for these queries has its `#print axioms` line in
`Proofs/Core/Axioms.lean` / `CertAxioms.lean` (output not checked here: no build).

## Defects

### D1. AxisImage "pick" plan: the caller reads more than any theorem gives (over-strong-premise, latent soundness)

- Lean: `Core/AxisImage.lean:104-110` (`classify`), `Proofs/Core/AxisImage.lean:185` (`slots_sound`), `:169` (`coverage`).
- Caller: `tensor_engine/defn/images.py:143-163` (`_moved`).
- `classify` returns `.slots ds` with a dropped pick whenever no digit is `spread`, the slots are covered and the kept
  owners are in order. It does not restrict the kept digits' kinds: `.copy` and `.repeated` pass. `slots_sound`
  describes each digit correctly. But for plan `pick`, `_moved` throws the digits away (`slots`, `repeats` unused) and
  returns `lineage.regrouped(sliced(read), x.dims, y.dims)`, i.e. it assumes the kept axes are the plain remaining
  input axes in row-major order.
- Counterexample (wire level): inputs `[a, b]`, ops `i 0; i 1; b; p 0 n j`, outputs `[2, 1]`, dropped `[3]`. Digits
  `[copy, own 1, fixed 0 n j]`, owners `[1, 0]`, covered, `[1] == [0,1].filter (· != 0)`: reply
  `pick _ i 1 p 0 j n j+1 n`. Python slices axis 0 to `[j/n, (j+1)/n)` and calls `regrouped(read, (a, b), (c, b))`;
  its first branch accepts an own whole piece and returns an own piece over frame `(c, b)`: c·b "own" entries reading
  a block of b entries. For c > 1 the copies are reported as distinct entries.
- Reachability: needs one single-input all-`Move` term with a feature `Bc` of extent > 1 and an integer `Gat`. I did
  not find a shipped primitive that builds one (`x[j, None]` gives extent 1, which is harmless), so latent.
- The order clause (`slots.dropLast == slotsAll.filter ...`, `:109`) is load-bearing for `regrouped` and appears in no
  theorem.
- Fix: in the pick branch require every kept digit to be `.own` or `.cut` (else `spread`), and prove
  `pick_sound`: kept digits are the remaining slots in order, each own/cut. Or make `_moved` return `spread` on a `_`
  or `r` tag under `pick`.

### D2. Transport `offset`: the offset is assumed equal in both runs; the encoder does not check it (over-strong-premise, latent)

- Lean: `Proofs/Core/Transport.lean:45-48` (`Path.bij` takes one `c : A → V`), `:58` (`run u i - run v i = u (f i) - v (f i)`).
- Caller: `tensor_engine/defn/transport.py:48-49` (`_path`), `:21-22` (`Image.exact` always returns `"delta"`),
  `primitives/base.py:1316-1327` (`exact_quantities`).
- `_path` emits `offset` for `Co("add", (x, Const | Buf))` without reading `Buf.moving` ("updated between training
  steps", `defn/term.py`). With a moving buffer the two runs have different offsets and
  `delta(out) = delta(x) + delta(buf)`, so the third conjunct of `analyse_sound` does not apply, yet the op is
  reported delta-exact.
- Reachability: the only `moving=True` buffer today is the route's selection bias (`primitives/route.py:194`), in a
  two-input op, which `exact_quantities` excludes. Latent.
- Fix: `_path` returns `None` (or a step with `unchanged = false` and no delta credit) when `t.moving`; state in the
  `Path` docstring that `c` is step-independent.

### D3. `Fold.history_sound`: the stack's first entry is the start's input only by an unchecked external hypothesis (over-strong-premise, medium)

- Lean: `Core/Fold.lean:221-234` (`history`), `Proofs/Core/Fold.lean:253` (`history_sound`).
- Caller: `tensor_engine/defn/fold.py:120-134` (`state_projection`) → `solve.state_reads` (`solve.py:11350`), which
  reads the removed inputs at the writes' depth sum instead of the state.
- The theorem relates two separate diagrams (`t`: the read, `start`: the stream's start) only through identity tokens.
  `removed` contains an extra source when `args[j] = origins[first]`, i.e. when it is the same tensor as the start's
  input; this is a "repeated key" only if the stack still holds that input as an entry. Nothing checks the updates
  between `start` and the read: Python checks `of(start).keeps_writes` only, and no code checks that every update of a
  history stream has `Write.mode == "append"` (grep: `mode` is read in `fold.py:40,164` and `base.py:880` only).
- Counterexample (structural): history start on x0, then a `replace`-mode update (`Fold.read`'s
  `.move`/`.input` branch accepts any step with the state's labels, e.g. a map of the stack), then a read whose extra
  partial is x0. `history` returns `[stack, partial]`; the stack no longer contains x0, so the partial is not a
  repeated key and is wrongly read at the writes' sum. I did not confirm a shipped graph builder allows a non-append
  update on a depth stack.
- Fix: in `state_projection` walk the updates from the read's source to `start` and require
  `fold.update(...).mode == "append"` for each (each already a core reply), or send the chain to the core and add the
  conjunct to `history_sound`.

### D4. `_placements`: part-local coordinate map assumed identity (over-strong-premise, low, latent)

- Lean: `Proofs/Core/Projection.lean:95` (`place_sound`: the interval only), `Proofs/Core/Transport.lean:98`
  (`separate_sound`: holds for any `read i x`).
- Caller: `tensor_engine/defn/images.py:15-38,174-178`, `defn/transport.py:141-152` (`parts` admits `Mod`, `Bc`, `Drop`
  wrappers on any axis sort).
- `lineage.placed` only rescales the region on the cat axis and keeps `own` pieces' images. A part that is a roll of
  its input along a feature axis, or a feature broadcast, is placed as if it read its operand at identical feature
  coordinates. Neither theorem says so.
- Fix: `parts` accepts wrappers on batch/position axes only (its docstring says "leading axes"), or `_placements`
  requires bare `Input` parts.

### D5. `AxisImage.regroup_sound` restates wire fields; `block` is not tied to `ops` (wording / trust)

- `Core/AxisImage.lean:111-114`, `Proofs/Core/AxisImage.lean:214`.
- `classify` returns `regroup` for any program that fails the slot test when the wire's `block` is present, frames are
  equal and `src`/`dst` differ on one contiguous run. `block`, `src`, `dst` are supplied separately from `ops`; the
  theorem says nothing about the executed digit program. Sound today only because `images.movement` sets `block` when
  the term is exactly one `Radix` (`images.py:108`).
- Fix: compute the block in Lean from `ops` (one radix over consecutive `own` digits) and state the row-major
  re-factoring against `eval`, or list `block` as encoder trust in the file header.

### D6. Fold theorems are syntactic reflections; the registry lists them as the `fold` queries' proofs (wording)

- `Proofs/Core/Fold.lean:154` (`decide_sound`), `:253` (`history_sound`); `Core/Queries.lean:145-146`.
- Both conclude an inductive pattern (`Split`, `Port`, `Weights`, `Keys`) on the same DAG the decider matched: no
  denotation of `Fold`, of the write modes, of `Write.scale`'s scale law or of the Euler projection. The file header
  says so; `Write.scale`, `depth_share` and `state_reads` rest on the modes' meaning with no theorem. Port of
  residual / stream_map onto the Fold term is already open in `docs/todo.md`, so not counted as new.
- Smaller: `Radial` (`Proofs/Core/Fold.lean:41`) drops the decider's `rs == xs.filter (!over.contains ·)`; `Keys`
  does not state that the reduced axes are the features the query carries (`scores` uses `labels.drop 3` for one and
  `features` for the other without comparing them). Add both conjuncts.

### D7. Docstring mismatches (wording)

- `Proofs/Core/Transport.lean:106-107`: "the encoder omits singleton positions and supplies the radix renamings";
  `transport._same_positions` does neither (it numbers every non-feature label). Conservative, but the stated trust
  is not the real one.
- `Proofs/Core/Pins.lean:10` (`Given`, used by `chain_sound`): "a point meeting every row" is `c.lp.rows` (listed
  rows) only, not the rebuilt `required` rows. Say "every listed row".

## Checked, no defect found

- `Transport.analyse_sound`: not vacuous (`Path` inhabited for every step list); `unchanged` / `single` / `active &&
  single` map exactly to `Image.values` / `Image.exact`. `fixes_sound` is an iff and exact.
- `AxisImage.slots_sound`, `coverage`, `crop_sound`: `Sizes` universally quantified; rounding is ties-to-even on the
  product Python sends (`Fraction(n * v)`), scaled crops require integer endpoints; integer picks need a known extent
  (`0 < n`), so a growing axis falls to `spread`.
- `Projection.paired_sound`: the `inv` hypothesis (even extent) is enforced by `defn/extents.validate`; unknown moves
  and half-turns on another axis give `wide`. `place_sound`: exact.
- `Selection.once_injective`: trivial composition under a stated trust (`hf`); `position_moves` returns `None` for any
  `Bc`, `Mod`, `Cat`, pad or table, so only radix / drop / zero-fill crop / integer-or-slice pick reach `once`.
- `Lookup.selects_iff`, `fieldsOf_selects`: iff; encodings equal `param_geometry.LOOKUP_ENCODINGS`.
- `Chain.chain_sound`: prefix-only dependence (`chain_at`), pins justified as `Given` or `Product` over the strict
  prefix; quantifiers right. Report relabelling is proved elsewhere (`Proofs/Core/NetsorLift.lean`), not audited.
- `Divisor`: `relax_implied` (direction right: dropped terms are nonnegative under `CappedScales`), `entry_spec` (iff
  at x*), `scales_sound`, `scales_capped`, `rowCheck_implied`: hypotheses are what `Proofs/Core/Cert.lean:608-768`
  supplies (`hstar`, capped scales). Errors totalised to 0 by `scalePoint` are never read (`checkReads`). I did not
  trace `Cert.lean`'s own use of these beyond the call sites. `exactScale` attainment is open in `docs/todo.md`:
  skipped.

## Counts

Soundness (confirmed reachable): 0. Over-strong-premise / caller gaps: 4 (D1, D2, D3, D4; D1 and D3 the ones to fix
first, all four latent or unconfirmed reachable). Wording / trust: 3 (D5, D6, D7).
