# Statement audit: verified core read analysis and dependence

Scope: `formal/TensorEngine/Core/{Reads,ReadsApi,ReadsDemand,Term,TermIndex,TermEval,TermEvalApi,Member,Support,SupportApi,Dependence,Copy,CopyApi}.lean`,
their proofs in `Proofs/Core/`, and the callers `tensor_engine/index_maps.py`, `defn/reads.py`, `defn/copy.py`, `core.py`.
Read at origin/master `b7a039b1a9`. Read-only: nothing built or run, so every counterexample below is traced by hand.
Term and TermEval were read by two Sonnet subagents; I re-read the definitions behind each finding I kept (marked
"verified") and say where I did not.

No `sorry`, `axiom`, `native_decide`, `implemented_by`, `unsafe`, `partial` or `extern` in the area. The theorems in
`Queries.proved` for this area are all in `Proofs/Core/Axioms.lean`.

## Verdict

- The **transfer** (`reads.pull/pullev/join/combine/seed/seedev/atleast/mask/flow/demand`): statements are sound and
  non-vacuous against their model. No defect in the theorems. One caller hole (F1) and one wire wording item (F5).
- The **term reading** (`reads.term`): the theorem covers far less than Python uses (F2), and one field is computed
  wrongly on a latent shape (F3). This is where "certified but not justified" can come from in this area.
- **Dependence**, **Copy**, **Support**, **Member**, **TermEval**: no statement defect. Notes at the end.

Counts: 3 soundness (F1 medium confidence, F2 high, F3 latent), 1 unchecked premise (F4), 3 wording (F5-F7).

## Findings

### F1. `_demand` clears `Map.unsure` for any reason, on a theorem that only proves visibility — soundness (caller), medium confidence
- Where: `tensor_engine/index_maps.py:871-874` (`elif use == "mask" or lag != "0": m = replace(m, unsure=False, lag=int(lag))`).
- What the theorems give: `demand_sound` / `mask_shows` (`Proofs/Core/ReadsMask.lean:298`, `ReadsLevels.lean:604`)
  conclude `Shows` (each read output entry from the lag on shares its points with a shown one) and the row facts.
  They say nothing about the lower clause of `Declared` (`Proofs/Core/Reads.lean:240-245`), which is what
  `unsure = false` asserts to `pullAt_holds`.
- The hole: `unsure` arrives from `Core/Term.lean` for several unrelated reasons: a key window that may show none
  (`:471`, `:748`, the case the row analysis does discharge), but also `widened || cutKept` (`:864`) and an unrealized
  path (`:880`). `_demand` clears all of them. `keyed` (`index_maps.py:633`) restores it only for `keys in (part, top)`.
- Example: an input whose reading is unsure because its path is not realized (`!r.realized`), read by an op whose
  input rows are in zone `masked` with `x.one = some 3`. `demand` answers lag 3; Python sends `unsure=0 lag=3`; the
  transfer returns `must` / `some` for a read no theorem witnesses.
- Not checked: whether a shipped primitive reaches this combination. The clear is unconditional, so nothing prevents it.
- Fix: have `readings` report the key-visibility unsure separately from the structural one, and let `_demand` clear
  only the former (or do the clear in the core, inside `demand`, on a typed reason).

### F2. `reads.term` fields Python uses as `Declared` have no theorem — soundness (unproved trusted path), high confidence (verified)
- `reading_sound` / `readings_sound` (`Proofs/Core/Term.lean:1214, 1262`) prove `Reply` (`:1201`):
  - `upper`: a pointwise may-bound on the lead position and key. `PositionMay` is `True` for `permute`, `gather`,
    `regroup`, `across`, `all`, `reduce`, `block`, `window` (`:1020`).
  - `lower`: only under `Dense t` (`:484`: copy/bind actions, no guard, no detach, no recurrence), and it concludes a
    `Step` path, not `Declared`'s clause.
  - `length`: a structural same-frame fact.
- What the caller does: `defn/reads.py:563-581` turns the reply into a `Map` (relation, features, whole, passes,
  detached, lag, unsure, moves, covers) and `index_maps._pull` hands it to `pullAt_holds` as `Declared`.
- Unproved and used as certain claims: `lag`; the feature links (`place`/`take`/`prefix`/`rotate`; `tiled_sound` and
  `wholeCut_sound` never mention `feature`); `moves = false`; `covers` (`PointCovers`); `Functional` / `Onto` for
  permute and regroup; `detached` and `through` as carried in the reply; `consumed = true`; `local_` / `absent`
  (`localAlong_true` only unfolds the decider's own conditions); the row count (`RowsSound`, `:1256`, restates the two
  `if`s of `readings`; Python reads `rows == 1` as `uniform` and `pairs`, `defn/reads.py:586-588`).
- `whole` / `cut` is also unproved, but that one is listed open in `docs/todo.md` (blind wave P470; "Cut labels").
- Documentation: `ReadsLevels.lean`'s header says Python supplies `Declared` and plants check it, and `proved` lists
  nothing for `reads.term`. But `Core/Term.lean`'s header says "Soundness: `Proofs/Core/Term.lean`" with no carve-out,
  and for term-derived maps the supplier of `Declared` is this core code, not a hand-written `index_map`.
- Fix: state `Reply` as `Declared` (one `Rel.Pos` conclusion per relation, a features/whole/passes clause, `lag ≤ x p`
  in `upper`), or list each field as trusted in both headers and keep a plant per field.

### F3. `keyReading` sets `lag = 1` without checking the other paths to the input — soundness, latent (verified; counterexample not run)
- Where: `Core/Term.lean:248` (`logits := match … | .co _ "sub" [z,_] => z`), `:719-734` (`keyRow`), `:746`
  (`lag := if row.causal && !row.extra && !one then 1 else 0`).
- `keyRow` checks that the logits are `where(k ≤ q, input i, masked)`. It never looks at the subtrahend or any other
  path to input `i`. The lag then tells `Declared` that input position 0 is never read.
- Counterexample shape: `exp(where(k≤q, x, masked) − c) / Σ_k …` with `c[q,k]` depending on `x[0,·]` and not constant
  along `k` (so it does not cancel). Row 1 reads `x[0,·]` through `c`. A key-constant subtrahend (`max_k z`) is fine.
- No shipped primitive of this shape was found; no theorem covers `lag` at all (F2).
- Fix: apply the causal lag only when every path from the root to input `i` passes the masked `where` (or the
  subtrahend has no `i` below it), and prove it.

### F4. Premises the decider assumes and does not check — over-strong-premise, low
- `Extents.alone` (`Proofs/Core/Reads.lean:160`): a sole positioned identity/prefix input has the output's extent.
  `positions` (`Core/Reads.lean:661`) takes `matches_ := true` on `alone` without comparing the spans, where the
  non-alone branch compares them or asks `atLeast extent 2`. If the two spans are different expressions, the theorem's
  premise is Python's word. Fix: on `alone`, match only when `extent == outExtent` or the output span is `.none`.
- `covered_interval` (`Proofs/Core/Term.lean:959`) assumes `m = n + lo + hi − k + 1`; `covered` (`Core/Term.lean:343`)
  never compares the window label's extent with it, and the lemma covers literal frames only, not `causalFrame`
  (subagent finding, low confidence; I confirmed the statement, not whether `term.py` forces the extent).
- `atLeastAt_sound` and `maskLag_sound` need `Span.Plain` (no max/min at the top). The callers pass extents, so this
  holds today; nothing refuses a max/min extent on the wire.

### F5. A blocked read can carry `every = 1` on the wire — wording
- `join` (`Core/Reads.lean:390`) returns `{ xs.foldl product x with blocks := blocks }`; `product` sets
  `every := a.every && b.every`. `Reads.Holds` (`Proofs/Core/Reads.lean:199-202`) gives a blocked record's own fields
  only the SOMEWHERE meaning (`every := false`).
- Today's readers of `.every` (`soundness.py:405-426`) see single-op pulls of flat reads, so nothing is over-read.
- Fix: set `every := false` on the blocked result.

### F6. `Copy.contrast_zero` reads as more than it is — wording
- `Proofs/Core/Copy.lean` (end): `ns` is never related to `t`. The hypothesis `project` ties one slice family to
  `vjpInput`; the conclusion is `support_sound` plus `vjpInput_hasDerivAt`. Non-vacuous, but it is not evidence that
  `defn/copy.py`'s encoding describes the term. `defn/structure.py:434` applies `copy.support` to `diff.adjoint`
  terms, and that link is trusted (the header says the codec and slicing laws are).
- Fix: say so in the `copies` entry of `proved`, or drop it from the list.

### F7. Small wording items
- `normalizer_spec` (`Proofs/Core/Term.lean:589`) says nothing about `logits`, which `reads.norms`' `direct` is built from.
- `index_maps.py:618` cites `Proofs/Core/ReadsPull.lean` for `pullAt_holds`; it is in `ReadsLevels.lean`.
- `reads.pairs`, `reads.term`, `reads.norms` have theorems (`aligned_sound`, `readings_sound`, `normalizer_spec`) but
  no `proved` entry.

## Checked and found sound

| Item | Notes |
|---|---|
| `pullAt_holds`, `pullEventually_holds` | Hypotheses are `AtLeast`, `Extents`, `Declared`, `ShowsBy`: satisfiable, and documented as Python's. Python sends floor 1 or takes the global max threshold (`certified_from`), which implies `AtLeast (floorsOf …)`. |
| `join_holds` | Union of two reads at one view. |
| `combine_holds` | Needs both records at one shape; `reads()` documents the result as holding from `certified_from` on, and `uncertified_builds` flags builds below it. |
| `seedAt_holds`, `seedEventually_holds` | Floor premise is `_floors`' (trusted, stated: `BLOCKS_FIT`, `EXTENTS_AT_LEAST_ONE`). `fitted_blocks` drops the eventual seed's thresholds, but only uses the answer to decide whether to assume. |
| `atLeastAt_sound` | Class monotonicity is right (slice from-end-to-fixed-stop excluded; one free factor, nonnegative constants). |
| `maskLag_sound` | Both directions; `MaskRow`'s `n = K` for a window is established by `shows_every_row` (`keymask.py:444`). |
| `flow_sound`, `demand_sound`, `mask_shows` | Fine as stated; `hrow` and `hneed` are documented Python premises. See F1 for the use. |
| `Member.covers_all` | Non-vacuous, direction right; incidence, not non-cancellation (documented). |
| `Dependence.independent_own/shared/draw` | Invariance of the inputs under changing one draw, over any trace with the stated ordering. Independence in law is trusted and said so. `closure`'s fuel is checked by `closed`. |
| `Copy.support_sound`, `permute_sound`, `anchor_sound` | Kernel laws are hypotheses (trusted, stated). `support`'s truncation cases all return source 0. `anchor_sound` needs no cancellation premise. |
| `Support.check_sound`, `check_average`, `check_expectation` | Sound and non-vacuous (two witnesses in the generated claim). `span`'s cap is refused by `bounded`. **No engine caller**: the `support` op is only exercised by `tests/test_core.py`, as the claim's `used_by` says. |
| `TermEval` | Every node kind that evaluates to a default 0 is refused by `nodeOk` / `evaluable`, and `Canonical.query` checks `evaluable`. Derivative theorems are not of constants. Extents are free in `env` (slices ignore `stop`, a gather past its table reads element 0): harmless while `Canonical` refuses moves, a premise for any later decider that compares moved terms. |

## Not covered

- Proof bodies; the internal lemmas of `ReadsPull.lean` (3.5k lines) beyond the headline statements.
- Whether each primitive's hand-written `index_map` satisfies `Declared` (stated as planted in `tests/plants/`).
- `extents`, `_floors`, the graph walk and the text codec (all declared outside the theorems).
- The consumers of `Dependence.Analysis.fresh` in `Overlap`, `Product`, `Slices`, `CertData` (another area).
- `Degree`, `Canonical`, `SliceParity`, `NetsorTermCompile` (they consume `TermEval`; another area).
- All consumers of `Reads.must` / `some` outside `index_maps.py` and `soundness.py`.
