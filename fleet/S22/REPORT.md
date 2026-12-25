F200-S22 | DONE | 6 findings (1 medium, 3 low, 2 nits); no-core zoo answers are all refusals or conservative and stated

# F200-S22: `tensor_engine/core.py` boundary, caches, fallback

Master bbf02df, Linux, core built with `tools/build_core.py`. Scripts and raw outputs are in this directory:
`zoo_dump.py` (run once per core state), `zoo_diff.py` → `zoo_diff.txt`, `probes.py` → `probes.txt`.
The no-core run used a clean `git worktree` of master with no `_core/` library (true absence, not a monkeypatch).

## Findings

### F1 (medium) `core.replay` crashes on any real derivation log
`python -m tensor_engine.core replay <log>` is documented in the module docstring, but a log of `derive_for(mlp(2), ADAM)`
fails with `ValueError: invalid literal for int() with base 0: '_'`. Two causes:
- `core.py:109-111` writes `text\treply\n` raw, while requests (`overlap\n…`, `passes\n…`, `moments\n…`, `product\n…`)
  and replies (`proved`, `overlap`) contain newlines: 94 of 196 logged lines do not have exactly one tab.
- `core.py:1029-1030` lists the ops replayed verbatim by prefix; every other op falls to `_parse_request` as a scale op.
  The log held ~60 ops, about 45 unlisted (`moment`, `box.corner`, `step.leaf`, `degrees`, `ray`, `scalar.*`, `copies`, …).
```python
os.environ["TE_CORE_LOG"] = log; core.box_corner(True, Mono.of(width=1), None); core.replay(Path(log))  # ValueError
```
General fix: escape tab/newline in the log line, and replay verbatim every op that is not one of the four `_EXPONENTS`
keys instead of keeping a prefix allow-list. The existing test only logs scale ops and listed ones.

### F2 (low) Transform descriptors carry axis names raw, so the rank codec is not injective
`rulecheck_fields.py:46-48` (`_powers`) writes `axis:power` items with no escaping; `core.py:397-404` (`_exp_mono`)
splits the reply on `,` and `:`. `core._name` percent-encodes names for scales, but this path does not use it.
```python
core.update_rank("spectral " + descriptor_cap(Mono.of(**{"x:1,y": 2})))   # -> x y^2, a different monomial, silently
core.update_rank("spectral " + descriptor_cap(Mono.of(**{"a b": 2})))     # CoreError: bad transform descriptor
```
Names with a space, `,` or `:` raise `CoreError` (a refusal, though not a `DerivationError`); one crafted name is
misread without error. General fix: one name codec (`_name`/`_unname`, or `rulecheck_fields.token`) for every wire
that carries an axis name, in both directions.

### F3 (low) One no-core refusal does not say the core is missing and gives wrong advice
`completep_transformer()` without the core raises `softmax of scores_alibi: its keys are restricted upstream; use
mask='none'`; with the core it builds and derives. `primitives/softmax.py:306-309` names the core only when the
restriction's `why` equals `UNAVAILABLE.name`; here the restriction passes through the ALiBi add and the reason is lost
(it is set at `primitives/base.py:1575`). General fix: a restriction derived from another keeps its `why`, and the
softmax message prints any non-empty `why` instead of testing for one value.
Related nit: `assumptions.py:79` (hourglass) says "without the verified core" rather than `UNAVAILABLE.name`.

### F4 (low) `clear_cache` misses six caches; `proved()` goes stale
`core.py:293-301` clears eight caches but not `proved`, `_overlap_reply`, `_passes_reply`, `_moment_reply`,
`_product_reply`, `half_line_moments`. Availability is not in any key, so after the suite's own idiom:
```python
core.proved(); core.clear_cache(); core._LIB = None; len(core.proved())   # 72, docstring says empty without the core
```
The other five sit behind `verified`, so they cannot leak an answer; only `proved` does. This affects in-process
toggling (tests), not users, since availability is fixed at import. General fix: register each cache through one
decorator and have `clear_cache` iterate the registry.

### F5 (nit) `_unname` accepts malformed escapes
`core.py:213-222`: `_unname("%4")` returns `"\x04"`; `"%"` and `"%ZZ"` raise a bare `ValueError`, `"a%FF"` a
`UnicodeDecodeError`, none a `CoreError`. Replies come from the core, so this is reachable only through a damaged reply.

### F6 (nit) `_filter_report` caches a message under equal keys written differently
`core.py:641-644`: betas `(0.5, 1)` and `(0.5, True)` share a key; the second call returns the first call's text.

## (1) Cache keys
Every reply cache in `core.py` and the `defn/*` wrappers is keyed by the full request text (or by values the text is a
function of), so the keys are the full inputs read. `_reply` stores the raw reply and re-reads the normal form at each
call, so caps and sweeps are not in the key and need not be. The quadrature table is keyed by request SHA-256 and gated
by library digest plus source digest; both matched here (5568 entries in force). The only missing key is core
availability (F4).

## (2) Zoo, with and without the core
20 models × ADAM/SGD (+ MUON on 4) = 44 cases; all 44 derive with the core, with no warning and no `UNAVAILABLE`.
Without the core:
- 26 refuse; 24 name "verified core", 2 do not (F3).
- 18 derive; all warn once and state `UNAVAILABLE`. Init, forward scales and factors are identical in all 18.
  - ADAM: structure reads `aligned` instead of `sign`; rules identical except `mlp_positions`, where lr is `n^-1`
    against `min(positions^(1/2) n^-1, n^(-1/2))` (smaller, so conservative).
  - MUON: flat hidden matrices get lr `n^(-1/2)` against `1` (the documented aligned reading, smaller).
  - SGD: `parameterize` refuses, naming the core (onset recurrence).
No non-conservative difference and no missing statement on a derived result.

## (3) Codec round-trips
Scale codec (`encode`/`decode`, `_name`/`_unname`) round-trips 15 hostile axis names (tab, newline, `%41`, `_`, `-`,
U+2028, non-ASCII, `,`, `:`) and rationals up to 2^200 through `le`/`max`/`add`/`sign-log`. Failures are F1, F2, F5.

## Not covered
`time.*`, `chart*` and `filter` codecs were read but not fuzzed; no torch-traced models; one platform.
