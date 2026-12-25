F200-G01e | DONE | 8 of 12 ops (67%) certifiable with zero new core code; only 4 (delta rule, conv1d/2d/3d) pass the shipped proposer today

Census at master bbf02df. The proposer is `defn/rules.read` (term -> rule program); it was run on each op's shipped
term and on hand-built recurrence terms (`probe_*.py`, `PYTHONPATH=. python fleet/G01e/probe_*.py`). The certify
column is from reading `formal/TensorEngine/Core/`: the core was not built here and no certificate was checked.
cumsum/cumprod need a proposer-only change (untrusted Python); LSTM/GRU cells are compositions of already-ruled ops,
not probed (no torch here). Four ops need new core: grouped/depthwise/short conv (`ParamUse.split` rejects an axis
stored on both sides), conv_transpose (no zero-stuffing move), and a growing associative scan (no transition bound
beyond `scan.rank_one`). Non-zero padding modes propose but fall outside `TermEval` and `Selection.injectiveMove`.
Growing-axis scans and `nn.LSTM`/`nn.GRU` stay refused: missing theory, not a missing checker.

## Table

"Proposer" = result of `defn.rules.read` on the op's term (probed unless marked). "Zero new core" = the rows the
proposer would emit are checkable by code already in `Core/`.

| Op | Today | Rule source today | Proposer | Existing checker for its rows | Zero new core |
|---|---|---|---|---|---|
| cumsum, fixed extent | ruled (`scan`) | hand rulelang, pass-through, no claim | FAIL: `Co(where)` "need a coordinatewise value, finite-change and adjoint claim" | `Cert` replay of a fixed sum (`program.reduction`); `Term` reads `Test.le` as `pfx`; `TermEval` has `where`, `pred`, red sum | yes, proposer change only |
| cumprod, fixed extent | ruled (`scan`), states `PREFIX_PRODUCT_ROWS` | hand rulelang (`Regime`, `Require`) | FAIL: `Red` "need a prod reduction moment bound" | as K-1 binary `mul` rows (what `Scan.limit` already unrolls): `Cert` replay of `mul`; `TermEval` excludes red prod, so the unrolled form only | yes, proposer change only |
| cumsum / cumprod, growing axis or batch | refused (`DerivationError`, 3 reasons) | - | - | none: no position-covariance or constrained-product law exists | no (theory) |
| associative scan (affine `h = a h + x`) | no primitive | - | FAIL as `Rec`: "need a differentiated transition bound" | `Term` reads `recur` (`pfx`); no decider for a diagonal transition's contraction; `TermEval` excludes rec | no |
| delta rule | ruled (`delta_rule`) | term-declared (`exponents.declare`, `defn/scan.unroll`) | OK | `Cert` replay of 14 `deltaRule*` rows; 9 `delta_rule_*` claims credited; value semantics of rec not in `TermEval` | yes, today |
| LSTM cell, written out | by reading: linear + act + mul + add + chunk | each op's own rule | not probed | `Cert` replay of `linear`, `act`, `mul`, `add` | yes (composition) |
| GRU cell, written out | as LSTM | as LSTM | not probed | as LSTM | yes (composition) |
| `nn.LSTM` / `nn.GRU` / `*Cell` modules | refused (`unsupported module`, frontend.py:6503) | - | FAIL as `Rec` (gated state, same message) | no transition bound for a non-rank-one recurrence | no |
| conv1d / conv2d / conv3d, zero padding | ruled (`linear` with a kernel) | hand rulelang `linear` (shared with dense) | OK (1d, 1d stride/pad/dilation, 2d same, 2d stride, 3d) | `Cert` replay of `linear`; `Term` window reads; `ParamUse.split`; `TermEval` zero-padded affine | yes, today |
| conv, reflect / circular padding | ruled | as above | OK | replay yes; `Selection.injectiveMove` false and `TermEval` excludes non-zero-padded windows: rows reading `injective selection` stay engine-decided | partly |
| grouped conv | ruled (`grouped`) | hand rulelang `grouped` | FAIL: "need a full input and output side for the matrix action" | `Cert` replay of `grouped` (claims credited); `ParamUse.split` returns unknown for the shared group axis | no (ParamUse) |
| depthwise conv | ruled (grouped conv, one channel per group) | as grouped | FAIL (same) | as grouped | no (ParamUse) |
| short conv (`shortconv`) | ruled | hand rulelang, claim `shortconv_window` credited upper | FAIL (same message) | `Cert` replay of `shortconv*`; `ParamUse` as grouped | no (ParamUse) |
| conv_transpose 1d/2d/3d | refused (frontend.py:121) | - | no term | zero-stuffing move absent from `Selection` and `TermEval` | no |
| unfold (window gather) | ruled | `rulelang.identity` | OK | `Selection`, `TermEval` | yes, today |

Headline count over the 12 named ops (cumsum, cumprod, associative scan, delta rule, LSTM cell, GRU cell, conv1d,
conv2d, conv3d, depthwise conv, conv_transpose, short conv): 8 yes, 4 no.

## Hand-written lines that would go

| Where | Lines | When |
|---|---|---|
| `primitives/scan.py` 18-28 (`PRODUCT`, `RULE_SET`) | 9 | proposer reads `where(pred, x, neutral)` and unrolls a fixed product |
| `primitives/linear.py` 410-411 `RuleSet("linear", ...)` + `defn/matrix.py` 125-147 (`BACKWARD`, `FORWARD`) | ~25 | already proposable: declare from the term as `delta_rule` does |
| `primitives/grouped.py` 37-54, 115-118 | 22 | after `ParamUse` admits a shared axis |
| `primitives/shortconv.py` 42-81, 128-129 | 42 | same |
| `defn/scan.py` `rank_one` (33-75) | 43 | a generic transition-bound decider replaces the one hand-matched recurrence shape |
| `frontend.py` 121-125, 5806-5807 (conv_transpose refusal) | 7 | after a zero-stuffing move |

About 100 lines go with no core work (scan, linear); about 115 more need the two core additions.

## New core code, smallest first

1. `ParamUse.split`: an axis stored and present on both sides (group, channel) as a per-slice product. Unblocks
   grouped, depthwise and short conv.
2. `Selection` / `TermEval`: zero-stuffing and non-zero-padded moves. Unblocks conv_transpose and padding modes.
3. A transition-bound decider for `recur` beyond rank-one writes (diagonal affine first). Unblocks associative scans;
   gated cells along a growing length also need the moment theory.

## Limits of this census

- Proposer results are from the conservative path (`core.available()` false in this VM).
- No certificate was emitted or checked; "existing checker" is a reading of the core's module contracts.
- `Core/Cert.lean`'s header says the replay-to-substitution link is unproved; "certifiable" inherits that.
- The written-out LSTM/GRU row and the frontend refusals were read from source, not traced.
