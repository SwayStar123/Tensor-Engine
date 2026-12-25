# F200-S09: attention-family rule code, static soundness read

Master `bbf02df`, verified core built, torch 2.16. Time-boxed (~45 min, of which ~20 went to the install and the core
build), so this is a partial read: `softmax.py`, `attend.py`, `keymask.py` in full, `contract.py`, `score_bias.py`,
`base.py` and the frontend's attention lowering in part. Not read: `sink_softmax.py`, `sinkhorn.py`,
`feature_softmax.py`, `softmax_moments.py`, `defn/keys.py`, the generated `Rules/Gen.lean`.

Severity as used here (the task gave letters only): **W** wrong coefficient or constant, **P** missing or false
premise / missing refusal, **C** crash, **V** wording or validation-only.

## Findings

### 1. P: a mask with structurally empty rows derives with no refusal, issue or statement (executed)

`python fleet/S09/repro_1_empty_rows.py`

| case | got | expected |
|---|---|---|
| `keymask(mode="blocks")` alone, then `softmax(mask="none")` | derived, 0 issues, `unsound={}`; executed output NaN on queries 0..r-1 | refusal |
| `keymask(mode="window", count=1)` over `key_count=2` | derived, 0 issues (not executed) | refusal |

The engine knows: both restrictions carry `KeyRestriction.empty=True` (`primitives/base.py:1573`), and the builder
records `nonempty_rows=False` (`primitives/softmax.py:125-129`), which only switches off the singleton shortcut
(`softmax.py:99`). Nothing in the derivation reads it. The same condition is refused on three other paths: the limit
(`softmax.py:193-194`), the init moments (`softmax.py:823-824`), and the frontend's mask classifier
(`frontend.py:7020-7023`, `6954-6957`). Only the Graph API reaches it, so traced torch models are not affected.

- General fix: `Graph.softmax` refuses a restriction with `empty=True` unless the op has a sink (the one case where
  an all-masked row is defined). `blocks` joined with a window along keys stays legal because the join's restriction
  is not empty.
- Refusal that makes it sound: `DerivationError("softmax of m: a query row may see no key and no sink")`.

### 2. W (init constants only): top-k visibility is one seeded draw, not the selection law's expectation (executed)

`python fleet/S09/repro_2_topk_seeded_draw.py`

Top-2 of 8 keys, zero scores: got mean cosine across queries **0.214286**, expected **0.25** (RMS agrees, 0.707107).
The eight keys' attending counts come out `[1, 2, 4, 1, 3, 2, 1, 2]` against 2 each under the balanced exposure the
mask states.

`Visibility.mask` draws the selection with `np.random.default_rng(0)` (`primitives/keymask.py:616-624`);
`attend_moments` / `attend_out` (`primitives/attend.py:256-259`, `323-324`) and `defn/laws.py:373-376` read that
single sample as the visibility. This is a one-sample Monte Carlo estimate feeding predicted moments, against the
"constants from theory, never from fits" rule. Exponents are untouched. I did not trace which shipped constants
consume it beyond `defn/laws.py`; the first step already refuses top-k (`keymask.py:269-271`).

- General fix: a `RowLaw` over exchangeable random k-subsets (closed form: inclusion probability k/K, pair
  probability k(k-1)/(K(K-1))), replacing the sampled matrix.
- Refusal that makes it sound: refuse the init-moment read of a top-k mask until that law exists, as the first step
  does.

### 3. V: "at least two visible keys" is stated on every plain causal softmax, whose row 0 sees one key (observed)

`TWO_VISIBLE_KEYS` reads "Each softmax row declared to read logits sees at least two finite keys at the base shape
and beyond" (`softmax.py:75-77`), attached when the key extent is not a declared Dim of base size >= 2
(`softmax.py:102-105`). Plain causal attention states it (seen in `Derivation.stated`), and it is false for query 0
as written. The runtime check already restricts to supported rows (`soundness.py:247-258`), so the premise the engine
uses is weaker than the sentence the user is shown. Fix: reword to "the reads claimed hold on rows with at least two
finite keys", or state the count of unsupported rows.

### 4. P, unverified: a fixed mask's kind is decided by its values at the traced extents (static only)

`frontend.attention_mask` tests `torch.equal(visible, causal)` before searching window widths
(`frontend.py:7028-7036`). A sliding window wider than every traced sequence is therefore classified `causal`, with
keys growing as `seq`, where beyond the traced length it is a fixed count. Not executed, and I did not check whether
a stated assumption already covers extents beyond the trace. Candidate refusal: a causal classification at traced
extents states "causal at every extent".

## Checked and clean

- **Peaked vs uniform regime**: no float threshold decides it. The regime is a rule-level read
  (`rulelang.Regime(0, "input")`, `softmax.py:134`) plus stated `SPREAD_ATTENTION`; `ScoreRows.uniform` is an exact-zero
  test of the score RMS (`softmax.py:684`), not a tolerance.
- **Logit scale**: `contract(scale=ONE)` with growing d_head does not leave peaked logits; the engine resizes
  W_q / W_k init to n^-1 and scores stay n^-1/2. `scale=None` derives the factor n^-1 (the README's 1/d_head).
- **Heads vs d_head**: heads growing at fixed d_head gives Theta(1) scores and no factor.
- **Shared keys (GQA through `expand`)**: one key/value head shared by n query heads is not counted as n independent
  heads; W_k / W_v become readout-like (sigma n^-1, grad 1), consistent with their fixed output size.
- **Learned temperature (`gain` on scores)**: per-head gradient n^-1 against a scalar's 1 when heads grow, i.e. the
  scalar sums its uses; sigma and mu Theta(1) in both.
- **Causal softmax, window keymask on self-attention, growing `seq`**: derive as expected; `seq` growth reports one
  issue and probs at n^-1.
- **Masked logits read as weights**: refused (`softmax.py:267-269`). Causal mask over upstream-restricted scores:
  refused (`softmax.py:306-309`).
- **Without the core**: `softmax` refuses with "verified core unavailable" rather than guessing (observed before the
  build finished).

Stopped at 4 findings; the limit of 10 was not reached because of time, not because the area is exhausted.
