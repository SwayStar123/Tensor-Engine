# P420 `unit`: normaliser notes

## Pre-dispatch read of blind_prompt.md (fresh-reader ambiguities; prompt not edited)

None judged serious enough to make cells incomparable. Minor:

- `wd` criterion 5 ("one step's decay changes the layer output by the same order as the aligned update"): for a
  stored N(0,1) matrix a reader may compare the decay's effect on the output (decay term uncorrelated with the
  input, ~sqrt(fan_in)) or the decay's size in weight norm (~ update size); the two readings differ by n^(1/2).
  The preamble asks the solver to state its reading. For the constant-1 norm gains the criterion is less obvious.
- `eps` criterion 4 does not say whether the scale of sqrt(v_hat) is taken at init or in the trained (aligned)
  regime; the stored gradient's scale may differ between the two.
- Depth: per-block knob base values `M_*` are stated "valid at the base size"; the prompt does not say what O(1)
  constant later blocks use at L > 1 (only exponents are asked, so cells are unaffected).
- Generic preamble says constant-initialised params answer `"const"` for init_std; the case overrides this to `"0"`
  (stated explicitly, case wins).

## Normalisation

- Counts: AGREE 120, DIFF 0, ONE_SIDED 0, NA_BOTH 0 (12 knobs x 2 axes + 12 params x {init_std, lr, eps, wd} x 2 axes).
  No referee dispatched (no DIFF / ONE_SIDED cell); `referee_cells.md` and `referee_unblinded.json` are empty, the
  coin (A = engine) was flipped anyway.
- Engine values: table.txt multiplier column -> knob `value` cells (one-to-one per author_notes.md, row
  `blocks.0.<x>` -> `blocks.*.m_<x>`); `n^a L^b` read as width a, depth b; `1` as 0.
- Blind schema: clean, all keys exactly as listed, nothing omitted on either side; no repair message sent.
- Blind open families (5), each with its chosen member equal to the engine value (so AGREE): q/k balance (c = 0);
  pre-norm gain knob vs fed knobs (c = 0); global stream scale under RMSNorm (c = d = 0); head wd width exponent
  {0 picked, 1/2 unaligned reading}; norm-gain wd degenerate (0 picked).
- Blind solver ran no numerical check (states so) and finished in ~2 minutes.
- Blind assumptions with no direct counterpart among `engine/stated.txt` names: the global stream-scale /
  RMSNorm invariance family; norm-gain decay "toward 0, not toward init 1" degeneracy; head init logits vanishing as
  n^(-1/2). The rest map onto stated names (attained step magnitude, backward alignment / conditionally Gaussian
  update coherence, trained depth coherence, grown update operator: decay, readout coherence).
