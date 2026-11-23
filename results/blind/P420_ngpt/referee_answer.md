**Verdicts:** group 1 (query/key eps, width) → **A** (−1), medium confidence; group 2 (alpha depth cells) → **EQUIVALENT**; group 3 (`s_z` eps, width) → **A** (0), high confidence.

All measurements use the given source with the agreed scaling rule and row/column renormalisation after each Adam step. Widths are 64–1024 (32–1024 for the first short run), depth 2, 4–5 seeds; slopes are log-log fits with standard error across seeds. The parameters the case does not dispute (`v`, `o`, `up`, `down`, `embed`) were set by my own derivation: init n^-1/2, lr n^-1, eps n^-1 L^-1 (embed: init and lr n^0).

## Group 1: eps of `q`, `k`, `s_q`, `s_k` along width

**Derivation.** The score is `SCORE_SCALE · s_q s_k · q̂·k̂` with `SCORE_SCALE ~ 1/n`. So every gradient on this path is `(1/n) · dL/dscore` times O(1) factors.

- `dL/dscore_qk = p_qk · g_q·(v_k − attn_q)`, where `g = dL/dattn` has coordinates of order 1/n and the value difference has coordinates of order 1.
- At init the two are uncorrelated, so the sum over n coordinates is n^-1/2 and the gradient is n^-3/2. That is B's value.
- Once `v` and `o` have taken a step, the value difference carries an O(1) component along sign(g), so the sum is Θ(1) and the gradient is n^-1. That is A's value.

Both sides agree on the mechanism; the dispute is only which time the eps criterion refers to.

**Predictions.** A predicts a gradient slope of −1 after training; B predicts −1.5. Both predict −1.5 at step 0.

**Measurement** (gradient RMS slope vs width; steps are optimizer steps taken before the gradient is measured):

| Quantity | step 0 | 1 | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|---|---|
| Source's own task (predict own token), `0.q` grad | −1.46(.03) | −1.43(.02) | −1.33(.02) | −1.28(.05) | −1.51(.08) | −1.57(.07) | −1.78(.10) |
| Same task, `0.q` sqrt(v_hat) | −1.46(.03) | −1.44(.02) | −1.39(.01) | −1.36(.00) | −1.37(.01) | −1.38(.01) | −1.39(.01) |
| Attention-relevant task (predict the sequence max), `0.q` grad | −1.44(.05) | −1.25(.03) | −1.27(.05) | −1.20(.05) | −1.10(.12) | −0.97(.16) | −0.87(.26) |
| Same task, `0.s_q` grad | −1.44(.06) | −1.26(.01) | −1.27(.04) | −1.18(.07) | −1.00(.12) | −0.92(.18) | −0.79(.27) |
| Same task, block-0 `dL/dscore` | −0.42(.03) | −0.27(.04) | −0.28(.05) | −0.24(.07) | −0.04(.08) | +0.00(.10) | +0.25(.27) |
| Same task, `0.q` sqrt(v_hat) | −1.45(.04) | −1.34(.03) | −1.22(.02) | −1.19(.01) | −1.19(.01) | −1.18(.01) | −1.16(.04) |

`1.q`, `1.s_q` and `s_k` track these rows (`k` was only measured in the short 8-step run). Controls behaved as expected: `v` gradient −1.0, `alpha` −1.0, `head` 0.0; the score RMS slope went from −0.50 at init to about 0 by step 20, which confirms the agreed `SCORE_SCALE ~ 1/n`.

**Reading.**
- Step 0 gives −1.45, the init scale both sides agree on.
- When the task needs attention, the gradient slope moves to about −1 by steps 20–40 and `dL/dscore` goes to slope 0, as A's derivation says. The late slopes are noisy (se 0.2–0.3) and the v_hat EMA is still pre-asymptotic at about −1.15.
- On the source's own task, where attention is idle, the alignment never develops and the slope stays at or below B's value. So B's exponent describes the unaligned case, not only step 0.

**Verdict: A, medium confidence.** The regime tells us to use worst-case alignment "after training correlates things", and under that reading the quantity eps is added to is n^-1 for every step but the first. B's own agreed `SCORE_SCALE = −1` already assumes trained query–key alignment, so using the init scale for eps on the same path is inconsistent. A also disclosed the −1/2 shift for the init reading. B's note on the `s_q`/`s_k` rescaling degeneracy is correct but does not bear on eps. The `eps_rel` invariants follow, since the `SQK_*` knobs are 0.

## Group 2: `alpha_*` and `ALPHA_SCALE` along depth

**Derivation.** B's literal cells are A's shifted by s = −1 along the stated reparameterisation symmetry: `ALPHA_SCALE` 0→−1, lr 0→−1, eps −1→0, wd 0→+1. All four invariants agree on both axes (effective init −1, lr_rel 0, eps_rel 0, lr_wd 0 in depth). Each side's linked cells are consistent with its own choice of s.

**Prediction.** If the symmetry is exact, the two rules give identical effective-alpha and logit trajectories.

**Measurement.** Float64, width 64, 30 steps, eps large enough to matter (base 1e-4) and wd 0.1 on the vectors:

| Depth | Max relative difference in effective alpha, A vs B | Max logit difference | How far alpha moved |
|---|---|---|---|
| 2 | 0.0 | 0.0 | 39% |
| 4 | 0.0 | 0.0 | 37% |
| 8 | 0.0 | 0.0 | 41% |

The differences are exactly zero because these depths are powers of two; at other depths expect float round-off.

**Verdict: EQUIVALENT**, high confidence. A's s = 0 is the natural member under "no extra multipliers", but B's is the same training rule.

## Group 3: eps of `s_z` along width

**Derivation.** `dL/ds_z[c] = Σ dL/dz_c · (head·h)_c`. With head init std ~ 1/n, the pre-gain logit is n^-1/2 at init and Θ(1) as soon as `head` has taken one aligned step (n coordinates × lr 1/n × O(1)). So the gradient is n^-1/2 at step 0 only, and n^0 afterwards.

**Predictions.** A predicts slope 0 after training; B predicts −0.5.

**Measurement** (`s_z` slope vs width):

| Quantity | step 0 | 1 | 2 | 5 | 10 | 80 |
|---|---|---|---|---|---|---|
| Own-token task, grad RMS | −0.47(.05) | −0.06(.01) | −0.00(.01) | −0.00(.01) | +0.01(.01) | −0.00(.00) |
| Own-token task, sqrt(v_hat) | −0.50(.04) | −0.15(.03) | −0.06(.02) | −0.01(.01) | +0.00(.00) | −0.00(.00) |
| Max-token task, grad RMS | −0.46(.13) | −0.07(.06) | −0.03(.02) | −0.06(.07) | +0.01(.03) | −0.01(.01) |

**Verdict: A, high confidence.** B's −1/2 matches only the very first step. From step 1 on, in both tasks, the quantity eps is added to is width-independent, so B's eps would shrink relative to it as n^-1/2 and the ratio would not stay fixed. The `eps_rel` invariant follows, since the `SZ_*` knobs are 0.

```json
{"cells": [
 {"id": "blocks.*.q.weight|eps|width", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "step 0: -1.45 +- 0.04; attention-relevant task: -0.97 +- 0.16 (step 40), -0.87 +- 0.26 (step 80); source's own-token task: -1.28 to -1.78, never reaches -1", "why": "Gradient is (1/n)*dL/dscore, and dL/dscore is n^-1/2 only while value differences are uncorrelated with the backward signal; under the regime's worst-case alignment it is Theta(1), giving n^-1. B's -3/2 is the init/unaligned scale, which the data show persists only when attention is idle."},
 {"id": "blocks.*.k.weight|eps|width", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "k only in the 8-step own-token run: -1.45 +- 0.01 (step 0) to -1.32 +- 0.01 (step 7), tracking q; inconclusive on its own", "why": "Same path and same factor (1/n)*dL/dscore as q by symmetry of the score in q and k. Verdict rests on the derivation plus the q measurement on the attention-relevant task."},
 {"id": "blocks.*.s_q|eps|width", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "step 0: -1.44 +- 0.06; attention-relevant task: -1.00 +- 0.12 (step 20), -0.92 +- 0.18 (step 40); own-token task: -1.21 to -1.75", "why": "dL/ds_q = sum dL/dscore * SCORE_SCALE * qhat*khat*s_k, i.e. n^-1 times dL/dscore, which is Theta(1) once aligned. The init scale n^-3/2 holds at step 0 and in the unaligned case only."},
 {"id": "blocks.*.s_k|eps|width", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "identical to s_q in the 8-step run (-1.43 +- 0.04 at step 0, -1.30 +- 0.02 at step 7); not separately tracked in the long runs", "why": "Mirror image of s_q; same gradient scale. Trained-regime scale is n^-1 under worst-case alignment."},
 {"id": "blocks.*.s_q|width|invariant:eps_rel", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "as s_q eps", "why": "SQK_INIT and SQK_SCALE are width 0 on both sides, so eps_rel equals the eps exponent. Follows the s_q eps verdict."},
 {"id": "blocks.*.s_k|width|invariant:eps_rel", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "as s_k eps", "why": "SQK knobs are width 0, so eps_rel equals the eps exponent. Follows the s_k eps verdict."},
 {"id": "ALPHA_SCALE|value|depth", "verdict": "EQUIVALENT", "correct": "family s; A picks 0, B picks -1", "confidence": "high", "measured": "A vs B effective-alpha and logit trajectories differ by exactly 0.0 over 30 steps at L=2,4,8 (float64, eps and wd active)", "why": "B is A shifted by s=-1 along the stored-scale reparameterisation symmetry, with lr, eps and wd shifted consistently. All four invariants agree on both sides."},
 {"id": "blocks.*.alpha_attn|lr|depth", "verdict": "EQUIVALENT", "correct": "s (lr_rel = 0)", "confidence": "high", "measured": "trajectory difference 0.0", "why": "lr tracks ALPHA_SCALE on both sides, so lr_rel = 0 in each. Same training rule."},
 {"id": "blocks.*.alpha_attn|eps|depth", "verdict": "EQUIVALENT", "correct": "-1 - s (eps_rel = 0)", "confidence": "high", "measured": "trajectory difference 0.0", "why": "Stored gradient scales as L^(-1-s), and each side's eps matches its own s. eps_rel = 0 on both."},
 {"id": "blocks.*.alpha_attn|wd|depth", "verdict": "EQUIVALENT", "correct": "-s (lr_wd = 0)", "confidence": "high", "measured": "trajectory difference 0.0", "why": "lr*wd is depth-independent on both sides. Only the split between lr and wd differs."},
 {"id": "blocks.*.alpha_mlp|lr|depth", "verdict": "EQUIVALENT", "correct": "s (lr_rel = 0)", "confidence": "high", "measured": "trajectory difference 0.0", "why": "Same symmetry as alpha_attn with the shared ALPHA knobs. lr_rel = 0 on both sides."},
 {"id": "blocks.*.alpha_mlp|eps|depth", "verdict": "EQUIVALENT", "correct": "-1 - s (eps_rel = 0)", "confidence": "high", "measured": "trajectory difference 0.0", "why": "Same symmetry as alpha_attn. eps_rel = 0 on both sides."},
 {"id": "blocks.*.alpha_mlp|wd|depth", "verdict": "EQUIVALENT", "correct": "-s (lr_wd = 0)", "confidence": "high", "measured": "trajectory difference 0.0", "why": "Same symmetry as alpha_attn. lr_wd = 0 on both sides."},
 {"id": "s_z|eps|width", "verdict": "A", "correct": "0", "confidence": "high", "measured": "grad slope -0.47 +- 0.05 at step 0, then -0.06 +- 0.01 (step 1) and 0.00 +- 0.01 from step 2 to 80, in both tasks", "why": "dL/ds_z is dL/dz times the pre-gain logit, which is n^-1/2 only at exact init and Theta(1) after one head step. B's -1/2 keeps the eps ratio fixed for the first step only."},
 {"id": "s_z|width|invariant:eps_rel", "verdict": "A", "correct": "0", "confidence": "high", "measured": "as s_z eps", "why": "SZ_INIT and SZ_SCALE are width 0, so eps_rel equals the eps exponent. Follows the s_z eps verdict."}
]}
```