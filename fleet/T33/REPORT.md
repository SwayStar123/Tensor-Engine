# F200-T33 — todo O30: a sharp softmax's change under Adam, -0.49 against -0.33

**Verdict: NEGATIVE for the hypothesis.** The cross-entropy cotangent's dependence on p is a width-independent
O(rho) correction (1% of the cotangent here) and moves no slope. The two numbers are slopes of different quantities:
-0.49 is rms(dp), -0.33 is F = N rms(dp) / rms(ds); their difference is rms(ds)'s own slope, -0.17, the sign step's
incoherent part at width ~ positions. The logits' weight's own step alone reproduces all three in numpy.

Master bbf02df. Check: `python fleet/T33/check_softmax_ce_cotangent.py` (numpy only, 2 s; output in
`check_output.txt`). `PYTHONPATH=. python fleet/T33/shipped_path.py` is the same reading on the engine's path (torch,
compiled core; output in `shipped_output.txt`).

## 1. The cotangent's dependence on p

Readout z = R p, q = softmax(z), loss CE(z, y). The weights' cotangent and its derivative:

    g = R^T (q - e_y),      dg/dp = R^T (diag q - q q^T) R  =: H   (PSD)

With R i.i.d. of std rho over V classes and q near uniform, H = rho^2 (I + O(sqrt(N / V))), so

    g = g_0 + rho^2 p + O(rho^3),      g_0 = R^T (1/V - e_y)  (i.i.d. entries of std ~ rho, independent of p)

- Relative size |g - g_0| / |g_0| ~ rho |p| <= rho. rho, N, V do not grow with the width, so the p part has width
  exponent 0 against g_0: it cannot change a width slope in the limit.
- In the peaked regime (p -> e_k) it shrinks further after the softmax's backward: J_p p = p (p - |p|^2) -> 0 at the
  same rate as J_p g_0.
- Measured (the replica, rho = 1 / sqrt(N)): |g - g_0| / |g| = 0.010.

A control objective linear in R p has g = g_0 exactly (H = 0).

## 2. The change factor depends on the logit change's law, not on the objective

dp = J_p ds, J_p = diag p - p p^T, is a differential identity for any objective. So F reads only the law of ds
against p. With traces as means over rows:

| law of ds | F^2 | peaked regime | slope over r = 1, 2, 4 (sigma = r^-1/2, N = 32) |
| --- | --- | --- | --- |
| i.i.d., independent of p | N tr J^2 ~ N sum p^2 | sqrt(N) (1 - p_max) -> 0 | -0.168 |
| J_p g (g i.i.d.): a gradient-shaped change | N^2 tr J^4 / tr J^2 | N lambda_max(J_p) ~ N (1 - p_max) | -0.611 |
| J_p g, each member normalised over the positions (a sign step's coherent part) | Monte Carlo | as above | -0.515 |

All tend to 1 as sigma -> 0, so every asymptotic exponent is 0, the engine's value; the slopes are finite-sharpness
transients (sigma = 1 against the reference 1 / sqrt(ln 32) = 0.54).

Adam's own step on W is dW = -lr sign(sum_t a_t x_t^T), a_t = J_p g. Per member i, ds_ui = sum_j sign(G_ij) x_uj
splits into a coherent part n sqrt(2/pi) a_ui / |a_.i| (carries p through a) and an incoherent part of size sqrt(n)
(independent of p). With P = 32 positions the coherent part is ~ n / sqrt(P), so the two meet at n ~ pi P / 2: the
base width 32 sits on that meeting. Hence, at the base:

- rms(ds) / (lr n) falls from the mixed value to the coherent one: slope -0.17 (0 once n >> P);
- F moves from a mix of the i.i.d. and coherent laws: slope between -0.17 and -0.52.

## 3. Prediction and check

Replica of `joint_router` at `SETTINGS`, one sign step, 200 seeds, per-seed slopes over ratios (1, 2, 4):

| stepped | objective | rms(ds) | rms(dp) | F |
| --- | --- | --- | --- | --- |
| W (own step) | CE | -0.168 ± 0.002 | **-0.490 ± 0.005** | **-0.322 ± 0.005** |
| W (own step) | linear | -0.168 ± 0.002 | -0.490 ± 0.005 | -0.322 ± 0.005 |
| embed + gain (propagated) | CE | -0.423 ± 0.002 | -0.698 ± 0.007 | -0.275 ± 0.006 |
| embed + gain (propagated) | linear | -0.423 ± 0.002 | -0.697 ± 0.007 | -0.274 ± 0.006 |
| all | CE | -0.158 ± 0.001 | -0.511 ± 0.005 | -0.353 ± 0.005 |
| all | linear | -0.158 ± 0.001 | -0.511 ± 0.005 | -0.353 ± 0.005 |
| W, base width 512 | CE | -0.015 ± 0.003 | -0.480 ± 0.011 | -0.465 ± 0.011 |

- CE and the linear control agree to the third digit in every row: the cotangent's p dependence is not the cause.
- The own step alone gives dp -0.49 and F -0.32: the findings' -0.49 (2026-11-28, `delta p`) and -0.33 (2026-12-01,
  the audit model's F; measured -0.324) are both reproduced, and differ by ds's -0.17.
- **Shipped path** (`joint_router`, Adam, 24 seeds, CE): own step ds -0.168 ± 0.008, dp -0.492 ± 0.019,
  F -0.324 ± 0.015; whole step ds -0.144 ± 0.008, dp -0.493 ± 0.019, F -0.349 ± 0.016. The replica's own-step row
  matches all three; the whole step's dp equals the own step's.
- The replica also reproduces the other recorded readings: whole-step F excess -0.35 (findings: -0.35); base 512
  ds -0.02, dp -0.47 (findings: -0.02, -0.47).
- The i.i.d. law's F slope and ds's slope are both -0.168 at this base; unrelated quantities (at base 512 ds reads
  -0.015), not checked further.
- The propagated part alone does differ (ds -0.42), but at these lr ratios it does not dominate the whole step. The
  replica's relative lrs of embed / gain / W are set to 1 (not read from the engine), so the "all" and propagated
  rows are indicative only; the own-step rows do not depend on them.

## 4. Claim statement

For a feature softmax p = softmax(s) read by any differentiable objective, the weights' change is dp = J_p ds and the
change factor F = N rms(dp) / rms(ds) is a functional of the joint law of (ds, p) alone. A cross-entropy readout R p
with R of std rho changes the weights' cotangent by rho^2 p + O(rho^3) against a p-independent part of size rho, a
relative O(rho) with no width exponent. Under a sign step at eps = 0 with P positions, ds is a coherent part
proportional to J_p g (column-normalised) plus an incoherent part independent of p, in ratio sqrt(2 n / (pi P)); F
interpolates between N^2 E|J_p c|^2 / E|c|^2 (coherent) and N tr J_p^2 (incoherent). All limits at sigma -> 0 are 1.

Status: section 1 is a first-order expansion (unformalised); the split is the standard sign-read expansion; the
slopes are Monte Carlo.

## 5. Code location

- The rule: `tensor_engine/primitives/feature_softmax.py` (the change `v - N` under `SPREAD_MEMBERS`; the recorded
  deviation `WEIGHTS_CHANGE`, line 251). The asymptotic exponent stands; no engine change follows from this task.
- The audit model: `experiments/softmax_change_audit.py` (`_logit_gradient`: g independent of p). Its premise is
  adequate for this router; its docstring's caveat about the CE readout can go.
- Docs to correct (not edited here): `docs/todo.md` O30 and `docs/findings_log.md` 2026-12-01 ("Adam -0.49 against
  the own step's -0.33" compares dp's slope with F's). What stays open in O30 is the sharp transient itself: the
  coherent share sqrt(2 n / (pi P)) is the sign read's P_eff meeting (todo O31), which decides F's finite-width slope.

## Not done

- No Muon row (its -0.47 is not addressed).
- The replica's norm is an RMS norm with a gain and no bias; Adam at eps = 0.
