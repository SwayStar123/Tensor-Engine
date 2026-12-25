# F200-T17 — updates upstream of a route's scores under a whole-step or polar step

Master bbf02df. No engine, test or doc edits. Check: `python fleet/T17/check.py` (numpy, ~30 s, exit 0, 8/8 PASS).
Nothing here is formalised or refereed; the engine was not run (no torch on the VM), the cells are read off the golden.

## What the 80 cells actually are

The task names a Muon / flat router update. The golden says otherwise (`tests/golden/derivation/replica_kimi_k3_hyperp.txt`,
the only golden holding the refusal):

- 80 `!` lines, six parameters: `mixer.{wq, wk, wv, f_down.weight}` (16 each) and `mixer.{wq_b, wkv_a.weight}` (8 each).
- Every reason is `(sign rescaled by the whole step): no derived bound over a growing selection or member count`.
  None is `(flat)`. The routers themselves (`moe.router.weight`, `struct=flat`, MuonH) are derived.
- They are HyperP's AdamH matrices (`geometry.HYPERP`: Adam on `SPHERE`, a normalised step), upstream of the MoE
  routes' scores, with `experts` growing.

The flat router refusal was resolved on 2026-11-19 (`POLAR_ROUTER_ROWS`, `SELECTED_RMS`); part B below re-checks it
and its remaining refused case.

## Derivation

**Whole-step rescale (the 80 cells).** The executed step is `dW = c u`, `c = rho ||W||_F / ||u||_F`, `u` the Adam
direction. `c` is one positive scalar per step.

1. Every reading the route makes of the scores' change is linear in `dW` at first order: the coherent (Stein) part
   and the own part of `rules.update_gains`' sign split both scale by `c`. The split is kept, not lost.
2. So the only thing the whole step adds is the exponent of `||u||_F`. For a use whose gradient is dense (no member
   axis in its parameter, no carried selection), every entry of `u` is Θ(1) under the premise the sign structure
   already rests on, so `rms(u) = Θ(1)` in width, N and k. At the first step `u = sign(G)` and `rms(u) = 1` exactly.
3. Hence the step is a sign step at lr `rho rms(W)`: the route reads it as `SUMMED_ROUTER_UPDATE` reads a sign
   update, and the parameter keeps the lr its non-routed rescaled reading already has. No new exponent.
4. Where it fails: a use with member rows the step does not touch. There `rms(u)^2` is the touched share
   `1 - (1 - k/N)^(T P)` (T steps of memory, P positions), so `c` grows like `(N / (T P k))^(1/2)` once
   `T P k < N`. That is `RESCALED_ROUTED_UPDATE` (the members' refusal), which stays.

**Polar / flat router (Muon).** For `G = sum_p delta_p x_p^T` with k-sparse `delta_p`, P <= min(N, D), unit-RMS x:

- score change on the selected members: RMS `eta sqrt(D / k)`; all-row RMS `eta sqrt(D / N)`; ratio `sqrt(N / k)`.
- lr rule: selected score change Θ(1) needs `eta ∝ sqrt(k / D)` per unit singular value, i.e. the flat all-row
  gain times `sqrt(N / k)`. This is what `POLAR_ROUTER_ROWS` already ships; no change proposed.
- selection flips: share of positions whose selected set changes ≈ 0.4 × (selected score change / boundary gap
  s_(k) - s_(k+1)), linear in the step, one curve across (D, N). Θ(1) score change against a gap that shrinks with N
  flips a Θ(1) share: the existing `route_margin_exponent` premise, not a new rule.
- a dense cotangent (a reader of every member's score) has no concentration: ratio 1, not `sqrt(N / k)`. The
  remaining `(flat): ... without the route's selection on its rows` refusal is therefore correct and stays.

## Check (`fleet/T17/check.py`)

| part | quantity | predicted | measured |
|---|---|---|---|
| A upstream dense use | slope of rms(u) in N (16..256) | 0 | +0.001 |
| A upstream dense use | routed-change slope, rescaled − plain (real forward, re-selection included) | 0 | −0.001 |
| A control, member rows | slope of rms(u) in N | −0.367 (touched share) | −0.363 |
| A control, member rows | routed-change slope, rescaled − plain | +0.367 | +0.364 |
| B k-sparse cotangent | selected / all-row RMS slope in N | +0.5 | +0.510 |
| B k-sparse cotangent | selected RMS / sqrt(D/k) | 1 | 0.95–0.99 |
| B control, dense cotangent | selected / all-row RMS slope in N | 0 | −0.036 (ratio 0.97–1.07) |
| C flips | slope in step / gap | 1 | +0.99 pooled; spread across (D, N) 1.35× |

D = 48 (A), 128 (B), 8 seeds (C: 96), Adam direction from T = 2 batches of P = 8. The two controls are the negative
controls: the same statistic fails for them by the predicted amount.

Changed after the first run, bands untouched: the dense control was first a softmax-weighted cotangent, which
concentrates on the top scores and so is not selection-free (slope +0.32); replaced by a selection-independent
reader. Part A's step was lowered from 1e-3 to 2e-4 and part C's trials raised from 32 to 96 seeds with a wider step
grid (the first run had too few flip events: spread 6×).

## Claim statement (proposed, unproved)

`WHOLE_STEP_DENSE_SIGN`: let `u` be a sign-structured direction on a parameter use whose gradient support is every
entry (the parameter has no route's member dim and the use carries no selection), with `a <= rms(u) <= b` for
size-independent `0 < a <= b`. Then for `dW = rho ||W||_F u / ||u||_F` and any reading `F` linear in the update,
`F(dW) = c F(u)` with `rho rms(W) / b <= c <= rho rms(W) / a`: the coherent and own parts of the sign split carry the
exponent of the unrescaled step at lr `rho rms(W)`. Step one: `a = b = 1`. The `a` bound is a stated premise beyond
step one (it is the sign structure's own). First-order only; the flip term is unchanged.

## Code location

- `tensor_engine/defn/selected_updates.py:97-108`, `_trained_uses`: it marks every split structure in
  `fraction_steps` as `RESCALED`. Change: mark it only where the whole step can read untouched entries
  (`routed`, or `"support_over" in use.attrs`); a dense score-upstream use yields its structure unchanged.
- `unsplit` (line 153) and `update_stated` (line 143) then need no edit: the six parameters read as `sign`, split by
  `router_use_splits`, state `SUMMED_ROUTER_UPDATE`.
- `assumptions.py:2942` (`fraction_steps` doc) and `UNSPLIT_ROUTER_UPDATE` (2034) drop "whole-step rescaled" for
  dense uses; `RESCALED_ROUTED_UPDATE` is unchanged.
- Tests that pin the refusal: `tests/test_routing.py:2852, 3184, 3247`; golden `replica_kimi_k3_hyperp.txt`.

## Refusal replaced

`coefficients not derived: route …: updates of parameters upstream of its scores <p> (sign rescaled by the whole
step): no derived bound over a growing selection or member count` → for a dense upstream use, derived coefficients
(the sign reading at lr `rho rms(W)`) with `summed router update` stated. Expected: the 80 `!` lines and the
kimi_k3 / hyperp undetermined counts (74 and 131 in four of eight blocks) shrink; not verified by a run.

Not replaced: members' rescaled steps (`RESCALED_ROUTED_UPDATE`), a router whose own rows carry member dims under a
rescaled sign step (the touched-share argument applies to it), and a flat router without the selection on its rows.

## Open

- The `a` bound beyond step one is assumed, not derived (Adam entries can shrink where the gradient decorrelates).
- An upstream use that is itself a member of an earlier route is excluded by the `support_over` condition; a
  parameter with zero-gradient entries for another structural reason is not detected by it.
- Whether the six parameters are exactly the dense case was read from names and the golden, not from the traced graph.
