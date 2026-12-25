# F200-T16 — MoE selection tail: which constants the router's logit law computes

**Verdict: NEGATIVE** for the task as posed, with three computed by-products. master `bbf02df`; no engine, test or
doc edits. Check: `python fleet/T16/check_selection_tail.py` (numpy only, ~30 s, 12 checks, all pass).

## Code location

- `tensor_engine/assumptions.py:1893` `TAIL_SHORTFALL, TAIL_CHANCE = 1/2, 1/100`; `:1894` `LIMITING_MEMBER_TAIL`
  ("stated, not derived"); `:1875` `BALANCED_EXPOSURE`.
- `tensor_engine/primitives/route.py:637` `SelectionTail` (`_inside`, `:669` gain `2 / delta^2`), `:758` `_tail`
  (the two `why` causes), `tensor_engine/param_geometry.py:77` `step_uses` (base count P).

## 1. delta and eta are not functions of the logit law

- Under logits i.i.d. across members (any continuous law), top-k selects a uniform k-subset per position, so a
  member's per-step count is exactly Binomial(P, k/N). The Gaussian law, and its order-statistic gaps, drop out:
  check A gets the same tail for Gaussian, Laplace and Cauchy logits (7.4e-4, 8.1e-4, 8.9e-4 vs exact 7.9e-4,
  se 7e-5).
- delta is the tolerance that defines "reads its base regime" (how far the count may fall before the operand leaves
  its law); its natural derived value is the operand's eps crossover, which needs the O(1) base constants the engine
  leaves undetermined. eta is a confidence level. Neither is a property of the selector. They stay stated.
- The selection margin (gap to the k-th / (k+1)-th order statistic) sets how many selections flip under a logit
  perturbation, i.e. how the selector moves during training; it does not enter the count's tail at init.

## 2. What is computable given (delta, eta): the gain (distribution-free)

The stated region uses Chernoff's `exp(-delta^2 c / 2)`. Sharper, still closed-form and valid for every P:
`P(count < (1-delta) c) <= exp(-c (delta + (1-delta) ln(1-delta)))`, gain `1 / (delta + (1-delta) ln(1-delta))`.

| at delta = 1/2, N T / eta = 8e5 (the tied router of `tests/test_routing.py`, top 1) | gain | least c |
|---|---|---|
| stated Chernoff `2/delta^2` | 8.000 | 108.7 |
| KL rate | 6.518 | 88.6 |
| exact binomial inversion | — | 66.5 |

A drop-in change of `gain` at `route.py:669` (and the assumption's text) would widen the located region by 19%
in c; the exact inversion has no monomial form in the counts, so it does not fit `certified.sign` as written.

## 3. What the Gaussian logit law does compute: the exposure imbalance of a frozen router

`BALANCED_EXPOSURE` states p_e = k/N conditional on the realised selector; "symmetry gives only E p_e = k/N".
For a linear router with rows N(0, I/d) and Gaussian inputs, the logits given W are N(0, W Wᵀ), and to first order
in W Wᵀ − I (Price's theorem; Var of a diagonal entry 2/d, off-diagonal 1/d):

**Claim.** `Var_W p_e = ‖H_e‖_F² / (2 d) + O(d⁻²)`, `H_e = E[1{e ∈ top-k(g)} (g gᵀ − I)]`, g ~ N(0, I_N).
So the realised count is Binomial(P, (k/N)(1 + ζ_e)) with `sd ζ_e = κ(k, N) / √d`, `κ = (N/k) ‖H_e‖_F / √2`.

Check C (N = 8, d = 64, 3000 routers): measured Var p_e 3.66e-4 / 3.56e-4 vs computed 3.67e-4 / 3.50e-4 for
k = 1 / 2; κ = 1.23 / 0.60. H_e is evaluated by Monte Carlo integration of its defining Gaussian expectation
(its entries are one- and two-dimensional order-statistic integrals; the quadrature is not written).

Consequence for the tail: ζ_e is frozen over the run, so it is not averaged by T. The shortfall budget delta = 1/2
is spent by it only where `κ z / √d` is comparable to 1/2 (z the union quantile over N members): at N = 8, k = 1
that is d ≲ 40. This is a width condition `LIMITING_MEMBER_TAIL` does not carry (it inherits balance as stated).
It holds at init only; a trained router's imbalance has no derived law.

**Negative control (D).** Laplace logits with the same row-scale law: measured Var p_e 1.46e-4 / 1.50e-4; the
Gaussian-computed constant (2.75e-4 / 2.63e-4) misses by ~45%, the Laplace-computed one (score `|s| − 1` in place
of `g² − 1`: 1.46e-4 / 1.57e-4) fits. The constant is a functional of the logit law, as claimed.

## 4. Base counts and the unlocated cells

All unlocated selection cells in `tests/golden/derivation/` (640 lines: moe 384, moe_unnormalized 128,
moe_fixed_top 128; 576 located) have one cause: "its counts' base values are not recorded", with
`P = unknown, N = 4`. N and k/N are structural and present. P = batch × positions per step is build data
(`Graph.base_uses`, set by the fx trace's example or `validate.at_measurement`), not structure: the grid graphs are
built without a step batch / sequence, so no derivation can supply it. The orders of P are already derived
(`step_uses`). Locating these cells is a matter of the golden grid declaring a build, not of new theory; the
count would then fall under the region test of §2.

## Limits

- §3 is first order in 1/√d, Gaussian inputs, init only, and its constant is MC-integrated in the check.
- §2's exact row is a numerical inversion at one (N, T, eta).
- Nothing here was run against the engine (no torch on this VM); engine facts are read from source and goldens.
