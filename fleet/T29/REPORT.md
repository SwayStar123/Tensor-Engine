# F200-T29: readout coherence for generic constants, and its attainment step

Status: DONE as a derivation with a numpy check; nothing in the engine, tests or docs changed. Not formalised, not
refereed. Check: `python fleet/T29/check_readout_coherence.py` (numpy only, 18 s, prints PASS).

## Setting

Readout `f = W x(V)`, `W = s Z` (any scale `s`, `Z` any matrix), features `x` differentiable in the upstream
parameters `V` and not a function of `W`, loss `l` with cotangent `g = dl/df` at init, any batch. One step
`dV = -eta_V T_V(G_V)`, `G_V = dL/dV`. The stated premise (`assumptions.readout_coherence`) is that the coherence
coefficient `(1/n) sum_j Z_j dx_j` stays bounded away from zero.

## Rules

**R1, pairing identity (exact, finite n, every constant).** Since `G_V = J_V^T W^T g`,

    <g, W Dx[dV]> = sum_V <G_V, dV> = -sum_V eta_V <G_V, T_V(G_V)>.

For a descent transform (`<G, T(G)> > 0` when `G != 0`; a steepest-descent step gives the dual norm `|G|_*`) the
right side is strictly negative. So to first order in the step constants the readout's coherent action is the
upstream steps' own loss pairing: nonzero and of sign `-g` for any init scale, any loss, any batch, any depth, any
activation. No sign argument on activations is needed at this order; the premise is not independent of the upstream
pairing premise (`ATTAINED_STEP_ACTION`).

**R2, size (SGD, `Z` Gaussian and independent of `J`).** `W Dx = -eta s^2 (Z K Z^T) g`, `K = J J^T` PSD, and
`Z K Z^T = tr(K) I + O(|K|_F)` (Hanson–Wright). The coefficient is `-eta s g tr(K)/n (1 + O(|K|_F / tr K))`: the
coherent gain of `claims.PROPAGATION_SPLIT`, attained, at the constant `tr(K)/n`.

**R3, generic constants.** Let `F(c) = <g, W (x(V + sum_V c_V u_V) - x(V))>` with `u_V` the unit-constant steps.
`F(0) = 0` and `dF/dc_V(0) = <G_V, u_V> < 0` by R1. Hence:
- (a) `F < 0` on a neighbourhood of 0 in the positive orthant: with `|D^2 F| <= M` there, wherever
  `M |c|^2 / 2 < sum_V c_V |<G_V, u_V>|`. Coherence holds at every small enough constant, not only generically.
- (b) For analytic activations `F` is analytic and not identically zero, so its zero set is a proper analytic
  subvariety: measure zero, and isolated zeros along every ray of step constants, at every nonzero init scale.
- (c) For a scale-invariant step (degree 0 in `G`) the coefficient depends on the readout's scale and on the loss only
  through `sign g` (the general form of Lean `coh_readout_free`); for SGD it is multiplied by `s g`.
- (d) The cotangent need only be bounded and nonzero at init. `l'(f0) = 0` gives no step at all.

Not derived: that the width limit of `F` is analytic (needs local uniform bounds on a complex neighbourhood of the
constants), and (b) for kinked activations. Scope: `x` must not read `W` (a tied readout breaks R2's independence;
R1 then holds only for the features-path part of the gradient), and with other paths from `V` to the loss the pairing
is with this use's backward part only, which is the engine's built share.

**R4, attainment step.** With `tau(q)` the number of steps after which `q` is nonzero: products take the max of
their operands, sums the min, an input and a nonzero init are 0, a zero-initialised `P` has
`tau(P) = 1 + max(tau(input of P), tau(cotangent at P's output))`; the least fixed point, infinite at an exact saddle.
The readout's update is first nonzero at step `1 + max(tau(x), tau(g))`, and the coherent action `W dx` at step
`1 + tau(W)` once some upstream gradient is live. A degree-0 step is at its full size from that step; a
gradient-linear one is short by `(G_k / P)^1`. With a bounded cotangent the readout's peak is `sup|l'| rms(x)` and is
attained at step 1 exactly when `l'(f0) = Theta(1)`. **This recurrence is what `tensor_engine/onset.py` already
computes** (structural zeros, `PEAK_STEP_ONSET`); R4 adds only the reading of the coherence premise through it.

## Check results

| Rule | Result | Negative control |
|---|---|---|
| R1 | 180 cases (3 activations, 4 losses, 5 transforms, depth 1–3, batch 4, 3 outputs, random init scales): worst relative error 4.2e-16, every pairing < 0 | gradient read through a fresh `W` (CLT reading): off by ≥ 1.16 in every case |
| R2 | `(Z K Z^T - tr K) / (sqrt 2 |K|_F)`: max 1.72 / 1.36 / 1.01 over 6 seeds at n = 256 / 1024 / 2048 | `Z` built from `K`: z = 5.7 / 12.0 / 16.6 |
| R3 | witness `1 + logsigmoid`, k = 2: positive up to c_h = 3.00, one isolated zero at 3.081 (findings 2026-10-31: 3.11), negative beyond; tanh > 0.42 on the grid; identical over readout init 0.01 / 1 / 100 and three losses | steps orthogonal to their gradients: coefficient ±5e-5 with both signs against 0.054–0.057 |
| R4 | 6 zero-init patterns, SGD and sign runs equal the recurrence | `l'(f0) = 0` never starts; products read as min mispredict 2 of 6 |

The R3 zero is itself the control for "every constant": the rule is generic, not universal.

## Claim statement (proposed, `Bounds.LOWER`)

> `readout_pairing`. For a readout `f = W x(V)` whose features do not read `W`, and one step `dV = -eta_V T_V(G_V)`
> with `<G, T_V(G)> >= kappa |G| |T_V(G)|`: `<g, W Dx[dV]> = -sum_V eta_V <G_V, T_V(G_V)>`. Consequently the coherence
> coefficient's derivative in every step constant at 0 is nonzero with sign `-g`; for analytic features it is nonzero
> off a proper analytic set of base constants, at every nonzero init scale and every loss with `g != 0` bounded.

## Code location

- `tensor_engine/assumptions.py:674` `readout_coherence`: `READOUT_COHERENCE_GENERIC` would cite R1/R3 in place of
  "No sign argument covers every base constant", and both premises' "A batch ... not covered" narrows to finite
  constants only (R1 covers a batch at first order).
- `tensor_engine/provenance.py:1669` `coherent_readouts`: its reasons stay the test for which readouts hold at every
  constant; R3(a) is a second route to "every small constant".
- `tensor_engine/claims/trained_rules.py:136` beside `PROPAGATION_SPLIT`: the claim; R2 is its attained constant.
- `tensor_engine/onset.py` and `solve._peak_onset` (`solve.py:4401`): R4, already there.
- `docs/todo.md:2080` (core positivity-on-a-box over the attained claims' constants): R3(a) gives the box.
