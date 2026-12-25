# MOE-M1 report (master bbf02df; preregistration: PREREG.md, committed and pushed first as d4929a9)

F200-MOE | DONE | prescribed step-2 conformance does NOT show M1 (members engine -0.50, measured -0.50, SGD and Adam;
inconclusive by the prereg: the run has no power); the sqrt(k/N) bound holds numerically and is attained in the shipped
GraphModel only when uses are aligned across positions routed to different members (exploratory: -0.87..-0.92 against
the engine's -0.5); the biased-route `{SCALE}`-without-`LOCAL` finding is confirmed.

Environment: Linux cloud container, 4 vCPU, Python 3.13, torch 2.16, verified core built (`tools/build_core.py`, GMP
6.3.0). All scripts and raw logs are in this directory. Nothing landed; only this branch was pushed.

## Part 0: the bound (confirmed)

`part0_bound.py` (synthetic, k = 2, P = 512, 6 seeds, N = 4..64): RMS(mean over positions) / RMS(one use).

| N | coherent | sqrt(k/N) | incoherent | P^-1/2 |
|---|---|---|---|---|
| 4 | 0.7073 | 0.7071 | 0.0447 | 0.0442 |
| 16 | 0.3557 | 0.3536 | 0.0443 | 0.0442 |
| 64 | 0.1824 | 0.1768 | 0.0439 | 0.0442 |

Coherent slope -0.490 (prereg band -0.5 +- 0.05), incoherent -0.007; 0 violations of
||mean_p g_{p,e}|| <= (P_e/P) max_p ||g_{p,e}||. The aligned mean of a routed stack is sqrt(k/N) of one use's; the
init (incoherent) reading is one use's / sqrt(P), as the engine reads it.

## Part 1: the shipped conformance (M1 not shown; inconclusive by the prereg)

`part1_conformance.py`: the call as specified (`validate.conformance`, `calculus.SGD` / `ADAM`, axis `experts`); no API
change was needed. `param` rows (measured +- se, 6 seeds):

| row | SGD engine | SGD measured | Adam engine | Adam measured |
|---|---|---|---|---|
| W_down | -0.500 | -0.501 +- 0.018 | -0.500 | -0.503 +- 0.018 |
| W_up | -0.500 | -0.502 +- 0.016 | -0.500 | -0.504 +- 0.016 |
| W_gate | -0.500 | -0.519 +- 0.019 | -0.500 | -0.521 +- 0.020 |
| W_shared_up (upper bound) | 0 | +0.016 | 0 | +0.016 |
| W_shared_down | 0 | -0.009 | 0 | -0.017 |
| unembed | 0 | -0.035 | 0 | -0.037 |

The predicted measured ~ -1 did not appear. Preregistered diagnostic (`part1_diagnostic.py sgd 8 2`, the same model,
rules, groups and data law at the pre-step-2 parameters): the coherent share of one batch's member gradient is
0.13-0.24 (< 0.5), so the row is noise-dominated and the outcome is **INCONCLUSIVE, not NEGATIVE and not confirmed**.

Why the run cannot see M1 (exploratory, same script: pairwise inner products of fresh-batch gradients estimate the
coherent part without the noise): the coherent part itself scales W_down -0.559 +- 0.031, W_up -0.605 +- 0.023,
W_gate -0.566 +- 0.044, not -1. `validate.measure` draws one-hot tokens with independent embeddings and uniform random
targets, and step 2 follows one lr = 1e-3 step: distinct tokens' uses are mutually orthogonal, so the mean is an
incoherent sum over the distinct inputs whichever members they select (slope -1/2 with or without routing). The aligned
reading the engine states for training is not what this measurement realises, for any step this early.

Exploratory attainment (`part1_aligned.py`, not preregistered, init gradients of the shipped `GraphModel` at the
engine's rules; edits: embeddings share a common direction of weight 0.9, router rows orthogonal to it, one target
class): uses aligned across positions that select different members.

| row | common 0.9 | common 0.0 (control) | engine (training reading) |
|---|---|---|---|
| W_down | -0.921 +- 0.039 | -0.629 +- 0.027 | -0.5 |
| W_up | -0.868 +- 0.062 | -0.626 +- 0.026 | -0.5 |
| W_gate | -0.907 +- 0.063 | -0.645 +- 0.032 | -0.5 |
| W_shared_up / W_shared_down / unembed | +0.003 / +0.025 / -0.006 | +0.021 / -0.016 / -0.025 | 0 |

The slope from the executed selection shares, sqrt(mean_e f_e^2), is -0.83 (balanced: -1). So the over-read exists
exactly where the static finding places it (aligned uses, differently routed), with the dense controls at 0. It is an
"up to" bound: uses aligned only with those sharing their selection (e.g. one repeated input) leave the engine's -1/2
exact. Limits: an edited init and targets, one base, 6 seeds, init gradients (not a trained network).

Static points checked by execution: `solve._use_sum_stated` on this graph states `use-sum noncancellation` on `ln_f`
and `unembed` only (SGD and Adam), nothing on the members; the SGD rule's lr on `W_down` / `W_up` / `W_gate` carries
experts^(1/2), i.e. it is sized on the -1/2 gradient reading. Other observation, not pursued: `delta routed` measured
+0.41 +- 0.04 (SGD) and +0.28 +- 0.01 (Adam) against engine 0, inside the gate's margin at 6 seeds.

## Part 2: route invariance with a selection bias (confirmed)

`part2_bias_invariance.py`: `trace(_MoE(variant="nonzero_bias"))` gives a route with `normalize=True, eps=0,
selection_bias=True, buffer="bias"`; `Route.invariance` returns scores `['scale']`, no `LOCAL`. `torch_ops.route` on
4096 positions, bias linspace(-1, 1, 4), k = 2:

| scores x | biased: relative output change | positions re-selected | zero bias |
|---|---|---|---|
| 0.25 | 9.6e-02 | 0.6% | 0 |
| 0.5 | 9.6e-02 | 0.6% | 0 |
| 2 | 3.9e-01 | 13.6% | 0 |
| 4 | 6.3e-01 | 40.5% | 0 |
| 1 + 1e-9 | 1.2e-16 | - | - |

A finite rescale re-ranks c s + b; only the infinitesimal one is an invariance. Whether any shipped coefficient
changes was not established (a relu-router probe gave the same router rule with and without the bias).

## Fix proposals (general; none implemented)

1. **Selection share on the coherent mean.** In the mean over a parameter's uses (`rules.param_activation`'s
   convention, `solve.mean_shares`), a use whose output gradient carries a route's selection (`carried_selections`,
   the `support` / `support_over` attrs already marked by `refresh_routed_support`) contributes its coherent part
   times the member's share of the uses, k/N: the aligned reading of the stack RMS is one use's times
   (top/over)^(1/2), i.e. `ROUTE_BACKWARD_VALUES`' exposure applied once more to the mean. As a claim: an exact
   identity (part 0's inequality with equality under balance), premises `BALANCED_EXPOSURE` and alignment across
   selections; the present one-use reading is its other end (uses aligned only within a selection). Until derived,
   state it: `_use_sum_stated` should state a premise on every member use carrying a selection whose k/N falls along
   an axis, not only where a per-example count grows, and the row should be an upper bound between the two ends.
   SGD's lr on members (experts^(1/2) today) is the coefficient that moves.
2. **SGD row in the route's conformance case** (`Route.conformance_case`: `optimizers=("adam", "muon")`). Adding
   `"sgd"` alone would pass, as part 1 shows: the case's data law (independent tokens, random targets, one step) does
   not realise aligned uses. The case needs a measurement where the aligned part is separable, e.g. the cross-batch
   coherent estimator used here on inputs with a shared component, with its closed-form null; that is a
   `validate` capability, not a per-case patch.
3. **`{SCALE, LOCAL}` with a selection bias.** In `Route.invariance`, a normalised route with
   `op.attrs["selection_bias"]` should return SCALE on the scores only beside `LOCAL` (as the one-selected-member
   branch already does for its small-change-only invariance); the plant is part 2's finite rescale, the clean case
   the zero-bias route.
