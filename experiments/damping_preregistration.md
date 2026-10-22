# Damping-history preregistration — 2026-10-22

This file records the protocol before its registered runs. All outcomes will be reported, including failures.

**Statistic and boundary.** For every executed Adam parameter group and step, use the shipped experiment observer's
statistic

\[R_t = \sqrt{|G_t|^{-1}\sum_{i\in G_t}\hat v_{t,i}}/\epsilon_G.\]

Here `G_t` is the set of entries whose parameters have gradients at step `t`, `v_hat` is Adam's bias-corrected second
moment, and `epsilon_G` is that group's executed damping. In a partially active group, inactive parameters' stored
moments are neither aged nor included; a wholly inactive group is `NOT_EVALUATED`. Zero executed epsilon is also
`NOT_EVALUATED`, regardless of the numerator, and is never classified. The algebraic crossover is `R_t = 1`: call a group epsilon-dominant only when `R_t < 1`,
and gradient-dominant only when `R_t > 1`; equality is the boundary, not evidence for either regime. This threshold is
fixed by the two terms in Adam's denominator, not fitted from a run.

**Prospective runs.** Run `experiments.damping_regime` for `attention`, tied `qk_norm`, and `qk_norm_untied` at width
ratios 1, 2, 4, 8, 16, 32, 64, steps 1--10, seeds 0--9, Adam base learning rate 0.02 and base epsilon 1. Run
`experiments.unit_scores_widths --opt adam` with the same ratios, steps 1--4, seeds 0--9 and base epsilon 1. These are
registered only for the regime classification above; width slopes remain descriptive because no power or
finite-width tolerance is preregistered.

**Built-gradient diagnostic.** At each later gradient `g_t`, report
`||g_t - <g_t,g_1> g_1 / ||g_1||^2|| / ||g_t||`. Its proportional-history null is exactly zero. Calibrate the numerical
threshold before inspecting trained runs by repeating the computation at multipliers 0.1, 0.3, 0.5, 1, 2, 3 and 10 of
stored `g_1` in the same dtype and shapes; use the maximum null value plus eight ulps in that dtype. This statistic detects a direction outside
the retained-gradient span; it does not identify all built terms, since a built term parallel to `g_1` remains in the
null. The ratio is undefined when either gradient norm in its denominator is zero; report that case as
`NOT_EVALUATED`, not as evidence for the null.
