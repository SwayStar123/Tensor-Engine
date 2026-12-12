# Stream fixed points (O14)

The representative block reads its own stream. A residual keeps a zero-weight identity edge; its branch adds
the multiplier and max(D−E/2,D/2) for depth exponent D and effective count exponent E (`rules.depth_coherence`,
`sum_gains`: independent D/2, aligned D; grown response assumes near identity). Not D sweeps.

## Common extraction

At fixed scales and assumptions, `solve._least_fixed_point` holds absent slots absent and shifts live ones by
monomial floors. `free` runs one rule pass in the excesses x. On ray r≥0, with current excess u≥0, solve
`Fᵢ(x)=max(uᵢ,max_g min_{m∈g}(cₘ·r+aₘ·x))`, finite rational data, aₘ≥0. Sum takes max, product adds,
powers rescale (route flips halve), saturation takes min. The sweep must dominate u at u. Branches must
be uniform under substitution, requirements diagnostic only. A changed support, nonuniform read or negative
variable power (e.g. a trained size in a divisor) can refuse extraction.

On [0,∞]ⁿ (omit zero coefficients), these operations preserve increasing limits. Iteration from zero gives
the least fixed point μ: every pre-fixed point bounds every iterate. Replay checks finite exact μ is fixed
by the sweep, hence least above u. Leastness from absence assumes monotonicity of the plain prefix.
`fixpoint` uses Bekić, scalar pre-fixed thresholds and sign cells. A forced positive cycle contradicts
finiteness by summing the inequalities; a zero cycle needs no arbitrary lift. But min(x+1,2) escapes;
max(0,min(x+w−D,w)) jumps from 0 to w across w=D. No continuous Scale represents that. Built reads can
use a stated pre-fixed upper bound instead. Not covered: outer shares subtract a moving whole and can oscillate.

## Feedback states

- Changes join writes into PROP and PROP_GROWN (SHARED and LOCAL into the latter). Gradients join incoming
  and typical gradients, centered parts too. Count plain passes only after support stabilizes: each join
  can add each channel once. A free pass needs no gradient before the streams or change after the last write
  unless copies read it. Concrete replay computes all outputs. Concrete replay limits size; extraction limits normal-form work.
- Noise uses the frozen delta rules per mask channel. Copy feedback carries each update's init and trained
  parts back to its start, separately; `_copy_symmetry` can request init alone. Changes read their max.
  Try changes at fixed deviations then deviations at fixed changes. For monotone maps these nested iterates
  stay below any joint fixed point by induction. On an inner failure or continued movement, restart from absence and solve the
  joint pass: an inner solution as a function of its parameters could jump. A crossover probe's explicit
  horizon is diagnostic only; no last iterate of a refused solve is a coefficient.

Joint extraction uses xᵢ=bᵢ+sᵢ−t: nonnegative s,t cover every finite exponent. Check nonnegative
slopes in s and cancellation of t against their sum. Drop groups reading absent slots (−∞) and check
each prefix step below this monotone extension, even at apparent equality. Outside extraction a map
settling after `SOLVE_AFTER` can be refused. For mutual waits see the strategy-trace proposal in 7935e2393.
