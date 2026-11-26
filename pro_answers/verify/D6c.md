# P152 referee (Claude Opus, native, 2026-11-27), verdicts in brief

## Counterexamples to condition 3
- **Astra (Θ(L^-1/2)):** correct, verified numerically. Its law is contrived:
  - a per-layer scalar on a non-concentrating rank-one mean component;
  - W1 annihilating the stream;
  - φ=1+tanh²;
  - an exact zero-residual crossing at the optimum.
  Off the crossing it gives O(1/L); the L^-1/2 term dominates only past L≈700.
- **Sol (Θ(L^-1) remainder):** correct, but its own §2 gives an O(1/L) depth limit, so it refutes condition 3, not d6. It is also contrived (Hadamard D_n plus rank-one Z·ee^T/n).
- **Neither refutes d6 for ordinary Gaussian init.** Condition 3 (a Taylor expansion in the raw init) is the wrong criterion.

## Positive results
- **Astra §3 is correct:** d6 with O(1/L) error, uniform in width. Class: untied pre-norm MLP, α=1, i.i.d. Gaussian W1, zero-init W2, T=1, one example, plain Adam, assuming R∞''≥κ. The kink never bites there. The constants are sketched.
- **Sol §2 is correct:** weak Euler with a mean-map suffix. Multi-step needs estimate (7): a leave-one-layer-out bias of O(h) in each layer's trained increment against a deterministic forward/backward comparison dynamics, with bounded second moment.

## Gaps
- **Plain Adam's kink:** needs a weighted small-ball bound E[w·1{|x|≤r}] ≤ A·r at r~1/L. Multi-step needs E[1/r] or P(r≤u) ≤ C u^(1+ν). At β2=0<β1 the tangent jumps.
- **Attention:** inactive in the counterexamples; it needs width-uniform control of logits and values across positions and steps.
- **Shallow base:** the constants are vacuous at L0=2–8. The leading 1/L correction is computable from the mean-field ODE.

## Next
Prove (7) at T=1 with two nonzero Gaussian matrices and smoothed Adam (leave-one-layer-out against a deterministic comparison). Then the small-ball bound for plain Adam. Then T=2.
