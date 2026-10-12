# Adam feature learning after step 1 (external results, 2026-10-12)

These are unverified external reports, not engine theorems.

For one-hidden-layer μP with `B = 1`, a fixed nonzero input, nonzero learning rate, executable Adam hyperparameters
`0 <= b1 < 1`, `0 < b2 < 1`, `eps > 0`, and a nonzero initial loss derivative, the source reports positive
feature-change probability and finite positive second moment at every finite `t >= 1`. Its activation hypotheses are a
bounded derivative and positive-tail limits `phi(x) / x -> 1` and `phi'(x) -> 1`, covering ReLU, exact GELU, and SiLU.
The proposed route uses a large-preactivation tail and the nonzero `z|z|` cusp, detected by a four-point contrast, to
construct a positive-measure moving event. The Gaussian witness and argument remain unverified and unformalized.

The source also reports generic shallow-batch positivity under a nonvanishing algebraic condition; fixed-depth `B = 1`
positivity at every hidden layer; extensions to zero-epsilon Adam, SignSGD, and some Lion cases; and uniform lower
bounds under restricted histories. These batch, depth, optimizer, and uniform-bound results remain unverified. No
data-uniform bound is reported. General batch positivity is false: the six-input counterexample recorded in the
findings has an Adam update orthogonal to the tested feature despite a nonzero loss derivative.
