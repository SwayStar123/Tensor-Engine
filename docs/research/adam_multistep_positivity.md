# Adam feature learning after step 1 (external results, 2026-10-12)

These are unverified external reports, not engine theorems.

For one-hidden-layer μP with `B = 1`, a fixed nonzero input, nonzero learning rate, executable Adam hyperparameters
`0 <= b1 < 1`, `0 < b2 < 1`, `eps > 0`, and a nonzero initial loss derivative, the source reports positive
feature-change probability and finite positive second moment at every finite `t >= 1`. Its activation hypotheses are a
bounded derivative and positive-tail limits `phi(x) / x -> 1` and `phi'(x) -> 1`, covering ReLU, exact GELU, and SiLU.
The proposed route uses a large-preactivation tail and the nonzero `z|z|` cusp, detected by a four-point contrast, to
construct a positive-measure moving event. The Gaussian witness and argument remain unverified and unformalized.

External candidate: use a large-preactivation tail and the nonzero `z|z|` cusp to construct a positive-measure moving
event; multistep, batch, and depth versions remain unverified.

Quantitative follow-up (unverified): at the first step, the derivative Gram matrix gives `c_1(q) >=
(eta^2 kappa_q^2 / (4 eps^2)) m_2(min{1, eps kappa_q / (2 M_q)})`, where `kappa_q^2 = z^T Q z` and
`Q_bc = E[phi'(p_b . U) phi'(p_c . U)]`, while for nearly coincident inputs `p +/- delta w`, GELU and SiLU movement
changes from `Theta(delta^2)` at step 1 to `Theta(delta^4)` in the minimax sense at step 2.
