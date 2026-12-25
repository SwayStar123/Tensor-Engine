# Blind check: normalisation and depth

Probe of the engine's rules and first-step constants on residual stacks with RMSNorm / LayerNorm (with and without
gains and biases), pre-norm, post-norm and final-norm-only streams, residual multiplier L^-alpha, depth 2..32,
one-matrix and two-matrix branches. Engine code is not changed. Findings: `REPORT.md`; every row: `TABLES.md`.

| file | what |
|---|---|
| `cases.py` | the family as engine `Graph`s |
| `replica.py` | the same networks in plain torch (no engine code), vectorised over seeds; the hand-derived rule table |
| `theory.py` | the first-step constants derived independently (limit law below) |
| `engine.py` | the engine's reading through its API (`derive_for`, `parameterize`, `step_constants`) |
| `run.py` | the sweep: replica Monte Carlo in three independent seed blocks + engine, to `results/*.json` |
| `report.py` | tables: closed form / MC +- SE / engine / ratios / verdict |
| `diagnose.py` | root-cause attributions (closed forms next to the engine's numbers) |

Run: `python experiments/blind_norm_depth/run.py && python experiments/blind_norm_depth/report.py > TABLES.md`.

## Network

Tokens (uniform over M = 16, batch B) -> embedding U (n x M) -> L blocks -> [final norm] -> readout v (V = 4 classes)
-> mean cross-entropy on uniform targets. N is the norm (RMS or centred), with an optional gain (ones) and bias
(zeros); f is `W phi(.)` (one matrix) or `W_b phi(W_a .)` (two); s = L^-alpha.

- pre: h <- h + s f(N(h)), final norm; post: h <- N(h + s f(h)); final: h <- h + s f(h), one norm after the stream;
  plain: no stream, v N_f(f(N(U x))).

Base constants sit at width 16 and one block (`replica.BASE_WIDTH`), as the shipped `GraphModel` anchors them.

## Exponents (independent derivation, `replica.rules`)

Width (CLT at init, LLN for updates, mean loss): std U = 1 (a lookup), W = n^-1/2, v = n^-1.
SGD lr: U n, vectors n, W 1, v n^-1. Adam lr: U 1, vectors 1, W n^-1, v n^-1. Adam eps follows the gradient entry:
U, vectors n^-1; W n^-1; v 1.

Depth: a block parameter's update enters the stream times s; L blocks' updates add coherently.
- SGD: dW = lr s g, effect L s^2 lr, so lr = L^(2 alpha - 1) (W and in-block vectors).
- Adam: dW = lr sign, effect L s lr, so lr = L^(alpha - 1); eps = L^-alpha (the gradient carries s).
- post-norm gain / bias act on the stream itself once per block, without s: effect L lr, so lr = L^-1 (Adam),
  n L^-1 (SGD), whatever alpha.

## First-step constants (limit law, `theory.py`)

Width -> infinity inside the network; exact in B, M (token collisions), V and the logit scale at the given n.

Forward, for two uses of the same token (kernel 1) or distinct tokens (covariance c, mean square q, rho = c / q):
pre q' = q + s^2 E phi^2, c' = c + s^2 E phi(a) phi(a'); post rho' = (rho + s^2 Phi(rho)) / (1 + s^2 E phi^2).

Backward. With logit cotangents l_u = (softmax(y_u) - e_target_u) / B and their Gram Lam_uu' = <l_u, l_u'>, the loss
gradient at the stream is Gaussian given the targets, per-coordinate covariance sigma_v^2 Lam_uu' b_l(u, u'):
b_L = 1 / q_L (final norm), b_l = b_{l+1} (1 + s^2 chi_l / q_l), chi = E phi'(a) phi'(a') (pre); post divides by the
block's pre-norm mean square. Identity and branch paths are uncorrelated (the branch passes a fresh W^T).

Every gradient is G_ij = k Sum_u e_ui psi_ui x_uj (e that Gaussian; psi a row factor such as phi'; x the input), so
given the targets and the forward coordinates G_ij is Gaussian with variance
k^2 sigma_v^2 Sum_uu' Lam_uu' b(u, u') psi_ui psi_u'i x_uj x_u'j.

- SGD: gain = lr E ||G||_F^2 = lr k^2 sigma_v^2 rows cols E Sum_uu' Lam b E[psi psi'] E[x x'];
  step = lr E ||G||_F (rows and columns concentrate, the targets do not).
- Adam (sign at step 1): gain = lr sqrt(2/pi) rows cols E sqrt(variance); step = lr sqrt(#entries with variance > 0).
- A diagonal parameter (gain) read by an activation has psi and x on the SAME coordinate: E[(phi'(a) a)^2], not
  E[phi'^2] E[a^2].
- SGD function space: the group's tangent kernel concentrates to Theta (x) I_V, df = -lr Theta l.

The outer expectation (tokens, targets, logits, one row and one column coordinate) is a seeded quadrature by sampling
(400k draws), not a network run. Not in the law: O(1/n) terms (the norm's projection, E 1/m, finite-width kernel
fluctuation), which the width scan shows vanishing.

## Monte Carlo

Per shape three independent seed blocks (3000 / 1500 / 400 draws each at width 64 / 128-256 / 512, 1000 at 32 blocks); a verdict needs
all three blocks on the same side. `replica.measure` agrees with the shipped path (`validate.measure_first_step`,
300 seeds, every parameter within sampling error; checked on the LayerNorm + gain + bias two-matrix case).
A row is `ok` within max(2%, 3 SE) of the MC.
