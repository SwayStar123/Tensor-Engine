F200-D07 | NEGATIVE | 74 objective spellings: 41 answered, 33 refused, no cotangent-scale miss outside a stated premise

# F200-D07: dynamic soundness hunt on objectives

Master bbf02df, verified core built (`tools/build_core.py`), torch CPU. No engine, test or doc edits.

## Method

`fleet/D07/hunt.py <case>`: a 3-layer tanh MLP (`fc1`, `fc2`, `head`, optional `aux` head and scalar `t`), traced at
widths (4, 8), batch 32, Adam. For an answered case the target is set up with `apply_multipliers` + `init_` at widths
64 / 256 / 1024 and seeds 0-2; each parameter's gradient RMS width slope under the real torch loss is compared with the
engine's eps exponent (eps tracks the gradient entry, so it is the cotangent scale the engine assumes). Band: 0.2.
Raw logs: `fleet/D07/logs/<case>.log`. `stated.py <case>` prints the premises; `temp_seeds.py` is the 40-seed check below.

## Findings

None. Every answered case matches torch within the band, or the mismatch sits under a premise the derivation states.

Mismatches that are stated premises (not findings):

| case | got (engine eps: fc1, fc2, head) | torch slope | covered by |
|---|---|---|---|
| `mse_declared_zero_target` (MSE, y = 0) | n^-1, n^-1, 1 | -1.50, -1.49, -0.51 | `unit loss gradient per entry` (names this very example) |
| `mse_zero_target` (traced `(z - y).square().mean()`, y = 0) | n^-1, n^-1, 1 | -1.50, -1.49, -0.51 | `monomial scales` (input RMS Theta(1)), `consumer-sum noncancellation` at `sub` |
| `ce_declared_C1` (CE over one class) | n^-1, n^-1, 1 | gradient exactly 0 | `unit loss gradient per entry` |

The equivalent spelling without the zero input (`sq_nolabel`, `z.square().mean()`) is derived exactly:
eps n^-3/2, n^-3/2, n^-1/2 against -1.50, -1.49, -0.51.

Observation (todo-grade, not a soundness bug): in `mse_zero_target` the trace records `y`'s values, so the violated
premise (`monomial scales`: an input with RMS 0) is checkable at trace, yet its `Stated.check` is empty. A general fix
is a trace-time check of each dense float input's recorded RMS (zero in every build: refuse or state it on the rows
that read it), in the frontend where inputs are recorded, not a loss-specific rule.

False alarm resolved: the learned temperature `t` in `mse_temp` / `mse_temp_plain` read slope -0.71 over 3 seeds (a
scalar has one entry per seed, spread x4.1); over 40 seeds it is -0.53 against the engine's n^-1/2.

## Per objective

| objective | spellings answered (all match) | spellings refused |
|---|---|---|
| CE, label smoothing, class weights, ignore_index | declared `CROSS_ENTROPY` with torch `F.cross_entropy` plain / `label_smoothing=0.1` / `weight=` / `ignore_index` (all Theta(1) factors at fixed class count), C = 2 | in-module `F.cross_entropy` (told to declare), `log_softmax`+`nll_loss`, `log_softmax` one-hot, `log(softmax)`, `logsumexp`, `log(exp.sum)` plain / smoothed / weighted / masked |
| BCE with logits | `softplus(z) - y z` plain / class-weighted / smoothed / masked / learned temperature, `(sigmoid(z) - y)^2`, width-many outputs under a mean | `F.binary_cross_entropy_with_logits`, `log(1 + exp)`, `logsigmoid`, `log(sigmoid)`, width-many outputs under a feature sum (Infeasible) |
| InfoNCE, learned temperature | none | both spellings (`exp` of an unbounded Gram; in-module `F.cross_entropy`) |
| KL | none | `F.kl_div`, `log(softmax)`, `log(exp.sum)` |
| MSE vs CE heads | `square` / `**2` / product, `.mean()`, `.sum(-1).mean()`, inner 0.5, class weights, declared `MSE`, Brier, learned scale `exp(t)` and `1 + t`, width-many outputs under a mean (traced, feature-mean, declared: identical rules) | scalar ops after the batch reduction (`0.5 * mean`, `sum / (B C)`), width-many outputs under a feature sum (Infeasible) |
| multi-task weighted sum | written inside one reduction: MSE + 0.3 MSE, MSE + 0.3 BCE, `cat` of heads, learned weight `exp(t)`, width-many outputs | a sum of separately reduced losses (`l1 + 0.3 * l2`), a returned tuple of losses, `exp(-t)` at t = 0, MSE + manual CE |
| auxiliary heads | aux on a hidden layer, activation L2 penalty (feature mean and sum: eps moves to n^-1/2 and torch follows), self-distillation with a detached head, consistency between two heads (eps n^-1/2 / n^-3/2, torch -0.49 / -1.46) | a detached-target loss with a post-reduction term |

Equivalent spellings: every answered spelling of one loss gives one rule table (declared `MSE` = traced
`(z - y).square().mean()` = `**2` = product = `.mean(-1).mean()`; declared CE variants identical). No two equivalent
spellings were answered differently; the others were refused.

## Usability notes (refusals, not soundness)

- No softmax-family CE can be traced from tensor ops: `log_softmax`, `logsumexp` and `log(exp(z).sum(-1))` are all
  refused, so label smoothing, class weights and ignore_index are only reachable through declared `CROSS_ENTROPY`,
  whose `Objective` cannot express them (they are Theta(1) at a fixed class count, as measured).
- The standard multi-task spelling `loss_a + w * loss_b` is refused; the user must fold the sum inside one reduction.
- KL and InfoNCE have no accepted spelling in this model.

## Limits

Width axis only, one MLP, batch 32, Adam eps as the cotangent read; no depth, positions or class-count growth (the
plain-CE class-count eps exponent was excluded as known). SGD lr rows were not measured.
