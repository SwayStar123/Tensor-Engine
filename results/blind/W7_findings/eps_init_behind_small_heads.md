# eps not sized at the init gradient where a small-init head's two loss paths cancel (engine 36fae2e31)

**Cells (`W7_vae`, width, 12):** `encoder.{inp, blocks.*.norm, blocks.*.fc1, blocks.*.fc2, norm}.{weight, bias}` engine
eps n^-1, measured init gradient n^-3/2 (referee step 0: -1.48 .. -1.50 +- 0.02, norm.weight -1.58); `encoder.logvar.*`
engine n^0, measured n^-1/2 (-0.48 +- 0.02). Engine values equal the trained gradient.

**Minimal repro** `repro_eps_init_behind_small_heads.py` (log `engine/repro_eps_init_behind_small_heads.log`, exit=1):
`u = 5 tanh(head(relu(trunk(x))) / 5)`, loss `sum(exp(u) - u)`, zero biases, ADAM, width only. Widths 32..1024, 6 seeds:

    loss = sum(exp(u) - u)
      trunk.weight  init n^0  engine eps n^-1  measured init gradient n^(-1.50 +- 0.03)  MISS
      head.weight   init n^-1  engine eps n^0  measured init gradient n^(-0.51 +- 0.04)  MISS
    loss = sum(u - tanh(u))
      trunk.weight  init n^0  engine eps n^-1  measured init gradient n^(-2.00 +- 0.05)  MISS
    loss = sum(exp(u))
      trunk.weight  init n^0  engine eps n^-1  measured init gradient n^(-0.99 +- 0.01)  ok
    loss = sum(u ** 2)
      trunk.weight  init n^0  engine eps n^-3/2  measured init gradient n^(-1.50 +- 0.03)  ok

**Trigger (stripping, `probe_eps_variants2.py` and its log; LayerNorm trunk, two heads as the VAE).** Needed: one
head with vanishing init output u (init n^-1, so u ~ n^-1/2) reaching the loss through two paths whose derivatives
cancel at u = 0: the KL's `logvar - exp(logvar)` (d/du = 1 - e^u ~ u). Not needed: the reconstruction path, the noise
product, the second head, `mu ** 2`, the LayerNorm, the tanh bound (only there to pass exp's refusal; `u - tanh(u)`
needs no exp). Without the cancelling pair the engine is right: `exp(u)` alone (n^-1 / n^0, true), `u ** 2` alone
(n^-3/2 / n^-1/2), recon + `mu ** 2` KL without the logvar KL (`noise+mu`: trunk n^-3/2, both heads n^-1/2). With the
logvar KL (`kl_both`, `kl_joint`, `noise+lv`, `noise+joint`): lv head n^0, trunk n^-1, mu head still n^-1/2.

**Root cause.** `solve.size_eps` -> `eps_readings` (solve.py:3063) takes `mono_min` of the training-scale gradient,
the INIT-scale one, and each step of `onset.orders(damping=False)`. Verified by probe (per-tensor readings in the
log):
- The step-1 reading does use the init forward (`onset._recurrence` -> `_forward_at`; `init_forward` reads
  u = n^-1/2, `pow` = n^-1), which is why `u ** 2` and `encoder.mu` come out right: one path, derivative ~ u.
- For `exp(u) - u`, step 1 reads grad(`exp`) = 1, grad(`sub`) = 1 and grad(u) = 1: each path's derivative is Theta(1)
  at init (e^u -> 1, the direct -1), and a tensor's gradient is the max of its consumers' contributions
  (`solve._backward_sweep`, solve.py:8237 `g = mono_max(contributions[op.output] ...)`). The +e^u and -1 cancel to
  u ~ n^-1/2 (to u^2 for `u - tanh(u)`); an exponent max cannot see it. All four readings are then n^0 (head) and
  n^-1 (trunk), so the min is the trained value. In the VAE the trunk reads max(mu path n^-3/2, logvar path n^-1).
- `GradientScale.INIT` only switches CLT / LLN in backward products (its `u ** 2` reading is n^0, not n^-1/2); it is
  not an init-state reading. Only the onset step-1 reading is.
Hypothesis (not probed): the fix belongs in the backward fan-in, reading consumers that share a source and cancel at
the init state as their residual order (the forward analogue `provenance.correlated_operands` already lists `sub_2`
under the stated `correlated operands do not cancel`, the only trace of this in `stated.txt`, which has no
`eps-damped onset`: the table claims eps damps no step).

**Other graphs.** A trunk read only through small-init readouts is fine by itself: `W7_vae` `decoder.*` (MSE against
Theta(1) data, no cancellation; referee controls `decoder.inp` -1.01, `decoder.out` 0.00) and `encoder.mu` (-0.51)
match. Affected: any graph where a tensor vanishing at init feeds two backward paths that cancel at 0 (KL logvar
terms, `cosh`-like pairs: `exp(u) + exp(-u)` reads n^0 in the probe log, true ~u; `u - tanh(u)`). Among the W7 cases
only `vae` has `exp` on a small-init head; the others were not probed for cancelling pairs, nor were these cells'
depth, batch and duration factors (unverified).
