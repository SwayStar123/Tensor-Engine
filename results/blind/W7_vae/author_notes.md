# vae author notes (not shown to blind agents)

Frozen at 36fae2e31 (`engine/commit.txt`), exit=0. `engine/names.json` is the identity (torch names = engine names).

## Engine inputs

- `trace(build, example, None, {"x": "BF", "noise": "BF"}, axes={"width": (32, 64), "depth": (1, 2)},
  scale_bases={"batch": 8, "tokens": 8000})`, example x 8 x 16, noise 8 x 4 (training step shape).
- `derive_for(graph, ADAM)`; `parameterize(derivation, ADAM, training=TrainingScale.noise_dominated(
  duration_exponent=Fraction(-1, 2)))`: noise-dominated iso-horizon family (A ~ D^-1/2 at fixed sigma, A/sigma = 1/2
  at the base, Delta = Theta(1), the transferred end asserted), ADAM's default slow memory class for both betas,
  gamma_D = -1/2 (the matched horizon). Default assumptions, no geometry, no `free=`.
- Axis names: case `duration` = engine `tokens` (D; no positions, so tokens = examples); `batch` = B; `n` = width,
  `L` = depth. Both stacks (encoder.blocks, decoder.blocks) were found from the depth build as two stacks on one axis.
- The batch / duration factors are in `engine/table.txt` (the B / D powers in lr, eps, wd, 1-beta1, 1-beta2), so no
  separate schedule.txt. `engine/rules.json.error`: freeze.py calls `export_rules` without `training`, so the export
  refuses ("rules do not match the derivation and rendering options"); a pipeline gap, the table is the answer.
  (Without `scale_bases` it refused earlier with "base_sizes: missing axes ['batch', 'tokens']"; the table was
  identical.)

## Refusals (clean FrontendErrors)

1. `repro_forward_noise.py` (log `engine/repro_forward_noise.log`): noise drawn inside forward,
   `h + torch.randn_like(h)`. Last line: `tensor_engine.errors.FrontendError: unsupported op
   _VariableFunctionsClass.randn_like at randn_like: a hand-written random mask. Dropout traces as nn.Dropout, ...;
   write the mask with one of them`. Same for `torch.randn(shape)` (probe_explore2). Expected: a fresh Gaussian draw
   per step treated like a data input (it is one: the reparameterisation noise). The message's "random mask" framing
   is wrong for additive noise. Concession: noise is an explicit second input (layout BF), allowed by the brief.
2. `repro_exp_after_norm.py` (log `engine/repro_exp_after_norm.log`): `exp(Linear(LayerNorm(Linear(x))))`. Last line:
   `tensor_engine.errors.FrontendError: exp: exp: exp is Lipschitz and bounded only on a bounded input range, and the
   graph derives neither a bounded range nor a sub-Gaussian law at init for its input b.bias (e.g. exp of an exp, of a
   random linear map or gain of an unbounded input ...), so no rule reads it; bound the input first (e.g. through a tanh
   or a sigmoid)`. The faithful VAE (`exp(0.5 * logvar)`, `exp(logvar)` with logvar a linear head on the encoder's
   final LayerNorm) hits it. Expected a derivation: at init a LayerNorm output (gain 1, bias 0) has RMS exactly 1, so a
   fresh Gaussian linear map of it is exactly Gaussian (sub-Gaussian), yet `exp(Linear(x))` of raw data does trace
   (probe_explore2 `exp_of_linear_data`). Concession: soft clamp `logvar = LOGVAR_BOUND * tanh(raw / LOGVAR_BOUND)`,
   LOGVAR_BOUND = 5 (logvar clamping is common practice, e.g. a hard clamp in latent-diffusion VAEs; a hard
   `torch.clamp` has no activation rule). The reparameterisation and the KL keep their exact form on the bounded logvar.
3. `repro_batch_mean_loss.py` (log `engine/repro_batch_mean_loss.log`): forward returning the batch-mean loss.
   Last line: `tensor_engine.errors.FrontendError: mean: mean over the batch axis is not supported`. Concession:
   forward returns the per-example loss (B,), the training objective is its batch mean (same gradients). The frontend
   marks only the first returned tensor as a loss input (`self.g.loss(values[0].tensor)`); returning
   `(recon, mu, logvar)` traces but drops the KL term (only recon is a loss input: probe_explore2 `BoundedTuple`, whose
   table differs, e.g. encoder eps n^-3/2), so the per-example total loss is the faithful form.

No Python crashes.

## Knobs

None: `derivation.factors` is empty and every multiplier is 1. KL_WEIGHT, LOGVAR_BOUND, EXPANSION are fixed constants.

## Engine output worth a look

- `encoder.logvar.*` eps B^-1/2 (no width power) vs `encoder.mu.*` eps B^-1/2 n^-1/2, although both are identical
  4 x n heads on the same LayerNorm output feeding z and the KL. The difference comes from the KL: d/dlogvar of
  -1/2 (1 + logvar - exp(logvar)) = (exp(logvar) - 1)/2, which at init (logvar ~ n^-1/2) cancels to ~ logvar/2 =
  O(n^-1/2); the stated `correlated operands do not cancel` (pow_2, sub_2, sum_1, pow_1, mean) reads it as O(1). The
  mu head's KL gradient (mu) is read at its init size n^-1/2. Either the logvar eps reads a non-cancelling gradient
  that is in fact n^-1/2 at init, or (if eps is sized at the trained gradient, where logvar and mu both move Theta(1))
  mu's eps should be n^0 too. Asymmetric either way; worth checking against the blind answer.
- `lint.txt` `[unchecked] liveness`: "the graph does not execute at these sizes after 'sum_1': The size of tensor a
  (16) must match the size of tensor b (4)" — lint's liveness execution fails on this graph (two fixed feature dims,
  16 and 4); dead parameters not checked. Looks like a lint/executor bug, not a model issue (the trace's own
  graph-equals-model check passed).
- `gauge` lints: LayerNorm gain/bias vs the next weight rescaling symmetries (expected; no weight decay base given).
- Depth: fc2 init/lr carry L^-1 (wd L^+1), norm and fc1 eps carry L^-1, fc2 eps none; all as for a pre-norm MLP stack.
- Batch / duration: every parameter lr B^1/2 D^-1/2, eps B^-1/2, 1-beta1 = 1-beta2 = B/D, wd B^1/2 D^-1/2 (times the
  width/depth part, so lr * wd ~ B/D), uniform over parameters (the noise input and data give every parameter full
  exposure).
