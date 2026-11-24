## Case: variational autoencoder with residual MLP encoder and decoder

A Gaussian VAE on 16-dimensional continuous data. The encoder maps x (16 features) by a linear layer to the hidden
width, applies L pre-LayerNorm residual MLP blocks (h <- h + fc2(relu(fc1(LayerNorm(h)))), hidden size 2 x width), a
final LayerNorm, and two separate linear heads giving mu and a raw log-variance (4 latent dimensions each). The
log-variance is softly bounded, logvar = LOGVAR_BOUND * tanh(raw / LOGVAR_BOUND) with LOGVAR_BOUND = 5. The latent
sample is reparameterised, z = mu + exp(logvar / 2) * noise, where noise is a standard Gaussian draw (4 entries per
example) passed to the model as its second input. The decoder mirrors the encoder: a linear layer from the 4 latent
dimensions to the width, L residual blocks of the same form, a final LayerNorm and a linear readout to 16 features.
`forward(x, noise)` returns each example's loss, reconstruction MSE (mean over the 16 features) plus KL_WEIGHT (= 1)
times the KL divergence of N(mu, exp(logvar)) from N(0, I) (summed over the 4 latent dimensions); the training
objective is the mean of these per-example losses over the batch.

### Optimizer

Adam with decoupled weight decay (`torch.optim.AdamW`), one parameter group per parameter tensor, each with its own
`lr`, `eps`, `weight_decay` and `betas`. Per step, for each parameter P with minibatch gradient g:

    m <- beta1 m + (1 - beta1) g;   v <- beta2 v + (1 - beta2) g^2
    P <- P * (1 - lr * wd) - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

At the base sizes the betas are some fixed base values (e.g. (0.9, 0.999)); along batch size and training length each
group's 1 - beta1 and 1 - beta2 may be rescaled, and are coefficients of this case (`one_minus_beta1`,
`one_minus_beta2`). Along width and depth the betas stay at their base values.

### Axes

- `width` (n): the hidden size of encoder and decoder. Grows: the residual streams, every LayerNorm, the input layers'
  outputs, each block's fc1 / fc2 (hidden size 2n), the heads' and readout's input. Fixed: data dimension 16, latent
  dimension 4, the expansion factor 2.
- `depth` (L): the number of residual blocks in the encoder's stack and, equally, in the decoder's stack (both stacks
  have L blocks).
- `batch` (B): the number of examples per optimizer step.
- `duration` (D): the total number of training examples processed in the run (the run has D / B steps).
- Base sizes (where the user tunes): width 32, depth 1, batch 8, D = 8000 examples (1000 steps). Training step shape:
  x is 8 x 16 and noise is 8 x 4 (one fresh noise draw per example per step).

### Knobs

None. The source has no rescalable scalar: KL_WEIGHT, LOGVAR_BOUND, EXPANSION and the residual additions are fixed as
written; everything must be done through each parameter's init std, lr, eps, weight decay and betas. (INIT_STD is only
the base init; each parameter's init std is a coefficient.)

### Parameters

- `encoder.inp.weight`: n x 16; `encoder.inp.bias`: n.
- `encoder.blocks.*.norm.weight`, `encoder.blocks.*.norm.bias`: block LayerNorm gain and bias, n each.
- `encoder.blocks.*.fc1.weight`: 2n x n; `encoder.blocks.*.fc1.bias`: 2n.
- `encoder.blocks.*.fc2.weight`: n x 2n; `encoder.blocks.*.fc2.bias`: n.
- `encoder.norm.weight`, `encoder.norm.bias`: final encoder LayerNorm gain and bias, n each.
- `encoder.mu.weight`: 4 x n; `encoder.mu.bias`: 4.
- `encoder.logvar.weight`: 4 x n; `encoder.logvar.bias`: 4 (the raw log-variance head).
- `decoder.inp.weight`: n x 4; `decoder.inp.bias`: n.
- `decoder.blocks.*.norm.weight`, `decoder.blocks.*.norm.bias`: n each.
- `decoder.blocks.*.fc1.weight`: 2n x n; `decoder.blocks.*.fc1.bias`: 2n.
- `decoder.blocks.*.fc2.weight`: n x 2n; `decoder.blocks.*.fc2.bias`: n.
- `decoder.norm.weight`, `decoder.norm.bias`: final decoder LayerNorm gain and bias, n each.
- `decoder.out.weight`: 16 x n; `decoder.out.bias`: 16.

### Training regime

Take the following as given facts of the task:

- Each step averages the per-example losses of B independent examples; every parameter sees every example of the step.
  The quantity that grows with D is the number of examples processed; the data distribution, the noise law and the
  shape of the learning-rate schedule (as a function of the fraction of the run done) stay fixed.
- The base run and every transferred run are noise-dominated: the batch size stays below the critical batch size, i.e.
  per entry the minibatch gradient's noise dominates its mean. Quantitatively: the per-example gradient noise is
  fixed, the mean gradient scales as D^-1/2 (at each run's own D), and at the base point the ratio mean / per-example
  noise is 1/2; that the transferred run is on the same side is asserted, not checked.
- Transfer across B and D keeps the run's trajectory the same in normalised time (fraction of the run done): its
  deterministic drift and its diffusion both stay of fixed size, the optimizer's averaging memories and the weight
  decay act over a fixed fraction of the run, and the total distance each parameter travels over the run stays of
  fixed size.
- Adam's two averaging memories (beta1 and beta2) are both long: each is meant to span a fixed fraction of the run's
  steps, not a fixed number of steps or of examples.
- Training-length exponent, asserted: for each parameter, at fixed batch size, the tuned effective step (lr times the
  size of one normalised update, relative to the distance the parameter travels over the run) scales as D^-1/2.
