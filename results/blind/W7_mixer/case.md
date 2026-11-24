## Case: MLP-Mixer image classifier

A strided convolution embeds 2 x 2 patches of an 8 x 8 RGB image (16 patches, each a width-n vector). Then L Mixer
blocks, each two pre-LayerNorm residual branches: first a token-mixing MLP that acts across the 16 patches (the
normalised (batch, patches, n) tensor is transposed to (batch, n, patches), a two-layer GELU MLP 16 -> n/2 -> 16 is
applied to each channel's 16-vector with weights shared over channels, and the result is transposed back), then a
channel-mixing MLP acting on each patch's n-vector (n -> 4n -> n, GELU). A final LayerNorm, a mean over the 16
patches, and a linear head to 10 classes, trained with cross-entropy. The source follows below this description.

### Optimizer

Shampoo with inverse fourth roots. Per parameter group the hyperparameters are **lr**, **eps** and **wd**; betas are
fixed at (beta1, beta2) = (0.9, 0.99) and the inverse roots are recomputed every 10 steps (fixed). Weight decay is
decoupled and applied before the step, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U below. Step
t = 1, 2, ...; all states start at zero.

For a matrix parameter with gradient G in its torch storage layout as rows x cols (the stem's n x 3 x 2 x 2 kernel is
taken as an n x 12 matrix):

    L <- beta2 L + (1 - beta2) G G^T                  (rows x rows)
    R <- beta2 R + (1 - beta2) G^T G                  (cols x cols)
    m <- beta1 m + (1 - beta1) G
    if (t - 1) % 10 == 0:
        P_L <- (L / (1 - beta2^t) + eps I)^(-1/4)     (by eigendecomposition; eigenvalues clamped below at eps)
        P_R <- (R / (1 - beta2^t) + eps I)^(-1/4)
    U = P_L (m / (1 - beta1^t)) P_R

So eps is added to the eigenvalues of the two Gram statistics (squared-singular-value units of G). For a vector
parameter (biases, LayerNorm gains and biases) the update is Adam's: `m <- beta1 m + (1 - beta1) g`,
`v <- beta2 v + (1 - beta2) g^2`, `U = (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)`.

**Given premises on the gradient (facts of this task, not something to derive).** For every matrix parameter with
fans f_in and f_out:

- Rank: each step's gradient is a sum of one outer-product term per use of the matrix in the step (per image and
  patch for the stem and the channel MLP; per image and channel for the token MLP, whose "rows" are the n channels;
  per image for the head), so its rank is r = min(uses per step, f_in, f_out), and its inputs and backward signals
  span those r directions.
- Flat spectrum: the gradient's r nonzero singular values are comparable (its Frobenius norm is spread evenly over
  them); eps is to be sized against such a typical singular value.
- Diagonal in the eigenbases: within the statistics' memory (about 1 / (1 - beta2) steps) and the 10-step refresh
  window, the gradient stays diagonal in the eigenbases of L and R to within eps (signal-dominated), so the update
  acts on the gradient's own singular directions.

### Axes

- **width** n: the channel count. Grows: the stem's output channels, every LayerNorm, the channel MLP (n -> 4n -> n)
  and the token MLP's hidden size n/2 (its input and output size, the 16 patches, stays fixed), the head's input.
- **depth** L: the number of Mixer blocks.
- Fixed along both: image 8 x 8 x 3, patch 2 (16 patches), 10 classes, batch size. Base sizes (where the user
  tunes): width 32, depth 1. Training step shape: a batch of 2 images (2 x 3 x 8 x 8), i.e. 32 patch rows for the
  channel MLP and 2n channel rows for the token MLP per step.

### Knobs

None. The residual branches are added unscaled and there is no other rescalable scalar in the source; everything must
be done through init std, lr, eps and wd.

### Parameters

Blocks repeat as `blocks.*`. Shapes are torch storage shapes.

- `stem.weight`: patch-embedding convolution kernel, n x 3 x 2 x 2; `stem.bias`: n.
- `blocks.*.norm1.weight`, `blocks.*.norm1.bias`: LayerNorm before token mixing, n each.
- `blocks.*.token_mixing.fc1.weight`: token MLP first layer, n/2 x 16; `blocks.*.token_mixing.fc1.bias`: n/2.
- `blocks.*.token_mixing.fc2.weight`: token MLP second layer, 16 x n/2; `blocks.*.token_mixing.fc2.bias`: 16.
- `blocks.*.norm2.weight`, `blocks.*.norm2.bias`: LayerNorm before channel mixing, n each.
- `blocks.*.channel_mixing.fc1.weight`: 4n x n; `blocks.*.channel_mixing.fc1.bias`: 4n.
- `blocks.*.channel_mixing.fc2.weight`: n x 4n; `blocks.*.channel_mixing.fc2.bias`: n.
- `pre_head_norm.weight`, `pre_head_norm.bias`: final LayerNorm, n each.
- `head.weight`: classification head, 10 x n; `head.bias`: 10.
