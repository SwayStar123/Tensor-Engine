## Case: classic ResNet with training-mode BatchNorm (basic blocks), SGD with momentum

An image classifier in the classic (post-activation) ResNet style. A 3x3 stem convolution (3 -> n channels) is
followed by BatchNorm and ReLU, then three stages at n, 2n and 4n channels. Every residual block is a basic block:
3x3 conv -> BatchNorm -> ReLU -> 3x3 conv -> BatchNorm, added to the block's input (the identity, or at a
transition a 1x1 conv -> BatchNorm shortcut), then ReLU after the add. Stage 1 runs at stride 1 and n channels. Stages
2 and 3 each start with one transition block (its first conv and its 1x1 shortcut conv have stride 2 and double the
channels) followed by the stage's identical blocks. After the last stage: global average pool over the spatial
positions, then a linear head to 10 classes, cross-entropy loss. All convolutions are bias-free. Every BatchNorm is
in training mode: it normalises each channel with the mean and (biased) variance over all images and spatial
positions of the current batch (eps 1e-5), then applies its per-channel gain and shift. Running statistics are not
used in training.

Initialisation (as written in the source): convolutions normal with std sqrt(2 / (out_channels x k x k)); BatchNorm
gains 1 and shifts 0; the linear head's weight and bias uniform on +-1/sqrt(in_features).

### Optimizer

SGD with heavy-ball momentum, one parameter group per parameter tensor, each with its own `lr`, `momentum` (mu) and
`weight_decay` (wd). Per step, for each parameter P with minibatch gradient g (the mean over the batch's images):

    P   <- P * (1 - lr * wd)          (weight decay applied directly to the weight, before the step)
    buf <- mu * buf + g               (buf starts at 0; no dampening, no Nesterov)
    P   <- P - lr * buf

Weight decay does not enter the gradient or the momentum buffer: each step shrinks the weight by the factor
(1 - lr * wd), so lr * wd is the per-step relative shrink. There is no eps and no second moment.

### Axes

- `width` (n): the base channel count. Stage channels are n, 2n, 4n; the stem outputs n channels; the head reads 4n
  features. Fixed: 3 input channels, 10 classes, kernel sizes (3x3, 1x1 shortcuts), strides.
- `depth` (L): the number of identical (non-transition) basic blocks in each of the three stages. The stem, the two
  transition blocks and the head do not repeat. (Stage 1 thus has L blocks; stages 2 and 3 have 1 + L.)
- `batch` (B): the number of images per training step. BatchNorm's statistics are taken over the whole step's batch,
  so they are computed over B images (B x 64, B x 16 and B x 4 positions in the three stages).
- Fixed: image size 8 x 8 (stage resolutions 8 x 8, 4 x 4, 2 x 2), the dataset and the total number of training images
  processed over the run (see the training regime).
- Base sizes (where the user tunes): width 32, depth 1, batch 4. Training step shape: 4 x 3 x 8 x 8.

### Knobs

None. The source has no rescalable scalar constant: residual branches are added unscaled, and everything must be done
through each parameter's init scale, lr, wd and momentum.

### Parameters

- `conv1.weight`: stem conv, n x 3 x 3 x 3. `bn1.weight`, `bn1.bias`: stem BatchNorm gain and shift, n each.
- `stages.0.*.conv1.weight`, `stages.0.*.conv2.weight`: stage-1 block convs, n x n x 3 x 3 each;
  `stages.0.*.bn1.weight`, `stages.0.*.bn1.bias`, `stages.0.*.bn2.weight`, `stages.0.*.bn2.bias`: their BatchNorms,
  n each (`bn2` is the BatchNorm closing the residual branch).
- `transitions.0.conv1.weight`: 2n x n x 3 x 3 (stride 2); `transitions.0.conv2.weight`: 2n x 2n x 3 x 3;
  `transitions.0.bn1.*`, `transitions.0.bn2.*`: 2n each; `transitions.0.shortcut.0.weight`: 1x1 shortcut conv,
  2n x n x 1 x 1 (stride 2); `transitions.0.shortcut.1.weight`, `transitions.0.shortcut.1.bias`: its BatchNorm, 2n
  each.
- `stages.1.*.conv1.weight`, `stages.1.*.conv2.weight`: 2n x 2n x 3 x 3; `stages.1.*.bn1.*`, `stages.1.*.bn2.*`: 2n
  each.
- `transitions.1.*`: as `transitions.0.*` with n -> 2n, 2n -> 4n (convs 4n x 2n x 3 x 3, 4n x 4n x 3 x 3, shortcut
  4n x 2n x 1 x 1; BatchNorms 4n).
- `stages.2.*.conv1.weight`, `stages.2.*.conv2.weight`: 4n x 4n x 3 x 3; `stages.2.*.bn1.*`, `stages.2.*.bn2.*`: 4n
  each.
- `fc.weight`: head, 10 x 4n; `fc.bias`: 10.

### Training regime

- As the batch size B moves, the total number of training images processed over the run (epochs x dataset size) is
  held fixed, so the number of steps is proportional to 1 / B. The same dataset and loss are used at every batch
  size.
- Given facts of the task (not to be derived): at the base batch and at every batch size considered, training is
  noise-dominated: B stays below the critical batch size, the minibatch gradient's noise dominating its mean. The
  distance each parameter travels over the run is independent of B and of the run length. The run's mean gradient
  shrinks as (training length)^(-1/2) against a fixed per-example gradient noise, the two being of the same order at
  the base. Were the training length changed at a fixed batch size (it is not here), the transferred lr would carry a
  factor (training length)^(-1/2) relative to the noise-matched horizon.
- BatchNorm's coupling of the batch's examples is treated at leading order in B: the step's gradient is read as the
  mean of B per-example gradients, ignoring O(1/B) cross-example effects of the shared statistics.
- Coefficients along the batch axis: each parameter's `lr`, `wd` and `1 - momentum` (1 - mu) may depend on B.
