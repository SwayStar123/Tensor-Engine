## Case: ConvNeXt image classifier

A ConvNeXt as in the reference implementation, scaled down to 32 x 32 images: a 2 x 2 stride-2 convolution stem
followed by a LayerNorm over channels; three stages of ConvNeXt blocks at resolutions 16 x 16, 8 x 8 and 4 x 4 with
n, 2n and 4n channels; between consecutive stages a downsampling layer (LayerNorm over channels, then a 2 x 2
stride-2 convolution that doubles the channels); global average pooling over the spatial positions, a LayerNorm and
a linear classification head (10 classes, cross-entropy loss). Each block is

    h = depthwise 7 x 7 convolution of x (one filter per channel, padding 3, with bias)
    h = LayerNorm over channels of h (applied channels-last: permute to N x H x W x C)
    h = Linear(C -> 4C)(h);  h = GELU(h);  h = Linear(4C -> C)(h)
    h = gamma * h            (LayerScale: a learnable per-channel vector)
    x = x + h                (h permuted back to N x C x H x W; the residual add is unscaled)

There is no stochastic depth. All LayerNorms have a learnable gain and bias and eps 1e-6.

### Optimizer

Lion: the sign of an interpolated momentum. One parameter group per parameter tensor, each with its own **lr** and
**wd** (decoupled decay); betas are fixed at (beta1, beta2) = (0.9, 0.99). There is no eps. Weight decay is applied
before the step, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...;
m starts at zero. For every parameter (matrix, convolution kernel or vector), with gradient G:

    U = sign(beta1 m + (1 - beta1) G)                  (entrywise sign)
    m <- beta2 m + (1 - beta2) G

(no bias correction). Answer "n/a" for eps.

### Axes

- `width` (n): the base channel count. Grows: the channels of every stage (n, 2n, 4n), hence the stem's output
  channels, the depthwise kernels' channel count, the block MLPs (hidden 4n, 8n, 16n), the downsampling
  convolutions (n -> 2n, 2n -> 4n), every LayerNorm and LayerScale vector, and the head's input. Fixed: the number of
  stages (3), the input's 3 channels, the 7 x 7 depthwise kernel (each depthwise filter reads 49 inputs at any
  width), the 2 x 2 stem and downsampling kernels, the MLP ratio 4, the number of classes (10).
- `depth` (L): the number of blocks in each stage (all three stages have L blocks).
- Fixed along both axes: image size 32 x 32, batch size, number of training steps.
- Base sizes (where the user tunes): width 32, depth 1. Training step shape: a batch of 4 images (4 x 3 x 32 x 32),
  i.e. 4 x 16 x 16, 4 x 8 x 8 and 4 x 4 x 4 positions in the three stages.

### Knobs

None. Every scalar constant of the source (`LN_EPS`, the unscaled residual add, the mean pooling) keeps exactly the
value the source computes at every size. `INIT_STD` and `LAYER_SCALE_INIT` are only base inits: each parameter's
init scale (std, or the value of a constant-initialised vector), lr and weight decay may scale.

### Parameters

Blocks repeat as `stages.S.*` with S = 0, 1, 2 the stage (stage S has C = 2^S n channels; with depth L the blocks
are `stages.S.0` ... `stages.S.(L-1)`). Shapes are torch storage shapes.

- `downsample_layers.0.0.weight`: stem convolution, n x 3 x 2 x 2; `downsample_layers.0.0.bias`: n.
- `downsample_layers.0.1.weight`, `downsample_layers.0.1.bias`: stem LayerNorm gain and bias, n each.
- `downsample_layers.S.0.weight`, `downsample_layers.S.0.bias` (S = 1, 2): LayerNorm gain and bias before the
  downsampling convolution, 2^(S-1) n each.
- `downsample_layers.S.1.weight` (S = 1, 2): downsampling convolution, 2^S n x 2^(S-1) n x 2 x 2;
  `downsample_layers.S.1.bias`: 2^S n.
- `stages.S.*.dwconv.weight`: depthwise convolution kernel, C x 1 x 7 x 7; `stages.S.*.dwconv.bias`: C.
- `stages.S.*.norm.weight`, `stages.S.*.norm.bias`: block LayerNorm gain and bias, C each.
- `stages.S.*.pwconv1.weight`: MLP input linear, 4C x C; `stages.S.*.pwconv1.bias`: 4C.
- `stages.S.*.pwconv2.weight`: MLP output linear, C x 4C; `stages.S.*.pwconv2.bias`: C.
- `stages.S.*.gamma`: LayerScale vector, C, every entry initialised to `LAYER_SCALE_INIT`.
- `norm.weight`, `norm.bias`: final LayerNorm gain and bias, 4n each.
- `head.weight`: classification head, 10 x 4n; `head.bias`: 10.
