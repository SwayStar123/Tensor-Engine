# W7 cases (author briefs)

Sizes are small: base width ~32, tiny images (8x8 .. 16x16), short sequences, few classes, batch 2-8.

- `unet` (AdamW; width, depth) and `unet_adafactor` (Adafactor; width, depth): a diffusion U-Net as in DDPM /
  improved-DDPM: sinusoidal timestep features -> 2-layer MLP time embedding; ResBlocks (GroupNorm -> SiLU -> 3x3
  conv, twice) with the time embedding injected per block as FiLM / AdaGN (scale and shift of the second
  GroupNorm); down / up sampling with skip concatenations; self-attention at the lowest resolution; GroupNorm ->
  SiLU -> zero-initialised output conv; MSE loss on the predicted noise. width = base channel count (group count
  fixed), depth = ResBlocks per resolution level.
- `dit` (AdamW; width, depth, heads) and `dit_ademamix` (AdEMAMix; width, depth, batch, duration): DiT: patchify,
  fixed sin-cos position embedding, timestep MLP embedding + class embedding table, blocks with adaLN-Zero (a
  zero-initialised linear from the conditioning vector gives each block its LayerNorm shifts / scales and the
  residual gates), final layer with adaLN and zero-initialised linear, MSE loss.
- `vit_ls` (Muon; width, depth) and `vit_ls_soap` (SOAP; width, depth): ViT classifier with LayerScale (a learnable
  per-channel vector, initialised to a small named constant, multiplying each residual branch; CaiT / DeiT-III),
  class token, learned position embedding, pre-LN blocks. Muon: state in case.md exactly which tensors take the
  orthogonalised update and what the others take, as the engine's descriptor has it.
- `convnext` (Lion; width, depth): ConvNeXt: 4x4 stride-4 (or 2x2 stride-2 at this size) conv stem + LayerNorm;
  stages of blocks (7x7 depthwise conv -> LayerNorm (channels-last) -> linear 4x -> GELU -> linear -> LayerScale
  -> residual add); LayerNorm + 2x2 stride-2 conv downsampling between stages with channel doubling; global
  average pool -> LayerNorm -> linear head. depth = blocks per stage.
- `resnet_bn` (SGD with momentum; width, depth, batch): a pre-activation-free classic ResNet (basic blocks: 3x3
  conv -> BatchNorm -> ReLU -> 3x3 conv -> BatchNorm, add, ReLU; 1x1 conv + BN shortcut at stride-2 stage
  transitions), BatchNorm in TRAINING mode (batch statistics), global average pool, linear head, cross-entropy.
  depth = blocks per stage.
- `mixer` (Shampoo; width, depth): MLP-Mixer: patch embedding, blocks of a token-mixing MLP (acting across patches,
  on the transposed tensor) and a channel-mixing MLP, each pre-LayerNorm on a residual branch; final LayerNorm,
  global average pool, linear head.
- `mamba2` (AdamW; width, depth): Mamba-2 blocks (SSD): in_proj to (z, x, B, C, dt); depthwise causal conv1d on
  (x, B, C) -> SiLU; dt = softplus(dt + dt_bias); per-head scalar A = -exp(A_log); the state-space-dual
  recurrence h_t = exp(dt_t A) h_{t-1} + dt_t B_t x_t, y_t = C_t^T h_t (in its recurrent or its quadratic
  masked-kernel form) + D skip; gate by SiLU(z); RMSNorm; out_proj; pre-norm residual blocks; a sequence task
  that is not a language model (e.g. regression or classification on continuous sequences).
- `vae` (Adam; width, batch, duration; depth too if the encoder / decoder have a residual stack): a VAE: encoder
  to (mu, logvar), reparameterised sample z = mu + exp(logvar / 2) * noise, decoder, loss = reconstruction MSE +
  KL (with a named KL weight).
- `gnn` (AdamW; width, depth): a message-passing network on a batch of small graphs with fixed node count and
  dense adjacency: node and edge feature encoders, L residual message-passing layers (message MLP on [h_i, h_j,
  e_ij], sum or mean aggregation over neighbours, update MLP, normalisation), global pooling, MLP readout,
  regression loss.
- `moe_ec` (AdamW; width, depth, experts; batch too if the engine derives it): a residual token model (ViT-style
  or MLP blocks, not a language model) whose MLPs are a sparse mixture of experts with EXPERT-CHOICE routing:
  the router scores every token for every expert and each expert takes its top-c tokens of the batch (fixed
  capacity c = tokens * k / experts), so every expert is fully used and a token may get 0, 1 or several experts.
