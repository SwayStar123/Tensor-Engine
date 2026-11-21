"""Per-case prompt text for P157: the scaling setup (matching the engine's trace axes exactly) and each optimizer's
precise description. An assigned optimizer's text has {assigned} / {rest} slots filled from the engine's per-parameter
assignment (`make_prompt.assignment`); ``<label>_name`` is the assigned update's name in that block."""

ADAMW = ("**AdamW** on every parameter: β1 = 0.9, β2 = 0.95, bias correction, and ε **added to √v̂, outside the square "
         "root**: U = m̂ / (√v̂ + ε), as `torch.optim.AdamW` does. Decoupled weight decay: every parameter has its own "
         "learning rate η and weight decay λ, W ← W − η·λ·W − η·U each step.")

MUON = ("**Muon** on {assigned} (the matrices whose two dimensions both grow with n). Nesterov momentum with "
        "β = 0.95: M ← β·M + G, D = G + β·M; then D is normalised as D / (‖D‖_F + ε) and orthogonalised by a fixed "
        "number of Newton–Schulz (quintic) iterations, O ≈ polar(D) (unit singular values); U = 0.2 · √max(fan_out, "
        "fan_in) · O (update-RMS matching to 0.2 at full rank). **AdamW** exactly as in Table 1 on every other "
        "parameter: {rest}. Every parameter has its own learning rate η and decoupled weight decay λ "
        "(W ← W − η·λ·W − η·U each step).")

OPTIMIZERS = {"ADAMW": ADAMW, "MUON": MUON, "MUON_name": "muon_rms"}

_LM = ("- **Training.** Next-token language modelling: the cross-entropy of `model(idx)` against the next token. A "
       "training step sees a batch of 8 sequences of 32 tokens.")

SETUPS = {
    "llama": {
        "file": "llama",
        "what": "Llama language model",
        "what_a": "a Llama-style decoder-only language model (pre-norm, GQA attention with QK-norm and RoPE, SwiGLU)",
        "axes": "n and L",
        "optimizers": (("ADAMW", None), ("MUON", None)),
        "setup": """- **Model.** `Llama(width=n, depth=L)`, defaults otherwise: `vocab=50304`, `head_dim=64`, `qk_norm=True`.
  Reference point: n = 256, L = 1.
- **Width n.** Grows: the model width, the number of query heads n/64, the number of key/value heads n/256 (heads / 4),
  the SwiGLU hidden width 11n/4. Fixed: head_dim, the vocabulary.
- **Depth L.** The number of blocks; each block has two residual branches (attention, SwiGLU), so the network has 2L
  residual branches.
- **Limit.** n → ∞ and L → ∞, independently or together. Batch size, sequence length, number of steps, vocabulary
  and the data are fixed.
""" + _LM,
    },
}
for _name, _label, _mixer in (("gdn", "Gated DeltaNet", "gdn"), ("kda", "Kimi Delta Attention", "kda")):
    _extra = ("  The KDA decay bottleneck `f_down` (64 × n) / `f_up` (n × 64) has a fixed rank 64."
              if _mixer == "kda" else "  The GDN decay projection `a_proj` has one output per head (n/64 × n).")
    SETUPS[_name] = {
        "file": "hybrid",
        "what": f"hybrid {_label} / attention language model",
        "what_a": (f"a hybrid Llama-style language model whose blocks cycle three {_label} token mixers and one GQA "
                   "attention mixer, each block followed by a SwiGLU feed-forward"),
        "axes": "n",
        "optimizers": (("ADAMW", None), ("MUON", None)),
        "setup": f"""- **Model.** `Llama(width=n, depth=4, mixers=("{_mixer}", "{_mixer}", "{_mixer}", "attention"))`, defaults
  otherwise: `vocab=50304`, `head_dim=64`, `qk_norm=True`. So `blocks.0`–`blocks.2` are {_label} blocks and `blocks.3`
  is an attention block. Reference point: n = 256.
- **Width n.** Grows: the model width; the number of heads n/64 in every mixer (attention and delta mixers); the
  attention's key/value heads n/256 (heads / 4); each delta mixer's inner width n (heads × 64), its gate `b_proj`
  (one output per head, n/64 × n) and its per-head short-convolution taps (n/64 × 64 × 4); the SwiGLU hidden width
  11n/4. Fixed: head_dim 64, the convolution length 4, the vocabulary.
{_extra}
- **Depth.** Fixed at 4 blocks (not a scaling axis).
- **Limit.** n → ∞. Depth, batch size, sequence length, number of steps, vocabulary and the data are fixed.
""" + _LM,
    }

# wave 2: the dense Llama under more optimizers / geometries
_DECAY = " Every parameter has its own learning rate η and decoupled weight decay λ (W ← W − η·λ·W − η·U each step)."
OPTIMIZERS |= {
    "LION": ("**Lion** on every parameter: c = β1·m + (1 − β1)·G, U = sign(c) entrywise, then m ← β2·m + (1 − β2)·G, "
             "with β1 = 0.9, β2 = 0.99 (no ε)." + _DECAY),
    "SGD": ("**SGD with heavy-ball momentum** on every parameter: M ← β·M + G with β = 0.9, U = M (no "
            "normalisation, no ε)." + _DECAY),
    "SHAMPOO": ("**Shampoo** (unblocked, no grafting) on every 2-D weight (every `nn.Linear` weight, `tok.weight` and "
                "`out.weight`), viewing each as its stored (rows × columns) matrix: L ← β2·L + (1 − β2)·G Gᵀ, "
                "R ← β2·R + (1 − β2)·Gᵀ G, M ← β1·M + (1 − β1)·G with β1 = 0.9, β2 = 0.95, all three bias-corrected "
                "(L̂, R̂, M̂); every 10 steps P_L = (L̂ + ε I)^(−1/4) and P_R = (R̂ + ε I)^(−1/4) (eigenvalues floored at "
                "ε); U = P_L · M̂ · P_R. So ε is added to the eigenvalues of the Gram statistics (squared-gradient "
                "units). **AdamW** (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε)) on the RMSNorm gains."
                + _DECAY),
    "ADAFACTOR": ("**Adafactor with momentum and update clipping** on every parameter, viewing each as its stored "
                  "(rows × columns) matrix (a vector as one row): M ← β1·M + (1 − β1)·G; with S = G² + ε entrywise "
                  "(ε1, added to the squared gradient), r ← β2·r + (1 − β2)·(row sums of S), "
                  "c ← β2·c + (1 − β2)·(column sums of S), V = r cᵀ / Σr; β1 = 0.9, β2 = 0.95, M and V "
                  "bias-corrected; Q = M̂ / √V̂, U = Q / max(1, RMS(Q)) (clipping threshold 1). No relative step "
                  "size: η is an absolute learning rate." + _DECAY),
    "SPHERE": ("**AdamW on the hypersphere (nGPT's weight geometry, on this pre-norm model)**. Every 2-D weight takes a "
               "raw AdamW step (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε), W ← W − η·U), then each of "
               "its vectors along the model width (length n) is rescaled back to the norm it had at init: the rows of "
               "`wq`, `wk`, `wv`, `w1`, `w3` and `out.weight` (each output unit's length-n input vector, each token's "
               "output vector), the columns of `wo` and `w2` (each length-n output vector), and the rows of "
               "`tok.weight` (each token's embedding). These weights have no weight decay (the fixed norms replace it). "
               "The RMSNorm gains take ordinary AdamW with decoupled weight decay (W ← W − η·λ·W − η·U). Every "
               "parameter has its own learning rate η (and the gains their own λ)."),
    "UNIT": ("**AdamW** exactly as in Table 1, in the **unit-scaling gauge** (u-μP style): every weight is stored "
             "with an order-one init (random matrices with unit-variance entries, the embedding N(0, 1), the RMSNorm "
             "gains 1), and every scale factor is a fixed forward multiplier μ on that parameter where it is used "
             "(y = μ·W x for a linear layer; μ·E[idx] for the embedding). For this table give σ (which should be "
             "order one for every weight), the multiplier μ of every parameter, and η, ε, λ in this gauge."),
}
SETUPS["llama-signsgd"] = {**SETUPS["llama"], "optimizers": (("LION", None), ("SGD", None)),
                           "eps": "- **ε**: irrelevant for both updates (neither has one); say so;\n"}
SETUPS["llama-precond"] = {
    **SETUPS["llama"], "optimizers": (("SHAMPOO", None), ("ADAFACTOR", None)),
    "eps": ("- **ε**: Shampoo's ε (added to the eigenvalues of L̂ and R̂) and, for the gains, Adam's ε (added to √v̂); "
            "Adafactor's ε1 (added to G²);\n")}
SETUPS["llama-geometry"] = {
    **SETUPS["llama"], "optimizers": (("SPHERE", None), ("UNIT", None)),
    "eps": "- **ε**: Adam's ε (added to √v̂);\n",
    "gauge": ("**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). In Table 1 use the gauge μ = 1 "
              "for every parameter unless you decide a multiplier is necessary, and say which gauge you used. In "
              "Table 2 use the unit-scaling gauge described there.\n")}

# wave 3: vision models under AdamW
_VISION = ("- **Training.** Supervised 10-class image classification: the cross-entropy of `model(x)` against the label. "
           "A training step sees a batch of 2 images ({hw}×{hw}, 3 channels).")
_BN = " BatchNorm runs in training mode (batch statistics)."
SETUPS["vit"] = {
    "file": "vit", "what": "Vision Transformer", "axes": "n and L", "optimizers": (("ADAMW", None),),
    "what_a": "a small Vision Transformer (pre-norm, LayerNorm with bias, GELU MLP, mean pooling)",
    "setup": """- **Model.** `ViT(width=n, n_layer=L)`, defaults otherwise: `head_dim=32`, `patch=4`, `image=32`, `channels=3`,
  `classes=10`, `mlp_ratio=4`. Reference point: n = 64, L = 1.
- **Width n.** Grows: the model width, the number of heads n/32, the MLP hidden width 4n. Fixed: head_dim, the 64
  patches (positions), the patch size, the input channels, the classes.
- **Depth L.** The number of blocks; each block has two residual branches (attention, MLP), so the network has 2L
  residual branches.
- **Limit.** n → ∞ and L → ∞, independently or together. Batch size, image size, number of steps and the data are
  fixed.
""" + _VISION.format(hw=32)}
SETUPS["resnet"] = {
    "file": "resnet", "what": "pre-activation ResNet", "axes": "n and L", "optimizers": (("ADAMW", None),),
    "what_a": "a small pre-activation ResNet (BatchNorm, ReLU, 3×3 convolutions at constant width)",
    "setup": """- **Model.** `ResNet(width=n, n_layer=L)`, defaults otherwise: `classes=10`, `channels=3`. Reference point:
  n = 16, L = 1.
- **Width n.** Grows: the channel count of the stem and of every block. Fixed: the 3×3 kernels, the 16×16 spatial grid
  after the pool, the input channels, the classes.
- **Depth L.** The number of residual blocks (one residual branch each).
- **Limit.** n → ∞ and L → ∞, independently or together. Batch size, image size, number of steps and the data are
  fixed.""" + _BN + "\n" + _VISION.format(hw=32)}
SETUPS["cnn"] = {
    "file": "cnn", "what": "convolutional classifier", "axes": "n", "optimizers": (("ADAMW", None),),
    "what_a": "a small two-layer convolutional classifier with BatchNorm",
    "setup": """- **Model.** `CNN(width=n)`, defaults otherwise: `classes=10`. Reference point: n = 32.
- **Width n.** Grows: the channels of the first convolution (n) and of the second (2n). Fixed: the 3×3 kernels, the
  8×8 spatial grid, the input channels, the classes.
- **Limit.** n → ∞. Batch size, image size, number of steps and the data are fixed.""" + _BN + "\n" +
    _VISION.format(hw=8)}
for _v in ("vit", "resnet", "cnn"):
    SETUPS[_v]["eps"] = "- **ε**: Adam's ε (added to √v̂);\n"

# wave 3: Kimi K3 under its own recipe (per-head / per-expert Muon with update-RMS matching, AdamW elsewhere)
OPTIMIZERS |= {
    "K3MUON": ("**Muon** on {assigned}. Nesterov momentum with β = 0.95: M ← β·M + G, D = G + β·M; then D is "
               "normalised as D / (‖D‖_F + ε) and orthogonalised by a fixed number of Newton–Schulz (quintic) "
               "iterations, O ≈ polar(D) (unit singular values); U = 0.2 · √max(fan_out, fan_in) · O. A 3-D "
               "parameter is a stack of independent matrices (one per head or per expert, the first index): each "
               "member matrix is normalised and orthogonalised on its own, and √max(fan_out, fan_in) is one member's "
               "shape. **AdamW** (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε), ε added to √v̂ outside "
               "the square root, as `torch.optim.AdamW`) on every other parameter: {rest}." + _DECAY),
    "K3MUON_name": "muon_rms",
}
SETUPS["kimi_k3"] = {
    "file": "kimi_k3", "what": "Kimi K3-style hybrid MoE language model", "axes": "n, L, E and G",
    "optimizers": (("K3MUON", None),),
    "what_a": ("a miniature Kimi K3-style language model (3 KDA + 1 gated-MLA layers per block, LatentMoE, Block "
               "Attention Residuals)"),
    "eps": ("- **ε**: Adam's ε (added to √v̂) for AdamW parameters; for Muon, the ε of its normalisation if you think "
            "it matters, else say \"irrelevant\";\n"),
    "setup": """- **Model.** `KimiK3(width=n, depth=L, experts=E, granularity=G)`, defaults otherwise: `vocab=256`,
  `kda_layers=3`. Reference point: n = 64, L = 1, E = 4, G = 1.
- **Width n.** Grows: the model width; the number of heads n/16 in every KDA and MLA layer (each KDA layer's inner
  width n, its gate `b_proj` n/16 × n, its per-head conv taps and `f_bias`/`A`); the MLA query latent n/2; the MoE
  latent n/2, each routed expert's hidden width n/(2G), each shared expert's hidden width n/2; the router input n.
  Fixed: HEAD_DIM 16, the KV latent rank 16, the decay rank 8, the convolution length 4, the vocabulary, the sequence.
- **Depth L.** The number of blocks. Each block has 4 layers (3 KDA, 1 gated MLA) of two sublayers each (mixer, MoE),
  so the network has 8L sublayers; every sublayer reads a softmax mix over the depth stack (L + 1 entries at most: the
  embedding and each finished block's sum) and the block's partial sum.
- **Experts E.** The routed experts number N = E·G, of which k = 2G are active per token. Growing E (G fixed) adds
  experts with k fixed, so each expert sees a fraction k/N = 2/E of the tokens.
- **Granularity G.** Splits every routed expert into G narrower ones: N = E·G experts, k = 2G active, each of hidden
  width n/(2G). The active routed width k · n/(2G) = n stays fixed along G.
- **Limit.** n, L, E, G → ∞, independently or together. Batch size, sequence length, number of steps, vocabulary and
  the data are fixed.
- **Training.** Next-token language modelling: the cross-entropy of `model(idx)` against the next token. A training
  step sees a batch of 2 sequences of 64 tokens. The `balance` buffers are a non-gradient load-balancing bias updated
  outside autograd; they change the expert selection only.""",
}


# waves 4+ (P170-P199) register their setups and optimizer texts from their own modules
import importlib as _importlib
from pathlib import Path as _Path
for _module in ("setups_prim", "setups_w4", "setups_w4b", "setups_w5", "setups_w6"):
    if (_Path(__file__).parent / f"{_module}.py").exists():
        _importlib.import_module(_module).register(SETUPS, OPTIMIZERS)
