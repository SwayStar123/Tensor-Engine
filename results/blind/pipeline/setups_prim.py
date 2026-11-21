"""Prompt text for the primitive probes (P170-P179, cases_prim.py): one setup per probe group, every probe of the group
in one prompt (one table per probe and optimizer), under AdamW (Table 1) and SGD (Table 2)."""

EPS = "- **ε**: Adam's ε (added to √v̂) in Table 1; irrelevant in Table 2 (SGD has none);\n"
PROBES = ("- **Models.** {count} independent networks, {names}; answer for each one separately (its own table per "
          "optimizer, parameters named as in its `named_parameters()`). Reference point: n = {base}.\n")
INIT = ("- **Init.** PyTorch's defaults unless the source sets one: `nn.Embedding` N(0, 1); `nn.Linear` and convolution "
        "weights and biases uniform on ±1/√fan_in.\n")
LIMIT = ("- **Limit.** n → ∞. Batch size, sequence length (16), number of steps, vocabulary (256) and the data are "
         "fixed.\n")
LM = ("- **Training.** Next-token language modelling over the 256-token vocabulary: the cross-entropy of the logits "
      "`model(idx)` (shape (8, 16, 256)) against the next token at every position. A training step sees a batch of 8 "
      "sequences of 16 tokens.")
TOKEN_FIXED = "the vocabulary 256, the 16 positions"


def _setup(names, base, body, limit=LIMIT, training=LM):
    listed = ", ".join(f"`{name}(width=n{', depth=L' if 'L' in base else ''})`" for name in names)
    return PROBES.format(count=("Two", "Three", "Four")[len(names) - 2], names=listed, base=base) + body + INIT + \
        limit + training


SETUPS = {
    "linear": {
        "what": "set of linear-layer probe networks",
        "what_a": "two small probe networks, each isolating a linear layer (plain and biased; block-diagonal grouped)",
        "setup": _setup(("ProbeLinear", "ProbeGrouped"), "256", f"""- **Width n.** Grows: the width n of `tok`, `a`, `b` and of
  the input of `out`; in `ProbeGrouped` the size n/4 of each of the 4 blocks of `mid` (its weight is (n, n/4, 1): 4
  independent (n/4 × n/4) blocks, fan-in n/4). Fixed: {TOKEN_FIXED}, the 4 blocks.
"""),
    },
    "affine": {
        "what": "set of elementwise-affine probe networks",
        "what_a": "three small probe networks, each isolating an elementwise affine map (a learned gain, a fixed "
                  "multiplier, a fixed offset)",
        "setup": _setup(("ProbeGain", "ProbeScale", "ProbeOffset"), "256", f"""- **Width n.** Grows: the width n of
  `tok`, `a`, `b`, the input of `out` and the gain vector `gain` (length n, init 1). Fixed: {TOKEN_FIXED}. In
  `ProbeScale` the multiplier `scale` = (256 / n)^(1/2) is a fixed number (not trained) that scales as n^(-1/2) and
  equals 1 at the reference point; in `ProbeOffset` the added constant 1 is fixed.
"""),
    },
    "norm": {
        "what": "set of normalisation probe networks",
        "what_a": "four small probe networks, each isolating a normalisation (RMSNorm, LayerNorm, a per-head RMSNorm) "
                  "or a fixed mean over heads",
        "setup": _setup(("ProbeRMSNorm", "ProbeLayerNorm", "ProbeHeadNorm", "ProbeFeatureMean"), "256", f"""- **Width n.**
  Grows: the width n of `tok`, `a`, the input of `out`, the output of `b` (and its input, except in
  `ProbeFeatureMean`); the length n of the RMSNorm / LayerNorm gain (init 1) and LayerNorm bias (init 0); the number
  n/32 of heads in `ProbeHeadNorm` and `ProbeFeatureMean`. Fixed: {TOKEN_FIXED}, the 32 channels per head, the
  per-head norm's gain (length 32, init 1, shared by every head), the 32 inputs of `b` in `ProbeFeatureMean` (its
  weight is n × 32). The norms' ε: PyTorch's defaults (RMSNorm: float32 machine ε added to the mean square; LayerNorm:
  1e-5 added to the variance), fixed.
"""),
    },
    "elementwise": {
        "what": "set of elementwise-operation probe networks",
        "what_a": "four small probe networks, each isolating an elementwise operation (activations, a gated product, a "
                  "sum, a learned interpolation)",
        "setup": _setup(("ProbeAct", "ProbeMul", "ProbeAdd", "ProbeLerp"), "256", f"""- **Width n.** Grows: the width n
  of `tok`, of every hidden layer (all n × n) and of the input of `out`. `ProbeLerp`'s weight `w` is one learned
  scalar (init 1/2). Fixed: {TOKEN_FIXED}. GELU is the exact (erf) GELU.
"""),
    },
    "combine": {
        "what": "set of activation-combining probe networks",
        "what_a": "four small probe networks, each isolating an operation that combines activations (concatenation, "
                  "dropout, a stopped gradient, a gated mixture of candidates)",
        "setup": _setup(("ProbeConcat", "ProbeDropout", "ProbeDetach", "ProbeMix"), "256", f"""- **Width n.** Grows: the
  width n of `tok`, `b`, the input of `out` and every hidden layer; the n/2 outputs each of `ProbeConcat`'s `a` and
  `c`; the 4n outputs of `ProbeMix`'s `v` (4 candidate vectors of n). Fixed: {TOKEN_FIXED}, the 4 candidates (the 4
  outputs of `ProbeMix`'s `g`), the dropout rate 0.1.
- **Dropout.** `ProbeDropout` trains in training mode: every step draws a fresh independent mask per entry, keeping
  each entry with probability 0.9 and scaling the kept entries by 1/0.9.
- **Stopped gradient.** In `ProbeDetach`, `c` reads `a`'s output with its gradient stopped, so `a` and `tok` are
  trained only through `b`.
"""),
    },
    "attention": {
        "what": "set of attention probe networks",
        "what_a": "three small probe networks, each isolating the attention core (written-out scores, softmax and "
                  "weighted sum; fused causal attention; fused sliding-window attention)",
        "setup": _setup(("ProbeAttention", "ProbeCausal", "ProbeWindow"), "256", f"""- **Width n.** Grows: the width n of
  `tok`, `q`, `k`, `v`, `o` (all n × n) and of the input of `out`; the number of heads n/32. Fixed: {TOKEN_FIXED},
  the head dimension 32, the score scale 1/√32, the window of 4 keys in `ProbeWindow`.
- **Masks.** `ProbeAttention` has no mask (every position attends to all 16 positions); `ProbeCausal` is causal (query
  t sees keys s ≤ t); `ProbeWindow` lets query t see the keys max(0, t − 3) .. t.
"""),
    },
    "scores": {
        "what": "set of attention-score probe networks",
        "what_a": "three small probe networks, each isolating an attention-score operation (a learned relative-position "
                  "score bias, an attention sink, rotary position embedding)",
        "setup": _setup(("ProbeScoreBias", "ProbeSink", "ProbeRope"), "256", f"""- **Width n.** Grows: the width n of
  `tok`, `q`, `k`, `v`, `o` (all n × n) and of the input of `out`; the number of heads n/32, so also the columns of
  `ProbeScoreBias`'s table `rel.weight` (8 buckets × n/32 heads, init N(0, 1)) and the length of `ProbeSink`'s
  `sink` (n/32, init 0). Fixed: {TOKEN_FIXED}, the head dimension 32, the score scale 1/√32, the 8 buckets, the RoPE
  base 10000 and its 16 frequencies per head.
- **Masks.** `ProbeScoreBias` has no mask (every position attends to all 16 positions); `ProbeSink` and `ProbeRope` are
  causal (query t sees keys s ≤ t).
"""),
    },
    "sequence": {
        "what": "set of sequence-mixer probe networks",
        "what_a": "three small probe networks, each isolating a causal sequence mixer (a prefix sum, a short causal "
                  "convolution, a delta-rule recurrence)",
        "setup": _setup(("ProbeScan", "ProbeShortConv", "ProbeDelta"), "256", f"""- **Width n.** Grows: the width n of
  `tok`, `a`, `b`, `q`, `k`, `v`, `o` and of the input of `out`; the channels n of `ProbeShortConv`'s `taps` (n × 4,
  init N(0, 1/4)); the number of heads n/32 in `ProbeDelta`, so also the outputs of `beta` (n/32 × n). Fixed:
  {TOKEN_FIXED} (the prefix sum and the recurrence run over 16 positions from a zero state), the 4 taps, the head
  dimension 32 of the delta rule's keys, queries and values (its state is 32 × 32 per head).
"""),
    },
    "pooling": {
        "what": "set of position-pooling probe networks",
        "what_a": "two small probe networks, each isolating a reduction over positions (a mean over the sequence; "
                  "learned softmax pooling over blocks of positions)",
        "setup": _setup(("ProbePositionMean", "ProbePool"), "256", f"""- **Width n.** Grows: the width n of `tok`, `a`,
  `v`, `z`, `b` and of the input of `out`; the n columns of `ProbePool`'s positional bias `pos_bias` (4 × n, init 0).
  Fixed: {TOKEN_FIXED}, the 4 positions per pooled block (so 4 blocks).
""", training=("- **Training.** A batch of 8 sequences of 16 tokens per step, cross-entropy over the 256-token "
               "vocabulary. `ProbePositionMean` gives one row of logits per sequence (shape (8, 256)), trained "
               "against one target token per sequence; `ProbePool` gives one row per block of 4 positions (shape "
               "(8, 4, 256)), trained against one target token per block.")),
    },
    "routing": {
        "what": "set of routing probe networks",
        "what_a": "two small probe networks, each isolating routing or a softmax over features (a top-2 mixture of 4 "
                  "experts; a softmax within fixed-size groups of channels)",
        "setup": _setup(("ProbeMoE", "ProbeGroupSoftmax"), "256", f"""- **Width n.** Grows: the width n of `tok`, `a`,
  `b`, of the input of `out` and of the router's input (`router` is 4 × n); each expert's matrices `w_up[e]` and
  `w_down[e]` (n × n each, init N(0, 1/n)); the number n/8 of softmax groups in `ProbeGroupSoftmax`. Fixed:
  {TOKEN_FIXED}, the 4 experts and the 2 kept per position (so each expert serves about half of the positions), the
  8 entries per softmax group.
- **Routing.** The choice of the 2 experts is a hard top-2 of the router probabilities: no gradient flows through the
  choice itself; it flows through the 2 kept probabilities (after renormalisation) and the kept experts' outputs.
"""),
    },
    "streams": {
        "what": "set of residual-stream probe networks",
        "what_a": "three small probe networks, each isolating how a stack of blocks reads and writes a residual stream "
                  "(a plain residual stream, 4 hyper-connected stream copies mixed by a Sinkhorn matrix, a learned "
                  "softmax read over the list of block outputs)",
        "axes": "n and L",
        "setup": _setup(("ProbeResidual", "ProbeHyper", "ProbeDepthRead"), "256, L = 1", f"""- **Width n.** Grows: the
  width n of `tok`, of every block's `mlp.a` and `mlp.b` (n × n), of the input of `out` and of every depth-read query
  (`query`, length n, init 0); the 4n inputs of `ProbeHyper`'s `read`, `write`, `mixing` and `collapse` (their
  outputs 4, 4, 16 and 4 are fixed). Fixed: {TOKEN_FIXED}, the 4 stream copies, the 20 Sinkhorn iterations and their
  ε 1e-6, the RMS-normalisation ε (PyTorch's default for `F.rms_norm`; 1e-12 in the depth read).
- **Depth L.** The number of blocks in `blocks`; each block has one branch (its MLP), so the network has L branches.
  In `ProbeDepthRead` block l reads a mixture of l + 1 entries (the embedding and the l earlier blocks' outputs) and
  the output layer one of L + 1; with the queries at 0 at init every mixture is uniform.
""", limit=("- **Limit.** n → ∞ and L → ∞, independently or together. Batch size, sequence length (16), number of "
            "steps, vocabulary (256) and the data are fixed.\n")),
    },
    "vision": {
        "what": "set of spatial-operation probe networks",
        "what_a": "three small convolutional probe networks, each isolating a spatial operation (2×2 max pooling, "
                  "nearest-neighbour upsampling, patch extraction)",
        "setup": _setup(("ProbeMaxPool", "ProbeUpsample", "ProbeUnfold"), "32", """- **Width n.** Grows: the channels n
  of `stem`, `a` and `b` (3×3 kernels; `stem` is 3 → n, `a` and `b` n → n), the 4n inputs of `ProbeUnfold`'s `b`
  (n × 4n), the input of the head. Fixed: the 3 input channels, the 3×3 kernels, the 8×8 grid (4×4 after the pool,
  16×16 after the upsampling, 16 patches of 2×2 positions), the 10 classes.
""", limit="- **Limit.** n → ∞. Batch size, image size, number of steps and the data are fixed.\n",
            training=("- **Training.** Supervised 10-class image classification: the cross-entropy of `model(x)` "
                      "against the label. A training step sees a batch of 2 images (8×8, 3 channels).")),
    },
}
TENSORS = """
**Table T (per network, Table 1's AdamW rules).** For every tensor marked `# [tN]` in the source (a line may mark
several), give the exponents of {axes} of: (a) its typical entry RMS at init; (b) the typical entry RMS of the loss
gradient ∂ℓ/∂t at init (ℓ the training loss below); (c) the typical entry RMS of its change per training step during
training (from the first steps on) under your Table 1 rules. Name each row by its tag and the expression it marks.
"""
for _group, _setup_text in SETUPS.items():
    _setup_text.update(file=f"prim_{_group}", optimizers=(("ADAMW", None), ("SGD", None)), eps=EPS)
    _setup_text["extra"] = TENSORS.format(axes="n and L" if _group == "streams" else "n")
    _setup_text.setdefault("axes", "n")


def register(setups, optimizers):
    """Add the groups' setups (the optimizer texts ADAMW and SGD are setups.py's)."""
    if not {"ADAMW", "SGD"} <= set(optimizers):
        raise KeyError("setups.py's ADAMW and SGD texts are required")
    setups.update(SETUPS)
