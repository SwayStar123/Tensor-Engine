"""Prompt text for the wave-4 B cases (cases_w4b.py): each optimizer as its object executes it, in neutral words."""
from setups import _DECAY, _LM

_ADAMW_REST = ("**AdamW** (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε), ε added to √v̂ outside the square "
               "root, as `torch.optim.AdamW`) on every other parameter: {rest}.")
_MATRICES = ("every 2-D weight (every `nn.Linear` weight, `tok.weight` and `out.weight`)")
_GAINS_ADAMW = (" **AdamW** (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε)) on the RMSNorm gains.")
_SOAP_STEP = (
    f"**SOAP** on {_MATRICES}, viewing each as its stored (rows × columns) matrix G: L ← β2·L + (1 − β2)·G Gᵀ, "
    "R ← β2·R + (1 − β2)·Gᵀ G; at step 1 and every 10 steps after, Q_L and Q_R are refreshed to the eigenvectors of "
    "L + ε I and R + ε I (adding ε I moves no eigenvector); M ← β1·M + (1 − β1)·G (bias-corrected M̂); the rotated "
    "gradient G' = Q_Lᵀ G Q_R updates an entrywise second moment V ← β2·V + (1 − β2)·G'² (bias-corrected V̂; V is "
    "kept in the coordinates it was accumulated in, not rotated when the bases are refreshed); "
    "U = Q_L · [(Q_Lᵀ M̂ Q_R) / (√V̂ + ε)] · Q_Rᵀ (Adam in the rotated basis, rotated back). β1 = 0.9, β2 = 0.95."
    + _GAINS_ADAMW + _DECAY)
_SOAP_EPS = ("- **ε**: SOAP's ε (added to √V̂ in the rotated basis) and, for the gains, Adam's ε (added to √v̂);\n")
_ONE_TOKEN = ("- **Training.** Next-token language modelling: the cross-entropy of `model(idx)` against the next "
              "token. A training step sees **one sequence of one token** (`idx` of shape (1, 1)), so each weight's "
              "gradient in a step is a single outer product (rank one).")
_ADAFACTOR_EPS = "- **ε**: Adafactor's ε1 (added to G² before the second moment is formed);\n"
_MUON_STEP = ("Nesterov momentum with β = 0.95: M ← β·M + G, N = G + β·M; then N is normalised as N / (‖N‖_F + ε) and "
              "orthogonalised by a fixed number of Newton–Schulz (quintic) iterations, O ≈ polar(N) (unit singular "
              "values)")
_SPHERE_TENSORS = ("the rows of `wq`, `wk`, `wv`, `w1`, `w3` and `out.weight` (each output unit's length-n input "
                   "vector, each token's output vector), the columns of `wo` and `w2` (each length-n output vector), "
                   "and the rows of `tok.weight` (each token's embedding)")
_HIDDEN = ("`blocks.*.mixer.wq.weight`, `blocks.*.mixer.wk.weight`, `blocks.*.mixer.wv.weight`, "
           "`blocks.*.mixer.wo.weight`, `blocks.*.mlp.w1.weight`, `blocks.*.mlp.w3.weight`, `blocks.*.mlp.w2.weight`")
_SLOW = ("β1 and β2 are slow memories: each moving average is set to span a fixed fraction of the run, so its "
         "length in steps is proportional to the number of steps S")

OPTIMIZERS = {
    "SOAP": _SOAP_STEP,
    "SOAP_HALF": (
        _SOAP_STEP + " **Given property of the gradient statistics (an input, not to be worked out):** each "
        "step's gradient is rank one, but L and R accumulate many steps, so in their eigenbases a step's rotated "
        "gradient Q_Lᵀ G Q_R is not concentrated: its Frobenius norm is spread evenly over about fan_out^(1/2) "
        "rotated coordinates on the left times fan_in^(1/2) rotated coordinates on the right (fan_out^(1/2)·"
        "fan_in^(1/2) entries of comparable size), the other entries negligible; the same holds for the rotated "
        "momentum."),
    "SOAP_OWN": (
        _SOAP_STEP + " **Given property of the gradient statistics (an input, not to be worked out):** in the "
        "eigenbases of L and R each step's rotated gradient Q_Lᵀ G Q_R is concentrated on a single rotated coordinate "
        "on each side (one entry carries its Frobenius norm), as when L and R are dominated by the current gradient's "
        "own singular vectors; the same holds for the rotated momentum."),
    "AF_ENTRY": (
        "**Adafactor with an unfactored second moment, momentum and update clipping** on every parameter: "
        "M ← β1·M + (1 − β1)·G; V ← β2·V + (1 − β2)·(G² + ε1) entrywise (ε1 added to the squared gradient, one V "
        "per entry, no factoring); β1 = 0.9, β2 = 0.95, M and V bias-corrected; Q = M̂ / √V̂, U = Q / max(1, RMS(Q)) "
        "(RMS over all entries of the tensor; clipping threshold 1). No relative step size: η is an absolute "
        "learning rate." + _DECAY),
    "AF_NOCLIP": (
        "**Adafactor with a factored second moment and momentum, without update clipping** on every parameter, "
        "viewing each as its stored (rows × columns) matrix (a vector as one row): M ← β1·M + (1 − β1)·G; with "
        "S = G² + ε1 entrywise (ε1 added to the squared gradient), r ← β2·r + (1 − β2)·(row sums of S), "
        "c ← β2·c + (1 − β2)·(column sums of S), V = r cᵀ / Σr; β1 = 0.9, β2 = 0.95, M and V bias-corrected; "
        "U = M̂ / √V̂ (no clipping). No relative step size: η is an absolute learning rate." + _DECAY),
    "AF_REL": (
        "**Adafactor with its relative step size** (factored second moment, momentum, update clipping) on every "
        "parameter, viewing each as its stored (rows × columns) matrix (a vector as one row): M ← β1·M + (1 − β1)·G; "
        "with S = G² + ε1 entrywise (ε1 added to the squared gradient), r ← β2·r + (1 − β2)·(row sums of S), "
        "c ← β2·c + (1 − β2)·(column sums of S), V = r cᵀ / Σr; β1 = 0.9, β2 = 0.95, M and V bias-corrected; "
        "Q = M̂ / √V̂, Q' = Q / max(1, RMS(Q)) (clipping threshold 1); the step is relative to the tensor's own "
        "scale: U = RMS(W)·Q', with RMS(W) the current root mean square of the tensor's entries (no lower floor on "
        "it). Every parameter has its own learning rate η and decoupled weight decay λ, applied first: "
        "W ← (1 − η·λ)·W, then RMS(W) is read and W ← W − η·RMS(W)·Q'. So η is a relative step size."),
    "LAMB": (
        "**LAMB** on every parameter (each matrix and each RMSNorm gain is its own tensor): the Adam direction "
        "Q = m̂ / (√v̂ + ε) (β1 = 0.9, β2 = 0.95, bias correction), then a per-tensor trust ratio: "
        "U = RMS(W)·Q / RMS(Q), with both RMS over all entries of the tensor (equivalently ‖W‖_F·Q / ‖Q‖_F), no "
        "clamp on the ratio. Every parameter has its own learning rate η and decoupled weight decay λ, applied "
        "first: W ← (1 − η·λ)·W, then RMS(W) is read and W ← W − η·U. So η is a relative step size."),
    "LARS": (
        "**LARS** (the trust ratio after the momentum) on every parameter (each matrix and each RMSNorm gain is its "
        "own tensor): heavy-ball momentum M ← β·M + G with β = 0.9, then U = RMS(W)·M / RMS(M) per tensor (both RMS "
        "over all entries of the tensor), no clamp on the ratio, no ε. Every parameter has its own learning rate η "
        "and decoupled weight decay λ, applied first: W ← (1 − η·λ)·W, then RMS(W) is read and W ← W − η·U."),
    "ADAM_MINI": (
        "**Adam-mini** on every parameter: Adam with one second moment per block of entries, "
        "v_b ← β2·v_b + (1 − β2)·mean over the block of G², and an entrywise momentum m ← β1·m + (1 − β1)·G; "
        "β1 = 0.9, β2 = 0.95, both bias-corrected; U = m̂ / (√v̂_b + ε) on every entry of block b. The blocks: for "
        "every `nn.Linear` weight (`wq`, `wk`, `wv`, `wo`, `w1`, `w2`, `w3`, `out.weight`) one block per output row "
        "(each output unit's fan-in vector, whatever head it belongs to); for `tok.weight` one block per token (each "
        "token's embedding vector, a row of the stored table); each RMSNorm gain vector is one block." + _DECAY),
    "ADEMAMIX": (
        "**AdEMAMix** on every parameter: Adam's moments m ← β1·m + (1 − β1)·G and v ← β2·v + (1 − β2)·G² "
        "(bias-corrected m̂, v̂) plus a slow EMA m2 ← β3·m2 + (1 − β3)·G (zero-initialised, not bias-corrected); "
        "U = (m̂ + α·m2) / (√v̂ + ε) with α = 5; β1 = 0.9, β2 = 0.999, β3 = 0.9999 (1 − β3 = (1 − β1)/1000); no "
        "warmup of α or β3." + _DECAY),
    "MARS": (
        "**MARS-AdamW** (the approximate form) on every parameter: the corrected gradient c_t = g_t + "
        "0.475·(g_t − g_(t−1)) for t ≥ 2, c_1 = g_1 (0.475 = γ·β1/(1 − β1) with γ = 0.025, β1 = 0.95), no clipping of "
        "c_t; then AdamW on c_t: m ← β1·m + (1 − β1)·c, v ← β2·v + (1 − β2)·c², bias-corrected, "
        "U = m̂ / (√v̂ + ε), with β1 = 0.95, β2 = 0.99." + _DECAY),
    "MARS_LION": (
        "**MARS-Lion** on every parameter: the same corrected gradient c_t = g_t + 0.475·(g_t − g_(t−1)) for t ≥ 2, "
        "c_1 = g_1, no clipping; then Lion on c_t with β1 = β2 = 0.95: U = sign(β1·m + (1 − β1)·c_t) entrywise, "
        "then m ← β2·m + (1 − β2)·c_t (no ε)." + _DECAY),
    "NORMUON": (
        "**NorMuon** on {assigned} (the matrices whose two dimensions both grow with n), each viewed as its stored "
        "(fan_out × fan_in) matrix: EMA momentum M ← β·M + (1 − β)·G with β = 0.95; O = Newton–Schulz (quintic, a "
        "fixed number of iterations) of M / (‖M‖_F + ε), O ≈ polar(M); a per-row second moment, one per output unit "
        "(row i, its length-fan_in vector): V_i ← 0.95·V_i + 0.05·mean_j O_ij² (V zero-initialised, not "
        "bias-corrected); Ô = O / (√V + ε) row by row; U = 0.2·Ô / RMS(Ô), RMS over all entries of the matrix (the "
        "step's entry RMS is exactly 0.2). One ε serves both places. " + _ADAMW_REST + _DECAY),
    "NORMUON_name": "normuon",
    "ADAMUON": (
        "**AdaMuon** on {assigned}, each viewed as its stored (fan_out × fan_in) matrix: heavy-ball momentum "
        "M ← β·M + G with β = 0.95; S = sign(M) entrywise; O = Newton–Schulz (quintic, a fixed number of iterations) "
        "of S / (‖S‖_F + ε), O ≈ polar(S); an entrywise second moment V ← 0.95·V + 0.05·O² (zero-initialised, not "
        "bias-corrected; 0.95 is the momentum's β); Ô = O / (√V + ε); U = 0.2·Ô / RMS(Ô), RMS over all entries of "
        "the matrix. One ε serves both places. " + _ADAMW_REST + _DECAY),
    "ADAMUON_name": "adamuon",
    "NGPT": (
        "**AdamW on the hypersphere (nGPT's weight geometry, on this pre-norm model).** Every 2-D weight W is kept "
        "on spheres: each step is, in this order, (1) a raw Adam step W ← W − η·U with U = m̂ / (√v̂ + ε) (β1 = 0.9, "
        "β2 = 0.95, bias correction), then (2) each of its vectors along the model width (length n) is rescaled back "
        f"to the norm it had at init: {_SPHERE_TENSORS}. The rescaling (2) follows every step, for the whole run. "
        "These weights take no weight decay (the fixed norms replace it). The RMSNorm gains take ordinary AdamW "
        "(the same β1, β2, ε placement) with decoupled weight decay, W ← W − η·λ·W − η·U, and no rescaling. Every "
        "parameter has its own learning rate η (and the gains their own λ)."),
    "UNIT_ADAMW": (
        "**AdamW** on every parameter (β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε), ε added to √v̂; "
        "decoupled weight decay W ← W − η·λ·W − η·U; no projection or rescaling of any weight), in the "
        "**unit-scaling gauge** (u-μP style): every parameter is stored with an order-one init (random matrices "
        "with unit-variance entries, the embedding N(0, 1), the RMSNorm gains 1), and every scale factor is a fixed "
        "forward multiplier μ on that parameter where it is used (y = μ·W x for a linear layer, μ·E[idx] for the "
        "embedding, μ·g for an RMSNorm gain g), plus any residual-branch multiplier you need. η, ε, λ act on the "
        "stored (unit-scale) parameter."),
    "HYPERP": (
        "**Hypersphere training (HyperP-style).** Three updates. (a) **Muon on the sphere** on " + _HIDDEN + " (the "
        "matrices whose two dimensions both grow with n): " + _MUON_STEP + "; then the step is rescaled to the "
        "matrix's own Frobenius norm and the matrix is put back on its sphere: W ← W − η·‖W₀‖_F·O / ‖O‖_F, then "
        "W ← ‖W₀‖_F·W / ‖W‖_F, with ‖W₀‖_F its norm at init (one sphere per matrix). (b) **Adam on the sphere** on "
        "`out.weight`: U = m̂ / (√v̂ + ε) (β1 = 0.9, β2 = 0.95, bias correction), then W ← W − η·‖W₀‖_F·U / ‖U‖_F "
        "and W ← ‖W₀‖_F·W / ‖W‖_F. So on (a) and (b) η is a relative step size, and they take no weight decay (the "
        "fixed radius replaces it). (c) **AdamW** (the same Adam update, ε added to √v̂, no sphere) with decoupled "
        "weight decay W ← W − η·λ·W − η·U on `tok.weight` and the RMSNorm gains. Every parameter has its own "
        "learning rate η (and those of (c) their own λ)."),
    "ADAMW_BD": (
        "**AdamW** on every parameter: β1 = 0.9, β2 = 0.95 at the reference point, bias correction, and ε added to "
        "√v̂, outside the square root: U = m̂ / (√v̂ + ε), as `torch.optim.AdamW` does. " + _SLOW + "." + _DECAY),
    "SGD_BD": (
        "**SGD with heavy-ball momentum** on every parameter: M ← β·M + G with β = 0.9 at the reference point, "
        "U = M (no normalisation, no ε). β is a slow memory: the momentum is set to span a fixed fraction of the "
        "run, so its length in steps is proportional to the number of steps S." + _DECAY),
    "MUON_BD": (
        "**Muon** on {assigned} (the matrices whose two dimensions both grow with n). " + _MUON_STEP + "; "
        "U = 0.2·√max(fan_out, fan_in)·O (update-RMS matching to 0.2 at full rank). Muon's momentum β = 0.95 is "
        "fixed: it does not change with B or D. **AdamW** on every other parameter: {rest}; β1 = 0.9, β2 = 0.95 at "
        "the reference point, bias correction, U = m̂ / (√v̂ + ε) with ε added to √v̂; AdamW's " + _SLOW + "."
        + _DECAY),
    "MUON_BD_name": "muon_rms",
    "VMUON": (
        "**Muon** on {assigned} (the weights whose input and output sizes both grow with n). Each weight is viewed "
        "as a matrix: a linear weight as its stored (out × in) matrix (a fused weight is one matrix), a convolution "
        "kernel of shape (out, in, k, k) as the (out × in·k·k) matrix, so fan_out = out and fan_in = in·k·k. "
        + _MUON_STEP + "; U = 0.2·√max(fan_out, fan_in)·O (update-RMS matching to 0.2 at full rank). "
        + _ADAMW_REST + _DECAY),
    "VMUON_name": "muon_rms",
}

_BD_SETUP = """- **Batch B.** The number of sequences in a training step, each of 32 tokens (a step sees 32·B tokens).
  Reference point: B = 8.
- **Training duration D.** The total number of training tokens; the run takes S = D / (32·B) steps. Reference point:
  D = 2^20 tokens (4096 steps at B = 8).
- **Gradient-noise convention (use exactly this).** For any parameter entry, one sequence's gradient is the mean
  gradient A plus noise of standard deviation σ. σ (the per-sequence noise) is fixed: it does not change with B or D.
  A step's minibatch gradient has noise σ/√B. The mean gradient scales as A ∝ σ·D^(-1/2), and the total distance each
  parameter moves over the run is held fixed (order one in B and D). At the reference point a step's gradient noise
  dominates its mean (A ≪ σ/√B): the noise-dominated regime. Along n and L the init / feature-learning analysis is the
  usual one; this convention is about B and D.
- **Limit.** n, L, B, D → ∞, independently or together. Sequence length, vocabulary and the data distribution are
  fixed.
"""
_BD_TRAINING = ("- **Training.** Next-token language modelling: the cross-entropy of `model(idx)` against the next "
                "token. A training step sees a batch of B sequences of 32 tokens.")
_BD_EXTRA = """
**Batch and duration.** For every parameter give the exponents of B and D as well as those of n and L:
of η, ε, λ, 1 − β1 and 1 − β2 (or 1 − β of a momentum; say "fixed" where it does not scale), as exact rationals. Init
std and multipliers do not depend on B or D. Where a coefficient's B or D scaling cannot be fixed under this
convention, say "undetermined" and why.
"""
_GEOMETRY_GAUGE = ("**Gauge.** Many equivalent parameterisations exist (the abc-symmetry). Use the gauge μ = 1 for "
                   "every parameter unless you decide a multiplier is necessary, and say which gauge you used. On a "
                   "weight kept at a fixed norm, σ is its init std (which sets that norm).\n")
_UNIT_GAUGE = ("**Gauge.** Use the unit-scaling gauge described above: σ is the stored init std (order one for every "
               "weight; say so where it is), and every scale factor is a forward multiplier. Give μ for **every** "
               "parameter (μ = 1 where none is needed, exponent 0), every residual-branch multiplier, and η, ε, λ in "
               "this gauge.\n")


def _llama(base, *optimizers, eps=None, gauge=None, extra=None, setup=None, axes=None):
    """The dense Llama's setup (``base``) with these optimizer tables and slots."""
    out = {**base, "optimizers": tuple((label, None) for label in optimizers)}
    for key, value in (("eps", eps), ("gauge", gauge), ("extra", extra), ("setup", setup), ("axes", axes)):
        if value is not None:
            out[key] = value
    return out


def _replaced(text, old, new):
    if old not in text:
        raise SystemExit(f"setups_w4b: the base setup has changed ({old[:40]!r} not found)")
    return text.replace(old, new)


def register(SETUPS, OPTIMIZERS_ALL):
    OPTIMIZERS_ALL.update(OPTIMIZERS)
    base = SETUPS["llama"]
    llama = base["setup"]
    one_token = _replaced(_replaced(llama, _LM, _ONE_TOKEN), "Batch size, sequence length",
                          "Batch size (one sequence), sequence length (one token)")
    limit = llama[llama.index("- **Limit.**"):llama.index(_LM)]        # the base's fixed-batch limit
    bd = _replaced(_replaced(llama, limit, _BD_SETUP), _LM, _BD_TRAINING)
    SETUPS.update({
        "w4-llama-soap": _llama(base, "SOAP", eps=_SOAP_EPS),
        "w4-llama-soap-rank1": _llama(base, "SOAP_HALF", "SOAP_OWN", eps=_SOAP_EPS, setup=one_token),
        "w4-llama-adafactor": _llama(base, "AF_ENTRY", "AF_NOCLIP", eps=_ADAFACTOR_EPS),
        "w4-llama-adafactor-rel": _llama(base, "AF_REL", eps=_ADAFACTOR_EPS),
        "w4-llama-relative": _llama(base, "LAMB", "LARS", eps="- **ε**: LAMB's ε (added to √v̂); irrelevant for LARS "
                                                              "(it has none); say so;\n"),
        "w4-llama-mini-ademamix": _llama(base, "ADAM_MINI", "ADEMAMIX",
                                         eps="- **ε**: the ε added to √v̂_b (Adam-mini) or √v̂ (AdEMAMix);\n"),
        "w4-llama-mars": _llama(base, "MARS", "MARS_LION",
                                eps="- **ε**: MARS-AdamW's ε (added to √v̂); irrelevant for MARS-Lion (it has none); "
                                    "say so;\n"),
        "w4-llama-normuon": _llama(base, "NORMUON", "ADAMUON",
                                   eps="- **ε**: Adam's ε (added to √v̂) for AdamW parameters; for NorMuon / AdaMuon, "
                                       "their one ε (in the Newton–Schulz normalisation and added to √V);\n"),
        "w4-llama-ngpt": _llama(base, "NGPT", eps="- **ε**: Adam's ε (added to √v̂);\n", gauge=_GEOMETRY_GAUGE),
        "w4-llama-unit": _llama(base, "UNIT_ADAMW", eps="- **ε**: Adam's ε (added to √v̂);\n", gauge=_UNIT_GAUGE),
        "w4-llama-hyperp": _llama(base, "HYPERP", gauge=_GEOMETRY_GAUGE,
                                  eps="- **ε**: Adam's ε (added to √v̂) on Adam parameters; for Muon, the ε of its "
                                      "normalisation if you think it matters, else say \"irrelevant\";\n"),
        "w4-llama-bd-adamw": _llama(base, "ADAMW_BD", eps="- **ε**: Adam's ε (added to √v̂);\n", extra=_BD_EXTRA,
                                    setup=bd, axes="n, L, B and D"),
        "w4-llama-bd-sgd": _llama(base, "SGD_BD", eps="- **ε**: irrelevant (SGD has none); say so;\n",
                                  extra=_BD_EXTRA, setup=bd, axes="n, L, B and D"),
        "w4-llama-bd-muon": _llama(base, "MUON_BD", extra=_BD_EXTRA, setup=bd, axes="n, L, B and D"),
    })
    for model in ("vit", "resnet", "cnn"):
        SETUPS[f"w4-{model}-muon"] = {**SETUPS[model], "optimizers": (("VMUON", None),)}
        SETUPS[f"w4-{model}-muon"].pop("eps", None)       # the template's: Adam's ε, and Muon's if it matters
