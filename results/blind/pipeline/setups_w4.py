"""Wave-4 prompt setups (P180-P189) for cases_w4.py: per case the scaling setup exactly as the engine traces it."""
from setups import ADAMW as ADAMW_TEXT, MUON as MUON_TEXT, _LM

ADAMW = (("ADAMW", None),)
ADAM_EPS = "- **ε**: Adam's ε (added to √v̂);\n"

# ----- MoE: models/moe.py ------------------------------------------------------------------------------------------
MOE_DEFAULTS = ("`granularity=1`, `normalize=True`, `scale=1.0`, `shared=False`, `balance=False`, `vocab=256`, "
                "`head_dim=16`")
LLAMA_MOE = "a small Llama-style mixture-of-experts language model (pre-norm, GQA attention with RoPE, SwiGLU experts)"
DEPTH = """- **Depth L.** The number of blocks; each block has two residual branches (attention, MoE), so the network has 2L
  residual branches.
"""
ONE_BLOCK = "- **Depth.** Fixed at 1 block (two residual branches: attention, MoE); not a scaling axis.\n"
EXPERTS = """- **Experts E.** The number of routed experts N = E grows with k = 2 fixed, so each expert sees a fraction 2/E of the
  tokens; every expert's hidden width stays n.
"""
GRANULARITY = """- **Granularity G.** Splits every routed expert into G narrower ones: N = 8G experts of hidden width n/G, k = 2G
  active per token. The active routed hidden width k · n/G = 2n and the routed fraction k/N = 1/4 stay fixed along G;
  the shared expert does not change.
"""
BALANCE = """- **Balancing bias.** `balance` (one entry per expert, 0 at init) is a buffer, not a parameter: it gets no
  gradient and enters only the top-k selection. After every optimizer step it is updated outside autograd by
  b_e ← b_e + γ · sign(k · 256 / N − load_e), with load_e the number of the step's 256 tokens that selected expert e
  and γ = 10⁻³ a fixed constant. There is no auxiliary loss. γ is not in the table.
"""
LIMIT_L = ("n → ∞ and L → ∞, independently or together. Batch size, sequence length, number of steps, vocabulary, "
           "expert count, k and the data are fixed.")
LIMIT_E = ("n → ∞ and E → ∞, independently or together. Depth, batch size, sequence length, number of steps, "
           "vocabulary, k and the data are fixed.")
LIMIT_G = ("n → ∞ and G → ∞, independently or together (G ≤ n). Depth, batch size, sequence length, number of steps, "
           "vocabulary and the data are fixed.")


def _moe(kind, call, routing, width, fixed, axes_text, limit, axes, fraction, optimizers=ADAMW):
    return {
        "file": "moe", "what": "mixture-of-experts language model", "what_a": f"{LLAMA_MOE} with {kind}",
        "axes": axes, "optimizers": optimizers,
        "setup": f"""- **Model.** `{call}`, defaults otherwise: {MOE_DEFAULTS}. {routing}
- **Width n.** Grows: the model width; the query heads n/16 and the key/value heads n/64 (heads / 4); {width}; the
  router's input n. Fixed: head_dim 16, the vocabulary 256{fixed}.
{axes_text}- **Limit.** {limit}
- **Routing.** A token's routed output is the sum over its k selected experts of (its weight × that expert's SwiGLU
  output). The source evaluates every expert densely, but only the selected ones enter a token's output, so each routed
  expert's weights get gradient only from the tokens routed to it: on average a fraction {fraction} of a step's 256
  tokens. The top-k selection passes no gradient.
""" + _LM,
        **({"eps": ADAM_EPS} if optimizers == ADAMW else {}),     # else the default: Adam's, and Muon's normaliser's
    }


DEEPSEEK = dict(
    kind="DeepSeek-style routing (sigmoid scores, renormalised top-2, one shared expert)",
    call='MoELM(width=n, depth=L, experts=8, k=2, router="sigmoid", scale=2.5, shared=True)',
    routing=("So every MoE has N = 8 routed SwiGLU experts of hidden width n, sigmoid router scores, the top 2 experts "
             "by score selected and their two scores renormalised to sum to 1, then × 2.5 (a routed scaling factor), "
             "plus one shared SwiGLU expert of hidden width n that every token passes through, its output added to "
             "the routed one. Reference point: n = 64, L = 1."),
    width="every routed expert's hidden width n; the shared expert's hidden width n",
    fixed=", the 8 routed experts and k = 2 active per token", axes_text=DEPTH, limit=LIMIT_L, axes="n and L",
    fraction="k/N = 1/4")

MOE = {
    "w4-mixtral": _moe(
        "Mixtral-style routing (softmax over 8 experts, renormalised top-2)",
        'MoELM(width=n, depth=L, experts=8, k=2, router="softmax")',
        "So every MoE has N = 8 routed SwiGLU experts of hidden width n, a softmax over the 8 router logits, the top "
        "2 experts by probability selected and their two probabilities renormalised to sum to 1; no shared expert. "
        "Reference point: n = 64, L = 1.",
        "every expert's hidden width n", ", the 8 experts and k = 2 active per token", DEPTH, LIMIT_L, "n and L",
        "k/N = 1/4"),
    "w4-dsmoe": _moe(**DEEPSEEK),
    "w4-dsmoe-muon": _moe(**DEEPSEEK, optimizers=(("K3MUON", None),)),
    "w4-finegrained": _moe(
        "fine-grained DeepSeekMoE routing (G-way split experts, sigmoid scores, one shared expert)",
        'MoELM(width=n, depth=1, experts=8, k=2, granularity=G, router="sigmoid", shared=True)',
        "So every MoE has N = 8G routed SwiGLU experts, each of hidden width n/G, sigmoid router scores, the top "
        "k = 2G experts by score selected and their scores renormalised to sum to 1, plus one shared SwiGLU expert "
        "of hidden width n that every token passes through, its output added to the routed one. Reference point: "
        "n = 64, G = 1.",
        "every routed expert's hidden width n/G; the shared expert's hidden width n", "", GRANULARITY + ONE_BLOCK,
        LIMIT_G, "n and G", "k/N = 1/4"),
    "w4-auxfree": _moe(
        "sigmoid routing and DeepSeek-V3's auxiliary-loss-free balancing bias",
        'MoELM(width=n, depth=1, experts=E, k=2, router="sigmoid", balance=True)',
        "So every MoE has N = E routed SwiGLU experts of hidden width n, sigmoid router scores s, the top 2 experts "
        "selected by s + b (b = the `balance` buffer) and their two scores s (without b) renormalised to sum to 1; "
        "no shared expert. Reference point: n = 64, E = 4.",
        "every expert's hidden width n", ", k = 2 active per token", EXPERTS + ONE_BLOCK + BALANCE, LIMIT_E,
        "n and E", "2/E"),
    "w4-moe-raw": _moe(
        "softmax routing and raw (not renormalised) top-2 weights",
        'MoELM(width=n, depth=1, experts=E, k=2, router="softmax", normalize=False)',
        "So every MoE has N = E routed SwiGLU experts of hidden width n, a softmax over the E router logits, the "
        "top 2 experts by probability selected and their two probabilities used as the weights as they are (not "
        "renormalised); no shared expert. Reference point: n = 64, E = 4.",
        "every expert's hidden width n", ", k = 2 active per token", EXPERTS + ONE_BLOCK, LIMIT_E, "n and E", "2/E"),
}

# ----- hyper-connections: models/hc.py, models/mhc.py --------------------------------------------------------------
STREAMS = """- **Model.** `{call}(width=n, depth=L)`, defaults otherwise: `vocab=256`, `head_dim=16`; 4 residual streams
  (`STREAMS`, called `n` inside `HyperConnection`). Reference point: n = 64, L = 1.
- **Width n.** Grows: the model width (every stream's width); the query heads n/16 and the key/value heads n/64
  (heads / 4); the SwiGLU hidden width 11n/4; {coefficients}
- **Depth L.** The number of blocks. Each block has two sublayers (attention, SwiGLU), each with its own
  hyper-connection, so 2L sublayers read from and write into the streams.
- **Limit.** n → ∞ and L → ∞, independently or together. The stream count 4, batch size, sequence length, number of
  steps, vocabulary and the data are fixed.
"""
HC = STREAMS.format(call="HC", coefficients="""the input of every `hc.fn` (the 4 streams flattened and
  RMS-normalised, 4n entries, mapped to 24 = (2 + 4) · 4 coefficient logits). Fixed: the 4 streams, head_dim 16, the
  vocabulary 256, the gates `alpha_*` (one entry each) and the static parts `base_pre`, `base_post` (4 entries) and
  `base_res` (4 × 4).""")
MHC = STREAMS.format(call="MHC", coefficients="""the input of every `hc.fn` (the 4 streams flattened and
  RMS-normalised, 4n entries, mapped to 24 = (2 + 4) · 4 coefficient logits) and of `collapse.fn` (4n → 4). Fixed: the
  4 streams, head_dim 16, the vocabulary 256, the Sinkhorn's 20 rounds and its ε = 10⁻⁶, the gates `alpha_*` (one
  entry each) and the static biases `base_*` (4 entries and 4 × 4).""")
MHC_SETUP = {"file": "mhc", "what": "mHC language model", "axes": "n and L", "setup": MHC + _LM,
             "what_a": ("a small Llama-style language model on manifold-constrained hyper-connections (DeepSeek-V4 "
                        "style mHC: 4 residual streams, Sinkhorn-projected stream mixing)")}
STREAM_CASES = {
    "w4-hc": {"file": "hc", "what": "hyper-connection language model", "axes": "n and L", "optimizers": ADAMW,
              "eps": ADAM_EPS, "setup": HC + _LM,
              "what_a": ("a small Llama-style language model on dynamic hyper-connections (4 residual streams, tanh "
                         "coefficients around static identity mixing, no Sinkhorn)")},
    "w4-mhc": {**MHC_SETUP, "optimizers": ADAMW, "eps": ADAM_EPS},
    "w4-mhc-muon": {**MHC_SETUP, "optimizers": (("MUON_SOLO", None),)},
}
# Moonlight's Muon text with its AdamW spelled out (the case has no AdamW table to refer to)
MUON_SOLO = MUON_TEXT.replace("exactly as in Table 1", "(β1 = 0.9, β2 = 0.95, bias correction, U = m̂ / (√v̂ + ε), ε "
                              "added to √v̂ outside the square root, as `torch.optim.AdamW`)", 1)

# ----- LoRA on a frozen pretrained base: models/lora_gpt.py --------------------------------------------------------
LORA_BASE = """- **Base.** Every base weight (`wte`, `wpe`, every LayerNorm weight and bias, every `*.base.weight` and
  `*.base.bias`, `lm_head`) was pretrained from scratch, as the plain GPT without adapters, at the same {at}, with
  AdamW as below and the hyperparameter scaling you would derive for training that GPT itself across {across}, then
  frozen. So each base weight is its init plus its accumulated pretraining updates, at the scales such a run gives.
  Fine-tuning trains only the adapters' `A` and `B`.
- **Training.** Fine-tuning by next-token language modelling: the cross-entropy of `model(idx)` against the next
  token. A training step sees a batch of 8 sequences of 32 tokens."""
ADAMW_ADAPTERS = ADAMW_TEXT.replace(
    "on every parameter", "on every trainable parameter (the adapters' `A` and `B`; the frozen base takes no step)", 1)
LORA = {"file": "lora_gpt", "what": "LoRA-adapted language model", "optimizers": (("ADAMW_ADAPTERS", None),),
        "eps": ADAM_EPS,
        "what_a": ("a small nanoGPT-style language model (pre-LayerNorm, causal attention, GELU MLP) with LoRA "
                   "adapters on a frozen pretrained base"),
        "extra": ("The frozen base weights are used exactly as stored (a checkpoint: no multiplier on them, no "
                  "learning rate): give table rows only for the adapters' `A` and `B` (a multiplier on an adapter's "
                  "output goes on its `B` or `A` as μ).\n")}
LORA_CASES = {
    "w4-lora": {**LORA, "axes": "n and L", "setup": """- **Model.** `lora_gpt(width=n, rank=8, n_layer=L)`, defaults otherwise:
  `vocab=256`, `block_size=32`, `head_dim=16`. Reference point: n = 64, L = 1.
- **Width n.** Grows: the model width; the heads n/16; the attention projection 3n and the MLP hidden width 4n; every
  adapter's `A` (8 × d_in) and `B` (d_out × 8) through d_in, d_out ∈ {n, 3n, 4n}. Fixed: the rank r = 8, head_dim 16,
  the vocabulary 256, the 32 positions.
- **Depth L.** The number of blocks; each block has two residual branches (attention, MLP), so the network has 2L
  residual branches.
- **Limit.** n → ∞ and L → ∞, independently or together. The rank, batch size, sequence length, number of steps,
  vocabulary and the data are fixed.
""" + LORA_BASE.format(at="width and depth", across="width and depth")},
    "w4-lora-rank": {**LORA, "axes": "n and r", "setup": """- **Model.** `lora_gpt(width=n, rank=r)`, defaults otherwise:
  `n_layer=1`, `vocab=256`, `block_size=32`, `head_dim=16`. Reference point: n = 64, r = 8.
- **Width n.** Grows: the model width; the heads n/16; the attention projection 3n and the MLP hidden width 4n; every
  adapter's d_in, d_out ∈ {n, 3n, 4n}. Fixed: head_dim 16, the vocabulary 256, the 32 positions.
- **Rank r.** Grows: every adapter's rank, `A` (r × d_in) and `B` (d_out × r). The adapters' α/r factor stays 1.
- **Depth.** Fixed at 1 block (two residual branches: attention, MLP); not a scaling axis.
- **Limit.** n → ∞ and r → ∞, independently or together (r stays below n and below the 256 tokens of a step).
  Depth, batch size, sequence length, number of steps, vocabulary and the data are fixed.
""" + LORA_BASE.format(at="width", across="width")},
}


def register(setups, optimizers):
    setups.update(MOE | STREAM_CASES | LORA_CASES)
    optimizers |= {"ADAMW_ADAPTERS": ADAMW_ADAPTERS, "MUON_SOLO": MUON_SOLO, "MUON_SOLO_name": "muon_rms"}
