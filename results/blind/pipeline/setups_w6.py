"""Prompt text for blind wave E (P310)."""
from setups import _DECAY, _LM
from setups_w4 import ADAM_EPS, DEPTH, EXPERTS, LIMIT_L, LORA_BASE
from setups_w4b import _BD_EXTRA, _BD_SETUP, _BD_TRAINING, _MUON_STEP, _SLOW, _SPHERE_TENSORS
from setups_w5 import _swap

_LION_EPS = "- **ε**: irrelevant (Lion has none); say so;\n"
_MUON_EPS = ("- **ε**: Adam's ε (added to √v̂) for AdamW parameters and the Frobenius normalisation's ε for "
             "Muon parameters;\n")
_CLIP = " Assume the clipping threshold is inactive at the reference point and stays inactive on the scaling axes."
_UNIT_GAUGE = ("**Gauge.** Use unit stored init: independent zero-mean random weight entries of variance 1 and gains "
               "initialised to 1. RMS is the square root of the mean square of tensor entries. Use the usual stable "
               "init scaling of activations and reverse-mode gradients of the stated loss, without separate backward "
               "multipliers or an exact RMS-one constraint on each intermediate tensor. Put each parameter's effective "
               "init scale into a fixed multiplier μ, applied as μ·Wx, μ·E[idx] or μ·g for a linear weight, lookup "
               "or norm gain, respectively. Give residual-branch factors at the additions separately. Read η, ε and λ "
               "on the stored parameter W, using its gradient ∂loss/∂W. An update of size η·U to W changes the "
               "effective parameter μ·W by μ·η·U.\n")


def _bd(base, label, eps, *, fixed=""):
    setup = base["setup"]
    limit = setup[setup.index("- **Limit.**"):setup.index(_LM)]
    bd = _swap(_BD_SETUP, "A step's minibatch gradient has noise σ/√B.",
               "Use independent Gaussian gradient noise across steps for this convention; the step noise is σ/√B.")
    extra, axes = _BD_EXTRA, "n, L, B and D"
    if fixed == "depth":
        bd = _swap(_swap(bd, "n, L, B, D", "n, B, D"), "Along n and L the init", "Along n the init")
        extra, axes = _swap(extra, "of n and L", "of n"), "n, B and D"
    if fixed == "streams":
        bd = _swap(bd, "Sequence length, vocabulary", "Stream count (4), sequence length, vocabulary")
    return {**base, "setup": _swap(_swap(setup, limit, bd), _LM, _BD_TRAINING),
            "optimizers": ((label, None),), "eps": eps, "extra": extra, "axes": axes}


def register(setups, optimizers):
    optimizers.update({
        "SOAP_REFRESH": _swap(optimizers["SOAP"], "at step 1 and every 10 steps after", "at every step"),
        "AF_FACTORED": _swap(optimizers["ADAFACTOR"], "with momentum and update clipping",
                             "with a factored second moment, momentum and update clipping") + _CLIP,
        "AF_ENTRY_NOCLIP": _swap(_swap(optimizers["AF_ENTRY"], "momentum and update clipping",
                                      "momentum and no update clipping"),
                                 "Q = M̂ / √V̂, U = Q / max(1, RMS(Q)) "
                                 "(RMS over all entries of the tensor; clipping threshold 1).", "U = M̂ / √V̂."),
        "LION_BD": _swap(optimizers["LION"], "with β1 = 0.9, β2 = 0.99 (no ε).",
                         "with fixed β1 = 0.9 and β2 = 0.99 across B and D (no ε, no bias correction)."),
        "AF_BD": _swap(optimizers["ADAFACTOR"], "β1 = 0.9, β2 = 0.95, M and V bias-corrected;",
                       f"β1 = 0.9, β2 = 0.95 at the reference point, M and V bias-corrected; {_SLOW};") + _CLIP,
        "UNIT_MUON": optimizers["MUON_SOLO"],
        "UNIT_MUON_name": optimizers["MUON_SOLO_name"],
        "ROW_SPHERE": (
            "**Adam on fixed-radius spheres.** Use U = m̂ / (√v̂ + ε) (β1 = 0.9, β2 = 0.95, bias correction) "
            f"on every parameter. The constrained vectors are {_SPHERE_TENSORS}. For each such vector w, set "
            "r = ‖w at init‖₂ and keep r fixed during training. For its slice u of U form d = r·u/‖u‖₂ (d = 0 "
            "if u = 0), then z = w − η·d and retract by radial projection w ← r·z/‖z‖₂. There is no explicit "
            "tangent projection before the step. To first order in η the retraction keeps the tangent component "
            "d − w·⟨w,d⟩/r². Thus η is relative to r and constrained vectors have zero weight decay. RMSNorm "
            "gains take ordinary AdamW with per-tensor η and decoupled weight decay λ, W ← W − η·λ·W − η·U."),
        "RESNET_NORMUON": _swap(optimizers["NORMUON"], "each viewed as its stored (fan_out × fan_in) matrix:",
                               "each convolution kernel viewed as a matrix of shape (out, in·k·k):"),
        "RESNET_NORMUON_name": optimizers["NORMUON_name"],
        "LORA_MUON": ("**Muon** on each trainable adapter matrix `A.weight` and `B.weight`, whose two fans grow "
                      "across n and r. " + _MUON_STEP + "; U = 0.2·√max(fan_out, fan_in)·O using each adapter "
                      "matrix's own shape. The base is frozen." + _swap(_DECAY, "Every parameter", "Each adapter")),
    })

    for suffix, base, label, eps in (
            ("finegrained-muon", "w4-finegrained", "K3MUON", _MUON_EPS),
            ("auxfree-muon", "w4-auxfree", "K3MUON", _MUON_EPS),
            ("mhc-lion", "w4-mhc", "LION", _LION_EPS),
            ("llama-soap-spread", "w4-llama-soap", "SOAP_REFRESH", setups["w4-llama-soap"]["eps"]),
            ("llama-unit-muon", "w4-llama-unit", "UNIT_MUON", _MUON_EPS),
            ("llama-sphere", "w4-llama-ngpt", "ROW_SPHERE", ADAM_EPS),
            ("resnet-normuon", "w4-resnet-muon", "RESNET_NORMUON", setups["w4-llama-normuon"]["eps"])):
        setups[f"wE-{suffix}"] = {**setups[base], "optimizers": ((label, None),), "eps": eps}

    fine = setups["wE-finegrained-muon"]
    fine["setup"] = _swap(fine["setup"], "n = 64, G = 1", "n = 128, G = 1")
    setups["wE-llama-soap-spread"]["setup"] += (
        "\n- **SOAP rank.** Read the rank regime from each weight's fans and the 256 tokens per step, including "
        "where the regime changes with width. Make no extra assumption on the support size in the rotated basis.")
    setups["wE-llama-unit-muon"]["gauge"] = _UNIT_GAUGE
    normuon = setups["wE-resnet-normuon"]
    normuon["eps"] = _swap(normuon["eps"], "NorMuon / AdaMuon", "NorMuon")

    mixtral = setups["w4-mixtral"]
    setup = mixtral["setup"]
    for old, new in (("experts=8", "experts=E"), ("N = 8", "N = E"), ("over the 8 router logits", "over the E router logits"),
                     ("n = 64, L = 1", "n = 64, L = 1, E = 8"), ("the 8 experts and k = 2", "k = 2"),
                     (DEPTH, DEPTH + EXPERTS), ("k/N = 1/4", "k/N = 2/E"),
                     (LIMIT_L, "n, L and E → ∞, independently or together. Batch size, sequence length, "
                               "number of steps, vocabulary, k and the data are fixed.")):
        setup = _swap(setup, old, new)
    setups["wE-mixtral-experts"] = {**mixtral, "axes": "n, L and E", "setup": setup,
                                    "what_a": _swap(mixtral["what_a"], "8 experts", "E experts")}

    adafactor = setups["w4-llama-adafactor"]
    setups["wE-llama-adafactor-default"] = {
        **adafactor, "optimizers": (("AF_FACTORED", None), ("AF_ENTRY_NOCLIP", None))}
    for suffix, base, label, eps, fixed in (
            ("mhc-bd", "w4-mhc", "ADAMW_BD", ADAM_EPS, "streams"),
            ("llama-bd-lion", "llama", "LION_BD", _LION_EPS, ""),
            ("llama-bd-adafactor", "llama", "AF_BD", adafactor["eps"], ""),
            ("gdn-bd-adamw", "gdn", "ADAMW_BD", ADAM_EPS, "depth")):
        setups[f"wE-{suffix}"] = _bd(setups[base], label, eps, fixed=fixed)

    vit = setups["w4-vit-muon"]
    setup = _swap(vit["setup"], "n_layer=L)", "n_layer=L, mlp_ratio=F)")
    setup = _swap(setup, "`classes=10`, `mlp_ratio=4`. Reference point: n = 64, L = 1.",
                  "`classes=10`. Reference point: n = 64, L = 1, F = 4.")
    setup = _swap(setup, "hidden width 4n", "hidden width F·n")
    setup = _swap(setup, "- **Limit.** n → ∞ and L → ∞", "- **Expansion F.** The MLP expansion ratio, independent "
                  "of model width and depth.\n- **Limit.** n, L and F → ∞")
    setups["wE-vit-muon-depth"] = {**vit, "setup": setup, "axes": "n, L and F", "eps": _MUON_EPS}

    lora = setups["w4-lora"]
    setup = lora["setup"]
    rank_setup = setups["w4-lora-rank"]["setup"]
    rank = rank_setup[rank_setup.index("- **Rank r.**"):rank_setup.index("- **Depth.**")]
    setup = _swap(setup, "rank=8", "rank=r")
    setup = _swap(setup, "n = 64, L = 1", "n = 64, L = 1, r = 8")
    setup = _swap(setup, "(8 × d_in)", "(r × d_in)")
    setup = _swap(setup, "(d_out × 8)", "(d_out × r)")
    setup = _swap(setup, "the rank r = 8, head_dim", "head_dim")
    setup = _swap(setup, "- **Depth L.**", rank + "- **Depth L.**")
    setup = _swap(setup, "n → ∞ and L → ∞, independently or together. The rank, batch size, sequence length, "
                  "number of steps,\n  vocabulary and the data are fixed.", "n, L and r → ∞, independently or "
                  "together (within r below n and below the 256 tokens per step).\n  Batch size, sequence length, "
                  "number of steps, vocabulary and the data are fixed.")
    pretraining = LORA_BASE.format(at="width and depth", across="width and depth")
    setup = _swap(setup, pretraining, _swap(pretraining, "as the plain GPT without adapters, at the same width and "
                  "depth, with\n  AdamW as below and the hyperparameter scaling you would derive for training that "
                  "GPT itself across width and depth, then\n  frozen.", "with AdamW (β1 = 0.9, β2 = 0.95, bias "
                  "correction, ε added to √v̂ and decoupled weight decay) at the same n, L and r. For pretraining "
                  "scales take the source model with all parameters trainable. Then freeze the base and initialise "
                  "the adapters for fine-tuning as in the source."))
    setups["wE-lora-depth"] = {**lora, "setup": setup, "axes": "n, L and r"}
    setups["wE-lora-muon"] = {**setups["wE-lora-depth"], "optimizers": (("LORA_MUON", None),),
                              "eps": "- **ε**: Muon's ε in the Frobenius normalisation;\n"}
