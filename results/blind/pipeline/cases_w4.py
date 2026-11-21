"""Wave-4 blind cases (P180-P189): MoE variants (Mixtral, DeepSeek shared + sigmoid, fine-grained along G, aux-loss-free
bias along E, raw softmax weights along E, DeepSeek under Moonlight Muon), hyper-connections (dynamic HC, mHC under
AdamW and Moonlight Muon) and LoRA on a frozen pretrained base (rank fixed, rank as an axis)."""
from cases import Case, _tokens

TOKENS = _tokens(256)                    # 8 x 32 token ids of the small vocabulary every wave-4 model uses
IDX = {"idx": "BT"}
ADAMW = (("ADAMW", "ADAM", "mup"),)
ADAMW_ADAPTERS = (("ADAMW_ADAPTERS", "ADAM", "mup"),)       # the same AdamW; its prompt text names the adapters
WIDTH_DEPTH = {"width": (64, 128), "depth": (1, 2)}
WIDTH_DEPTH_SMALL = ({"width": 32, "depth": 2}, {"width": 64, "depth": 1})


def _built(cls, fixed):
    """(original, copy) of ``cls`` (w4_originals / the standalone module) at ``fixed`` options plus the sizes."""
    def original(**sizes):
        import w4_originals
        return getattr(w4_originals, cls)(**{**fixed, **sizes})

    def copy(module, **sizes):
        return getattr(module, cls)(**{**fixed, **sizes})
    return original, copy


def _lora(fixed):
    """(original, copy) of `lora_gpt`; ``width`` positional too (a ``widths`` trace calls ``build(width)``)."""
    def original(width, **sizes):
        from experiments.models.lora import lora_gpt
        return lora_gpt(width, **{"block_size": 32, "head_dim": 16, **fixed, **sizes})

    def copy(module, width, **sizes):
        return module.lora_gpt(width, **{**fixed, **sizes})
    return original, copy


MIXTRAL = {"experts": 8, "k": 2, "router": "softmax"}
DEEPSEEK = {"experts": 8, "k": 2, "router": "sigmoid", "scale": 2.5, "shared": True}
MOE = (
    # name, options, axes, equivalence sizes, optimizers
    ("w4-mixtral", MIXTRAL, WIDTH_DEPTH, WIDTH_DEPTH_SMALL, ADAMW),
    ("w4-dsmoe", DEEPSEEK, WIDTH_DEPTH, WIDTH_DEPTH_SMALL, ADAMW),
    ("w4-dsmoe-muon", DEEPSEEK, WIDTH_DEPTH, WIDTH_DEPTH_SMALL, (("K3MUON", "MOONLIGHT", "mup"),)),
    ("w4-finegrained", {"depth": 1, "experts": 8, "k": 2, "router": "sigmoid", "shared": True},
     {"width": (64, 128), "granularity": (1, 2)},
     ({"width": 64, "granularity": 2}, {"width": 32, "granularity": 1}), ADAMW),
    ("w4-auxfree", {"depth": 1, "k": 2, "router": "sigmoid", "balance": True},
     {"width": (64, 128), "experts": (4, 8)}, ({"width": 32, "experts": 8}, {"width": 64, "experts": 4}), ADAMW),
    ("w4-moe-raw", {"depth": 1, "k": 2, "router": "softmax", "normalize": False},
     {"width": (64, 128), "experts": (4, 8)}, ({"width": 32, "experts": 8}, {"width": 64, "experts": 4}), ADAMW),
)


def register(cases):
    for name, options, axes, small, optimizers in MOE:
        cases[name] = Case(name, "moe", *_built("MoELM", options), TOKENS, IDX, axes, optimizers, small)
    for name, cls, file, optimizers in (("w4-hc", "HC", "hc", ADAMW), ("w4-mhc", "MHC", "mhc", ADAMW),
                                        ("w4-mhc-muon", "MHC", "mhc", (("MUON_SOLO", "MOONLIGHT", "mup"),))):
        cases[name] = Case(name, file, *_built(cls, {}), TOKENS, IDX, WIDTH_DEPTH, optimizers, WIDTH_DEPTH_SMALL)
    # LoRA on a frozen pretrained base, traced as experiments/lora_pretrained_rules.py traces it (one block stacked
    # along depth, `pretrained=True`: the base frozen after training with the derived optimizer)
    cases["w4-lora"] = Case("w4-lora", "lora_gpt", *_lora({"rank": 8, "n_layer": 1}), TOKENS, IDX, None, ADAMW_ADAPTERS,
                            ({"width": 32}, {"width": 64}), {"stacks": {"h": "depth"}, "pretrained": True},
                            widths=(64, 128))
    cases["w4-lora-rank"] = Case("w4-lora-rank", "lora_gpt", *_lora({"n_layer": 1}), TOKENS, IDX,
                                 {"width": (64, 128), "rank": (8, 16)}, ADAMW_ADAPTERS,
                                 ({"width": 64, "rank": 16}, {"width": 32, "rank": 8}), {"pretrained": True})
