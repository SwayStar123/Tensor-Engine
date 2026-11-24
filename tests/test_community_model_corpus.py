"""Characterization corpus for small, randomly initialized community models."""
from __future__ import annotations

import importlib
import importlib.metadata
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Callable

import pytest
import torch
import torch.nn as nn

from tensor_engine.parameterization import coefficient_premises
from tensor_engine import ADAM, codegen, derive, derive_for, lint, parameterize, validate
from tensor_engine.assumptions import NotDerived, NotMaximal
from tensor_engine.errors import FrontendError
from tensor_engine.exponents import Mono
from tensor_engine.frontend import runtime_mask_reason, trace
from tensor_engine.parts import sliced
from tensor_engine.primitives import of
from tensor_engine.rescaling import placements
from tests.cached import cache

pytestmark = pytest.mark.corpus


@dataclass(frozen=True)
class CorpusCase:
    name: str
    package: str
    build: Callable[[int], nn.Module]
    example: Callable[[nn.Module], tuple]
    layouts: dict[str, str]
    expected: str | None
    options: dict = field(default_factory=dict)       # extra `trace` arguments
    lint: tuple[str, ...] | None = None               # expected `lint` finding kinds in order; None: not linted
    placed: tuple[dict[str, Mono], ...] = ()          # each multiplier placement's moved parameters, in order


class _TokenOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        return self.model(tokens, return_dict=False)[0]


class _PaddedTokenOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, tokens, attention_mask):
        return self.model(tokens, attention_mask=attention_mask, return_dict=False)[0]


def _padded(build: Callable[[int], nn.Module]) -> Callable[[int], nn.Module]:
    """The language model of a `_TokenOutput` build, fed a runtime padding mask."""
    return lambda width: _PaddedTokenOutput(build(width).model)


class _ImageOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model(image)


class _DiffusionOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, sample, timestep):
        return self.model(sample, timestep, return_dict=False)[0]


def _gpt2(width: int) -> nn.Module:
    transformers = importlib.import_module("transformers")
    config = transformers.GPT2Config(
        vocab_size=32,
        n_positions=8,
        n_embd=width,
        n_layer=1,
        n_head=2,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = transformers.GPT2LMHeadModel(config)
    return _TokenOutput(model)


def _llama(**rope_parameters) -> Callable[[int], nn.Module]:
    """Llama with head_dim = width / 2; ``rope_parameters`` select a scaled RoPE (frequencies in its buffer)."""
    def build(width: int) -> nn.Module:
        transformers = importlib.import_module("transformers")
        config = transformers.LlamaConfig(
            vocab_size=32,
            hidden_size=width,
            intermediate_size=2 * width,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=8,
            attention_dropout=0.0,
            **({"rope_parameters": rope_parameters} if rope_parameters else {}),
        )
        return _TokenOutput(transformers.LlamaForCausalLM(config))
    return build


def _causal_lm(config_name: str, **options) -> Callable[[int], nn.Module]:
    def build(width: int) -> nn.Module:
        transformers = importlib.import_module("transformers")
        config = getattr(transformers, config_name)(**{
            "vocab_size": 32,
            "hidden_size": width,
            "intermediate_size": 2 * width,
            "num_hidden_layers": 1,
            "num_attention_heads": width // 4,
            "num_key_value_heads": width // 8,
            "head_dim": 4,
            "max_position_embeddings": 8,
            "attention_dropout": 0.0,
            **options,
        })
        return _TokenOutput(transformers.AutoModelForCausalLM.from_config(config))
    return build


def _batched_mm(build: Callable[[int], nn.Module]) -> Callable[[int], nn.Module]:
    """``build`` with transformers' batched_mm experts dispatch (gathered member matrices) instead of grouped_mm."""
    def batched(width: int) -> nn.Module:
        model = build(width)
        model.model.config._experts_implementation = "batched_mm"
        return model
    return batched


class _Seq2SeqOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, tokens, decoder_tokens):
        return self.model(tokens, decoder_input_ids=decoder_tokens, return_dict=False)[0]


def _t5(width: int) -> nn.Module:
    transformers = importlib.import_module("transformers")
    config = transformers.T5Config(
        vocab_size=32,
        d_model=width,
        d_kv=width // 2,
        d_ff=2 * width,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        relative_attention_num_buckets=4,
        relative_attention_max_distance=8,
        dropout_rate=0.0,
        decoder_start_token_id=0,
    )
    return _Seq2SeqOutput(transformers.T5ForConditionalGeneration(config))


def _hf_vit(width: int) -> nn.Module:
    transformers = importlib.import_module("transformers")
    config = transformers.ViTConfig(
        image_size=8,
        patch_size=4,
        num_channels=3,
        hidden_size=width,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=2 * width,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=3,
    )
    return _ImageOutput(_ReturnFirst(transformers.ViTForImageClassification(config)))


class _ReturnFirst(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, *inputs):
        return self.model(*inputs, return_dict=False)[0]


class _MMDiTOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, latent, context, pooled, timestep):
        return self.model(latent, context, pooled, timestep, return_dict=False)[0]


def _sd3_mmdit(width: int) -> nn.Module:
    diffusers = importlib.import_module("diffusers")
    return _MMDiTOutput(diffusers.SD3Transformer2DModel(
        sample_size=8,
        patch_size=2,
        in_channels=4,
        num_layers=1,
        attention_head_dim=width // 2,
        num_attention_heads=2,
        joint_attention_dim=8,
        caption_projection_dim=width,
        pooled_projection_dim=8,
        out_channels=4,
        pos_embed_max_size=8,
    ))


def _timm_vit(width: int) -> nn.Module:
    timm = importlib.import_module("timm.models.vision_transformer")
    return _ImageOutput(timm.VisionTransformer(
        img_size=8,
        patch_size=4,
        embed_dim=width,
        depth=1,
        num_heads=2,
        mlp_ratio=2,
        num_classes=3,
    ))


def _torchvision_resnet(width: int) -> nn.Module:
    resnet = importlib.import_module("torchvision.models.resnet")
    return resnet.ResNet(
        resnet.Bottleneck,
        [1, 1, 1, 1],
        num_classes=3,
        width_per_group=width,
    )


def _diffusers_unet(width: int) -> nn.Module:
    diffusers = importlib.import_module("diffusers")
    model = diffusers.UNet2DModel(
        sample_size=8,
        in_channels=3,
        out_channels=3,
        layers_per_block=1,
        block_out_channels=(width, 2 * width),
        down_block_types=("DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D"),
        norm_num_groups=4,
    )
    return _DiffusionOutput(model)


class _SpeechOutput(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, features, decoder_tokens):
        return self.model(input_features=features, decoder_input_ids=decoder_tokens, return_dict=False)[0]


def _whisper(train: bool) -> Callable[[int], nn.Module]:
    def build(width: int) -> nn.Module:
        transformers = importlib.import_module("transformers")
        config = transformers.WhisperConfig(
            vocab_size=32,
            num_mel_bins=4,
            d_model=width,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=2 * width,
            decoder_ffn_dim=2 * width,
            max_source_positions=4,
            max_target_positions=8,
            dropout=0.0,
            attention_dropout=0.0,
            activation_dropout=0.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            decoder_start_token_id=0,
        )
        return _SpeechOutput(transformers.WhisperForConditionalGeneration(config)).train(train)
    return build


TOKEN_INPUT = lambda _model: (torch.randint(0, 32, (2, 4)),)  # noqa: E731
PADDED_TOKEN_INPUT = lambda _model: (torch.randint(0, 32, (2, 4)),  # noqa: E731
                                     torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]))
SPEECH_INPUT = lambda _model: (torch.randn(2, 4, 8), torch.randint(0, 32, (2, 3)))  # noqa: E731
IMAGE_INPUT = lambda _model: (torch.randn(2, 3, 8, 8),)  # noqa: E731
SEQ2SEQ_INPUT = lambda _model: (torch.randint(0, 32, (2, 4)), torch.randint(0, 32, (2, 3)))  # noqa: E731
MMDIT_INPUT = lambda _model: (torch.randn(2, 4, 8, 8), torch.randn(2, 3, 8), torch.randn(2, 8),  # noqa: E731
                              torch.tensor([1.0, 2.0]))
DIFFUSION_INPUT = lambda _model: (torch.randn(2, 3, 8, 8), torch.tensor(1))  # noqa: E731

MIXTRAL = dict(num_local_experts=4, num_experts_per_tok=2, router_jitter_noise=0.0)
QWEN3_MOE = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8)
GROUPED_MM = ("tokens_per_expert: top-k dispatch from topk: histc of the member ids has no known semantics in the "
              "index algebra")
PADDING_MASK = f"attn_output: {runtime_mask_reason(['attention_mask'])}"

LAYER_DROP = ("the forward branches on a random draw (e.g. LayerDrop: `if torch.rand([]) < p`); torch reports its "
              "condition computed by rand, lt: no single graph describes both outcomes, so no trace is made (trace "
              "with the branch off, e.g. in eval mode, or write it without Python control flow)")

def _moves(names: tuple[str, ...], numerator: int, denominator: int) -> dict[str, Mono]:
    """Each parameter of ``names`` rescaled by n^(numerator/denominator)."""
    return dict.fromkeys(names, Mono.of(width=Fraction(numerator, denominator)))


# gauges (`rescaling.gauges`): Llama's final norm against the head, and its block's six rescalings with the embedding;
# a placement (`rescaling.placements`): the growing head's fixed 1/sqrt(head dim), carried by q_proj and k_proj
ROPE_LINT = ("vanishing", "gauge", "gauge", "gauge")    # nothing dead: liveness runs on the rope buffers the trace keeps
# theory: the fixed n^-1/2 against the derived n^-1 (a growing head dim) is a rescaling of q and k, n^(-1/4) each
# (their exchange split equally)
ROPE_PLACED = (_moves(tuple(f"model.model.layers.0.self_attn.{p}_proj.weight" for p in "kq"), -1, 4),)
# two bias tables with unread buckets (tied embeddings are read); a placement: the unscaled scores and the tied head's
# multipliers, carried by the k maps and the decoder's final norm
T5_LINT = ("dead", "dead", "vanishing", "gauge", "gauge")
# theory: T5 leaves the scores unscaled (1 against the derived n^-1) in all three attentions: each self-attention's q
# and k carry half, n^(-1/2) each (their exchange split equally), the cross-attention's k (its q at another depth) all
# of it, n^-1, and the tied head's fixed d_model^(-1/2) against the derived n^-1 is carried by the decoder's final
# norm at n^(-1/2)
T5_PLACED = ({**_moves((*(f"model.decoder.block.0.layer.0.SelfAttention.{p}.weight" for p in "kq"),
                        *(f"model.encoder.block.0.layer.0.SelfAttention.{p}.weight" for p in "kq")), -1, 2),
              **_moves(("model.decoder.block.0.layer.1.EncDecAttention.k.weight",), -1, 1),
              **_moves(("model.decoder.final_layer_norm.weight",), -1, 2)},)
# fixed position table (tied proj_out is read); gauges: the decoder's stream, each fc1 against its norm, the encoder's
# attention; placements: the decoder's scores and tied head (its final norm carries the head's n^-1), the encoder's
# scores
WHISPER_LINT = ("vanishing", "vanishing", "vanishing", *("gauge",) * 6)
# theory: Whisper's fixed n^-1/2 on q (derived 1) and unscaled scores (derived n^-1) rescale each self-attention's q
# (weight and bias) and k, n^(-1/4) each (their exchange split equally), and the cross-attention's k, n^(-1/2); the
# decoder's also moves the tied head (unscaled against the derived n^-1), carried by the decoder's final norm (weight
# and bias) at n^-1
WHISPER_PLACED = ({**_moves(("model.model.decoder.layer_norm.bias", "model.model.decoder.layer_norm.weight"), -1, 1),
                   **_moves(("model.model.decoder.layers.0.encoder_attn.k_proj.weight",), -1, 2),
                   **_moves(tuple(f"model.model.decoder.layers.0.self_attn.{p}" for p in (
                       "k_proj.weight", "q_proj.bias", "q_proj.weight")), -1, 4)},
                  _moves(tuple(f"model.model.encoder.layers.0.self_attn.{p}" for p in (
                      "k_proj.weight", "q_proj.bias", "q_proj.weight")), -1, 4))
# per layer, the output-like router (experts fixed in width) reads its selection margin, its logits' init, below their
# trained scale (a diagnostic); gauges in two unstacked layers: the final norm against the head, the stream's writers,
# per layer the router and gate_up_proj against post_attention_layernorm; Qwen3-MoE's q / k norms also cancel each
# projection's scale and trade their gains; no fixed multiplier: no placement
MIXTRAL_LINT, QWEN3_MOE_LINT = ("vanishing",) * 2 + ("gauge",) * 4, ("vanishing",) * 2 + ("gauge",) * 10
# SD3's one block is its last (`context_pre_only`): its text queries are dead (their rows of the joint attention are
# dropped). Gauges: the context embedding (read only through a norm), the joint softmax's q against k, v against the
# output projection; a placement: the growing heads' fixed 1/sqrt(head dim), carried by the live q and k, n^(-1/4) each
MMDIT_LINT = ("dead", "dead", *("gauge",) * 4)
MMDIT_ATTENTION = "model.transformer_blocks.0.attn."
MMDIT_SCORES = tuple(MMDIT_ATTENTION + f"{p}.{s}" for p in ("add_k_proj", "to_k", "to_q") for s in ("bias", "weight"))
MMDIT_DEAD = tuple(MMDIT_ATTENTION + f"add_q_proj.{s}" for s in ("bias", "weight"))
MMDIT_PLACED = (_moves((*MMDIT_SCORES, *MMDIT_DEAD), -1, 4),)     # the placement moves the dead queries too
# each finding's parameters and a part of its reason
MMDIT_FINDINGS = (
    *(((name,), "never reaches the loss (all of it): spatial_transform") for name in MMDIT_DEAD),
    (("model.context_embedder.bias", "model.context_embedder.weight"), "resting on: norm eps dominance"),
    (MMDIT_SCORES, "fixed multipliers"), (MMDIT_SCORES, "the loss is invariant to rescaling"),
    (tuple(MMDIT_ATTENTION + p for p in ("add_v_proj.bias", "add_v_proj.weight", "to_out.0.weight", "to_v.bias",
                                         "to_v.weight")), MMDIT_ATTENTION + "to_out.0.weight by c^-1"))

# expected: None when the model traces, else the exact rejection
CASES = (
    CorpusCase("hf_gpt2", "transformers", _gpt2, TOKEN_INPUT, {"tokens": "BT"}, None),
    CorpusCase("hf_gpt2_padding_mask", "transformers", _padded(_gpt2), PADDED_TOKEN_INPUT,
               {"tokens": "BT", "attention_mask": "BT"}, PADDING_MASK),
    CorpusCase("hf_llama", "transformers", _causal_lm("LlamaConfig"), TOKEN_INPUT, {"tokens": "BT"}, None),
    CorpusCase("hf_llama_padding_mask", "transformers", _padded(_causal_lm("LlamaConfig")), PADDED_TOKEN_INPUT,
               {"tokens": "BT", "attention_mask": "BT"}, PADDING_MASK),
    CorpusCase("hf_llama_growing_head_dim", "transformers", _llama(), TOKEN_INPUT, {"tokens": "BT"}, None,
               lint=ROPE_LINT, placed=ROPE_PLACED),
    CorpusCase("hf_llama3_rope_growing_head_dim", "transformers",
               _llama(rope_type="llama3", rope_theta=500000.0, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                      original_max_position_embeddings=4), TOKEN_INPUT, {"tokens": "BT"}, None,
               lint=ROPE_LINT, placed=ROPE_PLACED),
    CorpusCase("hf_yarn_rope_growing_head_dim", "transformers",
               _llama(rope_type="yarn", rope_theta=10000.0, factor=4.0, original_max_position_embeddings=2),
               TOKEN_INPUT, {"tokens": "BT"}, None, lint=ROPE_LINT, placed=ROPE_PLACED),
    CorpusCase("hf_linear_rope_growing_head_dim", "transformers",
               _llama(rope_type="linear", rope_theta=10000.0, factor=2.0), TOKEN_INPUT, {"tokens": "BT"}, None,
               lint=ROPE_LINT, placed=ROPE_PLACED),
    CorpusCase("hf_qwen2", "transformers", _causal_lm("Qwen2Config"), TOKEN_INPUT, {"tokens": "BT"}, None),
    CorpusCase("hf_qwen3", "transformers", _causal_lm("Qwen3Config"), TOKEN_INPUT, {"tokens": "BT"}, None),
    CorpusCase("hf_mistral_sliding", "transformers", _causal_lm("MistralConfig", sliding_window=2), TOKEN_INPUT,
               {"tokens": "BT"}, None),
    CorpusCase("hf_gemma", "transformers", _causal_lm("GemmaConfig"), TOKEN_INPUT, {"tokens": "BT"}, None),
    CorpusCase("hf_gemma3", "transformers", _causal_lm("Gemma3TextConfig", sliding_window=2), TOKEN_INPUT,
               {"tokens": "BT"}, None),
    CorpusCase("hf_mixtral", "transformers", _causal_lm("MixtralConfig", **MIXTRAL), TOKEN_INPUT, {"tokens": "BT"},
               GROUPED_MM),
    CorpusCase("hf_mixtral_batched_mm", "transformers",
               _batched_mm(_causal_lm("MixtralConfig", num_hidden_layers=2, **MIXTRAL)), TOKEN_INPUT,
               {"tokens": "BT"}, None, lint=MIXTRAL_LINT),
    CorpusCase("hf_qwen3_moe", "transformers", _causal_lm("Qwen3MoeConfig", **QWEN3_MOE), TOKEN_INPUT,
               {"tokens": "BT"}, GROUPED_MM),
    CorpusCase("hf_qwen3_moe_batched_mm", "transformers",
               _batched_mm(_causal_lm("Qwen3MoeConfig", num_hidden_layers=2, **QWEN3_MOE)), TOKEN_INPUT,
               {"tokens": "BT"}, None, lint=QWEN3_MOE_LINT),
    CorpusCase("hf_t5", "transformers", _t5, SEQ2SEQ_INPUT, {"tokens": "BT", "decoder_tokens": "BT"},
               None, lint=T5_LINT, placed=T5_PLACED),
    CorpusCase("hf_whisper", "transformers", _whisper(False), SPEECH_INPUT,
               {"features": "BCT", "decoder_tokens": "BT"}, None, lint=WHISPER_LINT, placed=WHISPER_PLACED),
    CorpusCase("hf_whisper_pretrained_table", "transformers", _whisper(False), SPEECH_INPUT,
               {"features": "BCT", "decoder_tokens": "BT"}, None, {"pretrained": True},
               WHISPER_LINT, WHISPER_PLACED),
    CorpusCase("hf_whisper_train", "transformers", _whisper(True), SPEECH_INPUT,
               {"features": "BCT", "decoder_tokens": "BT"}, LAYER_DROP),
    CorpusCase("hf_vit", "transformers", _hf_vit, IMAGE_INPUT, {"image": "BCHW"}, None),
    CorpusCase("diffusers_sd3_mmdit", "diffusers", _sd3_mmdit, MMDIT_INPUT,
               {"latent": "BCHW", "context": "BTF", "pooled": "BF", "timestep": "B"}, None,
               lint=MMDIT_LINT, placed=MMDIT_PLACED),
    CorpusCase("timm_vit", "timm", _timm_vit, IMAGE_INPUT, {"image": "BCHW"}, None),
    CorpusCase("torchvision_resnet", "torchvision", _torchvision_resnet, IMAGE_INPUT, {"x": "BCHW"}, None),
    CorpusCase("diffusers_unet", "diffusers", _diffusers_unet, DIFFUSION_INPUT, {"sample": "BCHW", "timestep": ""},
               None),
)


def _pinned(package: str) -> str:
    """The version the corpus outcomes were recorded at (`requirements-corpus.txt`)."""
    with open(Path(__file__).with_name("requirements-corpus.txt")) as pins:
        return dict(line.strip().split("==") for line in pins if "==" in line)[package]


def require_pinned(package: str) -> None:
    """Fail unless it and torch are at the versions the outcomes were recorded at."""
    importlib.import_module(package)
    for name in (package, "torch"):
        installed = importlib.metadata.version(name).split("+")[0]
        assert installed == _pinned(name), \
            f"outcomes are recorded at {name}=={_pinned(name)}, installed {installed}: install " \
            "tests/requirements-corpus.txt"


@cache
def traced_case(name: str):
    """The trace of a corpus case, built once and only read by consumers that set up fresh models."""
    case = next(case for case in CASES if case.name == name)
    return trace(case.build, case.example, (8, 16), case.layouts, **case.options)


TIED_HEAD_CASES = ("hf_gpt2", "hf_gemma", "hf_gemma3")


@cache
def _adam_rules(name):
    derivation = derive_for(traced_case(name).graph, ADAM)
    return derivation, parameterize(derivation, ADAM)


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_community_model_corpus(case, record_property):
    """Each model traces and derives Adam coefficients for every parameter, or rejects with its exact reason."""
    require_pinned(case.package)
    try:
        traced = traced_case(case.name)
    except FrontendError as error:
        record_property("status", str(error))
        assert str(error) == case.expected
        return
    record_property("status", "traced")
    assert case.expected is None
    derivation, rules = _adam_rules(case.name)
    assert set(rules) == set(traced.graph.params)
    if case.lint is not None:
        findings = lint(traced, derivation=derivation)
        assert [finding.kind for finding in findings] == list(case.lint)
        # a placement's finding names its moved parameters but the dead ones (lint projects them out)
        dead = {name for finding in findings if finding.kind == "dead" for name in finding.params}
        named = [set(finding.params) for finding in findings if finding.reason.startswith("fixed multipliers")]
        assert len(named) == len(case.placed)
        assert all(found <= set(moved) and set(moved) - found <= dead for found, moved in zip(named, case.placed))
        moved = sorted((p.moved for p in placements(derivation, ADAM).placements), key=lambda m: sorted(m))
        assert moved == list(case.placed)    # lint orders its findings by parameters


@pytest.mark.slow
def test_sd3_last_block_findings():
    require_pinned("diffusers")
    name = "diffusers_sd3_mmdit"
    findings = lint(traced_case(name), derivation=_adam_rules(name)[0])
    assert [finding.params for finding in findings] == [params for params, _ in MMDIT_FINDINGS]
    assert all(part in finding.reason for finding, (_, part) in zip(findings, MMDIT_FINDINGS))


@pytest.mark.slow
@pytest.mark.parametrize("name, fused", [("hf_gpt2", ["model.transformer.h.0.attn.c_attn.weight"]),
                                         ("hf_llama_growing_head_dim", [])])
def test_attention_projections_bind_every_slice(name, fused):
    """GPT-2's fused c_attn is split and checked (`parts`): each of its q / k / v slices binds under the one rule, so
    nothing is reported or stated; Llama's separate projections have no slices."""
    case = next(case for case in CASES if case.name == name)
    require_pinned(case.package)
    traced = traced_case(name)
    derivation = derive(traced.graph)
    assert [(s.param, s.reason) for s in sliced(traced.graph)] == [(param, None) for param in fused]
    assert not [issue for issue in derivation.issues if isinstance(issue, (NotMaximal, NotDerived))]
    assert "slice maximality unchecked" not in [s.name for s in derivation.stated]


@pytest.mark.slow
def test_gpt2_key_bias_slice_is_proved_dead_on_the_module():
    """`UserModule.live` executes GPT-2 at its example's shapes (the position axis no FX node records): softmax's shift
    invariance proves the key third of c_attn.bias dead, so the dense check refutes it, resting on exact cancellation."""
    case = next(case for case in CASES if case.name == "hf_gpt2")
    require_pinned(case.package)
    traced = traced_case(case.name)
    module = validate.UserModule(case.build, case.example, traced, *_adam_rules(case.name), inputs_are_data=True)
    bias = "model.transformer.h.0.attn.c_attn.bias"
    live = module.live()
    third = live.params[f"{bias}__0"].numel() // 3
    assert live.proved(f"{bias}__0").nonzero().flatten().tolist() == list(range(third, 2 * third))
    found = validate.dense_gradient_support(module, seeds=3)
    assert bias in found.refuted and found.failures[bias].endswith("assumes: exact cancellation")


@pytest.mark.slow
@pytest.mark.parametrize("name", TIED_HEAD_CASES)
def test_tied_head_resolves_through_every_setup_entry(name):
    """Setup at another width resolves both names for the shared embedding and groups it once under its canonical name."""
    case = next(case for case in CASES if case.name == name)
    require_pinned(case.package)
    traced = traced_case(name)
    derivation, rules = _adam_rules(name)
    scale, model = {"width": 32}, case.build(32)
    aliases = dict(model.named_parameters(remove_duplicate=False))
    tied = [n for n in aliases if traced.engine_name(n) not in rules]
    assert tied == []
    parameters = dict(model.named_parameters())
    embedding = model.model.get_input_embeddings().weight
    embedding_name = next(n for n, p in parameters.items() if p is embedding)
    head_name = "model.lm_head.weight"
    assert aliases[head_name] is embedding
    assert traced.engine_name(head_name) == traced.engine_name(embedding_name) == embedding_name
    traced.init_(model, rules, scale)
    groups = traced.param_groups(model, rules, scale, 1e-3, 1e-8, base_betas=(0.9, 0.99))
    assert [group["name"] for group in groups] == list(parameters)
    for group in groups:
        (parameter,) = group["params"]
        assert parameter is parameters[group["name"]]
    generated = codegen.generate(traced, model, rules, scale, 1e-3, 1e-8, base_betas=(0.9, 0.99),
                                 premises=coefficient_premises(derivation), numeric_scales=derivation.numeric_scales)
    assert [group["name"] for group in generated.groups] == list(parameters)
    traced.apply_multipliers(model, rules, scale)


@pytest.mark.slow
def test_gemma3_eps_dominated_norms_read_width_constant_moments():
    """Gemma 3's absolute init std (0.02) at the base width 8 puts the norms after o_proj and down_proj below eps at
    init on its example ids, which the test declares the data (`validate.norm_eps_dominance` refutes there; undeclared,
    the norms after attention are unmeasured: the ids' joint law decides them); each refuted norm's moment has symbolic
    exponent 0 on every axis and no eps crossover, so its eps regime does not change along the family. Whether the
    forward attains its scale without dominance is not checked (no moment control; findings 2026-11-09)."""
    case = next(case for case in CASES if case.name == "hf_gemma3")
    require_pinned(case.package)
    traced = traced_case(case.name)
    d, rules = _adam_rules(case.name)
    module = validate.UserModule(case.build, case.example, traced, d, rules, inputs_are_data=True)
    found = validate.norm_eps_dominance(module, seeds=1)
    ops = {op.output.name: op for op in d.graph.ops}
    assert found.refuted and not found.unmeasured
    undeclared = validate.norm_eps_dominance(replace(module, inputs_are_data=False), seeds=1)
    assert set(found.refuted) <= set(undeclared.unmeasured) and not undeclared.refuted
    for name in found.refuted:
        moment, _ = of(ops[name]).eps_moment(ops[name], [d.forward[t.name] for t in ops[name].inputs])
        assert not moment.axes and not {tensor for tensor, _ in d.eps_crossovers()} & {name}
