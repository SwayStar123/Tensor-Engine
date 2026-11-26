"""Qwen3.8-Flash-Next (docs/papers/qwen38_flash_next.md): the released HF model's and the replica's QSA refusals, and the
dense replica (`experiments/models/qwen.py`) traced along width, depth and experts, derived, and its depth law."""
import pytest
import torch

from experiments.models.qwen import QwenFlashNext
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.depth_law import depth_factors
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tests.cached import cache
from tests.propagation_prereg_shared import HELD_INIT_ISSUE, Issue
from tests.test_community_model_corpus import require_pinned

AXES = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8)}
# QSA's selection is top-k over blocks of r keys, expanded to the blocks' tokens: no keymask mode reads it (docs/todo.md)
QSA_EXPANSION = ("flatten_3: flattening into features a batch axis or a position axis whose extent grows or is read at "
                 "runtime is not modelled (only a fixed block of positions folds)")
# the released indexer loops over queries in Python and branches on each query's count of complete blocks
HF_INDEXER = (
    "FX tracing failed (symbolically traced variables cannot be used as inputs to control flow); torch.export tracing "
    "also failed: Consider annotating your code using torch._check*(). Could not guard on data-dependent expression "
    "((u0//2)) > 0 (unhinted: ((u0//2)) > 0).  (Size-like symbols: u0)\n\nconsider using data-dependent friendly APIs "
    "such as guard_or_false, guard_or_true and statically_known_true.\nCaused by: if num_complete_blocks > 0:  # "
    "transformers/models/qwen4_exp/modeling_qwen4_exp.py:727 in forward (_dynamo/variables/tensor.py:2849 in "
    "evaluate_expr)\nFor more information, run with TORCH_LOGS=\"dynamic\"\nFor extended logs when we create symbols, "
    "also add TORCHDYNAMO_EXTENDED_DEBUG_CREATE_SYMBOL=\"u0\"\nIf you suspect the guard was triggered from C++, add "
    "TORCHDYNAMO_EXTENDED_DEBUG_CPP=1\nFor more debugging help, see "
    "https://docs.google.com/document/d/1HSuTTVvYH1pTew89Rtpeu84Ht3nQEFTYhAX3Ypa_xJs/edit?usp=sharing")


def _trace(**options):
    torch.manual_seed(0)
    return trace(lambda **kw: QwenFlashNext(**kw, **options), lambda m: (torch.randint(0, 256, (2, 64)),), None,
                 {"idx": "BT"}, axes=AXES)


def _hf(width: int) -> torch.nn.Module:
    """The released `Qwen4ExpForCausalLM` at CPU size (the batched_mm experts dispatch, as the corpus's MoE cases)."""
    import transformers
    config = transformers.Qwen4ExpTextConfig(
        vocab_size=32, hidden_size=width, num_hidden_layers=4, max_position_embeddings=8, use_cache=False,
        num_attention_heads=width // 4, num_key_value_heads=1, head_dim=4, linear_num_key_heads=width // 8,
        linear_num_value_heads=width // 4, linear_key_head_dim=4, linear_value_head_dim=4,
        moe_intermediate_size=width // 4, shared_expert_intermediate_size=width // 4, num_experts=4,
        num_experts_per_tok=2, hc_lowrank=width // 8, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=4,
        indexer_budget=4, indexer_compress_ratio=2, ple_layer_ids=[2], ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=64, make_ngram_vocab_size_divisible_by=8, output_gate_type="sigmoid", eos_token_id=1,
        bos_token_id=1, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5})
    model = transformers.AutoModelForCausalLM.from_config(config)
    model.config._experts_implementation = "batched_mm"

    class Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, tokens):
            return self.model(tokens, return_dict=False)[0]
    return Logits()


@cache
def _derived():
    traced = _trace(qsa=False, gdn_layers=1)
    return traced, derive_for(traced.graph, ADAM)


def test_qsa_refuses_at_the_block_to_token_expansion():
    with pytest.raises(FrontendError) as error:
        _trace(qsa=True, gdn_layers=1)
    assert str(error.value) == QSA_EXPANSION


@pytest.mark.slow
@pytest.mark.corpus
def test_released_model_refuses_at_the_qsa_indexer():
    """The pinned transformers' model refuses at the indexer's per-query loop (the message up to torch's user stack,
    which names local paths)."""
    require_pinned("transformers")
    with pytest.raises(FrontendError) as error:
        trace(_hf, lambda m: (torch.randint(0, 32, (2, 4)),), (8, 16), {"tokens": "BT"})
    assert str(error.value).split("\n\nUser Stack")[0] == HF_INDEXER


@pytest.mark.slow
def test_dense_replica_derives_every_parameter():
    """Adam rules for every parameter; the issues are exactly each router's crossed init held (the MoE replicas'
    known issue) and nothing is unresolved."""
    traced, derivation = _derived()
    assert set(parameterize(derivation, ADAM)) == set(traced.graph.params)
    assert not derivation.unresolved
    routers = sorted(p for p in traced.graph.params if p.endswith("router.weight"))
    assert len(routers) == sum(op.kind == "route" for op in traced.graph.ops) > 0
    assert derivation.issues == [Issue(HELD_INIT_ISSUE, router) for router in routers]


@pytest.mark.slow
def test_dense_replica_has_a_depth_law_for_every_coefficient():
    """`depth_law.depth_factors` from 4 to 32 blocks: every existing coefficient's exponent is affine in the blocks'
    change sum (else it refuses), none is undetermined, and each factor's bounds are its two ends' ratios."""
    _, derivation = _derived()
    law = depth_factors(derivation, ADAM, 4, 32)
    assert law.factors and law.undetermined == ()
    for factor in law.factors.values():
        ends = sorted(8.0 ** float(e) for e in (factor.independent, factor.coherent))
        assert factor.bounds == pytest.approx(tuple(ends), rel=1e-12)
