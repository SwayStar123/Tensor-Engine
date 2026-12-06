"""Qwen3.8-Flash-Next (docs/papers/qwen38_flash_next.md): the released HF model's refusal, the replica's general
primitives (QSA's grouped top-k, GDN's derived decay bound), and the dense replica (`experiments/models/qwen.py`) traced
along width, depth and experts, with the source's Muon / AdamW split rendered structurally."""
import pytest
import torch

from experiments.models.qwen import BLOCK, QwenFlashNext
from tensor_engine.geometry import BLOCK_UNIT_RMS
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives.act import capped, nonpositive_read
from tensor_engine.primitives.keymask import keymask
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tests.cached import cache
from tests.test_community_model_corpus import require_pinned

AXES = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8)}
# the released indexer loops over queries in Python and branches on each query's count of complete blocks
HF_INDEXER = ("Caused by: if num_complete_blocks > 0:  # transformers/models/qwen4_exp/modeling_qwen4_exp.py:727 in "
              "forward")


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
def _traced():
    return _trace(gdn_layers=1)


def test_gdn_decay_is_bounded_by_its_composition():
    """GDN's exp(-e^A softplus(W_a x + b)) in its released form: -e^A softplus(.) is nonpositive at every step, so exp
    reads a nonpositive input (`assumptions.nonpositive_input`) and is capped in (0, 1] (no `bounded_decay`)."""
    (decay,) = [op.inputs[op.attrs["slots"].index("decay")].producer for op in _traced().graph.ops
                if op.kind == "delta_rule"]
    assert decay.attrs["fn"] == "exp" and nonpositive_read(decay) and capped(decay.output)


def test_qsa_selects_whole_blocks_before_expanding_them():
    """The grouped top-k the replica's QSA reads (`keymask`): a tie at the cutoff admits one whole block, a nonfinite
    block none (nor a rank), and the incomplete block's tail no key (HF `Qwen4ExpTextQSAIndexer`)."""
    keys = 4 * BLOCK + 3                                                # 4 complete blocks and a tail of 3
    scores = torch.zeros(1, 1, 1, keys)

    def visible(block_scores, count=2):
        out = keymask(scores, "topk", count=count, block=BLOCK, selector=torch.tensor([[block_scores]]))
        return set(torch.isfinite(out[0, 0, 0]).nonzero().flatten().tolist())
    tied = visible([5.0, 2.0, 2.0, float("-inf")])
    blocks = {k // BLOCK for k in tied}
    assert len(blocks) == 2 and 0 in blocks and blocks <= {0, 1, 2}
    assert tied == {k for b in blocks for k in range(b * BLOCK, (b + 1) * BLOCK)}
    assert visible([1.0, float("-inf"), float("-inf"), float("-inf")]) == set(range(BLOCK))
    assert visible([float("inf"), 1.0, 0.0, float("nan")], count=1) == set(range(BLOCK, 2 * BLOCK))


@pytest.mark.parametrize("positions", [64, 65])
def test_qsa_runs_eagerly_with_an_incomplete_tail(positions):
    torch.manual_seed(0)
    assert torch.isfinite(QwenFlashNext(qsa=True, gdn_layers=1)(torch.randint(0, 256, (2, positions)))).all()


@pytest.mark.slow
@pytest.mark.corpus
def test_released_model_refuses_at_the_qsa_indexer():
    """The pinned transformers' model refuses at the indexer's per-query loop."""
    require_pinned("transformers")
    with pytest.raises(FrontendError) as error:
        trace(_hf, lambda m: (torch.randint(0, 32, (2, 4)),), (8, 16), {"tokens": "BT"})
    assert HF_INDEXER in str(error.value)


@pytest.mark.slow
def test_structural_split_puts_the_sources_adamw_matrices_on_muon():
    """findings 2026-11-26: the source keeps GR's W_d / W_u, the output gates and the router on AdamW (report p16);
    `BLOCK_UNIT_RMS` gives them RMS-matched Muon (the router while experts grow with width), and AdamW to the
    embedding, the head and the vectors as the source does."""
    graph = _traced().graph
    geometry = param_geometry(graph)
    transform = {name: BLOCK_UNIT_RMS._update(p, geometry[name])[0].name for name, p in graph.params.items()}
    source_adamw = [n for n in graph.params if n.endswith(("gr.down.weight", "gr.up.weight", "read.down.weight",
                                                           "read.up.weight", ".wz.weight", ".wg.weight",
                                                           "router.weight"))]
    assert source_adamw and {transform[n] for n in source_adamw} == {"muon_rms"}
    vectors = [n for n, p in graph.params.items() if not p.is_matrix]
    assert {transform[n] for n in vectors + ["embed.weight", "head.weight"]} == {"adam"}


