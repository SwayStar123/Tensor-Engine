"""Qwen3.8-Flash-Next (docs/papers/qwen38_flash_next.md): the released HF model's refusal, the replica's general
primitives (QSA's grouped top-k, GDN's derived decay bound, the n-gram embedding's window ids), and the dense replica
(`experiments/models/qwen.py`) traced along width, depth and experts, derived under Adam and the source's Muon /
AdamW split rendered structurally, with its depth law."""
import pytest
import torch

from experiments.models.qwen import BLOCK, BUDGET, NGRAM, NGRAM_HEADS, QwenFlashNext
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import WINDOW_IDS
from tensor_engine.depth_law import OP_FACTOR, depth_factors
from tensor_engine.exponents import ONE
from tensor_engine.geometry import BLOCK_UNIT_RMS
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives.act import capped, nonpositive_read
from tensor_engine.primitives.keymask import keymask
from tensor_engine.parameterization import PRODUCT_COEFFICIENTS
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tests.cached import cache
from tests.propagation_prereg_shared import HELD_INIT_ISSUE, Issue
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


def _uncertified_horizons(graph) -> list[str]:
    """findings 2026-11-26: the decay reaches 1 as softplus's input falls (in float32 exactly), so no rule establishes a
    contraction gap and each delta rule's Theta(1) horizon stays uncertified (`DeltaRule._decay_issues`)."""
    return [f"{op.output.name}: delta_rule reads a fixed memory 1 next to a decay gate whose primitive rule "
            "establishes no contraction gap: the Theta(1) decay horizon (`EFFECTIVE_MEMORY`) is not certified"
            for op in graph.ops if op.kind == "delta_rule"]


OPTIMIZERS = {"adam": ADAM, "block_unit_rms": BLOCK_UNIT_RMS}


@cache
def _derived(name: str):
    return derive_for(_traced().graph, OPTIMIZERS[name])


def test_ngram_replica_reads_its_hashed_ids_as_window_ids_and_its_gate_deviates_at_its_init_clt_scale():
    """The bigram and trigram heads' hashes of the shifted ids are lookups of one table, each fed its computed ids
    (`WINDOW_IDS`). The gate (k . RMSNorm(R)) / sqrt(d) over per-branch random keys deviates across the branches at its
    init CLT scale, exponent 0 (`copies.init_terms`; findings 2026-11-29), so every parameter derives; a target at a
    depth the probes do not vary passes setup's forward check (its reached rows' law read along the probes' axes)."""
    traced = _trace(gdn_layers=1, ngram=True)
    assert WINDOW_IDS in traced.graph.stated
    assert len([node for node in traced.integer_inputs.values() if node != "idx"]) == (NGRAM - 1) * NGRAM_HEADS
    derivation = derive_for(traced.graph, ADAM)
    (axis,) = {a for t, a in derivation.deviation if t == "sum_1"}
    assert derivation.deviation[("sum_1", axis)] == ONE
    rules = parameterize(derivation, ADAM)
    assert set(rules) == set(traced.graph.params)
    scale = {"width": 128, "depth": 2, "experts": 4}
    traced.init_(QwenFlashNext(**scale, gdn_layers=1, ngram=True), rules, scale)


@pytest.mark.slow
def test_qsa_replica_derives_with_its_selection_a_grouped_topk():
    """QSA's top K / r blocks expanded to their tokens trace as one grouped top-k keymask over the indexer's block
    scores; the replica derives every parameter, its issues and unresolved as the dense form's."""
    traced = _trace(qsa=True, gdn_layers=1)
    (grouped,) = [op for op in traced.graph.ops if op.kind == "keymask" and op.attrs["mode"] == "topk"]
    assert (grouped.attrs["count"], grouped.attrs["block"].base_size) == (BUDGET // BLOCK, BLOCK)
    assert grouped.inputs[1].producer.attrs["mode"] == "blocks"           # selected among complete earlier blocks
    derivation = derive_for(traced.graph, ADAM)
    assert set(parameterize(derivation, ADAM)) == set(traced.graph.params)
    assert derivation.unresolved == _uncertified_horizons(traced.graph)
    routers = sorted(p for p in traced.graph.params if p.endswith("router.weight"))
    held = [Issue(HELD_INIT_ISSUE, router) for router in routers]
    assert derivation.issues == _uncertified_horizons(traced.graph) + held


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
@pytest.mark.parametrize("name", ["adam", "block_unit_rms"])
def test_dense_replica_derives_every_parameter(name):
    """Rules for every parameter; the issues are exactly each router's crossed init held (the MoE replicas' known
    issue) and the unresolved are exactly the GDN decay horizons (`_uncertified_horizons`)."""
    traced, derivation = _traced(), _derived(name)
    assert set(parameterize(derivation, OPTIMIZERS[name])) == set(traced.graph.params)
    assert derivation.unresolved == _uncertified_horizons(traced.graph)
    routers = sorted(p for p in traced.graph.params if p.endswith("router.weight"))
    assert len(routers) == sum(op.kind == "route" for op in traced.graph.ops) > 0
    held = [Issue(HELD_INIT_ISSUE, router) for router in routers]
    assert derivation.issues == _uncertified_horizons(traced.graph) + held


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


@pytest.mark.slow
def test_dense_replica_has_a_depth_law_for_every_coefficient():
    """`depth_law.depth_factors` from 4 to 32 blocks: a factor for every existing coefficient and derived op
    multiplier (none undetermined, none refused as not affine in the blocks' change sum)."""
    derivation = _derived("adam")
    law = depth_factors(derivation, ADAM, 4, 32)
    coefficients = {(name, f) for name, rule in parameterize(derivation, ADAM).items() for f in PRODUCT_COEFFICIENTS
                    if getattr(rule, f) is not None} | {(op, OP_FACTOR) for op in derivation.factors}
    assert law.undetermined == {} and set(law.factors) == coefficients
