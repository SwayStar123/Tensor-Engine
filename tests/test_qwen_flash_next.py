"""Qwen3.8-Flash-Next (docs/papers/qwen38_flash_next.md): the refusals behind the replica's stand-ins and the released
HF model's, and the dense replica (`experiments/models/qwen.py`) traced along width, depth and experts, derived under
Adam and the source's Muon / AdamW split rendered structurally, with its depth law."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.models.qwen import BLOCK, BRANCHES, GatedResidual, QwenFlashNext, select_blocks
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.activations import bounded_decay
from tensor_engine.depth_law import OP_FACTOR, depth_factors
from tensor_engine.geometry import BLOCK_UNIT_RMS
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.parameterization import PRODUCT_COEFFICIENTS
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tests.cached import cache
from tests.propagation_prereg_shared import HELD_INIT_ISSUE, Issue
from tests.test_community_model_corpus import require_pinned

AXES = {"width": (64, 128), "depth": (1, 2), "experts": (4, 8)}
# QSA's selection is top-k over blocks of r keys, expanded to the blocks' tokens: no keymask mode reads it (docs/todo.md)
QSA_SELECTION = "scatter: top-k dispatch from topk: scatter of the member ids has no known semantics in the index algebra"
# the released indexer loops over queries in Python and branches on each query's count of complete blocks
HF_INDEXER = ("Caused by: if num_complete_blocks > 0:  # transformers/models/qwen4_exp/modeling_qwen4_exp.py:727 in "
              "forward")


class _Probe(nn.Module):
    """One stand-in's site: embedding -> 4 branches -> GR read -> ``part`` -> head; ``faithful`` the released form."""

    def __init__(self, width: int, part: str, faithful: bool):
        super().__init__()
        self.part, self.faithful, self.heads = part, faithful, width // 16
        self.embed, self.read = nn.Embedding(256, width), GatedResidual(width, write=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.A_log = nn.Parameter(torch.empty(self.heads).uniform_(0.01, 16).log())
        self.bias = nn.Parameter(torch.ones(self.heads))
        self.per_head = nn.Parameter(torch.randn(self.heads, 16, width) / width ** 0.5)
        self.head = nn.Linear(width, 256, bias=False)

    def forward(self, idx):
        x = self.read(self.embed(idx).unsqueeze(2).expand(-1, -1, BRANCHES, -1))
        B, T, d = x.shape
        if self.part == "decay":            # GDN's exp(-e^A softplus(W_a x + b)) against `bounded_decay`
            a = self.proj(x)[..., :self.heads] + self.bias
            decay = torch.exp(-torch.exp(self.A_log) * F.softplus(a)) if self.faithful else bounded_decay(a)
            x = x * decay.mean(-1, keepdim=True)
        elif self.part == "split":          # a per-head view after GR's mean against a per-head stack
            heads = (self.proj(x).view(B, T, self.heads, 16) if self.faithful else
                     grouped_linear(x, self.per_head))
            x = heads.reshape(B, T, d)
        else:                               # the n-gram layer's shifted token ids against no n-gram layer
            if self.faithful:
                x = x + self.embed(F.pad(idx, (1, 0))[:, :-1])
        return self.head(x)


@pytest.mark.parametrize("part, refusal", [
    ("decay", "requires a fixed O(1) initial constant"),
    ("split", "reshape changes the features of a tensor whose positions come from a conv or flatten"),
    ("ngram", "integer ids have no tensor to lay out; they enter the network only through an embedding"),
])
def test_each_stand_in_replaces_a_refused_form(part, refusal):
    """The released form refuses with its reason; the replica's stand-in traces."""
    def probe(faithful):
        torch.manual_seed(0)
        return trace(lambda width: _Probe(width, part, faithful), lambda m: (torch.randint(0, 256, (2, 16)),),
                     (64, 128), {"idx": "BT"})
    with pytest.raises(FrontendError) as error:
        probe(True)
    assert refusal in str(error.value)
    assert probe(False).graph.params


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


OPTIMIZERS = {"adam": ADAM, "block_unit_rms": BLOCK_UNIT_RMS}


@cache
def _derived(name: str):
    return derive_for(_traced().graph, OPTIMIZERS[name])


def test_qsa_selects_whole_blocks_before_expanding_them():
    """A tie at the cutoff admits one whole block, a nonfinite block none (nor does it take a rank), and the incomplete block's tail no key
    (HF `Qwen4ExpTextQSAIndexer`): exactly the selected blocks' tokens."""
    keys = 4 * BLOCK + 3                                                # 4 complete blocks and a tail of 3
    chosen = select_blocks(torch.tensor([[[5.0, 2.0, 2.0, float("-inf")]]]), 2, keys)
    visible = set(chosen[0, 0].nonzero().flatten().tolist())
    blocks = {k // BLOCK for k in visible}
    assert len(blocks) == 2 and 0 in blocks and blocks <= {0, 1, 2}
    assert visible == {k for b in blocks for k in range(b * BLOCK, (b + 1) * BLOCK)}
    few = select_blocks(torch.tensor([[[1.0, float("-inf"), float("-inf"), float("-inf")]]]), 2, keys)
    assert few[0, 0].nonzero().flatten().tolist() == list(range(BLOCK))      # fewer finite blocks than the count
    ranked_finite = select_blocks(torch.tensor([[[float("inf"), 1.0, 0.0]]]), 1, keys)
    assert ranked_finite[0, 0].nonzero().flatten().tolist() == list(range(BLOCK, 2 * BLOCK))   # +inf never ranks


@pytest.mark.parametrize("positions", [64, 65])
def test_qsa_runs_eagerly_with_an_incomplete_tail(positions):
    torch.manual_seed(0)
    assert torch.isfinite(QwenFlashNext(qsa=True, gdn_layers=1)(torch.randint(0, 256, (2, positions)))).all()


def test_qsa_refuses_at_its_block_selection():
    with pytest.raises(FrontendError) as error:
        _trace(qsa=True, gdn_layers=1)
    assert str(error.value).endswith(QSA_SELECTION)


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
    issue) and nothing is unresolved."""
    traced, derivation = _traced(), _derived(name)
    assert set(parameterize(derivation, OPTIMIZERS[name])) == set(traced.graph.params)
    assert not derivation.unresolved
    routers = sorted(p for p in traced.graph.params if p.endswith("router.weight"))
    assert len(routers) == sum(op.kind == "route" for op in traced.graph.ops) > 0
    assert derivation.issues == [Issue(HELD_INIT_ISSUE, router) for router in routers]


@pytest.mark.slow
def test_structural_split_puts_the_sources_adamw_matrices_on_muon():
    """findings 2026-11-26: the source keeps GR's W_d / W_u, the output gates and the router on AdamW (report p16);
    `BLOCK_UNIT_RMS` gives them RMS-matched Muon (the router while experts grow with width), and AdamW to the
    embedding, the head and the vectors as the source does."""
    graph = _traced().graph
    geometry = param_geometry(graph)
    transform = {name: BLOCK_UNIT_RMS._update(p, geometry[name])[0].name for name, p in graph.params.items()}
    source_adamw = [n for n in graph.params if n.endswith(("gr.down.weight", "gr.up", "read.down.weight", "read.up",
                                                           ".wz", ".wg", "router.weight"))]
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
    assert law.undetermined == () and set(law.factors) == coefficients
