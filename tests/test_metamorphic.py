"""The same function written another way gets the same rules (`tests.metamorphic`): each rewrite that applies to a zoo
model agrees with the model's own rules or reproduces a listed finding (`KNOWN`, which only shrinks: a listed pair
that agrees fails until it is removed)."""
import pytest
import torch

from experiments.models.deepseek import DeepSeekV41, Dims
from experiments.models.llama import Llama as ReleaseLlama
from tensor_engine import ADAM
from tensor_engine.errors import FrontendError
from tensor_engine.model_zoo.torch_models import CNN, GPT, MLP, Llama
from tests.metamorphic import REWRITES, Case, compare, rules_of


class NormMLP(torch.nn.Module):
    """A LayerNorm and an RMSNorm between projections, no residual stream."""

    def __init__(self, width):
        super().__init__()
        self.up, self.norm, self.mid, self.rms = torch.nn.Linear(16, width), torch.nn.LayerNorm(width), \
            torch.nn.Linear(width, width), torch.nn.RMSNorm(width)
        self.head = torch.nn.Linear(width, 10)

    def forward(self, x):
        return self.head(self.rms(self.mid(torch.relu(self.norm(self.up(x))))))


TOKENS = lambda m: (torch.randint(0, 64, (2, 32)),)  # noqa: E731
RELEASE_TOKENS = lambda m: (torch.randint(0, 64, (2, 16)),)  # noqa: E731
WIDTH_DEPTH = {"width": (32, 64), "depth": (1, 2)}
CASES = {
    "mlp": Case(MLP, lambda m: (torch.randn(4, 32),), {"x": "BF"}, {"width": (32, 64)}, ADAM),
    "norm_mlp": Case(NormMLP, lambda m: (torch.randn(4, 16),), {"x": "BF"}, {"width": (32, 64)}, ADAM),
    "cnn": Case(CNN, lambda m: (torch.randn(2, 3, 8, 8),), {"x": "BCHW"}, {"width": (8, 16)}, ADAM),
    "gpt": Case(lambda width, depth: GPT(width, n_layer=depth), TOKENS, {"idx": "BT"}, WIDTH_DEPTH, ADAM),
    "gpt_tied": Case(lambda width, depth: GPT(width, n_layer=depth, tied=True), TOKENS, {"idx": "BT"}, WIDTH_DEPTH,
                     ADAM),
    "llama": Case(lambda width, depth: Llama(width, n_layer=depth), TOKENS, {"idx": "BT"}, WIDTH_DEPTH, ADAM),
    # two heads growing with the width: q, k and v's own rules differ
    "gpt_heads": Case(lambda width, depth: GPT(width, n_layer=depth, head_dim=width // 2), TOKENS, {"idx": "BT"},
                      WIDTH_DEPTH, ADAM),
    # the release models (`experiments/release/arms.py`), DeepSeek's sparse MoE as the traced reference path
    "release_llama": Case(lambda width, depth: ReleaseLlama(width, depth, 64, 16, head_dim=8), RELEASE_TOKENS,
                          {"idx": "BT"}, WIDTH_DEPTH, ADAM),
    "release_deepseek": Case(lambda width, depth: DeepSeekV41(width, depth, 4, vocab=64, dims=Dims()), RELEASE_TOKENS,
                             {"idx": "BT"}, WIDTH_DEPTH, ADAM),
}

LINEARS = ("linear_matmul_t", "linear_functional", "linear_einsum", "linear_matmul")
IDENTITIES = ("identity_mul1", "identity_transpose2", "identity_reshape")
LEAVES = (*LINEARS, "split_interleaved2", "rename_opaque", "rename_swapped", *IDENTITIES)
STREAM = ("manual_norms", "split_blocked3", "split_interleaved2", "rename_opaque", "rename_swapped", "add_torch",
          "add_sum_list", "add_stack", *IDENTITIES, "identity_between_modules", "reordered", "view_forms")
# the rewrites that change each case (one changing nothing is no test of it)
APPLIES = {
    "mlp": LEAVES,
    "norm_mlp": (*LEAVES, "manual_norms"),
    "cnn": LEAVES,
    "gpt": (*LINEARS, *STREAM, "narrowed"),
    "gpt_tied": (*LINEARS, *STREAM, "narrowed", "explicit_sharing"),
    "llama": (*LINEARS, *STREAM, "fused_blocked", "fused_interleaved"),
    "gpt_heads": ("split_blocked3",),
    "release_llama": (*LINEARS, *(name for name in STREAM if name != "split_blocked3"), "fused_blocked",
                      "fused_interleaved"),
    # a sublayer unpacks its hyper-connection's tuple, which plain fx cannot with that child kept a call: no graph
    # rewrite applies (each module rewrite costs a minute: two of them)
    "release_deepseek": ("manual_norms", "split_blocked3"),
}


def _fields(sources, fields):
    return "mismatch", frozenset((source, field) for source in sources for field in fields)


# (case, rewrite) -> its outcome while a finding is open (findings_log.md 2026-11-23 "Metamorphic rewrites"): the
# refusal's message, or the (source parameter, field) pairs whose rules differ
KNOWN = {
    ("cnn", "identity_transpose2"): _fields(("conv1.bias", "conv2.bias"), (     # (d) stepped once transposed
        "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2", "status", "plain_step")),
    ("cnn", "identity_reshape"): ("refused", "reshape changes the features of a tensor whose positions come from a "
                                             "conv"),                                    # (e)
    **{(case, "manual_norms"): _fields(("h.0.c_proj.bias", "h.0.c_out.bias"), (          # (c) residual biases' init
        "init_std", "multiplier", "lr", "eps", "weight_decay")) for case in ("gpt", "gpt_tied")},
    **{(case, "split_interleaved2"): ("refused", "graph check output differs")           # (b) interleaved stack
       for case in ("gpt", "gpt_tied", "llama")},
    **{(case, name): ("refused", "no residual add found") for case in ("gpt", "gpt_tied", "llama")
       for name in IDENTITIES},                                                         # (a) an op on the stream
    **{(case, "identity_between_modules"): ("refused", "repeated block connections are not sequential")
       for case in ("gpt", "gpt_tied", "llama")},                                       # (a) an op between blocks
    ("llama", "fused_blocked"): ("refused", "is not a power law along width"),          # (f) width + fixed rows
    **{("release_llama", name): ("refused", "no residual add found") for name in IDENTITIES},             # (a)
    ("release_llama", "identity_between_modules"): ("refused", "repeated block connections are not sequential"),
    ("release_llama", "split_interleaved2"): ("refused", "graph check output differs"),                    # (b)
    ("release_deepseek", "split_blocked3"): _fields(                    # (g) a slice of row blocks' concat
        [f"{side}.0.{sub}.hc.fn.weight" for side in ("enc", "dec") for sub in ("attn", "moe")], ("eps",)),
}

# (case, rewrite) -> the coarse parameters whose fine images' rules differ, and the fine parameters an exact
# rescaling moves (`Comparison.tied`, `.moved`); none elsewhere
GAUGED = {("gpt_heads", "split_blocked3"): (("h.0.c_attn.bias", "h.0.c_attn.weight"), (
              "h.0.c_attn.parts.2.bias", "h.0.c_attn.parts.2.weight", "h.0.c_proj.weight")),     # v against c_proj
          # k's bias slice: no gradient reaches it
          **{(case, "split_blocked3"): (("h.0.c_attn.bias",), ()) for case in ("gpt", "gpt_tied")}}

FAST = [(case, name) for case in ("mlp", "norm_mlp") for name in APPLIES[case]]
SLOW = [(case, name) for case, names in APPLIES.items() for name in names if (case, name) not in FAST]


@pytest.fixture(scope="module")
def references():
    return {}


def _check(case: str, name: str, references: dict) -> None:
    if case not in references:
        references[case] = rules_of(CASES[case], CASES[case].build)
    expected = KNOWN.get((case, name), ("agrees", frozenset()))
    try:
        result = compare(CASES[case], name, references[case])
    except FrontendError as error:
        assert expected[0] == "refused" and expected[1] in str(error), error
        return
    assert result is not None, f"{name} no longer changes {case}"
    assert (result.tied, result.moved) == GAUGED.get((case, name), ((), ()))
    found = frozenset((m.source, m.field) for m in result.mismatches)
    assert (("mismatch" if found else "agrees"), found) == expected, result.mismatches


@pytest.mark.parametrize("case, name", FAST)
def test_rewrite_keeps_rules(case, name, references):
    _check(case, name, references)


@pytest.mark.parametrize("case, name", SLOW)
def test_rewrite_keeps_rules_slow(case, name, references):
    _check(case, name, references)


def test_another_model_mismatches():
    """The comparison can fire: GPT's renamed rules against those of GPT with two heads growing with the width (its
    fused q, k, v take q and k's rule)."""
    two_heads = CASES["gpt_heads"]
    result = compare(CASES["gpt"], "rename_opaque", rules_of(two_heads, two_heads.build))
    assert "h.0.c_attn.weight" in {m.source for m in result.mismatches}


def test_the_tables_name_rewrites_and_cases():
    assert set(APPLIES) == set(CASES)
    assert {name for names in APPLIES.values() for name in names} == set(REWRITES)
    assert set(KNOWN) | set(GAUGED) <= {(case, name) for case, names in APPLIES.items() for name in names}
