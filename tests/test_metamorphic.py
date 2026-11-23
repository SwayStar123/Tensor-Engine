"""The same function written another way gets the same rules (`tests.metamorphic`): each rewrite that applies to a zoo
or release model agrees with the model's own rules or reproduces a listed finding (`KNOWN`, from
`metamorphic_known.json`: a listed pair that agrees fails until it is removed, and the list only shrinks)."""
import copy
import json
import re
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from experiments.models.deepseek import DeepSeekV41, Dims
from experiments.models.llama import Llama as ReleaseLlama
from tensor_engine import ADAM, Mono
from tensor_engine.errors import FrontendError
from tensor_engine.model_zoo.torch_models import CNN, GPT, MLP, Llama
from tensor_engine.parameterization import Status
from tensor_engine.rescaling import moved_rule
from tests.metamorphic import REWRITES, Case, _in_every_build, _rewritten_build, compare, rules_of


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


KNOWN_FILE = Path(__file__).with_name("metamorphic_known.json")


def _known(text: str) -> dict:
    """(case, rewrite) -> its outcome while a finding is open (findings_log.md 2026-11-23 "Metamorphic rewrites"): the
    refusal's message ("{number}" any number), or each mismatch as [param, source, gauge, field, original, rewritten]."""
    return {tuple(key.split("|")): entry for key, entry in json.loads(text).items()}


KNOWN = _known(KNOWN_FILE.read_text())

# (case, rewrite) -> the coarse parameters whose fine images' rules differ, and the fine parameters an exact
# rescaling moves with their shifts (`Comparison.tied`, `.moved`); none elsewhere
QUARTER = Mono.of(width=Fraction(1, 4))
GAUGED = {("gpt_heads", "split_blocked3"): (("h.0.c_attn.bias", "h.0.c_attn.weight"), (     # v against c_proj
              ("h.0.c_attn.parts.2.bias", QUARTER), ("h.0.c_attn.parts.2.weight", QUARTER),
              ("h.0.c_proj.weight", -QUARTER))),
          # k's bias slice: no gradient reaches it
          **{(case, "split_blocked3"): (("h.0.c_attn.bias",), ()) for case in ("gpt", "gpt_tied")}}

FAST = [(case, name) for case in ("mlp", "norm_mlp") for name in APPLIES[case]]
SLOW = [(case, name) for case, names in APPLIES.items() for name in names if (case, name) not in FAST]


@pytest.fixture(scope="module")
def references():
    return {}


def _refusal(pattern: str) -> re.Pattern:
    return re.compile(re.escape(pattern).replace(re.escape("{number}"), r"[0-9.e+-]+"))


def _check(case: str, name: str, references: dict) -> None:
    if case not in references:
        references[case] = rules_of(CASES[case], CASES[case].build)
    expected = KNOWN.get((case, name), {})
    try:
        result = compare(CASES[case], name, references[case])
    except FrontendError as error:
        assert "refused" in expected and _refusal(expected["refused"]).fullmatch(str(error)), error
        return
    assert result is not None, f"{name} no longer changes {case}"
    assert "refused" not in expected, f"{case}, {name} no longer refused"
    assert (result.tied, result.moved) == GAUGED.get((case, name), ((), ()))
    found = sorted([m.param, m.source, m.gauge, m.field, m.original, m.rewritten] for m in result.mismatches)
    assert found == expected.get("mismatches", []), found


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


def test_known_only_shrinks():
    """Against the merge base with origin/master, a listed pair may disappear or lose mismatches, never appear or
    change (the base has no list before the suite lands)."""
    base = subprocess.run(["git", "merge-base", "HEAD", "origin/master"], capture_output=True, text=True, check=True,
                          cwd=KNOWN_FILE.parent).stdout.strip()
    path = KNOWN_FILE.relative_to(KNOWN_FILE.parents[1]).as_posix()
    shown = subprocess.run(["git", "show", f"{base}:{path}"], capture_output=True, text=True, cwd=KNOWN_FILE.parent)
    old = _known(shown.stdout) if shown.returncode == 0 else None
    if old is None:
        assert "does not exist" in shown.stderr or "exists on disk, but not in" in shown.stderr, shown.stderr
        return
    for key, entry in KNOWN.items():
        assert key in old, f"{key} is not listed at {base}"
        assert entry.get("refused") == old[key].get("refused"), key
        assert all(m in old[key].get("mismatches", []) for m in entry.get("mismatches", [])), key


HALF = Mono.of(width=Fraction(1, 2))


def _perturbed(side: int, param: str, gauge: str, change):
    """A `compare` hook: ``param``'s rule under ``gauge`` on ``side`` (0 the original, 1 the rewrite) changed."""
    def perturb(*tables):
        tables = list(tables)
        table = {g: dict(rules) for g, rules in tables[side].items()}
        table[gauge][param] = replace(table[gauge][param], **change(table[gauge][param]))
        tables[side] = table
        return tables
    return perturb


@pytest.mark.parametrize("side, param, gauge, change, found", [
    # an accepted move's rule, under the unit gauge
    (1, "h.0.c_proj.weight", "unit", lambda r: {"lr": r.lr + HALF}, ("h.0.c_proj.weight", "unit", "lr")),
    # the fused eps, against the smallest trained slice's
    (0, "h.0.c_attn.weight", "mup", lambda r: {"eps": r.eps + HALF}, ("h.0.c_attn.parts.0.weight", "mup", "fused eps")),
    # the query bias reported unstepped, though an executed gradient reaches it
    (1, "h.0.c_attn.parts.0.bias", "mup", lambda r: {"lr": None, "status": Status.UNSTEPPED},
     ("h.0.c_attn.parts.0.bias", "mup", "status")),
])
def test_a_perturbed_rule_mismatches(side, param, gauge, change, found, references):
    """Negative controls on an accepted rewrite (`GAUGED`): no rule under test waives its own check."""
    case = "gpt_heads"
    if case not in references:
        references[case] = rules_of(CASES[case], CASES[case].build)
    result = compare(CASES[case], "split_blocked3", references[case], _perturbed(side, param, gauge, change))
    assert found in {(m.param, m.gauge, m.field) for m in result.mismatches}, result.mismatches


def test_an_accepted_move_is_an_executed_symmetry(references):
    """`GAUGED`'s move of gpt_heads, executed: rescaling each moved parameter by its shift (at width ratio 2) keeps
    the loss, and one AdamW step at the rule's lr, eps and weight decay moved by `rescaling.moved_rule` (the contract
    `compare` reads) keeps the rescaled parameters the rescaled ones and the loss the same."""
    case = CASES["gpt_heads"]
    rewrite = copy.copy(REWRITES["split_blocked3"])
    rewrite.only = _in_every_build(case, rewrite)
    built = _rewritten_build(case, rewrite)
    traced, derivation, rules = rules_of(case, built)
    moved = dict(GAUGED[("gpt_heads", "split_blocked3")][1])
    factor = lambda m: m.value({axis: 2.0 for axis in m.axes})  # noqa: E731
    torch.manual_seed(0)
    model = built(width=32, depth=1).double()
    tokens = case.example(model)[0]
    targets = torch.randint(0, 64, tokens.shape)
    scaled = copy.deepcopy(model)
    torch_names = {traced.engine_name(name): name for name, _ in model.named_parameters()}
    with torch.no_grad():
        for name, shift in moved.items():
            scaled.get_parameter(torch_names[name]).mul_(factor(shift))

    def loss(m):
        return F.cross_entropy(m(tokens).flatten(0, 1), targets.flatten())

    torch.testing.assert_close(loss(scaled), loss(model), rtol=1e-12, atol=0)

    def step(m, move: bool):
        groups = []
        for name, p in m.named_parameters():
            engine = traced.engine_name(name)
            lr, eps, decay = 1e-3, 1e-8, 0.1
            if move and engine in moved:
                rule = rules["mup"][engine]
                law = moved_rule(rule, moved[engine], ADAM, derivation.params[engine])
                lr, eps = lr * factor(law["lr"] - rule.lr), eps * factor(law["eps"] - rule.eps)
                decay *= factor(law["weight_decay"] - rule.weight_decay)
            groups.append({"params": [p], "lr": lr, "eps": eps, "weight_decay": decay})
        optimizer = torch.optim.AdamW(groups)
        loss(m).backward()
        optimizer.step()

    step(model, False)
    step(scaled, True)
    for name, p in model.named_parameters():
        f = factor(moved.get(traced.engine_name(name), Mono.of()))
        torch.testing.assert_close(scaled.get_parameter(name), f * p, rtol=1e-9, atol=0)
    torch.testing.assert_close(loss(scaled), loss(model), rtol=1e-9, atol=0)
