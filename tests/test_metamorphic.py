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
from torch import nn

from experiments.models.deepseek import DeepSeekV41, Dims
from experiments.models.llama import Llama as ReleaseLlama
from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.errors import FrontendError
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.torch_models import CNN, GPT, MLP, Llama
from tensor_engine.parameterization import Status
from tensor_engine.rescaling import moved_rule
from tensor_engine.torch_model import GraphModel, Shape
from tests import references as ref
from tests.metamorphic import (REWRITES, Case, _in_every_build, _prepared, _rewritten_build, compare, rules_of,
                               unchecked)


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


def _lists(text: str) -> tuple[dict, dict | None]:
    """The file's lists by (case, rewrite). ``known``: the outcome while a finding is open (findings_log.md 2026-11-23
    "Metamorphic rewrites"), the refusal's message ("{number}" any number) and the op its diagnosis names (``site``:
    present in the unchecked trace, by kind, output prefix and axis), or each mismatch as [param, source, gauge,
    field, original, rewritten]. ``gauged`` (None in a version before it was listed): the coarse parameters whose fine
    images' rules differ and the fine parameters an exact rescaling moves, with their shifts (`Comparison`)."""
    data = json.loads(text)
    by_pair = lambda table: {tuple(key.split("|")): entry for key, entry in table.items()}  # noqa: E731
    return (by_pair(data["known"]), by_pair(data["gauged"])) if "known" in data else (by_pair(data), None)


KNOWN, GAUGED = _lists(KNOWN_FILE.read_text())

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
        if "site" in expected:      # the op the diagnosis names, in the trace the check refuses
            site = expected["site"]
            assert any(op.kind == site["kind"] and op.output.name.startswith(site["output"])
                       and op.attrs.get("along") == site["along"] for op in unchecked(CASES[case], name).graph.ops)
        return
    assert result is not None, f"{name} no longer changes {case}"
    assert "refused" not in expected, f"{case}, {name} no longer refused"
    assert {"tied": list(result.tied), "moved": [[p, str(m)] for p, m in result.moved]} == GAUGED.get(
        (case, name), {"tied": [], "moved": []})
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


def test_the_lists_only_shrink():
    """From the merge base with origin/master along the first-parent commits that contain it to the working tree, a
    known pair may disappear, lose mismatches or extend its refusal's message by clauses (the same refusal, more
    detail), never appear or otherwise change; a gauged pair (a waiver), once listed, may only disappear. A shallow
    clone, a missing origin/master or no version to compare against fails."""
    root = KNOWN_FILE.parents[1]
    path = KNOWN_FILE.relative_to(root).as_posix()

    def git(*args, check=True):
        return subprocess.run(["git", *args], capture_output=True, text=True, check=check, cwd=root)

    assert git("rev-parse", "--is-shallow-repository").stdout.strip() == "false", "a shallow clone has no history"
    base = git("merge-base", "HEAD", "origin/master").stdout.strip()
    # only commits holding the base: a branch's commits from before it merged the base predate the lists
    chain = [base, *(sha for sha in git("rev-list", "--first-parent", "--reverse", f"{base}..HEAD").stdout.split()
                     if git("merge-base", "--is-ancestor", base, sha, check=False).returncode == 0)]
    shown = [git("show", f"{sha}:{path}", check=False) for sha in chain]
    present = [s.returncode == 0 for s in shown]
    assert all(present[present.index(True):]) if any(present) else True, "the lists removed in a commit"
    versions = [_lists(s.stdout) for s in shown if s.returncode == 0] + [(KNOWN, GAUGED)]
    assert len(versions) > 1 or shown[0].returncode == 0, "no committed version of the lists to compare against"
    for (old_known, old_gauged), (known, gauged) in zip(versions, versions[1:]):
        for key, entry in known.items():
            assert key in old_known, f"{key} newly listed"
            refused, old = entry.get("refused"), old_known[key].get("refused")
            # an extension: the old message whole, then the engine's next clause
            assert refused == old or None not in (refused, old) and refused.startswith(old + ": "), key
            assert all(m in old_known[key].get("mismatches", []) for m in entry.get("mismatches", [])), key
        if old_gauged is not None:
            assert all(old_gauged.get(key) == entry for key, entry in gauged.items()), "a gauged pair newly listed"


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
    # a wrong lr on a slice of the tied bias that a gradient reaches
    (1, "h.0.c_attn.parts.0.bias", "unit", lambda r: {"lr": r.lr + HALF}, ("h.0.c_attn.parts.0.bias", "unit", "lr")),
    # a trained slice's eps raised while another slice keeps the fused minimum: off its own gradient's
    (1, "h.0.c_attn.parts.2.weight", "mup", lambda r: {"eps": r.eps + HALF},
     ("h.0.c_attn.parts.2.weight", "mup", "eps law")),
    # the original's rule shifted along multiplier-free coordinates (each change cancels there): off the gauge's split
    (0, "h.0.c_fc.weight", "mup", lambda r: {"multiplier": r.multiplier + HALF, "init_std": r.init_std - HALF,
                                             "lr": r.lr - HALF, "eps": r.eps + HALF,
                                             "weight_decay": r.weight_decay + HALF},
     ("h.0.c_fc.weight", "mup", "split")),
    # the multiplier alone: off the multiplier-free gauge's split; under the unit gauge, off its scale
    (1, "h.0.c_fc.weight", "mup", lambda r: {"multiplier": r.multiplier + HALF}, ("h.0.c_fc.weight", "mup", "split")),
    (1, "h.0.c_fc.weight", "unit", lambda r: {"multiplier": r.multiplier + HALF},
     ("h.0.c_fc.weight", "unit", "init_std")),
])
def test_a_perturbed_rule_mismatches(side, param, gauge, change, found, references):
    """Negative controls on an accepted rewrite (`GAUGED`): no rule under test waives its own check."""
    case = "gpt_heads"
    if case not in references:
        references[case] = rules_of(CASES[case], CASES[case].build)
    clean = compare(CASES[case], "split_blocked3", references[case])
    result = compare(CASES[case], "split_blocked3", references[case], _perturbed(side, param, gauge, change))
    assert found not in {(m.param, m.gauge, m.field) for m in clean.mismatches}
    assert found in {(m.param, m.gauge, m.field) for m in result.mismatches}, result.mismatches


RATIO = 2.0     # the width (and depth) ratio a scale exponent is executed at
factor = lambda m: m.value({axis: RATIO for axis in m.axes})  # noqa: E731


def _executed(case: Case, model: nn.Module):
    """``model`` in float64, its loss on the example and fixed targets, and each parameter's gradient RMS there (the
    eps scale at which eps matters)."""
    model = model.double()
    tokens = case.example(model)[0]
    targets = torch.randint(0, 64, tokens.shape)

    def loss(m):
        return F.cross_entropy(m(tokens).flatten(0, 1), targets.flatten())

    probe = copy.deepcopy(model)
    loss(probe).backward()
    return model, loss, {name: float(p.grad.square().mean().sqrt()) or 1e-8 for name, p in probe.named_parameters()}


def _adamw_step(model: nn.Module, loss, settings: dict) -> None:
    """One AdamW step of each parameter at its (lr, eps, weight decay)."""
    optimizer = torch.optim.AdamW([{"params": [p], "lr": lr, "eps": eps, "weight_decay": decay}
                                   for p, (lr, eps, decay) in settings.items()])
    loss(model).backward()
    optimizer.step()


def test_an_accepted_move_is_an_executed_symmetry(references):
    """`GAUGED`'s move of gpt_heads, executed: rescaling each moved parameter by its shift keeps the loss, and one
    AdamW step at the rule's lr, eps and weight decay moved by `rescaling.moved_rule` (the contract `compare` reads)
    keeps the rescaled parameters the rescaled ones and the loss the same."""
    case = CASES["gpt_heads"]
    rewrite = copy.copy(REWRITES["split_blocked3"])
    rewrite.only = _in_every_build(case, rewrite)
    built = _rewritten_build(case, rewrite)
    traced, derivation, rules = rules_of(case, built)
    if "gpt_heads" not in references:
        references["gpt_heads"] = rules_of(case, case.build)
    moved = dict(compare(case, "split_blocked3", references["gpt_heads"]).moved)
    assert [[p, str(m)] for p, m in moved.items()] == GAUGED[("gpt_heads", "split_blocked3")]["moved"]
    torch.manual_seed(0)
    model, loss, scale = _executed(case, built(width=32, depth=1))
    scaled = copy.deepcopy(model)
    shift = {name: moved.get(traced.engine_name(name), Mono.of()) for name, _ in model.named_parameters()}
    with torch.no_grad():
        for name, p in scaled.named_parameters():
            p.mul_(factor(shift[name]))
    torch.testing.assert_close(loss(scaled), loss(model), rtol=1e-12, atol=0)

    def moved_settings(name):
        rule = rules["mup"][traced.engine_name(name)]
        if rule.lr is None:
            return 0.0, 1e-8, 0.0
        law = moved_rule(rule, shift[name], ADAM, derivation.params[traced.engine_name(name)])
        return (1e-3 * factor(law["lr"] - rule.lr), scale[name] * factor(law["eps"] - rule.eps),
                0.1 * factor(law["weight_decay"] - rule.weight_decay))

    _adamw_step(model, loss, {p: (1e-3, scale[name], 0.1) if rules["mup"][traced.engine_name(name)].lr is not None
                              else (0.0, 1e-8, 0.0) for name, p in model.named_parameters()})
    _adamw_step(scaled, loss, {p: moved_settings(name) for name, p in scaled.named_parameters()})
    for name, p in model.named_parameters():
        torch.testing.assert_close(scaled.get_parameter(name), factor(shift[name]) * p, rtol=1e-9, atol=0)
    torch.testing.assert_close(loss(scaled), loss(model), rtol=1e-9, atol=0)


class _Multiplied(nn.Module):
    """A stored tensor read times a fixed multiplier."""

    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, stored):
        return self.multiplier * stored

    def right_inverse(self, value):
        return value / self.multiplier


def test_the_unit_gauge_executes_as_the_multiplier_free_rules(references):
    """gpt_heads' unit-gauge rules executed as written (each weight W = multiplier * w, AdamW stepping w at the unit
    lr, eps and weight decay) take the same step as its multiplier-free rules: the change of coordinates `compare`
    reads both in (`_canonical`), executed."""
    case = CASES["gpt_heads"]
    if "gpt_heads" not in references:
        references["gpt_heads"] = rules_of(case, case.build)
    traced, _, rules = references["gpt_heads"]
    torch.manual_seed(0)
    model, loss, scale = _executed(case, case.build(width=32, depth=1))
    unit = copy.deepcopy(model)
    stored = {}
    for name, _ in list(model.named_parameters()):
        rule = rules["unit"][traced.engine_name(name)]
        assert rules["mup"][traced.engine_name(name)].multiplier == Mono.of()
        owner, _, leaf = name.rpartition(".")
        module = unit.get_submodule(owner)
        torch.nn.utils.parametrize.register_parametrization(module, leaf, _Multiplied(factor(rule.multiplier)))
        stored[name] = module.parametrizations[leaf].original
    torch.testing.assert_close(loss(unit), loss(model), rtol=1e-12, atol=0)

    def settings(name, gauge):
        rule, plain = rules[gauge][traced.engine_name(name)], rules["mup"][traced.engine_name(name)]
        if rule.lr is None:
            return 0.0, 1e-8, 0.0
        return (1e-3 * factor(rule.lr - plain.lr), scale[name] * factor(rule.eps - plain.eps),
                0.1 * factor(rule.weight_decay - plain.weight_decay))

    multipliers = [factor(rules["unit"][traced.engine_name(name)].multiplier) for name in stored]
    moves = [x for name in stored for x in settings(name, "unit")[:1]]
    assert any(m != 1 for m in multipliers) and any(lr != 1e-3 for lr in moves if lr)     # the gauges differ here
    _adamw_step(model, loss, {p: settings(name, "mup") for name, p in model.named_parameters()})
    _adamw_step(unit, loss, {stored[name]: settings(name, "unit") for name in stored})
    for name, p in model.named_parameters():
        torch.testing.assert_close(unit.get_parameter(name.rpartition(".")[0] + ".parametrizations."
                                                      + name.rpartition(".")[2] + ".original")
                                   * factor(rules["unit"][traced.engine_name(name)].multiplier), p, rtol=1e-9, atol=0)


@pytest.mark.parametrize("name", [None, "manual_norms"])
def test_gpt_branch_biases_start_at_their_step(name, references):
    """GPT's residual-branch biases, its norms modules or written out: each starts at its own derived step (the
    non-lazy cap), CompleteP's appendix bias (`references.COMPLETEP_BRANCH_BIAS`): unit init and step inside the
    L^-1 branch, which the unit gauge's multiplier carries."""
    case = CASES["gpt"]
    if name is None and "gpt" not in references:
        references["gpt"] = rules_of(case, case.build)
    _, d, rules = references["gpt"] if name is None else rules_of(case, _rewritten_build(case, _prepared(case, name)))
    claims = ref.COMPLETEP_BRANCH_BIAS
    biases = [t.producer.param.name for op in d.graph.ops if op.kind == "residual" for t in op.inputs
              if t.producer is not None and t.producer.kind == "bias"]
    assert biases == ["h.0.c_proj.bias", "h.0.c_out.bias"]
    for bias in biases:
        derived, unit = d.params[bias], rules["unit"][bias]
        assert derived.sigma == derived.mu == claims[("bias", "update")] + claims[("branch", "multiplier")], bias
        assert (unit.init_std, unit.multiplier) == (claims[("bias", "init_std")], claims[("branch", "multiplier")])
        assert rules["mup"][bias].init_std == derived.sigma, bias


def test_cancelling_writes_witness_no_non_lazy_read_downstream():
    """Control: a frozen stream with equal and opposite residual writes (y and -y; an auxiliary loss keeps y's writer
    trained) cancels exactly at the downstream norm, executed through `GraphModel`. The stream's grown channel is only
    the writes' coherent bound there (the writes' outputs are partial), so the norm reading it gets no non-lazy row:
    it stays open in the stated 'non-lazy tensors' rather than witnessed by that upper term."""
    g = Graph()
    vocab, width, out = g.dim("vocab"), g.dim("d", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("tokens", vocab), width, "W_e"), "stream", depth=Mono.of(depth=1))
    y = g.linear(g.norm(h, "ln", gain=False), width, "W")
    h = g.residual(g.residual(h, y, "plus"), g.scale(y, Mono(), name="neg", base_factor=-1.0), "minus")
    g.loss(g.linear(g.norm(h, "read", gain=False), out, "W_out"))
    g.loss(g.linear(y, out, "W_aux"))
    g.freeze("W_e")
    d = derive_for(g, ADAM)
    shape = Shape({"vocab": 16, "d": 32, "out": 8}, {"width": 1.0, "depth": 1.0}, {"stream": 2})
    model = GraphModel(g, d, parameterize(d, ADAM), shape).double()
    tokens = torch.randint(0, 16, (4, 8), generator=torch.Generator().manual_seed(0))
    logits, before = model(tokens, record=True)
    sum(F.cross_entropy(z.flatten(0, -2), tokens.flatten() % 8) for z in logits).backward()
    torch.optim.Adam([p for p in model.parameters() if p.grad is not None], lr=1e-2).step()
    _, after = model(tokens, record=True)
    moved = [(a - b).abs().max().item() for a, b in zip(after["plus"], before["plus"])]
    assert max(moved) > 1e-3, moved                     # the auxiliary loss trains the last block's writer
    (read_before,), (read_after,) = before["read"], after["read"]
    assert (read_after - read_before).abs().max().item() < 1e-12 * max(moved)     # the writes cancel at the read
    built = d.desiderata_built if d.desiderata_built is not None else d.desiderata_builder()
    assert not [row for row in built if row.family == "non_lazy" and row.why.startswith("read'")]
    (open_members,) = [s.statement for s in d.stated if s.name == "non-lazy tensors"]
    assert "read" in d.unattained_non_lazy() and "read" in open_members.partition(".")[0].split("; ")


def _writes(kind: str):
    """A stream read by a downstream norm (``read``) whose writes cancel exactly; the writer y reads a graph input and
    an auxiliary loss trains it. y and -y; frozen maps W and -W of y (values the graph does not see); one tied
    projection of a graph input, P(x) and -P(x), the sign after the second call; one gain shared by both, the sign
    after the second; a write cancelling a re-read of the stream (h1 = h0 + y, then -h1 and a fixed c, so the read is
    c), with a frozen start and with a trained one; a write tied to the start's own map, -(W_e x), then c. ``"one"``:
    a single write, the positive control (``"start one"``: its start trained; ``"mapped start"``: a trained start and
    one frozen map M of the stream, h0 + M h0, cancelling only where M = -I)."""
    g = Graph()
    vocab, width, out = g.dim("vocab"), g.dim("d", width=1), g.dim("out")
    tokens = g.input("tokens", vocab)
    h = g.stream(g.linear(tokens, width, "W_e"), "stream", depth=Mono.of(depth=1))
    y = g.linear(g.input("side", vocab), width, "W")

    def negated(t):
        return g.scale(t, Mono(), name="neg", base_factor=-1.0)

    def fixed(t):
        written = g.residual(t, g.linear(g.input("fixed", vocab), width, "C"), "c")
        g.freeze("C")
        return written
    if kind in ("re-read", "start re-read"):
        h = g.residual(h, y, "plus")
        h = fixed(g.residual(h, negated(h), "minus"))
    elif kind == "mapped start":
        h = g.residual(h, g.linear(h, width, "M"), "plus")
    elif kind == "tied start":
        h = fixed(g.residual(h, negated(g.linear(tokens, width, "W_e_again", shared="W_e")), "minus"))
    else:
        first, second = {
            "one": lambda: (y, None),
            "start one": lambda: (y, None),
            "negated": lambda: (y, negated(y)),
            "frozen maps": lambda: (g.linear(y, width, "M"), g.linear(y, width, "M_neg")),
            "tied projection": lambda: (g.linear(g.input("x", vocab), width, "P"),
                                        negated(g.linear(g.input("x2", vocab), width, "P_again", shared="P"))),
            "shared gain": lambda: (g.gain(y, "ga", (width,), "G"), negated(g.gain(y, "gb", (width,), "G")))}[kind]()
        h = g.residual(h, first, "plus")
        if second is not None:
            h = g.residual(h, second, "minus")
    g.loss(g.linear(g.norm(h, "read", gain=False), out, "W_out"))
    g.loss(g.linear(y, out, "W_aux"))
    g.freeze(*(name for name in ("W_e", "M", "M_neg") if name in g.params
               and (name != "W_e" or kind not in ("start one", "mapped start", "start re-read", "tied start"))))
    return g


def _read_rows(g):
    d = derive_for(g, ADAM)
    built = d.desiderata_built if d.desiderata_built is not None else d.desiderata_builder()
    return d, [row for row in built if row.family == "non_lazy" and row.why.startswith("read'")]


# the cancelling writes no other rule types partial (elsewhere a map's action on y's change is `propagation_split`'s
# upper bound, or a residual re-reading its own stream reads its tie upper): there the stream's accumulation check
# alone guards; the start carry's meeting guards the trained-start cases
SOLE = ("negated", "tied projection", "shared gain")
START = ("start re-read", "tied start")


@pytest.mark.parametrize("kind", ["negated", "frozen maps", "tied projection", "shared gain", "re-read", *START])
def test_cancelling_writes_witness_no_non_lazy_read(kind, monkeypatch):
    """The control above with writes that cancel (`_writes`): the stream's accumulated change is their sum, so its
    change variables are an upper bound only (`solve._accumulation_checked`), and a write copying the start carry's
    source meets it (`solve._copy_sources`): the downstream norm gets no non-lazy row and stays open. One write keeps
    the row. With the check disabled the wrong row appears where it alone guards (`SOLE`); elsewhere a write, or the
    residual adding it, is partial by its own rule as well."""
    assert _read_rows(_writes("one"))[1]
    d, rows = _read_rows(_writes(kind))
    assert not rows
    (open_members,) = [s.statement for s in d.stated if s.name == "non-lazy tensors"]
    assert "read" in d.unattained_non_lazy() and "read" in open_members.partition(".")[0].split("; ")
    from tensor_engine import solve
    if kind in START:
        assert "read" not in d.carried_reads        # the write copies the start carry's source: withheld
        monkeypatch.setattr(solve, "_copy_sources", lambda t: frozenset())
        assert _read_rows(_writes(kind))[1]
        return
    monkeypatch.setattr(solve, "_accumulation_checked", lambda graph, stream: True)
    unchecked, rows = _read_rows(_writes(kind))
    writes = {t.name for op in unchecked.graph.ops if op.kind == "residual" for t in (op.output, *op.inputs[1:])}
    assert bool(rows) == (kind in SOLE) and (kind in SOLE or writes & set(unchecked.unattained_delta))


@pytest.mark.parametrize("kind", ["start one", "mapped start"])
def test_a_start_carry_reaches_a_read_its_writes_do_not_cancel(kind):
    """The positive control of the start cases: a trained start with one write (y, or a frozen map of the stream: a
    parameter's map is no copy, `solve._copy_sources`) carries its change to the read, its writes' noncancellation
    stated."""
    d = derive_for(_writes(kind), ADAM)
    assert "read" in d.carried_reads and _read_rows(_writes(kind))[1]
    (uncancelled,) = [s.statement for s in d.stated if s.name == "attained change not cancelled"]
    assert "read (non-lazy, its stream stream's start change)" in uncancelled


class _Cuts(nn.Module):
    """A bounded slice of the positions (the input's size) and one of the features (the build's)."""

    def __init__(self, width):
        super().__init__()
        self.width, self.a = width, nn.Linear(16, width)

    def forward(self, x):
        return self.a(x)[:, :2][..., :self.width // 2]


def test_narrowing_keeps_a_bounded_slice_of_an_input_sized_axis():
    """x[:, :2] on the positions clips a shorter input where torch.narrow would raise: only the feature cut, whose
    extent the build fixes (it varies across builds), is narrowed."""
    case = Case(_Cuts, lambda m: (torch.randn(2, 4, 16),), {"x": "BF"}, {"width": (32, 64)}, ADAM)
    assert _prepared(case, "narrowed").only == {("_Cuts", "getitem_1")}
