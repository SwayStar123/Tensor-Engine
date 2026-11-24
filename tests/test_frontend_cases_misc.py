"""Wave-7 constructs (`tests/frontend_cases_misc.py`): drawn noise, a label drop and a batch-mean loss trace to the
rules of the form the frontend already traced; token mixing, data-dependent gathers, expert-choice routing, sorts, a
SOAP spread at rank one or "auto" and a mismatched export are refused by their reason."""
import re
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
import torch.nn as nn

import tensor_engine.frontend as frontend
from tensor_engine import ADAM, TrainingScale, derive_for, export_rules, format_table, parameterize, trace
from tensor_engine.assumptions import ExactRank
from tensor_engine.calculus import Chain, Rotated
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.param_geometry import param_geometry
from tests.cached import cache
from tensor_engine.topk_dispatch import EXPERT_CHOICE as EXPERT_CHOICE_REFUSAL, NOT_ROUTING
from tests.frontend_cases_misc import (AXES, DATA, LATENT, DrawnVAE, EdgeList, ExpertChoice, KMaxPooling, LabelDrop,
                                       SoapSpreadMLP, SquaredError, TokenMixing, TokenSelection, VAE, edge_example,
                                       label_example,
                                       vae_example)
from tests.test_frontend_cases import rendered

WIDTHS = (32, 64)
TOKEN_MIXING = r"over a position axis|position axis as its channels"
EXPERT_CHOICE = r"expert-choice routing \(a top-k over the token axis per expert"


@cache
def vae(draw="input", loss="example"):
    if draw == "input":
        traced = trace(lambda width, depth: VAE(width, depth, loss), vae_example, None, {"x": "BF", "noise": "BF"},
                       axes=AXES)
    else:
        traced = trace(lambda width, depth: DrawnVAE(width, depth, draw, loss), vae_example, None, {"x": "BF"},
                       axes=AXES)
    return derive_for(traced.graph, ADAM)


@cache
def label_drop(form):
    return derive_for(trace(lambda width: LabelDrop(width, form), label_example, WIDTHS,
                            {"x": "BF", "y": "B"}).graph, ADAM)


# ----- R4: draws in the forward ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("draw", ["randn_like", "randn", "normal_"])
def test_reparameterisation_noise_drawn_in_the_forward_is_the_noise_input(draw):
    """A standard-normal draw is a data input of its traced axes: the rules of the VAE with its noise passed in."""
    assert rendered(vae(draw)) == rendered(vae())


@pytest.mark.parametrize("form", ["rand", "rand_like", "masked_fill"])
def test_a_label_drop_drawn_in_the_forward_is_another_label_input(form):
    """Replacing labels by the null class at a uniform draw's entries gives new labels, independent of the parameters:
    the rules of the dropped labels passed in."""
    assert rendered(label_drop(form)) == rendered(label_drop("input"))


@pytest.mark.parametrize("model", ["vae", "label_drop"])
def test_the_graph_check_feeds_the_module_the_traced_draw(monkeypatch, model):
    """With the module drawing afresh, the graph check sees a different function: it compares on one draw."""
    def fresh(self, func, types, args=(), kwargs=None):
        if frontend.call_key("call_function", func) in frontend.DATA_DRAWS:
            self.draws.pop(0)
        return frontend._FloatDtype.__torch_function__(self, func, types, args, kwargs)

    monkeypatch.setattr(frontend._ReplayedDraws, "__torch_function__", fresh)
    with pytest.raises(FrontendError, match="graph check output differs"):
        if model == "vae":
            trace(lambda width, depth: DrawnVAE(width, depth), vae_example, None, {"x": "BF"}, axes=AXES)
        else:
            trace(lambda width: LabelDrop(width, "rand"), label_example, WIDTHS, {"x": "BF", "y": "B"})


def test_a_replayed_draw_takes_the_dtype_the_graph_check_runs_in():
    traced = torch.randn(3)
    with frontend._ReplayedDraws([traced]):
        drawn = torch.randn(3)
    assert drawn.dtype == torch.float64 and torch.equal(drawn, traced.double())


class NoisyBlock(nn.Module):
    def __init__(self, width, noisy):
        super().__init__()
        self.noisy = noisy
        self.fc = nn.Linear(width, width)

    def forward(self, h):
        return h + self.fc(h + torch.randn_like(h) if self.noisy else h)


class Noisy(nn.Module):
    def __init__(self, width, depth, form):
        super().__init__()
        self.form = form
        self.a = nn.Linear(DATA, width)
        self.blocks = nn.ModuleList(NoisyBlock(width, form == "stacked") for _ in range(depth))
        self.b = nn.Linear(width, DATA)

    def forward(self, x):
        h = self.a(x)
        if self.form == "uniform":
            h = h + torch.rand_like(h)
        elif self.form == "literal":
            h = h + torch.randn(x.shape[0], LATENT).sum(-1, keepdim=True)
        elif self.form == "bernoulli":
            h = h * torch.bernoulli(torch.full_like(h, 0.9))
        elif self.form == "mean":
            h = h + torch.zeros_like(h).normal_(mean=1.0)
        for block in self.blocks:
            h = block(h)
        return self.b(h)


@pytest.mark.parametrize("form, message", [
    ("uniform", "rand_like draws uniform features on \\[0, 1\\): their mean 1/2 is not the sign-symmetric law"),
    ("literal", "randn sizes that are not read from traced tensors' shapes"),
    ("bernoulli", "bernoulli is a random draw the engine does not read as data .*; a dropout mask traces as "
                  "nn.Dropout"),
    ("mean", "normal_ with a mean or std other than \\(0, 1\\)"),
    ("stacked", "randn_like draws inside a repeated block of stack 'blocks': a fresh draw in every block")])
def test_a_draw_that_is_not_a_standard_data_input_is_refused_by_its_reason(form, message):
    with pytest.raises(FrontendError, match=message):
        trace(lambda width, depth=1: Noisy(width, depth, form), lambda _m: (torch.randn(8, DATA),), None, {"x": "BF"},
              axes=AXES if form == "stacked" else {"width": WIDTHS})


# ----- R17: the loss reduction ----------------------------------------------------------------------------------------

def test_a_returned_batch_mean_of_the_per_example_loss_is_the_engine_s_own_reduction():
    assert rendered(vae(loss="mean")) == rendered(vae())
    traced = {loss: trace(lambda width: SquaredError(width, loss), lambda _m: (torch.randn(8, DATA),), WIDTHS,
                          {"x": "BF"}) for loss in ("mean", "example")}
    assert rendered(derive_for(traced["mean"].graph, ADAM)) == rendered(derive_for(traced["example"].graph, ADAM))
    assert traced["mean"].batch_means == {traced["mean"].graph.return_inputs[0].name}
    assert not traced["mean"].loss_roles and traced["example"].loss_roles


@pytest.mark.parametrize("loss, message", [
    ("sum", "sum_2: a returned sum over the batch axis; the engine's step is the batch mean's"),
    ("centred", "mean_1: mean over the batch axis inside the network \\(a batch statistic outside BatchNorm\\)")])
def test_a_batch_sum_or_statistic_is_refused_by_its_reason(loss, message):
    with pytest.raises(FrontendError, match=message):
        vae(loss=loss)


def test_a_loss_returned_in_parts_states_that_only_the_first_part_is_read():
    """A tuple return's tensors after the first are compared by the graph check but not differentiated: stated, and
    the rules are not those of the summed loss."""
    stated = {s.name for s in vae(loss="tuple").stated}
    assert "first return is the loss" in stated and "first return is the loss" not in {s.name for s in vae().stated}
    assert rendered(vae(loss="tuple")) != rendered(vae())


# ----- R18, R20, R21: constructs that need a primitive ----------------------------------------------------------------

@pytest.mark.parametrize("form", ["getitem", "index_select", "gather"])
def test_a_gather_at_an_edge_list_input_is_refused_as_data_dependent(form):
    with pytest.raises(FrontendError, match=f"{form}: {form} at an integer input's values is a data-dependent gather "
                                            "or scatter \\(e.g. message passing over an edge-list input\\)"):
        trace(lambda width: EdgeList(width, form), edge_example, WIDTHS, {"x": "TF", "src": "T", "dst": "T"})


@pytest.mark.parametrize("form", ["linear", "functional", "conv1d", "matmul"])
def test_token_mixing_is_refused_as_token_mixing_in_every_spelling(form):
    with pytest.raises(FrontendError, match=f"({TOKEN_MIXING}) \\(a learned map over positions, e.g. MLP-Mixer token "
                                            "mixing\\) needs a primitive the engine does not have"):
        trace(lambda width: TokenMixing(width, form), lambda _m: (torch.randn(2, 3, 8, 8),), WIDTHS,
              {"image": "BCHW"})


@pytest.mark.parametrize("form", ["gather", "dim0", "onehot", "mask", "argsort", "threshold"])
def test_expert_choice_routing_is_refused_as_expert_choice_in_every_spelling(form):
    sort = {"argsort": "argsort: argsort of a router's scores", "threshold": "sort: sort of a router's scores"}
    with pytest.raises(FrontendError, match=f"{sort.get(form, 'topk:')}.*{EXPERT_CHOICE}") as error:
        trace(lambda width: ExpertChoice(width, form), lambda _m: (torch.randint(0, 32, (2, 4)),), (8, 16),
              {"tokens": "BT"})
    if form in sort:
        assert "a data-dependent permutation of entries along an axis, which no primitive models" in str(error.value)


@pytest.mark.parametrize("form", ["topk", "gated", "sort", "heads"])
def test_a_selection_that_routes_nothing_is_not_called_expert_choice(form):
    """A top-k or sort over the tokens of a linear map's output whose result gates or gathers no expert computation
    (k-max pooling) is no expert-choice routing; one over a head axis keeps the dispatch refusal it had."""
    message = {"topk": f"topk: {NOT_ROUTING}", "gated": f"topk: {NOT_ROUTING}",
               "sort": "sort: sort gives a data-dependent permutation of entries along an axis, which no primitive "
                       "models",
               "heads": "topk: a dispatch selects the largest scores over their last axis (the members)"}[form]
    with pytest.raises(FrontendError) as error:
        trace(lambda width: KMaxPooling(width, form), lambda _m: (torch.randint(0, 32, (2, 4)),), (8, 16),
              {"tokens": "BT"})
    assert str(error.value) == message


@pytest.mark.parametrize("form", ["prune_index", "prune_gather", "gather", "exp", "softmax"])
def test_a_token_selection_is_expert_choice_exactly_when_it_routes_a_parameterised_map(form):
    """Pruning the scorer's own input is not recognised as routing whether it indexes or gathers; a router's selection
    gathering, or gating through exp or a softmax, a projection of the tokens is expert choice in every spelling."""
    expected = f"topk: {NOT_ROUTING if form.startswith('prune') else EXPERT_CHOICE_REFUSAL}"
    with pytest.raises(FrontendError) as error:
        trace(lambda width: TokenSelection(width, form), lambda _m: (torch.randint(0, 32, (2, 4)),), (8, 16),
              {"tokens": "BT"})
    assert str(error.value) == expected


# ----- R19, E1: typed and explained refusals --------------------------------------------------------------------------

def test_soap_with_a_spread_at_rank_one_on_a_multi_use_step_is_a_derivation_refusal():
    traced = trace(lambda width: SquaredError(width), lambda _m: (torch.randn(4, DATA),), WIDTHS, {"x": "BF"})
    optimizer = Chain(Rotated(True, True, rank="one", spread=(Fraction(3, 4), Fraction(1, 5))), "soap_spread")
    with pytest.raises(DerivationError, match="rank 'one' .* read a gradient of rank 4 .*; rank='auto' is refused too "
                                              "\\(.*two-sided SOAP reads a spread or decay only in the rank-one "
                                              "regime 'one'\\), so no rank of this transform fits these counts"):
        derive_for(traced.graph, optimizer)


@cache
def soap_spread_mlp():
    """`W7_vit_ls_soap`'s traced MLP: four uses per step (batch 4), fixed along width."""
    return trace(lambda width: SoapSpreadMLP(width), lambda _m: (torch.randn(4, 8),), None, {"x": "BF"},
                 axes={"width": WIDTHS}).graph


def test_soap_spread_at_rank_auto_refuses_with_the_base_count_and_growth_apart():
    """'auto' reads the four uses as a fixed count (zero growth exponent) of base 4, not the rank-one regime: the
    refusal states that reading, and its base is the rank rank 'one''s refusal reads."""
    graph = soap_spread_mlp()
    auto = Rotated(True, True, rank="auto", spread=(Fraction(3, 4), Fraction(1, 5)))
    with pytest.raises(DerivationError) as refused:
        derive_for(graph, Chain(auto, "soap_spread"))
    with pytest.raises(DerivationError) as one:
        derive_for(graph, Chain(replace(auto, rank="one"), "soap_spread"))
    name = re.match(r"parameter (\S+): ", str(refused.value)).group(1)
    reading = auto.rank_reading(param_geometry(graph)[name])
    assert reading.rank != "one"
    assert str(refused.value) == (f"parameter {name}: Rotated rank 'auto' read {reading}: two-sided SOAP reads a "
                                  "spread or decay only in the rank-one regime 'one'")
    assert f"parameter {name}: rank 'one' " in str(one.value)
    assert f"read a gradient of rank {reading.base} at the base" in str(one.value)


def test_soap_at_rank_auto_derives_the_rules_of_the_rank_it_reads():
    """The admissible control on the same module: without a spread 'auto' derives, with every matrix's reading, the
    rules of that rank declared."""
    graph = soap_spread_mlp()
    soap = Rotated(rank="auto")
    auto = Chain(soap, "soap")
    (read,) = {soap.rank_reading(g).rank for g in param_geometry(graph).values() if not g.vector}
    declared = Chain(Rotated(rank=read if isinstance(read, str) else ExactRank(read.r)), "soap")
    assert (format_table(parameterize(derive_for(graph, auto), auto))
            == format_table(parameterize(derive_for(graph, declared), declared)))


def test_an_export_without_the_rendering_training_scale_says_which_option_differs():
    traced = trace(lambda width: SquaredError(width), lambda _m: (torch.randn(4, DATA),), WIDTHS, {"x": "BF"},
                   scale_bases={"batch": 4, "tokens": 4000})
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM, training=TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))
    with pytest.raises(ValueError, match=r"\(a.bias: lr B\^\(1/2\) D\^\(-1/2\) given, 1 rendered; .*\); the rules read "
                                         "the batch / duration axes, which only a training scale renders: pass the "
                                         "training= the rules were rendered with"):
        export_rules(derivation, rules, optimizer=ADAM, base_sizes=traced.bases)
