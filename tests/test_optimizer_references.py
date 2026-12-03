"""The calculus optimizers' paper records (`tests/references.py`) against the engine's derivation: each field agrees, or
its mismatch is a `KNOWN_DISAGREEMENTS` entry."""
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import (ADAFACTOR, ADAM, ADAM_MINI, ADAMUON, ADEMAMIX, LAMB, LARS, LION, MARS, MUON, NORMUON,
                           Elementwise, Mono, Orthogonal, TrainingScale, Undetermined, derive_for, parameterize)
from tensor_engine.calculus import (Chain, Grafted, Kronecker, MemoryClass, MemoryClocks, transform_rule_data,
                                    with_settings)
from tensor_engine.dual import Dual
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.relative import Relative
from tensor_engine.sde import H, schedule
from tensor_engine.update_norms import NORMUON_STEP
from tests import references as ref
from tests.cached import copied
from tests.fixed_filter import filtered_noise

HIDDEN = ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down")
VECTORS = ("ln_attn", "ln_mlp", "q_norm", "k_norm", "ln_f")
ROLES = {"input": "embed", "hidden": "W_q", "output": "unembed"}
SCALE = TrainingScale(Mono.of(tokens="-1/2"), Mono(), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                      mean_noise_ratio=1)      # the iso-horizon family
QUANTITIES = ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


# keyed on the optimizer's identity: a freshly built optimizer misses
@copied
def _default_rules(optimizer):
    return parameterize(derive_for(deep_transformer(), optimizer), optimizer)


def _rules(optimizer, graph, **kwargs):
    return parameterize(derive_for(graph, optimizer, **kwargs), optimizer)


def _one(values):
    """The single value of a collection the record claims for every member."""
    values = set(values)
    assert len(values) == 1, f"members differ: {values}"
    return values.pop()


def _schedule(optimizer, **kwargs):
    result = ref.at_matched_horizon(optimizer.transform, SCALE, **kwargs)
    return {quantity: getattr(result, quantity) for quantity in QUANTITIES}


def _batch(scale, fixed):
    """The batch exponent with ``fixed`` ("tokens" or "steps", steps ~ D / B) held constant."""
    if isinstance(scale, Undetermined):
        return scale
    return Mono.of(batch=scale.get("batch") + (scale.get("tokens") if fixed == "steps" else 0))


def _same(difference):
    """A zero exponent difference is the category "same" (the value set equal to its reference's)."""
    return "same" if difference == Mono() else difference


def _key(field):
    return field if isinstance(field, tuple) else (field,)


def _compare(name, engine, record_name=None):
    """Every field of the record the engine has a coefficient for (`NOT_ENGINE_COEFFICIENTS` lists the others);
    `record_name` (default `name`) picks the record, and `name` alone keys the disagreements (so a variant of a record
    exists only as a disagreement key)."""
    record_name = record_name or name
    record = {**ref.PAPER_CLAIM_RECORDS, **ref.PRO_ANSWER_CLAIMS, **ref.LITERATURE_BATCH_DURATION}[record_name]
    absent = {key[1:] for key in ref.NOT_ENGINE_COEFFICIENTS if key[0] == record_name}
    assert absent <= {_key(field) for field in record}, f"{name}: stale non-coefficients"
    assert engine.keys() == {field for field in record if _key(field) not in absent}
    known = {key[1:] for key in ref.KNOWN_DISAGREEMENTS if key[0] == name}
    for field, claim in engine.items():
        assert (engine[field] != record[field]) == (_key(field) in known), \
            f"{name}/{field}: engine {engine[field]}, paper {record[field]}"
    assert known <= {_key(field) for field in engine}, f"{name}: stale entries"


def test_adam_mini_derives_adamw_exponents():
    """Same hyperparameters as AdamW: every parameter's lr and eps and every schedule exponent are AdamW's."""
    mini, adam = _default_rules(ADAM_MINI), _default_rules(ADAM)
    mini_schedule, adam_schedule = _schedule(ADAM_MINI), _schedule(ADAM)
    _compare("ADAM_MINI_OVER_ADAMW", {
        "lr": _same(_one(mini[name].lr - adam[name].lr for name in adam)),
        "eps": _same(_one(mini[name].eps - adam[name].eps for name in adam)),
        **{beta: _same(mini_schedule[beta] - adam_schedule[beta]) for beta in ("one_minus_beta1", "one_minus_beta2")},
    })
    assert mini_schedule == adam_schedule


def test_adamuon_hidden_lr_against_the_adam_vectors():
    adamuon, adam = _default_rules(ADAMUON), _default_rules(ADAM)
    _compare("ADAMUON_LR", {
        "hidden_over_adam_vectors": _same(_one(adamuon[name].lr - adam[vector].lr
                                               for name in HIDDEN for vector in VECTORS)),
    })
    assert _one(adamuon[name].lr for name in HIDDEN) == Mono.of(width="-1/2")


def test_grafted_hidden_lr_against_its_norms():
    """Q1#Q2 at rank one, the paper's Theta(1)-stable-rank premise, against Q1 alone (`Grafted`)."""
    q1 = Chain(Elementwise(damped=False), "signum")
    norm = _default_rules(q1)
    rules = _rules(Chain(Grafted(Elementwise(damped=False), Kronecker(rank="one")), "signum#shampoo_one"),
                   deep_transformer())
    _compare("GRAFTING_LR", {"hidden_over_q1_rank_one": _one(rules[name].lr - norm[name].lr for name in HIDDEN)})


def _normuon_and_adam_hidden_lr(graph, normuon=NORMUON):
    rules = [_rules(optimizer, graph, init_independent_of=("depth",)) for optimizer in (normuon, ADAM)]
    return tuple(_one(rule[name].lr for name in HIDDEN) for rule in rules)


def test_normuon_hidden_depth_lr_of_the_engine_derivation():
    """The engine's own depth desideratum (no imposed branch multiplier): the paper's L^-1/2 is a known disagreement."""
    normuon, _ = _normuon_and_adam_hidden_lr(deep_transformer(biases=True))
    _compare("NORMUON_LR", {"hidden_depth": Mono.of(depth=normuon.get("depth"))})


def test_normuon_lr_given_depth_mup_branches():
    """With Depth-muP's L^-1/2 branches imposed (the paper's parameterization, an input) the derived NorMuon lr has the
    paper's depth part at any gradient rank; at rank one it is Adam's (its update acts on its input like Adam's)."""
    graph = deep_transformer(branch_scale=Mono.of(depth="-1/2"), biases=True)
    rank_one = Chain(with_settings(NORMUON_STEP, rank="one"), "normuon_rank_one")
    lrs = {normuon: _normuon_and_adam_hidden_lr(graph, normuon) for normuon in (NORMUON, rank_one)}
    for lr, _ in lrs.values():
        assert Mono.of(depth=lr.get("depth")) == ref.NORMUON_LR["hidden_depth"]
    lr, adam = lrs[rank_one]
    assert lr == adam


def test_lamb_and_lars_batch_rules():
    """Fixed epochs: their betas are fixed (fixed memory); LAMB's square-root lr is undetermined in the engine, at
    base betas that decide its filter's side."""
    lamb, lars = (_schedule(optimizer, betas=(0.9, 0.999)) for optimizer in (LAMB, LARS))
    assert isinstance(lamb["lr"], Undetermined) and "underived" in lamb["lr"].reason
    _compare("LAMB_BATCH", {quantity: _batch(lamb[quantity], "tokens") for quantity in ref.LAMB_BATCH})
    _compare("LARS_BATCH", {"one_minus_beta1": _batch(lars["one_minus_beta1"], "tokens")})


def test_ademamix_slow_clock():
    """1 - beta3 = (1 - beta1) / memory in the executed mixture, so it scales as 1 - beta1 (~ B / D)."""
    mix = ADEMAMIX.transform
    slow = [1 - mix.mixture(mix.warmup, 1 - fast)[1] for fast in (0.1, 0.01)]
    assert slow[0] / slow[1] == pytest.approx(10)
    _compare("ADEMAMIX_CLOCKS", {"one_minus_beta3": _schedule(ADEMAMIX)["one_minus_beta1"]})


def test_mars_batch_study_at_fixed_steps():
    engine = _schedule(MARS)
    _compare("MARS_FIXED_STEPS", {quantity: _same(_batch(engine[quantity], "steps"))
                                  for quantity in ref.MARS_FIXED_STEPS
                                  if ("MARS_FIXED_STEPS", quantity) not in ref.NOT_ENGINE_COEFFICIENTS})


def test_adafactor_box_departures():
    """The box's momentum-free step and its t^-0.8 decay against the shipped Adafactor's slow-clock schedule."""
    engine = _schedule(ADAFACTOR)
    _compare("ADAFACTOR_BOX", {"one_minus_beta1": engine["one_minus_beta1"],
                               "one_minus_beta2_last_step": engine["one_minus_beta2"]})


def test_adafactor_box_constants():
    """eps1 is the shipped Adafactor's eps; rho is the lr of Algorithm 4's relative step (`Relative`, unnormalised)."""
    adafactor = _default_rules(ADAFACTOR)
    relative = _default_rules(Chain(Relative(ADAFACTOR.transform, normalised=False), "adafactor_relative"))
    _compare("ADAFACTOR_HP", {
        (role, quantity): value
        for role, name in ROLES.items()
        for quantity, value in (("eps1", adafactor[name].eps), ("relative_step", relative[name].lr))
    })


def _scg_engine(result):
    """SCG's decay beta is the decoupled decay per step (lr * wd); alpha is 1 - beta1."""
    return {"fw_stepsize": result.weight_decay_decoupled, "one_minus_beta1": result.one_minus_beta1}


def test_scg_batch_against_the_normalised_after_filter_transforms():
    """The paper's beta ~ 1/K and alpha ~ B T^-2/3 against the sign and polar steps. Slow sign, slow Muon and slow
    Dual take 1 - beta1 from the declared clock (docs/research/scg_batch.md M9)."""
    bst = {"batch": Fraction(2, 3), "tokens": Fraction(1)}   # the paper's BS ~ T^2/3
    paper = ref.SCG_BATCH["one_minus_beta1"]
    assert paper.at(bst) == 0                                  # alpha constant at the BST point (main:365)
    slow = ref.at_matched_horizon(Elementwise(damped=False, memory_class="slow"), SCALE)
    slow_sign = _scg_engine(slow)
    assert slow_sign["one_minus_beta1"].at(bst) == -slow.steps.at(bst) != paper.at(bst)   # the slow clock, 1 / steps
    _compare("SCG_BATCH", slow_sign)
    reader_clock, reader_lr = ref.PRO_ANSWER_CLAIMS["READER_SCG_BATCH_FAMILY"]["lr"]
    assert slow.lr == reader_lr and slow.one_minus_beta1 != reader_clock   # the same lr power at a different clock
    _compare("READER_SCG_BATCH_FAMILY", {"lr": (slow.one_minus_beta1, slow.lr), "one_minus_beta1": slow.one_minus_beta1,
                                         "weight_decay": slow.weight_decay})

    assert "base betas not given" in ref.at_matched_horizon(LION.transform, SCALE).lr.reason   # no side unread
    noise = replace(SCALE, mean_noise_ratio=None, noise_asserted=True)    # the paper's side, asserted for Lion's filter
    lion, muon = (_scg_engine(ref.at_matched_horizon(transform, scale))
                  for transform, scale in ((LION.transform, noise), (MUON.transform, SCALE)))
    _compare("SCG_BATCH_LION", lion, "SCG_BATCH")     # Lion's monotone sign readout derives its response
    assert muon == lion     # the quintic, not monotone, derives by its invariant descent: A10 closed
    _compare("SCG_BATCH_QUINTIC_MUON", muon, "SCG_BATCH")
    assert all(transform_rule_data(optimizer.transform).memory_class is MemoryClass.FIXED for optimizer in (LION, MUON))
    assert lion["one_minus_beta1"] == muon["one_minus_beta1"]
    assert lion["one_minus_beta1"].at(bst) == paper.at(bst)    # fixed memory meets the paper on the BST line
    for off in ({"batch": Fraction(1), "tokens": Fraction(0)}, {"batch": Fraction(0), "tokens": Fraction(1)}):
        assert lion["one_minus_beta1"].at(off) != paper.at(off)    # and off it, in two directions

    for transform in (Orthogonal(memory_class="slow"), Dual(kind="spectral", memory_class="slow")):
        slow_muon = _scg_engine(ref.at_matched_horizon(transform_rule_data(transform), SCALE))
        assert slow_muon == slow_sign                 # the executed beta1 filter is accepted: derived like sign's
        _compare("SCG_BATCH", slow_muon)


P16_READOUTS = {"sign": Elementwise(damped=False), "polar": Orthogonal(orthogonaliser="exact_polar")}


def _weak_force_lr(readout, gamma):
    """The engine's lr for `readout` after an EMA on the clock (B/D)^gamma, at the weak force: fixed memory at gamma = 0,
    the slow class else; a fixed filter's first moment noise-dominated as well (`filtered_noise`)."""
    clock = H * gamma
    memory = MemoryClass.FIXED if gamma == 0 else MemoryClass.SLOW
    data = transform_rule_data(replace(P16_READOUTS[readout], memory_class=memory),
                               memory_clocks=MemoryClocks(clock, clock))
    return ref.at_matched_horizon(data, filtered_noise(data, scale=TrainingScale.noise_dominated(
        duration_exponent=None))).lr


def _duration(scale):
    """The tokens exponent (batch fixed) of an lr exponent."""
    return scale if isinstance(scale, Undetermined) else Mono.of(tokens=scale.get("tokens"))


def test_normalised_ema_lr_against_p16():
    """p16's lr ~ ((1 - beta) B / D)^1/2 after an EMA of each clock (B/D)^gamma, at its mean ~ D^-1/2 (the weak force):
    the engine reads the readout's alpha off the executed filter, fixed memory at gamma = 0, the slow class else."""
    _compare("P16_NORMALISED_EMA_LR", {(readout, gamma): _weak_force_lr(readout, gamma)
                                       for readout, gamma in ref.PRO_ANSWER_CLAIMS["P16_NORMALISED_EMA_LR"]})


def test_literature_batch_duration_against_the_fixed_memory_steps():
    """Fixed-memory polar (Muon, Scion's spectral step) and sign steps at the weak force, read at batch with tokens fixed
    and at tokens with batch fixed."""
    polar, sign = _weak_force_lr("polar", 0), _weak_force_lr("sign", 0)
    _compare("HYPERP_MUONH", {"lr_batch": _batch(polar, "tokens"), "lr_tokens": _duration(polar)})
    _compare("NUGPT_SIGN", {"lr_tokens": _duration(sign)})
    _compare("SCION_USCG_CONSTANT_MOMENTUM", {"lr": polar})


def test_shared_default_rules_equal_fresh_ones_and_follow_the_optimizer():
    fresh = {optimizer.name: repr(_rules(optimizer, deep_transformer())) for optimizer in (ADAM, ADAMUON, ADAM_MINI)}
    assert len(set(fresh.values())) == len(fresh)
    for optimizer in (ADAM, ADAMUON, ADAM_MINI, ADAM):
        assert repr(_default_rules(optimizer)) == fresh[optimizer.name]
    assert _default_rules(ADAM) is not _default_rules(ADAM)
