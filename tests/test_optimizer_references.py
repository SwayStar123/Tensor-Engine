"""The calculus optimizers' paper records (`tests/references.py`) against the engine's derivation: each field agrees, or
its mismatch is a `KNOWN_DISAGREEMENTS` entry."""
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import (ADAFACTOR, ADAM, ADAM_MINI, ADAMUON, ADEMAMIX, LAMB, LARS, LION, MARS, MUON, NORMUON, SGD,
                           Assumptions, Elementwise, Mono, Orthogonal, Sphere, TrainingScale, Undetermined, derive,
                           derive_for, parameterize)
from tensor_engine.calculus import (H, Chain, Grafted, Identity, Kronecker, MemoryClass, MemoryClocks,
                                    transform_rule_data, with_settings)
from tensor_engine.dual import Dual
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.relative import Relative
from tensor_engine.sde import NO_ISO_HORIZON_FAMILY
from tensor_engine.update_norms import NORMUON_STEP
from tests import references as ref
from tests.cached import copied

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


def _schedule(optimizer):
    result = ref.at_matched_horizon(optimizer.transform, SCALE)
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
    record = {**ref.PAPER_CLAIM_RECORDS, **ref.PRO_ANSWER_CLAIMS}[record_name]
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
    """Fixed epochs: their betas are fixed (fixed memory); LAMB's square-root lr is undetermined in the engine."""
    lamb, lars = _schedule(LAMB), _schedule(LARS)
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

    lion, muon = (_scg_engine(ref.at_matched_horizon(transform, SCALE))
                  for transform in (LION.transform, MUON.transform))
    _compare("SCG_BATCH_LION", lion, "SCG_BATCH")     # Lion's monotone sign readout derives its response
    assert isinstance(muon["fw_stepsize"], Undetermined)
    assert "fixed-beta stationary response" in muon["fw_stepsize"].reason   # the quintic is not monotone: A10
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


def _hidden_cells(rules, quantities=("lr", "weight_decay")):
    return {("hidden", quantity): _one(getattr(rules[name], quantity) for name in HIDDEN) for quantity in quantities}


def test_proper_wd_width_rule():
    """Hidden lr and the vectors' lr agree; the paper's d^1/2 weight decay sits between the engine's two radii."""
    rules = _default_rules(ADAM)
    _compare("PROPER_WD", {**_hidden_cells(rules), ("vector", "lr"): _one(rules[name].lr for name in VECTORS)})
    init = parameterize(derive_for(deep_transformer(), ADAM), ADAM, decay_radius="init")
    radii = (_hidden_cells(init), ref.PROPER_WD, _hidden_cells(rules))
    init_wd, paper_wd, update_wd = (cells[("hidden", "weight_decay")].get("width") for cells in radii)
    assert init_wd < paper_wd < update_wd
    # each radius pinned by its own steady state, RMS^2 ~ lr / wd: the update's lr^2, the init's init_std^2
    for radius, scale in ((rules, "lr"), (init, "init_std")):
        lr, wd, rms = (_one(getattr(radius[name], quantity) for name in HIDDEN)
                       for quantity in ("lr", "weight_decay", scale))
        assert lr - wd == rms * 2, (scale, lr, wd, rms)


def test_kosson_weight_decay_scalings():
    """Independent scaling is the engine's default; the suggested sqrt(m) pair is its rule under independent updates."""
    _compare("KOSSON_INDEPENDENT", _hidden_cells(_default_rules(ADAM)))
    # a bare `derive`: `derive_for` takes each parameter's update structure from the optimizer
    derivation = derive(deep_transformer(), Assumptions(update_alignment="independent"), optimizer=ADAM)
    _compare("KOSSON_SUGGESTED", _hidden_cells(parameterize(derivation, ADAM)))


def _malladi(quantity):
    """Malladi et al.'s batch exponent at fixed tokens, recorded in `COMPLETE_D_P_SCHEDULE`."""
    return _batch(ref.COMPLETE_D_P_SCHEDULE[quantity], "tokens")


def test_small_batch_betas_by_memory_class():
    hybrid = Chain(Elementwise(memory_class="hybrid"), "adam_hybrid")
    engine = {name: {beta: _batch(_schedule(optimizer)[beta], "tokens") for beta in ref.SMALL_BATCH}
              for name, optimizer in (("SMALL_BATCH", ADAM), ("SMALL_BATCH_HYBRID", hybrid))}
    for name, betas in engine.items():
        _compare(name, betas, "SMALL_BATCH")
    # the disagreement's engine side: default slow Adam's beta1 runs Malladi et al.'s clock
    assert engine["SMALL_BATCH"]["one_minus_beta1"] == _malladi("one_minus_beta1")


def test_adaptive_sdes_batch_rule():
    engine = {quantity: _batch(_schedule(ADAM)[quantity], "tokens") for quantity in ref.ADAPTIVE_SDES}
    _compare("ADAPTIVE_SDES", engine)
    for beta in ("one_minus_beta1", "one_minus_beta2"):     # the disagreement's engine side is Malladi's delta
        assert engine[beta] == _malladi(beta), beta


P16_READOUTS = {"sign": Elementwise(damped=False), "polar": Orthogonal(orthogonaliser="exact_polar")}


def test_normalised_ema_lr_against_p16():
    """p16's lr ~ ((1 - beta) B / D)^1/2 after an EMA of each clock (B/D)^gamma, at its mean ~ D^-1/2 (the weak force):
    the engine reads the readout's alpha off the executed filter, fixed memory at gamma = 0, the slow class else."""
    engine = {}
    for readout, gamma in ref.PRO_ANSWER_CLAIMS["P16_NORMALISED_EMA_LR"]:
        clock = H * gamma
        memory = MemoryClass.FIXED if gamma == 0 else MemoryClass.SLOW
        data = transform_rule_data(replace(P16_READOUTS[readout], memory_class=memory),
                                   memory_clocks=MemoryClocks(clock, clock))
        scale = TrainingScale.noise_dominated(duration_exponent=None)
        engine[(readout, gamma)] = ref.at_matched_horizon(data, scale).lr
    _compare("P16_NORMALISED_EMA_LR", engine)


def test_spectral_optimizers_width_table():
    """Adam, Muon and Shampoo's lr agree; LAMB's hidden lr and Shampoo's damping at the input and output do not."""
    shampoo = Chain(Kronecker("1/4", "1/4", rank="one"), "shampoo_one")
    rules = {optimizer: _rules(optimizer, mlp(biases=False)) for optimizer in (ADAM, shampoo, MUON, LAMB)}
    columns = {"adam_lr": (ADAM, "lr"), "adam_eps": (ADAM, "eps"), "weight_decay": (ADAM, "weight_decay"),
               "shampoo_lr": (shampoo, "lr"), "shampoo_eps": (shampoo, "eps"), "muon_lr": (MUON, "lr"),
               "lamb_lr": (LAMB, "lr")}
    engine = {
        (role, quantity): getattr(rules[optimizer][name], column)
        for role, name in (("input", "W_in"), ("hidden", "W_h1"), ("output", "W_out"))
        for quantity, (optimizer, column) in columns.items()
    }
    _compare("SPECTRAL_OPTIMIZERS", engine)
    for role in ("input", "output"):    # the damping's engine side is Qiu et al.'s Shampoo-1/4 column
        assert engine[(role, "shampoo_eps")] == ref.QIU_WIDTH["SHAMPOO_QUARTER"][(role, "eps")], role
    # LAMB's trust ratio makes its lr weight-relative: Adam's hidden lr in units of the weight's init scale
    adam = rules[ADAM]["W_h1"]
    assert engine[("hidden", "lamb_lr")] == adam.lr - adam.init_std


def test_batch_optimizer_muon_rules():
    """The SDE rule is the engine's slow Muon; the bound's rule is its fixed exact polar, bar the weight decay."""
    engine = {}
    for name, transform in (("BATCH_OPTIMIZER_SDE", Orthogonal(memory_class="slow")),
                            ("BATCH_OPTIMIZER_FW", Orthogonal(orthogonaliser="exact_polar"))):
        schedule = _schedule(Chain(transform, "muon_batch"))
        engine[name] = {quantity: _batch(schedule[quantity], "tokens") for quantity in getattr(ref, name)}
        _compare(name, engine[name])
    exact_polar = engine["BATCH_OPTIMIZER_FW"]      # its decay holds eta / lambda: it rides with the lr
    assert exact_polar["weight_decay"] == exact_polar["lr"]


def test_optim_scaling_laws_at_fixed_momentum():
    """Theorem 1 against the fixed sign and polar readouts, the SGD law against fixed-memory SGD."""
    for readout in P16_READOUTS.values():
        fixed = ref.at_matched_horizon(transform_rule_data(replace(readout, memory_class="fixed")), SCALE)
        assert fixed.one_minus_beta1 == Mono()      # the theorem's premise, a fixed momentum
        _compare("OPTIM_SCALING_LAWS", {"lr": fixed.lr})
    sgd = ref.at_matched_horizon(transform_rule_data(Identity(memory_class="fixed")), SCALE)
    _compare("OPTIM_SCALING_LAWS_SGD", {"lr": sgd.lr})


def test_logtime_schedules_are_the_slow_clock():
    engine = ref.at_matched_horizon(ADAM.transform, SCALE)
    _compare("LOGTIME_SCHEDULES", {quantity: getattr(engine, quantity) for quantity in ref.LOGTIME_SCHEDULES})


def test_ema_scaling_rules():
    engine = ref.at_matched_horizon(ADAM.transform, SCALE)
    _compare("EMA_SCALING", {quantity: _batch(getattr(engine, quantity), "tokens") for quantity in ref.EMA_SCALING
                             if ("EMA_SCALING", quantity) not in ref.NOT_ENGINE_COEFFICIENTS})
    sgd = ref.at_matched_horizon(transform_rule_data(Identity(memory_class="fixed")), SCALE)
    _compare("EMA_SCALING_SGD", {"lr": _batch(sgd.lr, "tokens")})


def test_hyperball_hidden_width_rule():
    """MuonH agrees; AdamH needs n^-1/2 under aligned updates and agrees under independent ones."""
    def width(rules):
        return Mono.of(width=_one(rules[name].lr for name in HIDDEN).get("width"))

    adam_h = Sphere(ADAM)
    engine = {("hidden", "muon_lr"): width(_rules(Sphere(MUON), deep_transformer())),
              ("hidden", "adam_lr"): width(_rules(adam_h, deep_transformer()))}
    _compare("HYPERBALL", engine)
    # the disagreement's engine side: Adam's aligned hidden lr in units of the weight's init scale
    adam = _default_rules(ADAM)
    relative = _one(adam[name].lr - adam[name].init_std for name in HIDDEN)
    assert engine[("hidden", "adam_lr")] == Mono.of(width=relative.get("width"))
    independent = derive(deep_transformer(), Assumptions(update_alignment="independent"), optimizer=adam_h)
    engine[("hidden", "adam_lr")] = width(parameterize(independent, adam_h))
    _compare("HYPERBALL_INDEPENDENT", engine, "HYPERBALL")      # MuonH's cell carried over from the aligned run


def test_shared_default_rules_equal_fresh_ones_and_follow_the_optimizer():
    fresh = {optimizer.name: repr(_rules(optimizer, deep_transformer())) for optimizer in (ADAM, ADAMUON, ADAM_MINI)}
    assert len(set(fresh.values())) == len(fresh)
    for optimizer in (ADAM, ADAMUON, ADAM_MINI, ADAM):
        assert repr(_default_rules(optimizer)) == fresh[optimizer.name]
    assert _default_rules(ADAM) is not _default_rules(ADAM)


def test_autop_batch_rules_at_fixed_examples():
    """AutoP's batch exponents at a fixed number of examples, optax's decays passed as rates, against the engine's
    matched-horizon schedule: Adam (AdamW's lr-coupled decay) and SGD's undamped momentum on their slow clocks, Muon on
    the slow clock, Lion on declared clocks (b2 slow, its momentum "averaged over the run"); LAMB and LARS refused.
    The engine's lr of Lion is B wherever 1 - b1 is at most B^1/2, AutoP's "or anything smaller". The default (fixed
    memory) Lion derives B^1/2 and default Muon is undetermined."""
    adam, sgd = _schedule(ADAM), _schedule(SGD)
    _compare("AUTOP_BATCH_ADAM", {quantity: _batch(adam[quantity], "tokens") for quantity in ref.AUTOP_BATCH_ADAM})
    _compare("AUTOP_BATCH_SGDM", {"lr": _batch(sgd["lr"], "tokens")})
    muon = ref.at_matched_horizon(transform_rule_data(Orthogonal(memory_class="slow")), SCALE)
    _compare("AUTOP_BATCH_MUON", {"lr": _batch(muon.lr, "tokens")})
    lion = []
    for clock in (Fraction(1, 2), Fraction(3, 4), Fraction(1)):   # lr ~ B needs slow momentum
        data = transform_rule_data(Elementwise(damped=False, memory_class="slow"),
                                   memory_clocks=MemoryClocks(H * clock, H))
        lion.append(_batch(ref.at_matched_horizon(data, SCALE).lr, "tokens"))
    _compare("AUTOP_BATCH_LION", {"lr": _one(lion)})
    assert _batch(_schedule(LION)["lr"], "tokens") == Mono.of(batch="1/2")
    assert isinstance(_schedule(MUON)["lr"], Undetermined)
    for name, optimizer in (("AUTOP_BATCH_LAMB", LAMB), ("AUTOP_BATCH_LARS", LARS)):
        lr = _schedule(optimizer)["lr"]
        assert isinstance(lr, Undetermined) and "underived" in lr.reason
        _compare(name, {"lr": _batch(lr, "tokens")})


def _width(value):
    return Mono.of(width=value.get("width"))


def test_autop_transformer_width_rules():
    """AutoP's optax transformer: Adam's and RMSprop's eps (eps added to g^2), Lion's decay, Muon's hidden lr and
    AdamW's decay per role, width parts. Hidden: the value, output and MLP matrices (AutoP puts the logits' trade on
    the key)."""
    adam, lion, muon = _default_rules(ADAM), _default_rules(LION), _default_rules(MUON)
    rmsprop = _rules(Chain(Elementwise(power=2), "rmsprop"), deep_transformer())
    hidden = ("W_v", "W_o", "W_up", "W_down")

    def one(rules, quantity, names=hidden):
        return _one(_width(getattr(rules[name], quantity)) for name in names)
    _compare("AUTOP_TRANSFORMER", {
        ("hidden", "adam_eps"): one(adam, "eps"), ("hidden", "rmsprop_eps"): one(rmsprop, "eps"),
        ("hidden", "lion_weight_decay"): one(lion, "weight_decay"), ("hidden", "muon_lr"): one(muon, "lr"),
        **{(role, "adamw_weight_decay"): one(adam, "weight_decay", names) for role, names in (
            ("hidden", hidden), ("output", ("unembed",)), ("input", ("embed",)), ("gain", VECTORS))},
    })


def test_autop_rules_over_the_number_of_steps():
    """Steps T ~ D / B at a fixed batch: plain SGD's lr (fixed memory), Adam's 1 - beta, decoupled decay, and the
    per-step rate of heavy-ball SGD's coupled L2, lr * lambda / (1 - beta1) (the momentum's gain). AutoP's premise, a
    mean gradient fixed in T, has no iso-horizon family in the engine."""
    plain = ref.at_matched_horizon(Identity(memory_class="fixed"), SCALE)
    adam = ref.at_matched_horizon(ADAM.transform, SCALE)
    heavy = ref.at_matched_horizon(SGD.transform, SCALE, parameter_scale=Mono())
    assert plain.lr == Mono.of(batch=1, tokens="-1/2")     # T^-1/2 at a fixed batch, T ~ D / B
    _compare("AUTOP_STEPS", {
        "sgd_lr": plain.lr, "one_minus_beta1": adam.one_minus_beta1, "one_minus_beta2": adam.one_minus_beta2,
        "weight_decay_independent": adam.weight_decay_decoupled,
        "coupled_l2_step_rate": heavy.weight_decay_gradient_coupled + heavy.lr - heavy.one_minus_beta1,
    })
    fixed_mean = replace(SCALE, mean_gradient=Mono())
    assert ref.at_matched_horizon(Identity(memory_class="fixed"), fixed_mean).lr == Undetermined(NO_ISO_HORIZON_FAMILY)
