"""Plants of the floored divisors' checks, on the models their own tests (`tests.test_norm_eps_dominance`) refute."""
from __future__ import annotations

import math
from contextlib import nullcontext
from functools import cache
from unittest import mock

import torch
import torch.nn.functional as F
from torch import fx

from tensor_engine import ADAM, core, derive_for, parameterize
from tensor_engine.assumptions import (FLOOR_ROWS_CHECK, POOL_OUTPUT_CHECK, SINKHORN_RANGE_CHECK, floor_attained,
                                       lower_premise)
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph
from tensor_engine.measurable import EVERY, Rows
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import (STEP_FIELDS, factor_branches, inherited_premises, require_branch,
                                            require_factor_branch)
from tensor_engine.primitives import base
from tensor_engine.primitives.base import floor_certificate, other_eps
from tensor_engine.validate import (CheckReading, ShippedModel, UserModule, _checked_mode, _configuration, _Entries,
                                   _on_build, _Same, build_readings, divisor_rows, floor_branch, merged,
                                   premise_readings, transferable, upstream_floor_rows)
from tests import test_norm_eps_dominance as eps
from tests import test_pool_base_value as pools
from tests.plants import Plant, guards

NOT_CHECKS = {
    "tensor_engine.measurable:weakest": "the weakest of row-floor level labels",
    "tensor_engine.measurable:jointly": "the joint level of row-floor level labels",
}
BELOW_VALUE = "stream below its premised value"


def _fails(side: str):
    """A reader of `sinkhorn_logit_range`: every refuted Sinkhorn failing on ``side`` alone."""
    return lambda found: bool(found.refuted) and set(found.failures.values()) == {side}


NONE = {"fired": lambda level: level is None, "silent": lambda level: level is not None}   # None: no floor derived


def _op(d, name: str):
    return next(op for op in d.graph.ops if op.output.name == name)


@cache
def _certified():
    """A norm of a fresh linear output: every output row is certified at init."""
    d = derive_for(eps._scaled_mlp(ONE, 1.0), ADAM)
    return _op(d, "norm"), d


@cache
def _sums():
    """h = W_in x, b = W_mid h; a fresh sum h + b, an echo sum h + (copy of h), and a norm of the raw input."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    x = g.input("x", d_in)
    h = g.linear(x, n, "W_in")
    s, c = g.add(h, g.linear(h, n, "W_mid"), "fresh_sum"), g.add(h, g.scale(h, ONE, "copy"), "echo_sum")
    g.loss(g.linear(g.add(g.norm(s, "fresh_norm", eps=1e-6), g.norm(c, "echo_norm", eps=1e-6)), d_out, "W_out"),
           CROSS_ENTROPY)
    g.loss(g.linear(g.norm(x, "raw_norm", eps=1e-6), d_out, "W_raw"), CROSS_ENTROPY)
    return derive_for(g, ADAM)


def _rows(method: str, *names, level=EVERY, bare: bool = False):
    """``method`` of `measurable.Rows` on `_sums`'s tensors ``names`` at rows over the first one's last dim (`kept`:
    the others steps reading the first, held at ``level``); ``bare``: `of` read as without the verified core."""
    d = _sums()
    found, t = Rows(d), d.graph.tensors   # exercise the rule, not the derivation's cached level
    over = (t[names[0]].dims[-1],)
    if method == "of":
        with mock.patch.object(core, "available", lambda: False) if bare else nullcontext():
            return found.of(t[names[0]], over)
    if method == "kept":
        return found.kept(t[names[0]], over, level, [t[name] for name in names[1:]])
    if method == "fresh":
        return found.fresh(t[names[0]], [t[name] for name in names[1:]], over)
    return found.summed([(t[name], d.forward[name]) for name in names], over)


def _certificate(name: str, side: str = "output"):
    d = _sums()
    return floor_certificate(_op(d, name), d, side)


@cache
def _machine(fn: str):
    """A norm h at float64's default eps over ``fn`` (W_a x): a base value read through relu, none through gelu."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.norm(g.act(g.linear(g.input("x", d_in), n, "W_a"), fn), "h", eps=torch.finfo(torch.float64).eps,
               default_eps=True, gain=False)
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    return _op(d, "h"), d


@cache
def _ended():
    """B's W_out: its eps-free branch ends at 100x the base width."""
    return parameterize(derive_for(eps._scaled_mlp(Mono.of(width=-1), 1e-1), ADAM), ADAM)["W_out"]


@cache
def _free():
    """A free factor after a norm whose branch ends at ~3.16x the base width."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=-1), "scaled")
    g.loss(g.linear(g.scale(g.norm(h, "norm", eps=1e-1), None, "free"), d_out, "W_out"), CROSS_ENTROPY)
    return derive_for(g, ADAM)


@cache
def _floor_bound() -> ShippedModel:
    """B: floor-bound as built (confirmed), above its floor with its rows scaled by 1e3."""
    d = derive_for(eps._scaled_mlp(Mono.of(width=-1), 1e-4), ADAM)
    return ShippedModel(d, ADAM, eps._base_sizes(d, 1), batch=4, seq=4)


def _upstream_model(input_factor: float) -> ShippedModel:
    """h's floored rows below its epsilon at ``input_factor`` 1e-5."""
    d = derive_for(eps._premised(input_factor), ADAM)
    return ShippedModel(d, ADAM, eps._base_sizes(d, 1), batch=4, seq=4, inputs_are_data=True)


def _upstream(input_factor: float):
    return upstream_floor_rows(_upstream_model(input_factor), seeds=eps.SEEDS)


def _readings(input_factor: float):
    """`premise_readings` of `_upstream_model`: h's rows refute its premise at ``input_factor`` 1e-5."""
    return premise_readings(_upstream_model(input_factor), seeds=eps.SEEDS)


def _logit_range(**options):
    return eps._logit_range(eps._premised_mhc(**options))


def _base_build_reading(ratio: float):
    """`_on_build` of the premised mHC's Sinkhorn on a shipped model at ``ratio`` times its base width, every margin
    1."""
    d = eps._premised_mhc(logit_scale=0.05)
    model = ShippedModel(d, ADAM, eps._base_sizes(d, ratio), batch=4, seq=4, inputs_are_data=True)
    return _on_build(model, [_op(d, "B")], lambda op, xs: 1.0, 1, 0)


@cache
def _scaled_mhc():
    return eps._premised_mhc(logit_scale=0.05)


@cache
def _pool_premised():
    """A pool into a floored norm: the norm's location is premised on the pool's logit scale."""
    g, out, _, _ = pools._graph(2)
    g.loss(g.linear(g.norm(g.scale(out, Mono.of(width=-1), "s"), "n", eps=1e-6), g.dim("o", base_size=4), "Wo"),
           CROSS_ENTROPY)
    return derive_for(g, ADAM)


def _inherited(sourceless: bool):
    """`inherited_premises` of `_pool_premised`, its premised locations naming no source when ``sourceless``."""
    with mock.patch.object(base, "lower_premises", lambda *args: frozenset()) if sourceless else nullcontext():
        return inherited_premises(_pool_premised())


def _divisor_rows(latent_eps: float | None, ratio: int):
    """`divisor_rows` on `_LatentModule` built at ``ratio`` x its base width (eps 0.02: its latent rows, above it at the
    base, below it by 16x)."""
    build, example, traced, d, rules = eps._latent_traced(latent_eps)
    return divisor_rows(UserModule(build, example, traced, d, rules, inputs_are_data=True, scale={"width": 32 * ratio}))


def _norm(eps: float | None, shift: bool = False) -> list[dict]:
    """The `_configuration` of a functional RMS norm traced at ``eps`` (``shift``: of its input plus one, an operation
    more)."""
    return _configuration(fx.symbolic_trace(lambda x: F.rms_norm(x + 1 if shift else x, (4,), eps=eps)))


_SAME = torch.zeros(2)     # one tensor: `_Same` holds it as itself


def _dropout(training: bool) -> list[dict]:
    """The `_configuration` of a functional dropout masking when ``training``."""
    return _configuration(fx.symbolic_trace(lambda x: F.dropout(x, 0.1, training=training)))


def _dropout_module(training: bool) -> list[dict]:
    """The `_configuration` of a dropout module in mode ``training``."""
    return _configuration(fx.symbolic_trace(torch.nn.Sequential(torch.nn.Dropout(0.1))).train(training))


def _attention(change: str = "") -> tuple[list[dict], list[dict]]:
    """(executed, checked) `_configuration`s of a self-attention leaf, its output projection between them kept, its
    bias refilled in place (``change`` "bias") or swapped for a same-shaped one ("swap")."""
    attention = torch.nn.MultiheadAttention(4, 2, batch_first=True)
    module = torch.nn.Sequential(attention)
    checked = _configuration(fx.symbolic_trace(module))
    if change == "bias":
        torch.nn.init.constant_(attention.out_proj.bias, 1.0)
    if change == "swap":
        attention.out_proj = torch.nn.modules.linear.NonDynamicallyQuantizableLinear(4, 4)
    return _configuration(fx.symbolic_trace(module)), checked


def _loss(function) -> list[dict]:
    """The `_configuration` of ``function`` (a loss taking a ``target`` argument) of two inputs."""
    return _configuration(fx.symbolic_trace(lambda x, y: function(x, y)))


class _Held(torch.nn.Module):
    """A linear map whose module holds ``setting`` as a public attribute; it also returns a number, the last value
    `_configuration` reads."""

    def __init__(self, setting):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.linear.setting = setting

    def forward(self, x):
        return self.linear(x), 0.5


def _leaf(setting) -> list[dict]:
    return _configuration(fx.symbolic_trace(_Held(setting)))


def _scaled_at(scale: dict) -> dict:
    """`UserModule._at` of `_LatentModule` at ``scale`` (an axis its builder does not take: refused)."""
    build, example, traced, d, rules = eps._latent_traced(None)
    return UserModule(build, example, traced, d, rules, scale=scale)._at


def _read_against(width: int):
    """`premise_readings` of `_LatentModule` at its base build, its base readings read at ``width`` (off it: refused)."""
    build, example, traced, d, rules = eps._latent_traced(None)
    scale = None if width == traced.bases["width"] else {"width": width}
    return premise_readings(UserModule(build, example, traced, d, rules, inputs_are_data=True),
                            UserModule(build, example, traced, d, rules, inputs_are_data=True, scale=scale), seeds=1)


def _scaled_branch(width: int):
    build, example, traced, d, rules = eps._latent_traced(None)
    scale = None if width == traced.bases["width"] else {"width": width}
    return floor_branch(UserModule(build, example, traced, d, rules, inputs_are_data=True, scale=scale), seeds=1)


def _merged(at_base: CheckReading, at_build: CheckReading) -> CheckReading:
    return merged([("base build", at_base), ("target build", at_build)])


def _transferable(at_base: CheckReading | None):
    """A Sinkhorn's reading at a target off the base build, with ``at_base`` its base build's (None: unread)."""
    return transferable({SINKHORN_RANGE_CHECK: CheckReading({"s": (2.0,)}, {})},
                        None if at_base is None else {SINKHORN_RANGE_CHECK: at_base}, True)


def _unexecuted():
    """B's model whose executions return nothing."""
    return floor_branch(eps.Replayed(_floor_bound().derivation, lambda ops, seed: {}), seeds=1)


def _branch(factor: float = 1.0):
    shipped = _floor_bound()
    return floor_branch(shipped if factor == 1.0 else eps._at_scale(shipped, factor), seeds=eps.SEEDS)


PLANTS = {
    "tensor_engine.assumptions:floor_attained": guards(floor_attained, ("gradient", "n"), [("bogus", "n")]),
    "tensor_engine.primitives.base:floor_certificate": (
        Plant(lambda: floor_certificate(*_certified(), "gradient"), lambda: floor_certificate(*_certified(), "output"),
              **NONE),
        Plant(lambda: _certificate("echo_norm"), lambda: _certificate("fresh_norm"), **NONE),
        Plant(lambda: _certificate("raw_norm"), lambda: _certificate("fresh_norm"), **NONE)),
    "tensor_engine.primitives.base:Primitive.init_rows": Plant(
        lambda: _rows("of", "echo_sum"), lambda: _rows("of", "fresh_sum"), **NONE),
    "tensor_engine.measurable:Rows.of": (Plant(lambda: _rows("of", "x"), lambda: _rows("of", "fresh_sum"), **NONE),
                                         Plant(lambda: _rows("of", "echo_sum"), lambda: _rows("of", "fresh_sum"),
                                               **NONE),
                                         Plant(lambda: _rows("of", "fresh_sum", bare=True),
                                               lambda: _rows("of", "fresh_sum"), **NONE)),
    # the hypothesis holds; the echo sum reads it and keeps no floor
    "tensor_engine.measurable:Rows.kept": Plant(lambda: _rows("kept", "W_in", "fresh_sum", "echo_sum"),
                                                lambda: _rows("kept", "W_in", "fresh_sum"), **NONE),
    "tensor_engine.measurable:Rows.fresh": Plant(lambda: _rows("fresh", "W_in", "W_mid"),
                                                 lambda: _rows("fresh", "W_mid", "W_in"), **NONE),
    "tensor_engine.measurable:Rows.summed": (Plant(lambda: _rows("summed", "W_in", "copy"),
                                                   lambda: _rows("summed", "W_in", "W_mid"), **NONE),
                                             Plant(lambda: _rows("summed", "echo_sum"),
                                                   lambda: _rows("summed", "fresh_sum"), **NONE)),
    "tensor_engine.primitives.base:other_eps": Plant(lambda: other_eps(*_machine("relu"), torch.float32),
                                                     lambda: other_eps(*_machine("gelu"), torch.float32)),
    "tensor_engine.parameterization:require_branch": guards(
        lambda width: require_branch(_ended(), {"width": width}, STEP_FIELDS), (64,), [(128,)], raises=DerivationError),
    "tensor_engine.parameterization:require_factor_branch": guards(
        lambda names, width: require_factor_branch(factor_branches(_free()), names, {"width": width}), (("free",), 2),
        {(("free",), 100): DerivationError, (("ghost",), 2): ValueError}),
    "tensor_engine.parameterization:inherited_premises": Plant(
        lambda: _inherited(True), lambda: _inherited(False), raises=AssertionError,
        via="tensor_engine.parameterization:inherited_premises.<locals>.premises"),
    "tensor_engine.parameterization:inherited_premises.<locals>.premises": Plant(
        lambda: _inherited(True), lambda: _inherited(False), raises=AssertionError),
    "tensor_engine.validate:sinkhorn_logit_range": (
        Plant(_logit_range, lambda: _logit_range(logit_scale=0.05), fired=_fails("logits past H*")),
        Plant(lambda: eps._collapsed_chain(1e-3), lambda: eps._collapsed_chain(1.0), fired=_fails(BELOW_VALUE)),
        # a shared Sinkhorn's second stream cancelled by its last write: only its carried output shows it
        Plant(lambda: eps._collapsed_chain(0.0, shared=True, collapsed="cres"),
              lambda: eps._collapsed_chain(1.0, shared=True, collapsed="cres"), fired=_fails(BELOW_VALUE))),
    "tensor_engine.validate:sinkhorn_logit_range.<locals>.margin": Plant(
        lambda: eps._replayed_logits(_scaled_mhc(), math.nan), lambda: eps._replayed_logits(_scaled_mhc(), 0.0),
        raises=FloatingPointError),
    "tensor_engine.validate:pool_output_floor": Plant(lambda: pools._checked(cancelling=True)[0],
                                                       lambda: pools._checked()[0]),
    "tensor_engine.validate:_premised_values": tuple(Plant(lambda f=f: pools._checked(output=lambda x: f * x)[0],
                                                           lambda: pools._checked()[0]) for f in (1e-3, math.nan)),
    "tensor_engine.validate:_on_build": Plant(
        lambda: _base_build_reading(2), lambda: _base_build_reading(1),
        fired=lambda found: not found.margins and "not the base build" in found.unmeasured["B"],
        silent=lambda found: found.confirmed),
    "tensor_engine.assumptions:lower_premise": guards(lambda check: lower_premise(check, "q", []), (POOL_OUTPUT_CHECK,),
                                                      [("bogus",)]),
    "tensor_engine.validate:floor_branch": (Plant(lambda: _branch(1e3), _branch),
                                            Plant(lambda: _scaled_branch(64), lambda: _scaled_branch(32),
                                                  raises=ValueError)),
    "tensor_engine.validate:upstream_floor_rows": Plant(lambda: _upstream(1e-5), lambda: _upstream(1.0)),
    "tensor_engine.validate:premise_readings": (
        Plant(lambda: _readings(1e-5), lambda: _readings(1.0),
              fired=lambda found: list(found) == [FLOOR_ROWS_CHECK] and found[FLOOR_ROWS_CHECK].refuted == ("h",),
              silent=lambda found: list(found) == [FLOOR_ROWS_CHECK] and found[FLOOR_ROWS_CHECK].confirmed),
        Plant(lambda: _read_against(64), lambda: _read_against(32), raises=ValueError)),
    # a premise holds only where it holds at both builds: a refusal or a gap at either one stands
    "tensor_engine.validate:merged": (
        Plant(lambda: _merged(CheckReading({"s": (2.0,)}, {}), CheckReading({"s": (0.5,)}, {})),
              lambda: _merged(CheckReading({"s": (2.0,)}, {}), CheckReading({"s": (1.5,)}, {})),
              fired=lambda found: found.refuted == ("s",)),
        Plant(lambda: _merged(CheckReading({}, {"s": "no consumer"}), CheckReading({"s": (1.5,)}, {})),
              lambda: _merged(CheckReading({"s": (2.0,)}, {}), CheckReading({"s": (1.5,)}, {})),
              fired=lambda found: found.unmeasured == {"s": "base build: no consumer"})),
    # off the base build a base value's premise needs the base build's reading: none read holds nowhere
    "tensor_engine.validate:transferable": Plant(
        lambda: _transferable(None), lambda: _transferable(CheckReading({"s": (2.0,)}, {})),
        fired=lambda found: "not read at the base build" in found[SINKHORN_RANGE_CHECK].unmeasured["s"],
        silent=lambda found: found[SINKHORN_RANGE_CHECK].confirmed),
    "tensor_engine.validate:build_readings": Plant(
        lambda: build_readings(_upstream_model(1e-5), seeds=eps.SEEDS),
        lambda: build_readings(_upstream_model(1.0), seeds=eps.SEEDS),
        fired=lambda found: found[FLOOR_ROWS_CHECK].refuted == ("h",),
        silent=lambda found: found[FLOOR_ROWS_CHECK].confirmed),
    "tensor_engine.validate:UserModule._at": Plant(lambda: _scaled_at({"batch": 8}), lambda: _scaled_at({"width": 64}),
                                                   raises=ValueError),
    "tensor_engine.validate:_checked_mode": guards(_checked_mode, (_norm(None), _norm(None)),
                                                   [(_norm(1.0), _norm(None)), (_norm(None, True), _norm(None)),
                                                    (_loss(F.l1_loss), _loss(F.mse_loss))],
                                                   raises=UnsupportedMeasurementError)
    # a mask may switch off between modes, never on: as a function's argument or a module's flag
    + guards(_checked_mode, (_dropout(False), _dropout(True)), [(_dropout(True), _dropout(False))],
             raises=UnsupportedMeasurementError)
    + guards(_checked_mode, (_dropout_module(False), _dropout_module(True)),
             [(_dropout_module(True), _dropout_module(False))], raises=UnsupportedMeasurementError)
    # an opaque leaf's submodules: their values and identity
    + guards(_checked_mode, _attention(), [_attention("bias"), _attention("swap")],
             raises=UnsupportedMeasurementError),
    "tensor_engine.validate:_configuration.<locals>.plain": guards(_leaf, (0.5,), [(object(),)],
                                                                   raises=UnsupportedMeasurementError),
    "tensor_engine.validate:_Entries.__eq__": Plant(lambda: _Entries(torch.zeros(2)) == _Entries(-torch.zeros(2)),
                                                    lambda: _Entries(torch.zeros(2)) == _Entries(torch.zeros(2)),
                                                    fired=lambda equal: not equal, silent=bool),
    "tensor_engine.validate:_Same.__eq__": Plant(lambda: _Same(torch.zeros(2)) == _Same(torch.zeros(2)),
                                                 lambda: _Same(_SAME) == _Same(_SAME),
                                                 fired=lambda equal: not equal, silent=bool),
    "tensor_engine.validate:divisor_rows": Plant(lambda: _divisor_rows(0.02, 16), lambda: _divisor_rows(None, 4)),
    "tensor_engine.validate:_row_margins": (Plant(lambda: _branch(1e3), _branch),
                                            Plant(_unexecuted, _branch, raises=ValueError)),
}
