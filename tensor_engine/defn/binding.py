"""Torch call signatures over labelled operands. Binding is independent of FX and graph construction."""
from __future__ import annotations

import inspect
import math
import operator
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import torch
from torch import nn
from torch.nn import functional as F

from ..activations import ACTIVATIONS, key, member, traced_modules
from ..errors import FrontendError
from ..fx_ops import ACTIVATION_FUNCTIONS, ACTIVATION_METHODS
from ..primitives.stop_gradient import stop_gradient
from . import term


@dataclass(frozen=True)
class Binding:
    signature: inspect.Signature
    make: Callable

    def bind(self, *args, **kwargs) -> term.Defn:
        """Tensor operands are terms, never samples from the model."""
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return self.make(*bound.args, **bound.kwargs)


def _negative(input):
    return term.Defn(term.co("mul", input, term.Const((), -1.)))


def _positive(input):
    return term.Defn(input)


def _detach(input):
    return term.Defn(term.Stop(input))


def _expit(input):
    return term.Defn(term.co("sigmoid", input))


def _exp2(input):
    return term.Defn(term.co("exp", term.co("mul", input, term.Const((), math.log(2)))))


def _tanhshrink(input):
    negative = term.co("mul", term.co("tanh", input), term.Const((), -1.))
    return term.Defn(term.co("add", input, negative))


_ROWS = {
    target: Binding(inspect.signature(target if inspect.isfunction(target) else make), make)
    for targets, make in [
        ((operator.neg, torch.neg, torch.negative, "neg", "negative"), _negative),
        ((torch.positive, "positive"), _positive),
        ((torch.detach, "detach", stop_gradient), _detach),
        ((torch.special.expit,), _expit),
        ((torch.exp2, torch.special.exp2, "exp2"), _exp2),
        ((F.tanhshrink,), _tanhshrink),
    ] for target in targets
}
MODULES = traced_modules()
_custom: dict[Callable, Binding] = {}


def register_definition(target: Callable, factory: Callable) -> Callable:
    """Trace a module-level Python function or exact, stateless nn.Module class as a labelled definition.

    The factory takes the function's arguments (forward arguments without self for a module), with
    tensor operands replaced by Input terms. Return a Defn without a kernel. The registration is
    process-wide and returns a function that removes it. Register before tracing, including checks.

    Example: register_definition(my_gate, lambda x: Defn(co("sigmoid", x))).
    """
    from ..primitives import traced_functions
    if inspect.isclass(target) and issubclass(target, nn.Module):
        sig = inspect.signature(target.forward)
        sig = sig.replace(parameters=list(sig.parameters.values())[1:])
    elif inspect.isfunction(target):
        sig = inspect.signature(target)
    else:
        raise TypeError("register_definition requires a Python function or nn.Module class")
    if lookup(target) is not None or target in traced_functions():
        raise ValueError(f"{target.__qualname__} already has a binding")
    row = Binding(sig, factory)
    _custom[target] = row

    def remove():
        if _custom.get(target) is row:
            del _custom[target]
    return remove


def registered_functions():
    return tuple(fn for fn in _custom if inspect.isfunction(fn))


def leaves():
    """Python functions FX must preserve so that the row sees the original signature."""
    return [fn for fn in (*ACTIVATION_FUNCTIONS, *_ROWS, *_custom) if inspect.isfunction(fn)]


@dataclass(frozen=True)
class Activation:
    """An option family: probes must select the same member, with values following their laws."""
    target: Callable | str

    def bind(self, *args, **kwargs) -> term.Defn:
        return activate(*activation(self.target, *args, **kwargs))


def lookup(target) -> Binding | Activation | None:
    """A row usable on symbolic ports without an FX builder."""
    if target in ACTIVATION_FUNCTIONS or target in ACTIVATION_METHODS or target in MODULES:
        return Activation(target)
    return _custom.get(target) or _ROWS.get(target)


@cache
def _overrides():
    return torch.overrides.get_testing_overrides()


@cache
def _signature(fn):
    return inspect.signature(_overrides().get(fn, fn))


def activation(target, *args, **kwargs):
    """The input, activation and options selected by the function, method or module spelling."""
    if isinstance(target, str):
        return args[0], ACTIVATION_METHODS[target], {}
    if isinstance(target, type):
        names = MODULES[target]
        operand, module = args
        default = target()
        options = {k: getattr(module, k) for k in vars(default) if not k.startswith("_")
                   and k not in ("training", "inplace") and getattr(module, k) != getattr(default, k)}
    else:
        names = ACTIVATION_FUNCTIONS[target]
        signature = _signature(target)
        arguments = signature.bind(*args, **kwargs).arguments
        operand = arguments.pop(next(iter(signature.parameters)))
        options = {k: v for k, v in arguments.items() if k not in ("inplace", "out")
                   and v != signature.parameters[k].default}
    parameters = {p.option for p in (ACTIVATIONS[name].parameter for name in names.values()) if p is not None}
    rest = tuple(sorted((k, v) for k, v in options.items() if k not in parameters))
    if rest not in names:
        raise ValueError(f"activation options {options} select no registry activation")
    fn, params = member(names[rest], {k: v for k, v in options.items() if k in parameters})
    return operand, fn, params


def activate(x, fn, params):
    return term.Defn(term.co(key(fn, params), x))


def inputs(tensors):
    """Unify equal feature dims by occurrence and lead coordinates by their layout roles."""
    labels = [term.laid_out(t, term.features(t.dims)) for t in tensors]
    return tuple(term.Input(ls, i) for i, ls in enumerate(labels))


def expand(graph, name, tensors, ports, definition):
    """Use only the graph compiler's supported terms, with every input supplied by the call."""
    if not isinstance(definition, term.Defn) or not isinstance(definition.out, term.Term):
        raise FrontendError(f"{name}: binding must return a Defn")
    nodes = term.walk(definition.out)
    if {t for t in nodes if isinstance(t, term.Input)} != set(ports):
        raise FrontendError(f"{name}: the definition must use exactly the supplied tensor operands")
    if any(isinstance(t, (term.Param, term.Buf, term.Draw, term.Fac)) for t in nodes):
        raise FrontendError(f"{name}: a stateful definition needs a parameter, buffer or draw binding")
    return graph.define(definition, tensors, name)
