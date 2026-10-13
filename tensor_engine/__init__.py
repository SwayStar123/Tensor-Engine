"""Tensor Engine's supported library interface.

Only names in :data:`__all__` are public.
Other modules (tensor_engine.solve and so on) are importable by path for the repository's
tests, tools and experiments, but are private by convention.  Torch-backed public
entry points are loaded on first access so importing :mod:`tensor_engine` stays light.
"""
from importlib import import_module

from ._version import __version__

from .assumptions import Assumptions, Beta, Coherence, GradientScale, Propagation, Structure
from .graph import Graph
from .calculus import (ADAFACTOR, ADAM, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Assignment, Chain,
                       DecayRadius, Elementwise, Grafted, Identity, Kronecker, Manifold, ManifoldPer, ManifoldStep, Optimizer,
                       Orthogonal, Rotated,
                       Sphere, Transform)
from .geometry import DEEPSEEK_V41, HYPERP, MOONLIGHT, NGPT, PRESETS, SYNTHESIS, Geometry
from .parameterize import Gauge, MultiplierFree, Rule, UnitInit, format_table, parameterize
from .rules_data import LoadedRules, export_rules, load_rules
from .exponents import Envelope, Mono
from .sde import TrainingScale
from .solve import Derivation, DerivationError, ParamResult, derive, derive_for
from .damping import Damping, damping

__all__ = [
    "__version__", "derive", "derive_for", "parameterize", "format_table", "damping", "Damping",
    "Optimizer", "Chain", "Assignment", "Sphere", "Transform", "Identity", "Elementwise",
    "Orthogonal", "Kronecker", "Rotated", "Grafted", "Manifold", "ManifoldPer", "ManifoldStep", "DecayRadius",
    "Gauge", "MultiplierFree", "UnitInit", "TrainingScale",
    "SGD", "ADAM", "LION", "ADAFACTOR", "MUON", "SHAMPOO", "SHAMPOO2", "SOAP",
    "Geometry", "PRESETS", "HYPERP", "NGPT", "SYNTHESIS", "MOONLIGHT", "DEEPSEEK_V41",
    "Assumptions", "Beta", "Coherence", "GradientScale", "Propagation", "Structure",
    "Derivation", "DerivationError", "ParamResult", "Rule", "LoadedRules", "Envelope", "Mono",
    "Graph", "export_rules", "load_rules", "linear_effective_positions", "optimizer_response_fraction",
    "trace", "Traced", "FrontendError", "EngineOptimizer", "codegen", "validate",
]

_LAZY = {"trace": ("frontend", "trace"), "Traced": ("frontend", "Traced"),
         "FrontendError": ("frontend", "FrontendError"),
         "EngineOptimizer": ("torch_optim", "EngineOptimizer")}
_LAZY["linear_effective_positions"] = ("probes", "linear_effective_positions")
_LAZY["optimizer_response_fraction"] = ("probes", "optimizer_response_fraction")


def __getattr__(name):
    """Load optional torch-facing public modules and names on first access."""
    if name in ("codegen", "validate"):
        value = import_module(f".{name}", __name__)
    elif name in _LAZY:
        module, attribute = _LAZY[name]
        value = getattr(import_module(f".{module}", __name__), attribute)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
