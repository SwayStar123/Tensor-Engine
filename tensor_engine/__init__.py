"""Tensor Engine's supported library interface.

Only names in :data:`__all__` are public.
Other modules (tensor_engine.solve and so on) are importable by path for the repository's
tests, tools and experiments, but are private by convention.  Torch-backed public
entry points are loaded on first access so importing :mod:`tensor_engine` stays light.
"""
from .assumptions import Assumptions, Beta, Coherence, GradientScale, Propagation, Structure
from .graph import Graph
from .calculus import (ADAFACTOR, ADAM, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Assignment, Chain,
                       DecayRadius, Elementwise, Grafted, Identity, Kronecker, Manifold, Optimizer, Orthogonal, Rotated,
                       Sphere, Transform)
from .geometry import DEEPSEEK_V41, HYPERP, MOONLIGHT, NGPT, PRESETS, SYNTHESIS, Geometry
from .parameterize import Gauge, MultiplierFree, Rule, UnitInit, format_table, parameterize
from .rules_data import LoadedRules, export_rules, load_rules
from .exponents import Envelope, Mono
from .sde import TrainingScale
from .solve import Derivation, DerivationError, ParamResult, derive, derive_for

__all__ = [
    "derive", "derive_for", "parameterize", "format_table",
    "Optimizer", "Chain", "Assignment", "Sphere", "Transform", "Identity", "Elementwise",
    "Orthogonal", "Kronecker", "Rotated", "Grafted", "Manifold", "DecayRadius",
    "Gauge", "MultiplierFree", "UnitInit", "TrainingScale",
    "SGD", "ADAM", "LION", "ADAFACTOR", "MUON", "SHAMPOO", "SHAMPOO2", "SOAP",
    "Geometry", "PRESETS", "HYPERP", "NGPT", "SYNTHESIS", "MOONLIGHT", "DEEPSEEK_V41",
    "Assumptions", "Beta", "Coherence", "GradientScale", "Propagation", "Structure",
    "Derivation", "DerivationError", "ParamResult", "Rule", "LoadedRules", "Envelope", "Mono",
    "Graph", "export_rules", "load_rules", "linear_effective_positions",
    "trace", "Traced", "FrontendError", "EngineOptimizer", "codegen", "validate",
]

def __getattr__(name):
    """Load optional torch-facing public modules and names on first access."""
    if name == "codegen":
        from . import codegen as value
    elif name == "validate":
        from . import validate as value
    elif name in ("trace", "Traced", "FrontendError"):
        from . import frontend
        value = getattr(frontend, name)
    elif name == "EngineOptimizer":
        from .torch_optim import EngineOptimizer as value
    elif name == "linear_effective_positions":
        from .probes import linear_effective_positions as value
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
