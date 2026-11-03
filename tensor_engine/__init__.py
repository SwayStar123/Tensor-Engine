"""Tensor Engine's supported library interface.

Only names in :data:`__all__` are public.
Other modules (tensor_engine.solve and so on) are importable by path for the repository's
tests, tools and experiments, but are private by convention.  Torch-backed public
entry points are loaded on first access so importing :mod:`tensor_engine` stays light.
"""
from importlib import import_module

from ._version import __version__

from .assumptions import (Assumptions, Beta, BroadcastMean, Coherence, GradientScale, JointLaw, Propagation,
                          Structure)
from .capture import Capture, Law, Obligation, Outcome
from .graph import Graph
from .init_law import InitLaw
from .calculus import (ADAM, ADAM_MINI, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Assignment, Chain,
                       DecayRadius, Elementwise, Grafted, Identity, Kronecker, Manifold, ManifoldPer, ManifoldStep,
                       MemoryClass, MemoryClocks, Momentum, Optimizer,
                       Orthogonal, Rotated, SecondMoment,
                       SpectralBall, Sphere, Stiefel, Transform, Wrapper)
from .dual import DUAL, Dual
from .relative import LAMB, LARS, Relative, started_matrices
from .update_norms import ADAFACTOR, ADAMUON, NORMUON, Clipped, PostSecondMoment, SignOrthogonal, UnitRMS
from .filter_transforms import ADEMAMIX, MARS, MARS_LION, MARS_SHAMPOO, AdEMAMix, Corrected
from .geometry import BLOCK_UNIT_RMS, DEEPSEEK_V41, HYPERP, MOONLIGHT, NGPT, PRESETS, SYNTHESIS, Geometry
from .parameterize import Gauge, MultiplierFree, Rule, UnitInit, format_table, parameterize
from .rules_data import LoadedRules, export_rules, load_rules
from .exponents import Envelope, Mono
from .sde import (NO_JOINT_DRIFT_DIFFUSION_SCALING, CorrectorStatus, EpsilonResponse, Exposure, SkewBatchRegime,
                  StationaryResponse, TrainingScale, Undetermined)
from .solve import Derivation, DerivationError, ParamResult, derive, derive_for
from .damping import Damping, damping

__all__ = [
    "__version__", "derive", "derive_for", "parameterize", "format_table", "damping", "Damping",
    "Optimizer", "Chain", "Assignment", "Sphere", "Transform", "Wrapper", "Identity", "Elementwise", "SecondMoment",
    "Orthogonal", "Kronecker", "Rotated", "Grafted", "Manifold", "Stiefel", "SpectralBall", "ManifoldPer",
    "ManifoldStep", "DecayRadius",
    "Gauge", "MultiplierFree", "UnitInit", "TrainingScale", "Exposure", "MemoryClass", "MemoryClocks", "Momentum",
    "StationaryResponse", "SkewBatchRegime", "EpsilonResponse", "CorrectorStatus",
    "Undetermined", "NO_JOINT_DRIFT_DIFFUSION_SCALING",
    "SGD", "ADAM", "LION", "ADAFACTOR", "ADAM_MINI", "MUON", "SHAMPOO", "SHAMPOO2", "SOAP", "DUAL", "Dual", "LAMB",
    "LARS", "Relative", "started_matrices", "NORMUON", "ADAMUON", "ADEMAMIX", "AdEMAMix", "MARS", "MARS_LION", "MARS_SHAMPOO", "Corrected",
    "Clipped", "PostSecondMoment", "SignOrthogonal", "UnitRMS",
    "Geometry", "PRESETS", "HYPERP", "NGPT", "SYNTHESIS", "MOONLIGHT", "BLOCK_UNIT_RMS", "DEEPSEEK_V41",
    "Assumptions", "Beta", "BroadcastMean", "Coherence", "GradientScale", "JointLaw", "Propagation", "Structure",
    "Derivation", "DerivationError", "ParamResult", "Capture", "Obligation", "Outcome", "Law",
    "Rule", "LoadedRules", "Envelope", "Mono",
    "Graph", "InitLaw", "export_rules", "load_rules", "linear_effective_positions", "optimizer_response_fraction",
    "trace", "Traced", "FrontendError", "EngineOptimizer", "codegen", "validate", "lipschitz",
    "lipschitz_growth", "min_width", "lint", "Finding", "Precision",
]

# public name -> (module, attribute); attribute None means the module itself
_LAZY = {"trace": ("frontend", "trace"), "Traced": ("frontend", "Traced"),
         "FrontendError": ("errors", "FrontendError"),
         "EngineOptimizer": ("torch_optim", "EngineOptimizer"),
         "linear_effective_positions": ("probes", "linear_effective_positions"),
         "optimizer_response_fraction": ("probes", "optimizer_response_fraction"),
         "codegen": ("codegen", None), "validate": ("validate", None),
         "lipschitz": ("lipschitz", None), "lipschitz_growth": ("lipschitz_growth", None),
         "min_width": ("min_width", None),
         "lint": ("linting", "lint"), "Finding": ("findings", "Finding"),
         "Precision": ("precision.lint", "Precision")}


def __getattr__(name):
    """Load optional torch-facing public modules and names on first access."""
    if name not in _LAZY:
        raise AttributeError(name)
    module, attribute = _LAZY[name]
    try:
        value = import_module(f".{module}", __name__)
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise ModuleNotFoundError(f"tensor_engine.{name} needs torch: pip install 'tensor-engine[torch]'",
                                  name="torch") from error
    if attribute is not None:
        value = getattr(value, attribute)
    globals()[name] = value
    return value
