"""Tensor Engine's supported library interface.

Only names in :data:`__all__` are public.
Other modules (tensor_engine.solve and so on) are importable by path for the repository's
tests, tools and experiments, but are private by convention.  Public names load on first
access (PEP 562): importing :mod:`tensor_engine` loads only `graph` and what it imports (the primitives it installs).
"""
from importlib import import_module

from . import graph  # noqa: F401  (first: it anchors the import cycle through the primitives it installs)
from ._version import __version__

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

# submodule -> the public names it defines (literal: tools/test_select.py reads it)
_EXPORTS = {
    "assumptions": ("Assumptions", "Beta", "BroadcastMean", "Coherence", "GradientScale", "JointLaw", "Propagation",
                    "Structure"),
    "capture": ("Capture", "Law", "Obligation", "Outcome"),
    "graph": ("Graph",),
    "init_law": ("InitLaw",),
    "calculus": ("ADAM", "ADAM_MINI", "LION", "MUON", "SGD", "SHAMPOO", "SHAMPOO2", "SOAP", "Assignment", "Chain",
                 "DecayRadius", "Elementwise", "Grafted", "Identity", "Kronecker", "Manifold", "ManifoldPer",
                 "ManifoldStep", "MemoryClass", "MemoryClocks", "Momentum", "Optimizer", "Orthogonal", "Rotated",
                 "SecondMoment", "SpectralBall", "Sphere", "Stiefel", "Transform", "Wrapper"),
    "dual": ("DUAL", "Dual"),
    "relative": ("LAMB", "LARS", "Relative", "started_matrices"),
    "update_norms": ("ADAFACTOR", "ADAMUON", "NORMUON", "Clipped", "PostSecondMoment", "SignOrthogonal", "UnitRMS"),
    "filter_transforms": ("ADEMAMIX", "MARS", "MARS_LION", "MARS_SHAMPOO", "AdEMAMix", "Corrected"),
    "geometry": ("BLOCK_UNIT_RMS", "DEEPSEEK_V41", "HYPERP", "MOONLIGHT", "NGPT", "PRESETS", "SYNTHESIS", "Geometry"),
    "parameterization": ("Gauge", "MultiplierFree", "Rule", "UnitInit", "format_table", "parameterize"),
    "rules_data": ("LoadedRules", "export_rules", "load_rules"),
    "exponents": ("Envelope", "Mono"),
    "sde": ("NO_JOINT_DRIFT_DIFFUSION_SCALING", "CorrectorStatus", "EpsilonResponse", "Exposure", "SkewBatchRegime",
            "StationaryResponse", "TrainingScale", "Undetermined"),
    "solve": ("Derivation", "DerivationError", "ParamResult", "derive", "derive_for"),
    "step_damping": ("Damping", "damping"),
    "frontend": ("trace", "Traced"),
    "errors": ("FrontendError",),
    "torch_optim": ("EngineOptimizer",),
    "probes": ("linear_effective_positions", "optimizer_response_fraction"),
    "linting": ("lint",),
    "findings": ("Finding",),
    "precision.lint": ("Precision",),
}
_MODULES = ("codegen", "validate", "lipschitz", "lipschitz_growth", "min_width")  # public as whole modules
# public name -> (module, attribute); attribute None means the module itself
_LAZY = {name: (module, name) for module, names in _EXPORTS.items() for name in names} | {
    module: (module, None) for module in _MODULES}


def __getattr__(name):
    """Load a public name on first access."""
    if name not in _LAZY:
        raise AttributeError(name)
    module, attribute = _LAZY[name]
    try:
        value = import_module(f".{module}", __name__)  # test-select: the targets are _EXPORTS and _MODULES
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise ModuleNotFoundError(f"tensor_engine.{name} needs torch: pip install 'tensor-engine[torch]'",
                                  name="torch") from error
    if attribute is not None:
        value = getattr(value, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *__all__})
