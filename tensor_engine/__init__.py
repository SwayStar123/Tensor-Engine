"""Tensor Engine's supported library interface.

Only names in :data:`__all__` are public: ``__version__``, the names ``_EXPORTS`` lists and the ``_MODULES``.
Other modules (tensor_engine.solve and so on) are importable by path for the repository's
tests, tools and experiments, but are private by convention.  Public names load on first
access (PEP 562): importing :mod:`tensor_engine` loads only `graph` and what it imports (the primitives it installs).
"""
from importlib import import_module

from . import graph  # noqa: F401  (first: it anchors the import cycle through the primitives it installs)
from ._version import __version__

# submodule -> the public names it defines (literal: tools/test_select.py reads it)
_EXPORTS = {
    "assumptions": ("Assumptions", "BroadcastMean", "Coherence", "GradientScale", "Propagation", "Structure",
                    "format_stated"),
    "graph": ("Graph",),
    "objectives": ("CROSS_ENTROPY", "MSE", "Objective"),
    "init_law": ("InitLaw",),
    "buffers": ("AlibiSlopes", "RotaryFrequencies"),
    "calculus": ("ADAM", "ADAM_MINI", "LION", "MUON", "SGD", "SHAMPOO", "SHAMPOO2", "SOAP", "Assignment", "Chain",
                 "Elementwise", "Grafted", "Kronecker", "Manifold", "Momentum", "Orthogonal", "Rotated", "SpectralBall",
                 "Sphere", "Stiefel"),
    "dual": ("DUAL",),
    "relative": ("LAMB", "LARS"),
    "update_norms": ("ADAFACTOR", "ADAMUON", "NORMUON", "UnitRMS"),
    "filter_transforms": ("ADEMAMIX", "MARS", "MARS_LION", "MARS_SHAMPOO", "AdEMAMix"),
    "geometry": ("HYPERP", "PRESETS", "Geometry"),
    "parameterization": ("Gauge", "MultiplierFree", "Rule", "UnitInit", "coefficient_premises", "factor_branches",
                         "format_table", "parameterize"),
    "rules_data": ("export_rules", "load_rules"),
    "exponents": ("Envelope", "Mono"),
    "depth_law": ("depth_factors",),
    "sde": ("Exposure", "TrainingScale", "Undetermined"),
    "solve": ("Derivation", "DerivationError", "derive", "derive_for"),
    "step_damping": ("damping",),
    "frontend": ("trace", "Traced"),
    "errors": ("CoreUnavailableWarning", "FrontendError"),
    "torch_optim": ("EngineOptimizer",),
    "linting": ("lint",),
    "precision.lint": ("Precision",),
    "tp.reference": ("derive_in_limit_regime", "limit_reference"),
}
_MODULES = ("codegen", "validate", "verification", "lipschitz", "lipschitz_growth", "min_width",
            "finite_width", "formats")  # public whole modules
# public name -> (module, attribute); attribute None means the module itself
_LAZY = {name: (module, name) for module, names in _EXPORTS.items() for name in names} | {
    module: (module, None) for module in _MODULES}
__all__ = ["__version__", *_LAZY]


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
