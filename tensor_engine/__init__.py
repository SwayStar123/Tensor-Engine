"""Tensor Engine: derive hyperparameter scaling rules from a network's structure."""
from .exponents import Envelope, Mono
from .graph import Graph
from .calculus import ADAM, LION, MUON, SGD, Sphere
from .parameterize import MultiplierFree, UnitInit, format_table, parameterize
from .assumptions import Assumptions, Beta, Coherence, GradientScale, Propagation, Structure
from .sde import TrainingScale
from .solve import Derivation, DerivationError, derive, derive_for, evaluate
from .rules_data import LoadedRules, export_rules, load_rules
