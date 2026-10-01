"""Tensor Engine: derive hyperparameter scaling rules from a network's structure."""
from .exponents import Envelope, Mono
from .graph import Graph
from .calculus import ADAM, LION, MUON, SGD, Sphere
from .parameterize import MultiplierFree, UnitInit, format_table, parameterize
from .rules import Assumptions
from .sde import TrainingScale
from .solve import Derivation, DerivationError, derive, derive_for, evaluate
