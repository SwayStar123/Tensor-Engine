"""Tensor Engine: derive hyperparameter scaling rules from a network's structure."""
from .exponents import Envelope, Mono
from .graph import Graph
from .parameterize import SGD, Adam, Muon, MultiplierFree, SignDescent, Sphere, UnitInit, format_table, parameterize
from .rules import Assumptions
from .sde import TrainingScale
from .solve import Derivation, DerivationError, derive, derive_for, evaluate
