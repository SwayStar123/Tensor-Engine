"""Tensor Engine: derive hyperparameter scaling rules from a network's structure."""
from .exponents import Mono
from .graph import Graph
from .parameterize import SGD, Adam, Muon, MultiplierFree, SignDescent, UnitInit, format_table, parameterize
from .rules import Assumptions
from .solve import Derivation, DerivationError, derive, evaluate
