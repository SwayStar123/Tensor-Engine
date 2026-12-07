"""Shared model setup and probes for cross-architecture matching tests."""
from experiments.demos.architecture_part import data_law
from tensor_engine import ADAM, architecture_part, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of


def _kappa(model) -> dict:
    """Matching tests: kappa's Monte Carlo at its cheapest (`tests/test_tp_kappa.py`) on a skewed target law."""
    return {"replicas": 2, "virtual": 8, "data": data_law(model)}


def _matching_only(model) -> dict:
    """Matching tests: no first steps (`test_matching_without_first_steps_is_the_matching_with_them` shows matching,
    shares, gates and unmatched reasons identical without them)."""
    return {"data": data_law(model), "kappa": False}


def _model_from_setup(setup, base, depth=None):
    return GraphModel(*setup, Shape(base, _ratios_of({"width": 1.0}), depth or {}))


def _model(graph, base, depth=None):
    derivation = derive_for(graph, ADAM)
    return _model_from_setup((graph, derivation, parameterize(derivation, ADAM)), base, depth)


def _part_for_models(source, target, batch=2, seq_len=8, **options):
    return architecture_part(source, target, ADAM, betas=DEFAULT_BETAS, batch=batch, seq_len=seq_len,
                             **(options or _matching_only(source)))


def _part(source, target, base, batch=2, seq_len=8, depth=None):
    return _part_for_models(_model(source, base, depth), _model(target, base, depth), batch, seq_len)
