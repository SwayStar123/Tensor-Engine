"""The transformer width runs `tests/test_conformance.py` reads, built in a fresh interpreter (`tests.disk_cache`) that
imports this module alone."""
import pickle

from tensor_engine import ADAMUON, DUAL, NORMUON
from tensor_engine.calculus import ADAM, MUON
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.validate import conformance, powered_seeds

TRANSFORMER = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
TRANSFORMER_SEEDS = powered_seeds(18)    # 18 needed at 16 seeds (the damped q / k norm gains under the uniform law)


def reading(opt):
    """``opt`` with every rank-reading transform at rank "auto": read at the measurement's counts
    (`validate.at_measurement`), not the default full rank a training run's batch x positions above the widths has."""
    return opt.with_settings(rank="auto")


WIDTH_OPTIMIZERS = {o.name: o for o in (ADAM, *map(reading, (MUON, DUAL, NORMUON, ADAMUON)))}


def build(opt, init_law) -> bytes:
    """One width run of the transformer, pickled."""
    return pickle.dumps(conformance(deep_transformer(modern=True), WIDTH_OPTIMIZERS[opt], "width", ratios=(1, 2, 4, 8),
                                    base=TRANSFORMER, base_depth={"stream": 2}, batch=1, seq=4,
                                    seeds=TRANSFORMER_SEEDS, gradient_scale="init", init_law=init_law))
