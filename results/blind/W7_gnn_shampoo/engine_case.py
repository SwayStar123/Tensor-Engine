from tensor_engine import SHAMPOO, derive_for, parameterize, trace

from model import Model, example

AXES = {"width": (32, 64), "depth": (1, 2)}
LAYOUTS = {"nodes": "BTF", "edges": "BTSF", "adj": "BTS"}


def freeze():
    traced = trace(lambda width, depth: Model(width=width, depth=depth), lambda model: example(4), None, LAYOUTS,
                   axes=AXES)
    derivation = derive_for(traced.graph, SHAMPOO)
    rules = parameterize(derivation, SHAMPOO)
    return dict(traced=traced, derivation=derivation, rules=rules, optimizer=SHAMPOO,
                model=Model(width=AXES["width"][0], depth=AXES["depth"][0]))
