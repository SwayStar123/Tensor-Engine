"""The engine-side originals of the primitive probes (P170-P179): the standalone probe classes, executed in a fresh copy
of their module whose written-out functions are replaced by the torch-level functions the frontend traces to a
primitive (`Primitive.traced`). Files not listed here trace plain torch: their original is the standalone class."""
from functools import cache

from cases import standalone


def _traced_functions():
    """Standalone function name -> the engine function it inlines, per model file."""
    from tensor_engine import torch_ops
    from tensor_engine.primitives.depth_push import depth_push
    from tensor_engine.primitives.depth_read import depth_read
    from tensor_engine.primitives.depth_stack import depth_stack
    from tensor_engine.primitives.grouped import grouped_linear
    from tensor_engine.primitives.mix import mix
    from tensor_engine.primitives.pool import pool
    from tensor_engine.primitives.rope import rotary
    from tensor_engine.primitives.route import route
    from tensor_engine.primitives.shortconv import short_conv
    from tensor_engine.primitives.sink_softmax import sink_softmax
    return {
        "prim_combine": {"mix": mix},
        "prim_scores": {"rotary": rotary, "sink_softmax": sink_softmax},
        "prim_sequence": {"short_conv": short_conv, "delta_rule": torch_ops.delta_rule},
        "prim_pooling": {"pool": pool},
        "prim_routing": {"grouped_linear": grouped_linear, "route": route},
        "prim_streams": {"mix": mix, "sinkhorn": torch_ops.sinkhorn, "hyper_residual": torch_ops.hyper_residual,
                         "depth_stack": depth_stack, "depth_push": depth_push, "depth_read": depth_read},
    }


@cache
def module(file):
    """The probe module ``file`` as the engine traces it."""
    found = standalone(file)
    for name, function in _traced_functions().get(file, {}).items():
        if not callable(getattr(found, name, None)):
            raise AttributeError(f"models/{file}.py has no function {name!r} to replace")
        setattr(found, name, function)
    return found


def original(file, cls):
    """(**sizes) -> the engine-side probe ``cls`` of ``models/<file>.py``."""
    return lambda **sizes: getattr(module(file), cls)(**sizes)
