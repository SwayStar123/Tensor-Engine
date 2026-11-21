"""Wave-4 blind cases B (P180-P189) on the P157 standalone models: optimizer variants on the dense Llama, batch /
duration axes, geometries, vision under Muon. Optimizer objects are built lazily (zero-arg callables), so importing
this module needs no tensor_engine."""
import dataclasses
from fractions import Fraction

import torch

from cases import SEQ, SEQS, VOCAB, Case, _llama, _tokens

BATCH_BASE, TOKENS_BASE = SEQS, SEQS * SEQ * 4096      # reference B = 8 sequences, D = 2^20 tokens (4096 steps)


def _soap(spread):
    def build():
        from tensor_engine.calculus import Chain, Rotated
        return Chain(Rotated(True, True, rank="one", spread=spread), "soap")
    return build


def _adafactor(moment, clipped=True, relative=False):
    def build():
        from tensor_engine.calculus import Chain, Elementwise
        from tensor_engine.relative import Relative
        from tensor_engine.update_norms import Clipped
        transform = Elementwise(power=2, moment=moment)
        transform = Clipped(transform, 1.0) if clipped else transform
        transform = Relative(transform, normalised=False) if relative else transform
        name = "adafactor" + ("" if moment == "factored" else "_unfactored") + ("" if clipped else "_unclipped")
        return Chain(transform, name + ("_relative" if relative else ""))
    return build


def _hidden(update):
    """Moonlight's split with ``update`` (a tensor_engine name) on the matrices whose fans both grow, Adam elsewhere."""
    def build():
        import tensor_engine
        from tensor_engine import ADAM
        from tensor_engine.calculus import Assignment
        from tensor_engine.param_geometry import both_fans_grow, is_matrix, is_vector
        chain = getattr(tensor_engine, update)
        return Assignment([(is_vector, ADAM, None), (both_fans_grow, chain, None), (is_matrix, ADAM, None)],
                          f"{chain.name}_hidden")
    return build


def _weak_force(derivation):
    """`experiments/release/arms.py::engine_training`: the weak-force convention over the exposures' axes."""
    from tensor_engine.sde import TrainingScale, parameter_exposures
    exposures = parameter_exposures(derivation.graph, derivation.trained_uses)
    return TrainingScale.weak_force(*sorted({axis for e in exposures.values() for axis in e.scale.axes}))


_ONE_TOKEN = lambda model: (torch.randint(0, VOCAB, (1, 1)),)      # one use per step: the rank-one model's counts

# (name, optimizers, example, trace_kwargs, training)
_LLAMA = (
    ("w4-llama-soap", (("SOAP", "SOAP", "mup"),), _tokens(VOCAB), {}, None),
    ("w4-llama-soap-rank1", (("SOAP_HALF", _soap(Fraction(1, 2)), "mup"), ("SOAP_OWN", _soap(Fraction(0)), "mup")),
     _ONE_TOKEN, {}, None),
    ("w4-llama-adafactor", (("AF_ENTRY", _adafactor("entry"), "mup"),
                            ("AF_NOCLIP", _adafactor("factored", clipped=False), "mup")), _tokens(VOCAB), {}, None),
    ("w4-llama-adafactor-rel", (("AF_REL", _adafactor("factored", relative=True), "mup"),), _tokens(VOCAB), {},
     None),
    ("w4-llama-relative", (("LAMB", "LAMB", "mup"), ("LARS", "LARS", "mup")), _tokens(VOCAB), {}, None),
    ("w4-llama-mini-ademamix", (("ADAM_MINI", "ADAM_MINI", "mup"), ("ADEMAMIX", "ADEMAMIX", "mup")), _tokens(VOCAB),
     {}, None),
    ("w4-llama-mars", (("MARS", "MARS", "mup"), ("MARS_LION", "MARS_LION", "mup")), _tokens(VOCAB), {}, None),
    ("w4-llama-normuon", (("NORMUON", _hidden("NORMUON"), "mup"), ("ADAMUON", _hidden("ADAMUON"), "mup")),
     _tokens(VOCAB), {}, None),
    ("w4-llama-ngpt", (("NGPT", "NGPT", "mup"),), _tokens(VOCAB), {}, None),
    ("w4-llama-unit", (("UNIT_ADAMW", "ADAM", "unit"),), _tokens(VOCAB), {}, None),
    ("w4-llama-hyperp", (("HYPERP", "HYPERP", "mup"),), _tokens(VOCAB), {}, None),
)
_BD = {"scale_bases": {"batch": BATCH_BASE, "tokens": TOKENS_BASE}}
_LLAMA += tuple((f"w4-llama-bd-{tag}", ((label, opt, "mup"),), _tokens(VOCAB), _BD, _weak_force)
                for tag, label, opt in (("adamw", "ADAMW_BD", "ADAM"), ("sgd", "SGD_BD", "SGD"),
                                        ("muon", "MUON_BD", "MOONLIGHT")))


def register(CASES):
    for name, optimizers, example, trace_kwargs, training in _LLAMA:
        CASES[name] = Case(name, "llama", *_llama(("attention",)), example, {"idx": "BT"},
                           {"width": (256, 512), "depth": (1, 2)}, optimizers, CASES["llama"].equiv_sizes,
                           trace_kwargs=trace_kwargs, training=training)
    for model in ("vit", "resnet", "cnn"):      # the Moonlight split, traced as the AdamW wave traced them
        CASES[f"w4-{model}-muon"] = dataclasses.replace(CASES[model], name=f"w4-{model}-muon",
                                                        optimizers=(("VMUON", "MOONLIGHT", "mup"),))
