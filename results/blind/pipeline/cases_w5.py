"""Blind wave 5 (P190): SGD on the MoE, mHC and vision models, and batch / duration on an MoE along experts."""
from dataclasses import replace

from cases import Case  # noqa: F401  (cases is loaded first: it registers this module)
from cases_w4b import _BD, _weak_force

SGD = (("SGD", "SGD", "mup"),)


def register(cases):
    for new, old in (("w5-dsmoe-sgd", "w4-dsmoe"), ("w5-mhc-sgd", "w4-mhc"), ("w5-vit-sgd", "vit"),
                     ("w5-resnet-sgd", "resnet")):
        cases[new] = replace(cases[old], name=new, optimizers=SGD)
    old = cases["w4-auxfree"]
    cases["w5-auxfree-bd"] = replace(old, name="w5-auxfree-bd", optimizers=(("ADAMW_BD", "ADAM", "mup"),),
                                     trace_kwargs={**old.trace_kwargs, **_BD}, training=_weak_force)
