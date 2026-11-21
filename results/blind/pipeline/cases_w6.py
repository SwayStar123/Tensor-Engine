"""Blind wave E (P310) at master 3e44c256d."""
from dataclasses import replace

from cases import _vision
from cases_w4 import MIXTRAL, _built, _lora
from cases_w4b import _BD, _adafactor, _hidden, _weak_force


def _soap_refresh():
    from tensor_engine import Chain, Rotated
    return Chain(Rotated(every=1))


def _row_sphere():
    from tensor_engine import ADAM, Sphere
    return Sphere(ADAM, per="row", step="normalized")


def register(cases):
    from tensor_engine import ADAM

    for suffix, base, label, update, gauge in (
            ("finegrained-muon", "w4-finegrained", "K3MUON", "MOONLIGHT", "mup"),
            ("auxfree-muon", "w4-auxfree", "K3MUON", "MOONLIGHT", "mup"),
            ("mhc-lion", "w4-mhc", "LION", "LION", "mup"),
            ("llama-soap-spread", "w4-llama-soap", "SOAP_REFRESH", _soap_refresh, "mup"),
            ("llama-unit-muon", "w4-llama-unit", "UNIT_MUON", "MOONLIGHT", "unit"),
            ("llama-sphere", "w4-llama-ngpt", "ROW_SPHERE", _row_sphere, "mup"),
            ("resnet-normuon", "w4-resnet-muon", "RESNET_NORMUON", _hidden("NORMUON"), "mup")):
        name = f"wE-{suffix}"
        cases[name] = replace(cases[base], name=name, optimizers=((label, update, gauge),))

    fine = cases["wE-finegrained-muon"]
    # Keep the base routed use count (64) below both expert fans for the rank reading.
    cases[fine.name] = replace(fine, axes={**fine.axes, "width": (128, 256)})
    name = "wE-mixtral-experts"
    mixtral = cases["w4-mixtral"]
    original, copy = _built("MoELM", {k: v for k, v in MIXTRAL.items() if k != "experts"})
    cases[name] = replace(mixtral, name=name, original=original, copy=copy,
                          axes={**mixtral.axes, "experts": (8, 16)},
                          equiv_sizes=({"width": 32, "depth": 2, "experts": 8},
                                       {"width": 64, "depth": 1, "experts": 16}))

    for suffix, base, label, update in (
            ("mhc-bd", "w4-mhc", "ADAMW_BD", "ADAM"),
            ("llama-bd-lion", "llama", "LION_BD", "LION"),
            ("llama-bd-adafactor", "llama", "AF_BD", "ADAFACTOR"),
            ("gdn-bd-adamw", "gdn", "ADAMW_BD", "ADAM")):
        name = f"wE-{suffix}"
        old = cases[base]
        cases[name] = replace(old, name=name, optimizers=((label, update, "mup"),),
                              trace_kwargs={**old.trace_kwargs, **_BD}, training=_weak_force)

    name = "wE-llama-adafactor-default"
    cases[name] = replace(cases["w4-llama-adafactor"], name=name,
                          optimizers=(("AF_FACTORED", "ADAFACTOR", "mup"),
                                      ("AF_ENTRY_NOCLIP", _adafactor("entry", clipped=False), "mup")))

    name = "wE-vit-muon-depth"
    vit = cases["w4-vit-muon"]
    original, copy = _vision("experiments.models.vit", "ViT", "vit", False)
    cases[name] = replace(vit, name=name, original=original, copy=copy, widths=None, trace_kwargs={},
                          axes={"width": vit.widths, "n_layer": (1, 2), "mlp_ratio": (4, 8)},
                          equiv_sizes=({"width": 64, "n_layer": 2, "mlp_ratio": 4},
                                       {"width": 128, "n_layer": 1, "mlp_ratio": 8}))

    lora = cases["w4-lora-rank"]
    original, copy = _lora({})
    for suffix, optimizers in (("lora-muon", (("LORA_MUON", "MOONLIGHT", "mup"),)),
                               ("lora-depth", lora.optimizers)):
        name = f"wE-{suffix}"
        cases[name] = replace(lora, name=name, original=original, copy=copy, optimizers=optimizers,
                              axes={**lora.axes, "n_layer": (1, 2)}, trace_kwargs={"pretrained": ADAM},
                              equiv_sizes=({"width": 64, "rank": 16, "n_layer": 1},
                                           {"width": 32, "rank": 8, "n_layer": 2}))
