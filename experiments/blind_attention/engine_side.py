"""The engine's side of the blind check, through its shipped objects: the rendered model's constants as a `mc.Spec`,
the tie between the probe's forward and the shipped executor, and the engine's first-step constants and exponents."""
from __future__ import annotations

import torch

from tensor_engine import ADAM
from tensor_engine.assumptions import DataLaw
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _record_pass, draw_inputs, engine_slope, first_step_reading

from cases import base, rendered
from mc import Spec, forward


def spec_of(case: str, optimizer, width: int, base_width: int, batch: int, seq: int, tau: float):
    """(spec, engine objects): effective stds (multiplier x stored), effective lrs per unit base lr (SGD: lr mult^2;
    Adam: lr mult per sign), the scores' multiplier and the loss constant, each read off the shipped model; the loss
    constant and the forward are checked against the shipped executor on one batch (`tie`)."""
    g, d, rules, model, groups = rendered(case, optimizer, width, base_width)
    adam = optimizer is ADAM
    sizes = base(case, width)
    std, lr = {}, {}
    for name in model.first_use:
        op, mult = model.first_use[name], model.multiplier(name)
        std[name] = model.weight_std(op)
        lr[name] = groups[f"{name}__0"] * mult ** (1 if adam else 2)
    scores = next(op for op in g.ops if op.output.name == "scores")
    norm = next((op for op in g.ops if op.kind == "norm"), None)
    spec = Spec(case, adam, batch, seq, width, sizes["heads"], sizes["head_dim"], sizes.get("kv", sizes["heads"]),
                sizes["classes"], model.factor(scores), 1.0, tau, std, lr,
                norm_eps=0.0 if norm is None else norm.attrs.get("eps", 0.0))
    data = DataLaw(gaussian_target_rms=tau)
    torch.manual_seed(0)
    inputs = draw_inputs(model, batch, seq, data)
    outputs, rec, targets = _record_pass(g, model, inputs, batch=batch, seq=seq, data=data)
    y, target = outputs[0].detach(), targets[g.loss_inputs[0]]
    grad = rec[g.loss_inputs[0].name][0].grad
    loss_c = float((grad / (2 * (y - target))).mean())
    spec = Spec(**{**spec.__dict__, "loss_c": loss_c})
    w = {name: (model.multiplier(name) * model.params[f"{name}__0"].detach()).reshape(spec.shape(name))
         for name in model.first_use}
    s_mine, y_mine = forward(spec, w, inputs["x"])
    tie = {"y": float((y_mine - y).abs().max() / y.abs().max()),
           "scores": float((s_mine.permute(0, 2, 3, 1) - rec["scores"][0].detach().reshape(
               batch, seq, seq, spec.heads)).abs().max() / s_mine.abs().max()) if True else None,
           "loss_c": float((grad - 2 * loss_c * (y - target)).abs().max() / grad.abs().max())}
    return spec, (g, d, rules, model), tie


def engine_constants(spec: Spec, objects, optimizer, groups: dict) -> dict:
    """The engine's first-step readings named as `mc.one_seed`'s (mean squares; gains; squared step norms)."""
    g, d, rules, model = objects
    sc = step_constants(model, optimizer, betas=DEFAULT_BETAS, batch=spec.batch, seq_len=spec.seq,
                        data=DataLaw(gaussian_target_rms=spec.tau))
    out = {f"dy {name}": sc.function_space(set(members))["rms"] ** 2 for name, members in groups.items()}
    for (name, _), p in sc.params.items():
        out[f"gain {name}"] = p.gain
        out[f"fro {name}"] = p.step_fro ** 2
    for name, stats in sc.forward.items():
        if name in ("scores", "W_o"):
            out[{"scores": "scores", "W_o": "y"}[name]] = stats[0].rms ** 2
    return out


def engine_exponents(objects, optimizer, names) -> dict:
    """The width exponents the engine states: init forward scale, trained change and first-step change per tensor."""
    g, d, rules, model = objects
    first = first_step_reading(d, optimizer)[1]
    ratios = (1, 2, 4)
    slope = lambda mono: None if mono is None else float(engine_slope(mono, "width", ratios))  # noqa: E731
    return {name: {"init": slope(model.forward_scale(name)), "trained change": slope(d.delta[name]),
                   "first-step change": slope(first.delta[name])} for name in names}
