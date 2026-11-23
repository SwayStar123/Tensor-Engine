"""Shared: the V4.1 CPU release and one measured gradient pass exactly as `validate._module_measure` runs it."""
import torch
torch.set_num_threads(2)
import numpy as np
from experiments.release_models import release
from tensor_engine import validate as V
InitLaw = V.InitLaw


def setup():
    r = release("deepseek_v41", cpu=True)
    traced = r.traced
    base = {name: traced.bases[name] for name in traced.build_axes}
    fixed = {name: value for name, value in traced.bases.items() if name not in traced.build_axes}
    base_model = r.build(**base)
    base_positions = V._node_positions(V._symbolic_trace(base_model, r.example(base_model)), traced.stack_outside)
    roles_at = {base_positions[node]: roles for node, roles in traced.loss_roles.items()}
    return r, base, fixed, roles_at


def model_at(r, base, fixed, seed, **sizes):
    values = {**base, **sizes}
    torch.manual_seed(seed)
    scale = {**fixed, **values}
    model, inputs = V._initialised(r.build(**values), r.example, r.traced, r.derivation, r.rules, scale, "cpu",
                                   InitLaw.GAUSSIAN)
    return model, inputs, scale


def _probe(r, roles_at, model, inputs):
    rec = V._ModuleRecorder(model, inputs, r.traced.stack_outside, frozenset())
    rec.run(*inputs)
    rec.loss(roles_at).backward()


def gradient_pass(r, roles_at, model, inputs, held):
    """The check's two passes (eval probe, then the train-mode step-0 pass whose p.grad the `param` rows read); the
    probe's recorded values are freed before the second pass (the check keeps them: same numbers, half the memory)."""
    traced = r.traced
    traced.hold_modes(model.eval())
    _probe(r, roles_at, model, inputs)
    model.zero_grad()
    held.rewind()
    traced.hold_modes(model.train())
    st = V._ModuleRecorder(model, inputs, traced.stack_outside, frozenset())
    st.run(*inputs)
    st.loss(roles_at).backward()
    return st
