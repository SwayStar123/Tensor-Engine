"""Print the engine's batch/duration exponents per transform and memory class, and check their uniformity over the
parameters of the 2-layer MLP and the small transformer. Run: python fleet/X08/engine_table.py"""
from dataclasses import replace
from fractions import Fraction

from tensor_engine import TrainingScale, derive_for
from tensor_engine.calculus import ADAM, LION, MUON, SGD, Chain, Elementwise, Identity, Orthogonal
from tensor_engine.model_zoo import models as M
from tensor_engine.sde import Undetermined, parameter_schedules, schedule

FIELDS = ("steps", "lr", "eps", "weight_decay", "weight_decay_decoupled", "weight_decay_gradient_coupled",
          "one_minus_beta1", "one_minus_beta2", "update", "step_diffusion")
CASES = {
    "sgd (no momentum)": lambda m: Identity(memory_class="fixed", form=None),
    "sgd+momentum": lambda m: Identity(memory_class=m),
    "adam": lambda m: Elementwise(memory_class=m),
    "lion": lambda m: Elementwise(damped=False, memory_class=m),
    "muon": lambda m: Orthogonal(memory_class=m),
}


def show(value):
    if isinstance(value, Undetermined):
        return f"UNDETERMINED[{value.reason[:150]}]"
    return str(value)


def scale_for(transform, gamma):
    scale = TrainingScale.noise_dominated(duration_exponent=gamma)
    return replace(scale, stationary_response="centred") if isinstance(transform, Orthogonal) else scale


def main():
    for gamma in (None, Fraction(-1, 2), Fraction(-1)):
        print(f"\n===== noise_dominated, duration_exponent={gamma} =====")
        for name, make in CASES.items():
            for memory in ("fixed", "slow", "hybrid"):
                if name.startswith("sgd (") and memory != "fixed":
                    continue
                try:
                    transform = make(memory)
                    s = schedule(transform, scale_for(transform, gamma), betas=(0.9, 0.95), eps=1e-8)
                except Exception as error:
                    print(f"{name:18s} {memory:6s} REFUSED: {str(error)[:200]}")
                    continue
                print(f"{name:18s} {memory:6s} source={s.response_source}")
                for f in FIELDS:
                    print(f"    {f:32s} {show(getattr(s, f))}")
    print("\n===== per-parameter uniformity (matched gamma) =====")
    scale = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    for gname, graph in (("mlp2", M.mlp(2)), ("transformer", M.transformer())):
        for oname, opt in (("sgd", SGD), ("adam", ADAM), ("lion", LION), ("muon", MUON)):
            try:
                d = derive_for(graph, opt)
                schedules = parameter_schedules(d, opt, replace(scale, stationary_response="centred")
                                                if opt is MUON else scale)
            except Exception as error:
                print(f"{gname} {oname}: REFUSED {str(error)[:300]}")
                continue
            distinct = {}
            for pname, s in schedules.items():
                key = tuple(show(getattr(s, f))[:60] for f in FIELDS)
                distinct.setdefault(key, []).append(pname)
            print(f"{gname} {oname}: {len(schedules)} params, {len(distinct)} distinct schedule(s)")
            for key, names in distinct.items():
                print("   ", names, dict(zip(FIELDS, key)))


if __name__ == "__main__":
    main()
