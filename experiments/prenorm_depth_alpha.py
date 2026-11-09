"""Measure pre/post propagated-change coherence in the gained pre-norm stack."""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, Assumptions, Graph, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import prenorm_mlp_stack
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

D = torch.float64
BASE_LR, BASE_EPS = 0.5, 1e-12


@dataclass(frozen=True)
class DepthStatistics:
    depth: int
    means: dict[str, float]
    sample_sds: dict[str, float]
    samples: dict[str, list[float]]


@dataclass(frozen=True)
class Measurement:
    steps: int
    alpha: float
    arm: str
    width: int
    depths: list[DepthStatistics]
    slopes: dict[str, float]
    slope_ses: dict[str, float]
    ratio_128_16: dict[str, float | None]


@dataclass(frozen=True)
class ExternalSetup:
    model: GraphModel
    x: torch.Tensor
    groups: list[dict]
    loss: str
    pooling: str
    betas: tuple[float, float]


def mean_square(x: torch.Tensor) -> float:
    return float(x.square().mean())


def _gained_derivation(alpha: float):
    imposed = None if alpha == 1 else Mono.of(depth=str(-alpha))
    graph = prenorm_mlp_stack(imposed, gain=True)
    independent = () if imposed is None else ("depth",)
    derivation = derive_for(graph, ADAM, Assumptions(), init_independent_of=independent)
    if derivation.unresolved:
        raise RuntimeError("gained pre-norm derivation failed: " + "; ".join(derivation.unresolved))
    return graph, derivation


def build_case(alpha: float, n: int, depth: int, seed: int) -> tuple[GraphModel, torch.Tensor]:
    graph, derivation = _gained_derivation(alpha)
    shape = Shape(
        {"in": 1, "d_model": 1, "d_ff": 1, "out": 1},
        {"width": float(n), "depth": float(depth)},
        {"stream": 1},
    )
    torch.manual_seed(seed)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), shape).to(D)
    return model, torch.ones(1, 1, 1, dtype=D)


def _forward_and_loss(model: GraphModel, x: torch.Tensor, *, record: bool = False):
    logits, recorded = model(None, inputs={"x": x}, record=record)
    return recorded, torch.nn.functional.softplus(-logits[0].squeeze())


def _gain_parameters(model: GraphModel) -> set[str]:
    block_names = set()
    for block in model.blocks.values():
        for layer in range(model.shape.blocks(model.graph, block.stream.name)):
            for op in block.ops:
                if op.kind == "norm" and op.param is not None:
                    block_names.add(model._key(op, layer))
    return block_names


def _groups(model: GraphModel, depth: int, alpha: float, arm: str) -> list[dict]:
    groups = param_groups(model, BASE_LR, BASE_EPS, optimizer=ADAM, base_betas=(0.9, 0.99))
    gains = _gain_parameters(model)
    for group in groups:
        if group["name"] in gains:
            if arm == "frozen":
                group["lr"] = 0.0
            elif arm == "scaled":
                group["lr"] *= depth ** -alpha
    return groups


def _states(recorded: dict[str, list[torch.Tensor]]) -> list[torch.Tensor]:
    return [recorded["W_e"][0], *recorded["res"]]


def _block_change(model: GraphModel, layer: int, x: torch.Tensor) -> torch.Tensor:
    if len(model.blocks) != 1:
        raise ValueError(f"coherence measurement requires one stream, got {len(model.blocks)}")
    block = next(iter(model.blocks.values()))
    values = {block.stream: x}
    for op in block.ops:
        model._run(op, values, layer, None)
    return values[block.output] - x


def _channel_terms(old_model: GraphModel, model: GraphModel, old_states, new_states, depth: int):
    pre, pre_own, post, post_own = [], [], [], []
    for layer in range(depth):
        old_old = _block_change(old_model, layer, old_states[layer])
        old_new = _block_change(old_model, layer, new_states[layer])
        new_old = _block_change(model, layer, old_states[layer])
        new_new = _block_change(model, layer, new_states[layer])
        pre.append(old_new - old_old)
        pre_own.append(new_new - old_new)
        post.append(new_new - new_old)
        post_own.append(new_old - old_old)
    return pre, pre_own, post, post_own


def _kappa_parts(parts: list[torch.Tensor]) -> tuple[float, float]:
    return mean_square(sum(parts)), sum(mean_square(part) for part in parts)


def run_case(n: int, depth: int, alpha: float, arm: str, seed: int, steps: int = 1) -> dict[str, float]:
    if arm not in {"engine", "scaled", "frozen"}:
        raise ValueError(f"unknown gain arm {arm!r}")
    model, x = build_case(alpha, n, depth, seed)
    optimizer = EngineOptimizer(_groups(model, depth, alpha, arm))
    result = None
    for _ in range(steps):
        old_model = copy.deepcopy(model)
        old_recorded, loss = _forward_and_loss(model, x, record=True)
        old_states = [value.detach().clone() for value in _states(old_recorded)]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            new_recorded, _ = _forward_and_loss(model, x, record=True)
            new_states = _states(new_recorded)
            pre, pre_own, post, post_own = _channel_terms(
                old_model, model, old_states, new_states, depth,
            )
            delta = new_states[-1] - old_states[-1] - (new_states[0] - old_states[0])
            pre_residual = delta - sum(pre) - sum(pre_own)
            post_residual = delta - sum(post) - sum(post_own)
            result = {
                "pre_kappa": mean_square(sum(pre)) / sum(mean_square(p) for p in pre),
                "post_kappa": mean_square(sum(post)) / sum(mean_square(p) for p in post),
                "residual": max(float(pre_residual.abs().max()), float(post_residual.abs().max())),
            }
    if result is None:
        raise ValueError(f"steps must be positive, got {steps}")
    return result


def _external_derivation(*, final_norm: bool, rms_eps: float, init_independent_of_depth: bool):
    graph = Graph()
    d_in = graph.dim("in")
    d_model = graph.dim("d_model", width=1)
    d_ff = graph.dim("d_ff", width=1)
    d_out = graph.dim("out")
    h = graph.linear(graph.input("x", d_in, encoding="dense"), d_model, "W_e")
    h = graph.stream(h, "stream", depth=Mono.of(depth=1))
    branch = graph.norm(h, "ln", gain=True, eps=rms_eps)
    branch = graph.linear(branch, d_ff, "W_a")
    branch = graph.act(branch, "relu", name="act")
    branch = graph.linear(branch, d_model, "W_b")
    h = graph.residual(h, branch, "res", scale=Mono.of(depth="-1/2"))
    if final_norm:
        h = graph.norm(h, "ln_f", eps=rms_eps)
    graph.loss(graph.linear(h, d_out, "W_out"))
    independent = ("depth",) if init_independent_of_depth else ()
    derivation = derive_for(graph, ADAM, Assumptions(), init_independent_of=independent)
    if derivation.unresolved:
        raise RuntimeError("external gained pre-norm derivation failed: " + "; ".join(derivation.unresolved))
    return graph, derivation


def build_external_case(
    n: int,
    depth: int,
    seed: int,
    *,
    final_norm: bool = False,
    rms_eps: float = 0.1,
    init_independent_of_depth: bool = True,
) -> tuple[GraphModel, torch.Tensor]:
    """Build the unverified external source's one-step instance on the shipped path."""
    graph, derivation = _external_derivation(
        final_norm=final_norm, rms_eps=rms_eps, init_independent_of_depth=init_independent_of_depth)
    shape = Shape(
        {"in": 1, "d_model": 1, "d_ff": 1, "out": 1},
        {"width": float(n), "depth": float(depth)},
        {"stream": 1},
    )
    torch.manual_seed(seed)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), shape).to(D)
    return model, torch.ones(1, 1, 1, dtype=D)


def _external_setup(
    n: int,
    depth: int,
    seed: int,
    *,
    final_norm: bool = False,
    loss: str = "linear",
    rms_eps: float = 0.1,
    head_trained: bool = True,
    adam_eps: float | None = None,
    a: float = 1e-3,
    b: float = 1e-3,
    gain_rate: float = 0.5,
    embedding_rate: float = 0.5,
    pooling: str = "pooled",
    adam_beta2: float = 0.999,
    rates: str = "external",
):
    if loss not in {"linear", "softplus"}:
        raise ValueError(f"unknown loss {loss!r}")
    if pooling not in {"pooled", "mean_of_ratios"}:
        raise ValueError(f"unknown pooling {pooling!r}")
    if rates not in {"external", "engine"}:
        raise ValueError(f"unknown rate arm {rates!r}")
    external_rates = {
        "a": (a, 1e-3),
        "b": (b, 1e-3),
        "gain_rate": (gain_rate, 0.5),
        "embedding_rate": (embedding_rate, 0.5),
    }
    changed_external_rates = [name for name, (value, default) in external_rates.items() if value != default]
    if rates != "external" and changed_external_rates:
        names = ", ".join(changed_external_rates)
        raise ValueError(f"rate arm {rates!r} does not accept external rate options: {names}")
    model, x = build_external_case(
        n,
        depth,
        seed,
        final_norm=final_norm,
        rms_eps=rms_eps,
    )
    c = depth ** -0.5
    if rates == "external":
        base_rates = {
            "W_e": embedding_rate,
            "W_a": a / n,
            "W_b": b * c / n,
            "ln": gain_rate,
            "ln_f": 0.0,
            "W_out": 1 / (2 * n),
        }
        groups = param_groups(model, 1.0, c * c / n, optimizer=ADAM, base_betas=(0.9, 0.99))
        for group in groups:
            base_name = group["name"].rsplit("__", 1)[0]
            group["lr"] = base_rates[base_name]
            group["eps"] = c * c / n if adam_eps is None else adam_eps
    else:
        groups = param_groups(model, BASE_LR, BASE_EPS, optimizer=ADAM, base_betas=(0.9, 0.99))
        if adam_eps is not None:
            for group in groups:
                group["eps"] = adam_eps
    if not head_trained:
        for group in groups:
            if group["name"] == "W_out__0":
                group["lr"] = 0.0
    return ExternalSetup(model, x, groups, loss, pooling, (0.9, adam_beta2))


def run_external_case(
    n: int,
    depth: int,
    seed: int,
    *,
    final_norm: bool = False,
    loss: str = "linear",
    rms_eps: float = 0.1,
    head_trained: bool = True,
    adam_eps: float | None = None,
    a: float = 1e-3,
    b: float = 1e-3,
    gain_rate: float = 0.5,
    embedding_rate: float = 0.5,
    pooling: str = "pooled",
    adam_beta2: float = 0.999,
    rates: str = "external",
):
    """Return pre/post kappa numerators and denominators for the external one-step instance."""
    setup = _external_setup(
        n, depth, seed, final_norm=final_norm, loss=loss, rms_eps=rms_eps,
        head_trained=head_trained, adam_eps=adam_eps, a=a, b=b,
        gain_rate=gain_rate, embedding_rate=embedding_rate, pooling=pooling,
        adam_beta2=adam_beta2, rates=rates,
    )
    model, x = setup.model, setup.x
    optimizer = EngineOptimizer(setup.groups)
    old_model = copy.deepcopy(model)
    logits, old_recorded = model(None, inputs={"x": x}, record=True)
    old_states = [value.detach().clone() for value in _states(old_recorded)]
    optimizer.zero_grad()
    objective = -logits[0].squeeze()
    (objective if setup.loss == "linear" else torch.nn.functional.softplus(objective)).backward()
    optimizer.step()
    with torch.no_grad():
        _, new_recorded = model(None, inputs={"x": x}, record=True)
        pre, _, post, _ = _channel_terms(old_model, model, old_states, _states(new_recorded), depth)
    return {"pre": _kappa_parts(pre), "post": _kappa_parts(post)}


BISECTION_ARMS = {
    "external": {},
    "final_norm": {"final_norm": True},
    "softplus": {"loss": "softplus"},
    "rms_eps": {"rms_eps": 1e-12},
    "frozen_head": {"head_trained": False},
    "adam_eps": {"adam_eps": 1e-12},
    "mean_of_ratios": {"pooling": "mean_of_ratios"},
    "a": {"a": 0.5},
    "b": {"b": 0.5},
    "gain_rate": {"gain_rate": 0.5 * 256 ** -0.5},
    "embedding_rate": {"embedding_rate": 0.25},
    "beta2": {"adam_beta2": 0.9},
    "engine": {"rates": "engine"},
}


def external_bisection(n: int = 64, seeds=range(8)):
    """Run the main depth table and every named one-change arm."""
    seeds = list(seeds)
    if not seeds:
        raise ValueError("seeds must be non-empty")

    def aggregate(depth, options):
        cases = [run_external_case(n, depth, seed, **options) for seed in seeds]
        result = {}
        for channel in ("pre", "post"):
            if options.get("pooling") == "mean_of_ratios":
                result[channel] = float(np.mean([num / den for num, den in (case[channel] for case in cases)]))
            else:
                result[channel] = sum(case[channel][0] for case in cases) / sum(case[channel][1] for case in cases)
        return result

    table = {depth: aggregate(depth, {}) for depth in (64, 256, 1024)}
    arms = {name: aggregate(256, options) for name, options in BISECTION_ARMS.items()}
    return {"table": table, "arms": arms}


def print_external_bisection(result) -> None:
    for depth, channels in result["table"].items():
        print(f"TABLE L={depth} pre={channels['pre']:.6g} post={channels['post']:.6g}")
    for name, channels in result["arms"].items():
        print(f"ARM {name} L=256 pre={channels['pre']:.6g} post={channels['post']:.6g}")


def slope_with_se(depths, values):
    x, y = np.log(depths), np.log(values)
    fit = np.polyfit(x, y, 1)
    residual = y - np.polyval(fit, x)
    se = np.sqrt(np.sum(residual ** 2) / (len(x) - 2) / np.sum((x - x.mean()) ** 2))
    return float(fit[0]), float(se)


def measurement(widths=(64, 128), depths=(16, 32, 64, 128, 256), seeds=3):
    widths = list(widths)
    depths = list(depths)
    if not widths or len(set(widths)) != len(widths) or min(widths) < 1:
        raise ValueError(f"widths must be non-empty distinct positive values, got {widths}")
    if len(set(depths)) != len(depths) or len(depths) < 3 or min(depths) < 1:
        raise ValueError(f"depths must be at least three distinct positive values, got {depths}")
    if seeds < 2:
        raise ValueError(f"seeds must be at least 2 for a seed spread, got {seeds}")
    measurements = []
    for steps in (1, 2):
        for alpha in (0.5, 0.75, 1.0):
            for arm in ("frozen", "engine", "scaled"):
                for n in widths:
                    rows = []
                    for depth in depths:
                        cases = [run_case(n, depth, alpha, arm, seed, steps) for seed in range(seeds)]
                        samples = {channel: [case[f"{channel}_kappa"] for case in cases]
                                   for channel in ("pre", "post")}
                        rows.append(DepthStatistics(
                            depth,
                            {channel: float(np.mean(values)) for channel, values in samples.items()},
                            {channel: float(np.std(values, ddof=1)) for channel, values in samples.items()},
                            samples,
                        ))
                    slopes, slope_ses, ratios = {}, {}, {}
                    for channel in ("pre", "post"):
                        slope, se = slope_with_se(depths, [row.means[channel] for row in rows])
                        slopes[channel] = slope
                        slope_ses[channel] = se
                        ratios[channel] = (rows[depths.index(128)].means[channel]
                                           / rows[depths.index(16)].means[channel]
                                 if {16, 128} <= set(depths) else None)
                    measurements.append(Measurement(
                        steps, alpha, arm, n, rows, slopes, slope_ses, ratios,
                    ))
    return measurements


def print_measurements(measurements: list[Measurement]) -> None:
    for measurement in measurements:
        for row in measurement.depths:
            for channel in ("pre", "post"):
                print(f"steps={measurement.steps} channel={channel} alpha={measurement.alpha} "
                      f"arm={measurement.arm} n={measurement.width} L={row.depth} "
                      f"kappa={row.means[channel]:.6g} spread={row.sample_sds[channel]:.6g} "
                      f"seeds={row.samples[channel]}")
        for channel in ("pre", "post"):
            ratio = measurement.ratio_128_16[channel]
            suffix = "" if ratio is None else f" ratio128/16={ratio:.4f}"
            print(f"SLOPE steps={measurement.steps} channel={channel} alpha={measurement.alpha} "
                  f"arm={measurement.arm} n={measurement.width}: "
                  f"{measurement.slopes[channel]:.4f} +/- "
                  f"{measurement.slope_ses[channel]:.4f}{suffix}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--depths", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--external-bisection", action="store_true")
    args = parser.parse_args()
    if args.external_bisection:
        if len(args.n) != 1:
            parser.error("--external-bisection requires exactly one --n")
        print_external_bisection(external_bisection(args.n[0], range(args.seeds)))
    else:
        print_measurements(measurement(args.n, args.depths, args.seeds))


if __name__ == "__main__":
    main()
