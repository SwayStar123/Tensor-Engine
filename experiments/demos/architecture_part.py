"""The engine's architecture part (`tensor_engine.cross_arch.architecture_part`) on each pair of the plan (PROTOCOL.md,
"Arm (d)"): per B group its A match, κ on both sides or why undetermined, the exposure ratio, shares, gates, factorised
splits and what stays unmatched, at each variant's engine-arm trace; a variant whose engine arm refuses has every κ
undetermined (the arm cannot run on it). The engine's output only: the conversion is the arm's, at analysis time.

    python -m experiments.demos.architecture_part    # every pair's table at the proxy config
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from experiments.demos import plan, predictions
from experiments.release import arms, sweep
from tensor_engine import ADAM, architecture_part, roles
from tensor_engine.exponents import ONE
from tensor_engine.parameterization import Status
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape


def graph_model(cfg):
    """The engine arm's trace of ``cfg`` (`arms.derived`, issues included) as a `GraphModel` at its target scale, one
    base block per stream (the trace's base depth is 1)."""
    traced, derivation, rules = arms.derived(cfg)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    blocks = {stream: 1 for stream in roles.blocks(traced.graph)}
    return GraphModel(traced.graph, derivation, rules, Shape(base, traced.ratios(arms.target_scale(cfg)), blocks))


def pair_part(name, configure=predictions.proxy_config):
    """The pair's `ArchitecturePart` from A to B at their configs (``configure``: variant -> its engine RunConfig),
    read at the first step of B's run, each κ of a variant whose engine arm refuses undetermined with the refusal."""
    configs = [configure(variant) for variant in plan.PAIRS[name]]
    a, b = configs
    if (a.betas, a.batch_seqs, a.seq) != (b.betas, b.batch_seqs, b.seq):
        raise ValueError(f"{name}: A and B differ in betas, batch or sequence")
    part = architecture_part(*map(graph_model, configs), ADAM, betas=tuple(b.betas), batch=b.batch_seqs,
                             seq_len=b.seq)
    refused = [refusal(cfg) for cfg in configs]

    def held(kappa, why):
        return kappa if why is None else Undetermined(f"engine arm refuses: {why}")
    groups = {key: replace(group, kappa=held(group.kappa, refused[1]),
                            matches=tuple(replace(m, kappa=held(m.kappa, refused[0])) for m in group.matches))
              for key, group in part.groups.items()}
    return replace(part, groups=groups)


def refusal(cfg):
    """Why the engine arm refuses ``cfg`` (`arms.EngineRefusal`), or None."""
    try:
        arms.engine(cfg)
    except arms.EngineRefusal as refused:
        return str(refused)
    return None


def arm_runs(name, configure=predictions.proxy_config):
    """{variant: arm (d)'s runs on it} (PROTOCOL.md "Arm (d)"): on A and B a seed-1 scan of every stepped group over
    `plan.ARM_D_SCAN`; on B also a, b, d0, d1's best and a replacement run per stepped group over `plan.ARM_D_SEEDS`,
    and d1's grid (seed 1)."""
    stepped = {variant: sum(rule.status is Status.STEPPED for rule in arms.derived(configure(variant))[2].values())
               for variant in plan.PAIRS[name]}
    a, b = plan.PAIRS[name]
    scans = {variant: len(plan.ARM_D_SCAN) * count for variant, count in stepped.items()}
    return {a: scans[a], b: scans[b] + (stepped[b] + 4) * len(plan.ARM_D_SEEDS) + plan.ARM_D_GRID}


def render(name, part, configure=predictions.proxy_config):
    """The pair's table (PROTOCOL.md "Arm (d)"), undetermined κ as footnotes."""
    a, b = plan.PAIRS[name]
    notes: list[str] = []

    def kappa(value):
        if not isinstance(value, Undetermined):
            return f"{value:.4g}"
        if value.reason not in notes:
            notes.append(value.reason)
        return f"undetermined [{notes.index(value.reason) + 1}]"

    def ratio(exposure):
        return f"{exposure.constant}" + ("" if exposure.scale == ONE else f"·{exposure.scale}")

    lines = [f"### {name}: {a} (A) → {b} (B)", ""]
    lines += [f"- {variant}'s engine arm: {refusal(configure(variant)) or 'runs'}" for variant in (a, b)]
    lines += ["", "| B group | A match | agreement | κ_A | κ_B | e_h/e_g | share | factors | shares | gates | "
              "differences, or why unmatched |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for group in part.groups.values():
        cells = [group.name, ", ".join(m.name for m in group.matches) or "—", group.agreement or "—",
                 ", ".join(kappa(m.kappa) for m in group.matches) or "—", kappa(group.kappa),
                 ", ".join(ratio(m.exposure) for m in group.matches) or "—",
                 str(group.share), ", ".join(group.factors), ", ".join(group.shares), ", ".join(group.gates),
                 group.unmatched or "; ".join(group.differences)]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [""] + [f"- Unmatched A group `{source}`: {why}" for source, why in part.unmatched_sources.items()]
    lines += [f"- {difference}" for difference in part.differences]
    lines += [f"- Stated: {', '.join(item.name for item in part.stated)}"]
    lines += [f"- [{i}] {reason}" for i, reason in enumerate(notes, 1)]
    runs = arm_runs(name, configure)
    hours = sum(count * sweep.config_gpu_hours(plan.config(variant, "engine", plan.PROXY, 0.0, 1))
                for variant, count in runs.items())
    lines += [f"- Arm (d): {', '.join(f'{count} runs on {variant}' for variant, count in runs.items())}, "
              f"{hours:.1f} GPU-h at the proxy config before contingency", ""]
    return "\n".join(lines)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    print("\n".join(render(name, pair_part(name)) for name in plan.PAIRS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
