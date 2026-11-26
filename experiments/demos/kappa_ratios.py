"""Arm (d)'s κ ratios on CPU-sized models: dense against a hybrid at `tests.test_demos_dryrun.tiny`'s shape (depth 4),
each group's width-limit κ (`tp.kappa.first_steps`) on both and κ_dense / κ_hybrid paired over the shared replicas
(`tp.kappa.ratio`), for the readout, every block's w2 and wo, and the hybrid's delta-layer groups (κ on the hybrid
only). A validation of the estimator's precision, never an input.

    python -m experiments.demos.kappa_ratios gdn kda [--replicas 16] [--virtual 16] [--vocab 50304]

Writes results/kappa_ratios/<variant>.json (gitignored) and prints the table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import subprocess
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.demos import architecture_part
from tensor_engine import ADAM
from tensor_engine.sde import Undetermined
from tensor_engine.tp.kappa import FirstStep, Unbounded, first_steps, ratio
from tests.test_demos_dryrun import tiny

OUT = Path(__file__).resolve().parents[2] / "results" / "kappa_ratios"
DEPTH = 4
SHARED = ("out.weight", *(f"blocks.{i}.{g}.weight" for i in range(DEPTH) for g in ("mlp.w2", "mixer.wo")))


def groups(model, cfg) -> list[str]:
    """`SHARED` and, of a hybrid, every mixer group of its non-attention blocks, in the model's order."""
    delta = {f"blocks.{i}.mixer." for i, mixer in enumerate(cfg.mixers) if mixer != "attention"}
    return [name for name in model.rules if name in SHARED or name[:len("blocks.0.mixer.")] in delta]


def _row(found) -> dict:
    if isinstance(found, Unbounded):
        return {"why": found.reason, "kappa": found.estimate.kappa, "error": found.estimate.error}
    if isinstance(found, Undetermined):
        return {"why": found.reason}
    return {"kappa": found.kappa, "error": found.error, "se": found.se, "particle_bias": found.bias}


def _config(name: str, vocab: int | None):
    """`tiny`'s config at depth `DEPTH`, its vocabulary ``vocab`` where given."""
    cfg = tiny(name, depth=DEPTH)
    return cfg if vocab is None else replace(cfg, vocab=vocab)


def _path(name: str, replicas: int, virtual: int, vocab: int | None, group: str, cfg, model) -> Path:
    """The kept step's file, keyed by the law it ran (the run's eps and decay, the model's base init)."""
    law = hashlib.sha256(repr((architecture_part.run(cfg), sorted(model.base_init.items()))).encode()).hexdigest()[:12]
    return OUT / "steps" / f"{name}-{replicas}-{virtual}{'' if vocab is None else f'-{vocab}'}-{law}-{group}.pkl"


def _steps(name: str, replicas: int, virtual: int, vocab: int | None, only=()) -> dict:
    """{group: its `FirstStep` or why undetermined}, each group run in its own process (a run's limit models are
    not all released between groups) and kept under `OUT` / steps."""
    cfg = _config(name, vocab)
    found, model = {}, architecture_part.graph_model(cfg)
    for group in groups(model, cfg):
        if only and not group.startswith(tuple(only)):
            continue
        path = _path(name, replicas, virtual, vocab, group, cfg, model)
        if not path.exists():
            subprocess.run([sys.executable, "-m", "experiments.demos.kappa_ratios", "--one", name, group,
                            "--replicas", str(replicas), "--virtual", str(virtual),
                            *(() if vocab is None else ("--vocab", str(vocab)))], check=True)
        found[group] = pickle.loads(path.read_bytes())
    return found


def _one(name: str, group: str, replicas: int, virtual: int, vocab: int | None) -> None:
    cfg = _config(name, vocab)
    model = architecture_part.graph_model(cfg)
    (found,) = first_steps(model, ADAM, betas=tuple(cfg.betas), batch=cfg.batch_seqs, seq_len=cfg.seq,
                           data=architecture_part.data_law(model), run=architecture_part.run(cfg), replicas=replicas,
                           virtual=virtual, groups={group}).values()
    path = _path(name, replicas, virtual, vocab, group, cfg, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(found))


def table(variant: str, dense: dict, hybrid: dict) -> dict:
    """{group: its row}: each side's kappa (or why undetermined) and the paired ratio κ_dense / κ_variant."""
    rows = {}
    for name, found in hybrid.items():
        row = {variant: _row(found)}
        if name in dense:
            row["dense"] = _row(dense[name])
            if all(isinstance(x, (FirstStep, Unbounded)) for x in (dense[name], found)):
                paired = ratio(dense[name], found)
                row["ratio"] = ({"why": paired.reason} if isinstance(paired, Undetermined) else
                                {"value": paired.value, "se": paired.se, "bounds": list(paired.bounds)})
        rows[name] = row
        shown = row.get("ratio", {})
        why = "; ".join(f"{side}: {r['why'][:90]}" for side, r in row.items() if "why" in r)
        print(f"{variant} {name:32s} " + (f"{shown['value']:.3g} [{shown['bounds'][0]:.3g}, {shown['bounds'][1]:.3g}]"
                                          if "value" in shown else why or
                                          f"κ {row[variant]['kappa']:.3g} ± {row[variant]['error']:.2g}"), flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variants", nargs="*")
    p.add_argument("--one", nargs=2, metavar=("VARIANT", "GROUP"))
    p.add_argument("--only", nargs="*", default=(), help="group-name prefixes to run (default all)")
    p.add_argument("--replicas", type=int, default=16)
    p.add_argument("--virtual", type=int, default=16)
    p.add_argument("--vocab", type=int, help="the loss classes and token ids (default tiny's)")
    a = p.parse_args()
    if a.one:
        _one(*a.one, a.replicas, a.virtual, a.vocab)
        return
    dense = _steps("dense", a.replicas, a.virtual, a.vocab, a.only)
    OUT.mkdir(parents=True, exist_ok=True)
    for variant in a.variants:
        rows = table(variant, dense, _steps(variant, a.replicas, a.virtual, a.vocab, a.only))
        result = {"variant": variant, "replicas": a.replicas, "virtual": a.virtual, "vocab": a.vocab, "depth": DEPTH,
                  "groups": rows}
        (OUT / f"{variant}{'' if a.vocab is None else f'-{a.vocab}'}{'-' + '-'.join(a.only) if a.only else ''}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
