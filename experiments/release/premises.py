"""An engine run's premise evidence: what its own first training forwards give the premised sites at init (the
wrapped model, its autocast and executors, its first windows: `validate.RunModule`), recorded with its provenance,
and the gate it passes before its first optimizer step. A premise this cannot read is unread: its locations refuse."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments.release import arms
from tensor_engine import factor_branches
from tensor_engine.errors import DerivationError
from tensor_engine.observed import Observation
from tensor_engine.parameterization import STEP_FIELDS, require_branch, require_factor_branch
from tensor_engine.validate import CheckReading, RunModule, build_readings, merged, run_reader, transferable

RECORD = "premises.json"


def init_digest(model: torch.nn.Module) -> str:
    """A digest of ``model``'s state as drawn: every parameter and buffer (non-persistent ones too) under each name it
    has, by dtype, shape, layout and bytes, and which names share storage."""
    found, storages = hashlib.sha256(), {}
    tensors = [*model.named_parameters(remove_duplicate=False), *model.named_buffers(remove_duplicate=False)]
    for name, value in sorted(tensors, key=lambda item: item[0]):
        value = value.detach()
        alias = storages.setdefault(value.untyped_storage().data_ptr(), name)
        found.update(f"{name}|{value.dtype}|{tuple(value.shape)}|{tuple(value.stride())}|{value.storage_offset()}|"
                     f"{alias}".encode())
        found.update(value.cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return found.hexdigest()


def built(cfg, scale) -> dict:
    """The sizes of ``scale`` the engine's builder takes (`Traced.build_axes`)."""
    traced = arms.engine(cfg)[0]
    return {axis: size for axis, size in scale.items() if axis in traced.build_axes}


def base_build(cfg) -> dict:
    """The trace's base build, which places a base value's location."""
    traced = arms.engine(cfg)[0]
    return {axis: traced.bases[axis] for axis in built(cfg, arms.target_scale(cfg))}


@dataclass
class Reader:
    """The run's premise reads: the `RunModule` of its own model and where its eager forward shows each site read;
    ``readings``: per observed forward, its `validate.build_readings`."""
    run: RunModule
    found: Observation
    readings: list = field(default_factory=list)
    failed: str | None = None       # why a read raised (`gathered` refuses on every rank)

    def read(self, forward) -> None:
        """Read the observed ``forward`` (`observed.observed`), then free it."""
        k = len(self.readings)
        self.run.forwards[k] = forward
        try:
            self.readings.append(build_readings(self.run, seeds=1, first_seed=k))
        except Exception as error:      # re-raised by `gathered` on every rank: one rank's raise would hang the rest
            self.failed = self.failed or f"forward {k}: {error!r}"
        finally:
            del self.run.forwards[k]


def reader(cfg, model: torch.nn.Module, device, inputs: torch.Tensor) -> Reader | None:
    """The `Reader` of ``model`` (initialised, on ``device``, not yet wrapped) for ``cfg``'s engine arm, traced on its
    first forward's ``inputs``; None where no location rests on a premise. Its graph is the model's own canonical trace,
    checked against the base build's."""
    traced, derivation, rules = arms.engine(cfg)
    if not arms.premised(derivation):
        return None
    builder, example = arms._builders(arms._engine_key(cfg))
    executors = arms.executors(model)       # the trained forward's, which the trace's path stands for
    with arms.reference_executors(model):     # the traced function's graph
        return Reader(*run_reader(builder, example, traced, derivation, rules, model,
                                  (inputs,), built(cfg, arms.target_scale(cfg)),
                                  str(device), executors))


def gathered(reader: Reader, world: int) -> dict[str, CheckReading]:
    """Every rank's per-forward readings, merged per check (a site holds where it holds on every forward); a read
    failing on any rank refuses on every rank (`DerivationError`)."""
    every = [None] * world
    if world > 1:
        dist.all_gather_object(every, (reader.readings, reader.failed))
    else:
        every = [(reader.readings, reader.failed)]
    if failed := [f"rank {r}: {why}" for r, (_, why) in enumerate(every) if why is not None]:
        raise DerivationError(f"the premise read failed, so no premise is confirmed: {'; '.join(failed)}")
    every = [readings for readings, _ in every]
    labelled = [(f"rank {r} forward {k}", found) for r, forwards in enumerate(every) for k, found in enumerate(forwards)]
    checks = sorted({check for _, found in labelled for check in found})
    return {check: merged([(label, found[check]) for label, found in labelled]) for check in checks}


def _encoded(readings) -> dict:
    return {check: {part: dict(getattr(found, part)) for part in ("margins", "unmeasured", "partial", "failures")}
            for check, found in readings.items()}


def _decoded(readings) -> dict[str, CheckReading]:
    return {check: CheckReading(**{part: {site: tuple(v) if part == "margins" else v for site, v in values.items()}
                                   for part, values in found.items()})
            for check, found in readings.items()}


def read_as(cfg, device, world: int) -> dict:
    """What two runs share, besides code and data, for one's reading to be evidence for the other's coefficients: the
    engine (its key, the window length included), the seed and init (the data's order too), and the executed path
    (device type and autocast, the wrapper and the parameters' dtype in the forward, compilation, checkpointing,
    deterministic kernels, executors)."""
    return {"engine": repr(arms._engine_key(cfg)), "seed": cfg.seed, "nested_init": cfg.nested_init,
            "device": torch.device(device).type, "param_dtype": str(arms.param_dtype(cfg, world, device)),
            "parallel": cfg.parallel, "compile": cfg.compile, "act_ckpt": cfg.act_ckpt,
            "deterministic": cfg.deterministic, "dense_moe": cfg.dense_moe_benchmark}


def source(cfg, commit: str, edits: str, data: str, device, world: int) -> dict:
    """`read_as`, the code and the data (``data``: its training split's identity)."""
    return {**read_as(cfg, device, world), "commit": commit, "edits": edits, "data": data}


def same(found: dict | None, of: dict) -> bool:
    """Whether provenance ``found`` is ``of``'s: equal, with the code known (a checkout git cannot read has none)."""
    return found == of and None not in (of["commit"], of["edits"])


def _record_at(root, of: dict, sizes: dict) -> dict | None:
    """The readings of every run of source ``of`` at the build ``sizes`` (`RECORD`), merged (a site holds where it
    holds in each); None: no such run read."""
    found = [(path.parent.name, _decoded(record["readings"])) for path in sorted((root / "runs").glob(f"*/{RECORD}"))
             if same((record := json.loads(path.read_text()))["source"], of) and record["built"] == sizes]
    if not found:
        return None
    checks = sorted({check for _, readings in found for check in readings})
    return {check: merged([(f"run {name}", readings[check]) for name, readings in found if check in readings])
            for check in checks}


def split(world: int, micro: int, batch: int) -> dict:
    """The forwards step 0's ``batch`` windows are read in: ``world`` ranks of micro-batch ``micro``, cut to divide a
    rank's share."""
    if batch % world:
        raise ValueError(f"a batch of {batch} windows does not split over {world} ranks")
    return {"batch": batch, "ranks": world, "micro": math.gcd(micro, batch // world)}


def builds(cfg) -> dict:
    """The builds a run's evidence is read for, each with its `split`: the target and the base on the run's batch, the
    tuned reference on the reference's."""
    world = cfg.nodes * cfg.ranks_per_node
    own, tuned = (split(world, cfg.micro_seqs, batch) for batch in (cfg.batch_seqs, cfg.reference["batch_seqs"]))
    return {"target": {**built(cfg, arms.target_scale(cfg)), **own}, "base": {**base_build(cfg), **own},
            "reference": {**built(cfg, arms.tuned_scale(cfg)), **tuned}}


def evidence(cfg, root, of: dict, digest: str, at_build: dict, windows: str) -> tuple:
    """(confirmed, reference_confirmed, the run's `RECORD` of its readings ``at_build``): what the target and the
    reference build may pass (`validate.transferable`), each from its own run's readings (none: none confirmed)."""
    found, sizes = builds(cfg), base_build(cfg)
    target = found["target"]
    record = {"source": of, "built": target, "init_digest": digest, "windows": windows,
              "readings": _encoded(at_build)}

    def read(build: dict) -> dict | None:
        return at_build if build == target else _record_at(root, of, build)

    def held(build: dict) -> frozenset[str]:
        if (found := read(build)) is None:
            return frozenset()
        on_base = {**build, **sizes}
        readings = transferable(found, read(on_base), build != on_base)
        return frozenset().union(*(reading.held for reading in readings.values()))
    return held(target), held(found["reference"]), record


def _published(path, record: dict) -> None:
    """Write ``record`` to ``path`` whole or not at all (a reader scanning the records never sees part of one), staged
    in a file of its own (two writers of one path never share one)."""
    text = json.dumps(record, indent=1)
    descriptor, staged = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.chmod(staged, 0o644)     # mkstemp's 0600 would hide the record from the group's readers
        with os.fdopen(descriptor, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, path)
    finally:
        Path(staged).unlink(missing_ok=True)


def gate(cfg, root, run, of: dict, digest: str, reader: Reader, windows: str, rank: int, world: int,
         log) -> dict:
    """The run's premise evidence, decided once for every rank: its readings gathered (`gathered`), then rank 0 reads
    the records, publishes the run's (`evidence`, `_published`) and logs the decision (``log``), and every rank takes
    it; a failure there, I/O included, raises on every rank (`DerivationError`)."""
    readings = gathered(reader, world)
    decided = [None]
    if rank == 0:
        try:
            confirmed, reference_confirmed, record = evidence(cfg, root, of, digest, readings, windows)
            _published(run / RECORD, record)
            found = {"source": of, "init_digest": digest, "builds": builds(cfg), "confirmed": sorted(confirmed),
                     "reference_confirmed": sorted(reference_confirmed),
                     "unread": {site: why for reading in readings.values() for site, why in reading.unmeasured.items()}}
            log({"kind": "premises", **found, "windows": windows})
            decided[0] = found
        except Exception as error:     # re-raised on every rank below: one rank's raise would hang the rest
            decided[0] = f"{error!r}"
    if world > 1:
        dist.broadcast_object_list(decided, src=0)
    if isinstance(decided[0], str):
        raise DerivationError(f"the premise gate failed on rank 0, so no premise is confirmed: {decided[0]}")
    return decided[0]


def carried(cfg, found: dict | None, of: dict, digest: str) -> dict | None:
    """A checkpoint's evidence ``found`` where it is this run's own: same source, init digest and builds."""
    if found is None or not same(found.get("source"), of) or found.get("init_digest") != digest:
        return None
    return found if found.get("builds") == builds(cfg) else None


def require_premises(cfg, info, confirmed: frozenset[str], reference_confirmed: frozenset[str]) -> None:
    """Raise (`DerivationError`) where ``cfg``'s coefficients rest on a premise its evidence does not hold: every
    branch check its draw (`arms._draw`: init and multipliers, factors) and its groups (`arms.make_groups`: step fields at
    the target and at the reference) make, at these confirmed sets."""
    traced, derivation, rules = info["traced"], info["derivation"], info["rules"]
    ratios = traced.ratios(arms.target_scale(cfg))
    tuned = traced.ratios(arms.tuned_scale(cfg), set())
    steps = arms.run_steps(cfg)
    for rule in rules.values():
        require_branch(rule, ratios, ("init_std", "multiplier"), confirmed)
        require_branch(rule, tuned, STEP_FIELDS, reference_confirmed, tuned, kwarg="reference_confirmed")
        require_branch(rule, ratios, STEP_FIELDS, confirmed, tuned, steps)
    require_factor_branch(factor_branches(derivation), list(derivation.factors), ratios, confirmed)


def pending(root, configs, commit: str | None, edits: str | None, dry: bool = False) -> list[str]:
    """The paths of the premise run ``configs`` not finished at this code (``commit``, ``edits``): its evidence binds
    the code (`source`), so a run finished at other code is moved aside (not ``dry``), its record kept under its old
    source, and runs again."""
    out = []
    for path in configs:
        run = Path(root) / "runs" / Path(path).stem
        if (run / "final.json").exists():
            found = json.loads((run / "final.json").read_text())
            code = (found.get("git_commit"), found.get("git_edits"))
            if code == (commit, edits) and None not in code:
                continue
            aside = (run.with_name(f"{run.name}.code-{code[0]}-{code[1]}.{k}") for k in itertools.count())
            if not dry:
                run.rename(next(path for path in aside if not path.exists()))
        out.append(path)
    return out


if __name__ == "__main__":     # preflight.sh `premise_jobs`: <root> <config list> [--dry]
    from experiments.release.train import git_commit, git_edits
    print("\n".join(pending(sys.argv[1], Path(sys.argv[2]).read_text().split(), git_commit(), git_edits(),
                             "--dry" in sys.argv[3:])))
