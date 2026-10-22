"""Strict JSON configuration for release runs."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path


@dataclass(frozen=True)
class RunConfig:
    name: str
    stage: str
    arch: str
    arm: str
    width: int
    depth: int
    experts: int
    dims: dict
    vocab: int
    seq: int
    head_dim: int
    qk_norm: bool
    log2_lr: float
    seed: int
    batch_seqs: int
    tokens: int
    micro_seqs: int
    warmup_frac: float
    final_lr_frac: float
    betas: list[float]
    eps: float
    weight_decay: float
    clip: float | None
    sp_init_std: float
    mup_base_width: int
    trace_axes: dict
    reference: dict
    eval_every: int
    eval_tokens: int
    final_eval_tokens: int
    data_dir: str
    compile: bool
    act_ckpt: bool
    parallel: str
    ckpt_minutes: float
    deterministic: bool
    engine_hold_betas: bool
    nodes: int

    def __post_init__(self):
        choices = {"stage": {"W", "L", "D", "P", "T", "smoke"}, "arch": {"llama", "deepseek"},
                   "arm": {"sp", "mup", "engine"}, "parallel": {"ddp", "fsdp"}}
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {sorted(allowed)}, got {getattr(self, name)!r}")
        if not self.name or "/" in self.name or "\\" in self.name:
            raise ValueError(f"name must be a non-empty run directory name, got {self.name!r}")
        if len(self.betas) != 2:
            raise ValueError(f"betas must contain two values, got {self.betas!r}")

    @classmethod
    def load(cls, path) -> RunConfig:
        values = json.loads(Path(path).read_text())
        expected = {field.name for field in fields(cls)}
        missing, unknown = expected - values.keys(), values.keys() - expected
        if missing or unknown:
            raise ValueError(f"invalid config keys: missing={sorted(missing)}, unknown={sorted(unknown)}")
        return cls(**values)

    def dump(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")
