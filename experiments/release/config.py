"""Strict JSON configuration for release runs."""

from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, fields
import json
from pathlib import Path

from experiments.models.llama import MIXERS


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
    stop_at_step: int | None = None
    role_lr: dict[str, float] | None = None
    group_lr: dict[str, float] | None = None    # the engine arm's {engine group: log2 multiplier of its lr}
    bench: bool = False
    planned_stage: str | None = None
    duration_factor: float = 1.0
    transfer_source: str | None = None
    scan_role: str | None = None
    dense_moe_benchmark: bool = False
    nested_init: bool = False    # draw every random init tensor as a nested slice keyed by the seed
    mixers: tuple[str, ...] = ("attention",)    # Llama's layer pattern of token mixers (`llama.layer_mixers`)
    ema_halflife: int = 0    # weight EMA half-life in optimizer steps, evaluated at the end of training; 0 = none
    recipe: str = ""    # `sweep.recipe_id` of the other fields, stamped by the generator
    data_identity: str = ""    # `data.manifest_identity` of the shards it trains and evaluates on, stamped by the generator
    experiment: str = "release"    # whose registry authorizes it (`train.AUTHORIZE`)
    ranks_per_node: int = 4    # with nodes the topology: the eval windows' world, verified at launch (`train.topology`)

    def __post_init__(self):
        choices = {
            "stage": {"W", "L", "D", "P", "T", "smoke", "bench", "parity", "requeue", "X", "XT", "armd", "premise"},
            "arch": {"llama", "deepseek"},
            "arm": {"sp", "mup", "engine"},
            "parallel": {"ddp", "fsdp"},
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(
                    f"{name} must be one of {sorted(allowed)}, got {getattr(self, name)!r}"
                )
        if not self.name or "/" in self.name or "\\" in self.name:
            raise ValueError(
                f"name must be a non-empty run directory name, got {self.name!r}"
            )
        object.__setattr__(self, "mixers", tuple(self.mixers))    # a JSON list reads back as the same pattern
        if not self.mixers or not set(self.mixers) <= set(MIXERS):
            raise ValueError(f"mixers must be a non-empty pattern of {sorted(MIXERS)}, got {self.mixers!r}")
        if self.arch != "llama" and self.mixers != ("attention",):
            raise ValueError("a mixer pattern is a Llama variant")
        if isinstance(self.ema_halflife, bool) or not isinstance(self.ema_halflife, int) or self.ema_halflife < 0:
            raise ValueError(f"ema_halflife must be a non-negative int, got {self.ema_halflife!r}")
        if self.ema_halflife and self.parallel == "fsdp":
            raise ValueError("ema_halflife is not supported with parallel='fsdp' (sharded parameters)")
        if len(self.betas) != 2:
            raise ValueError(f"betas must contain two values, got {self.betas!r}")
        for control in ("role_lr", "group_lr"):
            object.__setattr__(self, control, getattr(self, control) or {})
            if self.arm != "engine" and getattr(self, control):
                raise ValueError(f"{control} is an engine-arm control")
        if self.stage == "bench" and (
            not self.bench or self.planned_stage not in {"W", "L", "P", "T"}
        ):
            raise ValueError("bench stage requires bench=true and a planned W/L/P/T stage")
        if self.stage != "bench" and (self.bench or self.planned_stage is not None):
            raise ValueError("bench controls require stage='bench'")
        # a premise run executes its target's path
        if self.dense_moe_benchmark and (
            self.stage not in ("bench", "premise") or self.arch != "deepseek"
        ):
            raise ValueError("dense_moe_benchmark requires a DeepSeek bench config or its premise run")

    @classmethod
    def load(cls, path) -> RunConfig:
        values = json.loads(Path(path).read_text())
        expected = {field.name for field in fields(cls)}
        optional = {
            field.name
            for field in fields(cls)
            if field.default is not MISSING or field.default_factory is not MISSING
        }
        missing, unknown = expected - optional - values.keys(), values.keys() - expected
        if missing or unknown:
            raise ValueError(
                f"invalid config keys: missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
        return cls(**values)

    def dump(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n")
