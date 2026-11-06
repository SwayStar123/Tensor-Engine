"""The registered protocol of the JUPITER version and the strict JSON config of one run (see PROTOCOL.md)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from experiments import hdit_transfer as ht
from experiments import hf_transfer as hf
from experiments import verdicts

JUPITER = ht.Protocol(steps=5000, batch=128, proxy=(256, 512, 4, 4), centre=-10.0, device="cuda", matmul="high",
                      looks=verdicts.LOOKS)


@dataclass(frozen=True)
class RunConfig:
    out: str                    # the results directory (protocol.json, pin.json, engine.txt, runs/)
    data: str                   # the CIFAR-10 python batches folder
    protocol: dict              # `asdict` of the Protocol
    arm: str
    cond: list
    k: int                      # log2 lr = k * LOG2_STEP
    seed: int

    @classmethod
    def of(cls, p: ht.Protocol, out, data, point: ht.Point) -> RunConfig:
        protocol = json.loads(json.dumps(asdict(p)))
        return cls(str(out), str(data), protocol, point.arm, list(point.cond), point.k, point.seed)

    @property
    def point(self) -> ht.Point:
        return ht.Point(self.arm, tuple(self.cond), self.k, self.seed)

    @property
    def run_protocol(self) -> ht.Protocol:
        return hf.protocol_of(self.protocol, ht.Protocol)

    @property
    def name(self) -> str:
        return ht.run_path(Path(self.out), self.point).stem

    @classmethod
    def load(cls, path) -> RunConfig:
        values = json.loads(Path(path).read_text())
        expected = {f.name for f in fields(cls)}
        if values.keys() != expected:
            raise ValueError(f"invalid config keys: missing={sorted(expected - values.keys())}, "
                             f"unknown={sorted(values.keys() - expected)}")
        return cls(**values)

    def dump(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1) + "\n")
