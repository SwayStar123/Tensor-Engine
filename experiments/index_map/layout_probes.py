"""Layout ops between two linear maps: what the frontend does with each (traces or refuses) against what the reader
reads of the same node (its relation in the map language, at both widths).

    python -m experiments.index_map.layout_probes
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import torch
import torch.nn as nn

from experiments.index_map.capture import traced
from experiments.index_map.compare import role_of
from experiments.index_map.reader import Reader, part_roles

LAYOUTS = {"x": "BTF"}
OPS = {
    "flip positions": lambda x: x.flip(1),
    "roll positions": lambda x: torch.roll(x, 1, 1),
    "strided slice": lambda x: x[:, ::2],
    "negative-step gather": lambda x: x[:, torch.tensor([5, 3, 1])],
    "repeat_interleave positions": lambda x: x.repeat_interleave(2, dim=1),
    "tile positions": lambda x: x.repeat(1, 2, 1),
    "unfold positions": lambda x: x.unfold(1, 2, 2).mean(-1),
    "cumsum positions": lambda x: x.cumsum(1),
    "features into positions": lambda x: x.reshape(x.shape[0], x.shape[1] * 2, x.shape[2] // 2).repeat(1, 1, 2),
    "positions into features": lambda x: x.reshape(x.shape[0], x.shape[1] // 2, x.shape[2] * 2)[..., :x.shape[2]],
    "time-major and back": lambda x: x.transpose(0, 1).contiguous().transpose(0, 1),
    "batch into positions": lambda x: x.reshape(1, -1, x.shape[2]).expand(2, -1, -1),
    "pad positions": lambda x: torch.nn.functional.pad(x, (0, 0, 1, 2)),
    "diagonal of a pair": lambda x: torch.diagonal(x @ x.transpose(1, 2), dim1=1, dim2=2).unsqueeze(-1) * x,
}


class Probe(nn.Module):
    def __init__(self, width: int, op):
        super().__init__()
        self.read, self.write, self.op = nn.Linear(width, width), nn.Linear(width, width), op

    def forward(self, x):
        return self.write(self.op(self.read(x)))


def probe(name: str) -> dict:
    case = SimpleNamespace(build=lambda width: Probe(width, OPS[name]),
                           example=lambda model: (torch.randn(2, 6, model.read.in_features),),
                           layouts=LAYOUTS, options={})
    builder, refusal = traced(case)
    if builder is None:
        return {"op": name, "frontend": refusal, "reader": "no trace to read"}
    readers = [Reader(gm, record, raw).run()
               for gm, record, raw in list(zip(builder.gms, builder.records, builder.raw_modules))[:2]]
    role = role_of(LAYOUTS)
    last = [node for node in builder.gms[0].graph.nodes if node.name in readers[0].maps][-1]
    readings = [[part_roles(label, role, reader.found) for label in reader.labels[last.name][0]] for reader in readers]
    unread = sorted({relation[0] for found in readers[0].maps.values() for leaf in found for relation in leaf.values()}
                    & {"other", "unprobed"})
    return {"op": name, "frontend": refusal or "traced", "reader output axes": readings[0],
            "same at both widths": readings[0] == readings[1], "relations outside the language": unread,
            "not replayed": dict(readers[0].notes)}


if __name__ == "__main__":
    for name in OPS:
        print(json.dumps(probe(name)), flush=True)
