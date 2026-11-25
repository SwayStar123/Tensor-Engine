"""Onset's fixed point against attainment, on the minimal fuzz recipes whose rows stay real there (fuzz 25, shrunk under
SGD, and fuzz 34: `experiments.tp_reference shrink`), both under Adam (SGD at the limit's lr diverges at finite width).
For every order onset reads at its fixed point on the training-built alignment (`onset.Orders.trained_alignment`,
`onset.TRAINED_ALIGNMENT`): the engine's width exponent, the limit's at each step (`limit_reference`) and the
finite-width slopes at later steps (`validate.measure`).

    python -m experiments.onset_attainment
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, derive_for, limit_reference
from tensor_engine.onset import orders
from tensor_engine.tp.compare import scalar_exp
from tensor_engine.validate import fit, measure

from .fuzz.graphs import Recipe, build, measure_kwargs
from .tp_engine_check import base_lr

LIMIT = {"steps": 6, "robust": 0, "virtual": 32, "sample": 128}
WIDTH_STEPS = (5, 20)
RATIOS = (4, 8, 16, 32, 64)     # r = 1 meets width-1 exact zeros (two unit keys coincide)
SEEDS = 3
WIDTH_EPS = 1e-4
# `Orders` quantity -> (the limit's row quantity, its step minus the `Orders` step, `measure`'s quantity)
ROWS = {"delta": ("delta", 0, "delta"), "tensor_grad": ("grad", -1, "grad"), "grad": (None, 0, "param"),
        "update": ("update", 0, None)}
POWER = {"param": 2}        # `measure` holds a parameter gradient's mean square
RECIPES = {      # (optimizer, the recipe as `Recipe.to_json` pieces)
    "fuzz 25": (ADAM, (
        '{"batch":1,"depth":[],"dims":[{"axes":[["width","1"]],"base":1,"exact":false,"name":"d0","of":[]},{"axes'
        '":[["seq","1"]],"base":4,"exact":false,"name":"ctx2","of":[]},{"axes":[],"base":1,"exact":false,"name":"'
        'heads3","of":[]},{"axes":[["width","1"]],"base":1,"exact":false,"name":"dk4","of":[]},{"axes":[["width",'
        '"1"]],"base":1,"exact":false,"name":"dv5","of":[]},{"axes":[["width","1"]],"base":null,"exact":false,"na'
        'me":"hv6","of":["prod","heads3","dv5"]},{"axes":[],"base":2,"exact":false,"name":"classes8","of":[]}],"e'
        'xecuted":[["seq","1"]],"seq":[["seq","1"]],"seq_len":1,"steps":[{"args":["pos",[{"$dim":"ctx2"}],"positi'
        'on_index"],"attrs":{},"builder":"input","kwargs":{},"layout":null},{"args":[{"$ref":0},{"$dim":"d0"},"po'
        's_embed3"],"attrs":{},"builder":"linear","kwargs":{"zero_init":false},"layout":null},{"args":[{"$ref":1}'
        ',[{"$dim":"heads3"},{"$dim":"dk4"}],"W6"],"attrs":{},"builder":"linear","kwargs":{},"layout":null},{"arg'
        's":[{"$ref":1},[{"$dim":"heads3"},{"$dim":"dv5"}],"W11"],"attrs":{},"builder":"linear","kwargs":{},"layo'
        'ut":null},{"args":[{"$ref":1},[{"$dim":"heads3"}],"W12"],"attrs":{},"builder":"linear","kwargs":{},"layo'
        'ut":null},{"args":[{"$ref":2},"bounded_decay","act15"],"attrs":{},"builder":"act","kwargs":{},"layout":n'
        'ull},{"args":[{"$ref":2},{"$ref":2},{"$ref":3},{"$ref":5},{"$ref":4},"scan16"],"attrs":{},"builder":"del'
        'ta_rule","kwargs":{"erase":true},"layout":null},{"args":[{"$ref":6},[{"$dim":"hv6"}],"merge17"],"attrs":'
        '{},"builder":"reshape","kwargs":{},"layout":null},{"args":[{"$ref":7},{"$dim":"d0"},"W18"],"attrs":{},"b'
        'uilder":"linear","kwargs":{},"layout":null},{"args":[{"$ref":8},{"$dim":"classes8"},"W_out32"],"attrs":{'
        '},"builder":"linear","kwargs":{},"layout":null},{"args":[{"$ref":9},{"$objective":{"batch":"mean","featu'
        'res":"sum","law":"cross_entropy","positions":"mean"}}],"attrs":{},"builder":"loss","kwargs":{},"layout":'
        'null}]}'
    )),
    "fuzz 34": (ADAM, (
        '{"batch":1,"depth":[["stack2",1]],"dims":[{"axes":[["width","1"]],"base":1,"exact":false,"name":"d0","of'
        '":[]},{"axes":[],"base":1,"exact":false,"name":"in1","of":[]},{"axes":[],"base":2,"exact":false,"name":"'
        'classes10","of":[]}],"executed":[],"seq":[],"seq_len":1,"steps":[{"args":["x",[{"$dim":"in1"}],"dense"],'
        '"attrs":{},"builder":"input","kwargs":{},"layout":null},{"args":[{"$ref":0},{"$dim":"d0"},"embed1"],"att'
        'rs":{},"builder":"linear","kwargs":{},"layout":null},{"args":[{"$ref":1},"stack2"],"attrs":{},"builder":'
        '"depth_stack","kwargs":{"depth":{"$mono":{"depth":"1"}}},"layout":null},{"args":[{"$ref":2},"read3"],"at'
        'trs":{},"builder":"depth_read","kwargs":{"partial":null,"zero_init":false},"layout":null},{"args":[{"$re'
        'f":3},"ln4"],"attrs":{},"builder":"norm","kwargs":{},"layout":null},{"args":[{"$ref":2},{"$ref":4},"push'
        '29"],"attrs":{},"builder":"depth_push","kwargs":{},"layout":null},{"args":[{"$ref":5},"read_out30"],"att'
        'rs":{},"builder":"depth_read","kwargs":{},"layout":null},{"args":[{"$ref":6},{"$dim":"classes10"},"W_out'
        '32"],"attrs":{},"builder":"linear","kwargs":{},"layout":null},{"args":[{"$ref":7},{"$objective":{"batch"'
        ':"mean","features":"sum","law":"cross_entropy","positions":"mean"}}],"attrs":{},"builder":"loss","kwargs'
        '":{},"layout":null}]}'
    )),
}


def slopes(graph, optimizer, kwargs: dict, lr: float, step: int) -> dict:
    """Each measured quantity's mean width slope over `SEEDS` at update ``step`` (None: exactly zero at some width)."""
    _, _, data, executed = measure(graph, optimizer, "width", RATIOS, kwargs["base"], kwargs["base_depth"],
                                   seq=kwargs["seq"], batch=kwargs["batch"], positions=kwargs["positions"],
                                   base_lr=lr, base_eps=WIDTH_EPS, seeds=SEEDS, step=step)
    x = np.array(executed.x)
    return {key: fit(x, [data[r][key] for r in RATIOS], POWER.get(key[0], 1), varying=key in executed.varying).slope
            if all(v > 0 for r in RATIOS for v in data[r][key]) else None for key in data[RATIOS[0]]}


def shown(slope: float | None) -> str:
    return "zero" if slope is None else f"{slope:+.2f}"


def main() -> None:
    for label, (optimizer, parts) in RECIPES.items():
        recipe = Recipe.from_json("".join(parts))
        graph, kwargs = build(recipe), measure_kwargs(recipe)
        d, lr = derive_for(graph, optimizer), base_lr(graph, optimizer)
        ahead = orders(d, optimizer)
        rows = limit_reference(d, kwargs["base"], base_depth=kwargs["base_depth"], lr=lr, **LIMIT).rows
        limit = {(r.quantity, r.name, r.step): r.tp for r in rows}
        width = {step: slopes(graph, optimizer, kwargs, lr, step) for step in WIDTH_STEPS}
        steps = range(2, LIMIT["steps"] + 1)
        print(f"{label}: onset's fixed point {ahead.fixed_point()}; the limit at steps {list(steps)}; finite width "
              f"r = {RATIOS}, {SEEDS} seeds, eps {WIDTH_EPS}, at steps {WIDTH_STEPS}")
        for quantity, names in sorted(ahead.trained_alignment.items()):
            row, shift, measured = ROWS[quantity]
            for name in sorted(names):
                tp = [str(limit.get((row, name, k + shift), "-")) if row else "-" for k in steps]
                fw = [shown(width[s][(measured, name)]) if (measured, name) in width[s] else "-"
                      for s in WIDTH_STEPS]
                print(f"  {quantity:11} {name:12} engine r^{scalar_exp(ahead.steady[quantity][name])}  "
                      f"limit {' '.join(tp)}  finite width {' '.join(fw)}")


if __name__ == "__main__":
    main()
