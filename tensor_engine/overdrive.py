"""Whether a max-norm step (`max_norm`) moves one of its parameter's uses by more than Θ(1)."""
from __future__ import annotations

import dataclasses
from typing import NamedTuple

from .assumptions import NotDerived
from .errors import DerivationError
from .exponents import ONE, Scale
from .param_geometry import use_norm, use_ratios


class UseDrive(NamedTuple):
    """One op's exponents under its parameter's max-norm step: ``total`` = lr + multiplier + ratio."""
    param: str
    op: str
    governing: str
    lr: Scale
    multiplier: Scale
    ratio: Scale

    @property
    def total(self) -> Scale:
        return self.lr + self.multiplier + self.ratio


def _read(norm) -> tuple:
    """What identifies one use's norm among a parameter's `ParamNorm.uses`."""
    return norm.kind, norm.fan_in, norm.fan_out, norm.rows, norm.flipped, norm.slice


def _use_index(index: dict, op, name: str) -> int:
    key = _read(dataclasses.replace(use_norm(op), slice=op.attrs.get("param_slice")))
    try:
        return index[key]
    except KeyError:
        raise DerivationError(f"overdrive: {op.kind} {op.output.name}'s use of {name} matches none of the uses its "
                              "transform steps in") from None


def use_drives(d, optimizer) -> list[UseDrive]:
    """For every trained parameter whose transform steps in the max of its uses' norms (`Transform.uses`), every op
    using it: lr, the op's own multiplier and log sup n_op / n_governing along the scaling axes, the governing use
    being the one the step is taken in (`param_geometry.use_ratios`). The step is a unit step of n_governing times
    lr, so it moves the op's output by at most Θ(1) iff ``total`` <= 0. The lr is the multiplier-free gauge's (a gauge
    shifts lr and the parameter's multiplier oppositely) before batch and duration factors, which scale every use
    alike."""
    out = []
    for name, r in d.params.items():
        uses = optimizer.transform_for(r.param, r.geometry).uses if r.param.trainable else ()
        if not uses:
            continue
        lr = optimizer.lr(r, ONE)
        ops = [op for op in d.graph.ops if op.param is r.param]
        index = {_read(use): j for j, use in enumerate(uses)}
        of = [_use_index(index, op, name) for op in ops]
        ratios = use_ratios(r.param, uses, r.geometry.norm.rows)
        for op, j in zip(ops, of):
            lead, ratio = ratios[j]
            multiplier = ONE if not op.has_factor else d.factors[op.output.name] if op.is_free_scale else op.factor
            governing = ", ".join(f"{o.kind} {o.output.name}" for o, k in zip(ops, of) if k == lead)
            out.append(UseDrive(name, f"{op.kind} {op.output.name}", governing, lr, multiplier, ratio))
    return out


def overdrive_issues(d, optimizer) -> list[NotDerived]:
    """One issue per op that the max-norm step of its parameter moves by more than Θ(1) (`use_drives`)."""
    return [NotDerived(f"coefficients not derived: {u.param}'s step in the max of its uses' norms (governed by "
                       f"{u.governing}) moves {u.op}'s output by more than Θ(1) per step: lr {u.lr} x multiplier "
                       f"{u.multiplier} x norm ratio {u.ratio} = {u.total}", (u.param,))
            for u in use_drives(d, optimizer) if not u.total.le(ONE)]
