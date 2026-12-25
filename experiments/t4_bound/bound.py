"""The certified per-step output-change bound: sum over weight uses s of L_s(norms) * delta_s.

L_s: `lipschitz.certify`'s constant of the output in use s, evaluated at upper bounds of every weight norm that hold
at every step up to the horizon (`lipschitz.projected_norms` for constrained matrices; norm at init + steps * delta
for unconstrained vectors). delta_s: an a-priori bound on one step's change of the used weight in the use's norm
(`step_bounds`). No premise is stated unless ``premises`` gives one: floors stay at the normalisers' global
1/sqrt(eps), head spreads at sqrt(heads)."""
from __future__ import annotations

import math

from tensor_engine import lipschitz as L
from tensor_engine.claims.updates import NEWTON_SCHULZ_BAND
from tensor_engine.dual import Dual
from tensor_engine.param_geometry import block_shape, use_norm
from tensor_engine.unit_ball import UnitBall

NS_HI = float(NEWTON_SCHULZ_BAND.value("hi"))     # the quintic's proved band: a spectral dual step's norm is <= hi


def _dual(group) -> Dual:
    transform = group["transform"]
    found = [t for t in getattr(transform, "transforms", (transform,)) if isinstance(t, Dual)]
    if len(found) != 1 or found[0].uses:
        raise ValueError(f"group {group['name']}: not a single-use resolved dual step ({transform})")
    return found[0]


def retraction_gain(norm, members: int, shape) -> float:
    """kappa with ||retract(W + D) - (W + D)||_use <= kappa ||D||_use for a Stiefel point or a spectral-ball point W:
    the retraction moves singular values by at most ||D||_2 (Weyl: W's are all s, or at most r), and ||D||_2 over the
    use's unit ball is r (spectral), sqrt(lines) line radii (columns, rows) or sqrt(entries) (sign)."""
    _, rows, cols = block_shape(norm, members, shape)
    blocks = UnitBall.of(norm.kind, norm.flipped).blocks
    lines = {"matrix": 1, "columns": cols, "rows": rows, "entries": rows * cols}[blocks]
    return math.sqrt(lines)


def step_bounds(built) -> dict[str, float]:
    """delta_s per weight symbol: |multiplier| lr c (1 + kappa), c the dual direction's norm bound (the Newton-Schulz
    band's hi for a spectral block, 1 for lines and the sign), kappa the retraction's (0 unconstrained)."""
    model, optimizer, cert = built.model, built.optimizer, built.certificate
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    out = {}
    for name, (key, op, _) in cert.weights.items():
        group = groups[id(model.params[key])]
        norm, members = use_norm(op), len(op.param.group_dims)
        dual = _dual(group)
        if dual.kind != norm.kind:
            raise ValueError(f"{name}: stepped in {dual.kind}, used in {norm.kind}")
        direction = NS_HI if norm.kind == "spectral" else 1.0
        constrained = group["sphere"] or group["constraint"]
        if constrained and group["constraint"] is None:
            raise ValueError(f"{name}: no retraction bound for a Frobenius sphere")
        kappa = retraction_gain(norm, members, model.params[key].shape) if constrained else 0.0
        out[name] = abs(model.use_multiplier(op)) * group["lr"] * direction * (1 + kappa)
    return out


def horizon_norms(built, deltas: dict[str, float], steps: int) -> dict[str, float]:
    """Upper bounds of every weight norm over ``steps`` steps (after the optimizer's first step, which sets the
    radii): the constraint's for a constrained matrix, else the current norm + steps * delta; premises unstated."""
    model, optimizer, cert = built.model, built.optimizer, built.certificate
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    norms = L.projected_norms(cert, model, optimizer)
    for name in (n for n in norms if n in cert.weights):
        group = groups[id(model.params[cert.weights[name][0]])]
        if not (group["sphere"] or group["constraint"]):
            norms[name] += steps * deltas[name]
    return norms


def output_bound(built, norms: dict[str, float], deltas: dict[str, float], inputs: dict[str, float],
                 premises: dict[str, float] | None = None) -> tuple[float, dict[str, float]]:
    """(the bound on one step's output change in max-over-slots RMS, each use's term L_s delta_s)."""
    ((_, out),) = built.certificate.outputs.items()
    values = {**norms, **{f"|{k}|": v for k, v in inputs.items()}, **(premises or {})}
    terms = {name: bound.evaluate(values) * deltas[name] for name, bound in out.sources.items()
             if name in built.certificate.weights}
    return math.fsum(terms.values()), terms



def premises_at(built, first: dict, second: dict, probe: dict) -> dict[str, float]:
    """The premise symbols measured between two weight points (``first``: `lipschitz.spread_operands` taken at the
    earlier one, the model now at the later one; ``second`` its own) on ``probe``: floors at the later point."""
    cert, model = built.certificate, built.model
    return {**L.measured_floors(cert, model, probe), **L.measured_spreads(cert, model, first, second)}


def stated(measured: dict[str, float], margin: float) -> dict[str, float]:
    """The frozen premises: each measured floor's RMS and head spread given ``margin`` (floors' reciprocals and
    spreads both scale up)."""
    return {name: margin * value for name, value in measured.items()}
