"""Execute an engine optimizer descriptor (Adam, Muon, Sphere(...)) on PyTorch parameters.

Every param group carries, besides ``lr`` (and ``eps``), how its parameter is updated:
``transform`` (the `calculus.Transform` it runs, which executes itself; a group may instead name it by
``direction``, its `Transform.name`, with ``transform_args``: `calculus.group_transform`), ``sphere``
(kept at its init radius), ``per`` ("matrix" or "row") and ``step`` ("normalized", the default as in
`calculus.Manifold`: the step is rescaled to lr * radius, which on a tied matrix discards `Dual.direction`'s in-ball
guarantee; "raw": the transform's own step; "tangent": `tangent.steepest` to ``tangent_gap`` within
``tangent_iterations`` (defaults `TANGENT_DEFAULTS`), else it raises after the momentum update, so a retried step()
counts that gradient twice; its state holds the gap, iterations, ``tangent_share``, ``tangent_rounding`` and the warm
start ``tangent_u``), and ``out_ndim``: how many leading dims are output dims (the rest are the fan-in), so a (heads, head_dim, d_model)
weight is treated as a (heads * head_dim, d_model) matrix; ``side``: for per="row", which vectors are unit: "in"
(fan-in vectors, rows) or "out" (fan-out vectors, columns). nGPT normalises the vectors along the model (residual
stream) dimension, which is the fan-in of W_q / W_up / the head but the fan-out of W_o / W_down / the input embedding.
``constraint`` (default None): "stiefel" (a per-matrix sphere whose matrix keeps all singular values equal, retracted by
the polar factor; the group's parameters are projected onto it when the group is added, so the model starts on it) or
"spectral_ball" (raw steps, singular values clipped at the init's spectral norm; weight decay allowed).
`update_config` gives these from the engine descriptor (the side from the graph's structure,
`torch_bridge.stream_sides`).

``weight_decay`` (default 0): the engine's coupled decay (`calculus.Optimizer.weight_decay`: the step includes
-lr * wd * theta), applied as ``theta <- theta (1 - lr wd)`` before the direction's step, as torch.optim.AdamW does and
`codegen` renders it. A sphere group takes none (its radius replaces decay, `calculus.Assignment.weight_decay`): a
nonzero value raises.
"""
from __future__ import annotations

import copy
import itertools
import math

import torch

from .calculus import (Constraint, Manifold, ManifoldPer, ManifoldStep, Optimizer, SpectralBall, Stiefel,
                       group_transform, no_unit_ball, with_settings)
from .contract import describes, item
from .damped import REUSED, Recording, positive_eps_in_dtype, recording
from .errors import UnsupportedMeasurementError
from .max_norm import within_uses
from .newton_schulz import orthogonalise  # noqa: F401  (re-exported)
from .tangent import steepest


DEFAULT_EPS = 1e-12      # the base eps of measured steps (callers pass it to the groups explicitly)
DEFAULT_BETAS = (0.9, 0.99)      # the base betas of measured steps
CONSTRAINTS = (None, "stiefel", "spectral_ball")
TANGENT_DEFAULTS = {"tangent_gap": 1e-3, "tangent_iterations": 5000}      # a tangent group's (`tangent.steepest`)


def _onto(vector: torch.Tensor, radius: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
    """``vector`` scaled by radius / norms in binary mantissa and exponent parts, rounded to storage once at the end,
    so no intermediate under- or overflows the storage dtype; a zero norm keeps its zero vector zero."""
    denominator = torch.where(norms == 0, torch.ones_like(norms), norms)
    v, ve = torch.frexp(vector.double())
    r, re = torch.frexp(radius.double())
    n, ne = torch.frexp(denominator.double())
    scaled = v * (r / n)
    exponent = torch.where(scaled == 0, 0, ve + re - ne)
    first = torch.div(exponent, 2, rounding_mode="floor")      # two halves: neither power of two overflows alone
    return torch.ldexp(torch.ldexp(scaled, first), exponent - first).to(vector.dtype)


def _polar(m: torch.Tensor) -> torch.Tensor:
    """U V^T of M, rounded once to its dtype, by Newton-Schulz X <- X (3I - X^T X) / 2 in float64: it keeps U and V, and
    is matmuls only (LAPACK's SVD fails, or silently returns wrong factors, on a Stiefel point's clustered spectrum).
    From X0 = M / sqrt(||M^T M||_inf) every singular value is in (0, 1], the largest >= k^-1/4 (k x k Gram), and one
    below 1/2 grows by >= 11/8 a step; +8: the quadratic phase from s >= 1/2 (d = s^2 - 1 -> -d^2 (3 - d) / 4) and the
    stopping step, one after ||X^T X - I||_inf <= sqrt(eps), where every |d| <= eps. Refused: a non-finite or zero M,
    and one with s_min <= u ||M||_F (u its dtype's unit roundoff; float64 svdvals, LAPACK's values-only path): within
    its own rounding of a rank-deficient matrix (Weyl), so the stored values determine no polar factor."""
    if not m.isfinite().all():
        raise UnsupportedMeasurementError(f"stiefel retraction: a non-finite {tuple(m.shape)} matrix")
    s = torch.linalg.svdvals(m.double())
    if not s.max() > 0:
        raise UnsupportedMeasurementError(f"stiefel retraction: a zero {tuple(m.shape)} matrix")
    if s.min() <= torch.finfo(m.dtype).eps / 2 * s.norm():
        raise UnsupportedMeasurementError(f"stiefel retraction: a {tuple(m.shape)} matrix within its rounding of rank "
                                          "deficiency has no unique polar factor")
    tall = m.shape[0] >= m.shape[1]
    x = (m if tall else m.T).double()
    eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    x = x / (x.T @ x).abs().sum(1).max().sqrt()
    eps = torch.finfo(x.dtype).eps
    steps = math.ceil(math.log(0.5 * x.shape[1] ** 0.25 * (s.max() / s.min()).item()) / math.log(11 / 8)) + 8
    for _ in range(steps):
        gram = x.T @ x
        done = (gram - eye).abs().sum(1).max() <= math.sqrt(eps)
        x = x @ (3 * eye - gram) / 2
        if done:
            return (x if tall else x.T).to(m.dtype)
    raise UnsupportedMeasurementError(f"stiefel retraction: Newton-Schulz did not converge in {steps} steps")


def update_config(optimizer: Optimizer, param, geometry, side: str = "in") -> dict:
    """How the engine descriptor updates one parameter (``param``: the engine Param; ``geometry``: its
    `param_geometry.ParamGeometry`; ``side``: which of its vectors run along the residual stream, the unit vectors of a
    per-row sphere, "in" or "out": `torch_bridge.stream_sides`): the transform it runs (read from the descriptor,
    so the executed update is the one the rules were derived for) and its manifold, if any. ``direction``: the
    transform's name, by which experiments pick out groups (`EngineOptimizer` runs ``transform``)."""
    transform = optimizer.transform_for(param, geometry)
    if not transform.executable:
        raise UnsupportedMeasurementError(f"no torch execution for {optimizer.name} (transform {transform})")
    manifold = optimizer.manifold_for(param, geometry)
    config = {"transform": transform, "direction": transform.name, "side": side}
    if manifold is None:
        return {**config, "sphere": False, "per": "matrix", "step": "raw"}
    config |= {"sphere": manifold.fixed_radius, "per": manifold.per.value, "step": manifold.step.value}
    return config if manifold.constraint is None else {**config, "constraint": manifold.constraint}


def _executed_constraint(group) -> Constraint | None:
    """The `calculus.Constraint` a group's ``sphere``, ``per``, ``step`` and ``constraint`` keys execute."""
    if group["constraint"] == "stiefel":
        return Stiefel(step=group["step"])
    if group["constraint"] == "spectral_ball":
        return SpectralBall()
    return Manifold(per=group["per"], step=group["step"]) if group["sphere"] else None


def stored_layout(group) -> dict:
    """How a group's parameter is stored for its step (`torch_bridge._stored_update_config`): which leading dims
    stack members, which are the rows the step reads, the stream side, a stored transpose and a member shape."""
    return {"group_ndim": group.get("group_ndim", 0), "out_ndim": group.get("out_ndim", 1),
            "side": group.get("side", "in"), "transposed": group.get("transposed", False),
            "member_shape": group.get("member_shape")}


def layout_item(group) -> str:
    """The contract item recording a group's `stored_layout` (`torch_bridge.param_groups` adds it; execution checks it)."""
    return item("layout", stored_layout(group))


ENGINE_OBJECT_KEYS = ("transform", "optimizer")
KEPT_GROUP_KEYS = (*ENGINE_OBJECT_KEYS, "moving_beta_bound")    # kept from the destination when loading state


class EngineOptimizer(torch.optim.Optimizer):
    """Any executable transform's direction (`calculus.Transform.execute`), optionally on a sphere of the
    parameter's init radius (per matrix or per row), with the step either raw or normalised to
    lr * radius (see module docstring).

    Each group carries the ``optimizer`` descriptor it was derived for (`torch_bridge.param_groups`), the same for
    all groups, and its ``betas``, and an ``eps`` (not None) if its step is damped (`calculus.Transform.
    damping`, not on a tangent step: `calculus.Manifold.undamped`); no default.

    ``momentum`` (or a group's ``momentum``): sets the transforms' own momentum where they have one (Muon's Nesterov
    momentum; `calculus.with_settings`), a fixed, declared transform setting (`Muon.momentum_filter` reads it), not a
    rendered coefficient; default None keeps each transform's setting. A group derived from rules (carrying their
    ``contract``, `torch_bridge.param_groups`) executes only the transform (after any momentum) and constraint the
    contract records (`_validate_contract`): derive for another update instead.

    ``load_state_dict`` resumes a group only from a saved group of the same ``contract`` whose saved settings pass the
    same validation as an added group. A group with a moving-beta decision keeps its rendered betas and eps.
    Hand-built groups load into each other.

    ``score_clip``: a `score_clip.ScoreClip` (QK-Clip) applied after every step, from the score maxima the step's
    training forward recorded.

    ``record_damping``: keep in ``damped`` (parameter -> per quantity of its transform's ``damping``, the `damped.Sizes`
    of each use of eps on it: `_keep_damped`).
    """

    def __init__(self, groups, momentum=None, score_clip=None, record_damping=False):
        groups = list(groups)
        missing = [g.get("name", i) if isinstance(g, dict) else i for i, g in enumerate(groups)
                   if not isinstance(g, dict) or "betas" not in g]
        if missing:
            raise ValueError(f"EngineOptimizer: groups {missing} carry no betas (each transform step reads its "
                             "group's); build groups with Traced.param_groups(..., base_betas=...)")
        self.score_clip = score_clip
        self.damped = {} if record_damping else None
        defaults = dict(momentum=momentum, sphere=False, constraint=None,
                        per="matrix", step="normalized", out_ndim=1, side="in", weight_decay=0.0,
                        gradient_coupled_l2=False)
        super().__init__(groups, defaults)

    def add_param_group(self, group: dict) -> None:
        """A group runs its ``transform`` (or the one it names: `calculus.group_transform`), with the group's or
        this optimizer's ``momentum`` if given."""
        if "kind" in group:
            raise ValueError(f"param group {group.get('name', '')!r} has a 'kind' (the removed ChainOptimizer's key); "
                             "groups carry a 'transform' (or name it by 'direction')")
        clocks = sorted({"memory_class", "memory_clocks"} & group.keys())
        if clocks:
            raise ValueError(f"param group {group.get('name', '')!r} has {clocks}: the beta clocks are declared on the "
                             "engine descriptor and rendered into the group's 'betas' (`torch_bridge.param_groups`)")
        descriptor = group.get("optimizer")
        if descriptor is None:
            raise ValueError(f"param group {group.get('name', '')!r} carries no 'optimizer' descriptor (the transform "
                             "it executes is read from it); build groups with param_groups(..., optimizer=...)")
        mixed = [g for g in self.param_groups if g["optimizer"] != descriptor]
        if mixed:
            raise ValueError(f"param group {group.get('name', '')!r} was derived for {descriptor.name} but group "
                             f"{mixed[0].get('name', '')!r} for {mixed[0]['optimizer'].name}: derive every group for "
                             "one optimizer, or use one EngineOptimizer per optimizer")
        group = dict(group)
        if "per" in group:
            group["per"] = ManifoldPer(group["per"]).value
        if "step" in group:
            group["step"] = ManifoldStep(group["step"]).value
        super().add_param_group(group)
        group = self.param_groups.pop()     # completed as torch completes it; appended only once valid
        group["transform"] = with_settings(group_transform(group), momentum=group["momentum"])
        self._validate(group)
        points = self._stiefel_points(group) if group["constraint"] == "stiefel" else None
        self.param_groups.append(group)
        if points is not None:
            with torch.no_grad():
                for p, point in zip(group["params"], points):
                    p.copy_(point)

    def _validate(self, group):
        """A completed group (its ``transform`` set) runs: its constraint, contract, execution, eps, decay and tangent
        settings (filling the tangent defaults)."""
        self._validate_constraint(group)
        if group.get("contract") is not None:
            self._validate_contract(group)
        self._validate_moving_beta_coefficients(group)
        if not group["transform"].executable:
            raise UnsupportedMeasurementError(f"param group {group.get('name', '')!r}: no torch execution for transform "
                             f"{group['transform']}")
        if group["transform"].damping is not None and not self._undamped_step(group) and group.get("eps") is None:
            raise ValueError(f"param group {group.get('name', '')!r}: its transform {group['transform']} is damped "
                             "and the group carries no eps")
        self._validate_decay(group)
        self._validate_tangent(group)

    @staticmethod
    def _validate_moving_beta_coefficients(group):
        if (bound := group.get("moving_beta_bound")) is not None:
            betas, eps = bound["betas"], bound["eps"]
            if group.get("betas") != betas or group.get("eps") != eps:
                raise ValueError(f"param group {group.get('name', '')!r}: its moving-beta step bound needs rendered "
                                 f"betas {betas} and eps {eps} ({bound['reason']})")

    @staticmethod
    def _moment_states(group, state):
        if group.get("group_ndim", 0) or "member_shape" in group:
            return state.get("members", ({},))
        return (state,)

    @staticmethod
    def _validate_moving_beta_steps(group, bound, count):
        if (steps := bound.get("steps")) is not None and count > steps:
            raise ValueError(f"param group {group.get('name', '')!r}: moving-beta step bound covers {steps} steps, "
                             f"got step {count}")

    @staticmethod
    def _validate_moving_beta_history(group, saved, states):
        if (bound := group.get("moving_beta_bound")) is None:
            return
        for parameter in saved["params"]:
            for member in EngineOptimizer._moment_states(group, states.get(parameter, {})):
                history = (member.get("m_constant_beta"), member.get("v_constant_beta"))
                if member and history != bound["betas"]:
                    raise ValueError(f"param group {group.get('name', '')!r}: its moving-beta step bound needs "
                                     f"constant checkpoint beta history at {bound['betas']}, got {history}")
                EngineOptimizer._validate_moving_beta_steps(group, bound, member.get("t", 0))

    def _validate_moving_beta_step(self, group, p, bound):
        for member in self._moment_states(group, self.state.get(p, {})):
            v = member.get("v")
            dtype = p.grad.dtype if v is None else v.dtype
            if not positive_eps_in_dtype(bound["eps"], dtype):
                raise ValueError(f"param group {group.get('name', '')!r}: its moving-beta step bound needs positive "
                                 f"eps in the step's denominator dtype {dtype}, got {bound['eps']}")
            self._validate_moving_beta_steps(group, bound, member.get("t", 0) + 1)

    @staticmethod
    def _validate_contract(group):
        """A derived group executes the transform, constraint, stored layout and (where its decay makes the step read
        it) gradient-coupled L2 its contract records (``transform``, ``manifold``, ``coupled l2``:
        `contract.update_contract`; ``layout``: `stored_layout`, recorded by `torch_bridge.param_groups`); stored
        transposed, its transform is the recorded one's `transposed`."""
        transform = group["transform"].transposed() if group.get("transposed") else group["transform"]
        recorded = next((i for i in group["contract"] if i.startswith("manifold: ")), "")
        if not recorded.startswith(("manifold: 'None'", "manifold: 'tensor_engine.calculus.")):
            raise UnsupportedMeasurementError(f"param group {group.get('name', '')!r}: its rules were derived for "
                                              f"{recorded or 'no manifold item'}, a constraint with no torch execution")
        executed = [("transform", transform), ("manifold", _executed_constraint(group)), ("layout", stored_layout(group))]
        if group["weight_decay"]:
            executed.append(("coupled l2", bool(group["gradient_coupled_l2"])))
        for label, value in executed:
            if (why := describes(tuple(group["contract"]), label, value)) is not None:
                raise ValueError(f"param group {group.get('name', '')!r} {why}; derive for the optimizer that executes "
                                 "(derive_for(graph, optimizer), optimizer.with_settings(momentum=...) for a momentum) "
                                 "and build the groups from those rules")

    @staticmethod
    def _undamped_step(group) -> bool:
        """Whether the group's executed step drops its transform's damping (`calculus.Manifold.undamped`)."""
        return Manifold(per=group["per"], step=group["step"]).undamped

    @staticmethod
    def _validate_tangent(group):
        name = group.get("name", "")
        if group["step"] != ManifoldStep.TANGENT.value:
            given = sorted(TANGENT_DEFAULTS.keys() & group.keys())
            if given:
                raise ValueError(f"param group {name!r}: {given} apply to step='tangent' only")
            return
        for key, value in TANGENT_DEFAULTS.items():
            group.setdefault(key, value)
        if not group["sphere"]:
            raise ValueError(f"param group {name!r}: a tangent step needs a manifold (sphere=True)")
        if group["transform"].unit_ball() is None:
            raise UnsupportedMeasurementError(f"param group {name!r}: {no_unit_ball(group['transform'])}")

    @staticmethod
    def _validate_constraint(group):
        name, constraint = group.get("name", ""), group["constraint"]
        if constraint not in CONSTRAINTS:
            raise ValueError(f"param group {name!r}: unknown constraint {constraint!r}")
        if constraint == "stiefel" and not (group["sphere"] and group["per"] == "matrix"):
            raise ValueError(f"param group {name!r}: stiefel needs sphere=True and per='matrix'")
        if constraint == "spectral_ball" and (group["sphere"] or group["step"] != "raw"):
            raise ValueError(f"param group {name!r}: spectral_ball needs sphere=False and step='raw'")

    @torch.no_grad()
    def _stiefel_points(self, group) -> list[torch.Tensor]:
        """Each parameter with every member matrix put on its manifold: the init is a Gaussian, not on it."""
        points = []
        for p in group["params"]:
            members, rows = self._members(group, p)
            point = p.detach().clone()
            for m in point.view(members, rows, -1):
                if not m.norm() > 0:
                    raise UnsupportedMeasurementError(f"param group {group.get('name', '')!r}: stiefel needs a nonzero "
                                                      "init")
                self._retract(m, group, {"radius": m.norm().clone()})
            points.append(point)
        return points

    @staticmethod
    def _validate_decay(group):
        if group["sphere"] and group["weight_decay"]:
            raise ValueError(f"param group {group.get('name', '')!r}: weight_decay {group['weight_decay']} on a sphere; "
                             "its radius replaces decay, so it must be 0")

    def state_dict(self):
        """torch's, with the groups' engine objects and moving-beta decisions kept on the optimizer."""
        state = super().state_dict()
        for group in state["param_groups"]:
            for key in KEPT_GROUP_KEYS:
                group.pop(key, None)
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        """torch's, refusing saved groups whose contract is not the destination group's (a missing one included) or
        that, loaded with this optimizer's transforms kept, would not pass `_validate`; on a refusal nothing changes.
        Refused while load-state-dict hooks are registered: the groups validated here are the ones installed, so a
        hook's edit would go unchecked or be reverted."""
        if hooks := [kind for kind, registered in (("pre", self._optimizer_load_state_dict_pre_hooks),
                                                   ("post", self._optimizer_load_state_dict_post_hooks)) if registered]:
            raise ValueError(f"load_state_dict with load-state-dict {' and '.join(hooks)}-hooks registered: "
                             "EngineOptimizer validates the saved groups and installs exactly those, so a hook's edit "
                             "would go unchecked or be reverted; edit the state dict before loading instead")
        loaded = []
        for index, (saved, group) in enumerate(zip(state_dict["param_groups"], self.param_groups)):
            was, now = (None if g.get("contract") is None else tuple(g["contract"]) for g in (saved, group))
            if was != now:
                if was is None or now is None:
                    why = f"{'the saved' if was is None else 'this'} group carries no contract (it was built by hand)"
                else:
                    why = next(f"the saved group's {a} is this group's {b}"
                               for a, b in itertools.zip_longest(was, now, fillvalue="no such item") if a != b)
                raise ValueError(f"param group {group.get('name', index)!r}: {why}; a saved state resumes only groups "
                                 "of its own optimizer contract (its lr, betas, eps and geometry are that contract's "
                                 "coefficients)")
            kept = {key: group[key] for key in KEPT_GROUP_KEYS if key in group}
            settings = {key: value for key, value in saved.items() if key not in KEPT_GROUP_KEYS}
            loaded.append({**copy.deepcopy(settings), "params": group["params"], **kept})
            self._validate(loaded[-1])
            self._validate_moving_beta_history(loaded[-1], saved, state_dict["state"])
        super().load_state_dict(state_dict)
        for group, valid in zip(self.param_groups, loaded):
            for key in KEPT_GROUP_KEYS:
                if key not in valid:
                    group.pop(key, None)
            group.update(valid)

    @staticmethod
    def _norms(m: torch.Tensor, per: str, side: str) -> torch.Tensor:
        """Norms of a matrix view: of each fan-in vector (row) or fan-out vector (column), or whole."""
        if per != "row":
            return m.norm()
        return m.norm(dim=1 if side == "in" else 0, keepdim=True)

    def _retract(self, m: torch.Tensor, group, state) -> None:
        if group["constraint"] == "stiefel":
            m.copy_(state["radius"] / math.sqrt(min(m.shape)) * _polar(m))
        elif group["constraint"] == "spectral_ball":
            if torch.linalg.matrix_norm(m, ord=2) > state["radius"]:
                u, s, vh = torch.linalg.svd(m, full_matrices=False)
                m.copy_((u * s.clamp(max=state["radius"])) @ vh)
        elif group["sphere"]:
            m.copy_(_onto(m, state["radius"], self._norms(m, group["per"], group["side"])))

    @staticmethod
    def _members(group, p) -> tuple[int, int]:
        """(members, rows) of a parameter as the optimizer sees it: its ``group_ndim`` leading dims stack independent
        members (each its own matrix: orthogonalised, normalised and kept on its sphere on its own; 1 for a single
        matrix), the next ``out_ndim`` are a member's rows (`calculus.Transform.stored_rows`; a 1-d parameter is one
        row)."""
        if "member_shape" in group:
            return group["member_shape"]
        stacked = group.get("group_ndim", 0)
        members = p.shape[:stacked].numel() if stacked else 1
        rows = p.shape[stacked:stacked + group["out_ndim"]].numel() if p.dim() > 1 else 1
        return members, rows

    @torch.no_grad()
    def step(self):
        """Advance the optimizer. Scheduled betas or eps are refused for decided moving-beta bounds."""
        for group in self.param_groups:
            self._validate_moving_beta_coefficients(group)
            bound = group.get("moving_beta_bound")
            for p in group["params"]:
                if p.grad is not None and p.grad.layout != torch.strided:
                    name = group.get("name", "<unnamed>")
                    raise UnsupportedMeasurementError(f"parameter group {name!r}: sparse gradients have no "
                                                      "EngineOptimizer update rule")
                if bound is not None and p.grad is not None:
                    self._validate_moving_beta_step(group, p, bound)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if group["weight_decay"]:
                    if group["gradient_coupled_l2"]:
                        grad = grad.add(p, alpha=group["weight_decay"])
                    else:
                        keep = 1 - group["lr"] * group["weight_decay"]
                        if keep <= 0 and group["constraint"] == "spectral_ball" and not self.state[p]:
                            raise ValueError(f"param group {group.get('name', '')!r}: lr * weight_decay >= 1 erases "
                                             "the init, whose spectral norm is the ball's radius")
                        p.mul_(keep)
                if self.damped is None:
                    self._step_param(group, p, grad)
                    continue
                with recording() as found:
                    self._step_param(group, p, grad)
                self._keep_damped(group, p, found)
        if self.score_clip is not None:
            self.score_clip.apply(self)

    def _step_param(self, group, p, grad: torch.Tensor) -> None:
        members, rows = self._members(group, p)
        if group.get("group_ndim", 0) == 0 and "member_shape" not in group:
            self._step_matrix(group, p.view(rows, -1), grad, self.state[p])
            return
        views, grads = p.view(members, rows, -1), grad.reshape(members, rows, -1)
        states = self.state[p].setdefault("members", [{} for _ in range(members)])
        for matrix, grad, state in zip(views, grads, states):
            self._step_matrix(group, matrix, grad, state)

    def _keep_damped(self, group, p, found: Recording) -> None:
        """Store this step's uses of eps on ``p`` (`damped.recording`) by its transform's declared damped quantities:
        each one's `Sizes`, one per use (a stack's members, a max of uses' groups), or its last ones where the step
        declares their reuse (`damped.reused`). A use of an undeclared quantity, a declared quantity neither used nor
        declared reused, a reuse before any use, and any use by an undamped step raise."""
        name, transform = group.get("name", "<unnamed>"), group["transform"]
        declared = transform.damping or ()
        shifted = transform.shifted_quantities
        if len({id(q) for q in (*declared, *shifted)}) != len(declared) + len(shifted):
            raise UnsupportedMeasurementError(f"parameter group {name!r}: {transform} declares one quantity twice, so "
                                              "its uses cannot be told apart")
        undamped = group.get("eps") is None or self._undamped_step(group)
        stray = [str(q) for q, _ in found.events if undamped or not any(q is d for d in (*declared, *shifted))]
        if stray:
            raise UnsupportedMeasurementError(f"parameter group {name!r}: its step used eps on {stray}, which {transform} "
                                              "does not declare")
        if undamped:
            return
        kept, now = self.damped.get(p), []
        for i, quantity in enumerate((*declared, *shifted)):
            events = [event for q, event in found.events if q is quantity]
            fresh = [event for event in events if event is not REUSED]
            if not events or (fresh and len(fresh) != len(events)):
                raise UnsupportedMeasurementError(f"parameter group {name!r}: {transform}'s step neither used eps on "
                                                  f"{quantity} nor declared its reuse" if not events else
                                                  f"parameter group {name!r}: {quantity} both used and reused")
            if not fresh and kept is None:
                raise UnsupportedMeasurementError(f"parameter group {name!r}: {quantity} reused before any use")
            if i < len(declared):
                now.append(tuple(fresh) if fresh else kept[i])
        self.damped[p] = tuple(now)

    def _step_matrix(self, group, matrix: torch.Tensor, grad: torch.Tensor, state: dict) -> None:
        """One step of one matrix (a (rows, cols) view of the parameter or of one member of a stack)."""
        sphere, per, side = group["sphere"], group["per"], group["side"]
        if not state:
            state["t"] = 0
            if sphere:
                state["radius"] = self._norms(matrix, per, side).clone()
            elif group["constraint"] == "spectral_ball":
                # the init's norm: `step` has already applied the decay factor
                state["radius"] = torch.linalg.matrix_norm(matrix, ord=2) / (1 - group["lr"] * group["weight_decay"])
        state["t"] += 1
        g = grad.reshape(matrix.shape)
        if group["step"] == ManifoldStep.TANGENT.value:
            u = self._tangent_step(group, state, g, matrix)
        else:
            u = self._direction(group, state, g, matrix)
        matrix.sub_(u, alpha=group["lr"])
        self._retract(matrix, group, state)

    @staticmethod
    def _tangent_step(group, state, g: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        """The tangent step at ``matrix`` (per unit lr) of the transform's filtered gradient (`tangent.steepest`)."""
        transform = group["transform"]
        u = transform.filtered(g, state, group["betas"])
        ball = transform.unit_ball()
        step = steepest(u, matrix, ball, group["constraint"], group["per"], group["side"],
                        group["tangent_gap"], group["tangent_iterations"], state)
        return within_uses(ball.uses, step).to(matrix.dtype)

    def _direction(self, group, state, g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The update direction (per unit lr; sphere-normalised if the group's step is) of one (rows, cols) matrix
        gradient g of the stored matrix ``weight`` at step state["t"] (already incremented); the transform keeps its
        moments in ``state``."""
        rows = g.shape[0]
        # eps None: an undamped or tangent group (`add_param_group` checked it)
        u = group["transform"].execute(g.reshape(rows, -1), state, state["t"], group["betas"], group.get("eps"),
                                       weight=weight.reshape(rows, -1))
        if group["sphere"] and group["step"] == "normalized":
            u = _onto(u, state["radius"], self._norms(u, group["per"], group["side"]))
        return u
