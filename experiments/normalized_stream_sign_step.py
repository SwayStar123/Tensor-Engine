"""The first sign (Adam) step of an alpha-half normalised stream written out by hand on its parameters: the step's
exact movement, its lr -> 0 tangent with finite-n quantities swappable for their width limits, and the Monte-Carlo
estimators of the closed forms in ``normalized_stream_drift_theory`` built on them. Checked against the shipped
first step (tests); not the shipped code path itself."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch

from experiments.normalized_stream_common import D
from experiments.normalized_stream_depth import build_case, ratio_of_means
from experiments.normalized_stream_drift_theory import (
    branch_factor_inverse_moments,
    movement_slope_recursion,
    pre_norm_rms,
)

REPLACEMENTS = ("branch_rms", "branch_rms_relu", "branch_rms_wb", "branch_projection", "stream_rms", "stream_projection",
                "overlaps")


def parameters(model) -> dict[str, torch.Tensor]:
    """A ``build_case`` model's parameters by name (``W_a__0``, ...), detached."""
    return {name.removeprefix("params."): value.detach() for name, value in model.named_parameters()}


def init_parameters(n: int, depth: int, seed: int) -> dict[str, torch.Tensor]:
    """Parameters with a ``build_case`` alpha-half model's layout and init law (W_a, W_b ~ N(0, 1/n), steps 1), from a
    generator seeded by (n, depth, seed). The first sign step depends on W_e and W_out only through their directions."""
    generator = torch.Generator().manual_seed(int(np.random.SeedSequence([n, depth, seed]).generate_state(1)[0]))

    def normal(*shape, std=1.0):
        return std * torch.randn(*shape, generator=generator, dtype=D)
    params = {"W_e__0": normal(n, 1), "W_out__0": normal(1, n)}
    for l in range(depth):
        params |= {f"W_a__{l}": normal(n, n, std=n ** -0.5), f"W_b__{l}": normal(n, n, std=n ** -0.5),
                   f"step__{l}": torch.ones(n, dtype=D)}
    return params


def _rms(x):
    return x.pow(2).mean(0).sqrt()


def _project(x, unit, keep: bool):
    """x without its component along the unit-RMS vector ``unit``, or x itself if ``keep``."""
    return x if keep else x - unit * (unit @ x) / len(x)


def _branch_rms(layer, replace):
    """RMS b = sqrt(X Y / 2), X = 2 RMS(relu a)^2 (the active units) and Y = RMS(b)^2 / RMS(relu a)^2 (W_b's chi^2):
    "branch_rms" sets both to their width limit 1, "branch_rms_relu" / "branch_rms_wb" only X / Y."""
    if not replace & {"branch_rms", "branch_rms_relu", "branch_rms_wb"}:
        return _rms(layer["b"])
    relu_square = _rms(torch.relu(layer["a"])) ** 2
    x = 1.0 if replace & {"branch_rms", "branch_rms_relu"} else 2 * relu_square
    y = 1.0 if replace & {"branch_rms", "branch_rms_wb"} else _rms(layer["b"]) ** 2 / relu_square
    return (x * y / 2) ** 0.5


def _sign_step_record(params, depth: int, replace=frozenset()):
    """Forward of an alpha-half model (parameters by name) and the signs of its first sign step, with the gradient's
    finite-n RMS and projections replaced as named in ``replace`` (``linear_movement``): per-layer records and h_L."""
    s = depth ** -0.5
    rho = pre_norm_rms(s)
    h = params["W_e__0"][:, 0] / _rms(params["W_e__0"][:, 0])
    layers = []
    for l in range(depth):
        a = params[f"W_a__{l}"] @ h
        b = params[f"W_b__{l}"] @ torch.relu(a)
        u = b / _rms(b)
        v = h + s * params[f"step__{l}"] * (u - h)
        layers.append({"h": h, "a": a, "u": u, "b": b, "v": v})
        h = v / _rms(v)
    g = -params["W_out__0"][0]                          # gradient of the objective -W_out h_L
    for l in reversed(range(depth)):
        layer, after = layers[l], layers[l + 1]["h"] if l + 1 < depth else h
        g_v = _project(g, after, "stream_projection" in replace) / (
            rho if "stream_rms" in replace else _rms(layer["v"]))
        g_b = _project(s * params[f"step__{l}"] * g_v, layer["u"], "branch_projection" in replace) / _branch_rms(
            layer, replace)
        g_a = (layer["a"] > 0) * (params[f"W_b__{l}"].T @ g_b)
        layer |= {"sign_b": torch.sign(g_b), "sign_a": torch.sign(g_a),
                  "sign_step": torch.sign((layer["u"] - layer["h"]) * g_v)}
        g = (1 - s * params[f"step__{l}"]) * g_v + params[f"W_a__{l}"].T @ g_a
    return layers, h


def linear_movement(params, depth: int, replace: Iterable[str] = (),
                    where: Iterable[str] = ("tangent", "gradient")) -> np.ndarray:
    """First-order (lr -> 0) RMS change of h_0..h_L per unit base lr of an alpha-half model (``parameters`` of a
    ``build_case`` model, or ``init_parameters``), by hand: forward, gradient signs, tangent of the sign step.
    ``replace`` swaps finite-n quantities for their width limits: the branch RMS (1/sqrt 2, or one of its factors,
    ``_branch_rms``), the stream RMS (rho) and their projections, in the tangent and/or the gradient (``where``);
    "overlaps" the tangent's step overlaps <sign h, h>/n = sqrt(2/pi) and mean relu = 1/sqrt(2 pi)."""
    replace, where = set(replace), set(where)
    unknown, places = replace - set(REPLACEMENTS), where - {"tangent", "gradient"}
    if unknown or places:
        raise ValueError(f"unknown replacements {sorted(unknown)} or places {sorted(places)}")
    layers, h = _sign_step_record(params, depth, replace if "gradient" in where else set())
    if "tangent" not in where:
        replace &= {"overlaps"}
    n = h.shape[0]
    s = depth ** -0.5
    rho = pre_norm_rms(s)

    dh, profile = torch.zeros(n, dtype=D), [0.0]
    for l, layer in enumerate(layers):
        overlap = (2 / np.pi) ** 0.5 if "overlaps" in replace else layer["h"].abs().mean()
        mean_relu = (2 * np.pi) ** -0.5 if "overlaps" in replace else torch.relu(layer["a"]).mean()
        da = params[f"W_a__{l}"] @ dh - s * overlap * layer["sign_a"]           # dW_a = -(s/n) sign_a sign(h)^T
        db = params[f"W_b__{l}"] @ ((layer["a"] > 0) * da) - s * mean_relu * layer["sign_b"]
        du = _project(db, layer["u"], "branch_projection" in replace) / _branch_rms(layer, replace)
        step = params[f"step__{l}"]
        dv = dh + s * step * (du - dh) - s * s * layer["sign_step"] * (layer["u"] - layer["h"])
        after = layers[l + 1]["h"] if l + 1 < depth else h
        dh = _project(dv, after, "stream_projection" in replace) / (
            rho if "stream_rms" in replace else _rms(layer["v"]))
        profile.append(float(_rms(dh)))
    return np.array(profile)


def linear_movements(n: int, depth: int, seeds: Iterable[int], cases: Sequence[dict]) -> np.ndarray:
    """``linear_movement`` of h_L, shape (cases, seeds), on one ``build_case`` model per seed; each case holds
    ``linear_movement``'s keyword arguments (``replace``, ``where``)."""
    seeds = list(seeds)
    moves = np.zeros((len(cases), len(seeds)))
    for column, seed in enumerate(seeds):
        params = parameters(build_case(n, depth, seed, "alpha_half")[0])
        for row, case in enumerate(cases):
            moves[row, column] = linear_movement(params, depth, **case)[-1]
    return moves


def branch_rms_samples(n: int, depth: int, seeds: Iterable[int], cases: Sequence[dict]) -> dict[str, np.ndarray]:
    """On ``init_parameters`` models: "moves", ``linear_movement`` of h_L for no replacement and then each case (rows;
    keyword arguments of ``linear_movement``), and each layer's branch RMS factors "X" = 2 RMS(relu a)^2 and
    "Y" = RMS(b)^2 / RMS(relu a)^2 (seeds x depth), for ``control_variate_drop``."""
    seeds = list(seeds)
    moves, x, y = np.zeros((len(cases) + 1, len(seeds))), np.zeros((len(seeds), depth)), np.zeros((len(seeds), depth))
    for column, seed in enumerate(seeds):
        params = init_parameters(n, depth, seed)
        for row, case in enumerate([{}, *cases]):
            moves[row, column] = linear_movement(params, depth, **case)[-1]
        for l, layer in enumerate(_sign_step_record(params, depth)[0]):
            relu_square = float(_rms(torch.relu(layer["a"])) ** 2)
            x[column, l], y[column, l] = 2 * relu_square, float(_rms(layer["b"]) ** 2) / relu_square
    return {"moves": moves, "X": x, "Y": y}


def control_variate_drop(samples: dict[str, np.ndarray], case: int, width: int, depth: int) -> tuple[float, float]:
    """n (E m^2 - E m_case^2) / m_inf^2 (case >= 1, a row of ``branch_rms_samples``) and its SE, with each layer's
    X^-1/2, X^-1, Y^-1/2, Y^-1 as control variates about their exact means at `width`
    (``branch_factor_inverse_moments``); the coefficients are fitted by least squares."""
    moves = samples["moves"]
    drop = width * (moves[0] ** 2 - moves[case] ** 2) / movement_slope_recursion(depth)[-1] ** 2
    exact = branch_factor_inverse_moments(width)
    controls = np.hstack([samples[name] ** -power - (1 + exact[name][index] / width)
                          for name in ("X", "Y") for index, power in enumerate((0.5, 1.0))])
    coefficients = np.linalg.lstsq(np.c_[np.ones(len(drop)), controls], drop, rcond=None)[0]
    adjusted = drop - controls @ coefficients[1:]
    return float(adjusted.mean()), float(adjusted.std(ddof=1) / len(adjusted) ** 0.5)


def sign_step_movements(params, depth: int, lrs: Sequence[float], flips: bool = True) -> np.ndarray:
    """RMS change of h_L per unit |lr| after the first sign step, exactly, at each base lr of either sign (a negative lr
    is the step of the model with W_out flipped). ``flips=False`` keeps the init ReLU masks after the step."""
    layers, h_last = _sign_step_record(params, depth)
    n = h_last.shape[0]
    s = depth ** -0.5
    lrs = torch.as_tensor(lrs, dtype=D)
    h = layers[0]["h"][:, None].expand(n, len(lrs))
    for l, layer in enumerate(layers):
        a = params[f"W_a__{l}"] @ h - (s / n) * lrs * layer["sign_a"][:, None] * (torch.sign(layer["h"]) @ h)
        active = (layer["a"] > 0).to(D)
        r = torch.relu(a) if flips else active[:, None] * a
        b = params[f"W_b__{l}"] @ r - (s / n) * lrs * layer["sign_b"][:, None] * (active @ r)
        u = b / _rms(b)
        v = h + s * (params[f"step__{l}"][:, None] - s * lrs * layer["sign_step"][:, None]) * (u - h)
        h = v / _rms(v)
    return (_rms(h - h_last[:, None]) / lrs.abs()).numpy()


def kink_samples(n: int, depth: int, seeds: Iterable[int], lrs: Sequence[float], flips: bool = True) -> np.ndarray:
    """Squared final-stream movements per unit lr on ``init_parameters`` models, shape (1 + 2 len(lrs), seeds): the
    lr -> 0 limit (``linear_movement``), then each lr, then each -lr."""
    lrs = list(lrs)
    columns = []
    for seed in seeds:
        params = init_parameters(n, depth, seed)
        moved = sign_step_movements(params, depth, lrs + [-lr for lr in lrs], flips)
        columns.append(np.r_[linear_movement(params, depth)[-1], moved] ** 2)
    return np.array(columns).T


def symmetric_kink_fit(samples: np.ndarray, lrs: Sequence[float], resamples: int = 1000, seed: int = 0) -> dict:
    """Fit y(lr) = (E[m^2(lr) + m^2(-lr)] / (2 E m0^2) - 1) / (2 lr) = k + (k^2/2 + j) lr + O(lr^2), for
    m = |lr| slope (1 + k |lr| + j lr^2 + ...), as a quadratic in lr by GLS on the seed-bootstrap covariance of the y
    (``kink_samples`` rows). Averaging +-lr cancels the odd terms in expectation (flipping W_out flips lr). j_se is the
    SE of the lr coefficient; k's uncertainty in k^2/2 is neglected (about 0.5% of it)."""
    lrs = np.asarray(lrs, dtype=float)
    count = len(lrs)

    def slopes(sample):
        means = sample.mean(axis=1)
        return ((means[1:count + 1] + means[count + 1:]) / (2 * means[0]) - 1) / (2 * lrs)

    rng = np.random.default_rng(seed)
    y = slopes(samples)
    boot = np.array([slopes(samples[:, rng.integers(0, samples.shape[1], samples.shape[1])])
                     for _ in range(resamples)])
    design = np.vander(lrs, 3, increasing=True)
    weight = np.linalg.inv(np.cov(boot, rowvar=False))
    covariance = np.linalg.inv(design.T @ weight @ design)
    (k, slope, _), (k_se, slope_se, _) = covariance @ design.T @ weight @ y, np.sqrt(np.diag(covariance))
    return {"k": float(k), "k_se": float(k_se), "j": float(slope - k * k / 2), "j_se": float(slope_se)}


def flip_free_remainder(samples: np.ndarray, lr: float, depth: int) -> tuple[float, float]:
    """j_x and its delta-method SE from ``kink_samples(n, depth, seeds, [lr], flips=False)``: the lr^2 coefficient of
    E m^2 / E m0^2 over the +-lr average, (R - 1) / (2 lr^2), plus (3/8) slope^2 with the width-limit slope
    (``movement_slope_recursion``); at finite n it carries that width's O(1/n) shift."""
    ratio, error = ratio_of_means((samples[1] + samples[2]) / 2, samples[0])
    slope = movement_slope_recursion(depth)[-1]
    return float((ratio - 1) / (2 * lr * lr) + 3 / 8 * slope ** 2), float(error / (2 * lr * lr))
