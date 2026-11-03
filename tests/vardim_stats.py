"""Shared by the VarDim claim tests: the tolerance constants, the `Statistic` record, the quadrature covariance and the
Bonferroni quantile."""
import math
from statistics import NormalDist
from typing import Callable, NamedTuple

import torch

D = torch.float64
FALSE_FAILURE_RATE = 1e-6
DISCRIMINATION = 5
# tolerances small enough that every statistic discriminates every wrong ratio by DISCRIMINATION
PARTICLES, SEEDS = 40000, 32
SQUARE, INVERTED = {False: 1.0, True: 1.0}, {False: 1.0, True: math.sqrt(2)}


class Statistic(NamedTuple):
    """psi on a row of the T = 3 instructions, and the same statistic on class false (z1) and class true (z0, z2).

    `false` / `true` take the array module (numpy or torch) first; `classes` are the compared classes.
    """
    psi: Callable
    false: Callable
    true: Callable
    classes: tuple


def covariance(values, weights):
    """Covariance of the rows of `values` under the quadrature `weights`."""
    centred = values - values @ weights[:, None]
    return (centred * weights) @ centred.T


def bonferroni_quantile(comparisons: int) -> float:
    """The two-sided normal quantile at FALSE_FAILURE_RATE / comparisons."""
    return NormalDist().inv_cdf(1 - FALSE_FAILURE_RATE / (2 * comparisons))
