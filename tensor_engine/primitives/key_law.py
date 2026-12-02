"""key_law: the law of the keys each query row of a softmax sees. Per row, a finite law over its composition (visible
Gaussian and constant keys) at exact rational probabilities and, given the composition, each key's probability of being
visible. A fixed mask is a point mass. A top-k selection (`keymask.Visibility`, mode "topk", `UNIFORM_SELECTION`) picks a
uniformly random min(k, N) of the row's N allowed groups: the groups' class counts are multivariate hypergeometric. The
law carries what expectations linear in each row's per-key weights read (`attend.weight_moments`), not the joint
inclusion of several keys of one row."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import comb, prod

import numpy as np

from ..errors import DerivationError


@dataclass(frozen=True, eq=False)
class Outcome:
    """One composition of a row: its probability, its visible Gaussian and constant keys, and per key its probability
    of being visible given the composition (each a rational rounded once)."""
    probability: Fraction
    gaussian: int
    constant: int
    inclusion: np.ndarray           # (keys,) float


@dataclass(frozen=True, eq=False)
class KeyLaw:
    """Independent query rows' visible-key laws over keys of two classes (``constant``: score exactly 0)."""
    constant: np.ndarray            # (keys,) bool
    rows: tuple                     # per query row, its outcomes (probabilities summing to 1)

    def join(self, other: "KeyLaw") -> "KeyLaw":
        """Both laws' keys side by side (concatenated along keys), row by row; a row whose two parts both have a random
        composition refuses: their joint law (e.g. two top-k parts of one selector) is not derived."""
        rows = []
        for t, (left, right) in enumerate(zip(self.rows, other.rows)):
            if len(left) > 1 and len(right) > 1:
                raise DerivationError(f"query row {t}: two key sets of random composition joined along keys; their "
                                      "joint selection law is not derived")
            rows.append(tuple(Outcome(a.probability * b.probability, a.gaussian + b.gaussian, a.constant + b.constant,
                                      np.concatenate([a.inclusion, b.inclusion])) for a in left for b in right))
        return KeyLaw(np.concatenate([self.constant, other.constant]), tuple(rows))


def fixed(visible: np.ndarray, constant: np.ndarray | None = None) -> KeyLaw:
    """The point mass on the (rows, keys) ``visible`` keys."""
    visible = np.asarray(visible, dtype=bool)
    constant = np.zeros(visible.shape[1], dtype=bool) if constant is None else np.asarray(constant, dtype=bool)
    return KeyLaw(constant, tuple((Outcome(Fraction(1), int((v & ~constant).sum()), int((v & constant).sum()),
                                           v.astype(float)),) for v in visible))


def selection(allowed: np.ndarray, count: int, block: int, shown: np.ndarray,
              constant: np.ndarray | None = None) -> KeyLaw:
    """Per row, a uniformly random min(``count``, N) of its N ``allowed`` groups ((rows, groups) bool), each group's
    ``block`` consecutive keys visible where ``shown`` ((rows, keys) bool; keys past the last complete group never are).
    Groups with as many shown Gaussian and constant keys form a class; a row's composition is read off the class counts
    selected, multivariate hypergeometric, and a key of a class-e group is visible given them with probability
    c_e / N_e (summed over the class counts of one composition at their probabilities)."""
    rows, keys = shown.shape
    constant = np.zeros(keys, dtype=bool) if constant is None else np.asarray(constant, dtype=bool)
    groups = allowed.shape[1]
    if groups != keys // block:
        raise ValueError(f"{groups} allowed groups of {block} keys against {keys} keys")
    member = np.arange(groups * block) // block
    out = []
    for t in range(rows):
        seen = shown[t, :groups * block]
        classes = {}
        for g in map(int, np.flatnonzero(allowed[t])):
            keys_of = seen & (member == g)
            classes.setdefault((int((keys_of & ~constant[:groups * block]).sum()),
                                int((keys_of & constant[:groups * block]).sum())), []).append(g)
        kinds, sizes = list(classes), [len(v) for v in classes.values()]
        k = min(count, sum(sizes))
        by = {}                     # composition -> [probability, per class P(composition) E[c_e / N_e | composition]]
        for counts in product(*(range(min(n, k) + 1) for n in sizes)):
            if sum(counts) != k:
                continue
            p = Fraction(prod(comb(n, c) for n, c in zip(sizes, counts)), comb(sum(sizes), k))
            composition = tuple(sum(c * kind[i] for c, kind in zip(counts, kinds)) for i in (0, 1))
            entry = by.setdefault(composition, [Fraction(0), [Fraction(0)] * len(kinds)])
            entry[0] += p
            entry[1] = [s + p * Fraction(c, n) for s, c, n in zip(entry[1], counts, sizes)]
        outcomes = []
        for (gaussian, constants), (p, weighted) in by.items():
            inclusion = np.zeros(keys)
            for kind, w in zip(kinds, weighted):
                for g in classes[kind]:
                    inclusion[:groups * block][seen & (member == g)] = float(w / p)
            outcomes.append(Outcome(p, gaussian, constants, inclusion))
        out.append(tuple(outcomes))
    return KeyLaw(constant, tuple(out))
