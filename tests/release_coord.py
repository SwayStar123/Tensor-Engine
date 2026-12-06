"""Shared inputs and helpers for the release coordinate checks."""
import argparse
from fractions import Fraction
from functools import cache
import json
import math

import numpy as np
import pytest

from experiments.release import coord
from experiments.release.arms import predicted
from tensor_engine import crossover
from tensor_engine.validate import Check


_CHECKS = {"width": [Check("forward", "ok", 0.0, 0.0, 0.0002, 2)]}    # one powered check within the band


def _coord_args(**changes):
    values = dict(arch="llama", log2_lr=-8, steps=2, seeds=1, device="cpu", out=None)
    return argparse.Namespace(**{**values, **changes})


def _main(out, args, **patches):
    """coord.main with ``args`` and ``patches`` on coord, its looks registered unless one says otherwise; (exit code,
    the output path ``out``), the output a result `main` writes."""
    with pytest.MonkeyPatch.context() as patch:
        for name, value in {"LOOKS_PENDING": (), **patches}.items():
            patch.setattr(coord, name, value)
        # Allow the tests' own widths and seeds.
        patch.setattr(coord.design, "refusal", lambda *refused, **options: None)
        patch.setattr("sys.argv", ["coord", *args, "--out", str(out)])
        code = coord.main()
        assert coord.result_invalid(json.loads(out.read_text(encoding="utf-8"))) == []      # written or replayed
        return code, out


def _invoke_coord(tmp_path, widths, steps, seeding, **patches):
    """coord.main on llama (CPU) with ``patches`` on coord and the ``seeding`` flags; (exit code, output path)."""
    return _main(tmp_path / "coord.json",
                 ["--arch", "llama", "--widths", widths, "--steps", str(steps), "--device", "cpu", *seeding], **patches)


def _replay(out, result, asked=None, **patches) -> int:
    """coord.main's exit code with ``result`` at its output ``out``, asked for the run ``asked`` records (default:
    ``result`` itself) on that run's code."""
    ran = result if asked is None else asked
    out.write_text(json.dumps(result))
    seeding = {"selector": ["--selector"], "diagnostic": ["--seeds", str(ran["schedule"][0])]}
    args = ["--arch", ran["arch"], "--widths", ",".join(map(str, ran["widths"])), "--steps", str(ran["steps"]),
            "--device", ran["device"], *seeding.get(ran["kind"], ["--gate"]),
            *["--skip-conformance"] * ran["skip_conformance"]]
    return _main(out, args, git_commit=lambda: ran["commit"], git_edits=lambda: ran["edits"], **patches)[0]


def _run_coord(tmp_path, widths, steps, seeds=1, selector=False, gate=False, skip_conformance=False, **patches):
    """Run the selector, gate or diagnostic with the requested seeding, with
    module_conformance skipped if ``skip_conformance``; (exit code, JSON)."""
    seeding = ["--selector"] if selector else ["--gate"] if gate else ["--seeds", str(seeds)]
    seeding += ["--skip-conformance"] * skip_conformance
    code, out = _invoke_coord(tmp_path, widths, steps, seeding, **patches)
    return code, json.loads(out.read_text(encoding="utf-8"))


def _sample_cache(key):
    """Reuse identical measurements, returning a private RMS dict to each run."""
    run_sample = coord.run_sample
    samples = {}

    def sample(args, cfg, traced, positions):
        entry = key(args, cfg, traced, positions)
        if entry not in samples:
            samples[entry] = run_sample(args, cfg, traced, positions)
        return samples[entry].copy()

    return sample


def _row(result, arm, quantity, tensor):
    (row,) = [row for row in result["criteria"]
              if (row["arm"], row["quantity"], row["tensor"]) == (arm, quantity, tensor)]
    return row


def _fresh_derivation(arm):
    """Derive a Llama arm at the synthetic row tests' configuration."""
    return predicted(coord._config(_coord_args(log2_lr=-10), "llama", arm, 128, 1, [128, 256, 512]))[1]


@pytest.fixture(scope="module")
def _derivation():
    """Share each unmodified arm and its crossover probes within the module."""
    return cache(_fresh_derivation)


LLAMA_WIDTHS = coord.WIDTHS["llama"]      # PROTOCOL 1a.1's registered widths of the llama derivations below


KEYS = [(quantity, name) for quantity in ("forward", "delta") for name in ("blocks.stream", "out.weight")]


def _judged(arm, derivation, widths, rms):
    """{(quantity, tensor): row} of coord.criteria, judged (``rms``: width -> key -> RMS per seed)."""
    return {(row["quantity"], row["tensor"]): row
            for row in coord.judge(coord.criteria(arm, derivation, list(widths), rms, coord.STEPS), 0, 0)}


def _slope_holds(row):
    """Whether ``row``'s slope check holds (`coord.judge_at`: measured, and no ``slope_failure``)."""
    return row["slope"] is not None and row["slope_failure"] is None


def _seeds(value, rng):
    """Three seeds of ``value`` with 1% multiplicative noise (the measured seed spread is 0.2-2%)."""
    return [value * (1 + 0.01 * rng.standard_normal()) for _ in range(3)]


def _criteria(arm, derivation, widths=(128, 256, 512)):
    """coord.criteria on llama's gated quantities, every RMS growing like the width (three noisy seeds)."""
    rng = np.random.default_rng(0)
    return _judged(arm, derivation, widths, {width: {key: _seeds(float(width), rng) for key in KEYS}
                                             for width in widths})


MIX_CROSSOVER = 4.0     # the claim's crossover ratio: `crossover.PATH_MIX`'s family has beta <= 4 (power 2, gap 1/2)


def _mix_reaches(paths):
    """The reaches of a mix of ``paths`` paths on one claim of power 2 and gap 1/2 (u = 1/r), kappa 1, crossing over
    at MIX_CROSSOVER: a tie for two paths, else a gain-1 cycle through ``paths`` - 1 distinct mixers (M)."""
    def reach(tensor):
        found = crossover.Crossover(tensor, "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    MIX_CROSSOVER, 2, None, (), True)
        return crossover.Reach(found, crossover.LOWERS, Fraction(1), tied=paths == 2, cycle=paths > 2)
    return tuple(reach(f"mixer{k}") for k in range(max(1, paths - 1)))


NOISE = 0.005       # the measured per-seed spread of an RMS, multiplicative


EACH_MODEL = pytest.mark.parametrize("arch", coord.ARCHS)    # at each model's registered widths (`coord.WIDTHS`)


def _ratios(arch):
    return [width / coord.WIDTHS[arch][0] for width in coord.WIDTHS[arch]]


def _drops(arch):
    """A tie's dropped exponents at ``arch``'s widths, to the order they identify (1/2 .. 2 at six, 1/2 .. 3/2 at
    five)."""
    return coord.law_drops((Fraction(1, 2),), True, len(_ratios(arch)))[0]


def _fit_on(arch, rms, reached, lead=0):
    """The low-side fit of ``rms`` at ``arch``'s widths against the null family of the ``reached`` crossovers."""
    return coord.low_side(lead, 2, [float(x) for x in _drops(arch)], _ratios(arch), rms, coord.mix_atoms(reached))


def _cov(arch, correlated):
    """The seeds' noise covariance across ``arch``'s widths: independent NOISE, or widths sharing a seed's data
    stream (correlation 0.9)."""
    k = len(coord.WIDTHS[arch])
    return NOISE ** 2 * ((0.1 * np.eye(k) + 0.9) if correlated else np.eye(k))


def _gram_mix(gram, beta):
    """RMS(r) of RMS^2 = sum_ij G_ij z^(i+j), z^2 = 1 + beta / r (`crossover.PATH_MIX`, p = 2, gap 1/2, kappa 1)."""
    gram = np.asarray(gram, dtype=float)
    k = np.arange(len(gram))
    return lambda r: math.sqrt(float(((1 + beta / r) ** ((k[:, None] + k) / 2) * gram).sum()))


def _paths(weights):
    """The Gram matrix of parallel paths of RMS ``weights`` (adding in RMS)."""
    return np.outer(weights, weights)


FIVE = np.ones(5)


MIXES = {    # inside `crossover.PATH_MIX`'s family: G >= 0, beta <= 4 (a tie: two paths; a cycle: five, four mixers)
    "pure": ([[0, 0], [0, 0.1]], 1.0),                    # RMS^2 = 0.1 + 0.1 / r: exact at first order
    "tie": (_paths([1, 1]), 1.0),                         # slope -0.06
    "light tie": (_paths([0.2, 1]), 0.3),                 # -0.04
    "orthogonal tie": (np.eye(2), 1.0),
    "cycle": (_paths(FIVE), 0.1),                         # four passes of a cycle: -0.03
    "far cycle": (_paths(np.arange(5) ** 2 + 0.1), 0.1),  # far-weighted: -0.05
    "steep cycle": (_paths(FIVE), 1.0),                   # -0.26
    "halving cycle": (_paths(0.5 ** np.arange(5)), 1.0),
    "steep tie": (_paths([1, 1]), 3.0),                   # -0.13
    "steepest tie": (_paths([0, 1]), 4.0),                # the family's steepest: -0.27
}


def _mix_coordinates(arch, mean_square, paths=2):
    """(the null cone's generators, the mean's coordinates Mᵀm, M) of a mix of ``paths`` paths (`_mix_reaches`,
    `coord.mix_atoms`) at ``arch``'s widths, M = diag(1/m) [e_W, Q] at the mean ``mean_square`` (a gate's map at a
    normaliser on the mean)."""
    ratios = _ratios(arch)
    q = coord.lack_of_fit_basis([-2.0 * float(d) for d in (0, *_drops(arch))], ratios, mean_square)
    mapping = np.column_stack([np.eye(len(ratios))[-1], q]) / np.asarray(mean_square)[:, None]
    return coord.cone_generators(_family(arch, _mix_reaches(paths)), mapping), mapping.T @ mean_square, mapping


def _family(arch, reached):
    """A fit's family fields (ratios, exponents, mix with lead 0) of the crossovers ``reached`` at ``arch``'s widths."""
    return {"ratios": _ratios(arch), "exponents": [0.0], "mix": {**coord.mix_atoms(reached), "lead": "0"}}


def _in_cones(generators, mu, mapping):
    """Whether coordinates ``mu`` lie in the numerical K ∪ −K (``generators``) at unit covariance, within rounding:
    d² ≤ (W eps)² (1 + |μ|²)."""
    distance = coord.two_cone_distance(mu, np.eye(len(mu)), generators)
    return bool(distance <= (len(mapping) * np.finfo(float).eps) ** 2 * (1 + mu @ mu))


def _boundary(arch, reached, end):
    """RMS(r) of a row on an edge of the null cone of the crossovers ``reached`` at ``arch``'s widths (p = 1: a wedge,
    whose edges are where the level binds): the atom f(beta) of its smallest (``end`` 0) or largest (1) cross-section
    slope over `coord.family_atoms`' grid."""
    ratios = np.asarray(_ratios(arch))
    atoms = coord.family_atoms(_family(arch, reached)).T
    mapping = _mix_coordinates(arch, np.ones(len(ratios)))[2]
    slopes = [(mapping.T @ f)[1] / (mapping.T @ f)[0] for f in atoms]
    return dict(zip(ratios, np.sqrt(atoms[int(np.argmax(slopes) if end else np.argmin(slopes))]))).__getitem__


# about the gate's per-test level (`coord.test_level` over a model's tests); at 4000 draws its check catches only a rate
# of about 7 times it (three of 4000 rejections pass): a gross failure, such as an uncertified rejection rule
REGISTERED_LEVEL = 1.15e-4


def _two_reaches():
    """Two tied reaches of one gap (power 2, gap 1/2) with different coefficients (1 and 1/2) and ratios (4 and 9)."""
    found = []
    for name, coefficient, ratio in (("a", Fraction(1), 4.0), ("b", Fraction(1, 2), 9.0)):
        claim = crossover.Crossover(name, "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    ratio, 2, None, (), True)
        found.append(crossover.Reach(claim, crossover.LOWERS, coefficient, tied=True))
    return tuple(found)


FAMILIES = {"tie": _mix_reaches(2), "cycle": _mix_reaches(5), "two reaches": _two_reaches()}
