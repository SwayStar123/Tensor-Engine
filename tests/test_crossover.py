"""experiments/crossover.py: the predicted curve of known Grams, and the term split of a real run summing to the
recorded change."""
from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

import experiments.coord_check_axes as c
import experiments.crossover as x
import experiments.hdit_diffusion as hd
from tests.test_coord_check_axes import unique_images


def gram(merge, split):
    """Grams from {term: mean square} with orthogonal terms."""
    return {layer: {f"{a}.{b}": (terms[a] if a == b else 0.0) for a in terms for b in terms}
            for layer, terms in (("merge", merge), ("split", split))}


def test_flat_terms_predict_a_flat_curve_and_decaying_terms_their_exponent():
    flat = {"gram": gram({"F": 1.0, "C": 0.0}, {"Sc": 1.0, "Sa": 0.0, "Sb": 0.0})}
    decaying = {"gram": gram({"F": 0.0, "C": 1.0}, {"Sc": 0.0, "Sa": 1.0, "Sb": 0.0})}
    ratios = (1, 2, 4, 8)
    for layer in x.TERMS:
        assert x.prediction([flat], ratios)[layer][1] == pytest.approx([0.0] * 3, abs=1e-12)
        assert x.prediction([decaying], ratios)[layer][2] == pytest.approx(-0.5)


def test_equal_flat_and_decaying_terms_cross_over_toward_flat():
    mixed = {"gram": gram({"F": 1.0, "C": 1.0}, {"Sc": 1.0, "Sa": 1.0, "Sb": 0.0})}
    slopes = x.prediction([mixed], (1, 2, 4, 8, 16, 32))["merge"][1]
    assert slopes[0] == pytest.approx(0.5 * np.log2(1.5 / 2.0))
    assert all(-0.5 < a < b < 0 for a, b in zip(slopes, slopes[1:]))


@pytest.mark.slow
def test_terms_sum_to_the_recorded_change_of_merge_and_split():
    torch.set_num_threads(2)
    engine = hd.hdit_engine()
    images = hd.split_images(unique_images(300), unique_images(40), val_images=25, test_images=20)
    options = dict(steps=2, lr=c.LR, batch=2, probe_batch=c.PROBE_BATCH)
    record = c.run_one(images, engine, "engine", ("width_outer",), 1, 0, **options)     # the engine refuses ratio 2
    run = x.decompose(images, engine, 1, 0, steps=2, lr=c.LR, batch=2)
    for layer, module in x.MODULES.items():
        assert x.rms(sum(run["terms"][layer].values())) == pytest.approx(record["delta"][module], rel=1e-6)
        assert x.rms(run["init"][layer]) == pytest.approx(record["init_rms"][module], rel=1e-6)
    assert run["losses"] == record["losses"]


def test_every_command_needs_a_data_folder(monkeypatch, capsys):
    monkeypatch.setattr(x, "load_cifar", lambda *args: pytest.fail("images were loaded without a data folder"))
    for command in ("predict", "compare", "terms"):
        monkeypatch.setattr(sys, "argv", ["crossover", command, "--out", "o"])
        with pytest.raises(SystemExit):
            x.main()
        assert "--data" in capsys.readouterr().err
