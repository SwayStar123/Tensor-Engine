"""Shared checks and known confirmations for the under-statement hunts."""
import random

from experiments.fuzz import controls, understate
from experiments.fuzz.graphs import OPTIMIZERS, build
from experiments.fuzz.ops import random_ops_recipe

# Confirmations on master keyed by tensor or parameter, with their mechanisms (findings 2026-11-16).
MECHANISMS = {
    "weight along copies": controls.weight_along_copies,       # finding 1; the copy_axis_gradient control
    "weight over copies": controls.weight_over_copies,         # finding 4: the sign step's fan-in dilution
    "copies read alike": controls.copies_read_alike,           # finding 2: expand's backward read CLT
}


def known(seed: int, mechanism: str, *entries) -> dict:
    """{(seed, quantity, name, step, optimizer, axis): mechanism} of (quantity, name, step) entries, adam, width."""
    return {(seed, *entry, "adam", "width"): mechanism for entry in entries}


ALONG, OVER, _ = MECHANISMS        # copies read alike: no live entry (seed 35 W3 fixed by 82ffe0997)
KNOWN_FAST = known(175, ALONG, ("delta", "W11", 1), ("delta", "W11", 3), ("delta", "sum12", 1), ("delta", "sum12", 3),
                   ("param", "W11", 1), ("damped", "W11", 1), ("delta", "W_out15", 1), ("delta", "W_out15", 3))
KNOWN_OPS = {
    **known(2, OVER, ("delta", "W5", 1), ("delta", "sum6", 1)),
    **known(27, ALONG, ("delta", "W7", 1), ("delta", "W7", 3), ("delta", "reshape11", 1), ("delta", "reshape11", 3),
            ("param", "W7", 1), ("damped", "W7", 1)),
    **known(28, ALONG, ("param", "W7", 1), ("damped", "W7", 1)),
    # step 3's copies17 / ln16 changes confirm too since #484 (upper bounds no longer read as attained)
    **known(32, ALONG, ("delta", "copies17", 1), ("delta", "ln16", 1), ("param", "W11", 1), ("damped", "W11", 1),
            ("delta", "copies17", 3), ("delta", "ln16", 3)),
}

# Find witness seeds with `python -m experiments.fuzz.controls --plant NAME --seeds lo:hi --out DIR`.
PLANT_SEEDS = {"copy_axis_clt": 64, "broadcast_bias": 1028, "fixed_norm_of_copies": 2575, "data_mean_clt": 386}


def hunted_records(out, seeds, generator, plant=None, workers=1):
    understate.hunt(seeds, out, generators=(generator,), optimizers=(OPTIMIZERS["adam"],), budget=0, plant=plant,
                    workers=workers)
    return [understate.read_lines(out / f) for f in (understate.SEEDS_FILE, understate.CONFIRMS_FILE)]


def standing(confirmed: set, known: dict) -> tuple[set, set]:
    """(new, gone): the confirmations a known list lacks, and its entries no longer confirmed."""
    return confirmed - known.keys(), known.keys() - confirmed


def check_planted_control(name, tmp_path):
    seed, control = PLANT_SEEDS[name], next(c for c in controls.CONTROLS if c.name == name)
    recipe = random_ops_recipe(random.Random(seed))
    assert controls.changed(name, recipe, OPTIMIZERS["adam"])
    master = hunted_records(tmp_path / "master", (seed,), "ops")
    assert not (refused := [run["message"] for r in master[0] for run in r["runs"] if "status" in run]), refused
    found = controls.detected(hunted_records(tmp_path / "planted", (seed,), "ops", plant=name), master)
    assert found and all(n in control.pattern(build(recipe)) for _, _, n, *_ in found), found
