"""The 2^(4-1) cells (PREREG §2-§4): factor levels, the model each cell executes and its AdamW groups at h.

h = log2 of the W-coordinate peak lr of a fan-in-128 matrix. Per stepped group g, with a_U the unit base gain at its
first use and a_F the cell executor's forward multiplier there:
    lr = 2^h r_g / a_F,   eps = a_F eps_W,   decay = kappa_D 0.1 2^h / lr   (shrink 1 - kappa_D 0.1 2^h w_t),
    R: r_g = 1 (M) or a_U sqrt(128) (U);  E: eps_W = 1e-8 (M) or 1e-8 / a_U (U);  D: kappa_D = 1 (M) or sqrt(128) (U).
F: M = the muP-gauge `GraphModel` at the trace's base std, U = `GraphModel(unit=True, seq_len=32)` (`unit_arm`).
"""
import functools
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "structural_unit_gauge"))
import common  # noqa: E402
import unit_arm  # noqa: E402

FACTORS = "FRED"
CELLS = ("MMMM", "UUUU", "UUMM", "MMUU", "UMUM", "MUMU", "UMMU", "MUUM")    # I = FRED
BASE_FAN_IN = 128
ROOT = math.sqrt(BASE_FAN_IN)
EPS, WD = unit_arm.BASE_EPS, common.WD
# controls: name -> (the variant it trains, lr multiplier with decay held, so the shrink follows the lr)
PLANTS = {"dense_plant": ("dense", 2 ** 0.375)}


def level(cell, factor):
    return cell[FACTORS.index(factor)]


@functools.lru_cache(maxsize=None)
def unit_gains(variant):
    """Engine name -> a_U: the unit base gain at the parameter's first use (the unit model's multiplier there; every
    rule multiplier is 1 at the base shape)."""
    model = unit_arm.graph_model(variant, 0)
    return {name: model.multiplier(name) for name in model.first_use if name in model.rules}


def model(cell, variant, seed):
    return unit_arm.graph_model(variant, seed, "unit" if level(cell, "F") == "U" else "mup")


def groups(cell, net, variant, h, plant=1.0):
    """`unit_arm.groups` (betas, names, one group per stored copy) with the cell's lr / eps / decay at h; ``plant``
    multiplies every lr with the decay computed before it."""
    gains = unit_gains(variant)
    kappa = ROOT if level(cell, "D") == "U" else 1.0
    out = unit_arm.groups(net, 1.0)
    for g in out:
        name = g["name"].rsplit("__", 1)[0]
        a_u, a_f = gains[name], net.multiplier(name)
        r = a_u * ROOT if level(cell, "R") == "U" else 1.0
        eps_w = EPS / a_u if level(cell, "E") == "U" else EPS
        lr = 2.0 ** h * r / a_f
        g.update(lr=lr * plant, eps=a_f * eps_w, weight_decay=kappa * WD * 2.0 ** h / lr)
    return out
