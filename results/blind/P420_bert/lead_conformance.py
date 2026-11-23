"""Lead's cross-check of class B1 on the shipped path: validate.module_conformance along depth."""
import torch

from engine_case import AXES, example, freeze
from model import Model
from tensor_engine import ADAM, validate

torch.set_num_threads(2)
frozen = freeze()
checks = validate.module_conformance(Model, example, frozen["traced"], frozen["derivation"], frozen["rules"], ADAM,
                                     ratios={"depth": (2, 4, 8)}, seeds=12, device="cpu")
for axis, axis_checks in checks.items():
    print(axis)
    for check in axis_checks:
        print(" ", check)
    print("OFF:")
    for failure in validate.off(axis_checks, validate.SMALL_SIZES):
        print(" ", failure)
