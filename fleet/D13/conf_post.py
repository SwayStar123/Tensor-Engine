"""Conformance of the post-readout candidates: python conf_post.py <case>"""
import sys, warnings
import torch
from tensor_engine import ADAM, MSE, validate
from tensor_engine.assumptions import DataLaw
from tensor_engine.verification import summary
from harness import post, X
warnings.simplefilter("ignore")
CASES = {
 "tanh": lambda s, z: torch.tanh(z),
 "tanh_as_sigmoid": lambda s, z: 2 * torch.sigmoid(2 * z) - 1,
 "sigmoid_centred": lambda s, z: torch.sigmoid(z) - 0.5,
 "exp_minus_1": lambda s, z: torch.exp(z) - 1,
 "ste_round": lambda s, z: z + (torch.round(z) - z).detach(),
 "ste_sign": lambda s, z: z + (torch.sign(z) - z).detach(),
}
name = sys.argv[1]
v = validate.verify(post(CASES[name]), lambda m: (X,), {"x": "BF"}, ADAM, {"width": (64, 128)}, objective=MSE,
                    data_law=DataLaw(gaussian_target_rms=1.0), ratios=(1, 4, 16), pilot_seeds=2, max_seeds=8)
print(f"### {name} refused={v.refused!r}")
print(summary(v.rules))
