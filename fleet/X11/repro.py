"""F200-X11 repros: `python fleet/X11/repro.py [case]` from the repo root (verified core built). Each case is the
smallest model found whose own graph refutes the watched premise; FINDING cases print STATED."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch.nn.functional as F  # noqa: E402
from harness import ADAM, mlp, nn, run, torch  # noqa: E402


def const_init(self, width):
    nn.init.constant_(self.fc2.weight, 1.0 / width)


def big_init(self, width):
    nn.init.normal_(self.fc2.weight, std=1.0)


def centred(h):
    t = torch.tanh(h)
    return t - t.mean(-1, keepdim=True)


CASES = {       # name: (body, watched premises, extra init)
    # findings
    "F1_gelu_of_relu": (lambda s, h: s.fc2(F.gelu(torch.relu(h))), ["symmetric activation input"], None),
    "F2_relu_of_nonpositive": (lambda s, h: s.fc2(torch.relu(-(h * h))), ["relu change unmasked"], None),
    "F3_odd_cancel": (lambda s, h: s.fc2(torch.tanh(h) + torch.tanh(-h)), ["signed sum separation"], None),
    "F3b_sub_self": (lambda s, h: s.fc2(h - h), ["signed sum separation"], None),
    "F4_sum_of_centred": (lambda s, h: s.fc2(torch.tanh(h)) * centred(h).sum(-1, keepdim=True),
                          ["summed terms not anticorrelated"], None),
    "F5_offset_of_positive": (lambda s, h: s.fc2(torch.relu(h) + 1.0), ["orthogonal addends"], None),
    "F6_slice_of_padding": (lambda s, h: s.fc2(F.pad(torch.tanh(h), (0, h.shape[-1]))[..., h.shape[-1]:]),
                            ["representative selection"], None),
    "F7_constant_weight_on_relu": (lambda s, h: s.fc2(torch.relu(h)), ["undrawn init read as a draw"], const_init),
    # negatives: decided, refused or not stated
    "N1_sigmoid_minus_half": (lambda s, h: s.fc2(torch.sigmoid(h) - 0.5), ["offset mean not cancelled"], None),
    "N2_norm_of_vanishing": (lambda s, h: s.fc2(F.layer_norm(h / h.shape[-1] ** 2, h.shape[-1:], eps=1e-5)),
                             ["norm eps negligible"], None),
    "N3_norm_of_zero_rows": (lambda s, h: s.fc2(torch.tanh(h)) + F.layer_norm(torch.relu(-torch.relu(h)),
                                                                             h.shape[-1:], eps=0.0),
                             ["nonzero norm rows"], None),
    "N4_softmax_of_growing_scores": (lambda s, h: torch.softmax(s.fc2(h), -1), ["spread feature softmax"], big_init),
}


def case(name):
    body, watch, extra = CASES[name]
    model = mlp(body, extra)
    model.__name__ = name
    run(model, ADAM, watch=watch)


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(case, names))
