import traceback

import torch
import torch.nn as nn

from tensor_engine import trace

FORMS = {
    "(1 + scale)[..., None, None]": lambda h, s, b: h * (1 + s)[:, :, None, None] + b[:, :, None, None],
    "h + h * scale + shift": lambda h, s, b: h + h * s[:, :, None, None] + b[:, :, None, None],
    "h * scale + shift (no 1+)": lambda h, s, b: h * s[:, :, None, None] + b[:, :, None, None],
    "h * (1 + scale) only": lambda h, s, b: h * (1 + s[:, :, None, None]),
    "h + shift only": lambda h, s, b: h + b[:, :, None, None],
}


class FiLM(nn.Module):
    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.conv = nn.Conv2d(3, width, 3, padding=1)
        self.emb = nn.Linear(4, 2 * width)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x, cond):
        scale, shift = self.emb(cond).chunk(2, dim=1)
        return self.out(FORMS[self.form](self.conv(x), scale, shift))


for form in FORMS:
    print("=====", form, flush=True)
    try:
        trace(lambda width: FiLM(width, form), lambda m: (torch.randn(2, 3, 4, 4), torch.randn(2, 4)), (8, 16),
              {"x": "BCHW", "cond": "BF"})
        print("TRACED", flush=True)
    except Exception as error:
        traceback.print_exc(limit=0)
