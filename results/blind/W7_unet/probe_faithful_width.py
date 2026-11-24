import torch
import torch.nn.functional as F

import model_faithful
from model_faithful import BATCH, CHANNELS, IMAGE, STEPS, Model
from tensor_engine import ADAM, derive_for, parameterize, trace


def forward(self, x, emb):       # the FiLM chunk taken before the unsqueeze (repro_chunk_layout.py)
    h = self.conv1(F.silu(self.norm1(x)))
    scale, shift = self.emb(F.silu(emb)).chunk(2, dim=1)
    h = self.norm2(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
    return self.skip(x) + self.conv2(F.silu(h))


model_faithful.ResBlock.forward = forward
traced = trace(lambda width: Model(width=width, depth=1),
               lambda model: (torch.randn(BATCH, CHANNELS, IMAGE, IMAGE), torch.randint(0, STEPS, (BATCH,))),
               None, {"x": "BCHW", "timesteps": "B"}, axes={"width": (32, 64)})
print("TRACED", flush=True)
derivation = derive_for(traced.graph, ADAM)
parameterize(derivation, ADAM)
print("PARAMETERIZED")
