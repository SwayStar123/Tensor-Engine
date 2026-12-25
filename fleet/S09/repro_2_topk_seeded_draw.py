"""F200-S09 finding 2: a top-k mask's init moments are read off one seeded selection, not its expectation.
Run from the repo root."""
import warnings

warnings.simplefilter("ignore")
from tensor_engine.primitives.attend import attend_out
from tensor_engine.primitives.keymask import Visibility

mask = Visibility("topk", count=2)
print("attending counts of the 8 keys:", mask.mask(8).sum(0).tolist(), "| expected under balanced exposure: 2 each")
rms, cosine = attend_out(8, 8, 0.0, 1.0, 0.0, mask)
# zero scores, each row uniform on 2 of 8 keys drawn independently: E p_t.p_t = 1/2, E p_t.p_u = 8 (1/4)^2 (1/2)^2 = 1/8
print(f"got:      output RMS {rms:.6f}, mean cosine across queries {cosine:.6f}")
print(f"expected: output RMS {0.5 ** 0.5:.6f}, mean cosine across queries {0.25:.6f}")
