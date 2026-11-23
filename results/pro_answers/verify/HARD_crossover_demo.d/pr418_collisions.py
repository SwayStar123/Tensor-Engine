"""PR #418's token-collision law (`effective_positions.collisions`) at the demo shape on the recounted unigram table:
what the PR's engine path would declare for a token-input read, against the executed counts (fans.py)."""
import sys

import numpy as np

sys.path.insert(0, "/tmp/ref/pr418")
from tensor_engine import effective_positions as ep

tokens = np.load("/tmp/ref/data/tokens7.npy", mmap_mode="r")
p = np.bincount(np.asarray(tokens), minlength=50304) / len(tokens)
for batch, seq in ((256, 1024), (8, 128)):
    law = ep.collisions(batch, seq, tokens=p)
    low, high = law.bracket
    print(f"B {batch} S {seq}: P_eff {law.value:.1f} (approximate {law.approximate}), bracket on P_eff "
          f"[{1 / high:.1f}, {1 / low:.1f}], h {np.pi * law.value / 2 - 1:.0f}")
    print("  stated:", "; ".join(s.name for s in law.stated))
