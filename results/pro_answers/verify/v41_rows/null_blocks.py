"""Which blocks the derivation knows to be exactly zero for the V4.1 pre gates: `onset.block_null` and, per block of
`onset._blocks` (the last entry repeats for every later block), the invariant parameters at that block's copies, as
`onset.cancelled` computes them."""
from experiments.release_models import release
from tensor_engine import onset

r = release("deepseek_v41", cpu=True)
g = r.derivation.graph
zero = onset.zero_init_params(r.derivation)
null = onset.block_null(g, zero)
pzero = dict.fromkeys(g.params, False) | dict.fromkeys(onset.zero_params(g, zero), True)
blocks = onset._blocks(g, pzero)
per_block = [onset.invariant_params(g, {t: c for t, c in copies.items() if not zeros[t]}, zero)
             for zeros, copies in blocks]
print("blocks until the starts repeat:", len(blocks))
for name in sorted(g.params):
    if ".hc." in name and ("pre" in name or "fn" in name):
        print(name, "block_null" if name in null else "-", "null at blocks",
              [i for i, s in enumerate(per_block) if name in s], "(last index: every later block)")
