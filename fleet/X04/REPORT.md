# F200-X04: size coincidences at trace

Master bbf02df, verified core built, Adam. `collide.py` traces 13 model families (zoo MLP ×2 objectives, GPT, GPT
with growing head size, tied GPT, GPT width × depth, Llama fixed kv, Llama fixed GQA ratio, CNN, two-width MLP,
pooled sequence MLP, LoRA, ViT, plus a concat model the engine refuses everywhere) at a generic base and at
coinciding bases: 151 traces, 12 refusals, 0 crashes. `compare.py` diffs each against its family's `generic` on every
rule exponent (multiplier, init std, lr, eps, wd, betas), factors, unresolved, stated names and warnings.
Raw tables: `results.json`. Reproduce: `python fleet/X04/collide.py all && python fleet/X04/compare.py`.

**Result: one exponent changes (finding 1). Every other table is identical**, including width = vocab,
vocab = 3·width (the packed qkv width), heads = head_dim, n_heads = n_kv_heads, batch = seq, width2 = 2·width,
width = in-channels, all sizes equal, and primes.

## Finding 1: one attention head changes the packed qkv weight's eps

```python
from tensor_engine import ADAM, CROSS_ENTROPY, derive_for, parameterize, trace
from tensor_engine.model_zoo.torch_models import GPT
import torch
for heads in (1, 2, 3):      # heads fixed, head size grows with width
    t = trace(lambda w: GPT(w, 1, 50, 20, w // heads), lambda m: (torch.randint(0, 50, (3, 10)),), (24, 48),
              {"idx": "BT"}, objective=CROSS_ENTROPY)
    print(heads, parameterize(derive_for(t.graph, ADAM), ADAM)["h.0.c_attn.weight"].eps)
# 1 n^(-5/4)     2 n^(-3/4)     3 n^(-3/4)
```

Same at base width 40. With one head the stated set also loses `eps-damped onset` and gains `eps below the trained
gradient` on that parameter. A fixed head count of 1 or 2 is the same scaling structure, so one of the two is wrong.

Cause (`reads_probe.py`):
- `frontend.py:9251` (`without_singletons`, called at 9269): a size-1 head axis is dropped, so the one-head graph has
  no head feature dim and routes q, k, v through `_singletons` / `_canonical` / `_inserted` reshapes.
- `index_maps.py:963` (`reads`): the certain reads of `h.0.c_attn.bias` are identical in both graphs, but the floor-1
  possible reads differ. One head: the q edge reads `must=None`, the v edge `some=True`, three distinct blocks.
  Two heads: all three edges read `must=∅, some=False`, which `Core.Reads.join` (`formal/TensorEngine/Core/Reads.lean:379`)
  absorbs into one flat block.
- `index_maps.py:973` (`_combined`): the certain reads are kept only where their parts hold the possible ones, so the
  collapsed two-head read comes out `unknown`; `solve.py:1569` (`unproven_edges`) then marks `c_attn.weight`
  unproven (`solve.py:8811`) and `size_eps` leaves its eps at the init gradient.

General fix: the floor-1 read transfer through contract / softmax / attend must give the same `must` / `some` with or
without a spectator feature axis (either the head-axis path under-certifies or the singleton reshapes over-certify:
the latter would be a soundness hole in the core's transfer, so decide it there, not in Python), and
`Core.Reads.combine` should keep certain per-part reads when the possible parts were absorbed into one block.
Not decided here which exponent is right.

## Not findings

- Stated names that move with sizes follow an order, not an equality (`probe.py`): `random backward independence`
  appears at batch ≥ d_in (6 no, 7 and 8 yes) and d_out ≥ width (23 no, 24 and 25 yes), the documented rank cap from
  the example's uses. `product scale coefficient` drops in some cases the same way. No exponent moves.
- Structural, not coincidental: GQA ratio 1 drops the copy-sum premises (no copies), a 1×1 patch drops `use
  positions`, d_out = 1 adds `unit loss gradient per entry` and `eps-damped onset`.
- Refusals at a dim of 1 (allowed, but two are false refusals with opaque messages): GPT head_dim = 1
  (`contraction requires 1 position axes`), Llama kv_heads = 1 (`repeat_interleave ... could not be replayed at other
  batch and position extents`), ViT with one token (`graph check: parameter 'pos' has shape (1, 24), but the graph
  stores (24,)`).
- `llama generic2` is refused because my sizes were invalid (10 heads, 3 kv heads); the concat model is refused at
  every size (`cat: ... is not a power law`), consistently.

## Limits

Adam only, default assumptions, depth base 1, no MoE / U-Net / ResNet. Cross-entropy with one class has an identically
zero gradient; the engine derives it under a stated premise and I did not check whether it should refuse.
