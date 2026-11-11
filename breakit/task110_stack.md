# Break-it report for the Task 110 stack, top #169 at `d7f2738f5065ce2751c50ff756f52b36742e0c5`

I found counterexamples in four families. In two of them (desiderata and SGD peak), a statement the stack drops rests on a false premise and the measured coefficients really are wrong. I re-ran every counterexample below myself through `GraphModel`/`EngineOptimizer` and checked it against #155's head (`6d224d1`). Nothing was pushed or modified; scripts are in `/tmp/claude-0/-home-user-Tensor-Engine/0d51601f-d30e-533d-b049-141d2f8ba782/scratchpad/`.

| Family | Verdict |
|---|---|
| non-lazy tensors (153) | **BROKEN** |
| nondegenerate reads (154) | **BROKEN** (same reproducer) |
| sgd sized by its largest gradient (32) | **BROKEN** |
| gradient-linear lr at the training gradient (21) | **BROKEN** (agent's result; I did not re-run it) |
| vanishing Z-dot (169) | **BROKEN** as a record; no coefficient is wrong |
| unsplit router update (2, FAILED) | **BROKEN** claim; the gap also exists on #155's head |
| adam eps above noise (4, replaced) | **BROKEN** narrowly; the gap also exists on #155's head |
| route crossing, expert contrast, spread routing | SURVIVED |
| crossed-fan inits, concat input-proportional | SURVIVED |
| rank-one gradient (2, replaced) | SURVIVED |
| norm-eps check (30 checked), checked accounting | SURVIVED |
| per-layer buffers, grown response, gradient-cut | SURVIVED (one buffer hole on both heads) |

## Non-lazy tensors and nondegenerate reads — BROKEN

The model is a key bias under a softmax, with values taken from the keys. The bias adds the same amount to every key's score, and softmax ignores a shift that is equal across keys. So `b_k`'s update moves `scores` by Θ(1) but moves `probs` by exactly 0.

```python
g = Graph(); vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
q = g.linear(a, (heads, head_dim), "W_q")
k = g.bias(g.linear(a, (heads, head_dim), "W_k"), "b_k", zero_init=False)
g.freeze("embed", "W_q", "W_k")
scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
o = g.reshape(g.attend(g.softmax(scores, "probs"), k, "attn"), (d,), "merge")
g.loss(g.linear(o, vocab, "unembed"))
```

**Derivation (ADAM; SGD and MUON give the same):**
- `probs fwd=1 delta=1 att=1`
- `read probs softmax scores enf True regime None scale 1 att 1`
- `factors {'scores': n^-1}`
- `decided: [('non-lazy tensors','derived'), ('nondegenerate reads','derived'), ...]`, with no desideratum in `d.stated` and `d.issues == []`.
- #155's head gives the same exponents and states both assumptions.

**Measured** (30 steps at lr 1e-2, widths ×1/2/4/8, 3 seeds, re-run by me):
- ADAM, key-centred score RMS: 1.010, 0.651, 0.459, 0.323 (slope −0.543).
- ADAM, relative change of `probs`: 1.53e-7, 1.45e-7, 1.43e-7, 1.40e-7.
- SGD: centred scores 1.027 → 0.329 (slope −0.543); relative `probs` change 1.29–1.56e-7.

**Why both are false:**
- `probs` only changes at float32 rounding level, so it is lazy.
- The softmax read only looks nondegenerate because of the score change, and that change is all shift. The logits the softmax actually sees stay at n^-1/2, so attention goes uniform as width grows, and the solver accepted the 1/n score factor on that read.
- No statement the engine keeps covers it: `correlated operands do not cancel` is recorded only at `attn`.

## SGD sized by its largest gradient — BROKEN

```python
g = Graph(); v, n, k = g.dim("vocab"), g.dim("d_model", width=1), g.dim("k")
h = g.linear(g.input("tokens", v), n, "embed")
z = g.offset(g.linear(g.norm(h, "ln"), k, "W_r"), "off", value=1.0)
g.loss(g.linear(g.norm(z, "ln_r", kind="layer"), v, "unembed"))
d = derive_for(g, SGD)
```

**Derivation:** `decided [('sgd sized by its largest gradient','derived')]`, `W_r stated ['norm eps dominance','update-input alignment']`, `W_r grad 1`. #155's head stated `sgd sized by its largest gradient` on W_r.

**Why it is false:** the LayerNorm's centring removes the offset exactly. At init the norm therefore sees `z` at n^-1/2, not Θ(1), and amplifies the gradient by n^1/2.

**Measured**, my re-run (`conformance`, init scale, width ×1–8, 4 seeds, step 1):

| Row | Engine | Measured |
|---|---|---|
| grad W_r | +0.00 | +0.47 (se 0.065) |
| delta W_r | +0.00 | +0.27 (se 0.081) |
| delta embed | +0.00 | +0.30 (se 0.097) |

The agent's run (6 seeds, ×1–16) gave delta W_r +0.39 and delta embed +0.44 at step 1, and +0.27 / +0.32 at step 3. The update overshoots and grows with width.

**Controls:**
- Without the offset, `SGD_PEAK` is stated and the steps are flat (−0.11).
- With an RMS norm instead of a LayerNorm, the engine is right (−0.01).

**Mitigation, and why it isn't enough:** `LayerNorm uncorrelated coordinates` is in `d.stated` and covers the root cause. But it is attached only to `ln_r`'s rule, so W_r's rule now claims DERIVED. Under `GradientScale.INIT` the same graph records `step sized at the init gradient` DERIVED, with the same overshoot.

## Gradient-linear lr at the training gradient — BROKEN

The agent's measurement only; I did not re-run it.
- **Graph:** the same offset and gainless LayerNorm, then sigmoid, then a mix with a width^½ dim, then `W_out`.
- **What the engine reports:** BOUNDED, with a NotMaximal saying W_r's step is "below its derived update by 1/n^(1/4)".
- **What is true:** the init gradient is amplified by n^1/2, so the step is *above* its derived update.
- **Measured:** delta W_r +0.23 (se 0.051), delta embed +0.26, against engine 0.
- **Control:** without the offset it is flat.

## Vanishing Z-dot — BROKEN as an assumption record; no coefficient deviates

In this graph, `B` reads the stream-start tensor `s` after its block has written `W·Q(..)` into it (B uses `shared="W"`, transposed). `Graph.upstream_ops` stops at the `stream` op, so it never sees use `A`.

**Derivation:**
- `use B: param=W transpose=True statedZ=False decided=['W: independent of its input at init'] fwd=1 factor=n^-1`
- `VANISHING_Z_DOT in d.stated: False`

**Same graph, `B` reading `r` (the last residual) instead of `s`:** it executes identically, bit for bit, yet there the guard states it (`statedZ=True`).

**Measured** RMS(B) at width 64/128/256/512:

| Case | Values | Slope | Engine |
|---|---|---|---|
| tied (B reads W) | 4.859 / 4.506 / 3.497 / 2.681 | −0.286 | 0 |
| control (own weight U) | 3.150 / 2.099 / 1.333 / 0.998 | −0.553 | −0.5 |

So W really does depend on its input. The engine's exponent (0) still bounds the measured slope, and it is identical on #155's head. A second pattern hits the same guard: two streams whose blocks overlap, one writing into the other (`crossed3.py`).

## Unsplit router update — BROKEN claim, gap also on #155's head

The claim is that the engine "otherwise refuses NotDerived". On unmodified `moe_block` (router trainable, experts growing, MUON) at the default TRAINING gradient scale, it does not:
- `decided []`, stated only `["router's own maximality"]`, `issues []`, `routed exp 1`, `W_router lr t^(1/2)`.
- Measured routed change (my re-run, 8 seeds): 2.945e-4, 4.217e-4, 5.672e-4, slope +0.474 (se 0.041), against a 0.32 ceiling.
- At `gradient_scale="init"` it does refuse, recorded as `unsplit router update: failed`.

Putting an identity activation on the values switches off `member_values` and bypasses the init-scale refusal as well (agent: slope 0.435 ± 0.020). #155's head states nothing in either variant, so the stack did not open this gap.

## Adam eps above noise — BROKEN narrowly, gap also on #155's head

- **Accounting is fine:** all 4 instances still state `exact zero products`, on `mid.up`.
- **Counterexample:** with `Chain(Elementwise(), "adam", gradient_coupled_l2=True)`, a parameter whose loss gradient is exactly 0 still takes a full sign step at step 1. The weight-decay term λW drives it: rms ΔW = lr at every width.
- **What the engine says:** `exact zero products` claims "0/(0+eps) = 0", and onset puts the first update at step 2.
- The old `adam_eps_above_noise` text did not cover this either.

## Survived

- **Route crossing and expert contrast:**
  - Only the upper side of `route_flip` is ever read.
  - Measured with an unheld k=1 route, flips at a Θ(1) rate.
  - Caveat: `conformance` always measures with the selection held, so this rests on reading the derivation rather than on a gate.
- **Spread routing:**
  - Every signed path tried leaves the floor at None (scale −1, norm with bias, gain, learned bias), so the statement stays.
  - Hot, unnormalised and sigmoid routers gate clean.
- **Crossed-fan inits:** all 16 are the MoE `W_router`. On the joint ray, forward is −0.51 / −0.48 against the engine's −0.50, and the update stays below its derived scale.
- **Concat input-proportional:** structurally the guard can only over-read. Zero-init, random-init and mixed SGD/Adam heads show no row above the engine at steps 1 and 6.
- **Rank-one gradient:** both instances (rank cases, muon and shampoo) now state `rank reading`, which is more accurate there. The positional-embedding and broadcast attacks were caught.
- **Norm-eps check:**
  - All 30 confirmations are moe ×15, moe_unnormalized ×5, readout_stack ×5 and readout_stack_final_norm ×5.
  - Widths beyond the base are carried by `_eps_crossovers`, which matched measurement (slope −1).
  - A LayerNorm on a mean-dominated input does let eps dominate at about 256× with no crossover. That is covered by the stated `LayerNorm uncorrelated coordinates`.
- **Checked accounting:** zero observations, NaN, refuted, partial, unmeasured, exceptions, foreign runs and edited verdicts all fail to count as checked.
- **Gradient-cut:** an autograd differential check found exactly-zero gradients wherever a parameter was declared cut, across stop-gradient, keymask, `zero` and depth-tied cases.
- **Grown response:** the near-identity row is enforced by the solver; steeper branch scales raise instead of passing. Depth growth flattens out by L=64.
- **Per-layer buffers:** no measurement came out above the bound.
  - Separate hole on both heads, not caused by #169: a buffer correlated with its block's own weight draw.
  - The engine derives a CLT sum and states nothing about independence.
  - Measured 1.205, 2.111, 3.314, 5.689 at depth 4–256 (slope +0.37, rising toward +0.5), against engine 0.

## Accounting

The totals reconcile, with three caveats.

Raw reach lines, before (`6d224d1`) and after (`d7f2738`):

```
before: - models: 195 - assumptions: 7382 - stated: 7382 - referenced: 0 - unmeasured: 0 - refuted: 0 - checked: 0 - irreducible: 0 - derived: 0 - bounded: 0 - failed: 0 - unchecked: 7382 - mean per model: 37.86
after:  - models: 195 - assumptions: 6972 - stated: 6822 - referenced: 0 - unmeasured: 120 - partial: 0 - refuted: 0 - checked: 30 - irreducible: 0 - derived: 628 - bounded: 57 - failed: 28 - unchecked: 6944 - mean per model: 35.75
```

Diffing the per-model JSON:
- **No longer stated: 597 in total.**
  - vanishing Z-dot 169, nondegenerate reads 154, non-lazy tensors 153
  - sgd sized by its largest gradient 32, expert contrast 22, route crossing 22
  - gradient-linear lr 21, crossed-fan 16
  - adam_eps_above_noise 4, **unsplit router update 2**, rank_one_gradient 2
- **Newly stated: 187.** `norm eps dominance beyond the sample` 150, `attained change not cancelled` 30, `step sized at the init gradient` 4, `undrawn init read as a draw` 2, `contracted concat axis` 1.
- **The arithmetic closes:** 7382 − 597 + 187 − 30 checked + 2 unstated failures = 6944.

**Is every drop under a listed guard?** Yes:
- 584 of the 597 drops have a DERIVED or BOUNDED record of the same name.
- 5 SGD-peak drops (the init_grads cases) sit under `step sized at the init gradient` DERIVED instead.
- The 4 adam-eps drops still state `exact zero products`, and the 2 rank-one drops still state `rank reading`.
- The 2 unsplit-router drops are recorded FAILED and counted unchecked.

**Caveats:**
1. Your list leaves out `unsplit router update` (2). It is a FAILED refusal, correctly counted unchecked, and it is what brings the total from 595 to 597.
2. "derived 628" overstates what was removed. It includes 65 `grown response unchecked` records on models that never stated it, 11 vanishing Z-dot records on models that still state it (6 corpus models plus `deep_modern_tied_pos` ×5), and 4 `step sized at the init gradient` records on models that also state it. None of these changes the unchecked count.
3. "Checked" is exactly the 30 confirmed runs (`norm eps dominance` × 30). The other 120 models with that assumption are unmeasured and still count as unchecked.