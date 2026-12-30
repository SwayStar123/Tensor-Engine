# Primitive-rule audit (attention, softmax, norms, MoE routing, embeddings, gated MLPs)

2026-12-30, read-only on origin/master `b7a039b1a9`. Nothing was run: every "engine returns" below is from reading
the code or the derivation goldens, so each reproducer still needs one sandbox run.

Count: soundness 0, wrong-coefficient 1 confirmed + 1 suspected, over-refusal 0, quality 1 suspected.
No exponent disagreement was found in the shipped goldens for the Llama-style, MoE and DeepSeek-replica rows checked.

## 1. LayerNorm reads a nonzero-mean input's full mean square as its centred mean square

Severity: wrong-coefficient (first-step constants; predicted output RMS too when eps is not negligible).
CONFIRMED-BY-READING.

Cause:
- `tensor_engine/primitives/norm.py:468` (`Norm.first_step`):
  `ms = CENTRED_MEAN_SQUARE.evaluate(ms=x.rms ** 2, n=n) if kind == "layer" else x.rms ** 2`
- `tensor_engine/defn/laws.py:220` (`_normalised`, the forward predict): the same expression.
- `claims/sums.py` `CENTRED_MEAN_SQUARE` gives `(1 - 1/n) ms` only when the off-diagonal products sum to zero. A
  common mean on every coordinate breaks that premise (the off-diagonal sum is n(n-1) mean^2).
- `x.rms` is the full RMS, mean included; `step_constants.pointwise_rule` records the mean separately as
  `Along(mean)`, mean = E f / RMS. `Norm.first_step` sees it and zeroes it on the output (`norm.py:484`,
  `Along(0.0) if kind == "layer" and x.along.mean`), but never removes it from `ms`.
- Nothing refuses: `_concentrates` only catches atoms, so relu -> LayerNorm refuses, while GELU / SiLU / sigmoid /
  softplus -> LayerNorm pass with `NORM_STATISTIC_AT_MEAN` stated.

Expected vs actual, independent entries with mean m * RMS:
- Theory: E mean_i (x_i - xbar)^2 = RMS^2 (1 - m^2)(1 - 1/n).
- Engine: RMS^2 (1 - 1/n). With eps negligible the backward mean square (proportional to 1/(ms + eps),
  `norm.py:511-528`) is low by (1 - m^2), so every parameter upstream of the LN gets a gradient law low by
  sqrt(1 - m^2) in RMS.

| Activation before LN | m^2 = (E f)^2 / E f^2 | engine's upstream gradient RMS / true |
|---|---|---|
| GELU | about 0.187 | 0.90 |
| SiLU | about 0.12 | 0.94 |
| sigmoid | about 0.85 | 0.39 |

Reach: any act -> LayerNorm with no zero-mean sum between them (BERT / RoBERTa MLM head: dense -> GELU -> LayerNorm
-> decoder; post-activation LN MLPs). Pre-norm transformer streams are not affected (the stream is zero-mean), which
is why `tests/step_constants_cases.py` (LN only on streams) does not see it.

Reproducer (call pattern from `tests/step_constants_cases.py`; the `Shape` arguments and `betas` name are a guess
from that helper, adjust to its signature):
```python
from tensor_engine import Graph, ADAM, MSE, derive_for, parameterize
from tensor_engine.graph import DENSE
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.step_constants import step_constants
g = Graph()
d_in, d, out = g.dim("in"), g.dim("d", width=1), g.dim("out")
h = g.act(g.linear(g.input("x", d_in, encoding=DENSE), d, "W1"), "gelu", name="a")   # also "sigmoid"
g.loss(g.linear(g.norm(h, "ln", gain=False, kind="layer"), out, "head"), MSE)
dv = derive_for(g, ADAM)
model = GraphModel(g, dv, parameterize(dv, ADAM), Shape({"in": 16, "d": 1024, "out": 4}, {"width": 1.0}, {}))
sc = step_constants(model, ADAM, betas=(0.9, 0.999), batch=64)
# compare W1's predicted gradient RMS / first-step gain with torch autograd on `model`
```
Expected: predicted W1 gradient RMS about 0.90x measured for GELU, 0.39x for sigmoid; `kind="rms"` agrees.

Fix (general): read the centred statistic from the fluctuations in both places,
`ms = rms^2 (1 - mean^2)(1 - 1/n)` when `x.along.mean` is derived; refuse or state when the mean is not derived and
the input is not structurally centred. Better: carry the mean in `laws.Law`, so `predict` and `first_step` share one
source.

Not already listed: todo's means-aware `pointwise_rule` series, the LN `Along(0.0)` -1/(N-1) correlation and "A mean
carried through a norm" (`roles._op_mean`, exponent side) are adjacent; none covers this `ms`. Nothing in
`results/HANDOFF.md`.

## 2. Muon router lr differs between `moe_block` and the DeepSeek replica for the same router structure

Severity: wrong-coefficient. SUSPECTED (read from goldens only; I did not trace the solver, and the replica's P_eff
declaration was not checked).

Goldens, top-k normalised route, k proportional to granularity g, N = e g rows, N < n:

| golden | W_router `mu` | printed lr |
|---|---|---|
| `moe / muon / default` | min(e^-1/2 n^-1/2, g^1/2 n^-1) | g^1/2 n^-1/2 |
| `replica_deepseek_v41_muon` (`enc.0.moe.body.router.weight`) | e^-1/2 n^-1 | max(e^-1/2 n^-1/2, g^1/2 n^-1) |

Both conversions use lr = mu sqrt(max(N, n)), so for N < n the two lrs are g^1/2 n^-1/2 and e^-1/2 n^-1/2: a factor
sqrt(N) apart. Under Adam the two agree (mu = lr = n^-1), and the expert rows (`w_gate`, `w_up`, `w_down`) agree
under both optimizers.

Theory: one token's router gradient is d x^T with d supported on the k selected rows. At rank P < N the polar factor
gives each selected logit lr sqrt(n / k), so maximal lr = sqrt(k / n) = g^1/2 n^-1/2 (the `moe` value, todo P0.10.2's
selected-row bound). At full rank it is between sqrt(k P / (N n)) and n^-1/2. e^-1/2 n^-1/2 = sqrt(k / (N n)) is below
every one of these: it is the whole-matrix RMS (e^-1/2 n^-1, correct as an RMS over mostly-zero rows) converted with
the full-rank factor sqrt(n). The replica's router would then move N^-1/2 less than maximal as experts grow.

The engine half-flags it: the replica row carries "its lr's branch depends on the build's sizes" and the
`maximality is not checked` mark. Adjacent todo lines: P0.10.2 "Router selected rows, open" (the bound unattained for
P > min(fan_in, N)) and "Router inits held on a work budget"; neither names this disagreement.

Reproducer: `python tools/behaviour_dump.py derivation --only moe` and `--only replica_deepseek_v41_muon`; compare
the two router rows, then derive `route.moe_block(router="sqrt_softplus", layers=2)` under Muon to find which
difference (router activation, layers, traced positions) flips the reading.

Fix: one rank reading for a routed matrix's orthogonalised step, used by both the `mu` row and the lr conversion.

## 3. A joint softmax sizes a top-k part by T, not by its real key count

Severity: quality (moment constants only; exponents unaffected). SUSPECTED.

Cause: `tensor_engine/primitives/keymask.py` `Visibility.keys` (topk without a block returns
`self.within.keys(T) if self.within is not None else T`, never `self.extent`) and `Visibility.mask`'s `"joint"`
branch (`np.concatenate([p.mask(T) for p in self.parts], axis=1)`, which drops the caller's `keys`).

When: a top-k part over compressed keys (T // r of them) whose selector is not itself keymasked (`within=None`),
joined with another part by `concat(along="positions")`. The part is laid out with T columns instead of T // r, so
the row-overlap moment is computed as if selections were drawn among T keys: the attention output's cross-position
correlation is understated by about r. Where `gram.table` is set, the einsum would raise a shape error instead.
DeepSeek's own layout (a `blocks` mask under the top-k) sets `within` and is not affected.

Reproducer (variant of `keymask.conformance_graph`): seq 8, block 2,
```python
near = g.keymask(g.contract(q, kv, over=hd, name="scores_near"), "near", "window", count=4)
selector = g.contract(qi, ki, over=di, name="index")          # over pooled keys, NOT keymasked
far = g.keymask(g.contract(q, kv_pooled, over=hd, name="scores_far"), "far", "topk", selector=selector, count=2)
probs = g.softmax(g.concat([near, far], (heads,), "scores", along="positions"), "probs", mask="none")
```
Compare the joint visibility's column count (expected 8 + 4, suspected 8 + 8) and the predicted attended rho against
execution.

Fix: carry each part's executed key extent in `Visibility`; the joint branch splits the passed `keys` by those
extents and checks the sum.

## Checked and found consistent

Re-derived from CLT / LLN / maximal update and compared with the goldens, Adam and Muon, mup gauge:
- Llama-style (`transformer`, `transformer_heads_qk_glu`, `deep_modern_tied_pos`, `deep_biases_posembed`,
  `post_norm`, `attn_plain`): embed 1 / 1 / n^-1 (Muon lr n^1/2); hidden n^-1/2 / n^-1 / n^-1; unembed n^-1 / n^-1 / 1
  (Muon lr n^-1/2); derived score scale n^-1 with growing head_dim (W_q / W_k eps n^-3/2), 1 with growing heads; LN
  gains lr 1, eps n^-1; q/k-norm gain shared across growing heads lr 1, eps n^-1/2; SwiGLU rows; tied unembedding
  (factor n^-1, both gradient paths n^-1); seq-axis eps seq^-1/2 n^-1.
- Depth against `docs/papers/completep.md` (Table 1 and app:213-222): residual L^-1, hidden Adam lr n^-1 with no L,
  eps L^-1 n^-1, embedding eps n^-1. Matches.
- GQA: the engine's n^-1 K/V init at fixed kv heads against GQA-muP's n^-1/2 is already recorded in
  `tests/references.py`; the feedback-coherence argument holds. Fixed repetition matches GQA-muP Table 1.
- MoE (`moe`, `moe_fixed_top`, `moe_unnormalized`, the replica's Adam MoE rows): expert init / lr / eps powers of
  experts and granularity, W_down init g^1/2 n^-1/2, router eps e^-1/2 g^-1 n^-1/2, exposure k/N in the schedule
  (clocks unchanged, eps gains (k/N)^-1/2).
- DeepSeek MLA rows: `wkv` (n -> fixed 16) init n^-1 is the readout-like choice; it makes `kv_norm`'s input shrink as
  n^-1/2, which is the eps-dominated crossover the rules print (about 46.6x width). Already emitted, and the replica
  is listed not ready in todo R1.
- Rule arithmetic read without fault: contract forward and both score-gradient bounds, softmax uniform init and
  derivative, attend mean-plus-noise and backward, expand's copy sum, RoPE, the norm rule language on both eps
  branches, invariance propagation (no false dead parameter), activation constants, the SDPA and
  `nn.MultiheadAttention` lowering.

Observations not counted:
- `moe_fixed_top` under Adam cuts embed / ln lr to max(g^-1/4, n^-1/2) because inits are held before the coupled
  constraint. An allocation with embed lr 1 exists (W_up / W_gate and W_down init n^-1/2, W_down lr g n^-1). Adjacent
  to todo O40 and already marked `joint_optimality_unchecked`.
- `moe` / `moe_unnormalized` W_down lr branch notes concern ff <= 1, outside the model's domain.

Not covered (needs a run or a solver trace): imposed 1/sqrt(d) scale with growing head_dim, cross-attention, growing
sliding window, sink softmax, embedding row exposure with growing vocab, tied unembedding with an imposed scale, a
Mixtral-style softmax router (the goldens' router is sigmoid), load-balancing loss gradient (the frontend refuses
configured routing), Kimi K3 replica rows, `mix.py`, `pool.py`, `feature_reduce.py`, `defn/counts.py`.
