# Audit: mix / pool / feature_reduce / counts, attention, lookup, MoE and Kimi K3 scenarios

Read-only audit of origin/master `b7a039b1a9` (2026-12-30). Nothing was run: every "actual" is a code trace or a
golden line, so each reproducer still needs one sandbox run. Items already in `docs/todo.md` or `results/HANDOFF.md`
were skipped (listed at the end).

Count: soundness 1, wrong-coefficient 2, over-refusal 1, quality 6 (4 of the 10 are SUSPECTED).

## 1. A traced pair-values `mix` records `keys = 1` however the key axis grows

- **Severity:** wrong-coefficient. CONFIRMED-BY-READING.
- **Cause:** `tensor_engine/primitives/mix.py:499`, `keys = builder.g.counts.seq if pairs else None`. The frontend
  builds a bare `Graph()` (`frontend.py:4934`), so `counts.seq` is `ONE` and nothing sets it. The scores feeding the
  mix take their key count from the traced sizes (`frontend.py:9406`, `keys=self.factor(*key_sizes)`). The same key
  axis is `seq^1` on the contract and `1` on the mix.
- **Readers:** `SUMMED = Sum(REST, Attr("keys"))` (`mix.py:138`), the count of the weights' `COEFFICIENT_GRADIENT`
  (`mix.py:214-218`) and of `copy_backward` (`mix.py:303`); the defn's key label (`mix.py:399`).
- **Expected:** `dw[q,h] = s Σ_k Σ_r g[q,k,r] x[q,k,h,r]` sums over the Tk keys: `grad + seq + x` in training
  (aligned), `grad + seq/2 + x` at init. The Graph-builder path does this (`tests/test_streammix.py:1062-1065`, only
  with `Graph(seq=Mono.of(seq=1))`).
- **Actual:** count 1: the gradient of the weights and of every parameter behind them is under-read by `seq^1`
  (training) or `seq^(1/2)` (init). Forward and delta do not read `keys`. The effect on ε / SGD lr was not traced
  through the solver.
- **Reproducer** (shape of `experiments/models/deepseek.py:186-189`):

```python
import torch, torch.nn as nn, torch.nn.functional as F
from tensor_engine import trace, derive_for, ADAM
from tensor_engine.primitives.mix import mix, SUMMED
from tensor_engine.rulelang.semantics import quantity

class Indexer(nn.Module):
    def __init__(self, width, seq):
        super().__init__()
        self.seq, self.H, self.hd = seq, 4, 8
        self.emb = nn.Embedding(64, width)
        self.wq = nn.Linear(width, 4 * 8, bias=False)
        self.wk = nn.Linear(width, 8, bias=False)
        self.ww = nn.Linear(width, 4, bias=False)
        self.wv = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 64)
    def forward(self, idx):
        x = F.rms_norm(self.emb(idx), (self.emb.embedding_dim,))
        B, T = idx.shape
        q = self.wq(x).view(B, T, self.H, self.hd).transpose(1, 2)
        k = self.wk(x)
        scores = (q @ k[:, None].transpose(-1, -2)).relu()                    # (B, H, T, T)
        index = mix(self.ww(x)[:, :, None, :], scores.permute(0, 2, 3, 1))    # (B, T, T)
        return self.head(index.softmax(-1) @ self.wv(x))

traced = trace(Indexer, lambda m: (torch.randint(0, 64, (2, m.seq)),), widths=None,
               axes={"width": (32, 64), "seq": (3, 12)}, layouts={"idx": "BT"})
g = traced.graph
m = next(o for o in g.ops if o.kind == "mix")
c = next(o for o in g.ops if o.kind == "contract")
print(c.attrs["keys"], m.attrs["keys"], quantity(SUMMED, m))   # expected seq, seq, seq; traced code gives seq, 1, 1
```

  Then compare `ww`'s grad exponent from `derive_for(g, ADAM)` with the Graph-API build using `keys=g.counts.seq`.
- **Fix:** in `Mix.trace` take the count from the traced pair axis as the contract does (or inherit the values'
  visible pair counts, so masked scores carry their visible count), and check a mix's `keys` against its pair values'.

## 2. Traced causal attention over a longer key memory records the key extent as the visible-key count

- **Severity:** wrong-coefficient (rectangular causal attention only). CONFIRMED-BY-READING.
- **Cause:** `frontend.py:9525` (`sdpa`), `frontend.py:7184` (`multihead_attention`) and `frontend.py:6966` (written-out
  causal `masked_fill`) pass `keys=self.factor(*key_sizes)`; `frontend.py:6985-7002` forwards it to `g.contract` and
  `g.softmax(mask="causal", keys=keys)`. `primitives/softmax.py:311` applies the causal cap `min(keys, queries)` only
  when `keys is None`, so the explicit extent bypasses it. `attention_mask` (`frontend.py:7013-7049`) derives
  `attending` from the executed visibility but has no row-count counterpart.
- **Expected:** torch's `is_causal` on (Q, K) is `tril`: query t sees min(t+1, K) keys. With Q < K the longest row
  has Q keys; growing `key` changes nothing. `keys == Mono.of(query=1)`, probs `query^-1`.
- **Actual:** `keys == Mono.of(key=1)` on contract, softmax and attend, probs `key^-1`; the softmax derivative, the
  attend average and the query-side gradient sum (`CONTRACT_BACKWARD_KEYS`) scale along the wrong axis. Under default
  assumptions the parameter rows carry no key power, so the damage is forward / gradient exponents (a conformance
  miss along `key`); under `value_independence` β > 0 or `init_grads` it reaches σ and lr (compare the
  `seq^(±1/4)` rows of `attn_plain / indep_act_beta_half`).
- **Reproducer** (the model of `tests/test_frontend.py::test_traced_attention_records_the_queries_that_see_each_key`,
  which asserts only `queries`):

```python
import torch, torch.nn as nn, torch.nn.functional as F
from tensor_engine import trace, CROSS_ENTROPY, derive_for, ADAM
class M(nn.Module):
    def __init__(self, width, query, key):
        super().__init__()
        self.width, self.query, self.key = width, query, key
    def forward(self, query, memory):
        return F.scaled_dot_product_attention(query, memory, memory, is_causal=True)
t = trace(lambda **c: M(**c), lambda m: (torch.randn(2, m.query, m.width), torch.randn(2, m.key, m.width)),
          widths=None, axes={"width": (8, 16), "query": (12, 24), "key": (48, 96)},
          layouts={"query": "BTF", "memory": "BTF"}, objective=CROSS_ENTROPY)
for kind in ("contract", "softmax", "attend"):
    print(kind, next(op for op in t.graph.ops if op.kind == kind).attrs["keys"])   # expected query^1, traced key^1
print(derive_for(t.graph, ADAM).forward["scaled_dot_product_attention_probs"])     # expected query^-1
```

- **Fix:** `attention_mask` also returns the visible-key count of the executed visibility (longest row per build) and
  causal masks pass that, as the window branch does with `mask_count`; or `softmax_pairs` caps a given `keys` by the
  queries for `mask="causal"` and fails closed where they are incomparable.

## 3. Lipschitz bounds of `feature_reduce` / `position_reduce` ignore a fused constant multiplier

- **Severity:** soundness (the public `tensor_engine.lipschitz` certificate; exponent rules unaffected).
  CONFIRMED-BY-READING.
- **Cause:** the frontend fuses a scalar constant into a single-use producer whose factor multiplies its whole output
  (`frontend.py:9234-9237`: `attrs["factor"] += factor`, `attrs["base_factor"] *= c`). Both reductions qualify (term
  `mul(red, Fac)`), and execution applies it (`feature_reduce.py:204`). The hand-written bounds never read
  `factor(ctx, op)`: `feature_reduce.py:177-183` uses `c = 1/m` or `1.0`; `position_reduce.py:133-146` uses
  `const(1.0)` for a mean and the bare table mass. `lipschitz.op_bound` (`lipschitz.py:412-418`) returns the
  primitive's bound unmodified.
- **Expected:** `|c · mean_j x_j|` has RMS constant `|c| sqrt(n_in / (m n_out))` and max bound `|c| max|x|`.
- **Actual:** the constant without `c`: too small by `|c|` for `|c| > 1`. Same cause, other direction: `h.sum(-1) / d`
  fuses `n^-1` into the factor while the bound keeps `c = 1`, so it is sound but loose by `n` with the wrong growth.
- **Reproducer:**

```python
import torch, torch.nn as nn, tensor_engine as te
class M(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.a, self.o = nn.Linear(16, d), nn.Linear(1, 8)
    def forward(self, x):
        return self.o(self.a(x).mean(-1, keepdim=True) * 8.0)
# trace at two widths, derive, build the model, te.lipschitz.certify(...): compare the feature_reduce op's constant
# and output bound with the measured ||y(x) - y(x')|| / ||x - x'|| (8x larger). Same with x.mean(1) * 8.0.
```

- **Fix:** delete both hand rules and derive from the term (`defn/lipschitz.py:167-169` already reads `Fac` as
  `factor(ctx, op)`); until the term rule bounds a `Red`, multiply the hand rule by the op's factor.

## 4. Precision accumulation raises on a growing-vocab lookup's row gradient (and a routed member with N ∝ width)

- **Severity:** over-refusal (a `ValueError` with a misleading message that aborts the whole lint).
  CONFIRMED-BY-READING.
- **Cause:** `primitives/linear.py:581` passes the raw share 1/V to `weight_gradient`; `primitives/base.py:2348`
  takes `count = batch + sequence_uses(op) + share`, unfloored. The rule itself floors the share at one use
  (`rulelang/vocabulary.py:60-68`, `LINEAR_LOOKUP_ROWS`). `precision/accumulation.py:63-66` assumes K ≥ 1 and raises;
  `precision/lint.py:_accumulation` catches only `UndeclaredSums`.
- **Expected:** a read row sums at least one term: K = max(B·U/V, 1), gain in [K/2, K]; the finding renders or comes
  back unchecked.
- **Actual:** length `batch·width^-1`, gain `batch^(1/2)·width^(-1/2)` (pinned by
  `tests/test_precision_accumulation.py:1011`; `:1014` pins the same for `topk_moe`'s `expert_up`); `gain.le(k)` fails
  along width and `_error` raises "gain … outside [K/2, K]".
- **Reproducer:**

```python
from tensor_engine import derive_for, lint, ADAM
from tensor_engine.precision.lint import Precision
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.formats import BF16
from tensor_engine.model_zoo.models import lookup_mlp
d = derive_for(lookup_mlp(vocab_grows=True), ADAM)
accumulation_errors(d, BF16, "nearest")                               # expected a finding; traced: ValueError
lint(lookup_mlp(vocab_grows=True), ADAM, precision=Precision(BF16, BF16, BF16))
```

- **Fix:** floor the nonzero-term count in `weight_gradient` at one term of a read row / selected member
  (`mono_max([count, ONE])`, an envelope where they cross), for lookup shares and routed k/N alike; move the pinned
  lines with it.

## 5. A growing-vocab lookup gets full data exposure in batch / duration schedules

- **Severity:** quality (missing refusal; possibly wrong-coefficient). Code path CONFIRMED-BY-READING, the size of
  any coefficient error SUSPECTED. The premise is stated (`ROW_MEMORY`), so nothing is silent; the issue is that the
  same derivation's width reading contradicts it.
- **Cause:** `sde.parameter_exposures` (`sde.py:88-99`) builds a non-trivial `Exposure` only from `support_over`;
  every lookup gets `Exposure()`. `sde.row_premises` (`sde.py:565-576`) then states `ROW_MEMORY` / `ROW_STEP_HITS`
  ("every row hit many times in each step"). With vocab ∝ width under `UNIFORM_GROWTH` the width rule takes the
  one-use floor (`read_share = max(1/V, 1/U)`), the regime `ROW_STEP_HITS` says changes the law.
  `validate._row_hits` reads one declared token law, not a per-size one.
- **Expected:** a row sees B·U/V tokens per step, the same physics as a routed member's B·k/N, which the engine
  carries as `Exposure(exposure_scale)`: exposure 1/V, or `Undetermined` in the one-hit regime.
- **Reproducer:**

```python
from tensor_engine import derive_for, parameterize, ADAM, TrainingScale
from tensor_engine.model_zoo.models import lookup_mlp
d = derive_for(lookup_mlp(vocab_grows=True), ADAM)
print(d.schedule_exposures[0]["embed"])            # traced: Exposure(scale=1, constant=1)
# parameterize(d, ADAM, training=<any TrainingScale with a batch axis>)["embed"].assumes
# holds both 'uniform id growth' and 'row memory' (the exact TrainingScale constructor was not verified)
```

- **Fix:** derive a lookup use's `Exposure` from its `LookupLaw.share` through the routed members' channel; until
  then return `Undetermined` for the schedule of a table whose `read_share` took the one-use floor. A fixed vocabulary
  is unaffected.

## 6. `Graph.keymask(mode="blocks")` defaults its visible count from the graph's `seq`, not its input's queries

- **Severity:** quality (wrong counts when the contract's counts are overridden; the docstring documents it).
  CONFIRMED-BY-READING.
- **Cause:** `primitives/keymask.py:188`, `KEYMASK_VISIBLE_COUNTS.exponent(seq=graph.counts.seq, ratio=block.size)`;
  `before` (the input's own pairs) is computed only at lines 199-200. The window / top-k modes and the `queries`
  default read `before`.
- **Expected:** entry i is visible to query t iff floor(t/r) > i: about Q/r entries, Q the scores' query count. Below,
  `min(seq^1, mem^1)`: incomparable, fail closed ("give keys").
- **Actual:** `keys = ONE`.

```python
from tensor_engine import Graph, Mono
g = Graph()
d, hd, r = g.dim("d", width=1), g.dim("hd"), g.dim("r", base_size=4)
x = g.linear(g.input("x", g.dim("f")), (d, hd), "W")
s = g.contract(x, x, over=hd, name="s", keys=Mono.of(mem=1), queries=Mono.of(seq=1))
m = g.keymask(s, "m", "blocks", block=r)
print(m.producer.attrs["keys"], m.producer.attrs["queries"])
```

- **Fix:** compute `before` first and use `seq=before.queries`.

## 7. `_auxiliary_loss_premises` treats every loss boundary of a hand-built `Graph` as an auxiliary cross-entropy loss

- **Severity:** quality today; overlaps the HANDOFF 12:22 item "fix main-vs-auxiliary loss test before
  FAILED->refusal" (kept for its reproducer). CONFIRMED-BY-READING.
- **Cause:** `solve.py:4760-4762` decides main-vs-auxiliary by `Graph.return_inputs`, which only the frontend fills
  (`frontend.py:5905`); `solve.py:4763-4781` never reads `graph.objectives[t].law`.
- **Actual:** every Graph-API derivation gets `Decided("auxiliary selector objective", FAILED, "unembed: visible key
  count not derived")` for its main loss; a `"value"`-law boundary on router scores gets the same FAILED worded "under
  the cross-entropy reading". It reaches `rules_data` and the certificate's `decided … failed` line. No coefficient is
  withheld today; promoting FAILED to a refusal would refuse every Graph-API model.

```python
from tensor_engine import derive_for, ADAM, Objective
from tensor_engine.primitives.route import moe_block
d = derive_for(moe_block("softmax"), ADAM)
print([x for x in d.decided if x.name == "auxiliary selector objective"])
g2 = moe_block("softmax")
g2.loss(g2.tensors["scores"], Objective("value", "sum", "mean", "mean"))
print([x for x in derive_for(g2, ADAM).decided if x.name == "auxiliary selector objective"])
```

- **Fix:** apply the key-count premise only to `cross_entropy` boundaries that read keys, independent of
  `return_inputs`; judge other laws through `objectives.seed_attained`. `tests/test_compression.py:1377-1414` pins the
  current behaviour.

## 8. `Mix.trace` detects pair values from shapes alone

- **Severity:** quality / over-refusal. SUSPECTED (not followed to the end).
- **Cause:** `mix.py:496`, `pairs = [k for k in range(lead) if w_shape[k] == 1 and v_shape[k] > 1]`; only a feature
  axis is refused (`mix.py:497`).
- Per-key weights (`w[:, None, :, :]`) are accepted as per-query weights, but `mix_values` always does
  `w.unsqueeze(2)` (`mix.py:156`): with Tq == Tk a value mismatch left to the graph-equals-model check, otherwise a
  shape error. Two size-1 lead axes, or a size-1 batch axis, all land in `pairs`. A second leading feature axis on the
  weights fails in `Graph.mix` with a bare `ValueError` (`mix.py:248`), not a `FrontendError`.
- **Fix:** require exactly one pair axis, a position axis after the weights' query axis; `FrontendError` otherwise.

## 9. A traced `sink_softmax` counts its sink logit's uses per (batch, query, key)

- **Severity:** quality. SUSPECTED (the count is read; no coefficient change established, and none without a growing
  key count).
- **Cause:** `primitives/sink_softmax.py:218` sets `uses = builder.parameter_uses(node.name, feature_axes)` = B·Q·K;
  the sink is one logit per (batch, query) row and the rule already sums the keys inside one use. The Graph builder
  (`sink_softmax.py:88`) has no key factor. The extra K feeds `weight_gradient`'s count, `step_uses` and the
  `P_eff ≤ uses` check.
- **Fix:** divide out the key axis.

## 10. `FeatureReduce.entry_tail` keeps BOUNDED for a growing mean read as a CLT sum

- **Severity:** quality. SUSPECTED (no reachable wrong coefficient found).
- **Cause:** `feature_reduce.py:139-140` returns the input's `BOUNDED` tail. `Tail` is relative to the entries' scale
  (`primitives/base.py:111-114`); a CLT mean has scale `n^-1/2` of the entries', so the almost-sure bound is `n^1/2`
  output scales. Every re-amplifying op checked downgrades the tail, which is why it looks harmless.
- **Fix:** keep the tail only where the sum is read coherent; otherwise sub-Gaussian when `independent_along`, else
  None.

## Checked and found consistent

- **mix:** forward (orthogonal `size/2`, coherent over `COHERENT_SIZE`), delta (aligned, `annihilated` branches),
  both backward rules incl. growing `targets`, `own_stated`, `mixed_stream`'s second-moment algebra, the non-pair
  Lipschitz bound. The comment at `mix.py:125` says "g's energy over h's"; the value is h over g, used correctly.
- **defn/counts.py:** `_pick`, `_lookup`, `additive_axes`, `_fixed_coordinate`, `_masked_average`, `_terms` err
  conservative. Not followed: `count_alias` takes the first count dim of equal size.
- **feature_reduce / pool:** forward, delta, backward, init coherence (CLT only on the core's `uncorrelated`), the TP
  limit, pool's bias share, `one_slot`, pool's Lipschitz constants.
- **Imposed 1/sqrt(head_dim), growing head_dim:** the traced factor is imposed and q/k init and lr take `n^-1/4`
  (pinned by `test_sqrt_d_attention_with_growing_head_dim_shrinks_q_and_k`; `tests/references.py:490-498`).
- **Cross-attention:** keys from the key extent, queries from the executed mask, the right count on each gradient;
  `USE_POSITIONS` stated for a key stream with other positions. Growing window: min(w, K) / min(w, Q).
- **Sink softmax rules:** shares 1/(K+1), sink change, sink gradient, the stated O(1)-logit requirement.
- **Lookup / tied table:** row gradient share, lookup-only rules (Adam, SGD, Muon), one (σ, μ) per tied parameter with
  each use's row in the LP, `deep_modern_tied_pos`'s head `n^-1`, the Gemma shape (σ ≤ n^-3/4 by hand).
- **Mixtral-style softmax router** (`feature_softmax` + `route(normalize=True)`): weights k^-1, forward k^-1/2, score
  gradient X/k on selected logits, router exposure k/N exactly when the loss ignores a per-position scale of the
  scores (DENSE otherwise, correctly).
- **Load-balancing loss:** several `Graph.loss` boundaries combine by `mono_max`; scores feeding a loss go DENSE. Not
  derivable by reading: Adam's regime where the dense auxiliary gradient sits below ε on unselected rows.
- **Kimi K3 goldens:** the adam table re-derived by hand, muon lr / eps spot-checked, same role ⇒ same rows across
  layers in all five variants; the AttnRes pseudo-query ε follow from `STATE_DIRECTION` / `ORTHOGONAL_KEYS`.

## Not determinable without running

- Default desiderata for an imposed tied-head scale of 1 under Adam with a non-homogeneous activation and no
  final-norm gain; the frontend's reading of `emb(x) * sqrt(d)`.

## Skipped as already listed

Sink first-step miss and row-witness gap (todo 56, 183-187); pool position counts and `VALUE_INDEPENDENCE` (todo 330,
1206-1216, 1402); `UNIT_LOSS_GRADIENT` over a growing class dim (todo 1140); lookup crossover base count (todo 819);
a tied table's batch law (todo 1412, 1424); routed lookup row gradient (todo 2140); Mixtral's SPREAD floor (todo
1816-1819); Kimi rows losing to local tuning (todo 1632); pair-values mix first-step refusal (todo ~577).
