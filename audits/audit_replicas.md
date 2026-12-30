# Audit: release replicas and their derivation goldens (2026-12-31)

Read-only, on origin/master b7a039b1a9. Nothing was run: every value below is read from the frozen goldens
(`tests/golden/derivation/replica_*.txt`, `experiments/demos/predictions.json`) and the code. Reproducers are for a
sandbox.

Count: soundness 0, wrong-coefficient 1, over-refusal 0, quality 3.

Common setup for the reproducers (it is `tools/behaviour_dump.py::_replica_dump`'s trace):

```python
import torch
from experiments.models.frontier import REDUCED
from tensor_engine import derive_for, parameterize, trace
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import format_table

def rules(name, optimizer):
    rep = REDUCED[name]
    t = trace(rep.build, lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
              axes=rep.trace_axes, objective=CROSS_ENTROPY)
    d = derive_for(t.graph, optimizer)
    return t, d, parameterize(d, optimizer)
```

## 1. HyperP on Kimi K3: hidden matrices get lr n^-1/2 from the trace's 128 positions; the crossover never reaches the rule

Severity: wrong-coefficient (at every width below the crossover, the trace sizes included). CONFIRMED-BY-READING
(golden values and code path); the finite-size consequence is derived, not measured.

Reproducer:

```python
from tensor_engine.geometry import HYPERP
t, d, r = rules("kimi_k3", HYPERP)
print(format_table(r))
print({k: v for k, v in d.crossovers.items() if k[0] == "delta" and "g_proj" in k[1]})
```

Actual (`replica_kimi_k3_hyperp.txt`): every both-fans-growing matrix (`mixer.g_proj`, `o_proj`, `wo`, `b_proj`,
`wq_a`, `gate`, shared `w1/w2/w3`, MoE `w_up/w_down`) has `param ...: sigma=n^(-1/2) mu=n^-1 struct=flat` and
lr n^(-1/2), stated "rank reading". No marker, footnote or `past_crossover` on those rows.

Expected: lr 1 along width for widths below tokens per step.
- The sphere step is relative: lr = mu / sigma (`calculus.py` `Manifold.step_entry`, ~3789-3793). With a full-rank
  orthogonalised gradient (r = n), mu = sigma = n^-1/2 and lr = 1: the grid graph's golden
  (`transformer / hyperp / default`: `W_o0: sigma=n^(-1/2) mu=n^(-1/2)`), HyperP's Table 1 / Theorem 2
  (`docs/papers/hyperp.md`: hidden lr has no width factor) and findings_log 2026-09-30 all say so.
- The replica's trace has R = 2 x 64 = 128 positions, fixed in width, so `read_rank` takes r = min(R, n) -> R in the
  limit and mu drops to n^-1. That limit is the documented reading (findings_log 2026-11-20), but the finite-size side
  holds up to width = R, i.e. 2x the base width here, and for any real run (tokens per step >> width) at every width
  the user will ever build.
- The crossover exists only in `d.crossovers[("delta", ...)]` (`RankReading.crossovers_at`, calculus.py:1960;
  `solve._use_crossovers` ~5104). `Rule.past_crossover` is filled from `FLOORED_DIVISOR` crossovers only
  (parameterization.py:174, 194), so `format_table` prints nothing and `require_branch` (parameterization.py:307-327),
  which is what `param_groups` relies on to refuse a build off the rule's branch, passes. A user who traces with a
  small example batch and moves width 64 -> 128 gets hidden lr cut by 2^1/2 with no warning; the correct factor is 1.
- Plain Muon and Moonlight on the same trace are unaffected (their lr reads no rank).

Not already listed: HANDOFF line 886 and findings_log 2026-11-20 cover the rank limit itself (Shampoo eps); neither
covers the rule/table/`param_groups` not carrying the rank crossover, nor HyperP. `tests/references.py` has no HyperP
entry (`docs/papers/hyperp.md` note 9b says so), so the contradiction with the paper's width-independent hidden lr is
unrecorded.

Suggested general fix: make a rank-reading ("alternatives") crossover a `PastCrossover` on the fields it moves
(lr, eps, wd), exactly as floored divisors are, so the table marks it and `require_branch` refuses or picks the
branch from the build's sizes (R is a `BaseCount`, so the meeting ratio is already exact); record the HyperP claim
and this regime difference in `tests/references.py`.

## 2. Kimi K3 "moonlight" replica runs per-head Q/K/V under Adam, not the model's Per-Head Muon

Severity: quality (the golden frozen as the model's own optimizer is not that optimizer). Rows CONFIRMED-BY-READING;
that the right descriptor would change the lr exponent is SUSPECTED.

Reproducer: `rules("kimi_k3", MOONLIGHT)` from `tensor_engine.geometry`, rows `mixer.wq/wk/wv`, `wq_b/wk_b/wv_b`.

Actual (`replica_kimi_k3_moonlight.txt`): `mixer.wq` (n4 x f16 x n64) `struct=sign`, lr n^-1, eps L^-1 n^-1, wd n,
while its neighbour `g_proj` is Muon (lr n^-1/2, wd n^1/2). `MOONLIGHT`'s `both_fans_grow` fails on a 16 x n head
block, so the stack falls to the `(is_matrix, ADAM)` arm.

Expected: K3 orthogonalises Q, K, V per head (`docs/papers/kimi_k3.md` section 4; `experiments/models/kimi.py`'s
`per_head` docstring). Per head block (16 x n) under UnitRMS Muon the derived lr is not Adam's: spectral norm
gamma n^1/2 against Adam's aligned n, so n^-1/2-like, with a different eps and wd. `BLOCK_UNIT_RMS`
(`has_group_dims` -> UnitRMS per member) encodes it but has no replica golden, and `REPLICA_GOLDENS` pairs kimi_k3
with `moonlight` only. `tests/references.py` `KIMI_K3_PER_HEAD_MUON` records dims, not this mismatch.

Suggested fix: freeze kimi_k3 under the per-head descriptor (or compose `MOONLIGHT` with the group-dims arm) and
drop or relabel the Adam-on-heads golden; no engine change.

## 3. DeepSeek V4.1 Balanced update: weight decay derived where the paper has none, unrecorded

Severity: quality (paper contradiction without a `tests/references.py` record). CONFIRMED-BY-READING.

Reproducer: `rules("deepseek_v41_headwise", DEEPSEEK_V41)`, rows `embed.weight`, `head.weight`.

Actual (`replica_deepseek_v41_headwise_deepseek_v41.txt`): `embed.weight` wd 1, `head.weight` wd n (eps `-`).

Expected: the paper's Sinkhorn-balanced update for embeddings / head has no weight decay
(`docs/papers/deepseek_v41_flash.md` section 4, [383-386]). `tensor_engine/geometry.py:65` says "Unencoded: its
no-decay Balanced"; there is no DeepSeek V4.1 entry in `tests/references.py` and no todo line, so a user applying
the row decays tables the model's recipe does not.

Suggested fix: a no-decay flag on the `Balanced` arm (wd rendered `-`, as on the sphere rows) or a recorded
disagreement in `tests/references.py`.

## 4. The replica goldens' not-derived rows are easy to apply by mistake

Severity: quality. CONFIRMED-BY-READING.

Rows marked `!` ("not derived, not to be applied") still print full exponents: `hc.fn.weight` under `deepseek_v41`
and `dual` (lr n^-1, eps L^-2 n^-1/2, wd n; "one muon_rms step over slices of unequal gradients"), and Kimi
`mixer.wq/wk/wv`, `wq_b` under `hyperp` (lr n^-1/2). The refusal is correct and stated; the table prints numbers the
footnote says are not coefficients. Suggested: render refused fields as undetermined in `format_table`.
(If `param_groups` already refuses these rows this is display only; not traced.)

## Checked and found consistent

- Coverage: every `nn.Parameter` of the reduced DeepSeek V4.1 (83 rows) and Kimi K3 (60 rows) has a rule row;
  `balance` is a buffer. Dense Llama has no file in `tests/golden/derivation/`: its rules are frozen in
  `experiments/demos/predictions.json` (Adam, width only; `tests/test_demos_dryrun.py`), 38 rows, every parameter.
- Same role, same rule: DeepSeek enc vs dec rows identical; `attn.hc` vs `moe.hc` identical; Kimi layers 0 / 1 MoE
  rows identical; Llama blocks 0-3 identical.
- Adam rows by hand, both replicas and Llama: hidden n^-1/2 init, n^-1 lr; fixed-fan-out readouts n^-1 / n^-1;
  embeddings 1 / 1; gains and biases lr 1; last-branch maps L^-1; wd = 1 / lr; eps tracks the gradient.
- Muon rows: sqrt(fan_out / fan_in) per orthogonalised block, per-head stacks per member (router rows skipped:
  already filed).
- TrainingScale tables: lr, eps, wd and beta clocks move by one uniform B / D factor on every row; envelopes keep
  their branches; exposure lines only on routed MoE parameters.
- Unit gauge: multiplier and init swap against mup with lr shifted to match; sphere rows unchanged.
- Observation, not a finding: every golden's footer is "0 proved, 0 derived, N stated".
