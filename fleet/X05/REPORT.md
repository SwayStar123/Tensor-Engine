F200-X05 | DONE | 1 root cause behind all 24 measured disagreements: TP right, engine's step-1 SGD onset order wrong; steady-state exponents agree

# Engine exponents vs the Tensor Programs limit (master bbf02df)

`diff_tp.py` runs `tp.compare` (3 steps, virtual 64, sample 256, `init_derivation` given, no robust replicas) on 54
graphs (the 21 of `experiments/tp_engine_check.py` plus 33 more zoo / `tests/tp_models.py` MLPs, attention blocks and
residual stacks) under SGD and Adam. `sweep.py` measures the flagged rows on the shipped path (`tp.finite.finite_trace`:
GraphModel + EngineOptimizer under the engine's rules) at widths 64..1024 (ratios 4..64, base 16), 3 seeds.
`rows.py` prints every row of one pair. Data: `diff.jsonl`, `sweep.jsonl`; full tables: `tables.md`.

## Result

- 96 of 108 pairs compared: 20,543 rows agree, 30 real, 21 open (`nondegeneracy`), 57 onset, 204 refused by the limit.
- **Adam: no real disagreement on any graph.** MLPs and residual stacks: none under either optimizer.
- All 30 real rows are SGD, "TP smaller", in 6 attention graphs; 24 were measured (5 not: copy-deviation rows, 1 a
  masked `-inf` tensor). In all 24 the sweep sides with the limit. They share one root cause, so there is one
  disagreement, not ten.
- No steady-state coefficient is contradicted: every flagged tensor agrees at steps 2 and 3 wherever the limit resolves it.

## Disagreement 1: step-1 change downstream of an SGD parameter whose init gradient is below its training scale

- **Graphs (SGD):** `transformer_plain`, `transformer_glu`, `attention_head_dim`, `attention_block_head_dim`
  (`delta scores`, `delta probs`, step 1); `parallel_block`, `shared_kv_attention` (`delta` of the shared key / value,
  its copies, `scores`, `probs`, `attn`, `merge`, step 1).
- **Values:** engine r^0 (`onset.orders` at step 1), limit r^-1/2.
- **Measurement:** head_dim graphs: slopes -0.39 to -0.61, measured RMS at width 1024 within 0.63..1.36 of the limit's
  coefficient; the same tensors measure -0.2..-0.3 at step 2 and 0.0..-0.1 at step 3 (the engine's r^0 arriving).
  Shared-key graphs: slopes -0.49 to -1.16 (steeper than the limit's -1/2, still flattening over the top three
  widths), RMS at 1024 within 0.71..1.45 of the limit's coefficient. r^0 is ruled out everywhere. **TP is right.**
- **Root cause:** at init the scores' gradient is a CLT sum (r^-1/2 below the training scale; both sides agree on the
  step-0 gradient rows). SGD's step is linear in the gradient, so the first update is smaller by that ratio.
  `tp.compare.init_gradient_shifts` applies this shift to `("update", param)` and to `("delta", the param's own output)`
  only; a tensor further downstream (`scores`, `probs`, an `expand` copy, `attn`) is judged against `onset.orders`,
  whose step-1 order is read at the training-scale gradient.
- **General fix:** make the first update of a linear-in-gradient transform in `onset.orders` read the step-0
  gradient at the init scale (the `gradient_scale="init"` derivation's `grad`) and let the existing forward recurrence
  carry it to every downstream tensor; then delete `init_gradient_shifts` (a per-row patch of the same fact). No
  shipped coefficient changes: it is the per-step onset reading, which `compare` and the first-step checks consume.

## Not decided

- **Copy deviations** (`shared_kv_attention` SGD, `scores@heads` engine r^0 vs TP r^-1/2, `attn@heads` vs exactly zero,
  steps 1..3): the sweep does not measure centred copy deviations. Possibly a second disagreement; unmeasured.
- **Open rows** (21, `parallel_block` and `shared_kv_attention`: the shared key's gradient / change at steps 2..3,
  engine r^0, limit r^-1/2 with coefficients 1e-7..1e-3): measured slopes -0.5..-1.3; ratios to the limit 0.7..40.
  The limit's own r^0 terms at `parallel_block` steps 2..3 have coefficient 5e-4, below its r^-1/2 term until r ~ 2000:
  widths to 1024 cannot see either side's steady order. These rest on the stated "common part of copy sum".
- `delta window` (`parallel_block`): masked entries are -inf, RMS undefined.

## Not answered by the limit (12 pairs)

`lookup_mlp`, `prenorm_attention_block` (a width-growing input dim), `cat_norm` (feature concat not executed),
`attention_heads_and_dim` (a CLT fluctuation correlated with its own summands is not represented): limit gaps.
`readout_into_stack`, `two_stage_stack`: my driver gave no `base_depth` for their streams (driver gap, not a finding).

## Caveats

One limit seed, no particle-noise replicas (`robust=0`). Setup: the verified core was built (elan + `tools/build_core.py`).
No engine, test or doc file was touched.
