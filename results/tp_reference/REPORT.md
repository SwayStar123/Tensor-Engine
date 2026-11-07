# The TP limit as the reference: sweep over the zoo, the corpus and the fuzz graphs (task 81)

`experiments/tp_reference.py` runs `tensor_engine.tp.reference.limit_reference` on every graph, under SGD and Adam
(default `derive_for`) and Muon (`derive_in_limit_regime`), and classifies every real row. Records, shrinks and the
summary are gitignored under `results/tp_reference/`; this report is the only committed result.

Reproduce: `python -m experiments.tp_reference run --out DIR --workers 2`, then `shrink --out DIR` and `summarize --out DIR`.

## What ran

First sweep before the fixes; settings: steps 3, robust 2, virtual 32, sample 128; 120 s cap per (graph, optimizer),
derivation included.

- **Zoo (77):** `tp_engine_check.GRAPHS` at their bases, plus every other `tools.desiderata_scan.MODEL_ZOO` variant
  and `model_zoo.models` builder (generic bases: 16 per growing dim, 8 fixed, 4 positions; 2 blocks per stream).
- **Corpus (26):** `tests/test_community_model_corpus.CASES` traced at (8, 16), at `traced.base_sizes`.
- **Fuzz (40):** recipe seeds 0–39 as `experiments.fuzz.run` builds them.

| source | opt | ran | out of reach | rejected | crashed | skipped | agree | real | unresolved | onset |
|---|---|---|---|---|---|---|---|---|---|---|
| zoo | sgd | 54 | 9 | 0 | 0 | 14 | 8746 | 97 | 0 | 122 |
| zoo | adam | 62 | 9 | 2 | 0 | 4 | 12153 | 137 | 1 | 183 |
| zoo | muon | 57 | 7 | 4 | 0 | 9 | 10204 | 122 | 2 | 142 |
| corpus | sgd | 7 | 8 | 0 | 10 | 1 | 2772 | 567 | 0 | 44 |
| corpus | adam | 8 | 8 | 0 | 10 | 0 | 3752 | 569 | 2 | 50 |
| corpus | muon | 0 | 1 | 19 | 6 | 0 | 0 | 0 | 0 | 0 |
| fuzz | sgd | 9 | 13 | 8 | 1 | 9 | 2073 | 26 | 8 | 45 |
| fuzz | adam | 14 | 13 | 8 | 0 | 5 | 4594 | 42 | 16 | 125 |
| fuzz | muon | 9 | 16 | 12 | 0 | 3 | 2608 | 47 | 3 | 77 |

Graphs with a run: zoo 64/77, corpus 8/26, fuzz 15/40. Kinds never compared: concat, position_reduce, score_bias,
spatial_pool, spatial_transform, unfold. No row was particle noise.

## Out of reach (runs, by reason)

| n | reason |
|---|---|
| 43 | over the 120 s cap (mostly SGD on transformers) |
| 15 | `score_bias` has no limit rule |
| 16 | `concat` along features not executed in the limit |
| 14 | input with a width-growing dim |
| 9 | `unfold` (sliding-window position covariances) |
| 11 | fixed `offset` table; a dim growing like width^½; forward AD through hardsigmoid; one source read through two dims |
| 10 | rank regime (5 derivable via `derive_in_limit_regime`) |
| 21 | rank "auto" needs base uses per step; traced graphs carry none (every corpus graph under Muon) |
| 21 | fuzz derivations refused (positivity classifications) |
| 7 | invalid training state (unconverged stream gradients: hourglass-type stacks, hdit) |
| 14 | limit ValueErrors on traced layouts (physical rank vs axes, unverified layout, traced reshape size) |
| 18 | frontend refusals (padding mask, MoE histc dispatch, LayerDrop, conv-feature reshape) |

## Real disagreements, classified

1607 real rows in 10 families (F5, the gpt key bias, merged into F6; fuzz groups shrunk by ddmin with "the same (quantity, op kind, verdict family) real
row persists"; zoo and corpus reduced by hand).

| # | Class | Rows | Finding | Minimal case | Root cause | Resolution |
|---|---|---|---|---|---|---|
| F1 | convention + onset bug | (candidate) | Downstream of a zero-init bias, forward h1 r^0 vs TP r^-½, update W_out step 1 r^-1 vs r^-3/2 | mlp with a zero-init bias after W_h1, init W_h1 ∝ n^-1 | `Derivation.forward` is the grown size; `convention` exempted only the owning op; onset's step 1 read the grown forward | fixed: step-0 forward rows judged against `onset.init_forward`; onset steps read θ_(k-1)'s forward (ζ-limit) |
| F2 | engine bug | 7 | W(Wᵀc), fixed `code` side: forward r^-3/2 vs TP r^-1; SGD logits diverge | `tied_roundtrip` | transpose-reuse (Ż) term read by the whole product's parity | fixed: coherence drops fixed-size sources (`provenance.without_fixed`); TP regroup linking per segment |
| F3 | nondegeneracy | 320 | Fixed-size gate / router / shared gain against a growing vector stays at its init gradient through step 3 | `h + expand(sigmoid(W_gate h))·W_f h → ln_f → head` | onset's training-scale common part from step 2 | open: the engine states the training-built mean (`common part of copy sum at …`); nonzero at finite width for the scalar gate (seed-mean flat 0.020 over r 256..4096), uncertified (no low-dim quadrature); rows below a tested floor are kind nondegeneracy, the rest stay real |
| F4 | missing precondition | 1074 | Gemma: rows after the first RMSNorm r^0 vs TP r^-½ (eps 1e-6) | tied embed × √d → RMSNorm → … | norm input derived at n^-½, eps dominance unchecked | fixed: eps a per-row `Crossover`; the reference limit holds eps at the derived moment's scale (hf_gemma 319 agree) |
| F6 | compare bug | 23 | Exact zeros onset predicts (softmax-cancelled key bias, late-starting updates) left real | gpt `b_k`; `readout_into_stack` | `_first_steps` skipped exactly-zero predictions | fixed: exact zeros the onset predicts are onset; cancelled key biases are untrained (held at init, no lr) |
| F7 | missing precondition | 9 | Change in a fixed-dim span read by a frozen readout: r^-½ | `copy_sum(trainable=False)` | `activation_alignment="aligned"` with nothing downstream trained | fixed: built parts stop at fixed-size tensors; W_out's init rises to n^-½ (copy_sum's frozen iff stands) |
| F8 | onset over-prediction | 117 | Step-1 change of a key–query product n^-½ vs onset r^0 (fuzz V4) | 1-layer attention; fuzz 24, 25 | open: findings 2026-11-06 'Onset's step-1 attention-score change' | open (safe direction): pinned onset ≥ TP; no derived condition separates layer 0 from layer 1 |
| F9 | engine bug | 45 | Top-1 routing over one expert: router gradient exactly zero, engine r^-½ | `topk_moe(False)` | route's zero backward over an extent-1 selection | fixed: k fixed at 1 with renormalisation → router untrained; a reference k = 1 is an issue, a ray-only zero refused |
| F10 | convention | 1 | `zero` op forward | fuzz 38 | `zero` keeps its source's bound by design | fixed: the init-time forward reads `zero` exactly |
| F11 | transient orders | 11 | Sinkhorn hyper-connections under Muon: W_res init grad r^-3/2 vs r^-½ | fuzz 28 | copy symmetry at the stream start | open: transient orders need step-k copy deviations |

Limit-calculator issues: RoPE frequency buffer missing in the limit (L1, now a refusal naming the buffer);
inconsistent merge bases raised a raw RuntimeError (L2, refused up front); SIGALRM cannot stop native ops (L3, open);
a parameter without a gradient path raised KeyError (L4, refused via `rule_for`). Found by the fix waves: the TP limit
read a merged-dim sum (heads → d_model) as coherent and `feature_reduce` without its count factor (both fixed: TP sums
split LLN / CLT per summed dim); a rank-"full" derivation compared with the fixed-batch limit (refused:
`derive_in_limit_regime`).

## After the fixes (re-sweep at 48ea248be, same settings)

| source | opt | ran | out of reach | rejected | crashed | skipped | agree | real | nondegeneracy | onset | unresolved | convention |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zoo | sgd | 54 | 9 | 0 | 0 | 14 | 8881 | 63 | 6 | 130 | 0 | 231 |
| zoo | adam | 62 | 9 | 2 | 0 | 4 | 12158 | 103 | 15 | 190 | 3 | 267 |
| zoo | muon | 60 | 7 | 4 | 0 | 6 | 11504 | 91 | 11 | 169 | 3 | 259 |
| corpus | sgd | 7 | 12 | 0 | 6 | 1 | 3426 | 40 | 0 | 46 | 0 | 28 |
| corpus | adam | 8 | 12 | 0 | 6 | 0 | 4376 | 30 | 0 | 52 | 4 | 32 |
| corpus | muon | 0 | 1 | 19 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fuzz | sgd | 10 | 13 | 8 | 1 | 8 | 2475 | 26 | 0 | 53 | 8 | 48 |
| fuzz | adam | 16 | 13 | 8 | 0 | 3 | 5531 | 49 | 6 | 149 | 13 | 78 |
| fuzz | muon | 10 | 16 | 12 | 0 | 2 | 3182 | 41 | 6 | 85 | 3 | 54 |

No bound, crossover or noise rows. Real rows fall from 1607 to 443, every one "TP smaller" (the limit never exceeds
the engine), all in the open families: F3 (q/k-norm and shared gains' steps 2–3, qwen3 / qwen3-MoE routers and gains,
parallel_block, fuzz 5 / 34: ≈ 330), F8 (step-1 key-query, softmax, delta-rule changes: dropout_attention,
attention_head_dim, transformer_plain, topk_moe, fuzz 24 / 25 / 36: ≈ 90), F11 (fuzz 28: 22) and Gemma's init
`logits` (4). Conventions are now kept as rows for audit (graph-input gradients, stream-start noise / deviation).
Corpus Muon stays out of reach: traced graphs carry no base uses for rank "auto".

### Pass 2: the 32 graphs with real rows, re-run

Same settings; 2 workers, 120 s cap (61 min), the 12 graphs with a run over the cap re-run at 300 s (33 min);
`deep_transformer_position_lookup` hung in a native op (L3) and is not counted. Changes behind it: a broadcast gain's
gradient sum is a tape node `p__layer` the floor lookup missed (the q/k-norm rows never reached `_nondegeneracy`);
a new open kind `transient`; the stated common parts (`common part of copy sum at …`, `broadcast gradient mean at …`)
now say their gradient order is an upper bound (lr too small, eps too large where the mean is smaller).

| source | opt | ran | refused | agree | real | nondegeneracy | transient | onset | unresolved | convention |
|---|---|---|---|---|---|---|---|---|---|---|
| zoo | sgd | 21 | 0 | 6890 | 0 | 59 | 39 | 116 | 0 | 88 |
| zoo | adam | 21 | 0 | 6589 | 9 | 53 | 45 | 114 | 2 | 88 |
| zoo | muon | 21 | 0 | 6591 | 9 | 45 | 45 | 116 | 6 | 88 |
| corpus | sgd | 4 | 0 | 2264 | 4 | 12 | 24 | 46 | 0 | 16 |
| corpus | adam | 4 | 0 | 2201 | 2 | 6 | 22 | 46 | 4 | 16 |
| corpus | muon | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fuzz | sgd | 6 | 0 | 2257 | 17 | 6 | 26 | 93 | 21 | 34 |
| fuzz | adam | 6 | 0 | 2190 | 18 | 6 | 31 | 93 | 13 | 34 |
| fuzz | muon | 4 | 2 | 1474 | 16 | 6 | 25 | 60 | 0 | 26 |

Real rows on these graphs: 439 → 75, every one still TP smaller.

| family | rows | class | evidence / statement |
|---|---|---|---|
| F3 shared gains and copy sums (q/k-norm and qwen3 gains, the k_rep of parallel_block / GQA, fuzz 36) | 193 | nondegeneracy | Stated broadcast / copy mean, tested below its floor (q/k-norm 0.81 sd). Finite width (`experiments.tied_knorm --case untied --steps 1,2`, 8 seeds, r 1..64): under SGD the k-norm gain's coherent part is flat over r = 16..64 (layer 0 2.0e-5 ± 1.4e-6 at step 1; per-head mean ≈ 0.2 sd at r = 64), the incoherent part falls ∝ r^-1: attained, below the floor. Under Adam it is consistent with 0 up to r = 64 (≲ 0.06 sd): not shown; the statement's upper bound covers it. |
| F3, no test | 2 | real | hf_gemma3 SGD q/k-norm updates at step 3: the limit ran no null test of their sums at θ2, so nothing is open. |
| F8 / F11 transients (rows before onset's fixed point: key-query, softmax, router, gate, delta-rule, fuzz 28's mixer) | 257 | transient | `TRANSIENT_PROPAGATION` now states transient orders as upper bounds (the rules read only the fixed point); `test_step_one_changes_are_never_below_the_limit` pins the direction. |
| Steady key-query / scan chains | 57 | real | parallel_block (18, Adam / Muon: W_k-copy chain, W_q at steps 2–3), fuzz 25 (35, delta-rule scan), fuzz 34 (4): at onset's fixed point, below even the order with W_k's copy mean removed. Unexplained: no statement covers W_q, the scan weights or `read16`; a planted lr fault has this signature. |
| F11 | 12 | real | fuzz 28 init gradient of the Sinkhorn mixer (step 0 / its step-1 update): the init reading, not a transient. |
| Gemma init logits | 4 | real | the engine flags it (`Derivation.issues`, own-component reading); handled elsewhere. |

Planted faults that must stay real: an lr lowered by r^-1/2 is `transient` at step 1 and real from the fixed point
(`test_a_planted_lr_fault_is_transient_at_step_one_and_real_at_the_fixed_point`); a floor of the norm's output tensor,
another gain or another step leaves a gain row real (`test_a_broadcast_gains_floor_is_its_tape_sum_and_nothing_else`).

## Limits of this run

- 3 steps at V = 32; 43 runs over the cap. TP-smaller rows are not noise-tested (`particle_noise` tests larger rows).
- Width only: graphs growing other axes (hourglass, readout_into_stack, two_stage_stack) compare r^0 with r^0 there.
- 91 graphs' records predate the feature_reduce limit fix (every graph with a real row or a reduction was re-run).
- No corpus graph ran under Muon; corpus coverage is 8/26.
