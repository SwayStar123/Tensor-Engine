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
| F3 | nondegeneracy | 320 | Fixed-size gate / router / shared gain against a growing vector stays at its init gradient through step 3 | `h + expand(sigmoid(W_gate h))·W_f h → ln_f → head` | onset's training-scale common part from step 2 | open: the engine states the training-built mean (`common part of copy sum at …`); nonzero at finite width for the scalar gate (seed-mean flat 0.020 over r 256..4096), uncertified (no low-dim quadrature); rows whose stated mean's sum the limit tested and told from zero at no entry at the engine's order are kind nondegeneracy, the rest stay real (a mean told there is present in the limit) |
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

### Pass 2: the graphs with real rows, re-run

The 31 graphs with a real row in the re-sweep above (`deep_transformer_position_lookup` hangs in a native op, L3), at
the head of `cl-tp-reference` (05b921f2e plus this pass's review fixes); same settings, 300 s cap. Records:
`results/tp_reference_v3_merged/records.jsonl` (with `summary.txt`). 2 workers, 07:53–09:02; two runs deadlocked in the
pool and were re-run with 1 worker (10 min). Changes behind it:
- a broadcast gain's gradient sum is tested as tape node `p__layer` (`p__layer.map` through a parameter map), which the
  floor lookup missed;
- `onset.orders` re-derives the built shares a mean-zero reading implies (46a519bc8);
- the training-built means (`broadcast gradient mean at …`, `common part of copy sum at …`) state their gradient order
  as an upper bound;
- each record carries onset's fixed point (`Orders.fixed_point`: 2 in 85 runs, 3 in 2; no run ends before it).

| source | opt | ran | out of reach | rejected | agree | real | nondegeneracy | onset | unresolved | convention |
|---|---|---|---|---|---|---|---|---|---|---|
| zoo | sgd | 21 | 0 | 0 | 6890 | 34 | 64 | 116 | 0 | 88 |
| zoo | adam | 21 | 0 | 0 | 6589 | 34 | 73 | 114 | 2 | 88 |
| zoo | muon | 21 | 0 | 0 | 6591 | 34 | 65 | 116 | 6 | 88 |
| corpus | sgd | 4 | 0 | 0 | 2264 | 24 | 16 | 46 | 0 | 16 |
| corpus | adam | 4 | 0 | 0 | 2201 | 24 | 6 | 46 | 4 | 16 |
| corpus | muon | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| fuzz | sgd | 6 | 0 | 0 | 2257 | 43 | 6 | 93 | 21 | 34 |
| fuzz | adam | 6 | 0 | 0 | 2190 | 49 | 6 | 93 | 13 | 34 |
| fuzz | muon | 4 | 1 | 1 | 1474 | 41 | 6 | 60 | 0 | 26 |

Real rows on these graphs: 439 → 283, all TP smaller. Not like-for-like: 13 runs over the 120 s cap before ran now
(+21 real, +40 nondegeneracy rows). The 242 below counts every nondegeneracy row, not only rows moved out of real.

| family | rows | class | evidence / statement |
|---|---|---|---|
| F3 shared gains and copy sums (q/k-norm, qwen3 / gemma3 gains, k_rep of parallel_block / GQA, fuzz 36) | 242 | nondegeneracy | Stated means tested below their floor; see below. |
| Before onset's fixed point: step-1 changes (key-query, softmax, router, gate, delta-rule, fuzz 28's mixer); in qwen3-MoE (fixed point 3) also the θ1 gradient and the step-2 update | 159 | real | Stated, not derived: `TRANSIENT_PROPAGATION` means onset's step reading as an upper bound. |
| At the fixed point, reading earlier steps' deficit: parallel_block 18 (θ1 gradient, step-2 update), qwen3-MoE 12 (θ2 gradient, step-3 update) | 30 | real | **Open: neither shown attained nor stated.** |
| At the fixed point, slow alignment: fuzz 25 60, fuzz 34 6 | 66 | real | Onset over-claim: finite width reaches the engine's slopes by step 20, not 5 (tp_calculator.md). |
| At the fixed point, fuzz 28 (Sinkhorn mixer, F11) | 12 | real | **Open: neither shown attained nor stated.** |
| F11 init gradient, fuzz 28 (step-0 gradient, step-1 update) | 12 | real | **Open: neither shown attained nor stated.** |
| Gemma init logits | 4 | real | Engine over-claim, flagged in `Derivation.issues` (own-component reading); root fix in tp_calculator.md. |

F3 evidence. The stated mean was tested and lies below its floor (q/k-norm 0.81 sd). Finite width
(`python -m experiments.tied_knorm --case untied --steps 1|2 --optimizer sgd|adam`, 8 seeds, r = 1..64):
- SGD: the k-norm gain's coherent part is flat over r = 16..64 (layer 0, step 1: 2.0e-5 ± 1.4e-6, per-head mean ≈ 0.2 sd
  at r = 64), and the incoherent part falls ∝ r^-1: attained.
- Adam: consistent with 0 up to r = 64 (≲ 0.06 sd), not shown either way: a candidate eps fault.

Planted faults that must stay real:
- An lr lowered by r^-1/2 is real from step 1 (`test_a_planted_lr_fault_is_real_from_its_first_step`).
- lr faults on W_q (downstream of k_rep's stated mean) and W_up (downstream of none) keep their update rows real at
  every step (`test_planted_lr_faults_stay_real_downstream_of_a_stated_mean_and_off_it`).
- A floor of the norm's output tensor, of another gain or at another step leaves a gain row real
  (`test_a_broadcast_gains_floor_is_its_tape_sum_and_nothing_else`).

## Limits of this run

- 3 steps at V = 32; 43 runs over the cap. TP-smaller rows are not noise-tested (`particle_noise` tests larger rows).
- Width only: graphs growing other axes (hourglass, readout_into_stack, two_stage_stack) compare r^0 with r^0 there.
- 91 graphs' records predate the feature_reduce limit fix (every graph with a real row or a reduction was re-run).
- No corpus graph ran under Muon; corpus coverage is 8/26.
