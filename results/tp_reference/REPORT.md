# The TP limit as the reference: sweep over the zoo, the corpus and the fuzz graphs (task 81)

`experiments/tp_reference.py` runs `tensor_engine.tp.reference.limit_reference` on every graph, under SGD and Adam
(default `derive_for`) and Muon (`derive_in_limit_regime`), and classifies every real row. Records, shrinks and the
summary are gitignored under `results/tp_reference/`; this report is the only committed result.

Reproduce: `python -m experiments.tp_reference run --out DIR --workers 2`, then `shrink --out DIR` and `summarize --out DIR`.

## What ran

Settings: steps 3, robust 2, virtual 32, sample 128; 120 s cap per (graph, optimizer), derivation included.

- **Zoo (77):** `tp_engine_check.GRAPHS` at their bases, plus every other `tools.desiderata_scan.MODEL_ZOO` variant
  and `model_zoo.models` builder (bases from `generic_bases`: a dim's declared base size, else 16 per growing dim, 8
  fixed, regroup counts kept; 2 blocks per stream).
- **Corpus (26):** `tests/test_community_model_corpus.CASES` traced at (8, 16), at `traced.base_sizes`.
- **Fuzz (40):** recipe seeds 0-39 as `experiments.fuzz.run` builds them.

The first sweep found 1607 real rows in 10 families; after the fixes (superseded sweeps dropped) pass 2 re-ran the 31
graphs that still had a real row.

## Families

| # | Class | Resolution |
|---|---|---|
| F1 | convention + onset bug | fixed: step-0 forward rows judged against `onset.init_forward`; onset steps read θ_(k-1)'s forward |
| F2 | engine bug (W(Wᵀc), fixed `code` side) | fixed: coherence drops fixed-size sources; TP regroups map the keys of the tensors they carry |
| F3 | nondegeneracy (fixed-size gate / router / shared gain against a growing vector) | open: engine states the training-built mean; uncertified, tested below its floor and told from zero at no entry at the engine's order (a mean told there leaves the row real) |
| F4 | missing precondition (Gemma eps) | fixed: eps a per-row `Crossover`; limit holds eps at the derived scale |
| F6 | compare bug (exact zeros) | fixed: exact zeros onset predicts are onset; cancelled key biases untrained |
| F7 | missing precondition (frozen readout) | fixed: built parts stop at fixed-size tensors |
| F8 | onset over-prediction (step-1 key-query change) | open (safe direction): onset ≥ TP; findings 2026-11-06 |
| F9 | engine bug (top-1 over one expert) | fixed: k = 1 with renormalisation leaves the router untrained |
| F10 | convention (`zero` forward) | fixed: init-time forward reads `zero` exactly |
| F11 | transient orders (Sinkhorn hyper-connections, Muon) | open: needs step-k copy deviations |

Limit-calculator issues: SIGALRM cannot stop native ops (L3, open); L1, L2, L4 refused up front. Other fixes: TP sums
split LLN / CLT per summed dim; a rank-"full" derivation is refused against the fixed-batch limit
(`derive_in_limit_regime`).

## Current results: pass 2

The 31 graphs with a real row after the fixes (`deep_transformer_position_lookup` hangs in a native op, L3), at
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
| At the fixed point, scan / depth-read alignment: fuzz 25 60, fuzz 34 6 | 66 | real | Stated: `attainment step undetermined` (`onset.TRAINED_ALIGNMENT`), cited on the rows. Limit vs finite width open: `experiments/onset_attainment.py`. |
| At the fixed point, fuzz 28 (Sinkhorn mixer, F11) | 12 | real | **Open: neither shown attained nor stated.** |
| F11 init gradient, fuzz 28 (step-0 gradient, step-1 update) | 12 | real | **Open: neither shown attained nor stated.** |
| Gemma init logits | 4 | real | Engine over-claim, flagged in `Derivation.issues` (own-component reading); root fix in tp_calculator.md. |

F3 evidence. The stated mean was tested and lies below its floor (q/k-norm 0.81 sd). Finite width
(`python -m experiments.tied_knorm --case untied --steps 1|2 --optimizer sgd|adam`, 8 seeds, r = 1..64):
- SGD: the k-norm gain's coherent part is flat over r = 16..64 (layer 0, step 1: 2.0e-5 ± 1.4e-6, per-head mean ≈ 0.2 sd
  at r = 64), and the incoherent part falls ∝ r^-1: attained (`tests/test_knorm_attained.py`, slow, 24 seeds).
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
