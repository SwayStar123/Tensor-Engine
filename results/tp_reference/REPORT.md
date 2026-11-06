# The TP limit as the reference: sweep over the zoo, the corpus and the fuzz graphs (task 81)

`experiments/tp_reference.py` runs `tensor_engine.tp.reference.limit_reference` on every graph, under SGD and Adam
(default `derive_for`) and Muon (`derive_in_limit_regime`), and classifies every real row. Records, shrinks and the
summary are gitignored under `results/tp_reference/`; this report is the only committed result.

Reproduce: `python -m experiments.tp_reference run --out DIR --workers 2`, then `shrink --out DIR` and `summarize --out DIR`.

## What ran

Settings: steps 3, robust 2, virtual 32, sample 128; 120 s cap per (graph, optimizer), derivation included.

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

1607 real rows in 11 families (fuzz groups shrunk by ddmin with "the same (quantity, op kind, verdict family) real
row persists"; zoo and corpus reduced by hand).

| # | Class | Rows | Finding | Minimal case | Root cause | Resolution |
|---|---|---|---|---|---|---|
| F1 | convention + onset bug | (candidate) | Downstream of a zero-init bias, forward h1 r^0 vs TP r^-½, update W_out step 1 r^-1 vs r^-3/2 | mlp with a zero-init bias after W_h1, init W_h1 ∝ n^-1 | `Derivation.forward` is the grown size; `convention` exempted only the owning op; onset's step 1 read the grown forward | see below |
| F2 | engine bug | 7 | W(Wᵀc), fixed `code` side: forward r^-3/2 vs TP r^-1; SGD logits diverge | `tied_roundtrip` | transpose-reuse (Ż) term read by the whole product's parity | see below |
| F3 | nondegeneracy | 320 | Fixed-size gate / router / shared gain against a growing vector stays at its init gradient through step 3 | `h + expand(sigmoid(W_gate h))·W_f h → ln_f → head` | onset's training-scale common part from step 2 | see below |
| F4 | missing precondition | 1074 | Gemma: rows after the first RMSNorm r^0 vs TP r^-½ (eps 1e-6) | tied embed × √d → RMSNorm → … | norm input derived at n^-½, eps dominance unchecked | see below |
| F6 | compare bug | 23 | Exact zeros onset predicts (softmax-cancelled key bias, late-starting updates) left real | gpt `b_k`; `readout_into_stack` | `_first_steps` skipped exactly-zero predictions | see below |
| F7 | missing precondition | 9 | Change in a fixed-dim span read by a frozen readout: r^-½ | `copy_sum(trainable=False)` | `activation_alignment="aligned"` with nothing downstream trained | see below |
| F8 | onset over-prediction | 117 | Step-1 change of a key–query product n^-½ vs onset r^0 (fuzz V4) | 1-layer attention; fuzz 24, 25 | open: findings 2026-11-06 'Onset's step-1 attention-score change' | open (safe direction) |
| F9 | engine bug | 45 | Top-1 routing over one expert: router gradient exactly zero, engine r^-½ | `topk_moe(False)` | route's zero backward over an extent-1 selection | see below |
| F10 | convention | 1 | `zero` op forward | fuzz 38 | `zero` keeps its source's bound by design | see below |
| F11 | nondegeneracy | 11 | Sinkhorn hyper-connections under Muon: W_res init grad r^-3/2 vs r^-½ | fuzz 28 | copy symmetry at the stream start | see below |

Limit-calculator issues: RoPE frequency buffer missing in the limit (8 corpus crashes, L1); inconsistent merge bases
raise a raw RuntimeError (L2); SIGALRM cannot stop native ops (L3); a parameter without a gradient path raises
KeyError (L4).

## Limits of this run

- 3 steps at V = 32; 43 runs over the cap. TP-smaller rows are not noise-tested (`particle_noise` tests larger rows).
- Width only: graphs growing other axes (hourglass, readout_into_stack, two_stage_stack) compare r^0 with r^0 there.
- 91 graphs' records predate the feature_reduce limit fix (every graph with a real row or a reduction was re-run).
- No corpus graph ran under Muon; corpus coverage is 8/26.
