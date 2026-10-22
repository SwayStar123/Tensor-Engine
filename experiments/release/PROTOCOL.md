# Release experiment: regular tuning vs engine transfer

Written before any code; changes after the first JUPITER submission are logged at the end with their reason.

## Question

Does the engine's coefficient set, with O(1) base constants tuned only on a small proxy, match or beat a baseline
tuned at the target size, on (1) a Llama-style transformer and (2) the DeepSeek-V4.1-Flash replica?

## Models

- **Llama** (`experiments/models/llama.py`): pre-RMSNorm, SwiGLU (hidden 8/3·d rounded up to 64), RoPE (base 10⁴),
  GQA with kv heads = heads/4 (repeat_interleave, then SDPA causal), QK-norm (parameter-free per-head RMSNorm),
  untied embeddings, no biases. Head dim 64.
- **DeepSeek** (`experiments/models/deepseek.py`, `DeepSeekV41`): the replica unchanged except fixed sizes raised to
  release values: head dim 64, rotary dim 16, indexer dim 32 × 4 heads, window 128, top-k 64 (encoder) / 128
  (decoder), 2 output groups, 8 experts with k = 2, 4 mHC streams. Depth L = encoder blocks = decoder blocks. The
  replica computes every expert densely (its `route` reads all expert outputs), so compute counts all experts.
- Both: vocabulary 50304 (GPT-2 BPE, 50257, padded), sequence 1024, bf16 autocast, fp32 master weights and states.

## Data

FineWeb-Edu `sample-100BT` (HuggingFaceFW/fineweb-edu, ODC-By), GPT-2 tokenizer, EOS between documents, uint16
shards with SHA-256 manifest. Split by crc32(document id) mod 1000: 0 test, 1 val, rest train. Training windows are
a seeded permutation of fixed 1025-token windows (never repeated within a run). Val (10M tokens) selects every
constant; test (10M tokens) is only reported.

## Arms

| arm | init | per-group lr / eps / wd / betas | tuned |
|---|---|---|---|
| **SP** | every ≥2-D weight N(0, 0.02) (Llama) / N(0, 0.006) (DeepSeek, V3 report); other parameters as constructed | one lr; AdamW β (0.9, 0.95), ε 1e-8, wd 0.1 on ≥2-D weights; grad clip 1.0 | lr at every size |
| **μP** | TP5 Table 3 (Adam), base-width form (`docs/papers/tp5.md`), width-scaled dims found by comparing parameter shapes of two builds (as the `mup` package); width only | as SP, hidden and output lr ÷ ñ, output init var ÷ ñ | lr on the proxy only |
| **Engine** | `trace` → `derive_for(…, ADAM)` → `parameterize(…, ADAM, MultiplierFree(), training=TrainingScale.weak_force())`; `Traced.init_`, `Traced.param_groups` (ratios: width, experts, depth, batch, tokens) into `torch.optim.AdamW` | engine per group; base β (0.9, 0.95), ε 1e-8, wd 0.1 at the proxy; no clipping (the theory says nothing about it) | base lr on the proxy only |

Schedule for every arm: linear warmup over 2% of steps, cosine to 10% of peak. lr grids are half-octave (×√2).
Engine runs log the derivation's `stated` assumptions and refuse to start if `derivation.issues` is non-empty or any
rule used is `Undetermined`.

## Stages

Batch B in sequences of 1024 tokens. "Grid" = 7 half-octave lr points, extended by 2 when the minimum is at an edge.
Seeds: 1 on the full grid, then seeds 2 and 3 on the best point and its two neighbours.

| stage | Llama | DeepSeek | arms | shows |
|---|---|---|---|---|
| **W** width | d ∈ {256, 512, 1024, 2048}, L 8 | d ∈ {256, 512, 1024, 2048}, L 2 | all | (a) landscapes vs width |
| **L** depth | L ∈ {4, 8, 16, 32} at d_L | L ∈ {1, 2, 4, 8} at d_L | all | (a) landscapes vs depth |
| **D** duration | proxy at ¼, 1, 4 × its tokens | — | SP, Engine | duration rule check |
| **P** proxy | d 512, L 8, 20 tok/param, B 128; grid of 9 × 3 seeds | d 512, L 2, same | SP(=μP at proxy), Engine | the only tuning of SP-transfer, μP, Engine |
| **T** target | see budget table, 20 tok/param, B 256 / 512 | see budget table | all | (b) final loss, (c) tuning compute |

W and L use fixed B = 256 and fixed tokens D_W per variant (pure width / depth transfer). In T, the engine transfers
width, depth, batch and duration at once from P. Target runs: Engine 3 seeds at the P optimum; SP tuned 5 grid
points × 1 seed centred on the W/L trend, then 2 more seeds at its best; SP-transfer (P's SP optimum) 1 seed; μP
transfer 1 seed.

## Deliverables and analysis

- (a) Val loss vs log₂ lr per width / depth / duration for each arm; optimum location (parabola fit in log lr over
  the best point ± 1, seeds averaged) and its drift slope per arm.
- (b) Test loss at the target: Engine (3-seed mean ± range) vs best tuned SP (3 seeds), SP-transfer, μP-transfer.
- (c) Tuning GPU-hours per arm: the P sweep for the transfer arms; the target sweep for tuned SP (landscapes are
  evidence, not tuning, and are counted for no arm).
- Claim rule: "Engine matches tuned SP" iff the 3-seed mean gap is within the larger seed range; otherwise the sign
  and size are reported. A diverged run counts as loss = ∞ in the landscape and is plotted as such.

## Compute (GPU-hours, H100-class GH200, 989 TF bf16 peak)

FLOPs/token = 6·(non-embedding + head params) + 6·L·T·d (Llama) / + 42·L·T·d (DeepSeek, materialised attention).
Assumed MFU: Llama 25% (d ≤ 512), 35% (1024), 40% (≥ 2048); DeepSeek half of that. Tokens = 20 × total params
(embeddings included). The 15% contingency covers grid extensions, failed and requeued jobs.

| variant | D_W | d_L (Ll / DS) | T Llama | T DeepSeek | W | L | D | P | T | total (+15%) | days on 32 GPUs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small (no μP) | 1.05B | 512 / 512 | d1024 L16, 280M, 5.6B tok, B256 (7 h/run) | d1024 L4, 234M, 4.7B, B256 (10 h) | 248 | 167 | 74 | 78 | 178 | **860** | 1.1 |
| medium | 2.1B | 1024 / 512 | d2048 L24, 1.27B, 25B, B512 (130 h) | d1536 L6, 594M, 12B, B512 (58 h) | 743 | 708 | 74 | 78 | 2260 | **4400** | 5.8 |
| large | 4.2B | 1024 / 1024 | d2560 L32, 2.47B, 49B, B512 (503 h) | d2048 L8, 1.24B, 25B, B512 (263 h) | 1484 | 2088 | 74 | 78 | 9188 | **14900** | 19 |

Each run uses whole nodes (4 GPUs). Jobs stop at 12 h: they checkpoint on SIGUSR1 (sent 10 min before the limit)
and every 30 min, and requeue themselves; resume restores model, optimizer, RNG and data position exactly.

## Changes after submission

(none)
