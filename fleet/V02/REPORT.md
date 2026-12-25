# F200-V02 report: measured P_eff of the release replicas' sign reads

Status: DONE (with two deviations from PREREG.md, below). master bbf02df, CPU, 16 GB VM. Not reviewed.

## Headline
At the gate's base build (width 64, batch 2 x seq 64 = 128 uses) `finite_width.counted` declares P_eff = 128 for
every dense read (64 for routed tables), not 700-3,900. Measured in-batch P_eff at init is below 128 on all 75
measured `nn.Linear` reads, by 3.3 SE or more (8 seeds): typically 65-115 (1.1-2x low), 37-54 for the
fan-32 latent reads (`wq_b`, Kimi `w_up`) and Kimi's head, 30-35 for DeepSeek's mHC `fn` reads, 22-26 for DeepSeek
`wo_b` and 14 for Kimi MLA `wo`. Steps 8 and 32 change little (DeepSeek `wo_b` falls to 16-19). 22 reads meet the
preregistered "audit confirmed" bar (> 3 SE and > 2x).

The audit's pairing is a misreading: in `docs/findings_log.md` (2026-11-23) "wo 11-48 against 700-3,900 for the
others" are both *measured* values at the proxy shape; neither is a `counted` value. What reproduces here is the
`wo` outlier (14-26 against counted 128) and a general 1.4-2x shortfall.

## Meetings (h = pi P_eff / 2 - 1, over the read's base fan-in n)
| read class | n | counted meeting / n | measured meeting / n (steps 0-32) |
|---|---|---|---|
| dense, fan 64 (Q/K/V lifts, gates, routers, shared w1/w3) | 64 | 3.13 | 1.5-2.8 |
| heads | 64 | 3.13 | 1.1-1.9 |
| shared down / w2 | 32 | 6.25 | 3.6-5.2 |
| latent `wq_b`, Kimi `w_up` | 32 | 6.25 | 1.8-2.5 |
| DeepSeek `wo_b` | 32 | 6.25 | 0.8-1.2 |
| Kimi MLA `wo` | 64 | 3.13 | 0.32-0.33 |
| DeepSeek mHC / collapse `fn` | 256 | 0.78 | 0.16-0.21 |

Every measured meeting sits under its counted one. The counted meetings (0.78-6.25x) put the reads' crossovers
inside the gate's 1x-8x widths; measured, most dense meetings are at 1.5-2.8x, `wo_b` at about 1x, and `wo` and
`fn` are already past their meeting at the base width (0.2-0.3x). So a sweep "past 6.25x" is past every measured
meeting too, but the 1x-4x rows are read on the wrong side for `wo`, `wo_b`, `fn` and partly for the fan-32 reads
if the counted value places them. This holds only if P_eff stays fixed along width, which was not measured here.

## Control
i.i.d. Gaussian read, T = 128 (counted = 1/T): in-batch 1/P_eff 0.007920 +- 0.000058 (n = 64) and 0.007829 +-
0.000017 (n = 256) against 0.0078125 (+1.8, +0.9 SE); fresh 0 within 0.6 SE; shipped `from_kernels` +0.6, +1.2 SE.

## Other readings
- Fresh P_eff is finite everywhere (160-575 for most fan-64 reads, 43-46 for `fn`, 20-35 for `wo`/`wo_b`): a fresh
  batch shares tokens (vocab 256, 128 uses) and any common input direction with the step's batch. For `fn` and `wo`
  fresh is only 1.3-1.5x the in-batch value: their coherence is mostly a shared direction, not own-use overlap.
- The shipped kernel estimate agrees with the sign-step one except on post-activation inputs (`shared_down`, `w2`,
  `o_proj`: 44-68 against 75-114) and `fn` (40-44 against 31-34): non-Gaussian inputs, where the two differ.

## Deviations from PREREG.md
1. Kimi K3 ran at depth 1, not 2: at depth 2 `Traced.init_` refuses its rules ("undetermined past crossover at
   depth an underived ratio"). `counted` was taken at the same depth (128 for every measured read).
2. `Traced.apply_multipliers` is called before `init_` (DeepSeek's plan requires it); stack siblings are found by
   the path's first block index.

## Not measured
Raw-`nn.Parameter` reads (per-head Q/K/V, `wo_a`, routed expert tables: counted 64) and Kimi's depth reads
(bracket 1-128/256). DeepSeek's `indexer.wq` / `indexer.weights` got no cotangent and have no row. Width
dependence of P_eff, real text, other batch shapes, more than 32 steps. Synthetic task only (target = a fixed
permutation of the token; final loss 0.6-1.0 from 5.5).

## Reproduce
`pip install -e '.[torch,dev]'`, `python tools/build_core.py`, then
`PYTHONPATH=. python fleet/V02/peff.py control|deepseek_v41|kimi_k3 [--depth 1] --seeds 8 --out X.json`,
`python fleet/V02/table.py X.json`. P_eff = 1 / mean over seeds of 1/P_eff; z = (measured - counted 1/P_eff) / SE.

## DeepSeek-V4.1 (depth 2, 8 seeds)
| module | n | uses | counted | in-batch P_eff @0 / 8 / 32 | z @0 | fresh P_eff @0 / 8 / 32 | kernel @0 | meeting / n: counted | measured @0 / 8 / 32 |
|---|---|---|---|---|---|---|---|---|---|
| enc.0.attn.hc.fn | 256 | 128 | 128 | 32.6 / 34.0 / 34.7 | +41.0 | 45.3 / 46.1 / 44.3 | 41.5 | 0.78 | 0.20 / 0.20 / 0.21 |
| enc.1.attn.hc.fn | 256 | 128 | 128 | 32.8 / 32.5 / 33.3 | +32.8 | 45.7 / 43.3 / 43.1 | 42.1 | 0.78 | 0.20 / 0.20 / 0.20 |
| enc.0.attn.body.wq_a | 64 | 128 | 128 | 80.2 / 83.0 / 90.0 | +13.3 | 270.2 / 242.5 / 225.4 | 82.4 | 3.13 | 1.95 / 2.02 / 2.19 |
| enc.1.attn.body.wq_a | 64 | 128 | 128 | 77.2 / 76.4 / 84.3 | +11.7 | 263.8 / 224.6 / 226.1 | 78.7 | 3.13 | 1.88 / 1.86 / 2.05 |
| enc.0.attn.body.wq_b | 32 | 128 | 128 | 37.4 / 36.3 / 37.8 | +13.7 | 51.8 / 50.4 / 49.7 | 37.0 | 6.25 | 1.81 / 1.75 / 1.83 |
| enc.1.attn.body.wq_b | 32 | 128 | 128 | 42.6 / 37.2 / 41.2 | +25.8 | 60.8 / 55.1 / 54.6 | 41.8 | 6.25 | 2.06 / 1.79 / 1.99 |
| enc.0.attn.body.wkv | 64 | 128 | 128 | 84.0 / 80.4 / 84.2 | +7.6 | 274.1 / 304.7 / 243.1 | 87.1 | 3.13 | 2.05 / 1.96 / 2.05 |
| enc.1.attn.body.wkv | 64 | 128 | 128 | 83.3 / 84.6 / 77.2 | +9.5 | 262.5 / 293.2 / 228.9 | 82.3 | 3.13 | 2.03 / 2.06 / 1.88 |
| enc.0.attn.body.wkv_c | 64 | 128 | 128 | 91.6 / 91.9 / 86.7 | +8.2 | 298.1 / 284.8 / 234.6 | 92.3 | 3.13 | 2.23 / 2.24 / 2.11 |
| enc.1.attn.body.wkv_c | 64 | 128 | 128 | 81.4 / 83.2 / 88.2 | +15.0 | 229.8 / 229.8 / 214.6 | 84.1 | 3.13 | 1.98 / 2.03 / 2.15 |
| enc.0.attn.body.wgate_c | 64 | 128 | 128 | 83.1 / 81.1 / 91.0 | +8.0 | 255.6 / 314.4 / 247.1 | 83.7 | 3.13 | 2.02 / 1.97 / 2.22 |
| enc.1.attn.body.wgate_c | 64 | 128 | 128 | 84.0 / 82.2 / 82.4 | +7.5 | 213.7 / 204.4 / 226.2 | 84.8 | 3.13 | 2.05 / 2.00 / 2.01 |
| enc.0.attn.body.out.wo_b | 32 | 128 | 128 | 26.0 / 19.9 / 18.6 | +33.5 | 34.3 / 27.5 / 25.4 | 25.0 | 6.25 | 1.24 / 0.95 / 0.88 |
| enc.1.attn.body.out.wo_b | 32 | 128 | 128 | 23.3 / 20.9 / 19.4 | +18.4 | 35.2 / 31.3 / 25.8 | 22.7 | 6.25 | 1.11 / 0.99 / 0.92 |
| enc.0.moe.hc.fn | 256 | 128 | 128 | 34.3 / 33.1 / 33.2 | +23.8 | 44.6 / 44.1 / 44.4 | 44.4 | 0.78 | 0.21 / 0.20 / 0.20 |
| enc.1.moe.hc.fn | 256 | 128 | 128 | 33.2 / 32.2 / 32.5 | +59.2 | 44.6 / 45.5 / 43.1 | 42.3 | 0.78 | 0.20 / 0.19 / 0.20 |
| enc.0.moe.body.router | 64 | 128 | 128 | 81.7 / 78.0 / 78.4 | +4.6 | 229.9 / 231.8 / 187.5 | 81.7 | 3.13 | 1.99 / 1.90 / 1.91 |
| enc.1.moe.body.router | 64 | 128 | 128 | 73.3 / 67.2 / 81.9 | +6.5 | 218.6 / 174.2 / 230.7 | 75.5 | 3.13 | 1.78 / 1.63 / 1.99 |
| enc.0.moe.body.shared_gate | 64 | 128 | 128 | 80.5 / 73.2 / 80.9 | +8.3 | 247.9 / 240.0 / 213.2 | 78.9 | 3.13 | 1.96 / 1.78 / 1.97 |
| enc.1.moe.body.shared_gate | 64 | 128 | 128 | 77.3 / 74.1 / 78.3 | +11.5 | 262.2 / 228.3 / 194.9 | 77.2 | 3.13 | 1.88 / 1.80 / 1.91 |
| enc.0.moe.body.shared_up | 64 | 128 | 128 | 80.2 / 74.4 / 84.0 | +11.2 | 261.9 / 263.8 / 245.7 | 80.3 | 3.13 | 1.95 / 1.81 / 2.05 |
| enc.1.moe.body.shared_up | 64 | 128 | 128 | 79.0 / 72.6 / 80.3 | +20.9 | 256.8 / 222.0 / 208.8 | 78.6 | 3.13 | 1.92 / 1.77 / 1.95 |
| enc.0.moe.body.shared_down | 32 | 128 | 128 | 80.6 / 88.5 / 94.2 | +6.9 | 221.0 / 361.7 / 274.8 | 51.6 | 6.25 | 3.92 / 4.31 / 4.59 |
| enc.1.moe.body.shared_down | 32 | 128 | 128 | 79.4 / 75.7 / 93.7 | +5.2 | 250.0 / 251.3 / 206.4 | 48.9 | 6.25 | 3.87 / 3.69 / 4.57 |
| enc_collapse.fn | 256 | 128 | 128 | 32.6 / 34.4 / 34.0 | +30.2 | 44.8 / 41.9 / 45.7 | 40.5 | 0.78 | 0.20 / 0.21 / 0.20 |
| wkv_global | 64 | 128 | 128 | 80.8 / 82.3 / 80.8 | +8.1 | 244.5 / 229.5 / 195.9 | 80.0 | 3.13 | 1.97 / 2.00 / 1.97 |
| dec.0.attn.hc.fn | 256 | 128 | 128 | 31.9 / 32.0 / 32.3 | +23.5 | 44.8 / 43.6 / 44.7 | 40.4 | 0.78 | 0.19 / 0.19 / 0.19 |
| dec.1.attn.hc.fn | 256 | 128 | 128 | 32.2 / 30.7 / 32.1 | +84.6 | 45.0 / 42.6 / 43.0 | 41.3 | 0.78 | 0.19 / 0.18 / 0.19 |
| dec.0.attn.body.wq_a | 64 | 128 | 128 | 79.0 / 76.4 / 78.8 | +15.6 | 212.2 / 221.1 / 173.4 | 78.1 | 3.13 | 1.92 / 1.86 / 1.92 |
| dec.1.attn.body.wq_a | 64 | 128 | 128 | 76.3 / 76.1 / 78.8 | +11.2 | 237.8 / 248.1 / 197.1 | 77.0 | 3.13 | 1.86 / 1.85 / 1.92 |
| dec.0.attn.body.wq_b | 32 | 128 | 128 | 37.2 / 38.8 / 39.4 | +17.7 | 55.9 / 56.2 / 52.5 | 37.7 | 6.25 | 1.80 / 1.87 / 1.90 |
| dec.1.attn.body.wq_b | 32 | 128 | 128 | 38.6 / 36.6 / 37.8 | +18.0 | 53.5 / 53.6 / 51.8 | 39.1 | 6.25 | 1.86 / 1.76 / 1.82 |
| dec.0.attn.body.wkv | 64 | 128 | 128 | 87.0 / 80.0 / 74.4 | +7.6 | 246.7 / 259.6 / 196.6 | 82.2 | 3.13 | 2.12 / 1.95 / 1.81 |
| dec.1.attn.body.wkv | 64 | 128 | 128 | 77.1 / 76.4 / 74.4 | +11.1 | 216.5 / 214.2 / 238.2 | 78.2 | 3.13 | 1.88 / 1.86 / 1.81 |
| dec.0.attn.body.out.wo_b | 32 | 128 | 128 | 21.9 / 21.2 / 18.9 | +13.4 | 29.4 / 28.8 / 24.0 | 21.6 | 6.25 | 1.05 / 1.01 / 0.89 |
| dec.1.attn.body.out.wo_b | 32 | 128 | 128 | 21.8 / 18.0 / 16.2 | +25.9 | 30.9 / 27.2 / 21.5 | 21.0 | 6.25 | 1.04 / 0.85 / 0.77 |
| dec.0.moe.hc.fn | 256 | 128 | 128 | 32.3 / 31.1 / 32.7 | +39.6 | 44.5 / 44.0 / 44.2 | 41.0 | 0.78 | 0.19 / 0.19 / 0.20 |
| dec.1.moe.hc.fn | 256 | 128 | 128 | 31.6 / 30.6 / 31.6 | +38.8 | 43.1 / 43.1 / 42.9 | 39.8 | 0.78 | 0.19 / 0.18 / 0.19 |
| dec.0.moe.body.router | 64 | 128 | 128 | 74.8 / 76.6 / 84.2 | +3.3 | 346.5 / 241.8 / 241.9 | 71.5 | 3.13 | 1.82 / 1.86 / 2.05 |
| dec.1.moe.body.router | 64 | 128 | 128 | 65.7 / 64.8 / 78.4 | +7.6 | 169.7 / 159.8 / 215.7 | 72.1 | 3.13 | 1.60 / 1.57 / 1.91 |
| dec.0.moe.body.shared_gate | 64 | 128 | 128 | 76.0 / 72.1 / 77.4 | +10.2 | 241.8 / 233.2 / 189.8 | 73.6 | 3.13 | 1.85 / 1.76 / 1.89 |
| dec.1.moe.body.shared_gate | 64 | 128 | 128 | 74.4 / 69.0 / 74.8 | +16.6 | 236.9 / 181.2 / 175.5 | 74.1 | 3.13 | 1.81 / 1.68 / 1.82 |
| dec.0.moe.body.shared_up | 64 | 128 | 128 | 73.4 / 70.4 / 78.9 | +7.6 | 224.5 / 211.3 / 210.0 | 74.5 | 3.13 | 1.79 / 1.71 / 1.92 |
| dec.1.moe.body.shared_up | 64 | 128 | 128 | 74.2 / 69.7 / 77.9 | +13.0 | 231.5 / 197.7 / 208.5 | 73.9 | 3.13 | 1.80 / 1.69 / 1.90 |
| dec.0.moe.body.shared_down | 32 | 128 | 128 | 74.6 / 86.9 / 80.7 | +4.2 | 245.0 / 334.6 / 190.2 | 46.8 | 6.25 | 3.63 / 4.23 / 3.93 |
| dec.1.moe.body.shared_down | 32 | 128 | 128 | 78.6 / 86.0 / 92.9 | +8.6 | 257.5 / 220.2 / 185.5 | 56.9 | 6.25 | 3.83 / 4.19 / 4.53 |
| collapse.fn | 256 | 128 | 128 | 30.5 / 27.0 / 31.9 | +21.4 | 44.1 / 38.8 / 41.3 | 39.0 | 0.78 | 0.18 / 0.16 / 0.19 |
| head | 64 | 128 | 128 | 65.9 / 63.8 / 76.4 | +10.9 | 162.2 / 156.9 / 163.7 | 67.4 | 3.13 | 1.60 / 1.55 / 1.86 |

48 modules; counted / measured P_eff at step 0: min 1.40, median 1.72, max 5.88; 18 below counted by > 3 SE and > 2x.
not measured (no nn.Linear): enc.0.attn.body.out.wo_a, enc.0.moe.body.w_gate, enc.0.moe.body.w_up, enc.0.moe.body.w_down, dec.0.attn.body.out.wo_a, dec.0.moe.body.w_gate, dec.0.moe.body.w_up, dec.0.moe.body.w_down
final loss per seed: 0.68, 0.64, 0.61, 0.60, 0.65, 0.59, 0.67, 0.71

## Kimi K3 (depth 1, 8 seeds)
| module | n | uses | counted | in-batch P_eff @0 / 8 / 32 | z @0 | fresh P_eff @0 / 8 / 32 | kernel @0 | meeting / n: counted | measured @0 / 8 / 32 |
|---|---|---|---|---|---|---|---|---|---|
| blocks.0.layers.0.mixer.b_proj | 64 | 128 | 128 | 92.4 / 91.8 / 81.3 | +3.4 | 229.7 / 317.9 / 209.9 | 83.7 | 3.13 | 2.25 / 2.24 / 1.98 |
| blocks.0.layers.0.mixer.f_down | 64 | 128 | 128 | 80.4 / 83.2 / 94.1 | +7.4 | 260.0 / 321.0 / 227.9 | 78.8 | 3.13 | 1.96 / 2.03 / 2.29 |
| blocks.0.layers.0.mixer.g_proj | 64 | 128 | 128 | 87.4 / 84.9 / 85.9 | +9.3 | 258.7 / 289.0 / 239.0 | 88.2 | 3.13 | 2.13 / 2.07 / 2.09 |
| blocks.0.layers.0.mixer.o_proj | 64 | 128 | 128 | 113.8 / 101.6 / 99.4 | +5.5 | 575.3 / 522.3 / 543.3 | 68.3 | 3.13 | 2.78 / 2.48 / 2.42 |
| blocks.0.layers.0.moe.w_down | 64 | 128 | 128 | 81.4 / 81.3 / 87.7 | +11.8 | 312.8 / 329.4 / 280.0 | 80.5 | 3.13 | 1.98 / 1.98 / 2.14 |
| blocks.0.layers.0.moe.router | 64 | 128 | 128 | 89.3 / 76.6 / 74.8 | +4.3 | 302.0 / 215.1 / 230.0 | 87.9 | 3.13 | 2.18 / 1.86 / 1.82 |
| blocks.0.layers.0.moe.w_up | 32 | 128 | 128 | 52.3 / 45.1 / 49.3 | +20.2 | 87.2 / 77.5 / 89.8 | 51.2 | 6.25 | 2.53 / 2.18 / 2.39 |
| blocks.0.layers.0.moe.shared.0.w1 | 64 | 128 | 128 | 83.5 / 78.8 / 85.7 | +8.6 | 327.5 / 352.4 / 257.3 | 82.3 | 3.13 | 2.03 / 1.92 / 2.09 |
| blocks.0.layers.0.moe.shared.0.w3 | 64 | 128 | 128 | 81.7 / 81.9 / 82.6 | +10.8 | 322.1 / 331.6 / 231.1 | 81.5 | 3.13 | 1.99 / 1.99 / 2.01 |
| blocks.0.layers.0.moe.shared.0.w2 | 32 | 128 | 128 | 85.2 / 77.6 / 106.0 | +4.8 | 321.4 / 275.3 / 234.7 | 51.4 | 6.25 | 4.15 / 3.78 / 5.17 |
| blocks.0.layers.0.moe.shared.1.w1 | 64 | 128 | 128 | 79.7 / 80.7 / 85.7 | +7.8 | 295.6 / 314.9 / 256.4 | 80.5 | 3.13 | 1.94 / 1.97 / 2.09 |
| blocks.0.layers.0.moe.shared.1.w3 | 64 | 128 | 128 | 80.2 / 80.2 / 85.0 | +8.0 | 318.4 / 265.6 / 279.5 | 81.4 | 3.13 | 1.95 / 1.95 / 2.07 |
| blocks.0.layers.0.moe.shared.1.w2 | 32 | 128 | 128 | 77.6 / 90.4 / 107.1 | +4.4 | 306.4 / 299.1 / 342.8 | 44.0 | 6.25 | 3.78 / 4.41 / 5.23 |
| blocks.0.layers.1.mixer.wq_a | 64 | 128 | 128 | 72.8 / 63.5 / 70.6 | +10.7 | 221.8 / 157.2 / 193.7 | 73.0 | 3.13 | 1.77 / 1.54 / 1.72 |
| blocks.0.layers.1.mixer.wkv_a | 64 | 128 | 128 | 78.8 / 63.5 / 70.2 | +11.3 | 216.1 / 153.2 / 167.1 | 73.2 | 3.13 | 1.92 / 1.54 / 1.71 |
| blocks.0.layers.1.mixer.gate | 64 | 128 | 128 | 75.4 / 67.5 / 74.5 | +11.2 | 206.1 / 177.6 / 185.0 | 75.8 | 3.13 | 1.84 / 1.64 / 1.81 |
| blocks.0.layers.1.mixer.wo | 64 | 128 | 128 | 14.3 / 13.6 / 13.7 | +11.9 | 31.7 / 23.2 / 19.5 | 13.6 | 3.13 | 0.33 / 0.32 / 0.32 |
| blocks.0.layers.1.moe.w_down | 64 | 128 | 128 | 68.3 / 63.2 / 73.1 | +8.4 | 166.6 / 163.2 / 182.0 | 68.8 | 3.13 | 1.66 / 1.54 / 1.78 |
| blocks.0.layers.1.moe.router | 64 | 128 | 128 | 73.3 / 67.9 / 83.3 | +9.2 | 222.7 / 181.8 / 213.3 | 69.6 | 3.13 | 1.78 / 1.65 / 2.03 |
| blocks.0.layers.1.moe.w_up | 32 | 128 | 128 | 49.7 / 48.4 / 51.9 | +15.9 | 101.4 / 84.6 / 93.8 | 50.9 | 6.25 | 2.41 / 2.34 / 2.52 |
| blocks.0.layers.1.moe.shared.0.w1 | 64 | 128 | 128 | 68.2 / 63.0 / 77.2 | +11.6 | 163.1 / 158.1 / 204.2 | 69.4 | 3.13 | 1.66 / 1.53 / 1.88 |
| blocks.0.layers.1.moe.shared.0.w3 | 64 | 128 | 128 | 68.0 / 65.8 / 76.7 | +9.4 | 169.8 / 167.6 / 193.4 | 68.6 | 3.13 | 1.65 / 1.60 / 1.87 |
| blocks.0.layers.1.moe.shared.0.w2 | 32 | 128 | 128 | 98.6 / 86.4 / 106.8 | +3.6 | 304.0 / 363.6 / 266.6 | 47.8 | 6.25 | 4.81 / 4.21 / 5.21 |
| blocks.0.layers.1.moe.shared.1.w1 | 64 | 128 | 128 | 69.1 / 64.2 / 77.9 | +11.8 | 192.5 / 147.7 / 211.3 | 69.0 | 3.13 | 1.68 / 1.56 / 1.90 |
| blocks.0.layers.1.moe.shared.1.w3 | 64 | 128 | 128 | 68.9 / 63.3 / 78.0 | +9.8 | 171.4 / 146.0 / 217.3 | 69.2 | 3.13 | 1.68 / 1.54 / 1.90 |
| blocks.0.layers.1.moe.shared.1.w2 | 32 | 128 | 128 | 84.9 / 81.7 / 94.9 | +7.5 | 345.1 / 280.1 / 267.1 | 57.2 | 6.25 | 4.14 / 3.98 / 4.63 |
| head | 64 | 128 | 128 | 53.8 / 44.6 / 60.1 | +7.8 | 99.7 / 81.9 / 117.3 | 54.4 | 3.13 | 1.31 / 1.08 / 1.46 |

27 modules; counted / measured P_eff at step 0: min 1.12, median 1.62, max 8.97; 4 below counted by > 3 SE and > 2x.
not measured (no nn.Linear): blocks.0.layers.0.mixer.wq, blocks.0.layers.0.mixer.wk, blocks.0.layers.0.mixer.wv, depth_read_1, blocks.0.layers.0.moe.w_gate, blocks.0.layers.0.moe.w_in, blocks.0.layers.0.moe.w_out, depth_read_2, blocks.0.layers.1.mixer.wq_b, depth_read_3, blocks.0.layers.1.moe.w_gate, blocks.0.layers.1.moe.w_in, blocks.0.layers.1.moe.w_out, depth_read_4
final loss per seed: 0.92, 0.89, 0.91, 0.87, 0.97, 0.91, 0.94, 0.97
