# gnn_shampoo author notes (not shown to blind agents) — STATUS: FROZEN (shipped SHAMPOO)

Frozen at 36fae2e31 (`engine/commit.txt`), one runner job, exit=0. Same `model.py` as W7_gnn (copied) and the same
trace (layouts nodes BTF / edges BTSF / adj BTS, axes width (32, 64), depth (1, 2), 4 graphs per step); only the
descriptor changes: the shipped `tensor_engine.SHAMPOO` = `Chain(Kronecker(0.25, 0.25), "shampoo")`, unchanged (rank
"full" read off the traced counts, no block, no graft). No new refusal or crash; the model's trace concessions are
W7_gnn's (`../W7_gnn/author_notes.md`: dense adjacency, `message_in` stored as three blocks).

case.md's update is `calculus.Kronecker.execute` / `inverse_root` as in `../W7_vit_ls_shampoo/author_notes.md`
(EMAs with beta2, bias-corrected, eigh(stat + eps I) clamped below at eps, power -1/4 every 10 steps, vectors Adam,
decoupled decay first, betas (0.9, 0.99) = `torch_optim.DEFAULT_BETAS`; W7_gnn's AdamW used (0.9, 0.999)).

Premises translated from `engine/stated.txt`: `rank reading` + `lag lift`, `spectrum_sized_eps`,
`eigenbasis_diagonal_gradient`, `attained step magnitude`. The use counts in case.md are the engine's
(`rules.json` crossovers, `rank reading`): 24 for receiver / sender / update.0 / update.2, 144 for message_in.edge /
message_out (crossover at width ratio 4.5, i.e. n = 144: below it these two are fan-limited, and the table is the
above-crossover regime, which case.md says), 4 for readout.0; the encoders and readout.2 are capped by a fixed fan.
`eps below the trained gradient` (every parameter) is not given to the solver (it is the engine's own eps sizing).

## Knobs

None: no `factors.txt`, every multiplier 1, no `free=`. Residual L^-1 on `update.2` (init L^-1 n^-1/2, lr L^-1, wd L),
as under Adam.

## Engine output worth a look (not fixed)

- `stated.txt` lists `full_rank_gradient` ("rank R >= every fan") next to `rank reading`; the ViT Shampoo case does
  not state it, and every matrix here carries a `rank reading`. No parameter is named, and no eps in the table looks
  full-rank (message_out at 144 uses has the same eps as receiver at 24), so it reads as a premise stated but not
  used; I could not attribute it from the frozen files.
- `edge_encoder`: weight eps L^-1 n^-1 (Shampoo, eigenvalue units) vs bias eps L^(-1/2) n^-1 (Adam): both the
  incoherent L^-1/2 sum over layers that W7_gnn's notes flag, squared for the matrix.
- The 144-use matrices (`message_in.edge`, `message_out`) are fan-limited (rank 32, 64) at both trace widths; the
  frozen exponents are for n > 144. A solver reasoning at the given sizes would read rank ~ n there.
- Matrix eps are the squares of a singular-value reading: hidden n x n weights L^-2 (in-block) or 1 (`update.2`,
  `readout.0`), encoders n^-1, `readout.2.weight` n. lr * wd = 1 everywhere. Lint identical to W7_gnn's (2 gauge
  entries).
