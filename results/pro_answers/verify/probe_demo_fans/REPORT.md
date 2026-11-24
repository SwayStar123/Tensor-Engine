# Demo-shape kernel probe: is the dense demo past its sign-step crossover from step k on?

The check named in `HARD_crossover_demo-claude.txt` (branch `claude/modest-planck-s9gabm`) V5(b), D2 and O9: does the trained-Gram
collapse that §8.3 measured at CPU shape (S 128, B 8) also hold at the demo shape? Here, every read's fan is compared
with the width.

## Setup

- Shipped Engine arm: `plan.config("dense", "engine", width, centre lr, seed)`, `arms.build` (rendered init and groups),
  `torch.optim.AdamW(groups)` as `train.py`, release schedule (512-step cosine, 2% warmup), bf16 autocast. CPU, 4 threads.
- Demo shape: dense Llama, depth 4, head dim 64, S 1024, V 50304, B 256 × 1024 per update (32 micro-batches of 8,
  accumulated). Real text: FineWeb-Edu sample-100BT shard 000, GPT-2 BPE, crc32 train split, seeded window order
  (64M tokens; `tok.py`). The window order is over this shard, not the demo's shard list.
- Probe (`probe.py`, `stats.py`): the answer's estimators rewritten in Gram form, exact at the full batch (no position
  subsampling). Every update: in-batch P_eff (P300, the step's own batch). Full probes add ρ², P_x and P_Ḡ, with P_Ḡ's 2-SE band
  from a jackknife over four independent half batches (two from the training batch, two from a fresh one). P_x comes from a held-out
  batch of 64 sequences.
- Fan of one read at one probe: the band [min, max] over h_in = (π/2)P_eff_in − 1, h1 (T2 step-1 fresh form) and
  h_acc (T2.2 at T_eff 370), each evaluated at both ends of P_Ḡ's band. Side vs width d: **past** if every seed's
  band top < d, **before** if every seed's band bottom > d, else **undet**. `analyze.py` builds the tables.
- Runs: width 256, updates 0–32, full probes at t = 0, 1, 2, 4, 8, 16, 32 (t = weights after t updates). Widths 512
  and 1024: updates 0–16, full probes at t = 1, 8, 16. Three seeds each. No lr sweep, no convergence.
- Deviations (memory): the trace's graph-equals-model check is off at V 50304. The trace example is one sequence, not 8. `check_trace.py`
  checks both at a small vocabulary (log `logs/check_trace.log`).

## Calibration

- `calibrate.py` (logs `calibrate*.log`). The Gram form equals the answer's position-space estimator to 1e-12.
  On the i.i.d. Gaussian null it gives P_eff ≈ P_x ≈ P (above any width), ρ² within 1 SE of 0 and χ within its SE of 0,
  so P_Ḡ is unbounded. Planted K = 32 recovers 32 on every estimator. Planted K = 4096 recovers P_x 4060 and P_Ḡ
  4100–4700 inside its band, with P_eff_in 3500–3700 (finite P/K). The side test fires both ways.
- Planted network control (`u256_s1`, uniform ids, t = 0, width 256): fans 10³–10⁵ on every token or stream read,
  **before** on 25 of 29 reads (4 undet, from unbounded P_Ḡ bands). The probe can report fans above the width on the
  shipped path, and real text at the same step reads **past** on every read.

## Result: read × update → P_eff_in (median over 3 seeds) / fan band / side

FILLED_BELOW

## Decision

FILLED_BELOW
