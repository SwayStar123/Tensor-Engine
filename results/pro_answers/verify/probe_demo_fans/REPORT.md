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
- Deviations (memory): the trace's graph-equals-model check is off at V 50304. The trace example is one sequence, not 8.
  `check_trace.py` passes the check with one sequence at V 1024 and V 4096 (`unresolved []`, 39 groups). Its comparison
  against an 8-sequence trace was OOM-killed at 15 GB both times, so "trace size leaves the groups unchanged" is
  **not checked** here.
- Runs were resumed after two worker restarts. A killed run was rerun from update 0 (`run_tail.sh`), never spliced.

## Calibration

- `calibrate.py` (logs `calibrate*.log`). The Gram form equals the answer's position-space estimator to 1e-12.
  On the i.i.d. Gaussian null it gives P_eff ≈ P_x ≈ P (above any width), ρ² within 1 SE of 0 and χ within its SE of 0,
  so P_Ḡ is unbounded. Planted K = 32 recovers 32 on every estimator. Planted K = 4096 recovers P_x 4060 and P_Ḡ
  4100–4700 inside its band, with P_eff_in 3500–3700 (finite P/K). The side test fires both ways.
- At widths 512 and 1024 a null P_Ḡ band can reach down to 137, but its top is unbounded, so the side test calls it
  undet, never past.
- Planted network control (`u256_s1`, uniform ids, t = 0, width 256): in-batch P_eff 1.0–4.4·10⁴ on Q/K/V/MLP and
  head reads (138–208 on `wo`). Side **before** on 25 of 29 reads; the other 4 are undet because their band bottom
  dips below 256. The probe can report fans above the width on the shipped path, and real text at the same step reads
  **past** on every read.

## Result: read × update → P_eff_in (median over 3 seeds) / fan band / side

Cells: median in-batch P_eff over 3 seeds; then the highest fan (band top over seeds). Reads grouped where they agree.
Per read, per seed: `logs/tables.md`. Every cell at t = 1 is **past** at every width.

| read | width | t=1 | t=8 | t=16 | t=32 |
|---|---|---|---|---|---|
| blocks 1–3 Q/K/V/MLP, head | 256 | 37–54; ≤ 93 | 1–16; ≤ 43 (b2.wk: one seed's band unbounded → undet) | 1–6; ≤ 14 | 1–6; ≤ 14 |
| | 512 | 36–53; ≤ 89 | 1–15; ≤ 33 | 1–6; ≤ 19 | |
| | 1024 | 36–50; ≤ 82 | 1–11; ≤ 24 | 1–5; ≤ 20 | |
| all `wo`, block-0 `w2` | 256 / 512 / 1024 | 4–44; ≤ 74 | 1–7; ≤ 11 | 1–7; ≤ 27 | 1–10; ≤ 20 |
| block-0 `w1`/`w3` | 256 | 50; ≤ 81 | 19–22; ≤ 36 | 19–20; ≤ 81 | 119–121; ≤ 281 (undet for `w1`) |
| | 512 | 48; ≤ 77 | 23–26; ≤ 44 | 20–21; ≤ 45 | |
| | 1024 | 46; ≤ 72 | 20–24; ≤ 40 | 20; ≤ 49 | |
| block-0 `wq`/`wk`/`wv` | 256 | 34–43; ≤ 74 | 56–110; ≤ 307 (`wq` undet) | 46–54; ≤ 281 (`wq` undet) | 45–302; ≤ 1068 (`wq` undet) |
| | 512 | 35–47; ≤ 75 | 81–164; ≤ 263, `wv` unbounded (undet) | 36–65; ≤ 352 | |
| | 1024 | 34–44; ≤ 72 | 45–83; ≤ 184 | 45–62; ≤ 2576 (`wq`, `wv` undet) | |

- Blocks 1–3 and the head collapse as in the answer's §8.3. Over all t ≥ 8 probes at every width and seed: top
  eigen-share of the held-out input covariance 0.25–1.00 (median 0.84; 0.05 at t ≤ 2), unweighted P_x median 1.4
  (max 15), P_Ḡ 1.0–13. The step-1 fan h ≈ 50–90 falls to ≤ 20 by t = 16 at every width. The collapse is
  width-independent within seed scatter.
- Block 0's `wq`/`wk`/`wv` (pure token-embedding reads) do not collapse. At t ≥ 8: unweighted P_x 125–132, eigen-share
  0.04–0.05, P_Ḡ 27–405, cotangent-weighted P_x 35–4900. ρ² swings between O(10–500) and the noise floor (e.g. width
  1024, t = 16, seed 2: ρ² 0.14 ± 0.30, P_eff_in 842, fan up to 2576). Their fans sit at ~40–300 with noise-limited
  excursions to 10³.
- Block-0 `w1`/`w3` read token embedding plus block-0 attention and collapse only partly: eigen-share 0.05–0.20,
  unweighted P_x 23–121, P_Ḡ 7.5–150. They fall to ~20–50 by t = 8–16, then return to ~120–280 at width 256, t = 32.
- Losses match across widths (t = 16: 7.5–7.9), so no run diverged.

## Decision

**From step 1 on, every read at every probed width (256, 512, 1024) is past its crossover, except block 0's token
readers at t ≥ 8.** Block 0's `wq` is undet at 256 (t = 8, 16, 32) and 1024 (t = 16), `wv` at 512 (t = 8) and 1024
(t = 16), and `w1` at 256 (t = 32). Outside block 0, one cell is undet: b2.wk at 256, t = 8, where one seed's P_Ḡ band
is unbounded.

On the answer's plateau bounds (§3.5, §5.3: F secant h ≤ 128, Q secant h ≤ 57, local "none" h ≤ 51):
- Blocks 1–3, the head, all `wo` and block-0 `w2`: from t = 8, fans ≤ 43 at every width (one undefined band at 256);
  from t = 16, ≤ 27. That is inside tau under F and under Q, and passes the rule's local test. This confirms V3 / D2's
  collapse clause at the demo shape for these reads, from step 8.
- Block 0's token-input readers (`wq`, `wk`, `wv`; and `w1`/`w3` at t = 32 at width 256): fans 40–300 with excursions to
  10³. They are outside the Q bound and often outside the F bound, and the probe does not resolve their side of width at
  every step. D2's second clause fails on h. Whether it holds through negligible weight in the optimum is not measured here.

Decision for the width-drift registration: the trained collapse holds at the demo shape for 24 of 29 reads per width:
blocks 1–3, the head, every `wo` and block-0 `w2`. The demo's drift is inside tau if and only if block 0's token-input
readers carry negligible weight in the lr optimum. That premise is not derivable from this probe, so the registration
stays **undetermined**, with the answer's interval. The demo shape removes every other reason for a drift.

Open:
- (1) Block 0's token-input readers in training: no collapse mechanism (they read token embeddings, not the stream),
  and ρ² near the noise floor at some steps. A law for their trained fan, and their weight in the optimum, are open (O1, O6).
- (2) Width 512 and 1024 stop at t = 16. Width 256's t = 32 shows block-0 `w1`/`w3` rising again, unchecked at wider widths.
- (3) The 8-sequence trace equality is not checked (memory).
- (4) One shard's window order, not the demo's shard list (O8).
