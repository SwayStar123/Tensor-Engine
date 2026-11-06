# GPU validation queue: open runs

Open GPU runs that validate theory predictions (todo P1.8, P2.16, P2.17a-b).

## P1.8 Rerun key pre-fix results with 3 seeds
Everything before commit dc7c72e had embeddings at 1/sqrt(V): rerun geometry presets, calculus-derived transfer (incl.
SOAP's measured spread), depth coherence. Rerun `calculus_transfer` SOAP at base eps >= 1e-5: it ran at 1e-8
(eps / ||G||_F ~ 4e-9, below float32 resolution), so the measured spread (0.75, 0.2) and drift may be affected.
T7 (2026-10-03): the participation-ratio statistic itself does not depend on eps or dtype in the dense regime (float32
vs float64, damping 1e-8 vs 1e-5: identical to three digits); whether eps affected the drift measurement
(rank-deficient early steps) still needs the GPU transformer.

## P2.16 Weight-decay principle: wd-transfer GPU experiment
Theory done (2026-10-04: claim `weight_decay_equilibrium`, `parameterize(decay_radius=...)`; done.md "P2.16 weight
decay, theory"). The default reading "update" reproduces the old lr·wd invariant by arithmetic; only "init" carries the
equilibrium-radius principle. Open: the **wd-transfer GPU experiment** (spec in findings 2026-10-04 "Noise-scale claim
... (PR #3)", section C: widths 128-1024, arms update / init / no wd, 3 seeds). It validates a prediction (does the
tuned wd transfer under each reading?), it does not choose or fit a constant. **Default-reading decision, recorded:**
the default stays "update" until it runs; if "init" transfers and "update" drifts, flip the default (one line in
`parameterize`, regenerate the golden dumps), otherwise record that the fixed timescale is the principle.

## P2.17a Validate the frontier rules in training
GPU; after `frontier-arch` merges (done.md "GPU validation queue (2026-10-04 to 10-06)": V4 / V4.1 / K3 width, experts
axis, mHC depth run, findings 2026-10-06). Follow-ups:
- V4: extend the published grid at width 64 (optimum on the edge) and add a seed bootstrap of fitted optima and drift to
  the transfer reports; V4.1 / K3: wider grids (several optima on edges), K3 with a plain residual, the depth axis;
- mHC report (`experiments/frontier_mhc_depth.py`): compare "exact" rows with their prediction too (today only
  upper_only rows are checked), use a seed-sd-aware tolerance (a fixed 0.15 flags dB_own +0.25 ± 0.31 as exceeded), and
  explain the early-step mismatch of the exact rows (step 1: d_a_res -1.38 vs -½; agree by 300);
- mHC: make the mixing's contraction on the deviation subspace a structural input to the `hyper_stream_deviation`
  reading (it is `upper_only` today), retest with base_res ≥ 8 I or L ≥ 128, and run depth lr-transfer with and without
  the mixing's L^-½ (is a lazy mixing harmful?);
- LoRA: tune the width-1024 baselines (copied from 256), A's sphere radius x16 at a lower lr, a HyperP-pretrained base,
  a derivation of A's trained norm.
Original list:
- width transfer of update-RMS-matched Muon with one shared lr (the engine predicts drift ~ n^-1/2 for hidden matrices)
  against engine rules;
- transfer along the experts axis;
- Block AttnRes: no depth factor needed.

## P2.17b Larger and longer runs
Run 2026-10-06 at 25M parameters on TinyStories (findings): width transfer holds (small drift). Open: a larger text
corpus (TinyStories is the only one on disk). Earlier: every validation was width ≤ 1024, ≤ 3000 steps, on small
tasks. Pick one GPT-style run on real text that is as large and long as the single GPU allows. Check that transfer
holds there.
