# Pre-registration: balanced-ray hybrid embedding lr (P136)

Question: in the 3:1 delta-rule hybrids, is the embedding's lr ratio to the matrices graph-determined (B's balanced ray
λ, or equal first-step movement), or is the engine right to leave it undetermined under one shared base constant?
Sources: `pro_prompts/P136_per_group_lr_ratios_in_hybrids.md`, `pro_answers/p136-{astra,fable}.txt` and the referee's
decisive-experiment design `pro_answers/verify/p136.md` (branch `pro-answers`). Committed and pushed before any
training run of this experiment. The only computation before this commit: `predict.py` (probes at init, no training),
two timing / reproduction runs of P132's uniform-ray optimum (dense / GDN / KDA prose, seed 0) and one planted
reparametrisation check on dense (below).

## Testbed (P132's, unchanged)

- `tiny.py`: P132's dense, GDN×3+attention and KDA×3+attention byte LMs (width 64, 4 layers), with width a parameter
  for tracing only. Primitives are current master's shipped `delta_rule`, `bounded_decay`, `short_conv`, `kimi.KDA`
  (execution code unchanged since P132's `b984aea`). Corpora prose / code read from a `b984aea` checkout.
- Training: Adam (0.9, 0.95), ε = 1e-8, batch 16, 300 steps, 5 % warmup, cosine to 10 %, float32. Loss: held-out
  validation CE on P132's 12 × 32 fixed windows.
- Reproduction: `run.train` reproduces P132's committed uniform-ray losses bit for bit (dense 2.393815795580546,
  GDN 2.37069704135259, KDA 2.2805097103118896, prose, seed 0).
- Engine path: tracing with the engine's RoPE marker (trace-only swap), `derive_for(·, ADAM)` +
  `parameterize(MultiplierFree)` give no unresolved issues on dense and KDA: the embedding's lr is width⁰, every matrix
  width⁻¹, eps and init power laws. Every factor is 1 at the base width, so the engine's shared base constant is
  P132's uniform ray. The frontend refuses the GDN mixer (an unsupported op in the trace); its arm is the same uniform
  ray by the same rule shape and is labelled untraced.

## Arms

Shared base D: every non-embedding parameter at lr D, the embedding at m·D.

- **Primary:** m ∈ {¼, ½, 1, 2, 4, 8, 16, 32} on the 4 hybrid cells (GDN, KDA × prose, code). Dense adds m = 64.
- **Secondary:** B's full balanced ray (α = 1, per tensor: embedding and per-head bias / scalar tensors ×51.1, short
  convs ×16, mlp_out ×0.33, other matrices ×1), on all 6 cells.
- **Planted control:** GDN/prose and KDA/prose with the embedding stored as 16·W and multiplied by 1/16 in the forward
  pass (`run.train(planted=1/16)`). The function is unchanged and the embedding's function-space step is 1/16 of its
  lr, so the optimum in m moves up by exactly 16 (up to Adam's ε). Check before registration: dense prose seed 0,
  planted m = 16 gives 2.3923 against unplanted m = 1 2.3938. Planted m ∈ {2, 8, 32}.

Every arm gets its own D: P132's uniform-ray D\* × √2^k, k ∈ {−1, 0, 1}, extended by half-octaves while the
tuning-seed mean is minimal at an edge (at most |k| = 4). Tuning seeds 0, 1, 2; D̂ = argmin of their mean. Held-out
evaluation: seeds 10–17 (8 paired seeds, init and batch order both from the seed) at D̂. Protocol code: `jobs.py`.

## Predictions (numbers fixed here)

| account | embedding multiplier m\* (hybrids) | source |
|---|---|---|
| λ (B, balanced ray) | 8 ≤ m\* ≤ 51 (51.1 coherent α = 1; 8 incoherent floor) | fable §4.3 |
| equal first-step movement | GDN/prose 1.56, GDN/code 3.32, KDA/prose 9.99, KDA/code 9.59 (dense 24.3, 28.3) | `predict.py` |
| committed P132 probes | m\* ≤ 2 (×2 worse than ×1 in 4/4 hybrid cells, single seed) | referee (d) |
| engine | m = 1 by default; ratios undetermined; regret of m = 1 small | `CLAUDE.md`, referee |

Equal movement on the embedding axis: m such that the embedding's first Adam step (sign of the minibatch gradient,
P132's 4 probes) at m·D\* moves the logits by as much as the median non-embedding group's first step at D\*, at init,
seed 0. Probe in **float32 with the default norm eps** (the training map). The float64 probe, P132's, gives GDN/prose
1.63, GDN/code 2.64, KDA 10.01 / 9.61, dense unchanged: the dtype matters for GDN/code only. Nearest grid points:
GDN 2 / 4, KDA 8 / 8, dense 32 / 32.

## Statistics and decision rules

L̄(arm) = mean held-out loss over the 8 seeds. A contrast X − Y is the mean of the 8 paired per-seed differences;
SE = SD/√8. z = contrast / SE. Each contrast also gets an exact sign-flip p (all 256 flips).

Per hybrid cell:

1. **λ:** C_λ = L̄(m=8) − L̄(m=2). PASS if z < −2, FAIL if z > +2, else unresolved.
2. **Equal movement:** C_eq = L̄(m = nearest grid point to the float32 m_eq) − L̄(m=1) (GDN 2 / 4, KDA 8 / 8).
   PASS if z < −2, FAIL if z > +2.
3. **Engine (shared base):** Δ(m) = L̄(m) − L̄(1) for each m ≠ 1. FAIL if some m has Δ(m) + 3·SE < −0.02 (some
   multiplier beats the shared constant by more than 0.02 nats at 3 SE, about 7 comparisons). Otherwise PASS. The
   point regret L̄(1) − min_m L̄(m) is reported (selection-biased low for the min).
4. **Secondary λ ray:** C_L1 = L̄(λ ray) − L̄(m=1). PASS if z < −2, FAIL if z > +2.

Across the 4 hybrid cells, an account is **supported** with ≥ 3 PASS and 0 FAIL, **refuted** with ≥ 3 FAIL, else
**mixed**. Power: P132's paired SD of 0.011–0.040 gives SE ≈ 0.004–0.014 with 8 seeds; the committed ×2 effects
(+0.006…+0.044) are at the edge of this, so 8 seeds rather than 6.

## Controls and nulls

- **Planted (detector can fire):** C_λ computed on the planted arms must have z < −2 in both planted cells. If not, the
  experiment cannot see an optimum at m ≥ 8 and every λ / equal-movement verdict is void. Also reported: planted
  m = 32 against unplanted m = 2 (same function-space step; should agree within ~0.002 per seed).
- **Natural positive control:** dense, where P132's free embedding optimum is 33–38×. λ and equal movement predict
  C_λ < 0 there; reported with z, not used for the hybrid verdict.
- **A/A null (calibration):** per cell, m = 1 at D̂(1) rerun on the held-out seeds with batch order 5000 + seed
  (same init). z_AA of that pair is the null of a contrast between two arms of equal expected loss. Calibrated if
  |z_AA| < 2 in ≥ 5 of 6 cells. The A/A SD is reported against the contrasts' SD.
- **Sign-flip null:** the exact sign-flip p of every contrast, reported beside z.

## Out of scope (stated)

B's L0 and K arms, the free reference from three starts, and the head-norm eps mechanism control of the referee's
design; any engine change. Results are a regression check of theory, never an input to the engine.
