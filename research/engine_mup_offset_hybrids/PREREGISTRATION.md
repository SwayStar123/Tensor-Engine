# Engine vs μP width drift on the GDN / KDA hybrids: preregistration (2026-11-18, before any ablation run)

Validation only; no engine change. Base: `research/transfer_compare` (harness, grids, seeds 0–2, its logged engine and
μP hybrid runs) and `research/engine_mup_offset` (the dense ablation). Models: GDN×3+attention and KDA×3+attention,
widths 64 → 128 → 256.

## Every difference between the arms (`coefficients.py`, `check.py`)

Width exponents of init and lr are equal for every parameter, including every delta-mixer group. Neither arm has a
multiplier or a free factor. Betas are equal. The engine has **no depth factor** on the hybrids: the hybrids are traced
with depth held, while dense is traced along depth and gets L⁻¹ on wo / w2. What differs:

| item | parameters | engine | μP |
|---|---|---|---|
| eps_shared | everything outside the delta mixers | 1e-8 × n⁻¹ (out: n⁰) | 1e-8 |
| eps_delta | every delta-mixer parameter | 1e-8 × n⁻¹; KDA f_down n^-½, f_up n^-3/2 | 1e-8 |
| conv | delta-mixer q/k/v_conv (heads, 16, 4) | base std 0.49–0.53 (module's randn/√4) | 0.02 |
| delta_proj | delta-mixer wq wk wv wo g_proj b_proj, GDN a_proj, KDA f_down f_up | base std 0.071–0.073 (kaiming-uniform, fan_in 64); KDA f_up 0.142 (fan_in 16) | 0.02 |
| tok | embedding | 0.993 (nn.Embedding N(0, 1)) | 0.02 |
| shared_proj | attention-block and every MLP matrix, unembedding | 0.072; w2 0.043 | 0.02 |

`check.py`: swapping all six turns the engine arm into the μP arm bitwise at widths 64 and 256 on both hybrids (init
tensors, lr, ε), and `variants.build` reproduces logged transfer_compare runs bitwise (engine GDN 64 2⁻⁸·⁵ seed 0:
0.24445090340029507; μP KDA 64 2⁻⁹·⁵ seed 0: 0.2323533062781027). So the list is complete and the logged runs are the
ablation's endpoints (`engine`, `all`).

ε (`eps_check.py`, engine arm, seed 0, widths 64–512, at init): every gradient RMS / ε ≥ 1e4 (smallest: KDA f_up 1.1e4,
f_down 2.1e4). The measured gradient exponents at init match the ε rule's, including f_up's n^-3/2 (its input is
f_down's output, Θ(n^-½) at init) and f_down's n^-½.

## What the existing data already says (not a prediction)

The quoted hybrid drift (−0.28 to −0.54) is measured from the **dense** 64 proxy. It is the sum of an architecture
shift at width 64 and a width drift inside the hybrid. In the engine arm the architecture shift also includes the
dense-only depth factor. Taking each hybrid's own width-64 optimum as the proxy (3-point parabola, transfer_compare's
estimator; joint seed bootstrap 16/84%):

| arch | arm | optimum 64 / 128 / 256 | width drift 128 | width drift 256 | dense-proxied drift 128 / 256 |
|---|---|---|---|---|---|
| GDN | engine | −7.61 / −8.57 / −8.55 | −0.97 [−1.04, −0.56] | −0.94 [−1.01, −0.49] | −0.38 / −0.35 |
| GDN | μP | −9.80 / −9.18 / −9.18 | +0.62 [+0.26, +0.81] | +0.62 [+0.41, +0.78] | +0.27 / +0.27 |
| KDA | engine | −8.25 / −8.48 / −8.73 | −0.23 [−0.30, −0.16] | −0.49 [−0.62, −0.46] | −0.28 / −0.54 |
| KDA | μP | −9.52 / −9.16 / −9.82 | +0.37 [+0.35, +0.43] | −0.30 [−0.32, −0.05] | +0.30 / −0.37 |

Δ width drift (engine − μP): GDN −1.32 / −1.45, KDA −0.60 / −0.28 octave. Warning signs on resolution:
- the engine's GDN 64 curve is bumpy, with per-seed best points at −8.5, −8.0 and −7.5, and leave-one-seed-out
  optima of −7.52, −7.56 and −8.25;
- μP's KDA drift reverses sign between 128 and 256 (+0.37 → −0.30);
- μP's KDA 256 curve lies within 0.005 nats over 1.5 octaves.

A 3-seed bootstrap has only 10 distinct resamples and understates the spread.

## Measurements

- **eps (paired).** The eps variant runs at the engine arm's best grid point of each cell (2 archs × 3 widths ×
  3 seeds), paired against the logged engine runs.
- **Stage 1.** Variants `delta` (eps_delta + conv + delta_proj) and `shared` (eps_shared + tok + shared_proj) on both
  hybrids, all three widths, seeds 0–2. `delta` + `shared` = `all` = μP. Proxy grid starts at −9 ± 1 octave; targets
  start at the variant's proxy grid best ± 0.5. Every grid extends until its best is interior.
- **Stage 2.** The group with the larger mean |Δ width drift| against the engine (over archs and widths) is split
  into its two init items: `conv` / `delta_proj`, or `tok` / `shared_proj`. Each runs on both hybrids. The other
  group is split too, if the budget allows.
- **Resolution check.** Seeds 3–5 at width 64 for `engine` and `all` on both hybrids, on their logged grids. This
  gives the proxy optimum's stability. The curvature check gives each optimum's predicted σ: 0.25 × SE(L(k−½) −
  L(k+½)) / (L(k−½) + L(k+½) − 2L(k)). From it, the smallest drift difference that 3 seeds resolve.

Per variant: proxy optimum, width drift and dense-proxied drift at 128 and 256, Δ against the engine (paired seed
bootstrap), and the regret the target's parabola predicts at the variant's own unrounded proxy optimum.

## Predictions

- **P1 eps: null.** Every paired |ΔCE| ≤ 1e-4 nats (gradient / ε ≥ 1e4 everywhere).
- **P2 resolution: 3 seeds do not resolve 0.25-octave drift differences on the hybrids.** The predicted σ of a
  width drift exceeds 0.1 octave in at least half of the (arch, arm, width) cells. With seeds 3–5 added, the engine's
  GDN 64 proxy optimum moves by ≥ 0.25 octave, toward lower lr. The GDN engine − μP gap then shrinks by ≥ 0.3 octave.
- **P3 shared init: small drift effect.** On dense the init constants moved the drift by ≤ 0.25 (only the
  embedding, at 256). `shared` moves the width drift by ≤ 0.3 octave on each hybrid and width. It moves the proxy
  optimum down by ≥ 0.5 octave, as on dense (init −1.17).
- **P4 delta mixer: the conv taps are the delta-mixer item that matters.** At 0.02 the taps are rewritten by Adam
  within a few hundred steps; at 0.5 they mostly keep their init. So `conv` moves the proxy optimum more than
  `delta_proj` does. Any resolved drift difference between `delta` and the engine comes mainly from `conv`. Low
  confidence on the sign.
- **P5 verdict: no engine rule wrong.** Whatever part of the excess survives the resolution check is a finite-width
  effect of O(1) base constants that the μP gauge takes from the module's own init: conv taps, embedding. It is not
  an exponent error. The delta-mixer ε rules are verified at init (above).

Falsifiers. P1 fails on any paired |ΔCE| > 1e-4. P5 fails if a swap changes the drift's **growth** from 128 to 256 by
> 0.3 octave at both hybrids (an exponent error grows with each doubling; an O(1) constant does not), or if the
resolution check leaves a resolved engine − μP gap that no swap moves.
