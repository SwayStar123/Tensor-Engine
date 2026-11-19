# Pre-registration: what selects the depth exponent α, executed on pre-norm, Block AttnRes and mHC

Committed and pushed before any measurement run (one smoke run per model, seed 99, L = 4, checked the harness).

## The derivation under test

A stream's per-step change is the sum of its L blocks' changes Δ_b. Write each as a common direction plus a
block-specific rest: the common share ρ is the norm-weighted mean pairwise cosine's square root,
ρ² = Σ_{b≠c} ⟨Δ_b, Δ_c⟩ / Σ_{b≠c} |Δ_b| |Δ_c|. Then |Σ_b Δ_b|² ≈ c² (ρ² L² + (1 − ρ²) L) for per-block changes of size
c (`rules.sum_gains`, claims.EQUICORRELATED_SUM, K_eff = 1 / ρ²). Keeping the stream's change within its start
(maximal: Θ(1)) gives

  c ∝ (ρ² L² + (1 − ρ²) L)^-1/2.

- If ρ² falls as L^-β (β ∈ [0, 1]), the branch factor is L^-α with α = max(1 − β/2, ½): the α family [½, 1].
- β = 0 (a common share Θ(1) in L) gives α = 1 (CompleteP, the engine's default). β ≥ 1 (no common share beyond
  chance) gives α = ½ (Depth-μP's exponent).
- At a fixed ρ the local exponent is α_loc(L) = (ρ² L + ½ (1 − ρ²)) / (ρ² L + 1 − ρ²): ½ below the crossover depth
  L* = (1 − ρ²) / ρ², 1 above it. A finite-depth departure from α = 1 with ρ flat in L is that crossover, not a
  different exponent.

The engine now states the selector: `Assumptions.depth_coherence` (default aligned, β = 0) is read by every channel the
blocks' updates build (own, rotated, grown-map, deviation). β is not derivable from structure. The default is the
depth-continuum reading: blocks at nearby relative depth share their input and their backward gradient (CompleteP's
"strongly correlated" backward variables, `docs/papers/completep.md` [app:51-59]), so their changes keep a common
part as L grows. The coefficients this check runs are the default's: identical to `research/attnres_depth_rule`
(pre-norm, AttnRes) and `research/mhc_transfer` (mHC).

## Runs

Fresh seeds 50, 51, 52. `train.py OUT MODEL DEPTH K SEED`, each study's own base lr and steps (pre-norm 2^-5.5 and
AttnRes 2^-8, 400 steps; mHC 2^-6, 200 steps; width 64).
- **Probe cells.** Each model at each depth at the branch factor K nearest that depth's measured optimum in the
  earlier studies (`scan.PROBE_K`). Pre-norm: L = 4…64, K = −1, −1, −1, 0, 0 (L = 64 carries L = 32's). AttnRes:
  L = 4…32, K = 4, 5, 4, 5 (L = 16 is a tie broken by the grid argmin). mHC: L = 4…64, K = −1, −1, 0, 1, 1.
- **Optimum cells (pre-norm).** K ∈ {−2…2} at L = 32 and 64, grown by 2 past an edge minimum.
- Probe: each block's output (mHC: each sublayer's branch output) on a fixed batch; changes from init at 25 %, 50 %,
  100 % of training, and over one step at 50 %. Run: `scan.py OUT`, then `analyze.py OUT --raw`.

## Predictions

**P1 (the selector; primary, every model).** β̂ is the per-seed OLS slope of log2(1 / ρ²) against log2 L at the end of
training, mean ± SE over seeds. The engine's default holds if |β̂| ≤ 2 SE. Otherwise it fails, and the asymptotic member
is reported as α_∞ = 1 − β̂/2 (clamped to [½, 1]). That member is a reading, not an input to the engine. If any ρ² ≤ 0,
that model has no common share measurable at that depth and no slope is fitted. The case is reported as the
incoherent end (α = ½) at that depth. The 50 % and per-step readings are secondary.

**P2 (out of sample; pre-norm).** The optimum's shift k*(64) − k*(32) is measured from per-seed quadratic vertices,
mean ± SE. Under the engine's rule the derivation predicts −log2(R(64) / R(32)), from the end-of-run sum ratios
R = |Σ Δ_b| / Σ |Δ_b| of the K = 0 runs, mean ± SE over seeds. Agreement is within 2 combined SE. The analysis also
reports the shift against the pure α = 1 asymptote (0) and against the constant exponent this branch measured,
−0.83 (+0.17).

**Disclosed expectations.**
- In the smoke runs at L = 4, ρ² was 0.12 (pre-norm) and 0.10 (AttnRes), both below 1/L, so those runs were in the
  incoherent regime. mHC's branch outputs gave ρ² ≈ 0 (−0.03).
- If ρ² stays flat in L, P1 holds and the earlier departures (−0.67 to −0.83) are the crossover. The default α = 1 is
  then right asymptotically and wrong by a base-constant-like amount at L ≲ L*.
- mHC may give no slope: its learned write gate and stream mixing sit between the branch output and the stream, so its
  branch outputs need not share the stream's change direction.
- P2's power is low: the predicted and alternative shifts differ by ≈ 0.2, near the SE.

## Budget

≈ 6.5 CPU-hours on 4 single-threaded workers (pre-norm ≈ 7 s, AttnRes ≈ 27 s, mHC ≈ 20 s per block at its steps).
Anything not run is reported.
