# referee1: adversarial checks of map / forward_dense / forward_hybrid / abstract

Checkout `36fae2e` (master). Scripts, raw JSONL rows and logs:
`/home/user/Tensor-Engine/results/pro_answers/HARD_kappa_certificate.d/referee1/` (`engine_rows.py` drives the shipped
`tp.kappa._run` exactly as `map/instrument.py` does, B = 1, P = 32, ADAM, betas (0.9, 0.95), vocabulary 512 unless
said; `paired_c1.py`, `summarize_c1.py`, `c2_resid.py` summarise; `c1_real.py`, `c3_mixer.py`, `c4_chain.py`,
`c5_abstract.py`, `c6_controls.py`, `c2_center.py`). One thread, float64. "±" is one standard error.
"Paired" = same replica seed (same limit draws, same step row), held row id-disjoint vs. the same held row with one
position replaced by a step-row id.

**Units (resolves the C3 units question; code reading).** The engine's `out.weight` lr is coefficient 1 at n^-1 and the
r^0 logit change is `sum_factor` = base/vsize times the particle sum (tape.py:334-341), i.e. 256 x the particle mean.
forward_dense's Λ = 1 means lr x 256 = 1. So **engine a = 256 Λ-units, engine b = 256² Λ²-units** for `out.weight`;
for `norm.weight` (lr coefficient 1 at r^0) engine units = η units. map's rows are at vocabulary K = 512, where
E[#cross-row id pairs] = 1024/512 = 2 per replica (vs 0.020 at K = 50304): map's dense/GDN rows are on the
coincidence event and at another K, so neither 3.754 (dense, = 0.0147 Λ) nor 9.838 (GDN, = 0.0384 Λ) is comparable
with forward_dense's 1.98e-5 Λ (K = 50304, unconditional, limit).

## Verdicts

| claim | verdict | one line |
|---|---|---|
| C1 out/norm (Thm Z, F4, F5) | **CORRECT** (numerical support, engine + independent real net) | coincidence effect w-flat and nonzero; disjoint means are an O(1/n) leak with forward_dense's coefficients reproduced on a real network; conditional centres ~25% above forward_dense's (≈2σ) |
| C1 tok.weight "a = b = 0 exactly off the event" | **NARROWED** | true of the network; the shipped engine does **not** return 0: every off-event replica is **refused** ("no admissible step at c ≈ 5e23"), because `_pilot`'s zero test is vacuous |
| C2 (F3, E[b_norm] = 0.999419 η² ± 0.33%) | **CORRECT** | includes b_perp, η = engine units; engine replica at K = 50304: b − (K−1−D)/K = 8.7e-7; map's 0.948 is the K = 512 value, not a contradiction |
| C3 qualitative (hybrid a O(1) off the event) | **CORRECT** | engine GDN `out.weight`, id-disjoint: a = 9.54 ± 0.94 (v1), 9.33 ± 1.3 (v2), flat; dense: −0.89 ± 1.2 |
| C3 numbers / init law (R2, R6) | **WRONG on master** (right only under a law no branch runs) | forward_hybrid mixes master's preact variance with the certify branch's decay −4; under master R6's 0.041 → 0.0160, KDA decay is random per channel (mean 0.135), not 0.913994 |
| C4 (Thm R chain vs real net; m = 1 KV groups) | **CORRECT** (no contradiction at 1200 inits) | 33 new statistics, max \|z\| = 2.05 (position-0 diagonal after the last block, a 1.7–2σ cluster: worth one more check) |
| C5 (abstract A5/A6, B2, crossover) | **CORRECT** | exact rational: A5 = 0.4461781392 identically; B2 equality exact for cubics, bound holds for near-extremal non-cubics; crossover tie exactly at M_3/M_2 = 96 |
| C6 (coincidence regime, ×6.1 / ×0.63, 5e7 replicas) | **NARROWED** | P_c = 0.0201506 exact; the shipped overlap control is exactly #pairs/1024 − 1/K but removes essentially no variance (sd 0.0404 vs 0.0411) and over-weights a lone coincident replica (0.102 vs truth 0.0204); B = 1-specific: at B = 256, 1334 pairs per replica; B = 256 cannot run at V = 64 at all |

## C1. Theorem Z / F4 / F5 (dense out.weight, norm.weight) and tok.weight

**Engine, out.weight** (vocab 512; `c1_dense_out.weight_v*_*.jsonl`):

| virtual | R | disjoint a (sd) | disjoint b (sd) | paired Δa = coinc − disjoint | paired Δb |
|---|---|---|---|---|---|
| 1 | 40 | −0.89 ± 1.2 (7.81) | 20.1 ± 4.4 (27.6) | +0.373 ± 0.20 | +1.5 ± 1.4 |
| 2 | 40 | −0.46 ± 0.85 (5.34) | 8.60 ± 2.2 (14.2) | +0.378 ± 0.13 | +1.26 ± 0.58 |
| 4 | 16 | +1.7 ± 1.3 (4.39) | 5.8 ± 2.3 (7.53) | +0.193 ± 0.073 | +0.46 ± 0.24 |

Per-replica sd of a ∝ w^-1/2 (7.81, 5.34, 4.39); disjoint mean b falls ∝ 1/w (20.1 → 8.6 → 5.8): an O(1/n) leak.
The coincidence effect Δa is w-flat: inverse-variance mean 0.25 ± 0.06 engine units (4σ from 0) — a nonzero limit.
Δb is positive but not resolved per width. **norm.weight** (16 pairs per width): Δa = 0.0004 ± 0.0042, 0.0001 ±
0.0033, 0.0024 ± 0.0026 — the engine cannot resolve the norm coincidence term at these replica counts (its size,
~1.6e-3 η by the real net below, is under the per-replica sd 0.05–0.08). Not a contradiction, not a confirmation.

**Independent real network** (`c1_real.py`: the torch `Llama` module, materialised weights at master's law,
forward_dense's estimator functions applied to the real final normed stream; K = 50304 Zipf targets; paired):

| w (n) | R | n E[a_out] dis | nK E[b_out] dis | n E[a_norm] dis | nK E[b0_norm] dis | Δa_out | Δb_out | Δa_norm | Δb0_norm |
|---|---|---|---|---|---|---|---|---|---|
| 1 (256) | 2400 | 0.40 ± 0.09 | 49.3 ± 1.5 | 0.52 ± 0.13 | 59.6 ± 1.3 | 1.24e-3 ± 1.1e-4 | 3.05e-7 ± 0.60e-7 | 1.71e-3 ± 1.6e-4 | 9.99e-7 ± 0.50e-7 |
| 2 (512) | 1200 | 0.49 ± 0.17 | 48.2 ± 2.0 | 0.87 ± 0.26 | 59.5 ± 1.7 | 1.21e-3 ± 1.2e-4 | 2.77e-7 ± 0.55e-7 | 1.60e-3 ± 1.7e-4 | 9.92e-7 ± 0.65e-7 |
| 4 (1024) | 600 | −0.09 ± 0.38 | 57.9 ± 3.4 | 0.04 ± 0.54 | 63.7 ± 2.7 | 1.24e-3 ± 1.3e-4 | 2.32e-7 ± 0.33e-7 | 1.62e-3 ± 2.0e-4 | 9.33e-7 ± 0.33e-7 |

- The disjoint leak coefficients reproduce forward_dense's F5 (0.360 ± 0.028, 49.5 ± 0.6, 0.512 ± 0.044, 59.9 ± 0.5)
  on a network independent of their chain. **F5 confirmed.**
- The single-coincidence effect is w-flat at every quantity: a nonzero limit. **Theorem Z's dichotomy confirmed.**
- **Tension (≈2σ, numerical):** pooled over w, Δa_out = 1.23e-3 ± 0.07e-3 vs forward_dense's conditional centre
  9.80e-4 ± 1.0e-4; Δa_norm = 1.65e-3 ± 0.10e-3 vs 1.367e-3 ± 0.14e-3; Δb_out (w = 4) 2.3e-7 ± 0.3e-7 vs 1.76e-7.
  Their centres may be ~20–25% low (their own ±10% pattern sampling; finite-w corrections look small here). This
  moves their E[·]_∞ values and the ×6.1 of C6 to about ×5 (below).

**tok.weight.** Mathematically right (the step moves only step-id rows; the held forward reads none of them). But the
shipped engine never returns that zero: dense v2, id-disjoint, 6/6 replicas **refused**: "no admissible step: at c =
5.13e+23 its change leaves the smooth region of blocks.0.attn_norm.weight@0" (`c1_dense_tok.weight_v2_disjoint.jsonl`).
Cause (code): `_pilot` (kappa.py:517) tests `_rms(moved) <= ZERO_TOL * _rms(moved)`, true only at exactly 0; the
held logits' change is ~1e-25 (rounding), so h = MOVE²/rms ≈ 5e23 and R3 refuses. With one coincidence, 6/6 run
(a = 0.013, −0.007, −0.009, 0.118, 0.0008, 0.020). `_run` raising refuses the whole `_group`, so at K = 50304, B = 1
**master's dense tok.weight kappa is refused unless all 12 replicas hit the 2% event**: in effect always. (At virtual
1 every tok run refuses earlier: kv-side saturation, 64 particles for 64 columns.) The `_NO_MOVE` test looks like a
bug (it can never fire on a nonzero vector, however small).

## C2. E[b] of norm.weight

Exact (`c2_center.log`): E D = 28.213917, centre E(K−1−D)/K = 0.99941925, b0 bound (512/π)(1+D/K)/((1−D/K)K) =
3.24e-3 at K = 50304. The claim is about **E[b] including b_perp, in η² = engine units**. Executed:
- Engine, dense, **K = 50304**, virtual 1, seed 0 (D = 30): b = 0.9993846, b − (K−1−D)/K = **+8.7e-7**
  (`c2_dense_norm_full_v1.jsonl`; this run took 451 s and 6.2 GB, so only one replica — over my memory limit, stopped).
- Engine, K = 512, per-replica b − (K−1−D)/K (`c2_resid.py`): dense v1/v2/v4 means −1.4e-3 ± 1.2e-3, +2.4e-4 ± 5.3e-4,
  +5.4e-4 ± 3.1e-4 (sd 4.9e-3 → 1.2e-3, shrinking with w); GDN v1 (R = 4) +2.3e-3 ± 2.1e-3. All inside the K = 512
  b0 bound 0.35, and per-replica b0 is O(1/K).
- map's GDN 0.94822 is one K = 512 replica: (K−1−D)/K = 0.9473 at D = 26, residual +9e-4, the same size as the
  dense K = 512 residuals. **No contradiction.** The proof's b0 bound is for E[b0] (conditional expectation over the
  readout fields), not per replica; the claim is stated for E[b], so that is fine.

## C3. Hybrid common mode, and which init law

**Engine (master, GDN out.weight, vocab 512):** id-disjoint a = 9.54 ± 0.94 (sd 2.3, R = 6, v1), 9.33 ± 1.3 (R = 4,
v2); b = 34.2 ± 3.2, 29.2 ± 4.0; one coincidence (v1) a = 9.84 ± 0.88. Dense id-disjoint at the same settings:
a = −0.89 ± 1.2. So hybrid a is O(1), w-flat, with no coincidence: **R6's conclusion holds on master's own law**.

**Init laws (code + commits):**
- master limit: hidden preacts N(0, Σ) (1/fan_in); `decay_bias` drawn N(0, 1) (Bias.init with zero_init False,
  bias.py:274-277; map `init_gdn_v2.log`: decay mean 0.142); per GDN head, per KDA key channel.
- certify branch (`fc013ceb1` base stds, `3946253d5` constant starts; not ancestors of master): hidden variance
  1/(3 fan_in) (trained kaiming std kept as normal), `decay_bias` the constant −4.
- forward_hybrid (`mixer.py`: rows N(0, Σ), `BIAS = -4`): **master's preacts with the certify branch's decay — a
  law no branch runs.** Its Prop. 1.2 / R2 ("KDA decay = 0.913994, deterministic") is false on master: the r^0 decay
  is bounded_decay(b_c), b_c ~ N(0, 1) per channel (mean 0.135).

Re-run of R6 (`c3_mixer.py`, my own numpy implementation; it reproduces forward_hybrid's e4 values under its law to
3 digits; Σ = I, two sequences of 16, 20000 heads):

| mixer | law | cross-sequence kernel | other-head control | diagonal | cross/diag | mean decay |
|---|---|---|---|---|---|---|
| GDN | forward_hybrid | +4.112e-2 ± 8.5e-5 | +3.097e-2 | 0.2909 | 0.141 | 0.878 |
| GDN | **master** | **+1.596e-2 ± 6.0e-5** | +1.197e-2 | 0.2858 | **0.056** | 0.173 |
| GDN | certify | +8.73e-3 ± 4.8e-5 | +6.32e-3 | 0.2646 | 0.033 | 0.902 |
| KDA | forward_hybrid | +4.257e-2 ± 8.7e-5 | +3.194e-2 | 0.2911 | 0.146 | 0.914 |
| KDA | **master** | **+1.590e-2 ± 5.4e-5** | +1.207e-2 | 0.2882 | **0.055** | 0.135 |
| KDA | certify | +8.94e-3 ± 4.9e-5 | +6.41e-3 | 0.2647 | 0.034 | 0.914 |

The common mode is mostly the product of per-channel means (the other-head control is 75% of it), so it survives
every law but shrinks 2.6× (master) and 4.7× (certify). Not re-run: R7/R8/R11 position-0 and Λ_{t,j} tables (position
0 involves no decay, so on master only the preact law matters there and it is master's; under certify the 1/3 preact
variance changes them), R4 moments.

forward_dense: its chain uses N(0, 1/fan_in) (= master); under certify every Mehler coefficient, the leak
coefficients and the centres change (not recomputed). Adam eps: master's eps is 1e-12 × the rule's coefficient
("held"); F7's 2e-6 relative error (rest row, s ≈ 9e-6) becomes about (1e-8/9e-6)(1 + ln 900) ≈ 9e-3 under the
certify branch's base eps 1e-8 (heuristic, F7's own formula) — no longer negligible for the rest-row term.

## C4. Chain law vs real network (w = 1)

`c4_chain.py`: unnormalised Gram entries after sublayer 1 (attention 0), 4 (MLP 1), 8 (final) and two final
normalised entries; mean, variance and fourth central moment per entry over inits (statistics forward_dense did not
use). 400 inits: one |z| = 2.23 (variance of K1[5,5]); with 1200 inits it is z = −0.18, so it was noise. At 1200
inits (`c4_chain_w1_1200.log`) all 33 |z| ≤ 2.05; the largest are the **position-0 diagonal after the last block**
K8[0,0]: mean 6.409 vs 6.456 (z −1.69), variance 0.439 vs 0.498 (z −2.05), m4 z −1.72 — correlated, so one ~2σ
effect, consistent with chance among 33 tests but worth a dedicated check (position 0 attends only to itself).
Cross-row entries (e.g. K8[35,7] var 0.1047 vs 0.1079, K~8[P+3,7] var 6.27e-3 vs 6.42e-3) agree. Verdict: no
evidence against Theorem R. The m = 1 (KV group) multiplicity is a statement about which draws are shared; the
chain draws k, v once per group and agrees with the real GQA module, consistent with it (not separately tested).

## C5. abstract formulas (exact rational, `c5_abstract.log`)

- A5: F = 1/(1 − t/R), pole at w = 24.25 (x = 0.378906): T − F(0) = formula = Π τ_i/(R − τ_i) = **0.4461781392**,
  identical as rationals; also at w = 16 (0.0476190476). 2000 random members |c_m| ≤ R^-m (m ≥ 3): max ratio to the
  bound 0.614 ≤ 1. A6 disc: |B(0)| = Π τ_i / R exactly.
- B2: cubic with F''' opposite to F''(0), Λ0 = 1, 10, 40, 54: |T − L|/|D0| equals (2Λ0/9V)/(1 − 7Λ0/6V) exactly
  (e.g. 0.512820512821 at Λ0 = 40). Near-extremal non-cubic F''' = −2L(1 − 0.01 cos Vs): ratio 0.04213 ≤ 0.04298
  (Λ0 ≤ 10.1) and 0.4996 ≤ 0.5323 (Λ0 ≤ 40.4). Same-sign cubics sit well inside.
- Crossover: Q1's M_2/(4V²) vs T's M_3/(6V³): tie exactly at M_3/M_2 = 96 = 3V/2, Q1 better above. Correct.
  (A5's formula is an identity for any pole; the class premise needs x < 1/2.)

## C6. The coincidence regime and the shipped control variates

- P_c = 0.0201506 (exact occupancy recursion), E[#cross pairs] = (BP)²/K = 0.0203562 at B = 1.
- The overlap control is exactly (#cross pairs)/(BP)² − 1/K (checked to 3e-17 on 24000 real probe pairs). Simulation
  with the real `_controls` and `_adjusted` at R = 12, x = J·#pairs (+ noise) (`c6_controls.log`, 8000 sets each):
  - no noise: truth 0.02036 J; raw 0.02054 ± 0.00046 (sd 0.0411), adjusted 0.02036 ± 0.00045 (sd **0.0404**).
    By set: 0 coincident replicas (78.1%): both give 0 (the overlap column is constant and dropped); exactly 1
    (19.4%): raw 0.0835 J, adjusted **0.1022 J** — the leave-one-out fit cannot adjust the coincident replica itself
    (its fit sees a constant column) while shifting the 11 others by (BP)²/K × the slope it implies; ≥ 2 (2.5%):
    adjusted = 0.02036 J exactly.
  - noise sd 0.25 J / 4 J: adjusted sd 0.0873 vs raw 0.0832, 1.257 vs 1.160 (the control inflates variance 5–8%).
  So the shipped control is unbiased but **does not remove the coincidence lottery**; it acts only in the 2.5% of sets
  with two or more coincident replicas. forward_dense's replica-count conclusion stands with this estimator.
- The ×6.1 (out) / ×0.63 (norm) arithmetic reproduces from F5's numbers; with the real-net centres above
  (a_out ×1.25, b_out ×1.3) it becomes ≈ (1 + 6.5)/(1 + 0.45) ≈ ×5.2 and ≈ ×0.69. Same conclusion, smaller factor.
- **B dependence** (uniform ids, K = 50304, P = 32; `c2_center.log`):

| B | E[#cross pairs] | P_c | P(a held token's id is a step id) |
|---|---|---|---|
| 1 | 0.0204 | 0.0202 | 6.4e-4 |
| 2 | 0.0814 | 0.0782 | 1.3e-3 |
| 4 | 0.326 | 0.278 | 2.5e-3 |
| 16 | 5.21 | 0.9945 | 0.010 |
| 64 | 83.4 | 1.00000 (6 digits) | 0.040 |
| 256 | 1334 | 1 | 0.150 |

  E distinct ids at B = 256: 13983.5 (the registered probe's 13939 is one draw). At B ≥ 16 the coincidence term is a
  law-of-large-numbers quantity (relative sd of the pair count 1/sqrt(E#pairs) = 2.7% at B = 256): the rare-spike
  analysis, the 0.98^12 = 78% "no event" probability and the 5e7-replica estimate are **B = 1-specific**. How the
  leak/centre ratio scales with B is not computed (Adam's sign dilutes a single match among m_c step tokens of its
  class); heuristic: the signal fraction per held token grows ∝ BP/K while the O(1/n) leak need not.
- B = 256 is **not executable at V = 64** for out/norm either: the forward Gram has 2BP = 16384 columns against 8192
  stream particles at V/2 (and 2048 kv-inner particles), the very count map F8 states binds when 2BP ≥ 256 w.

## Could not check
- Engine `norm.weight` coincidence term (below its per-replica noise at ≤ 16 pairs); engine runs at K = 50304 beyond
  one replica (6.2 GB, 451 s per v1 replica); GDN/KDA at virtual ≥ 4; KDA on the engine at all.
- forward_hybrid's position-0 / Λ_{t,j} / moment tables under master's or certify's law; forward_dense's constants
  under the certify law.
- The B = 256 leak/centre ratio.
