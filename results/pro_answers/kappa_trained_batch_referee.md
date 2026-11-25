# Referee verdict: `results/pro_answers/kappa_trained_batch.md` (wt-strata `8ece7b1`)

All scripts and logs are in `results/pro_answers/kappa_trained_batch_referee.d/`. `/home/user/wt-strata` was not edited. Heavy runs went
through `flock /tmp/claude-0/heavy.lock` with an RSS watchdog (`watch.sh`), at 2 threads.

| # | claim | verdict |
|---|---|---|
| 1 | Exact stratum weights; P(absent) 0.3150 / 0.0398 | **SURVIVES** (one minor factual error) |
| 2 | out.weight closed form; norm.weight Stein form; b_norm ≈ b_perp; b_perp's place in κ | **NARROWED** |
| 3 | Decoupled decay: affine logits, only +λ² in b_perp, bit-identical engine rows | **SURVIVES** (as a statement about the engine's estimand) |
| 4 | Independent reproduction and engine validation (1/V extrapolation −0.09 ± 0.3) | Closed forms and Gram **SURVIVE**; engine validation **NARROWED** (the extrapolation is selective) |
| 5 | Plain vs stratified gap explained by the stratified estimator's ratio bias | **FAILS** |
| 6 | Real text: κ_out 3.29, κ_norm 3.5 against 5.31, 9.35 | **NARROWED** (the mechanism is confirmed, the comparison is not like for like) |

## 1. Stratum weights: SURVIVES

`strata_check.py` checks the inputs and recomputes the weights by a different route:
- `counts.npy` equals `bincount(stream.npy)` exactly (41,408,972 tokens).
- I recomputed the weights with my own log-space binomial pmf (gammaln) instead of scipy's cdf. Every bin matches to 5 decimals:
  - P(0) at N = 8192 is 0.3150128193 = Σ p_i (1 − p_i)^N.
  - P(0) at N = 262144 is 0.0397909.
- An independent Monte Carlo (200 batches of 8192 step ids and 256 held ids) gives P(0) = 0.3167 ± 0.0021.
- Σp² = 0.007672.
- I re-drew batches 200–206 with their seeds: they reproduce the committed `count` arrays exactly, and the held-id frequencies follow the law. In a 2M-sample check of `torch.multinomial`, the largest z over the top 20 ids is 1.65.

The weights are exact given the plug-in law. The shard jackknife is a sensible se.

Minor error: "the ~20 most frequent ids" in the >128 strata is wrong. Only **7** ids have 8192·p > 128, and they carry 20.3% of the mass. The "66% of a_out, 90% of b_out" shares do reproduce: 66.3% and 89.7%.

## 2. Closed forms and b_perp: NARROWED

**out.weight.** By code reading, a and b depend only on the `ss` and `hs` blocks. `hh_diag` enters norm.weight's b_perp alone. The functionals read nothing else.

I checked the closed forms against my own direct simulation of the first step, given the same Gram (`func_check.py`). The simulation draws 4e5 Gaussian coordinates ζ ~ N(0, K̃) and applies the actual Adam map g/(|g|+ε) at ε = 1e-8 per class row. It sums fdot over all K = 50304 classes, a and b straight from r0 = 1/K − e_y and H0, with no X-form, no Stein step and no Lemma E. Two i.i.d. batches of 16 × 32 step and held rows:

| | closed form | direct |
|---|---|---|
| a_out | 9.1443 / 8.3951 | 9.1636 / 8.3601 |
| b_out | 8.8146 / 7.1936 | 8.8358 / 7.1612 |
| a_norm (Stein form) | 0.010245 / 0.010884 | 0.010028 / 0.010836 |

The per-token correlation is 0.99993 for a_out and 0.9987 for a_norm. Prop F, Lemma E and the Stein form are confirmed to Monte Carlo precision: 0.2–0.4% for out, about 2% for norm.

**b_norm ≈ b_perp.** Over the 7 production batches, b_coh = 1.19e-5 and b_perp = 0.31369. So b is 99.996% b_perp, as claimed. The width-limit-only ratio would be b_coh/a_norm = **3.6e-4**, not 9.35.

**Should b_perp be in κ at all?** The repo's κ definition includes it explicitly:
- `KAPPA_AT_INIT` says "the limit … plus the readout's finite-vocabulary term b_perp at the model's own width and vocabulary".
- `KAPPA_LIMIT_READOUT` and `tp.kappa._perp` implement it.

So the report is consistent with the engine. Three qualifications are missing from the report:

- **κ_norm is not a width-limit quantity.** b_perp ∝ v·n = σ_W²·n = 1/3 at the proxy. It vanishes in the TP limit whenever the init logits vanish (σ_W ∝ 1/n), which is the same premise the report uses for decay in claim 3. κ_norm = 9.35 is therefore the hybrid "limit a, finite-shape b", and it rests entirely on that stated convention.
- **The engine drops an in-span share of the same order, and the report does not mention it.** `KAPPA_LIMIT_READOUT` and findings_log 2026-11-19 list this as an open miss: the D in-span directions' random energy, D/(K−1−D) of b_perp.
  - At the production D (3338–3465), that is **+7.3%** on b_norm. κ_norm would be **10.03** (plain) or **10.16** (stratified a), not 9.35 / 9.47.
  - My direct finite-shape check (n = 256, full 50304-row Gaussian readout, gain step including the λ term) gives b = 1.0047 / 1.0032 times the engine's b_coh + b_perp at D ≈ 350, against the predicted (K−1)/(K−1−D) = 1.0072 / 1.0068. The share is real; it is about half to the full predicted size in that small check.
  - This one omission is 7× larger than the +1.00% decay effect the report highlights, and about 7× its stated ± on κ_norm.
- **Stein form.** The identity is P. The M-average agrees with direct simulation, as above.

## 3. Decoupled decay: SURVIVES (algebra checked; engine evidence is near-tautological)

The algebra holds:
- With AdamW at lr = c, θ(c) = θ0(1 − cλ) − cψ.
- For out.weight, f = W(c)ζ. For norm.weight, f = W0((g0(1 − cλ) − cψ) ⊙ ζ), where ζ (after the eps-free-gain RMSNorm) does not depend on the gain. Both are affine in c, so f̈ ≡ 0.
- The decay part of ḟ is −λf0. f0 = 0 under the engine's limit readout.
- In b_perp, the cross term 2λE[ψζ²] vanishes by W → −W, since ψ is odd in W and ζ² is even. So decay adds +λ² = +1.00% to b_norm.
- I verified the λ term inside my direct finite-shape b in claim 2.

Engine rows (`val_b1_v16_r2*.json`):
- The out.weight a and b rows and the norm.weight a rows are bit-identical at wd = 0 and wd = 0.1 (`np.array_equal`, all three V).
- The norm b ratios are 1.0092 / 1.0024 (V/2), 1.0093 / 1.0074 (V) and 1.0117 / 1.0105 (2V), against the recursion's 1.0100. These scatter around 1.0100 (mean 1.0084). That fits "finite-V noise, mean 0", but the report quotes only the 2V pair.

Caveat: the bit-identity follows from the engine implementing f0 = 0 (`KAPPA_LIMIT_READOUT`). It is a consistency check, not independent evidence. At the actual proxy init (PyTorch default, σ_W² = 1/(3n)), the init logits have std about 0.58, not 0.

## 4. Reproduction and engine validation: SURVIVES for the forms and the Gram; NARROWED for the engine match

**Reproduction of the committed text batch.** I re-ran seed 300 (text, 256 × 32, `text_decomp.py`). It reproduces the committed per-batch values to every printed digit: a_out 30.2737, b_out 100.133, a_norm 0.08764, b_perp 0.31474. The Gram code is deterministic given the seed.

**Gram recursion against the shipped network.** `gram_check.py` compares `DenseRecursion(exact_law)` with the shipped `experiments.models.llama.Llama` at widths 512, 1024 and 2048 (default init, which is the law; 24 / 12 / 6 init seeds). The batch is 4 step rows plus 2 held rows × 32, including a shared 8-token prefix.
- The off-diagonal rms difference is 0.0091 / 0.0095 / 0.0094, and the mean difference is +1e-4 / +1.3e-3 / −3e-4. On the 190 entries with recursion correlation > 0.5 the mean difference is about −0.002.
- The `hh_diag` difference is ≤ 2e-7.
- The rms equals the expected finite-sample noise, sqrt((1 + c²)/(width·seeds)) ≈ 0.009 with width·seeds fixed at 12288. I found no structural bias: RoPE, QK-norm, GQA, SwiGLU, the norm eps and the distinct-prefix root all check out.

Limits of this check: it used a small batch and the exact law, not the base draw law.

**Closed forms.** Confirmed as in claim 2.

**The engine validation is selective.** The report extrapolates from V and 2V only and omits the V/2 rows, which `compare_val.py` prints:

| out.weight, B = 1 | V/2 | V | 2V |
|---|---|---|---|
| a gap | −0.27 ± 0.39 | +0.65 ± 0.18 | +0.28 ± 0.16 |
| b gap | +0.58 ± 2.0 | +3.66 ± 1.1 | +1.16 ± 0.68 |

- The gap is not monotone in V, so "halves per doubling, a 1/V bias" is not supported. At B = 2, a shows no halving: +0.33, +0.49, +0.43.
- The engine's own bias model (`KAPPA_PARTICLE_BIAS`, c1/V + c2/V² from V/2, V, 2V) gives per-replica limits (8·f(2V) − 6·f(V) + f(V/2))/3 of **−0.64 ± 0.20** (a, B = 1; 3σ, −7.6% of 8.42) and −4.0 ± 2.2 (b).
- At V = 16 particles the series is evidently not in its asymptotic regime. The engine's own bounded `a_error` is 45, 140 and 1249 against a ≈ 6–14 (unbounded).
- norm a carries ±15% per-row uncertainty.

Supported conclusion: the recursion agrees with the engine to within roughly ±5–10% at B ≤ 2 and K = 1024. "Reproduces the engine's limit within its own particle bias" is not established.

## 5. Plain vs stratified: FAILS (the explanation is wrong; the stratified estimator should be primary)

`strat_check.py` shows the gap is an exact identity, not an estimator bias. Each batch has the same number of held tokens, so

> plain − stratified = Σ_j (f̂_j − P_j)·m̂_j

holds exactly: 0.2479 for a_out and 2.3331 for b_out, reproduced to 1e-14. f̂_j is the empirical held-token frequency of stratum j and m̂_j the pooled stratum mean.

- **The cause.** The top stratum [257, 513) holds f̂ = 0.1213 of the held tokens against P = 0.1173. That excess alone accounts for +2.36 of the 2.33 b_out gap. It is sampling noise in the held ids; my re-draw check shows the draws are unbiased.
- **The supposed bias is negligible.** The jackknife bias of the stratified estimator is −2e-5 (a_out) and +0.006 (b_out), about 1e-4 relative, not O(2%).
- **What stratification actually is.** It is post-stratification with exactly known weights: a control variate that removes this noise. Its batch-jackknife se is half the plain one (0.10 vs 0.19 for a_out, 0.6 vs 1.4 for b_out). Subtracting each batch's frequency excess (Σ_j (f_bj − P_j) m̂_j) cuts the batch sd of b_out from 3.8 to 1.6.

The primary numbers should be the stratified ones: **a_out 18.96 ± 0.10, b_out 99.7 ± 0.6, κ_out 5.26 ± 0.02, κ_norm 9.47 ± 0.09** (≈ 10.16 with the in-span share; see claim 2). The batch counts in §5 of the report (normal 46 / 91 / 57 batches) also shrink with the stratified estimator.

## 6. Real text: NARROWED

I recomputed the seed 300 text Gram once and evaluated the functionals under target variants (`text_decomp.py`):

| variant | a_out | b_out | a_norm | κ_out | κ_norm |
|---|---|---|---|---|---|
| V1: real step targets, own held targets (committed) | 30.27 | 100.1 | 0.0876 | 3.31 | 3.59 |
| V2: real step targets, held targets integrated over π | 16.30 | 100.1 | 0.0195 | 6.14 | 16.2 |
| V3: step targets permuted, held targets permuted | 18.74 | 95.3 | 0.0322 | 5.08 | 9.77 |
| V4: step targets permuted, held integrated | 18.79 | 95.3 | 0.0329 | 5.07 | 9.58 |
| V5: step targets i.i.d. from the law, held integrated | 18.95 | 100.6 | 0.0322 | 5.31 | 9.74 |
| i.i.d. law, 7 batches (stratified) | 18.96 | 99.7 | 0.0331 | 5.26 | 9.47 |

- **Text inputs alone** (V4, V5: real co-occurrence, i.i.d.-like targets) give κ close to the i.i.d. law. Input dependence is not the driver, within about 5%.
- **The jump to κ_out ≈ 3.3 needs the held token's own target to depend on its input and context**, together with step targets that share that dependence. In V1 vs V3 the only change is breaking that link, and a_out falls from 30.3 to 18.7. 17.6% of held (id, next-id) bigrams occur in the step batch.
- The stated mechanism ("a held bigram seen in the step batch pushes its own target") is therefore supported. The report labels it H; on this evidence it is N.

It is still not a like-for-like comparison of the same estimand:
- The text estimand changes the law of the inputs, the step targets (D = 3258 vs about 3400, and b_out by 5%) and the held targets at once.
- It uses one sample of the held target instead of integrating it.
- It rests on 2 batches with no strata.

"κ_out 3.29 vs 5.31" compares a dependent-target law against the engine's declared `DataLaw`, which states that targets are independent of inputs. The report says this correctly. The comparison measures how far that assumption is from the truth, not an engine error. The magnitude, about 1.6× on κ_out and about 2.7× on κ_norm, is N on 2 batches, below the three-seed bar.

## Bottom line for the report

- Promote the stratified estimator to primary and drop the ratio-bias explanation.
- State that κ_norm is a finite-shape quantity: b_perp is 99.996% of b, the width-limit-only κ_norm is 3.6e-4, and the omitted in-span share adds about 7.3%.
- Show all three V columns of the validation, and report the engine's own 3-point extrapolation (−0.64 ± 0.20 on a_out at B = 1) next to the 2-point one.
- Fix "~20 ids" to 7.
- Cite the text decomposition above in place of the heuristic.
