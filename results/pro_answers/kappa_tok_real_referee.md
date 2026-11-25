# Referee verdict: kappa_tok_real (joint.py: one tangent pass, one adjoint pass)

Scripts and logs: `kappa_tok_real_referee.d/`. Replica (`common.py`): 3 step rows, 1 held row, P = 32, K = 50304, Zipf
targets; one id in step rows 0 and 2 that is held twice, one within-row repeat, one id in all three step rows held at
position 0, and one single coincidence (4 coincident ids). Gold standard (`ref_finite.py`): the materialised dense Llama
blocks (`finite_tok.trunk`, float64), at width n = 256..2048. The author's write-up was not read.

## Verdicts

| claim | verdict | label |
|---|---|---|
| 1. primal x tangent cross Gram is 0 in the limit, so the per-layer tangent maps are linear | SURVIVES | P (symmetry) + N |
| 2. one pass with independent tangents of variance w_v equals the per-id sum; a shared tangent does not | SURVIVES | P + N |
| 3. V'_v = o_v^T L*(R) o_v from one adjoint pass, cross-row pairs included | SURVIVES | P (code reading) + N |
| 4. validation numbers | NARROWED: the uniform a ratio is +-12%, not +-0.12% | N |
| 5. real tokens: kappa 4.38e-3 (unigram held targets) / 9.7e-4 (actual next) | NARROWED: under `DataLaw.stream` the kappa is 9.7e-4; 4.38e-3 is a hybrid | N |

### Claim 1
- **Proof by symmetry (P).** The tangent is linear in the injected xi, which is symmetric and independent of every
  weight and embedding. Every primal x tangent cross Gram is therefore odd in xi, and its mean is exactly 0 at every
  width. By concentration its limit is 0. This covers the whole network:
  - RMSNorm's projection term x (x.x')/|x|^2 is O(1/n) per Gram entry, so the norm acts as D Omega D;
  - QK-norm acts inside fixed D = 64. Its projection does not vanish, and joint.py does not drop it: `qk` is JVP'd
    pathwise through `rms_norm` and `rotary`;
  - RoPE is linear;
  - in attention, E[A v (dA v + A v')^T] = 0, because dA is linear in (q', k'), which are independent of the primal,
    and v' is independent of v;
  - in SwiGLU, (c S(c))' is the correct multiplier: the term S(c) Omega comes from w3', the term c S'(c) Omega from
    silu' and w1', and the cross terms vanish because w1 and w3 are independent;
  - GQA sharing does not change per-head expectations.
- **Executed check (N).** At every layer (embedding, 4 blocks, final norm) I measured the rms of the normalised cross
  Gram times sqrt(n). It is 1.00-1.04 and flat at n = 256, 512, 1024 and 2048 (`finite.log`). That is pure
  n^-1/2 noise with no O(1) part.

### Claim 2
- **Linearity (P).** Given claim 1, each layer's map is linear in Omega:
  - attention: E[dA C dA^T] is a Gaussian second moment of the tangent, so it is linear in Omega;
  - E[A Omega A^T] is linear in Omega;
  - norm and MLP are Schur or diagonal scalings.
  With independent xi_v, E[Gram] = sum_v w_v J_v J_v^T, which is exactly the per-id sum.
- **Adam's sign (P, code reading).** It is applied before the tangent, on the summed row. Stein pairs J_{a,v} only with
  psi(G_v), where G_v sums every step occurrence of v. Its factor h(e_v)/sqrt(V'_v) uses V'_v over all occurrence pairs.
  So the per-id tangent is a fixed isotropic vector of variance w_v. Ω0 in `tangent` is sum_v w_v o_v o_v^T, held
  occurrences included.
- **Executed check (N).** The independent-xi seed means at width n were compared with joint.ab's x (seed 1, S =
  256/256/4096):

  | n | seeds | a | b | relative x error |
  |---|---|---|---|---|
  | 256 | 400 | -1.5% | -0.0% | 0.8% |
  | 512 | 200 | -0.8% | -0.2% | 0.9% |
  | 1024 | 100 | +0.2% | -1.0% | 0.8% |
  | 2048 | 30 | -0.2% | +0.3% | 0.7% |

  At n = 512 the seed-mean se is a 0.9% and b 1.0% for 64 seeds (`noise.log`), so every row is within noise.
- **A shared xi** (one vector on all ids, weighted sqrt(w_v)) gives a +200..210%, b +270..285% and relative x error
  ~164% at every n. So the shared tangent's cross-id terms are large and do not vanish with width, as claimed.
- **End to end** (`ref_adam.py`, `adam.log`): the actual Adam psi on the summed autograd gradient of all rows at once,
  with a sampled readout, decay 0, n = 512, 300 seeds. Against joint, a is +2.3% +- 2.6% and b_half is +0.27% +- 0.5%.
  This confirms that the sign of the summed row enters correctly through h(e_v)/sqrt(V'_v).

### Claim 3
- **Exact adjoint (P, code reading):**
  - The adjoint of Omega -> g_o g_v E[A Omega A^T] is E[A^T Gamma A].
  - For dA C dA^T: put phi = D^-1/2 sum_c beta_c^T A v_c, with beta_c ~ N(0, Gamma) and v_c ~ N(0, g_v C), i.i.d. over
    channels. Then E[phi'^2] = <Gamma, g_v E dA C dA^T>, and phi' = dq.q' + dk.k'. Since q' and k' are independent
    with per-channel covariance Omega, the adjoint is E[dq dq^T + dk dk^T]. The q and k gains cancel under QK-norm.
- **Order of passes.** The reverse order (MLP adjoint, then attention), the D scalings, the final norm on R and the
  sampling of Gamma (PSD: R = Y (I - 11^T/K) Y^T, and every map preserves PSD) are all correct. Cross-row Gamma blocks
  come from joint draws over the whole step batch.
- **Executed check (N).** V'_v at width n against joint's adjoint, for the four ids including the cross-row and
  three-row ids: within -1.3%..+1.6% at n = 512, 1024 and 2048 (-1.1%..+0.8% at 2048). That is within the 1-1.5%
  per-id seed se, with no trend in n. So the cross-row pairs, which the earlier code dropped, are now included and
  correct.

### Claim 4 (from the author's logs)
- **Per-id agreement with limit_tok** (`check_small.log`): V' within 0.25%, |dx|/|x| 7.5e-4. Confirmed.
- **B = 1 library** (`check_b1.log`): paired a +0.080% +- 0.058%, b -0.008% +- 0.041%. Confirmed.
- **Uniform B = 256 x 32** (`check_uniform.log`):
  - a: ratio 1.0009 with "se of the mean 0.123". That is **+-12%**, not +-0.12%. The a comparison against the
    library strata is therefore weak; my finite-width check above is the sharper test.
  - b: 0.9885 +- 1.2%. Confirmed.
- **MC seeds and S convergence** (`cmp_runs.log`): 0.04% and 0.1%. Confirmed.

### Claim 5
- **Arithmetic.** kappa = mean b / mean a = 6.2515e-4 / 0.14282 = 4.377e-3. The two batches give 4.444e-3 (se 2.6%)
  and 4.310e-3 (se 3.6%), so +-2.2% follows from the within-batch held-row se. Two batches are too few to estimate
  batch-to-batch variance; the observed spread of 3% is consistent with that se.
  - Actual next tokens: 6.2515e-4 / 0.6443 = 9.70e-4, from batches of 9.31e-4 and 1.015e-3 (9% apart).
  - **No error bar is given**, and `run_*.pt` keeps neither x nor a per-row a_real, so the error cannot be
    recomputed.
- **Held-target convention: NARROWED.**
  - `DataLaw.stream` (branch `kappa-limit-direct-certification-6na7oz-stream`) defines targets as the inputs shifted.
    `tp.kappa`'s docstring says that for a stream "the held-out targets ... are a stream's actual next tokens".
  - So the kappa that matches the engine's stream is **9.7e-4** (a_real), not 4.38e-3.
  - 4.38e-3 matches neither convention. Its step targets are actual next tokens, but its held targets are drawn
    independently from the unigram law. Under a `from_counts` law, both sets of targets would be drawn i.i.d.
  - The factor of 4.5 is the bigram correlation between a held position's next token and the step targets that follow
    the same id. It dominates a.
  - The derivation is unaffected: the readout is untied and independent of the held targets, so Stein and
    r0 = 1/K - e_y hold for targets that depend on the input. b does not depend on the held targets.
- **Cost** (20 min, 3.2 GB): matches the logs (1180 s, 3.20 GB).

## Must-fix
1. Headline kappa for the real-token stream: report 9.7e-4, the actual-next-token value that `DataLaw.stream` and
   `tp.kappa` use. Label 4.38e-3 as a hybrid (actual step targets, unigram held targets) or drop it.
2. Give 9.7e-4 an error bar. Save per-row a_real (or x) and report the held-row se plus the spread over batches. The
   two batches differ by 9%.
3. Correct the uniform-check a ratio to 1.001 +- 12% (not +-0.12%). Say that this check constrains a only weakly.

Optional: cite this file's finite-width check (claims 1-3) as the gold-standard validation of the three-pass method.
