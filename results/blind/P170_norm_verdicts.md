# P170-norm: referee verdicts

Scope: every DIFF in `P170_norm_cells.md` (all in `ProbeFeatureMean`), plus a check of the AGREE cells. Probes are small
CPU runs of the source model (`C:/blind/p170-models/prim_norm.py`, full vocabulary 256, batch 8 × 16), scripts in
`C:/blind/p170-referee-norm/`. Data for training probes: a fixed random 256-state Markov chain (4 successors per token).
Slopes are least-squares fits of log RMS against log n over n = 128, 256, 512, 1024, 2048 unless stated, mean ± sd over
seeds.

Notation for `ProbeFeatureMean`: x = tok(idx), h = A x, m = head mean of h (32 channels), y = B m (B n × 32), logits =
R y. M = R B (256 × 32) is the effective map from m to the logits, δ = ∂ℓ/∂logits (order one, fixed size), s_R is the
readout std. Facts used throughout: m ~ n^-1/2 at init (mean of n/32 independent heads; structural, not an init
choice); M's entries are √n · s_R (a CLT sum of independent terms), so 1 under the default readout (config D) and n^-1/2
under s_R ∝ n^-1 (config R); ∂ℓ/∂h is ∂ℓ/∂m / (n/32), identical across heads (coherent), so a's and tok's updates move m
as much as h.

## DIFF 5. Table T, config D, init gradient of [t1] `h` and [t2] `m`

Verdict: **R3** ([t1] n^-1, [t2] 1). Confidence: **high**.

∂ℓ/∂m = Bᵀ Rᵀ δ = Mᵀ δ. At init B and R are independent and centred, so each entry of M is a sum of n independent terms
of size s_R · s_B: √n · n^-1/2 · 1 = 1. Hence ∂ℓ/∂m ~ 1 and ∂ℓ/∂h = (32/n) ∂ℓ/∂m ~ n^-1. R2's n^1/2 (and n^-1/2) is the
coherent-sum size, which needs a correlation between B and R that does not exist at init.

Experiment (`probe.py init`, 6 seeds): config D slopes ∂ℓ/∂h −0.998 ± 0.003, ∂ℓ/∂m +0.002 ± 0.003, ∂ℓ/∂y
−0.498 ± 0.001; also m −0.502 ± 0.006, y −0.501 ± 0.004. Config R (out std ∝ n^-1): −1.498 ± 0.003, −0.498 ± 0.003,
−0.998 ± 0.001, matching the AGREE-2 config-R cells.

## DIFF 4. Table 2 (SGD), config D, η and λ of `tok.weight`, `a.weight`, `b.weight` (6 cells)

Verdict: **R1=R3** (η n, 1, 1; λ n^-1, 1, 1). Confidence: **high**.

- `a`: ΔA = −η ∂ℓ/∂h xᵀ, Δh = −η ∂ℓ/∂h (xᵀx′) ~ η · n^-1 · n = η, identical across heads, so Δm ~ η: exponent 0 gives
  Δm = Θ(1) (m goes from n^-1/2 to order one).
- `tok`: ∂ℓ/∂x = Aᵀ ∂ℓ/∂h ~ n^-1; Δh = A Δx = −η A Aᵀ ∂ℓ/∂h ≈ −η ∂ℓ/∂h (A Aᵀ ≈ I), whose coherent part survives the
  mean: Δm ~ η n^-1, so exponent 1, and Δx is then order one.
- `b`: ΔB = −η Rᵀ G with G = Σ_t δ_t m_tᵀ (256 × 32), so ΔM = R ΔB = −η R Rᵀ G, and R Rᵀ → n s_R² I = O(1). Once m is
  order one (G order one), exponent 0 changes M by Θ(1); exponent 1/2 changes it by n^1/2 (unstable).
- R2's three rates are each n^-1/2 off in the direction its DIFF-5 error predicts (it takes ∂ℓ/∂m ~ n^1/2). Under the
  true gradients its tok / a rates move m by n^-1/2 per step, so m and the logits stay n^-1/2 for any fixed number of
  steps (degenerate); its b rate is only consistent with that degenerate m.
- λ: every table keeps ηλ fixed, so λ follows η; same winner.

Experiments:
- `probe.py sgd` (30 steps, all base lr 0.5 at n = 256, 4 seeds), RMS after training: R1=R3 rates m slope
  −0.045 ± 0.014, logits −0.133 ± 0.027 (m ≈ 0.94 → 0.84, order one); R2 rates m −0.419 ± 0.027, logits
  −0.520 ± 0.054 (m 1.12 → 0.35: the degenerate regime). The residual negative slope under R1=R3 is the finite-vocabulary
  effect in R Rᵀ below.
- `rrt.py` (b's step through R Rᵀ, 4 seeds, n = 256 … 65536): RMS(R Rᵀ G)/RMS(G) = 0.469, 0.373, 0.344, 0.336, 0.334 →
  1/3; local slopes −0.165, −0.060, −0.016, −0.004. So `b`'s SGD exponent is 0 asymptotically. (Full-model runs with b at
  exponent ½ do not resolve this at n ≤ 2048: the Marchenko–Pastur excess of R Rᵀ for a 256 × n readout falls with n and
  masks the +½; `sgd_b.py`, base lr 0.5 and 20, inconclusive and not used as evidence.)

## DIFF 3. Table 1 (AdamW), config D, η and λ of `b.weight` (2 cells)

Verdict: **R3** (η n^-1/2, λ n^1/2). Confidence: **high** (asymptotic statement; see the pre-asymptotic note).

Under Adam ΔB ≈ −η sign-like(Rᵀ G). Then ΔM = R ΔB: each entry is a sum over n of R_vi · sign((RᵀG)_ic), and R_vi is
correlated with that sign (E = √(2/π) s_R G_vc/‖G_c‖), so the sum is coherent: n · s_R = n^1/2 under the default
readout. With m order one after the first steps, the logit change from b's step is η n^1/2: exponent −1/2 is the largest
stable rate (R3's 1/(n s_R)). R2's exponent 0 makes b's per-step logit change grow like n^1/2. This rests on the init
readout R0 dominating the learned ΔR in R Rᵀ-type products; asymptotically true (ΔR entries ~ n^-1 ≪ n^-1/2).

Experiments:
- `bstep_lowout.py` (logit-change RMS per unit sign step of b, after 30 AdamW steps under R3's rules with out base lr
  1e-4 so R0 dominates; 4 seeds): slope +0.249 ± 0.024 over n = 128 … 2048; `bstep_big.py` over n = 1024, 2048, 4096:
  +0.397 ± 0.029 and rising toward ½ (m stays order one, slope −0.02 … −0.04). At init (m ~ n^-1/2) the same quantity
  has slope −0.230 ± 0.007 (coherent n^0 plus random n^-1/2 parts).
- Pre-asymptotic note: with out base lr 1e-2 (`bstep.py`) the learned readout dominates R at n ≤ 2048 (ΔR ≫ R0) and the
  slope is −0.090 ± 0.009; `probe.py adam` (30 full AdamW steps, base lr 1e-2) shows no blow-up for either rate at
  n ≤ 2048 (logits slope +0.005 ± 0.005 for R3, −0.026 ± 0.007 for R2). The crossover to the n^1/2 growth sits where R0's
  n^-1/2 overtakes the accumulated ΔR, which depends on the readout's base lr; R2's rule is the one that fails as n → ∞.

## DIFF 1. Table 1 (AdamW) `out.weight` init σ, offered set

Verdict: **R1=R3** on n^-1 (config R) being the right readout init; R3's additional D entry is correct as a
characterised sub-maximal alternative; R2's D-only answer is not wrong for stability but misses the maximal choice.
Confidence: **medium**.

Under config R (s_R ∝ n^-1) and the agreed config-R rates (tok 1, a n^-1, b 1, out n^-1) every layer's own update
moves its output by Θ(1) per coordinate: Adam's first step moves m (and so y, h) by Θ(1) whatever the gradient size, b's
weights change by Θ(1) and ΔB m = Θ(1), and R ΔB m = Θ(1) (coherent sum n · n^-1), with the init logits vanishing (n^-1)
and M_0 → 0. Under config D the best b rate is n^-1/2 (DIFF 3): the network trains stably and M, y (through B Δm), m, h,
logits all move Θ(1), but b's own contribution ΔB m is n^-1/2 per coordinate (b is lazy), and M_0 = R0 B0 is an order-one
random 256 × 32 matrix that persists. The question asks for a maximal update in every layer, which config R delivers and
D does not for b; the remaining dependence is on reading "maximal" per coordinate of b's output (my reading) rather than
only at the function level (where D is also maximal) — hence medium.

## DIFF 2. `b.weight` init σ n^1/2 with `out.weight` n^-1 (config B), Tables 1 and 2 (3 cells)

Verdict: **R2=R3** (default `b.weight` init only; for Table 2 `out.weight` the default n^-1/2, which R1 also offers).
R1's config B is a stable but degenerate configuration, not a correct answer to the question. Confidence: **high**.

With B ~ n^1/2, y = B m is order one at init only because m is n^-1/2; any Θ(1) change of m would make y ~ n^1/2. So
config B must cap Δm (hence Δh, the updates of `a` and `tok`) at n^-1/2, which R1 itself states. That violates the
question's "maximal, non-degenerate feature update in every layer". Vanishing y at init under D or R is not instability:
it becomes order one after the first step(s) (Adam) or is handled by the D configuration (SGD). Config B is not
abc-equivalent to D or R (it changes the init function and the reachable updates), so it is not an equivalent gauge.

## AGREE cells: shared errors

None found. Checked by derivation, and by measurement for the init gradients (`normgrads.py`, readout std ∝ n^-1,
6 seeds): `ProbeRMSNorm` tok −1.000 ± 0.003, a −0.997 ± 0.007, norm.weight −1.033 ± 0.010, b −1.000 ± 0.002, out
+0.003 ± 0.003; `ProbeLayerNorm` the same plus norm.bias −0.986 ± 0.007; `ProbeHeadNorm` shared gain −0.582 ± 0.048
(= −½: n/32 centred head contributions add incoherently), others as RMSNorm. These match every agreed ε (n^-1; head gain
n^-1/2; readout 1) and the agreed Table T gradient rows. The SGD rates (tok n, a 1, gain / bias n, b 1, out n^-1; head
gain 1) follow from the same gradients. The two stated caveats are real but are not cell errors: the head gain's
gradient (and so its first SGD step) is n^-1/2 at init and order one once the readout has learned, so the fixed exponent
0 is the right single exponent; ε sized by the init gradient becomes negligible in groups whose gradient later grows.
`ProbeFeatureMean`'s agreed config-D / R rows (ε, η, Table T init RMS and per-step changes) also check out.

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | Table 1 `out.weight` init σ (offered set) | R1=R3 (n^-1); R3's D alternative also correct as sub-maximal; R2 incomplete | medium |
| 2 | `b.weight` σ Tables 1, 2; Table 2 `out.weight` σ (config B) | R2=R3 (default only; B is degenerate for `a`, `tok`) | high |
| 3 | Table 1 config D `b.weight` η, λ | R3 (η n^-1/2, λ n^1/2) | high (asymptotic) |
| 4 | Table 2 config D `tok`, `a`, `b` η, λ | R1=R3 (η n, 1, 1; λ n^-1, 1, 1) | high |
| 5 | Table T config D init grad [t1] `h`, [t2] `m` | R3 ([t1] n^-1, [t2] 1) | high |

No shared error in the AGREE cells.
