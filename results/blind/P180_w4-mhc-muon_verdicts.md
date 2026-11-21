# P180 (w4-mhc-muon): blind referee verdicts

Inputs read: the question, the cells file, `C:/blind/p180-models/mhc.py`. Probes (CPU, 4 threads, one at a time) are in
`C:/blind/p180-referee-w4-mhc-muon/`: `probe_width.py` (gradient-entry RMS per tensor, and hc.fn's fn row groups pre
[0:4] / post [4:8] / res [8:24], measured at steps t = 0, 1, 3, 10, 30 on 4 fixed eval batches), `probe_backprop.py`
(the share of the stream gradient that flows back through the hc.fn / collapse.fn projections, and the logit terms
W0·Δu vs ΔW·u), `probe_head.py` (control: the head's ΔW·h), `probe_depth.py` (source form vs the R1/R2 form),
`analyse.py` (fits). Setup in every run: vocab 256, data from a fixed random sparse Markov chain, the question's batch
of 8 × 32 tokens unless stated, head std × (64/n)^½ (so ∝ n^-1), hc.fn / collapse.fn std either the source default
("fan-in", ∝ n^-½) or × (64/n)^½ ("readout", ∝ n^-1). Optimiser exponents are the agreed ones: Muon η ∝ n^-½ (wo, w2
also ∝ L^-1 in the source form), AdamW η ∝ n^-1 on head and fn, n^0 elsewhere; base lr 1e-2, Adam ε = 1e-12 (so
the measured gradients are not shaped by ε), λ = 0. Slopes are the fit of log RMS against log n over n = 64, 128,
256, 512 (or against log L over L = 1, 2, 4, 8, 16), mean ± sd over seeds 0, 1, 2. "Small batch" = a diagnostic
rerun at 2 × 16 tokens with n = 128 ... 1024 (outside the question's setup, used only to move further past the
tokens-per-step scale).

Two calibration facts for reading every training-time slope: (i) the standard μP readout itself, the head with
η ∝ n^-1, shows ΔW_head·h slope −0.31, −0.29, −0.24, −0.24 at t = 1, 3, 10, 30 (`probe_head.py`), so at
n ≤ 512 against 256 tokens a step every coherence-based quantity carries a pre-asymptotic bias of about −0.25;
(ii) the agreed per-coordinate gradients come out as predicted at all t (embed −1.00 … −0.96, every RMSNorm gain
−0.95 … −1.16, head 0.00 … +0.03), so the probe measures what it should.

## DIFF 1: form of the sublayer update (every L exponent)

**Verdict: R1 = R2. Confidence: medium.**

At zero logits Sinkhorn gives B = J/4 (complete averaging), and in training B stays a Θ(1) distance from any
permutation for any finite number of steps. So in the source form X' = BᵀX + C ⊗ F, each sublayer wipes out the
stream differences D a Θ(1) fraction at a time. D is then only the last few branches' writes (post_k − mean)·F, each
of size L^-1, so D = Θ(L^-1), and the 4 streams become identical as L → ∞. On identical streams the read A acts only
radially (the RMSNorm removes it) and the column-normalised B does nothing. So the pre and res parameters lose their
effect: about L^-2 per sublayer, L^-1 summed over the 2L sublayers. That is a degenerate depth limit for the mHC
machinery, which the question rules out ("non-degenerate … in every layer"). R1/R2's form puts the multiplier on the
whole sublayer increment, X + L^-1[(Bᵀ − I)X + C ⊗ F]. Then the mixing changes D by O(L^-1) per sublayer, D builds up
over depth the way an ODE state does, and the leak through ε_S is ε_S·L^-1 per sublayer (2ε_S in total), so the fixed
ε_S of the question is harmless. This is a residual-branch multiplier, which the question allows ("any residual-branch
or other multiplier you introduce, and where"), and at L = 1 it is the source. R3 keeps the source form, but it has to
assume ε_S ∝ L^-1, which contradicts the question (ε_S = 10⁻⁶ fixed). Even with that assumption its limit keeps the
D ∝ L^-1 degeneracy. (The leak R3 worries about is real but needs L ~ 10⁶. The degeneracy is not small at any L.)

Experiment (`probe_depth.py`, n = 64, L = 1 … 16, seeds 0-2): the stream-difference ratio ‖X − mean_streams X‖/‖X‖
at the collapse input has slope **−1.00 ± 0.01 (init), −1.05 ± 0.06 (t = 30)** in the source form, and −0.54 ± 0.02
and −0.58 ± 0.05 in the R1/R2 form. In the R1/R2 form the per-sublayer writes are independent at init, so they add
incoherently (L^-½); they should approach L^0 as training correlates them, and are not there by t = 30. Middle-block
base_pre gradient: source −1.95 ± 0.05 / −1.64 ± 0.17, which bears out R3's L^-2 *within its own form*; R1/R2 form
−1.64 ± 0.06 / −0.69 ± 0.21. base_res: source −1.06 / −2.64, R1/R2 −1.88 / −0.90. Training losses are equal
across forms to 3 decimals at every L, so the R1/R2 form costs nothing at these depths.

## DIFF 2: init σ of `blocks.*.attn.hc.fn.weight`, `blocks.*.mlp.hc.fn.weight`, `collapse.fn.weight`

**Verdict (all 3 cells): R2 = R3 (n^-1). Confidence: high on stability, with a shared caveat (below).**

These are readouts: fan-in 4n, fixed fan-out (24 or 4), and an input u = rms_norm(flatten X) whose change Δu has
Θ(1) entries in training. The logit change is W0·Δu + ΔW·u. With row norm r = σ√(4n), the term W0·Δu is
r·‖Δu‖ = r√n once Δu has a Θ(1) component along W0's rows. That component is produced by the projection's own
backward signal: the stream gradient contains W0ᵀ(α·σ′·G). With fan-in rows (r = Θ(1)) this signal has entries
α·n^-½·G against the head path's n^-1, so as n grows it takes over the body updates, aligns Δu with W0's rows, and
moves the logits by √n. This is the classic fan-in readout failure under μP learning rates. At σ ∝ n^-1 the signal
has the same order as the head path and W0·Δu = Θ(1). The agreed η ∝ n^-1 with λ ∝ n has its decay equilibrium at
entries ∝ n^-1. That is consistent with n^-1 init and inconsistent with R1's n^-½.

Experiment (`probe_backprop.py`, B = 8 × 32): the share of the last sublayer's stream gradient that comes through the
projections has slope **fan-in −0.01 ± 0.02 vs readout −0.51 ± 0.02 at t = 0, +0.47 ± 0.24 vs +0.07 ± 0.19 at t = 3,
+0.36 ± 0.05 vs +0.20 ± 0.05 at t = 10** (+0.12 vs +0.07 at t = 30). With every α set to 1 (a diagnostic, not the
source): +0.40 vs +0.06 at t = 3, +0.52 vs +0.40 at t = 10. The ratio W0·Δu / ΔW·u for the mlp hc.fn has slope +0.37,
+0.41, +0.35, +0.35 (t = 1, 3, 10, 30) under fan-in and −0.03 … −0.16 under readout. For collapse.fn it is +0.44 →
+0.80 under fan-in. So under fan-in the random init weights' response to feature learning grows against the learned
part, as predicted. The size is pre-asymptotic because α = 0.01 suppresses the backward channel.

**Caveat (affects AGREE cells, see the end).** At n^-1 the per-stream dynamic logits W0·u are O(n^-½), and they are
the only thing that breaks the 4-stream permutation symmetry (the embedding is copied, base_* = 0, and the hc
gradients and Adam updates are symmetric across streams in a symmetric state). In the strict limit the streams
therefore stay identical, and the pre / res parameters have no effect. Measured stream-difference ratio: readout
−0.51 ± 0.02 (t = 0), −0.71 ± 0.10 (t = 30); fan-in −0.01 ± 0.02, −0.27 ± 0.08. R1's fan-in init avoids this only
by being unstable. The fix that respects both requirements is a width-independent symmetry breaker (a Θ(1),
stream-asymmetric deterministic init of base_pre / base_post / base_res) with σ_fn ∝ n^-1. No answer gives one.

## DIFF 3: ε of the gates (7 cells)

All three answers size ε by the **init-time** gradient-entry scale. R2 says so explicitly; R1 and R3 do so
implicitly, which also shows in the agreed base_post n^-½. I judge on that convention, with the n^-1 projection init
of DIFF 2, and treat the training regime under "shared". A gate's gradient is Σ G·m, where m is its dynamic logit,
which is O(n^-½) at init under n^-1, so gate ε = (its bias's ε) × n^-½. Under R1's fan-in init m = Θ(1) and the
measured exponents are all about −½ (fan-in, t = 0: alpha_pre −0.51 ± 0.09, alpha_post −0.61 ± 0.01, alpha_res
−0.62 ± 0.11, collapse.alpha −0.57 ± 0.21). So R1 is internally consistent, and its error is inherited from DIFF 2.

| cell | verdict | argument / measurement (readout init, t = 0) | conf. |
|---|---|---|---|
| `blocks.*.attn.hc.alpha_post`, `blocks.*.mlp.hc.alpha_post` | **R2 = R3** (n^-1) | base_post's n^-½ × m's n^-½; measured −1.11 ± 0.01 (small batch −1.11 ± 0.22) | high (init regime) |
| `blocks.*.attn.hc.alpha_pre`, `blocks.*.mlp.hc.alpha_pre` | **R3** (n^-3/2) | base_pre's n^-1 × n^-½; measured −1.51 ± 0.09 (small batch −1.67 ± 0.13); R2's generic n^-1 misses the stream-difference factor | medium-high |
| `blocks.*.attn.hc.alpha_res`, `blocks.*.mlp.hc.alpha_res` | **none; R2 (undetermined) is the defensible answer** | base_res is itself doubly suppressed (DIFF 5), so the gate is about n^-2 by the argument; measured −1.86 ± 0.06 (small batch −1.39 ± 0.34). R3's n^-1 is too large by at least n^½, so ε would dominate √v̂ and freeze the gate | medium-low |
| `collapse.alpha` | **R3** (n^-3/2) | the collapse read acts like base_pre (radial on identical streams, before the final RMSNorm), times n^-½; measured −1.57 ± 0.21 (small batch −1.80 ± 0.12); R2's generic n^-1 is wrong | medium |

## DIFF 4: ε of `base_pre` (both sublayers) and `collapse.base`

**Verdict (3 cells): R3 (n^-1). Confidence: medium-high (base_pre), medium (collapse.base).**

dL/d base_pre_j = σ′·⟨dL/dz, X_j⟩. The RMSNorm projection removes the common part of the streams exactly (up to its
eps), so only the stream deviations D_j count. Under the n^-1 init these are α·O(n^-½). Their incoherent product with
an n^-1-entry adjoint gives n^-1. The collapse read is the same structure in front of the final RMSNorm. R2's generic
n^-½ (with "prefactor possibly very small") names the right suppression but gets the exponent wrong. R1's n^-½ is
correct only under its fan-in init (measured −0.48 ± 0.14, collapse −0.39 ± 0.07). Measured (readout, t = 0): mlp
base_pre −0.98 ± 0.14 (small batch −1.01 ± 0.10), collapse.base −0.89 ± 0.07 (small batch −1.05 ± 0.18). L (n/c):
R3's L^-2 holds in the source form (−1.95 ± 0.05, DIFF 1).

## DIFF 5: ε of `base_res` (both sublayers)

**Verdict (2 cells): R2 (no monomial / undetermined). R1 = R3's n^-½ is refuted under the n^-1 init. Confidence:
medium.**

At B ≈ J/4 the gradient for logit entry jk is ⟨g_k − ḡ, X_j − X̄⟩ (the Sinkhorn tangent is double-centred). So it
needs both the stream deviations D_j (O(n^-½)) and the output-stream gradient deviations g_k − ḡ (relative O(n^-½),
from the downstream asymmetric reads). By the incoherent argument that is n^-3/2. The ε_S leak is negligible:
measured base_res on the identical streams of blocks.0.attn is about 1e-19. Measured (readout, t = 0): −1.32 ± 0.15
(question's batch), −0.99 ± 0.10 (small batch), and still −1.17 / −1.31 at t = 30. So it is n^-1 … n^-3/2, not a
monomial fixed by the data, and always at least n^½ below n^-½. R1's n^-½ matches its own fan-in init (−0.51 ± 0.08).

## DIFF 6: ε of `blocks.*.attn.hc.fn.weight`, `blocks.*.mlp.hc.fn.weight`, `collapse.fn.weight`

An entry's gradient is (its row group's logit adjoint) × α × u_i. So each row group scales as its bias does. Under
the n^-1 init the groups differ: measured (t = 0) pre rows −1.03 ± 0.04, post rows −0.49 ± 0.02, res rows
−1.33 ± 0.03 (small batch −0.99, −0.47, −1.04). Under R1's fan-in init they coincide (−0.53, −0.49, −0.54).

| cell | verdict | argument | conf. |
|---|---|---|---|
| `blocks.*.attn.hc.fn.weight`, `blocks.*.mlp.hc.fn.weight` | **R2** (no single monomial; size ε to the smallest active group) | with one ε per tensor, no monomial tracks all three groups. R3's n^-1 tracks the pre rows only: it is negligible for the post rows (harmless) and too large for the res rows (it dominates their √v̂). R2 picks the safe side and states the structure, but gives no res-row monomial (n^-1 … n^-3/2 measured) | low-medium |
| `collapse.fn.weight` | **R3** (n^-1) | one row group (pre-type), equal to collapse.base; measured −1.03 ± 0.03 (small batch −1.01 ± 0.13); R2's generic n^-½ and R1's n^-½ (fan-in) are wrong under n^-1 | medium-high |

For blocks.0.attn's hc the pre / res rows see identical streams at every step, so their gradient is float noise
(~1e-12 at n = 64). See the shared items below.

## AGREE cells: shared errors or unstated assumptions

1. **ε of `base_post` (n^-½) and every other hc / collapse ε comes from the init regime.** These gradients are
   width contractions. They are incoherent at init and coherent once the head and the features align. Measured
   slopes for mlp base_post: −0.38 (t = 0) → +0.28, +0.34, +0.36 (t = 3, 10, 30). alpha_post: −1.11 → +0.13, +0.28,
   +0.06. Small batch: base_post −0.74 → +0.11, +0.06; alpha_post → +0.05, +0.01; collapse.alpha → −0.15, −0.01.
   So in training they are about n^0, against init exponents of −½ … −3/2. No monomial ε tracks both regimes. The
   init-regime values make ε negligible against √v̂ in training, which is the benign direction (Adam tends to ε-free
   Adam), but it is an assumption none of the answers states as one. Severity: an unstated assumption, not a wrong
   exponent. Confidence: medium (training slopes are pre-asymptotic; see calibration (i)).
2. **Zero init of `base_pre`, `base_post`, `base_res` with σ_fn ∝ n^-1 makes the 4-stream structure degenerate as
   n → ∞** (DIFF 2 caveat). Stream differences are O(n^-½) at init and in training (slopes −0.51, −0.71), so the
   read / mix parameters' effect vanishes in the width limit. The question requires a non-degenerate update in every
   layer, which needs a width-independent symmetry breaker. Shared by all three: base_* = 0 in every answer. R1
   escapes only through its unstable fan-in init. Confidence: medium.
3. **The wildcard is wrong for `blocks.0.attn.hc`.** Its input is the copied embedding at every step, so the streams
   are exactly identical and `alpha_pre`, `base_pre`, `alpha_res`, `base_res` and the pre / res rows of `fn` get
   gradients at float-eps level only (measured ~1e-10, 1e-19 and 1e-12 to 1e-21 at n = 64, for every t). They have
   no width or depth rule. Their effect on the function is nil, and a small ε lets Adam turn that noise into moves
   of size Θ(η). This touches the ε, η and λ cells of these parameters. Confidence: high (exact symmetry of the
   source).
4. Everything else checks out: update assignment, μ = 1, Muon η ∝ n^-½ and λ ∝ n^½ (ηλ fixed, equilibrium
   operator norm Θ(1)), NS ε n^0, AdamW η ∝ n^-1 and λ ∝ n on head / fn (fn's ΔW·u slope tracks the head's control,
   −0.3), η n^0 on gains, gates and biases, embed σ 1, ε n^-1, head σ n^-1, ε 1, RMSNorm-gain ε n^-1, and fixed β's.

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | sublayer form; all L exponents | R1 = R2 | medium |
| 2 | init σ of the 3 fn projections | R2 = R3 (n^-1) | high (stability); shared symmetry caveat |
| 3 | ε alpha_post ×2 | R2 = R3 (n^-1) | high (init regime) |
| 3 | ε alpha_pre ×2 | R3 (n^-3/2) | medium-high |
| 3 | ε alpha_res ×2 | none; R2 (undetermined) closest | medium-low |
| 3 | ε collapse.alpha | R3 (n^-3/2) | medium |
| 4 | ε base_pre ×2, collapse.base | R3 (n^-1) | medium-high / medium |
| 5 | ε base_res ×2 | R2 (undetermined); n^-½ refuted | medium |
| 6 | ε hc.fn ×2 | R2 (no single monomial) | low-medium |
| 6 | ε collapse.fn | R3 (n^-1) | medium-high |

The ε verdicts assume the n^-1 projection init (DIFF 2). Under R1's own fan-in init, R1's uniform n^-½ is correct at
t = 0 for every DIFF 3-6 cell.
