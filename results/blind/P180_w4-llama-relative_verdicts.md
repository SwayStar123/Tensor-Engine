# P180 w4 (Llama, LAMB / LARS relative step): referee verdicts

Inputs read: the question (`results/pro_prompts/P180_blind_w4-llama-relative.md`), the cells file, `C:/blind/p180-models/llama.py`.
Probes: `C:/blind/p180-referee-w4-llama-relative/wd_probe.py` (logs `lamb_hidden_only.log`, `lars_hidden_only.log`, fit
`fit.py` / `fit.txt`; a first run `lamb.log` that also decayed the non-block parameters, see below).

## DIFF 1: λ of the seven block matrices (wq, wk, wv, wo, w1, w3, w2), both tables (14 raw cells)

**Verdict: R1 = R2 (λ ∝ n^1/2, i.e. ηλ = Θ(1)). Confidence: high.** R3 (λ ∝ n^-1/2, ηλ ∝ n^-1) is stable but degenerate:
the tuned decay's effect vanishes as n^-1, so the large-width limit is the λ = 0 limit and λ0 does not transfer.

Derivation. Write a matrix as W = s·Ŵ with s = RMS(W). Both optimizers apply decay first, then U = RMS(W)·D/RMS(D)
(D = Q for LAMB, M for LARS). So:
- decay acts only on the scale: s ← (1 − ηλ)s, Ŵ unchanged;
- the step changes Ŵ by η·D/RMS(D), independent of s and of λ.

λ therefore enters the dynamics only through the scale trajectory s_t/s_0. Hidden matrices have η ∝ n^-1/2, so the
step's accumulated Frobenius share of W is O(ηT) → 0 (the standard μP fact: the update is low-rank and Θ(1) in action,
negligible in Frobenius). In the limit, s_t/s_0 = (1 − ηλ)^t. That ratio reaches the function in three ways:
- the output scale of wv, wo, w1, w3, w2 relative to the undecayed stream (embedding);
- the reweighting of past gradients in m, v or M, since G ∝ 1/s for the scale-invariant wq and wk behind QK-norm and
  depends on s for the others, which shifts the effective β;
- LAMB's ε against √v̂.

All three are width-independent iff ηλ is width-independent. With η ∝ n^-1/2 that means λ ∝ n^1/2, so R1 = R2. The same
holds in L: η is L^0 for these rows, so λ is L^0 (agreed). R1 = R2 are also the only internally consistent tables. Every
row with η ∝ 1 (embedding, gains, readout) gets λ ∝ 1 in all three answers, i.e. ηλ fixed, and R3 departs from that
principle only on the block matrices. R3's stated assumptions (relative steps keep the init scale; no radius is
restoring) show that decay is not needed for stability, which is true. They do not single out n^-1/2: they permit any
ηλ = O(1), including 0. Stability and maximal update alone leave λ underdetermined, as R1 and R2 say. Non-degeneracy
of the tuned hyperparameter (decay keeps a Θ(1), width-independent effect) fixes ηλ = Θ(1).

Qualifier (minor, not an exponent error): at the base width the step itself grows s (ratio 1.20 over 30 steps at
n = 256, λ = 0). That growth vanishes as n^-1/2·ηT, so the exact finite-width norm trajectory is not a single monomial.
ηλ = Θ(1) is the correct limit exponent, with an O(η0·T·(256/n)^1/2) correction.

Experiment (CPU, 4 threads). The Llama from `llama.py` at L = 2 with reduced vocabulary V = 512, on synthetic bigram
data (random 4-successor table), batch 8 × 32, 30 steps. Inits are as in the agreed tables: wo and w2 times 1/L, readout
N(0, 1/n²). η_hidden = 0.03·(n/256)^-1/2 and η = 0.03 elsewhere, ε = 1e-12. Decay is on the seven block matrices only;
the other parameters get λ = 0, to isolate this cell. ηλ = 0.02 at n = 256. Arms: A = R1/R2 scaling, B = R3 scaling,
Z = no decay, with the same seed and data. n ∈ {128, 256, 512, 1024, 2048}, seeds 0, 1, 2.

Two quantities, both measured at the end of training (step 30):
- the decay's effect on the function: D = RMS(f_arm − f_Z) / RMS(f_Z − f_init), computed on held-out-batch logits;
- RMS(W_30)/RMS(W_0) for `blocks.0.mlp.w1` and `blocks.0.mixer.wv`.

Fitted log-log slope of D over n = 256 … 2048 (per-seed fits, mean ± sd over 3 seeds):

| optimizer | A = R1/R2 (λ ∝ n^1/2) | B = R3 (λ ∝ n^-1/2) |
|---|---|---|
| LAMB | −0.059 ± 0.005 (D: 0.237 → 0.212) | −1.137 ± 0.014 (D: 0.237 → 0.022) |
| LARS | −0.084 ± 0.014 (D: 0.219 → 0.184) | −1.189 ± 0.008 (D: 0.219 → 0.019) |

For the w1 weight-norm ratio under LAMB, A gives 0.716 → 0.568 at n = 2048, converging to 0.98^30 = 0.545. B gives
0.716 → 0.955, converging to 1, so the decay switches off. The no-decay ratio Z is 1.21 → 1.03. That is the vanishing
update-growth term, and it also explains A's small residual slope.

A first run that also decayed the embedding, gains and readout (ηλ = 0.02, identical in both arms) gave D ≈ 0.72 in
both arms at every width (`lamb.log`). The non-block decay dominates the logits there, which is why the probe isolates
the block matrices.

## DIFF 2: Table 2 (LARS) 1 − β2 (12 cells)

**Verdict: R1 = R2 (N/A). Confidence: high.** LARS as posed has a single heavy-ball coefficient β and no second
moment. R3's printed "1" refers to a coefficient that does not exist. It is harmless, but it is not a valid entry and
not a substantive disagreement.

## AGREE cells: check for a shared error

No shared error found. Checked from first principles:
- **Init.** The source default is right for the embedding (N(0,1)), for the hidden matrices (nn.Linear ∝ fan_in^-1/2)
  and for the gains (ones). The readout must change from the default fan_in^-1/2 to n^-1 (μP readout). The exits wo and
  w2 take L^-1 (α = 1).
- **η.** Matrices with RMS(W) ∝ n^-1/2 need η ∝ n^-1/2 to give per-entry steps ∝ n^-1. The coherent action of a
  Frobenius-normalised, rank-capped direction is the same for LAMB's Q and for LARS's M, so the same exponent holds for
  both. The readout at RMS n^-1 takes η ∝ 1, and so do the embedding and gains. In L everything is L^0, so the exits
  move each branch by Θ(1/L).
- **LAMB ε.** The gradient entry scales are:
  - n^-1 for the embedding, the exits and `norm.weight`;
  - n^-1 L^-1 for the block interiors and the pre-norm gains, which sit behind an L^-1 exit;
  - 1 for the readout.
  All agree.
- **β.** Fixed, since batch, steps and data are fixed.
- **λ = 1 on the η = 1 rows.** Consistent with ηλ fixed.

Two assumptions all three share, both defensible defaults rather than errors:
- **α = 1 (CompleteP-style L^-1 exit), not ½.** α = 1 is the choice that keeps every layer inside the multi-layer
  branches non-lazy as L → ∞, which matches "maximal, non-degenerate feature update in every layer". α = ½ would change
  the exit init to L^-1/2 and the depth factors of η and ε.
- **ε at the gradient scale, not derived from stability or maximality.** R1 and R2 say this explicitly. It is right
  under the rule that ε neither dominates nor vanishes against √v̂.

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | λ of wq, wk, wv, wo, w1, w3, w2, Tables 1 and 2 (14) | R1 = R2 (n^1/2; ηλ = Θ(1)) | high |
| 2 | Table 2 1 − β2 (12) | R1 = R2 (N/A); R3's "1" refers to a nonexistent coefficient | high |
| AGREE | all others | no shared error; α = 1 and gradient-tracking ε are shared stated assumptions | high |
