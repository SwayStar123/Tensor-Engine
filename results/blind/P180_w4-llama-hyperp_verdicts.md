# P180 w4 (Llama, hypersphere training): referee verdicts

Read: the question (`results/pro_prompts/P180_blind_w4-llama-hyperp.md`), the cells file, `C:/blind/p180-models/llama.py`.
Gauge: the cells file's canonical gauge (μ = 1, no branch multiplier, the L^-1 of the exit matrices in their init).

## DIFF 1: η of `blocks.*.mixer.wk.weight`, `blocks.*.mixer.wv.weight` (R1 n^-1/2, R2 1, R3 n^-1/2)

**Verdict: R1 = R3 (n^-1/2 L^0), as the asymptotic exponent. Confidence: high.** R2's 1 is wrong.

**Derivation.** Sphere-Muon step: ΔW = η‖W₀‖_F·O/‖O‖_F, O ≈ polar(N) with r non-zero (≈ unit) singular values, so
‖O‖_F = √r and ΔW has operator norm η‖W₀‖_F/√r on an r-dimensional row space. For `wk`/`wv` (fan_in n, fan_out n/4,
σ ∝ n^-1/2): ‖W₀‖_F = σ√(n·n/4) ∝ √n. Inputs z = attn_norm(x) have norm √n; under the standard LLN/coherence assumption
(the step's row space is spanned by the batch's own inputs, whose normalised Gram entries are Θ(1)), ‖O z‖ ≈ ‖z‖ = √n, so
the per-entry change of k (or v) is η·√n·√n/(√r·√(n/4)) ∝ η√n/√r. The gradient of one step is a sum of B·T = 256 outer
products (one per token, also through attention: ∂ℓ/∂k is per key token), and N adds momentum from a fixed number of
steps, so r ≤ min(n/4, R) with R bounded independently of n (batch, sequence length and step count fixed). Hence for
n/4 > R, r is constant and Θ(1) per-entry change needs η ∝ n^-1/2, exactly as for `wq`, `w1`, `w3`, `wo`, `w2`. Depth: the
relative step is invariant to the radius, and these are interior matrices whose features should move Θ(1) (the L^-1
lives in `wo`/`w2`'s radius): L^0. R2's 1 follows only if r ∝ n, i.e. if the gradient stays full rank (fan_out ≤ tokens
in the momentum horizon), which it does at the reference size (64 output rows < 256 tokens) but not as n → ∞. Reading
the rank at the reference size and extrapolating it is the error; and the same reasoning would also make `wq` (and,
with momentum, the others) unsaturated at the reference, so R2's special case of `wk`/`wv` is internally inconsistent.

Caveat (R1 states it; it is correct): the true rule is not a monomial at practical widths. With R_eff the effective rank of
the Nesterov direction after Newton–Schulz (bounded by distinct tokens in the momentum horizon, and by which small
singular values the 5 quintic iterations lift), η ∝ √(min(c·n, R_eff)/n)·(coherent fraction), with the crossover at
n/4 ≈ R_eff for `wk`/`wv` and at n ≈ R_eff for `wq`. n^-1/2 is the asymptotic exponent and the right answer to the
question's limit. Assumption it rests on: coherent action of the step on inputs (data with repeated tokens / Θ(1) Gram
overlaps, fixed vocabulary); under fully incoherent inputs the exponent would differ. That assumption is shared by all
seven Muon cells and all three answers, so it does not discriminate.

**Experiment.** `C:/blind/p180-referee-w4-llama-hyperp/rank_probe.py` (log `rank_probe.log`). `Llama(width=n, depth=1)`
with vocab reduced to 1024 (uniform random tokens), n ∈ {256, 512, 1024, 2048, 4096}, seeds 0, 1, 2, at init (weights not
updated). Per matrix: Nesterov direction from 1 batch, and from 8 distinct batches accumulated in momentum (β = 0.95,
fixed weights; mimics rank build-up over steps), 5 quintic NS iterations (3.4445, −4.7750, 2.0315), step
‖W₀‖_F·O/‖O‖_F at η = 1; measured rms(Δk)/rms(k) on the training batch and on a fresh batch. Slope of that ratio vs n is
minus the η exponent needed. Results (mean ± std over 3 seeds):

| matrix | momentum | ‖O‖_F² at n = 256 → 4096 | slope n=256..1024 (train) | slope n=1024..4096 (train / fresh) |
|---|---|---|---|---|
| wk | 1 batch | 48 → 102 → 189 → 188 → 188 | +0.306 ± 0.003 | **+0.508 ± 0.008** / +0.348 ± 0.009 |
| wv | 1 batch | 53 → 102 → 189 → 188 → 187 | +0.307 ± 0.008 | **+0.507 ± 0.010** / +0.354 ± 0.009 |
| wq (control) | 1 batch | 182 → 183 → 196 → 190 → 186 | +0.479 ± 0.007 | +0.517 ± 0.008 / +0.363 ± 0.010 |
| wk | 8 batches | 48 → 104 → 218 → 420 → 752 | +0.170 ± 0.005 | +0.245 ± 0.002 / +0.322 ± 0.003 |
| wv | 8 batches | 48 → 108 → 216 → 428 → 739 | +0.177 ± 0.004 | +0.245 ± 0.003 / +0.321 ± 0.003 |
| wq (control) | 8 batches | 208 → 421 → 731 → 726 → 722 | +0.082 ± 0.003 | **+0.521 ± 0.001** / +0.475 ± 0.012 |

Reading: once the rank saturates (1 batch: n ≥ 1024 for wk/wv; 8 batches: n ≥ 1024 for wq), the slope is +1/2 within
noise, i.e. η ∝ n^-1/2; wk/wv behave exactly like wq, shifted to a 4× larger n. Before saturation the slope is between 0
and 1/2 (wk/wv: 0.17–0.31), so even pre-crossover R2's exponent 0 is not what is measured (when r is below the number of
distinct inputs, O's row space covers only part of each input). With 8 batches wk/wv are still pre-saturation at
n = 4096 (‖O‖_F² still ∝ n), showing the crossover moves out with the momentum horizon: a finite-width correction, not a
different asymptote. Fresh-batch slopes are lower because only part of a fresh batch's tokens occur in the training batch
(reduced, uniform vocabulary); the coherent component still scales as √n. Measures one step at init only, not training.

## AGREE cells: shared errors

None found. Checked from first principles: `tok` (σ 1, η 1, ε n^-1 = active-row gradient entry Θ(1/n), λ 1); `out`
(σ n^-1 sets radius √(V/n); relative Adam step with U entries ~1/√(nV) gives Δlogit Θ(η) coherent, so η 1; gradient
entries Θ(1), ε 1); `norm` gain (gradient Θ(1/n), η 1 gives Θ(1) logit change); interior gains (gradient carries the exit
matrices' L^-1: Θ(1/(nL)), ε n^-1 L^-1, η 1 moves each branch by Θ(1/L)); Muon interiors η n^-1/2 L^0 and exits η n^-1/2
with σ n^-1/2 L^-1 (branch move Θ(1/L), α = 1, a valid choice in [½, 1]); NS ε = ‖N‖_F scale (L^-1 interiors, 1 exits);
no weight decay on sphere groups; β's fixed (batch, steps fixed). The n^-1/2 for all seven Muon matrices rests on the
coherent-input assumption and is the asymptotic exponent with a momentum-dependent finite-width crossover (see DIFF 1);
that is a caveat, not an error.

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | η of `blocks.*.mixer.wk.weight`, `blocks.*.mixer.wv.weight` | R1 = R3 (n^-1/2; asymptotic, non-monomial crossover at finite n) | high |
