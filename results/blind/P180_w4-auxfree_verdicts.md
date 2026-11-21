# P180 w4-auxfree: Stage-2 referee verdicts

Scope: the question (`results/pro_prompts/P180_blind_w4-auxfree.md`), the canonical cells
(`results/blind/P180_w4-auxfree_cells.md`) and `C:/blind/p180-models/moe.py` only. Probes: CPU, torch 2.13, 4 threads,
one process at a time, scripts in `C:/blind/p180-referee-w4-auxfree/`. Data in every probe: a random bigram chain over
the 256-token vocabulary (Dirichlet(0.1) rows, one chain per seed), batch 8 × 32 as in the question; model
`MoELM(n, 1, E, router="sigmoid", balance=True)` with the agreed σ_out = 1/n, router uniform with the stated std,
AdamW β = (0.9, 0.95), ε = 1e-30 (so √v̂ is observed unmasked), wd 0, lr 1e-2 (tok / norms) and 1e-2·64/n (matrices),
balance update with γ = 1e-3 after every step. Seeds 0, 1, 2 everywhere; slopes are mean ± sd over seeds.

## Common derivation for DIFFs 1, 2 and 4

With the mean cross-entropy over P = 256 tokens, expert e's gradient on a step is (1/256) Σ_{t∈S_e} w_t·G_t, with
|S_e| the tokens selecting e (mean 512/E). The top-k passes no gradient and the router logit of an unselected expert
does not enter `scores.gather`, so router row e has the same structure. If the per-token terms are incoherent across
tokens, the gradient-entry RMS on a hit step is ∝ √(E[m | hit])/256, where E[m | hit] = 512/E for E ≪ 512 and → 1 for
E ≫ 512 (fixed batch). Hence the hit-step gradient scale is n^-1·(E/4)^-1/2 for E ≪ 512 and n^-1·E^0 asymptotically:
a crossover, not a monomial. √v̂ at a hit step follows the same law in the dense regime; once hits are sparse it is
(1 − β2)·g_hit² plus the decayed earlier hits, i.e. ∝ √max(1 − β2, q) with q = P(hit per step) ≈ 512/E (if routing
does not concentrate), again E^0 in the limit. Under fixed batch, steps and data, the limit E → ∞ is therefore the
single-token-hit regime, and the E exponent that keeps ε comparable to √v̂ there is 0.

Probe `eps_vs_E.py` (n = 64, E ∈ {4, 16, 64, 256, 1024, 2048}, 40 steps; `analyse.py`):
- step-1 (init) gradient RMS of hit experts vs E, local slopes: w_gate −0.50±0.01, −0.52±0.03, −0.38±0.02, −0.19±0.02,
  −0.08±0.02 (4→16→64→256→1024→2048); w_down the same within ±0.02; router rows −0.59±0.08, −0.53±0.11, −0.44±0.08,
  −0.25±0.08, −0.25±0.07.
- slope of log step-1 gradient RMS on log (mean tokens per hit expert), all E: w_gate 0.51±0.00, router 0.59±0.02,
  i.e. incoherent token sum (√m) for the experts, slightly super-√m for the router.
- √v̂ of the experts hit at step 40, local slopes: w_gate −0.66, −0.70, −0.44, −0.18±0.07, −0.10±0.07; w_down −0.48,
  −0.53, −0.33, −0.12±0.06, −0.07±0.05; router −0.70, −0.79, −0.54, −0.25±0.07, −0.12±0.08 (sd ≤ 0.04 where omitted).
- Routing concentrates (vocab 256, one block): at E = 2048 only 15–16 % of experts are hit at step 1 and the hit ones
  carry 3.2–3.3 tokens at step 40, so √v̂ flattens near E ≈ 512 here rather than at 512/(1 − β2) ≈ 10^4.

What it shows: R2's E^-1/2 is the correct dense-regime (pre-asymptotic, E ≲ 64 at this batch) law; every measured
slope decays toward 0 as m_hit → 1, as the asymptotic E^0 predicts. It measures init (step 1) and early training
(step 40), not late training.

## DIFF 1: Adam ε of `blocks.0.moe.w_gate`, `w_up`, `w_down` (3 cells)

**Verdict: R1=R3** (as the exponent in the stated limit E → ∞). Confidence: medium.

The n part n^-1 is common and right (δ at the expert output 1/n per coordinate, inputs Θ(1)). On E: in the limit at
fixed batch a hit carries O(1) tokens, so the gradient and √v̂ on a hit step are E^0 (derivation above, measured slopes
→ −0.1 by E = 1024–2048). R2's E^-1/2 rests on "every expert selected on every step", false in the limit, and its ε
falls relative to √v̂ without bound: safe (a negligible ε keeps the maximal-update exponents) but not tracking, so it is
an under-statement, not the tracking value. R1/R3's stated reason is partly wrong: in the dense regime the 512/E tokens
on one step change the size of the hit-step gradient (√m, measured), not only its frequency, so between the base E = 4
and saturation an E^0 ε grows relative to √v̂ by a bounded factor ≈ √128 ≈ 11 (measured step-1 ratio 1.94e-4 / 2.05e-5
≈ 9.5). The full answer is the crossover ε ∝ n^-1·√(E[m | hit]) (dense: n^-1 E^-1/2; limit: n^-1), which no answer
gives as such.

## DIFF 2: Adam ε of `blocks.0.moe.router.weight` (1 cell)

**Verdict: R1=R3** (E^0 in the limit; n^-1/2 agreed). Confidence: medium.

Same structure as DIFF 1: only the two selected rows of a token get gradient, so the row gradient on a hit step sums
O(1) tokens as E → ∞. Measured router slopes −0.59 → −0.25 (step 1) and −0.79 → −0.12 (√v̂, step 40) over
E = 4 … 2048, flattening. R2's E^-1/2 is the dense-regime law, under the same false every-step assumption. The
agreed n^-1/2 is init-matched (the logit gradient p(1 − s)⟨d, v_e − y⟩ is a random inner product of order n^-1/2 at
init and can reach order one once aligned); all three flag this, correctly.

## DIFF 3: init std of `blocks.0.moe.router.weight` (1 cell)

**Verdict: R1=R3** (std n^-1 E^0; bounded uniform is a refinement). Confidence: medium.

Derivation. At fixed E the router is readout-like (fan-out fixed, fan-in n): its backward W_r^T δ_r feeds the trained
change Δx of its own input, so W0[e]·Δx is a coherent sum ~ n·σ·corr; with δ_r of order one in training this needs
σ ≤ n^-1 (agreed n exponent). R2's E^{1/2} allowance needs that overlap to be diluted ∝ E^-1/2 across the E rows. It
is not: a token's backward reaches only its k = 2 selected rows, token-specific upstream parameters (embedding rows;
with vocab 256 each id occurs about once per step) carry that contribution undiluted, and the fixed step count bounds
how many distinct rows any token couples to independently of E. R2's min also reaches the SP default n^-1/2 for
E ≳ n, which breaks the readout condition in the joint limit. R1/R3's bounded uniform (|W| ≤ c/n) makes every logit
O(1) uniformly in E, including the top-2 maximum; a Gaussian of std 1/n would give a max ∝ n^-1/2·√(2 ln E), a
sub-polynomial effect, so the distribution choice does not change the exponent.

Probe `router_init.py` (after training, on a held eval batch, RMS over tokens of W0·Δx for each token's two selected
rows, vs an independent W' of equal std, the CLT baseline):
- n = 64, σ = 1/8 fixed, 100 steps: (W0·Δx, W'·Δx) = (0.34, 0.31), (0.48, 0.40), (0.68, 0.48), (0.84, 0.49) for
  E = 4, 16, 64, 256 (seed means; per-seed spread ≤ 0.05). The coherent excess √(W0² − W'²) ≈ 0.14, 0.26, 0.47, 0.69
  **grows** with E (≈ E^0.35 from 16 to 256), the opposite of the dilution R2's E^{1/2} assumes; R2's σ ∝ E^{1/2} would
  amplify it further. At 20 steps no coherent excess was detectable at any E (W0·Δx ≈ W'·Δx ≈ 0.25).
- n ∈ {64, 128, 256}, E = 16, σ ∝ n^-1/2 (default-like), 100 steps: coherent excess flat at ≈ 0.28 across n. The
  √n growth the derivation predicts for σ ∝ n^-1/2 is not visible at these sizes and horizon, so the n half of the
  argument against R2's E ≳ n branch rests on the derivation (late-time order-one router gradient), not on the probe.

## DIFF 4: what the E exponents of routed rows describe (framing, not a cell)

**Verdict: R1=R3.** Confidence: high.

At fixed batch and step count at most 512·T experts receive any gradient in T steps, so a uniformly chosen expert has
P(any gradient) ≤ min(1, 512T/E) → 0: no scaling gives a typical expert a non-degenerate update from its own gradient,
and E exponents of routed rows can only describe hit steps. R2's every-expert-every-step assumption contradicts its own
per-step hit probability 1 − (1 − 2/E)^256 → 512/E, and is what produces its E^-1/2 in DIFFs 1–2. (Measured: 69–71 %,
28 %, 15–16 % of experts hit at step 1 for E = 256, 1024, 2048.)

## AGREE cells: shared-error check

No AGREE exponent is wrong. One shared qualification, not recorded in the cells file:

- **lr of `w_gate`, `w_up`, `w_down`, `router.weight`: E^0 is the limit exponent, not a monomial over the transfer
  range.** An Adam step is the normalised sum over the m ≈ 512/E tokens an expert saw, and its alignment with each of
  those tokens falls as m grows. Probe `align_one_step.py` (first step at init, U = sign(G); RMS over routed tokens of
  (U_gate[e] x_t)/n): own batch 0.157, 0.227, 0.377, 0.586, 0.711 for E = 4, 16, 64, 256, 1024 at n = 64 and 0.115,
  0.194, 0.356, 0.584, 0.724 at n = 256 (seed spread ≤ 0.01); fresh batch 0.143 → 0.623 (n = 64), 0.093 → 0.652
  (n = 256). Local slope ≈ +0.32 over E = 4 … 256, saturating once m < 1. So at the agreed E^0 lr the per-token expert
  feature update grows by a bounded factor (≈ 4.4–7 here) from the base E = 4 to saturation: Θ(1) in E (exponent 0
  is correct in the limit), but the same crossover as ε. The ratio is also n-independent at small m and only weakly
  n-dependent at E = 4 (0.157 vs 0.115), consistent with the agreed n^-1.
- Router ε n^-1/2 (init-matched vs order-one trained gradient): flagged by all three; correct as a choice, since an
  init-dominating ε would suppress the early router update.
- Fixed β1, β2: defensible under the question's criterion; a hit's momentum tail moves an expert by Θ(1) lr units
  independently of E. Not an error.

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | Adam ε of `blocks.0.moe.w_gate`, `w_up`, `w_down` | R1=R3 (E^0 in the limit; R2's E^-1/2 is the dense-regime law; full answer is the crossover n^-1·√E[m \| hit]) | medium |
| 2 | Adam ε of `blocks.0.moe.router.weight` | R1=R3 (same structure) | medium |
| 3 | init std of `blocks.0.moe.router.weight` | R1=R3 (n^-1 E^0; bounded uniform a refinement) | medium |
| 4 | framing of routed-row E exponents | R1=R3 | high |
| AGREE | expert / router lr E^0 | correct limit exponent; shared unstated crossover (measured ≈ E^+0.32 over 4–256, saturating) | medium |
