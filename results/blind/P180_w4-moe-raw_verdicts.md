# P180 w4-moe-raw: Stage-2 referee verdicts

Canonical gauge of the cells file (μ = 1, `scale = 1`, R1/R2's E/4 absorbed into `w_down`). Notation: n^a E^b relative to
n = 64, E = 4. δ = gradient of the loss w.r.t. the residual stream at the MoE output (Θ(1/n) per coordinate with the agreed
readout init n^-1), p = raw softmax weight, m = tokens routed to one expert per step (mean 2·256/E, 128 at base).

## Experiments (all CPU, float64, `torch.set_num_threads(4)`, one process at a time)

Scripts in `C:/blind/p180-referee-w4-moe-raw/` (`probe.py` + variants, summariser `summ.py`, raw JSON next to them). The
source `MoELM(width=n, depth=1, experts=E, k=2, router="softmax", normalize=False)`, vocab 256, batch 8×32, data a fixed
random sparse bigram chain (4 successors per token). Readout init std set to the base std ·64/n. "Compensated" = source
`scale = E/4` (R1/R2's parameterisation, exactly their canonical cells); "uncompensated" = `scale = 1` (R3). Router init
std S0·64/n (S0 = the default std at n = 64) or "tiny" (S0·10^-3, so p = 1/E up to 10^-3; exact zero is avoided because
the top-k ties then send every token to experts 0 and 1). Seeds 0, 1, 2; slopes are per-seed log-log least-squares fits,
reported mean ± sd over seeds, plus the slope between the last two sizes.

## DIFF 1: `blocks.0.moe.w_down` σ, η, λ (routed-branch scale)

**Verdict: R1=R2. Confidence: high.**

Derivation. With router logits O(1) (and under the agreed router lr n^-1 they move by O(1) per step, a fixed number of
steps), every p_e ∈ [e^-2L/E, e^2L/E], so p = Θ(1/E). The routed output of a token is Σ_{s∈S} p_s v_s with |S| = 2; each
expert's value v_s and its Adam-normalised change are Θ(1) under the agreed expert rules, so without a factor the branch
output and its update are Θ(1/E): the MoE layer's contribution to the function vanishes as E → ∞ (degenerate). Adam's
scale invariance does not rescue it: it normalises the expert's own update, not the 1/E it is multiplied by. A factor E
(at base E/4) on the routed sum, equivalently (rule 1, exact) w_down σ ×E, η ×E, λ ×E^-1, restores Θ(1) at init and for
the update. R3's cells (no E) are the degenerate parameterisation.

Experiment (`probe_branch2.py`, n = 64, E = 4..256, 10 AdamW steps, base lr 1e-3, tiny router): change of the routed
output on a held-out batch: uncompensated slope **−0.881 ± 0.010** (→ E^-1), compensated **+0.114 ± 0.013** (0.218, 0.297,
0.336, 0.355: flattening to Θ(1)). Init routed-output RMS (`probe_rtiny.py`, E = 4..1024): compensated −0.002 ± 0.005 (flat),
uncompensated −0.74 to −0.82 (`probe.py branch_E`).

Caveats (not changing the verdict):
- The limit is non-uniform in training length. At base lr 1e-2 the router concentrates (E·p̄ after 10 steps grows E^0.28 to
  E^0.47) and the compensated branch change grows E^0.67 ± 0.04 (tiny router) over E ≤ 256: once a selected logit gap
  approaches ln E, p leaves the 1/E regime and the E factor over-amplifies. For fixed steps and E → ∞ the logits stay
  bounded and the E^1 rule is the limit, but transfer at moderate E with a strongly learning router is not uniform. No
  monomial is right in both regimes (raw, unrenormalised p ∈ [0, 1] has no scale symmetry).
- R1/R2's "Θ(1) for every joint growth" is an over-statement for E → ∞ at fixed n (allowed by the question): with router
  std ∝ n^-1 the logits have std ∝ n^-1/2 and the top logit of E grows like √(2 ln E / n), so E·p_top = exp(Θ(√(ln E / n))),
  E^o(1). Measured at n = 64 with the n^-1 router: E·p̄ at init slope +0.256 ± 0.003 and routed-output RMS +0.234 ± 0.011
  (E = 4..1024); with the tiny router both are flat. The exponent is right; strict boundedness needs ln E = O(n) or a
  vanishing (not exactly zero) router init.

Raw cells: w_down σ (n^-1/2 E): R1=R2; w_down η (n^-1 E): R1=R2; w_down λ (n E^-1): R1=R2 (ηλ fixed, as everywhere).

## DIFF 2: `blocks.0.moe.router.weight` σ

**Verdict: R1=R2 (n^-1). Confidence: medium-high.**

Derivation. Two constraints. (i) p = Θ(1/E) needs bounded logits (DIFF 1): n^-1 gives logit std n^-1/2 → 0; R3's
min(E^1/2 n^-1, n^-1/2) gives logit std min(√(E/n), 1), so the top logit grows like min(√(E/n),1)·√(2 ln E) and with the E
compensation E·p_top grows sub-polynomially. (ii) The readout-type aligned-update bound: the change of the router input
Δx contains a component along the selected router rows (backprop through W_r). With Adam on the upstream parameters, the
induced logit change W_r[s]·Δx ≈ n σ_r · (share of the router path in the x-gradient). In the compensated model the
selected-row logit gradient is Θ(1) per token in training (aligned δ·v, measured below), so that share is ≈ √n σ_r and the
logit change ≈ n² σ_r²: Θ(1) for σ_r = n^-1, Θ(E) for R3's E^1/2 n^-1. The router gradient of a token is concentrated on
its 2 selected rows, not spread over all E (which is what an E^1/2 allowance would need). R3's value is the right bound in
R3's own uncompensated model, where both router-path factors carry p ~ 1/E (n² σ_r²/E = 1 at σ_r = √E/n): it is coupled to
DIFF 1, and wrong once DIFF 1 is resolved. Zero-in-the-limit init (any σ_r ≤ n^-1) is also admissible; n^-1 is the
largest. Not run as a separate experiment; the logit-boundedness half is the measurement quoted under DIFF 1.

## DIFF 3: `blocks.0.moe.router.weight` ε

**Verdict: undetermined between R1 and R2 (no single tensorwise monomial tracks the router gradient); if one value must be
chosen, R1 (n^-1/2 E^-1), confidence low. R3: none.**

Derivation (compensated model, init). Logit gradient of token t: selected row s, p_s (c δ·v_s − Σ_{s'∈S} p_{s'} c δ·v_{s'}) =
Θ(n^-1/2) (c p_s = Θ(1), δ·v incoherent at init); unselected row e, −p_e Σ_S p c δ·v = Θ(n^-1/2 E^-1). For E ≫ 512 most rows
are selected by no token in a step (and, over a fixed number of steps, never). So the tensor has two gradient scales,
n^-1/2 (selected rows) and n^-1/2 E^-1 (unselected rows), and R1 and R2 each track one; both say so. Which matters: ε that
dominates √v̂ suppresses updates (SGD-like, ∝ g/ε), ε that is negligible leaves pure Adam (still maximal). R2's ε makes the
unselected rows ε-dominated, their updates shrinking ∝ E^-1; R1's makes the selected rows' ε negligible (ratio E^-1),
every row keeps Adam-sized updates. The unselected rows receive a nearly common gradient vector, so their update acts as a
common logit shift (by softmax invariance, a relative push on the selected rows): under R1 an extra Θ(1) push, under R2 an
o(1) one. The router learns Θ(1) under both; neither reproduces the base dynamics, where every row is selected by ~128
tokens and the two terms sit in one Adam-normalised gradient. So the choice of population is open; R1 is the choice that
never lets ε dominate, hence the safer default. R3's n^-1/2 E^-3/2 is below both scales in the correct model (its E^-1 is
the uncompensated p, its E^-1/2 the exposure factor discussed in DIFF 4): admissible only as "negligible ε", not as tracking.

Experiment (`probe_rtiny.py`, n = 64, E = 4..1024, init gradient): selected rows' RMS slope −0.361 ± 0.015, last-two −0.162
(flattening: the drift is the token count per row, 128 → 2), unselected rows −0.981 ± 0.064 (E = 64..1024, last-two
−0.985). Width (`probe_n_tiny.py`, E = 16, n = 64..512): selected rows −0.510 ± 0.034. Both scales confirmed.

## DIFF 4: `blocks.0.moe.w_gate`, `w_up`, `w_down` ε

**Verdict: R1=R2 for the limit as posed (E → ∞ at fixed batch). Confidence: medium-high for `w_gate`, `w_up`; medium for
`w_down`.**

Derivation. ε matters only on entries with nonzero moments: an expert never routed has m̂ = v̂ = 0 and update 0 for any ε,
so ε must track the gradient conditional on the expert being routed, not the unconditional RMS over idle slices (which
carries √(k/E)). In the compensated canonical model, per routed token: w_gate/w_up gradient = (c p) W_down^T δ ⊗ x-type
terms = Θ(1/n); canonical w_down gradient = p δ ⊗ h = Θ(n^-1 E^-1). A routed expert's step gradient sums m tokens; as
E → ∞ at fixed 256 tokens, m → 1, so the limit exponents are n^-1 (gate, up) and n^-1 E^-1 (w_down canonical): R1/R2.

Not a monomial over practical E: while m = 512/E ≫ 1 the conditional gradient carries m^a, a = 1/2 at init (incoherent
token sums), up to 1 if per-token gradients cohere in training; it saturates near E ≈ 512. R3's E^-1/2 equals this
pre-asymptotic init factor (and the unconditional RMS); its further E^-1 on gate/up is the uncompensated p (DIFF 1), wrong
in the correct model in every regime. R3's w_down n^-1 E^-3/2 coincides with the correct canonical value in the
pre-asymptotic regime (E^-1 from p, E^-1/2 from √m), not with the limit. R1/R2's "no factor 2/E in the conditional
gradient" is exact only asymptotically.

Experiment (`probe_rtiny.py`, n = 64, E = 4..1024, init): conditional RMS slope w_gate −0.392 ± 0.014, w_up −0.388 ± 0.015,
w_down (raw gauge) −0.392 ± 0.009, last-two ≈ −0.16 (flattening); the 1-token experts (E = 256, 1024) −0.046 ± 0.028,
−0.021 ± 0.026, −0.021 ± 0.004 (flat: the per-token scale has no E); the drop 128 → 2 tokens is 8.3× ≈ √64 (incoherent).
Unconditional RMS −0.50 ± 0.01 throughout. Width (`probe_n_tiny.py`, E = 16, n = 64..512): −1.004 ± 0.007, −1.003 ± 0.014,
−1.004 ± 0.013. (With the n^-1 router at n = 64 the E-slopes are shifted by the sub-polynomial E·p_top growth, `probe.py
init_E`.)

Raw cells: w_gate ε n^-1: R1=R2; w_up ε n^-1: R1=R2; w_down ε n^-1 E^-1: R1=R2 (R3 = pre-asymptotic value).

## DIFF 5: `blocks.0.moe_norm.weight` ε

**Verdict: R1=R2 (n^-1). Confidence: high.**

Derivation. The gain's gradient Σ_t (∂L/∂z_t)_i x̂_{t,i} gets the expert path Σ_S c p_s W^T(·) = Θ(1/n) per coordinate
(compensated) plus the router path W_r^T g = O(n^-1) (σ_r = n^-1, g = Θ(1) at most in training), summed over a fixed 256
tokens: Θ(1/n), no E. R3's E^-1 is the uncompensated p on the expert path: coupled to DIFF 1.

Experiment: E (`probe_rtiny.py`, n = 64, E = 4..1024) slope −0.008 ± 0.026; n (`probe_n_tiny.py`, E = 16, n = 64..512)
−1.026 ± 0.032; after 30 AdamW steps (`probe.py train_router_n`, E = 4, n = 64..512) −1.03 ± 0.08.

## AGREE cells: shared errors or caveats

No shared wrong exponent found. Embedding (σ 1, η 1, ε n^-1), attention (σ n^-1/2, η n^-1, ε n^-1, λ n; head_dim fixed so the
1/√d scores need no change), RMSNorm gains (η 1, ε n^-1; attn_norm gradient measured n^-0.97±0.04 and E-flat −0.013 ±
0.005), readout (σ n^-1, η n^-1, ε 1, λ n), experts' σ and η, router η n^-1, ηλ fixed and fixed betas are the standard
Adam-μP values and correct in the stated limit. Three shared caveats:

1. **Router ε n^-1/2 tracks the init gradient only.** In training δ·v aligns and the selected-row router gradient becomes
   Θ(1) in n. Measured (`probe.py train_router_n`, E = 4, n = 64..512): init slope −0.524 ± 0.133, after 30 AdamW steps
   (base lr 1e-2) −0.179 ± 0.098, last-two −0.088. So n^-1/2 makes ε negligible (ratio n^-1/2) in training. That is safe
   (pure Adam, still maximal), and an n^0 ε would dominate at init, so n^-1/2 is the right choice, but it is "never
   dominates", not "tracks throughout".
2. **Per-expert batch effect on the expert updates (non-monomial, all answers' expert η are E^0).** Each expert's
   sign-like Adam step is spread over m = 512/E tokens, so its effect per token grows as m falls. Measured
   (`probe_onestep.py`, n = 64, E = 4..1024, one sign step on w_down, compensated, tiny router): per-token value change
   slope +0.205 ± 0.007, last-two +0.087 (6.3 → 18.5, saturating). E^0 is the limit (m → 1); over practical E the expert
   lr carries a saturating exposure factor that depends on how coherent an expert's token gradients are: not a monomial,
   and not reported in any cell.
3. **Betas fixed** are right for fixed steps and batch, but a rarely routed expert keeps moving after its routing event
   with step ratio (β1/√β2)^Δ ≈ 0.923^Δ: bounded, no exponent, a difference in dynamics from the base only.

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | `w_down` σ, η, λ | R1=R2 (E compensation; limit non-uniform in training length, E^o(1) at fixed n) | high |
| 2 | `router.weight` σ | R1=R2 (n^-1) | medium-high |
| 3 | `router.weight` ε | undetermined between R1 and R2 (two gradient scales); R1 if forced; R3 none | low |
| 4 | `w_gate`, `w_up`, `w_down` ε | R1=R2 for the stated limit (R3's `w_down` = pre-asymptotic value; R3's gate/up wrong) | medium-high (gate, up), medium (down) |
| 5 | `moe_norm.weight` ε | R1=R2 (n^-1) | high |
