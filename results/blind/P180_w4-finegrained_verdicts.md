# P180 w4-finegrained: Stage-2 referee verdicts

Canonical gauge as in the cells file (μ = 1, `moe.scale = 1`, every value relative to n = 64, G = 1). Notation:
h = n/G (routed expert hidden width), k = 2G (active routed experts), δ = ∂L/∂(MoE output), whose entries are Θ(1/n)
under the agreed readout init n^-1. All gradient scales below are entry RMS.

## Probe (evidence for all DIFFs)

Scripts: `C:/blind/p180-referee-w4-finegrained/probe.py` (the question's model imported from `C:/blind/p180-models/moe.py`,
float64, CPU, 4 threads), `fit.py` (per-seed log-log slopes, mean ± sd over seeds), `router_n.py` (router gradient
along n at init). Setup: vocab 256 (the question's), batch 8×32 from a fixed random sparse Markov chain (4 successors
per token, so there is something to learn); AdamW β = (0.9, 0.95), ε = 1e-30 (so ε does not affect the measured
gradients), no decay, the agreed lr rules (matrices η₀·64/n, w_down η₀·64G/n, embedding and gains η₀, η₀ = 3e-3), the
agreed inits (out n^-1, router n^-1 G^1/2 relative to the source's base). Grid: n ∈ {64, 128, 256, 512} at G = 1;
G ∈ {1, 2, 4, 8, 16} at n = 64; (256, 4), (256, 16); seeds 0, 1, 2. Measured at init (step 0) and after 10 steps
(step 10). Gauges: `src` = source w_down init (R2 primary, R3's w_down); `r1` = w_down × √G (R1 canonical);
`r3` = src plus w_gate, w_up × G^-1/2 (R3); `*nr` = router init without the √G factor (control for sigmoid saturation).

Slopes along G at n = 64 (G = 1..16; in brackets G = 4..16 only), mean ± sd over 3 seeds:

| quantity | src | r1 | r3 |
|---|---|---|---|
| routed-branch RMS, init | −0.50 ± 0.01 | +0.00 ± 0.01 | −1.55 ± 0.00 |
| routed-branch RMS, step 10 | −0.21 ± 0.01 | +0.01 ± 0.01 | −0.70 ± 0.02 |
| w_gate grad, init | −0.47 ± 0.01 | +0.00 ± 0.01 | −1.04 ± 0.01 |
| w_gate grad, step 10 | −0.04 ± 0.01 (+0.00 ± 0.01) | −0.01 ± 0.01 | −0.13 ± 0.02 |
| w_down grad, init | −0.97 ± 0.00 | −1.00 ± 0.00 | −2.03 ± 0.00 |
| w_down grad, step 10 | −0.87 ± 0.01 | −1.01 ± 0.01 | −1.29 ± 0.01 |
| router grad, init (√G router init) | −1.32 ± 0.02 (−1.60) | −0.85 ± 0.02 (−1.11) | −2.38 ± 0.01 |
| router grad, init (G-free router init) | −0.85 ± 0.02 (−0.96 ± 0.05) | −0.38 ± 0.02 (−0.46 ± 0.03) | – |
| router grad, step 10 (√G router init) | −1.05 ± 0.01 | −1.02 ± 0.02 | −1.36 ± 0.01 |
| router grad, step 10 (G-free router init) | −0.59 ± 0.01 | −0.61 ± 0.01 | – |

Slopes along n at G = 1 (all gauges coincide): w_gate grad −1.00 ± 0.00 (init), −0.99 ± 0.01 (step 10); w_down
−1.00 ± 0.01 / −0.97 ± 0.01; router −0.34 ± 0.09 (init, n ≤ 512), +0.04 ± 0.04 (step 10). `router_n.py` (init only,
n up to 2048, G = 1): overall slope −0.39 ± 0.01, last pair 1024→2048 −0.57 ± 0.09, so n^-1/2 asymptotically with a
slow pre-asymptotic approach; at G = 4 (n ≤ 1024) last pair −0.42 ± 0.01. At (n, G) = (256, 16), slopes from (256, 4)
agree with the n = 64 rows. Step-10 losses at (256, 16): src 2.71, r1 2.56, r3 3.41 (G = 1: 2.6–2.7).

## DIFF 1: init σ of `blocks.0.moe.w_gate`, `blocks.0.moe.w_up` (2 cells)

**Verdict: R1 = R2 (n^-1/2). Confidence: high.**

Both matrices have fan-in n along both axes; G changes only their fan-out h = n/G. Pre-activations w·x with x the
RMS-normalised stream (entries Θ(1)) are Θ(1) exactly at σ ∝ n^-1/2, independent of G. R3's extra G^-1/2 makes gate
and up pre-activations ∝ G^-1/2, so silu(a)·b ∝ G^-1 and each expert's output ∝ G^-1: the routed branch at init vanishes
as G^-3/2 (measured −1.55 ± 0.00), which breaks Θ(1) activations at init, and the routed branch still scales as G^-0.70
after 10 steps (R1 gauge: +0.01), so the trained function does not transfer along G. Both SwiGLU factors shrinking
also puts the gate/up pair near the product saddle (each one's gradient is proportional to the other). No assumption
needed beyond independence of the init weights.

## DIFF 2: init σ of `blocks.0.moe.w_down` (1 cell)

**Verdict: R1 (n^-1/2 G, i.e. source × √G). Confidence: medium.**

Each expert's output v_e = W_down[e] h_e is Θ(1) at the source init (fan-in h, σ = h^-1/2 ∝ n^-1/2 G^1/2), but the
routed branch is the weighted mean of k = 2G independent expert outputs with weights p_e = Θ(1/k), so its RMS is
‖p‖₂ ∝ k^-1/2 ∝ G^-1/2 (measured −0.50 ± 0.01). That is stable but sub-maximal, and more than the init function is lost:
- the effect of a gate/up update on the output through the initial W_down: a sign-like Adam step Δh_e ∝ sign(W_eᵀ δ)
  gives a coherent part h·σ_down/√n · δ̂ and an incoherent part √h·σ_down per expert, averaged over k experts. At the
  source init both are ∝ G^-1/2; at R1's init both are Θ(1);
- the router's effect Σ_e Δp_e v_e (Δp_e = Θ(1/k)) through the initial expert outputs: incoherent part
  ∝ (per-expert RMS)/√k, i.e. G^-1/2 (source) vs Θ(1) (R1).

So under the source init the relative weight of the init-W_down terms against the learned ones falls as G^-1/2,
and the dynamics change with G. Measured: the routed branch after 10 steps scales as G^-0.21 ± 0.01 in the source gauge
and G^+0.01 ± 0.01 in R1's; the gate/up gradient changes regime between init (G^-0.47) and step 10 (G^0) in the source
gauge, while it is G-flat throughout in R1's.

R1's init is still stable on G ≤ n: per-expert outputs are ∝ √G, but they enter only through the normalised mixture; the
coherent part of the router-change term has loss effect ∝ ‖δ‖·√G ∝ √(G/n) ≤ 1, and the router's backward signal into the
stream is √(G/n) of the main stream gradient. So n^-1/2 G is the largest init that is stable on the domain G ≤ n. It
saturates at G ∝ n, and would blow up beyond the question's domain.

Assumptions: experts independent at init (true by construction); routing weights stay Θ(1/k) over the fixed
horizon. Sigmoid scores in (0, 1) with Θ(1) logit changes keep max/min selected-score ratios bounded. If routing
collapsed onto O(1) experts, R1's ∝ √G per-expert outputs would surface; this is not possible at a fixed number of
Θ(1)-logit steps. The source init (R2 primary, R3) is not unstable. It is a valid but sub-maximal parameterisation
whose limit drops the init-W_down and init-mixture terms, so a configuration tuned at G = 1 does not transfer along G.
Hence medium, not high: this is the maximal-init criterion, which the question's "non-degenerate" and transfer
requirements favour, and which the probe supports.

## DIFF 3: Adam ε of `blocks.0.moe.w_down` (1 cell)

**Verdict: R1 = R2 (n^-1 G^-1). Confidence: high.**

∂L/∂W_down[e] = Σ_{t→e} p_e δ_t h_{e,t}ᵀ, with entries (1/k)·(1/n)·Θ(1) (fixed token count, incoherent over tokens), so
n^-1 G^-1. It does not depend on the w_down init, so it holds in both the source gauge and R1's, at init and in training
(h_e stays Θ(1) and p_e stays Θ(1/k)). Measured: R1 gauge G-slope −1.00 ± 0.00 at init, −1.01 ± 0.01 at step 10; n-slope −1.00 /
−0.97; source gauge −0.97 / −0.87. R3's n^-1 G^-2 is consistent with R3's own G^-1 hidden activations (measured r3
−2.03), and therefore inherits the DIFF 1 error. Under the correct gate/up init it is too small by G.

## DIFF 4: Adam ε of `blocks.0.moe.w_gate`, `blocks.0.moe.w_up` (2 cells)

**Verdict: R1 (n^-1), conditional on DIFF 2. R2's n^-1 G^-1/2 is the correct init-time value for its own source
gauge, but an init-only value; R3 none. Confidence: medium.**

∂L/∂(h_e) = p_e (W_down[e]ᵀ δ) ⊙ (SwiGLU factor Θ(1)), times xᵀ (Θ(1)). With W_down entries σ_d, (W_eᵀδ) entries
are √n·σ_d/n. The learned part of W_down (entries ∝ G/n, aligned with δ and h) contributes G/n after the first steps.
- R1 canonical (σ_d = G/√n): init part G/n, learned part G/n, so the entry is (1/G)(G/n) = n^-1 at init and in
  training. Measured G-slope +0.00 ± 0.01 (init), −0.01 ± 0.01 (step 10); n-slope −1.00 / −0.99. R1 is right, and it is
  the only value that tracks the gradient throughout.
- Source (σ_d = √(G/n)): init part √G/n gives n^-1 G^-1/2 (measured −0.47 ± 0.01). The learned part dominates by √G
  after training starts: n^-1 G^0 (measured −0.04 ± 0.01; +0.00 ± 0.01 on G = 4..16). No single monomial tracks this.
  R2's value matches init and is relatively negligible (G^-1/2) in training; R1 and R2 both note the 1/n trained scale.
- R3's n^-1 G^-1 matches only R3's shrunken gate/up init (measured r3 −1.04) and inherits DIFF 1.

## DIFF 5: Adam ε of `blocks.0.moe.router.weight` (1 cell)

**Verdict: R1 (n^-1/2 G^-1/2) as the init-time value in the DIFF 2 winner's gauge. Strictly, the router gradient is not
a single monomial through training; R1 and R2 both say so. R3 none. Confidence: medium (R3 wrong: high).**

∂L/∂logit_e = p_e (1 − s_e) ⟨δ, v_e − v̄⟩ for selected e (from the renormalised sigmoid weights). At init v_e is
independent of δ, so ⟨δ, v_e − v̄⟩ ∝ ‖δ‖·c = c/√n, with c the per-expert output RMS. The weight gradient is then
∝ c/(G√n): n^-1/2 G^-1 at the source init (c = 1, R2), and n^-1/2 G^-1/2 at R1's (c = √G). Measured with a G-free router
init, which removes sigmoid saturation: source −0.85 ± 0.02 (−0.96 ± 0.05 on G = 4..16), R1 −0.38 ± 0.02
(−0.46 ± 0.03). With the agreed √G router init, saturation of (1 − s_e) at larger init logits steepens both slopes by
about −0.5 at n = 64 (a constant factor bounded on G ≤ n, not a change of order). Along n: n^-1/2 asymptotically (last-pair
slope −0.57 ± 0.09 at n = 1024→2048).

In training, the experts acquire a learned contrast (each sees a different token subset), ⟨δ, Δv_e − Δv̄⟩ = Θ(1),
and the router gradient becomes n^0 (measured +0.04 ± 0.04). Its G-dependence depends on the trajectory: G^-0.6 with the
G-free router init, G^-1.0 with the √G one. So the true scale is about √(c²/(nG²) + trained²): R1's √(1/(nk) + 1/k²) in
its gauge. A monomial ε at the init value (R1) never dominates the trained gradient on G ≤ n (ratio ≤ √(G/n)) but becomes
relatively negligible as n grows. A trained-sized ε would dominate the init gradient by √(n/G). R1's cell is the
correct init value given DIFF 2, with the right caveat. R2's is the correct init value in the source gauge. R3's
n^-1/2 G^-2 holds only under R3's shrunken gate/up init (measured r3 −2.38 with saturation) and inherits DIFF 1.

## AGREE cells: shared-error check

No shared error found. Checked by derivation: embedding (σ 1, η 1, ε n^-1), gains (η 1, ε n^-1), attention and
shared-expert matrices (σ n^-1/2, η n^-1, ε n^-1), readout (σ n^-1, η n^-1, ε 1), router η n^-1, w_gate/w_up η n^-1,
w_down η n^-1 G and λ n G^-1, ηλ fixed, β fixed (batch, steps and the routed fraction 1/4 are fixed). R3's min/max cells
equal the others' monomial on G ≤ n.

One caveat, not an error: the router init n^-1 G^1/2 is the largest stable init. The router's initial weights times the
learned-correlated stream change give a term ∝ n²σ_r²·g_trained, with g_trained ∝ 1/G, so the bound is σ_r ≤ √G/n.
It is an upper bound: anything smaller, e.g. G-free n^-1, is also stable. Under it the init logits scale as √(G/n), so they
are not invariant along G at fixed n: they reach about 8× the base logit scale at G = n from a base of n = 64. That moves
the sigmoid into saturation (probe: it steepens the router-gradient G-slope at n = 64 from −0.85 to −1.32 in the source
gauge). It is bounded on G ≤ n, so the order is right. The cell is an upper-bound choice, stated without that
qualification by all three.

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | σ of w_gate, w_up | R1 = R2 (n^-1/2) | high |
| 2 | σ of w_down | R1 (n^-1/2 G); source init (R2 primary, R3) stable but sub-maximal and not G-transferring | medium |
| 3 | ε of w_down | R1 = R2 (n^-1 G^-1) | high |
| 4 | ε of w_gate, w_up | R1 (n^-1), given DIFF 2; R2 init-only value for its own gauge; R3 none | medium |
| 5 | ε of router | R1 (n^-1/2 G^-1/2) as init value given DIFF 2; true scale non-monomial through training (stated by R1, R2); R3 none | medium |
