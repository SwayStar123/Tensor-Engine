Cross-member correlation of the routed product dw·dv under one sign-descent step. The problem is self-contained. Give full proofs with explicit constants (no "for some constant C"), state every approximation and its error order, and say which parts are exact and which are leading-order.

## Setting
- **Positions and tokens.** Positions p = 1..P, with P fixed (e.g. 32). Tokens t_p are i.i.d. uniform on {1..V}.
- **Initialisation.** Every parameter starts with independent centred Gaussian entries.
- **Embedding.** E ∈ R^{D×V} has entries N(0, σ_E²). The stream is x_p = E[:, t_p], not normalised.
- **Router.** R ∈ R^{N×D} has rows r_e with entries N(0, σ_r²). The logits are z_pe = ⟨r_e, x_p⟩.
- **Scores.** s_pe = φ(z_pe), with φ smooth, positive and increasing, φ' > 0. The executed φ is sqrt(softplus).
- **Selection.** S_p = top-k of z_p, with N = k/κ for a fixed κ ∈ (0, 1].
- **Experts.** Experts e = 1..N have hidden width F.
  - G_e, U_e ∈ R^{F×D} have entries N(0, σ_in²); B_e ∈ R^{D×F} has entries N(0, σ_out²).
  - Hidden: a_pe = silu(G_e x_p) ⊙ (U_e x_p). Output: v_pe = B_e a_pe.
- **Routing.** Routing is unnormalised: y_p = Σ_{e∈S_p} s_pe v_pe, and out_p = x_p + y_p.
- **Readout and loss.** W ∈ R^{V×D} has entries N(0, σ_W²). The loss is L = (1/P) Σ_p CE(W out_p, c_p), with labels c_p i.i.d. uniform and independent of everything else.

## The step
Take one step θ ← θ − η·sign(∂L/∂θ) on every parameter. This is Adam's first step with ε → 0. Selections are held at their init values.

## Quantities
For e ∈ S_p, write a primed symbol for its value after the step, and define:
- dw_pe = φ(⟨r'_e, x'_p⟩) − φ(z_pe);
- dv_pe = v'_pe − v_pe;
- X_pe = dw_pe·dv_pe;
- ρ = E Σ_p Σ_{e≠f∈S_p} ⟨X_pe, X_pf⟩ / ((k − 1)·E Σ_p Σ_{e∈S_p} |X_pe|²).

The effective member count is then 1 + ρ(k − 1).

## Wanted
Work in the η → 0 limit, where ρ does not depend on η, and state the first correction in η.

**(A) Sources of ρ.** Split ρ into the four sources below and give each source's leading order with explicit constants. For each, say whether it is O(1/D), O(1/P), O(1/F), or vanishes by symmetry.
1. The shared stream change Δx_p.
2. The loss Hessian making ⟨∂L/∂out_p, v_pe⟩ have a nonzero mean.
3. Top-k conditioning of r_e on x_p.
4. The sign of the update summed over the positions the members share.

**(B) Asymptotics, with explicit constants.**
- **(B1) Wide stream.** Take D → ∞ with σ_E = 1, σ_r² = σ_in² = σ_W² = 1/D and σ_out² = 1/F. Is ρ = c(k, P, F, V, κ, φ)/D + o(1/D)? If so, give c.
- **(B2) Many experts.** Take k → ∞ with N = k/κ, holding D, P and F fixed. Give the limit of ρ and the rate.
- **(B3) Fine-grained experts.** Take k → ∞ with N = k/κ and F = F₀k₀/k, for as long as F ≥ 1. Give the leading law of ρ in k.
- **Divergence.** Is there a regime where ρ(k − 1) → ∞?

**(C) Frozen embedding.** Redo (B1) and (B2) with E frozen.

**(D) Normalised stream.** Redo with the stream normalised, x_p ← √D·x_p/|x_p|.

## Sanity data from the executed model
These numbers are a check on the answer, not an input to it.

The executed setting is V = 64, P = 32, κ = 1/2, F = 32/g at k = 2g, N = 4g, η = 0.1, with an RMS-normed stream. Values are means ± s.e. over 8 seeds.

| D | ρ at k = 2 | ρ at k = 8 | ρ at k = 32 |
|---|---|---|---|
| 2 | −0.00 ± 0.10 | 0.120 ± 0.036 | 0.052 ± 0.015 |
| 8 | −0.02 ± 0.07 | 0.027 ± 0.014 | 0.012 ± 0.003 |
| 32 | 0.042 ± 0.038 | 0.017 ± 0.006 | 0.0071 ± 0.0009 |

- With E frozen at D = 2, ρ is 0.014 ± 0.027 at k = 8 and 0.008 ± 0.007 at k = 32.
- At η = 10⁻³ and D = 2, ρ is 0.098 ± 0.032 at k = 8 and 0.031 ± 0.012 at k = 32.
- A single fitted ρ = c/D with c ≈ 1/16 does not describe this table. The derivation should.
