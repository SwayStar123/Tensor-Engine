# Routed member lr along experts: regimes (referee, #586)

**Verdict.** Keep master's limit coefficient (Adam/sign lr ∝ n^-1, experts^0). Do not export experts^-1/2: it is the
exponent of one intermediate band, not an asymptote, and release scale is not in that band. The tiny-size +0.26
is the located crossover. Conformance should check it against the closed-form law below, not against the asymptote and
not by moving the coefficient.

## Derivation

A member sees M routed positions per step. Given that the probed position is one of them, M = 1 + Bin(P−1, q), q = k/N.
For a sign step on M i.i.d. Gaussian rank-1 terms, measured on a routed input,
A²/lr² = n·(1 + (2/π)(n−1)/M). This is exact to O(1/√M) (simulated: n=32, M=1: 21.0 vs 20.7; n=256, M=16: 11.3 vs 11.1).
The coherent term averages **1/M**, so the law's P_eff is the harmonic one:

  E[1/M] = (1 − (1−q)^P)/(P q),  P_eff = 1/E[1/M].

The claim's 1 + (P−1)q is E[M]. It has the same exponents (Jensen: E[M]·E[1/M] ∈ [1, 1.30], max at Pq ≈ 1.8) but is
the wrong constant for locating the crossover or gating a case. Example: P=32, k=2, N=128 gives harmonic 1.26 against
the claim's 1.48.

Write f = (2/π)(n−1)/P_eff. Along experts (n, P, k fixed) there are three regimes:

| regime | where | A² | lr exponent along N |
|---|---|---|---|
| I incoherent | N ≪ N₁ = (π/2)Pk/n | lr²·n | 0 |
| II coherent, many positions | N₁ ≪ N ≪ N₂ = Pk | lr²(2/π)n²N/(Pk) | −1/2 |
| III coherent, P_eff → 1 | N ≫ Pk | lr²(2/π)n² | 0 (master's limit) |

The coherent term leads iff P_eff < (2/π)n. Only band II scales along experts. The local exponent everywhere is
−½·d ln(1+f)/d ln N.

## Numbers

- **Tiny conformance case** (n=32, P=32, k=2): N₁ ≈ 3.1 and N₂ = 64, so N = 4..128 straddles the II→III crossover. The law
  predicts an A slope of +0.30 over N=4..128 (+0.35 over 4..16). The measured +0.26/+0.27 matches this, within the router
  terms the law omits.
- **Release** (P ≈ 1e6, k/N = 8/256, Pq = 31 250 ≫ n): regime I.
  - n = 4096: f = 0.083, local lr exponent −0.039, N₁ ≈ 3 070
  - n = 7168: f = 0.146, local lr exponent −0.064, N₁ ≈ 1 750
  - expert W_down, n_ff = 2048: f = 0.042, local exponent −0.020, N₁ ≈ 6 140
  - P = 4e6, n = 7168: f = 0.037, local exponent −0.018, N₁ ≈ 7 010

  Regime I holds at 256 experts: each N₁ is 7 to 27 times that. N₂ = Pk (8e6; 3.2e7 at P = 4e6) is never reached.
- **Cost of the branch's rule at release.** Transferring N₀=8 → 256 at n=7168 with experts^-1/2 multiplies lr by 0.177.
  The law gives √((1+f₈)/(1+f₂₅₆)) = 0.936, so the branch rule is 5.3× too small. Executing (P_eff ratio)^½ makes the
  same error, because the gain is the sum 1+f, not a power of P_eff.
- **Dense layers at release** sit in regime I too (f = (2/π)n/P ≈ 0.003–0.005). The width rule's coherent reading at
  large batch rests on stated alignment across tokens (real inputs are not i.i.d. isotropic), not on this first-step
  self-term. That is a batch/width premise, outside this question.

## Recommended engine behaviour

1. **Coefficient:** keep master: lr ∝ n^-1, experts^0 for W_gate/W_up/W_down (the per-axis limit, regime III).
2. **Crossovers:** record two crossovers along experts on each routed member's sign-update gain, both from the sum
   1 + (2/π)(n−1)E[1/M]:
   - N₁ = (π/2)Pk/n, where the coherence's incoherent term `1` stops leading (fan-in-dependent);
   - N₂ = Pk, where P_eff's dropped term Pq stops leading.

   Report the band N₁ < N < N₂ as "lr local exponent → −1/2". Use E[1/M] (the coverage form 1−(1−q)^P already in
   `crossover`), not E[M], for the location.
3. **Conformance:** gate the route/experts routed row at the closed form: slope of ½ ln(1+(2/π)(n−1)E[1/M]) over the
   case's N grid (+0.30 here), or move the case past N₂. The known miss then retires because the case matches its law.
   The coefficient does not change.
4. **W_down:** same law with fan-in n_ff. Its N₁ = (π/2)Pk/n_ff differs from W_up's, so the two cross at different N.
   This needs no refusal: each member reads its own crossover, and the limit coefficient is shared.
5. **ε:** no coherence crossover. Adam's √v tracks the gradient RMS, E[G²] ∝ E[M]/P² = q/P exactly (linearity, empty
   steps included), so ε ∝ experts^-1/2 in every regime (master already has this). Only step one conditioned on M ≥ 1
   saturates past N₂ = Pk, which is unreachable at release. A signal-dominated gradient (√v ∝ q) is the batch/SDE layer's
   crossover, not this one.
