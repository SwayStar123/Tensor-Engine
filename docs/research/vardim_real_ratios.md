# VarDim with real ratios: gpt-6-pro proofs (2026-11-01, unverified)

This is the external answer to `results/pro_prompts/P3_vardim_real_ratios.md`. It is the formalisation target for
extending #78's commensurate theorem to all n_𝔠(m)/m → ρ_𝔠 ∈ (0, ∞). Labels are the source's (all "proved").

## Theorem (positive real ratios)
Take a fixed finite Gaussian NETSOR⊤ program with pseudo-Lipschitz nonlinearities and tests, arbitrary reuse and
transposes, integer dimensions with n_𝔠/m → ρ_𝔠 > 0 (any rounding, e.g. ⌊ρm⌋ with ρ irrational), and
W ~ N(0, σ²/n_source). Then (1/n)Σψ(h_i) → Eψ(Z_ρ) in probability, under the ZVarDim recursion
(σ_{Wᵀ}² = (ρ_𝔞/ρ_𝔟)σ²). **No rank stability is needed for PL nonlinearities.** TP3 Appendix F states this theorem but
leaves the proof as "modify the square proof".

## Proof route (reduction to the commensurate theorem)
1. **Uniform program moments with no Master Theorem (§2).** For even p,
   - define M_p(v) = (E (1/n)Σ|v_i|^p)^{1/p} and K_p(v), the normalised Schatten-p norm of the Jacobian with respect to
     all Gaussian seeds;
   - recurrences:
     - init: M_p ≤ |μ| + s√p and K_p = s;
     - Nonlin: (2.7)–(2.8), via the Schatten–Hölder inequality ‖BC‖_{S_p} ≤ ‖B‖_{S_2p}‖C‖_{S_2p};
     - MatMul: K_p(y) ≤ R^{1/p}B_{2p}K_{2p}(x) + S M_p(x) and M_p(y) ≤ S√R K₂(x) + 2√p K_p(y), with
       B_p = S(5√(1+R) + 4√p);
   - the ingredients:
     - the Gaussian operator norm through a 9^d net;
     - the Gaussian-rotation inequality ‖f − Ef‖_p ≤ 2√p ‖‖∇f‖‖_p;
     - integration by parts for the mean, with a permutation-equivariance argument that equalises row blocks under
       reuse and transposes;
   - mollification removes smoothness (explicit C in (2.21)), and Fatou carries the bounds to the original program.

   The result: M_p(h) ≤ U_{h,p}, independent of dimension.
2. **Pad / crop coupling (§3).** For profiles n ≤ N with δ = max(1 − n/N) ≤ ½:
   - define W = λ_W E_𝔞ᵀ W̃ E_𝔟 with λ_W = √(N_𝔟/n_𝔟), and **use the same λ_W for Wᵀ**;
   - on the operator-norm event, the per-instruction error recursion is:
     - MatMul: d_y ≤ √2 K√R d_x + 3U√δ;
     - Nonlin: d_y ≤ L H Σ√(2U) d_x^{1/2} + U√δ;
     - Lipschitz nonlinearities: d_y ≤ L Σ d_x + U√δ;
   - the test-level bound is P(|A_n − A_N| > t) ≤ 2Je^{−N_min/2} + (C/t)δ^α, with α = 2^{−(s+1)} (α = ½ when the
     nonlinearities are Lipschitz).
3. **Continuity of the Z_VarDim law in ρ, with no fixed-rank assumption (§3.6).** Use:
   - a singular-Gaussian Stein lemma, E[V F(H)] = S c, with a bounded c;
   - bounded correction representatives solving C a = r_A^{-1} b, where every solution gives the same correction in L²;
   - compactness plus the PSD square-root coupling ‖√A − √B‖_F² ≤ √D‖A − B‖_F, with uniqueness of the recursion.
4. **Two-limit argument (§4).** Take rationals q_𝔠 = s_𝔠/D > ρ_𝔠 and N_𝔠(m) = s_𝔠⌈m/D⌉. Apply the commensurate
   theorem at fixed q, then the coupling bound, then let q ↓ ρ. Order of limits: fix q, send m → ∞, then refine q.

## Degenerate ratios (§5), all proved
- **A fixed bottleneck can give a random limit.** With dims 1 and N, y_i = W_i Z: (1/N)Σy_i² → Z², which is random.
- **Unbounded aspect ratios can destroy tightness, or collapse the limit.**
- **What survives:** a conditional LLN for fresh Gaussian layers given the history (5.4), with no ratio assumption; and
  a block LLN for a fixed head dimension when heads are independent (5.5). Under a shared latent variable, the limit is
  E[B₁ | U], which can stay random.

## Rectangular Haar (§6)
**Theorem H:** forward-only use (each matrix in one orientation, adaptive reuse allowed), every class width → ∞, and
W = σ_N√(D/n) Q. Then the Gaussian forward covariance rule holds with no ZDot term and no aspect-ratio condition. For
unscaled Q, σ² = 1/max(1, r). Proved through the conditional Haar law under adaptive queries, an exact residual
representation, and rank stability derived from program syntax. **Both orientations change the limit:**
QᵀQ1 = 1 exactly, while the Gaussian gives 1 + N(0, 1).

## Rates and the NETSOR⊤+ extension
- **Rates (§7).** (7.1) inserts any quantitative commensurate rate. There is no universal polynomial rate under bare
  ratio convergence: n_𝔞 = m + ⌊m/log m⌋ gives an error of order 1/log m.
- **NETSOR⊤+ (§8).** For jointly PL moment integrands, scalar operations and Nonlin⁺, with deterministic initial
  scalars, every scalar → its ZMoment and every PL test → its Z_VarDim value, **with no rank stability**. The proof
  freezes the scalars one at a time, and uses (8.1) / (8.2) for moments through the coupling. Discontinuous tests are
  out of scope (counterexample in §8).

## Formalisation order (the source's table)
1. Gaussian operator norm.
2. Gaussian derivative bound.
3. Uniform program moments: the main new dependency.
4. The coupled execution identities.
5. Instruction perturbations.
6. The empirical-test perturbation.
7. The singular Stein lemma.
8. Correction invariance.
9. Limit-law continuity.
10. The rational upper approximation.

## P3b follow-up (gpt-6-pro, unverified; full text `results/pro_answers/p3b.txt`)
- **The §3.6 identification** follows from three lemmas, now proved in Lean on `cl-vardim-ident`:
  - (5.1) the Gaussian covariance lemma, ‖S⁺b‖ ≤ L;
  - (5.10) the normal-equations estimate across rank changes;
  - (5.11) the PSD square-root coupling.
- **Tests of growth ≤ 2** need only the energy invariant (2.2) and exchangeable deletion (2.4).
- **Higher-order tests** add scalar Gaussian concentration on a restricted event (2.6) and a coordinate-swap mean bound.
- **NETSOR⊤+** follows by successive freezing, without rank stability.

## P7b follow-up (gpt-6-pro, unverified; checked by hand and simulation)
- **Finite-width conditioning coefficients can have no moments.** Take U_j = exp(−1/G_j²) iid and the program
  h⁰ = AU, h¹ = A𝟏. Then β = ⟨U,𝟏⟩/‖U‖² has E β^s = ∞ for every s > 0, at every n and on the operator-norm event,
  yet β h⁰ is N(0, ≤ 1). Gaussian seeds with the Lipschitz φ = exp(−1/t²) realise it.
- **Consequence:** a moment proof cannot bound coefficients and earlier vectors separately (Hölder on β × h), and
  limit-law coefficient bounds are not finite-width bounds.
- **Proved there:** the Gaussian innovation has uniform moments (1/n Chebyshev). Polynomial programs have uniform
  moments by graph counting.
- **P7c (gpt-6-pro; checked by hand and simulation, unverified until formalised):** uniform-in-width moments hold
  for the full pseudo-Lipschitz class (arbitrary reuse and transposes, SwiGLU-type products, causal PL feedback) at
  bounded-ratio integer profiles. The proof never forms conditioning coefficients. It uses Gaussian Poincaré
  concentration in the raw entries on the operator-norm event, a coordinate-swap mean bound, and clipping inside an
  induction on the instruction: clipped constants grow polynomially in the clip level, while defects decay at any
  polynomial rate. With p7 §3 truncation and the Lipschitz real-ratio theorem, this gives the real-ratio master
  theorem for pseudo-Lipschitz φ and tests (formalisation rounds A–D).
