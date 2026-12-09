# Referee report on T2 (symmetry-or-generic conjecture)

My checks: scripts in `scripts/ref_t2/`. They are `cxt.py`, `cxt_muon.py`, `dead.py`,
`herm.py`, `radial.py`, `radial_sign.py` and `simple.py`. I also reran the author's `refine.py`, `signchk.py`, `sym1.py`,
`free.py`, `tri_sym.py`, `mc_flip.py`, `binflip.py` and `cubic_checks.py`. Every number I quote below is one I computed.

**Overall.** Both forms of the conjecture are correctly refuted. CX-T is a genuine counterexample once three hypotheses
it leaves unstated are written down (MUST-FIX 1–2). CX3 is genuine. CX0 refutes only the literal "single involution"
reading. Theorem W, Q2, the Q3 decidability results and the Q4 reduction are correct, with minor gaps listed below.

## MUST-FIX

**M1. CX-T, "Network/Sum": the second head must not feed the training loss. This is unstated, and the zero depends on it.**
- The sum S_k = ΔW_k·b(ξ) needs a use of W on b. Suppose that use is in the loss on training inputs, say
  f = n⁻¹vᵀWa + n⁻¹v′ᵀWb. Then ΔW gains a term u′b(ξ_u)ᵀ/n, and ΔW·b picks up u′·E[g(Y_u)g(Y)] = u′(24c⁴ + 120c⁵) ≠ 0.
  The counterexample is then false.
- **Fix.** State the condition: W·b(ξ) is read by a head with zero loss weight (a probe, or an unsupervised position
  with no mixing). Alternatively, give head 2 a readout n^{-½} below head 1, so that its gradient is subleading.
  - S remains a legitimate program sum, so the counterexample stands.
  - Say that the zero exists only because b's use is gradient-free on the training batch. That limits its engine
    relevance.

**M2. CX-T and CX3: the normaliser must be RMSNorm with ε_norm = 0 (or ε_norm/mean(h²) → 0) and no gain.**
- "h̃ has unit variance exactly" holds only in that case.
- With a fixed ε_norm > 0 the limit variance is s² = A/(A + ε_norm), where A = σ_U²|ξ|²/d. That moves with σ_U and ξ,
  which are constants in 𝒞. Then E[q(sX)g(s′Y)] ≢ 0, and the open-set zero is destroyed.
- The same happens with a gain whose init multiplier lies in 𝒞: q(γ₀x) breaks the zero off γ₀ = 1, which is a
  subvariety (Ex 3.7-type).
- **Fix.** Add "gain-free RMSNorm, ε_norm = 0 (or relatively vanishing)" to the hypotheses of CX-T and CX3.
- Correct the engine-relevance remark in §7. nGPT and QK-norm pin variances only in the ε_norm → 0 reading.

## SHOULD-FIX

**S1. Verdict table and CX0: demote CX0.**
- E[X + Y + XY] = 0 is the mean of three centred terms, each killed by its own flip. That is linearity plus Thm 3.11
  applied term by term.
- It refutes only the reading "one involution for the whole sum". The authors' intended class almost certainly
  includes sums of involution-forced sums, as in the C2 group-average certificate.
- I verified E[F³] = 6σ_X²σ_Y² and the characters {10, 01, 11}. That part is correct.
- **Fix.** In the table, cite CX-T and CX3 as the refutations, and CX0 as "refutes only the single-involution reading;
  explained by the four-element flip group". The body already says "group average, not a single involution".

**S2. CX-T "Limit form fails": state the reading for matrix–vector sums.**
- The full limit integrand Z^u(r)·q(X)g(Y) is made odd by the row flip v ↦ −v, under which u ↦ −u. That flip preserves
  the law.
- So the *literal* limit form ("some law-preserving involution makes the numerator's integrand odd") is satisfied for
  CX-T, by an involution that does not force zero.
- The refutation holds only for the meaningful reading: oddness in the variables integrated out, i.e. the column-side
  scalar E[q(X)g(Y)]. §0 and C2 hint at this, but the CX-T bullet does not say it.
- **Fix.** Say it there explicitly. Note that CX0 and CX3 are scalar sums, so they do not depend on this reading, but
  both are frozen (see S3).

**S3. CX0 and CX3 have no trained factor.**
- They are in scope literally, since the conjecture fixes "a sum S" at step k. But the engine's k_S question concerns
  sums with a trained factor.
- **Fix.** Add one line saying that CX3 lifts to a trained sum under SGD/Muon with B = 1. Take a = He₄(X)⊙Y as W's
  input, as in CX-T. Then ΔW_k = u aᵀ/n, and ΔW_k·V = u·n⁻¹⟨a, V⟩ → 0.

**S4. CX-T "Live factors": the claim "u_k nonzero off a closed null set" is false for sign descent and Lion at even k.**
- With W-lr η/n, f₁ → η√(2/π)·sign(y). So when η√(2/π) > |y|, sign(χ₁) = −sign(χ₀), and ΔW₂ = 0 *exactly* on an
  open set of η.
- `dead.py` at η = 3, y = 1 gives max|ΔW₂| = 1.4e−17, and ΔW₃ ≠ 0.
- This is harmless, because 𝒞 is restricted to the set where u_k is live, but the sentence is wrong.
- **Fix.** Say "off a closed null set for SGD/Adam(ε>0)/Muon; for sign and Lion, on the open set where Σ_t sign(χ_t) ≠ 0
  (always for odd k under sign descent)".

**S5. Optional but recommended: an explicit CX-T.**
- The current CX-T rests on roots t₁, t₂ that are only defined implicitly (Newton–Kantorovich). An explicit choice
  works: a = sign(h̃(ξ_u) − 1) and b = He₃(h̃(ξ)).
  - Use ∫_t^∞ He_m φ = He_{m−1}(t)φ(t). This gives E[sign(X−1)He₃(X)] = 2He₂(1)φ(1) = 0 exactly.
  - Hence E[q(X)He₃(Y)] = 3!c³q₃ = 0 for every c.
- q has mixed parity, with modes −0.683, 0.484, 0.484, 0, −0.968.
- E[F³] = −83.0, −31.3, 46.6, 89.3 at c = −.6, −.2, .3, .7. It is odd in c, so it is 0 at c = 0 only.
- With RMSNorm, the finite-n check gives mean T_n → 0 and √n·sd ≈ 2.0 (`simple.py`).
- a is ±1-valued, so the rank-one argument for entrywise optimizers is unchanged.

**S6. Group averages at fixed constants (strengthens Prop W3).**
- Prop W3 excludes groups that preserve the *whole* family. A κ-dependent compact group (inside the orthogonal group
  of N(0, Σ(κ))) is not excluded by it, and E[F³] rules out only single negating maps.
- **Add this criterion.** The average over the full orthogonal group of the whitened law is the radial projection. It
  vanishes iff E[p_{2m}(Z)] = 0 for every homogeneous part p_{2m} of F. The average over a closed subgroup vanishes only
  if the full-group average does, because the full average is an average of subgroup averages.
- My checks (`radial.py`, `radial_sign.py`) show that none of the three examples is explained this way:
  - polynomial twin: the homogeneous-part means are −1, 1 − 3c and 3c;
  - CX3 at (½, ⅓, ¼): they are 3/4, −7/2 and 11/4;
  - sign CX-T at c = .5: E[F(R² − 2)] = −0.68 ± 0.05, which is nonzero.
- So no linear group average at fixed κ explains these zeros either.
- For "conditional-expectation structures", note that they are vacuous unless restricted: E[F | trivial σ-algebra] = 0
  always.

**S7. CX-T "Finite-n form fails": the class of maps checked is narrower than needed.**
- Add per-row sign flips of U, and O(d) maps that do not fix the data. Both preserve the law of the init.
- The same CLT argument disposes of them: for a fixed flip pattern s, √n(T + T∘τ_s) has a nondegenerate limit.
- Also say explicitly that √n·T_n has a *Gaussian*, hence symmetric, limit. So against arbitrary measurable τ the
  (F-√n) form cannot be refuted. The finite-n refutation is relative to the structured class 𝒯, which §0 already
  argues is the only meaningful one.

**S8. Prop 5.3 (atom of mass ½): specify the network.**
- relu(−s₁) has its kink exactly at s₁ = 0, which is the init value. If x feeds the loss, s₁'s gradient through this
  branch is relu′(0), a convention, and Ex 2.4's ±η law is not inherited as stated.
- **Fix.** Either make x a read-only branch, or use the C¹ gate min(s₁, 0)², which has derivative 0 at 0 and value η²
  at s₁ = −η. State that the sum is read at θ₁: later sign steps can move s₁ to 0 or ±2η.
- The conclusion L_κ = ½δ₀ + ½δ_{c>0} on an open set is right once this is done.

**S9. Prop 4.3 (≢ 0 is r.e.) is a sketch labelled PROVED.**
- Computability of nested Gaussian integrals, including Ż via population regression for non-smooth φ, and continuity
  of N in κ for that class are asserted, not shown.
- Theorem 4.4's "no complete r.e. certificate system" needs r.e. only on the embedded family. There
  ρ̄ = E(y)/(√2√(E(y)²+1)) is trivially computable, so 4.4 is unaffected.
- **Fix.** Downgrade 4.3 to "sketched", or restrict it to what 4.4 uses.

**S10. C2 on CX0 depends on how the graph is written.**
- As written, x = (1+h)⊙(1+h′) − 1. The sumset gives {0, e_U, e_U′, e_U+e_U′}, and the "−1" adds {0} by union, so the
  trivial character survives and C2 does *not* fire. It fires only for x = h + h′ + h⊙h′.
- **Fix.** Either add exact cancellation of the trivial component of constants (constant folding), or cite the
  expanded form. This is another instance of the incompleteness already noted.

**S11. Cor W1/W2 phrasing in the table.**
- "Sign-flip groups suffice exactly when no variance is pinned" is true in general under (W3). With loops at every
  vertex, α is realisable iff the degree sum is even on every connected component of E. So the exact group is the flips
  of the connected components of the covariance pattern.
- **Fix.** State this general form; W2's "independent blocks with free covariance" is a special case.

## OK (checked)

- **(a) Genuineness of CX-T.** The roots t₁, t₂ and the cubic φ₁ are fixed parts of the nonlinearity. They are graph
  data and pin no constant in 𝒞. Given M2, σ_U is irrelevant and c = cos(ξ_u, ξ) ranges over an open interval, so 𝒞 is
  open in (η, β, ε_rel, σ, y, ξ_u, ξ) intersected with the set where u_k is live.
  - Verified: E[q He_m] for m = 0…3 is 0.894, 0.0552, −0.419, 0.195.
  - Verified independently with mpmath quadrature: m = 4, 5 give ~3e−25, the truncation of the 25-digit roots.
  - Verified: Jacobian determinant −3.045, and E[F³] = −2.16e4, 4.02e4, 3.06e4, 6.05e4.
- **(b) Liveness and non-structurality.** ‖g‖² = 4! + 5!, and T_n ≠ 0 a.s. u_k is live on 𝒞 (but see S4).
- **(c) Exhaustion of involutions.** If τ preserves the law and F∘τ = −F a.s., then F =_d −F, so E F³ = 0. This rules
  out every law-preserving map, linear or not, involutive or not, and κ-dependent too, given F ∈ L³. It is airtight
  under the column-side reading of S2. Group averages are not involutions; S6 excludes them as well.
- **(d) CX0.** The arithmetic is correct. It is a degenerate counterexample (S1).
- **(e) Rank one in CX-T.** I reran the trained program myself (`cxt.py`, `cxt_muon.py`) under SGD, sign, Adam
  (β = .9/.999, ε relative 0.3), Lion and Muon (5 quintic NS steps).
  - Exact rank one: σ₂/σ₁ ≤ 2e−14 in every case.
  - ρ(ΔW·b) is identical across the entrywise optimizers and SGD: .081, .021, .020 at n = 250, 1000, 3000, so √n·ρ
    stays O(1).
  - The control ΔW·a gives 0.83–0.86. Muon gives ρ = .091 and .024 at n = 200 and 800, with control .81.
  - The argument Q((χ_l v_i a_j)_l) = a_j·Q((χ_l v_i)_l) for a_j ∈ {±1} and odd Q is correct, for Adam at any ε, sign
    and Lion. For Muon, NS maps rank-one to rank-one.
  - Weight decay: ρ² ≤ 1/n + T_n²/rms(b)². This is fine.
  - The zero E[q(X)g(Y)] = Σ c^m m! q_m g_m = 0 is correct (Mehler).
- **(f) CX3.** E[He₄(X)YV] = 0 is exact: (4,1,1) violates max ≤ |α|/2, and tri_sym confirms 0 at both points. E[F³]
  is 180870 and 227.27. The Prop W3 proof is correct (the quadratic forms x_ix_j fixed ⇒ g = ±I), and H is even under −I.
- **Theorem W proof.**
  - Analyticity on 𝒜, and I ∈ 𝒜 by (W3).
  - ℓ_Δ ∈ L²(γ) for Σ ≺ 2I.
  - E_{I+Δ}[:z^α:] is the pairing polynomial with positive coefficients.
  - The Cauchy–Schwarz domination via ℓ_{|Δ|} justifies rearranging into monomials.
  - A monomial determines α, so the coefficients separate. Correct.
  - The necessity examples for (W1) and (W2) are valid.
  - Cor W1, W2, W2′ (including the multivariate rank-one polarization) and W3 (loopless multigraph criterion) are
    correct.
  - The polynomial twin and free.py's (s_y² − 1)(1 + 3c s_x s_y) are verified.
- **Q2.** Prop Q2.1 is standard and correct. The subvariety counterexample {σ_U²|ξ|² = d} is verified. The ξ ⊥ ξ_u
  reflection U ↦ U(I − 2ξ̂ξ̂ᵀ) is correct. The CE1 open-set version is honestly labelled a sketch.
- **Q3(a).** Lemma 4.1 is correct: at fixed draws N̂_n is a polynomial of degree ≤ D, interpolation on a grid is a fixed
  linear map, and convergence at the grid points is joint. The grid test and the exact rational evaluation (Isserlis,
  rational Ż) are correct.
- **Prop 4.2.** I_K∘Φ ⊂ I_{K+1} by substituting into the cofactors, so stabilisation propagates. Correct.
- **Theorem 4.4.** The reduction is valid for the stated class: E(−χ₀) is a continuous scalar parameter of a Nonlin, the
  factors are live for every y, and S ≠ 0 a.s. Richardson's theorem with |·| gives undecidability of "E ≡ 0 on ℝ".
  The class is far from the engine's primitives, and the answer says so (engine primitives: OPEN).
- **C2 soundness.** The Fourier support rules are correct, including the coset rule via s_c and the oddness of every
  optimizer map. Cross-character terms are odd under some τ_t, so Lemma 3.9 applies. C3 equivariance is correct: GO = G
  when Oξ_u = ξ_u, and NS(GO) = NS(G)O; entrywise maps are equivariant only under signed permutations.
- **Q4.**
  - Prop 5.1 is correct (full support of a nondegenerate ξ).
  - Lemma 5.2(i) is correct: equal laws on the graphs of F and −F give F = 0 a.s. Lemma 5.2(ii) is correct.
  - The random-limit CX-T variant is valid for η ≠ 1. The s₁ gradient is centred and CLT-scale, so s₁ = ±η; W's
    gradients stay rank one in a.
- **§0 vacuity.** Correct: if ρ̄ = 0, τ = id satisfies the o_P(1) form.

## Summary (10 lines)
1. Both forms of the conjecture are correctly REFUTED. The load-bearing counterexamples are CX-T (trained) and CX3 (frozen, liftable).
2. CX-T is genuine. I verified the exact rank-one ΔW under SGD, sign, Adam, Lion and Muon, √n·ρ = O(1), Hermite zeros to 1e−25, and E[F³] ≠ 0.
3. MUST-FIX 1: the head that reads W·b must be absent from the loss. Otherwise ΔW gains a b-term and the zero disappears.
4. MUST-FIX 2: the normaliser needs ε_norm = 0 (or relatively vanishing) and no gain in 𝒞. Otherwise the variance is not pinned and the zero breaks.
5. CX0 refutes only the single-involution reading (a sum of three flip-forced terms). Demote it in the verdict table.
6. E[F³] ≠ 0 excludes every law-preserving negating map. I also showed that no compact linear group average at fixed κ explains CX-T or CX3 (radial-projection test); add this.
7. An explicit CX-T exists: a = sign(h̃_u − 1), b = He₃(h̃), with an exact zero via He₂(1) = 0. This removes the implicitly defined roots.
8. Theorem W, its corollaries, Prop W3 and Q2's relative dichotomy are correct. State Cor W2 per connected component of the pattern.
9. Q3: the degree bound with grid test, Prop 4.2 and Richardson Thm 4.4 are valid. Prop 4.3 is a sketch (downgrade). C2 misses CX0 in its gated form.
10. Q4: the reduction and Lemma 5.2 are correct. The sign/Lion liveness claim fails at even k on an open η-set. Prop 5.3 needs a C¹ gate or a read-only branch.
