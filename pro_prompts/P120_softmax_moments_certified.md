# Exact softmax moments under Gaussian scores: reductions, certified quadrature, asymptotics

You have no access to any code. Everything needed is defined here. I want complete, rigorous mathematics: statements,
proofs, and explicit constants (no "for h small enough", no O(·) without a constant), suitable for an implementation
that reports a certified error bound and, later, for formalisation in Lean 4 + Mathlib.

## Setting

A *row* is a finite set of keys with real scores. Its softmax weights are p_k = e^{s_k} / Z, Z = Σ_k e^{s_k} + B, where
B ≥ 0 is an optional *sink*: a fixed extra logit β (B = e^β) that appears in the denominator only; its own weight is
dropped, so the row's weights sum to 1 − B/Z < 1. Without a sink B = 0.

A row has three kinds of keys:
- n **Gaussian keys**: scores s_1..s_n i.i.d. N(0, σ²), σ ≥ 0 (σ may be large: values up to 10–30 occur, and the
  heavy-tailed regime σ ≳ 3 is where fixed-seed Monte Carlo failed: E c⁴ was 24 % off at 2·10⁶ draws, σ = 3,
  n = 8, C = 1);
- C **constant keys**: score exactly 0, hence one common weight c = 1/Z;
- the optional sink.

n ranges over 1..~10⁴ (attention: sequence length; feature/expert softmax: group size), and over 2..~10⁶ for the
cross-entropy case (vocabulary size V). Different rows of one computation have different (n, C, σ), and rows are
independent.

## The moment classes the engine needs (all of them)

1. **Row moments** (attention first-step and init constants). For s ≤ min(n, 4) *distinct* Gaussian keys, exponents
   l_1 ≥ … ≥ l_s ≥ 1 and e ≥ 0 with m := Σ l_i + e ≤ 4:

       M(n, C, B, σ; l, e) = E[ q_1^{l_1} ⋯ q_s^{l_s} c^e ],   q_i = e^{s_i}/Z, c = 1/Z

   (e > 0 only when C ≥ 1). These 1 + 2 + 4 + 7 + 12 = 26 numbers per row (degree ≤ 4, all integer partitions of
   the Gaussian part times e) are then combined by Möbius inversion on the partition lattice into sums over keys of
   products of weights with prescribed equalities; that combinatorics is done, I need only the M's, *accurately for
   every entry, including the rare-event ones such as E c⁴ at large σ*.
2. **E Σ_k p_k²** for a row of n Gaussian keys (no constants, no sink): n·M(n,0,0,σ;(2),0).
3. **The score-gradient energy**: E Σ_k p_k²(1 − 2p_k + Σ_j p_j²) over a row's Gaussian and constant keys (no sink),
   i.e. E[Σp² − 2Σp³ + (Σp²)²], which expands into the M's of class 1.
4. **Cross-entropy gradient second moment**: logits i.i.d. N(0, σ²) over V classes, target independent;
   mean square per logit of p − onehot(y) is (E|p|² − 2/V + 1)/V, so the need is E|p|² = V·M(V,0,0,σ;(2),0) for V up
   to 10⁶ and σ from 0 to ~10.
5. **Two correlated rows** (expert / feature softmax): logits x, x' ∈ ℝⁿ with (x_e, x'_e) i.i.d. over e, each
   bivariate normal with variances σ² and correlation ρ ∈ [−1, 1]; p = softmax(x), p' = softmax(x') (no constants, no
   sink). Need E Σ_e p_e p'_e = n·E[e^{x_1 + x'_1}/(Z Z')].
6. **Random visibility (top-k)**: a row sees a uniformly random k-subset S of its allowed keys A (independently per row);
   the allowed keys may be split into groups (a fixed group always visible, plus one or more random groups, each a
   uniform k_g-subset of its allowed keys, groups independent), and each group may contain Gaussian and constant keys.
   Need E[∏_{blocks} p̄_{a_b}^{|b|}] for specific distinct allowed keys a_b with p̄_a = 1{a ∈ S} p_a. My reduction:
   condition on the composition (how many Gaussian and constant keys S holds), which is a product of (multivariate)
   hypergeometric laws given that the specific keys are in S; then apply class 1 at that composition. Please confirm
   or correct, and give the cleanest closed form for the weights.

## The reduction I use (please verify, complete, and improve)

For m ≥ 1, 1/Z^m = Γ(m)^{-1} ∫_0^∞ t^{m−1} e^{−tZ} dt. By independence,

    M = Γ(m)^{-1} ∫_0^∞ t^{m−1} e^{−t(C+B)} ∏_{i≤s} F_{l_i}(t) · F_0(t)^{n−s} dt,
    F_a(t) = E[e^{a s − t e^{s}}],  s ~ N(0, σ²).

With t = e^u, G_a(u) := F_a(e^u) e^{au} = E[g_a(s + u)], g_a(x) = exp(a x − e^x): a Gaussian convolution of a
log-concave entire function, so

    M = Γ(m)^{-1} ∫_ℝ e^{e u − e^u (C + B)} ∏_{i≤s} G_{l_i}(u) · G_0(u)^{n−s} du.

For class 5, 1/(Z Z') = ∫∫ e^{−tZ − t'Z'} dt dt', and with x' = ρ x + √(1−ρ²) y the per-key factor
K_a(t, t') = E[e^{a(x + x')} e^{−t e^{x} − t' e^{x'}}] is a 1-D Gaussian integral over x of a product of a closed-form
factor and a 1-D Gaussian integral over y; the result is a 2-D outer integral in (u, u') of K_1·K_0^{n−1}.

The certified scheme I implemented (check it; find gaps; tighten):
- Inner integrals: trapezoid in the standard normal variable z (s = σz) with step k, truncated at |z| ≤ Z_max.
  Trefethen–Weideman (SIAM Rev. 2014, Thm 5.1): |Q_k − I| ≤ 2M/(e^{2πb/k} − 1) for f analytic on |Im z| < b with
  ∫|f(x+iy)|dx ≤ M there. On σ|Im z| ≤ θ < π/2: |g_a(σw + u)| ≤ exp(a x − cos θ · e^{x}), and the Gaussian adds
  e^{b²/2}. Key observation: the strip modulus of factor i is the *same factor with t replaced by t cos θ*; inserted
  into the outer integral, that is the moment with key i's exponential multiplied by cos θ, whose denominator Z_c ≥
  cos θ · Z. Hence the propagated inner error is **relative**: ≤ (s + N)(1+δ)^{s+N−1} δ (cos θ)^{−m} M with
  δ = 2e^{b²/2}/(e^{2πb/k} − 1), N = n − s, and truncation adds ≤ (s + N)(1+δ)^{s+N−1} (cos θ)^{−m} τ with
  τ = erfc((Z_max − k)/√2) (the moment integrand ∏ q^l c^e is ≤ 1 pointwise). Choose b = min(θ/σ, 2π/k).
- Outer integral: trapezoid in u with step h. The inner-discretised outer integrand w̃(u) is a positive combination of
  e^{mu} e^{−e^u Z(ω)} over finitely many node tuples ω, so |w̃(u + iv)| ≤ (cos v)^{−m} w̃(u + ln cos v), giving
  outer discretisation error ≤ 2 (cos β)^{−m} Ĩ/(e^{2πβ/h} − 1), β < π/2, again relative.
- Outer truncation: on the truncated discrete inner measure Z(ω) ∈ [n e^{−σZ_max} + C + B, n e^{σZ_max} + C + B];
  with t^m e^{Σls} e^{−tZ} ≤ (tZ)^m e^{−tZ} (C ≥ 1 when e > 0) and the trapezoid sum of the unimodal x^m e^{−x}
  bounded by incomplete gamma functions, the left and right tails are bounded uniformly.
- Rounding: positive sums, G_0^N evaluated as exp(N log1p(−H)), H = 1 − G_0 computed as a positive sum.

## What I want from you

A. **Reductions** for every class above, stated as theorems with hypotheses (including n = s, C = 0, B = 0, σ = 0,
   ρ = ±1, e = 0, m = 1..4), and the class-6 hypergeometric mixture. Also class 3 as a short linear combination of
   class-1 moments. If there is a better reduction (e.g. fewer outer dimensions for class 5, or a 1-D formula for
   E|p|²), give it.

B. **Certified quadrature with explicit error constants uniform in σ ∈ [0, ∞) and n, V ∈ ℕ**: verify or repair the scheme
   above (especially: the relative-error argument through the c-scaled moment, the treatment of G_0^{N} for N up to 10⁶,
   the outer tails, the choice of θ, β, k, h, Z_max as explicit functions of (σ, n, C, B, m, tolerance), and the total
   node count as a function of σ and the tolerance). State the final bound as one inequality |computed − M| ≤ ε_rel M
   + ε_abs with closed-form ε's. Do the same for class 5 (2-D outer) and say whether its cost can be made
   O(nodes²) rather than O(nodes⁴) (I precompute the inner y-integral on a (u', x) grid and contract over x as a
   matrix product).

C. **Asymptotics with explicit error terms**:
   - large V at fixed σ: E|p|² = e^{σ²}/V · (1 + a_1/V + …)? Give the correct expansion and its range of validity;
   - the regime σ ~ √(2 ln V) and beyond (this is Derrida's random energy model with M = V states, inverse temperature σ):
     the freezing transition, E Σp² → 1 − σ_c/σ in the glassy phase, finite-V corrections; same for the row moments of
     class 1 (E q^4, E c^4, mixed) as n → ∞ in each phase;
   - large σ at fixed n (one key dominates; E c^e with C constant keys → the probability that all Gaussian scores are
     ≲ 0, with rates);
   - small σ (Taylor in σ² around the uniform point, with the first two coefficients for each class-1 moment).
   I want these both as cross-checks for the implementation and to know where the quadrature needs care.

D. **Closed forms at special values** (σ = 0; n = 1, 2; ρ = 0, ±1; anything else that is exact), and any identity
   relating the class-1 moments (e.g. Σ over the partition lattice, the constraint Σ_k p_k = 1 − B/Z, derivative
   identities in σ) that an implementation can test as an exact negative control.

E. **Lean-friendly statements**: the Gamma identity for 1/Z^m with Z > 0, the factorisation of E e^{−tZ} over
   independent keys, Tonelli to swap the t-integral and the expectation, and the trapezoid error bound on ℝ, phrased
   as Mathlib-style lemmas (measure-theoretic integrals, `MeasureTheory.integral`, `gaussianReal`), with the minimal
   hypotheses.

Answer with full proofs. Where a step needs a numerical constant, give it explicitly.

## Scope

Give the complete theory, as far as it goes. Be ambitious: prove general theorems, reduce as far as the symmetries allow, and go beyond these targets wherever the mathematics leads (sharper bounds, more general laws, exact forms I did not ask for). Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. For any target that is false, give the counterexample and the strongest true replacement. Write everything in your reply, not in attached files.
