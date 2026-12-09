# P450 round 2, A: removing (MB) from T1(a)'s Master Theorem

Scripts and outputs: `P450/scripts/round2/a/` (`ce.py` → `direct.txt`, `control.txt`; `ce_exact.py` → `exact.txt`;
`ce_asym.py` → `asym.txt`). Notation: ‖v‖_q := ((1/n)Σ_α|v_α|^q)^{1/q}, ⟨a, b⟩_N := (1/n)Σ_α a_αb_α, |v| the Euclidean
norm, m_r := E|N(0,1)|^r, φ / Φ the standard normal density / cdf. (MB) is T1a §3 (Hypotheses): for every q,
‖b‖_q = O_P(1) for every executed vector b.

## Verdicts

1. **(MB) for 𝒦-programs — REFUTED** (Prop R). There are 𝒦-programs satisfying (NA_𝒦), with every vector kernel of
   linear growth (Tier 1), in which (1/n)Σ_α g_α^q → ∞ in probability:
   - CE1: a continuous kernel (D = ∅), for every q > 2/(1−γ);
   - CE2: a bounded sign kernel at an atomless argument, for every q > 2m/(m−1).
   So for every q > 2 some such program has an unbounded q-th moment, and Tier 1 (q = 2) is sharp. One vanishing
   n-dependence (a threshold t_n → ∞), or one Moment fed back into an n-independent continuous kernel, suffices.
   The blow-up is asymptotic. In the feedback variant (vi) at q = 4 it grows like n^{1/12}/t, invisible at practical n.
   Fixed thresholds without feedback do not fail.
2. **Polynomial-growth Master Theorem without (MB) — REFUTED.** In CE2 (m = 3) the growth-4 Moment θ = (1/n)Σ g⁴ → ∞,
   while its limit is θ̊ = E(Z^g)⁴ = 3. So T1a's Tier 2 cannot be made unconditional.
3. **Strongest true replacement — PROVED.**
   - Prop T (moment transfer): beyond a Gaussian part, a MatMul output W x lies in the span of the normalised
     Gram–Schmidt residuals of the vectors previously fed to Wᵀ, with coefficients bounded by ‖W‖_op‖x‖₂.
   - Theorem M: moment bounds need no continuity. For Borel kernels of polynomial growth, (MB) holds under the
     shape-regularity hypothesis (SR) on those residuals.
     - Unconditional when no matrix is used in both orientations.
     - (SR) follows from rank stability (RS), and survives rescaling by scalars (Cor M.3).
   - Theorem C′: T1a Thm C with kernels of any polynomial growth, under (NA_𝒦) + (SR), in particular under the
     limit-checkable form (RS_lim).
   - PL programs need nothing: given §3.1(c).
4. **(SR) / (RS) — not necessary, but cannot be dropped.**
   - Not necessary: PL programs, one-orientation programs, and Prop R with γ = 1.
   - Cannot be dropped: Prop R satisfies every other hypothesis of Theorem C′ and violates exactly (SR).
5. **OPEN.** A single criterion covering both PL programs (clipping) and (SR) programs (conditioning) is open. The
   precise obstruction is a degenerate residual met by a non-PL consumer whose other argument has bounded density (§5).
6. **Lean.** L11 `momBdd_KClass` as stated (no extra hypothesis) is false. Replace it by L11a–e (§6), on top of the
   repository's resampling law.
7. **Upgrades** (§7).
   - Every "(MB)" mark in T1a / T1b / T1c / Theorem E becomes "(SR)", checkable as (RS_lim). Only that mark changes;
     each cell's other hypotheses stay.
   - All-PL programs never needed it: SGD / Muon with φ and φ′ PL, and Adam / sign at fixed relative ε̃ ∈ (0, ∞].
   - (RS_lim) is needed only for non-PL kernels: relu′ (any relu, including relu gates), Lion, and Adam / sign at
     ε̃ → 0.

---

## 1. Counterexample

**Program Π_R.**
- Take σ_W = 1, initial vectors u, u′ ~ N(0, I_n), and t_n → ∞ with nφ(t_n)/t_n³ → ∞ (e.g. t_n = √(log n)).
- Instructions:
  - z = relu(u − t_n) (Nonlin);
  - v = Wᵀz;
  - x = ψ(u′, v) (Nonlin);
  - g = W x;
  - θ_q = (1/n)Σ_α g_α^q (Moment).
- Two choices of ψ:
  - CE1: ψ = sign(v)|v|^γ, with γ ∈ (0, 1).
  - CE2: ψ = sign(a + v), with a := sign(u′)|u′|^m and m > 1 (m = 3: sign(u′³ + v)).
- Write μ_k(t) := E relu(U − t)^k, s_n² := ‖z‖₂², and β := γ (CE1), β := 1/m (CE2).

**Proposition R.**
- (i) Π_R is a 𝒦-program satisfying (NA_𝒦), and its vector kernels have growth ≤ 1.
- (ii) Limits:
  - Z^z = Z^v = 0.
  - CE1: Z^x = Z^g = 0, so θ̊_q = 0.
  - CE2: Z^x = sign(U′) and Z^g ~ N(0, 1), so θ̊₄ = 3 and θ̊₆ = 15.
- (iii) Decomposition: g = c_n z + ξ, with ‖ξ‖_q = O_P(1) for every q, and c_n = κ s_n^{β−1}(1 + o_P(1)). Here
  κ = m_{1+γ} (CE1) and κ = 2φ(0)m_{1+1/m} (CE2).
- (iv) If q(1 − β) > 2, then (1/n)Σ_α |g_α|^q → ∞ in probability. So (MB) fails and θ_q ↛ θ̊_q.
  - CE1: q > 2/(1−γ).
  - CE2: q > 2m/(m−1); for m = 3 this is q ≥ 4.
- (v) Tier-1 conclusions hold, as T1a Thm C requires: ‖g‖₂² → E(Z^g)².
- (vi) The same holds with n-independent kernels and Moment feedback only:
  - Replace t_n by τ(θ′_n) := (log⁺(1/|θ′_n|))^{½}, where θ′_n := (1/n)Σ u″_α for a third initial vector u″.
  - Put ψ(u; θ′) = relu(u − τ(θ′)) for θ′ ≠ 0 and ψ(u; 0) := 0. This kernel is continuous on ℝ², bounded by |u|, and
    has θ̊′ = 0.

*Proof.*

**(i)** The kernels are in 𝒦:
- ψ_n(u) = relu(u − t_n) is bounded by |u|. It converges continuously to ψ_∞ ≡ 0 at every u, because u_n → u gives
  u_n − t_n → −∞.
- CE1's ψ is continuous with |ψ| ≤ 1 + |v|, so D = ∅.
- CE2's ψ is bounded and continuous off {a + v = 0}. At the limit row (U′, 0) this set is {U′ = 0}, which is null.
- There are no Scalar instructions.

**(ii)** The frozen ideal program has z̃ = 0 and ṽ = 0. Then:
- x̃ = ψ(u′, 0) is 0 (CE1) or sign(u′) (CE2).
- g̃ = W x̃ is 0, or a NETSOR⊤ vector with x̃ independent of W. In the latter case Z^g ~ N(0, E sign(U′)²) by §3.1(a).

**(iii)** Write ẑ = z/|z| and P^⊥ = I − ẑẑᵀ.
- Exact identity: W = ẑ(ẑᵀW) + P^⊥W and ẑᵀW = vᵀ/|z|, so
  g = c_n z + ξ, with c_n := ⟨v, x⟩/|z|² (Euclidean inner product) and ξ := P^⊥W x.
- Conditional law of ξ.
  - The columns w_j of W are i.i.d. N(0, I/n).
  - Given z, ẑᵀw_j and P^⊥w_j are independent, and u′ is independent of W.
  - So given (z, u′, v), P^⊥W =_d P^⊥G with G an independent copy, and x is fixed.
  - Hence ξ_α is Gaussian with variance ‖x‖₂²(1 − ẑ_α²) ≤ ‖x‖₂², and E[‖ξ‖_q^q | z, u′, v] ≤ m_q‖x‖₂^q.
  - ‖x‖₂ = 1 in CE2. In CE1, ‖x‖₂² = (1/n)Σ|v_j|^{2γ} = O_P(1).
  - So ‖ξ‖_q = O_P(1) by Markov.
- Law of v: given z, the v_j are i.i.d. N(0, s_n²), independent of u′.
- Facts about z.
  - μ_k(t) = φ(t)∫₀^∞ y^k e^{−ty−y²/2} dy ~ k!φ(t)/t^{k+1} (Laplace).
  - By Chebyshev, (1/n)Σ z^k / μ_k(t_n) → 1, since the relative variance is μ_{2k}/(nμ_k²) ≍ t/(nφ(t)) → 0.
  - So s_n² ~ μ₂(t_n) and |z|² = ns_n² → ∞.
- CE1. c_n = Σ_j|v_j|^{1+γ}/(ns_n²). The WLLN for the i.i.d. v_j/s_n ~ N(0, 1) gives c_n = m_{1+γ}s_n^{γ−1}(1 + o_P(1)).
- CE2. Almost surely,
  sign(a + v) − sign(a) = 2 sign(v)·1[F], with F := {|a| < |v|, sign a ≠ sign v}.
  So |z|²c_n = S₁ + S₂, with S₁ := Σ_j v_j sign(a_j) and S₂ := 2Σ_j|v_j|1[F_j].
  - S₁: given (z, u′), S₁ ~ N(0, ns_n²), so S₁/|z|² = O_P(|z|^{−1}) → 0.
  - Mean of S₂. Put h(r) := P(0 < U′ < r^{1/m}) = Φ(r^{1/m}) − ½. Then h(r) ≤ φ(0)r^{1/m} and h(r)/r^{1/m} → φ(0) as
    r → 0. By dominated convergence, E[S₂ | z] = 2ns_nE[|V|h(s_n|V|)] = 2φ(0)m_{1+1/m}ns_n^{1+1/m}(1 + o(1)).
  - Variance of S₂: Var(S₂ | z) ≤ 4nE[v²h(|v|)] ≤ 4φ(0)m_{2+1/m}ns_n^{2+1/m}. Relative to the mean squared this is
    O(1/(ns_n^{1/m})) → 0, since ns_n^{1/m} ≥ ns_n² → ∞.
  - Dividing by |z|² = ns_n² gives the claim.

**(iv)** From |a|^q ≤ 2^{q−1}(|a + b|^q + |b|^q):
  (1/n)Σ|g_α|^q ≥ 2^{1−q}|c_n|^q‖z‖_q^q − ‖ξ‖_q^q.
By (iii), w.p. → 1,
  |c_n|^q‖z‖_q^q ≥ (κ/2)^q s_n^{−q(1−β)}·μ_q/2 ≍ φ(t_n)^{1−q(1−β)/2} t_n^{3q(1−β)/2−q−1}.
This tends to ∞ when q(1−β) > 2, because φ(t_n) → 0 faster than any power of t_n.

**(v)** ξ ⊥ z exactly, so ‖g‖₂² = c_n²s_n² + ‖ξ‖₂².
- c_n²s_n² ≍ s_n^{2β} → 0.
- ‖ξ‖₂² → E(Z^g)²: in CE2 it is a Gaussian average with variance parameter ‖x‖₂² = 1; in CE1, ‖x‖₂ → 0.

**(vi)** First, legitimacy.
- The kernel ψ(u; θ′) does not depend on n.
- It is jointly continuous on ℝ². At (u, 0): for (u_k, θ_k) → (u, 0) with θ_k ≠ 0, τ(θ_k) → ∞ while u_k stays
  bounded, so ψ = 0 eventually. Elsewhere τ is continuous, and τ = 0 for |θ′| ≥ 1.
- It has linear growth, 0 ≤ ψ ≤ |u|.
- It is fed the scalar θ′_n, which converges to the finite c̊ = 0. So (NA_𝒦) holds with D = ∅.
- (K2) asks only for continuity at c̊, with no modulus. The log-type singularity of τ at 0 turns the n^{−½}
  fluctuation of θ′_n into a threshold t² = ½log n − log|N| (N ~ N(0, 1)), and that threshold goes to the tail.
- So "the scalar converges to a finite c̊" holds and still does not help.

Second, the proof.
- θ′_n is independent of (u, u′, W), and t := τ(θ′_n) satisfies t² = ½ log n + O_P(1).
- The estimates in (iii)–(iv) depend on (n, t) only through t → ∞ and nφ(t)/t³ → ∞. Both hold uniformly on the event
  {|t² − ½log n| ≤ K}, whose probability is ≥ 1 − ε(K). On that event nφ(t)/t³ ≍ n^{3/4}(log n)^{−3/2}.
- So the conditional statements hold uniformly there, and (i)–(iv) follow.

Rate. The q-th moment grows like n^{(q(1−β)/2−1)/4}·t^{3q(1−β)/2−q−1}. For CE2 (m = 3) at q = 4 this is ~n^{1/12}/t.
- Referee leading term c⁴μ₄ (`ref_a/asym_ref.txt`): 0.95, 1.98, 19.2 and 4.4·10³ at n = 10³, 10⁷, 10²⁰ and 10⁵⁰.
- Referee medians: m₄ = 4.24 / 4.73 / 5.24 at n = 10³ / 10⁵ / 10⁷, against the limit 3. The t = 1 control without
  feedback gives 4.46 / 4.54 / 4.54.
- So the refutation is asymptotic and correct, but no experiment at practical n would detect it at q = 4.
- CE1 and q = 6 grow faster: referee CE1 m₆ = 208 / 1934 / 1.05·10⁴. ∎

**Mechanism.** This is a T1a (SR) failure in the language of §2.
- The only vector fed to Wᵀ is z. Its residual is z itself, and its shape ratio S_q(z) = ‖z‖_q/‖z‖₂ ≍ μ_q^{1/q}/μ₂^{½} → ∞:
  z is nonzero at finite n, has limit 0, and concentrates on a vanishing fraction of coordinates.
- Write W x = A_n p̂ + ξ, with p̂ = z/‖z‖₂, p = z/|z| and A_n := ⟨Wᵀp, x⟩/√n = c_n s_n.
- A consumer that is L-Lipschitz in v gives a small A_n, which is harmless. Write ⟨v, x⟩ = ⟨v, ψ(u′, v) − ψ(u′, 0)⟩ +
  ⟨v, ψ(u′, 0)⟩.
  - The first term is ≤ L|v|².
  - The second is, given (z, u′), N(0, ns_n²‖ψ(u′, 0)‖₂²).
  - So |A_n| ≤ L‖W‖²_op s_n + O_P(n^{−½}), and this is O_P(s_n) because s_n² ≫ 1/n (nφ(t)/t³ → ∞).
  - In g, the first part contributes at most L‖W‖²_op s_n p̂ = L‖W‖²_op z.
  - The second part contributes O_P(n^{−½})p̂. Its ‖·‖_q is ≤ n^{−½}S_q(z) ≤ n^{−1/q}, because S_q(r) ≤ n^{½−1/q}
    for every r (from ‖r‖_∞ ≤ √n‖r‖₂).
  - Both parts are harmless. The round-1 text omitted the ⟨v, ψ(u′, 0)⟩ term; the paragraph is heuristic, so no
    verdict changes.
- A consumer that is non-Lipschitz at the degenerate value v = 0 has A_n ≍ s_n^β ≫ s_n:
  - CE1: Hölder exponent γ;
  - CE2: the jump sits where the law of a has density ≍ |a|^{1/m−1}, unbounded at 0.
- So the normalised localised shape p̂ is released with an amplitude far above the Lipschitz rate s_n.
- With a = u′ Gaussian (m = 1, bounded density), c_n stays bounded and nothing blows up.

**Numerics.** All numbers are medians over seeds.
- `direct.txt` (n×n Gaussian W, 10 seeds, n ≤ 16000) and `exact.txt` (the exact-law sampler of (iii), 20 seeds,
  n ≤ 10⁷).
- Measured c_n matches κ s_n^{β−1} within 5 % (`direct.txt`; there S₆(z) grows from 8.1 to 14.7 over n = 10³ … 1.6·10⁴).
- The ratio of the measured moment to its conditional prediction (`exact.txt`, last columns), for n ≥ 10⁴:
  - CE2: within 7 % (m₆: 0.943 at n = 10⁴, 1.068 at n = 10⁵);
  - CE1: within 0.2 %;
  - both: within 1 % for n ≥ 10⁶.
- **The tables below are pre-asymptotic.**
  - At n = 10³ the base threshold gives ns_n² = 0.78, about 4 nonzero z entries.
  - The Laplace form k!φ/t^{k+1} of μ₆ is still off by a factor of about 3.4 at n = 10⁷ (referee).
  - They show a real blow-up, not its asymptotic rate.
- CE2 (m = 3; limits m₂ = 1, m₄ = 3, m₆ = 15):

  | n | m₂ | m₄ | m₆ |
  |---|---|---|---|
  | 10³ | 1.045 | 3.65 | 33.2 |
  | 10⁵ | 1.016 | 5.31 | 498 |
  | 10⁷ | 1.006 | 9.74 | 1.30·10⁴ |

- CE1 (γ = ¼; limits 0):

  | n | m₂ | m₄ | m₆ |
  |---|---|---|---|
  | 10³ | 0.256 | 5.43 | 324 |
  | 10⁵ | 0.119 | 29.4 | 2.38·10⁴ |
  | 10⁷ | 0.062 | 131 | 1.17·10⁶ |

- Deterministic leading term c^qμ_q at t = √(log n) (`asym.txt`). CE2 c⁶μ₆:
  - 1.6·10⁴ at n = 10⁷;
  - 4.3·10¹⁰ at n = 10²⁰.
- Control with t fixed at 1 (`control.txt`, n = 10³ … 1.6·10⁴):
  - S₆(z) stays at about 3.2.
  - CE2 m₆ settles at 28 … 36, and CE1 m₆ at 56 … 72.

---

## 2. Moment transfer through a Gaussian matrix

Fix one matrix W (n×n, i.i.d. N(0, σ²/n)).
- Let 𝒜 be the σ-field of the initial vectors and all other matrices; it is independent of W.
- The program queries W in order:
  - right queries W x_t;
  - left queries Wᵀy_t;
  - each query vector is 𝔉_{t−1}-measurable, where 𝔉_t := σ(𝒜, answers 1..t).
- Maintain orthonormal lists (Euclidean) by Gram–Schmidt:
  - E (right side): a right query x has residual r = (I − EEᵀ)x; if r ≠ 0, append e = r/|r|.
  - P (left side): a left query y has residual ρ = (I − PPᵀ)y; if ρ ≠ 0, append p = ρ/|ρ|.
- Normalised directions: ê = √n e and p̂ = √n p, so ‖ê‖₂ = ‖p̂‖₂ = 1.
- The letter q is reserved for moment exponents.
- Shape ratio: S_q(ρ) := ‖ρ‖_q/‖ρ‖₂ = ‖p̂‖_q. Note S_q ≤ 1 for q ≤ 2.

**Lemma GC (the standard adaptive Gaussian conditioning lemma, orthonormal form).** Given 𝔉_t, the block
B_t := (I − P_tP_tᵀ)W(I − E_tE_tᵀ) is distributed as (I − P_tP_tᵀ)G(I − E_tE_tᵀ), with G an independent copy of W.
Consequently, if the right query at time t creates e, then
  W e = Σ_{p∈P_{t−1}} ⟨Wᵀp, e⟩ p + B_{t−1}e,
where, given 𝔉_{t−1}, B_{t−1}e ~ N(0, (σ²/n)(I − P_{t−1}P_{t−1}ᵀ)). Left queries are symmetric.

*Proof.* Induction on t. At t = 0, W is independent of 𝒜.

Step at a right query x (𝔉_{t−1}-measurable). Decompose
  W x = W EEᵀx + PPᵀW r + B_{t−1} r.
- The first term is a combination of earlier answers (W e for e ∈ E).
- The second term is Σ_p p⟨Wᵀp, r⟩, and each Wᵀp is a combination of earlier left answers.
- So the only new information is B_{t−1}e.

Given 𝔉_{t−1}, B_{t−1} =_d P^⊥GE^⊥ by induction. For an i.i.d. Gaussian G and orthonormal input directions,
P^⊥G e and P^⊥G(E^⊥ − eeᵀ) are independent. So conditioning on 𝔉_t = 𝔉_{t−1} ∨ σ(B_{t−1}e) leaves
B_t = B_{t−1}(E^⊥ − eeᵀ) with the law P^⊥G(E^⊥ − eeᵀ). If r = 0, nothing new is revealed.

Finally, PPᵀWe = Σ_p p⟨Wᵀp, e⟩, and (I − PPᵀ)We = B_{t−1}e since e ⊥ E_{t−1}. ∎

This is the orthonormal form of the conditioning behind the repository's resampling law (`GenX.resampleGen_law`,
`resGen_basis_event`, P76). That law uses inverse-Gram coefficients on a basis event instead.

The proof above is self-contained. A literature attribution (Bolthausen 2014; Bayati–Montanari 2011; the rectangular
case in Javanmard–Montanari 2013) is from memory and unchecked; the lemma numbers are not given.

**Proposition T (moment transfer).** Let g = W x be any right answer. Then, for every q ≥ 2,
  ‖g‖_q ≤ ‖x‖₂ Σ_{e_s∈E} ( ‖W‖_op Σ_{p∈P_{s−1}} S_q(ρ_p) + ‖ζ̂_s‖_q ),
with E‖ζ̂_s‖_q^q ≤ m_qσ^q. Here P_{s−1} is the left list when e_s was created. Hence, with T the number of queries
to W,
  ‖g‖_q ≤ Λ_q‖x‖₂(1 + max_p S_q(ρ_p)), Λ_q := T(T‖W‖_op + max_s‖ζ̂_s‖_q) = O_P(1).
The symmetric bound holds for left answers, with right residual shapes. If W has no left queries,
‖W x‖_q ≤ Λ_q‖x‖₂ whatever the dependence of x on W.

*Proof.*
- Expand: x = Σ_{e∈E}⟨e, x⟩e (x ∈ span E after its query) and W x = Σ_e⟨e, x⟩ W e, with |⟨e, x⟩| ≤ |x| = √n‖x‖₂.
- Expand each W e_s by Lemma GC at its creation time.
- Coefficients: |⟨Wᵀp, e_s⟩| ≤ ‖W‖_op (unit vectors).
- Normalisation: √n‖p‖_q = ‖p̂‖_q = S_q(ρ_p).
- Fresh parts: ζ̂_s := √n B_{s−1}e_s has Gaussian coordinates of variance ≤ σ² given 𝔉_{s−1}.
- Minkowski gives the first bound.
- ‖W‖_op ≤ 2σ + 1 w.p. → 1 (§0 of T1a), and Markov applies to ‖ζ̂_s‖_q^q. ∎

**Residual shapes.** For a left query y with residual ρ,
  ‖ρ‖_q ≤ ‖y‖_q + Σ_{p∈P}|⟨p̂, y⟩_N| ‖p̂‖_q ≤ ‖y‖_q + ‖y‖₂ Σ_p S_q(ρ_p),
so
  S_q(ρ) ≤ ( ‖y‖_q + ‖y‖₂Σ_p S_q(ρ_p) ) / ‖ρ‖₂.     (★)

**Hypotheses.** A matrix is *two-sided* if the program uses it both as W and as Wᵀ.
- **(SR) shape regularity:** for every two-sided matrix, every residual ρ on either side, and every q,
  S_q(ρ)1[ρ ≠ 0] = O_P(1).
- **(RS) rank stability, finite-n form:** for every such residual and every ε > 0, there are c > 0 and n₀ with
  P(0 < ‖ρ‖₂ < c) ≤ ε for n ≥ n₀.

**Theorem M (moment bounds without continuity).** Consider a program of T1a §3 type with Borel kernels. Assume:
- (K1^loc): the (K1) growth bound holds uniformly for c in compact sets;
- Scalar maps are locally bounded uniformly in n;
- (SR).
Then (MB) holds: ‖b‖_q = O_P(1) for every vector b and every q, and every scalar is O_P(1).

*Proof.* Induction over instructions, assuming (MB) and scalars O_P(1) for everything computed before. Work on the
event, of probability ≥ 1 − ε, that all scalars so far lie in a compact set.
- Nonlin: ‖ψ_n(b; θ)‖_q ≤ C(1 + ‖b‖_{pq})^p.
- Outer: (1 + |x| + Σ_{i≤r}|s_i|)^p ≤ (r+2)^{p−1}((1+|x|)^p + Σ|s_i|^p) gives
  |y_α| ≤ C′[(1 + |b_α|)^p + r‖b‖_p^p] (diagonal terms included). So ‖y‖_q = O_P(1).
- Moment: |θ| ≤ C(1 + ‖b‖_p)^p.
- Scalar: by local boundedness.
- MatMul: Prop T, with (SR) for the opposite side. Only two-sided matrices have opposite-side residuals. ∎

**Corollary M.1 (one orientation).** If no matrix is two-sided, (MB) holds for every Borel program with (K1^loc) and
locally bounded scalar maps. No continuity, rank or density hypothesis is needed.

**Corollary M.2 ((RS) ⇒ (SR)).** Under the hypotheses of Theorem M with (SR) replaced by (RS), (MB) holds.
*Proof.* In the induction, (★) gives S_q(ρ) ≤ c^{−1}(‖y‖_q + ‖y‖₂Σ_p S_q(ρ_p)) on {‖ρ‖₂ ≥ c}. Here y is an earlier
vector, so it is (MB), and the earlier S_q are O_P(1). ∎

**Corollary M.3 (presentation invariance).**
- Suppose a query satisfies y_t = λ_t ỹ_t + Σ_{s<t}a_{ts}y_s, with λ_t ≠ 0 a scalar and ỹ_t a vector the program
  computes.
- Then ρ_t = λ_t ρ̃_t, where ρ̃_t is the residual of ỹ_t against the same span. So S_q(ρ_t) = S_q(ρ̃_t), and (SR) holds
  if the ỹ_t satisfy the (RS) alternative.
- Covered cases:
  - vanishing loss factors, dh_u = χ_u·d̃h_u with χ̊_u = 0;
  - lower-order updates written at their own (H-scale) size, x^{(l)} = x^{(l−1)} + n^{−a}Δ̃;
  - small-lr quotients, x^{(l)} = x^{(l−1)} + t δ^{(l)}.

---

## 3. Master Theorem with polynomial growth

**(RS_lim).** For each two-sided matrix and each side, process the queries in order:
- Call a query *retained* if its limit residual against the earlier retained queries is positive. The limit residual
  is the Schur complement in the limit Gram E[Z^{y_s}Z^{y_{s′}}].
- Every non-retained query must have executed residual, against the executed retained queries, exactly 0 w.p. → 1
  (a structural zero).
- Or, after a rescaling as in Cor M.3, the same holds for the rescaled pieces ỹ.

(RS_lim) is a statement about limit Grams plus structural zeros, so it is checkable on the graph and the limit.

**Theorem C′.** Let the program be a 𝒦-program (T1a §3) satisfying (NA_𝒦), with kernels of any polynomial growth, and
(SR), in particular (RS_lim). Then:
- (MB) holds;
- θ_n → θ̊;
- W_q(μ̂_n, μ) → 0 for every q;
- (1/n)Σφ(b_α) → Eφ(Z) for every Borel, polynomially bounded, μ-a.e.-continuous φ;
- (1/n)Σ|b_α − b̃_α|^q → 0 for every q.
All convergences are in probability.

*Proof.* Joint induction over instructions. The hypothesis I(a) is that (MB), θ_n → θ̊ and the Tier-2 conclusions of
T1a Thm C hold for everything computed before instruction a.

T1a's proof of Thm C (Tier 2, conditional on (MB)) runs instruction by instruction, and at a it uses (MB) only for
the vectors entering a:
- UI in Lemma B under W_q;
- Thm A(iv) at growth p;
- at MatMul, ‖W(x − x̃)‖₂ ≤ ‖W‖_op‖x − x̃‖₂ plus (MB) of the executed and ideal outputs.

So it suffices to show (MB) for the output of a.
- Nonlin / Outer / Moment / Scalar: as in Theorem M, with (K1) valid because θ_n → θ̊.
- MatMul: Prop T needs (SR).
  - Under (RS_lim), the executed retained queries have a Gram that converges by I(a), since growth-2 tests converge.
  - Its limit is nonsingular, because its Cholesky pivots are the positive limit residual norms.
  - Non-retained queries lie exactly in the executed retained span w.p. → 1.
  - The Schur complement is continuous at a nonsingular leading block. So the residual norm of a retained query
    converges to its positive limit, which is the (RS) alternative.
  - Cor M.2 then gives (SR), and Cor M.3 handles the rescaled form. ∎

**PL programs.** If every kernel is jointly PL (after localising scalar maps near θ̊, e.g. 1/rms near rms̊ > 0), the
given §3.1(c) (P71 clipping, `momBdd_xO`, `profile_moment_tables`) yields (MB) with no (SR). The localised program is
PL and coincides with the original w.p. → 1, by induction over instructions once its scalars converge.

## 4. Hypotheses of Theorem C′

| Hypothesis | Status | Example |
|---|---|---|
| (K1) | necessary | T1a Prop 1.4(a) (Adam β₂ = 0 < β₁). Its conditional-law condition is listed as not re-refereed in P450.md §8. This round's referee checked the core fact: 1/|γ_t| with a density positive at 0 has infinite mean, and the average grows like log n (1-stable domain). Elementary. |
| (NA_𝒦) | necessary for the limit (T1a §3.3); **not used for (MB)** (Theorem M) | T1a Ex 2.4, 6.4, 6.5 |
| (SR) / (RS_lim) | not necessary: PL programs (§3.1(c)), one-orientation programs (Cor M.1), Prop R with γ = 1; **cannot be dropped** | Prop R: all other hypotheses hold, (SR) fails (S_q(z) → ∞), and the conclusion fails |
| uniform-in-n kernels | none beyond (K1), (K2) | Prop R(vi): even n-independent kernels fail without (SR) once a Moment is fed back |

Route (ii) of the task (clip, then control the clipping error by UI) cannot work from (K1) + (K2) alone, because Prop R
satisfies both.
- P71's clipping works for PL kernels because a clipped PL program is Lipschitz in W with constant poly(K). Gaussian
  concentration then controls each coordinate.
- For Hölder or discontinuous kernels the coordinate map W ↦ g_α is not Lipschitz, and Prop R shows that nothing
  replaces this without a condition on residual shapes.

Route (i) (induction using only (K1)) works exactly as far as Prop T allows:
- the MatMul step is free for one-orientation matrices;
- with transposes it costs exactly the residual shapes.

## 5. What remains open (precise obstruction)

Prop T reduces (MB) at g = W x to bounding the term A·S_q(ρ_p), with A := |⟨Wᵀp, x⟩|/√n, for every degenerate left
residual ρ_p, that is, one with ‖ρ_p‖₂ → 0, ρ_p ≠ 0 and S_q(ρ_p) → ∞. Since S_q(ρ_p) = ‖ρ_p‖_q/‖ρ_p‖₂, this needs
A = O(‖ρ_p‖₂).
- Lipschitz consumers. If x depends on Wᵀρ_p only Lipschitz-ly, A = O(‖ρ_p‖₂) heuristically, as in Prop R with
  γ = 1. P71 proves (MB) for whole PL programs by clipping, but not mixed with discontinuous kernels.
- Non-Lipschitz consumers. If the consumer is non-Lipschitz at a value hit with unbounded density, the term blows up
  (Prop R).
- Conjecture (not proved): (MB) holds for 𝒦-programs when every non-PL kernel's non-Lipschitz set is hit by arguments
  with uniformly bounded finite-n conditional density (m = 1 in Prop R: c_n stays bounded).
- Obstruction: finite-n small-ball bounds for arguments that depend on W (a quantitative NA), and a proof that combines
  clipping (for PL parts) with conditioning (for the rest).
- Whether any training program violates (SR) is OPEN. Prop R needs a vector whose support fraction vanishes while its
  limit is 0 (a threshold sent to the tail). In training programs with O(1) biases and rescaled (H-scale) pieces, no
  such vector is known.

## 6. Lean (replaces T1a §7 L11)

- **L11 `momBdd_KClass` as stated (unconditional) is false** (Prop R).
- **L11a `gc_orthonormal`** (Lemma GC). The substance exists as the P76 resampling law (`GenX.resampleGen_law`,
  `resGen_basis_event`; the files `Measurable/RegressionForm.lean`, `Measurable/BasisEvent.lean`,
  `Measurable/GSRegress.lean`; and `TensorEngine.Programs.gsDir` in `Programs/GS.lean`). The new part is the orthonormal form with the coefficient bound
  |pᵀWq| ≤ ‖W‖_op. Medium.
- **L11b `momTransfer`** (Prop T). Uses Minkowski, conditional Gaussian moments of the fresh block, and Markov to
  O_P(1) (the pattern of `ClipMom.momBdd_of_clippable`). Clean.
- **L11c `momBdd_of_shapeReg`** (Theorem M). Induction over instructions. The Outer / Nonlin steps are the
  `momA_le_cols` bounds. Clean.
- **L11d `shapeReg_of_rankStable`** (Cor M.2, plus (RS_lim) via Gram convergence, jointly with L0 at earlier
  instructions). Medium.
- **L11e `momBdd_oneOrient`** (Cor M.1). Immediate from L11b and L11c.
- Optional: the Prop R refutation (truncated-Gaussian moment asymptotics). Medium–hard; not needed for the engine.

## 7. Upgrades of the cells marked (MB)

- **T1a verdict 3 / §3.3 Tier 2.**
  - Old: "conditional on (MB), removal OPEN".
  - New: PROVED under (SR), checkable as (RS_lim); unconditional for PL programs and one-orientation programs;
    REFUTED without a hypothesis.
- **Theorem E row "vector gates / products (MB)"** (P450.md §2; T1c Theorem E, §3.2(a)).
  - **Only the (MB) mark is replaced.** Each cell keeps its other hypotheses: NA₀, NC, H_ε, live G₀, and T1c's
    Tier-1 conditions. Sequential (t_n ↓ 0) forms also need (RS_lim) on the jet presentation (below).
  - **All-PL programs: the (MB) mark was never needed.** This corrects round 1.
    - Scope: every nonlinearity is PL together with the derivative the backward pass uses; loss derivatives are PL
      (MSE, cross-entropy); 1/rms and 1/τ are localised.
    - Examples:
      - SGD (± mom, wd) with GELU, SiLU, tanh or polynomial φ, including gates / GLU built from them and SGD-trained
        gains;
      - Muon (τ̊ > 0) with such φ;
      - Adam / sign at a fixed relative ε̃ ∈ (0, ∞]. Q_ε is bounded and Lipschitz with constant ∝ 1/ε̃, and ε̃Q_ε̃ is
        uniformly Lipschitz as ε̃ → ∞. Pass ε̃_n as a convergent scalar. This is also the given §3.1(d) regime.
    - These are jointly PL programs with Avg feedback, covered by the given §3.1(c) / TP4 after localisation.
    - H_ε is per tensor (T1a S14), so the PL check is per tensor.
    - Synthesis rows to edit:
      - T1a §3.3's Tier-2 list (for its SGD instances);
      - P450.md §1, row T1a.3;
      - the Theorem E row: the SGD and Muon columns, and the Adam / sign column at ε̃ > 0;
      - P450.md §5's "(MB)" bullet.
  - **Non-PL programs: PROVED under (RS_lim)** on each hidden matrix W₀. Non-PL means:
    - relu anywhere, under any optimizer. This includes relu gates (ReGLU), because relu′, a step, enters the
      backward pass. For relu under SGD this matches the rank-stability hypothesis of the given §3.1(b).
    - Lion;
    - sign / Adam in the ε̃_n → 0 regime of some tensor (H_ε);
    - any other non-PL step.
  - Where (RS_lim) is needed, it is checked on two query families:
    - Forward family: activations x_u^{(l)} for every input and step.
    - Backward family: backward vectors dh_u^{(l)}.
    - Each family needs a limit Gram that is nonsingular after removing structural zeros (duplicate inputs, zero-init
      tensors, frozen layers, relu-homogeneous rescalings).
    - Vanishing χ̊_u and lower-order updates enter through Cor M.3.
- **T1c Thm 1 and Theorem 4 (C5(a), Lemma 1.3's polynomial quotient bound) and Thm 3.3 (PA with polynomial φ).**
  "(MB)" becomes "(SR)".
  - Fixed-t forms (ρ̄_k(t)): (RS_lim) on the program at that t.
  - Sequential forms (t_n ↓ 0): (RS_lim) on the quotient presentation (Cor M.3). Step quotients can become collinear
    at t → 0 (sign-type: δ^{(l)} → (l−1)δ*), so for k ≥ 3 the check runs on the successive differences (jet
    presentation). This is a stated hypothesis there.
- **T1b scope paragraph.** "Polynomial growth needs (MB), OPEN" becomes "needs (SR) (Theorem C′); PL programs free".
- **Engine (P450.md §5).** Replace "state (MB) for gates / GLU / polynomial φ / SGD-trained gains" by:
  - state (RS_lim) per two-sided hidden matrix (forward and backward query families, rescaled pieces, structural
    zeros), per tensor, only when the program has a non-PL kernel: relu′ (any relu), Lion, or Adam / sign with
    ε̃_n → 0;
  - all-PL programs (Adam / sign at ε̃ ∈ (0, ∞], SGD / Muon with φ and φ′ PL) need no moment assumption;
  - never assume (MB) for kernels whose support fraction vanishes with n (Prop R).

## Summary

1. (MB) for 𝒦-programs: REFUTED (Prop R: continuous Tier-1 kernel, or bounded sign kernel at an atomless argument;
   q-th moment → ∞ for q > 2/(1−β), so for every q > 2 some program fails). The blow-up is asymptotic: ~n^{1/12}/t at
   q = 4 in the feedback variant.
2. Polynomial-growth Master Theorem without (MB): REFUTED (growth-4 Moment → ∞, limit 3); Tier 1 is sharp.
3. Prop T (moment transfer through W: Gaussian + bounded multiples of normalised opposite-side residuals): PROVED.
4. Theorem M ((MB) for Borel kernels of polynomial growth, no continuity, under (SR)): PROVED. Unconditional with one
   orientation per matrix (Cor M.1). (RS) ⇒ (SR) (Cor M.2). Invariant under scalar rescaling of queries (Cor M.3).
5. Theorem C′ (T1a Thm C at polynomial growth under (NA_𝒦) + (SR) / (RS_lim)): PROVED. PL programs need nothing (given).
6. (SR): not necessary, but cannot be dropped (Prop R violates only it).
7. Unified criterion for degenerate residuals with non-PL consumers of bounded-density arguments: OPEN (quantitative
   NA + clipping/conditioning merge).
8. Lean: L11 as stated is false; replaced by L11a–e (orthonormal conditioning, transfer, induction, RS ⇒ SR,
   one-orientation).
9. Cells marked (MB), where only that mark changes:
   - All-PL programs (SGD / Muon with φ and φ′ PL; Adam / sign at ε̃ ∈ (0, ∞]): PROVED; the mark was never needed.
   - relu′ (any relu, incl. ReGLU), Lion, Adam / sign at ε̃ → 0: PROVED under (RS_lim).
   - Small-η sequential forms: (RS_lim) on the jet presentation.
10. Whether any training program violates (SR): OPEN; Prop R needs a threshold sent to the tail.

## Changes after referee

- **S1 (accepted).**
  - The ratio claim is corrected: within 7 % for CE2 (0.943 / 1.068) and 0.2 % for CE1 when n ≥ 10⁴; within 1 % for
    n ≥ 10⁶.
  - The tables are labelled pre-asymptotic: ns_n² = 0.78 at n = 10³, and the Laplace form of μ₆ is still off by about
    3.4× at n = 10⁷.
- **S2 (accepted).** The heuristic Lipschitz bound now includes the ⟨v, ψ(u′, 0)⟩ term: |A_n| ≤ L‖W‖²_op s_n + O_P(n^{−½}).
  I also show that this term is harmless in g directly. No verdict changes.
- **S3 (accepted).** Adam / sign at fixed relative ε̃ ∈ (0, ∞] are PL and need nothing. (RS_lim) is restricted to relu′,
  Lion, and Adam / sign at ε̃ → 0, per tensor. Verdict 7, §7, the engine bullet and summary item 9 are updated.
- **S4 (accepted).**
  - The all-PL scope is stated: φ and the backward-pass derivative are both PL.
  - Relu anywhere, ReGLU included, is outside the PL class.
  - The synthesis rows overstated by round 1 are listed for editing.
- **S5 (accepted).**
  - The legitimacy argument for (vi) is spelled out: an n-independent, jointly continuous kernel; a scalar converging
    to c̊ = 0; (K2) without a modulus.
  - The uniform conditional argument is spelled out on {|t² − ½log n| ≤ K}.
  - The rate is given (~n^{1/12}/t at q = 4), with the referee's leading term and medians.
  - The refutation is marked asymptotic and invisible at practical n for q = 4.
  - Verdict 1 notes that fixed thresholds without feedback do not fail.
- **S6 (accepted).** Lean names fixed: `TensorEngine.Programs.gsDir` (`GS.lean`); `GSRegress`, `RegressionForm` and
  `BasisEvent` are files.
- **S7 (accepted).** The (K1)-necessity citation is marked as not re-refereed in round 1, with the core fact checked by
  this referee.
- **S8 (accepted).** The right Gram–Schmidt directions are renamed e_s ∈ E; q now denotes only moment exponents.
- **S9 (accepted).** "PROVED under (RS_lim)" replaces only the (MB) mark; each cell's other hypotheses stay.
- **S10 (accepted).** Lemma GC is called the standard adaptive conditioning lemma. Its proof here is self-contained,
  and the literature attribution is flagged as from memory and unchecked.
