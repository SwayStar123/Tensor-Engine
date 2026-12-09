# Referee report: P450 round 2, E (the open parts of T2)

Answer: `P450/round2/E_symmetry.md`. My scripts and raw outputs are in `P450/scripts/round2/ref_e/`: `d2_check.py`,
`tanh_f3.py`, `tanh_f3b.py`, `progG_check.py`, `c6_mean.py`, `q3_check.py`, each with a `.out` file.

**Reruns.** I reran all four author scripts (`cxd.py`, `d2_tanh.py`, `progG.py`, `ce1_open.py` in both modes). Every
printed number reproduces exactly (same seeds).

## Summary of findings

- **MUST-FIX (2).**
  - **M1.** Theorem W-copies has a hidden hypothesis: no weight reuse along a chain.
  - **M2.** Prop Q3.2 is labelled PROVED for programs trained by SGD, but the trained part is only asserted.
- **SHOULD-FIX (12).**
  - **D2:** the liveness caveat; the finite-n claim can be made stronger and simpler; "generically" overclaims; the
    "conjecture holds after a change of representation" framing.
  - **D1:** the sum is not written as ⟨a, b⟩.
  - **C8:** Ψ must be allowed to depend on the regime label.
  - **C2 supports:** the listed supports for v₁ and u are incomplete.
  - **Thm Q3.1:** D^β must be read over words.
  - **Q3 citations:** Bianconi is cited from memory without an "unchecked" flag; "does not reduce" overclaims; the
    arccos → sin step and the use of the parameter π are not spelled out.
  - **Q3 all-k:** (ii) is vacuous, and the growth rate is p^k, not (p − 1)^k.
- **The main verdict, Item 1 REFUTED by D2, stands.**

---

## Item 1: D2, D1, Theorem W-copies, Prop W-scale, Lemmas F and G

### OK: D2 is a genuine limit-only (Stein) zero, not a finite-n identity

**Setting.** S = ⟨a, b⟩, with a = Wh, b = Wφ(h) − (Wh)⊙φ′(h), h = Uξ (coordinates iid N(0, s²)) and W iid
N(0, σ_W²/n).

**Limit.**
- W is used forward only, on two first-layer vectors h and φ(h).
- So (Z^{Wφ(h)}, Z^{Wh}) = (g, g′) is a fresh Ẑ pair. It is independent of Z^h, and there is no Ż term.
- Its covariance is σ_W²[[Eφ², E hφ], [E hφ, s²]].
- φ′(h) is a first-layer coordinatewise function of Z^h. Hence:
  - E[(Z^{Wh})²φ′(Z^h)] = σ_W² s² E φ′(h);
  - E[Z^{Wh}Z^{Wφ(h)}] = σ_W² E[hφ(h)] = σ_W² s² E φ′(h), by Stein's identity.
- The limit numerator is therefore 0 for every κ, as claimed.

**Finite n.** Conditioning on h, E[(Wh)_i(Wφ)_i | h] = σ_W² n⁻¹⟨h, φ⟩ and E[(Wh)_i² | h] = σ_W² n⁻¹|h|², so

  E[S | h] = σ_W² n D_n(h), with D_n(h) = n⁻¹⟨h, φ(h)⟩ − (n⁻¹|h|²)(n⁻¹Σφ′(h_i)).

Gaussian integration by parts on iid coordinates then gives E D_n = (s²Eφ′ − E[h²φ′])/n = −s⁴E[φ‴]/n. Hence

  **E[S] = −σ_W² s⁴ E[φ‴(sZ)] at every n.**

Monte Carlo for φ = x³, s = 1.1, σ_W = 0.9, predicted −7.1155 (`d2_check.out`):

| n | E[S] | E[S − σ_W² n D_n] |
|---|---|---|
| 10 | −7.119 ± 0.086 | −0.11 ± 0.08 |
| 40 | −6.92 ± 0.32 | +0.11 ± 0.27 |

- So the zero is **not** an exact finite-n algebraic identity. It is a limit-only Stein zero: the bias is O(1),
  against O(√n) fluctuations of S and O(n) scale of the numerator.
- Coincidentally, this mean equals the author's radial moment E[H R²] = −σ_W²s⁴E[φ‴]. I re-derived that moment
  analytically: E[H h²]/s² = −σ_W²s⁴Eφ‴, and the (g, g′)-radial part is 4·E[g g′ − g′²φ′] = 0.

**Legitimacy.**
- b is a NETSOR program vector (MatMul, coordinatewise φ and φ′, product, difference), so S is a sum in the problem's
  sense (§2, ρ_k = S/(n·rms·rms)).
- S ≠ 0 a.s.
- The trained lift (a feeds a trained V, ΔV_k = u_k aᵀ/n under SGD/Muon with B = 1, b read by a probe) is the CX3 lift
  of T2. It carries T2's hypothesis (P), a probe head outside the loss, and the same caveat on engine relevance.
- C2 is silent. The supports are a, b ⊂ {e_W + e_U}; φ′(h) is even, so its support is {0}.
- D2 refutes exactly the T2 §7 target: "ρ̄ ≡ 0 on open 𝒞, no normaliser, free inputs ⟹ C2 fires".
- Conceptually, D2 realises at depth 2, without a normaliser, the κ-dependent-integrand obstruction that T2 already
  flagged as (W2)'s necessity example: after W is integrated out, the first-layer integrand hφ(h) − s²φ′(h) carries the
  moment s².

**Not explained by symmetry.**

| Quantity | Value | Source |
|---|---|---|
| E[H³], φ = x³ | −3240 s¹²σ_W⁶ | second exact Isserlis route (`d2_check.py`) |
| E[H R²], φ = x³ | −6 s⁴σ_W² | same |
| E[H³], tanh, s = 0.5 / 1 / 2 | 0.00190 / 0.15121 / −23.71788 | closed-form E[H³ \| h] plus adaptive quadrature (`tanh_f3b.out`) |
| E[H R²], tanh, s = 0.5 / 1 / 2 | 0.0624 / 0.3636 / 1.2280 | quadrature, confirmed by Monte Carlo with 4·10⁶ samples |

- For tanh, an independent Monte Carlo gave E[H³] = −23.64 ± 0.31 at s = 2.
- A 120-node Gauss–Hermite rule gave −23.60 at s = 2; that rule is the less accurate route here.

The single-map exclusion (E[H³] ≠ 0) and the fixed-κ linear-group exclusion (radial moment ≠ 0) are correct.

### SHOULD-FIX S1 (D2 liveness, §1.1 "Both factors are live", verdict "for every φ")

- E(Z^b)²/σ_W² = Eφ² − 2s²(Eφ′)² + s²E[φ′²]. This is a sum of two nonnegative terms, (Eφ² − (E hφ)²/s²) and
  s²Var φ′.
- It vanishes iff φ(x) = cx, in which case b ≡ 0. Checked: 0 for φ = 1.7x.
- **Fix.** State "φ not of the form cx". Note also that for even φ the zero is a C2 zero (the U-flip negates H), so the
  "not explained" claim needs non-even φ with E φ‴ ≠ 0. That is satisfied by x³ and tanh.

### SHOULD-FIX S2 (D2 finite-n claim: correct, but much weaker than what is true)

- The G_max computation is right. Averaging over entry signs and positions of W gives c n² D_n(h) with c = ‖W‖_F²/n².
  The subgroup/coset argument is right.
- I also checked that Haar averaging over W ↦ O₁WO₂ gives ‖W‖_F²·D_n(h): Monte Carlo 0.645 ± 0.011 against 0.636 at
  n = 30, tanh.
- But E[S] = −σ_W²s⁴Eφ‴ ≠ 0 excludes **every** group of law-preserving maps of the init randomness at every n and
  every d: finite or compact, linear or not, W's Haar O(n)×O(n) included, since E[avg_G S] = E[S]. It also excludes
  every single law-preserving τ with S∘τ = −S.
- **Fix.** Replace the scalar-input, signed-permutation statement with this one-line argument (condition: E[φ‴(sZ)] ≠ 0).
  The §1.3 "Still OPEN" question on O(n)×O(n) exactness is then answered negatively; F-√n remains a separate question.

### SHOULD-FIX S3 (§1.1 last paragraph)

"Deeper layers produce them generically" is unsupported: D2 is a constructed cancellation. Say "can produce".

### SHOULD-FIX S4 (D1, §1.2)

- The sum is given only through its integrand H = g²y² − g′²x². State the pairing, e.g. a = (Wx)⊙y − (Wy)⊙x and
  b = (Wx)⊙y + (Wy)⊙x, and its liveness.
- The numbers check: E[F] = 0, E[F³] = −132840, E[F R²] = −6 (independent sympy).
- The finite group check holds at n = 5: column flips give a nonzero average (−5.84), and adding W ↦ Wᵀ gives
  3.6·10⁻¹⁵.
- So D1 is a finite-n entry-symmetry zero with no limit-group explanation. That conclusion is OK.

### MUST-FIX M1 (Theorem W-copies: hidden hypothesis, weight reuse)

- The copy-expansion induction "takes a matrix W that no other matrix reads through". Step 1 then claims that g_W,
  given the rest, is N(0, σ_W²Γ) with deterministic Γ, independent of the rest.
- (H2) ("each deeper matrix … used forward only") does not exclude W being applied to a vector that depends on W's own
  outputs (a weight-tied chain, e.g. W φ(Wh)). W "reads through" itself, which the wording permits.
- Step 1 then fails: the coefficients c(rest) and the inputs x_j depend on g_W, so the Isserlis step conditions on part
  of g_W itself.
- The statement is very likely still true, via an induction over Gaussians in topological order: all of W's outputs
  are jointly Gaussian with a deterministic Γ whose later entries are expectations over earlier outputs.
- **Fix.** Either add to (H2) "no matrix is applied to a vector depending on its own outputs", or redo the induction
  over vectors.
- **Verdict as written:** PROVED only for reuse-free programs.

The rest of Theorem W-copies is correct:
- copy expansion for reuse-free programs;
- Σ-coefficient extraction. This needs a product neighbourhood in (σ, Σ), which follows from (H1) and the σ_W being
  separate coordinates;
- invariance of the joint density;
- fibres of T = ZZᵀ equal right O(m+1)-orbits (AAᵀ = BBᵀ ⟹ B = AO);
- Laplace uniqueness on the PSD cone. This is the completeness of the Wishart-type sufficient statistic.

On the D2 decomposition:
- I checked the coboundary decomposition of H̃: −L(h₁φ(h₀)) + (h₁φ(h₁) − h₀φ(h₀)) = h₁φ(h₁) − h₁²φ′(h₀).
- For monomials φ = x^k it reduces to avg sin^{k+1} = avg cos^{k+1}, using avg sin²cos^{k−1} = avg cos^{k+1}/k.
- The rotation averages printed by the author's `d2_tanh.py` (|avg| ≤ 4·10⁻¹⁵) reproduce.

### SHOULD-FIX S5 (§1.3 framing)

- "The conjecture holds after the correct change of representation" conflicts with T2 §0: the integrand must be
  canonical, and maps act on the program's own limit Gaussians.
- Theorem W-copies holds for **any** copy representation, even F(z₀) alone, because it is completeness of T = ZZᵀ.
  The "symmetry" is the conditional expectation onto a complete sufficient statistic.
- It is a correct and useful decision criterion, which is computable for polynomial H̃. But in T2's reading it is a
  replacement for the conjecture, not a rescue of it. Reword accordingly.

### OK

- **Prop W-scale.** The polar substitution and the B-variate Laplace transform in u_b = ρ_b² are correct.
- **Lemma G.** The G-average is the orthogonal projection onto L²_G (G preserves P₀), and the ℓ_P are G-invariant.
- **Lemma F.** Trivially correct. The L¹ condition is met for every use in the answer.
- **(H1) necessity example (path a–b–c).** This is T2 post-synthesis material, but I verified it: the reflection
  z_a ↦ −z_a, z_b ↦ z_b − 2(Σ_ab/Σ_aa)z_a preserves the law when Σ_ac = 0, and it negates z_az_c.

---

## Item 2: Program G, C6, C8

### OK: the re-derivation of the T1c claims

- A = 3/√(2π) = 1.1968268 and B = P(x > 0)E u = 1/(4√π) = 0.1410474 (mpmath).
- The roots of χ̄₁ are 0.7663328 (s₁ = −1), and 0.93958383 and 7.5456975 (s₁ = +1).
- On I, sign χ̄₁ = −s₁, so s₂ → −s₁ and α₂ = −t(s₁ + s₂) = 0 w.p. → 1.
- c₂ = t sign R₀ − tσ₁ sign R₁ exactly, since sign is multiplicative.
- The decomposition S/n = α₂n⁻¹⟨u, u − ū⟩ + tT₀ − tσ₁T₁ is an exact finite-n identity. In my run with a genuine n×n
  W (not the in-law shortcut), its error was ≤ 2·10⁻¹⁷.
- Liveness checks out: rms(c₂)² → 2t²P(−t < R₀ < 0) > 0 for s₁ = −1.
- My independent simulation (`progG_check.out`, t = 0.8, 0.85, 0.93, n = 2000 and 8000, 5 seeds):
  - s₂ = −s₁ and α₂ = 0 in every run except one at t = 0.93, n = 2000, which is 0.01 from the root 0.9396. That run is a
    finite-n regime error that disappears at n = 8000.
  - √n|ρ₃| ≤ 1.35.
  - At t = 0.6 (outside I), α₂/t ∈ {0, 2} with ρ₃ ≈ 0.38–0.40 on the second branch, as T1c says.
- The author's in-law shortcut u = relu(|x|n^{−½}·N) is exact in law given x. Their numbers reproduce.
- **Verdict:** "the T1c claim is correct" is PROVED, by an elementary argument.

### OK, with a simplification: C6 is sound

- With a W-free and r row-local, the rows of W are iid given 𝒢. So the r_i are conditionally iid, E[r − r̄1 | 𝒢] = 0,
  and E[S | 𝒢] = 0. The Lemma F route is correct.
- A shorter and stronger proof: n⁻¹⟨a, r − μ1⟩ has conditional mean 0 and conditional variance
  n⁻²Σa_i²Var(r_i | 𝒢) = O_P(1/n), and the r̄ − μ term is handled the same way. So S/n → 0 in probability without the
  TP master theorem. This also covers 𝒢-measurable a that carry CLT-scale scalars (random limits), where Lemma F's
  deterministic limit is not available.
- Monte Carlo of E[T₁ | U, R₀] over fresh W: `c6_mean.out` gives +2.0·10⁻⁴ ± 2.0·10⁻⁴ and +0.4·10⁻⁴ ± 1.9·10⁻⁴ (two fixed (U, R₀), 4000 draws each; the run hit its 600 s limit after two of four trials). An earlier
  300-draw run gave 1.1·10⁻³ ± 4·10⁻⁴; see the note at the end.
- Minor: the author's "√n|perm-avg T1|" column averages over 200 random permutations. It is pure Monte Carlo noise
  (≈ sd(√nT₁)/√200 ≈ 0.04), not a check of exactness. The exact identity is the one-line algebra anyway.

### SHOULD-FIX S6 (C2 supports listed in §2.2)

- x = relu(Uξ) carries {0, e_U}, so v₁ = sign(R₀ + t1[x > 0]) has support span{e_R, e_U}, and u − ū has support
  span{e_W, e_U}.
- The conclusion holds (the supports meet at 0, so C2 is silent), but the listed supports omit e_U.

### SHOULD-FIX S7 (C8 statement)

- In Program G, s₁ = sign(χ₀⟨R₀, u⟩/n) has an argument that tends to 0 (CLT scale). So it cannot be one of the A_n^i,
  which need Ā^i_e ≠ 0.
- α₂ = −t(s₁ + s₂) is Ψ(e, sign A²) with e = s₁ the regime label.
- **Fix.** State C8 with Ψ_e depending on the regime and with A_n^i − Ā^i_{e_n} → 0 in probability (e_n the random
  regime). The proof is unchanged: a union bound over finitely many regimes.
- The tight-coefficient rule is trivially correct.
- "Fully explained by C2 + C6 + C8 + tight coefficients" is fine, with the caveat that C8's data are the regime limits
  themselves: it certifies a computation, not a symmetry.

---

## Item 3: Q3 for the fixed primitives

### SHOULD-FIX S8 (Thm Q3.1)

- The D_j = ∂_{κ_j} + ΣP_{j,i}∂_{y_i} need not commute as derivations of K[κ, y]. They commute only on the graph
  y = f(κ).
- So D^β must range over **words** of length ≤ ℓ. With words, steps 1–4 are correct: stabilisation propagates, and
  vanishing of all generators at (κ₀, f(κ₀)) gives vanishing of all Taylor coefficients, hence N ≡ 0 on connected D.
- The unconditional case f(κ₀) ∈ ℚ̄(π^{½}) is correct, because π^{½} is transcendental and the field is computable.

### MUST-FIX M2 (Prop Q3.2: PROVED for SGD-trained programs exceeds the proof)

- **The frozen part** (degree reduction by Gaussian IBP with face terms, conditioning at faces, Plackett closure) is a
  compressed but essentially correct argument. Two things should be written out:
  - ∂_{Σ_aa} acting on a face term produces a δ′ term. Handle it via ∂_{Σ_aa} = ½∂²_{μ_a}, and take the conditional
    face densities (2π)^{−½}v^{−½}e^{−m²/2v}, with m and v rational, as chain elements.
  - Show the closure terminates (|B| strictly increases).
- **The trained (SGD) part** rests on two assertions:
  - (a) "Given 3.1(a)/(b) … every limit scalar is E[F(Ĝ)] with F piecewise polynomial on cells of affine forms";
  - (b) "Ż terms are face integrals of the same kind (population-regression form)".
  Neither is argued.
- The class condition "no step is applied to a product of two Gaussian-dependent factors" is, read literally, violated
  at step 2 of relu-SGD: h₁ = h₀ + c·1[h₀ > 0]·g contains the product 1[h₀ > 0]·g, and 1[h₁ > 0] is then applied to
  it. Yet that case is piecewise affine and should be in the class.
- **Fix.** Either prove (a) and (b) and restate the condition as "every step argument is piecewise affine in the base
  Gaussians on the current cells", or restrict PROVED to frozen programs and mark the SGD extension as a sketch.
- **Corrected verdict:** PROVED for frozen polyhedral programs (with the two expansions above). For SGD it is a sketch.
  Cor Q3.3 inherits this split.

### OK, kept flagged: Cor Q3.3

- I checked the formulas numerically (`q3_check.out`):
  - the arc-cosine kernel (√(1−ρ²) + (π − arccos ρ)ρ)/(2π) at ρ = −0.7, 0.2, 0.9, to 8 digits against quadrature;
  - the trivariate centred orthant formula 1/8 + Σarcsin/(4π): 0.140327 against scipy's 0.140328.
- The definability of N in (ℝ, sin|[0,4]) is correct: π is the zero of sin in [3, 4], and arcsin inverts sin on
  [−π/2, π/2] using oddness. exp is not even needed.
- The decidability of Th(ℝ, exp, sin|[0,n]) under Schanuel is cited and **unchecked**. I could not verify the
  attribution (a Macintyre–Wilkie extension). It must stay flagged.
- The verdict table's "(cited, §3.3)" should read "(cited, unchecked; conditional on Schanuel)".

### SHOULD-FIX S9 (non-reduction to ℝ_exp, §3.3)

1. Bianconi (JSL 62, 1997: no restriction of sin to an open interval is definable in ℝ_exp) is a literature claim from
   memory. It is labelled "PROVED, citing", not "unchecked". My recollection agrees with the statement, but flag it as
   unchecked.
2. **Precision.** The kernel contains arccos, not arcsin. The argument needs:
   - definability with real parameters (π);
   - arccos ρ = π − (2πk(ρ) − √(1−ρ²))/ρ on I ∌ 0, so k|_I definable ⟹ arccos|_I definable;
   - its inverse is cos|_J, and sin|_J = √(1 − cos²) on J ⊂ (0, π) — a restriction of sin to an open interval,
     contradicting Bianconi.
   For the question asked: arccos on [−1, 1] **is** definable in ℝ_an (via restricted arctan and the parameter π), hence
   in ℝ_an,exp, but its restriction to any open interval is not ℝ_exp-definable, given Bianconi. So the precise
   statement is "the limit scalars are ℝ_an-definable but not ℝ_exp-definable".
3. "The question does not reduce to Th(ℝ_exp)" overclaims. Non-definability shows only that the direct definitional
   reduction (and hence Macintyre–Wilkie for ℝ_exp) does not apply. It does not exclude other reductions; Thm Q3.1
   itself reduces the question to constant tests. Use the author's own bullet wording ("Macintyre–Wilkie for ℝ_exp alone
   does not apply") in the table.

### OK: the OPEN items (a)–(c)

They are stated as "not known", which is appropriate.

---

## Item 4: CE1 off the subvariety

### OK, PROVED as a corollary of CE1

- x_q = U₀ξ₀ + U₁(ζ_q − ζ̄) has iid Gaussian coordinates with covariance **exactly** C, with
  C_qr = σ₀²|ξ₀|²/d₀ + σ₁²⟨ζ_q − ζ̄, ζ_r − ζ̄⟩/d₁ and C1 = (Pσ₀²|ξ₀|²/d₀)1 identically.
- So at every n the program equals in law CE1's frozen-input program with Gram C, which is realisable by
  ξ̃_q = (ξ₀, ζ_q − ζ̄) in dimension d₀ + d₁. CE1 (a given) then applies.
- The content is that the data constraint is moved into the graph (exact position centring). The author says so.

The sharpness claim also checks:
- from P1 with uniform P, h = (Σc₀ₚ/P)C1, so dS̄⁽²⁾(p, q) = −3ηc₁ₚ(h_q − h̄)/P;
- this is zero iff C1 ∈ ℝ1, given Σc₀ₚ ≠ 0 and c₁ₚ ≠ 0.

The finite-n table reproduces exactly:
- With W_Q zero-init, τ is exact at k = 1 (all zeros). I confirmed the mechanism: the scores are 0, h₀ = W_Vx̄ is
  τ-invariant, and V₀ − h₀ is τ-odd.
- The k ≥ 2 decay rate "≈ n^{−0.7}" is a rough fit over 3 widths and 8 seeds; the local exponents are 0.3 and 1.1.
  Call it "decays".
- The nonzero-W_Q failure of F-√n is a numerical observation and is stated as one. OK.

---

## Item 5: Q3 for all k

### OK: verdict OPEN

The co-r.e. claim (i) and the obstruction narrative are correct. The obstruction is that each Wᵀ use adds a Ẑ^{Wᵀ·}
that is independent of the Ẑ^{W·} family and generically new.

### SHOULD-FIX S10 (claim (ii) is vacuous)

- For any sequence, K exists trivially: take the first k with N_k ≢ 0, or any K if there is none. "Decidability ⟺ K
  computable from the graph" is a restatement.
- The Hilbert-basis argument adds nothing. Drop it, or replace it with a statement whose K is bounded in terms of graph
  data.

### SHOULD-FIX S11 (degree growth)

- In a two-layer net with a trained first layer, the degrees obey d_h′ = d_v + (p − 1)d_h and d_v′ = p·d_h, with
  p = deg φ. The leading eigenvalue is p, not p − 1.
- For p = 3 the degrees are 1, 3, 9, 27, … So the growth is p^k, matching T2 §4a, not (deg φ − 1)^k. This does not
  affect the conclusion.

### OK

Engine consequences are consistent with the corrected verdicts.

---

## Corrected verdicts

| Item | Author | Corrected |
|---|---|---|
| 1. Conjecture beyond layer 1, no normaliser | REFUTED (D2) | **REFUTED**, confirmed. Requires nonlinear φ ≠ cx. Not explained for x³ and tanh; even φ is a C2 zero. D2 is a limit-only Stein zero: E[S] = −σ_W²s⁴E[φ‴] ≠ 0 at every n, which excludes every exact finite-n group explanation (strengthens the author's finite-group claim). |
| 1. Theorem W-copies | PROVED | **PROVED for weight-reuse-free deeper layers** (add to (H2), or redo the induction over vectors). It is a completeness criterion, not a rescue of the conjecture. |
| 1. Prop W-scale, Lemmas F and G | PROVED | **PROVED.** |
| 1. D1 | finite-group zero, no limit group | **Confirmed.** State the pairing a, b. |
| 2. T1c Program G re-check | holds | **PROVED** (elementary; numerics reproduced with a genuine W). |
| 2. C6 | PROVED sound | **PROVED sound.** A simpler conditional-variance proof also covers random limits. |
| 2. C8 + tight-coefficient rule | PROVED sound | **PROVED sound** once Ψ may depend on the regime label. |
| 2. Program G explained by C2 + C6 + C8, not by C1–C6 | as stated | **Accepted.** C8 certifies a computation, not a symmetry. |
| 3. Thm Q3.1 | PROVED | **PROVED**, with D^β read over words. |
| 3. Prop Q3.2 | PROVED (incl. SGD) | **PROVED for frozen polyhedral programs** (expand the closure step); **sketch for SGD-trained programs** (Ż face-integral form and the piecewise-affine step condition are asserted). |
| 3. Cor Q3.3 | decidable assuming Schanuel (cited) | **Conditional on Schanuel AND on an unchecked citation**; the SGD scope is inherited from Q3.2. |
| 3. Non-reduction to ℝ_exp | PROVED (Bianconi) | **PROVED modulo Bianconi (unchecked, from memory)**, restated as "limit scalars are ℝ_an- but not ℝ_exp-definable; Macintyre–Wilkie for ℝ_exp does not apply directly". "Does not reduce" withdrawn. |
| 3. Overall | OPEN | **OPEN.** |
| 4. CE1 off the subvariety | PROVED | **PROVED** (corollary of CE1 via exact equality in law); finite-n numerics reproduced. |
| 5. Q3 all k | OPEN | **OPEN.** (ii) is vacuous; the growth is p^k. |

Note on `c6_mean.out`: the first 300-draw estimate in `progG_check.out` (1.1·10⁻³ ± 4·10⁻⁴) was a 2.7σ fluctuation. The
two 4000-draw runs in `c6_mean.out` are consistent with 0, as the exact argument requires.
