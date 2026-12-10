# R1 — adversarial referee of round 2 (A1, A2, B1, B2, L, E1, E2, E3)

Read-only. Nothing run, nothing fetched (no web access used; CM11 / Siciak statements are judged from L's quotes, not re-read).
Verdict scale: CORRECT / CORRECT WITH GAPS (must-fix listed) / WRONG. "Scope" = true as a theorem, overclaimed as a statement about the engine.

## 0. Cross-file findings (read first)

X1. **The SwiGLU θ1 theorems are true only for one gate read at a time and, for the engine, only when the sequence length is 1.**
 A1 Thm G and A2 Thm 1 / Cor 4 prove E[g T Φ(V)] for ONE gate argument V built from a hidden pair (b, ζ). The engine's scalars at θ1 that
 matter (Gram moments E[Φ1(V_u)Φ2(V_{u'})], covariances of Ẑ^{W_d h_u}, Ẑ^{W_d h_{u'}}) are JOINT in two reads (two batch examples or two
 positions share the hidden pair of the training example). A transformer with P ≥ 2 positions has every position in the "batch" U of the gate
 update, with tilt γ ≠ 0 (d = pζ + γ S(a) b is generic: W_d is multiplied forward before it is multiplied backward). So the real release
 program is the B ≥ 2 case with tilt and joint reads: A1 G3 / A2 §4.2, i.e. (CS)+(G-Γ) in A1 (fails for Gram-type K(c)=⟨x_r,x_u⟩ in every
 block after the first; A1 itself says so) and OPEN in A2. A2's "SwiGLU-1: B = 1, any read point PROVED" and "all limit scalars at θ1 are
 real-analytic" (Cor 4) is therefore an overclaim: "any read point" is per integral with one nonpolynomial argument. A1 is honest about
 joint reads (G4, E-G4); A2 is not. Both must add: "sequence length P = 1 (no attention mixing) or (CS)+(G-Γ)".
X2. A1 Thm G (ii) and A2 Cor 4 route the same fact two ways (A1: Thm A* with complexified V-block; A2: a' as carrier, w(y)=a' c-free, then Thm 1).
 A2's route is simpler and avoids the E exp-tail question; both are fine. Both leave π ≡ 0, A ≢ 1 uncovered (correctly flagged by A1 §3.3).
X3. A1 G2 ("column scaling needed") vs A2 Thm 3 ("no proportionality needed") are NOT contradictory: A2's Thm 3 is a single read u (one scalar quadratic
 form); A1's (CS) is for jointly read arguments. A2 must say "single read"; its table row "any batch, any read point" reads as stronger than it is.
X4. B1's headline "a B = 1 MLP under AdamW on every parameter is typed at k = 2" contradicts B1's own f4 (weight decay on a φ-fed input layer OPEN, and
 AdamW's decoupled decay is applied to U) and f2 (SiLU/GELU OPEN). It is true at most for tanh/sigmoid/softplus (+ relu via T1c Thm 3.3 under GNA) with
 NO decay on U (and b), which is not AdamW. The composition of T1 + e2 + f1 + b1 was not re-run line by line (B1 §5(5)).
X5. E1's calculus (CD+RW) rejects B1's proved cells (top matrix with c-dependent χ ratios; Adam on the readout): E1 §5.2 step 9 and §8 say "RW rejects,
 OPEN"; B1 proves them (T1, e1) with a rule outside E1's calculus (Lemma Q + degree-0 homogeneity + per-slot relative scalars; rotation for ROT). The checker
 specified in E1 §7 would reject cells that are proved. Add Rule K0/Q (and ROT) to E1 or restate E1's "OPEN" as "not derivable by CD+RW".
X6. B2's softmax/CE claim (§2.3 item 5, Cor 1.1(5)) needs the logits to be TP scalars, i.e. d_head ∝ n with 1/n attention scaling. With a fixed head
 dimension and growing head count (the heads axis of the framework) logits are finite-dimensional random variables and softmax is a nonpolynomial map
 of a non-hidden coordinate. B2 notes "not 1/√d" but not "not fixed d_head". Must be a stated hypothesis.
X7. The two O2 attempts agree on r0 = 0 (A1 E-G3: identity gate, cos; A2 Ex 1: ReGLU gate, cos) and on α0 = 0 (A2 Ex 2). Consistent. Both counterexamples
 use a non-primitive bounded oscillatory Φ; neither is an engine program. Everything labelled REFUTED in this area is "refuted for Borel Φ", not for SiLU/relu.

---

## 1. A1_o2_exact.md

### Verdicts
| Claim | Verdict |
|---|---|
| Thm Q (congruence lemma) | CORRECT |
| Thm G(i) (θ1, SGD, B = 1, own read, polynomial weights) | CORRECT as a theorem about the stated model; scope gaps G-a..G-c below |
| Thm G(ii) (fresh noise, A(c) arbitrary) | CORRECT WITH GAPS (G-d) |
| Rule G, G2, G3 (as sufficient conditions; "iff" only for existence of the P) | CORRECT; necessity statements are statements about the rule, not about analyticity (stated so) |
| Lemma A♮ | CORRECT but vacuous (the hypothesis is the content; fine as a packaging lemma) |
| E-G3 (r = 0 non-analytic, identity gate, cos) | CORRECT |
| E-G4 (joint reads, non-constant ratio) | CORRECT as an instance of W5 E2 (checked the identification below); lacunary Φ is not an engine primitive |
| Prop N (SGD-trained RMSNorm gains: no product-growth shift of their own) | CORRECT WITH GAPS ("SETTLED" overclaims) |
| Prop Ad (Adam/sign/Lion at θ1) | CORRECT WITH GAPS |
| Prop L (variance-gamma computation) | CORRECT as a weight-free alternative (not needed) |

### Checks performed
- **Thm Q.** Σ(c)=P(c)P(c)ᵀ holomorphic; real part ≽ (3/4)ρ0, ‖Im‖ ≤ ρ0/4 ⇒ −tR ⪯ Im Σ ⪯ tR with t = 1/3 (checked); T3 Lemma 1.4 gives
 |N(u;0,Σ)| ≤ (5/4)^{q/2}N(u;0,(5/4)R); I checked d = 1 by hand: |N| = (2πR)^{-1/2}(1+τ²)^{-1/4}exp(−x²/(2R(1+τ²))) ≤ (1+t²)^{1/2}N(x;0,(1+t²)R). The envelope
 sup_c N(u;0,(5/4)R(c)) is integrable and c-uniform; the polynomial weight in u costs nothing; none of it depends on y except through the polynomial bound of
 Ψ. **Uniformity in y holds**: y enters Ψ only (the covariance is y-free). Good.
- **p1, p2.** Only p1² = λr/(λ0r0) and p2² = λr0/(λ0r) enter the covariance (holomorphic, no root); the principal root p1 appears only in the weights
 T(c; u1/p1, u2/p2), where 1/p1 is holomorphic since λr/(λ0r0) → 1. Both nonvanishing near c0 iff λ0 r0 ≠ 0. Algebra checked: λ0p1p2 = λ, λ0r0p1² = λr.
- **Hidden, structurally.** In a TP program non-polynomial maps act only on gate/ReLU pre-activations and on kernels; the stream, norms (deterministic RMS scalars),
 attention logits (scalars, X6), W_d inputs (matrix products), readout (moment) see h = S(a)b only through Gaussian-family covariances and Ż regressions, i.e.
 polynomially in b. δa = d⊙b⊙M(a), δb = d⊙S(a), b^(1) are polynomial in (b, ζ). The downstream Ż^{W_d h^(1)} = γ Z^{dx} puts downstream products into the
 STREAM, but the stream is only ever multiplied by matrices (fresh Gaussians) or normalised by scalars, so no downstream nonpolynomial argument reads (b,ζ).
 So "hidden" is structurally true for P = 1, B = 1 — but A1 never proves it; it is a hypothesis of Thm G ("hidden = occur only in the arguments below and
 polynomially elsewhere"). Must be proved as a lemma about the IR (G-a).
- **E-G3.** Recomputed: E[e^{iX}|a] = (A+Bra)^{-1/2}, A = 1+λ², B = 2iλ, |A+Bra| ≥ A; c_j = binom(−½,j)A^{-1/2}e^{-1/2}(−2λ/A)^jHe_j(1); He_j(1) oscillates with
 magnitude ~ (j/e)^{j/2}, so |c_j|^{1/j} → ∞ along a subsequence; G ∈ C^∞ by the stated domination. Correct. (The "order of an entire function" citation is from memory
 but unnecessary: Hermite asymptotics give the same.)
- **E-G4 ↔ W5 E2.** V_u = −κ0 bζ, V_r = −κ(c)bζ + N: with ψ, h even, Φ = ψ(V_u/κ0)h(V_r) = ψ(bζ)h(κ bζ − N) and N symmetric: this is W5's I(κ) = E[h(κW+N)ψ(W)]. OK.
- **Prop Ad.** The identity γp2/(p·p1) = r0 holds (r p2/p1 = r p1p2/p1² = r0, checked), so sign(δa) and sign(d) are c-free functions of the rescaled variables; bounded kernel shifts
 x/(x+ε̃) holomorphic when Re ε̃ > 0 — fine.

### Must-fix (A1)
1. §2 Thm G and Rule G: add the hypothesis list "sequence length P = 1 (one position per example) or (CS)+(G-Γ)" to every use of "SwiGLU at θ1" (headline, table row G1, §1 "Headline"). Say explicitly
 that in a P ≥ 2 transformer the gate batch is the position set, K_{ru}=⟨x̂_r,x̂_u⟩ is not column-scaled in blocks ≥ 2 (A1 §3.6), and tilt γ ≠ 0 is generic; hence the release SwiGLU transformer is covered by G3 only
 under (G-Γ), not by G1.
2. (G-a) Prove "hidden" as a lemma about the engine's SwiGLU subgraph (list every consumer of b, ζ, h, δa, δb at θ1: matrices, norms, attention logits [scalar], readout moment) or state it as an
 explicit assumption of the theorem. At present the table says PROVED while the hypothesis that makes it true for the engine is asserted.
3. (G-b) Thm G statement has T(c;b,ζ) with analytic coefficients only; the real weights (b^(1) = αb − ηκS(a)d, h^(1)) have coefficients S(a(y)) of polynomial growth in y. Theorem Q covers that (Ψ(c,y,u)), so just state T(c,y;b,ζ) with |coefficients| ≤ C(1+|y|)^k.
4. (G-c) Sector for Prop L needs 2θ_r < π/2 (not only θ_r+θ_λ < π/2) for Re(1+z̃²) ≥ 1; state it.
5. (G-d) Case (ii): the shift envelope M_V = sup|A−A0||a| uses that a has Gaussian tails under ρ̃; say "a is a chain coordinate (Cor A)". Also A(c) here is the Cholesky coefficient of a^(1) on a (an analytic scalar only on the good set): put it in the removal list.
6. Prop N: rename "SETTLED" to "PROVED at θ1 for B = 1, P = 1, pre-norm gains feeding only matrices". Step (3) (backward at θ1) and step (5) (W_q, W_k backward vectors) are asserted, not argued; B ≥ 2 and attention are not covered. At θ2 A1 itself says the §6.1 obstruction applies.
7. Prop Ad: "fails for Borel Φ without fresh noise" is a derivative heuristic, not a counterexample (ε(a)=sgn M(a) moving discontinuity); relabel "expected to fail", or give a Borel Φ. The strip-analytic claim needs Φ polynomially bounded on the strip |Im| ≤ τ0 (SiLU poles at iπ(2k+1): τ0 < π) — state it.
8. Lemma A♮: add "(vacuous packaging: all content is in the domination hypothesis)" or drop it from the table of PROVED results.

---

## 2. A2_o2_independent.md

### Verdicts
| Claim | Verdict |
|---|---|
| Thm 1 (hidden pair, 2 coefficients, any Borel Φ, polynomial weights, q = 2) | CORRECT |
| Thm 1′ (β0 = 0, bounded s) | CORRECT |
| Thm 2 (general (SC)) | CORRECT for weight P ≡ 1; **NOT PROVED with polynomial weights** (t-derivative step) |
| Thm 3 (no tilt, any batch, single read) | CORRECT WITH GAPS (sectoriality of the A-factor not shown; weights) |
| Product-of-sectorial-matrices lemma | CORRECT |
| Ex 1 (ReGLU, Φ = cos, β0 = 0) | CORRECT (sketch of the jump asymptotics is adequate) |
| Ex 2 (α0 = 0, |α|³) | CORRECT |
| Ex 3 (hiddenness necessary) | CORRECT WITH GAPS (analogy to W5 E2 for Y², coefficient growth not redone; model is not literally the gate) |
| Prop 5 (separately analytic ⇒ ≡ 0 or null zero set) | CORRECT; the example for "Z not closed" is WRONG |
| Cor 4 (SwiGLU θ1, B = 1, any read point) | OVERCLAIM (X1) |
| Gains "PROVED no O2" | CORRECT WITH GAPS (as A1 Prop N) |

### Checks performed
- **Thm 1.** Eigenvalues of [[2τ,1],[1,0]] are τ ± √(1+τ²), e+e− = −1; λ± = (αm/2)e±, τ = βs/α (m cancels) ✓. L1: for t ≥ 0 both τ and √(1+τ²) have args in the cone [0,ψ]; for t < 0 use 1/e+ = √(1+τ²) − τ ✓; so e+ stays in |arg| ≤ ϑ uniformly in s, m. L2 for k = 1: |f(y;λ)| = (2π|λ|y)^{-1/2}e^{−y Re(1/λ)/2} ≤ (cosθ)^{-1/2}f(y;|λ|/cosθ) ✓. The continuation is defined by the formula, equals the expectation on the real slice (odd Y-monomials vanish by symmetry for real c), holomorphic, polynomially bounded uniformly in y ✓ (note: weights (y/λ)^{i/2} are bounded in modulus by Y^i/cos-powers, no 1/m blow-up) ✓. O(c,y) bounded holomorphic by (iv) ✓. **The route is sound and genuinely different from A1's; the two agree on the hypothesis α0β0 ≠ 0.**
- **Thm 2 gap.** E[ΠξᵀR_kξ · Φ(w−ξᵀQξ)] via det(I−2ΣtR)^{-1/2}E Φ(w − ξ'ᵀQ_tξ'), Q_t = (I−2tR)^{-1/2}Q(I−2tR)^{-1/2}. Spec(Q_t) = spec(Q(I−2tR)^{-1}). For Q complex symmetric with spectrum in the sector, a multiplicative O(t) perturbation by a REAL matrix can move small eigenvalues by O(t‖Q‖), unrelated to their size; (SC) is not congruence-invariant (A1's Lemma S works because Q0 is real and the complex part is the covariance). No uniform-in-y statement is given or evident. A2 says "least checked": the claim "SC persists for small t" is unproved ⇒ Thm 2 and Thm 3 with weights are not proved for q > 2.
- **Thm 3.** Lemma: ABx = λx, u = Bx ⇒ λ = u*Au / u*B^{-1}u and u*B^{-1}u = conj(v*Bv) for v = B^{-1}u USES symmetry of B (checked: v*B̄v = conj(vᵀBv̄) = conj(v*Bv)) ⇒ |arg λ| ≤ 2θ ✓. Application: A = ¼ D_M K Σ_z K D_M with K COMPLEX diagonal (κ_uv(c)) and D_M real, possibly singular: y*(D_M K L)(D_M K L)ᵀy = (L̄ᵀK̄y')*(LᵀKy'), y' = D_M y: this is not (Lᵀ K y')*(LᵀKy'); it is close to it only because K, L are near real and invertible on the support of y' (|y'| ≤ C|LᵀKy'|). A2 states this in one sentence ("K and D_M commute and L is invertible on the outside"); the estimate is easy but it is the whole content of the sectoriality hypothesis and is not written.
- **Ex 1.** J(β) = ∫_0^∞ e^{iτ0a−a²/2}(A0+2iβτ0a)^{-1/2}da: radicand ∈ (−∞,0] iff β ∈ i·[A0/(2τ0a),∞); cut = i(0,∞); S = ½[J(β)+J̃(−β)] has a nonzero jump across +i(0,y0) (leading endpoint term e^{iτ0a*−a*²/2}Γ(½)(a*−iτ0)^{-1/2} ≠ 0, a* = A0/(2yτ0) → ∞) ⇒ not analytic at 0 ✓.
- **Ex 2.** H″(x) = x₊φ(x) ✓ even part |x|φ/2 ⇒ |α|³φ(0)E|W|³/12 ✓.
- **Prop 5.** Measurability (separately continuous ⇒ Baire class n−1) ✓; induction ✓ (same as L §3.4 and checked there).

### Must-fix (A2)
1. Thm 2 statement: restrict to weight P ≡ 1 (or q = 2 with the parity argument of Thm 1) or supply the t-stability lemma. Remove "(SC) is the whole content" from the table; with weights the content is (SC)+(SC persists under real congruence), the second part open. Thm 3 inherits this: state "scalar Φ, P ≡ 1".
2. Thm 3 and its table row: "single read u (one scalar quadratic form)". Add that the stage integrals with two reads (Gram moments, covariances of Ẑ^{W_d h_u}, Ẑ^{W_d h_{u'}}) are vector quadratic forms not covered, and that tilt γ = 0 never occurs for the gate (Ż^{W_d^T dx} = γ Z^h, γ ≠ 0 generically), so Thm 3 does not apply to the release gate at all.
3. Write the sectoriality of ¼D_M K Σ_z K D_M (complex K, singular D_M): half a page.
4. Cor 4 / §1 table / §4.1: replace "any read point" and "all limit scalars at θ1 are real-analytic on Ω" by "every stage integral with ONE nonpolynomial gate argument, B = 1, P = 1" (X1). Remove the sentence that each stage integral has exactly one c-dependent nonpolynomial argument — false for integrals that couple two reads.
5. Prop 5 remark: f(x,y)=xy/(x²+y²), f(0,0)=0 has CLOSED zero set {xy=0}; it shows discontinuity, not non-closedness. Correct example: f − ½ (zero set {x=y≠0}, origin excluded, not closed).
6. Ex 3: say it shows necessity of hiddenness for a quadratic argument with a c-free test of the same Gaussian (model K(κ)=E[h(N+κY²)ψ(Y²)]), not literally for the gate (which has the bζ term); and that the growth of the Taylor coefficients was transferred from W5 E1/E2, not recomputed.
7. State in §3.6/§5 that "OPEN (strong evidence of failure)" at β0 = 0 for step/relu/SiLU is an expectation; the only rigorous statement is Ex 1 for non-primitive Φ.

---

## 3. B1_o1_kernels.md

### Verdicts
| Claim | Verdict |
|---|---|
| Lemma Q | CORRECT |
| T1 (top matrix, Adam ε = 0, v frozen, B = 1, any k) | CORRECT |
| T1c (relative ε) | CORRECT |
| a1 (B ≥ 2 under (PR) or (cone)) | CORRECT |
| Prop ROT (SGD-trained readout, k = 2, B = 1) | CORRECT WITH GAPS |
| e1 (Adam on v, any k, B = 1) | CORRECT |
| e2 (Adam on v and W_L, k = 2, B = 1) | CORRECT WITH GAPS (composition unchecked) |
| d1 (sign descent, B = 1) | CORRECT |
| Prop LD (input layer, Adam/sign/Lion, any k, B = 1, tanh/sigmoid/softplus) | CORRECT WITH GAPS |
| Prop GS (block-1 attention kernels) | **NOT PROVED as written**; the gap is small (see below); (H-stack) unverified for transformers |
| Headline "B = 1 MLP, AdamW on every parameter, typed at k = 2" | **OVERCLAIM / contradicts f4, f2** (X4) |
| a2, b2, d2, f2–f5, g2 OPEN | OK |

### Checks performed
- **Lemma Q.** Re z_l² ≥ x_l²(1−2ε−ε²) > x_l²/2 for ε ≤ 1/8 (checked), |√S| ≥ (Re S)^{1/2}, Cauchy–Schwarz numerator ⇒ |Q0| ≤ (9/8)√2 (Σa²/b)^{1/2} ✓; slots with x_l = 0 are z_l = 0 (the domain is then a lower-dimensional polydisc in c-parametrisation, fine for composition with holomorphic maps). The statement is scale-free in x, hence uniform in the data. This is the right lemma.
- **T1/K0.** Q0(v0 χ F) = sign(v0)Q0(χF) (degree-0 homogeneity); the slot vector (χ_l(c)F_l)_l lies in Z(x, ε) for |χ_l(c)/χ_l(c0) − 1| ≤ ε. The step-l pre-activation carrier absorbs the previous bounded kernel outputs and Ż terms through its fresh pivot, so F_l is CF. Relative-ε: denominators checked (Re D ≥ Re √(Σbz²) > 0). I find no error.
- **a1 (cone).** |L_l(c) − x_l| ≤ ε Σ|χ_{lu}(c0)|F_{lu} = ε|x_l| when F ≥ 0 and the χ(c0) have one sign ✓.
- **ROT.** Rotation v0 = ρ(c)u, ρ = λ(c)s0/s(c): slot 1 = λ(c)χ1(c)F1(s0u−γ0) (c-free last factor), slot 0 = μ(c)χ0F0u. Per-slot analytic factors near 1 ⇒ Z(x,ε) membership ✓. The change of variable on the chain (D_u(c) = σ_v/ρ, means linear in u) is legitimate by Cor A. Flaw of exposition: "the rotation factors λ(c) drop out of Q0 by homogeneity" is false as written (only a COMMON factor drops out; slot 0 carries μ ≠ λχ1/χ1(c0)); it is unnecessary — Lemma Q only needs per-slot relative factors. At k = 3 the second complex scalar inside one slot is a correct diagnosis of why the method stops.
- **LD.** (LD) for tanh: |cosh²x/cosh²(x+iy)| ∈ [1, 1/cos²y] ✓; sigmoid ratio (1+e^{-x})/(1+e^{-x-iy}) = 1+O(|y|) for |y| ≤ π/2 ✓. The shift B_{l'} is bounded because |Q0| ≤ C_Q and the column count d is finite ✓, so Im A_l is bounded independent of the row variable.
- **GS.** The projection inequality t*Kᵀ(KΓKᵀ)^+K t ≤ t*Γ^{-1}t ⇒ ‖Σ_W^{-1/2}Im b‖² ≤ |Im μ|²/λ_min(Γ) uniformly in K ✓; the complex-mean domination is exactly W5 (G1) |N(x;m,Σ)| ≤ s^{d/2}N(x;m_r,sR)exp(½(1+2t²)|R^{-1/2}m_i|²), whose constant I re-derived (Re[(a−iw)ᵀ(P−iQ)(a−iw)] = aᵀPa − 2aᵀQw − wᵀPw ≥ ½aᵀPa − (1+2t²)|w|²) ✓. So "stated, not written out" can be closed in a few lines; but as submitted it is not written.

### Must-fix (B1)
1. Headline §1 (last paragraph) and §5: delete "AdamW on every parameter typed at k = 2", replace by: "B = 1, tanh/sigmoid/softplus MLP, Adam on every parameter, NO weight decay on U, b; relu via T1c Thm 3.3 under GNA (quoted); SiLU/GELU OPEN (f2); decay on a φ-fed input layer OPEN (f4)". Resolve the internal contradiction with row f4.
2. e2/headline: perform or drop the composition claim (U by Adam + W_L by Adam + v by Adam/SGD at k = 2 simultaneously): the rotation of v0 and the (LD) bound on A_1 must hold in the same integral; state which instruction reads v^{(1)} non-polynomially (only the W_L slot, per B1) and check the U slot's g_0^{(1)} (it contains the transposed outer output F^T with v0φ′ inside).
3. ROT proof: delete the "drop out by homogeneity" sentence; say "per-slot relative scalars (Lemma Q)".
4. (LD): state as (LD1) |φ′(x+iy)/φ′(x) − 1| ≤ C|y| and (LD2) |φ″/φ′| ≤ C on ℝ (needed because A_l(c) − A_l(c0) has a real part too); both hold for the three listed activations.
5. GS: write the complex-mean domination (cite W5 G1, which is verified above), and add (H-stack) verification for the causal-mask stacks or restrict g1 to "block 1, distinct tokens, ρ0+ρ1 ≤ T_dist". Until then g1 is PLAUSIBLE, not PROVED.
6. §5(7) is the most important caveat and belongs in the verdict table: B = 1 means ONE summed term per slot; every transformer matrix kernel is a token sum (B_eff = P), so T1, e1, e2, f1 do NOT cover transformer matrices (only g1 via GS under (H-stack)).

---

## 4. B2_o1_tame.md

### Verdicts
| Claim | Verdict |
|---|---|
| Lemma H, Lemma Z | CORRECT |
| D4 re-check | no gap found (agree), conditional on CM11 as reported by L |
| Thm 1 (kernel-free SA programs, any k, B) | CORRECT GIVEN D4 (label it CONDITIONAL, not PROVED) |
| Prop 1.2 (GNA′ not needed for the analytic recursion) | CORRECT (it is a statement about the recursion; the recursion may disagree with the width limit on atoms) |
| Cor 1.1 cells | CORRECT GIVEN Thm 1, with X6 for item 5 |
| Thm 2 (finite-type outer kernels) | CORRECT GIVEN Thm 1 |
| Prop 2.1 (b) (hybrid route fails; explicit example) | CORRECT |
| Thm 3 (reduction to (AC)) | CORRECT as a conditional; content-free until (AC)(𝒢) is established or refuted; label REDUCTION |
| 3b (t = e^{−x}: Gaussian weight not constructible) | CORRECT |

### Checks performed (the user's (H2) list)
- **Cholesky coefficients.** The coefficient functions are pivots² (Gram quotients: analytic on the previous good set), √ of a positive scalar (analytic where > 0), Γ^{-1}-products (analytic where det ≠ 0): all are analytic functions a(c) on the open good set, hence restricted-analytic after restriction to a compact box K ⊂ Ω_{j−1} (extension to a neighbourhood). The integrand is Ψ(a(c), N) with Ψ semialgebraic: definable in ℝ_an (Lemma H). Divisions by pivots are not inside the integrand's x-dependence, only in a(c). ✓
- **Ż coefficients.** γ = Γ_y^{-1}(E[Ẑ_i Z^x])_i: Gaussian moment of (linear form in N^{W^T} with analytic coefficients) × S_x(a(c),N): same form ✓. The premise is P450's regression form for Borel maps; B2 states it as external and only for identification.
- **sign(0), 0/0.** Q0 and sign have semialgebraic GRAPHS, hence are definable functions; conventions are part of the function, not of a.e. statements ✓.
- **Nested Ż/moments.** At stage j every earlier scalar is a coefficient (analytic on Ω_{j−1}); the integrand is one Gaussian expectation over a fixed N ∈ ℝ^M (M constant on a component) ✓.
- **Closedness/nullity of the exceptional set.** D4's Σ is intrinsic ({c: I not analytic near c}): closed by definition; null by D4 on each compact box ✓. Components of Ω_{j−1}: countably many, union of relatively closed null sets is closed and null ✓ (checked B2's argument).
- **Heights of polynomial growth.** Degrees increase through layers but stay finite at fixed (k, B, depth) ✓.
- **Atoms.** 1[κ=0] with κ polynomial in N with analytic coefficients is 1 or 0 pointwise: the atom mass is not analytic across the locus where all coefficients vanish, which lies in Σ (it is an analytic subset). B2's (iii) "atom mass analytic" is true only off that closed null set — consistent with how Σ is defined.
- **Thm 2.** Q0(ς g) = sign(ς)Q0(g) and Lion/sign likewise pointwise (no NA argument) ✓; π_u ∈ finite set ⇒ τ(r) finite ✓; the F_τ are limit scalars with SA integrands, the transposed kernel is a finite sum of scalars × Q(g_τ(s)) ✓. This genuinely beats M3b.

### Must-fix (B2)
1. Label Thm 1, Cor 1.1, Thm 2 "conditional on D4 (CM11 Thm 1.3, Thm 3.11 as quoted in L)" in the verdict table (it says PROVED).
2. Cor 1.1 item 5 and §2.3: add the hypothesis "attention logits are TP scalars: d_head ∝ n, 1/n scaling, V finite" (X6).
3. Thm 3: say that (AC)(𝒢) is not known to be true (T3 Prop 1.3 is consistent with it but no evidence beyond that); the theorem is a restatement of the problem, not progress on it.
4. 1d: the loss of explicitness (Σ implicit) is real; add that the engine's "wall list" no longer exists for SA members and that D1 (≡ 0 on a component) certificates are untouched.
5. Remark 3.1: "Σ_K lies in a closed subanalytic set of dimension < p" is claimed without proof; either prove (Σ_K is a union of lower-dimensional cells and analytic zero sets inside cells: true by construction) or mark as an aside.

---

## 5. L_literature.md

### Verdicts
| Item | Verdict |
|---|---|
| CM11 Def 1.1/1.2, Thm 1.3, Defs 2.2/3.1/3.2/3.4, Thm 3.11 (verbatim from ar5iv) | ACCEPTED as reported (I did not re-fetch; the quotes are internally consistent with what W7's proof uses) |
| W7's D4 proof (c1)–(c4) survives | AGREE (I walked every step; see below) |
| Cor A with 16 | CORRECT |
| Elementary separate-analyticity claim | CORRECT |
| Siciak/Saint-Raymond/Bochnak–Siciak: second-hand, correctly marked | OK |
| ℝ_an,exp Gaussian integrals OPEN | OK |

### Checks performed
- **Cor A constants.** (1+|X̃|)² ≤ 2A²(1+|Ñ|²); E exp(a|Ñ|²) = (1−2a)^{-K/2} with a = 2rA² ⇒ E exp(r(1+|X̃|)²) ≤ e^{2rA²}(1−4rA²)^{-K/2}; r = 1/(8A²) ⇒ e^{1/4}2^{K/2} ✓; the original s+Λ′ε1² = 1/(4A²) gives (1−1)^{-K/2} = ∞ (L and the earlier referee are right); sup_u u^q e^{−su²} = (q/(2es))^{q/2} = (8A²q/e)^{q/2} at s = 1/(16A²) ✓; Λ′ = 4ΛC_m²J/R1² is the Schwarz factor (2C_m ε/R1)² ✓.
- **D4 (c1)–(c4).** (c1) needs Φ_i(c,t) to stay in a neighbourhood of cl φ_i(A) for COMPLEX t with |t| < t0, not only real t: true because Φ_{il}(c,0) ∈ cl φ_i(A) (limit of real points; exponents β ≥ 0 by boundedness), coordinates with β > 0 are O(t0^{qβ}) and the β = 0 coordinates A_l(c) are close to their real values for c near real, so Φ_i(c,t) is within η of Φ_i(c_real,0) ∈ K_i. W7 writes this via "(*)" with real t; B2's re-check (3) says "no real-t argument beyond t = 0" — that is the correct one-line justification; put it in D4. (c2)–(c4): leading-class argument needs the exponent set discrete and bounded below (true: lattice (1/q)ℤ + r_i) and the real bound of R as σ → 0 (R bounded as ρ → Θ(c), including Θ = 0) ✓; vanishing of bad classes on the real slice ⇒ identically (identity theorem) ✓; domination uses geometric series since σ^{1/q} ≤ t0/2 ✓. Step 2 cell structure and Σ_K closed/null ✓. I find no gap.
- **Elementary claim.** E := {x′: f(x′,·) ≡ 0} Borel (countable dense y_n); Leb^p(Z) = (b−a)Leb^{p−1}(E) by Tonelli; for each fixed y, g_y(x′) = f(x′,y) is separately analytic and vanishes on E ⇒ ≡ 0 by induction ✓.

### Must-fix (L)
1. State that the verbatim quotes were obtained by `curl | sed` (tool use), and that the W7 repair has been checked only against that text; D4 is conditional on it until someone reads the Duke printing.
2. Put the complex-t remark (above) into §1.6; W7's repair as written leaves it implicit.
3. §3.2: the Bochnak–Siciak line theorem needs analyticity on EVERY line through the point and C^∞; say it is not used (A2 Prop 5 and L §3.4 replace it for the weaker conclusion), to prevent misuse.
4. §4.4: "ℝ_an,exp piecewise analytic" is an inference (marked); keep it labelled; do not let anyone cite it.

---

## 6. E1_typing.md

### Verdicts
| Claim | Verdict |
|---|---|
| Prop 1.1 (S1/S2 distinction) | CORRECT |
| Theorem S (CD+RW+CFB+LIN+HP+OUT soundness) | CORRECT |
| §4 side-condition counterexamples (a),(b),(c),(d),(e),(f),(g) | CORRECT (one sign slip in (c), scale version) |
| M1(e), M3a re-derivation (§5) | CORRECT given ND_b, relative-ε removal, NA-K |
| Lemma NA-K as stated | **WRONG as stated; true after a repair** |
| 2c ("No coordinate is used twice" refuted as worded) | CORRECT |
| Checker specification (§7) | CORRECT as a specification, INCOMPLETE relative to B1 (X5) |

### Checks performed
- **Theorem S.** (C1) from CD-a; (C2) from CD-b (the substitution σ(N_i) = D_i^{-1}(X_i − σ(m_i)) is linear in X with holomorphic coefficients), radius condition by Lemma R; CF half by the syntactic normal form (cancellation πD^{-1}=1 with the SAME σ(μ) on both sides: the proof is purely algebraic and uses only that nodes/outer atoms are opaque) ✓.
- **(b) counterexample.** θ(c) = EΦ(cN1²), a_k(4k+1)!! ratio ~ 8k ⇒ radius 0 ✓. **(a)** E min(|c||N|,1) has derivative jump ±√(2/π) ✓. **(c)** CE-3a ✓. **(e)** relu(Y + c sign Y): f″(0⁻) = 2φ(0), f″(0⁺) = 0 ✓. **(f)** ✓.
- **Sign slip (c, scale version).** For c < 1, (N−1)(cN−1) = −s(1−c−cs) < 0 on 1 < N < 1/c, so g₊ − g = +E[(N−1)(cN−1)1_{1<N<1/c}] < 0, not "−E[…] > 0" as written; the magnitude (1−c)³φ(1)/(6c²) is right and the conclusion (g ≠ g₊ on the left, = on the right ⇒ not analytic) stands.
- **Lemma NA-K.** The hypothesis κ_j = κ_j(x_{∉J0}) is false in the application: forward carriers of later steps (which determine φ′(X^f_{i,l′}) inside κ_{l′u}) depend on earlier backward blocks Y_{lu} through their means (kernel outputs, Ż terms). Correct form: κ_j depends only on x_{<j} (program order). Proof then: E_j := {κ_i = 0 for all i > j in J0, κ_j ≠ 0}; E_j ∩ {G = 0} ⊂ {κ_j x_j + (terms with i < j) + ρ0 = 0, κ_j ≠ 0}, which for fixed x_{<j} is one point in x_j; Fubini in x_j. The conclusion survives.

### Must-fix (E1)
1. Lemma NA-K: replace κ_j(x_{∉J0}) by κ_j(x_{<j}), order J0 by program index, define E_j by "κ_i = 0 for i > j" (latest nonzero coefficient), and re-run the Fubini step as above; the application (§6.3) needs it for histories with k ≥ 2.
2. §4(c) scale version: fix the sign of g₊ − g.
3. §5.2 step 9 and §8, §7 checker: add the Lemma-Q/K0 rule (per-slot relative scalars, degree-0 homogeneity) and the rotation of a readout coordinate from B1, or write "not derivable by CD+RW; proved separately in B1 for B = 1" (X5). As written the checker rejects T1, e1.
4. §3 Hypotheses: "Polynomial growth of Borel nodes and bounded slopes: for convenience" — but LIN forbids Lin·Lin in m_j and that is O2 (necessary by §4(b)); say so.
5. §7: the complexity bound counts ring operations on expanded coefficients; say m can blow up for deep M1 stacks with heavy-ball numerals (it claims small without proof).

---

## 7. E2_certificate.md

### Verdicts
| Claim | Verdict |
|---|---|
| Prop 1.1 (Gaussian conditioning) | CORRECT |
| Prop 1.2 (certificate at c0 from enclosures) | CORRECT given C1, C2 |
| "N(c0) = 0 never certified by enclosures" | CORRECT (Σ⁰₁ / Π⁰₁ statement) |
| Prop 2.1 (witness + chain, a.e. only) | CORRECT |
| SP1–SP3, FP, Prop 4.1 | CORRECT |
| Lemma 5.2 (sublevel, 2m(ε/λ)^{1/m}) | CORRECT |
| Prop 5.3 (Leb{|N| ≤ ε} ≤ Cε^{1/m}) | CORRECT |
| Prop 5.4 (zero-free radius R|N(c0)|/M) | CORRECT |
| Thm 6.1(a) ("no certificate from jets away from c0") | CORRECT in substance; side claim "N′ ≢ 0" wrong when N = N(c0)h |
| Thm 6.1(b) (one value + (R,M): certifies iff |a| > Mr/R) | CORRECT |
| §7 premise classification | READING, not checkable here (engine code not read) |

### Checks performed
- **Lemma 5.2.** Points x_i = min{x: |E∩(−∞,x]| = is/m} lie in E (E closed, G constant off E); x_j − x_i ≥ (j−i)s/m; divided-difference identity with f[x0..xm] = f^{(m)}(ξ)/m!; Π_{j≠i}|x_i−x_j| ≥ (s/m)^m i!(m−i)!; Σ_i 1/(i!(m−i)!) = 2^m/m! ⇒ λ ≤ ε(2m/s)^m ⇒ s ≤ 2m(ε/λ)^{1/m} ✓ (sharp for x^m).
- **Prop 5.4.** Blaschke factor B(z) = R(z−z1)/(R²−z̄1 z): |B| = 1 on |z| = R ✓ ⇒ |f| ≤ M|B| on the disc; at 0: |f(0)| ≤ M|z1|/R; with f(0) = 0 Schwarz gives M|z|/R ✓; the line c0+zu with ‖u‖∞ = 1 stays in the polydisc ✓; sharpness N′ = a(c_i−c0_i)/(s_i−c0_i) ✓.
- **Thm 6.1(a).** h vanishes to order 2(J+1) at each s ∈ S, h(c0) = 1, N′ = N − N(c0)h has the same jets and N′(c0) = 0 ✓. If N = N(c0)h then N′ ≡ 0: the claim "N′ ≠ 0 (so D2)" fails in that case; irrelevant for the impossibility but the parenthetical is wrong.
- **FP.** N = A·E[F²] with Σ ≻ 0 and F(c0,·) continuous nonzero somewhere ⇒ E F(c,·)² > 0 near c0 by continuity ⇒ Z(N) = Z(A) near c0 ✓.

### Must-fix (E2)
1. §6 Thm 6.1(a): replace "N′ ≠ 0 (so both are D2)" by "N′ may vanish identically; the impossibility holds either way".
2. §1 cost paragraph: "Carbery–Wright from memory": mark the polynomial-kink rate as unproved (it is; keep it labelled).
3. §7 table: state explicitly that it is a reading of premise text and engine code that was not re-audited by this referee; do not let "stability kept" be quoted as a proved statement.
4. §8 Theorem E / E3: the step "(R, M) from the carrier scales and Thm A radius" is not available for composite scalars (E2 §5 OPEN): E3's second sentence must not be read as available engine functionality.
5. §9 P4 upper half: "(E da⁴ E b⁴)^{1/2}/(E da² E b²)" is a Cauchy–Schwarz constant, finite for Tier-1/polynomial moments; add that for gates (products of two unbounded vectors) the moment kernel has growth 4 and P450 identification needs (RS_lim) beyond NA (E3 says it; keep it in E2's row).

---

## 8. E3_axes.md

### Verdicts
| Claim | Verdict |
|---|---|
| 1 (countable-union lemma) | CORRECT |
| 2a (Fact 0: batch-mean = weighted program) | CORRECT |
| 2b (finite-support B → ∞) | CORRECT given (W), (S); (W) checked only for M1 |
| 2c (annealed PSD kernel) | CORRECT |
| 2d (centred case refuted a.s.) | CORRECT (toy; realisable for odd network + squared loss with antisymmetric labels) |
| 2e, 3b, 4b OPEN | OK |
| 3 (depth-tied weight at α = ½: sup_L N_L = ∞) | CORRECT (formula from memory; checked the Wick count: only nested pairings, τ((c*)^j c^j) = σ^{2j}); mapping to the premise's wording is interpretive |
| 4a (Lemma E + Prop D, init, α = ½) | CORRECT |
| 4c (dichotomy does not pass to depth limit; no L-uniform radius) | CORRECT (both counterexamples checked) |

### Checks performed
- **Lemma 1.** Components of an open set countable; Z_i closed in Ω_i; G = ∩Ω_i* dense G_δ, complement null ✓; examples (a) c − q_i, (b) c/i, (c) uncountable index ✓.
- **Fact 0.** L_B = L_{r_B} exactly ✓; N_B(c) = N(c, r_B) at every n ✓.
- **Thm 2.** SLLN ⇒ r_B → p ✓; (c, r_B′) ∈ Ω♯ eventually since Ω♯ open ∋ (c,p′) for c ∈ Ω_p ✓. (S) ("the slice of Ω♯ at p has null complement") does NOT follow from Ω♯ having null complement in U × Δ̊ (only for a.e. p): E3 correctly states it as an assumption "necessary for this proof"; keep it prominent: for p = (½,…,½) symmetric data it fails (§2.4).
- **2d.** S_B = Σε_b simple random walk recurs a.s. ⇒ A_B = σ²S_B²E[g²]/B² = 0 i.o. ✓; LIL ✓.
- **Prop D.** Increments at init are independent Gaussians with deterministic covariance E[φφ′] ⇒ closed recursion ✓; backward Ż = σ²E[∂g/∂Ẑ]·Z^a vanishes since E[φ″(h) g] = 0 with g centred independent ✓. Lemma E: Picard/Gronwall in complex tubes, discrete Gronwall error C/L ✓.
- **4c(a).** ∫|ρ_c| = (cos φ)^{-L/2} per scalar block: |N(x;0,s²)| integrates to |s|^{-1}Re(s^{-2})^{-1/2} = (cosφ)^{-1/2} ✓. **4c(b).** F_{χ²_L}(L/s²) → 1[s<1] ✓.

### Must-fix (E3)
1. §2.2 Thm 2: print (S) as a hypothesis in the statement line itself (it is in the hypotheses paragraph only); say it fails at symmetric populations.
2. (W): "M2–M5 not checked" must appear in the verdict table next to 2b, which currently reads PROVED for the batch axis.
3. §3.3: label "REFUTED as a uniform statement" as "refuted for the linear tied-weight model; the engine premise concerns backward sums W0ᵀg over uses, the forward growth N_L is a proxy"; state the proxy.
4. §4.2 Prop D: scope "init forward/backward kernels, pre-activation residual stream, a single W_l per block, α = ½"; "any batch" requires Φ(0) ≻ 0 (fails for duplicate inputs).
5. §5 premise rewordings: leave as proposals; two of them (P3, P4 upper halves) depend on Cauchy–Schwarz constants that grow with the count, which is what the premise wants uniform. Say so.

---

## 9. Summary of what is PROVED after this referee pass (for the lead)

- Genuinely new and sound: Thm Q (A1); Thm 1 (A2; independent proof of the same gate result); E-G3, Ex 1, Ex 2 (r0 = 0, α0 = 0 non-analyticity); Lemma Q, T1, T1c, e1, a1, d1 (B1); Thm 2 given Thm 1 (B2); Cor A with 16, the elementary separate-analyticity lemma, D4 step re-check (L); Thm S and its counterexamples (E1); Props 1.1, 4.1, Lemma 5.2, Props 5.3, 5.4, Thm 6.1(b) (E2); Lemma 1, Fact 0, Thm 2, 2d, Prop D, 4c (E3).
- Scope-limited (true, but narrower than headlines): SwiGLU θ1 (single gate read, P = 1); Adam-on-everything (no decay on U, smooth φ, B = 1, k = 2, composition unchecked); Prop GS (small closable gap + (H-stack)); Prop N and Adam-on-gate-matrices (θ1, B = 1, P = 1).
- Not proved: Thm 2/3 of A2 with polynomial weights for q > 2; B1 g1 as written; D4-dependent items until CM11 is read from the Duke printing.
- Wrong or slip: E1 Lemma NA-K as stated (repairable); A2 Prop 5's example; E1 §4(c) sign; E2 6.1(a) parenthetical.

---

## Round 2b

Read-only, nothing run. Grades: CORRECT / CONDITIONAL (true given a stated or hidden hypothesis, or the written proof has a repairable gap) / WRONG.
My §1-§8 must-fix lists were applied unless noted below; the new material is graded here.

### R2b.A A2_o2_independent.md

**Round-1 must-fix 1-7: all applied.** (1) Thm 2 restricted to P ≡ 1, weights flagged "not proved" (§3.4 last paragraph). (2) Thm 3 / row Q0: single read, tilt-free idealisation stated. (3) Sectoriality written (§4.2); I re-checked it: y*(D_M Θ D_M)y = w*Θw with w = D_M y, Θ = Θ_0 + Δ, so the sector bound holds for every real D_M; Σ_b likewise; the product lemma needs only symmetry of B and sectoriality of A (A may be singular). CORRECT. (4) Cor 4 scope sentence now says one gate argument per integral. (5) Prop 5 example corrected (f - 1/2: Z = {x = y ≠ 0}, not closed; the origin has f = -1/2). (6) Ex 3 labelled model-only. (7) M0 row says "expected, only cos rigorous".

| Claim | Grade | Note |
|---|---|---|
| Ex 4 (lacunary Φ1, Φ2, frequencies matched at ρ0, strip of any width) | CORRECT | see checks |
| R2b-2 "strip-analyticity of any width does not rescue" | CORRECT | follows from Ex 4 with c_n = a_n = e^{-w s_n} |
| Rule J (sector-strip anchor, Φ2 Borel with fresh noise) | CONDITIONAL, plausibly TRUE; no counterexample found | route has an unneeded Fourier step; see below |
| R2b-4 pencils OPEN | CORRECT (honest) | Ex 4 embeds with κ_ru = 0 for u ≥ 2 |

Checks of Ex 4.
- Generating function: 1 + 2iBu + A²u² = 1 - 2xt + t² with t = Au, x = -iB/A, so f^(u) = Σ_j P_j(-iB/A)(Au)^j. P_j(ix) = i^j × (sum of positive terms), because the signs (-1)^k of the Legendre coefficients cancel against i^{-2k}. For even j the real part is (-1)^{j/2} × positive; odd j are purely imaginary and killed by Re (equivalently Re f^ is even in u). So the matched Taylor coefficients in ρ at ρ0 all have the sign (-1)^{j/2}, for every n, so no cancellation across n. CORRECT.
- Growth: coefficient ≥ c_n a_n e^{-D_nn}(s_n/ρ0)^j E[A^j |P_j(iB/A)|]; |P_j(ix)| ≥ |P_j(0)| = C(j,j/2)2^{-j} ~ j^{-1/2}. Choose the dyadic s_n with s_n² ∈ [j/(8σ²), j/(2σ²)] (a window of ratio 4 contains a power of 4): s_n^j ~ j^{j/2}, e^{-D_nn} = e^{-O(j)}, c_na_n = e^{-2w s_n} = e^{-O(√j)}. So |coeff_j|^{1/j} → ∞. CORRECT. (E[A^j] with A = αm(a_u), m = SiLU' ≤ 1.1: E[m^j] ≥ e^{-O(1)·j}-type lower bound on {m ≥ 1/2}; the factor is exponential in j, harmless against j^{j/2}.)
- Cross terms: for n ≠ m (or the "+" sign) the singularity in ρ of f^(s_n ∓ ρ s_m/ρ0) lies at Re ρ = ρ0 s_n/s_m, |Re ρ - ρ0| ≥ ρ0/2; the sum is holomorphic on a disc of radius ρ0/4 (not ρ0/2: at n = m+1, Re ρ = ρ0/2 the real part of u vanishes). Uniform domination: |f^(u)| ≤ |1 + 2iBu + A²u²|^{-1/2} with Re(1 - 2B Im u + A²(Re u² - Im u²)) > 0 when |Im u| ≤ δ|Re u| and |Re u| ≥ s_m/2; then Σ c_na_m e^{-D_nm} converges. CORRECT (small fix: radius).
- Model simplification (must-fix): bases a_r, a_r' are taken independent of a_u. In the engine they are correlated with a_u through analytic covariances; the same argument goes through (the exponent e^{-D} becomes a positive-definite quadratic form in (s_n, λ_m, a_u), the sign pattern is unchanged) but it is not written. State it as a model.
- Consistency with A1 J1: same mechanism (W5 E2), same conclusion; no conflict.

Rule J.
- I tried to break it. First observation: the Fourier step is not needed. For real ρ substitute x = ρ0 s/ρ: J = ∫(ρ0/ρ) ds Φ1(a_r - ρ0 s/ρ) f(ρ0 s/ρ) Φ2(a_r' - ρ0 s), Φ2 now c-free; Φ1(a_r - ρ0 s/ρ) and f(ρ0 s/ρ; c) are analytic in ρ for each s ≠ 0; decay of f is e^{-cosη |x|/(2|μ|)} (polynomial in a_u through μ = β m s(a_u), checked from the K0 formula of A1 §3.2(e)), and the sector-strip bound gives polynomial growth. So J is holomorphic in ρ except where a pole of Φ1 hits the real s-axis (Re(a_r - ρ0 s/ρ) = 0 and Im = ±π(2k+1)), which happens only for |a_r| ≳ π/|Im ρ| (probability e^{-C/ε²}). Continuing through those poles needs a contour dodge, whose integrand contains Φ2 at a complex point: this is where fresh noise (Gaussian smoothing of Φ2, entire with growth e^{(Im)²/2τ²}) is needed, and only there. The residues grow like exp(C ρ0² a_r² tan²η/τ²), Gaussian in a_r with a small coefficient: dominated. This is a cleaner statement of A2's route, and it makes the hypotheses transparent (anchor: analytic poly-bounded off a discrete pole set; Φ2: any Borel with fresh noise only if the anchor has poles). If the anchor is entire and poly-bounded in a sector-strip (e.g. e^{-x²}), no noise is needed at all.
- A2's Fourier representation as written is not literally justified for complex ρ: E_N Φ2(m + τN - ρx) at complex ρx grows like e^{(Im ρx)²/2τ²} and the contour is "rotated" without closing the arcs (arcs at infinity do not vanish: Gaussian growth beats the exponential decay of f). The fix is the substitution above (no contour closing; define the continuation by the formula and note it equals J on the real slice). Must-fix.
- Consistency with A1 J3: J3's anchor cos(Ωx) violates (J1) (exponential growth along the sector), and for Ω = 0 (anchor ≡ 1) F(θ) = e^{-ω²/2}G(ωθ) is analytic at θ0 ≠ 0 (G analytic off 0, see A1 J3 step 3). So no tension. A superposition over Ω with a smooth weight Φ̂1(Ω) (SiLU: ~ e^{-π|Ω|} away from 0) convolves the non-analytic point t = Ω - ωθ away: the heuristic of A1 §8.6 and A2 Rule J agree.
- Remaining gaps: (i) complex-parameter K0/variance-gamma bounds jointly with the sector lemma (A2's own gap (i)); (ii) uniform dodging near contour-pole coincidences; (iii) only ONE hidden pair: pencils (several training positions) are not covered; (iv) three or more reads in one integral: needs a multivariate version (the engine's scalars at θ1 are pairwise, so this may not be needed).
- Grade: CONDITIONAL (plausible true, no counterexample; proof sketch with a repairable Fourier step).

Must-fix A2 (2b): (1) replace the Fourier derivation in §R2b.3 by the substitution x = ρ0 s/ρ and say where fresh noise is used (pole dodging only); (2) Ex 4: say the bases are independent of a_u (model) and fix the radius ρ0/4; (3) §R2b.3 (J1) condition: the rotated/substituted line leaves the sector-strip near the poles for large |a_r|; the real hypothesis is "analytic poly-bounded off a discrete set of poles at Re z = 0, |Im z| ≥ π, with poly-bounded residues"; (4) the name "Rule J" is also used by A1 §8.6 for a different, weaker statement (γ ≡ 0, entire exponential-type second read): rename one.

### R2b.B A1_o2_exact.md

**A1-1..8: all applied.** (1) Scope P = 1 in headline, G1 row, §2 and the §1 scope paragraph; (2) hypothesis (H) written with a consumer list (good; the duplicated fragment "polynomially elsewhere). Analytic scalars ..." at lines 46-47 is a leftover, delete); (3) T(c,y;b,ζ) with y-dependent coefficients; (4) 2θ_r < π/2 in §3.2(c); (5) chain-coordinate and removal-list wording in Rule G and §3.3; (6) Prop N rescoped (θ1, B = 1, P = 1, steps (3),(5) flagged); (7) Prop Ad: "expected to fail" and τ0 < π for SiLU; (8) A♮ labelled vacuous.

| Claim | Grade |
|---|---|
| (H) consumer list | CONDITIONAL (a hypothesis, listed; plausible for the stated cell) |
| J1 (strip / entire order 2 does not help; E[ψ1(V)ψ2(θV+νξ)]) | CORRECT |
| J3 (model gate, two cosine reads, tilt r ≠ 0) | CORRECT |
| J2 (γ ≡ 0, M bounded, second read entire of exponential type) | CORRECT for the stated hypotheses |
| §8.5 contour-shift route fails in the strip class | CORRECT as a heuristic (arc argument), not claimed as a theorem |
| §8.6 Rule J (A1 version) / verdict "UNDETERMINED for P ≥ 2, γ ≠ 0" | CORRECT as a status statement |

**J1.** Both weight-dependent steps hold. (1) Cross terms n ≠ m: T_nm = ½c_na_m e^{-(s_n² + ...)/2}F(2^nκ ∓ 2^mκ0), F(x) = (1 + x²)^{-1/2}; on |κ - κ0| < κ0/4 one has Re x ≥ c·2^max(n,m) and |Im x| ≤ δ|Re x|, so |F| ≤ 2/κ0-type bounds; Σc_n Σa_m < ∞ gives R holomorphic (the Fourier series is used termwise: h is never evaluated at complex arguments, so the strip width of h, ψ is irrelevant to the continuation; non-analyticity of I follows because R is analytic and S is not). (2) Diagonal: all even Taylor coefficients of F(s_n(κ-κ0)) have sign (-1)^j and |binom(-1/2,j)| = C(2j,j)4^{-j} ≥ 1/(2j+1); picking s_n² ∈ [2j, 8j) gives |coef_{2j}| ≥ (2j)^j e^{-4j} e^{-2Y√(8j)}/(4j), whose 2j-th root → ∞. CORRECT. Note the strip variant (c_n = e^{-Y2^n}) is analytic and bounded only on strips of width < Y (and needs the n^{-2} factor at the edge); the entire variant e^{-4^n} has infinite exponential type, consistent with J2's exclusion.

**J3.** All steps checked.
- (1) E_{a'}cos(ωa' + ωθX) = e^{-ω²/2}cos(ωθX); product-to-sum gives F = ½e^{-ω²/2}[G(Ω + ωθ) + G(Ω - ωθ)], G(t) = E cos(Ωa + tX). ✓.
- (2) Given a: X|U ~ N(μU, λ²U), μ = -λra; E[e^{itX}|a] = (1 + 2s)^{-1/2} with s = λ²t²/2 - itμ, i.e. D = 1 + λ²t² + 2iλrta ✓ (Re D = 1 + λ²t² > 0). D^{-1/2} = π^{-1/2}∫s^{-1/2}e^{-sD}ds ✓; E_a e^{iΩa - 2iλrtsa} = e^{-(Ω - 2λrts)²/2} ✓; collecting: exponent -Ω²/2 - s(1 + λ²t² - 2λrΩt) - 2λ²r²t²s² ✓ = formula (E) with D0(t) = 1 + λ²t² - 2λrΩt. The integral is real, so G is its value.
- (3) Analytic near t1 ≠ 0: for complex t near t1, Re t² > 0 and the s²-term dominates ✓; at t = 0 every neighbourhood contains Re t² < 0, so the formula fails exactly there ✓.
- (4) s → s/D0 gives G = e^{-Ω²/2}D0^{-1/2}g(φ(t)), φ = 2λ²r²t²/D0² ✓; g^{(m)}(0) = (-1)^mπ^{-1/2}Γ(2m + ½) ✓; b_m = g^{(m)}(0)/m!, and Γ(2m + ½)/m! ≥ m!/poly so |b_m|^{1/m} → ∞ ✓. The deduction: G analytic at 0 ⇒ g(φ(t)) analytic ⇒ with the analytic coordinate w = √2λrt/D0 (w'(0) ≠ 0 since r ≠ 0) g(w²) is an even analytic function of w, so g is analytic at 0 with positive radius; its Taylor coefficients are the b_m: contradiction ✓.
- Reaching t = 0 at θ0: Ω - ωθ0 = 0 ✓; the term G(Ω + ωθ) is analytic at θ0 (t = 2Ω ≠ 0) ✓, so F is not analytic at θ0 ✓. And F ∈ C^∞ (G ∈ C^∞ by differentiation under the integral). CORRECT.
- Scope: M ≡ 1, S = id, bases a, a' iid with a' fresh, Φ = cos cos (non-primitive). Does not touch SiLU. Consequence (b) (unconditional law of X has stretched-exponential tails, characteristic function non-analytic at 0) is correct (take Ω = 0 in (E)); it is the same mechanism as Ex 1 of A2.

**J2.** Domination step: with u = (b, p2ζ, πN), p2 = λ/λ0, X0 = -λ0Mu1u2 is c-free and V_r = a_r + θ(c)X0 + u3; |Ψ| ≤ C(1+|y|)^k(1+|u|)^k exp(A|Im θ|λ0 sup|M| |u1u2|) ≤ C exp(η|u|²), η = A|Im θ|λ0 sup|M|/2 → 0 as the polydisc shrinks; domination by N(u; 0, (5/4)R) needs η < 1/(2·(5/4)‖R‖)-type, fine. The complex covariance diag(1, p2², π²) is handled by Lemma 1.4. CORRECT. Two hidden requirements to state: M bounded uniformly (otherwise η depends on y), and ψ2 entire of EXPONENTIAL type (a fixed A). Why γ ≠ 0 fails here is right: X0 acquires r0 S(a)u1², η ∝ |S(a)| unbounded in y. Not applicable to SiLU as second read (poles), as stated. Note: A2's Rule J does not need γ ≡ 0 or entire ψ2: the two rules are not in conflict, they use different hypotheses (A1: entire second read; A2: analytic anchor with poles).

Must-fix A1 (2b): (1) delete the duplicated fragment at lines 46-47; (2) §8.6: rename "Rule J" (collision with A2); (3) §8.4: add "M bounded, ψ2 of fixed exponential type" to the headline sentence of J2 and note A2's Rule J covers the tilt case for an analytic anchor (cross-reference), since "Remaining question (SiLU)" now has a candidate proof; (4) §8.3 consequence (c): state explicitly that the large-a mechanism for SiLU is a heuristic; (5) (H) for the release model should say "positions: P = 1".

### R2b.C B1_o1_kernels.md

**B1-1..6: all applied.** Headline rescoped (no AdamW wd on U; tanh/sigmoid/softplus; relu via T1c; f2, f4 open); composition check 3.8 added; ROT sentence replaced by "per-slot relative scalars (Lemma Q); only a COMMON factor drops by homogeneity"; (LD1)/(LD2) stated, with the reason (real part of A_l(c) - A_l(c0)); complex-mean domination written (matches W5 G1, constant re-derived in Round 1) and g1 downgraded to PLAUSIBLE; token-sum caveat added.

| Claim | Grade |
|---|---|
| Composition check 3.8 | CONDITIONAL (instruction listing; one inaccurate sentence; see below) |
| Rule HOM (forward outputs, any B, any k, v frozen, ε = 0, L ≥ 2) | CORRECT given its hypotheses and W1 Lemma D |
| Rule HOM, transposed outputs | CONDITIONAL (the stated reason "G̃ c-free" is not exact; the conclusion holds, with a repair) |
| "modulo W1 Lemma D" | ACCURATE but incomplete (also needs Thm A/B chain hypotheses, nonzero pivots at every (l,u), NA) |
| Retraction of the rank-drop kink | CORRECT (the example is not realisable for own-coordinate slots); does not settle L = 1 shared coordinates |
| a2 stays OPEN (smooth φ, B ≥ 2, shared rows) | CORRECT (honest) |

Checks of 3.8: instructions (1), (2), (4) fine. Instruction (3): "kernel output is affine in η_v(c) with c-free coefficients" is not exact: δ^{(1)}(r) = v^{(1)}(r)φ'(h^{(1)}(r)), and h^{(1)}(r) is a carrier whose mean carries the c-dependent first-update shift (bounded, holomorphic); φ' is read at the carrier itself (CF), so the conclusion (holomorphic, bounded or linear growth) holds, but the sentence is wrong as written. The rotation v0 = ρ(c)u must be applied with ρ real positive for real c and sign(v0) = sign(u); that is stated. Sign(G_0) inside (3) is c-free. OK; also "all such integrals contain the same pair (s v0, η_v b)" is true only when the integral contains v^{(1)} through slot-1 combination; where v^{(1)} appears linearly (3), a common analytic prefactor λ(c) is produced, harmless.

Rule HOM, step by step.
- The identity χ_{lu}(c)φ(X) = σ_{lu}φ(|χ_{lu}(c)|X) is exact for positively homogeneous φ (two slopes, φ' two-valued). Choosing Ξ_{lu} = d_{lu}(c)X_{lu} as the carrier changes D_j → d D_j and the means of later coordinates by analytic factors 1/d: legal in the (C1)(C2) chain. Every non-polynomial read of the column coordinate is then of Ξ itself: φ(Ξ) in the slot, φ'(X) = φ'(Ξ) (scale invariant), a = φ(Ξ)/d (analytic scalar × c-free). Forward kernel output F^L(c; r) = E_s[Q0(G)·a]: the outer r enters only through the finite pattern A(r) ∈ {α, 1}^{(t+1)B} and v0; inner chain c-free up to analytic scalars. ✓. Q0(G) = sign(v0)Q0(g) needs v0 common to all slots (v frozen) ✓.
- "What does it need from own fresh column coordinates?" (answer for the record): (a) every column coordinate X_{lu}(s) (all steps l, all tokens u) is a separate chain coordinate with a nonzero Cholesky pivot given earlier coordinates, so each can be rescaled by its own d_{lu}(c); for L = 1 the columns at different steps share the same input coordinate plus bounded shifts (no new pivot), and for duplicate tokens (identical inputs) tokens share a coordinate: both fail. (b) The pivot at each step must be nonzero: a removal function at every (l,u), including the new Z-part of step l ≥ 1 (the update of the previous layer must actually change the input). (c) χ_{lu}(c0) ≠ 0 with constant sign (σ_{lu}); a zero of χ_{lu} at c0 is a removal. B1 states (a) but not the duplicate-token case nor (b) beyond "nonzero pivots".
- Transposed outputs: F^T(c; s) = E_r[Q0(G(r,s))δ'(r)] is NOT a c-free function of Ξ(s): δ'(r) contains row factors φ'(h^{(1)}(r)) (CF reads of row carriers, whose means carry bounded c-dependent shifts) and the row law (covariance) is c-dependent. What is true and enough: F^T = Σ_pattern w_pattern(c)G̃_pattern(Ξ(s)) with w_pattern(c) analytic row-side expectations (orthant/cdf-type probabilities of nonsingular Gaussians, analytic by Lemma D), G̃ c-free and bounded. Then Ż(s) is a bounded holomorphic shift in the mean of the backward carrier. The proof must say this; "G̃ c-free" is wrong. Must-fix.
- Hypotheses not stated in the table row: Adam ε = 0 (the engine's AdamW uses a relative or absolute ε: relative ε is open in HOM, B1 §6(5)); v frozen (HOM does not cover a trained readout: with SGD-trained v, ROT covers only B = 1, k = 2, and k ≥ 3 or B ≥ 2 is OPEN even for relu); L ≥ 2. The row says "any B, any k" without "v frozen" in the claim cell of the verdict table (it is in the hypothesis list in R2b.2). Add to the table.
- NA: finite-n kernel zero set for relu is structural ({all φ(Ξ_{lu}) = 0}); fine.
- Grade: forward part CORRECT, transposed part CONDITIONAL on the repair above; "PROVED (modulo W1 Lemma D)" should read "PROVED for v frozen, ε = 0, L ≥ 2, nonzero pivots at all (l,u), distinct tokens, modulo W1 Lemma D and the chain hypotheses".

Retraction. The retraction is right for slots using their own variables (L ≥ 2): c enters only via scales and the ratio τ = χ12/χ11, there is no rank-drop locus. It does not apply when columns share a coordinate (L = 1): then (F_{0u}, F_{1u}) are two functions of the same Gaussian and the map X ↦ (l0, l1)(c) has a moving isolated zero (still smooth, probably harmless, not proved).

Must-fix B1 (2b): (1) 3.8(3): replace "affine in η_v(c) with c-free coefficients" by the CF statement; (2) HOM transposed output: restate as Σ_pattern w(c)G̃(Ξ) (see above) and prove w analytic; (3) HOM table row: add "v frozen, ε = 0, L ≥ 2, distinct tokens, nonzero pivots at all (l,u)"; (4) §4.1/§R2b.4 "what remains open is exactly" must be restated (see (b) below); (5) the E1 calculus must receive HOM, LD, GS (R1 X5 asked for them; only K0, ROT, G were added).

### R2b.D E1_typing.md

| Claim | Grade |
|---|---|
| Lemma NA-K (repaired: κ_j(x_{<j}), latest nonzero coefficient) | CORRECT |
| S6 K0 | CORRECT as a restatement of B1 Lemma Q cell |
| S6 ROT | CONDITIONAL: the "Content" line repeats the retracted error |
| S6 G | CORRECT (single read, explicit congruence) |
| Checker completeness w.r.t. B1 | INCOMPLETE (no LD, GS, HOM, a1) |

NA-K repaired: E_j = {κ_j ≠ 0, κ_i = 0 for all i > j in J0}; on E_j the later terms vanish; A_j = {κ_jx_j + s_j(x_{<j}) = 0, κ_j ≠ 0} is a single point in x_j for fixed x_{<j}; Fubini. The set E_j depends on x_j through later κ_i, but only the inclusion E_j ∩ {G = 0} ⊂ A_j is used, so this is fine. The application (κ_{lu} = φ'(X^f_{i,l,ξ_u}(r))φ(X^f_{i-1,l,ξ_u}(s)), coordinates Y_{lu}) respects program order (forward of step l precedes backward of step l). CORRECT. The sign slip in §4(c) is fixed (summary row 5; I did not re-read the line).

S6 ROT: the sentence "the factor η_v(c)/η_v(c0) drops out by homogeneity (Re > 0, small argument)" (§2.1 ROT Content) is the same false statement B1 retracted: the slots carry different factors (μ(c) on slot 0, λ(c)χ1(c)/χ1(c0) on slot 1), so nothing drops out by homogeneity; Lemma Q handles per-slot relative scalars. Must-fix: delete the clause. S6 K0 "χ_l depends only on l (B ≥ 2 with c-free ratios)" fine. The §8 and S6 statements "B ≥ 2 kernels on W_L: not derivable by CD+RW, K0 or ROT" are now outdated for homogeneous φ (HOM) and for (PR)/(cone) (a1): either add HOM and a1 as S6 rules (HOM: need the pivot-per-(l,u) side conditions) or say "proved in B1, not in the checker". Likewise LD (input layer) and GS (Gaussian-slot rule) are missing.

### R2b.E Overall verdict on the two questions

(a) O2, joint reads at P ≥ 2 with tilt, SiLU: **genuinely open; J3 does not extend to SiLU.** J1 and J3 are rigorous but only for non-primitive Φ (lacunary, or trigonometric of unbounded exponential type, with M ≡ 1, S = id); they show that NO hypothesis "analytic and polynomially bounded on a strip", nor "band-limited", closes joint reads, and that (CS)+(G-Γ) is the only rule that proves analyticity for every Φ. For SiLU the evidence now leans toward analyticity for one hidden pair: A2's Rule J, once rewritten with the substitution x = ρ0 s/ρ (my check above), gives a short, plausible proof for two SiLU/SiLU' reads of ONE hidden pair (B = 1 at the training position), with fresh noise needed only to dodge poles; the incompatibility with J3 is only apparent (J3's anchor grows exponentially in the sector). It is not proved (complex-parameter K0 bounds and pole dodging unfinished). The release program is not covered: with P ≥ 2 every position is a training position, so there are P hidden pairs and the reads are X_r = Σ_u κ_ru Q_u with non-proportional Q_u: the pencil case, for which neither A1 (no congruence unless (CS)+(G-Γ)) nor A2 (no joint Gamma density) has a rule. So the theory should report these integrals as UNDETERMINED (as A1 §8.6 does), with "Rule J (A2) at P = 1, two reads" as the candidate next theorem.

(b) Is the open O1 cell exactly "shared-coordinate rows × non-homogeneous φ × B_eff ≥ 2"? **No; it is the main open cell for the release SiLU models with the readout frozen, not the whole of O1.** What B1 proves leaves open at least: (i) that cell (a2/R2b.3, smooth φ, B_eff ≥ 2, v frozen, ε = 0); (ii) any φ with a TRAINED shared readout at B ≥ 2, and at B = 1 for k ≥ 3 (b2, e2): HOM requires v frozen, so homogeneous φ with trained v is open beyond ROT (k = 2, B = 1); (iii) HOM's own gaps: relative ε (the engine's Adam descriptor), L = 1 (columns share one coordinate, e.g. each MLP's single hidden layer read by its top matrix), duplicate tokens; (iv) B = 1 cells f2 (SiLU/GELU input layer), f4 (weight decay on a φ-fed input layer), f5 (SGD with independent lrs on U, b), d2 (Lion with mixed signs, smooth φ), g2 (LM head and embedding kernel with repeated tokens: = a2), g1's (H-stack) for causal masks. So the correct description is: rows that share one coordinate (readout/LM head) OR a φ-fed layer read at two c-scales, crossed with the failure of both absorptions (homogeneous column scaling, own-row carriers, Gaussian columns).

### R2b.F Items I did not verify
Complex-parameter K0 bounds (A2 Rule J gap (i)), CM11 and W5 §3.6 beyond Round 1, the engine claim "(H) holds for the release SwiGLU" (hypothesis), HOM for abs and leaky relu beyond the two-slope remark, E1 §4(c) sign fix, anything in E2/E3 beyond Round 1.
