# E1 — repaired typing rules (G1), M1(e) / M3a re-derived, removal functions, checker specification

Nothing run, checked out or committed. Cited facts: Theorem A / Cor A / Cor A′ (RESULT §2, refereed by W9, W10, the dichotomy referee), Lemma Z, NA-independence,
Property Γ (external), W1 Remark 2.1, W1 §4(a), W6 E3, P450 T2 Thm 4.4 (quoted via RESULT §4, not re-checked). Everything else is proved here.

## 0. Verdicts

| # | Claim | Verdict |
|---|---|---|
| 1a | Rules CD (carrier declaration) + RW (rewrite to a c-free tree) + CFB (Borel closure, slopes) + LIN + HP + OUT replace T10/PC; Theorem S: every derivation yields (C1), (C2), the radius condition, CF arguments, and integrands to which Cor A applies | PROVED (§2–3), modulo Thm A/Cor A′ and Γ |
| 1b | "c-free slope in front of a carrier" (S1) needs no lemma; "scale depending on earlier variables" (S2) is never needed and is excluded; E3 shows what goes wrong | PROVED (§1) |
| 1c | Each side condition of Theorem S is needed | PROVED by six hand-checked counterexamples (§4) |
| 2a | M1(e) derives under the new rules, line by line | PROVED (§5.1) |
| 2b | M3a derives, given ND_b, the gradient-scale removal and NA-K (§6) | PROVED (§5.2) |
| 2c | "No coordinate is used twice" | REFUTED as worded (X_{lu} is read by every A_{k′}(x), k′ > l, all x); PROVED in the form "after rewriting, every occurrence of a coordinate in a non-polynomial argument is through its own carrier with a c-free coefficient" |
| 3a | Backward-pivot removal for every W_{i+1}ᵀ family | PROVED (§6.1) |
| 3b | Relative-ε scale removal, bound \|√(Σbg²)+ε̃S\| ≥ Re(ε̃S) | PROVED, with a counterexample at S(c₀) = 0 (§6.2) |
| 3c | NA Fubini line for kernel reads | PROVED (§6.3) |
| 4 | Checker: syntactic vs semantic split, certificate data, Lean-style soundness statement, complexity, undecidable parts | specified (§7); soundness statement follows from Thm S + Thm B; Lean proof not attempted |
| 5 | Lemma NA-K repaired (κ_j(x_{<j}), latest nonzero coefficient); §4(c) sign fixed; K0, ROT, G added as checker obligations in their proved cells (§2.1); LIN marked necessary; complexity qualified | revised after the referee |
| — | Completeness of the syntactic c-freeness test; kernels with B ≥ 2 or k ≥ 3 on W_L / v | OPEN (§8) |

## 1. What failed in round 1, and the two notions of slope

T10 groups the non-polynomial arguments by their latest coordinate N_j and asks (PC) α_V = β_V D_j with β_V a **number** and m_V − β_V m_j c-free.
M1(e) has A_{k′}(x) = x̃·X_U − Σ_{l<k′,u} θ_{k′lu}(ξ_u·x+ρ) φ′(A_l(ξ_u)) X_{lu}: the coefficient of X_{lu} is a c-free Borel *function of earlier
carriers*, many carriers sit in one argument, and W2's own proof says "no PC grouping is involved". The rule actually used was never written. It is:
(CD) declare, for each fresh coordinate, a carrier equal to a scaled whole vector, whatever its shift; (RW) check that every non-polynomial argument,
rewritten through the carriers, contains no c-dependent coefficient; (CFB) c-free Borel maps of carriers (slopes included) are CF.

**Two notions the round-1 text mixes.**
- **(S1) slope in an argument:** M(X_{<j})·X_j, M c-free Borel. This is a c-free Borel function of X. It changes no chain data and needs no lemma. Its only
  cost is growth (§2, LIN): M must be bounded (φ′) or polynomial if the product enters a shift.
- **(S2) slope in a scale:** a carrier X_j = D_j(c)M_j(X_{<j})N_j + m_j. Theorem A as refereed has D_j(c) only; W1 Remark 2.1 allows a scalar M_j and divides the
  shift envelope by |M_j|.

**Prop 1.1 (PROVED).** (a) Declaring carriers as unslope'd whole vectors (CD below: V_j = P_j(c)N_j + μ_j with P_j a deterministic analytic matrix, X_j = S_j(c)V_j + n_j)
makes D_j depend on c alone, so Remark 2.1 is never invoked. (b) If one insists on X = M(y)·(DN + m′) with M ≠ 0 Borel c-free, put X′ := DN + m′ (a valid
chain block, same D) and X = M(X_{<j})X′ is CF given X′: S2 reduces to S1. (c) If the shift is not multiplied by M the chain is invalid: W6 E3 (X₂ = qN₂ + cX₁,
q = 1/(1+X₁²), H = relu(x₂); I(c) = E[qΨ(cX₁(1+X₁²))], coefficients of c^k grow like (k/2)^k, radius 0, C^∞ but not analytic at 0; W6's hand check, the reduction
relu(qN+cX₁) = q·relu(N+cX₁/q) re-checked here). In a TP program the pivot of a matrix family is a deterministic scalar, so a fresh Gaussian times a random slope
(δ = φ′(h)⊙g) is never itself a block: the block is g, and the slope is S1.

## 2. The calculus

**Setting.** C ⊂ U open connected, c₀ ∈ C. 𝒜 = real-analytic functions on C ("atoms": earlier scalars, constants of U, data constants). Each atom carries a kind:
*data* (locally constant in c: numerals, β's, ρ = η_b/η_U if η_b := ρη_U with ρ fixed, labels, inputs) or *c-atom*. Base blocks N_j ∈ ℝ^{K_j} independent N(0, I).

**Terms.** t ::= N_{j,i} | a ∈ 𝒜 | t+t | t·t | B(t̄) | B•(t̄) | F(t̄), where
- B: c-free Borel with a growth degree d_B (|B(y)| ≤ C(1+|y|)^{d_B}; d_B = 0 means bounded): φ, φ′, sign, relu, Q₀, Lion, indicator maps;
- B•(c; y): an *HP node* (holomorphic-parameter map): Borel in y, holomorphic in c on Δ(c₀,R_B) for each y, real on reals, |B•| ≤ C(1+|y|)^{q_B}, with its own
  data (descriptor lemma: SS for strip-holomorphic φ, relative-ε in §6.2);
- F: an *outer atom* F(c, ρ) = ∫ H(c, ρ, x_s) ρ_c^{pre}(x_s) dx_s with H of growth (1+|ρ|)^0(1+|x_s|)^{q₂}, typed by Cor A′ on the prefix chain (OUT below).
A **position** is an argument of B, B• or F. All other occurrences are polynomial/linear.

**(CD) Carrier declaration (block j, program order).** Data: P_j, S_j ∈ 𝒜^{K_j×K_j}; terms μ_j, n_j in N_{<j}; V_j := P_jN_j + μ_j is the vector the program creates
(Ẑ^{Wx} + Ż, or an init block); X_j := S_jV_j + n_j. So D_j = S_jP_j, m_j = S_jμ_j + n_j. Side conditions:
 (CD-a) det P_j(c₀)·det S_j(c₀) ≠ 0 (removal functions det P_j, det S_j);
 (CD-b) σ(m_j) is typed CH₁ (LIN) — no other condition on how m_j depends on c;
 (CD-c) μ_j, n_j involve only blocks < j (program order).
The substitution σ is recursive: σ(N_j) := D_j⁻¹(X_j − σ(m_j)), with σ(m_j) obtained from m_j by σ on N_{<j}.
(The old group criterion PC is the special case n_j := m_j − S_jμ_j.)

**(RW) / (CFB) CF-typing.** t ⊢ CF if the normal form nf(σt) is a c-free tree: nf is the normal form in the commutative algebra over the field 𝔽 = Frac of polynomials in atoms, with leaves X-coordinates and
*nodes* B(nf(args)), B•(nf(args)), F(nf(args)) treated as opaque variables after their arguments are normalised; t is CF iff all coefficients lie in the subfield
generated by data atoms, no B• / F node occurs, and every B node has CF arguments (recursively). Slopes are the B nodes: M(X_{<j})X_j is a monomial (M-node)·(X_j).

**(LIN) growth and CH.** t ⊢ CH_q if every monomial of nf(σt) has coefficient in 𝔽 whose denominators are products of det P_j, det S_j, det D_j and other atoms
nonvanishing at c₀, every node has CF arguments (B), CF arguments (B•, F), and the growth degree of every monomial is ≤ q, where deg X = 1, deg a = 0, deg(B(t̄)) = d_B·max deg t̄ with d_B = 0 giving 0 (bounded),
degrees add under products, deg B• = q_B·max deg t̄, deg F = 0 (bounded). Hence Bdd·CH₁ ⊂ CH₁ and Lin·Lin = CH₂ (never allowed in m_j: this is O2).

**(OUT)** F(c, ρ(r)) is typed CH₀ on the enclosing chain if the row variables ρ(r) are CF in the enclosing chain (RW) and its integrand H(c,ρ,x_s) is typed CH_{q₂} on the
prefix chain of the s-copy with |H| ≤ C(1+|x_s|)^{q₂} uniformly in ρ (q₁ = 0).

T1–T9, T11–T14 of W2 §1.3 are unchanged; T10 is replaced by CD+RW; T9 (Lemma SS) is the HP instance with B•(c;y₀,y₁) = φ(y₀ + δ(c)y₁), y₁ bounded.

### 2.1 Rules proved elsewhere this round (B1, A1), as checker obligations

CD+RW cannot type a coordinate read at c-dependent relative scales. Three further rules do, each only in the cell its source proves. K0 is an HP node (so Theorem S covers it); ROT and G change the integration coordinates and are **not** instances of Theorem S: their soundness is B1 §3.4 and A1 §3.1, not re-proved here. Anything else of this shape is **not derivable by CD+RW**.

**K0 (per-slot relative scalars in a degree-0 homogeneous kernel; B1 Lemma Q, §3.2).** Node: Q₀(G) = Σa_lG_l/(Σb_lG_l²)^{1/2}, all b_l > 0 (necessary: slots carrying the support must have b_l > 0), or the relative-ε kernel with S²(c₀) > 0 (§6.2).
- *Syntactic:* nf(σG_l) = v·χ_l·F_l for every slot, with the *same* real CF factor v (a carrier, e.g. X_v), F_l a c-free tree, χ_l a c-atom depending only on l (one scalar per slot: B = 1, or B ≥ 2 with c-free ratios χ_u^{(l)} = κ_l(c)χ̄_u^{(l)}). The coefficient test is RW's, applied to G_l/(v·F_l) per slot.
- *Semantic (witness at c₀):* χ_l(c₀) ≠ 0 (already a removal function of M1), σ > 0 for relative-ε. A slot with χ_l ≡ 0 on the component is dropped.
- *Content:* Q₀(vχF) = sign(v)Q₀((χ_l(c)F_l)_l); the slot vector lies in the sector {|z_l − x_l| ≤ ε|x_l|}, ε ≤ 1/8, x_l = χ_l(c₀)F_l, where Q₀ is holomorphic with |Q₀| ≤ (9/8)√2(Σa²/b)^{1/2} (Lemma Q, including slots with x_l = 0). So Q₀ is a bounded HP node with c-free sign factor, usable in OUT with q₁ = 0. Cells: top matrix W_L, v frozen, B = 1, any k and history; Adam on v (slot χ_l·φ(X^f)), B = 1, any k.
- *Not covered:* B ≥ 2 with cancelling signs or c-dependent ratios (B1 a2 OPEN); (PR)/(cone) of B1 a1 are not restated; sign of a combination Σw_lG_l with mixed-sign F_l (Lion, B1 d2 OPEN).

**ROT (rotation of one shared coordinate; B1 Prop ROT, §3.4). Restricted to the cell B1 proves:** W_L under Q₀ (or relative-ε), **k = 2** (history ≤ 2), **B = 1**, readout v trained by SGD ± wd, v⁽¹⁾ = s·v₀ − γ, γ = η_vχ₀a₀ with χ₀, a₀ c-free (f⁽⁰⁾ = 0 by IND), s = 1 − λη_v > 0, c entering γ only through η_v. Slots: G₀ = χ₀F₀v₀, G₁ = χ₁(c)F₁(sv₀ − γ).
- *Syntactic:* exactly this slot pattern; v₀ read in non-polynomial positions only through these two slots.
- *Semantic:* χ₁(c₀) ≠ 0, η_v > 0, 1 − λη_v > 0.
- *Content:* substitute v₀ = μ(c)u, μ = η_v(c)s₀/(η_v(c₀)s(c)); then s(c)v₀ − γ(c) = (η_v(c)/η_v(c₀))(s₀u − γ₀), so each slot is an analytic scalar times a real c-free quantity (K0 form; per-slot relative scalars, Lemma Q, not homogeneity: lead edit after R1 round 2b), and Theorem A is applied in the coordinates (u, x). Depends on W1 Lemma D; B1 flags the interaction with Adam on lower matrices and U as not re-checked line by line.
- *Not covered:* k ≥ 3 (two independent c-dependent scalars χ₁(c), χ₂(c) in one slot; B1 b2 OPEN), B ≥ 2.

**G / Q (hidden Gaussian vector with y-independent congruence; A1 Theorem Q, Rule G; single read only).** A non-polynomial argument V = a(y) + gᵀQ(c,y)g + ℓ(c,y)ᵀg (plus a fresh-noise term with scale ≠ 0 at c₀ if A(c)a′ appears) in a hidden g ~ N(0,I) independent of the chain and read polynomially elsewhere, such that Q(c,y) = P(c)ᵀQ(c₀,y)P(c), ℓ(c,y) = P(c)ᵀℓ(c₀,y) with **one holomorphic invertible P(c) independent of y**. Then g is replaced by u = P(c)g, whose covariance P Pᵀ is moved into the Gaussian density (Lemma 1.4 sector bound), and the integral is holomorphic (Theorem Q + Cor A′).
- *Syntactic:* the quadratic/linear pattern with the congruence solvable by an explicit P (gate: P = diag(p₁,p₂), p₁ = (λr/(λ₀r₀))^{1/2}, p₂ = λ/(λ₀p₁)); g occurs outside V only polynomially.
- *Semantic:* λ(c₀) ≠ 0, r(c₀) ≠ 0, det P(c₀) ≠ 0 (removal functions of the cell).
- *Necessary:* P independent of y; g hidden (A1 E2); r₀ ≠ 0 in the gate model (A1 E-G3).
- *Not covered:* several jointly read points whose ratios K_{ru}(c)/K_{ru}(c₀) depend on r (A1 E-G4: false for general Φ), batch cells needing (CS),(G-Γ) (A1 Theorem G2/G3, not restated), SiLU gates.

## 3. Theorem S (soundness)

Notation: Δ(c₀,R) polydisc in ℂ^p. 𝓗_q(Δ; ℝ^m) = {h : Δ×ℝ^m → ℂ, jointly Borel, h(·,y) holomorphic and real on real c, |h| ≤ C(1+|y|)^q on Δ×ℝ^m, R independent of y}.

**Theorem S.** Suppose blocks 1..J carry declarations satisfying (CD-a,b,c) at c₀, and let H be a term all of whose positions are CF after σ (RW) with nf(σH) typed CH_q. Then
 (i) there is R > 0 with D_j holomorphic on Δ(c₀,R), D_j(c₀) invertible, m_j ∈ 𝓗₁(Δ(c₀,R); ℝ^{K_{<j}}): the chain satisfies (C1), (C2);
 (ii) there is R₁ ≤ R with sup_{Δ(c₀,R₁)}‖D_j − D_j(c₀)‖ ≤ 1/(8‖D_j(c₀)⁻¹‖) for all j (Theorem A's radius condition), D_j(c) invertible with ‖D_j(c)⁻¹‖ ≤ 2‖D_j(c₀)⁻¹‖ there;
 (iii) every t ⊢ CF equals T(X) for a c-free Borel T: t̂(c,x) = T(x) for all real c ∈ B(c₀,R₁), all x; every t ⊢ CH_q has t̂ ∈ 𝓗_q(Δ(c₀,R₁));
 (iv) Ĥ ∈ 𝓗_q, and I(c) = E[H(c,N)] = ∫Ĥ ρ_c dx is holomorphic on Δ(c₀,ε₁) for the ε₁ of Cor A, hence real-analytic near c₀; outer atoms are holomorphic on Δ(c₀,ε₁) uniformly in ρ (Cor A′).
 Here t̂(c,x) := ⟦t⟧(c, N̂(c,x)), N̂_j(c,x) := D_j(c)⁻¹(x_j − m_j(c,x_{<j})).

*Proof.* **Step 0 (algebra).** 𝓗_q·𝓗_{q′} ⊂ 𝓗_{q+q′}; sums and products with a holomorphic bounded function (atoms are real-analytic on C, hence holomorphic and bounded on a small polydisc around c₀) stay in 𝓗_q;
c-free Borel T with |T| ≤ C(1+|x|)^q lies in 𝓗_q; for B with |B| ≤ C(1+|y|)^{d_B} and CF T, B∘T is c-free Borel of growth d_B·deg T; for a B• node with CF arguments, B•(c, T(x)) ∈ 𝓗 by the descriptor;
F(c, ρ(x)) ∈ 𝓗₀ by Cor A′ (ε₁ depends on the prefix chain only, not on ρ).
**Step 1 (induction on j for (i), (ii)).** Suppose blocks < j satisfy (C1),(C2) on Δ_{j−1} and the radius condition on Δ(c₀,R_{j−1}) (Lemma R below). Then N̂_i(c,x) = D_i⁻¹(x_i − m_i) ∈ 𝓗₁(Δ(c₀,R_{j−1})) for i < j (D_i⁻¹ bounded holomorphic;
bounded·linear). Hence σ(N_i) ∈ 𝓗₁, so σ(m_j) = σ(S_jμ_j + n_j) is a term whose CH₁ typing (CD-b) gives, by the structural induction of Step 3, m̂_j ∈ 𝓗₁(Δ(c₀,R_{j−1}′)) after one more shrink. D_j = S_jP_j is analytic with D_j(c₀) invertible by (CD-a). So block j is valid.
**Lemma R.** If D_j is holomorphic on Δ(c₀,R) with D_j(c₀) = D₀ invertible, then by continuity there is R₁ with ‖D_j(c)−D₀‖ ≤ 1/(8‖D₀⁻¹‖) on Δ(c₀,R₁); then ‖D₀⁻¹(D_j−D₀)‖ ≤ ⅛ and the Neumann series gives invertibility and ‖D_j⁻¹‖ ≤ (8/7)‖D₀⁻¹‖. J is finite, so one R₁ serves all j.
**Step 2 (inversion).** For real c ∈ B(c₀,R₁) the map N ↦ X(c,N) is triangular and bijective with inverse N̂; so X(c, N̂(c,x)) = x.
**Step 3 (typing is semantic).** By structural induction on nf(σt): leaves x_i ∈ 𝓗₁; coefficients are holomorphic quotients with denominators nonvanishing at c₀ (shrink R₁); nodes as in Step 0; polynomial combination by Step 0. Degrees follow LIN. This gives the CH half of (iii).
**Step 4 (CF).** nf is computed by identities of the algebra, each valid as a function identity wherever all denominators are nonzero. The denominators that arise are det S_j, det P_j (from D_j⁻¹) and atoms already denominators in t; all are nonzero on B(c₀,R₁) (shrink R₁).
So t̂ = ⟦σ-substituted t⟧ equals the tree nf(σt) pointwise in (c,x). If nf(σt) is a c-free tree its value is a c-free Borel function of x (a composition of c-free Borel nodes and polynomials with data coefficients). This is the CF half of (iii) and gives the essential cancellation: for an argument h = πN + μ with S = 1, σ(h) = πD⁻¹(X − σ(μ)) + σ(μ) = X, because πD⁻¹ = 1 in 𝔽 and σ(μ) appears with opposite signs in identical normal form (nodes and outer atoms inside μ are the same opaque variables).
**Step 5 (iv).** Ĥ = ⟦H⟧(c, N̂(c,x)) is typed CH_q so Ĥ ∈ 𝓗_q on Δ(c₀,R₁); E[H(c,N)] = ∫Ĥ ρ_c dx by the triangular change of variables; Cor A applies (hypotheses (C1), (C2), (C2h), |Ĥ| ≤ C(1+|x|)^q, radius condition by (ii)). ∎

**Corollary S′.** One certificate (declarations as analytic expressions, RW identities in 𝔽) is valid on the whole component of the good set containing c₀: RW identities are identities in c, and denominators are removal functions, nonzero on the component. This is why "pattern constant on components" holds, and why a witness is needed only at c₀ (§7).

**Hypotheses.** (CD-a), (CD-b) with Tier-1 growth, (CD-c), RW with c-free coefficients, bounded HP shifts, OUT row variables CF: each necessary (§4). LIN (no Lin·Lin, i.e. no product of two unbounded vectors, in any m_j) is **necessary**, not for convenience: it is O2, and §4(b) is the counterexample (a quadratic shift). Polynomial growth of the Borel nodes in positions: for convenience (Theorem A* needs only (E)). K_j = 1 for matrix families; init blocks (K_j = d+1) take S_j diagonal in the engine; non-diagonal S_j is allowed by the proof.

## 4. Each side condition is needed (counterexamples, checked by hand)

**(a) CD-a: D_j(c₀) singular.** X = cN, H = min(|x|,1): I(c) = E min(|c||N|,1) is even, and I(c)/c = E min(|N|,1/c) ↑ E|N| = √(2/π) as c ↓ 0, so I′(0⁺) = √(2/π), I′(0⁻) = −√(2/π). Not differentiable. (This is the removal of π_j = 0, χ_u^{(l)} = 0, η = 0; S_j = η_Uχ_u^{(l)}.)
**(b) CD-b: superlinear shift.** X₁ = N₁, X₂ = N₂ + cX₁², H = 1{x₂ > 0}, everything else holds (D ≡ 1, H bounded c-free): θ(c) = P(N₂ > −cN₁²) = EΦ(cN₁²). Φ^{(j)} is bounded, so θ^{(j)}(0) = Φ^{(j)}(0)E N^{2j} by dominated convergence;
with Φ(s) − ½ = Σ a_k s^{2k+1}, a_k = (−1)^k/(√(2π)2^k k!(2k+1)), the coefficient of c^{2k+1} is a_k(4k+1)!!. Ratio of consecutive absolute coefficients = (4k+5)(4k+3)(2k+1)/(2(k+1)(2k+3)) ~ 8k → ∞: radius 0, so θ (C^∞) is not analytic at 0. (W1 §4(b), CE-3b is the same mechanism.)
**(c) RW: a c-dependent coefficient in a non-polynomial argument.** One carrier X = h ~ N(0,1), arguments A = h + c and A′ = −h + c, H = relu(A)relu(A′) (CE-3a). For c ≤ 0 the supports {h > −c} and {h < c} are disjoint so θ(c) = E[relu(h+c)relu(c−h)] = 0; for c > 0 it is > 0 (positive on |h| < c). An analytic function vanishing on (−∞,0] is ≡ 0, so θ is not analytic at 0. No S_j, n_j makes both CF: X := S h + n has A = S⁻¹(X−n) + c, A′ = −S⁻¹(X−n) + c, and the c-atoms cannot both cancel.
Scale version: A = N − 1, A′ = cN − 1, g(c) = E[(N−1)₊(cN−1)₊]. For c ≥ 1, g = g₊(c) := ca − b (a = E[N(N−1)1_{N>1}], b = E[(N−1)1_{N>1}]). For c < 1, g₊ − g = +E[(N−1)(cN−1)1_{1<N<1/c}] = −(1−c)³φ(1)/(6c²)·(1+O(1−c)) < 0, since (N−1)(cN−1) = −s(1−c−cs) < 0 there (n = 1+s: ∫₀^{(1−c)/c} s(1−c−cs)ds = (1−c)³/(6c²)).
So g ≠ g₊ on the left, g = g₊ on the right: not analytic at c = 1.
**(d) D depends on earlier variables (S2).** W6 E3 (§1, Prop 1.1(c)).
**(e) HP side condition: a bounded c-shift of a non-strip-analytic map.** Y ~ N(0,1), f(c) = E relu(Y + c·sign Y). For c > 0: relu(Y−c) = 0 on Y < 0, so f = E[(Y+c)1_{Y>0}] = φ(0) + c/2. For c = −t < 0: f = E(Y−t)₊ + ∫_{−t}^{0}(y+t)φ(y)dy. d²/dt² of the first is φ(t), of the second is φ(−t), so f″(0⁻) = 2φ(0) while f″(0⁺) = 0: not C², not analytic. So bounded shifts require φ holomorphic on a strip (tanh, sigmoid, softplus, SiLU, GELU), not relu / sign.
**(f) HP relative-ε: S(c₀) = 0.** I(c) = E[|g|/(|g|+|c|)], g ~ N(0,1) (the kernel Q = |g|/(|g|+ε̃S) with S = |c|): I = 1 − |c|E[1/(|g|+|c|)] and E[1/(|g|+t)] ≥ 2φ(1)ln((1+t)/t) → ∞, so I′(0⁺) = −∞.
**(g) Radius.** D(c) = c, c₀ = 1, R = R₁ = 2, m = 0, H = |x|: I(c) = √(2/π)|c| is not analytic at 0 ∈ Δ(1,2) (W10 #1). Lemma R shows the rules always yield a valid R₁; the example shows R₁ must be chosen, not assumed.

## 5. M1(e) and M3a against the new rules

Blocks in program order: B_U (init, K = d+1), B_v, B_{b_i}, then per step l: forward blocks F_{i,l,x} (each *distinct* input of W_i), backward blocks B_{i,l,u} (i = L..1). Notation as W2 §4.

### 5.1 M1 (SGD ± hb ± wd on hidden matrices and v; no wd on U, b; η_b = ρη_U, ρ and β data)

| step | object | declaration (S, n) | rule | side condition used |
|---|---|---|---|---|
| a | B_U: V_U = diag(σ_U..σ_b)N_U | S = I, n = 0, D = diag σ | CD | CD-a: σ > 0 (domain) |
| a | A₀(x) = x̃·V_U | — | RW: σ(A₀) = x̃·X_U, coefficient x̃ data | c-free coefficient |
| b | F_{i,l,x}: V = h_i^{(l)}(x) = s_lπ^f N^f + μ | S = 1, n = 0 | CD | CD-a: ϖ^f_{i,l,x}(c₀) > 0; s_l = Π(1−λη) > 0 (domain) |
| b | μ = s_l ΣL_{ts}N_s + s_lŻ − Σκ⟨a,a′⟩δ + b-terms | — | CD-b via LIN: N_s ∈ CH₁ (Lemma N); Ż = Σγ·φ(X^f_{i−1}) (Z^y CF, Lin: φ Tier-1); δ_i = φ′(X^f)·g_i is Bdd·CH₁ (i < L); δ_L = v^{(l)}φ′(X^f) is CH₁·Bdd (v^{(l)} = affine in X_v and Lin a_L's with analytic coefficients) | γ, κ, ⟨·,·⟩ analytic atoms (Γ, T1); φ′ bounded, φ linear growth |
| b | arguments φ(h), φ′(h) | — | RW: σ(h) = πD⁻¹(X^f − σ(μ)) + σ(μ) = X^f | none beyond CD |
| c | v, b_i: init blocks, K = 1, S = 1 | — | CD; never a position (only inside m's and polynomial factors) | — |
| d | B_{i,l,u}: V = g_{i−1}^{(l)}(u) = s_lπ^bN^b + μ_b | S = 1 for i ≥ 2; S = η_Uχ_u^{(l)} for i = 1 | CD | CD-a: ϖ^b_{i,l,u}(c₀) > 0 and (i = 1) χ_u^{(l)}(c₀) ≠ 0, η_U ≠ 0 (domain) |
| d | μ_b = s_lŻᵀ − Σκ⟨δ,δ′⟩a_{i−1}, Żᵀ = Σγ′a_{i−1} | — | CD-b via LIN (a_{i−1} = φ(X^f_{i−1}) or φ(A_l)) | — |
| e | A_{k′}(x) = x̃·V_U − Σ_{l<k′,u} θ_{k′lu}χ_u^{(l)}(η_Uξ_u·x + η_b)φ′(A_l(ξ_u))g₀^{(l)}(u) | — | RW: σ(g₀) = X_{lu}/(η_Uχ_u^{(l)}) − (shift, cancels) so the coefficient of X_{lu} is θ_{k′lu}(ξ_u·x + η_b/η_U)·φ′(A_l(ξ_u)) | θ numerals (β fixed); η_b/η_U = ρ data; no λ on U, b (else the coefficient of x̃·X_U is 1−λη_U); A_l CF by induction on l (A_l precedes) |
| e | A_{k′} lin: \|A_{k′}\| ≤ C(1+\|x\|) | — | LIN (S1 with bounded slope φ′) | φ′ bounded |
| f | moments, Gram entries, f^{(l)}, χ, ρ̄ numerators | — | Theorem S (iv) | integrand typed CH_q, q ≤ 2 |

**2c (the coordinate question).** The literal claim fails: X_{lu} is a position-leaf of A_{k′}(x) for every k′ > l and every x ∈ batch ∪ reads, all at once, and φ′(A_l(ξ_u)) multiplies it; that is harmless because each occurrence has the c-free coefficient above. N^b_{1,l,u} itself enters later carriers only through σ(N^b) inside shifts (CH₁, polynomial position), never in a position. v₀ enters only inside shifts (δ_L, f) and polynomial factors, never a position. The true invariant is the one RW checks: *the normal form of every position has no c-atom*.
Why the round-1 M1′/M1″ stay open: (η_U,η_b) independent leaves the atom η_b/η_U in the coefficient; wd on U leaves 1−λη_U; L = 0 makes X_v the only coordinate, with coefficient η_Uχ_u^{(l)}(c) varying over (l,u).

### 5.2 M3a (Adam / sign / Lion / relative-ε on hidden matrices i ∈ 𝓗 ⊂ {1..L−1}; U, b, v SGD as in M1 or frozen)

Row variables r_u^{(l)} = δ_i^{(l)}(u) = φ′(h_i^{(l)}(ξ_u))⊙g_i^{(l)}(u), columns s_u^{(l)} = a_{i−1}^{(l)}(u).

| step | object | declaration / rule | side condition |
|---|---|---|---|
| 1 | B_{i,l,u} for the fresh coordinate of g_i^{(l)}(u) = W_{i+1}^{(l)ᵀ}δ_{i+1}^{(l)}(u), i ∈ 𝓗 | CD with **S = χ_u^{(l)}**: Y^i_{lu} := χ_u^{(l)}g_i^{(l)}(u); n = 0. (g_i is read nonpolynomially only by W_i's kernel, so no other reader needs a different S.) | CD-a: ϖ^b_{i+1,l,u}(c₀) > 0 (ND_b, §6.1), χ_u^{(l)}(c₀) ≠ 0 |
| 2 | scaled row χ r = φ′(X^f_{i,l,ξ_u})·Y^i_{lu} | RW: χ/χ = 1 in 𝔽; CFB (slope φ′ times a carrier) | — |
| 3 | G_l(r,s) = Σ_u φ′(X^f_{i,l,ξ_u}(r))·Y^i_{lu}(r)·φ(X^f_{i−1,l,ξ_u}(s)) (i = 1: φ(A_l(ξ_u))) | CFB: c-free Borel tree in the carriers of the r- and s-copy of the prefix chain | A_l CF by M1(e) or A_l = A₀ (frozen) |
| 4 | Q_t(G₀..G_t): Q₀, sign, Lion c-free Borel; Q_{ε̃S} an HP node | CFB / HP, bounded by A := (Σa²/b)^{1/2} (§6.2) | relative-ε: σ_l := S_l² > 0 at c₀, ε̃ > 0 analytic |
| 5 | F^i_{k,l}(c,ρ(r)) = E_s[Q_l(G(ρ(r),s))a_{i−1}^{(k)}(s)] | OUT: ρ(r) CF (steps 2–3), integrand bounded·Lin, q₁ = 0, prefix chain | — |
| 6 | forward carrier F_{i,k,x}: h_i^{(k)}(x) = s_kπ^fN^f + s_kŻ − Σ_l η(c)F^i_{k,l}(c,ρ(r)) + … | CD, S = 1; CD-b: F ∈ CH₀, rest as M1(b) | ϖ^f(c₀) > 0 |
| 7 | transposed outputs g_{i−1}: shift −ηΣ_{l′<l}E_r[Q_{l′}(G(r,s))δ_i^{(l)}(u)(r)] | OUT on the r-copy of the prefix chain (blocks of step l′ < l and the backward blocks of step l already created: order L..1); integrand Q·φ′·Y/χ is bounded·Lin with 1/χ analytic | χ(c₀) ≠ 0 |
| 8 | input layer, U under SGD: X_{lu} = η_Uχg₀ | as M1(e) with μ_b ∋ the bounded OUT shift of step 7 | as M1(e) |
| 9 | top matrix i = L: scaled row χ_u^{(l)}v^{(l)}φ′(X^f) | **CD+RW alone fail**: coefficient of the single carrier X_v is χ_u^{(l)} (c-atoms, ratios χ^{(1)}/χ^{(0)} not constant). Passes CD+RW only if all χ are data (linear loss, or k ≤ 1 with f^{(0)} ≡ 0, rule IND, §7). B1's cells T1, T1c, e1 (B = 1, v frozen, any k; Adam on v) and b1, e2 (k = 2, v by SGD) are typed by the extra rules K0 and ROT (§2.1), not by CD+RW | K0/ROT side conditions |

No coordinate N^b_{i+1,l,u} appears in two *different* carriers or with a c-dependent coefficient; the same remark as 2c applies. Adam on the readout v: G_l(a) = Σ_uχ_u^{(l)}φ(X^f_{L,l,ξ_u,a}). For B = 1 the slot is χ_l·(c-free), typed by K0 (§2.1, B1 e1, any k); for B ≥ 2 the c-atoms χ_u^{(l)} multiply distinct Borel nodes, so RW and K0 reject it unless the ratios are c-free (§8).

## 6. Removal functions and hypotheses, with proofs

### 6.1 Backward pivots (ND_b)

For each family Wᵀ_{i} (i = 1..L), inputs δ₁,…,δ_T in program order (step-major, then u), Gram 𝔊_{ab} = E[δ_aδ_b], Δ_t := det 𝔊_{≤t}, ϖ_t := Δ_t/Δ_{t−1}.
**Prop 6.1 (PROVED).** (1) 𝔊_{ab} are real-analytic on the previous good set (moments of CF Borel × CH₁ terms, Theorem S (iv)); Δ_{t−1} = Πϖ_s ≠ 0 there; ϖ_t ≥ 0 (squared L² residual of δ_t on span(δ_s, s<t) times σ_W^{−2}). (2) The pivot π_t = σ_W√ϖ_t is analytic on {ϖ_t > 0}; if ϖ_t ≢ 0 on a component, its zero set is closed and null (Lemma Z); removal function = ϖ_t. (3) If ϖ_t ≡ 0 then δ_t = Σ_{s<t}λ_{ts}δ_s a.s. with λ = 𝔊_{<t}⁻¹𝔊_{<t,t} analytic, Var(Ẑ^t − ΣλẐ^s) = σ_W²ϖ_t = 0, and Ż is linear in Z^δ (regression), so Z^{Wᵀδ_t} = ΣλZ^{Wᵀδ_s} a.s.: no new block. 
**(ND_b), hypothesis of M3a (and of M1):** for every i ∈ {1..L}, l < k, u ≤ B, on every component of the previous good set, either ϖ^b_{i,l,u} ≢ 0, or ϖ^b ≡ 0 *and RW succeeds with the relation substituted*. Example of the second case: duplicate batch points ξ_u = ξ_{u′}, labels differing: δ(u) = δ(u′), and every argument reads them with equal data coefficients, so one block with S := χ_u + χ_{u′} (removal function χ_u + χ_{u′}) works in both M1(e) (coefficient θ(ξ·x+ρ)φ′(A_l) common) and M3a (G_l reads (χ_u+χ_{u′})φ′s g). A relation whose scaled coefficients χ_tλ_{ts}/χ_s are not constant (and not mergeable) is untyped: necessary for this certificate, not refuted.
Necessity of removal (ϖ_t(c₀) = 0 with ϖ_t ≢ 0): §4(a), D = π_t.

### 6.2 Relative-ε: gradient-scale removal

Q_w(y) = Σ_l a_l y_l/(u(y) + w), u(y) = (Σ_l b_l y_l²)^{1/2}, w = ε̃(c)S(c), a_l ∈ ℝ, b_l > 0; S = σ^{1/2}, σ(c) = E[T] with T ≥ 0 a c-free Borel quadratic form in the CF gradient variables (e.g. Σb_lG_l²), so σ is real-analytic on the previous good set (Theorem S (iv)); removal function σ. ε̃ real-analytic, ε̃ > 0.
**Prop 6.2 (PROVED).** If σ(c₀) > 0, there is a polydisc Δ on which Q_{w(c)}(y), for each real y, is holomorphic in c, real on real c, jointly Borel/continuous, with |Q| ≤ A := (Σ_l a_l²/b_l)^{1/2}. So Q_w is a bounded HP node.
*Proof.* σ is holomorphic near c₀ with Re σ > 0 on a small Δ; S := principal root is holomorphic there; w(c₀) = ε̃(c₀)S(c₀) > 0, so Re w ≥ w_* := ½w(c₀) on a smaller Δ. For u ≥ 0 real, |u + w| ≥ Re(u+w) = u + Re w ≥ u + w_* > 0, so Q is a quotient of holomorphic functions with nonvanishing denominator. Cauchy–Schwarz: |Σa_ly_l| ≤ (Σ a_l²/b_l)^{1/2}u. Hence |Q| ≤ A·u/(u+w_*) ≤ A. ∎
Necessary: §4(f) (S = |c| at c = 0; σ = c² is also a non-analytic √ at its zero). If σ ≡ 0 on a component the gradient vanishes a.s. (σ = E[T], T ≥ 0) and the kernel reads an exact structural zero (0/0 := 0): the block is dead, no removal.
Q_{ε̃S} is continuous (the denominator is ≥ w_* > 0 for c real), so NA is vacuous for it.

### 6.3 NA for kernel reads (Fubini line)

**Lemma NA-K (PROVED).** Let X = (X_j) have an everywhere positive density (chain density ρ_c, Lemma CoV). Let J₀ be a finite set of scalar coordinates, **ordered by program index**, j₀ = min J₀, and G(x) = Σ_{j∈J₀}κ_j(x_{<j})x_j + ρ₀(x_{<j₀}), κ_j, ρ₀ Borel (the coefficient of x_j may depend on all *earlier* coordinates, including earlier members of J₀: forward carriers of later steps depend on earlier backward carriers through their means). Then Leb{x : G(x) = 0, κ ≠ 0} = 0, hence P_c(G = 0) = P_c(G = 0, κ ≡ 0) for every c.
*Proof.* For j ∈ J₀ let E_j := {κ_j ≠ 0 and κ_i = 0 for all i ∈ J₀ with i > j} (j is the latest nonzero coefficient); ∪E_j = {κ ≠ 0}. On E_j the terms i > j vanish, so E_j ∩ {G = 0} ⊂ A_j := {κ_j(x_{<j})x_j + s_j(x_{<j}) = 0, κ_j(x_{<j}) ≠ 0} with s_j := Σ_{i<j, i∈J₀}κ_ix_i + ρ₀ a Borel function of x_{<j}. For fixed x_{<j}, A_j is a single point in x_j (the other coordinates arbitrary), so Leb(A_j) = 0 by Fubini in x_j. NA-independence (positive density) transfers null sets to every c. ∎ (The first draft had κ_j(x_{∉J₀}), false in the application; the latest-nonzero-coefficient argument is what makes dependence on earlier coordinates harmless.)
**Application.** i ∈ 𝓗: G_l(r,s) = Σ_uκ_{lu}Y^i_{lu}(r), κ_{lu} = φ′(X^f_{i,l,ξ_u}(r))φ(X^f_{i−1,l,ξ_u}(s)) (steps 2–3 above), coordinates Y_{lu} distinct blocks (merged duplicates add coefficients). A history combination Σ_lw_lG_l (Lion, sign: c-free weights) has the same shape with coefficients w_lκ_{lu}. The discontinuity sets of Q₀ ({G_l = 0 ∀l: b_l > 0}), of sign and of Lion are contained in sets {w·G = 0}. So the atom of the argument is carried only by {κ ≡ 0}, i.e. {φ′(X^f)φ(X^f) = 0 for all u in the sum}. For relu this is the exact structural zero (inactive unit or inactive input: the finite-n gradient entry is exactly 0 on the same event), read identically by P450's convention; for φ with {φ′φ = 0} null it has probability 0. Transposed kernels are the same function G(r,s) integrated over r (positive density on the product chain). So NA holds for kernel reads in M3a; for Q_{ε̃S} it is vacuous. The input-layer relu argument A_{k′} is covered by W9 §1.4.

## 7. The checker the verified core would run

**Inputs.** (1) Program P: instruction list, term DAG, atom kinds (data / c-atom, from the IR: a scalar built only from data atoms is data; linear loss makes χ data; rule IND: E[N_v F(t)] = 0 when N_v ∉ supp(t), supp computed syntactically, makes f^{(0)} = 0), primitive descriptors (d_B, bounded?, strip width, HP data). (2) Per integral a *proposed chain*: for each block in program order (V_j = P_jN_j + μ_j read from the IR; S_j; n_j). (3) Removal list with evaluation witnesses at c₀.

**Syntactic obligations (decidable on the program text; failure = "uncertified: first rejected row").**
 S1 order: supports of μ_j, n_j ⊂ blocks < j (CD-c); V_j has the form P_jN_j + μ_j with P_j free of N and nodes.
 S2 growth: every node of σ(m_j) typed by LIN (degree table); Lin·Lin rejected in m_j.
 S3 RW: for every position of every integral, nf(σ·) has c-free coefficients. Coefficients are rational functions N/D of polynomials in atoms; the test for "c-free" is ∂N·D = N·∂D for every c-atom, i.e. polynomial identity testing on expanded forms (deterministic). Accept a ratio as constant only when the identity is syntactic. Sound, incomplete (atoms may satisfy relations the checker does not know).
 S4 HP / OUT descriptors: argument pattern V₀ + Σδ_q(c)B_q (V₀ CF, B_q bounded CF) for strip maps; relative-ε pattern Q_{ε̃S}; OUT: ρ(r) CF in the enclosing chain, integrand growth.
 S5 NA shape (optional, reported separately): every discontinuous node's argument is G = Σκ_jx_j + ρ₀ with κ ≡ nonzero constant, or κ a product of table-marked structural-zero factors (φ′, φ for relu); else "NA unverified": the conclusion is for the analytic recursion only. Coefficients κ_j may depend on earlier coordinates (Lemma NA-K).
 S6 rules of §2.1, only in their stated cells: K0 slot pattern v·χ_l·F_l with the common factor v and c-free F_l (b_l > 0; relative-ε flagged); ROT exact cell (k = 2, B = 1, W_L kernel, v by SGD, γ's c-dependence only through η_v); G the explicit congruence P(c) for a single read. A node matching none of these and failing RW is reported "not derivable by CD+RW" (uncertified), never silently accepted.
**Semantic obligations (not decidable by the checker; need a witness).**
 E1 each removal function f (det P_j, det S_j, χ-type scales, ϖ^f, ϖ^b, energies, σ for relative-ε, sign-read scalars, Muon Frobenius limits) satisfies f(c₀) ≠ 0: a rational interval enclosure of f(c₀) excluding 0 (C1 computability, W8; witnesses in stage order, since f_i is defined on the good set of stage i−1). This also gives "f ≢ 0 on the component of c₀".
 E2 a block with ϖ ≡ 0: accepted only with the relation substituted and S3 passing; ≡ 0 itself must come from a syntactic identity of normal forms (equal Gram rows), never from a numerical zero.
**Certificate data.** Declarations (S_j, n_j) per integral, removal list in stage order with enclosures, relation substitutions for ≡ 0 pivots, sub-certificates for OUT atoms (prefix chain and row-CF proof), the assumption list (Γ, Tier 1, NA shape). Output per integral: Certified | Uncertified(first rejected row), as the certified coefficient checker does.

**Lean-style soundness statement.**
```
structure Cert (P : Program) where
  decl  : IntegralId → List Decl        -- (S_j, n_j, relation) in program order
  rem   : List RemovalFn                -- stage order
  wit   : List Enclosure                -- rational interval at c0 for each removal function
def Check (P) (cert) (c0) : Verdict     -- S1–S4 syntactic, E1 interval arithmetic
theorem admissible_sound (P) (cert) (c0) (hΓ : Gamma P) (hT1 : Tier1 P) (hA : LemmaA)
    (h : Check P cert c0 = .certified) :
  let Ω := goodSet P cert; let C := connComp Ω c0
  c0 ∈ Ω ∧ IsOpen C ∧ ∀ N ∈ limitScalars P,
    AnalyticOn ℝ N C ∧ ((∀ c ∈ C, N c = 0) ∨ (IsClosedIn C {c | N c = 0} ∧ volume {c ∈ C | N c = 0} = 0))
    ∧ (∀ c ∈ C, NA P c) ∨ (∀ c ∈ C, ¬ NA P c)
```
Proof sketch from this file: E1 gives c₀ ∈ Ω_i stage by stage (nonzero at c₀ ⇒ ≢ 0 on the component, so the stage removes only Z(f) ∌ c₀); Corollary S′ extends the certificate to C; Theorem S gives analyticity (Cor A, Osgood: `hA`); Lemma Z gives ≡ 0 or null closed zero set; NA-independence gives all-or-none. Conclusion is "a.e. on C", never "at c₀". Lean needs Osgood and holomorphic parameter integrals (absent from Mathlib, W1 §6), so `LemmaA` stays a hypothesis.

**Complexity.** n_t = term DAG size, J = blocks, m = largest number of monomials in an expanded coefficient. S1: O(n_t·J). S2: O(n_t). S3: computing σ(N_j) for all j is O(J²) ring operations on affine forms; normalising each position O(n_t·J) ring operations; each ring operation O(m²) naively; each c-freeness test O(m²). Total O(n_t·J·m²) ring operations, plus J + (#scalars) enclosure checks for E1. This counts ring operations on *expanded* coefficients; m is the only possibly super-polynomial quantity and can blow up for deep M1 stacks (products of (1−λη) factors, heavy-ball numerals θ_{k′lu} multiplied through many steps and layers, sums such as χ_u + χ_{u′} multiplied out). No bound on m for the release models is proved here; for a bounded k, B, L it is a fixed finite number, which is all the claim "polynomial in n_t, J, m" says.

**What is not decidable, and why (referee G2).**
 (U1) "f ≢ 0 / f ≡ 0 on the component" for a limit scalar f: ≢ 0 is semi-decidable by an enclosure at one point; ≡ 0 is co-semi-decidable and undecidable for Richardson-complete function classes (P450 T2 Thm 4.4, quoted); for the engine's primitives OPEN. The checker therefore never decides ≡ 0 numerically.
 (U2) Whether a ratio of atoms is c-free: genuine constancy needs a functional relation among scalar limits (e.g. χ^{(1)}/χ^{(0)}), i.e. U1. The syntactic test is sound, incomplete.
 (U3) Existence of a chain: the checker verifies a proposed chain; searching S_j, n_j is outside it (the engine's generator uses S_j := the coefficient with which the first position reads V_j).
 (U4) Components: countably many; the verdict is for the component of c₀ only; no enumeration of walls beyond the removal list.
 (U5) NA beyond the Fubini shapes (S5), and Property Γ for Borel φ′ and sign kernels: external premises, listed in the assumptions.

## 8. Not done / open

- **Completeness of the c-freeness test** relative to relations between atoms: the syntactic test cannot prove f^{(0)} ≡ 0 beyond rule IND; whether a decidable relational fragment suffices for the release models is open.
- **Kernels on W_L or v with B ≥ 2 (cancelling signs, c-dependent ratios), and k ≥ 3 with v trained:** not derivable by CD+RW, K0 or ROT; B1 a2, b2 are OPEN, no counterexample. Cells typed by K0/ROT/G are exactly those of §2.1.
- **Non-diagonal S_j for K_j > 1 and merged blocks (several fresh coordinates read at c-dependent mixing):** Theorem S allows any analytic invertible S_j; whether the engine needs it is not checked.
- **Duplicate/dependent inputs beyond identical vectors:** only merging with a common S is covered (§6.1).
- Lean proof of `admissible_sound`: statement only.
