# Generic-constants dichotomy, round 2 — RESULT

Sources (this directory): A1 (O2, exact route), A2 (O2, independent), B1 (O1, kernels), B2 (O1, tame geometry / D4),
L (literature, verbatim checks), E1 (typing), E2 (certificate at c₀, premise table), E3 (axes), R1 (adversarial referee,
two passes, `R1_referee.md`), R2 (cold referee of this file only, `R2_cold.md`). Round 1: `../generic_dichotomy/RESULT.md`;
its referee `results/audits/dichotomy_referee.md` wins where round 1 differs. Nothing was run (one worker slip, §9).

Labels: PROVED = full proof in the cited file, checked by R1 (pass 1 or 2; "with gaps" items re-checked after the fix);
CONDITIONAL = proved given a named unproved or external statement; PLAUSIBLE = proved under a hypothesis not verified for
the cell; REDUCTION = restates the problem; REFUTED = hand-checked counterexample; OPEN = neither; PARTIAL = some cells
of a target proved; UNDETERMINED = the word the engine should report.

## 0. Verdicts per target

| Target | Verdict | One line |
|---|---|---|
| O2 superlinear shifts | **PARTIAL (major step)** | θ₁ SwiGLU gate under SGD, Φ Borel of polynomial growth: analytic where λ ≠ 0 and either r ≠ 0 or r ≡ 0 (Thm G, Thm 3). Holds per integral with ONE gate read and P = 1; two independent proofs (A1, A2). Joint reads (P ≥ 2): the rules "strip-analytic Φ" and "band-limited Φ ⇒ analytic at every point off the walls" are REFUTED (J1, J3, Ex 4: one extra wall each). The a.e. dichotomy and SiLU itself are OPEN. θ₂ OPEN. ReGLU closed at every k, CONDITIONAL on D4 (Thm D). |
| O1 moving directions | **PARTIAL** | Adam is not by itself a moving direction (Lemma K). PROVED: top matrix under Adam with frozen readout, B = 1, any k (T1). Positively homogeneous φ with frozen readout, ε = 0, L ≥ 2, distinct tokens, any B and k: forward outputs PROVED, transposed outputs CONDITIONAL (HOM). Kernel-free semialgebraic programs at any k and B: CONDITIONAL on D4. Main open cell: shared-coordinate rows × non-homogeneous φ × B_eff ≥ 2; further cells in §7. No counterexample in a genuine training program. |
| 3(a) typing gap G1 | **PROVED (soundness); checker incomplete** | E1 Thm S derives M1(e) and M3a. Backward-pivot non-degeneracy, the relative-ε scale and NA-K are PROVED. K0, ROT and G are checker rules. HOM, LD, GS and (PR)/(cone) are not yet, so the specified checker rejects some proved cells. |
| 3(b) certification at c₀ | **ANSWERED (negatively without bounds)** | Without a bound on N, no data away from c₀ certifies N(c₀) ≠ 0 (E2 6.1a). With a value at c₀ and a bound (R, M): a zero-free radius (5.4). Sound factor rules at c₀ (FP). The engine produces no certificate today. |
| 3(c) other axes | **PARTIAL** | All (k, B, P, L) at once for a.e. c (countable union). B → ∞: PROVED for M1 under (W), (S), finite support and N(·, p′) ≢ 0; REFUTED a.s. when the population gradient is centred. Depth limit analytic only for closed kernel recursions; no free transfer. |
| 3(d) premise map | **DONE (§5)** | No premise is fully discharged at the user's constants. The lower halves are attainment premises; two upper halves hold at c₀ by Cauchy–Schwarz. Rewordings are proposed. |
| 4 verbatim checks | **DONE** | CM11 items 1–4 confirmed verbatim (arXiv text); item 5 by the definition of ℝ_an. W7's D4 repair survives. Cor A uses 16, not 8. |

**Release models (SwiGLU + softmax attention + cross-entropy + AdamW on every parameter): not covered.** Open cells:
- (i) the gate at θ₁ with P ≥ 2 positions (joint reads, tilt): UNDETERMINED;
- (ii) the gate at θ₂;
- (iii) Adam on shared-coordinate rows (top MLP block, LM head) with token-sum slots (B_eff = P ≥ 2) and SiLU columns;
- (iv) decoupled weight decay on a φ-fed input layer;
- (v) SiLU / GELU input layers under kernels;
- (vi) block-1 W_Q / W_K / W_V under Adam with causal masks (needs (H-stack));
- (vii) a trained readout under Adam at B ≥ 2 or k ≥ 3;
- (viii) trained norm gains with SwiGLU beyond B = P = 1 at θ₁.

Softmax and cross-entropy are not obstructions when the attention logits are TP scalars: d_head ∝ n, 1/n scaling, V finite (X6).

## 1. Setting and symbols

Width limit at fixed step k, batch B, positions P, depth L and vocabulary V. Base constants c ∈ U ⊂ ℝ^p open; c₀ is the user's point.
- Every limit scalar N(c) is a Gaussian integral E[H(c, N)] over a chain of blocks X_j = D_j(c)N_j + m_j(c, X_{<j}).
- A **carrier** is a block with D_j analytic and D_j(c₀) invertible. **CF** means a c-free Borel function of carriers.
- **Theorem B** (round 1): on an open good set Ω with null complement, each scalar is analytic; on each component it is either ≡ 0 (**D1**) or has a closed null zero set (**D2**).
- A **removal function** is an analytic scalar whose zero set is removed from Ω (a "wall").
- All results here are about the limit recursion. Identifying it with the finite-width limit uses round 1's Γ (P450's regression form of Ż) and NA (no atom at a kink), as in round 1.

Gate notation (A1): pre-norm SwiGLU block, gate S = SiLU, S′-type factor M. At θ₁ the gate argument is a^{(1)} = A a − λM(a)·b(ζ + rS(a)b) [+ πN_new].
- (b, ζ) is the hidden pair of the training example.
- d = pζ + γS(a)b is the backward signal: γ is the **tilt**, r = γ/p, λ = κ̃p.

Optimizer notation (B1): Q₀ is Adam's degree-0 homogeneous map. A slot is v₀χ_l(c)F_l. "B = 1" means one summed term per slot; transformer slots are token sums (B_eff = P). M1 / M3 / M4 are round 1's MLP members.

The two tools for Theorem B's hypotheses:
- **carriers** (round-1 Thm A / Cor A, proved in W1; E1 Thm S): a change of variables moves c onto the density;
- **D4** (Cluckers–Miller): globally subanalytic integrands.

O2: a shift that is quadratic in hidden Gaussians. O1: a kernel that reads a c-dependent combination of carriers.

## 2. Theorems ([N] necessary, by the cited counterexample; [P] needed for this proof; [C] convenience)

**Thm Q (A1, PROVED; congruence lemma).** Data:
- Ψ(c, y, u) Borel in (y, u), holomorphic in c on Δ(c₀, R), with |Ψ| ≤ C(1+|y|)^k(1+|u|)^k for c ∈ Δ.
- P: Δ → ℂ^{q×q} holomorphic, real on reals, y-independent [P], with P(c₀) invertible [N, W1 E].
- g ~ N(0, I_q) hidden: g enters nowhere else non-polynomially [N].

For real c put F(c, y) = ∫Ψ(c, y, u) φ_{P(c)}(u) du, where φ_P(u) = (2π)^{-q/2} det(P)^{-1} exp(−½ uᵀ(PPᵀ)^{-1}u), the transpose and not the adjoint. With u real, this formula defines F on Δ(c₀, R′), where Re(PPᵀ)^{-1} ≻ 0. F is holomorphic there, with |F| ≤ C′C(1+|y|)^k and C′, R′ independent of y. It nests via Cor A′.

**Thm G (θ₁ SwiGLU gate, SGD; A1 Thm G and A2 Thm 1, two independent proofs, PROVED).** Setup:
- V = A(c)a − λ(c)M(a)·b(ζ + r(c)S(a)b) + π(c)N_new, with A, λ, r, π holomorphic and real on reals.
- (b, ζ) is hidden: hypothesis (H), with A1's consumer list for the pre-norm block.
- Either A ≡ 1, π ≡ 0, or π(c₀) ≠ 0.
- Φ, g, M, S Borel of polynomial growth [C]. T is a polynomial in (b, ζ) whose coefficients are holomorphic in c and of polynomial growth in y.

Hypotheses: λ(c₀) ≠ 0 [N: A2 Ex 2, where A2's α is λ]; r(c₀) ≠ 0 [N: E-G3, A2 Ex 1]; **one gate read per integral, P = 1** [P; J1, J3 and Ex 4 refute the obvious extensions].

Conclusion: I(c) = E[g T Φ(V)] is real-analytic near c₀.

Proof:
- Case A ≡ 1: b′ = p₁b, ζ′ = p₂ζ with p₁ = √(λr/(λ₀r₀)) and p₂ = λ/(λ₀p₁) maps −λ(rb² + bζ) onto −λ₀(r₀b′² + b′ζ′) (R2 re-checked); this is Thm Q with P = diag(p₁, p₂).
- Case π(c₀) ≠ 0: N_new becomes a carrier, which absorbs (A − A₀)a (A2 Cor 4; A1 via Thm A*).
- Removal functions: λ, r, A, π, λ_eff.

If r ≡ 0, A2 Thm 3 applies instead.

**Thm G2/G3 (A1, PROVED).** Several reads of one hidden family at B ≥ 2. Rule G (one common congruence) holds iff column scaling (CS) holds when γ ≡ 0: all K_{ru}(c)/K_{ru}(c₀) coincide, where K_{ru} is the coefficient of read r on example u's pair. It holds iff (CS) and (G-Γ) hold when γ ≢ 0 (G-Γ: the tilt matrix is diagonally congruent). Both fail generically for Gram-type K_{ru} = ⟨ŷ₀^r, ŷ₀^u⟩ beyond the first block.

**Thm 2/3 (A2, PROVED; one read per integral, P ≡ 1).**
- Thm 2: E Φ(w + ξᵀQ(c, y)ξ) is analytic if Q(c₀, y) is real symmetric with nonzero eigenvalues and every eigenvalue of Q satisfies |arg(±λ)| ≤ θ < π/2, with θ uniform in y (SC).
- Thm 3: SGD θ₁ with tilt γ ≡ 0 implies (SC). Idealised: the real gate has γ ≠ 0.

**J2 (A1, PROVED, γ ≡ 0).** Two reads V_u = a_u − λM(a_u)bζ and V_r = a_r − θλM(a_u)bζ + π(c)N. Hypotheses: M uniformly bounded; π(c₀) ≠ 0 [P]; ψ₁ Borel; ψ₂ entire with |ψ₂(x+iy)| ≤ C(1+|x|)^q e^{A|y|} [N: J1].

Conclusion: E[g ψ₁(V_u) ψ₂(V_r) T] is analytic near c₀.

**Lemma K (B1 Lemma Q + Rule K0, PROVED): Adam is not a moving direction.** Let Q₀(z) = Σa_l z_l / √(Σb_l z_l²) with b_l > 0 [N], 0 < ε ≤ 1/8 [C] and x ≠ 0. On Z(x, ε) = {|z_l − x_l| ≤ ε|x_l|}:
- Q₀ is holomorphic;
- Re Σb_l z_l² ≥ ½Σb_l x_l²;
- |Q₀| ≤ (9/8)√2 (Σa_l²/b_l)^{1/2} (valid, not sharp; R2 finds ≈1.32).

For slots G_l = v₀χ_l(c)F_l with χ_l(c₀) ≠ 0 [N] and F_l CF, Q₀(G) = sign(v₀)Q₀((χ_lF_l)_l) is a bounded outer kernel, holomorphic in c. The ratios χ_l/χ_{l′} may depend on c.

**Thm T1 (B1, PROVED).** MLP M3, B = 1 [P]. W_L and any other hidden matrices are under Adam (Q₀, any history, bias-corrected), relative-ε (T1c) or decoupled weight decay. The readout v is frozen [P]. U, b are under SGD or frozen. Then Theorem B holds on Ω_M1 at any k.

Relaxations:
- PROVED:
  - a1: B ≥ 2 with c-free ratios (PR) or one-sign slots (cone);
  - d1: sign descent;
  - e1: Adam on v and on vector parameters with slot χ_l × CF, B = 1;
  - ROT / e2: v by SGD ± weight decay or Adam at k = 2, by contour rotation of the readout fibre.
- OPEN: the same at k ≥ 3 (b2, e2).

**Prop LD (B1, PROVED).** Adam / sign / Lion / relative-ε on the input layer U, b with independent (η_U, η_b), any k, B = 1 [P], φ ∈ {tanh, sigmoid, softplus}.
- Needs (LD1) |φ′(x+iy)/φ′(x) − 1| ≤ C|y| and (LD2) |φ″/φ′| ≤ C on a strip [P]; both fail for SiLU, GELU and relu.
- No weight decay on U, b [P].
- The composition U + W_L + v at k = 2 (B1 3.8) is CONDITIONAL: it is checked by listing; its "affine in η_v with c-free coefficients" is inexact, but the conclusion holds (R1).

**Rule HOM (B1, modulo W1 Lemma D).** Hypotheses:
- φ positively homogeneous;
- an own coordinate with nonzero pivot for every (step, token) [P]: L ≥ 2, distinct tokens;
- Adam ε = 0 [P]; v frozen [P].

Since χφ(X) = sign(χ)φ(|χ|X), the column carrier Ξ = |χ|X absorbs every c-dependent token weight, at any B and k.
- Forward outputs: PROVED.
- Transposed outputs: CONDITIONAL. The correct form is Σ_pattern w(c)G̃(Ξ) with analytic row weights w (R1), and this is not written out.

**Prop GS (B1, PROVED as a lemma).** Slots z_l = κ_l·(A_l(c)ᵀs^{(l)}) with CF rows κ_l, and columns that are linear images of one Gaussian block. Hypothesis (H-stack): the stacked slot maps at c₀ have full row rank [P]. Then E[Θ(z)] is holomorphic for bounded Θ, uniformly in κ. This gives block-1 W_Q / W_K / W_V under Adam; with causal masks, (H-stack) is unverified, so that cell is PLAUSIBLE.

**Thm D (B2 Thm 1, CONDITIONAL on D4).** D4 is round 1's theorem (P450 R2-D, W7 §3 repair): E g(c, N) is analytic off a closed null set when g has polynomial growth and is ℝ_an-definable on compact boxes. Its proof:
- goes to polar coordinates;
- applies CM11 Thm 1.3 and 3.11 to the angular integral (constructible);
- handles the radial Gaussian weight e^{−ρ²/2} separately (W7 Step 3; the Gaussian weight itself is not constructible).

L re-checked steps (c1)–(c4).

Program class SA: semialgebraic primitives (relu, ReGLU, Q₀, sign, Lion, Muon's Newton–Schulz, norms, analytic maps of TP scalars), polynomial growth, no outer kernel of non-SA type [P], fixed k, B, P, V and depth [P]. Conclusions:
- Ω is open with closed null complement;
- every limit scalar (moments, Ż coefficients, pivots, atom masses) is analytic on Ω and is D1 or D2 per component;
- NA holds on a whole component or fails off a null set.

What it closes (Cor 1.1):
- two-layer relu nets under any mix of SGD / heavy ball / weight decay / Adam / sign / Lion, with independent lrs and decay on U, at any k and B;
- Adam on vector parameters, embeddings and LM-head rows in nets whose n×n matrices are under SGD or Muon;
- ReGLU gates and trained gains;
- relu transformers with softmax and cross-entropy (X6).

The exceptional set is implicit, so there is no wall list. Thm D′ (B2 Thm 2) covers finite-type kernels on an n×n matrix (top matrix, relu, frozen readout). B2 Thm 3 is a REDUCTION to (AC)(𝒢). Adam on an n×n matrix outside finite type is not covered by D4.

**Thm S (E1, PROVED given round-1 Thm A / Cor A′).** Rules:
- CD: carrier declarations X_j = S_j(c)(P_j(c)N_j + μ_j);
- RW: rewrite to a c-free tree;
- CFB: Borel closure with c-free slopes;
- LIN: no product of two unbounded vectors in any m_j [N; this is O2];
- HP: bounded shifts;
- OUT: CF row variables;
- checker obligations K0, ROT, G.

Every derivation yields (C1), (C2), the radius condition sup‖D_j − D_j(c₀)‖ ≤ 1/(8‖D_j(c₀)⁻¹‖), CF arguments, and integrands Cor A integrates. One certificate serves the whole component (Cor S′). Each side condition is necessary (E1 §4).

Further results:
- Prop 6.1: the backward pivots of every W_{i+1}ᵀ family are removal functions.
- Prop 6.2: relative-ε, |√(Σbg²) + ε̃S| ≥ Re(ε̃S), needs S(c₀) > 0 [N].
- Lemma NA-K is repaired.

**Cor A (round 1 W1; constants corrected, L hand check, R2 re-check).** With s = 1/(16A²), ε₁ = min(R₁, (16A²Λ′)^{-1/2}) and r = 1/(8A²):
- s + Λ′ε₁² ≤ r and 4rA² = ½;
- I(c) = ∫Hρ_c is holomorphic on Δ(c₀, ε₁), with |I| ≤ C₀C_H(8A²q/e)^{q/2}e^{1/4}2^{K/2}.

With 8 in place of 16 the sum is 1/(4A²), which is the borderline, and the bound is infinite. Any formalisation must use 16.

**Separate analyticity (A2 Prop 5, L §3.4, PROVED).** If f is real-analytic in each variable separately on a box, then f is Borel and f ≡ 0 or {f = 0} is null.

**Countable union (E3 Lemma 1, PROVED).** Take countably many (Ω_i ⊂ U open with null complement, f_i analytic with the D1/D2 dichotomy). Let Ω_i* = Ω_i minus the zero sets of f_i on its D2 components. Then G = ⋂Ω_i* is a dense G_δ with null complement, and for c ∈ G every f_i is nonzero at c or ≡ 0 on c's component. Hence all (k, B, P, L) hold at once for a.e. c. G need not be open and gives no uniform lower bound.

**Batch (E3 Thm 2; PROVED given (W) and (S); (W) checked for M1 only).** Finite-support data, iid sampling, population weights p. Hypotheses: (S), the slice of Ω♯ (the good set in (c, data weights)) at p has null complement [N: fails at symmetric p]; N(·, p′) ≢ 0 [N: E3 2d]. Then:
- the B → ∞ limit exists a.s. and is analytic with the dichotomy;
- for a.e. c, a.s. 0 < inf_{B≥B₀}N_B ≤ sup N_B < ∞;
- Hoeffding turns an enclosure of ∂_qN into an explicit B₀.

Annealed (Prop 3): B⁻¹k_d ≤ E A_B ≤ B⁻¹k_d + k̄, where k_d = ∫K(ξ, ξ)dμ is the diagonal mass and k̄ the off-diagonal mean.

**Depth (E3 §4.2, PROVED).** Holomorphic Euler (Lemma E): at init, pre-activation residual stream, one W_l per block, α = ½, Φ(0) ≻ 0, the depth-limit kernel recursion is analytic in c.

**Certificates at c₀ (E2, PROVED).**
- (FP) If N = A·E[F²] with F jointly continuous in (c, x) and F(c₀, ·) ≢ 0, then Z(N) = Z(A) near c₀.
- (5.3) If |∂_e^m N| ≥ λ > 0 on a box (m ≥ 1), then Leb{|N| ≤ ε} ≤ 2mλ^{-1/m}(Vol(box)/ℓ_e)ε^{1/m}, where ℓ_e is the box length along e.
- (5.4) If |N| ≤ M on Δ(c₀, R), N has no zero in the open polydisc of radius R|N(c₀)|/M. Sharp.
- (6.1a) Among analytic N with no bound, no finite jet data at points other than c₀ certifies N(c₀) ≠ 0.
- (6.1b) One value a = N(c₀) plus (R, M) certifies the radius r iff |a| > Mr/R.

## 3. Counterexamples (checked by hand by R1; "model" = not an engine program)

A refutation at one point or one wall leaves the a.e. dichotomy intact. What J1, J3 and Ex 4 refute is the rule form that Theorem B's typing needs: "analytic at every c₀ off the listed removal functions". Whether a Φ with dense matched frequencies makes the non-analytic set dense (R2's suggestion) is unchecked.

| # | Shows | Construction | Status |
|---|---|---|---|
| E-G3 (A1), Ex 1 (A2) | r₀ ≠ 0 (A2: β₀ ≠ 0) necessary | Φ = cos(τ₀x); given a, E e^{iτX} = (A₀ + 2iβτa)^{-1/2} has a branch cut that crosses the real axis at r = 0 | REFUTED, model |
| Ex 2 (A2) | λ₀ ≠ 0 (A2: α₀ ≠ 0) necessary | same family at α₀ = 0 | REFUTED, model |
| Ex 3 (A2) | hiddenness necessary | K(κ) = E[h(N + κY²)ψ(Y²)], c-free test of Y | REFUTED, model |
| J1 (A1) | joint reads: strip-analytic or entire-of-order-2 Φ is not enough (one wall, κ = κ₀) | h = Σcos(2ⁿx)e^{−4ⁿ}; I(κ) = E[h(κW + N)ψ(W)], W = Y₁Y₂: even Taylor coefficients of one sign, ~ j^{j/2} | REFUTED, model |
| Ex 4 (A2) | the same with matched lacunary frequencies; embeds into pencils | Φ_i = Σe^{−ws_n}cos(s_nx) matched at ρ₀; coefficients ∝ (−1)^{j/2}j^{j/2}, one sign across n; cross terms analytic on radius ρ₀/4 | REFUTED, model |
| J3 (A1) | tilt r ≠ 0: band-limited reads are not enough (wall θ = Ω/ω) | X = −λb(ζ + rab), Φ = cos(Ωv₁)cos(ωv₂): G(t) = e^{−Ω²/2}D₀^{−1/2}g(φ(t)), g^{(m)}(0) = (−1)^mΓ(2m+½)/√π, divergent | REFUTED, model gate (M ≡ 1, S = id) |
| E1 §4 | each side condition of Thm S | six explicit chains; LIN: quadratic shift | REFUTED |
| E1 6.2 | relative-ε needs S(c₀) > 0 | scale removal fails at S(c₀) = 0 | REFUTED |
| E2 6.1a | no certificate from data away from c₀ | bump h vanishing to order 2(J+1) at the sample points; N′ = N − N(c₀)h | impossibility PROVED |
| E3 2d | a.s. batch uniformity fails when centred | one vector g with random signs, g_b = ε_bg: A_B = σ²S_B²E[g²]/B²; the walk returns to 0 i.o. (inf = 0), and the LIL gives sup B·A_B = ∞ | REFUTED (odd net, antisymmetric labels) |
| E3 3b | tied weight at α = ½: sup_L N_L = ∞ | nested-pairing Wick count | REFUTED, linear proxy only |
| E3 4c | no L-uniform radius | ∫\|ρ_c\| = (cos φ)^{-L/2}; F_{χ²_L}(L/s²) → 1[s < 1] | REFUTED |
| B2 CE-3b | D4's exceptional set can be nonempty | c ↦ P(Z₁ > cZ₂²) | non-analytic at a point |

## 4. Cells (k fixed, width limit)

| Cell | Status | By |
|---|---|---|
| SGD / heavy ball / weight decay on matrices, carrier class | PROVED | Thm S (M1(e)) |
| Adam / sign / Lion / relative-ε on hidden matrices whose rows have their own coordinates | PROVED | Thm S (M3a), Lemma K |
| Adam on the n×n top matrix, v frozen: B = 1 any k; B ≥ 2 with (PR)/(cone) | PROVED | T1, a1 |
| same, ε = 0, B ≥ 2, homogeneous φ, L ≥ 2, distinct tokens | forward PROVED; transposed CONDITIONAL | HOM |
| same, relu, frozen readout | CONDITIONAL | Thm D′ |
| same, B ≥ 2, non-homogeneous φ, shared row | OPEN | a2 |
| Adam on the n×n top matrix with trained v: B ≥ 2 (any φ: D4 does not cover Adam on n×n matrices), or B = 1 at k ≥ 3 | OPEN | b2, e2 |
| Adam on v and vector parameters, B = 1 | PROVED | e1 |
| same, semialgebraic net, any B | CONDITIONAL | Thm D |
| Adam on the input layer, (LD1–2) φ, B = 1, no decay | PROVED | LD |
| same, SiLU / GELU | OPEN | f2 |
| same, relu | CONDITIONAL | Thm D |
| Decoupled weight decay on a φ-fed input layer: smooth φ | OPEN | f4 |
| same, relu | CONDITIONAL | Thm D |
| SGD with independent (η_U, η_b): smooth φ | OPEN | f5 |
| same, relu | CONDITIONAL | Thm D |
| Lion with mixed-sign slots, smooth φ, k ≥ 2 | OPEN | d2 |
| Block-1 W_Q / W_K / W_V under Adam, causal masks | PLAUSIBLE | GS |
| SwiGLU θ₁, one read, P = 1 | PROVED | Thm G |
| SwiGLU θ₁, joint reads (P ≥ 2) | OPEN for SiLU; the strip and band-limited rules REFUTED | J1, J3, Ex 4 |
| SwiGLU θ₂ | OPEN | |
| ReGLU; relu transformers with d_head ∝ n | CONDITIONAL | Thm D |
| Trained norm gains: ReGLU / relu | CONDITIONAL | Thm D |
| Trained norm gains: SwiGLU | B = P = 1, θ₁ only | A1 Prop N |

## 5. Premise table (texts verbatim from `origin/master:tensor_engine/assumptions.py` and `onset.py`, quoted in E2 §9)

Common to every row:
- Axes: width only, at fixed (k, B, P, V, L), the same batch every step, finitely many steps.
- The member must lie in §4's proved class. The engine has no admissibility checker today.
- "a.e." means a.e. on a D2 component; D1 (≡ 0) is decidable only for polynomial or piecewise-affine primitives.
- "At c₀" needs a certificate (FP, an enclosure, 5.4), and the engine produces none today.

No premise is fully discharged. Two upper halves hold at c₀ by Cauchy–Schwarz, given finite fourth moments. The non-generic READOUT_COHERENCE (sign argument, first step) is not in this table.

| Premise | What is now proved | At c₀ or a.e. | Axes covered | What is still stated |
|---|---|---|---|---|
| READOUT_COHERENCE_GENERIC | The coherence coefficient is a limit scalar: nonzero off a closed null set on D2 components, at all finitely many steps at once (all k jointly by countable union), ≡ 0 on D1 components (there W's init is not maximal) | a.e. | width; all (k, B, P, L) jointly | "stays" (every step); members outside §4; "generic" is undefined (reword: a.e. on the good set's component) |
| MOMENTUM_NONCANCELLATION | The summed leading coefficient is a limit scalar. SGD ± heavy ball: polynomial in β. Adam: β enters Q₀ polynomially inside a semialgebraic map, so Thm D can take β as a constant (CONDITIONAL; lead-checked). Kernel members: T1, e1, LD, HOM | a.e. on D2 (the text asserts it unconditionally) | width, fixed k | at c₀; a2; e2 at k ≥ 3 |
| SUMMED_BACKWARD_NONCANCELLATION | Lower: E[(Σ_iX_i)²] is a limit scalar, nonzero a.e. on D2 at each fixed (B, P, m). Upper: Cauchy–Schwarz with constant m. B → ∞: E3 Thm 2 (M1, (W), (S), non-centred); REFUTED a.s. when centred | lower a.e.; upper at c₀ (constant m) | width; batch under (W), (S) | uniformity in B, P and uses (the premise's purpose); positions → ∞; tied uses; training-scale reading. Split (a)/(b) per E3 §5 |
| PRODUCT_CHANGE_MOMENTS | Upper at c₀: K(c₀) = (E da⁴ E b⁴)^{1/2}/(E da² E b²). Lower: a quotient of limit scalars, nonzero a.e. on D2. Gate case: θ₁, one read, P = 1 (Thm G); ReGLU (Thm D, CONDITIONAL) | upper at c₀; lower a.e. | width, fixed B | the SwiGLU gate at P ≥ 2 and θ₂ (its main use: UNDETERMINED); uniformity in B and depth; for gates, (RS_lim) for identification |
| NONCANCELLING_CHANGE_TERMS | The sign E[X_iX_j] ≥ 0 is NOT proved. The weaker "the sum attains the binding order" (E[(Σ_j X̄_j)²] ≠ 0) holds a.e. on D2 at fixed K; using it in place of the sign is a suggestion | a.e. at fixed K | width, fixed K | any sign; K growing with depth or batch (`noncancel_sum`) |
| TRAINED_ALIGNMENT | At each fixed k up to onset's fixed point the alignment scalar is a limit scalar, nonzero a.e. on D2. So for a.e. c in the proved class the alignment is built by that step for large n | a.e. at each fixed k | width, fixed k | growth of the build step with width at the user's c₀; persistence after the fixed point; open cells of §4 |

E2 §7 (a reading of premise texts and engine code, not a theorem): the lower halves are attainment premises, the upper halves boundedness premises; a zero of a lower-half scalar breaks stability only through FALLING_STEP or relative-ε, otherwise it costs only maximality.

## 6. Lean-formalisable statements (names indicative; undefined program-level names mark statement shape only)

```lean
theorem thmQ (P : (Fin p → ℂ) → Matrix (Fin q) (Fin q) ℂ) (hP : AnalyticOnNhd ℂ P (ball c₀ R)) (hreal : ∀ c, IsReal c → IsRealMat (P c))
  (hinv : IsUnit (P c₀).det) (Ψ : (Fin p → ℂ) → (Fin m → ℝ) → (Fin q → ℝ) → ℂ) (hΨ : ∀ y u, AnalyticOnNhd ℂ (Ψ · y u) (ball c₀ R))
  (hmeas : ∀ c, Measurable (Function.uncurry (Ψ c))) (hgrowth : ∀ c ∈ ball c₀ R, ∀ y u, ‖Ψ c y u‖ ≤ C * (1+‖y‖)^k * (1+‖u‖)^k) :
  ∃ R' C', 0 < R' ∧ ∀ y, AnalyticOnNhd ℂ (fun c => ∫ u, Ψ c y u * gaussDensity (P c) u) (ball c₀ R') ∧
    ∀ c ∈ ball c₀ R', ‖∫ u, Ψ c y u * gaussDensity (P c) u‖ ≤ C' * C * (1+‖y‖)^k
-- gaussDensity P u := (2π)^(-q/2) * (P.det)⁻¹ * exp (-(1/2) * u ⬝ᵥ ((P * Pᵀ)⁻¹ *ᵥ u))   (transpose, not adjoint)
theorem theoremG (hA : AnalyticAt ℝ A c₀) (hλa : AnalyticAt ℝ λ c₀) (hra : AnalyticAt ℝ r c₀) (hπ : AnalyticAt ℝ π c₀)
  (hλ : λ c₀ ≠ 0) (hr : r c₀ ≠ 0) (hcase : (A = 1 ∧ π = 0) ∨ π c₀ ≠ 0) (hΦ : Measurable Φ ∧ PolyGrowth Φ)
  (hM : Measurable M ∧ PolyGrowth M) (hS : Measurable S ∧ PolyGrowth S) (hg : Measurable g ∧ PolyGrowth g) (hT : PolyInBZeta T) :
  AnalyticAt ℝ (fun c => 𝔼[fun ω => g (y ω) * T c ω * Φ (A c * a ω - λ c * M (a ω) * b ω * (ζ ω + r c * S (a ω) * b ω) + π c * ν ω)]) c₀
lemma lemmaK (hb : ∀ l, 0 < b l) (hε0 : 0 < ε) (hε : ε ≤ 1/8) (hx : x ≠ 0) :
  DifferentiableOn ℂ (Q₀ a b) (sectorPolydisc x ε) ∧ ∀ z ∈ sectorPolydisc x ε,
    (1/2) * ∑ l, b l * x l ^ 2 ≤ (∑ l, b l * z l ^ 2).re ∧ ‖Q₀ a b z‖ ≤ 9/8 * √2 * √(∑ l, a l ^ 2 / b l)
theorem thmD (D4 : D4Statement) (P : SAProgram) : IsOpen (goodSet P) ∧ volume (U \ goodSet P) = 0 ∧ ∀ N ∈ scalars P,
  AnalyticOnNhd ℝ N (goodSet P) ∧ ∀ c ∈ goodSet P, (∀ c' ∈ connectedComponentIn (goodSet P) c, N c' = 0) ∨
    volume (connectedComponentIn (goodSet P) c ∩ N ⁻¹' {0}) = 0          -- statement shape only
theorem sepAnalytic (hf : ∀ x ∈ Set.pi univ I, ∀ i, AnalyticAt ℝ (fun t => f (update x i t)) (x i)) :
  Measurable (Set.restrict (Set.pi univ I) f) ∧ ((∀ x ∈ Set.pi univ I, f x = 0) ∨ volume (Set.pi univ I ∩ f ⁻¹' {0}) = 0)
def Dichotomy (f : (Fin p → ℝ) → ℝ) (Ω : Set _) : Prop := AnalyticOnNhd ℝ f Ω ∧
  ∀ c ∈ Ω, (∀ c' ∈ connectedComponentIn Ω c, f c' = 0) ∨ volume (connectedComponentIn Ω c ∩ f ⁻¹' {0}) = 0
def Ωstar (Ω : Set _) (f) := {c ∈ Ω | f c ≠ 0 ∨ ∀ c' ∈ connectedComponentIn Ω c, f c' = 0}
theorem countableUnion [Countable ι] (hΩ : ∀ i, IsOpen (Ω i) ∧ Ω i ⊆ U ∧ volume (U \ Ω i) = 0) (hf : ∀ i, Dichotomy (f i) (Ω i)) :
  volume (U \ ⋂ i, Ωstar (Ω i) (f i)) = 0
theorem sublevel (hm : 1 ≤ m) (hλ : 0 < λ) (hε : 0 ≤ ε) (hI : I = Set.Icc s t) (hf : ContDiffOn ℝ m f I)
  (hder : ∀ x ∈ I, λ ≤ |iteratedDerivWithin m f I x|) : volume {x ∈ I | |f x| ≤ ε} ≤ ENNReal.ofReal (2 * m * (ε / λ) ^ (1/m : ℝ))
theorem zeroFree (hf : DifferentiableOn ℂ f (Metric.ball c₀ R)) (hM : ∀ c ∈ Metric.ball c₀ R, ‖f c‖ ≤ M) (hM0 : 0 < M) :
  ∀ c ∈ Metric.ball c₀ (R * ‖f c₀‖ / M), f c ≠ 0                       -- sup-norm ball on Fin p → ℂ: an open polydisc
theorem noCertificateAway (S : Finset (Fin p → ℝ)) (hc₀ : c₀ ∉ S) (J : ℕ) (N : (Fin p → ℝ) → ℝ) (hN : AnalyticOnNhd ℝ N U) :
  ∃ N', AnalyticOnNhd ℝ N' U ∧ (∀ s ∈ S, ∀ j ≤ J, iteratedFDeriv ℝ j N' s = iteratedFDeriv ℝ j N s) ∧ N' c₀ = 0
```

`thmQ`, `lemmaK`, `sepAnalytic`, `countableUnion`, `sublevel`, `zeroFree`, `noCertificateAway` need only Mathlib; `thmD` takes D4 as a hypothesis;
`theoremG` verifies the engine only once its program model (gate argument, hiddenness) is tied to the engine IR (CLAUDE.md).

## 7. Open problems

1. **O2-a (decisive): SiLU joint read.** With S = SiLU, a, a′, b, ζ iid N(0, 1), λ, r ≠ 0 and X = −λb(ζ + rS(a)b): is θ ↦ E[S(a + X)S(a′ + θX)] real-analytic at every θ₀ ≠ 0 (rule form)? Failing that, off a closed null set (a.e. form)?
   - Candidate: A2's sector-strip rule, an anchor analytic on {|Im z| < η|Re z| + w} plus fresh noise. A1 uses "Rule J" for a different statement.
   - R1 rates it CONDITIONAL and plausible. Its Fourier/contour step fails for complex ρ because the arcs at infinity do not vanish. R1's route is to substitute x = ρ₀s/ρ, which moves the ratio onto the anchor; the noise then only dodges SiLU's poles.
   - Gaps: complex-parameter K₀ bounds, pole dodging, and the training position's own read (no fresh noise).
   - The release program has P hidden pairs (pencils). There is no rule there beyond (CS)+(G-Γ).
2. **O2-b: θ₂.** The second gate update composes two quadratic shifts; no reduction exists.
3. **O1-a2 (smallest: B = 2, k = 2, tanh, Adam ε = 0, v frozen).** Is c ↦ E[Q₀(a·φ(X₀), b(c)·φ(X₁))] analytic? The sector method fails on a set of probability ~ε², and density translation fails at tanh's flat edges. There is no counterexample.
4. **O1-b2/e2 and HOM limits.** The trained readout v at k ≥ 3 (two c-dependent relative scalings in v^{(2)}) and at B ≥ 2. HOM with relative-ε, with L = 1, or with duplicate tokens. HOM's transposed-output write-up.
5. **O1-f2/f4/f5.** SiLU / GELU input layers (φ′ has real zeros), decay on a φ-fed input layer, and SGD with independent (η_U, η_b), all for smooth φ.
6. **O1-d2.** Lion with mixed-sign slots at k ≥ 2: the cdf of a ratio map at a c-dependent point.
7. **D4 for exp-type integrands g** (tanh, sigmoid, SiLU), with the Gaussian weight handled as in D4. This needs analytic cell decomposition or constructible integration for ℝ_an,exp; none was found in print (L). It would close the smooth-φ cells as Thm D closes the semialgebraic ones.
8. **Axes.** B → ∞ for continuous data laws; positions → ∞; uniformity in uses; the trained depth limit (NFD / DMFT, nonlinear).
9. **Certificates.** (R, M) for composite scalars, needed by 5.4 and 6.1b; decidability of D1 for non-polynomial primitives.
10. **(H-stack)** for causal-mask attention stacks.

## 8. Engine consequences (no code changed here)

- Report per (premise, parameter, step) one of: "a.e. (member of class X, removal list R)"; "certified at c₀ (FP / enclosure / radius)"; "UNDETERMINED (cell §4 open)".
- SwiGLU joint reads at P ≥ 2 are UNDETERMINED: no premise text should call them generic.
- D4-covered members are a.e. without a wall list.
- Rewordings: E2 §9 and E3 §5. Only the SUMMED_BACKWARD split into (a) and (b) changes what is proved; the others make "generic" and the axes explicit.

## 9. Referee record and process

**R1 pass 1 (X1–X7).** X1: θ₁ results are single-read, P = 1. X4: B1's AdamW headline retracted. X5: E1 checker rules added. X6: d_head ∝ n.
- A1, A2, B1 and E1 applied their must-fix items. B2, L, E2, E3 label fixes are folded in here: Thm D CONDITIONAL; X6 a hypothesis; B2 Thm 3 a REDUCTION; E2 §7 a reading; E2 6.1a's "N′ ≢ 0" dropped; E3 (W) M1-only, (S) in the statement, 3b a proxy, Prop D scoped.

**R1 pass 2 (round-2b additions).**
- CORRECT: J1, J3 (including that t = 0 is reached at θ₀ = Ω/ω), J2, Ex 4, NA-K, and the rank-drop retraction (own-coordinate slots only).
- CONDITIONAL: HOM's transposed outputs, B1 3.8, A2's sector-strip rule.
- Lead edits: deleted E1 S6 ROT's retracted homogeneity clause and a duplicated fragment in A1 §2.
- Answers: SiLU joint reads are genuinely open (J3 does not extend). "Shared rows × non-homogeneous φ × B_eff ≥ 2" is the main open O1 cell, not the only one.

**R2 cold (`R2_cold.md`): 16 must-fix items.**
- Applied: Thm Q via the complex Gaussian density; Thm G proof for the π case, polynomial growth of M and S, γ and r defined, λ₀ cited (A2 Ex 2); what J1, J3 and Ex 4 refute (§3 preamble); §0 overclaims; §4 rows for W_Q/W_K/W_V and the release cells (vii) and (viii); §5 attainment vs boundedness and TRAINED_ALIGNMENT; FP joint continuity; the box factor in 5.3; D4's handling of the Gaussian weight; Lean hypotheses and definitions.
- Adjudicated:
  - Item 8 ("any φ contradicts Thm D") is rejected: those rows concern Adam on an n×n top matrix, which D4 does not cover beyond Thm D′. The rows now say so.
  - Item 15 is answered: Thm S rests on round-1 Thm A / Cor A′, which are proved; Γ concerns identification only and applies to every result (§1).
- Should-fix items applied in part: labels, symbols, 6.1a scope, D2 qualifiers.

**Caveats.**
- CM11 was read from the arXiv/ar5iv text, not the Duke printing.
- E1 reports that it accidentally started an empty `python3` heredoc, which printed nothing and touched no files. No other worker ran anything beyond reads and web fetches.
