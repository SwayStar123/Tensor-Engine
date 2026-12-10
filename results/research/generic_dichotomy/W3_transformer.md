# W3 — admissibility of transformer primitives, primitive x optimizer

Status: pure reading and thinking, no code run. Lemma A and the typing rules of FRAMEWORK §3 are taken as given.
Every "PROVED" below is relative to them (and to P450, P2, T3 as quoted in FRAMEWORK §2). "Not admissible" always means
"no carrier chain exists in the sense of §3 (argued as stated)", which is a statement about the proof method, not
a claim that the limit is non-analytic. Where I could not decide the truth of analyticity I say OPEN.

## 0. Conventions

- Tokens u = (b, p), T = B·P of them. y = g ⊙ x/rms(x) is the input of a block's matrices. Level of a quantity:
  **L0** = everything at θ₀ (forward, backward, loss factors, Ż coefficients, and the *arguments* of the first update's
  kernels); **L1** = everything at θ₁ (forward/backward at θ₁, all scalars; the first update's *outputs* enter, each
  kernel is read once); **L2** = the second update's kernel arguments (histories (G⁽⁰⁾, G⁽¹⁾), gradient read at θ₁) and
  everything after. "k = 2, reading θ₁" in the brief is L2.
- Rows/columns of a hidden-matrix kernel: G(r, s) = Σ_u r_u s_u, r = backward vectors (rows, outer variables), s = forward
  inputs (columns, inner copy). By outer closure each kernel's output F_W(c; r) = −η E_s[Q(G(r,s)) y′(s)] is a bounded
  function holomorphic in c for each r **provided r is CF in the outer chain and s is CF in the inner chain of that kernel**.
  The inner chains of different kernels are different integrals, so **columns need to be CF only separately per kernel;
  rows must be jointly CF** (they are program variables of one outer chain).
- Fresh block of a matrix W at step j: Ẑ^{W y⁽ʲ⁾_u} = (Cholesky combination of earlier members) + pivot·N_new, the new
  coordinates being the L²-residual of {y⁽ʲ⁾_u} on the earlier inputs of W.

**Absorption with a fresh block (the workhorse, a direct instance of §3 "Absorption").** If V = D(c)N_new + m(c, X_<) with
D ∈ GL(K) analytic, m Borel in X_<, holomorphic in c, uniform linear growth in the carriers X_<, and N_new enters no other
CF-required position, then X_new := V is a legal chain element and V is CF. m may contain any outer-closure function
F(c; r) (bounded, holomorphic) and any analytic-coefficient linear combination of earlier carriers (including earlier
carriers that were themselves required CF). **Growth in (C2) is growth in the carrier coordinates, not in the raw Gaussians**,
so a vector that is itself a carrier enters means linearly.

Hypotheses used below (all mark "for convenience" unless stated; necessity discussed in §6):
- H-piv: every pivot and every normaliser energy nonzero at c₀ (Good set Ω).
- H-fresh(j): for every matrix whose θ_j output feeds a non-polynomial argument, the residual Gram of its θ_j inputs
  against its earlier inputs has full rank (= number of distinct tokens). Structural duplicates (same token, same
  context) are merged and read identically.
- H-ρ: the rank ρ of each softmax-Jacobian matrix dS⁽ᵘ⁾(c) is constant on the component of Ω containing c₀.
- H-α: at θ₁ the row-stochastic attention matrices α⁽ᵘ⁾(c₀) used for absorption are invertible (automatic for the causal
  mask: lower triangular with positive diagonal). At θ₀ the scores are exactly 0 in the TP limit (q ⊥ k, scores q·k/n → E[q]E[k] = 0)
  so α is the uniform matrix, **c-free**, and no absorption is needed at L0.
- H-V_k: the stacked error matrix [E⁽⁰⁾; …; E⁽ᵏ⁻¹⁾] (E⁽ʲ⁾ = (p_{uv} − 1[y_u = v])_{u,v}, T × V) has full row rank kT (LM head frozen).
  Necessary count: V − 1 ≥ kT (each E⁽ʲ⁾ has row sums 0).
- H-α_res: residual multipliers α_attn, α_mlp ≠ 0 (otherwise the fresh blocks below vanish).

## 1. Verdict table

Level notation: ✓ = admissible; O1/O2 = obstruction; "—" = no non-polynomial argument occurs, trivial.

| Primitive | (S) SGD ± momentum | (A) Adam / sign / Lion / rel-ε |
|---|---|---|
| Embedding gather (trained) | — all levels (only polynomial uses) | L0 ✓, L1 ✓ (never a non-poly map; enters kernels only via y, absorbed in the top fresh block); L2: **O1** when E is the only source of a kernel's columns (block-1 W_Q, W_K, W_V, §4.3) |
| RMSNorm (rms is a scalar) | — all levels | ✓ (scalar absorbed into carrier scale) |
| Gain g, frozen | — | ✓ |
| Gain g, trained | L0, L1 ✓; L2 **O2** (backward means quadratic) | L0, L1 ✓ (bounded shift); L2 O1 for continuous Q (moving zero set of 1 − λq); sign-valued Q only with extension E2 (§5.3) |
| Residual add | — | ✓ |
| Attention W_Q, W_K, W_V, W_O, scores, softmax, masks | — all levels (PROVED, §2) | L0 ✓, L1 ✓ (explicit carriers, §4.1); L2 ✓ in blocks ≥ 2 given H-fresh, **O1** in block 1 (E-only columns) |
| LM head W_out, trained | — | L0 ✓ and L1 ✓ iff H-V₁ (T ≤ V − 1) ; L2 **O1** (c-dependent argument of Q inside the mixed row, §4.2) |
| LM head W_out, frozen | — | L2 ✓ under H-V_k |
| Cross-entropy (scalars) | — | ✓ |
| Non-gated MLP φ ∈ {GELU, relu, SiLU}, W_in, W_down | ✓ all levels (frozen gains, H-fresh) | L0 ✓, L1 ✓ (H-fresh, no analyticity of φ needed), L2 ✓ for these kernels given H-fresh and finite-step rows (top rows and block-1 columns as above) |
| Gated SwiGLU W_g, W_up, W_down | L0 ✓; L1 **O2** | L0 forward/backward scalars ✓; the first update's effect (kernels of W_g, W_up) **O2**, hence everything after |
| Weight decay (decoupled), β-clocks | scalar contraction of W: polynomial | same |

Overall verdicts (details §5):
- (a) Non-gated GELU/relu/SiLU pre-norm transformer, Adam on everything, gains frozen at 1, LM head trained: **admissible
  through L1** under H-piv, H-fresh(1), H-ρ, H-α, H-V₁, H-α_res (all scalars at θ₀ and θ₁, first update fully).
  **Not admissible at L2** (O1: block-1 attention columns; trained LM-head mixture). With a frozen LM head the top-row part is
  admissible under H-V_k; the block-1 attention-column obstruction remains. Trained gains: O1/E2 at L2.
- (b) Llama-type SwiGLU under AdamW: only L0 scalars admissible; the first update's effect is **O2** at W_g, W_up (term
  Ż^{W_downᵀ dx} = γ SiLU(a) ⊙ b with product growth). OPEN whether the limit is analytic.
- (c) Under SGD: (a) admissible at **all** levels with frozen gains (H-piv, H-fresh(j) ∀ j, H-α_res, α ≠ 0 so fresh
  blocks exist); with trained gains only through L1. (b) SwiGLU: L0 only; O2 at L1 already.
- Answers to the lead's questions: Q1 yes with a rank-ρ analytic factorisation (moving left kernel of dS is *not* an
  obstruction, constant rank is the only hypothesis); Q2 the lead's idea works for the w-part but the *shift* part of the top
  row under a trained head is a genuine O1 (V ≥ T and V ≤ T − 1 are both needed); Q3 SGD gains O2, Adam gains bounded
  (linear growth) but columns not CF; Q4 no assignment avoids O2 for SwiGLU at L1 (shown for all orderings of the
  three blocks, §5.4); Q5 confirmed with one precision (§4.3).

## 2. Primitives with no non-polynomial vector argument

**Prop 2.1 (PROVED, given P2 / Lemma A).** In the TP limit of the model of the brief the only maps acting on vector
coordinates are (i) elementwise φ (non-gated MLP), SiLU(a)⊙b (SwiGLU), (ii) the optimizer kernels Q. Everything else is
polynomial in vectors with coefficients that are functions of scalars:
- gather of E rows: the token to row map is a fixed finite index, no coordinatewise map;
- RMSNorm: rms(x_u) = (E[Z^{x_u}²])^{1/2} is a scalar, analytic where the energy is > 0; x/rms and its backward
  g⊙dy/rms − x̂(x̂·(g⊙dy)) /rms are vector polynomials with analytic scalar coefficients (x̂·dy is a moment);
- gain product g ⊙ x̂: degree-2 polynomial in the vectors;
- attention: scores S_pq = q_p·k_q/n are limit scalars (moments); α = softmax of scalars is analytic; Attn_p = Σ_q α_pq v_q is
  linear in vectors; backward: dS_pq (scalars, softmax Jacobian α_pq(g_pq − Σ_r α_pr g_pr), g_pq = ⟨dout_p, v_q⟩/n) times
  vectors k_q, q_p; any mask is a fixed set of allowed pairs;
- LM head and CE: logits z_v = E[Z^{w_v}Z^{x̂}] scalars, χ = softmax − one-hot analytic scalars.

*Proof.* Each item is listed with its limit rule; the claims are Z^{Wx} = Ẑ + Ż with Ż linear in earlier vectors, Nonlin
only for φ / kernels, scalars only through Moment of polynomials. Analyticity of the scalars below (SGD) is exactly P2
(SGD with softmaxes, normalisers, CE is analytic where normaliser energies are positive); my only addition is that
the Gaussian families have analytic Cholesky data wherever the Grams are nonsingular (H-piv), and that a moment
of a polynomial in carriers with analytic coefficients is analytic (§3 typing, polynomial rule). ∎

**Cor 2.2 (PROVED).** A pre-norm transformer with φ replaced by a polynomial (or with no MLP), trained by SGD ± momentum
± wd, has every limit scalar analytic on Ω for every B, P, V, k, any mask, trained or frozen gains, any number of
steps: there are no non-polynomial arguments at all (P448 Thm 3.1 with the P2 scalar maps). *Hypotheses*: H-piv only.

Hence **under (S) all the difficulty sits in φ (MLP) and, for gains, in product growth**, and under (A) in the kernels.

## 3. Non-gated MLP under SGD

Block: h = W_in y, a = φ(h), out = W_down a. Backward: dm := W_downᵀ dx (the backward vector at the MLP hidden layer),
dh = φ′(h) ⊙ dm. Transpose correction: Ż^{W_downᵀ dx_u} = Σ_{u′} γ_{uu′} a_{u′} with γ scalars (moments, analytic);
a_{u′} = φ(h_{u′}) has **linear growth** in the carrier h for relu, GELU, SiLU (|φ(h)| ≤ |h|), φ′ is bounded.

**Thm 3.1 (SGD, non-gated MLP, all levels; PROVED relative to §3 typing).** Assume frozen gains (g ≡ 1), α_attn, α_mlp ≠ 0,
H-piv, H-fresh(j) for each level j reached. Then the program is admissible.

*Proof by induction on program order.* Carrier chains:
(1) θ₀ forward. For each matrix the family Ẑ^{W y_u} is Gaussian with Gram σ_W² E[y y′] (scalars). Block N_new with D =
Cholesky pivot matrix (analytic, invertible by H-piv). h_u = Ẑ^{W_in y_u} is a carrier (X_{h⁽⁰⁾}); φ(h), φ′(h) are CF
(c-free Borel maps of CF). y itself (an analytic combination of carriers) is only used polynomially (SGD has no kernel).
(2) θ₀ backward. dm_u = Ẑ^{W_downᵀdx_u} + Σγ_{uu′} φ(h_{u′}): block of T members, D = chol of σ²E[dx dx′] (invertible by H-piv),
mean Σγ φ(h) holomorphic in c with linear growth in the carrier h. Set X_dm := dm (absorption). dh_u = φ′(h_u) X_dm,u is CF
(c-free slope in front of a carrier). dx below: dx⁽ℓ−1⁾ = dx⁽ℓ⁾ + analytic·RMS-backward(Σ fresh families); polynomial.
(3) θ₁ forward of W_in. h⁽¹⁾_{u} = Ẑ^{W_in y⁽¹⁾_u} + Ż^{W_in y⁽¹⁾_u} + ΔW_in y⁽¹⁾_u with
  ΔW_in y⁽¹⁾_u = −η Σ_{u′} θ_{u′u}(c) dh_{u′},  Ż = Σ_{u′} γ′_{uu′}(c) dh_{u′}  (γ′ scalar, analytic),
  Ẑ^{W_in y⁽¹⁾_u} = chol(c) h⁽⁰⁾ + D_new(c) N_new,
where D_new = chol(residual Gram), invertible by H-fresh(1) (the residual Gram is analytic in c: it is built from moments of
polynomials of carriers). Hence
  h⁽¹⁾ = D_new N_new + m,  m = chol(c)h⁽⁰⁾ + Σ(−ηθ + γ′)(c) φ′(h)X_dm,
which has the form required by absorption: holomorphic in c, linear growth in the carriers (h⁽⁰⁾, X_dm), **arbitrary
c-dependence of the mixing matrix −ηθ + γ′** (the "moving direction" of D1 is harmless here because the fresh block, not the
shift, carries the argument). N_new enters no other CF-required position (the next uses of Ẑ^{W_in y⁽¹⁾} are as h⁽¹⁾). So
X_{h⁽¹⁾} := h⁽¹⁾ is CF; φ(h⁽¹⁾), φ′(h⁽¹⁾) are CF; mean and joint arguments such as E[φ(h⁽⁰⁾)φ(h⁽¹⁾)] only need carriers X_{h⁽⁰⁾}, X_{h⁽¹⁾}.
(4) Higher levels. Repeat: da⁽¹⁾ = Ẑ^{W_downᵀ dx⁽¹⁾} (fresh, H-fresh) + Σγ φ(h⁽ʲ⁾) (linear), dh⁽¹⁾ = φ′(h⁽¹⁾) X_{dm⁽¹⁾}; h⁽²⁾ gets another fresh block
with means Σ_j S_j(c) φ′(h⁽ʲ⁾)X_{dm⁽ʲ⁾}, all linear in the carriers. Every Ż is Σ(scalar)·(backward or forward vector that is a
carrier or a c-free Borel function with linear growth of carriers), so (C2) holds at every level.
(5) Every integral is one of: moment of a CF function times a CH_poly factor (analytic by Lemma A), a Ż coefficient (a Stein /
regression coefficient = moment of the same type), a pivot or residual Gram entry (analytic), a normaliser energy (moment). ∎

*Where the hypotheses are used.* H-fresh(j) in step (3): without it V⁽ʲ⁾ is an analytic mix of earlier CF carriers plus a c-dependent
non-Gaussian shift, which is O1 (see §6 for the two-layer net, where the inputs are data and y⁽¹⁾ = y⁽⁰⁾). α ≠ 0: the
fresh blocks of the layers below the attention (the W_O family) exist only if the branch is on.

**Remark 3.2 (the same chain works for relu with its kinks).** Because every non-polynomial argument is CF, no analyticity of
φ is needed, only that φ, φ′ are c-free Borel maps; NA holds because h⁽ʲ⁾ has a density (fresh block, D invertible). So relu,
GELU, SiLU are treated identically (SiLU poles at ±iπ never matter: arguments are CF, not complexified).

**Remark 3.3 (where D1 is recovered).** If every matrix were fed by data (y⁽¹⁾ = y⁽⁰⁾, no trained embeddings), N_new does not exist and
the only fix is a ray: along η = tη̂ with constants fixed, −ηθ(c) = t S₀, V = h + tY(carriers) and the scalar t is absorbed
into the carrier of the backward block (D = t·p). This is D1; the transformer differs because embeddings and the fresh W_O,
W_down outputs make y⁽ʲ⁾ new at every step.

## 4. Adam on everything

Q(G) for a kernel with history (G⁽⁰⁾..G⁽ʲ⁾); Q is a bounded c-free Borel map of its (CF) arguments (Q₀; relative ε̃ is
Remark 4.5). Scale invariance of Q₀ lets a common positive scalar in front of G be dropped, but **not** different
scalars on different tokens or different steps. All rows below are carriers whose carrier block absorbs such scalars.

### 4.1 Attention (question 1)

Kernel of W_Q (block with tokens u = (b,p)): G(i,j) = Σ_u y_u(j)ᵀ dS⁽ᵘ⁾ k_u(i), where for each example the P × P matrix dS = (dS_pq)
(analytic scalars) has dS·1 = 0 (softmax shift invariance), rank ρ ≤ P−1 (causal mask: rows p have
support q ≤ p). k = Ẑ^{W_K y} is the T-member Gaussian family of W_K, y = columns.

**Prop 4.1 (PROVED, relative to §3).** Let H-ρ hold and let the top fresh block of the stream feeding the attention (or, in block 1,
the embedding block, see 4.3) have T independent members and nonzero coefficient. Then the kernel G of W_Q is CF with
  row carriers κ = Bᵀ(c)k  (ρ combos),  column carriers ζ = Aᵀ(c)y  (ρ combos),  G = Σ_{a≤ρ} κ_a ζ_a,
where dS(c) = A(c)B(c)ᵀ is an analytic rank factorisation, and Q(G) is c-free Borel in (κ, ζ). The same holds for W_K (rows dk = dSᵀq) and W_V (rows
dv_q = Σ_p α_pq dout_p, with H-α; at θ₀ α is the uniform c-free matrix, rows are then c-free mixtures of dout: no absorption needed).

*Proof.* (i) Factorisation. Near c₀ with constant rank ρ choose index sets R, C with dS_{RC}(c₀) nonsingular (minor nonzero; zero sets are
removed from Ω, a minor ≡ 0 on a component gives smaller constant ρ: O3-structural, pattern constant). Then
dS = dS_{·C} dS_{RC}^{-1} dS_{R·}, analytic, A = dS_{·C}, Bᵀ = dS_{RC}^{-1}dS_{R·}. The **moving left kernel is irrelevant**: only the
equality rank = ρ is used, plus the fixed right kernel 1.
(ii) Row side. κ = Bᵀ(c)k. The block k is a T-dim Gaussian block; complete Bᵀ(c) by fixed rows E_c (chosen with D(c₀) = [Bᵀ(c₀); E_c]
invertible; possible since Bᵀ(c₀) has full row rank ρ ≤ T). Set X_k := D(c)(chol·N_k) + (analytic mean). κ is CF; the remaining coordinates
of k enter only polynomially (score scalars, Cholesky), so absorption is valid.
(iii) Column side (inner chain of this kernel). y_u = x̂_u = (top fresh block contribution) + earlier: y = a_top(c) N_top + m(c, X_<) where a_top = (α_mlp/rms) × (position-diagonal invertible) ×
chol. Complete Aᵀ(c) by fixed rows, D̃ = [Aᵀ; fixed]·a_top: ζ = Aᵀ y = Aᵀa_top N_top + Aᵀ m: absorbed (mean Aᵀ(c)m: holomorphic, linear).
(iv) Outer closure: H(r, s) = Q(Σ_a κ_a(r) ζ_a(s)) y′(s) is c-free bounded × polynomial, so F_Q(c; κ) is holomorphic and bounded;
with κ CF the composite F_Q(c; κ) is CH-bounded. ∎

*Joint requirements across W_Q and W_K.* Δq = F_Q(c; Bᵀk) and Δk = F_K(c; Aᵀ_K q): independent blocks k, q, each absorbed on its own; the L1 score
E[Δq_p Δk_q] = E_i[F_Q(κ)_p F_K(κ′)_q] is a moment of a product of CH-bounded functions of independent CF carriers: analytic. Cross terms
E[q_p Δk_q] = E[q_p F_K(c; A_Kᵀq)] contain q **polynomially** and inside κ′: allowed (CH_lin factor times c-free Borel map of CF).

*On the lead's concern about "per-integral column carrier = invertible mix of the P members of one family".* It is exactly (iii)
but needs D̃ invertible, which works because Aᵀ has full row rank ρ and is completed by constant rows, not because dS is invertible. When y is a function of the embedding block
only (block 1) the fresh block is the embedding block and the number of its distinct members is V_batch (= distinct tokens in the batch): **H-tok: the contraction
of Aᵀ(c) over repeated tokens has rank ρ (e.g. distinct tokens in the sequence, V_batch ≥ ρ)**; otherwise some ζ_a are
dependent with c-dependent coefficients: O1.

At L1 (second use) the new inputs y⁽¹⁾ have their own fresh components (H-fresh(1)), so the k⁽¹⁾, q⁽¹⁾ blocks at θ₁ are fresh blocks and the same absorption is available;
the θ₁ attention weights α⁽¹⁾ = softmax(S⁽¹⁾) are analytic non-uniform scalars (H-α).

### 4.2 LM head and the top of the stream (question 2)

Top row variable: r_{u}^{top} = dx_top,u = (1/rms)(g⊙(Σ_v e_{uv}w_v) − x̂_u(x̂_u·(g⊙Σ_v e_{uv}w_v))) = (Ew)_u + a_u x̂_u with the scalar a_u = −x̂_u·(Ew)_u/n·(…)
a moment: **E(c) = (e_{uv}), T × V analytic in c, row sums 0, w_v iid N(0, σ_out²) base block of V coordinates.**

**Prop 4.2a (PROVED, relative to §3). L1 with trained head.** Under H-V₁ (rank E(c₀) = T, so T ≤ V − 1) the rows r⁽⁰⁾_top are CF: set D(c) = σ_out[E(c); F] with F a fixed
(V−T) × V completion, X_w := D N_w + 0. Then Σ_v e_{uv}w_v = X_w[1..T] is CF; a_u x̂_u is an analytic scalar times a carrier x̂_u that is itself CF: *absorb* by adding a
sub-block? a_u x̂_u: x̂_u is CF (carrier) and a_u(c) is an analytic scalar ⇒ the sum (Ew)_u + a_u(c) x̂_u is a **mean shift of the carrier X_w[u]** by an analytic multiple of an earlier carrier
(order x̂ block first), holomorphic with linear growth. So r_top := X_w[1..T] + a x̂ is a legal chain element (absorption), CF. ∎
Also G_v = Σ_u e_{uv} x̂_u for the LM-head kernel itself: one integral per v (separate integrals): CF by absorbing the combination e_{·v}(c) in the top fresh block of
x̂ (a_top invertible); a joint pair (G_v, G_{v′}) needs 2 independent combos, and so on; each scalar (logit z_v⁽¹⁾) is one integral, so the V-fold joint requirement does **not**
arise at L1.

**Prop 4.2b (L2, trained head: not admissible).** At θ₁: w⁽¹⁾_v = w_v − η t Q(G_v), G_v = Σ_u e⁽⁰⁾_{uv}(c) x̂_u, and the row r⁽¹⁾_top,u = Σ_v e⁽¹⁾_{uv}w_v − η t Σ_v e⁽¹⁾_{uv}Q(G_v) + (…).
The pair (r⁽⁰⁾, r⁽¹⁾) is required jointly CF (history of the kernels of the top block's W_O, W_down and of the embedding).
(1) The w-part requires the stacked matrix [E⁽⁰⁾; E⁽¹⁾] (2T × V) of full row rank 2T: V − 1 ≥ 2T.
(2) The shift part requires, for r⁽¹⁾ to be a legal carrier, that m(c, ·) = −ηt Σ_v e⁽¹⁾_v(c)Q(G_v(c)) be **holomorphic in c for fixed carriers**. Q is not analytic, so each G_v must be c-free:
G = Eᵀx̂ (V combos of the T carrier members) must be absorbed, which requires the V × T matrix E⁽⁰⁾ᵀ to have full row rank V, i.e. **V ≤ T**.
(1) and (2) are incompatible (rank E ≤ V − 1 < V ≤ T ≤ V − 1). The mixed row is CF under no chain with the base blocks (w, x̂); *argument that no chain exists*: the only fresh Gaussians entering r⁽¹⁾ are the w_v and the x̂'s fresh
coordinates; the V arguments of Q are V distinct c-dependent combinations of ≤ T independent carrier coordinates; if V > T they carry c-dependent linear relations that cannot be removed by any carrier
change of the x̂ block (D x-independent), and if V ≤ T the w-rows (T of them, V coordinates) are dependent with c-dependent relations. **Verdict: O1 (a coordinate-family required in non-polynomial positions at two non-proportional c-scales)**.
With a **frozen LM head** (2) disappears and (1) is the only condition: H-V_k. Obstruction truth OPEN (§6).

**Lower blocks (slope 1, fresh coordinates).** dx⁽ℓ−1⁾ = dx⁽ℓ⁾ + α_ℓ·RMSback(Σ fresh families W_Qᵀdq, W_Kᵀdk, W_Vᵀdv, W_inᵀdh, W_gᵀ… ) + (analytic combos). With
slope 1 on the carrier dx⁽ℓ⁾ (c-free) the *new* terms form a fresh Gaussian block with invertible D (chol of the sum of the families' Grams, α_ℓ ≠ 0), so X_{ℓ−1} := dx⁽ℓ−1⁾ is a legal carrier **independently of V**.
The set of rows for W_O, W_down, W_in of block ℓ is then CF: α_ℓ dx⁽ℓ⁾ (a uniform positive scalar, dropped by scale invariance of Q₀ for ε = 0 or relative ε̃), φ′(h)X_dm (c-free slope).
Thus **only the top block needs V (the lead's condition) and only for the w-part with a frozen head**.

### 4.3 Embeddings (question 5)

**Prop 4.3 (PROVED, relative to §3).** The updated embedding E⁽¹⁾ = E⁽⁰⁾ − ηt Q(G_E), G_E,tok = Σ_{u: tok(u)=tok} dx_u⁽⁰⁾ (a vector-type parameter: rows are the backward carriers):
(i) never a non-polynomial argument directly: E enters only x = E + Σ_ℓ(...) which enters (a) rms (scalar moment: moment of c-free bounded Q times CH: analytic), (b) MatMul Gaussian families (covariance moments), (c) the
residual sum. Confirmed: **no carrier is needed for E as a variable**. G_E is an argument of Q, and its arguments are rows dx_u (CF carriers, §4.2): CF.
(ii) **One precision**: E (or x̂ of block 1) appears as the *column* variable of the first block's W_Q, W_K, W_V kernels, so it *is* required CF there, at each kernel separately (inner chains).
At L0, L1: y⁽⁰⁾ = E/rms₀(c): absorb the scalar: X_E := (σ_E/rms₀)N_E ✓ (distinct inner integral per kernel, so the different scalings of E needed by different layers never occur in one integral).
At L2: columns (s⁽⁰⁾, s⁽¹⁾) jointly: s⁽⁰⁾ = E/rms₀ ≡ X_E, s⁽¹⁾ = (E − ηt q_E)/rms₁ with q_E = Q(G_E), E enters twice with scalings 1/rms₀, 1/rms₁ whose ratio is c-dependent and an
extra c-dependent bounded term ηt q_E(carriers of dx): **O1** (one source N_E, two CF-required variables related by a c-dependent non-linear relation; same shape as CE-3a: one coordinate with two
c-shifts). Under SGD no kernel exists, so no obstruction. ∎ (the obstruction claim is within §3 chains; truth OPEN)

### 4.4 Non-gated MLP under (A)

**Prop 4.4 (PROVED, relative to §3).** Assume H-fresh(1), H-V₁. L0 kernel arguments of W_in: r_u = φ′(h_u)X_dm,u, s = y_mlp (CF via the top fresh block, W_O family or earlier), G = Σ_u r_u s_u CF; W_down: r_u = α_mlp dx_u (CF carrier),
s_u = φ(h_u) = c-free Borel of CF. L1: h⁽¹⁾_{u} = D_new N_new + m with
  m = chol(c)h⁽⁰⁾ + Ż(c) + F_in(c; r_in),  F_in := −ηt E_s[Q(G_in(r,s)) y⁽¹⁾(s)] (bounded, holomorphic by outer closure),
and Ż(c) = Σ γ′ dh_u (linear growth, φ′ bounded, dm carrier). So h⁽¹⁾ is CF by absorption: all L1 scalars involving φ(h⁽⁰⁾), φ(h⁽¹⁾), φ′(·) jointly are admissible, for relu, GELU and SiLU alike. L2 for the MLP kernels in blocks above the
embedding: rows r⁽⁰⁾ = φ′(h⁽⁰⁾)X_{dm⁽⁰⁾}, r⁽¹⁾ = φ′(h⁽¹⁾)X_{dm⁽¹⁾} are jointly CF (each a CF carrier with c-free slope; X_{dm⁽¹⁾} has its own fresh block since dx⁽¹⁾ has a new
component by H-fresh), columns (y⁽⁰⁾, y⁽¹⁾) are jointly CF since each has its own top fresh block (frozen gains): admissible. ∎

**Remark 4.5 (relative ε̃).** Q_ε̃(G) = Σ a_l g_l / (√(Σ b_l g_l²) + ε̃ s) with s the (analytic, absorbed) gradient scale: for Re ε̃ > 0 the denominator has real part ≥ √(Σ b g²) hence
|Q_ε̃| ≤ |Q₀|-bound, and Q_ε̃ is holomorphic in ε̃ for each g. So Q_ε̃(g) is bounded, c-free in g, holomorphic in ε̃: outer closure holds with ε̃ among the constants (PROVED by the pointwise bound; one needs "bounded c-free Borel map" in the closure rule extended to "bounded, holomorphic in the constants",
which is trivially the same proof). **Lion, sign** are Q₀ with β₂ = 0, discontinuous: same, with NA (atoms at zero of G excluded by densities of the carriers). **AdamW decoupled weight decay**: W ← (1−ηλ)W − ηQ: analytic scalar contraction of W and of its Gaussian family: polynomial, no change.

## 5. Obstructions

### 5.1 Gains under SGD (question 3)

g⁽¹⁾ = 1 − η Σ_u χ-weighted (dy_u ⊙ x̂_u): **product of two carriers** (quadratic growth). Where does that growth matter?
- *L1, SGD*: y⁽¹⁾ = g⁽¹⁾ ⊙ x̂⁽¹⁾ enters only Gaussian families (covariances = scalar moments of polynomials) and Ż coefficients
  γ′ = scalar regression coefficients (analytic). The means m of θ₁ forward carriers contain γ′ × (backward vectors dh⁽⁰⁾), which are linear. **Admissible** (Thm 3.1 holds through L1).
- *L2, SGD* (backward at θ₁): dy⁽¹⁾ = W_in⁽¹⁾ᵀ dh⁽¹⁾ = Ẑ^{W_inᵀdh⁽¹⁾} + Σγ y⁽ʲ⁾ with y⁽¹⁾ = g⁽¹⁾ ⊙ x̂⁽¹⁾ of quadratic growth in carriers; the lower blocks' dh⁽¹⁾ = φ′(h⁽¹⁾)⊙da⁽¹⁾ then carry quadratic means, and the
  θ₂ forward argument h⁽²⁾ = D N_new + m with m ∋ −η Σ θ dh⁽¹⁾: **(C2) fails, O2.** Explicitly the offending term is the Ż part of the carrier X_{dy⁽¹⁾}: mean γ·(g⁽¹⁾x̂⁽¹⁾), |·| ~ |dy||x̂|.
  E exp(δ²|m|²) = ∞ for the complexified chain density (E exp(δ² a² b²) diverges once δ² a² ≥ const).
- *Frozen gains*: g ≡ 1, y linear in carriers, no O2. **Recommendation**: frozen gains (or a gain with lr 0) restores Thm 3.1 for all levels; this is a convenience hypothesis, not a necessity claim.
- *Why this is a proof-method obstruction only*: for a scalar toy, E[F(a + λ w(a) b N)] (w c-free) with λ analytic is analytic on λ ≠ 0 (scale-family / Gamma carrier), so the true limit may be analytic; the typed chain just cannot show it. A "scale-family (Gamma / Gaussian-chaos) carrier" would be an extension of §3.

**Gains under (A).** g⁽¹⁾ − 1 = −ηt Q(G_g) with |Q| ≤ C, G_g = Σ_u dy_u ⊙ x̂_u (rows carriers, CF) so q := Q(G_g) is c-free bounded: **linear growth** (the question's guess is right: bounded shift, no O2).
y⁽¹⁾ = (1 − λ(c) q) x̂⁽¹⁾, λ = ηt: as a *column* of a level-2 kernel it must be CF jointly with y⁽⁰⁾ = x̂⁽⁰⁾. x̂⁽¹⁾ = D N_new + m is a carrier but the slope (1 − λ(c)q(x)) depends on both c and x. Cases:
- Q sign/Lion (q ∈ {−1,0,1}, c-free finite-valued cells): on each cell the slope is a c-dependent scalar and can be absorbed cellwise; this needs **extension E2** of (C1): D_j(c, κ(x_<j)) with κ a finite-valued c-free measurable cell index (Lemma A applied cell by cell would give it; not in §3). Excluding λ = ±1 (D singular) from Ω.
- Q continuous (Adam): the slope vanishes on the c-moving hypersurface {q(x) = 1/λ(c)}: **O1/O3-type, OPEN** (candidate non-analyticity of CE-3b type: E over a continuous q of |1−λq|-type kernels is analytic in λ iff the c-free density of q is analytic near 1/λ; it is not in general).
- At L0, L1 gains are admissible (the first update's G_g needs only rows CF and the vector update Z^{g⁽¹⁾} = 1 − ηt q enters polynomially in Gaussian families).

### 5.2 Frozen vs trained gains in the table

SGD: L2 O2 (trained), none (frozen). Adam: L2 not admissible for continuous Q (trained), no extra obstruction (frozen).

### 5.3 SwiGLU (question 4)

Block: a = W_g y, b = W_up y, m = SiLU(a) ⊙ b, out = W_down m. Backward: dm = W_downᵀdx = Ẑ^{W_downᵀdx} + Σ_{u′} γ_{uu′} m_{u′}, da = dm ⊙ b ⊙ SiLU′(a), db = dm ⊙ SiLU(a).
Here m = SiLU(a)·b has **quadratic growth in the carriers (a, b)**; this is the first appearance of a superlinear mean.

**Which variables need carriers.** SiLU(a), SiLU′(a) are non-polynomial in a ⇒ a⁽ʲ⁾ must be CF. b is only multiplied *at θ₀*: b⁽⁰⁾ needs no carrier for the θ₀ forward (polynomial).
But b **enters the argument a⁽¹⁾** through da (= b ⊙ SiLU′(a) ⊙ dm), hence b is not "only multiplied" at L1.

**Prop 5.3 (PROVED as a statement about chains; O2).** Let c₀ ∈ Ω and suppose the argument a⁽¹⁾ must be CF. Then no chain satisfying (C2) exists whose elements are the three blocks N_a, N_b, N_dm
(Gaussian blocks of W_g, W_up, W_downᵀ at θ₀) in any order, in either optimizer. Explicitly
  a⁽¹⁾ = D_new N_new + chol·a⁽⁰⁾ + Γ(c)·da, da = b SiLU′(a)(p N_dm + γ SiLU(a) b),
with Γ(c) = −ηθ + γ′ (S) or Γ = γ′ (A; here γ′ ≠ 0 generically because the row of the W_O-kernel of the same block contains W_gᵀda, so y⁽¹⁾ depends on Ẑ^{W_gᵀda}; plus the bounded F_g(c; da) which is harmless).
*Proof.* The three blocks are independent Gaussians; their order is a permutation. The vector dm has c-dependent conditional mean γ(c)SiLU(a)b given (a, b), and da = b SiLU′(a)dm.
Orders with N_dm after N_a, N_b: the carrier X_dm = D N_dm + γ(c)SiLU(a)b has mean of growth |a||b| ≥ linear: (C2) fails for the chain of the vector dm, or for X_da (mean γ b² SiLU′(a)SiLU(a), quadratic). Orders with N_dm first: X_dm := pN_dm (D = p, mean 0, fine),
but then the variable dm is *not* X_dm: dm = X_dm + γ(c) SiLU(a)b, a c-dependent non-linear function of later carriers, so dm is CH_poly, not CF, and da = b SiLU′(a)dm is not CF; the argument a⁽¹⁾ then contains
Γ(c) b SiLU′(a)(X_dm + γ SiLU(a) b): c-dependent combination of CF variables of two independent sources (b with two c-weights: linear-in-b term with slope γ and the explicit factor b),
no absorbing block exists since N_b already enters CF-required b SiLU′(a) and a⁽⁰⁾ is required CF jointly (loss at θ₁ contains SiLU(a⁽⁰⁾)SiLU(a⁽¹⁾)). Absorbing a⁽¹⁾ into N_a (D = pivot) fails because a⁽⁰⁾ is also required CF and a⁽¹⁾ − a⁽⁰⁾ = Γ(c)·da(a⁽⁰⁾, b, N_dm) is not of the form D N + m(c, ·) with N new.
The remaining option, the complexified variance form on the pair (b, dm | a) (conditionally jointly Gaussian with covariance Σ(c,a) = σ_b² v vᵀ + p² e₂e₂ᵀ, v = (1, γ(c)SiLU(a))), also fails: for complex γ_C = γ + iδ,
 Re(zᵀΣ_C z) = σ_b²[(z₁ + γ S z₂)² − (δ S z₂)²] + p² z₂² (S = SiLU(a)) is negative for z₁ = −γ S z₂ once σ_b² δ² S² > p²: the sector hypothesis of T3 Lemma 1.4 fails **uniformly in no neighbourhood**, for large |a|. ∎ (within the stated chains)

**Which level.** (S): L0 ✓ (all θ₀ scalars; a⁽⁰⁾ Gaussian family, SiLU(a⁽⁰⁾) CF, m polynomial moments). L1 ✗ O2 (a⁽¹⁾ above). (A): θ₀ forward/backward scalars ✓, but the **kernels of W_g and W_up** at L0 already require
rows da = b SiLU′(a)dm and db = SiLU(a) dm to be CF; dm = pN_dm + γ SiLU(a) b needs (C2) ✗ (same chain argument). W_down's kernel (rows dx, columns m = SiLU(a)⊙b, c-free Borel of CF a, b) is fine. So under (A) the *first update's effect* is outside §3 for the gated blocks: O2 at L0-kernel level.
**At k = 2 (reading θ₁): no assignment avoids O2** (shown above for all orders and for the variance form), **and at k ≥ 3 it persists** (da⁽¹⁾ has the same structure at every step). A scalar test: along a ray, B = 1, one gated block,
θ(t) = E[F(a + t Γ b SiLU′(a)(pN + γ SiLU(a)b))]: via the chaos expansion E[b^{2j}] growth the Taylor series at t = 0 has factorially divergent coefficients, so analyticity can only hold on t ≠ 0 (like T3 Prop 1.3); on t ≠ 0 it is plausible but not provable with §3. OPEN.

**Gated MLP is the first primitive violating (C2) already at the level of a single backward vector;** non-gated has φ(h) linear growth.

## 6. Necessity of the hypotheses (marked) and what remains OPEN

| Hypothesis | Status |
|---|---|
| H-piv | convenience: zero pivots are structural (O3) and pattern-constant on components |
| H-fresh(j) | **necessary for this proof**: without it h⁽ʲ⁾ has no absorbing fresh block; two-layer net with data inputs is the counterexample (R2-D: O1 for k ≥ 2 jointly in two lrs); rays (D1) restore k = 1 only |
| H-ρ | convenience (structural) |
| H-α, uniform α at θ₀ | θ₀ uniform is a fact; θ₁ invertibility convenience (rank-deficient: use factorisation as in 4.1) |
| H-V₁ (T ≤ V − 1 distinct error rows) | necessary for the chain of Prop 4.2a (counting); necessity of analyticity OPEN. In the regime BP > V − 1 the T row variables (Ew) are dependent with c-dependent relations: **OPEN** |
| H-V_k: V − 1 ≥ kT (frozen head) | same status; L2 trained head: O1 regardless |
| H-tok: block-1 columns | necessary for the carriers; repeated tokens reduce the rank of the contracted Aᵀ(c) |
| H-α_res | necessary for existence of fresh blocks below |
| frozen gains (S, L2) | convenience (O2 otherwise) |

**Remarks on §3 itself.**
1. (C1) requires D x-independent, so cellwise slopes (E2) and multiplicative slopes (1 − λ(c) q(x)) of §5.1 are not covered; E2 is an easy extension, the continuous-slope case is not.
2. The typing "every argument of a non-polynomial map must be CF" is *sufficient*. For entire φ with |φ(z)| ≤ C(1+|z|)^q e^{κ (Im z)²} (GELU) CH_lin arguments (|Im V| ≤ δ(1+|x|)) would also pass by domination (E exp(κδ²(1+|x|)²) < ∞ for small δ): a typing extension relying on the quantitative form of Lemma A's domination (|ρ_c(x)| ≲ e^{−|x|²/(2σ̄²) + O(δ)|x|²}); **not proved here**, I did not need it for Thm 3.1/Prop 4.4 because fresh blocks make the arguments CF directly. SiLU (poles) and relu (no extension) are not covered by it. It would matter only if H-fresh fails.
3. Outer closure is used with "G(r, s) c-free in the *carrier coordinates* (κ, ζ)", not in the raw variables; this is how row/column absorption of dS(c) happens. The closure statement as quoted (a c-free H(c-free Borel in y, x)) is exactly what is used.
4. Lemma A is used with a different chain per integral (stated in §3). I rely on holomorphy radius uniformity: the radius for F_Q(c; κ) comes from the inner chain, independent of κ (bounded by C′ uniformly). Fine as stated.

## 7. Summary answers

1. **Q1 (attention under A).** Yes: dS = AB^T analytic factorisation of constant rank ρ; row carriers κ = Bᵀk absorbed in the W_K block, column carriers ζ = Aᵀy absorbed in the top fresh block of the stream; the moving left kernel is not an obstruction, constant rank is the only hypothesis. W_K symmetric, W_V rows αᵀdout (absorbed in the W_Oᵀ block, H-α; uniform c-free at θ₀). L2: O1 only in block 1 (embedding columns). Details §4.1, §4.3.
2. **Q2 (top of stream, A).** The lead's idea works for the w-part when V − 1 ≥ (#steps)·T and the head is frozen. For a trained LM head the shift part gives O1 at L2 (needs V ≤ T and V − 1 ≥ T). Lower blocks absorb a fresh block (slope 1) and need no V condition (§4.2).
3. **Q3 (gains).** SGD: O2 from L2 (quadratic means in backward vectors), not at L1. Adam: g − 1 bounded, linear growth, but columns y⁽¹⁾ not CF for continuous Q. Frozen gains remove both (§5.1).
4. **Q4 (SwiGLU).** O2 at L1 in both optimizers (and the first update's effect under A). No assignment avoids it at k = 2 or k ≥ 3 (all orders of (a, b, dm), plus the variance form). b needs a carrier at L1 since it enters a⁽¹⁾ through da. θ₀ scalars are fine (§5.3).
5. **Q5 (embeddings under A).** Confirmed: never a non-polynomial map directly; only precision: the first block's column variable is E-only (L2 obstruction, §4.3).

Overall table: see §1. Overall: (a) admissible through L1 (A) / all levels (S, frozen gains); (b) L0 only; (c) as stated.

## 8. What I could not do, and the most valuable next step

- Prove or refute the truth of analyticity at the obstructed points (O1 at L2 under Adam; O2 for SwiGLU). I only showed the §3 chains fail. The cheapest informative test: the scalar family θ(t) = E[F(a + tΓ b SiLU′(a)(pN + γ SiLU(a)b))] in §5.3 (is it analytic on t ≠ 0?) and the CE-3a analogue for the block-1 attention columns.
- An extension of §3 to **scale-family / Gaussian-chaos carriers** (b·N has a Bessel law, b² a Gamma law, analytic in scale for Re scale > 0) would decide SwiGLU; this is the most valuable next step, because SwiGLU (Llama, DeepSeek) is the release target.
- A proof of E2 (cellwise D) for sign/Lion gains and of the necessity of H-V_k (T ≥ V regime is the practical one).
- Muon and the Moment-type optimizers were not treated (not in the brief).
