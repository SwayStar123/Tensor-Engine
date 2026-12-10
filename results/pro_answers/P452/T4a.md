# P452 T4a — the trained CLT for entrywise (AdamW / sign / Lion) updates of hidden matrices

Scope: T4 item 1 (the CLT itself). Items 2–4 (tightness only, failure programs, consequences) are another part.
Givens are cited by their §3 names (Lemma R, Lemma Z, Lemma Z′, Thm 1/3, Prop 4.2–4.4, §4.5; details in
`P450/round2/B_CLT.md`). Scripts in `scripts/t4a/` (seeds fixed in each file): `clt_outer.py` (model, theory with a small outer sample,
executed networks; outputs `clt_outer.out`, `run_b1.out`, `run_b2.out`), `clt_theory2.py` (Var IF on 10⁶ points;
`theory2.out`), `clt_cov.py` (joint law with the column Gram; `cov.out`). Revised after the referee report
(`referee/T4a_referee.md`); numbers marked "referee" are computed by its scripts in `scripts/ref_t4a/`. Previous version:
`T4a_v1.md`.

## 0. Verdicts

| # | Statement | Verdict |
|---|---|---|
| R⁺ | **Lemma R⁺.** Lemma R holds verbatim for NE⊗OR⊤ programs whose Outer instructions have **one summed index** (y_i = n^{−1}Σ_jψ(x_i, x_j); entrywise-trained matrices W_k = (1−tη̂λ)^kW₀ − Σ(tη̂/n)Q(…) need only this): every vector is X(ω_i; P_n), every scalar θ(P_n), for one *measure program* evaluated at the empirical measure P_n of iid rows; its value at P is the TP recursion (identified directly, no Master Theorem) | **PROVED** (§1) |
| Q | **Lemma Q.** Bias-corrected Adam with β₂ > 0 and ε > 0: Q_ε is bounded, C¹, with ∇Q_ε globally Lipschitz (constant ∝ 1/ε²); C^∞ off 0 | **PROVED** (§2) |
| A | **Theorem A (smooth trained CLT, any depth, any k).** NE⊗OR⊤ programs (one summed index) whose Nonlin, Moment and Outer kernels are PC^{1,1} (C¹ with polynomially weighted Lipschitz gradient), Scalar maps C^{1,1} near the limit, Gaussian matrices, (RS), n-independent constants: √n(Θ_n − Θ̊) = n^{−½}Σ_i IF(ω_i) + o_P(1) ⇒ N(0, Var IF), **centred at the TP limit**, IF from an influence recursion with two-point fields (§3.2). Covers the release models trained by **AdamW at fixed relative ε̃ > 0** (hidden matrices, vectors, scalars), SiLU / SwiGLU / GELU / tanh, RMSNorm, attention over fixed positions, CE / MSE, fixed batch, k steps, any B, **provided (RS) holds at every MatMul** (checkable on limit Grams; it fails when a damped zero-limit-gradient step makes s̊² = 0, a case not covered, §3.1). By-product: ‖θ(P_n) − Θ̊‖_q = O(n^{−½}) for the localised measure program; for the actual program only O_P(n^{−½}) | **PROVED** (§3) |
| A′ | n-dependent constants (ε̃_n → ε̃ > 0, schedules): centring Θ̊(c_n) | **PROVED** (Cor 3.4) |
| B | **Theorem B (discontinuous kernels, discontinuity depth one).** Outer kernels Q(κ(ω_i, ω_j; ϑ))·φ(x_i, x_j) with Q bounded Borel (sign, Q₀ under H_ε, Lion), κ a *pre-Outer row-wise pair argument*, φ PC^{1,1}; under (OBL) and (OD) (Outer analogues of (BL), (D), §4.1) the conclusion of Theorem A holds, with a flip-surface term K′ in the influence recursion. **Verified scope** (all hypotheses checked via Prop B.2): the §6 class, i.e. forward reads at step 2 through a top hidden matrix after one sign / Adam-H_ε / Lion step, backward row = ϑ-free factor × tanh-type derivative, anti-concentrated columns with (P3), any B, vectors and scalars frozen or trained by a C^{1,1} rule. (OBL) is **false** for SiLU / GELU / SwiGLU backward rows, hidden matrices below the top, and transposed reads with Gaussian columns; the release model at k = 2 under H_ε / sign / Lion is **OPEN** (§4.3) | **PROVED** as a conditional theorem under (OBL), (OD) (§4) |
| B.2 | Sufficient condition for (OBL), (OD) at step 1 (bilinear kink argument, row factor with \|ρ\|^{−1} ∈ 𝒲 up to ϑ-free factors, column anti-concentration at 0). Holds for tanh-type backward rows in the forward orientation (e.g. §6). For SiLU / GELU / SwiGLU or innovation-carrying backward rows, and for transposed reads with Gaussian columns, (OBL) itself fails, not only (P1) | **PROVED** (§4.3) |
| B.3 | H_ε at step 1 under Prop B.2's (P1)–(P3) with λ ≡ λ′ ≡ 1, and ε_n/s_n = O(n^{−½−γ₀}), γ₀ > 0 (*for convenience*: the centring shift is numerically O(ε); the sub-polynomial case is not proved): same CLT as sign, centred at the TP limit. Does not cover §6's model (λ = v_i). The CLT-scale boundary √nε_n/s_n → ε′ > 0 is not covered; a finite centring shift is expected | **PROVED** with (P3) (§4.4) |
| G | General case: sign / Q₀ / Lion at k ≥ 3 (histories whose entries contain earlier Outer outputs), and any mix with row-level kinks (sign / Adam-H_ε on vectors, relu) | **OPEN**. The strong-induction obstruction is proved (§5): after a row-level (codimension-1) discontinuity the per-row deviation is O(1) on an n^{−½}-fraction of rows (P_n\|D\|² ≍ n^{−½}, Example 5.1), so the induction behind A and B cannot propagate (this is a failure of the method, not of the CLT). Three pieces are missing: (FL), a flip-count LLN under a data-dependent perturbation (§5.2, variance heuristic n^{−3/2}); sup-norm or surface-trace control of level-1 remainders; Theorem B⁺ (row-level kinks, sketched only) |
| Num | Model of §6 (B = 2, frozen Gaussian features, tanh, one step, ε = ½ and sign): executed networks (n = 150–1500) agree with Var IF within 1.3 se; Cov with the column Gram 0.105 / 0.103 (se 0.009) vs theory 0.110 / 0.107, and −0.14 / −0.20 if the two-point Outer term k₁ is dropped. Theory systematic error ≈ 0.003. Confirmed independently by the referee (quadrature, Gâteaux check, fresh seeds; dropping k₁ rejected at 26–79 se) | confirmation only (§6) |

**One-line answer to item 1.** The trained CLT centred at the TP limit holds for AdamW-trained hidden matrices at
any fixed relative ε̃ > 0, at any depth and any number of steps, whenever (RS) holds at every MatMul (Theorem A). Under
H_ε (Q₀), sign and Lion it is proved at step 2 for the §6 class: forward reads through a top hidden matrix after one
step, tanh-type backward rows times a ϑ-free factor, anti-concentrated columns with (P3), any B, vectors frozen or
trained by a C^{1,1} rule (Theorem B with Prop B.2). For the release model (SiLU / SwiGLU, deep, trained input layer)
at k = 2 under H_ε / sign / Lion, (OBL) is provably false and the case is OPEN, as is every k ≥ 3. The structural
fact behind this is the following. A discontinuity
whose argument varies along the summed index (a pair-level kink with transverse crossing) is averaged by the width sum
and is harmless. A discontinuity that is constant along the summed index (a row-level kink) moves an n^{−½}-fraction
of rows by O(1). Nested row-level kinks are already OPEN in the row-wise class (P450 Thm 3, "nested kinks: sketch").

**(D) and (BL) for Outer kernels** (§4.1). (OBL): a *conditional* L¹ crossing modulus of order 1⁻ for the pair
argument: E[sup_{|ϑ−ϑ′|≤δ}|Q(κ_ϑ) − Q(κ_ϑ′)|u(ω′) | ω] ≤ C_γ δ^{1−γ}m(ω) for every γ > 0. (OD): the one-side-smoothed
kernel K(ω; ϑ) = ∫[Q(κ_ϑ) − Q(κ_ϑ̊)](ω, ω′)φ̊(ω, ω′)P(dω′) is differentiable at ϑ̊ for a.e. ω, with a dominated
difference quotient. Its derivative K′ is the flip-surface term E[jump·δ(κ̊)·∂_ϑκ·φ̊ | ω].

---

## 1. Lemma R⁺: programs with Outer instructions are measure programs at P_n

**Measure program.** Ω = ℝ^D, and 𝓜 is the set of Borel probability measures on Ω with all moments. A measure program
is a finite list of instructions. Each defines, for every μ ∈ 𝓜, either a vector X(·; μ): Ω → ℝ or a scalar θ(μ) ∈ ℝ:
- (I) X(ω; μ) = π_a(ω) (a coordinate);
- (N) X(ω; μ) = φ(X¹(ω; μ), …, X^m(ω; μ); θ(μ)) (earlier vectors, earlier scalars);
- (M) θ(μ) = ∫ψ(X(ω; μ); θ′(μ)) μ(dω);
- (S) θ(μ) = S(θ′(μ));
- (O) Y(ω; μ) = ∫ψ(X(ω; μ), X(ω′; μ); θ(μ)) μ(dω′) (and the transposed form ∫ψ(X(ω′), X(ω))μ(dω′), which is the same
  instruction with ψ's arguments swapped).

Here X denotes a finite tuple of earlier vectors. (The maps must be integrable along the recursion, which the
hypotheses of §3 and §4 ensure.)

**Lemma R⁺ (PROVED).** Let 𝒜 be a NE⊗OR⊤ program at width n whose Outer instructions have one summed index. Its
matrices are n×n with iid N(0, σ²/n) entries, each
used any number of times as W or Wᵀ. Its initial vectors have iid rows with law ν₀. Its instructions are Nonlin,
Moment, Scalar and Outer y_i = (1/n)Σ_jψ(x_i, x_j; θ). Trained matrices enter as
W_k = c_k W₀ − Σ_{m≤k}(tη̂/n)c_{k,m}Q_m(…), so a MatMul W_k x is c_kW₀x minus an Outer instruction, and likewise for
W_kᵀ. Assume (RS). Then there are:
- a measure program 𝒜^♭ on Ω = ℝ^D (ω = (initial row, one fresh N(0, 1) coordinate per MatMul));
- events E_n with P(E_n) → 1;
- a coupling with ω₁, …, ω_n iid P := ν₀ ⊗ N(0, I),

such that on E_n every vector of 𝒜 equals (X(ω_i; P_n))_{i≤n} and every scalar equals θ(P_n), P_n = n^{−1}Σδ_{ω_i}.
Moreover θ(P) is the TP limit Θ̊ (the population measure program is the TP recursion).

*Scope.* One summed index (r = 1) is what entrywise optimizers produce. The problem's OuterNonlin allows r ≥ 1 summed
indices n^{−r}Σ_{j₁…j_r}; for r ≥ 2, (O) needs μ^{⊗r} and Steps (M), (O) of §3.3 need V-statistics of order r + 1
(Lemma V.2 extended). That extension is not done here, so general NE⊗OR⊤ is not covered.

*Proof.* Lemma R's proof (R2-B §1) is an induction over the uses of one matrix W. Its invariant is "given the answers
so far, Π_U^⊥ W Π_X^⊥ is an independent Gaussian copy". It uses only two facts about the instructions between two uses
of W:
- each query is measurable with respect to the σ-field 𝔉 of everything computed before;
- each instruction is a deterministic measurable map of what precedes.

An Outer instruction, and the Outer part of a trained matrix, is such a map. So the conditional law
g =_d Yc + Ud + s(e − Uβ) holds verbatim, with c, d, β, s² the same Gram moments, and on the full-rank event that (RS)
makes asymptotically certain. In row form, MatMul is an (N) instruction (linear in earlier vectors and the fresh
coordinate, with (M) / (S) coefficients: inverse Grams, √s² at s̊² > 0), and Nonlin, Moment and Scalar are (N), (M),
(S). An Outer output at row i is (1/n)Σ_jψ(x_i, x_j; θ) = ∫ψ(X(ω_i; P_n), X(ω′; P_n); θ(P_n))P_n(dω′) by the
induction hypothesis on x, which is (O) at μ = P_n.

*Order.* The representation, the event E_n and the LLN are proved in one joint induction over instructions. The
localised measure program (§3.3 Step 0) is defined for every sample. (V1) for the instructions so far gives its LLN,
hence convergence of the Grams the next MatMul inverts and of its s², hence P(E_n) → 1 for that MatMul's rank and
localisation event; on that event the actual program's next vector equals the measure program's. No step uses a later
one.

*Identification with the TP limit (direct).* At μ = P the instructions are the TP recursion. Under P the MatMul's
fresh coordinate e is N(0, 1) and independent of all earlier coordinates, so its population regression coefficient on U
is β̊ = 0, s̊e is the TP limit's new Gaussian Ẑ, and Ud̊ is its correction term Ż (the given Lemma R: "the population
version is the TP limit"). (N), (M), (S) are the TP Nonlin, Moment and Scalar rules, and (O) at P is
Y̊(ω) = E_{ω′}ψ(X̊(ω), X̊(ω′)), the NE⊗OR⊤ OuterNonlin rule with one summed index (Yang's form quoted from memory,
unchecked). By induction over instructions θ(P) = Θ̊, without any Master Theorem. ∎

The **trained matrix as W₀ plus an Outer kernel** is the "conditional-Gaussian representation" the task names. Only
W₀'s queries are conditioned on (Lemma R). The entrywise update is an Outer instruction of earlier rows, and its
randomness is the empirical measure P_n. The §4.5 obstruction ("the row function F_n is an n-dependent random
function") becomes X(·; P_n): a *fixed* functional evaluated at a random measure. The CLT is a von Mises (functional
delta) expansion of P ↦ θ(P) along P_n − P. What has to be controlled is the second-order remainder, row by row.

---

## 2. Lemma Q: Adam at ε > 0 is C^{1,1}

Bias-corrected Adam at step m: a_l = (1−β₁)β₁^{m−l}/(1−β₁^m) ≥ 0 and b_l = (1−β₂)β₂^{m−l}/(1−β₂^m) > 0 (β₂ ∈ (0, 1)).
N(g) := (Σ_l b_l g_l²)^{½} and Q_ε(g) := ⟨a, g⟩/(N(g) + ε), with g ∈ ℝ^m.

**Lemma Q (PROVED).** For ε > 0, with C_Q := (Σ_l a_l²/b_l)^{½} and b* := max_l b_l:
1. |Q_ε| ≤ C_Q (also for ε = 0, i.e. Q₀);
2. Q_ε is C¹ on ℝ^m, and |∇Q_ε| ≤ (|a| + C_Q√b*/4)/ε;
3. ∇Q_ε is Lipschitz with constant L/ε², L := 2|a|√b* + (1 + 8/27)C_Q b*. Hence
   |Q_ε(g + d) − Q_ε(g) − ∇Q_ε(g)d| ≤ (L/2ε²)|d|² for all g, d.

*Proof.*
1. Cauchy–Schwarz gives |⟨a, g⟩| ≤ C_Q N(g).
2. Off 0, ∇Q_ε = a/(N + ε) − ⟨a, g⟩∇N/(N + ε)², with ∇N = Bg/N (B = diag b), so |∇N| ≤ √b*. The second term is
   ≤ C_Q√b* N/(N + ε)² ≤ C_Q√b*/(4ε), and it → 0 as g → 0 (it is ≤ C_Q√b* N/ε²). So ∇Q_ε extends continuously by a/ε
   at 0. Q_ε is differentiable at 0 with this gradient, since |Q_ε(d) − ⟨a, d⟩/ε| = |⟨a, d⟩|N(d)/(ε(N(d) + ε)) ≤
   |a|√b*|d|²/ε² (|⟨a, d⟩| ≤ |a||d| and N(d) ≤ √b*|d|).
3. Off 0, ∇²N = (B − Bggᵀ B/N²)/N has norm ≤ b*/N. Differentiating ∇Q_ε gives four terms. The two terms
   a∇Nᵀ/(N + ε)² and ∇N aᵀ/(N + ε)² together have norm ≤ 2|a|√b*/ε². Next,
   |⟨a, g⟩|·‖∇²N‖/(N + ε)² ≤ C_Q b*/ε². Finally, 2|⟨a, g⟩||∇N|²/(N + ε)³ ≤ 2C_Q b* N/(N + ε)³ ≤ (8/27)C_Q b*/ε².
   So ‖∇²Q_ε‖ ≤ L/ε² on ℝ^m∖{0}. For m ≥ 2, a.e. segment misses 0 and ∇Q_ε is continuous, so ∇Q_ε is L/ε²-Lipschitz.
   For m = 1, split the segment at 0. The Taylor bound follows. ∎

Consequences:
- An Adam Outer kernel is Q_ε(G(R_i, S_j; χ))·x_j, where the history G = (Σ_u χ_{lu}r_{lu,i}s_{lu,j})_{l≤m} is
  polynomial in (R_i, S_j, χ). Such a kernel is PC^{1,1} (closure under composition and products, §3.1).
- AdamW's decoupled decay (1 − tη̂λ)^{k−m} and momentum are linear.
- Lion and sign are not C¹ (§4). Q₀ is bounded, C^∞ off 0, with |∇Q₀(g)| ≤ C/|g| (§5).

---
## 3. Theorem A: the smooth trained CLT

### 3.1 Class and statement

- f: ℝ^a → ℝ is **PC^{1,1}** if f is C¹ and, for some C and p, |f(x)| + |∇f(x)| ≤ C(1 + |x|)^p and
  |f(x + d) − f(x) − ∇f(x)d| ≤ C(1 + |x| + |d|)^p|d|² for all x, d. The class is closed under sums, products and
  composition. Polynomials, SiLU, GELU, tanh, SwiGLU (SiLU(a)·b) and Q_ε∘(polynomial) (Lemma Q) are PC^{1,1}. relu,
  sign, Lion and Q₀ are not.
- 𝒲 := ∩_{q<∞}L^q(P) ("all moments").

**Theorem A (PROVED).** Let 𝒜 be a NE⊗OR⊤ program as in Lemma R⁺ (one summed index) with n-independent constants, initial rows ν₀ with
all moments, and:
- (A1) every Nonlin, Moment and Outer kernel is PC^{1,1} jointly in its vector arguments and in its scalar arguments
  θ near θ̊; every Scalar map is C¹ with locally Lipschitz gradient near θ̊ (norms at positive energy, softmax over fixed
  positions, ℓ′ of CE / MSE, inverse Grams, √s² at s̊² > 0);
- (A2) (RS) (as in Thm 1).

Let Θ_n collect any finite set of the program's scalars (moments, loss factors χ_u, outputs, test averages
(1/n)Σ_iτ(x_i) with τ PC^{1,1}). Then:
- (i) Θ_n → Θ̊ (the TP limit) in probability;
- (ii) √n(Θ_n − Θ̊) = n^{−½}Σ_{i≤n}IF(ω_i) + o_P(1) ⇒ N(0, Var_P IF), with IF given by the influence recursion of
  §3.2;
- (iii) for the localised measure program (Step 0 below), ‖θ(P_n) − Θ̊‖_{L^q} = O(n^{−½}) for every q. For the actual
  program this gives only Θ_n − Θ̊ = O_P(n^{−½}), since the two agree on the localisation event only; it is not a
  quantitative Master Theorem.

**Instances.** The release models of T4 at **fixed relative ε̃ > 0**:
- every hidden matrix trained by bias-corrected AdamW (β₁ ∈ [0, 1), β₂ ∈ (0, 1), decoupled decay) for k steps on a
  fixed batch of B inputs;
- vectors, scalars, the input layer Uξ and the readout trained by Adam at ε̃ > 0 or SGD ± momentum ± decay;
- SiLU / SwiGLU / GELU MLPs, RMSNorm / LayerNorm (gain or not), attention over fixed positions (H_unif or not), CE or
  MSE loss, W and Wᵀ reuse.

These instances hold **provided (RS) holds at every MatMul**, which is checkable from the limit Grams (nonsingular
Grams, s̊² > 0). (RS) can fail. Take a parameter whose init gradient has limit 0: a scalar gate under H_sym, or W_Q / W_K
under H_unif when nothing else moves a downstream MatMul input. At fixed ε̃ its step is
Q_ε̃(n^{−½}uM) ≈ n^{−½}uM/ε̃, so a later MatMul input is x + O_P(n^{−½}) and s̊² = 0. P450 Remark 1.1's rewrite of
this case needs C² maps (and is not re-refereed), while Q_ε is only C^{1,1}: Q″(±10⁻³) = ∓7.95 against the jump
∓2/ε² = ∓8 at ε = ½ (referee, `lemma_q.out`). The rewritten query ∫₀¹∇Q_ε(sgM)ds·M has a kink in g at g̊ = 0, so
(A1) fails for it. **This vanishing-source case is not covered.**

Muon under (H-Mu) is already in 𝒫. Excluded: relu, sign, Lion, ε = 0 (non-C¹ maps; §4–5).

### 3.2 The influence recursion (what computes Σ)

Each vector X gets a **two-point field** Ẋ(ω, ω′), with ∫Ẋ(ω, ω′)P(dω′) = 0. Each scalar θ gets IF_θ(ω′) with
E IF_θ = 0. Write X̊ = X(·; P), θ̊ = θ(P), and let ω, ω′, ω″ be independent with law P (∫ dP″ integrates ω″).
- (I) Ẋ = 0.
- (N) Ẋ(ω, ω′) = ∇_xφ(X̊(ω); θ̊)·Ẋ(ω, ω′) + ∇_θφ(X̊(ω); θ̊)·IF_θ(ω′).
- (M) IF_θ(ω′) = ψ(X̊(ω′); θ̊′) − θ̊ + ∫∇_xψ(X̊(ω″); θ̊′)Ẋ(ω″, ω′)dP″ + E[∇_θ′ψ(X̊; θ̊′)]·IF_θ′(ω′).
- (S) IF_θ = ∇S(θ̊′)·IF_θ′.
- (O) Ẏ(ω, ω′) = [ψ(X̊(ω), X̊(ω′); θ̊) − Y̊(ω)] + b(ω)Ẋ(ω, ω′) + ∫∇₂ψ(X̊(ω), X̊(ω″))Ẋ(ω″, ω′)dP″ + d(ω)IF_θ(ω′),
  with b(ω) := ∫∇₁ψ(X̊(ω), X̊(ω″))dP″ and d(ω) := ∫∇_θψ(X̊(ω), X̊(ω″))dP″.

Then **Σ = Cov_P(IF_θ)_θ**. Ẋ(ω, ·) is the Gâteaux derivative of μ ↦ X(ω; μ) at P in the directions δ_{ω′} − P. In 𝒫
(no Outer instruction) every field has finite rank, Ẋ(ω, ω′) = Σ_l∂_{ϑ_l}X(ω; ϑ̊)IF_l(ω′), and (M) is exactly Lemma Z's
IF_k = h_k − ϑ̊_k + Σ_lJ_{kl}IF_l. The Outer instruction adds two genuinely two-point terms:
- the **empirical-kernel term** ψ(X̊(ω), X̊(ω′)) − Y̊(ω): the column sample's own fluctuation;
- the **column-propagation term** ∫∇₂ψẊ(ω″, ω′)dP″: earlier fluctuations of the summed side.

Only expectations under P (the init-limit law of the rows, propagated along the trained program) enter: integrals over
at most three independent copies of the TP-limit rows. The adjoint form avoids storing fields. For a final scalar θ,
propagate a backward weight a_X(ω) := ∂θ/∂X(ω) through the instructions; then IF_θ(ω′) is a sum of terms each
evaluating one instruction's kernel at ω′. This is reverse-mode differentiation of P ↦ θ(P), and is how an engine
would compute Σ.

### 3.3 Proof

Notation. ω₀, ω₁, …, ω_n are iid P and P_n = n^{−1}Σ_{i≥1}δ_{ω_i}. For a vector:
- X_n := X(·; P_n), D_n := X_n − X̊;
- L_n(ω) := n^{−1}Σ_{l=1}^nẊ(ω, ω_l) and Δ_n := D_n − L_n.

For a scalar: Δθ_n := θ(P_n) − θ̊, Lθ_n := n^{−1}Σ_lIF_θ(ω_l). ‖·‖_q is the L^q norm over the sample, and quantities
are evaluated at the in-sample point ω₁. By exchangeability, ‖n^{−1}Σ_if(ω_i, …)‖_q ≤ ‖f(ω₁, …)‖_q (Minkowski).

**Step 0 (localisation).** Replace each Scalar map, and each kernel's dependence on its scalar arguments, by a globally
C^{1,1} (resp. globally PC^{1,1}) map. The replacement agrees with the original on a closed ball around the limit
argument: compose with a smooth retraction of ℝ^k onto that ball that is the identity on a smaller ball. Prove (i)–(iii)
for the localised program. The two programs coincide (induction over instructions) on the event that every scalar
argument lies in the smaller ball and the rank event of Lemma R⁺ holds. By (i) for the localised program this event has
probability → 1, so (i) and (ii) transfer.

**Induction hypothesis (V)**, for every object computed so far:
- (V0) X̊ ∈ 𝒲; Ẋ ∈ L^q(P⊗P) and ω ↦ Ẋ(ω, ω) ∈ L^q(P) for every q; IF_θ ∈ 𝒲.
- (V1) ‖D_n(ω₁)‖_q = O(n^{−½}) and ‖Δθ_n‖_q = O(n^{−½}) for every q.
- (V2) ‖Δ_n(ω₁)‖₂ = o(n^{−½}) and ‖Δθ_n − Lθ_n‖₂ = o(n^{−½}).

**Lemma V.1 (interpolation).** Under (V0)–(V2), ‖L_n(ω₁)‖_q = O(n^{−½}) and ‖Δ_n(ω₁)‖_r = o(n^{−½}) for every q, r.
*Proof.* L_n(ω₁) = n^{−1}Ẋ(ω₁, ω₁) + n^{−1}Σ_{l≥2}Ẋ(ω₁, ω_l). Given ω₁, the second sum has iid mean-zero terms
(centring). The Marcinkiewicz–Zygmund inequality (E|Σ_{l≤N}ξ_l|^q ≤ C_qN^{q/2}E|ξ|^q for iid centred ξ, q ≥ 2) gives
‖L_n(ω₁)‖_q ≤ n^{−1}‖Ẋ(ω, ω)‖_q + C_qn^{−½}‖Ẋ‖_{L^q(P⊗P)}. Then ‖Δ_n‖_q ≤ ‖D_n‖_q + ‖L_n‖_q = O(n^{−½}), and Hölder
interpolation between L² and L^q (q > r) gives ‖Δ_n‖_r ≤ ‖Δ_n‖₂^θ‖Δ_n‖_q^{1−θ} = o(n^{−½}). ∎

**Lemma V.2 (V-statistics).**
- (a) Let k ∈ L²(P⊗P) with k(ω, ω) ∈ L²(P) and ∫k(ω, ω′)P(dω′) = 0 for every ω, and put k₁(ω′) := ∫k(ω, ω′)P(dω).
  Then ‖n^{−2}Σ_{i,l=1}^nk(ω_i, ω_l) − n^{−1}Σ_lk₁(ω_l)‖₂ ≤ 4n^{−1}(‖k‖₂ + ‖k(ω, ω)‖₂).
- (b) Let k(ω₀; ω, ω′) with ∫k(ω₀; ω, ω′)P(dω′) = 0 for every ω₀, ω, with every restriction to coinciding
  arguments in L², and put c(ω₀, ω′) := ∫k(ω₀; ω, ω′)P(dω). Then
  ‖n^{−2}Σ_{j,l=1}^nk(ω₁; ω_j, ω_l) − n^{−1}Σ_{l=1}^nc(ω₁, ω_l)‖₂ = O(n^{−1}).

*Proof.* (a)
- Diagonal: ‖n^{−2}Σ_ik(ω_i, ω_i)‖₂ ≤ n^{−1}‖k(ω, ω)‖₂.
- Off-diagonal: set k₂(ω, ω′) := k(ω, ω′) − k₁(ω′). Both its projections vanish: E[k₂ | ω] = 0 − Ek₁ = 0 and
  E[k₂ | ω′] = 0.
- For a degenerate kernel, E(Σ_{i≠l}k₂(ω_i, ω_l))² = Σ over (i, l) = (i′, l′) or (l′, i′) ≤ 2n²Ek₂², and
  ‖k₂‖₂ ≤ 2‖k‖₂.
- Finally n^{−2}Σ_{i≠l}k₁(ω_l) = ((n−1)/n²)Σ_lk₁(ω_l), which is within n^{−3/2}‖k₁‖₂ of n^{−1}Σ_lk₁(ω_l).

(b) Split the pairs (j, l):
- j, l ≥ 2 with j ≠ l: given ω₁, apply (a)'s off-diagonal argument to the kernel k(ω₁; ·, ·) on the iid ω₂, …, ω_n.
  Its projections given ω₁ are 0 (on ω_j) and c(ω₁, ω_l) (on ω_l), so this part is ((n−2)/n²)Σ_{l≥2}c(ω₁, ω_l) +
  O_{L²}(n^{−1}).
- j = l ≥ 2: O_{L²}(n^{−1}).
- j = 1 or l = 1: n^{−2}Σ_lk(ω₁; ω₁, ω_l) and n^{−2}Σ_jk(ω₁; ω_j, ω₁). Each is n^{−1} times an average, so
  O_{L²}(n^{−1}).
- The difference between ((n−2)/n²)Σ_{l≥2}c and n^{−1}Σ_{l≥1}c is O_{L²}(n^{−1}). ∎

**Base.** Initial coordinates: D_n ≡ 0. Constants: Δθ ≡ 0.

**Step (N).** Y = φ(X; θ). With φ̊ := φ(X̊; θ̊),
D^Y = ∇_xφ̊·D + ∇_θφ̊·Δθ + r, where |r| ≤ C(1 + |X̊| + |D| + |Δθ|)^p(|D|² + |Δθ|²).
- (V1): Hölder (all moments) gives ‖D^Y‖_q = O(n^{−½}), with ‖r‖_q = O(n^{−1}).
- (V2): Δ^Y = ∇_xφ̊·Δ + ∇_θφ̊·(Δθ − Lθ) + r, so ‖Δ^Y‖₂ ≤ ‖∇φ̊‖₄‖Δ‖₄ + ‖∇_θφ̊‖₂‖Δθ − Lθ‖₂ + O(n^{−1}) = o(n^{−½})
  by Lemma V.1.
- (V0) for Ẏ: Hölder.

**Step (M).** θ = ∫ψ(X; θ′)dμ. Put ψ̊ = ψ(X̊; θ̊′) and a := ∇_xψ̊ ∈ 𝒲. Then
Δθ = (P_n − P)ψ̊ + P_n[aD] + P_n[∇_θ′ψ̊]Δθ′ + P_nr, with r as in (N).
- P_n[aD] = P_n[aL] + P_n[aΔ], and ‖P_n[aΔ]‖₂ ≤ ‖a(ω₁)Δ(ω₁)‖₂ = o(n^{−½}).
- P_n[aL] = n^{−2}Σ_{i,l}a(ω_i)Ẋ(ω_i, ω_l). By Lemma V.2(a) (kernel a(ω)Ẋ(ω, ω′), centred in ω′) this is
  n^{−1}Σ_l∫a(ω″)Ẋ(ω″, ω_l)dP″ + O_{L²}(n^{−1}).
- P_n[∇_θ′ψ̊]Δθ′ = E[∇_θ′ψ̊]Δθ′ + [(P_n − P)∇_θ′ψ̊]Δθ′, and the last term is O_{L²}(n^{−1}) (L⁴ × L⁴).
- ‖P_nr‖₂ ≤ ‖r(ω₁)‖₂ = O(n^{−1}).

This is (V2) with IF_θ as in §3.2 (M). (V1) follows term by term (Marcinkiewicz–Zygmund for (P_n − P)ψ̊).

**Step (S).** Δθ = ∇S·Δθ′ + O(|Δθ′|²), from the global C^{1,1} property after Step 0.

**Step (O).** Write ψ_{ij} := ψ(X̊(ω_i), X̊(ω_j); θ̊) and similarly ∇₁ψ_{ij}, ∇₂ψ_{ij}, ∇_θψ_{ij}. At row i = 1:
Y_n(ω₁) − Y̊(ω₁) = T0 + T1 + T2 + T3 + R, where
- T0 = n^{−1}Σ_j(ψ_{1j} − Y̊(ω₁)) = n^{−1}Σ_j[ψ(X̊(ω₁), X̊(ω_j)) − Y̊(ω₁)], exactly the first term of L^Y;
- T1 = [n^{−1}Σ_j∇₁ψ_{1j}]D₁ = b(ω₁)L₁ + b(ω₁)Δ₁ + e₁D₁, with e₁ := n^{−1}Σ_j∇₁ψ_{1j} − b(ω₁).
  - ‖e₁‖_q = O(n^{−½}) (Marcinkiewicz–Zygmund given ω₁).
  - So ‖b(ω₁)Δ₁‖₂ = o(n^{−½}) (Lemma V.1) and ‖e₁D₁‖₂ = O(n^{−1}).
- T2 = n^{−1}Σ_j∇₂ψ_{1j}D_j = n^{−1}Σ_j∇₂ψ_{1j}L_j + n^{−1}Σ_j∇₂ψ_{1j}Δ_j.
  - The second part is ≤ ‖∇₂ψ_{12}Δ₂‖₂ + n^{−1}‖∇₂ψ_{11}Δ₁‖₂ = o(n^{−½}) (exchangeability in j ≠ 1, Hölder,
    Lemma V.1).
  - The first part is n^{−2}Σ_{j,l}k(ω₁; ω_j, ω_l) with k(ω₀; ω, ω′) := ∇₂ψ(X̊(ω₀), X̊(ω))Ẋ(ω, ω′), centred in ω′.
    By Lemma V.2(b) it is n^{−1}Σ_l∫∇₂ψ(X̊(ω₁), X̊(ω″))Ẋ(ω″, ω_l)dP″ + O_{L²}(n^{−1}).
- T3 = [n^{−1}Σ_j∇_θψ_{1j}]Δθ = d(ω₁)Lθ + o_{L²}(n^{−½}).
- R = n^{−1}Σ_jr_{1j}, where |r_{1j}| ≤ C(1 + |X̊₁| + |X̊_j| + |D₁| + |D_j| + |Δθ|)^p(|D₁|² + |D_j|² + |Δθ|²). So
  ‖R‖₂ ≤ ‖r₁₂‖₂ + n^{−1}‖r₁₁‖₂ = O(n^{−1}).

Summing, D^Y(ω₁) = n^{−1}Σ_lẎ(ω₁, ω_l) + o_{L²}(n^{−½}) with Ẏ as in §3.2 (O). This is (V2). (V1) and (V0) follow
term by term.

**Conclusion.**
- (V1) for every scalar gives (iii) and (i), the latter together with Lemma R⁺'s identification of θ(P).
- (V2) gives √n(Θ_n − Θ̊) = n^{−½}Σ_lIF(ω_l) + o_{L²}(1). The multivariate Lindeberg–Lévy CLT (IF ∈ L²) gives (ii)
  for the localised program, and Step 0 transfers it. ∎

**Hypothesis status.**

| Hypothesis | Status |
|---|---|
| Gaussian matrices | needed by the method (Lemma R⁺) |
| (RS) | as in Thm 1: used for the inverse Grams; its necessity is OPEN. Must be checked at every MatMul: damped zero-limit-gradient steps can violate it (§3.1) |
| One summed index | *for convenience* (r ≥ 2 needs order-(r+1) V-statistics; not done) |
| PC^{1,1} | *for convenience* (Theorem B weakens it for pair-level kinks). Some differentiability of the population map is *necessary*: Prop 4.4's three programs are programs here (𝒫 ⊂ NE⊗OR⊤), and the centred √n-Gaussian conclusion fails for them |
| ε̃ > 0 (fixed relative ε) | the only way Q_ε enters (A1). Not necessary for the conclusion at step 2 (Theorem B); OPEN beyond |
| n-independent constants | *necessary* for centring at Θ̊ (Cor 3.4 and Prop 2.3's example) |
| Initial rows with all moments | *for convenience* (finitely many moments suffice, number depending on the program) |

No (MB), no Tier restriction, no NA hypothesis: Q_ε̃ is continuous, and smoothness replaces atom-freeness.

**Cor 3.4 (n-dependent constants) — PROVED.** Let the constants c_n (learning-rate schedules, targets, the relative
ε̃_n) converge, c_n → c̊ with ε̃ > 0 in the limit, and let (A1) hold jointly in (x, θ, c) near c̊. Then
√n(Θ_n − Θ̊(c_n)) ⇒ N(0, Σ(c̊)), where Θ̊(c) is the TP limit at constants c.

*Proof.* Run §3.3 with every kernel evaluated at c_n. All constants in Lemma Q, Hölder and Marcinkiewicz–Zygmund are
uniform for c near c̊, and IF(c_n) → IF(c̊) in L² by dominated convergence. ∎

In particular √n(Θ̊(c_n) − Θ̊(c̊)) ≈ ∇_cΘ̊·√n(c_n − c̊) is a centring shift unless √n(c_n − c̊) → 0.

---
## 4. Theorem B: sign / Q₀ / Lion kernels at discontinuity depth one

### 4.1 Class, (OBL) and (OD)

A **pre-Outer row-wise pair argument** is κ(ω, ω′; ϑ), where:
- κ is a fixed Borel map;
- ϑ ∈ ℝ^d is a finite list of the program's scalars;
- all dependence on the sample is through ϑ = ϑ(P_n).

Example: κ_{ij} = G(ρ(ω_i; ϑ), σ(ω_j; ϑ); ϑ) with ρ, σ vectors computed before any Outer instruction, which by Lemma R
are X(ω; ϑ). A **discontinuity-depth-one program** is a program as in Theorem A in which some Outer kernels are replaced
by

  ψ(x_i, x_j; θ; ω_i, ω_j) = Σ_m Q_m(κ_m(ω_i, ω_j; ϑ))·φ_m(x_i, x_j; θ),

with Q_m: ℝ^{p_m} → ℝ bounded Borel, κ_m pre-Outer row-wise pair arguments, and φ_m PC^{1,1} (x arbitrary earlier
vectors). Discontinuous Nonlins (relu, sign updates of vectors) are not allowed.

For one term, write k_ϑ(ω, ω′) := Q(κ(ω, ω′; ϑ)) (a separable version in ϑ) and φ̊(ω, ω′) := φ(X̊(ω), X̊(ω′); θ̊).
Let U(ω) := (1 + |X̊(ω)|)^p bound |φ̊|, |∇φ̊| and |∇φ| along the vectors (PC^{1,1}).

- **(OBL) (Outer boundary layer).** There is r₀ > 0 such that for every γ > 0 and every u ∈ 𝒲 there are C and m ∈ 𝒲
  with
    E[sup_{|ϑ−ϑ′|≤δ}|k_ϑ(ω, ω′) − k_ϑ′(ω, ω′)|·u(ω′) | ω] ≤ C δ^{1−γ} m(ω)
  for P-a.e. ω, all |ϑ′ − ϑ̊| ≤ r₀ and δ ≤ r₀. This is *conditional on the free-side row*: a flip of the summed index
  has probability O(δ^{1−}) for each fixed row.
- **(OD) (Outer differentiability).** Put K(ω; ϑ) := ∫[k_ϑ − k_ϑ̊](ω, ω′)φ̊(ω, ω′)P(dω′). For P-a.e. ω, K(ω; ·) is
  differentiable at ϑ̊ with derivative K′(ω), and sup_{0<|ϑ−ϑ̊|≤r₀}|K(ω; ϑ)|/|ϑ − ϑ̊| ≤ M(ω) with M ∈ 𝒲.

A kernel read in the transposed orientation (summing over the first argument, as in W₁ᵀdz) needs the same two
conditions with ω and ω′ exchanged.

Compared with R2-B's (BL) (an *unconditional* L² modulus) and (D) (differentiability of P h at ϑ̊), there are three
changes:
1. (OBL) is conditional on the free side, because each row's Outer output must be controlled row by row.
2. Its order is 1⁻ rather than any α > 0, because the boundary layer of pairs (i, j) must have width o(n^{−½}) after a
   union bound over a growing grid of ϑ (proof below).
3. (OD) is asked of the one-side-smoothed kernel. Smoothing over the summed index is what turns a jump into a
   differentiable map.

K′ is the **flip-surface term**. For Q = sign∘κ with a C¹ argument and smooth conditional densities it is
K′(ω) = 2E[φ̊(ω, ω′)δ(κ̊(ω, ω′))∂_ϑκ(ω, ω′; ϑ̊) | ω], R2-B Thm 3's term conditioned on the free row.

### 4.2 Statement and proof

**Theorem B (PROVED).** Let 𝒜 be a discontinuity-depth-one program satisfying (A1) for its smooth parts, (A2),
n-independent constants, and (OBL) and (OD) for every discontinuous Outer term (in each orientation in which it is
read). Then (i)–(iii) of Theorem A hold. The influence recursion is that of §3.2, except that for a term ψ = Q(κ)φ,
with Q̊ := k_ϑ̊:

  Ẏ(ω, ω′) = [ψ̊(ω, ω′) − Y̊(ω)] + b(ω)Ẋ(ω, ω′) + ∫Q̊(ω, ω″)∇₂φ̊(ω, ω″)Ẋ(ω″, ω′)dP″ + d(ω)IF_θ(ω′) + K′(ω)·IF_ϑ(ω′),

where b := ∫Q̊∇₁φ̊dP″, d := ∫Q̊∇_θφ̊dP″ and ψ̊ = Q̊φ̊. That is, only φ is differentiated pathwise. The jump of Q enters
through K′ alone.

*Proof.* All of §3.3 applies except Step (O) for a discontinuous term, which follows. Write Q_{n,ij} := k_{ϑ_n}(ω_i, ω_j),
Q̊_{ij} := k_ϑ̊(ω_i, ω_j), φ_{n,ij} := φ(X_n(ω_i), X_n(ω_j); θ_n) and φ̊_{ij} := φ(X̊(ω_i), X̊(ω_j); θ̊). Decompose

  Q_nφ_n − Q̊φ̊ = Q̊(φ_n − φ̊) + (Q_n − Q̊)φ̊ + (Q_n − Q̊)(φ_n − φ̊).

**(a) Q̊(φ_n − φ̊).** This is Theorem A's Step (O) for the kernel Q̊φ. The proof used only moments of the kernel's
derivatives in x and the centring of the fields. Q̊ is bounded and does not depend on the sample, and the kernel of
Lemma V.2(b), Q̊(ω₀, ω)∇₂φ̊(ω₀, ω)Ẋ(ω, ω′), is still centred in ω′. So (a) gives the first four terms of Ẏ up to
o_{L²}(n^{−½}).

**(b) (Q_n − Q̊)φ̊.** At row 1, F₁ := n^{−1}Σ_j(Q_{n,1j} − Q̊_{1j})φ̊_{1j} = K(ω₁; ϑ_n) + E₁(ϑ_n), where
E₁(ϑ) := n^{−1}Σ_jf_ϑ(ω₁, ω_j) − ∫f_ϑ(ω₁, ω′)dP(ω′) and f_ϑ := (k_ϑ − k_ϑ̊)φ̊.

*Claim B1: ‖K(ω₁; ϑ_n) − K′(ω₁)·Lϑ_n‖₂ = o(n^{−½}).* For |ϑ − ϑ̊| ≤ r₀ write
K(ω; ϑ) = K′(ω)(ϑ − ϑ̊) + |ϑ − ϑ̊|ε(ω; ϑ). Here |ε| ≤ 2M, and ε*(ω; s) := sup_{0<|ϑ−ϑ̊|≤s}|ε(ω; ϑ)| decreases to 0 as
s ↓ 0 for a.e. ω. (The supremum is over a countable dense set: (OBL) makes K(ω; ·) continuous, since
|K(ω; ϑ) − K(ω; ϑ′)| ≤ CU(ω)|ϑ − ϑ′|^{1−γ}m(ω).) Then:
- ‖K′(ω₁)(Δϑ − Lϑ)‖₂ = o(n^{−½}) by Hölder and Lemma V.1.
- ‖|Δϑ|ε(ω₁; ϑ_n)‖₂ ≤ ‖Δϑ‖₄(‖ε*(·; s)‖_{L⁴(P)} + 2‖M‖₈P(|Δϑ| > s)^{1/8}) for every s > 0. As n → ∞ and then
  s → 0 this is o(n^{−½}) (dominated convergence).
- On {|Δϑ| > r₀}, |K| ≤ 2C_QU(ω)EU and P(|Δϑ| > r₀) = O(n^{−q}) for every q.

*Claim B2: ‖E₁(ϑ_n)‖_q = O(n^{−½}) for every q, and ‖E₁(ϑ_n)‖₂ = o(n^{−½}).* Fix small η, κ, γ > 0 (chosen below) and
put s_n := n^{−½+η}, δ_n := n^{−½−κ}, A_n := {|Δϑ_n| ≤ s_n}. By (V1) and Markov, P(A_nᶜ) = O(n^{−q}) for every q, and
|E₁| has all moments, so the part on A_nᶜ is negligible.

Cover B(ϑ̊, s_n) by N_n ≤ C(s_n/δ_n)^d = Cn^{(η+κ)d} cubes c of diameter ≤ δ_n and centres ϑ_c, and put
b_c := sup_{ϑ∈c}|k_ϑ − k_{ϑ_c}|. For ϑ ∈ c,
|E₁(ϑ) − E₁(ϑ_c)| ≤ n^{−1}Σ_jb_c(ω₁, ω_j)|φ̊_{1j}| + E[b_c|φ̊| | ω₁]. Hence on A_n:

  |E₁(ϑ_n)| ≤ max_c|E₁(ϑ_c)| + 2max_cE[b_c|φ̊| | ω₁] + max_c|n^{−1}Σ_j(b_c|φ̊|)(ω₁, ω_j) − E[b_c|φ̊| | ω₁]|.

The three terms:
- *(i) Grid points.* Given ω₁, E₁(ϑ) is an average of centred iid terms plus a diagonal term. Marcinkiewicz–Zygmund
  gives ‖E₁(ϑ)‖_q ≤ C_qn^{−½}‖f_ϑ‖_{L^q(P⊗P)} + O(n^{−1}). Since |k_ϑ − k_ϑ̊| ≤ 2C_Q and |φ̊(ω, ω′)| ≤ U(ω)U(ω′),
  (OBL) with u = U^q and centre ϑ̊ gives ‖f_ϑ‖_q^q ≤ (2C_Q)^{q−1}E[U^q(ω)·C|ϑ − ϑ̊|^{1−γ}m(ω)], so
  ‖f_ϑ‖_q ≤ Cs_n^{(1−γ)/q}. A union bound in L^q (‖max_c|·|‖_q ≤ N_n^{1/q}max_c‖·‖_q) gives
  ‖max_c|E₁(ϑ_c)|‖_q ≤ Cn^{−½}·n^{[(η+κ)d − (½−η)(1−γ)]/q} + O(n^{(η+κ)d/q − 1}).
- *(ii) Bracket mean.* (OBL) with u = U and centre ϑ_c gives max_cE[b_c|φ̊| | ω₁] ≤ U(ω₁)Cδ_n^{1−γ}m(ω₁), which is
  O_{L^q}(n^{−(½+κ)(1−γ)}).
- *(iii) Bracket fluctuation.* As in (i), with ‖b_cφ̊‖_q^q ≤ Cδ_n^{1−γ}: it is O_{L^q}(n^{−½ + [(η+κ)d − (½+κ)(1−γ)]/q}).

Choose κ = 1/(8d), η = 1/(16d), γ = 1/(16d). Then:
- (η+κ)d = 3/16 < (½ − η)(1 − γ), which holds since the right side is ≥ (7/16)(15/16);
- (½ + κ)(1 − γ) > ½, since γ < 2κ/(1 + 2κ).

So for q large all three terms are o(n^{−½}) in L^q (hence in L²). Taking q large in (i) and (iii) also gives the L^q
bound of the claim.

**(c) (Q_n − Q̊)(φ_n − φ̊).** We have |φ_n − φ̊|_{1j} ≤ CV_{1j}(|D₁| + |D_j| + |Δθ|), with V_{1j} a polynomial weight in
(X̊, D) at rows 1 and j. So
‖n^{−1}Σ_j|Q_n − Q̊|_{1j}|φ_n − φ̊|_{1j}‖₂ ≤ ‖(Q_n − Q̊)_{12}V_{12}‖₄‖|D₁| + |D₂| + |Δθ|‖₄ + O(n^{−1}).
By (OBL) at centre ϑ̊, E[sup_{|ϑ−ϑ̊|≤s_n}|k_ϑ − k_ϑ̊|V⁴] ≤ Cs_n^{1−γ} → 0 (with A_nᶜ negligible). So the first factor
→ 0 and the term is o(n^{−½}).

Summing (a)–(c): D^Y(ω₁) = n^{−1}Σ_lẎ(ω₁, ω_l) + o_{L²}(n^{−½}), with K′(ω)·IF_ϑ(ω′) the new term (Claims B1, B2).
(V1) for Y follows from |K(ω; ϑ)| ≤ M(ω)|ϑ − ϑ̊|, Claim B2 and (a), (c). (V0) holds since |K′| ≤ M ∈ 𝒲. The
transposed orientation is the same argument with ω ↔ ω′. The remaining steps and the conclusion are those of
Theorem A. ∎

**Why depth one.** The cell argument needs a finite-dimensional parameter ϑ carrying all the sample dependence of κ.
When κ's arguments contain earlier Outer outputs, κ depends on the sample through a random function, and §5 shows what
breaks.

### 4.3 A checkable sufficient condition at step 1

At step 1, bias-corrected Adam (any β₁, β₂, ε = 0), sign descent and Lion (m₀ = 0) all apply sign(G₀) entrywise
(a₁ = b₁ = 1; Lion's argument is (1−β₁)g). Here G₀,ij = Σ_uχ_{0u}r_{0u,i}s_{0u,j}, with r₀, s₀ the init backward and
forward rows, computed before any Outer instruction. So every Outer kernel of the step-2 forward and backward pass is

  sign(κ(ω_i, ω_j; ϑ))·x_j  (forward, x at θ₁)  or  sign(κ)·dz_i  (transposed, dz at θ₁),

with κ = λ(ω)λ′(ω′)⟨ρ(ω; ϑ), σ(ω′; ϑ)⟩ ∈ ℝ, ρ = (χ_ur̃_u)_u ∈ ℝ^B and σ = (s_u)_u ∈ ℝ^B. λ, λ′ are ϑ-free scalar factors,
for example a frozen readout coordinate v_i in r_{u,i} = v_iφ′(h_{u,i}).

**Prop B.2 (PROVED).** Suppose, on a ball B(ϑ̊, r₀):
- (P1) ρ(ω; ·) and σ(ω′; ·) are C¹, with |ρ| + |∂_ϑρ| + |ρ|^{−1} ≤ M(ω) and |σ| + |∂_ϑσ| ≤ M(ω′) for some M ∈ 𝒲;
- (P2) the column law is anti-concentrated at 0: sup_{|e|=1, ϑ∈B}P(|⟨e, σ(·; ϑ)⟩| ≤ s) ≤ C_As for s ≤ s₀.

Then (OBL) holds in the forward orientation. If moreover
- (P3) Φ(e, ϑ; x) := ∫sign(λ′(ω′))sign(⟨e, σ(ω′; ϑ)⟩)φ(x, X̊(ω′))P(dω′) is C¹ in (e, ϑ) on S^{B−1} × B, with
  |∇_{e,ϑ}Φ| ≤ C(1 + |x|)^p,

then (OD) holds, with K′(ω) = sign(λ(ω))[∇_eΦ·(I − êêᵀ)∂_ϑρ̊/|ρ̊| + ∂_ϑΦ](ê(ω), ϑ̊; X̊(ω)), where ê := ρ̊/|ρ̊|. The
transposed orientation holds under the same conditions with the roles of ρ and σ exchanged; in particular it needs
|σ|^{−1} ∈ 𝒲, which Gaussian columns violate.

*Proof.*
- *(OBL).* Let |ϑ − ϑ′| ≤ δ, both in B, and λλ′ ≠ 0 (else k ≡ 0). A sign change of ⟨ρ_ϑ, σ_ϑ⟩ relative to
  ⟨ρ_ϑ′, σ_ϑ′⟩ needs |⟨ρ_ϑ′, σ_ϑ′⟩| ≤ 2δM(ω)M(ω′) (mean value theorem). With e′ := ρ_ϑ′/|ρ_ϑ′| and |ρ_ϑ′| ≥ 1/M(ω),
  this means |⟨e′, σ_ϑ′(ω′)⟩| ≤ 2δM(ω)²M(ω′). For u ∈ 𝒲, T > 0 and a > 1 (Hölder, (P2), Markov):
    E[2·1{…}u(ω′) | ω] ≤ 2‖u‖_{a/(a−1)}(2C′_AδM(ω)²T)^{1/a} + 2‖u‖₂‖M‖^q_{2q}T^{−q},
  where C′_A := max(C_A, 1/s₀), so that (P2) gives P(|⟨e, σ⟩| ≤ t) ≤ C′_At for all t.
  Take T = δ^{−γ/2}, a = (1 − γ/2)/(1 − γ) and q ≥ 2/γ. The bound becomes Cδ^{1−γ}(1 + M(ω)²), so
  m := C(1 + M²) ∈ 𝒲.
- *(OD).* K(ω; ϑ) = sign(λ(ω))[Φ(e(ω; ϑ), ϑ; X̊(ω)) − Φ(ê(ω), ϑ̊; X̊(ω))] with e(ω; ϑ) := ρ(ω; ϑ)/|ρ(ω; ϑ)|. e is C¹
  with |∂_ϑe| ≤ 2|∂_ϑρ|/|ρ| ≤ 2M(ω)², so K(ω; ·) is C¹ with |K(ω; ϑ)| ≤ C(1 + |X̊(ω)|)^p(1 + 2M(ω)²)|ϑ − ϑ̊|. ∎

(P3) is the flip-surface formula made uniform. It holds, for instance, when σ(·; ϑ) has a C¹ density in ℝ^B (jointly
with the coordinates entering φ) varying C¹ in ϑ. For Gaussian columns it is explicit: Φ(e) = √(2/π)(Ce)₁/(eᵀCe)^{½} in
§6. (P1)'s |ρ|^{−1} ∈ 𝒲 is the restrictive hypothesis. It holds for activations whose derivative is bounded below by
a factor with all inverse moments (tanh: |ρ̃|^{−1} ≤ 2cosh²h/|χ̊|), with the ϑ-free factors removed.

**Where (P1) fails, (OBL) itself fails.** Fix a free row ω, and suppose ∂_ϑρ ≠ 0 near {ρ = 0} (the generic case). The
flip probability of the summed index is about min(1, Cδ/|ρ(ω)|). At δ = |ρ(ω)| the left side of (OBL) is of order 1,
so (OBL) forces m(ω) ≳ |ρ(ω)|^{−(1−γ)}. If ρ ∈ ℝ^B has a bounded density at 0, then P(|ρ| < s) ≍ s^B and m ∈ L^q only
for q < B/(1−γ). So m ∉ 𝒲 and (OBL) is false. This happens for:
- SiLU / GELU / SwiGLU backward rows: φ′ has a simple zero where h has positive density. Referee
  (`misc_checks.out (c)`): P(|ρ| < s) = 1.61·10⁻², 1.62·10⁻³ at s = 10⁻², 10⁻³ for B = 1, and 7.93·10⁻⁴,
  1.40·10⁻⁵ for B = 2;
- every hidden matrix below the top: its backward row φ′(h)(Wᵀdz)_i carries the Gaussian innovation of its Wᵀ MatMul;
- the transposed orientation (backward reads Σ_i sign(κ_ij)dz_i): the roles of ρ and σ swap, and Gaussian forward
  columns (§6's x, the init Uξ) violate |σ|^{−1} ∈ 𝒲 at every B.

For B = 1 these are row-level kinks (§5). A finite-moment version of Theorems A and B (not written) could reach at most
the cases where B·(number of sign-type steps) exceeds a program-dependent moment order, never B = 1.

**Coverage of Theorem B (verified scope).** Theorem B is a conditional theorem. Its hypotheses are verified, via
Prop B.2, for the **§6 class**: statistics read at step 2 (on θ₁) in the forward orientation through a top hidden
matrix after one sign / Adam-H_ε / Lion step, whose backward row is a ϑ-free factor times a tanh-type derivative (times
C¹ loss factors), with columns anti-concentrated and satisfying (P3), any B ≥ 1, and vectors and scalars frozen or
trained by a C^{1,1} rule. Outside this class (OBL) is unverified, and for the three cases above it is false. **The
release model (SiLU / SwiGLU, deep, trained input layer) at k = 2 under H_ε / sign / Lion is OPEN.** It needs the
finite-moment theorems (which cannot reach B = 1) and Theorem B⁺ for row-level kinks (§5.3).

### 4.4 H_ε at step 1

**Cor B.3 (PROVED).** Let Adam's step-1 kernel be Q_{ε_n}(g) = g/(|g| + ε_n) (bias-corrected, ε_n relative to the
training scale), with ε_n = O(n^{−½−γ₀}) for some γ₀ > 0, under Prop B.2's hypotheses (P1)–(P3) with
λ ≡ λ′ ≡ 1. Then the conclusion of Theorem B holds with the sign kernel's Θ̊ and Σ. In particular the centring is the TP limit of sign descent.

*Proof.* |Q_ε(κ) − sign κ| ≤ min(1, ε/|κ|). By (P1), (P2) and the truncation of Prop B.2's proof,
E[min(1, ε/|κ_ϑ′(ω, ω′)|)u(ω′) | ω] ≤ Cε^{1−γ}m(ω), uniformly for ϑ′ ∈ B. Replacing sign by Q_{ε_n} therefore changes
each row's Outer output by at most n^{−1}Σ_jmin(1, ε_n/|κ_{n,1j}|)W_{1j} (W the envelope of |φ_n|). Its L^q norm is
O(ε_n^{1−γ} + δ_n^{1−γ}) + o(n^{−½}) by the cell decomposition of Claim B2 (grid points, bracket mean, bracket
fluctuation). With γ < 2γ₀/(1 + 2γ₀) this is o(n^{−½}). It enters Δ^Y and leaves (V1)–(V2) intact. The sign kernel
itself satisfies (OBL) and (OD) by Prop B.2, which uses (P3). ∎

Hypotheses:
- (P3) is *needed* by this route: (P1), (P2) allow an angular column law whose Φ(e) has a kink at ê; then K(ω; ·) is
  not differentiable at ϑ̊ and √nK(ω₁; ϑ_n) has a |ξ|-type limit by Prop 4.4's mechanism (referee's example, not
  written out here).
- λ ≡ λ′ ≡ 1 excludes §6's model (λ = v_i, a Gaussian readout): the bound min(1, ε/|κ|) would need |v|^{−1} ∈ 𝒲, which
  fails. So §6's ε = ½ run is an instance of Theorem A, not of Cor B.3.
- ε_n = O(n^{−½−γ₀}) is *for convenience*. The centring shift is numerically O(ε): in §6's model the referee
  (`misc_checks.out (b)`) finds f̊₁(ε) − f̊₁(0) = −4.18·10⁻², −6.19·10⁻³, −6.98·10⁻⁴ at ε = 10⁻¹, 10⁻², 10⁻³ (ratio
  to ε −0.42, −0.62, −0.70, converging). So √nε_n → 0 should suffice at any rate, but the sub-polynomial case (e.g.
  ε_n = n^{−½}/log n) is not proved.

*Remark (not claimed).* At the CLT scale √nε_n → ε′ ∈ (0, ∞), the centring should move by
√n(Θ̊(ε_n) − Θ̊(0)) → ε′∂_εΘ̊(0⁺). Oddness of sign κ − Q_ε(κ) cancels the log singularity of
E[ε/(|κ| + ε)] when the conditional density of κ at 0 is Hölder. This is a finite shift, as in Prop 2.3, but not proved
here. The ε regimes themselves are T5's subject.

---
## 5. The general case (sign / Q₀ / Lion at k ≥ 3, row-level kinks): OPEN, and exactly why

### 5.1 Two kinds of discontinuity

The **discontinuity depth** of a program is defined recursively:
- a discontinuous map (a kink of Q, sign, relu, or Q₀ at 0) has depth one if its argument is a pre-Outer row-wise
  quantity (all sample dependence through finitely many scalars ϑ);
- it has depth j + 1 if its argument contains a vector computed through a depth-j discontinuity.

The step-1 update of every parameter is depth one, because the init gradients are pre-Outer. The step-m update
(m ≥ 2) of an entrywise-trained hidden matrix is depth ≥ 2, because G_{m−1} contains the θ_{m−1} rows, which pass
through W_{m−1}'s Outer part. So is a relu at θ₁.

Orthogonally, a discontinuity is **pair-level** or **row-level**:
- *Pair-level*: its argument varies along the summed index, with (OBL)-type crossing, as in sign(κ(ω_i, ω_j)) inside
  an Outer sum. Its flips are averaged by the width sum. Each row's output moves by O(n^{−½}), smoothly in ϑ.
- *Row-level*: the argument is constant along the summed index. Examples: sign / Q₀ updates of vectors and scalars,
  relu, and the free-side singular set {ρ_i : G(ρ_i, ·) ≡ 0} of an Outer kernel (codimension B for a step-1 sign
  update with B examples). It moves an n^{−½}-fraction of rows by O(1).

**Example 5.1 (PROVED; row-level kinks break the strong induction).** Let a_i, u_i, b_i be iid N(0, 1),
θ_n := P_nu, Y_i := sign(a_i + θ_n), and Y′_i := n^{−1}Σ_jsign(b_j + θ_nc_i) with |c_i| ≤ 1 row-wise. Then, with
D := Y − Y̊ and D′ := Y′ − Y̊′:

  √n·P_n|D|² ⇒ 4φ(0)|ξ| = (4/√(2π))|ξ|,  ξ ~ N(0, 1),  whereas  n·P_n|D′|² = O_P(1).

*Proof.* |D_i|² = 4·1{a_i lies between 0 and −θ_n}. Given θ_n (independent of the a's) these are iid Bernoulli with
mean 4(Φ(|θ_n|) − ½) = 4φ(0)|θ_n| + O(θ_n²). Their average is that mean + O_P((|θ_n|/n)^{½}) = O_P(n^{−3/4}). Also
√n|θ_n| ⇒ |ξ|. For Y′ (Y̊′ = 0): D′_i = n^{−1}Σ_jsign(b_j) + n^{−1}Σ_j[sign(b_j + θ_nc_i) − sign(b_j)]. The first
term is O_P(n^{−½}). Given θ_n (independent of the b's), the second has mean 2Φ(θ_nc_i) − 1, and by DKW
sup_t|n^{−1}Σ_j[sign(b_j + t) − sign(b_j)] − (2Φ(t) − 1)| = O_P(n^{−½}). So |D′_i| ≤ 2φ(0)|θ_n| + O_P(n^{−½}) uniformly
in i, and P_n|D′|² = O_P(n^{−1}). ∎

Referee check (`misc_checks.out (a)`): E√nP_n|D|² = 1.26 ± 0.04 at n = 10⁴ against 4φ(0)E|ξ| = 4/π = 1.273, and the
regression slope of D′ on 2Φ(θ_nc_i) − 1 is 1.01.

So after a row-level kink, (V1) fails (‖D‖₂ ≍ n^{−¼}). This proves that the method's strong induction breaks; it does
not prove that the CLT fails. The second-order Taylor remainder P_n[w|D|²] of any later
nonlinear map is then of the same order n^{−½} as the signal. Scalar reads are still √n-Gaussian (Prop 4.3, Thm 3),
but only because Lemma Z′ treats the kinked row map as a whole, through the population derivative (D), never through a
per-row expansion. That route needs a finite-dimensional parameter. After an Outer instruction there is none.

### 5.2 What a proof of the general case needs

Consider a depth-2 pair-level kink, e.g. the step-2 sign update sign(G₁,ij) with G₁ built from θ₁ rows. Its argument is
κ_ij = κ̊(ω_i, ω_j) + n^{−½}[Z_n(ω_i, ω_j) + o(1)], where Z_n contains the level-1 empirical field
√n(P_n − P)k(ω, ·), a random function of ω. To go through §4.2(b), three things are needed:
1. **Population differentiability** (OD) in the infinite-dimensional direction Z. This is the flip-surface functional
   Z ↦ E[jump·δ(κ̊)Z | ω]. It is continuous in sup-norm, *not* in L². So the remainder Δ_n of the level-1 vectors must be
   controlled in sup-norm (or on the surface {κ̊ = 0}), while (V2) gives only L². For smooth level-1 kernels sup-norm
   control is available (uniform empirical processes over VC / Lipschitz classes). After a level-1 *sign* step the field
   is a step function, and the trace on the level-2 surface is the issue.
2. **A flip-count LLN with a data-dependent perturbation** (the missing lemma):

   (FL) For bounded f and u_n := (P_n − P)g(·, ·) with ‖u_n‖_∞ = O_P(n^{−½}),
   n^{−1}Σ_jf(ω, ω_j)[1{κ̊(ω, ω_j) + u_n(ω_j) > 0} − 1{κ̊(ω, ω_j) > 0}] − ∫f(1{κ̊ + u > 0} − 1{κ̊ > 0})dP|_{u=u_n} = o_P(n^{−½}).

   Brackets do not give it. The bracket [1{κ̊ − ‖u_n‖_∞ > 0}, 1{κ̊ + ‖u_n‖_∞ > 0}] has L¹ width ≍ n^{−½}, the size of the
   signal. The cell argument of §4.2 needs a finite-dimensional index.
3. **The heuristic for (FL).** Replace u_n by the leave-one-out field u_n^{(−j)}, which is independent of ω_j and
   within O(n^{−1}) of u_n in sup-norm. Then the summands are conditionally centred given 𝔉_{−j}, and leave-two-out
   makes the covariances O(n^{−3/2}), so the variance is O(n^{−3/2}). The step that is not proved is the
   anti-concentration of κ̊(ω, ω_j) + u_n^{(−j)}(ω_j) at scale 1/n, uniformly over realisations of u_n^{(−j)}. A
   sup-norm-n^{−½} perturbation can in principle concentrate the argument near 0. When g is Lipschitz in its second
   argument we expect the bound to follow from κ̊'s density (not proved). When g is itself a sign kernel (step 2 after a
   sign step 1) even that heuristic fails.

So a proof of the general case needs **three missing pieces**, not one: (1) sup-norm or surface-trace control of the
level-1 remainders (item 1); (2) (FL), including the scale-1/n anti-concentration of item 3; (3) Theorem B⁺ for
row-level kinks (§5.3, sketch only).

**Conjecture G (OPEN).** Under (RS), Gaussian matrices, n-independent constants, and a uniform anti-concentration
hypothesis at every discontinuity (the scale-1/n form of (OBL) along the program), the trained CLT centred at the TP
limit holds for k steps of sign / Lion / Adam-H_ε on hidden matrices. The influence recursion is that of §4.2 with K′
replaced by the flip-surface functional applied to the full field Ẋ:

  K′[Ẋ](ω, ω′) = E_{ω″}[jump(ω, ω″)·δ(κ̊(ω, ω″))·(∂₁κ̊·Ẋ(ω, ω′) + ∂₂κ̊·Ẋ(ω″, ω′))·φ̊(ω, ω″)],

and row-level kinks contribute R2-B Thm 3's surface term to the Moment IFs.

### 5.3 Two extensions whose proofs are sketched only (OPEN, not claimed)

- **Row-level kinks at depth one (Theorem B⁺).** Examples are sign / Adam-H_ε steps of vectors and scalars at step 1,
  together with Theorem B's pair-level kinks. This is part of what the release model under H_ε, read at step 2, needs
  (SiLU backward rows at B = 1 are row-level kinks, §4.3).
  Write every vector as X(ω; μ) = Σ_β1{s(ω; ϑ(μ)) = β}X^β(ω; μ), with s the vector of row-level kink signs (pre-Outer,
  finite ϑ) and X^β smooth branch programs. The branches satisfy (V). The summed side sees the kinks as pair-level
  kernels depending on ω′ only, and §4.2(b) applies. Moments split into a branch part (V-statistics) and a flip part
  P_n[(1{s_n = β} − 1{s̊ = β})h(X̊^β)], handled by Lemma Z′ with Prop 4.2's single-kink (BL), (D). The cross term is
  ≤ (P_n1{flip})^{½}(P_n|D|²)^{½} = O_P(n^{−¼}·n^{−½}). Not written out in full.
- **One-sided class (two-layer nets, any k).** If every Outer kernel's summed-side arguments are pre-Outer row-wise
  (frozen input features, one entrywise-trained hidden matrix, readout trained row-wise), every Outer output is
  Φ_n(a_i), with a_i ∈ ℝ^p and Φ_n(a) = P_nψ(a, ·; ϑ_n) an empirical process over a Euclidean index. The free-side
  nesting (a_i containing earlier Φ_n's) is then controlled by asymptotic equicontinuity of VC-type classes (van der
  Vaart–Wellner Thm 2.5.2, quoted from memory, unchecked) instead of (FL). This would give the CLT for k steps of sign /
  Adam-H_ε / Lion on two-layer nets with frozen features, any B, under a free-side codimension ≥ 2 condition. Sketch
  only.

**Adam with β₂ > 0 versus sign / Lion (conjectural).** For m ≥ 2 history entries, Q₀ is continuous off the zero
history, and its pair-level singular set {g = 0} has codimension m in history space. Two further claims would be
needed, and neither is proved:
- *Free-side codimension.* That the free-side singular set has codimension mB (so no codimension-1 flips arise) is a
  genericity statement. It needs a **non-factorisation hypothesis (NF)**: the step-l backward rows share no common
  factor whose zero set moves with ϑ_n. (NF) is necessary for the claim. A frozen gate SiLU(a_i) whose pre-activation
  is a second query of its frozen matrix, a_i = c(ϑ_n)h_i + s(ϑ_n)e_i, multiplies every step's backward row; the
  free-side singular set is then the gate's zero set, of codimension 1 and moving with ϑ_n: a row-level kink (OPEN).
  A ϑ-free common factor (a frozen readout v_i) is harmless, since 0-homogeneity of Q₀ pulls it out.
- *The strong induction with singular weights* |∇Q₀| ≤ C/|g|, |∇²Q₀| ≤ C/|g|² is not bookkeeping. At m = 2,
  E|g|^{−2} diverges logarithmically, so C|d|²/|g|² has no finite second moment. A truncated bound
  min(1, |d|²/|g|²) is needed, and its row-wise L² control is not done.

Under (NF) and that control, the obstruction in the release model under H_ε would *not* be Adam on matrices (this
conclusion is conjectural). It would be:
- (a) the step-1 sign of every parameter (depth one: Theorem B, B⁺);
- (b) the nesting of row-level kinks (vectors' step-1 signs persist in θ_k, and Lion and sign re-kink at every step).

The same nesting is already OPEN in the row-wise class (R2-B Thm 3: "several nested kinks: sketch").

---
## 6. Numerical confirmation (not proof)

**Model** (`clt_outer.py`):
- frozen Gaussian features x₁, x₂ ∈ ℝⁿ with rows ~ N(0, C), C = [[1, ½], [½, 1]];
- hidden W with iid N(0, 1/n) entries; frozen readout v ~ N(0, 1);
- f_u = (1/n)⟨v, tanh(Wx_u)⟩, loss Σ_u½(f_u − y_u)², y = (1, −½), B = 2;
- one entrywise step W₁ = W − (η/n)Q(G), G_ij = Σ_uχ_uv_itanh′(h_{ui})x_{uj}, η = 1;
- Q(g) = g/(|g| + ε): bias-corrected Adam at step 1 with relative ε = ½ (Theorem A), or ε = 0, i.e. sign (Theorem B;
  (P1)–(P3) hold with λ = v_i, |ρ̃|^{−1} ≤ 2cosh²h₁ and Φ in closed form);
- statistic f₁ = (1/n)⟨v, tanh(W₁x₁)⟩.

**Theory.** IF = H − f̊₁ + J·IF_ϑ + k₁, where:
- ϑ = (q₁₁, q₁₂, q₂₂, f₀₁, f₀₂);
- H(ω) = v tanh(h₁ − ηΨ(ρ)), with Ψ(ρ) = E[Q(⟨ρ, x⟩)x₁] in closed form or 1-d quadrature;
- J by central differences on 2·10⁶ population rows with common random numbers (this includes the flip-surface term
  for ε = 0);
- k₁(ω′) = E_ω[−ηv tanh′(h₁ − ηΨ(ρ))(Q(⟨ρ, x′⟩)x′₁ − Ψ(ρ))] is the two-point Outer term, tabulated on a grid (inner
  Monte Carlo 10⁵ rows);
- outer sample 10⁶ (`clt_theory2.py`, seed 424242).

| | f̊₁ | Var IF (se) | Var IF without k₁ | Cov(IF, x₁² − 1) | same without k₁ |
|---|---|---|---|---|---|
| ε = ½ | 0.18576 | 0.3287 (0.0006) | 0.3284 | 0.1095 | −0.1393 |
| ε = 0 (sign) | 0.30064 | 0.3337 (0.0006) | 0.3401 | 0.1067 | −0.2008 |

The quoted se is Monte Carlo over the outer sample only. The two estimates of Var IF for sign, 0.3337 (`theory2.out`)
and 0.3315 (`cov.out`), differ by 3.7 such se; grid and inner Monte Carlo error in k₁ dominate, so the theory values
carry a **systematic error of about 0.003**. The referee's deterministic quadrature (`ref_t4a/if_quad.py`) gives
f̊₁ = 0.18605 / 0.30088, Var IF 0.3294 / 0.3336 (0.3290 / 0.3394 without k₁) and Cov(IF, x₁²) 0.1116 / 0.1082
(−0.1387 / −0.2020 without k₁) for ε = ½ / 0, within about 0.002 of the table, and a Gâteaux check of the recursion
agrees to 5 digits.

The ε = ½ run is an instance of Theorem A; the ε = 0 run is an instance of Theorem B with Prop B.2 (it is not an
instance of Cor B.3, which needs λ ≡ 1).

**Executed networks** (explicit n×n W, seeds 1000 + n / 5000 + n), √n(f₁ − f̊₁):

| n | reps | ε = ½: mean (se), Var (se) | ε = 0: mean (se), Var (se) |
|---|---|---|---|
| 150 | 8000 | +0.016 (0.006), 0.3314 (0.0052) | +0.011 (0.007), 0.3353 (0.0053) |
| 200 | 8000 | +0.005, 0.3286 | −0.001, 0.3334 |
| 300 | 2000 | −0.007 (0.013), 0.3355 (0.0106) | −0.010 (0.013), 0.3364 (0.0106) |
| 800 | 1000 | +0.006 (0.018), 0.3235 (0.0145) | −0.007 (0.018), 0.3300 (0.0148) |
| 1500 | 1500 | +0.015 (0.015), 0.3264 (0.0119) | +0.006 (0.015), 0.3348 (0.0122) |

Joint law at n = 200, 8000 reps (`clt_cov.py`). Cov(√n(f₁ − f̊₁), √n(q₁₁ − 1)) is:
- 0.1053 (se 0.0091) for ε = ½, against theory 0.1095 with k₁ and −0.1393 without;
- 0.1030 (se 0.0092) for ε = 0, against theory 0.1067 with k₁ and −0.2008 without.

**Reading.**
- *Variances:* all within 1.3 sampling se of Var IF, and the means are consistent with zero centring.
- *Small-n mean:* the n = 150 mean is +2.6 se for ε = ½, and no explanation is claimed. The referee's fresh-seed runs
  (`ref_t4a/exec_cov.py`, deterministic f̊₁) give, for ε = ½, means −0.0089 (se 0.0029), −0.0031 (0.0029), −0.0041
  (0.0036), −0.0018 (0.0052) at n = 100, 200, 400, 512, and nearly the same for ε = 0. The positive deviation is not
  reproduced; small-n deviations of either sign shrink with n.
- *The two-point term:* the variance alone cannot distinguish k₁ here (its own variance is offset by its covariance
  with the row terms). The covariance with the column Gram q₁₁ can: dropping k₁ is rejected by > 25 se in both regimes
  (referee, seven test statistics, 40000 reps: 26–79 se).
- *Superseded run:* the first run (`clt_outer.out`) estimated Var IF on only 4000 outer points, getting 0.3059 / 0.3327.
  It is superseded by the 10⁶-point estimate (`run_b1.out`, 16000 points: 0.3295 / 0.3342).

---

## 7. What the engine computes, assumes, and leaves undetermined

**Computes** (from graph, optimizer, init law, data law):
- *Which theorem applies:* the discontinuity depth and level of every map. Depth one means the argument is built only
  from θ₀ rows. Pair-level versus row-level is read from the summed index of the argument, and both are structural.
- *The influence recursion (§3.2, §4.2):* Σ as Var of IF. Everything is an expectation under the TP-limit row law P of
  the trained program, over at most three independent copies. The adjoint form needs one backward sweep of weights
  a_X(ω) per scalar of interest.
- *Flip-surface terms K′* where (P3) has a closed form, e.g. Gaussian or smooth-density columns.
- *The rule:* an unaligned sum at step k is read at CLT size n^{−½}·(product of rms), with a Gaussian law of variance
  Σ_SS. This is licensed for every k at fixed relative ε̃ > 0 where (RS) holds (Theorem A), and at k = 2 under
  H_ε / sign / Lion only for the verified class of §4.3 (Theorem B). Elsewhere under H_ε / sign / Lion, including the
  release model at k = 2 (SiLU / SwiGLU, deep) and every k ≥ 3, the *Gaussian law* is labelled "conjectural (T4a,
  OPEN)". The *size* is not: at k = 2 the O_P(n^{−½}) rate is PROVED by T4b Theorem C (one discontinuous Outer level,
  all hidden matrices, SiLU / GELU / SwiGLU backward rows, both orientations) under its pair crossing premise (K-a′),
  checked via (Col′) / (F) for Gaussian or tanh / sigmoid columns, at ε = 0 or ε_n/s_n = O(n^{−½−γ}). SiLU / GELU
  hidden-to-hidden columns at B ≥ 2 are OPEN for the rate too (T4b Prop 4.2).

**Must state as assumptions:**
- Gaussian init matrices (the method), all-moment initial rows.
- (RS) at every MatMul, checked on limit Grams. Where a damped zero-limit-gradient step makes s̊² = 0, the CLT reading
  is not covered.
- (OBL) / (OD), checked by (P1)–(P3) at step 1, only in the §4.3 class. For SiLU / GELU / SwiGLU backward rows, lower
  hidden matrices and transposed reads with Gaussian columns (OBL) is false, so it is not stated as an assumption there:
  the Gaussian law is conjectural, while the rate rests on T4b Theorem C's (K-a′).
- For k ≥ 3 under H_ε, sign or Lion: Conjecture G. The engine should label such CLT-size readings "conjectural
  (T4a Conj G)", not certified.
- n-independent constants. With ε̃_n → ε̃ or schedules, centring is Θ̊(c_n) (Cor 3.4). Under H_ε at step 1 it is the
  TP limit when ε_n = O(n^{−½−γ₀}) (Cor B.3, under (P1)–(P3) with λ ≡ 1). At the CLT scale √nε_n → ε′, a finite shift is expected (not proved; T5).

**Undetermined:** whether Gaussianity (as opposed to tightness, T4 item 2) holds at k ≥ 3 for sign / Lion when
anti-concentration fails. Prop 4.4's rates show it can fail for row-wise programs, so it can fail here too, since
𝒫 ⊂ NE⊗OR⊤.

## 8. Lean 4 + Mathlib

Cleanly formalisable as stated:
1. **Lemma Q** (Q_ε bounded, C¹, ∇Q_ε Lipschitz with L/ε²). Real analysis on ℝ^m, using `ContDiff`, `LipschitzWith`,
   and the mean value inequality `Convex.norm_image_sub_le_of_norm_fderiv_le`. The continuity-at-0 patch for m = 1 is
   the only fiddly step.
2. **Lemma V.2 (Hoeffding for V-statistics)**: the L² identities are finite sums of expectations of products. Needs
   `MeasureTheory.integral` over product measures and independence (`ProbabilityTheory.iIndepFun`). No limit theorem.
3. **Lemma V.1** (Marcinkiewicz–Zygmund for iid centred sums, even q, by the combinatorial moment expansion; Hölder
   interpolation): elementary; Marcinkiewicz–Zygmund is not in Mathlib, and its even-q case is a finite combinatorial
   bound.
4. **Lemma R⁺**: the law statement is formalised only for programs whose inputs are functions of the answers
   (`TensorEngine.Programs.GenX.resampleGen_law`, per R2-B §1 and T4b §1). An Outer instruction is a measurable map of
   the answer array, so for answer-driven inputs no new probability is needed. Not covered: iid non-Gaussian initial
   vectors (readout, inputs, biases), which need a GenX extension. The regression-form identification is the same gap
   R2-B lists.

Harder: the induction of §3.3 needs a measure-program datatype and the multivariate CLT (Lindeberg–Lévy; Mathlib has a
one-dimensional CLT only recently, so check before relying on it). §4.2's cell argument is elementary (finite union
bound, Marcinkiewicz–Zygmund), but long.

## 9. Most valuable next results

1. **Conjecture G** (sign / Lion / Adam-H_ε at every k) needs three pieces: Lemma (FL) of §5.2 (anti-concentration at
   scale 1/n of a kink argument perturbed by a leave-one-out empirical field); sup-norm or surface-trace control of the
   level-1 remainders (§5.2 item 1); and Theorem B⁺.
2. **Theorem B⁺** written out (row-level kinks at depth one, §5.3). With item 3 it is what the release model under H_ε
   at step 2 needs.
3. **Finite-moment Theorems A and B** with explicit q₀(program). These cover cases where B·(number of sign-type steps)
   exceeds q₀, never B = 1; B = 1 needs Theorem B⁺.
4. **Adam β₂ > 0 at later steps:** the truncated second-order bound min(1, |d|²/|g|²) under (NF) (§5.3).
5. For the engine: an adjoint implementation of §3.2, giving Σ for the k = 2 sums of the release graph at fixed ε̃.

## 10. Summary of verdicts

1. Lemma R⁺ (one summed index; direct identification with the TP recursion): PROVED.
2. Lemma Q (Adam at ε > 0 is C^{1,1}, constant L/ε²): PROVED.
3. Theorem A (smooth CLT centred at the TP limit; AdamW at fixed ε̃ > 0, any depth, any k): PROVED where (RS) holds at every MatMul; the vanishing-source case is not covered.
4. Cor 3.4 (n-dependent constants, centring Θ̊(c_n)): PROVED.
5. Theorem B (sign / Q₀ / Lion at discontinuity depth one): PROVED as a conditional theorem under (OBL), (OD); verified for the §6 class only.
6. Release model (SiLU / SwiGLU, deep) at k = 2 under H_ε / sign / Lion: OPEN; (OBL) is false there.
7. Prop B.2: PROVED. Cor B.3 (H_ε at step 1, λ ≡ 1, with (P3)): PROVED; the rate is for convenience; it does not cover §6.
8. Example 5.1 (the method's strong induction fails after a row-level kink): PROVED; not a CLT failure.
9. Conjecture G (k ≥ 3, nested and row-level kinks): OPEN; missing (FL), sup-norm / surface control, Theorem B⁺. Adam β₂ > 0 later steps: conjectural, needs (NF).
10. Numerics (§6): confirm Var IF and the two-point term k₁ (also independently by the referee); theory systematic error ≈ 0.003.
