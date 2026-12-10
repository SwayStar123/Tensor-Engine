# P452 T4b — the CLT-size rate for AdamW on hidden matrices (T4 items 2, 3, 4)

Scripts: `results/pro_answers/P452/scripts/t4b/` (seeds in the files). Givens are cited by their §3 names. All limits
are n → ∞ at fixed constants (t, η̂, β₁, β₂, ε̃, λ, B, k), in probability unless stated; "O_P" is tightness in n.

## 0. Verdicts

| # | Statement | Verdict |
|---|---|---|
| A | **Empirical-measure representation** (= T4a Lemma R⁺, one summed index). Every program with Gaussian W₀'s and Outer instructions (Adam / sign / Lion / AdamW on hidden matrices, any k, B, positions) has, at each n, the law of a *mean-field system*: rows x_i = X(ω_i; P_n), scalars Φ(P_n), ω_i iid, P_n their empirical measure; the TP limit is Φ(P) | **PROVED** (§1); the Lean law part covers only programs whose inputs are functions of the answers |
| B | **Rate, pseudo-Lipschitz class.** If every Nonlin / Moment / Outer kernel is pseudo-Lipschitz (scalar maps locally Lipschitz) and (RS) holds at every MatMul, every scalar satisfies Θ_n − Θ̊ = O_P(n^{−½}) and every vector P_n[E^m\|x − x̊\|] = O_P(n^{−½}), P_n[E^m\|x − x̊\|²] = O_P(1/n). Covers **AdamW at fixed relative ε̃ > 0** on every hidden matrix, Adam on vectors / scalars at ε̃ > 0, SiLU / GELU / SwiGLU, RMSNorm (positive energy), attention over fixed positions, any k, B. No Tier-1, (MB), NA or (D) needed. This is the *rate* under weaker smoothness than T4a Thm A (pseudo-Lipschitz, not PC^{1,1}); T4a Thm A is the *CLT*. (RS) is an assumption: it fails when a tensor's update is damped (CLT-scale init gradient at fixed ε̃) and no undamped update upstream moves the later MatMul input; the repair (Remark (iii)) is a sketch | **PROVED** (§2) |
| Z₁ | **Rate in the row-wise class under (BL₁)** (L¹ bracketing modulus of exponent 1; no differentiability): ϑ_n − ϑ̊ = O_P(n^{−½}). (BL₁) composes through *nested* jumps (unlike (D)); holds for every kink argument carrying a fresh innovation; Adam row maps need (X2): E[E^m/\|g̊′\|] < ∞ | **PROVED** (§3) |
| D-gap | Rate without Gaussianity: a program in 𝒫 (leaky relu then sign) whose zero-limit scalar is O_P(n^{−½}) with a non-Gaussian (kinked) √n-limit. The engine's need is strictly weaker than the CLT | **PROVED** (§3, Ex 3.4) |
| C | **One discontinuous Outer level** (rate only). Step-1 updates of sign / Adam (ε = 0, or H_ε with ε_n/s_n = O(n^{−½−γ})) / Lion on all hidden matrices at once (any B; deeper matrices through kernels S·v, S row-wise, v a continuation vector), followed by any pseudo-Lipschitz program: every scalar O_P(n^{−½}) under the pair crossing premise (K-a′). Checkable criterion (Prop 4.2): factorisation, or the direction-averaged column condition (Col′), implied by E[E^m/\|ρ̊′\|] < ∞ plus (Col). (Col) is **PROVED** for Gaussian columns and tanh / sigmoid columns (Lemma 4.3); it **fails** for SiLU / GELU hidden-to-hidden columns at B ≥ 2, where (Col′) is **OPEN**. Covers SiLU / GELU / SwiGLU backward rows, for which T4a's (OBL) is false. Not covered: H_ε with a slower ε_n/s_n → 0 | **PROVED** (§4) |
| 2 | Weakest premise / does Adam with β₂ > 0 need one | **Sufficient** premises: (BL₁) for row maps, (K-a′) at pair level, Adam's form (X2). **Necessity of a premise** for sign, Lion and Adam alike (CE1, step 1, where Adam = sign). **Adam (β₁ > 0) vs sign / Lion, at the row-map level** (CE2): Adam's point singularity at the zero history, approached across a codimension-1 set, costs a log where sign / Lion jumps cost nothing, so (X2) cannot be dropped for β₁ > 0. RMSProp passes by parity, so (X2) is not necessary. At fixed ε̃ > 0 no premise is needed (Thm B) | sufficient premises + necessity of a premise **PROVED**; the Adam-vs-sign/Lion gap **PROVED at the row-map level**; weakest premise **OPEN** |
| 2-nested | Discontinuous kernels (H_ε, sign, Lion) at steps k ≥ 2, whose kink arguments read earlier Outer outputs | **OPEN**: precise obstruction and a conjectured premise in §6 |
| 3 | **CE1**: two-sample net, hidden W, frozen inputs and readout, SiLU, one target at the limit output (χ̊₂ = 0); one step of sign = Adam (any β, ε = 0) = Lion. Then (√n/log n)f₂⁽¹⁾ + κζ_n → 0, ζ_n = √n f₂⁽⁰⁾ ⇒ N(0, Eψ(Z)²), κ = (2η/π)E[ψ′(Z)²]Σ_{ψ′(g)=0}φ(g)/\|ψ″(g)\| (= 0.195425 for SiLU, η = 1): rate √n/log n, Gaussian; √n f₂⁽¹⁾ is not tight. It refutes R2-B §4.5's Hoeffding-projection remark (an OPEN section; no given is broken) | **PROVED** (§5.1); Monte Carlo of the exact-law reduction to n = 10⁶ agrees, and so does the referee's full n×n network at n = 1000, 2000 |
| 3′ | Same net, relu: f₂⁽¹⁾ ⇒ ±0.1351 (½ each): O(1), the atom case (NA₀(ii) fails) | **PROVED** (§5.2) |
| 3″ | Same net, ψ′ with double zeros (ψ = x − sin x): order n^{−¼}, limit −C sign ζ\|ζ\|^{½}, non-Gaussian | upper bound and limit form shown; C ≠ 0 numerical only (§5.2) — **not claimed as PROVED** |
| 3‴ | **CE2 (Adam-specific, row-map lemma)**: a row read of an abstract program in 𝒫 (a vector's two-entry history: CLT-scale entry n^{−½}ua, training-scale entry b, (a, w) ⊥ b assumed, b with a density at 0), not a hidden-matrix network run: (√n/log n)(T_n(ζ_n) − T̊) − q′(0)p_b(0)E[aw]ζ_n → 0, q′(0) = β₁√(1+β₂)/(1+β₁); zero for RMSProp (β₁ = 0) by parity, and Lion / sign keep √n | **PROVED** as a row-map lemma (§5.3) |
| 4 | Thm 2(i) | Extends (**PROVED**) to first-generation degenerate scalars of the row-wise pre-program read by one Outer level, downstream Moments; nested Outer continuations and degenerate scalars born after an Outer level **OPEN** (§7) |
| 4 | Cor 5.2 (½-law) | Same scope **PROVED**; symmetry version **PROVED** for every AdamW program at every k, for each scalar odd under a law-preserving involution (a per-scalar hypothesis); without symmetry after an Outer level **OPEN** (needs the centring of item 1) |
| 4 | Prop 6.3 (mixed Adam) | In-law limit **PROVED** when every earlier update entering the history's rows is row-wise (factorising B = 1 / rank-one patterns, damped steps, matrices in 𝒫); **OPEN** otherwise (nested, §6). Its fluctuation is **not** CLT-size in general: n^{−½}log n at the row-map level (CE2; CE1 is the step-1 analogue) unless (K-a′) / (X2) holds |

**Engine consequence (headline).** At the engine's ε convention (ε sized at the trained gradient, ε_n/s_n = ε̃ fixed
> 0) every AdamW-trained program with pseudo-Lipschitz activations is in Thm B's class, and reading unaligned sums at
CLT size is sound **given (RS)** at every MatMul; (RS) fails after damped-only upstream steps, where it stays an
assumption. Under sign, Lion, or Adam at ε = 0 or with ε_n/s_n = O(n^{−½−γ}), it is sound at the first step under
(K-a′), checked by Prop 4.2 for Gaussian columns and tanh / sigmoid columns; SiLU / GELU hidden-to-hidden columns at
B ≥ 2 are OPEN, and a slower ε_n/s_n → 0 (in particular √nε_n/s_n → ∞) is covered by neither Thm B nor Thm C. It
fails in the configurations of §5 (a zero-limit loss factor or history entry inside a non-factorising pattern), by a
factor log n in the configurations analysed, which the engine can detect from the graph; nested discontinuities at
k ≥ 2 stay an assumption.

**Relation to T4a.** Thm A here is T4a's Lemma R⁺. Thm B is the rate under weaker smoothness (pseudo-Lipschitz
kernels); T4a Thm A is the centred CLT under PC^{1,1} kernels. Both need (RS) at every MatMul and neither proves the
damped zero-limit-gradient case. Thm C gives the rate (not the CLT) after one discontinuous Outer level under the
unconditional pair premise (K-a′); T4a Thm B gives the CLT under the row-conditional (OBL), which is false for SiLU /
GELU / SwiGLU backward rows (1/|ρ̊| is not polynomially bounded) but integrates out in (K-a′). T4a Cor B.3 (H_ε with
ε_n/s_n = O(n^{−½−γ₀}), under Prop B.2's (P1)–(P3) with λ ≡ λ′ ≡ 1) is the CLT counterpart of Thm C's H_ε range in
that restricted class; Thm C's rate needs neither restriction.

---

## 1. Theorem A (empirical-measure representation) — PROVED

**Setting.** Matrices W₀^{(1..M)} n×n, iid N(0, σ²/n); initial vectors with iid rows (all moments). Instructions:
MatMul g = W₀x or W₀ᵀx; Nonlin; Moment; Scalar; Outer y_i = (1/n)Σ_j K(x_i, x_j; θ) (finitely many row arguments).
AdamW on W gives W_k = (1 − tη̂λ)^k W₀ + Σ_{m≤k}(1 − tη̂λ)^{k−m}ΔW_m with ΔW_m = −(tη̂/n)[Q((G_l)_{ij})_{l≤m}]_{ij}, so
W_k x = (scalar)·W₀x + Σ_m (scalar)·ΔW_m x: one MatMul plus Outer instructions with kernels
K(a, b) = Q((Σ_u c_u^{(l)} r^{(l)}_u(a) s^{(l)}_u(b))_l)·x(b) (c the loss factors, r, s coordinates of the row
arguments). W_kᵀz is symmetric. So AdamW training is such a program.

**Theorem A.** Let ω_i = (z_i, e_{1,i}, …, e_{N,i}) (initial row, one fresh N(0,1) coordinate per MatMul), iid with law
P. On the event that each MatMul's retained inputs have full column rank (probability → 1 under (RS)), the joint law of
all vectors and scalars of the program equals that of the *mean-field system* obtained by replacing every MatMul by
Lemma R's row formula g_i = Σ_a Y_{i,a}c_a + Σ_b U_{i,b}d_b + s(e_i − Σ_b U_{i,b}β_b), whose coefficients are Moments of
earlier rows and Scalar maps of those. In that system every vector is x_i = X(ω_i; P_n) and every scalar is Φ(P_n), for
maps X, Φ defined on finitely supported measures by the instruction list. The population version X̊ := X(·; P),
Θ̊ := Φ(P) is the TP limit.

*Proof.* Lemma R's proof is an induction over the uses of each W₀; its only input about the instructions executed
between two uses is that the next query is measurable with respect to 𝔉 (everything computed so far), and its conclusion
is the conditional law of the answer given 𝔉. An Outer output is a measurable function of earlier vectors and scalars,
so it is 𝔉-measurable and the induction runs unchanged. (In Lean: `GenX.resampleGen_law` takes an arbitrary measurable
input map of the answer array, so the law part is formalised for programs whose inputs are functions of the answers;
non-Gaussian iid initial vectors (readout R, inputs, biases) are not covered by it, as R2-B §1 already lists.) The
mean-field form follows by induction over instructions: MatMul rows are bilinear in earlier rows, e_i and Moments; an
Outer output is y_i = ∫K(x_i, X(ω′; P_n); θ)P_n(dω′); Moments are ∫ dP_n. The population recursion (P_n → P) is the TP
limit: it is the Master Theorem's recursion of T1a / R2-A for 𝒦 kernels (β̊ = P[Ůe] = 0), and the LLN below (Thm B / C)
shows the system converges to it, so the two limits coincide where both exist. ∎

This is T4a's Lemma R⁺ (one summed index), proved independently. The difference from the row-wise class: X depends on
P_n, not on finitely many scalars. That is §3.4's obstruction ("an n-dependent random function F_n"). For the *rate*, it
is harmless when maps are pseudo-Lipschitz (§2); it bites only at discontinuities (§4–§6).

## 2. Theorem B (rate in the pseudo-Lipschitz class) — PROVED

**Definitions.** f(z; θ) is *pseudo-Lipschitz of order p near θ̊* if |f(z; θ) − f(z′; θ′)| ≤
C(1 + |z| + |z′|)^p(|z − z′| + |θ − θ′|) for θ, θ′ in a ball B(θ̊, r₀). For an Outer kernel z = (a, b).
E(ω) ≥ 1 denotes a polynomial envelope (all moments under P); different occurrences may differ.

**Theorem B.** Hypotheses:
- (G) Gaussian W₀'s, initial rows iid with all moments — *needed by the method* (Lemma R).
- (RS) as in §2.4, at every MatMul — *needed by the method*; necessity OPEN (as in R2-B). It can fail after damped
  steps (Remark (iii)); there it is an assumption.
- (PL) every Nonlin, Moment and Outer kernel pseudo-Lipschitz near θ̊; every Scalar map locally Lipschitz at θ̊ —
  *necessary* in the sense that dropping it without a substitute fails (CE1: sign kernel; CE2: Adam at ε = 0).
- (C) n-independent constants, or constants c_n with c_n − c̊ = O(n^{−½}) — *for convenience*; slower c_n give the
  same rate around Θ̊(c_n) (Prop 2.3 of R2-B).

Conclusion: for every scalar, Θ_n − Θ̊ = O_P(n^{−½}); for every vector x and every m ≥ 0,
P_n[E^m|x − x̊|] = O_P(n^{−½}) and P_n[E^m|x − x̊|²] = O_P(1/n), where x̊_i := X̊(ω_i) (the population row at the same ω_i).

**Instances.** Q_ε̃ (bias-corrected Adam, ε outside the root, β₂ > 0 unless β₁ = 0) satisfies |Q_ε̃| ≤ A :=
(Σ_l a_l²/b_l)^{½} (Cauchy–Schwarz) and is Lipschitz with constant O(A/ε̃): with D = (Σb_lg_l²)^{½},
∂_mQ = a_m/(D + ε̃) − (Σa_lg_l)b_mg_m/((D + ε̃)²D) and |Σa_lg_l| ≤ AD, |b_mg_m| ≤ √b_m D give
|∂_mQ| ≤ (a_m + A√b_m)/ε̃. The AdamW kernel Q_ε̃((Σ_u c_u r_u(a)s_u(b))_l)·x(b) is then pseudo-Lipschitz of order 2.
Decoupled weight decay is linear. SiLU, GELU, tanh and their derivatives, SwiGLU products, softmax over fixed positions
and RMSNorm (1/√· at a positive limit energy) are pseudo-Lipschitz. relu′ and sign are not (§3–§4).

*Proof.* By Theorem A it suffices to treat the mean-field system: Nonlin, Moment, Scalar and Outer instructions, with
MatMuls rewritten as Nonlins of (earlier rows, e_i, Moments) — bilinear, hence pseudo-Lipschitz of order 1 — and their
coefficients locally Lipschitz in Moments under (RS) (inverse Grams, s = √s² at s̊² > 0). Write Δx_i := x_i − x̊_i.
Induction hypothesis 𝓗: (a) for every m, P_n[E^m|Δx|] = O_P(n^{−½}); (b) |x_i| + |x̊_i| ≤ T_nE(ω_i) for all i with
T_n = O_P(1); for scalars |θ_n − θ̊| = O_P(n^{−½}); (c) for every m, P_n[E^m|Δx|²] = O_P(1/n). (b) is immediate by
induction since every map has polynomial growth; (a), (b) are proved without (c).
Below, all statements are on the event {θ_n ∈ B(θ̊, r₀), T_n ≤ M}, of probability ≥ 1 − δ for M large.
1. *Nonlin* z = φ(x; θ): |Δz_i| ≤ C(MT E_i)^p(|Δx_i| + |θ_n − θ̊|), so P_n[E^m|Δz|] ≤
   C′(P_n[E^{m+p}|Δx|] + |θ_n − θ̊|P_n[E^{m+p}]) = O_P(n^{−½}); squaring, P_n[E^m|Δz|²] ≤
   C″(P_n[E^{m+2p}|Δx|²] + |θ_n − θ̊|²P_n[E^{m+2p}]) = O_P(1/n).
2. *Moment* ϑ = P_nψ(x; θ): ϑ_n − ϑ̊ = (P_n − P)ψ(x̊; θ̊) + P_n[ψ(x; θ_n) − ψ(x̊; θ̊)]. The first term is a centred iid
   average with finite variance: O_P(n^{−½}) by Chebyshev. The second is bounded as in 1.
3. *Scalar*: local Lipschitz.
4. *Outer* y_i = P_nK(x_i, x_·; θ_n), with reference ẙ_i = F̊(ω_i), F̊(ω) := ∫K(x̊(ω), x̊(ω′); θ̊)P(dω′). Split
   y_i − ẙ_i = a_i + b_i, a_i := P_n^{(j)}[K(x_i, x_j; θ_n) − K(x̊_i, x̊_j; θ̊)], b_i := (P_n − P)k(ω_i, ·),
   k(ω, ω′) := K(x̊(ω), x̊(ω′); θ̊). Then |a_i| ≤ C P_n^{(j)}[(MTE_iE_j)^p(|Δx_i| + |Δx_j| + |Δθ|)], so
   P_n[E^m|a|] ≤ C′(P_n[E^{m+p}|Δx|]P_n[E^p] + P_n[E^{m+p}]P_n[E^p|Δx|] + |Δθ|P_n[E^{m+p}]P_n[E^p]) = O_P(n^{−½}).
   For b: given ω_i, the terms k(ω_i, ω_j) − ∫k(ω_i, ·)dP, j ≠ i, are iid and centred, so
   E[b_i² | ω_i] ≤ (2/n)E[k(ω_i, ω′)² | ω_i] + (2/n²)(k(ω_i, ω_i) − ∫k(ω_i, ·)dP)², and
   E P_n[E^m|b|] ≤ (E E^{2m})^{½}(E b₁²)^{½} = O(n^{−½}). Markov gives O_P(n^{−½}).
   For (c): by Cauchy–Schwarz over j, |a_i|² ≤ 3C²(MTE_i)^{2p}(|Δx_i|²(P_nE^p)² + P_n[E^{2p}]P_n|Δx|² +
   |Δθ|²(P_nE^p)²), so P_n[E^m|a|²] = O_P(1/n) by (c) for x; and E P_n[E^mb²] ≤ E[E(ω_i)^mE[b_i² | ω_i]] = O(1/n).
5. *Fresh coordinates* e_i are their own reference.
Each instruction preserves 𝓗; a finite program ends with every scalar within O_P(n^{−½}) of the population recursion,
which is Θ̊. ∎

*Remarks.* (i) This is the synchronous coupling of mean-field particle systems (R2-F Thm 1.1), carried through n×n
Gaussian matrices by Lemma R; the n×n quantitative Master Theorem R2-F calls OPEN is the version without (RS) and with
explicit C^k constants, which this does not give. (ii) A by-product: the LLN for AdamW-ε̃ programs with polynomial
growth under (RS) alone. Where the kernels are PC^{1,1}, T4a Thm A upgrades the rate to the centred CLT. (iii) *Sketch,
not claimed:* (RS) after *damped* steps. A CLT-scale gradient under fixed ε̃ moves its tensor by O(n^{−½}), so a later
MatMul input is x + O(n^{−½})·D and s̊² = 0 (as for SGD with χ̊ = 0). If the whole gradient history carries one common
vanishing scalar factor ε, then Q_ε̃(εg) = ε·g̃(ε, g) with g̃(ε, g) := Σa_lg_l/(ε(Σb_lg_l²)^{½} + ε̃) Lipschitz in ε,
and R2-B Remark 1.1's rewrite (query W on x and on D separately) should apply, with (RS) the nonsingularity of the limit
Gram of (x, D̊). Not proved: Remark 1.1 is proved for linear updates and C² maps, and the common factor fails for mixed
histories and for several loss factors of which only some vanish. So (RS) fails when a tensor's update is damped and no
undamped update upstream moves the later MatMul input, and the rate is then not proved (as in T4a §3.1).

## 3. The rate in the row-wise class: Lemma Z₁ and the premise (BL₁)

**Lemma Z₁ — PROVED.** Row system of R2-B Lemma Z: ω_i iid ~ P, ϑ_{n,k} = P_nh_k(·; ϑ_{n,<k}) (Moment) or
S_k(ϑ_{n,<k}) (Scalar), limits ϑ̊ by the same recursion with P. Assume, for each Moment k:
- (Z1₁) P h_k(·; ϑ̊)² < ∞;
- **(BL₁)** H_{k,r}(ω) := sup_{|ϑ−ϑ̊_{<k}|≤r}|h_k(ω; ϑ) − h_k(ω; ϑ̊)| is measurable and P H_{k,r} ≤ C r for r ≤ r₀;
- (S₁) each S_k Lipschitz near ϑ̊.

Then ϑ_n − ϑ̊ = O_P(n^{−½}).

*Proof.* Induction on k. Fix δ; by hypothesis there are M, n₀ with P(|ϑ_{n,<k} − ϑ̊_{<k}| ≤ Mn^{−½}) ≥ 1 − δ for
n ≥ n₀. On that event, with r_n = Mn^{−½},
|ϑ_{n,k} − ϑ̊_k| ≤ |(P_n − P)h_k(ϑ̊)| + P_nH_{k,r_n}, because
h_k(ϑ_n) − h_k(ϑ̊) is dominated by H_{k,r_n} and Ph_k(ϑ̊) = ϑ̊_k. The first term has variance ≤ Ph_k(ϑ̊)²/n; the second
has mean PH_{k,r_n} ≤ CMn^{−½}, so by Markov P(P_nH_{k,r_n} > Kn^{−½}) ≤ CM/K. Scalar steps use (S₁). ∎

Lemma Z₁ asks less than Lemma Z′: no Donsker property, no (D), and exponent 1 only in L¹. (BL₁) **cannot be dropped**
(Prop 4.4: where it fails the rate fails; P(|Z₁Z₂| ≤ r) ≍ r log(1/r) gives rate √n/log n, P(|Z³| ≤ r) ≍ r^{1/3} gives
n^{1/6}, an atom gives O(1)). It is not necessary: RMSProp (§5.3) violates the pointwise (X2)-type bound while its rate
holds by parity. Under (BL) + (D) Lemma Z′ also gives the rate, so the row-wise rate holds under [(BL₁)] or [(BL) and
(D)].

**Prop 3.2 (structural sufficient conditions; weighted form P[E^mH_r] ≤ C_m r) — PROVED.**
1. *Pseudo-Lipschitz* in ϑ with polynomial envelope: immediate.
2. *Jumps, nested.* h = Σ_c 1{κ(ω; ϑ) ∈ C_c}h_c(ω; ϑ), cells C_c given by the signs of κ = (κ₁..κ_d), pieces h_c
   pseudo-Lipschitz, and |κ_l(ω; ϑ) − κ_l(ω; ϑ̊)| ≤ E(ω)(r + 1_{U_r}(ω)) for |ϑ − ϑ̊| ≤ r, where U_r is the union of
   the crossing events of upstream kinks with P[E^m1_{U_r}] ≤ C r (empty for a first kink). If **(X1)**
   P[E^m1{0 < |κ̊_l| ≤ rE}] ≤ C r for every l, and κ_l(·; ϑ) ≡ 0 on {κ̊_l = 0} (exact structural zeros, as NA₀(ii)
   requires), then (BL₁) holds for h. *Proof:* off U_r ∪ ⋃_l{0 < |κ̊_l| ≤ rE} no κ_l changes sign over the ball, so
   H_r ≤ (pseudo-Lipschitz bound) ≤ CrE^p; on that union H_r ≤ 2E^p. Union bound. ∎ So (BL₁) **composes through
   nested kinks** (R2-B's nested (D) was only a sketch).
3. **Lemma 3.3 ((X1) from a fresh innovation).** If κ̊ = B(ω′) + s̊z with z ~ N(0,1) independent of ω′, s̊ ≠ 0, and
   E(ω) ≤ E′(ω′)(1 + |z|)^q with E′, B of all moments, then (X1) holds; B need not be smooth.
   *Proof.* Fix ω′, put Z₀ := 2|B/s̊| + 1. On {|z| ≤ Z₀} the set {|B + s̊z| ≤ rE′(1+|z|)^q} is an interval of
   length ≤ 2rE′(1+Z₀)^q/|s̊|, of Gaussian mass ≤ rE′(1+Z₀)^q/|s̊|. On {|z| > Z₀}, |B + s̊z| ≥ |s̊|(|z|/2 + ½), so the
   event forces |s̊|/2 ≤ rE′(1+|z|)^q and its indicator is ≤ 2rE′(1+|z|)^q/|s̊|. Multiply by E^m ≤ E′^m(1+|z|)^{qm},
   integrate z, then ω′: ≤ C r P[E′^{m+1}(1 + |B|)^{q(m+1)}]/|s̊|. ∎ By Lemma R every pre-activation has this form
   (R2-B Prop 4.2), so (X1) holds for every kink argument with s̊ ≠ 0, nested or not.
4. *Point singularities (Adam).* h = Q(g(ω; ϑ))w(ω; ϑ) with Q bounded, C¹ off 0, |∇Q(g)| ≤ C_Q/|g|, g and w
   pseudo-Lipschitz. Then |Q(g′) − Q(g)| ≤ 4 max(‖Q‖_∞, C_Q) min(1, |g′ − g|/|g|) (if |g′ − g| ≤ |g|/2 the segment
   stays at norm ≥ |g|/2; otherwise use ‖Q‖_∞), so H_r ≤ CE^p min(1, rE/|g̊|) + CrE^p, and (BL₁) holds under
   **(X2)** P[E^m min(1, r/|g̊|)] ≤ C r, implied by P[E^m/|g̊|] < ∞. *Common factors:* Adam / sign / Lion maps are odd
   and positively 0-homogeneous, so if g(ω; ϑ) = λ(ω; ϑ)g′(ω; ϑ) with scalar λ for every ϑ, Q(g) = sign(λ)Q(g′): treat
   λ by item 2 and g′ by item 4. (X2) holds when two coordinates of g̊′ carry independent fresh innovations with nonzero
   coefficients (given the rest their joint density is ≤ 1/(2π|s₁s₂|), so E[1/|g̊′| | rest] ≤ 1 + 1/|s₁s₂|).
   This replaces R2-B's condition E[|∂_ϑg|/|g|] < ∞, which is (X2) in disguise.

(X2) is sufficient, not necessary: for RMSProp (β₁ = 0) the first-order term vanishes by parity (§5.3). For β₁ > 0 it
cannot be dropped (CE2).

**Ex 3.4 (the rate without the CLT) — PROVED.** z, v iid N(0,1) rows; a = z on z > 0, a = z/2 on z < 0 (leaky relu,
Tier 1); θ_n = P_nv; T_n = P_n sign(a + θ_n), a program in 𝒫 with E sign a = 0. Then
√nT_n ⇒ G + 2φ(0)(ζ + ζ⁺), (G, ζ) iid N(0,1): **tight but not Gaussian** (its third cumulant is nonzero). (BL₁) holds
(a has a bounded density), (D) fails: m(θ) := E sign(a + θ) = 2φ(0)(θ + θ⁺) + O(θ³) is kinked at 0.
*Proof.* m(θ) = 1 − 2P(a < −θ); for θ > 0, P(a < −θ) = P(z < −2θ); for θ < 0, P(a < −θ) = ½ + P(0 < z < |θ|).
Decompose T_n = (P_n − P)sign a + m(θ_n) + (P_n − P)[sign(a + θ_n) − sign a]. Given the v-rows, the last term is a
centred average of terms in {0, ±2} supported on {|a| ≤ |θ_n|}, so its conditional variance is ≤ 4P(|a| ≤ |θ_n|)/n =
O_P(n^{−3/2}). √n(P_n − P)sign a and √nθ_n are jointly asymptotically N(0, I) (E[sign(a)v] = 0). ∎
So the engine's requirement (tightness at √n) is strictly weaker than T4 item 1, already in the row-wise class.

## 4. Theorem C: one discontinuous Outer level — PROVED

**Theorem C.** Program = (i) a row-wise pre-program (rows x(ω; ϑ_n) with finitely many scalars, as Lemma R gives before
any Outer instruction), whose scalars satisfy ϑ_n − ϑ̊ = O_P(n^{−½}) (Lemma Z₁, or R2-B Thm 1/3) and whose rows satisfy
P[E^m sup_{|ϑ−ϑ̊|≤r}|x(·; ϑ) − x(·; ϑ̊)|] ≤ C_m r; then, in any order, finitely many instructions of two kinds:
- (ii) Outer instructions y_i = P_n[S(ω_i, ·; ϑ_n)v(·)], with v any earlier vector of the program (a pre-program row or
  an output of (ii) or (iii)) and S Borel, built from pre-program rows, with |S(ω, ω′; ϑ)| ≤ E(ω)E(ω′)^q on the ball,
  satisfying
  - **(K-a′)** (pair (BL₁)) P⊗P[E(ω)^mE(ω′)^mH^S_r(ω, ω′)] ≤ C_m r and P[E^mH^S_r(ω, ω)] ≤ C_m, where
    H^S_r := sup_{|ϑ−ϑ̊|≤r}|S(·, ·; ϑ) − S(·, ·; ϑ̊)| (measurable);
- (iii) instructions of Thm B's class (pseudo-Lipschitz Nonlin / Moment / Outer, MatMuls via Lemma R under (RS)) reading
  earlier vectors, fresh coordinates and scalars.

Then every scalar is within O_P(n^{−½}) of its TP limit, and every vector satisfies 𝓗(a), (b) of Thm B's proof (the
weighted L¹ bound; the L² bound 𝓗(c) is not claimed after an instruction (ii)).

*Scope.* Step 1 of sign, of bias-corrected Adam (any β₁, β₂, ε = 0; history length 1, so Q₀ = sign) and of Lion, on
every hidden matrix at once, any B and positions, followed by every statistic at θ₁ computed by pseudo-Lipschitz maps
(SiLU / GELU / SwiGLU forward and backward, RMSNorm, attention): all k = 2 cells. All step-1 gradients are init
quantities, so each step-1 sign kernel S = sign(G(ω, ω′)) has row-wise arguments. A deeper matrix's read at θ₁,
ΔW²x¹_{θ₁} with x¹_{θ₁} containing the layer-1 Outer output, is S·v with v = x¹_{θ₁}: form (ii), once the instructions
are ordered layer by layer. A transposed read (W¹ᵀdz at θ₁) is S(ω_i, ω_j) = sign G(ω_j, ω_i) times dz_j; (K-a′) is a
P⊗P condition with symmetric weights, so it is the same for both orientations. Factorising histories at any k reduce to
the row-wise class (R2-B §4.5) and are covered by Lemma Z₁. AdamW-ε̃ steps afterwards are allowed (Thm B kernels).
*H_ε range.* Step 1 at ε_n/s_n = τ_n = O(n^{−½−γ}), γ > 0 (*for convenience*, as in T4a Cor B.3), is covered too.
The step-1 kernel Q_τ(g) = g/(|g| + τ) differs from Q₀ = sign by min(1, τ/|g|), so the extra term is ≤ P_n of
min(1, τ_n/|G(ϑ_n)|)·|v|. On |G(ϑ_n) − G̊| ≤ CrEE′ this is ≤ 1{|G̊| ≤ 2CrEE′} + min(1, 2τ_n/|G̊|), of weighted pair mass
O(r + τ_nlog²(1/τ_n)) = o(n^{−½}) + O(r) once P⊗P[E^mE′^m1{|G̊| ≤ sEE′}] ≤ Cs(1 + log(1/s)). Prop 4.2's proof gives
this (≤ Cs under (Col′); ≤ Cs(1 + log(1/s)) under (F), where G̊ = λ̊⟨v̊, σ̊⟩ is a product of independent factors with
bounded weighted densities). A slower τ_n → 0 is covered by neither Thm B nor Thm C; for √nτ_n → ∞ the centring is
Θ̊(τ_n), not Θ̊ (R2-B Prop 2.3).

*Proof.* (i) On {|ϑ_n − ϑ̊| ≤ Mn^{−½}}, P_n[E^m|x − x̊|] ≤ P_n[E^mH^x_{Mn^{−½}}], of mean ≤ C_mMn^{−½}.
(ii) With S_n := S(·, ·; ϑ_n), S̊ := S(·, ·; ϑ̊) and ẙ_i := P[S̊(ω_i, ·)v̊],
y_i − ẙ_i = P_n[S_n(ω_i, ·)Δv] + P_n[(S_n − S̊)(ω_i, ·)v̊] + (P_n − P)[S̊(ω_i, ·)v̊].
The first term is ≤ E(ω_i)P_n[E^q|Δv|], weighted L¹ O_P(n^{−½}) by 𝓗(a) for v. The second is ≤ P_n[H^S_r(ω_i, ·)E]
(|v̊| ≤ E), and E P_n[E^mP_n[H^S_r(ω_i, ·)E]] ≤ (1 − 1/n)P⊗P[E^mE′H^S_r] + (1/n)P[E^{m+1}H^S_r(ω, ω)] ≤ C(r + 1/n);
take r = Mn^{−½} and Markov. The third is Thm B step 4(b) with k = S̊v̊. The envelope |y_i| ≤ T_nE(ω_i)P_n[E^{q+1}]
holds. (iii) Thm B's induction steps for 𝓗(a), (b) use only 𝓗(a), (b) of their inputs. ∎

**Prop 4.2 (checkable criterion for (K-a′) at step 1) — PROVED.** Let S(ω, ω′; ϑ) = sign(⟨ρ(ω; ϑ), σ(ω′; ϑ)⟩)·m(ω′; ϑ),
ρ, σ ∈ ℝ^B and m pseudo-Lipschitz in ϑ with envelopes (for training: ρ = (χ_ur_u(ω))_u loss factors times backward
rows, σ = (s_u(ω′))_u forward columns, m the read vector). After removing exact structural zeros (pairs where S ≡ 0 for
every ϑ), assume either
- **(F)** factorisation: ρ(ω; ϑ) = λ(ω; ϑ)v(ϑ) for all ϑ in the ball, v Lipschitz with v̊ ≠ 0, λ satisfies (X1), and the
  column condition in the one direction u = v̊/|v̊|: P[E(ω′)^m1{|⟨u, σ̊(ω′)⟩| ≤ tE(ω′)^q}] ≤ C t; or
- **(Col′)** the direction-averaged pair condition: P⊗P[E(ω)^mE(ω′)^m1{|⟨ρ̊(ω)/|ρ̊(ω)|, σ̊(ω′)⟩| ≤ tE(ω)E(ω′)^q/|ρ̊(ω)|}]
  ≤ C t (indicator 1 where ρ̊ = 0).

(Col′) follows from **(I)** P[E^m/|ρ̊|] < ∞ for all m together with **(Col)**
sup_{|u|=1}P[E(ω′)^m1{|⟨u, σ̊(ω′)⟩| ≤ tE(ω′)^q}] ≤ C t: condition on ω and apply (Col) at u = ρ̊/|ρ̊|, giving
≤ CtP[E^{m+1}/|ρ̊|]. Common scalar factors (ρ = μρ′, e.g. a frozen readout entry R_i) are split off as in Prop 3.2.4.
Then (K-a′) holds.
*Proof.* Over |ϑ − ϑ̊| ≤ r the sign can change only if |⟨ρ̊, σ̊⟩| ≤ CrE(ω)E(ω′), i.e. on the event of (Col′) with
t = Cr. Under (F) the sign is sign(λ)·sign⟨v(ϑ), σ(ϑ)⟩: (X1) for λ and the one-direction condition for v̊. Off the
sign-change set, |ΔS| ≤ |Δm| ≤ CrE(ω′)^p. ∎

**Lemma 4.3 ((Col) for Gaussian and monotone columns) — PROVED.** Let σ̊_u = ψ(h_u), u ≤ B, where h = (h_u)_u is a
nondegenerate Gaussian vector independent of the rest of ω′, E(ω′) ≤ E′(rest)(1 + |h|)^p with E′ of all moments, and
either ψ = id or ψ C¹ strictly increasing with ψ′(x) ≥ c e^{−c|x|} (tanh: ψ′ ≥ e^{−2|x|}; sigmoid: ψ′ ≥ e^{−|x|}/4).
Then (Col) holds.
*Proof.* ψ = id is Lemma 3.3 (one coordinate of h with |u_l| ≥ B^{−½} carries an innovation). Otherwise fix u and l
with |u_l| ≥ B^{−½}; write h_l = μ_l + sz, z ~ N(0, 1) independent of h_{−l}, μ_l linear in h_{−l}, s > 0. Given
(rest, h_{−l}), ⟨u, σ̊⟩ = u_lψ(μ_l + sz) + c is strictly monotone in z. On the shell k ≤ |z| < k + 1 the event confines
ψ(μ_l + sz) to an interval of length ≤ 2√B t(E′A_k^p)^q, A_k := 1 + |h_{−l}| + |μ_l| + s(k + 1), so z to a set of
length ≤ 2√B t(E′A_k^p)^qe^{c(|μ_l|+s(k+1))}/(cs). Weight by sup_{shell}φ(z)·(E′A_k^p)^m and sum over k (Gaussian
against exponential: finite): ≤ C tE′^{m+q}(1 + |h_{−l}| + |μ_l|)^{p(m+q)}e^{c|μ_l|}, of finite expectation (μ_l is
Gaussian). Finitely many l. ∎
It covers columns that are, at init, the forward pre-activations h of the previous matrix (Gaussian, independent of
earlier layers by Lemma R) or tanh / sigmoid of them: matrices fed by the input layer, and hidden-to-hidden matrices
with monotone activations.

*Reading for networks at step 1.* (F) is B = 1 (or proportional rows). (I) holds when every loss factor entering the
matrix has χ̊_u ≠ 0, B ≥ 2, and the backward rows (after common factors) have a bounded joint density near 0 in at least
two coordinates (e.g. r_u = Rψ′(h_u) with (h_u)_u nondegenerate Gaussian and ψ′ with simple zeros, or with ψ′(x) ≥
ce^{−c|x|} as for tanh / sigmoid). So step-1 cells pass when (I) holds and the columns are as in Lemma 4.3. Relu
backward rows with all χ̊_u ≠ 0 and Gaussian columns also pass: ρ̊′ ∈ {χ̊_u1{h_u > 0}} has |ρ̊′| ≥ min|χ̊_u| unless it
is an exact zero; since relu indicators can flip with ϑ at deeper layers, add their crossing set U_r (weighted mass O(r)
by Lemma 3.3) to the sign-change set, as in Prop 3.2.2, and treat columns with σ̊_u = 0 as structural zeros (relu
columns are not otherwise analysed). **SiLU / GELU hidden-to-hidden columns at B ≥ 2: OPEN.** (Col) fails there: for u =
(1, −1)/√2 the zero set of ⟨u, σ̊⟩ contains the critical point (g*, g*), and the referee's Monte Carlo
(`scripts/ref_t4b/ref_col.py`, 10⁸ pairs) gives P/t = 2.51, 4.32, 6.18, 7.97 at t = 10⁻¹…10⁻⁴, growing 0.806 per ln 10.
The pair-level crossing looks bounded (`ref_pair.py`, χ̊ = (−1, −1), SiLU: P⊗P(|⟨ρ̊, σ̊⟩| ≤ t)/t = 2.89, 3.51, 3.60,
3.61), so (Col′) is expected but not proved. **The criterion fails when some χ̊_u = 0 (a zero-limit loss factor) and the
remaining coordinates of ρ̊′ vanish on a codimension-1 set**: CE1. For LM cross-entropy at uniform init logits, χ̊_u =
1/V − e_label has no zero entry, so step-1 cells pass given the backward rows' joint density and columns as in Lemma
4.3.

## 5. Item 3: programs whose zero-limit scalar is not O_P(n^{−½})

### 5.1 CE1 (log rate; sign = Adam = Lion at step 1) — PROVED

**Program.** s₁, s₂ ∈ ℝⁿ with iid N(0,1) entries, independent (frozen inputs, e.g. frozen first-layer features of two
orthogonal tokens); W iid N(0, 1/n) trained; R iid N(0,1) frozen readout (H_sym); h_u = Ws_u,
f_u = (1/n)⟨R, ψ(h_u)⟩, loss ½Σ_u(f_u − y_u)², y₁ = 1, **y₂ = 0** (sample 2's target is its limit output, so
χ̊₂ = 0, χ̊₁ = −1). One step W₁ = W − (η/n)sign(G), G_ij = Σ_uχ_uR_iψ′(h_{u,i})s_{u,j}: this is step 1 of sign
descent, of bias-corrected Adam for every β₁, β₂ at ε = 0, and of Lion. Statistic: f₂⁽¹⁾ = (1/n)⟨R, ψ(W₁s₂)⟩ (sample
2's output, i.e. its loss factor, at step 2); its TP limit is 0.
ψ: C², ψ′ and ψ″ bounded, ψ of linear growth; the zero set 𝒵 of ψ′ finite with ψ″ ≠ 0 there; ∫φ(x)1{d(x, 𝒵) > δ}/|ψ′(x)|dx
< ∞ for δ > 0. SiLU qualifies (one zero g* = −1.278465, ψ″(g*) = 0.217812; |ψ′(x)| ~ |x|e^{−|x|} at −∞).

**Claim.** With ζ_n := √nf₂⁽⁰⁾ ⇒ N(0, Eψ(Z)²) and κ := (2η/π)E[ψ′(Z)²]Σ_{g∈𝒵}φ(g)/|ψ″(g)|,
(√n/log n)f₂⁽¹⁾ + κζ_n → 0 in probability. Hence (√n/log n)f₂⁽¹⁾ ⇒ N(0, κ²Eψ(Z)²) and √nf₂⁽¹⁾ is not tight.
SiLU, η = 1: κ = 0.195425 (`kappa.py`).

*Proof.*
1. *Exact reduction.* Given S = (s₁, s₂), the rows of W are iid, so (R_i, h_{1i}, h_{2i}) are iid with
   h_i ~ N(0, Σ_S), Σ_S = SᵀS/n → I a.s., R_i ⊥ h_i. With A_i = χ₁ψ′(h_{1i}), B_i = χ₂ψ′(h_{2i}),
   sign G_ij = sign(R_i)sign(A_is_{1j} + B_is_{2j}), so y_i := (ΔWs₂)_i = −η sign(R_i)Φ_n(θ_i), θ_i = arg(A_i, B_i),
   Φ_n(θ) := (1/n)Σ_j sign(cos θ s_{1j} + sin θ s_{2j})s_{2j}. (Exactly what `ce1_log.py` executes.)
2. *Column LLN.* Φ(θ) := E sign(cos θ s₁ + sin θ s₂)s₂ = √(2/π)sin θ (E[X sign Y] = √(2/π)Cov(X, Y)/sd Y).
   sup_θ|Φ_n − Φ| = O_P(√(log n/n)): with α_j the angle of s_j, Φ_n(θ) = (1/n)Σ_j s_{2j}(2·1{α_j ∈ (θ − π/2, θ + π/2)}
   − 1) is a combination of weighted empirical distribution functions of the angles. Truncate the weights at
   T = √(2 log n) (the remainder has mean ≤ 2E(|s₂| − T)⁺ = O(n^{−1})); write w ∧ T = ∫₀^T 1{w > v}dv; for each v
   the map x ↦ (1/n)Σ_j1{w_j > v, α_j ≤ x} is the empirical distribution function of a real variable (α_j, or +∞ when
   w_j ≤ v), so by the Dvoretzky–Kiefer–Wolfowitz inequality with Massart's constant (P(sup|F_n − F| > t) ≤ 2e^{−2nt²}
   for every distribution on ℝ; quoted from memory) its expected sup-deviation is ≤ C/√n; integrate over v ≤ T.
3. *Expansion.* f₂⁽¹⁾ = f₂⁽⁰⁾ + P_n[Rψ′(h₂)y] + E₂, |E₂| ≤ ½‖ψ″‖_∞P_n[|R|y²].
   P_n[Rψ′(h₂)y] = M_n − ηP_n[|R|ψ′(h₂)(Φ_n − Φ)(θ)], the second term O_P(√(log n/n)) by step 2, and
   M_n := −η√(2/π)P_n[|R|ψ′(h₂)B/√(A² + B²)] = −η√(2/π)χ₂H_n(χ₁, χ₂),
   H_n(c₁, c₂) := P_n[|R|ψ′(h₂)²/√(c₁²ψ′(h₁)² + c₂²ψ′(h₂)²)].
4. *Log lemma.* If h₁ has a density p continuous at each g ∈ 𝒵 (uniformly over a family), then as τ → 0,
   E[1/√(ψ′(h₁)² + τ²)] = 2Σ_{g∈𝒵}(p(g)/|ψ″(g)|)log(1/τ) + O(1). *Proof:* near g, ψ′(x) = ψ″(g)(x − g)(1 + O(x − g)),
   and ∫_{|x−g|<δ}dx/√(ψ″(g)²(x − g)² + τ²) = (2/|ψ″(g)|)asinh(|ψ″(g)|δ/τ) = (2/|ψ″(g)|)log(1/τ) + O_δ(1); the
   (1 + O(x−g)) factor and p(x) − p(g) change the coefficient by O(δ); off the δ-neighbourhoods the integral is O_δ(1)
   by the tail hypothesis; let δ → 0 after dividing by log(1/τ). ∎ Also E[1/(ψ′(h₁)² + τ²)] ≤ C/τ.
5. *Concentration of H_n.* Fix c₁ ≠ 0, t > 0, c₂ = t/√n. Given S, the summands are iid; conditionally on h₂, h₁ is
   Gaussian with density converging uniformly to φ. By step 4 with τ = tψ′(h₂)/(|c₁|√n),
   E[H_n | S]/log n → E|R|E[ψ′(Z)²]Σ_gφ(g)/|ψ″(g)|·(1/|c₁|) =: K/|c₁| (the log(1/τ) = ½log n + O(1 + |log|ψ′(h₂)||)
   and 2·½ = 1); Var(H_n | S) ≤ (1/n)E[R²ψ′(h₂)⁴/(c₁²ψ′(h₁)² + c₂²ψ′(h₂)²)] ≤ C(1/n)√n, so H_n/log n → K/|c₁|.
   H_n is nonincreasing in |c₁| and in |c₂|, so on {|χ₁ + 1| ≤ δ, 1/M ≤ |ζ_n| ≤ M} (note χ₂ = f₂⁽⁰⁾ = ζ_n/√n),
   H_n(1 + δ, M/√n) ≤ H_n(χ₁, χ₂) ≤ H_n(1 − δ, 1/(M√n)); both bounds divided by log n converge to
   K/(1 ± δ). Since χ₁ → −1 and ζ_n ⇒ N(0, Eψ(Z)²) (given S, iid centred rows; E[R] = 0), letting n → ∞, then
   δ → 0, M → ∞: (√n/log n)M_n = −η√(2/π)ζ_nH_n/log n = −κζ_n + o_P(1) (η√(2/π)K = κ).
6. *Remainders.* ζ_n/log n → 0. E₂: y² ≤ 2η²Φ(θ)² + O_P(log n/n) and Φ(θ_i)² = (2/π)B_i²/(A_i² + B_i²) ≤
   (2/π)min(1, c₂²ψ′(h₂)²/(c₁²ψ′(h₁)²)) under the same sandwich; E min(1, τ²/ψ′(h₁)²) ≤ P(|ψ′(h₁)| ≤ τ) +
   τ²E[ψ′(h₁)^{−2}; |ψ′(h₁)| > τ] = O(τ), so E₂ = O_P(n^{−½}). ∎

*Numerics* (`ce1_log.py`, seed 20261210: the exact-law reduction of step 1, which samples the rows' exact conditional
law given S, not an executed n×n network): regression slope of √nf₂⁽¹⁾ on ζ_n, against 1 − (slope of the population
formula of step 3):

| n | 10³ | 10⁴ | 10⁵ | 10⁶ |
|---|---|---|---|---|
| measured (se) | −0.401 (0.031) | −0.858 (0.031) | −1.346 (0.041) | −1.880 (0.088) |
| population formula | −0.401 | −0.847 | −1.296 | −1.761 |

Decrease per decade 0.457 / 0.488 / 0.53 (± 0.09), against κ ln 10 = 0.4500. sd of √nf₂⁽¹⁾ grows (0.44 → 0.98). The
referee's explicitly executed n×n network (full W and sign(G), `scripts/ref_t4b/ref_ce1_full.py`) gives slope −0.439
(0.029) at n = 1000 (exact law −0.401 (0.031)) and −0.526 (0.031) at n = 2000 (population −0.536).

*Mechanism.* The partner-averaged row map F(ρ) = −η sign(R)Φ(arg ρ) is 0-homogeneous in ρ = (A, B) ∈ ℝ², with
|∇F| ≍ 1/|ρ|. The limit ρ̊ = (χ̊₁ψ′(h₁), 0) lies on a line and vanishes with bounded density (P(|ρ̊| ≤ t) ≍ t), while
the CLT-scale perturbation B is orthogonal to that line: E min(1, n^{−½}/|ρ̊|) ≍ n^{−½}log n. This is (I) failing.

*Consequence for R2-B §4.5.* That section (OPEN, so not a given) says one Outer level with a smooth continuation
"reduces to a Hoeffding projection … standard". CE1 is such a program and its rate fails: the projection's remainder
is not o(n^{−½}) without a crossing premise. CE1 refutes that remark; no given is broken.

### 5.2 Atom and power variants

**CE1-relu — PROVED.** Same program with ψ = relu. Rows with h₁ < 0 have A_i = 0 exactly; if also h₂ < 0, G_{i·} ≡ 0
and y_i = 0; if h₂ > 0, y_i = −η sign(R_iχ₂)Φ_n(π/2) = −η sign(R_iχ₂)P_n|s₂|. Rows with h₁ > 0 have
|θ_i| = O_P(n^{−½}) and y_i = O_P(n^{−½}) uniformly (Φ(θ) = √(2/π)sin θ plus step 2). Hence f₂⁽¹⁾ → L(sign ζ_n) in the
sense f₂⁽¹⁾ − L(sign χ₂) → 0 in probability, with
L(σ) = P(h₁ < 0)·E|R|·½Σ_{ε=±1}εE[relu(Z − σaε) − Z; Z > 0] = −σ(E[min(Z, a); Z > 0] + a/2)/(2√(2π)),
a = η√(2/π), Z = h₂. At η = 1: L(±1) = ∓0.1351.
So the zero-limit scalar has an O(1) two-point limit (½/½, H_sym). Measured (`ce1_relu.py`): ∓0.1338 at n = 10⁵
(sd 0.0018), P(χ₂ > 0) = 0.51. NA₀(ii) fails here (rows with A = {2}, χ̊₂ = 0), so the engine's existing guard
already excludes it; CE1 is the case NA₀ does **not** exclude.

**CE1-power — shown, not claimed.** If ψ′ has zeros of order m ≥ 2 (ψ(x) = x − sin x: ψ′ = 1 − cos x, m = 2), step 4
becomes E[1/√(ψ′(h₁)² + τ²)] ≍ τ^{1/m − 1}, so M_n ≍ n^{−1/(2m)}·sign(ζ)|ζ|^{1/m}: an upper bound O_P(n^{−1/(2m)}) and a
non-Gaussian limit form −C sign(ζ)|ζ|^{1/m}. For m ≥ 2 the boundary layer {|ψ′(h₁)| ≲ τ} (where y = O(1)) contributes
at the same order, so C is an explicit but nonlinear integral; its linearised value is a = 0.2659 for the mean of
−√nf₂⁽¹⁾sign ζ_n divided by n^{1/4} (`power_const.py`), and the executed network (`ce1_power.py`) gives successive
differences of that mean equal to a·Δn^{1/4} with a = 0.274, 0.274, 0.31 (± 0.04). C ≠ 0 is numerical only.

### 5.3 CE2: Adam with β₁ > 0 on a mixed history — PROVED

*Scope.* CE2 is a row-map lemma: a read of an abstract program in 𝒫 (Adam on a vector with history (n^{−½}ζ_na_i, b_i),
(a, w) ⊥ b assumed), not a hidden-matrix network run. In a real run the step-1 Adam step on a CLT-scale gradient at
ε = 0 is sign(g₁), an O(1) move that generally makes b depend on a. So the Adam-vs-sign/Lion gap is proved at the level
of row maps (the kernel class), which is the level the premise (X2) is about.

A bias-corrected two-entry history (g₁, g₂) with g₁ at CLT scale and g₂ at training scale, read row by row:
T_n(u) := P_n[Q₀(n^{−½}ua, b)w], Q₀(g₁, g₂) = (a₁g₁ + a₂g₂)/√(b₁g₁² + b₂g₂²), a₁ = β₁/(1+β₁), a₂ = 1/(1+β₁),
b₁ = β₂/(1+β₂), b₂ = 1/(1+β₂). Rows (a_i, w_i, b_i) iid, (a, w) ⊥ b ~ N(0,1), E(a⁴ + w⁴) < ∞.

**Claim.** With q(s) := Q₀(s, 1) and q′(0) = a₁/√b₂ = β₁√(1+β₂)/(1+β₁):
sup_{|u|≤M}|(√n/log n)(T_n(u) − T_n(0)) − q′(0)φ(0)E[aw]u| → 0 in probability. Hence for any tight ζ_n (a CLT-scale
scalar of the same rows), (√n/log n)(T_n(ζ_n) − T̊) − q′(0)φ(0)E[aw]ζ_n → 0, T̊ = E[Q₀(0, b)w].

*Proof.* By oddness and 0-homogeneity Q₀(εa, b) = sign(b)q(εa/b), Q₀(0, b) = sign(b)q(0). With
d(x) := E_b[sign(b)(q(x/b) − q(0))], E[T_n(u) − T_n(0)] = E[w d(εa)], ε = u/√n. d is odd; for x > 0,
d(x) = ∫₀^∞(q(x/b) − q(−x/b))φ(b)db = x∫₀^∞ r(s)φ(x/s)s^{−2}ds with r(s) = q(s) − q(−s) = 2q′(0)s + O(s³), r bounded.
The part s > 1 is O(1)·x; on s ≤ 1, ∫₀¹(r(s) − 2q′(0)s)s^{−2}φ(x/s)ds = O(1) and ∫₀¹φ(x/s)s^{−1}ds = ∫_x^∞φ(v)v^{−1}dv =
φ(0)log(1/x) + O(1). So d(x) = 2q′(0)φ(0)x log(1/|x|) + O(|x|) for |x| ≤ 1 (d is bounded beyond,
which the moments of a absorb), and E[w d(εa)] = 2q′(0)φ(0)E[aw]ε log(1/ε) + O(ε)
(moments of a, w; E|aw log|a|| < ∞). With log(1/ε) = ½log n + O(1) this is the claimed mean. Variance:
|q(εa/b) − q(0)| ≤ C min(1, ε|a|/|b|), so Var(T_n(u) − T_n(0)) ≤ (C/n)E[w²min(1, ε|a|/|b|)²] = O(ε/n).
Equicontinuity: sup_{|u−u′|≤δ}|T_n(u) − T_n(u′)| ≤ V_n(δ) := P_n[|w|C min(1, δn^{−½}|a|/|b|)] (Prop 3.2.4 bound,
monotone in |u − u′|), with E V_n(δ) ≤ C′δn^{−½}(log n + log(1/δ)). A grid on [−M, M] finishes. ∎

*Numerics* (`adam_mixed.py`, nested quadrature, β = (0.9, 0.999), w = a): D(ε) := E[(Q₀(εa, b) − Q₀(0, b))a]/ε
increases by 0.5344 per unit of log(1/ε) for ε = 10⁻² … 10⁻⁷, against 2q′(0)φ(0) = 0.5344. RMSProp (β₁ = 0): D ≡ 0
(q even). Lion at β = (0.9, 0.99) (the script's setting; sign(β₁(1−β₂)εa + (1−β₁)b)): D = 0.0718 constant
(= 2φ(0)β₁(1−β₂)/(1−β₁); 0.00718 at β₂ = 0.999): a jump with a bounded
crossing density costs nothing; a continuous point singularity crossed in codimension 1 costs a log.

*Where it arises.* Any Adam (β₁ > 0) history whose first entries are CLT-scale (zero-limit gradient: H_sym gates, W_Q /
W_K under H_unif, a target at the limit output) and whose later entry is training scale but crosses 0 with a density
in the row (or pair) variable; and no common factor makes it factorise. Example of the shape: a zero-init bias c trained
by Adam behind SiLU, B = 1, target at the limit output: g₁ = χ₀R_iψ′(h_i) (CLT), g₂ = χ₁R_iψ′(h_i + c_{1,i})
(training scale, with a simple zero), R_i a common factor. Whether E[aw | b = 0] ≠ 0 in that instance was not computed
(not claimed).

**ε regimes.** At fixed relative ε̃ > 0 the log disappears (Thm B). For ε_n/s_n = τ_n → 0 the same computation cuts the
log at max(τ_n, n^{−½}): the drift is of order n^{−½}log(1/max(τ_n, n^{−½})) (sketch, not claimed). So the regime
boundary for the CLT-size reading is ε̃ fixed, not the CLT-scale boundary √nε_n/s_n of §2.2.

### 5.4 What the failures do to exponents

In the configurations analysed (CE1, CE2 at the row-map level, Prop 4.4(a)) the failure is a factor log n, which leaves
lim log|S|/log n = −½: the engine's **width exponent** for an unaligned sum is still correct there; only the CLT-size
*constant* bound fails. The exponent changes in CE1-relu (O(1); excluded by NA₀(ii)) and in the row-wise Prop 4.4(b)
(error n^{−1/6}). *Conjectural (not claimed):* a zero of order m ≥ 2 of a backward multiplier gives n^{−1/(2m)} (CE1-power,
shown, not claimed), and products of k independent simple zeros (e.g. a SwiGLU backward multiplier b·silu′(a)) give
log^k n. Outside Thm B / C's ε range the failure is polynomial: in the H_ε window σ_n ≪ ε_n ≪ s_n that Thm C leaves
uncovered (√nε_n/s_n → ∞, ε_n/s_n → 0), T5 (regime (c), Thm 2 / 2′) proves unaligned sums of order (s_n/ε_n)·(CLT size),
larger than CLT size by the polynomial factor s/ε. Whether log factors are the only failures with standard activations
in Thm C's range outside these configurations (in particular for nested discontinuities, §6) is OPEN.

## 6. Nested discontinuities (k ≥ 2 under H_ε, sign, Lion) — OPEN

**Obstruction.** At step k ≥ 2 the kernel Q₀((G_l)_{ij}) reads backward / forward rows that contain Outer outputs of
earlier steps. Their deviation from the population row is, for row i, a sum of
(a) a global part E(ω_i)·O_P(n^{−½}) (finitely many scalars);
(b) a local part L_i = (P_n − P)k(ω_i, ·) + V-process increments, with E[L_i² | ω_i] ≤ E(ω_i)²/n;
(c) singular-weight parts E(ω_i)min(1, r/|ρ̊_i|) from the point singularities of earlier partner-averaged maps
(the F of §5.1) and of Adam histories;
(d) O(1) changes on rows that crossed an earlier kink (a set of weighted measure O_P(n^{−½}) under (X1)).
Theorem C carries only the weighted L¹ norm of the sum, which is all a pseudo-Lipschitz continuation needs. A *new*
discontinuity with argument κ needs P(|κ̊_i| ≤ |Δκ_i|) = O(n^{−½}); from L¹ control alone Markov gives
P(|κ̊| ≤ t) + E|Δκ|/t = O(n^{−¼}). Each part separately is fine: (a), (d) by (X1) and the union bound, (b) by Chebyshev
given ω_i (E min(1, E²/(nκ̊²)) = O(n^{−½}) under (X1)), but (c) needs a joint crossing condition for κ̊ and the
singular weights upstream, and keeping (a)–(d) separate through the induction needs a conditional-on-ω_i version of
every step (a maximal inequality for the V-process increment given ω_i, and the conditional moments of Lemma R's
regression coefficients).

**Conjectured premise (not proved).** (X*): for every discontinuity read at a trained step, with W(ω) the product of
the singular weights 1/|ρ̊| of the point singularities on its upstream path, P[E^m min(1, rW/|κ̊|)] ≤ C r; plus (X1)
for every jump and (RS). Conjecture: (X*) ⇒ every scalar O_P(n^{−½}). (X*) holds when the singular arguments are
jointly transversal with small-ball exponents > 1 except for at most one codimension-1 factor per path.

## 7. Item 4: Theorem 2(i), Cor 5.2, Prop 6.3 for AdamW on matrices

**Prop 7.1 (Thm 2(i) at one Outer level) — PROVED.** Let b_n be a block of zero-limit scalars of the row-wise
pre-program, first generation, so ζ_n = √nb_n ⇒ ζ ~ N(0, Σ_ζ) centred, jointly with the pre-program (R2-B Thm 1/3).
Continuation: Outer outputs y_i(u) = P_nK_τ(ω_i, ·; ϑ_n, u) at τ = n^{−½} (the degenerate scalars replaced by u in
blown-up form, e.g. K_τ = Q₀(G(ω, ω′; ϑ, τu)/τ) by 0-homogeneity), read by Θ_n(u) = P_nψ(y(u), ω; ϑ_n), ψ continuous
with polynomial envelope. Assume |K_τ| ≤ E(ω)E(ω′) locally uniformly, joint Borel measurability, and **NA at the
graph**: for ζ-a.e. u, K is jointly continuous at (τ = 0, ϑ̊, u) for P⊗P-a.e. (ω, ω′). Then
(Θ_n(ζ_n), ζ_n) ⇒ (F(ζ), ζ), F(u) = Pψ(PK₀(ω, ·; ϑ̊, u), ω; ϑ̊).
*Proof.* R2-B's Lemma UP with pair envelopes. For a ball B_r around (0, ϑ̊, u₀), let U_r, L_r be the sup of the
u.s.c. and the inf of the l.s.c. envelope of K over B_r: Borel, dominated by EE′, and U_r − L_r ↓ 0 P⊗P-a.e. as r ↓ 0
at an NA point; by Fubini and monotonicity PU_r(ω, ·) − PL_r(ω, ·) ↓ 0 for P-a.e. ω. For n large and every u with
|u − u₀| ≤ r, P_nL_r(ω_i, ·) ≤ y_i(u) ≤ P_nU_r(ω_i, ·) simultaneously in i, and
P_n[E^m|P_nU_r(ω_i, ·) − PU_r(ω_i, ·)|] → 0 in probability (Thm B step 4(b)); likewise L_r. So
sup_{|u−u₀|≤r}|Θ_n(u) − F(u₀)| is at most P_n of the oscillation of ψ(·, ω_i; ·) over
[PL_r(ω_i, ·) − δ_i, PU_r(ω_i, ·) + δ_i] × B(ϑ̊, r), plus o_P(1), with P_n[E^mδ] → 0; by continuity of ψ, the
envelope and dominated convergence this is ≤ ε for r small, w.p. → 1. Steps 5–6 of R2-B Thm 2 (compact cover of the NA
points, portmanteau) are unchanged. ∎

Beyond one Outer level: a continuation with further Outer levels after the read needs uniform-in-u convergence through
nested V-statistics (AEC or a functional Lemma UP), and a degenerate scalar born after an Outer level needs the joint
centred limit of ζ_n (T4 item 1). Thm B / C give only tightness of ζ_n: subsequential in-law limits F(ζ) exist where NA
holds, but the law of ζ is not identified. **OPEN.**

**Cor 5.2 (½-law).** (a) **PROVED** in Prop 7.1's scope (ζ centred Gaussian with σ² > 0). (b) **PROVED, every AdamW
program at every k, for each scalar where the symmetry holds:** if a law-preserving involution τ of the init (e.g. R ↦
−R under H_sym, a C2 character) has b_n∘τ = −b_n at every n, then P(b_n > 0) = P(b_n < 0), so P(b_n > 0) = ½(1 − P(b_n =
0)) exactly and P(sign b_n = +1) → ½ iff P(b_n = 0) → 0 (for b_n = (1/n)⟨R, v⟩ with v R-free and Gaussian R, P(b_n = 0)
= P(v = 0)). No CLT is used. The oddness is a hypothesis per scalar, not automatic in training (with fixed nonzero
targets ℓ(−f, y) ≠ ℓ(f, y)). (c) Without symmetry, for b_n born after an Outer level: **OPEN**; tightness does not
exclude a bias of order n^{−½}, which moves p away from ½ (as n-dependent constants do, R2-B Prop 2.3).

**Prop 6.3 (mixed Adam).** (a) The in-law limit — pairs with a nonzero training-scale part forget the
CLT-scale entries, pairs in R₀ = {G̊ = 0} read the germ Q₀((∇_ϑG_l·ζ)_l) — is Prop 7.1 with
K_τ = Q₀(G(·; ϑ̊ + τu)/τ) on R₀ (C¹ row functions make G(·; ϑ̊ + τu)/τ → ∇G·u locally uniformly), under NA:
P⊗P(R₀ ∩ {∇G·u = 0}) = 0 for a.e. u. Prop 7.1 needs the history's rows to be row-wise. A mixed history needs a
training-scale entry at a trained point θ₁, whose backward rows read ψ′(W₁x), and W₁x contains this matrix's own step-1
Outer output unless that update is row-wise. So: **PROVED** when every earlier update entering the history's rows is
row-wise (factorising B = 1 / rank-one patterns, damped steps √nε_n/s_n → ∞, matrices in 𝒫); **OPEN** otherwise (e.g.
under H_ε at the CLT scale the step-1 update of a hidden matrix is sign(G₁), non-factorising for B ≥ 2: the nested
case of §6).
(b) Its fluctuation is **not** CLT-size in general: the forgetting is non-uniform near ∂R₀ (pairs whose training-scale
part is small), which produces n^{−½}log n, proved at the row-map level by CE2 (Adam β₁ > 0 histories); CE1 is the
step-1 analogue (a single-entry history). The rate holds under (K-a′) / (X2).

## 8. What the engine can decide

**Computes from (graph, optimizer, init law, data law).**
1. Per tensor: is the optimizer kernel pseudo-Lipschitz? Yes for SGD ± mom ± wd, Muon at τ̊ > 0, and Adam / AdamW with
   ε fixed relative to the gradient it is added to (ε̃ > 0: the engine's own convention of sizing ε at the trained
   gradient). No for sign, Lion, Adam under H_ε (ε = 0 or ε_n/s_n → 0).
2. Per activation: derivative pseudo-Lipschitz (SiLU, GELU, tanh, SwiGLU) or kinked (relu, leaky relu, abs); order of the
   zeros of each backward multiplier.
3. If 1 and 2 are all "yes": read every unaligned sum at CLT size (Thm B). Assumptions to state: Gaussian init, (RS) at
   every MatMul (checkable on limit Grams). (RS) fails when a tensor's update is damped (CLT-scale init gradient at
   fixed ε̃) and no undamped update upstream moves the later MatMul input; the repair (Remark (iii)) is a sketch, so
   there the CLT-size reading is an assumption.
4. Discontinuities only at step 1 (or factorising histories), at ε = 0 or ε_n/s_n = O(n^{−½−γ}): Thm C with Prop 4.2.
   Compute every χ̊_u entering each hidden matrix. All χ̊_u ≠ 0 with B ≥ 2: CLT size for matrices whose columns are
   Gaussian or tanh / sigmoid of Gaussian pre-activations (Lemma 4.3); for SiLU / GELU hidden-to-hidden columns,
   "CLT size assumed" (OPEN, §4). A χ̊_u = 0 in a non-factorising pattern (B·T ≥ 2): report CLT size × log n for simple
   zeros (CE1; width exponent unchanged) and O(1) in law when NA₀(ii) fails (relu). Higher-order zeros (n^{−1/(2m)})
   and products of simple zeros (log^k) are conjectural (§5.4): report "rate undetermined". H_ε with a slower
   ε_n/s_n → 0: not covered; in regime (c) of T5 sums exceed CLT size by s/ε, so CLT size is not an upper bound there.
5. Adam with β₁ > 0: a history with CLT-scale entries followed by a training-scale entry that crosses 0 with a density
   (zero-limit init gradient: H_sym gates, W_Q / W_K under H_unif, targets at the limit output) and no exact common factor:
   report × log n (CE2, row-map level) unless (X2) holds (two training-scale entries with independent innovations).
   sign / Lion / RMSProp do not carry this log.

**Must state as an assumption.** (RS), in particular after damped-only upstream steps; Gaussian matrices; (Col′) for
SiLU / GELU hidden-to-hidden columns at B ≥ 2; for nested discontinuities at k ≥ 2 under H_ε / sign / Lion,
the rate premise (X*) (OPEN), or report "CLT size assumed".

**Undetermined.** Necessity of (RS); the nested rate; the rate for higher-order zeros and products of zeros; the
H_ε window between ε_n/s_n = O(n^{−½−γ}) and fixed ε̃.

## 9. Lean 4 + Mathlib

Cleanly formalisable as stated, in this order:
1. **Lemma Z₁**: Markov (`MeasureTheory.mul_meas_ge_le_integral_of_nonneg`), Chebyshev
   (`ProbabilityTheory.meas_ge_le_variance_div_sq`), variance of iid sums (`IndepFun.variance_sum`), an O_P predicate.
2. **Prop 3.2 / Lemma 3.3**: union bounds and the Gaussian density bound; no smoothness.
3. **Thm B per-instruction lemmas** (weighted L¹ step for Nonlin, Moment, Outer; conditional variance of a V-statistic
   row). The law part of Thm A is `GenX.resampleGen_law`, for programs whose inputs are functions of the answers;
   missing, as in R2-B, is the identification of its resampled form with Lemma R's regression rows.
4. **Thm C** from 1–3; **Prop 4.2** (elementary given (Col′)); **Lemma 4.3** (one-variable change of variables).
5. **CE2**: d(x) = 2q′(0)φ(0)x log(1/x) + O(x) (one-variable analysis) and the O(ε/n) variance; the cleanest
   counterexample to formalise. CE1 additionally needs DKW (not in Mathlib) and the asinh asymptotic.

## 10. Next

1. The nested rate (§6): carry the four-part decomposition through Thm B's induction with conditional moments; prove or
   refute (X*).
2. Whether (RS) is necessary for the rate, and the damped-step repair (Remark (iii)).
3. (Col′) for SiLU / GELU hidden-to-hidden columns at B ≥ 2 (the referee's Monte Carlo suggests it holds).
4. CE2 in a fully specified network (the bias example of §5.3, or W_Q under H_unif with ≥ 3 positions), with the
   coefficient computed.
5. With T4 item 1: centring after an Outer level, which settles Cor 5.2(c).

## Summary (10 lines)

1. Thm A PROVED (= T4a Lemma R⁺): AdamW-trained programs are exactly mean-field systems Φ(P_n) of iid rows; Lean law part only for answer-driven inputs.
2. Thm B PROVED: pseudo-Lipschitz maps + (RS) at every MatMul ⇒ every scalar O_P(n^{−½}), vectors in weighted L¹ and L²; AdamW at fixed ε̃ > 0 with SiLU / GELU / SwiGLU / RMSNorm / attention, any k, B. It is the rate under weaker smoothness; T4a Thm A is the CLT. (RS) after damped-only upstream steps is an assumption (repair a sketch).
3. Lemma Z₁ PROVED: rate in the row-wise class under (BL₁), no (D); composes through nested kinks; (BL₁) cannot be dropped but is not necessary. Ex 3.4: tight but non-Gaussian, so rate ≠ CLT.
4. Thm C PROVED: one discontinuous Outer level (step 1 of sign / Adam at ε = 0 or ε_n/s_n = O(n^{−½−γ}) / Lion, every hidden matrix at once via kernels S·v) then any pseudo-Lipschitz program, under (K-a′); covers SiLU backward rows where T4a's (OBL) fails.
5. Prop 4.2 / Lemma 4.3 PROVED: (K-a′) from factorisation or (Col′); (Col) holds for Gaussian and tanh / sigmoid columns, fails for SiLU / GELU hidden-to-hidden columns at B ≥ 2, where (Col′) is OPEN.
6. CE1 PROVED: B = 2, SiLU, one target at the limit output, step 1 of sign = Adam = Lion: (√n/log n)f₂⁽¹⁾ ⇒ N(0, κ²Eψ²), κ = 0.1954; exact-law MC to 10⁶ and the referee's full network agree; refutes R2-B §4.5's remark (OPEN section).
7. CE1-relu PROVED (O(1) two-point, NA₀(ii) fails); CE1-power (n^{−1/(2m)}, non-Gaussian) shown, not claimed; log^k and higher-order-zero exponents conjectural.
8. CE2 PROVED as a row-map lemma: Adam β₁ > 0 on a CLT-then-training-scale history costs a log (0.5344 at (0.9, 0.999)); RMSProp (parity) and Lion / sign do not.
9. Item 2: sufficient premises and necessity of a premise PROVED; Adam-vs-sign/Lion gap PROVED at the row-map level; weakest premise OPEN. Item 4: Thm 2(i), ½-law at one Outer level PROVED; ½-law by symmetry at every k where the scalar is odd PROVED; Prop 6.3(a) PROVED for row-wise history rows only.
10. OPEN: nested discontinuities at k ≥ 2 (obstruction and premise (X*) in §6), Prop 6.3 with non-row-wise histories, the H_ε window beyond O(n^{−½−γ}), (Col′) for SiLU / GELU.
