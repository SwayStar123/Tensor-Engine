# P452 T4b — the CLT-size rate for AdamW on hidden matrices (T4 items 2, 3, 4)

Scripts: `results/pro_answers/P452/scripts/t4b/` (seeds in the files). Givens are cited by their §3 names. All limits
are n → ∞ at fixed constants (t, η̂, β₁, β₂, ε̃, λ, B, k), in probability unless stated; "O_P" is tightness in n.

## 0. Verdicts

| # | Statement | Verdict |
|---|---|---|
| A | **Empirical-measure representation.** Every program with Gaussian W₀'s and Outer instructions (Adam / sign / Lion / AdamW on hidden matrices, any k, B, positions) has, at each n, the law of a *mean-field system*: rows x_i = X(ω_i; P_n), scalars Φ(P_n), ω_i iid, P_n their empirical measure; the TP limit is Φ(P) | **PROVED** (§1) |
| B | **Rate, pseudo-Lipschitz class.** If every Nonlin / Moment / Outer kernel is pseudo-Lipschitz (scalar maps locally Lipschitz) and (RS) holds, every scalar satisfies Θ_n − Θ̊ = O_P(n^{−½}) and every vector P_n[E^m\|x − x̊\|] = O_P(n^{−½}). Covers **AdamW at fixed relative ε̃ > 0** on every hidden matrix, Adam on vectors / scalars at ε̃ > 0, SiLU / GELU / SwiGLU, RMSNorm (positive energy), attention over fixed positions, any k, B. No Tier-1, (MB), NA or (D) needed | **PROVED** (§2) |
| Z₁ | **Rate in the row-wise class under (BL₁)** (L¹ bracketing modulus of exponent 1; no differentiability): ϑ_n − ϑ̊ = O_P(n^{−½}). (BL₁) composes through *nested* jumps (unlike (D)); holds for every kink argument carrying a fresh innovation; Adam row maps need (X2): E[E^m/\|g̊′\|] < ∞ | **PROVED** (§3) |
| D-gap | Rate without Gaussianity: a program in 𝒫 (leaky relu then sign) whose zero-limit scalar is O_P(n^{−½}) with a non-Gaussian (kinked) √n-limit. The engine's need is strictly weaker than the CLT | **PROVED** (§3, Ex 3.4) |
| C | **One discontinuous Outer level.** Step-1 updates of sign / Adam / Lion on all hidden matrices (any B), or any Outer level reading row-wise inputs, followed by any pseudo-Lipschitz program: every scalar O_P(n^{−½}) under the pair crossing premise (K-a′). Checkable criterion (Prop 4.2): exact factorisation, or E[E^m/\|ρ̊′\|] < ∞ for the limit row-coefficient vector, both with bounded directional column densities | **PROVED** (§4) |
| 2 | Weakest premise / does Adam with β₂ > 0 need one | A premise is **necessary** for sign, Lion and Adam alike (CE1, step 1, where Adam = sign). Adam with β₁ > 0 needs a **stronger** premise than sign / Lion on mixed histories: its continuous point singularity at the zero history, approached across a codimension-1 set, costs a log where sign / Lion jumps cost nothing (CE2). Premise = (BL₁) for row maps, (K-a′) at pair level; Adam's form is (X2). At fixed ε̃ > 0 no premise is needed (Thm B) |  **PROVED** (§3–§5) |
| 2-nested | Discontinuous kernels (H_ε, sign, Lion) at steps k ≥ 2, whose kink arguments read earlier Outer outputs | **OPEN**: precise obstruction and a conjectured premise in §6 |
| 3 | **CE1**: two-sample net, hidden W, frozen inputs and readout, SiLU, one target at the limit output (χ̊₂ = 0); one step of sign = Adam (any β, ε = 0) = Lion. Then (√n/log n)f₂⁽¹⁾ + κζ_n → 0, ζ_n = √n f₂⁽⁰⁾ ⇒ N(0, Eψ(Z)²), κ = (2η/π)E[ψ′(Z)²]Σ_{ψ′(g)=0}φ(g)/\|ψ″(g)\| (= 0.195425 for SiLU, η = 1): rate √n/log n, Gaussian; √n f₂⁽¹⁾ is not tight | **PROVED** (§5.1); Monte Carlo of the executed network to n = 10⁶ agrees |
| 3′ | Same net, relu: f₂⁽¹⁾ ⇒ ±0.1351 (½ each): O(1), the atom case (NA₀(ii) fails) | **PROVED** (§5.2) |
| 3″ | Same net, ψ′ with double zeros (ψ = x − sin x): order n^{−¼}, limit −C sign ζ\|ζ\|^{½}, non-Gaussian | upper bound and limit form shown; C ≠ 0 numerical only (§5.2) — **not claimed as PROVED** |
| 3‴ | **CE2 (Adam-specific)**: a row read of a two-entry history (CLT-scale entry n^{−½}ua, training-scale entry b, b with a density at 0): (√n/log n)(T_n(ζ_n) − T̊) − q′(0)p_b(0)E[aw]ζ_n → 0, q′(0) = β₁√(1+β₂)/(1+β₁); zero for RMSProp (β₁ = 0) by parity, and Lion / sign keep √n | **PROVED** (§5.3) |
| 4 | Thm 2(i) | Extends (**PROVED**) to first-generation degenerate scalars of the row-wise pre-program read by one Outer level, downstream Moments; nested Outer continuations and degenerate scalars born after an Outer level **OPEN** (§7) |
| 4 | Cor 5.2 (½-law) | Same scope **PROVED**; symmetry version (odd under a law-preserving involution) **PROVED** for every AdamW program at every k; without symmetry after an Outer level **OPEN** (needs the centring of item 1) |
| 4 | Prop 6.3 (mixed Adam) | In-law limit at one Outer level **PROVED**; but its fluctuation is **not** CLT-size in general: the boundary layer between forgetting and non-forgetting entries gives n^{−½}log n (CE1, CE2) unless (K-a′) / (X2) holds |

**Engine consequence (headline).** The engine sizes ε at the trained gradient, i.e. ε_n/s_n = ε̃ fixed > 0: then
every AdamW-trained program with smooth activations is in Thm B's class, and reading unaligned sums at CLT size is
sound (given (RS)). Under H_ε (ε̃ → 0), sign or Lion it is sound at the first step under Prop 4.2's premise; it fails
in the configurations of §5 (a zero-limit loss factor or history entry inside a non-factorising pattern: by log n with
standard activations, so the width exponent survives), which the engine can detect from the graph; nested
discontinuities at k ≥ 2 stay an assumption.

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
between two uses is that the next query is measurable with respect to 𝔉 (everything computed so far), and its
conclusion is the conditional law of the answer given 𝔉. An Outer output is a measurable function of earlier vectors
and scalars, so it is 𝔉-measurable and the induction runs unchanged. (In Lean: `GenX.resampleGen_law` already takes an
arbitrary measurable input map of the answer array, so the law part is formalised.) The mean-field form follows by
induction over instructions: MatMul rows are bilinear in earlier rows, e_i and Moments; an Outer output is
y_i = ∫K(x_i, X(ω′; P_n); θ)P_n(dω′); Moments are ∫ dP_n. The population recursion (P_n → P) is the TP limit: it is
the Master Theorem's recursion of T1a / R2-A for 𝒦 kernels (β̊ = P[Ůe] = 0), and the LLN below (Thm B / C) shows the
system converges to it, so the two limits coincide where both exist. ∎

The difference from the row-wise class: X depends on P_n, not on finitely many scalars. That is §3.4's obstruction
("an n-dependent random function F_n"). For the *rate*, it is harmless when maps are pseudo-Lipschitz (§2); it bites
only at discontinuities (§4–§6).

## 2. Theorem B (rate in the pseudo-Lipschitz class) — PROVED

**Definitions.** f(z; θ) is *pseudo-Lipschitz of order p near θ̊* if |f(z; θ) − f(z′; θ′)| ≤
C(1 + |z| + |z′|)^p(|z − z′| + |θ − θ′|) for θ, θ′ in a ball B(θ̊, r₀). For an Outer kernel z = (a, b).
E(ω) ≥ 1 denotes a polynomial envelope (all moments under P); different occurrences may differ.

**Theorem B.** Hypotheses:
- (G) Gaussian W₀'s, initial rows iid with all moments — *needed by the method* (Lemma R).
- (RS) as in §2.4 — *needed by the method*; necessity OPEN (as in R2-B).
- (PL) every Nonlin, Moment and Outer kernel pseudo-Lipschitz near θ̊; every Scalar map locally Lipschitz at θ̊ —
  *necessary* in the sense that dropping it without a substitute fails (CE1: sign kernel; CE2: Adam at ε = 0).
- (C) n-independent constants, or constants c_n with c_n − c̊ = O(n^{−½}) — *for convenience*; slower c_n give the
  same rate around Θ̊(c_n) (Prop 2.3 of R2-B).

Conclusion: for every scalar, Θ_n − Θ̊ = O_P(n^{−½}); for every vector x and every m ≥ 0,
P_n[E^m|x − x̊|] = O_P(n^{−½}) and P_n[|x − x̊|²] = O_P(1/n), where x̊_i := X̊(ω_i) (the population row at the same ω_i).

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
T_n = O_P(1); for scalars |θ_n − θ̊| = O_P(n^{−½}). (b) is immediate by induction since every map has polynomial growth.
Below, all statements are on the event {θ_n ∈ B(θ̊, r₀), T_n ≤ M}, of probability ≥ 1 − δ for M large.
1. *Nonlin* z = φ(x; θ): |Δz_i| ≤ C(MT E_i)^p(|Δx_i| + |θ_n − θ̊|), so P_n[E^m|Δz|] ≤
   C′(P_n[E^{m+p}|Δx|] + |θ_n − θ̊|P_n[E^{m+p}]) = O_P(n^{−½}).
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
   The same bound with E[b_i²] gives P_n|Δy|² = O_P(1/n) when P_n|Δx|² = O_P(1/n), by Cauchy–Schwarz on a_i.
5. *Fresh coordinates* e_i are their own reference.
Each instruction preserves 𝓗; a finite program ends with every scalar within O_P(n^{−½}) of the population recursion,
which is Θ̊. ∎

*Remarks.* (i) This is the synchronous coupling of mean-field particle systems (R2-F Thm 1.1), carried through n×n
Gaussian matrices by Lemma R; the n×n quantitative Master Theorem R2-F calls OPEN is the version without (RS) and with
explicit C^k constants, which this does not give. (ii) A by-product: the LLN for AdamW-ε̃ programs with polynomial
growth under (RS) alone. (iii) (RS) after *damped* steps: a CLT-scale gradient under fixed ε̃ moves its tensor by
O(n^{−½}), so a later MatMul input is x + O(n^{−½})·D and s̊² = 0 (as for SGD with χ̊ = 0). Since
Q_ε̃(εg) = ε·g̃(ε, g) with g̃(ε, g) := Σa_lg_l/(ε(Σb_lg_l²)^{½} + ε̃) Lipschitz in ε, R2-B Remark 1.1's rewrite
(query W on x and on D separately) applies; (RS) is then the nonsingularity of the limit Gram of (x, D̊).

## 3. The rate in the row-wise class: Lemma Z₁ and the premise (BL₁)

**Lemma Z₁ — PROVED.** Row system of R2-B Lemma Z: ω_i iid ~ P, ϑ_{n,k} = P_nh_k(·; ϑ_{n,<k}) (Moment) or
S_k(ϑ_{n,<k}) (Scalar), limits ϑ̊ by the same recursion with P. Assume, for each Moment k:
- (Z1₁) P h_k(·; ϑ̊)² < ∞;
- **(BL₁)** H_{k,r}(ω) := sup_{|ϑ−ϑ̊_{<k}|≤r}|h_k(ω; ϑ) − h_k(ω; ϑ̊)| is measurable and P H_{k,r} ≤ C r for r ≤ r₀;
- (S₁) each S_k Lipschitz near ϑ̊.

Then ϑ_n − ϑ̊ = O_P(n^{−½}).

*Proof.* Induction on k. Fix δ; by hypothesis there are M, n₀ with P(|ϑ_{n,<k} − ϑ̊_{<k}| ≤ Mn^{−½}) ≥ 1 − δ for
n ≥ n₀. On that event, with r_n = Mn^{−½},
|ϑ_{n,k} − ϑ̊_k| ≤ |(P_n − P)h_k(ϑ̊)| + P_nH_{k,r_n} + PH_{k,r_n}, because
h_k(ϑ_n) − h_k(ϑ̊) is dominated by H_{k,r_n} and Ph_k(ϑ̊) = ϑ̊_k. The first term has variance ≤ Ph_k(ϑ̊)²/n; the second
has mean PH_{k,r_n} ≤ CMn^{−½}, so by Markov P(P_nH_{k,r_n} > Kn^{−½}) ≤ CM/K. Scalar steps use (S₁). ∎

Lemma Z₁ asks less than Lemma Z′: no Donsker property, no (D), and exponent 1 only in L¹. (BL₁) is
**necessary in the sense of Prop 4.4**: P(|Z₁Z₂| ≤ r) ≍ r log(1/r) gives rate √n/log n, P(|Z³| ≤ r) ≍ r^{1/3} gives
n^{1/6}, an atom gives O(1). Under (BL) + (D) Lemma Z′ also gives the rate, so the row-wise rate holds under
[(BL₁)] or [(BL) and (D)].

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
P[E^m sup_{|ϑ−ϑ̊|≤r}|x(·; ϑ) − x(·; ϑ̊)|] ≤ C_m r; then (ii) finitely many Outer instructions reading these rows,
y_i = P_nK(ω_i, ·; ϑ_n), K Borel with |K(ω, ω′; ϑ)| ≤ E(ω)E(ω′) on the ball, satisfying
- **(K-a′)** (pair (BL₁)) P⊗P[E(ω)^mE(ω′)^mH^K_r(ω, ω′)] ≤ C_m r and P[E^mH^K_r(ω, ω)] ≤ C_m, where
  H^K_r := sup_{|ϑ−ϑ̊|≤r}|K(·, ·; ϑ) − K(·, ·; ϑ̊)| (measurable);

then (iii) any continuation in Thm B's class (pseudo-Lipschitz Nonlin / Moment / Outer, MatMuls via Lemma R under (RS))
reading x, y, fresh coordinates and scalars. Then every scalar is within O_P(n^{−½}) of its TP limit.

*Scope.* Step 1 of sign, of bias-corrected Adam (any β₁, β₂, ε = 0; history length 1, so Q₀ = sign) and of Lion, on
every hidden matrix at once, any B and positions (all step-1 gradients are init quantities, hence row-wise), followed
by every statistic at θ₁ computed by pseudo-Lipschitz maps (SiLU / GELU / SwiGLU forward and backward, RMSNorm,
attention): all k = 2 cells. Factorising histories at any k reduce to the row-wise class (R2-B §4.5) and are covered by
Lemma Z₁. AdamW-ε̃ steps afterwards are allowed (Thm B kernels).

*Proof.* (i) On {|ϑ_n − ϑ̊| ≤ Mn^{−½}}, P_n[E^m|x − x̊|] ≤ P_n[E^mH^x_{Mn^{−½}}], of mean ≤ C_mMn^{−½}.
(ii) y_i − ẙ_i = (P_n − P)K̊(ω_i, ·) + P_n[K(ω_i, ·; ϑ_n) − K̊(ω_i, ·)] with ẙ_i = PK̊(ω_i, ·). The first term is
Thm B step 4(b). The second is ≤ P_nH^K_r(ω_i, ·), and E P_n[E^mP_nH^K_r(ω_i, ·)] ≤ (1 − 1/n)P⊗P[E^mH^K_r] +
(1/n)P[E^mH^K_r(ω, ω)] ≤ C(r + 1/n). With r = Mn^{−½} and Markov, P_n[E^m|y − ẙ|] = O_P(n^{−½}); the envelope
|y_i| ≤ E(ω_i)P_nE holds. (iii) These are hypothesis 𝓗 of Thm B's proof for the inputs of the continuation; its
induction never used more than 𝓗. ∎

**Prop 4.2 (checkable criterion for (K-a′) at step 1) — PROVED.** Let K(ω, ω′; ϑ) = sign(⟨ρ(ω; ϑ), σ(ω′; ϑ)⟩)·m(ω′; ϑ),
ρ, σ ∈ ℝ^B and m pseudo-Lipschitz in ϑ with envelopes (for training: ρ = (χ_ur_u(ω))_u loss factors times backward
rows, σ = (s_u(ω′))_u forward columns, m the read vector). Assume, after removing exact structural zeros,
- **(Col)** sup_{|u|=1}P[E(ω′)^m1{|⟨u, σ̊(ω′)⟩| ≤ tE(ω′)^q}] ≤ C t (bounded directional crossing densities of the
  columns; Lemma 3.3 gives it when σ̊ has a nondegenerate Gaussian innovation in every direction);

and either
- **(F)** factorisation: ρ(ω; ϑ) = λ(ω; ϑ)v(ϑ) for all ϑ in the ball, v Lipschitz with v̊ ≠ 0, and λ satisfies (X1); or
- **(I)** inverse moment: P[E^m/|ρ̊|] < ∞ for all m.

Common scalar factors (ρ = μρ′, e.g. a frozen readout entry R_i) are split off as in Prop 3.2.4. Then (K-a′) holds.
*Proof.* Over |ϑ − ϑ̊| ≤ r the sign can change only if |⟨ρ̊, σ̊⟩| ≤ CrE(ω)E(ω′). Under (I), with u = ρ̊/|ρ̊| this is
|⟨u, σ̊⟩| ≤ CrE(ω)E(ω′)/|ρ̊(ω)|; conditioning on ω and applying (Col) bounds the weighted pair probability by
C′rP[E^{m+1}/|ρ̊|]. Under (F) the sign is sign(λ)·sign⟨v(ϑ), σ(ϑ)⟩: (X1) for λ and (Col) for u = v̊/|v̊|. Off the
sign-change set, |ΔK| ≤ |Δm| ≤ CrE(ω′)^p. ∎

*Reading for networks at step 1.* (F) is B = 1 (or proportional rows). (I) holds when every loss factor entering the
matrix has χ̊_u ≠ 0, B ≥ 2, and the backward rows (after common factors) have a bounded joint density near 0 in at least
two coordinates (e.g. r_u = Rψ′(h_u) with (h_u)_u nondegenerate Gaussian and ψ′ with simple zeros). Relu rows with all
χ̊_u ≠ 0 also pass: ρ̊′ ∈ {χ̊_u1{h_u > 0}} has |ρ̊′| ≥ min|χ̊_u| unless it is an exact zero. **The criterion fails when
some χ̊_u = 0 (a zero-limit loss factor) and the remaining coordinates of ρ̊′ vanish on a codimension-1 set**: CE1.
For LM cross-entropy at uniform init logits, χ̊_u = 1/V − e_label has no zero entry, so step-1 cells pass (given the
backward rows' joint density).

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

*Numerics* (`ce1_log.py`, executed network in exact law, seed 20261210): regression slope of √nf₂⁽¹⁾ on ζ_n, against
1 − (slope of the population formula of step 3):

| n | 10³ | 10⁴ | 10⁵ | 10⁶ |
|---|---|---|---|---|
| measured (se) | −0.401 (0.031) | −0.858 (0.031) | −1.346 (0.041) | −1.880 (0.088) |
| population formula | −0.401 | −0.847 | −1.296 | −1.761 |

Decrease per decade 0.457 / 0.488 / 0.53 (± 0.09), against κ ln 10 = 0.4500. sd of √nf₂⁽¹⁾ grows (0.44 → 0.98).

*Mechanism.* The partner-averaged row map F(ρ) = −η sign(R)Φ(arg ρ) is 0-homogeneous in ρ = (A, B) ∈ ℝ², with
|∇F| ≍ 1/|ρ|. The limit ρ̊ = (χ̊₁ψ′(h₁), 0) lies on a line and vanishes with bounded density (P(|ρ̊| ≤ t) ≍ t), while
the CLT-scale perturbation B is orthogonal to that line: E min(1, n^{−½}/|ρ̊|) ≍ n^{−½}log n. This is (I) failing.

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
φ(0)log(1/x) + O(1). So d(x) = 2q′(0)φ(0)x log(1/|x|) + O(|x|), and E[w d(εa)] = 2q′(0)φ(0)E[aw]ε log(1/ε) + O(ε)
(moments of a, w; E|aw log|a|| < ∞). With log(1/ε) = ½log n + O(1) this is the claimed mean. Variance:
|q(εa/b) − q(0)| ≤ C min(1, ε|a|/|b|), so Var(T_n(u) − T_n(0)) ≤ (C/n)E[w²min(1, ε|a|/|b|)²] = O(ε/n).
Equicontinuity: sup_{|u−u′|≤δ}|T_n(u) − T_n(u′)| ≤ V_n(δ) := P_n[|w|C min(1, δn^{−½}|a|/|b|)] (Prop 3.2.4 bound,
monotone in |u − u′|), with E V_n(δ) ≤ C′δn^{−½}(log n + log(1/δ)). A grid on [−M, M] finishes. ∎

*Numerics* (`adam_mixed.py`, nested quadrature, β = (0.9, 0.999), w = a): D(ε) := E[(Q₀(εa, b) − Q₀(0, b))a]/ε
increases by 0.5344 per unit of log(1/ε) for ε = 10⁻² … 10⁻⁷, against 2q′(0)φ(0) = 0.5344. RMSProp (β₁ = 0): D ≡ 0
(q even). Lion (sign(β₁(1−β₂)εa + (1−β₁)b)): D = 0.0718 constant (= 2φ(0)β₁(1−β₂)/(1−β₁)): a jump with a bounded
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

The log failures (CE1, CE2, Prop 4.4(a), and products of k independent simple zeros, e.g. a SwiGLU backward
multiplier b·silu′(a), which give log^k) leave lim log|S|/log n = −½ unchanged: the engine's **width exponent** for an
unaligned sum is still correct; only the CLT-size *constant* bound fails. Exponents change only with a zero of order
m ≥ 2 of a backward multiplier (rate n^{−1/(2m)}, CE1-power, Prop 4.4(b)) or an atom (O(1), CE1-relu; excluded by
NA₀(ii)). Standard activations (SiLU, GELU, tanh, sigmoid, SwiGLU, relu under NA₀) have no zero of order ≥ 2 in their
derivatives.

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
program at every k:** if a law-preserving involution τ of the init (e.g. R ↦ −R under H_sym, a C2 character) has
b_n∘τ = −b_n at every n, then P(b_n > 0) = P(b_n < 0) exactly, so P(sign b_n = +1) → ½ iff P(b_n = 0) → 0 (for
b_n = (1/n)⟨R, v⟩ with v R-free and Gaussian R, P(b_n = 0) = P(v = 0)). No CLT is used. (c) Without symmetry, for b_n
born after an Outer level: **OPEN**; tightness does not exclude a bias of order n^{−½}, which moves p away from ½
(as n-dependent constants do, R2-B Prop 2.3).

**Prop 6.3 (mixed Adam).** (a) The in-law limit at one Outer level — pairs with a nonzero training-scale part forget the
CLT-scale entries, pairs in R₀ = {G̊ = 0} read the germ Q₀((∇_ϑG_l·ζ)_l) — is Prop 7.1 with
K_τ = Q₀(G(·; ϑ̊ + τu)/τ) on R₀ (C¹ row functions make G(·; ϑ̊ + τu)/τ → ∇G·u locally uniformly), under NA:
P⊗P(R₀ ∩ {∇G·u = 0}) = 0 for a.e. u. **PROVED.** At k ≥ 2 (histories of trained points): **OPEN** (§6).
(b) Its fluctuation is **not** CLT-size in general: the forgetting is non-uniform near ∂R₀ (pairs whose training-scale
part is small), which produces n^{−½}log n exactly as in CE1 (step 1) and CE2 (Adam β₁ > 0 histories). The rate holds
under (K-a′) / (X2).

## 8. What the engine can decide

**Computes from (graph, optimizer, init law, data law).**
1. Per tensor: is the optimizer kernel pseudo-Lipschitz? Yes for SGD ± mom ± wd, Muon at τ̊ > 0, and Adam / AdamW with
   ε fixed relative to the gradient it is added to (ε̃ > 0: the engine's own convention of sizing ε at the trained
   gradient). No for sign, Lion, Adam under H_ε.
2. Per activation: derivative pseudo-Lipschitz (SiLU, GELU, tanh, SwiGLU) or kinked (relu, leaky relu, abs); order of the
   zeros of each backward multiplier.
3. If 1 and 2 are all "yes": read every unaligned sum at CLT size (Thm B). Assumptions to state: Gaussian init, (RS)
   (checkable on limit Grams; after damped steps, on the Remark (iii) rewrite).
4. Discontinuities only at step 1 (or factorising histories): Thm C with Prop 4.2. Compute every χ̊_u entering each hidden
   matrix. A χ̊_u = 0 in a non-factorising pattern (B·T ≥ 2): report CLT size × log n (simple zeros; log^k for products
   of k), CLT^{1/m} for a zero of order m, in law O(1) when NA₀(ii) fails (relu). Width exponents change only in the
   last two cases (§5.4).
5. Adam with β₁ > 0: a history with CLT-scale entries followed by a training-scale entry that crosses 0 with a density
   (zero-limit init gradient: H_sym gates, W_Q / W_K under H_unif, targets at the limit output) and no exact common factor:
   report × log n (CE2) unless (X2) holds (two training-scale entries with independent innovations). sign / Lion / RMSProp
   do not carry this log.

**Must state as an assumption.** (RS); Gaussian matrices; for nested discontinuities at k ≥ 2 under H_ε / sign / Lion,
the rate premise (X*) (OPEN), or report "CLT size assumed".

**Undetermined.** Necessity of (RS); the nested rate; the constant in power-type cases.

## 9. Lean 4 + Mathlib

Cleanly formalisable as stated, in this order:
1. **Lemma Z₁**: Markov (`MeasureTheory.mul_meas_ge_le_integral_of_nonneg`), Chebyshev
   (`ProbabilityTheory.meas_ge_le_variance_div_sq`), variance of iid sums (`IndepFun.variance_sum`), an O_P predicate.
2. **Prop 3.2 / Lemma 3.3**: union bounds and the Gaussian density bound; no smoothness.
3. **Thm B per-instruction lemmas** (weighted L¹ step for Nonlin, Moment, Outer; conditional variance of a V-statistic
   row). The law part of Thm A is `GenX.resampleGen_law`; missing, as in R2-B, is the identification of its resampled form
   with Lemma R's regression rows.
4. **Thm C** from 1–3; **Prop 4.2** (elementary given (Col)).
5. **CE2**: d(x) = 2q′(0)φ(0)x log(1/x) + O(x) (one-variable analysis) and the O(ε/n) variance; the cleanest
   counterexample to formalise. CE1 additionally needs DKW (not in Mathlib) and the asinh asymptotic.

## 10. Next

1. The nested rate (§6): carry the four-part decomposition through Thm B's induction with conditional moments; prove or
   refute (X*).
2. Whether (RS) is necessary for the rate.
3. CE2 in a fully specified network (the bias example of §5.3, or W_Q under H_unif with ≥ 3 positions), with the
   coefficient computed.
4. With T4 item 1: centring after an Outer level, which settles Cor 5.2(c).

## Summary (10 lines)

1. Thm A PROVED: AdamW-trained programs are exactly mean-field systems Φ(P_n) of iid rows (Lemma R extends verbatim).
2. Thm B PROVED: all maps pseudo-Lipschitz + (RS) ⇒ every scalar O_P(n^{−½}); covers AdamW at fixed relative ε̃ > 0 with SiLU / GELU / SwiGLU / RMSNorm / attention, any k, B: the engine's ε convention.
3. Lemma Z₁ PROVED: rate in the row-wise class under (BL₁) (L¹ modulus of exponent 1), no (D); composes through nested kinks; Ex 3.4: tight but non-Gaussian, so rate ≠ CLT.
4. Thm C PROVED: one discontinuous Outer level (step 1 of sign / Adam / Lion, any B) then any pseudo-Lipschitz program, under (K-a′); Prop 4.2 gives the checkable criterion (factorisation or E[1/|ρ̊′|] < ∞).
5. CE1 PROVED: B = 2, SiLU, one target at the limit output, step 1 of sign = Adam = Lion: (√n/log n)f₂⁽¹⁾ ⇒ N(0, κ²Eψ²), κ = 0.1954; MC to n = 10⁶ agrees.
6. CE1-relu PROVED (O(1) two-point, NA₀(ii) fails); CE1-power (zeros of order m: n^{−1/(2m)}, non-Gaussian) shown, C ≠ 0 numerical only.
7. CE2 PROVED: Adam with β₁ > 0 on a CLT-then-training-scale history costs a log (2q′(0)φ(0) = 0.5344 at β = (0.9, 0.999)); sign, Lion, RMSProp do not: Adam needs a premise, and a stronger one ((X2)) than sign / Lion.
8. Log failures keep the width exponent; exponents change only for higher-order zeros or atoms.
9. Item 4: Thm 2(i), ½-law and Prop 6.3 extend at one Outer level (PROVED); ½-law by symmetry at every k (PROVED); nested continuations OPEN.
10. Nested discontinuities at k ≥ 2 under H_ε / sign / Lion: OPEN, obstruction and conjectured premise (X*) in §6.
