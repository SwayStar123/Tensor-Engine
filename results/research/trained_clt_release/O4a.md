# O4a: (RS) and a trained CLT for damped zero-limit sources; regime (b); engine decision procedure

Sources (all on origin/pro-answers unless noted): `P452/T4a.md` (§2 Lemma Q, §3.1 Thm A, §3.2 IF recursion, §3.3 proof),
`P452/T4b.md` (§2 Thm B + Remark (iii)), `P450/round2/B_CLT.md` (Lemma R, (RS), Remark 1.1), `audits/P452_referee_T4.md`
(wins), `specs/p450_followups_v2.md` §0 D0 / §C O4, `P450/T1c.md` C9 (in-law cells). Engine (origin/master):
`primitives/attend.py`, `experiments/models/llama.py:22-50`, `docs/findings_log.md` 2026-10-31, `claims/attention_limit.py`,
`tp/{series,updates,program}.py`. Nothing was executed; all numbers below are hand-computed in the file.
Notation: σ² the matrix variance (W_ij ~ N(0, σ²/n)); ε̃ = ε_n/s_n; Q = Q_ε of T4a Lemma Q (bias-corrected Adam,
history g ∈ R^m); "damped scalar" = a program Scalar/Moment χ with limit χ̊ = 0 (so χ_n = n^{-1/2}Z_n, Z_n ⇒ N(0, v),
v = Var IF_χ by T4a Thm A (ii)); E(ω) a polynomial envelope.

## 0. Verdicts

| # | Statement | Status |
|---|---|---|
| A1 | Rescaled Lemma R: for x′ = x + r u (x in the span of the retained set), c(x′) = c(x) + r c(u), d(x′) = r d(u), s(x′) = r s(u), exactly | PROVED (§2.1) |
| A2 | Mean-value form of a damped Adam update: Q(g_N + Σχ_aγ_a) − Q(g_N) = Σ_a χ_a Ψ_a, Ψ_a PL (Lipschitz), per factor; no common factor needed; Taylor remainder ≤ (L/2ε̃²)|g|² | PROVED (§2.1) |
| D1 | **Rate** n^{-1/2} (scalars; weighted L¹, L² vectors) for programs with damped Adam/SGD sources under rescaled (RS) (H5), PL maps, fixed ε̃: T4b Thm B applied to the rewritten program; C^{1,1} (indeed C²) not needed | PROVED (§2.2) |
| D2(i) | **CLT with influence function** when the damped tensors are updated linearly in their loss factors (SGD ± momentum ± decay), Adam / AdamW elsewhere: T4a Thm A on the rewritten program; IF = T4a's + Σ_a ∂_{χ_a}Θ̊ · IF_{χ_a} | PROVED (§2.3) |
| D2(ii) | Same for the damped tensor itself trained by AdamW at fixed ε̃ (Q only C^{1,1}) | CONDITIONAL on Lemma N (negligible queries, §2.3) |
| D3 | (RS) in T4a/T4b form is NOT necessary for the rate or CLT of the damped class (limit Gram singular, rescaled Gram nonsingular); the naive frozen-tensor CLT read is wrong by an explicit O(1) variance factor (CE-A1: 3 vs 2) | PROVED by example (§2.6) |
| D4 | Necessity of *any* nonsingularity for the rate (noise-only innovations with no limit direction, read by a MatMul) | OPEN (§6) |
| B1 | Regime (b), ε_n/s_n = n^{-γ}: update amplitude r_n = min(1, n^{γ-½}\|Z\|); γ<½ linear-damped at scale r_n ≫ n^{-½}; γ=½ nonlinear in Z, limit random; γ>½ sign-like, in law | amplitude PROVED (§3.1); consequences CONDITIONAL / OPEN (§3.2) |
| B2 | γ = ½: Θ_n = Φ̊(Z_n) + O_P(n^{-½}), Φ̊ the TP limit with the damped tensor driven by Z; limit law non-Gaussian | CONDITIONAL on a parameter-uniform D1 (§3.2) |
| B3 | Vector (matrix–vector) rate under sign-like updates: heuristic ρ_vec ≍ (nε̃)^{-½} ∧ n^{-¼} (1-d zero-limit line), n^{-¼} for ε̃ ≲ n^{-½} (CE1) | heuristic, OPEN (§3.3) |
| C1 | Engine decision procedure `RSDecide` (rescaled-RS by triangular freshness): sound given D1/D2 and the engine's series orders | PROVED modulo D1 (§4) |
| F | Dense Llama as built (`llama.py`: head_dim = 64 fixed, qk-norm) has no growing contraction in the score gradient, so no zero-limit W_Q/W_K source: O4 is likely not its obstruction, O7 (sign-like updates) is. Needs an engine check | FLAG (§3.4) |

## 1. What is being proved, and the structural fact

T4a Thm A and T4b Thm B need (RS) at every MatMul: each input retained (limit Gram of retained inputs nonsingular)
or an exact combination. Under AdamW at fixed ε̃ a tensor whose gradient has zero limit (all loss factors χ_a vanish,
χ_n = n^{-½}Z_n) moves by Q_ε̃(χγ) = χ γ̂/ε̃ + O(χ²): the later input is x′ = x + n^{-½}Z_n D with the limit Gram of (x, x′)
singular, s̊² = 0, and Lemma R's √s² is not differentiable there (T4a §3.1; T4b Remark (iii) is a sketch).

Structural fact used throughout: **a damped factor is a CLT-order scalar multiplying a vector with a deterministic
limit.** To first order the CLT-order effect is χ_n · (limit rows), so the derivative of everything *inside* the
multiplied vector is paid for by χ̊ = 0. Only the limit rows D̊ and an O_P(n^{-½}) rate for D are needed.

## 2. Part (a): damped sources at fixed ε̃

### 2.1 Setting and exact algebra

**H4 (damped structure).** Each entrywise-trained tensor T has Outer update Δx_i = n^{-1} Σ_j Q(g_ij) x_j, with history
entries g_ij ∈ R^m, g_ij = g^N_ij + Σ_{a∈V} χ_a γ_a(i,j): γ_a(i,j) ∈ R^m is an outer product of program vectors
(finite rank, fixed batch and positions), the χ_a (a ∈ V) are damped scalars, g^N the part with nonvanishing factors.
(Every entrywise-trained matrix has this form; V = ∅ is T4a.)

**Lemma A2 (PROVED).** Q is C¹ with ∇Q bounded by A_Q := (|a| + C_Q √b*/4)/ε̃ and L/ε̃²-Lipschitz (T4a Lemma Q). Then
exactly, for every (i,j),

  Q(g^N + g^V) − Q(g^N) = Σ_{a∈V} χ_a Ψ_a,  Ψ_a := ∫₀¹ ∇Q(g^N + s g^V) ds · γ_a(i,j),
  |Ψ_a| ≤ A_Q |γ_a|,  |Ψ_a(g, γ) − Ψ_a(g′, γ′)| ≤ (L/ε̃²)|γ||g − g′| + A_Q|γ − γ′|.

Hence D_a(i) := n^{-1} Σ_j Ψ_a(i,j) x_j is an Outer instruction with pseudo-Lipschitz kernel of order 3, and
x′ = x^{N} + Σ_a χ_a D_a exactly (x^N the move by the nonvanishing part). Proof: fundamental theorem of calculus along
s ↦ g^N + s g^V, chain rule, the bounds of Lemma Q. No common factor, no C² is used. The limit rows are
D̊_a(ω) = ∫ ∇Q(g̊^N(ω,ω′)) γ̊_a(ω,ω′) x̊(ω′) P(dω′) (∇Q continuous, g^V → 0).
Taylor: |Q(g) − Q(0) − ∇Q(0)g| ≤ (L/2ε̃²)|g|², so x′ − x − Σχ_a D̊_a-linear part = O(χ²) = O(n^{-1}) pointwise × E(ω).

**Lemma A1 (PROVED, rescaled Lemma R).** Let R be a retained set with nonsingular Gram, x ∈ span R, and x′ = x + r u.
Lemma R (B_CLT §1) gives for the query x′: c(x′) = (RᵀR/n)^{-1}Rᵀx′/n = c(x) + r c(u), d(x′) = r d(u) (d is linear in
x′ − Rc), s²(x′) = σ² ‖Π_R^⊥ x′‖²/n = r² σ²‖Π_R^⊥ u‖²/n. So W x′ = W x + r W u in the representation, with all
coefficients r times the coefficients of the *rescaled* query u. The map s ↦ √s² is never differentiated at 0: s(x′) =
r s(u) with s̊(u)² > 0 iff Π_R^⊥ ů ≠ 0, i.e. iff the limit Gram of (R̊, ů) is nonsingular.

**H5 = (RS-r), rescaled (RS).** In the rewritten program 𝒜^♯ (every MatMul of W on x′ = x^N + Σχ_aD_a replaced by
the queries W x^N and W D_a, linear recombination afterwards) condition (RS) of B_CLT §1 holds: every input,
D_a included, is retained (limit Gram incl. it nonsingular) or an exact combination of earlier retained inputs.
𝒜 and 𝒜^♯ have the same vectors exactly (linearity of W), so Lemma R⁺ (T4a §1, referee: CONFIRMED) represents
both; 𝒜^♯ only conditions W on more queries.

### 2.2 Theorem D1 (rate), PROVED

Hypotheses. **H1** Gaussian W₀, iid initial rows with all moments. **H2** fixed K, batch, positions, n-independent
constants; every Adam(W) group has ε̃ > 0 fixed, β₂ ∈ (0,1) or β₁ = 0; SGD ± momentum ± decay allowed. **H3 (PL)**
every Nonlin / Moment / Outer kernel pseudo-Lipschitz, Scalars locally Lipschitz (no relu′, top-k, sign). **H4**, **H5**.

Conclusion. Exactly as T4b Thm B for 𝒜 (and for the tagged vectors D_a, WD_a): every scalar is Θ_n − Θ̊ = O_P(n^{-½}),
every vector P_n[E^m|x − x̊|] = O_P(n^{-½}), P_n[E^m|x − x̊|²] = O_P(1/n); Θ̊ = the TP limit of the *original* graph
(the damped tensors stay at init because χ̊_a = 0).

Proof. 𝒜^♯ is a NE⊗OR⊤ program with Outer kernels PL (A2, Lemma Q for the undamped Adam parts), MatMuls whose
coefficients are locally Lipschitz in Gram moments by (RS) of 𝒜^♯, and Scalar maps locally Lipschitz. T4b Thm B's proof
(induction 𝓗(a)(b)(c), §2) uses only these properties, so applies to 𝒜^♯ verbatim; the original vectors are among
its vectors. Identification of the limit: at P the rewritten population program has x̊′ = x̊^N, which is the TP
recursion of 𝒜; uniqueness of limits (T1a Master Theorem, referee §1 "Lemma R⁺" item) identifies it with Θ̊. ∎

Where C^{1,1} would be used (T4a Thm A) and why it is not needed here: the rate needs Lipschitz kernels only; Ψ_a is
Lipschitz, with the |χ| kink of §2.4 harmlessly Lipschitz.

### 2.3 Lemma on damped products, Theorem D2

**Lemma A4 (PROVED).** Let Ψ_n be a vector with ‖Ψ_n(ω₁) − Ψ̊(ω₁)‖_q = O(n^{-½}) and Ψ̊ ∈ 𝒲, and χ_n a scalar with χ̊ = 0
satisfying (V1)(V2) of T4a §3.3 with IF_χ. Then Y = χ_nΨ_n satisfies (V1), (V2) with Ẏ(ω,ω′) = Ψ̊(ω) IF_χ(ω′).
Proof: Y − 0 = χ_nΨ̊ + χ_n(Ψ_n − Ψ̊). Second term: ‖·‖₂ ≤ ‖χ_n‖₄‖Ψ_n − Ψ̊‖₄ = O(n^{-1}). First: L_n(ω₁) = n^{-1}Σ_l IF_χ(ω_l)Ψ̊(ω₁)
and ‖Ψ̊(Δχ − Lχ)‖₂ ≤ ‖Ψ̊‖₄‖Δχ − Lχ‖₄ = o(n^{-½}) (Hölder interpolation as T4a Lemma V.1). ∎
Note ∇D_a never enters the IF: it is multiplied by χ̊_a = 0.

**Theorem D2(i) (PROVED).** Assume H1–H5, H3 strengthened to PC^{1,1} (T4a (A1)), and every damped tensor is updated
linearly in its loss factors (SGD ± momentum ± decay: D_a = D̊_a does not depend on χ; or Adam with ε̃ = ∞). Then
√n(Θ_n − Θ̊) = n^{-½}ΣIF(ω_l) + o_P(1) ⇒ N(0, Var IF), centred at Θ̊, with

  IF_Θ = IF^{T4a}_Θ + Σ_{a∈V} (∂Θ̊/∂χ_a) · IF_{χ_a},

where IF^{T4a} is the §3.2 recursion on 𝒜^♯ with the instruction x′ = x^N + Σχ_aD̊_a contributing Ẋ′ = Ẋ^N + Σ_a D̊_a(ω) IF_{χ_a}(ω′),
and ∂Θ̊/∂χ_a is the forward-mode tangent of the TP program along χ_a (adjoint form: T4a §3.2). Proof: 𝒜^♯ is in T4a
Thm A's class (kernels PC^{1,1}: D̊_a is χ-free); Lemma A4 is the new (N)-step. ∎ This extends R2-B Remark 1.1
(proved for C² maps without Outer instructions) to programs with Adam elsewhere and to several factors, momentum, decay.

**Theorem D2(ii) (CONDITIONAL on Lemma N).** Same conclusion when the damped tensor is trained by AdamW at fixed ε̃.
Proof route. Write x′ = x^N + Σχ_a D̂_a + ρ with D̂_a(i) := D̊_a(ω_i) (limit rows evaluated at the sample's own rows:
a χ-free, P_n-free vector, 𝔉-measurable) and ρ := Σχ_a(D_{a,n} − D̂_a), |ρ_i| ≤ n^{-1}E(ω_i)T_n pointwise by D1's rate. Then
(x^N, D̂_a) are queried with smooth coefficients (no kink: D̂ has no χ-dependence), T4a Thm A applies to the program with
ρ ≡ 0, and what remains is **Lemma N.** *Querying x′ − ρ instead of x′ changes the law of every scalar vector by
o(n^{-½}) in bounded-Lipschitz distance when |ρ_i| ≤ n^{-1}E(ω_i)T_n.* Sketch (not proved): in Lemma R the answer to ρ is
‖Π^⊥ρ‖ · W̃q̂ + O(n^{-1})-coefficient terms, size O(n^{-1}) pointwise (c_ρ, d_ρ, s_ρ ≤ C n^{-1} because the retained Gram
has bounded inverse); revealing it conditions later answers only through a coefficient c_q̂ times the *same*
Gaussian W̃q̂; coupling that term with an independent copy costs L‖ρ‖ = O(n^{-1}) in W₁ and keeps the marginal law. Gaps:
iterating over many such queries needs the downstream map Lipschitz in the replaced answer, with constants uniform in
depth; the pathwise route through ‖W₀‖_op loses a power of n per weighted Nonlin (rms n^{-1} → n^{-3/4} → n^{-1/2}): it
closes only for chains of two weighted layers after the damped source, not for a transformer. Hence CONDITIONAL.
The reason C^{1,1} alone is not enough for a *direct* proof is §2.4.

### 2.4 The C^{1,1} question (Taylor remainder L r²/ε²)

Short answer. For the rate: yes and more than enough (D1 needs only Lipschitz). For the CLT: the remainder bound controls
the *update vector* to O(χ²) = O(n^{-1}), enough at the level of x′; what it does not give is smoothness of the
rewritten objects D_n(χ) in χ, because Q″ jumps at 0.
Hand check (m = 1, a = b = 1, Q(g) = g/(ε + |g|)): D(χ,γ) = Q(χγ)/χ = γ/(ε + |χ||γ|) = γ/ε − |χ|γ|γ|/ε² + O(χ²),
a kink in χ of size γ|γ|/ε² for every pair (i,j) simultaneously (all entries scale with the same χ), so no averaging over j
removes it. Consequently Gram moments of D(χ_n) = D̊ + |χ_n|D₁ + … have an n^{-½}|Z_n| term: non-Gaussian, and any
coefficient built from them (the regression of a *later* query on D) inherits it. The true program is C^{1,1}, not worse,
in χ (so the |χ| terms cancel between c_D W D(χ) and the rotating fresh component s(e − Uβ)), but the representation hides
the cancellation. The device of D2(ii) (replace D_n by χ-free D̂, push the rest into ρ) is exactly what avoids it.
Value check: referee `lemma_q.out`: Q″(±10^{-3}) = ∓7.95 vs ∓2/ε² = ∓8 at ε = ½ matches Q″(0^±) = ∓2/ε² here.

### 2.5 Which quantities keep n^{-½}, which carry r_n, the influence function

Let r_n = n^{-½} (fixed ε̃). Under H1–H5:
- Every scalar and vector of 𝒜: O_P(n^{-½}) (D1). The relative size ρ read by the engine at init coherence stays correct
  *in exponent*, for quantities downstream of the damped source as well.
- The damped source's own contribution to a downstream scalar Θ is r_n Z_n ∂Θ̊/∂χ: the **same order** as CLT noise, with
  Z_n random (not a deterministic centring shift). Θ̊ is unchanged (damped tensor frozen); n-dependent *deterministic* damping
  (e.g. lr ∝ n^{-½}) would instead shift the centring to Θ̊(c_n) (T4a Cor 3.4).
- Tagged objects D_a, W D_a (and the Gram moments of D_a): rate O_P(n^{-½}) only (D1), no CLT claim (|Z| terms, §2.4). They
  enter the output only as χ_a × tagged, i.e. at O(n^{-1}) beyond the linear term.
- IF: D2. A scalar with ∂Θ̊/∂χ_a = 0 for all a (e.g. computed before the damped step, or not reading the damped tensor)
  has the T4a IF unchanged.
- Gram moments between D and later non-damped vectors never feed an untagged vector at order n^{-½}: Lemma A4 plus D̂ (D2(ii)).

### 2.6 Mixed histories, several loss factors; necessity; counterexamples

**Mixed histories and partially vanishing factors.** Lemma A2 is per factor: Q(g^N + Σ_{a∈V}χ_aγ_a) with g^N ≠ 0 gives
D_a with the row-dependent Jacobian ∇Q(g^N(i,j)) (an Outer output of limit rows), still PL; D̊_a = ∫∇Q(g̊^N)γ̊_a x̊ dP.
The common-factor requirement of T4b Remark (iii) (Q_ε̃(εg) = εg̃) is not needed. Cases by what the consumer sees:
(a) the nonvanishing part moves the consumer input at O(1): (RS) of T4a/T4b holds as is; Q is globally PC^{1,1} so T4a
Thm A covers it, damped terms being small parameters. (b) it does not (effect vanishes at the consumer's use, e.g.
step-1 consumer): H5 with retained family {x̊, D̊_a}. (c) several steps: consumers at steps 1, 2, 3 with step 1 damped and
step 2 O(1): at step 3 the retained family is {x̊₁, D̊, x̊₃}, generic nonsingular; D1 applies per use.

**Prop N (PROVED by CE-A1 below + A1).** (RS) in the T4a/T4b form (limit Gram of retained inputs nonsingular) is not
necessary: in CE-A1 the limit Gram of (x, x′) is singular, the CLT holds. What the proofs use is the existence of a
*deterministic limit direction* ů for the CLT-order innovation and the nonsingularity of the Gram of (R̊, ů); if
ů ∈ span R̊ (limit), the dropped part is O(n^{-½}) in rms with no limit direction and enters only at χ·n^{-½} = O(n^{-1})
(Lemma N territory). Whether any nonsingularity is necessary for the rate when the CLT-order innovation is pure noise
(an Outer output with ∫k dP = 0 read by a MatMul) is OPEN (D4).

**CE-A1 (frozen-tensor CLT is wrong; hand-checked).** x, u, v iid N(0, I_n), W iid N(0, 1/n) (σ² = 1), all independent.
Z_n = n^{-½}xᵀv, Var Z_n = 1 exactly, Z_n ⇒ N(0,1). Damped step: x′ = x + n^{-½}Z_n u. Limit Gram of (x, x′) =
[[1,1],[1,1]], singular. Θ_n = ⟨Wx′, Wu⟩/n = T₁ + n^{-½}Z_n‖Wu‖²/n, T₁ = xᵀAu/n, A = WᵀW.
E[T₁² | W] = tr(A²)/n², E‖WᵀW‖_F² = Σ_i E(Σ_k W_ki²)² + Σ_{i≠j} E(Σ_k W_kiW_kj)² = n(1 + 2/n) + n(n−1)/n = 2n + 1, so
Var √n T₁ → 2; ‖Wu‖²/n → 1; E[Z_n T₁] = 0 and the pair is asymptotically jointly Gaussian. So √nΘ_n ⇒ N(0, 2 + 1) = N(0,3).
The frozen reading (Wx′ := Wx since s̊ = 0) gives Θ = T₁, N(0, 2). D2(i): IF = (xᵀAu-part) + ∂Θ̊/∂χ · IF_χ with
∂Θ̊/∂χ = σ²‖u‖²/n = 1 and IF_χ = ⟨x,v⟩ (a standard row product), variance 1. ✓ Rescaled Gram of (x̊, û = u) is nonsingular.
The same example exhibits the *rate* surviving with limit Gram singular.

**CE-A2 (a higher-order direction is harmless; hand-checked).** x′ = x + χ(x + n^{-½}w), w fresh, χ = n^{-½}Z_n.
Θ = ⟨Wx′, Ww⟩/n = (1+χ)⟨Wx,Ww⟩/n + χ n^{-½}‖Ww‖²/n = O_P(n^{-½}) + n^{-1}Z_n(1 + o(1)): the singular rescaled
direction (û = x̊ ∈ span) costs n^{-1}, so dropping it is consistent with Lemma N.

## 3. Part (b): regime ε_n/s_n = n^{-γ} on the damped tensors

### 3.1 Amplitude (PROVED)

Units s_n = 1. A damped gradient entry has g = n^{-½} Z γ; ε = n^{-γ}. For m = 1, a = b = 1: Q = g/(|g| + ε), hence
g/ε = n^{γ-½} Zγ and Q = (g/ε)/(1 + |g|/ε). So the update of the damped tensor is
- γ < ½: linear, relative size r_n = n^{γ-½} (γ = 0: n^{-½}, §2), with remainder (g/ε)² = r_n²;
- γ = ½: g/ε = Zγ = Θ(1): Q is fully nonlinear in Z, update Θ(1), direction depending on the random Z;
- γ > ½: |g|/ε → ∞, Q → sign(g) (H_ε): update Θ(1) with random sign(Z).
For m ≥ 2 the same with N(g)/ε. At step ≥ 2 the training-scale entries (|g| ≍ 1 ≫ ε = n^{-γ}) are sign-like for every γ > 0.

### 3.2 What survives

| γ | damped-tensor update | scalars | CLT | status |
|---|---|---|---|---|
| < 0 (ε ≫ g) | linear, r_n = n^{γ-½} ≪ n^{-½} | O_P(n^{-½}) | D2 (linear case) | D1, D2(i) PROVED |
| 0 | linear, r_n = n^{-½} | O_P(n^{-½}) | D2(ii) | D1 PROVED, D2 CONDITIONAL |
| (0, ½) | linear at scale r_n = n^{γ-½} ≫ n^{-½} | O_P(r_n): leading term r_n Z_n ∂Θ̊/∂χ | (Θ_n − Θ̊)/r_n ⇒ N(0, v(∂Θ̊/∂χ)²) at the damped scale; the n^{-½} noise is buried | CONDITIONAL |
| ½ | nonlinear in Z, Θ(1) | Θ_n = Φ̊(Z_n) + O_P(n^{-½}) | none: limit law of Φ̊(Z) | CONDITIONAL on parameter-uniform D1 |
| > ½ | sign(Z) · sign(γ_ij)-type, Θ(1) | rate max(n^{½-γ}, n^{-½}) around Θ̊_{sgn Z_n}, if T4a Thm B/B.3 applies | mixture over sgn Z_n | OPEN (O7) |

(0,½): the expansion is Θ_n = Θ̊ + r_n Z_n ∂Θ̊/∂χ + O(r_n²) + O(n^{-½}); r_n² beats n^{-½} once γ > ¼, so the second-order
term (nonlinear in Z, with the |Z|Z of §2.4) is not negligible there: the scaled CLT holds only for γ < ¼ at leading order
(then Θ_n − Θ̊ = r_n Z_n ∂Θ̊/∂χ + o(r_n)); for γ ∈ [¼, ½) the limit of (Θ_n − Θ̊)/r_n is still the linear Gaussian
term but the next term dominates the fluctuation at order n^{-½}.
Rate at (0,½): the rewritten program has the damped scalar c_n = n^γχ_n (growing constant × CLT scalar); D1's
Lipschitz propagation gives O_P(r_n) if the constants of the rewritten program stay uniform in the constant n^γ (ε̃_n
enters Ψ_a only through ε̃_n^{-1}, absorbed in c_n; A_Q, L normalised to ε = 1). Not written: CONDITIONAL.
γ = ½ (B2). Given z, the program with the damped tensor driven by the *deterministic* profile q(zγ_ij) is a T4a/T4b
program (kernel Q̃(z; γ_i, γ_j) PL, even PC^{1,1} jointly in (z, γ)), (RS) at each z ≠ 0 (x̊′(z) ≠ x̊); near z = 0 the
update vanishes linearly and §2 applies. If the rate bound of T4b Thm B holds uniformly for z in compacts (Lipschitz in z,
finite net, union bound with all-moment control), then Θ_n − Φ̊(Z_n) ≤ sup_z|Φ_n(z) − Φ̊(z)| = O_P(n^{-½}); the (RS)
constants blow like |z|^{-2} as z → 0 but P(|Z_n| < δ) → O(δ), so the statement is O_P. This is T1b's "in law" cell
(`P450/T1c.md` C9: step-1 W_Q/W_K updates are signs of √n-scale fluctuations) with a rate. Taylor constant: relative to
training-scale arguments ∇Q has constant L/ε_n² = L n^{2γ}, so every T4a/T4b constant for the *later* (training-scale)
steps scales like ε̃_n^{-2}: no uniformity in ε̃ → 0 (referee §1 Thm A scope), the crossover being ε̃ ≍ n^{-½} (CE1).
γ > ½: Q_ε = Q₀·N/(N + ε), a sign kernel with boundary layer of relative width n^{½-γ} on the damped entries (the fraction
of entries with |g| ≲ ε). T4a B.3 needs ε/g = O(n^{-½-γ₀}); here ε/g = n^{½-γ}, which is ≤ n^{-½-γ₀} only for γ > 1. For
γ ∈ (½, 1] the sign-limit centring shift n^{½-γ} dominates n^{-½}.

### 3.3 Vector sums (heuristic, not proved)

Referee §2 "New consequence": for H_ε/sign, a zero-limit matrix–vector sum deviates at row j by ≈ min(1, n^{-½}/|ρ̊_j|), so
P_n|Δy|² ≈ ∫ min(1, 1/(n ρ²)) dρ ≍ n^{-½} (1-d line, CE1): relative rms n^{-¼}. For Adam at ε̃_n the crossing is smoothed
at width ε̃_n: replace ρ² by ρ² + ε̃², giving P_n|Δy|² ≈ ∫ min(1, 1/(n(ρ²+ε̃²))) dρ = O(1/(nε̃)) for nε̃² ≥ 1 (and
≍ n^{-½} otherwise). Heuristic: **ρ_vec ≍ (nε̃_n)^{-½} = n^{-(1-γ)/2} for 0 ≤ γ ≤ ½, = n^{-¼} for γ ≥ ½** (continuous at γ = ½; γ = 0 recovers
n^{-½}, consistent with T4b Thm B). With a 2-d density of ρ̊ the log-corrected n^{-½} ε̃^{-1} replaces it. It applies to
zero-limit sums only (cross-position reads where no coherent part exists), not to coherent contractions. Scalars keep
n^{-½} (log) by T4b Thm C in its class. Premise to license a reading: none proved: stays stated ("CLT size assumed" at
γ = 0, aligned-upper or n^{-¼} at γ > 0).

### 3.4 W_Q / W_K in a pre-norm Llama block (concrete)

Scores z_{tτ} = τ_n ⟨q_t, k_τ⟩, q = W_Q h, k = W_K h, h RMS-normed; head dim d_h, heads H, n = H d_h.
Score gradient: ∂L/∂z_{tτ} = a_{tτ}⟨v_τ − v̄_t, dy_t⟩ (softmax Jacobian, values v, head-output cotangent dy); W_Q's gradient is
Σ_{tτ} τ_n (∂L/∂z_{tτ}) k_τ h_tᵀ, a finite-rank sum (H4).
- **(S) Engine's TP form** (`claims/attention_limit.py`: scores `Ops.contract (1/n)`, d_h = n, H fixed): z = O(n^{-½}),
  H_unif, attention uniform in the limit. The contraction ⟨v_τ − v̄, dy⟩ runs over n coordinates: CLT-size at init
  (independent v, dy), aligned (size n × entry) after training: ratio n^{-½}. So χ_{tτ} = ⟨·,·⟩ is a damped Moment and W_Q,
  W_K are damped sources in the sense of H4 with fixed ε̃ (ε rule `gradient_scale = TRAINING`). D1/D2 apply. The init scores z₀ are
  themselves a CLT-order innovation: o₀ = v̄ + n^{-½} T^{-1}Σ_τ ζ_{tτ}(v_τ − v̄) (ζ = √n z₀, zero-limit Moment): the
  step-1 consumer W_O sees x̊ = v̄ and the step-2 consumer x̊ + n^{-½}û with û = Σ_τ Δζ_τ (v̂_τ − v̂̄)/T,
  Δζ linear in Z. (RS-r): Gram of (v̄, û); the rows v̂_τ − v̂̄ come from W_V h_τ, independent Gaussian rows when the h_τ have
  nonsingular Gram (distinct token embeddings) and t ≥ 2 (causal row t = 1 attends only itself: exact, no innovation).
- **(S′) 1/√d, d = n**: z = Θ(1) at init, attention not uniform at the limit; the contraction is still over n coordinates, so
  still damped; (RS-r) the same, with softmax-Jacobian weights a_{tτ}(1 − a) in û.
- **(F) `llama.py` as built**: `head_dim = 64` fixed, heads = n/64 grow, qk-norm, RoPE, 1/√d_h, GQA. The contraction
  ⟨v_τ − v̄, dy⟩ runs over 64 coordinates, so no n^{-½} separation between the init and the training-scale score gradient:
  W_Q's per-entry gradient is the same order as W_V's, W_Q moves at O(1) (hf_transfer_preregistration.md: "heads grow, μP keeps 1/√d_head").
  The zero *mean* of the score gradient from the readout flip (findings_log 2026-10-31, `dP₀ → 0`) is a symmetry statement
  about a head-indexed program vector with Θ(1) rows, not a zero limit. If the engine's series confirm this, the dense Llama
  has no damped source, O4 is vacuous for it, and the obstruction is ε̃_n → 0 on training-scale entries (sign-like, O7, §3.3,
  and T4a B.3 outside its class). **[Needs an engine check: leading order of W_Q's gradient vs W_V's in the same block from the
  `tp` series. The task statement asserts H_unif damping for Llama; the code says the contraction is over d_h = 64.]**
At the engine's practical ε₀ = 1e-12 (findings_log 2026-10-31), ε̃ ≪ n^{-½} at every practical width: regime γ ≥ ½ in all
cases, so D1/D2 (fixed ε̃) do not describe the release run; they describe the n → ∞ limit at fixed ε̃.

## 4. Part (c): engine decision procedure `RSDecide`

Inputs: the traced graph, K, the optimizer descriptors, the engine's `tp` series (`tp/series.py`: per-tensor
Σ r^{e_k} Z_k with exact rational orders and "fluctuation" terms for zero-limit moments; `tp/updates.py`: finite-rank
and Adam pair updates; parity bookkeeping; `tp/nulltest.py`), and each Adam group's ε regime (ord ε − ord of its gradient).

1. *Premise scan (static, from the graph).* Reject (return NONE) unless C1–C3 of the referee's D0 hold (Gaussian init,
   PL maps, no top-k / relu′ / sign / Lion, fixed K, B). Record each Adam group's γ = −(ord ε − ord s_n) (T5's regime label).
2. *Damped sources.* A parameter is damped iff its gradient's leading non-cancelling series term has Origin = fluctuation
   (zero-limit Moment) at relative order r^{-½}: read off the series; its factors χ_a = those Moments, γ_a the
   finite-rank factors. If a leading term at order r^{-½} is a pair-level Outer sum with ∫k = 0 (no outer-product factorisation:
   noise field), return UNKNOWN for every consumer of it (D4, O7).
3. *Consumers.* For each MatMul use k of (W, orientation) take the series of its input x_k. Leading term Z₀^{(k)}; innovation
   terms at order r^{-½} built from damped factors: û_{k,a} = ∂_{χ_a} Z (a limit row function, obtainable by the
   tangent run of `LimitModel` with χ_a perturbed).
4. *Gram–Schmidt on limits, scale-ordered.* Retained set R_k := {Z₀^{(l)}, û_{l,a}: l ≤ k} processed in order of use. A vector is
   dropped as an exact combination only if its series equals a combination of retained series formally (same source
   monomials), else retained if certified fresh, else UNKNOWN.
5. *Certificate of freshness* (triangular): order the retained limit rows ξ₁,…,ξ_p ∈ L²(P). If for each k there is a source σ-field
   𝒢_{k-1} ⊇ σ(ξ_{<k}) (the sources the earlier rows depend on) with ‖ξ_k − E[ξ_k | 𝒢_{k-1}]‖₂ > 0, then the Gram is nonsingular.
   Checkable structurally: ξ_k contains a source coordinate (an initial iid row, or the fresh Gaussian of a MatMul / a column of a
   Gaussian input) that no earlier row contains, with a nonzero coefficient row-function not annihilated by the nonlinearity;
   the engine's parity bookkeeping gives "source varies along the summed dims". Numerical Gram eigenvalues (the `nulltest`
   machinery) may *report* but never certify.
6. *Output.* CERT-RATE if all uses are R (retained, certified), E (exact combination) or D (damped, certified fresh) and
   all other D1 hypotheses hold (ε̃ fixed: γ = 0); CERT-CLT additionally if every damped tensor is linear in its factors
   (D2(i)); AdamW-damped with γ = 0: CLT-CANDIDATE (D2(ii), needs Lemma N, stays stated); γ ∈ (0, ½): rate at scale
   n^{γ-½} (stated); γ ≥ ½: NONE (in law / O7). Else UNKNOWN, with the first failing use named.

**Theorem C1 (soundness; PROVED modulo D1).** If `RSDecide` returns CERT-RATE, then H5 holds for the rewritten program
and, with the premises of step 1, D1 holds: every scalar and every rms of a vector read at init coherence has relative size
n^{-½}; the engine may state `TRAINED_CLT` for the exponent (not the covariance). It never licenses a read where H5 or
the premises fail. Proof: Gram nonsingularity from Lemma L1 below; the classification of damped factors rests on the series
orders being correct (an engine premise, stated); D1. A false UNKNOWN is allowed (completeness not claimed); false CERT would
need a wrong series order or a non-fresh source mistaken fresh, which step 5's structural test excludes. ∎
Cost: one tangent run per damped factor (the engine already runs `LimitModel` with fluctuation terms); the freshness test is
a graph traversal over source sets.

Generic nonsingularity: without a structural dependence among the retained rows (e.g. û ∝ x̊ because the consumer is
position 1 of a causal block, or two damped factors with proportional rows), the Gram is nonsingular for a.e. parameter
values; the procedure never uses "generic" as a certificate, only as the motivation for step 5.

## 5. Lean-formalisable statements

L1 `gram_pos_of_fresh` (verified-core candidate). For ξ₁…ξ_p ∈ L²(Ω,𝒢,P) and σ-fields 𝒢₀ ⊂ … ⊂ 𝒢_p with ξ_k 𝒢_k-measurable,
if ‖ξ_k − E[ξ_k|𝒢_{k-1}]‖₂ > 0 for all k then det Gram(ξ) > 0. Proof: Gram–Schmidt; the residual of ξ_k on span(ξ_{<k}) has norm
≥ ‖ξ_k − E[ξ_k|𝒢_{k-1}]‖ (conditional expectation is the orthogonal projection onto the larger subspace L²(𝒢_{k-1})). Verifies C1.
L2 `adam_damped_decomp`. For Q ∈ C¹(ℝ^m) with L-Lipschitz gradient: Q(g^N + Σχ_aγ_a) − Q(g^N) = Σχ_aΨ_a, with Ψ_a := ∫₀¹∇Q(g^N + sΣχγ)·γ_a ds,
|Ψ_a| ≤ ‖∇Q‖_∞|γ_a| and the Lipschitz estimate of Lemma A2. Verifies A2 (T4a Lemma Q's bounds as hypotheses; Lemma Q itself is the
first clean piece per referee §4).
L3 `rescaled_lemmaR`. For a retained set with invertible Gram and x ∈ span, x′ = x + r u: c, d linear and s(x′)² = r² s(u)². Verifies A1.
L4 `damped_product_V2`. The L² estimate of Lemma A4 (Hölder interpolation, as in T4a Lemma V.1). Verifies D2.
L5 `Q_taylor_zero`. |Q(g) − Q(0) − ∇Q(0)g| ≤ (L/2ε²)|g|² for Q_ε (T4a Lemma Q (3) at the base point 0). Verifies the remainder in §2.1.

## 6. Open problems (crisp)

1. **Lemma N** at arbitrary depth: if |ρ_i| ≤ n^{-1}E(ω_i)T_n is dropped from a MatMul query, scalars change by o(n^{-½}) in bounded-Lipschitz
   distance. Needs depth-uniform Lipschitz constants of the downstream program in the replaced answer. Closes D2(ii).
2. **D4.** A pure-noise CLT-order innovation (Outer output with ∫k dP = 0, no limit direction) read by a MatMul: does the n^{-½} rate
   survive? Where Lemma R's s = √s² is Hölder-½ and the answer s e is a non-Gaussian functional of the empirical process.
3. **Parameter-uniform D1** (γ = ½): sup over z in compacts of |Φ_n(z) − Φ̊(z)| = O_P(n^{-½}), with the near-zero z handled by the damped
   structure (matching §2). Closes B2.
4. **Vector rate** under ε̃_n = n^{-γ}: prove or refute ρ_vec ≍ (nε̃_n)^{-½} ∧ n^{-¼} (needs a smoothed analogue of T4b CE1 for Q_ε̃).
5. **Several damped scales** (n^{-½} and n^{-1} sources, or ε̃_n-dependent r_n): lexicographic scale-ordered Gram–Schmidt and the
   cross-correlation terms at order r_n r′_n.
6. **Engine check (F):** the leading order of W_Q's gradient relative to W_V's for fixed head_dim; if damped sources do not exist in
   `llama.py`, redirect O4 effort to O7 for the dense arm.
7. **Fresh-batch lift** of D1/D2 (O6): the damped factors χ_a(δ) then depend on the batch; T3 Prop 6.1's per-draw argument applies to
   the row-wise class only.
8. Smoothed Adam (N replaced by √(N² + δ²) with δ ∝ ε̃) would make Q C² and give D2(ii) directly; this changes the optimizer, so it is
   a design remark only, not an engine option.

## 7. Engine premises discharged or narrowed

| Engine premise / planned item | Effect |
|---|---|
| D0 (ii) condition (C4) "(RS) at every MatMul, damped sources fail" (spec §0, referee §4 D0) | narrowed: replaced by H5 (rescaled (RS), certified by `RSDecide`). The rate (exponent-level `TRAINED_CLT`) may be stated for damped-source derivations at γ = 0 (D1). The CLT label additionally needs a linear damped update (D2(i)) or Lemma N (D2(ii)) |
| `trainedCltClass` (task 7(d)) | gains two levels: CERT-RATE (exponent), CERT-CLT (Gaussian + IF with the damped term); `UNKNOWN` retained for noise-type innovations |
| `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` (`assumptions.py:726`), exponent part (spec Task 7(d)) | extended from (C1)–(C5) to damped-source programs by D1 (a retained-or-damped query keeps `ms(g − Gc̊) > 0`); the plant "fires on an H_unif W_Q" should fire only when `RSDecide` is UNKNOWN or γ ≥ ½ |
| `RANDOM_BACKWARD_INDEPENDENCE` (init) | unchanged |
| `ε` rule / regime labels (T5) | γ = −(ord ε − ord s_n) selects the row of §3.2; practical ε₀ puts the release runs at γ ≥ ½ (in law), outside D1/D2 |
| D0 premise "damped zero-limit-gradient sources fail (RS)" for Llama | does not apply in the intended form if (F) is confirmed; replaced by O7 |
| DeepSeek / Kimi (top-k) | not touched: (C3) fails, that is O5 |
| O4 | (a): rate PROVED, CLT PROVED for linear damped updates, CONDITIONAL (Lemma N) for AdamW; (b): amplitude PROVED, B2/B3 CONDITIONAL/heuristic; (c): `RSDecide` with soundness C1 |
