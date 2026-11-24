# Gap 3: proofs (Lemmas G3a–d)

Scripts and logs are in `results/pro_answers/kappa_limit_direct_referee.d/gaps/work/`: `gap3_hermite.py` / `.log` (a_k², moments, tails, c*) and
`gap3_misc.py` / `.log` (G3b and G3c constants). All arithmetic uses mpmath.iv at 60 digits with outward rounding.
The non-rigorous mpmath.quad cross-check agrees to 30 digits (end of `gap3_misc.log`).

| part | status |
|---|---|
| G3a | PROVED: a_k² enclosed for k < 24 (widths ≤ 2·10⁻⁵⁹); a₁² = ¼ exactly; a_k = 0 for odd k ≥ 3; t₁₂ ≤ 2.392·10⁻⁷, t₁₆ ≤ 8.955·10⁻⁹, t₂₄ ≤ 3.459·10⁻¹¹ |
| G3b(i) | PROVED. A caveat on how the widening enters the attention step: through scale invariance, not by putting a non-correlation matrix into A3 |
| G3b(ii) | PROVED: w(ε') = 21.7802 ε'; w(2⁻²³) ≤ 2.597·10⁻⁶. The engine's eps' = eps = 2⁻²³ = 1.1920929·10⁻⁷ |
| G3c | PROVED under hypotheses H1–H5. The widening is ≈ 1–7·10⁻⁹ (not 10⁻¹³) for λ_min(C^) ∈ [10⁻², 1] |
| G3d | PROVED: g is strictly convex on [−1,1], and c* ∈ −0.08826205634543575600618141669… (enclosure width < 10⁻³⁵) |

---

## G3a (SwiGLU coefficients)

**Exact parts.** silu(x) = x/2 + h(x) with h(x) = (x/2) tanh(x/2), which is even. Since E[x He_k] = [k=1] and E[h He_k] = 0
for odd k, a₁ = ½ exactly (so a₁² = ¼) and a_k = 0 for odd k ≥ 3.

**Method, with closed-form error.** Let I = ∫_ℝ w(x) dx for w(z) = f(z) φ(z). The integrands are f = silu·He_k,
silu², silu'² and silu''², and φ(z) = e^{−z²/2}/√(2π).

1. **Analyticity in the strip.** σ(z) = 1/(1+e^{−z}) has poles only at iπ(2m+1). For |Im z| ≤ a = π/2,
   |1 + e^{−x}e^{−iy}|² = 1 + 2e^{−x}cos y + e^{−2x} ≥ 1, so |σ(z)| ≤ 1 and |σ(−z)| ≤ 1. Hence |silu(z)| ≤ |z|,
   |silu'| = |σ + zσ(z)σ(−z)| ≤ 1+|z|, and |silu''| = |σ(z)σ(−z)(2 + z(σ(−z)−σ(z)))| ≤ 2+2|z|. Also
   |He_k(z)| ≤ Q_k(|z|), where Q_k has the absolute values of He_k's coefficients, and |φ(x+ib)| = φ(x)e^{b²/2}.
   Thus ∫|w(x+ib)|dx ≤ M := e^{a²/2} E[P(|X|+a)] for the corresponding polynomial P with nonnegative coefficients.
   This is closed form: E|X|^i = 2^{i/2}Γ((i+1)/2)/√π.
2. **Trapezoid error.** Trefethen & Weideman (SIAM Rev. 2014, Thm 5.1): for w analytic in |Im z| < a, decaying
   uniformly, with ∫|w(·+ib)| ≤ M, the rule I_h = hΣ_{j∈ℤ} w(jh) satisfies |I_h − I| ≤ 2M/(e^{2πa/h} − 1).
   With h = 1/16, the denominator is e^{π²·16} ≈ 10^{68.6}.
3. **Truncation of the sum to |jh| ≤ L = 40.** |w(x)| ≤ P(|x|)φ(x) =: ψ(x). ψ is decreasing for x² ≥ deg P,
   because (log P)' ≤ deg P/x. So hΣ_{jh>L} ψ(jh) ≤ ∫_L^∞ ψ. Since x^m e^{−x²/4} is decreasing for x² ≥ 2m,
   ∫_L^∞ x^m φ ≤ 2L^{m−1}e^{−L²/2}/√(2π) (≈ 10^{−300}).
4. Every node value is computed in iv; the nodes jh are dyadic and therefore exact.

**Results** (the step-2 error bound grows from 4·10⁻⁶⁸ at k = 0 to 4·10⁻⁴³ at k = 23):

| k | a_k² (all digits shown are certified; enclosure width ≤ 2·10⁻⁵⁹) |
|---|---|
| 0 | 0.04269222282293123369519931 |
| 1 | 0.25 (exact) |
| 2 | 0.06154626290164716939055157 |
| 4 | 0.001429218690756038931400789 |
| 6 | 9.657968786744993124970379e-5 |
| 8 | 9.736608930771268182036774e-6 |
| 10 | 1.259998334044361507356493e-6 |
| 12 | 1.953302608504102048007036e-7 |
| 14 | 3.482170350121118846862198e-8 |
| 16 | 6.947063445975855173086661e-9 |
| 18 | 1.521353168556831857634317e-9 |
| 20 | 3.604971940545244172359752e-10 |
| 22 | 9.141805269025030808840004e-11 |
| odd ≥ 3 | 0 (exact) |

The moments are enclosed in intervals of width ≤ 10⁻⁶⁶:
- E silu² = 0.355775519817352156230794292334
- E silu'² = 0.379482351632829308996280484737
- E silu''² = 0.143833644437894054130989183248

**Tail.** t_M = E silu² − Σ_{k<M} a_k² ≤ (upper end of E silu²) − Σ (lower ends of a_k²). This gives
t₁₂ ≤ 2.3911·10⁻⁷, t₁₆ ≤ 8.9550·10⁻⁹, t₂₀ ≤ 4.8651·10⁻¹⁰ and t₂₄ ≤ 3.4590·10⁻¹¹ (all positive, as Parseval
requires).

The slope tail uses Σ_k (k+1)a_k² = E silu² + E silu'². This holds by Gaussian integration by parts,
E[f He_{k+1}] = E[f' He_k], and Parseval for f' ∈ L²(γ). With T'_M := Σ_{k≥M}(k+1)a_k² it gives
T'₁₂ ≤ 3.2192·10⁻⁶, T'₁₆ ≤ 1.5758·10⁻⁷ and T'₂₄ ≤ 8.937·10⁻¹⁰.

**Widening of the SwiGLU step (PROVED).** For |c| ≤ 1:

    g(c) ∈ Σ_{k<M} [l_k, u_k] c^{k+1} + [−1, 1]·t̄_M |c|^{M+1},   with the last term in [0, t̄_M c^{M+1}] if c ≥ 0,
    γ(x) ≤ Σ_{k<M} (k+1) u_k x^k + T̄'_M x^M   for x ∈ [0,1].

Proof: |Σ_{k≥M} a_k² c^{k+1}| ≤ |c|^{M+1} t_M, and Σ_{k≥M}(k+1)a_k² x^k ≤ x^M T'_M. Relative to point values of
a_k², the coefficient uncertainty adds at most Σ_k (u_k − l_k) ≤ 3.6·10⁻⁵⁹ to g. Use the interval form directly in
Theorem 1's G step.

## G3b (norm eps)

**Engine values.** In `experiments/models/llama.py`, the stream norms are `nn.RMSNorm(width)` and the QK norm is
`F.rms_norm(q, (head_dim,))`, both with eps = None. Torch then uses finfo(float32).eps = 2⁻²³ = 1.1920929·10⁻⁷,
which I checked numerically with torch 2.15. The eps is added to the mean square. So **eps' = eps = 2⁻²³** for an
fp32 model. Under bf16 inputs it would be 2⁻⁷.

### (i) PROVED

Let r := N_eps/N = ((1+ε/K_aa)(1+ε/K_bb))^{−1/2} ∈ (0,1]. Then r ≥ (1+ε/m)^{−1} with m = min(K_aa, K_bb), so
|N_eps − N| = |N|(1−r) ≤ |N|(ε/m)/(1+ε/m) ≤ |N| ε/m.

**K_aa ≥ 1 throughout** (in both the eps and the eps-free recursion): induct on the sublayers.
- K₀ = [ι_a = ι_b] is PSD with unit diagonal.
- N_eps(K) = DKD with D diagonal and positive, so it is PSD.
- Att(C)_aa = E[A_aᵀ C A_a] ≥ 0 for PSD C, and Att(C) is PSD.
- G(C) = Σ_k a_k² C^{∘(k+1)} is PSD by the Schur product theorem, and g(c) ≥ 0 for c ∈ [0,1].

So the diagonal never decreases and K stays PSD.

**How the widening enters (caveat).** The box widened by |N|ε/m contains N_eps(K) for every K in the box. But
N_eps(K) has diagonal d_a² < 1, so it is not a correlation matrix, and A3/Theorem 1's z covers only correlation
matrices. The correct use is scale invariance. With d_a = (K_aa/(K_aa+ε))^{1/2}, N_eps(K) = D N(K) D. If
X ~ N(0, DCD) then X = D X₀ with X₀ ~ N(0, C), and the (eps'-free) QK norm makes A a function of q/|q| and k/|k|
only. Hence

    Att(N_eps(K)) = E_{N(K)}[A D N(K) D Aᵀ],   |Att(N_eps(K)) − Att(N(K))|_uv ≤ max_ab |N_ab|(1 − d_a d_b) ≤ ε/min_a K_aa ≤ ε.

Here N(K) is in the eps-free box [N](K^, E), so z applies unchanged and the attention output widens by ε. The
SwiGLU input may be widened entrywise, since |N_eps| ≤ 1. The output widens by
γ(1)·ε ≤ 0.73526·ε = 8.77·10⁻⁸, with γ(1) = E silu² + E silu'². The final N widens by ε.

### (ii) PROVED: w(ε') = 8ε'(E y + E max_{s∈row} y_s) ≤ 21.7802 ε'

1. λ_u = (1 + ε' y_{q,u})^{−1/2} with y = 64/|q|², and q~' = λ_u q~ (likewise μ_s for k).
2. s'_us = λ_u μ_s s_us with |s_us| ≤ 8. Hence
   |s' − s| ≤ 8(1 − λ_u μ_s) ≤ 8[(1−λ_u) + (1−μ_s)] ≤ 4ε'(y_{q,u} + y_{k,s}), using 1 − (1+t)^{−1/2} ≤ t/2.
3. Softmax lemma: ‖softmax(s') − softmax(s)‖₁ ≤ ‖s' − s‖_∞. Proof: the Jacobian applied to v gives
   Σ_i p_i |v_i − p·v|, a mean absolute deviation of a variable in [min v, max v], which is ≤ (max − min)/2
   ≤ ‖v‖_∞. Integrate along the segment.
4. A'CA'ᵀ − ACAᵀ = (A'−A)CA'ᵀ + AC(A'−A)ᵀ, and |xᵀCy| ≤ ‖x‖₁‖y‖₁ for |C| ≤ 1, so
   |·|_uv ≤ ‖A'_u − A_u‖₁ + ‖A'_v − A_v‖₁.
5. Take expectations, using E y = 32/31 and E max_{32} y ≤ (32 E y^p)^{1/p} = 1.69027 at p = 13.
   This gives w ≤ 8ε'(1.032258 + 1.690267) = 21.7802 ε', so **w(2⁻²³) ≤ 2.5965·10⁻⁶**.

Combined with (i): for diagonals d² ∈ [1/(1+ε), 1], replace y by (1+ε)y. The total attention-sublayer widening
is then ε + (1+ε)w(ε') ≤ **2.7157·10⁻⁶**.

## G3c (finite-precision sampling): PROVED under H1–H5

Hypotheses:
- **H1.** The generator returns doubles U₁, U₂ that are exactly U(0,1) distributed (an idealisation). If real
  uniforms were first rounded to double, ln near 1 would add an absolute error up to (2.02u)^{1/2} ≈ 1.5·10⁻⁸ per
  normal, so H1 matters.
- **H2.** Box–Muller ξ = (−2 ln U₁)^{1/2}(cos, sin)(2πU₂). ln, cos and sin are within 1 ulp; +, ×, ÷ and √ are
  IEEE correctly rounded; u = 2⁻⁵³. Then each pair satisfies |ξ̂ − ξ| ≤ c_g u|ξ| with c_g = 26. The derivation:
  radius error 2.01u, angle error ≤ 2π·2.01u giving 12.7u in cos and sin, 1-ulp cos and sin 2u, product u, so
  18u per component and √2·18u per pair.
- **H3.** The computed Cholesky factor L̂ of C^ satisfies L̂L̂ᵀ = C^ + ΔC with |ΔC| ≤ γ₆₅|L̂||L̂ᵀ| (Higham, ASNA 2e,
  Thm 10.3, valid for any inner-product order, no under- or overflow). It can instead be verified a posteriori by
  interval evaluation of L̂L̂ᵀ − C^. C^ must be PD with λ := λ_min(C^) > ‖ΔC‖₂. A singular K₀ with repeated ids
  should be sampled exactly by copying ξ_{ι_t}, with no Cholesky.
- **H4.** X̂ = fl(L̂ξ̂) uses recursive dot products.
- **H5.** F̂ is evaluated by the reference sequence: normalise, apply RoPE with angle fl(t·θ̂_i), take the dot
  product, compute the max-shifted softmax, then the two matmuls and the head mean, with exp within 1 ulp.

**Construction.** Let S = L̂⁻¹C^L̂⁻ᵀ and define the exact factor L := C^{1/2}Q, where L̂ = (L̂L̂ᵀ)^{1/2}Q is the
polar decomposition. Then LLᵀ = C^, so X := Lξ ~ N(0, C^) exactly, with ξ the exact Box–Muller output.

**Square-root lemma (proved).** For PD P₁, P₂: ‖P₁^{1/2} − P₂^{1/2}‖₂ ≤ ‖P₁ − P₂‖₂/(λ_min(P₁)^{1/2} + λ_min(P₂)^{1/2}).
Proof: let v be a unit eigenvector of Y = P₁^{1/2} − P₂^{1/2} with eigenvalue ±‖Y‖. Since
P₁ − P₂ = P₁^{1/2}Y + YP₂^{1/2}, we get vᵀ(P₁−P₂)v = ±‖Y‖(vᵀP₁^{1/2}v + vᵀP₂^{1/2}v).

Hence ‖L − L̂‖₂ ≤ ‖ΔC‖₂/(√λ + √(λ − ‖ΔC‖₂)), where ‖ΔC‖₂ ≤ γ₆₅‖L̂‖_F² ≤ 64γ₆₅/(1−γ₆₅) = 4.6185·10⁻¹³ and
‖L̂_t‖² ≤ 1/(1−γ₆₅).

**Good event G'.**
- All 320 |q|², |k|² ≥ ¼: P(χ²₆₄ < ¼)·320 ≤ 1.36·10⁻⁶², by an exact series.
- ‖ξ_r‖_F² ≤ 8192 for each of the 5 roles: Chernoff 5e^{−2048(1−ln 2)} ≤ 6·10⁻²⁷³.
- |Σ_j (L̂−L)_tj ξ_rj| ≤ √512 ‖L̂−L‖₂ for all 320 (role, position) pairs. This is a deterministic coefficient
  row (L̂ is computed before sampling) times χ₆₄, and Chernoff gives 320e^{−32(7−ln 8)} ≤ 1.4·10⁻⁶⁶.

So P(G'ᶜ) ≤ 1.4·10⁻⁶².

**Pathwise bound on G'.**

1. δ_X := max_t |X̂_t − X_t| ≤ √512 ‖L̂−L‖₂ + √8192 (1−γ₆₅)^{−1/2} (c_g u + γ₆₄(1 + c_g u)). The three error
   sources are the factor, the generator and the matvec, each bounded by Cauchy–Schwarz over j.
2. |a/|a| − b/|b|| ≤ 2|a−b|/|a| and |q|, |k| ≥ ½, so the exact scores at X̂ and at X differ by ≤ 8(4δ_X + 4δ_X).
   By the softmax lemma and step 4 of G3b(ii), |F(X̂) − F(X)|_uv ≤ 128 δ_X.
3. Float evaluation, |F̂ − F(X̂)| ≤ 14740u = 1.64·10⁻¹². The budget:
   - normalisation: 34u per unit vector;
   - RoPE: angle error ≤ 63·3.01u plus 2u gives 192u per entry and ≤ 387u per rotated unit vector;
   - rotated vectors in total: ≤ 422u each;
   - score: 8(2·422u + γ₆₄ + u) ≤ 7280u;
   - softmax: relative 52u;
   - rows: ‖Â_u − A_u‖₁ ≤ 7332u, so the two rows give ≤ 14670u;
   - matmuls and the head mean: ≤ 70u.

So ω := 128δ_X + 14740u. Numerically (`gap3_misc.log`), ω ≤ 7.86·10⁻¹⁰ at λ = 1, 1.06·10⁻⁹ at 0.5, 2.23·10⁻⁹ at
0.1, 6.81·10⁻⁹ at 0.01 and 2.13·10⁻⁸ at 10⁻³. The scale is ≈ (6.7/√λ + 1.2)·10⁻¹⁰, not the 10⁻¹³ suggested in the
gap: the √λ conditioning and the norm events cost about 10³.

**Consequence.** |E F̂ − Att(C^)|_uv ≤ ω + (2 + 10⁻¹³)·P(G'ᶜ), because off G' both |F| ≤ 1 and
|F̂| ≤ 1 + 10⁻¹³. The F̂^(i) are i.i.d. in [−W(1+2·10⁻¹⁴), W(1+2·10⁻¹⁴)], so MP applies to them unchanged, and
Theorem 1's r grows by the deterministic ω + 3·10⁻⁶². Using the small threshold ¼ instead of gap 1's G makes the
off-event term negligible, so no gap-1 tail term is needed. float32 draws are not used.

## G3d (outward rounding): PROVED

**Normaliser.** For a ≠ b on the box K_ab ∈ [k₋, k₊], K_aa ∈ [α₋, α₊], K_bb ∈ [β₋, β₊] with α₋, β₋ > 0, the
function N is linear in K_ab and monotone in K_aa, K_bb for each fixed sign of K_ab. So the exact range is

    [min(k₋/√(α₊β₊), k₋/√(α₋β₋)), max(k₊/√(α₋β₋), k₊/√(α₊β₊))],

which reduces to the gap's mixed-monotone corners when k₋ ≥ 0. Clip to [−1, 1], which is valid because K is PSD.
The diagonal is N_aa = 1.

**g.** g''(c) = 2a₁² + Σ_{even k≥2} k(k+1)a_k² c^{k−1}, and Σ_{k≥2} k(k+1)a_k² = E silu''² + 2E silu'² − ½. Here
E silu''² + 2E silu'² ∈ 0.902798347703552672…, so g''(c) ≥ ½ − 0.402799 > 0 on [−1,1]. Hence g is strictly convex,
g' is strictly increasing, g'(−1) ∈ [−0.26475, −0.26474] < 0 < g'(0) = a₀², and the root c* is unique.

Bisection with interval g' (tail |c|^M T̄'_M, M = 24) certifies g'(lo) < −1.1·10⁻³⁴ and g'(hi) > 1.5·10⁻³⁴ at
lo, hi = −0.0882620563454357560061814166978 ± 2⁻¹²⁰. So **c* ∈ [lo, hi]**, and g(c*) ∈ −0.00186288125935441.

The range of g on [c₋, c₊] is:
- if c₋ ≥ c*: [g(c₋), g(c₊)];
- if c₊ ≤ c*: [g(c₊), g(c₋)];
- otherwise: [g([lo, hi]), max(g(c₋), g(c₊))].

Each value is evaluated by the interval series of G3a.

**Rounding.** IEEE 754 requires +, −, ×, ÷ and √ to be correctly rounded in every rounding mode, so
RD(x∘y) ≤ x∘y ≤ RU(x∘y). Take the corner formula for the lower bound with k₋ ≥ 0:
RD(k₋ / RU(√RU(α₊β₊))). By induction over the expression tree it bounds N from below, because each inner rounding
moves the denominator up and the outer division is decreasing in its denominator for k₋ ≥ 0. The other signs and
corners work the same way. g is evaluated by interval Horner with outward-rounded endpoints. The Moore inclusion
theorem applies because each primitive is monotone or evaluated as the min and max over endpoint products.

Without directed rounding modes (numpy): round to nearest and then step one ulp outward with nextafter. This
encloses the exact result of each operation, since round-to-nearest leaves x in [pred(fl x), succ(fl x)], and this
holds including subnormals. It assumes no overflow. No libm function is involved; the a_k² endpoints are stored as
outward-rounded doubles.
