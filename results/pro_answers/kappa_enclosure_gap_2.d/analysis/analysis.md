# Gap 2, analytic skeleton of Theorem G2-B (worker `analysis`)

Scripts and logs in this directory: `toy_price.py`/`.log`, `toy_price_rerun.py`/`.log`, `chi2_check.py`/`.log`,
`moments.py`/`.log`. (Saved by the orchestrator from the worker's report: the worker could not write `.md` files.)

| Part | Status |
|---|---|
| A. Price's formula to second order across the singular set (Lemmas M0, R, P; Cor. P2) | PROVED. Every C_s on the segment must be a correlation matrix (PSD, unit diagonal); positive definiteness is not needed, perfect correlation is allowed |
| B. Taylor form (Thm T) | PROVED |
| C. Chi-square transfer (Thm C1) and sharpenings C2–C5 | PROVED; sizes NUMERICAL |
| D. Moment orders (Lemmas D1–D4) | PROVED for the majorant monomials; whether \|h\| itself reaches the failing order is OPEN |
| E. Assembled Theorem G2-B, recursion form and analytic form | PROVED given (h5): Z2 ≥ \|h\| pointwise (K-calc, Q-calc) |
| L. Literal G2 | PROVED in Stein form, with a Z2 containing C^{-1} and ‖X‖_F, unbounded on G. Literal G2 with the clause "Z2 ≤ c2 ρ²(1+ρ) on G" is OPEN |
| Toy check of Cor. P2 (d = 6) | NUMERICAL |

**Main finding (Cor. E3).** If Z2 is bounded pathwise on all of Ω by a norm-only majorant
Z2* = ρ²(1+ρ) Σ_h P_h(p_{h,u}, p_{h,v}, R*), then sup_s E_{C_s} Z2 ≤ V1*, a closed-form constant valid for every
correlation matrix. The increment is then **z = U1 + ½ V1***: no θ, no λ_min(C^) > 0, no α < 1, no second-moment
estimate; only U1 ≥ E_{C^} Z1 is sampled. θ is needed only for the sampled, smaller E_{C^} Z2.

## Notation

d = 64 channels per role (Lemmas M0–P hold for any d under the stated inequalities). Roles ρ ∈ {q_1..q_4, k};
positions t = 1..T, T = 64. X^ρ ∈ R^{T×d}, rows = positions; columns i.i.d. N(0, C), roles independent: the law N_C of
X is R = 5d = 320 i.i.d. copies of N(0, C). Blocks b = (ρ, t), x_b ∈ R^d; Ω = {X : x_b ≠ 0 ∀ b}.
w_m(X) = Π_b |x_b|^{-m_b}; |m|_ρ = Σ_t m_{(ρ,t)}; 1_b the unit vector of block b. Pairs
P = {(b, b') = ((ρ,a), (ρ,a')) : a ≠ a'}. L_Δ = ½ Σ_ρ Σ_{a≠a'} Δ_{aa'} Σ_c ∂_{(ρ,a),c} ∂_{(ρ,a'),c}.
ξ ~ N(0, I_d): E|ξ|^{-k} = 2^{-k/2} Γ((d−k)/2)/Γ(d/2) for k < d, ∞ otherwise. y = 64/|ξ|²:
E y^s = 32^s Γ(32−s)/Γ(32) for s < 32.

## A. Price's formula across the singular set

**Class H(𝓜).** 𝓜 a finite set of exponent vectors. f ∈ H(𝓜) if f ∈ C²(Ω) and, for some c, on Ω:
(i) |f| ≤ c Σ_{m∈𝓜} w_m; (ii) |∂_i f| ≤ c Σ_m w_{m+1_b} for every coordinate i in block b;
(iii) |∂_i ∂_j f| ≤ c Σ_m w_{m+1_b+1_{b'}} for i ∈ b, j ∈ b', (b, b') ∈ P.
Condition **(I_𝓜)**: max_ρ |m|_ρ + 2 < d for every m ∈ 𝓜.

**Lemma M0 (uniform moments). PROVED.** C a correlation matrix (possibly singular), m ≥ 0, p ≥ 1:
E_C w_m^p ≤ Π_ρ E|ξ|^{-p|m|_ρ}, with equality when, within each role, C restricted to the support of m is all-ones.
Hence sup_C E_C w_m^p < ∞ iff p|m|_ρ < d for every ρ.
*Proof.* Roles are independent, so the expectation factorises. Within a role each x_t ~ N(0, I_d); with M = |m|_ρ,
generalised Hölder with exponents M/m_t: E Π_t |x_t|^{-p m_t} ≤ Π_t (E|x_t|^{-pM})^{m_t/M} = E|ξ|^{-pM}. If C is
all-ones on the support the x_t are a.s. equal. ∎

**Lemma R (regularity of F). PROVED.** F(·; M) ∈ C^∞(Ω) and |∂^α F| ≤ c_α w_{α̂}, α̂_b = number of derivatives of α
in block b.
*Proof.* F = G∘U, U(X) = (x_b/|x_b|)_b. The scores 8⟨R_u u_q, R_a u_k⟩ are polynomials in u, so G (causal softmax
rows, then ¼ Σ_h A M A^T) is C^∞ with derivatives bounded on the compact (S^{d−1})^{blocks}. U_{(b,c)} depends on x_b
only and ∂^β(x/|x|) is homogeneous of degree −|β|: |∂^β U_{(b,c)}| ≤ κ_β |x_b|^{-|β|}. In Faà di Bruno's formula
parts mixing blocks vanish and exponents add block by block. ∎
Consequences: F ∈ H({0}); L_Δ F ∈ H(𝓜_1), 𝓜_1 = {1_b + 1_{b'} : (b, b') ∈ P}. The justification uses only
derivatives of F of order ≤ 4 in which each vector is differentiated at most twice; the integrability conditions are
2 < d (first order) and 4 < d (second order).

**Lemma P (first-order Price for the singular class). PROVED.** Let C_0 be a correlation matrix, Δ symmetric with
zero diagonal, C_s = C_0 + sΔ PSD for every s ∈ [0, 1], f ∈ H(𝓜) with (I_𝓜). Then E_{C_s}|L_Δ f| < ∞,
s ↦ E_{C_s} L_Δ f is continuous, and E_{C_s} f − E_{C_0} f = ∫_0^s E_{C_r} L_Δ f dr (so s ↦ E_{C_s} f is C¹).
*Proof.*
- Step 0 (continuity). g continuous on Ω, |g| ≤ c Σ w_{m'}, max|m'|_ρ < d. X_r = C_r^{1/2} G: each block is
  N(0, I_d), so X_r ∈ Ω a.s. and g(X_r) → g(X_{r0}) a.s. Choose p > 1 with p max|m'|_ρ < d; M0 gives
  sup_r E|g|^p < ∞; Vitali gives continuity of r ↦ E_{C_r} g.
- Step 1 (bounded smooth g: g, ∂_i g, mixed ∂_i∂_j g bounded continuous on R^n). (a) PD: ∂_s φ_s = ½ Σ Δ̃_ij ∂_i∂_j φ_s
  (both sides equal ½(zᵀΣ^{-1}Δ̃Σ^{-1}z − tr Σ^{-1}Δ̃)φ_s), dominated by (2πλ_*)^{-n/2} poly(|z|) e^{−|z|²/2Λ}; two
  one-dimensional integrations by parts. (b) PSD: apply (a) to C_s + ηI, η → 0 (bounded convergence, dominated
  convergence in r).
- Step 2 (cutoff). χ_ε = Π_b η(|x_b|/ε), η = 0 on [0, 1], η = 1 on [2, ∞); f_ε = fχ_ε satisfies Step 1. On the
  support of ∂_jχ_ε, 1/ε ≤ 2/|x_{b'}|, so |∂_i f ∂_j χ_ε| ≤ 2c‖η'‖ Σ w_{m+1_b+1_{b'}} 1{|x_{b'}| ≤ 2ε} and
  |f ∂_i∂_j χ_ε| ≤ 4c‖η'‖² Σ w_{m+1_b+1_{b'}} 1{|x_b| ≤ 2ε}. Every term is dominated by
  V = c'' Σ_m Σ_P w_{m+1_b+1_{b'}}, sup_r E V < ∞ by M0 and (I). Dominated convergence in X, then in r; Step 0
  gives continuity. ∎

**What is needed of C.** The segment must consist of PSD matrices with positive diagonal. PD is never used (Step
1(b)). Perfect correlation C_ab = 1 only changes the integrability condition from per-block to per-role sums (4 < 64 at
second order). PD is needed only for the chi-square step (C).

**Cor. P2 (second order). PROVED.** Φ(s) = E_{C_s} F(X; C_s) is C² on [0, 1] with Φ' = E_{C_s} j(X; C_s, Δ) =
J(C_s)[Δ], Φ'' = E_{C_s}[L_Δ² F(·; C_s) + 2 L_Δ F(·; Δ)].
*Proof.* Φ = Ψ_1 + sΨ_2 by linearity in M; apply Lemma P to F and to L_Δ F; Φ'' = Ψ_1'' + 2Ψ_2' + sΨ_2''. ∎

**NUMERICAL** (`toy_price.log`, `toy_price_rerun.log`). d = 6, roles q, k, two positions,
A = softmax(2⟨q/|q|, R_a k/|k|⟩), F = A M A^T, C_s,01 ∈ {0.5, 0.95, −0.35, 0.95}. Central differences with common
random numbers (10⁶ draws) against E j and E h by nested forward-mode AD (L_Δ by a Rademacher trace estimator,
matching the exact Hessian contraction with max |z| 2.65 over 20 points): max |z| 2.80 over 18 comparisons, 1.67 on
an independent rerun. Power: dropping 2L_ΔF(Δ) gives |z| 17.9–381 in every entry.

## B. Taylor form

**Theorem T. PROVED.** C^, C' correlation matrices, e ≥ 0 symmetric zero-diagonal, |C' − C^| ≤ e, Δ = C' − C^,
C_s = C^ + sΔ.
- (T0) Every C_s is a correlation matrix. If λ^ = λ_min(C^) > 0 and α = ‖e‖_F/λ^ < 1 then
  λ_min(C_s) ≥ λ^(1 − sα) > 0 (Weyl; ‖Δ‖_op ≤ ‖Δ‖_F ≤ ‖e‖_F).
- (T1) Att(C') − Att(C^) = J(C^)[Δ] + ∫_0^1 (1 − s) E_{C_s} h ds.
- (T2) If Z2 ≥ |h(X; C_s, Δ)_uv| on Ω for every s:
  |Att(C') − Att(C^) − J(C^)[Δ]|_uv ≤ ½ sup_s E_{C_s} Z2 and
  sup_s |J(C_s)[Δ]|_uv ≤ |J(C^)[Δ]|_uv + sup_s E_{C_s} Z2.
(T1), (T2) need no λ^ > 0.

## C. Chi-square transfer

**Theorem C1. PROVED.** P = N_{C^}, Q = N_C, both PD, R = 320 copies; μ_i the eigenvalues of
E = C^^{-1/2}(C − C^)C^^{-1/2}. χ²(Q‖P) < ∞ iff max μ_i < 1, and 1 + χ² = Π_i (1 − μ_i²)^{-R/2}. For measurable W ≥ 0
with E_P W² < ∞: E_Q W ≤ E_P W + χ √Var_P W ≤ E_P W + χ √(E_P W²). For C = C_s with α < 1:
χ² ≤ θ² = exp(160 α²/(1 − α²)) − 1.
*Proof.* Per eigenvalue ∫ φ_{1+μ}²/φ_1 = (1 + μ)^{-1}((1 − μ)/(1 + μ))^{-1/2} = (1 − μ²)^{-1/2}, finite iff μ < 1;
factors multiply over eigenvalues and copies. E_P[(W − E_P W)(L − 1)] = E_Q W − E_P W, then Cauchy–Schwarz.
Σμ² = ‖E‖_F² ≤ α² and −ln(1 − x) ≤ x/(1 − x). Count: R = 4·64 query channels + 64 key channels = 320; the values are
integrated exactly and are not in X. ∎
NUMERICAL (`chi2_check.log`): 2-D quadrature equals the product formula to 10 digits; R-fold Monte Carlo
1.06853 ± 0.00030 / 1.06677 ± 0.00022 / 1.13955 ± 0.00035 against 1.06853 / 1.06645 / 1.13962 (R = 1, 3, 8).

**Sharpenings (PROVED).**
- C2. α'² = min(α², tr(|C^^{-1}| e |C^^{-1}| e)), β = min(α', ‖e‖_op/λ^): θ² → exp((R/2) α'²/(1 − β²)) − 1
  (|Δ_s| ≤ e entrywise gives the trace bound; |vᵀΔv| ≤ |v|ᵀe|v| gives ‖Δ_s‖_op ≤ ‖e‖_op).
- C3 (packing). k = min(⌊α'²/β²⌋, T), r = min(α'², Tβ²) − kβ²: θ² → (1 − β²)^{-Rk/2} (1 − r)^{-R/2} − 1 (Karamata;
  −ln(1 − x) convex increasing).
- C4 (variance). √Var replaces √E W² (needs an upper confidence bound for the variance).
- C5 (Hölder). For p ≥ 2: E_Q W ≤ E_P W + ‖W − c‖_p (2TV)^{1−2/p} χ^{2/p}, TV ≤ min(1, √(KL/2)),
  KL = (R/2) Σ(μ − ln(1 + μ)) ≤ (R/4) α'²/(1 − β)² (E|f|^q ≤ (E|f|)^{2−q}(E f²)^{q−1}, q = p/(p − 1); Pinsker).
Sizes (NUMERICAL, synthetic 64×64 C^, e = ε(J − I)): C2/C3 improve θ by ≤ ~13% (AR(1), ε = 1e-3: 20.24 → 17.55); the
exact θ at one admissible sign pattern is 1.03–9× below the bound (the loss is the sup over Δ). At the reference
θ = 0.41, 0.94, 3.43, C5 with p = 15 gives 0.407, 0.859, 1.971 but multiplies ‖W − c‖_15. Verdict: cheap, small gain;
(E3) removes θ entirely.

## D. Moments

**D1 (uniform). PROVED.** Single role: sup over correlation C of E_C Π_t y_t^{m_t} = E y^M = 32^M Γ(32 − M)/Γ(32),
M = Σ m_t; finite iff M < 32; attained under perfect correlation.

**D2 (fixed PD C). PROVED.** λ = λ_min(C): E_C Π_t y_t^{m_t} ≤ Π_t 64^{m_t}(1 + (2πλ)^{-32} ω/(64 − 2m_t)),
ω = 2π^32/Γ(32); finite iff max_t m_t < 32. (|x|^{-2m} ≤ 1 + |x|^{-2m} 1{|x| < 1}; the density of a subset S of
positions is ≤ (2πλ)^{-32|S|}; necessity: the conditional law of the others given x_b is nondegenerate Gaussian.)

**D3 (maximum over N positions). PROVED.** For every correlation C and p ∈ [nk/2, 32):
‖R*^k‖_n ≤ (N E y^p)^{k/(2p)} (Lyapunov, max ≤ sum).

**D4 (orders). PROVED for majorants** of degree ≤ 2 per vector and ≤ 4 per role (the structure of h):
(a) uniformly over correlation matrices, moments are finite iff p < 16; at p = 16 the moment is infinite at a singular
C that is all-ones on two key positions carrying r_a² r_b². (b) For each fixed PD C: finite iff p < 32; at p = 32
infinite for every C. (c) For a norm-only Z2* with a degree-4 monomial in R* (or in a single p): finite iff p < 16,
and the order-16 moment fails for every C (E R*^64 ≥ E y^32 = ∞). OPEN: whether |h| itself loses its 16th moment.
Every majorant here has a finite second moment uniformly: no obstruction of the "no such Z2 exists" type.

**Constants** (`moments.log`, mpmath 40 digits, rounded up). ‖p_u^i p_v^j R*^k‖_n ≤ m(n, i+j) · r(n, k, N),
m(n, d) = (E y^{nd/2})^{1/n}, r(n, k, N) = min_{p ∈ [nk/2, 32)} (N E y^p)^{k/(2p)}:

| | d or k = 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| m(1, d) | 1.011913 | 1.032259 | 1.061679 | 1.101076 |
| m(2, d) | 1.016002 | 1.049322 | 1.102262 | 1.178367 |
| r(·, k, 64), p* ≈ 13.54 | 1.334813 | 1.781726 | 2.378271 | 3.174546 |
| r(·, k, 32), p* ≈ 12.56 | 1.299849 | 1.689607 | 2.196233 | 2.854770 |

(r is the same for n = 1, 2 because p* > nk/2; ‖R*²‖_2 ≤ 1.781726 slightly improves gap 1's 1.7824745.)
V1* = ρ²(1+ρ) ΣΣ c m(1, i+j) r(1, k, N) ≥ sup_C E_C Z2*; √V2* = ρ²(1+ρ) ΣΣ c m(2, ·) r(2, ·) ≥ sup_C ‖Z2*‖_2
(Minkowski; exact factorisation of query and key factors, roles independent).

## E. Theorem G2-B (PROVED given (h5))

Fixed entry (u, v). (h1) C^ symmetric PSD, unit diagonal. (h2) e symmetric, e ≥ 0, zero diagonal; ρ = max e.
(h3) C' a correlation matrix with |C' − C^| ≤ e; Δ = C' − C^, C_s = C^ + sΔ. (h4) Z1 ≥ |j(X; C^, Δ)_uv| on Ω.
(h5) Z2 ≥ |h(X; C_s, Δ)_uv| on Ω for every s ∈ [0, 1].
- **(E1)** |Att(C') − Att(C^)|_uv ≤ E_{C^} Z1 + ½S and sup_s |J(C_s)[Δ]|_uv ≤ E_{C^} Z1 + S, S = sup_s E_{C_s} Z2.
- **(E2)** If also λ^ > 0, α < 1, E_{C^} Z2² < ∞: S ≤ E_{C^} Z2 + θ √Var_{C^} Z2 ≤ E_{C^} Z2 + θ √(E_{C^} Z2²),
  θ² = exp(160α²/(1 − α²)) − 1 (or C2/C3).
- **(E3)** If Z2 ≤ Z2* on Ω: S ≤ V1* for every C^ satisfying (h1).

**Recursion corollary.** With U1 ≥ E Z1, V1 ≥ E Z2, V2 ≥ E Z2² (or Var Z2): z = U1 + ½(V1 + θ√V2) is a valid
increment and sup_s |J(C_s)[Δ]| ≤ U1 + V1 + θ√V2. Analytic variant: z = U1 + ½V1*. Sampled quantities hold on the
intersection of their confidence events (union bound over the 2080 entries and each sampled quantity).

**Lean form.** Reals with θ ≥ 0, m2 ≥ 0, |a − J0| ≤ S/2, |J0| ≤ m1, S ≤ m1' + θ√m2, m1 ≤ U1, m1' ≤ V1, m2 ≤ V2:
|a| ≤ U1 + (V1 + θ√V2)/2.

## L. Literal G2

**Lemma S (Stein form). PROVED.** Every C_s PD; f locally Lipschitz on Ω with |f| ≤ cΣ w_m and
|∇_{x_b} f| ≤ cΣ w_{m+1_b} a.e.; max|m|_ρ + 1 < d. Then
d/ds E_{C_s} f = ½ Σ_ρ Σ_{a≠a'} Δ_{aa'} E⟨∇_{x^ρ_a} f, (C_s^{-1} X^ρ)_{a'}⟩ (differentiate the density, one
integration by parts with the cutoff).
With G_a ≥ |∇_{x_a} Z|: the literal G2 holds with Z2 := W = (2λ^(1 − α))^{-1} Σ_ρ ‖X^ρ‖_F Σ_a ‖e_{a·}‖_2 G_a
(‖C_s^{-1}‖_op ≤ 1/(λ^(1 − α)), Cauchy–Schwarz over a'). W carries ‖X^ρ‖_F ≈ 64, Σ_a ‖e_{a·}‖ ≈ 512ρ and 1/λ^, and
is unbounded on G: the pathwise clause c2 ρ²(1+ρ) is false for this Z2. Literal G2 with that clause stays OPEN.

## Not verified / open

- (h5) and its norm-only form on all of Ω (K-calc, Q-calc); E3 needs the bound on Ω, not just on G.
- D4: the order at which |h| itself fails.
- Literal G2 with the pathwise clause on G.
- Toy coverage: two positions, d = 6, |C_01| ≤ 0.95; no perfectly correlated case run.
