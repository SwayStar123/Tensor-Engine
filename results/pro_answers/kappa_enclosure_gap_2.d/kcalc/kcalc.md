# kcalc: the key-role part h^K of the second-order Price integrand

    h^K(X; C, δ) := (L^k_δ)² F^h(X; C) + 2 L^k_δ F^h(X; δ),   L^k_δ = ½ Σ_{a≠b} δ_ab ⟨∇_{k_a}, ∇_{k_b}⟩,   F^h(X; M) = A M Aᵀ

Code `kcalc.py` (`h_K`, `Z2_K`, `LkF`, `pathwise_bound`, `path_consts`); scripts and logs `verify_exact`, `check_majorant`,
`sizes`, `slack`, `moments` (`.py` → `.log`), all in this directory, run from the repo root.

| item | status |
|---|---|
| Lemma 1 (softmax derivatives), Lemma 2 (g, Hess, contractions), Prop. 3 (three families) | PROVED; also NUMERICAL to 2e-15 |
| Theorem 4 (exact formula of L^k F, (L^k)² F, h^K) | PROVED (§2); NUMERICAL: error ≤ 1.4e-15 (max-norm), ≤ 6.4e-14 per entry, against nested autograd (§3a) |
| Theorem 5 (majorant Z2^K ≥ \|h^K\| on the Δ-box and the C-box) | PROVED; NUMERICAL: 0 violations, max ratio 0.46 / 0.94 (§3b) |
| Theorem 6 (norm-only bound; on G: Z2^K ≤ 1143.25 ρ² + 3294 ρ³) | PROVED; NUMERICAL: max Z2^K / bound = 0.24 (§3c) |
| Corollary 7 (moments: every order m < 16, uniformly in C; m < 32 for nonsingular C) | PROVED (the m < 32 part uses Anderson's inequality) |
| sharpness of the order 16 at a singular C | OPEN (sketch only, Remark 7.1) |
| typical sizes, slack of the majorant | NUMERICAL (§3d, §3e) |

## 0. Setting and notation

One head (A = A_h), queries fixed; D channels (reference D = 64, √D = 8), T positions in rows of r. For positions a and
queries w: k̂_a = k_a/|k_a|, P_a = I − k̂_a k̂_aᵀ, w_wa = R_aᵀ q~_w (|w_wa| = √D), score s_wa = ⟨w_wa, k̂_a⟩ (|s_wa| ≤ √D),

    g_wa = ∇_{k_a} s_wa,   Hess_wa = ∇²_{k_a} s_wa,   α_wa = s_wa/|k_a|²,   β_a = 1/|k_a|,   r_a = √D/|k_a|,
    G^{wz}_ab = ⟨g_wa, g_zb⟩,   N^w_ab = ⟨k̂_a, g_wb⟩ (N^w_aa = 0),   ν_ab = ⟨k̂_a, k̂_b⟩,   ⟨zb|wa|z'c⟩ := g_zbᵀ Hess_wa g_z'c.

Fix two rows u, v (u = v allowed; same or different row blocks): p = A_u, p' = A_v ∈ R^T (zero outside the causal part of
the row), x_a = e_a − p, y_b = e_b − p'. Indices a, c, e carry weights of p and b, d weights of p'; every sum runs over
all T positions. For a matrix M:

    m_ab = x_aᵀ M y_b,   n_a = x_aᵀ M p',   n'_b = pᵀ M y_b.

At M = C: m_ab is the problem statement's m_uavb, and its "2(ACAᵀ)_uv − (CAᵀ)_av − (CAᵀ)_bv" is −(n_a + n_b).
δ is symmetric with zero diagonal, L = L^k_δ. Everything below holds on the open set where every k_a ≠ 0.

## 1. Statements

**Lemma 1 (softmax derivatives; PROVED).** Let p = softmax(s) on a finite index set (masked entries have p = 0 and are
never differentiated), x_a = e_a − p. For n ≥ 1 and any indices a_1..a_n (coincidences allowed)

    D_n[a_1..a_n] := ∂ⁿp/∂s_{a_1}..∂s_{a_n} = Σ_π (−1)^{|π|−1} (|π|−1)! · Π_{B∈π} ([all a_i, i∈B, equal] p_{a_B}) · Σ_{B∈π} x_{a_B},

π over the set partitions of {1..n}, a_B the common index of block B. In particular D_1[a] = p_a x_a and
D_2[a,c] = [a=c] p_a x_a − p_a p_c (x_a + x_c).

**Lemma 2 (score derivatives; PROVED).** s_wa depends on k_a only, and

    g_wa = P_a w_wa / |k_a|,                       Hess_wa = −α_wa P_a − β_a (g_wa k̂_aᵀ + k̂_a g_waᵀ),               (2.1, 2.2)
    ⟨zb|wa|z'c⟩ = −α_wa (G^{zz'}_bc − N^z_ab N^{z'}_ac) − β_a (G^{zw}_ba N^{z'}_ac + N^z_ab G^{wz'}_ac),             (2.3)
    tr(Hess_wa Hess_zb) = α_wa α_zb (D − 2 + ν_ab²) − 2 α_wa β_b ν_ab N^z_ab − 2 β_a α_zb ν_ab N^w_ba
                          + 2 β_a β_b (ν_ab G^{wz}_ab + N^z_ab N^w_ba).                                              (2.4)

**Proposition 3 (three families; PROVED).** Let Ψ be a C⁴ function of the score array (s_wa), Ψ_{wa,zb,..} its partial
derivatives. Then

    L Ψ  = ½ Σ_{a≠b} δ_ab Σ_{w,z} Ψ_{wa,zb} G^{wz}_ab,
    L² Ψ = ¼ Σ_{a≠b} Σ_{c≠d} δ_ab δ_cd Σ_{w,z,w',z'} Ψ_{wa,zb,w'c,z'd} G^{wz}_ab G^{w'z'}_cd            (i)
         + Σ_a Σ_{b≠a} Σ_{c≠a} δ_ab δ_ac Σ_{w,z,z'} Ψ_{wa,zb,z'c} ⟨zb|wa|z'c⟩                           (ii)
         + ½ Σ_{a≠b} δ_ab² Σ_{w,z} Ψ_{wa,zb} tr(Hess_wa Hess_zb).                                       (iii)

**Row quantities.** For row u (and with primes, p', G^{vv}, ⟨·|v·|·⟩ for row v):

    V_ac = δ_ac G^{uu}_ac p_c,   θ_a = Σ_c V_ac,   ω_a = p_a θ_a,   Ω = Σ_a ω_a,   κ_a = Σ_c δ_ac² (G^{uu}_ac)² p_c,
    Φ_ac = δ_ac p_c Σ_e δ_ae p_e ⟨uc|ua|ue⟩,   χ_ac = δ_ac² p_c ⟨uc|ua|uc⟩,   τ_a = Σ_c δ_ac² p_c tr(Hess_ua Hess_uc),
    c_a = −6 Ω ω_a + 2 p_a θ_a² + 4 p_a Σ_c δ_ac G^{uu}_ac ω_c − p_a κ_a                    [family (i)]
          + 2 p_a Σ_c Φ_ac + 4 Σ_c p_c Φ_ca − p_a Σ_c χ_ac − Σ_c p_c χ_ca                   [family (ii)]
          − p_a τ_a.                                                                         [family (iii)]

**Theorem 4 (exact formula; PROVED, and NUMERICAL to machine precision).** With U_ab = δ_ab G^{uv}_ab and
W_ab = U_ab p_a p'_b, for every matrix M:

    (a)  L A_u = −Σ_a ω_a x_a,          L² A_u = Σ_a c_a x_a.
    (b)  L F_uv(M) = Σ_{a,b} δ_ab p_a p'_b G^{uv}_ab m_ab − Σ_a ω_a n_a − Σ_b ω'_b n'_b.
    (c)  L² F_uv(M) = S + D + D',
    S  = 2 Σ_{a,b} ω_a ω'_b m_ab                                                                              (B)
       + Σ_{a,b} U_ab² p_a p'_b m_ab − 2 Σ_a p_a (Σ_b U_ab p'_b m_ab)(Σ_d U_ad p'_d)
       − 2 Σ_b p'_b (Σ_a U_ab p_a m_ab)(Σ_c U_cb p_c) + 2 (Σ_{a,b} W_ab)(Σ_{a,b} W_ab m_ab)
       + 2 Σ_{a,b} (Σ_d W_ad)(Σ_c W_cb) m_ab                                                                  (D1)
       + Σ_{a,b} δ_ab² p_a p'_b m_ab tr(Hess_ua Hess_vb),                                                     (D4)
    D  = Σ_a c_a n_a                                                                                          (A)
       + 2 Σ_{a,b} δ_ab p_a p'_b G^{uv}_ab [ 2 Σ_c ω_c m_cb + (Ω − θ_a) m_ab − Σ_c V_ac m_cb ]                (C1)
       − 2 Σ_{a,b,c} δ_ab δ_ac p_a p_c p'_b (m_ab + m_cb) ⟨uc|ua|vb⟩                                          (C2)
       + Σ_{a,b} δ_ab² p_a p'_b m_ab ⟨vb|ua|vb⟩ − Σ_{a,b,d} δ_ab δ_ad p_a p'_b p'_d (m_ab + m_ad) ⟨vb|ua|vd⟩, (D3)
    D' = Σ_b c'_b n'_b
       + 2 Σ_{a,b} δ_ab p_a p'_b G^{uv}_ab [ 2 Σ_d ω'_d m_ad + (Ω' − θ'_b) m_ab − Σ_d V'_bd m_ad ]
       − 2 Σ_{a,b,d} δ_ab δ_bd p_a p'_b p'_d (m_ab + m_ad) ⟨vd|vb|ua⟩
       + Σ_{a,b} δ_ab² p_a p'_b m_ab ⟨ua|vb|ua⟩ − Σ_{a,b,c} δ_ab δ_cb p_a p_c p'_b (m_ab + m_cb) ⟨ua|vb|uc⟩
    (D' is D with the two rows exchanged and M transposed), the brackets ⟨·|·|·⟩ and traces given by (2.3), (2.4).
    (d)  h^K_uv(X; C, δ) = (1/H) Σ_h [ L²F_uv(C) + 2 L F_uv(δ) ]_h.

Every summed position carries a softmax weight (a, c, e: p; b, d: p'). (b) at M = C is the sum of the two key terms of
J's integrand (the k-cross term, plus the k-same term and its u ↔ v copy).

**Definition (majorant).** For radii e ≥ 0 (symmetric, zero diagonal), ρ = max e and a centre C^, let L̄¹(m̄, n̄, n̄') and
L̄²(m̄, n̄, n̄') be the right sides of (b) and (c) after the substitutions

    δ_ab → e_ab;   G → |G|;   N → |N|;   α → |α|;   every numerical coefficient → its absolute value, i.e. every
    "−" → "+" ((Ω − θ_a) → (Ω̄ + θ̄_a), and in (2.3) both signs and G − N N → |G| + |N||N|);   tr(·) → |value of (2.4)|;
    m → m̄,  n → n̄,  n' → n̄'      (so ω, θ, Ω, V, κ, Φ, χ, τ, c, U, W become their barred, nonnegative versions).

    w^m_ab = 4ρ,  w^n_a = w^{n'}_b = 2ρ                         (widen = 'rho', as Lemma A3), or
    w^m_ab = |x_a|ᵀ e |y_b|,  w^n_a = |x_a|ᵀ e p',  w^{n'}_b = pᵀ e |y_b|,  |x_a| = p + (1 − 2p_a) e_a   (widen = 'entry'),

    Z2^K_uv(e; X, C^) := (1/H) Σ_h [ L̄²(|m^| + w^m, |n^| + w^n, |n^'| + w^{n'}) + 2 L̄¹(w^m, w^n, w^{n'}) ]_h,

m^, n^, n^' the forms at M = C^. Z2^K = Z2^{K,2} + Z2^{K,3}: Z2^{K,2} = L̄²(|m^|, |n^|, |n^'|) + 2 L̄¹(w) is homogeneous of
degree 2 in e and Z2^{K,3} = L̄²(w^m, w^n, w^{n'}) of degree 3 (ρ counted as degree 1; `Z2_K(parts=True)`).

**Theorem 5 (majorant; PROVED).** For every X with all k_a ≠ 0, every symmetric zero-diagonal Δ with |Δ| ≤ e entrywise
and every symmetric C with |C − C^| ≤ e entrywise (no positivity of C or C^ is used; in particular every correlation
matrix in the box),

    |h^K(X; C, Δ)|_uv ≤ Z2^K_uv(e; X, C^)   for both widenings, and Z2^K(entry) ≤ Z2^K(rho).

**Theorem 6 (norm-only bound; PROVED).** Let D ≥ 3, C^ PSD with |C^_ab| ≤ 1 (a correlation matrix). Let
R₂² := max { r_x r_y : x ≠ y positions of row(u) ∪ row(v) } ≤ R*² := max_x r_x². With k₃ = 2/√D, t₄ = (D−1)/D,
c₄ = 13 + 8k₃ + t₄, b₄ = 31 + 14k₃ + t₄, a₀ = 2c₄ + b₄, a₁ = 4c₄ + 4b₄, for both widenings and every X:

    Z2^K_uv ≤ ρ² R₂⁴ (a₀ + a₁ ρ) + 16 ρ² R₂²  ≤  ρ² R*⁴ (a₀ + a₁ ρ) + 16 ρ² R*².                                  (★K)

D = 64: k₃ = 1/4, t₄ = 63/64, c₄ = 1023/64, b₄ = 2271/64, **a₀ = 4317/64 = 67.453125, a₁ = 205.875**. On
G (all |k_t|² ≥ 16, so R* ≤ 2):

    Z2^K_uv ≤ 1143.25 ρ² + 3294 ρ³   ( ≤ 1144 ρ² (1 + 3ρ);  in the form c₂ ρ² (1 + ρ): c₂^K = 3294 ).

PSD of C^ is used only for the terms (A) (factor 1 + 2ρ instead of 2 + 2ρ) and for Σ p_a p'_b |m^_ab| ≤ 1 (instead of 4).

**Corollary 7 (moments; PROVED).** Let C be any correlation matrix (singular allowed), X ~ N(0, C) per channel, D = 64,
y = 64/χ²₆₄, n ≤ 64 the number of positions of row(u) ∪ row(v).
(a) For every real m with 1 ≤ m < 16 and every integer p with 2m ≤ p < 32:
    ‖Z2^K_uv‖_m ≤ ρ² (a₀ + a₁ρ) (n E y^p)^{2/p} + 16 ρ² (n E y^p)^{1/p}, independent of C. At p = 14, n = 64 (valid for
    m ≤ 7): (64 E y¹⁴)^{1/14} ≤ 1.7824745, so  **E Z2^K ≤ ‖Z2^K‖₂ ≤ 242.84 ρ² + 654.11 ρ³**.
(b) If max_{x≠y} |C_xy| ≤ γ < 1 (true when λ_min(C) > 0), E (Z2^K_uv)^m < ∞ for every m < 32, with
    E (R₂⁴)^m ≤ n(n−1) (1 − γ²)^{−m} (E y^m)².
The worst product of inverse norms is |k_a|⁻² |k_b|⁻² with a ≠ b (from G_ab², ⟨b|a|b⟩ and tr(Hess_a Hess_b)); no
position enters with a power above 2, the total degree is 4. Uniformity over all correlation matrices costs the
factor 2 in the order: at C_ab = ±1 the product is |k_a|⁻⁴, and E |k|^{−4m} < ∞ iff m < 16.

## 2. Proofs

**Lemma 1.** n = 1: ∂_a p_s = p_s([s=a] − p_a) = p_a (x_a)_s. Step: for a term t_π = Π_{i≤j} p_{a_i} · Σ_{i≤j} x_{a_i} with j
blocks (block indices a_1..a_j), ∂_c Π p_{a_i} = (Σ_i [a_i = c] − j p_c) Π p_{a_i} and ∂_c Σ_i x_{a_i} = −j p_c x_c, so
∂_c t_π = Σ_i [a_i = c] t_π − j p_c Π p_{a_i} (Σ_i x_{a_i} + x_c). The first sum puts c into block i (same number of
blocks, same coefficient); the second makes c a new block and multiplies the coefficient by −j:
(−1)^{j−1}(j−1)! · (−j) = (−1)^j j!. These are exactly the partitions of {1..n+1}. ∎

**Lemma 2.** s = ⟨w, k⟩/|k| gives ∇s = w/|k| − ⟨w,k⟩k/|k|³ = P w/|k|, and
∇²s = −(w k̂ᵀ + k̂ wᵀ)/|k|² − s I/|k|² + 3 s k̂k̂ᵀ/|k|²; with w = |k| g + s k̂ this is −(g k̂ᵀ + k̂ gᵀ)/|k| − (s/|k|²)(I − k̂k̂ᵀ),
which is (2.2). (2.3): g_zbᵀ P_a g_z'c = G^{zz'}_bc − N^z_ab N^{z'}_ac and ⟨g_wa, k̂_a⟩ = 0. (2.4): tr(P_a P_b) = D − 2 + ν_ab²;
tr(P_a (g k̂_bᵀ + k̂_b gᵀ)) = 2 gᵀP_a k̂_b = −2 ν_ab ⟨g, k̂_a⟩ for g ⊥ k̂_b (g = g_zb), likewise with a, b exchanged;
tr((g k̂_aᵀ + k̂_a gᵀ)(g' k̂_bᵀ + k̂_b g'ᵀ)) = 2 (ν_ab ⟨g, g'⟩ + ⟨g, k̂_b⟩⟨g', k̂_a⟩) with g = g_wa, g' = g_zb. ∎

**Proposition 3.** Chain rule: ∂_{k_a,i} Ψ = Σ_w Ψ_wa g_wa,i, and for a ≠ b, since g_wa depends on k_a only,
∂_{k_a,i} ∂_{k_b,j} Ψ = Σ_{w,z} Ψ_{wa,zb} g_wa,i g_zb,j; the trace over i = j gives L Ψ. Apply
L = ½ Σ_{c≠d} δ_cd Σ_j ∂_{k_c,j} ∂_{k_d,j} to one summand f · G, f = Ψ_{wa,zb} (a function of the scores), G = G^{wz}_ab
(a function of k_a, k_b only), a ≠ b, c ≠ d:

    Σ_j ∂_{c,j} ∂_{d,j} (f G) = (Σ_j ∂_{c,j}∂_{d,j} f) G + ⟨∇_c f, ∇_d G⟩ + ⟨∇_d f, ∇_c G⟩ + f Σ_j ∂_{c,j}∂_{d,j} G,
    Σ_j ∂_{c,j}∂_{d,j} f = Σ_{w',z'} Ψ_{wa,zb,w'c,z'd} G^{w'z'}_cd,          ∇_c f = Σ_{z'} Ψ_{wa,zb,z'c} g_z'c,
    ∇_d G = [d=a] Hess_wa g_zb + [d=b] Hess_zb g_wa,       Σ_j ∂_{c,j}∂_{d,j} G = ([c=a][d=b] + [c=b][d=a]) tr(Hess_wa Hess_zb).

The first term is family (i) with factor ½·½. The cross terms give four sums (d = a, d = b, c = a, c = b); the summand
is invariant under (w,a) ↔ (z,b) and under c ↔ d, so all four are equal to the d = a one, in which c ≠ d means c ≠ a:
¼ · 4 · Σ_{a≠b} Σ_{c≠a} δ_ab δ_ca Σ Ψ_{wa,zb,z'c} g_z'cᵀ Hess_wa g_zb, which is (ii). The last term is
¼ · 2 · Σ_{a≠b} δ_ab² Σ Ψ_{wa,zb} tr(Hess_wa Hess_zb), which is (iii). ∎

**Theorem 4 (a).** Ψ = p (row u only, w = z = u). By Lemma 1, for a ≠ b: D_2[a,b] = −p_a p_b (x_a + x_b), so
L p = −½ Σ δ_ab G_ab p_a p_b (x_a + x_b) = −Σ_a ω_a x_a. For L² p use the partitions that do not merge a with b
(nor c with d):
- (i), D_4[a,b,c,d], a ≠ b, c ≠ d: all singletons −6 p_a p_b p_c p_d (x_a + x_b + x_c + x_d); one merge ({a,c}, {a,d},
  {b,c} or {b,d}; equal contributions) +2 [a=c] p_a p_b p_d (x_a + x_b + x_d); two merges ({a,c}{b,d} or {a,d}{b,c})
  −[a=c][b=d] p_a p_b (x_a + x_b). Hence
  (i) = ¼(−6)(4 Ω Σ_a ω_a x_a) + ¼·4·2 Σ_{a,b,d} p_a V_ab V_ad (x_a + x_b + x_d) − ¼·2 Σ_{a≠b} δ_ab² G_ab² p_a p_b (x_a + x_b)
      = −6Ω Σ_a ω_a x_a + 2 Σ_a p_a θ_a² x_a + 4 Σ_b (Σ_a ω_a V_ab) x_b − Σ_a p_a κ_a x_a,   Σ_a ω_a V_ab = p_b Σ_a δ_ab G_ab ω_a.
- (ii), D_3[a,b,c], b ≠ a, c ≠ a: 2 p_a p_b p_c (x_a + x_b + x_c) − [b=c] p_a p_b (x_a + x_b). With ⟨ub|ua|uc⟩ symmetric
  in (b,c): (ii) = 2 Σ_a p_a (Σ_b Φ_ab) x_a + 4 Σ_b (Σ_a p_a Φ_ab) x_b − Σ_a p_a (Σ_b χ_ab) x_a − Σ_b (Σ_a p_a χ_ab) x_b.
- (iii) = −½ Σ δ_ab² p_a p_b (x_a + x_b) tr(Hess_ua Hess_ub) = −Σ_a p_a τ_a x_a.
The coefficient of x_a is c_a. ∎

**Theorem 4 (b), (c).** L is a second-order operator with constant coefficients in the k variables, so for smooth f, g

    L(fg) = (Lf) g + f (Lg) + Γ(f,g),                     Γ(f,g) := Σ_{a≠b} δ_ab ⟨∇_{k_a} f, ∇_{k_b} g⟩,
    L²(fg) = (L²f) g + 2 (Lf)(Lg) + f (L²g) + 2 Γ(Lf, g) + 2 Γ(f, Lg) + Γ₂(f,g),
    Γ₂(f,g) := Σ_{a≠b} Σ_{c≠d} δ_ab δ_cd Σ_{i,j} (∂_{a,i} ∂_{c,j} f)(∂_{b,i} ∂_{d,j} g)

(apply L to each of the three terms of L(fg); L commutes with ∇, so L Γ(f,g) = Γ(Lf,g) + Γ(f,Lg) + Γ₂(f,g)).
Take f = A_us, g = A_vt and sum against M_st (valid also for u = v):
- (b): the three terms are −Σ_a ω_a n_a, −Σ_b ω'_b n'_b and Σ_{a≠b} δ_ab p_a p'_b ⟨g_ua, g_vb⟩ x_aᵀ M y_b (∇_{k_a} A_u = p_a x_a g_uaᵀ).
- (A): (L²A_u)ᵀ M A_v = Σ_a c_a n_a, and its mirror. (B): 2 (L A_u)ᵀ M (L A_v) = 2 Σ ω_a ω'_b m_ab.
- (C): L A_u = ½ Σ_{c≠e} δ_ce D_2[c,e] G^{uu}_ce, so
  ∇_{k_a} (L A_u) = ½ Σ_{c≠e} δ_ce G^{uu}_ce D_3[c,e,a] g_ua + Σ_{e≠a} δ_ae D_2[a,e] Hess_ua g_ue.
  With D_3[c,e,a] = 2 p_c p_e p_a (x_c + x_e + x_a) − [c=a] p_a p_e (x_a + x_e) − [e=a] p_a p_c (x_a + x_c) (c ≠ e):
  ½ Σ δ_ce G_ce D_3[c,e,a] = p_a [ 2 Σ_c ω_c x_c + (Ω − θ_a) x_a − Σ_c V_ac x_c ]. Pairing with ∇_{k_b} A_v = p'_b y_b g_vbᵀ:
  Γ_M(L A_u, A_v) = Σ_{a,b} δ_ab p_a p'_b G^{uv}_ab [2 Σ_c ω_c m_cb + (Ω − θ_a) m_ab − Σ_c V_ac m_cb]
                    − Σ_{a,b,c} δ_ab δ_ac p_a p_c p'_b (m_ab + m_cb) ⟨uc|ua|vb⟩; twice this is (C1) + (C2).
- (D): ∂_{a,i} ∂_{c,j} A_u = D_2[a,c] g_ua,i g_uc,j + [a=c] D_1[a] (Hess_ua)_ij, likewise for A_v with (b,d). The four
  products give: D_2[a,c]ᵀ M D_2'[b,d] G^{uv}_ab G^{uv}_cd, which with
  D_2[a,c]ᵀ M D_2'[b,d] = [a=c][b=d] p_a p'_b m_ab − [a=c] p_a p'_b p'_d (m_ab + m_ad) − [b=d] p_a p_c p'_b (m_ab + m_cb)
  + p_a p_c p'_b p'_d (m_ab + m_ad + m_cb + m_cd) sums to (D1); [a=c] D_1[a]ᵀ M D_2'[b,d] g_vbᵀ Hess_ua g_vd, which is
  (D3); its mirror [b=d] D_2[a,c]ᵀ M D_1'[b] g_uaᵀ Hess_vb g_uc (last line of D'); and [a=c][b=d] p_a p'_b m_ab
  tr(Hess_ua Hess_vb), which is (D4). ∎

Families and copy splits (copy 1 = row u, copy 2 = row v; "(j, 4−j)" = number of score derivatives on each copy):
(i) (4,0)/(0,4): c^{(i)} in (A); (3,1)/(1,3): (C1); (2,2) with each δ-pair inside one copy: (B); (2,2) with each δ-pair
across the copies: (D1). (ii) (3,0)/(0,3): c^{(ii)}; (2,1)/(1,2): (C2) and (D3). (iii) (2,0)/(0,2): c^{(iii)}; (1,1): (D4).
The same expansion summed blindly over all 2⁴ + 2³ + 2² copy assignments is `verify_exact.family_formula`.

**Theorem 5.** After inserting (2.3) and expanding the brackets, (b) and (c) are polynomials P¹, P² with integer
coefficients in the variables δ_ab, p, p', G, N, α, β and the traces tr(·) (each kept as one variable), linear in
(m, n, n'). L̄¹, L̄² are the same polynomials with every coefficient replaced by its absolute value. For any polynomial,
|P(z)| ≤ P̄(z̄) whenever |z_i| ≤ z̄_i. Here |Δ_ab| ≤ e_ab; p, p', β ≥ 0; and for M = C:
|m_ab(C)| ≤ |m^_ab| + |x_aᵀ(C − C^) y_b| ≤ |m^_ab| + |x_a|ᵀ e |y_b| ≤ |m^_ab| + ρ ‖x_a‖₁ ‖y_b‖₁ ≤ |m^_ab| + 4ρ, and likewise
|n_a(C)| ≤ |n^_a| + |x_a|ᵀ e p' ≤ |n^_a| + 2ρ, |n'_b(C)| ≤ |n^'_b| + 2ρ; for M = Δ the same bounds without the centre term.
So |L²F_uv(C)| ≤ L̄²(|m^| + w, ..) and |L F_uv(Δ)| ≤ L̄¹(w), per head; average over heads. L̄ is nondecreasing in (m̄, n̄, n̄')
and the entry widths are below the rho widths, hence Z2^K(entry) ≤ Z2^K(rho). ∎

**Theorem 6.** F1: |g_wa| ≤ r_a, so |G^{wz}_ab| ≤ r_a r_b and |N^w_ab| ≤ r_b. Every G or N below is multiplied by an e
with the same index pair, so only pairs x ≠ y occur and each such factor is ≤ ρ R₂² (R = R₂ from here on).
(H1) the barred bracket ⟨zb|wa|z'c⟩‾ := |α_wa| (|G^{zz'}_bc| + |N^z_ab||N^{z'}_ac|) + β_a (|G^{zw}_ba||N^{z'}_ac| + |N^z_ab||G^{wz'}_ac|)
≤ k₃ r_a² r_b r_c. Proof: s_wa = √D cos θ, so |α_wa| = |cos θ| r_a²/√D and β_a |g_wa| = sin θ r_a²/√D. With
ξ_b = |P_a g_zb|, ζ_b = |N^z_ab| (ξ_b² + ζ_b² = |g_zb|² ≤ r_b²; write ξ = |g| cos φ, ζ = |g| sin φ) and
|G^{zw}_ba| = |⟨P_a g_zb, g_wa⟩| ≤ ξ_b |g_wa|, the bracket is ≤ (r_a²/√D) |g_zb||g_z'c| f,
f = |cos θ|(1 + sin φ_b sin φ_c) + sin θ sin(φ_b + φ_c) ≤ |cos θ| (3 − cos ψ)/2 + sin θ sin ψ (ψ = φ_b + φ_c)
≤ (3/2)|cos θ| + (1 − ¾ cos² θ)^{1/2} ≤ 2 (increasing in |cos θ|).
(H2) |tr(Hess_wa Hess_zb)| ≤ ‖Hess_wa‖_F ‖Hess_zb‖_F ≤ t₄ r_a² r_b²: P_a and g k̂ᵀ + k̂ gᵀ are trace-orthogonal, so
‖Hess_wa‖_F² = α²(D−1) + 2β²|g|² = (D/|k_a|⁴)((D−1) cos² θ + 2 sin² θ) ≤ D(D−1)/|k_a|⁴ for D ≥ 3.
(F3, gap 1) for PSD C^ with |C^| ≤ 1: Σ_a p_a |n^_a| ≤ Σ_a p_a (x_aᵀC^x_a)^{1/2} (p'ᵀC^p')^{1/2} ≤ (1 − pᵀC^p)^{1/2} ≤ 1 and
Σ_{a,b} p_a p'_b |m^_ab| ≤ 1; hence Σ_a p_a n̄_a ≤ 1 + 2ρ and Σ_{a,b} p_a p'_b m̄_ab ≤ 1 + 4ρ =: μ (both widenings).
Row quantities: θ̄_a ≤ ρR², ω̄_a ≤ ρR² p_a, Ω̄ ≤ ρR², V̄_ac ≤ ρR² p_c, κ̄_a ≤ ρ²R⁴, Φ̄_ac ≤ ρ² k₃ R⁴ p_c, χ̄_ac ≤ ρ² k₃ R⁴ p_c,
τ̄_a ≤ ρ² t₄ R⁴, so c̄_a ≤ p_a ρ² R⁴ [(6 + 2 + 4 + 1) + (2 + 4 + 1 + 1) k₃ + t₄] = c₄ ρ² R⁴ p_a. Then, in units of ρ² R⁴:

| term | bound | uses |
|---|---|---|
| (A) and mirror | 2 c₄ (1 + 2ρ) | c̄_a ≤ c₄ p_a, F3 |
| (B) | 2 μ | ω̄_a ω̄'_b ≤ p_a p'_b, F3 |
| (C1) and mirror | 2 · 2 · (2 + 2 + 1) μ | Σ_a p_a = 1, F3 |
| (C2) and mirror | 2 · 2 · 2 k₃ μ | H1 |
| (D1) | (1 + 2 + 2 + 2 + 2) μ | Ū_ab ≤ ρR² |
| (D3) and mirror | 2 · (1 + 2) k₃ μ | H1 |
| (D4) | t₄ μ | H2 |

Sum: 2c₄(1 + 2ρ) + (31 + 14 k₃ + t₄)(1 + 4ρ) = a₀ + a₁ρ. First-order part: 2 L̄¹(w) ≤ 2 (4ρ · ρR² + 2ρ · ρR² + 2ρ · ρR²)
= 16 ρ² R². The bound is the same for every head (keys are shared), so it holds for the head average. On G, R ≤ 2. ∎

**Corollary 7.** (a) R*² = max of n variables with the law of y (whatever C), so E R*^{2p} ≤ n E y^p and, for
2m ≤ p, ‖R*⁴‖_m = ‖R*²‖_{2m}² ≤ (n E y^p)^{2/p}, ‖R*²‖_m ≤ (n E y^p)^{1/p} (Lyapunov); Minkowski on (★K). E y^p is finite
iff p < 32, so every m < 16 is covered. (b) By (★K) with R₂: R₂^{4m} ≤ Σ_{x≠y} (y_x y_y)^m. Given k_x, the 64 channels
of k_y are N(C_xy k_x, (1 − C_xy²) I); |·|^{−2m} is symmetric with convex superlevel sets, so by Anderson's inequality
E[|k_y|^{−2m} | k_x] ≤ (1 − C_xy²)^{−m} E |z|^{−2m}, z ~ N(0, I₆₄); hence E (y_x y_y)^m ≤ (1 − γ²)^{−m} (E y^m)², finite iff m < 32. ∎

**Remark 7.1 (OPEN: sharpness).** At C_ab = 1 (k_a = k_b, so ν_ab = 1 and N^v_ab = N^u_ba = 0) the 'rho' majorant has
(D4)‾ ≥ e_ab² p_a p'_b · 4ρ · |tr(Hess_ua Hess_vb)|, tr = α_ua α_vb (D − 1) + 2 β_a β_b G^{uv}_ab = |k_a|⁻⁴ × (a function of
directions), which would give E (Z2^K)^m = ∞ for m ≥ 16 if that function is nonzero on a set of positive measure.
Not written out as a proof.

## 3. Numerical checks (all logs in this directory)

**(a) `verify_exact.log` (item 2).** Oracle (O): L^k_δ as ½ ⟨δ ⊗ I, torch.func.hessian in k⟩ applied twice to
k ↦ F_uv(k) written from the definition (no formula of this note). Oracle (R): the family formula of Prop. 3 by brute
force with explicit Hessian matrices and Lemma 1's tensors, all copy assignments (the six instances with r ≤ 3).
8 instances (r ∈ {2,3,4}, D ∈ {4,6}, 1 to 3 heads, random PD correlation C, random δ, random X; T = 2r):

    worst relative errors: {'h_O': '1.21e-15', 'h_R': '1.09e-15', 'L2': '1.36e-15', 'L1d': '1.40e-15', 'L1C': '1.14e-15',
                            'stmt': '1.01e-15', 'blk': '7.29e-16', 'R_O': '7.25e-16', 'ent': '6.35e-14'}

(h_O: `h_K` vs (O), all (u,v); errors are max |difference| / max |reference| over the T × T entries, the largest
absolute difference being 3.3e-16 at max |h^K| = 0.65; ent: the largest per-entry relative error of `h_K` vs (O) over
the entries with |h^K_uv| > 10⁻⁶ max |h^K|; stmt: the problem statement's "k cross + k same (+ u ↔ v)" by
explicit loops vs (O) for L^k F(C); blk: one block of all positions vs row blocks.) Lemma 1 vs nested jacfwd: ≤ 1.9e-15;
(2.1), (2.2) vs autograd: ≤ 4.5e-16 (also at D = 64: 5.6e-17, 1.6e-17). At D = 64, r = 3, 4 heads: `h_K` vs (R) 7.3e-16.
`LkF` vs kcross + ksame of the verified `check_price.price` at r = 8, D = 64, 4 heads, same draws: 1.69e-15.

**(b) `check_majorant.log` (item 5b).** 276 draws (Gaussian at C^, keys rescaled by e^{1.5 N(0,1)}, queries aligned
with a key), ρ ∈ {0.01, 0.1, 1} constant or heterogeneous e, 15 box points each (6 random sign corners of (Δ, C'),
the four uniform corners ±e, corners aligned with sign G^{uu}, one interior point):

    small: r=3 D=4 H=2, 90 draws x 15 corners: max |h_K|/Z2_K = 0.4605 (widen rho), 0.7793 (widen entry), violations 0
    small: r=4 D=6 H=2, 90 draws x 15 corners: max |h_K|/Z2_K = 0.4431 (widen rho), 0.8750 (widen entry), violations 0
    medium: r=4 D=16 H=3, 60 draws x 15 corners: max |h_K|/Z2_K = 0.2772 (widen rho), 0.8351 (widen entry), violations 0
    reference width: r=8 D=64 H=4, 36 draws x 15 corners: max |h_K|/Z2_K = 0.4076 (widen rho), 0.9404 (widen entry), violations 0

max Z2^K(entry)/Z2^K(rho) = 0.971 ≤ 1.

**(c) same log (item 5c).** max Z2^K / (★K with R₂) = 0.2365, with R* 0.2280; on the draws in G, max Z2^K / (★K at R = 2) = 0.0455.

**(d) `sizes.log` (item 5d).** D = 64, 4 heads, two rows of r = 8, C^ = 0.3 I + 0.7 exp(−|i−j|/4) ⊗ [[1, .5], [.5, 1]]
(λ_min = 0.3452), e = ρ (1 − I), N = 300; then Z2^K = ρ² z2 + ρ³ z3 exactly.

    E z2 = E Z2_K(deg 2)/rho^2   [widen rho]       entry-mean    7.1829   max entry   14.1228 +- 0.1088 at (u,v)=(7,7)
       of which |.|-form of (L^k)^2 F(C^)          entry-mean    1.0363   max entry    3.3235 +- 0.0417 at (u,v)=(7,7)
       of which bound of 2 L^k F(Delta)            entry-mean    6.1466   max entry   10.7993 +- 0.0686 at (u,v)=(7,7)
    E z3 = E Z2_K(widening)/rho^3 [widen rho]      entry-mean   35.6883   max entry   85.7945 +- 1.0942 at (u,v)=(7,7)
    E z2                          [widen entry]    entry-mean    4.4855   max entry   10.0910 +- 0.0855 at (u,v)=(7,7)
    E z3                          [widen entry]    entry-mean   19.4565   max entry   51.9450 +- 0.6863 at (u,v)=(7,7)
    E |h_K(C^, rho * signs)|/rho^2                 entry-mean    0.1799   max entry    0.5458 +- 0.0101 at (u,v)=(7,7)
    E |h_K(C^, rho (1 - I))|/rho^2                 entry-mean    0.0296   max entry    0.2224 +- 0.0027 at (u,v)=(2,2)
    rho=0.01  widen rho  : E Z2_K/rho^2 entry-mean   7.5398 max  14.9807;  sqrt(E Z2_K^2)/rho^2 entry-mean   7.6122 max  15.1230;  max over samples and entries  23.2838
    rho=0.01  widen entry: E Z2_K/rho^2 entry-mean   4.6801 max  10.6104;  sqrt(E Z2_K^2)/rho^2 entry-mean   4.7280 max  10.7298;  max over samples and entries  16.9273
    rho=0.03  widen rho  : E Z2_K/rho^2 entry-mean   8.2535 max  16.6966;  sqrt(E Z2_K^2)/rho^2 entry-mean   8.3410 max  16.8748;  max over samples and entries  26.7102
    rho=0.1   widen rho  : E Z2_K/rho^2 entry-mean  10.7517 max  22.7023;  sqrt(E Z2_K^2)/rho^2 entry-mean  10.8945 max  23.0127;  max over samples and entries  38.7025
    rho=0.1   widen entry: E Z2_K/rho^2 entry-mean   6.4312 max  15.2855;  sqrt(E Z2_K^2)/rho^2 entry-mean   6.5153 max  15.5150;  max over samples and entries  26.2483

Z2^K is concentrated (√E Z² ≈ 1.01 E Z). The norm-only bound (★K) at the mean R*² = 1.40 is 155 ρ² + 405 ρ³, about 20
times the sampled mean, and the on-G constant 1143 about 80 to 160 times: use (★K) only for ranges and tails.
One sample at r = 32 (T = 64): entry-mean z2 8.76, z3 53.2, max entry z2 17.4, z3 141.8 (no growth with r seen; one draw only).

**(e) `slack.log` (diagnostic).** At entry (7,7), C' = C^: the maximum of |h^K| over the 2²⁸ sign corners
Δ = ρσ (1-flip local search; equal to the exhaustive maximum on the two draws checked) has mean 1.03 ρ² over 24 draws,
against mean Z2^{K,2} = 14.5 ρ² (rho) / 10.5 ρ² (entry): the majorant is 10 to 14 times above the corner supremum.
76% (entry (7,7)) to 86% (entry mean) of z2 is the triangle bound of 2 L^k_Δ F(Δ). Reason: for u = v, (b) reads
L F_uu(Δ) = Σ_{a,b} Δ_ab p_a p_b G^{uu}_ab [Δ_ab − 2(Δp)_a − 2(Δp)_b + 3 pᵀΔp]; the coefficients 1 − 2 − 2 + 3 cancel for
Δ ∝ 1 − I, while any termwise absolute value counts 1 + 2 + 2 + 3 = 8. A sharper Z2 needs a bound of the quadratic form
in Δ as a whole (not attempted).

**Cost.** `Z2_K` and `h_K`: per head O(T² r²) elementwise work and memory plus O(T² r³) in matrix products; measured
(one thread, 4 heads) 0.04 s and 0.05 s per sample at T = 16, 7.4 s and 6.2 s at T = 64. Not O(T³): |G^{uv}_ab| and |m^_ab|
are kept exactly, as in Z's T3. Replacing |G^{wz}_ab| ≤ |g_wa||g_zb|, |m^_ab| ≤ (x_aᵀC^x_a)^{1/2}(y_bᵀC^y_b)^{1/2} and (H1), (H2)
factorises every sum into products of T × T matrices (O(T³) per head); the proof of (★K) would go through unchanged.
This variant is not implemented and not tested.

## 4. Not covered here

- Validity of the second-order Price identity (regularity at k_a = 0, integrability) and the query-role and mixed
  terms: other workers. This note gives the pointwise identity and domination off {some k_a = 0}.
- E Z2^K at r = 32 was not sampled (one draw for timing only).
- Remark 7.1 (sharpness of order 16) and the factorised O(T³) variant are not proved / not implemented.
