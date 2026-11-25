# qcalc: query-role and mixed parts of the second-order Price integrand

Per head h (A = A_h, q_u = q_{h,u}), for symmetric zero-diagonal δ:

    h^Q(X; C, δ) := (L^q_δ)² F^h(X; C) + 2 L^q_δ L^k_δ F^h(X; C) + 2 L^q_δ F^h(X; δ)  =:  QQ + QK + Qδ.

| item | status |
|---|---|
| Q0 reduction of L^q to one pair; h^Q_uu = 0 | PROVED; NUMERICAL (oracle diagonal ≤ 1.1e-13 absolute, in the case where max |oracle| = 4.1) |
| Q1 closed forms of d, g, ∇²_q s, ∇_q∇_k s | PROVED; NUMERICAL (≤ 9e-16 against autograd) |
| Q3/Q4 exact formula, block form (B) and contracted form (C) | PROVED; NUMERICAL to 5e-14 of the oracle's scale (entrywise relative ≤ 2e-10), three terms separately, 18 cases |
| F4–F8 second-order pathwise facts | PROVED |
| Q5 majorant Z2^Q ≥ \|h^Q\| on the two boxes | PROVED; NUMERICAL (max ratio 1.0000 at sign corners, see §3) |
| Q6 norm-only bound (★★), bound on G: Z2^Q ≤ ρ²(534.75 + 957.25ρ) | PROVED; NUMERICAL (max ratio to (★★) 0.85) |
| Q7 moments: finite for m < 16 uniformly in C; √E(Z2^Q)² ≤ ρ²(57.48 + 105.71ρ) | PROVED |
| sharpness of m < 16 (fails at m = 16 when C_uv = 1) | PROVED for the majorant; for h^Q itself OPEN |
| tightness of the constants 534.75, 957.25 | not claimed (observed on G: ≤ 3.6 % of the bound) |

Files (this directory): `qcalc.py` (module), `verify_autograd.py/.log`, `check_majorant.py/.log`, `typical.py/.log`,
`moments.py/.log`, `cost.py/.log`, `widening_split.py/.log`.

## 0. Notation

D channels, T positions (two rows of r); the reference has D = 64, √D = 8. All statements hold for even D ≥ 4 with
p_u := √D/|q_u|, r_a := √D/|k_a|, c_β := 1/√D, c_f² := (D−1)/D, G := {all |q|², |k|² ≥ D/4}.

    q̂_u = q_u/|q_u|, k̂_a = k_a/|k_a|, P_u = I − q̂_u q̂_uᵀ, P^k_a = I − k̂_a k̂_aᵀ,
    κ_ua = R_uᵀ k~_a,  λ_ua = R_aᵀ q~_u   (|κ_ua| = |λ_ua| = √D),      s_ua = <q̂_u, κ_ua> = <k̂_a, λ_ua>,
    <f>_u = Σ_c A_uc f_c   (softmax mean over row u; sums over c run over the causal positions of u's row),
    d_ua = ∇_{q_u} s_ua,  dc_ua = d_ua − <d>_u,  sc_ua = s_ua − <s>_u,  D_ua = A_ua dc_ua  (the problem's D_ua),
    g_ua = ∇_{k_a} s_ua,
    H_ua = ∇²_{q_u} s_ua,  Hc_ua = H_ua − <H>_u,
    B_ua = ∇_{q_u}∇_{k_a} s_ua    (D×D, (B_ua)_ij = ∂² s_ua / ∂q_{u,i} ∂k_{a,j}),
    V_u = Σ_c A_uc dc_uc dc_ucᵀ,  τ_u = tr V_u,  α_u = Σ_c |D_uc|,
    Γ_uc = dc_uc dc_ucᵀ − V_u + Hc_uc,       W_ua = dc_ua g_uaᵀ + B_ua,
    x^u_a = e_a − A_u (vector over positions),  m_uavb = (x^u_a)ᵀ C x^v_b,  n_uvab = −(x^u_a + x^u_b)ᵀ C A_v,
    Q_uv = Σ_{c,e} C_ce <D_uc, D_ve>,
    ν^v_ua = Σ_e ((x^u_a)ᵀ C)_e D_ve = Σ_e (C_ae − (AC)_ue) D_ve = Σ_e m_uave dc_ve A_ve   ∈ R^D.

<X, Y>_F = Σ_ij X_ij Y_ij. In every product below a vector/matrix index of row u's objects that is contracted with
row v's objects is a q-channel index (trace of L^q); an index contracted between two g/B objects is a k-channel index
(trace of L^k). In B and W the first index is the q-channel, the second the k-channel.

## 1. Statements

**Q0 (reduction).** Let Φ depend on this head's queries only through (q_u, q_v). If u ≠ v, L^q Φ = δ_uv
<∇_{q_u}, ∇_{q_v}> Φ (= δ_uv Σ_i ∂²Φ/∂q_{u,i}∂q_{v,i}); if u = v, L^q Φ = 0. F^h_uv, L^k F^h_uv and L^q F^h_uv are such Φ.
Hence h^Q_uu = 0 and for u ≠ v

    QQ_uv = δ_uv² Σ_{i,j} ∂_{q_u,i} ∂_{q_u,j} ∂_{q_v,i} ∂_{q_v,j} F_uv(C),   QK_uv = 2 δ_uv <∇_{q_u}, ∇_{q_v}> (L^k F(C))_uv,
    Qδ_uv = 2 δ_uv <∇_{q_u}, ∇_{q_v}> F_uv(δ).

Also L^q L^k = L^k L^q, and L² F^h = (L^{q_h} + L^k)² F^h because F^h does not depend on the other heads' queries.

**Q1 (score derivatives).**

    d_ua = P_u κ_ua / |q_u|,                          |d_ua|² = (D − s_ua²)/|q_u|²,
    g_ua = P^k_a λ_ua / |k_a|,                        |g_ua|² = (D − s_ua²)/|k_a|²,
    H_ua = −(d_ua q̂_uᵀ + q̂_u d_uaᵀ)/|q_u| − s_ua P_u/|q_u|²,
    Hc_ua = −(dc_ua q̂_uᵀ + q̂_u dc_uaᵀ)/|q_u| − sc_ua P_u/|q_u|²,
    B_ua = √D P_u R_uᵀ R_a P^k_a / (|q_u| |k_a|).

**Q2 (softmax blocks).** With ξ_ca = δ_ca − A_ua (row u understood) and, for a ≠ b,
ω_{c,ab} = 2 A_ua A_ub − δ_ca A_ub − δ_cb A_ua:

    ∇_{q_u} A_uc = D_uc = A_uc dc_uc,
    ∇²_{q_u} A_uc = A_uc Γ_uc,
    ∇_{k_a} A_uc = A_uc ξ_ca g_ua,
    E^u_{c,a} := ∇_{q_u}∇_{k_a} A_uc = A_uc [ (ξ_ca dc_uc − A_ua dc_ua) g_uaᵀ + ξ_ca B_ua ],
    K^u_{c,ab} := Σ_j ∂_{k_a,j} ∂_{k_b,j} A_uc = A_uc ω_{c,ab} <g_ua, g_ub>                         (a ≠ b),
    G^u_{c,ab} := ∇_{q_u} K^u_{c,ab} = A_uc { [ ω_{c,ab} dc_uc + 2 A_ua A_ub (dc_ua + dc_ub) − δ_ca A_ub dc_ub − δ_cb A_ua dc_ua ] <g_ua, g_ub>
                                              + ω_{c,ab} (B_ua g_ub + B_ub g_ua) }.

**Q3 (exact formula, block form (B)).** For u ≠ v:

    QQ_uv = δ_uv² Σ_{c,e} C_ce <∇²_{q_u}A_uc, ∇²_{q_v}A_ve>_F,
    QK_uv = δ_uv Σ_{a≠b} δ_ab Σ_{c,e} C_ce [ <G^u_{c,ab}, D_ve> + <D_uc, G^v_{e,ab}> + 2 <E^u_{c,a}, E^v_{e,b}>_F ],
    Qδ_uv = 2 δ_uv Σ_{c,e} δ_ce <D_uc, D_ve>.

Factors: the 2 of 2 L^q L^k cancels the ½ of L^k; the 2 on the E-term is the two assignments of the key pair
{a, b} to (row u, row v).

**Q4 (exact formula, contracted form (C)).** For u ≠ v:

    QQ_uv = δ_uv² Σ_{c,e} A_uc A_ve C_ce <Γ_uc, Γ_ve>_F                    (C_ce may be replaced by m_ucve: Σ_c A_uc Γ_uc = 0)
    QK_uv = δ_uv [ S^(u)_uv + S^(v)_uv + 2 X_uv ]
    Qδ_uv = 2 δ_uv Σ_{c,e} δ_ce <D_uc, D_ve>

    S^(u)_uv = Σ_{a≠b} δ_ab A_ua A_ub {   2 Q_uv <g_ua, g_ub>                                               (n,n)
                                         − <dc_ua + dc_ub, ν^v_ua + ν^v_ub> <g_ua, g_ub>                    (AA,n)
                                         − <ν^v_ua + ν^v_ub, B_ua g_ub + B_ub g_ua> },                      (gg,n)
    S^(v)_uv = the same with u and v exchanged (sum over key pairs of row v, ν^u_va),
    X_uv = Σ_{a≠b} δ_ab A_ua A_vb {   m_uavb <dc_ua, dc_vb> <g_ua, g_vb>                                    (A,A)
                                     + m_uavb dc_uaᵀ B_vb g_ua + m_uavb dc_vbᵀ B_ua g_vb                    (A,g),(g,A)
                                     + m_uavb <B_ua, B_vb>_F                                                (g,g)
                                     − <ν^v_ua, dc_ua> <g_ua, g_vb> − <ν^u_vb, dc_vb> <g_ua, g_vb>          (A,m),(m,A)
                                     − (ν^v_ua)ᵀ B_ua g_vb − (ν^u_vb)ᵀ B_vb g_ua                            (g,m),(m,g)
                                     + Q_uv <g_ua, g_vb> }.                                                 (m,m)

The first four lines of X are m_uavb <W_ua, W_vb>_F; lines five and six are −<ν^v_ua, W_ua g_vb> − <ν^u_vb, W_vb g_ua>.
The labels say which factor of the first-order key term the two query gradients (∇_{q_u}, ∇_{q_v}) hit: S^(u) is
2 <∇_{q_u}, ∇_{q_v}> of T4(u) = ½ Σ_{a≠b} δ_ab A_ua A_ub n_uvab <g_ua, g_ub>, X is <∇_{q_u}, ∇_{q_v}> of
T3 = Σ_{a≠b} δ_ab A_ua A_vb m_uavb <g_ua, g_vb>; L^k F(C)_uv = T3 + T4(u) + T4(v) (T3 once).
`qcalc.h_Q_terms` evaluates (C) in O(H T³ D²); `qcalc.h_Q_blocks` evaluates (B) by brute force.

**F4–F8 (pathwise facts; C a correlation matrix in F7, E symmetric with |E_ab| ≤ ρ in F8).**

    F4  |q_u|² τ_u + Var_u(s) = D − |<κ>_u|² ≤ D;  so τ_u ≤ p_u²,  α_u ≤ τ_u^{1/2} ≤ p_u (F2),  ||V_u||_F ≤ τ_u.
    F5  ||H_ua||_F² = (2D + (D−3) s_ua²)/|q_u|⁴ ≤ c_f² p_u⁴;
        ||Hc_ua||_F² = (2 |P_u(κ_ua − <κ>_u)|² + (D−1) sc_ua²)/|q_u|⁴ ≤ (D−1) |κ_ua − <κ>_u|²/|q_u|⁴;
        Σ_a A_ua ||Hc_ua||_F ≤ c_f p_u²;       η_u := Σ_c ||∇²_{q_u} A_uc||_F ≤ 2 τ_u + c_f p_u² ≤ (2 + c_f) p_u².
    F6  ||B_ua||_op ≤ β_ua := √D/(|q_u||k_a|) = c_β p_u r_a;
        ||B_ua||_F = φ_ua := √D (D − 2 + s_ua²/D)^{1/2}/(|q_u||k_a|) ≤ c_f p_u r_a;    γ_ua := |g_ua| ≤ r_a (F1).
    F7  with ψ_ua := ((x^u_a)ᵀ C x^u_a)^{1/2}:  Σ_a A_ua ψ_ua² ≤ 1 (F3),  |m_uavb| ≤ ψ_ua ψ_vb,
        |ν^v_ua| ≤ ψ_ua τ_v^{1/2},   |Q_uv| ≤ α_u α_v,   |Σ_{c,e} C_ce <∇²A_uc, ∇²A_ve>_F| ≤ η_u η_v.
    F8  with E in place of C:  |m^E_uavb| ≤ 4ρ (1−A_ua)(1−A_vb),  |ν^{v,E}_ua| ≤ 2ρ (1−A_ua) α_v,
        |Q^E_uv| ≤ ρ α_u α_v,   |Σ_{c,e} E_ce <∇²A_uc, ∇²A_ve>_F| ≤ ρ η_u η_v.

(F5 is where the dimension cancels: ||P_u||_F² = D−1 is multiplied by s²/|q|⁴ ≤ D/|q|⁴ = p⁴/D.)

**Majorant.** e symmetric, entrywise ≥ 0, zero diagonal, ρ = max e; Ĉ symmetric. Hats denote evaluation at Ĉ.

    Q⁺_uv = |Q̂_uv| + ρ α_u α_v,   n⁺_{v;ua} = |ν̂^v_ua| + 2ρ (1−A_ua) α_v,   m⁺_uavb = |m̂_uavb| + 4ρ (1−A_ua)(1−A_vb),
    a_ua = |dc_ua| γ_ua + β_ua,       w_uavb = a_ua a_vb − β_ua β_vb + φ_ua φ_vb,

    Ŝ_uv = Σ_{a≠b} e_ab A_ua A_ub { |<g_ua, g_ub>| [ 2 Q⁺_uv + (|dc_ua| + |dc_ub|)(n⁺_{v;ua} + n⁺_{v;ub}) ]
                                    + (n⁺_{v;ua} + n⁺_{v;ub})(β_ua γ_ub + β_ub γ_ua) },
    X̂_uv = Σ_{a≠b} e_ab A_ua A_vb { m⁺_uavb w_uavb + n⁺_{v;ua} a_ua γ_vb + n⁺_{u;vb} a_vb γ_ua + Q⁺_uv γ_ua γ_vb },

    Ψ_h(u,v) = e_uv² (1+ρ) η_u η_v + e_uv ( Ŝ_uv + Ŝ_vu + 2 X̂_uv ) + 2 e_uv Σ_{c,e} e_ce |D_uc| |D_ve|,
    Z2^Q_uv(e; X, Ĉ) = (1/H) Σ_h Ψ_h(u,v)                   (= 0 for u = v;  H = 4).

`tight=True` replaces the first term by e_uv² (|Σ Ĉ_ce <∇²A_uc, ∇²A_ve>_F| + ρ η_u η_v) and the last by
e_uv Σ_{c≠e} e_ce |<D_uc, D_ve> + <D_ue, D_vc>| (both smaller or equal; the last is that family's exact supremum
over the Δ-box when Δ_uv = ±e_uv). The degree-2 part of Z2^Q is its value with the three widenings (ρ-terms in
Q⁺, n⁺, m⁺, and the ρ in 1+ρ) removed; the rest is the degree-3 part.
Cost per head and sample, for all (u, v) at once: fast O(T⁴ + T³D) (the T⁴ is scalar: Σ_{a,b} e_ab m⁺_uavb w_uavb;
no Gram of T² D-vectors is formed); tight O(T³D² + T⁴D). Measured: `cost.log`.
`Z2_Q(q, k, C, e, r, tight=False, widen=(1,1,1,1))`; `widen=(0,0,0,0)` returns the degree-2 part (a majorant of
|h^Q(X; Ĉ, Δ)| at the centre only).

**Q5 (majorant).** For every symmetric Ĉ, all symmetric zero-diagonal Δ, E with |Δ| ≤ e, |E| ≤ e entrywise, every X
with nonzero vectors and all u, v:

    | (1/H) Σ_h h^Q_h(X; Ĉ + E, Δ) |_uv  ≤  (1/H) Σ_h ( |QQ_h| + |QK_h| + |Qδ_h| )_uv  ≤  Z2^Q_uv(e; X, Ĉ),

family by family (|QQ_h|_uv ≤ first term of Ψ_h, etc.). The fast QQ term uses |Ĉ_ce| ≤ 1; nothing else about Ĉ and
no positivity of Ĉ or Ĉ + E is used. In particular the inequality holds for every correlation matrix C = Ĉ + E in
the box.

**Q6 (norm-only bound; analogue of gap 1's (★)).** If Ĉ is a correlation matrix, with
R*² = max_a r_a² over the rows of u and v:

    Z2^Q_uv ≤ ρ² (1/H) Σ_h [ c_QQ (1+ρ) p_{h,u}² p_{h,v}² + (a₂ + a₃ ρ) R*² p_{h,u} p_{h,v} + 2 p_{h,u} p_{h,v} ],        (★★)
    c_QQ = (2 + c_f)²,   a₂ = 20 + 16 c_β + 2 c_f²,   a₃ = 38 + 40 c_β + 8 c_f².

D = 64: c_QQ ≤ 8.953003, a₂ = 23.96875, a₃ = 50.875. On G (p ≤ 2, R*² ≤ 4):

    Z2^Q_uv ≤ ρ² (c₂ + c₃ ρ),   c₂ = 16 c_QQ + 16 a₂ + 8 ≤ 534.75,   c₃ = 16 c_QQ + 16 a₃ ≤ 957.25
            ≤ 535 ρ² (1 + 1.79 ρ) ≤ 958 ρ² (1 + ρ).

Without widening: for every correlation matrix C and |Δ| ≤ ρ, |h^Q_h(X; C, Δ)|_uv ≤ ρ² [ c_QQ p_u² p_v² + (a₂ R*² + 2) p_u p_v ]
(≤ 534.75 ρ² on G), because F7 applies to C itself.

**Q7 (moments).** Under N(0, C) for any correlation matrix C (singular allowed), with y = D/χ²_D, D = 64, T = 64:

    ||Z2^Q_uv||_m ≤ ρ² [ c_QQ (1+ρ) (E y^{2m})^{1/m} + (a₂ + a₃ρ) (T E y^P)^{1/P} (E y^m)^{1/m} + 2 (E y^m)^{1/m} ]

for every 1 ≤ m < 16 and every P with m ≤ P < 32; the right side does not depend on C. In particular
√E (Z2^Q_uv)² ≤ ρ² (57.48 + 105.71 ρ) (P = 14). The worst product of inverse norms is |q_{h,u}|⁻² |q_{h,v}|⁻² (same head,
from (L^q)²), which needs E y^{2m} < ∞, i.e. m < 16; the mixed products |q_u|⁻¹|q_v|⁻¹|k_a|⁻¹|k_b|⁻¹ and |q_u|⁻¹|q_v|⁻¹
alone are finite for all m < 32. Sharpness for the majorant: if C_uv = 1 for some u ≠ v, neither first in its row,
with e_uv > 0, then E (Z2^Q_uv)^m = ∞ for m ≥ 16. (If |C_uv| < 1 the QQ part has moments of all orders m < 32, with a
constant that blows up like (1 − C_uv²)^{−m}; not needed, not used.)

## 2. Proofs

**Q0.** L^q = ½ Σ_{u'≠v'} δ_u'v' Σ_i ∂_{q_u',i} ∂_{q_v',i}. A mixed derivative in q_u', q_v' (u' ≠ v') of a function of
(q_u, q_v) vanishes unless {u', v'} = {u, v} and u ≠ v; the two ordered pairs give 2 · ½ δ_uv. F_uv = Σ_{c,e} A_uc M_ce A_ve
with A_u· a function of (q_u, k) only. L^k differentiates in k only and L^q in q only, so L^k F_uv and L^q F_uv again
depend on the queries through (q_u, q_v) only, and the operators (constant coefficients, smooth F away from zero
vectors) commute. For u ≠ v, (L^q)²F_uv = δ_uv² (Σ_i ∂_{q_u,i}∂_{q_v,i})² F_uv. ∎

**Q1.** x ↦ x/|x| has Jacobian P_x/|x|. s_ua = √D q̂_uᵀ Ω k̂_a with Ω = R_uᵀ R_a orthogonal, √D Ω k̂_a = κ_ua,
√D Ωᵀ q̂_u = λ_ua. Hence d_ua = (P_u/|q_u|) κ_ua, g_ua = (P^k_a/|k_a|) λ_ua, B_ua = √D (P_u/|q_u|) Ω (P^k_a/|k_a|), and
|P_u κ|² = D − s². For f(q) = <q, κ>/|q|: ∇f = κ/|q| − <q,κ> q/|q|³,
∇²f = −(κ qᵀ + q κᵀ)/|q|³ − <q,κ> I/|q|³ + 3 <q,κ> q qᵀ/|q|⁵ = |q|⁻² [ −(κ q̂ᵀ + q̂ κᵀ) − s I + 3 s q̂ q̂ᵀ ]; with
κ = P κ + s q̂ this is |q|⁻² [ −(Pκ q̂ᵀ + q̂ (Pκ)ᵀ) − s P ]. The centred form follows by linearity in (d, s). ∎

**Q2.** ∂A_uc/∂s_uj = A_uc (δ_cj − A_uj). (i) ∇_{q_u}A_uc = A_uc Σ_j (δ_cj − A_uj) d_uj = A_uc dc_uc.
(ii) ∂_i (A_uc dc_uc,j) = A_uc dc_uc,i dc_uc,j + A_uc (H_uc − <H>_u)_ij − A_uc Σ_l A_ul dc_ul,i d_ul,j, and
Σ_l A_ul dc_ul d_ulᵀ = V_u because Σ_l A_ul dc_ul = 0. (iii) s_uc depends on k_a only if c = a. (iv) Product rule on
A_uc · ξ_ca · g_ua with ∇_{q_u} ξ_ca = −A_ua dc_ua and ∂_{q_u,i} g_ua,j = (B_ua)_ij. (v) For a ≠ b, g_ua does not depend
on k_b, so ∂_{k_b,j'}∂_{k_a,j} A_uc = g_ua,j g_ub,j' ∂²A_uc/∂s_ua∂s_ub and ∂²A_uc/∂s_ua∂s_ub = A_uc [ξ_cb ξ_ca + A_ua A_ub]
= A_uc ω_{c,ab} (δ_ca δ_cb = 0). (vi) Product rule on A_uc · ω_{c,ab} · <g_ua, g_ub>, with
∇_{q_u} <g_ua, g_ub> = B_ua g_ub + B_ub g_ua. ∎

**Q3.** By Q0 with F_uv = Σ C_ce A_uc A_ve: QQ_uv = δ_uv² Σ C_ce Σ_ij (∂_i∂_j A_uc)(∂_i∂_j A_ve). For any M,
<∇_{q_u}, ∇_{q_v}> F_uv(M) = Σ M_ce <D_uc, D_ve>, which gives Qδ (and the first-order query term). For L^k, with the
symmetry of δ, L^k F_uv = ½ Σ_{a≠b} δ_ab Σ C_ce [ K^u_{c,ab} A_ve + A_uc K^v_{e,ab} + 2 <∇_{k_a}A_uc, ∇_{k_b}A_ve> ]; apply
2 δ_uv <∇_{q_u}, ∇_{q_v}> (∇_{q_u} acts on row-u factors only). ∎

**Q4.** For φ ∈ R^T: Σ_c A_uc ξ_ca φ_c = A_ua <x^u_a, φ> and Σ_c A_uc ω_{c,ab} φ_c = −A_ua A_ub <x^u_a + x^u_b, φ>. With
φ = C A_v resp. the bilinear contraction with C these give L^k F_uv = T3 + T4(u) + T4(v) (the known first-order key
terms). Gradient table: ∇_{q_u} A_ua = A_ua dc_ua; ∂_{q_u,i} g_ua,j = (B_ua)_ij; ∇_{q_u} (x^u_a)_c = −D_uc for every a;
∇_{q_v} (A_v)_e = D_ve. Therefore ∇_{q_v} m_uavb = −ν^v_ua, ∇_{q_u} m_uavb = −ν^u_vb,
Σ_i ∂_{q_u,i}∂_{q_v,i} m_uavb = Q_uv, ∇_{q_v} n_uvab = −(ν^v_ua + ν^v_ub), Σ_i ∂_{q_u,i}∂_{q_v,i} n_uvab = 2 Q_uv.
T3's factors depending on q_u are A_ua, m, g_ua and on q_v are A_vb, m, g_vb: nine terms, listed in X. T4(u)'s
factors depending on q_u are A_ua A_ub, n, <g_ua, g_ub>, and only n depends on q_v: three terms, times the 2 of
2 L^q L^k and the ½ of T4, listed in S^(u). QQ: Q2(ii). (Equivalently, contract (B) over c, e with the two identities
above; `h_Q_blocks` and `h_Q_terms` agree to rounding.) ∎

**F4.** |κ_uc − κ̄|² = <q̂_u, κ_uc − κ̄>² + |P_u(κ_uc − κ̄)|² (κ̄ = <κ>_u) and Σ_c A_uc |κ_uc − κ̄|² = D − |κ̄|²; the two
summands average to Var_u(s) and |q_u|² τ_u. α_u = Σ A_uc |dc_uc| ≤ (Σ A_uc |dc_uc|²)^{1/2} (Jensen). V_u is PSD, so
||V_u||_F ≤ tr V_u. ∎

**F5.** The two parts of H are Frobenius-orthogonal (P_u q̂_u = 0), ||d q̂ᵀ + q̂ dᵀ||_F² = 2|d|² (d ⊥ q̂), ||P_u||_F² = D−1:
||H_ua||_F² = 2|d_ua|²/|q_u|² + (D−1) s_ua²/|q_u|⁴ = (2D + (D−3)s²)/|q|⁴ ≤ D(D−1)/|q|⁴ (s² ≤ D, D ≥ 3). The same
computation for Hc with dc = P_u(κ − κ̄)/|q_u|, sc = <q̂_u, κ − κ̄> gives the stated identity; it is
≤ (D−1)(|P_u(κ−κ̄)|² + sc²)/|q|⁴ since 2 ≤ D−1. Jensen and F4: Σ_a A_ua ||Hc_ua||_F ≤ ((D−1)(D − |κ̄|²))^{1/2}/|q_u|² ≤ c_f p_u².
Finally ||∇²A_uc||_F ≤ A_uc (|dc_uc|² + ||V_u||_F + ||Hc_uc||_F), summed over c: τ_u + τ_u + c_f p_u². ∎

**F6.** P_u, P^k_a, R_uᵀR_a have operator norm ≤ 1. ||P_u Ω P^k_a||_F² = tr(P_u Ω P^k_a Ωᵀ) = tr(P^k_a) − q̂ᵀ Ω P^k_a Ωᵀ q̂
= (D−1) − (1 − (q̂ᵀΩk̂)²) = D − 2 + s²/D ≤ D − 1. ∎

**F7.** m = x_aᵀ C y_b and Cauchy–Schwarz for the PSD form. ν^v_ua = Σ_e m_uave A_ve dc_ve because Σ_e D_ve = 0;
so |ν^v_ua| ≤ ψ_ua Σ_e A_ve ψ_ve |dc_ve| ≤ ψ_ua (Σ_e A_ve ψ_ve²)^{1/2} (Σ_e A_ve |dc_ve|²)^{1/2} ≤ ψ_ua τ_v^{1/2}. |C_ce| ≤ 1 gives
the last two. ∎

**F8.** ||x^u_a||_1 = 2(1 − A_ua) and |xᵀ E y| ≤ ρ ||x||_1 ||y||_1; ν^{v,E}_ua = Σ_e ((x^u_a)ᵀE)_e D_ve with |((x^u_a)ᵀE)_e| ≤ ρ ||x^u_a||_1. ∎

**Q5.** Every term of (C) contains exactly one of the C-linear factors Q, ν, m, or the C_ce of QQ, so
h^Q(X; Ĉ+E, Δ) is (C) with Q̂ + Q^E, ν̂ + ν^E, m̂ + m^E; by F8, |Q| ≤ Q⁺, |ν^v_ua| ≤ n⁺_{v;ua}, |m_uavb| ≤ m⁺_uavb. Take
absolute values term by term in (C) with |Δ_ab| ≤ e_ab, |Δ_uv| ≤ e_uv, Cauchy–Schwarz for every inner product, and F6:
|B_ua g_xb| ≤ β_ua γ_xb, |dc_uaᵀ B_vb g_ua| ≤ |dc_ua| β_vb γ_ua, |<B_ua, B_vb>_F| ≤ φ_ua φ_vb, so
|<W_ua, W_vb>_F| ≤ |dc_ua||dc_vb| γ_ua γ_vb + |dc_ua| γ_ua β_vb + β_ua |dc_vb| γ_vb + φ_ua φ_vb = w_uavb and
|<ν, W_ua g_vb>| ≤ |ν| a_ua γ_vb. This gives |S^(u)_uv| ≤ Ŝ_uv (with |<g_ua, g_ub>| kept exact), |S^(v)_uv| ≤ Ŝ_vu, |X_uv| ≤ X̂_uv, |Qδ| ≤ 2 e_uv Σ e_ce |D_uc||D_ve|,
and |QQ| ≤ e_uv² (|Σ Ĉ <∇²A, ∇²A>| + ρ η_u η_v) ≤ e_uv² (1+ρ) η_u η_v when |Ĉ_ce| ≤ 1; for a general symmetric Ĉ the fast
form needs |Ĉ_ce| ≤ 1, the tight form nothing. The tight Qδ: Σ_{c,e} Δ_ce <D_uc, D_ve> = Σ_{c<e} Δ_ce (<D_uc, D_ve> + <D_ue, D_vc>). ∎

**Q6.** Ĉ is a correlation matrix, so F7 holds at Ĉ. Weights: e_ab ≤ ρ, e_uv ≤ ρ, γ ≤ R*, β ≤ c_β p R*, φ ≤ c_f p R*.
Row sums used: Σ_a A_ua ψ_ua ≤ 1, Σ_a A_ua |dc_ua| = α_u ≤ p_u, Σ_a A_ua ψ_ua |dc_ua| ≤ τ_u^{1/2} ≤ p_u (Cauchy–Schwarz with F3, F4),
Σ_{a,b} A_ua A_vb |m̂| f_a g_b ≤ (Σ A_ua ψ_ua f_a)(Σ A_vb ψ_vb g_b). Coefficients of ρ R*² p_u p_v (degree 2 | degree 3, the
latter from the ρ-parts of Q⁺, n⁺, m⁺ with (1−A) ≤ 1):

| term | degree 2 | degree 3 (×ρ) |
|---|---|---|
| Ŝ: 2Q⁺ \|<g,g>\| | 2 | 2 |
| Ŝ: (\|dc_a\|+\|dc_b\|)(n⁺_a+n⁺_b) \|<g,g>\| : Σ A_aA_b(\|dc_a\|+\|dc_b\|)(ψ_a+ψ_b) ≤ 4τ_u^{1/2}; ρ-part ≤ 4ρα_v·2α_u | 4 | 8 |
| Ŝ: (n⁺_a+n⁺_b)(β_aγ_b+β_bγ_a) : 2c_β p_u R*² · Σ A_aA_b(n⁺_a+n⁺_b) | 4c_β | 8c_β |
| X̂: m⁺ a_ua a_vb − m⁺ β β  = (A,A) + (A,g) + (g,A) | 1 + 2c_β | 4 + 8c_β |
| X̂: m⁺ φ_ua φ_vb | c_f² | 4c_f² |
| X̂: n⁺_{v;ua} a_ua γ_vb and its mirror | 2 + 2c_β | 4 + 4c_β |
| X̂: Q⁺ γ_ua γ_vb | 1 | 1 |

Ŝ: 6 + 4c_β | 10 + 8c_β; X̂: 4 + 4c_β + c_f² | 9 + 12c_β + 4c_f². Ŝ_uv + Ŝ_vu + 2X̂_uv gives a₂ | a₃. QQ: F5.
Qδ: Σ e_ce |D_uc||D_ve| ≤ ρ α_u α_v ≤ ρ p_u p_v. The statement for a correlation matrix C without widening is the same
computation with C in place of Ĉ and ρ-parts absent. ∎

**Q7.** p_{h,u}² = y_{h,u}, r_a² = y_a with y ~ D/χ²_D. Minkowski over heads and terms. ||p_u² p_v²||_m = (E y_u^m y_v^m)^{1/m}
≤ (E y^{2m})^{1/m} (Cauchy–Schwarz; same marginals). Keys are independent of queries:
||R*² p_u p_v||_m = ||R*²||_m ||p_u p_v||_m ≤ (T E y^P)^{1/P} (E y^m)^{1/m} (Lyapunov, max ≤ sum, Cauchy–Schwarz).
E y^p = Π_{i=1..p} 32/(32−i) < ∞ iff p < 32. Numbers: `moments.log`.
Sharpness: the majorant contains ρ e_uv² η_u η_v / H for one head, and η_u = |q_u|⁻² η̃_u(q̂_u, k) with η̃ invariant under
scaling of q_u. If C_uv = 1 then q_v = q_u a.s., |q_u| is independent of (q̂_u, k), and
E (η_u η_v)^m = E |q_u|^{−4m} · E (η̃_u η̃_v)^m with E|q_u|^{−4m} = ∞ for 4m ≥ D = 64. η̃_u > 0 a.s. when u is not first in its
row: Γ_uc q̂_u = −dc_uc/|q_u|, so η_u ≥ α_u/|q_u|, and α_u = 0 forces P_u(κ_uc − κ_uc') = 0 for two positions c ≠ c' ≤ u, a
null event (q̂_u has a density on the sphere and is independent of k; (R_c − R_c') k~ ≠ 0 a.s.). ∎

## 3. Numerical record (all scripts fixed-seed, float64, one thread)

(a) `verify_autograd.log`. Oracle: F^h = A M Aᵀ through QK-norm, RoPE, causal softmax (`qcalc.attention`), L_δ as
½ Σ_m λ_m Σ_i D²_{w_m⊗e_i} (δ = Σ λ_m w_m w_mᵀ, forward-over-forward mode), nested for second order; cross-checked
against the Hessian-trace form (reverse-then-forward) at first order and by L^q L^k = L^k L^q. Sizes (r, D, H) =
(3,4,2), (3,6,2), (4,4,2), (4,6,2), (3,8,2), (5,4,1), three seeds each, generic PD correlation, generic δ, all
entries (both rows, cross-row included). Worst over the 18 cases, max abs error / max |oracle|:

    closed forms d, g, ∇²_q s, B vs autograd (abs)     8.9e-16
    L^q F(C) = δ_uv Σ C_ss' <D_us, D_vs'>               1.9e-14        (first-order query term)
    L^k F(C) = T3 + T4(u) + T4(v)                       1.8e-14        (first-order key terms, T3 once)
    (L^q)² F(C):    (C) 3.2e-14   (B) 3.2e-14   entrywise relative (entries ≥ 1e-6 of the max) 1.7e-10
    2 L^q L^k F(C): (C) 4.8e-14   (B) 4.8e-14   entrywise relative 2.4e-11
    2 L^q F(δ):     (C) 2.4e-14   (B) 2.4e-14   entrywise relative 7.6e-11
    oracle self-checks: L^q L^k = L^k L^q 7.6e-14; forward-forward = Hessian trace 1.9e-14; diagonal u = v ≤ 1.1e-13 (absolute)
    weights of `qcalc.geometry` vs `check_price.weights` (r = 8, D = 64, 4 heads): 6.7e-16
    η_u in closed form (`frob_hess_A_sums`) vs Σ_c ||∇²A_uc||_F from the matrices: 1.1e-16

(b), (c) `check_majorant.log`: 96 configurations ((r,D) ∈ {(3,4), (4,6), (4,16), (8,64)}, C generic / smooth / identity,
e random in [0, 0.2] / constant 0.05, vectors as drawn / rescaled by factors in [e^{−1.1}, e^{1.1}], fast / tight);
per draw 3–5 random sign corners (Δ, E) and a sign-gradient ascent on |h^Q_uv|. Results (max over
all configurations; "PASS", overall max ratio 1.0000, minus one 0.0e+00):

    max |family| / its majorant:        fast: QQ 0.463  QK 0.311  Qδ 0.974  total 0.538  (ascent 0.479)
                                        tight: QQ 0.947  QK 0.444  Qδ 1.000  total 0.697  (ascent 0.679)
    max Z2 / norm-only bound (★★):      fast: QQ 0.099  QK 0.136  Qδ 0.849  head sum 0.138;  tight ≤ fast everywhere
    on G (239 draws): max Ψ_h / (ρ²(c₂ + c₃ρ)) = 0.036

The tight Qδ ratio reaches 1 (rows with two positions, where the sign corner is the maximiser): that term is sharp.

(d) `typical.log`: two rows of r = 8, D = 64, 4 heads, C = 0.7 e^{−|a−b|/6} + 0.3 I
(λ_min = 0.359), e = ρ(1 − I), N = 300 draws (all in G). Then Z2^Q = ρ²(a(X) + ρ b(X)) exactly; over the 240
off-diagonal entries (mean over entries of the expectation | max over entries | max over entries of √E x²):

    fast   a: 0.781 | 1.988 | 2.011      (QQ 0.085 | 0.217,  QK 0.222 | 0.976,  Qδ 0.474 | 0.955)
    tight  a: 0.297 | 1.187 | 1.206      (QQ 0.001 | 0.010,  QK 0.222 | 0.976,  Qδ 0.074 | 0.203)
    b (both): 9.455 | 20.60 | 20.78      (QK 9.370 | 20.39,  QQ 0.085 | 0.217)
    E Z2^Q/ρ²        at ρ = 0.01: fast 0.875 | 2.171, tight 0.392 | 1.371;   at ρ = 0.05: fast 1.253 | 2.906, tight 0.770 | 2.106
    √E(Z2^Q)²/ρ²     at ρ = 0.01: fast 2.197, tight 1.391;                   at ρ = 0.05: fast 2.941, tight 2.136   (max over entries)
    for comparison, h^Q at Δ = 1 − I, C = Ĉ:  E h^Q = −0.048 (mean), max |E h^Q| 0.213, max √E(h^Q)² 0.216
    norm-only bound (★★)/ρ² as ρ → 0: 45.0 | 46.5;   bound on G: 534.75

Standard errors of the entry means ≤ 0.02 (a) and 0.18 (b). The widening part overtakes the degree-2 part at
ρ ≈ a/b ≈ 0.03 (tight) to 0.08 (fast) (entry means). Its split by widened factor (`widening_split.log`, 40 draws, mean |
max over entries): ν 4.15 | 9.18, m 4.06 | 8.94 (of which the φ_ua φ_vb term 2.60 | 5.33), Q 1.12 | 2.29, QQ 0.09 | 0.22.
One draw at the reference size (two rows of 32, `cost.log`): max_uv Z2^Q/ρ² = 4.63 (fast), 2.64 (tight) at ρ = 0.01,
max_uv |h^Q(Δ = e)|/ρ² = 0.255; times per sample (4 heads, one thread, shared machine, two runs): fast 0.7–1.0 s, tight 8–9 s, exact h^Q 15–22 s, peak 1.8 GB.

## 4. Not verified / caveats

- The oracle (`qcalc.attention`) and the formulas (`qcalc.geometry`) are separate code but share the RoPE matrices
  (`rot_mats`, built from `tensor_engine.primitives.rope.rotary`) and the causal mask; the weights agree with
  `check_price.weights` to 7e-16. Nothing checks the formulas at r = 32 directly; they are pointwise identities in
  T and D.
- The Price identity itself (that Φ'' = E h) is not this piece; only the pointwise operators are computed here.
- The constants c₂, c₃ are worst-case sums of termwise bounds; no lower bound on sup Z2^Q/ρ² on G is claimed.
- The sign-corner tests do not reach the supremum of |h^Q| over the boxes for QK (max observed ratio 0.44): the QK
  majorant is valid by proof, its slack is not quantified beyond that.
- The widening treats E and Δ as independent points of the box, as Lemma A3 does. On the Taylor path C_s = Ĉ + sΔ
  the two are tied (E = sΔ); this is not exploited, and the degree-3 part (b ≈ 9.5 on average in §3(d) against
  a ≈ 0.3–0.8) is where the majorant is loosest.
- For h^Q itself (not the majorant) the failure of the 16th moment at C_uv = 1 is OPEN (it needs a lower bound on
  |QQ|, not attempted).
