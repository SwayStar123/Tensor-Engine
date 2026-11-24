# Gap 1: proofs (Lemma G1 a–e)

Scripts and logs: `results/pro_answers/kappa_limit_direct_referee.d/gaps/work/gap1_numerics.py`, `gap1_numerics.log` (mpmath.iv, 60 digits,
outward-rounded intervals; every number below is the upper end of a printed interval, rounded up).
Source check: Maurer & Pontil 2009 (arXiv 0907.3740, `Maurer & Pontil 2009 (arXiv:0907.3740)`, text `work/mp.txt`).

| part | status |
|---|---|
| (a) | PROVED with B(ρ) = 26ρ + 56ρ² (≤ 37ρ(1+ρ) iff ρ ≤ 11/19). The facts listed in the gap only give 58ρ + 56ρ²; the 26 needs the PSD lemma below |
| (b) | PROVED: √M2(ρ) = 11.229ρ + 23.489ρ² |
| (c) | PROVED: P(χ²₆₄ < 16) = 1.329·10⁻¹⁰; 320·P = 4.254·10⁻⁸ |
| (d) | PROVED with ln(2/δ) in place of ln(1/δ). The ln(1/δ) form is OPEN: it does not follow from MP Thm 4, which is already one-sided |
| (e) | PROVED: N_J ≥ ⌈21239.7 + 45744.9 ρ⌉ (with ln(2/δ)) |

## Conventions and the precise definition of Z

Fix a head h and write A = A_h. Fix a row-stochastic A (A_us ≥ 0, Σ_s A_us = 1, support in the causal row
rectangle) and a correlation matrix C (symmetric PSD, C_aa = 1, so |C_ab| ≤ 1). Write A_u for row u as a column
vector. Let e be symmetric with zero diagonal, ρ = max|e_ab|. Put r_a = 8/|k_a| and p_{h,u} = 8/|q_{h,u}|.

For each head, define the summand Φ_h(u,v) as the sum of absolute values of the four terms of J's integrand, with
δ := e and the three widenings:

    Φ_h(u,v) = Σ_{a≠b} |e_ab| A_ua A_vb                                                   (T1)
             + [u≠v] |e_uv| ( |Σ_{s,s'} C_ss' <D_us, D_vs'>| + ρ Σ_s|D_us| Σ_s'|D_vs'| )   (T2)
             + Σ_{a≠b} |e_ab| A_ua A_vb (|m_uavb| + 4ρ) |<g_ua, g_vb>|                      (T3)
             + ½ Σ_{a≠b} |e_ab| A_ua A_ub (|n_uvab| + 4ρ) |<g_ua, g_ub>|,                    (T4)
    n_uvab = 2(ACAᵀ)_uv − (CAᵀ)_av − (CAᵀ)_bv,

    Z_uv = ¼ Σ_{h=1..4} ( Φ_h(u,v) + Φ_h(v,u) ).

This takes "the same with u and v exchanged" to cover all four terms, as the gap writes it. It is the largest
reading of "each bracket by its absolute value per head", because |Σ x_i| ≤ Σ |x_i|, so every bound below also
holds for any coarser placement of the absolute values. If the exchanged copy omits T1, subtract ρ from B.

## Pathwise facts (proved, not assumed)

F1. |q~_u| = |k~_s| = 8, and P_x and R_t have operator norm ≤ 1. Hence |g_ua| ≤ |q~_u|/|k_a| = r_a.

F2. Σ_s |D_us| ≤ p_u. Proof: |D_us| ≤ A_us |k~_s − k̄_u| / |q_u| with k̄_u = Σ_j A_uj k~_j. By Jensen (A_u· is a
probability vector), Σ_s A_us |k~_s − k̄_u| ≤ (Σ_s A_us |k~_s − k̄_u|²)^{1/2}
= (Σ_s A_us |k~_s|² − |k̄_u|²)^{1/2} ≤ (64)^{1/2} = 8.

F3 (PSD lemma). Let x_a = e_a − A_u and y_b = e_b − A_v. Then
- m_uavb = x_aᵀ C y_b;
- n_uvab = −(x_aᵀ C A_v + x_bᵀ C A_v);
- Σ_a A_ua x_aᵀ C x_a = Σ_a A_ua C_aa − A_uᵀ C A_u = 1 − A_uᵀ C A_u ≤ 1 (C PSD).

Consequences, using Cauchy–Schwarz for the PSD form (|xᵀCy| ≤ (xᵀCx)^{1/2} (yᵀCy)^{1/2}) and Jensen
(Σ_a A_ua t_a^{1/2} ≤ (Σ_a A_ua t_a)^{1/2}):

    (F3a)  Σ_{a,b} A_ua A_vb |m_uavb| ≤ (Σ_a A_ua (x_aᵀCx_a)^{1/2}) (Σ_b A_vb (y_bᵀCy_b)^{1/2}) ≤ 1,
    (F3b)  Σ_{a,b} A_ua A_ub |n_uvab| ≤ 2 Σ_a A_ua |x_aᵀ C A_v| ≤ 2 (A_vᵀCA_v)^{1/2} · 1 ≤ 2,

using A_vᵀ C A_v ≤ (Σ_b A_vb)² max|C| = 1.

## (a) PROVED: B(ρ) = 26ρ + 56ρ²

General pathwise bound, with no event assumed. Let R*² = max_a r_a² over the positions of row(u) ∪ row(v).
- T1 ≤ ρ (Σ_a A_ua)(Σ_b A_vb) = ρ.
- T2 ≤ ρ (1+ρ) Σ_s|D_us| Σ_s'|D_vs'| ≤ ρ(1+ρ) p_u p_v, since |C_ss'| ≤ 1 and by F2.
- T3 ≤ ρ R*² (Σ_{a,b} A_ua A_vb |m| + 4ρ) ≤ ρ(1+4ρ) R*², by F1 and F3a.
- T4 ≤ ½ ρ R*² (Σ_{a,b} A_ua A_ub |n| + 4ρ) ≤ ρ(1+2ρ) R*², by F3b.

The key is shared by all heads (one kv head), so R* is head-independent. Summing:

    Z_uv ≤ 2ρ + ρ(1+ρ)·½ Σ_h p_{h,u} p_{h,v} + 4ρ(1+3ρ) R*².                     (★)

On G we have p ≤ 2 and R*² ≤ 4, so Z_uv ≤ 2ρ + 8ρ(1+ρ) + 16ρ(1+3ρ) = **26ρ + 56ρ² =: B(ρ)**. For u = v, T2
vanishes and the same B holds. Z ≥ 0 by construction.

On the reference value: 26ρ + 56ρ² ≤ 37ρ(1+ρ) exactly when ρ ≤ 11/19, so the reference is valid there and false
as a derived bound beyond it. Whether the true supremum of Z exceeds 37ρ(1+ρ) for large ρ is not decided here. The
reference's 37 = 1 + 4 + 16 + 16 is what one copy of the (u,v) exchange gives when T4's ½ is dropped and
|m|, |n| ≤ 4 are used. Without F3 the correct count is 2(1 + 4 + 16 + 8) = 58 on ρ (Z ≤ 58ρ + 56ρ²).

## (b) PROVED: √M2(ρ) = 11.229ρ + 23.489ρ²

Let y = 64/χ²₆₄. Then E y^p = 32^p Γ(32−p)/Γ(32) = Π_{i=1}^{p} 32/(32−i) for integer p < 32, a rational number.
From (★) and Minkowski in L²:
- ‖p_{h,u} p_{h,v}‖₂ = (E y_u y_v)^{1/2} ≤ ((E y_u² E y_v²)^{1/2})^{1/2} = (E y²)^{1/2} = (512/465)^{1/2} ≤ c₁ := 1.0493214, by
  Cauchy–Schwarz (y_u and y_v are dependent with the same marginal). This also covers u = v.
- ‖R*²‖₂ ≤ ‖max_{t≤64} y_t‖_p ≤ (Σ_t E y_t^p)^{1/p} = (64 E y^p)^{1/p} for every 2 ≤ p < 32 (Lyapunov, then
  max ≤ sum). At p = 14 this gives c₂ := 1.7824745.

Hence ‖Z_uv‖₂ ≤ 2ρ + 2c₁ρ(1+ρ) + 4c₂ρ(1+3ρ) ≤ 11.229ρ + 23.489ρ², and M2(ρ) := (11.229ρ + 23.489ρ²)².
The only Hölder step needed is Cauchy–Schwarz; all moments are finite because the largest power used, 14, is below 32.

## (c) PROVED

P(χ²₆₄ < 16) = P_reg(32, 8) = e⁻⁸ 8³² Σ_{n≥0} 8ⁿ/Γ(33+n). Summing 60 terms in exact rationals, with the geometric
tail bound term₆₀/(1 − 8/93) and e⁻⁸ in iv, gives the enclosure

    P(χ²₆₄ < 16) ∈ [1.32944821909797609919847297419, …298] · 10⁻¹⁰  →  1.33·10⁻¹⁰,

which agrees with mpmath.gammainc. By the union bound over the 320 norms, P(Gᶜ) ≤ 320·P ≤ **4.254·10⁻⁸**.

## (d) PROVED with ln(2/δ); the ln(1/δ) form is OPEN

**Source.** Maurer & Pontil 2009, Theorem 4 (Theorem 11 for independent, not necessarily identically
distributed variables): for n ≥ 2 and i.i.d. Y_i ∈ [0,1], with probability ≥ 1−δ,

    E Y − (1/n)Σ Y_i ≤ √(2 V_n ln(2/δ) / n) + 7 ln(2/δ) / (3(n−1)),
    V_n = (1/(n(n−1))) Σ_{i<j} (Y_i − Y_j)²   (the unbiased sample variance).

This statement is **already one-sided** (`work/mp.txt` l.177–188). Its "2" comes from a union bound over two
one-sided events, Bennett (Thm 3, which has ln(1/δ)) and the variance bound (Thm 10), each at δ/2. The gap's
premise that Thm 4 is two-sided, so a one-sided version takes ln(1/δ), is wrong. I know no published one-sided
empirical-Bernstein bound with ln(1/δ) and these constants. In the zero-variance case the 7/3 constant has
enough slack that I found no counterexample (Bernoulli: failure would need c > 7/3 and c < 1 at once), so the
ln(1/δ) form is OPEN.

**Corrected statement (PROVED).** Let Y_i = Z^(i)_uv 1_G(X^(i)), N ≥ 2, δ ∈ (0,1), and L := ln(2/δ). Then with
probability ≥ 1 − δ,

    E_{C^} Z_uv ≤ mean_i Y_i + √(2 V_N(Y) L / N) + 7 B(ρ) L / (3(N−1)) + √(M2(ρ) · 4.254·10⁻⁸).

Proof.
1. By (a), Y_i ∈ [0, B]. The Y_i are i.i.d. because they are a fixed measurable function of i.i.d. X^(i).
2. Apply MP Thm 4 to Y_i/B ∈ [0,1]. V_N(Y/B) = V_N(Y)/B², so multiplying through by B gives
   E[Z 1_G] ≤ mean Y + √(2V_N(Y)L/N) + 7BL/(3(N−1)).
3. Truncation, an upper bound: E Z = E[Z1_G] + E[Z1_{Gᶜ}], and E[Z1_{Gᶜ}] ≤ (E Z²)^{1/2} P(Gᶜ)^{1/2}
   ≤ √(M2 P(Gᶜ)) by Cauchy–Schwarz, (b) and (c). The term is deterministic and applies in the right direction.

Numerically, √(M2 · 4.254·10⁻⁸) ≤ 2.317·10⁻³ρ + 4.845·10⁻³ρ².

Simultaneity: apply the statement to each of the 2080 entries u ≤ v at level δ/2080 (L = ln(4160/δ)). By the
union bound all hold with probability ≥ 1 − δ. No independence between entries is needed.

## (e) PROVED

We need 7B(ρ)L/(3(N−1)) ≤ 0.05ρ, i.e. N − 1 ≥ (7L/0.15)(26 + 56ρ). At δ = 10⁻³/(2·10⁴) = 5·10⁻⁸ per entry:
- With L = ln(2/δ) = ln(4·10⁷) = 17.5043900, 7L/0.15 = 816.871534, so
  **N_J = ⌈21239.66 + 45744.81 ρ⌉** (for example 21,240 as ρ → 0, 21,698 at ρ = 0.01, 25,815 at ρ = 0.1).
- With the unproved ln(1/δ) one would get ⌈20398.65 + 43933.39 ρ⌉.

The variance term √(2V_N L/N) and the tail term are separate and are not part of this 5%.
