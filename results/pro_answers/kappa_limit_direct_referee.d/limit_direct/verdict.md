# Referee verdict: limit-direct enclosure (dense Llama, out.weight / final norm.weight)

Scripts and logs: results/pro_answers/kappa_limit_direct_referee.d/limit_direct/. Own code throughout (`common.py`: my limit recursion, built from
`experiments/models/llama.py` and the engine's `rotary`; `finite.py`: the real `LlamaBlock`s materialised at width n).
Labels: [P] proved here, [N] numerical, [H] heuristic.

## Table

| Claim | Verdict | Evidence / corrected statement |
|---|---|---|
| Setting: recursion = width limit of the engine's dense Llama forward | SURVIVES [P]+[N] | Init law read from the engine's rules (`init_law.py`; tok std 1, every hidden matrix std n^-1/2 = 1/sqrt(fan_in) via `Linear.base_gain`, norm gains 1, at default base constants). With it: v independent of (q,k) given z, so the value integral is exact; W_o's independent columns kill cross-channel terms, giving E[A C A^T] averaged over the 4 query heads of one KV group (the 1/4 sum only cuts variance: by exchangeability it equals E[A_1 C A_1^T]); QK-norm gives q~, k~ of norm 8, and the scores are /8; SwiGLU gives C_ab E[silu silu](C_ab) = Σ a_k² c^(k+1); residual = K + branch (the cross term with independent W_o / W_2 is O(n^-1/2)). eps terms are relative 1e-7 (a listed gap). Finite width (real blocks, 400 seeds at n=1024 and 120 at n=4096) against my limit: K~ HS block (u ≥ 15) rms z 1.03 / 0.90, mean bias 9.6e-4 → 1.2e-4, Σ K~_HS 4.857 → 4.400 vs limit 4.335 (`analyze_4096.log`). Caveat: this holds only at default base init constants; a tuned base std on w1/w3 changes the kernel. |
| SwiGLU numbers a0²=0.042692, a1²=0.25, a2²=0.061546, E silu²=0.355775519817, γ(1)=0.735258, c*=-0.08826 | SURVIVES [N] | mpmath quadrature: 0.0426922228229, 0.25, 0.0615462629016, 0.355775519817352, g'(1)=E silu²+E silu'² = 0.73525787145, root -0.08826205635. The series matches a 2-D quadrature of κ at c = 0.3, -0.5, 0.9 to 1e-12 (`hermite.log`). |
| c_32 = 1.6896 | UNVERIFIED | Not defined in the claims. Not E max_32 64/χ²_64 (1.504) or the other obvious candidates (`c32.log`). If it is a max over correlated positions computed as if independent, it is not a bound for general C. |
| A0 (a) K ≥ 0 | SURVIVES [P] | A ≥ 0, C ≥ 0 ⇒ ACA^T ≥ 0; N keeps signs; g ≥ 0 on c ≥ 0. |
| A0 (b) block autonomy, K_SS = K_HH = R_k for repeat-free rows | SURVIVES [P]+[N] | Att, N and G act within a row block given its own diagonal, and RoPE positions restart in each row. Numerically max|K~_SS − K~_HH| = 2.7e-4, at the MC se (`analyze_1024.log`). |
| A0 (c) support of the cross block | SURVIVES [P]+[N] | Holds pathwise (causal A), and N and G map 0 to 0. Exactly 0 in my run. Note A^H and A^S are dependent (C_HS ≠ 0): the claim needs only the support, not independence. |
| A0 (d) 0 ≤ Y_uv ≤ W_uv(C) | SURVIVES [P] | A_u·, A_v· are probability vectors on a ≤ u, b ≤ v. |
| A0 (e) | SURVIVES [P] | Trivial, and it covers the explicit term only. |
| Theorem 1 (enclosure) | NARROWED | Valid skeleton: given C^, the samples are fresh, so a union bound over layers × entries is legitimate. C^ is exactly PSD with unit diagonal in exact arithmetic (sums of PSD terms, Schur products, congruence by N), so A0(d)'s range applies. The segment between two correlation matrices stays a correlation matrix. The MLP step is correct: \|c\| ≤ 1 gives the tail ≤ t_M, and γ(min(1,\|C^\|+e)) majorises \|g'\| on the segment because γ increases on [0,1]. **Fixes needed:** (i) Maurer–Pontil with ln(2/δ) is one-sided; a two-sided interval costs 2δ', so the bound is 1 − 2·4·2080 δ' unless δ' is per side. (ii) [N]'s mixed monotonicity is valid only where the lower end K^_ab − E_ab ≥ 0. Otherwise intersect the box with K ≥ 0 (A0(a)), or use true interval division. Small HS entries (e.g. K~[H31,S31] = 3.9e-3) will hit this. (iii) γ must include its series tail Σ_{k≥M}(k+1)a_k² x^k; a truncated γ is a lower bound. (iv) The probability budget omits the sampled z (A3: mean + 3se is not a bound), the estimate of E_{C^}Z² inside θ, the Monte Carlo over targets (Prop. T: 32 i.i.d. Zipf(50304) targets cannot be summed exactly) and the sampled strata. (v) The truncated-pattern remainder needs \|X\| ≤ 2Λ times P(rest); the statement is cut off, so this is unchecked. |
| Prop. F a_out functional | NARROWED (FAILS as written) | From `_Classes.gain` and Adam's sign first step (lr factor n^-1): fdot_{a,c} = −E[sign(G_c) z_a] with G_c ∝ l_c·z_S, l_c = 1_S/K − s_c, so X_ac = sqrt(2/π)(ρ_a(1_S) − ρ_a(1_S/K − s_c)) ≈ sqrt(2/π)(ρ_a(1_S) + ρ_a(s_c)). The written ρ_a(s_c) has the wrong sign and drops the 1/K. With my K~: written form 6.40e-4, corrected 2.2433e-3 (`analyze_1024.log`). Their 2.25e-3 matches only the corrected form, so their code is presumably right and the statement is not. 1_S^T K~_SS 1_S = 207.96 (claimed 208) and λ_min(K~_SS) = 0.5134 (claimed 0.513): SURVIVE [N]. ψ = g/(\|g\|+ε) rather than sign is an unlisted O(ε) approximation. |
| A1 Price form | SURVIVES [N]+[P, sketch] | Rederived term by term (q rows, k cross, k same-row; signs and the 1/2 factors agree). Read "u ↔ v" as applying to the k same-row term only: applying it to the q term too is rejected. Executed check (`check_price.py`; rows of 8, which is size-generic because the derivation is pointwise in the row length): A1's law terms against an independent forward-mode pathwise derivative, 12000 groups, 133 entries, rms z = 1.075, max \|z\| 2.65. Dropping the k-cross term gives rms z 20.2, dropping k-same 11.9, doubling the q term 13.4 (`check_price_law12k_power.log`). |
| A2 constants | UNVERIFIED (arithmetic SURVIVES) | 1 + 64/62 + 8c_32 = 15.55 and 1 + 64/62 + 4c_32 = 8.79 check out. 64/62 = 64 E[1/χ²_64] is right for the q term (Cauchy–Schwarz). c_32 is undefined. |
| A3 (a) | SURVIVES [P] | The widenings +4ρ, +4ρ, +ρ(Σ\|D\|)(Σ\|D\|) cover the explicit C_s dependence: every term is a convex combination. |
| A3 (b) | SURVIVES [P] | For R i.i.d. rows, 1+χ² = Π(1−μ_i²)^(−R/2), with μ the eigenvalues of C^^(−1/2)(C_s−C^)C^^(−1/2). Then −ln(1−x) ≤ x/(1−x) and \|μ\| ≤ \|E\|_F ≤ \|e\|_F/λ_min = α < 1 give exp(160α²/(1−α²)) with R = 320 (256 q rows + 64 k rows; v is integrated out). The Cauchy–Schwarz step is correct for Z ≥ 0. It needs λ_min(C^) > 0 and an upper confidence bound for E Z². |
| A3 (c) | NARROWED | Moments below order 32: correct (1/\|k\|² with χ_64). P(χ²_64 < 16) = 1.329e-10 (`chi2.log`). "At most about 37ρ(1+ρ)" is not a stated constant. A range valid only on an event also needs E[Z·1_{complement}] bounded (via the moments), not just its probability. |
| Non-monotonicity d Att_(2,30)/d C_(3,7) = −2.41e-5 ± 0.25e-5 | SURVIVES (qualitatively) [N] | The explicit term is exactly 0 here; only A1's same-v k term remains. Pathwise, 40000 groups: −2.72e-5 ± 0.41e-5 at my N(K_2) and +4.45e-5 ± 0.43e-5 at C = I (`nonmono.log`). So the sign depends on C, and the claim omits the C it uses. |
| E[a_out \| (15,0)] = 2.2487e-3 ± 5.8e-5 (rerun 2.2523e-3 ± 1.61e-4) | SURVIVES as a numerical value [N]; not an enclosure | My independent recursion (8 × 10⁴ groups per layer, K = 50304 Zipf targets): 2.2395e-3, recursion se 9.4e-7, target-MC se ~9e-6. The particle value 2.32e-3 lies outside the first interval [2.191, 2.307]e-3, which was computed without the law-coverage factor θ. That radius is therefore not a valid enclosure; the rerun's is the one to quote. |
| Theorem L (limit chain) | SURVIVES [H/sketch] | It agrees with finite width at n = 1024 and 4096 (above). The proof is a sketch: it relies on the TP master theorem for a fixed-dimension QK-norm (singular at 0, measure 0) and bounded estimands. |
| Theorem Z | SURVIVES [P] | Follows from A0(c) with empty support. |
| "The three gaps are the only ones" | FAILS | See below. |

## Gaps beyond the three named ones

1. The literal Prop. F sign / 1/K error. It must be stated as X_ac = sqrt(2/π)(ρ_a(1_S) − ρ_a(1_S/K − s_c)).
2. Two-sided Bernstein: factor 2 in the failure probability.
3. The [N] interval when K^_ab − E_ab < 0 (clamp with A0(a)).
4. The γ tail enclosure.
5. Probability budget for every sampled quantity: z, E Z² in θ, the target MC (Prop. T), the sampled strata. Only the attention means are budgeted.
6. A3(c)'s truncation: the expectation on the complement event, and an explicit constant in place of "about 37".
7. c_32's definition, and whether it is valid for correlated positions.
8. Adam's ε ≠ 0: ψ is not sign (O(ε), unlisted).
9. Dependence on default base init constants. A tuned base std changes κ and the variance of v / o.
10. The non-monotonicity claim omits its C.

The claims also skip a_norm / b entirely, and the truncation of the 1023 other patterns is cut off in the statement.
