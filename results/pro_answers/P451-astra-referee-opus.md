# Referee report: P451-astra (short proof of Theorem B ⇒ theorem_T_cond)

Referee: Claude Opus 5.5, hostile read. Read-only; no builds or tests run. Checked against P451.md and the branch
`origin/cl-g10-nonstaged` (`General/Rows.lean`, `Wasserstein.lean`, `General/Moments.lean`, `Univ/OpNormMoments.lean`).

## Overall verdict

**ACCEPT WITH FIXES.** I found no counterexample and no failing step in the core route (§§1–6). Every n-power checks
out. The fixes below are about precision of statements, not mathematics. The mechanism is sound:
- The non-Gaussian third cumulant is **bounded, not cancelled**. It sits in the Taylor remainder (6) as
  a²E[u³(1−r)H''_e(rau)].
- H''_e is computed through the projected likelihood (2). It carries l_e/b² ≤ C n^{−1+2γ}/b² instead of the naive 1/b²,
  because the test φ(x⁰,S) and 1_D are constant on the fibre Y + vQE_e.
- Summing the N = Mn² vectors before taking the norm gives |Σ_e V_{e0}t_e| ≤ ‖[V_{e0}]‖·|t|₂ ≲ Λ^C · n · n^{−1+2γ}/b².
- The prefactor b gives n^{2γ}/b. The integral of sec θ is O(log n).

The givens used (readout_lp_rate, smooth_maxRow, opNorm_moments, lambda_pow_otilde, lemma_trunc_a) sit upstream of
`Rows.lean`, which holds the only `sorry`, so there is no circularity.

## Table

| Section / result | Verdict | Reason |
|---|---|---|
| §1 discretised transport by resampling | ACCEPT WITH FIXES | **Chain:** the Markov chain Z_{i+1} ~ Law(X(t_{i+1}) given U₀, X(t_i)) reproduces every (U, Z_i) law by induction. **Predictable part:** ‖E[ΔX given U₀, X(t_i)]‖_p ≤ h·f(t_i) + h²‖sup\|X''\|‖_p/2. **Martingale part:** the differences are orthogonal, so the L² norm is O(√h); the L^{2p} norm is O(1); interpolation sends the L^p norm to 0. **Hypotheses:** no density is needed. At fixed n, X = S(sinθ T + cosθ G) is C² with polynomial bounds (SmoothPrefix to order 2, T bounded, x⁰ and G Gaussian). Fix: state that only the marked endpoint marginals are exact, that p ≥ 2, and that f is continuous. |
| §2 adaptive conditional law G given transcript = PG + QZ | ACCEPT WITH FIXES | **Structure:** this is Bolthausen-type conditioning. Each MatMul coordinate is the linear functional ⟨Y, e_i hᵀ⟩/√n, or ⟨Y, h e_jᵀ⟩/√n when transposed, with h Borel in (x⁰, previous responses). This covers both orientations, reuse on the matrix's own outputs, OuterNonlin coupling across rows, and zero placeholders (scale 0 is excluded by hnd). P is Borel in (x⁰, S) via skip-zero Gram–Schmidt. Fix: the conditioning σ-algebra is σ(x⁰, T, S), since m₀ = aT. State the lemma abstractly, for a Borel sequence of query maps on histories. |
| §2 identity (1) | ACCEPT | Condition E exp(tG_e − t²/2) = 1 on S. The tail on D follows from the MGF with no independence of D and z_e needed. |
| §2 identity (2) | ACCEPT | Exact. Apply Cameron–Martin on the full G, split G_e = ⟨PE_e, PG⟩ + ⟨QE_e, Z⟩, then complete the square in Z: the shift is (v/b)QE_e and Qh = h. The weight is exp(v z_e/b − v²l_e/(2b²)). The transcript is unchanged under Y + vQE_e for every finite v, by induction over queries: each realised input h at the translated point equals the original one, and QE_e kills every realised measurement row. Fix: F must be a function of (x⁰, Y) only. It is in §5: 1_D⟨φ, J_e⟩. |
| §3 QH = (I−P_U)H(I−P_X), and l_{ij} ≤ (P_U)_ii + (P_X)_jj | ACCEPT | The kernel is {HX = 0, HᵀU = 0}. Left and right projections commute and are Frobenius self-adjoint. l = p_u + p_x − p_u·p_x. |
| §3 truncation, interpolant, uniform moments | ACCEPT WITH FIXES | **Truncation cost:** n^{−A} via the tail moment, then lemma_trunc_a. **Interpolant:** entries aT + bG are Std and InClass with a common envelope, so `drawLaw` of the convolution laws is a valid `EntryLaws`. The n-dependent truncation level is allowed. Fix: write this `EntryLaws` construction and the diagonal device in θ explicitly. |
| §3 leverage event D: sup_θ P(D^c) ≤ C n^{−A} | ACCEPT WITH FIXES | **Gram blocks:** readout_lp_rate on the Gram readouts h^a_α h^b_α of each (w,t) block. Their ket limits are positive definite by hnd, because ketIn includes s_k. Markov then gives λ_min ≥ λ̊/2. **Max entry:** smooth_maxRow plus Markov gives max entry ≤ n^γ. **Conclusion:** (P_X)_jj ≤ 2K s²n^{2γ}/(nλ̊). Only the separate (w,t) Grams are needed, not joint ones. Fix: say that readout_lp_rate is used at constant scalars; its rate Õ(n^{−1/2}) is stronger than the n^{−1/4} used. |
| §4 frame (3) | ACCEPT WITH FIXES | **Fibre:** registers are constant on the fibre, so kernel derivatives are common and J_e(Y + vQE_e) is a polynomial of degree ≤ #MatMuls in v. **Bounds:** I rechecked each piece. The h = 0 synthesis bound is \|DS[Δ]\| ≤ CΛ^C\|Δ\|_F. OuterNonlin averaging preserves ℓ². Degree raising uses Σ_i(Σ_j t_ij d_ij)² ≤ n·max\|d\|²·\|t\|², which gives synth_h ≤ C n^{−h/2} and maxcol_h ≤ C n^{−(h+1)/2}. The transposed case is the same with i and j swapped, and other labels give zero. Fix: state it as one induction over the `gvars` recursion carrying both register and G-var tangents. Λ must take the max over the full row array (registers included) plus Σ_w ‖Y_w/√n‖_op. |
| §5 (4) | ACCEPT | On D: \|v\|B ≤ √C₀ n^{ρ+γ−κ} ≤ √C₀ (this needs b ≥ n^{−1/2+κ} and \|T_e\| ≤ n^ρ). Then L_e ≤ exp(√C₀\|z_e\|/√l), the log-derivatives are bounded by B(\|z_e\|/√l + √C₀) and B², and the conditional sub-Gaussian tail from (1) holds given (x⁰, T). |
| §5 Gaussian IBP and Taylor cancellation (6) | ACCEPT | **IBP:** b·H'_e(y) = E[G_e F] follows from differentiating the density in coordinate e; it works with Borel tests. **Independence:** H_e is a function of (x⁰, T_{−e}) and is independent of u = T_e. **Cancellation:** the constant and linear terms vanish exactly because E u = 0 and E u² = 1 (exact standardisation is essential). I rechecked the remainder algebra: u·x²(1−r) − a·x with x = au. |
| §5 (5): velocity ≤ C(1 + n^{2γ+ε}/b) | ACCEPT WITH FIXES | **Base point:** each H''_e(rx) is evaluated at the same base Y = aT + bG (the real configuration), with v_e = (r−1)aT_e, so 1_D and φ(x⁰, S) are common to all e and the sum over e is legitimate (linearity and Fubini at fixed n). **Exponents:** \|Σ_e V_{eh}t_e\| ≤ ‖[V_{eh}]‖·\|t\|₂ and ‖\|t\|₂‖_{2p} ≤ √N·max‖t_e‖_{2p}, giving n^{(j−h)/2 + γ(2−j)}·b^{j−2} ≤ n^{2γ}/b². The D^c term is n^{1+ε}·P(D^c)^{1/(2p)} = O(1) for A ≥ 2p(1+ε). Duality via bounded tests \|m\|^{p−2}m·1_{\|m\|≤A} is fine. Fix: write the dominating functions for differentiating under the integral, and state that C is uniform in θ via the diagonal device. |
| §6 assembly (B) | ACCEPT | **Integral:** ∫₀^{θ*} sec θ dθ = log((1+a*)/b*) = O(log n). **Endpoint cut:** 1 − a* ≤ b*², so the cut costs √n·b*·n^ε = n^{κ+ε} (Euclidean). **Gluing:** the three marked plans are glued on shared marked points, so the costs add. Dividing by √n gives n^{−1/2+κ+ε}·log n. With κ ≤ δ/4, ρ = γ = κ/4, ε = κ/2: ρ + γ < κ. |
| §6 B ⇒ A | ACCEPT WITH FIXES | **Marginals:** disintegrate the triple plan given x⁰. Because x⁰ is independent of W and G, the conditional marginals equal the specified pushforwards for a.e. x⁰; the exceptional null set is measurable via a countable determining class. **Markov:** take order R with Rδ/2 ≥ M_pow, then C_B = C_R^R. Fix: in Lean, x⁰ ↦ Law(S(x⁰, W)) needs a measurable-kernel proof. |
| §7 interface and whole-row variant | ACCEPT (not needed) | The reduction to `nondegenerate_rows_nongaussian` and `frozen_g10` matches P451 §2. The whole-row variant is consistent: σ(x⁰, rows) = σ(x⁰, S), and the frame already carries register tangents. |
| §8 audit of the old cutoff | NOT REFEREED IN DETAIL | Off the new proof's path. The tail and support claims check (c_op ≤ L·max‖Y‖^{2k}; ‖Y‖ ≤ (nθ_op)^{1/(2k)}). I did not re-derive the derivative H-exponent count. Do not formalise. |
| §9 route checks | ACCEPT | **(b):** ±n^{1/4}v versus δ₀ meets the Theorem B hypotheses at (L/2)n^{−1/2}, yet the tensor distance is n^{−1/4}. **(f):** for Rademacher entries Wx determines W, while the Gaussian conditional variance gives squared cost ≈ n − 1. **(a):** the Wishart HS order n is right. **(d), (e):** fine. These verdicts concern routes, not B. |
| §10 Lean size 5.6–10.5k | ACCEPT WITH CAVEAT | Optimistic. The largest risks: (i) the variable-rank adaptive Gaussian kernel and Borel skip-zero Gram–Schmidt; (ii) the frame induction over `Outer.reg`/`Fin.append` casts; (iii) differentiation under the integral with an indicator and a Borel test; (iv) the convolution `EntryLaws` plus the diagonal device in θ. A 1.5× margin is prudent. Still far below 20k. |

## Stress tests (no break found)

- **y = Wx/√n with Eφ³ ≠ 0, ±1 entries.** P_X = xxᵀ/\|x\|² and l_ij = x_j²/\|x\|². The order-3 term per row i is
  ≈ κ₃·He₂(g_i)·n^{−1/2}/b, which is O(1/b) Euclidean over n rows. This matches the exact 1-D velocity (b/a)(y + score),
  which is O(b) Euclidean, as an upper bound. There is no √n loss: the dead end in P451 §5 was the configuration-wise
  Taylor bound, which this route does not use.
- **A matrix reused on its own output (W(Wx), WᵀWx), ±1 entries.** The conditioning is on T as well as S, so the
  Gaussian residual on the fibre exists for every b > 0. Since b ≥ n^{−1/2+κ}, the lattice regime b → 0 is cut, at
  Euclidean cost n^{κ}. The leverage of X = [x, Wx/√n] is O(n^{−1+2γ}) by hnd.
- **Near-singular Grams.** They put the program outside hnd; D^c has probability n^{−A} only under hnd. That is
  correctly left to `lemma_red`.
- **Unused label, or a label used in one orientation only.** Then l_e = 0 or one-sided, so L_e ≡ 1 or the
  one-sided bound applies. Consistent.

## Required fixes (statement precision only)

1. **§2.** State the adaptive lemma abstractly (Borel query maps on histories) with conditioning on σ(x⁰, T, S). Show
   P is Borel in (x⁰, S). In (2), F depends on (x⁰, Y) only.
2. **§3.** Construct the interpolant `EntryLaws` (convolution laws, Std, InClass envelope) and spell out the
   diagonal device for sup over θ. Use readout_lp_rate at constant scalars.
3. **§4.** Write (3) as one induction over `gvars` carrying register and G-var tangents and both bounds (synthesis
   and max column). Define Λ as the max over all rows plus the scaled op norms.
4. **§5.**
   - State explicitly that the third cumulant is *bounded* in (6) through l_e/b², not cancelled.
   - Give the dominating functions for differentiating under the integral.
   - Fix the Hölder exponents and the choice A ≥ 2p(1+ε).
   - State that the constants are uniform in θ.
5. **§1.** Only the endpoint marked marginals are exact. f is continuous and p ≥ 2.
6. **§6.** Make the measurable-kernel step for B ⇒ A explicit, or implement B directly in `theorem_T` as the answer
   suggests, which removes `exists_cell_coupling` and `lemma_trunc_x0` from the path.

## Safe to formalise vs not

- **Safe** once fixes 1–6 are in the statements: §1, §2 ((1), (2), transcript invariance), §3 (projector, leverage,
  truncation, interpolant), §4 (3), §5 ((4), (6), (5)), §6 (B, and B ⇒ A or B → `theorem_T` directly). Each new
  lemma still needs the adversarial statement review before merging.
- **Not safe / not needed:** §8 (old-cutoff audit, not re-derived), §9 (route verdicts, not theorems), the §7
  leverage-only generalisation beyond hnd (explicitly unasserted).
