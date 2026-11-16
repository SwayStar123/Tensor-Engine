None of the three answers has a wrong step: every formula I could test held, in 291 numpy checks across five scripts. Each check could fail, and every wrong-variant control fired. But taken together they change the engine plan: P110's exact integration only reduces variance, and only P115's limit readout removes the K/V bias. The report is committed as `referee/kappa_estimator/report.md` on `cl-referee-kappa-estimator`, with scripts and raw logs. I also pushed the same commit to this session's branch `claude/referee-kappa-estimator-pt548m`; nothing went to master.

# Referee report: P110 (exact readout integration), P112 (three-width Richardson remainder), P115 (κ estimator at K = 50304)

Scripts are in `referee/kappa_estimator/`, with raw output in `logs/`: `p110_checks.py`, `p112_checks.py`, `p115_estimator.py` (with `toy.py`), `p115_misc.py` and `sign_checks.py`. All five logs end `0 FAIL` (64 + 31 + 105 + 46 + 45 = 291 checks). Each check compares a stated formula with brute force (Monte Carlo over the Gaussian it integrates, exact binomial or Gamma laws, Gauss–Hermite quadrature, finite differences). Each family has a wrong variant as a control, and every control fires. Earlier runs had failures; all were weak controls or float cancellation in my own checks, not errors in the answers, and they were fixed before the final logs.

**Summary.** None of the three answers has a WRONG step. The reconciliation changes the engine plan in the prior report (`p84_p86.md`, change 1), however:

- **P110 is correct, but it integrates the wrong object for the engine.** It integrates the *finite-V* readout exactly. That is a Rao–Blackwell step: it cuts variance by 10–160× here, but it does not change the expectation. So the K/V Wishart bias survives intact; P110 says so itself in (35) and §6. The prompt's premise ("sampling gives a bias, so integrate analytically") is wrong, and P110 correctly refuses it.
- **P115 removes the bias.** It takes the readout's width limit *before* any particles:
  - the residual and Hessian are r₀, H₀ exactly (§1.1);
  - the class-space contractions are exact, (1)–(2);
  - the hidden kernel is estimated by a linear mean and a distinct-index U-statistic.

  I implemented this at K = 50304. It is unbiased at V = 2, 4 and 64 for K = 2 … 50304. The old sampled-readout program's relative bias in the same toy is 1767 at V = 64. Cost: 0.43 s and about 1 MiB of accumulators per replica, with no K-sized array anywhere.
- **P112 is correct and sharp, but its certificate is vacuous at engine scale.** The engine's remainder bound |c₂|/(4V²) cannot be certified from local analyticity (§6.1, §6.3, checked exactly). With a global bound L it can be, but only from V ≳ 10⁷–10⁹, where the truth holds from V ≈ 18.

---

## P110: exact readout integration with the realised residual

Setup: V = 3…16, K = 2…512, strongly nonsymmetric Q, ranks d = 2, 1, 0. Conditional checks use 4·10⁵ draws of R̃ at a fixed F. The Wishart checks condition on z and draw 4·10⁵ Wisharts. (30)–(32) use exact 48-point Gauss–Hermite quadrature at K = 2, 3.

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| Prop. 1: R \| F = M + R̃Π, M = F X†, Π = I − XX† | proved | **CORRECT** | R X = F exactly on every conditioned draw. |
| Lemma 3 / (6)–(7): Cov(Y \| F) with α = tr(QΠQᵀΠ), β = tr(QΠQΠ), cross term MQΠQt (no transposes) | proved | **CORRECT** | Entrywise max relative error 6·10⁻³ and 3·10⁻³ (MC noise). Control α↔β: 0.45 and 0.13. |
| Thm 2 (4)–(5): E[a \| F], E[b \| F] | proved | **CORRECT** | z = 1.2 and 0.8. Control (Qᵀ in α, β and the cross term): z = 162 and 44. |
| Prop. 4 (17)–(18), preprocessing (19)–(21), H-free contractions (22) | proved | **CORRECT** | Equal to (4)–(5) within 2·10⁻¹⁴ for ranks 2, 1, 0. |
| Cost: O(V²) preprocessing, O(K) per logit draw | proved | **CORRECT for one (H, T) pair; GAP for a batch** | See *failing step*. |
| Integrated over F, against raw MC over R, K = 2, 8, 64, 512 | proved | **CORRECT** | All z < 4. Rao–Blackwell (36) variance ratio is 21–161× for a and 10–18× for b. |
| (13)–(14) bounds; E‖R‖⁴_F = KV(KV+2)/V⁴ | proved | **CORRECT** | Pointwise over 3000 draws (max b/bound 0.008). |
| §5 (23)–(29): E_W[WHW] = n(n+1)H + n tr(H) I; A + J/V; B + D₁/V + D₂/V² | proved | **CORRECT** | (29) at fixed z: z = 0.4 and 0.9. Control (drop D₂/V²): z = 750 and 1191. |
| (30)–(32): A, J, B as probability-only forms | proved | **CORRECT** | Quadrature agrees to 10⁻¹². Control (J with 4S₃ in place of 6S₃): off by 0.05. |
| (33)–(35): zero-logit values; relative self-term exactly K/V | proved | **CORRECT** | MC ratio 2.247 vs 1 + K/V = 2.25 (K = 5, V = 4); 4.978 vs 5 (K = 64, V = 16). |
| §6: readout MC is unbiased for the fixed-V model; analytic integration is variance reduction only | proved | **CORRECT** | This refutes the prompt's premise; see the reconciliation. |
| Prop. 7 (37)–(39): α ± β = 2‖sym/skew(ΠQΠ)‖², α ≥ \|β\| | proved | **CORRECT** | 2.8·10⁻¹⁴ over 200 random cases. |
| §8.1–8.2: more conditioned features; cross moments (40) | proved | **CORRECT** | Re-derived (Wick pairings); not run separately. |
| §8.3: a and b depend on R only through J_K R | proved | **CORRECT** | Invariant under R + 1wᵀ to 10⁻⁹. Control: a row-0 shift changes them. |
| Prop. 1 citation ("the Linear Case", arXiv 1710.09285) | — | unverified, irrelevant | The proof is self-contained, so nothing depends on the citation. |

**Failing step (GAP, engine scale).** The O(K)-per-draw formula is for one held-out and one training logit vector. For a step batch, the tangent is ḟ_a = Σ_i R Q_ai Rᵀ r(f_i), so b couples f_a with every training f_i.

- Conditioning on all N_T + N_H = 1024 logit vectors pins R completely once V ≤ 1024 (Π = 0): nothing is left to integrate.
- Conditioning term by term (rank ≤ 3 per (a, i, j) term, via §8.1–8.2) costs O(N_H N_T² K) ≈ 6.7·10¹² per draw at arm (d).

**Corrected statement:** exact realised-residual readout integration is O(V² + K) per pair. Per batch it is O(N_H N_T² K) per logit draw: infeasible at arm (d), and unnecessary for κ∞ (see the reconciliation).

## P112: three-width Richardson remainder

Setup: two-point laws, so every expectation E F(Z̄_n) is an exact binomial sum, for n up to 2·10⁴. The c_k are computed from (1) in exact rationals.

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| Weights (1/3, −2, 8/3); λ_k = (2^k − 6 + 2^{3−k})/3 | proved | **CORRECT** | λ = 1, 0, 0, 1, 7/2, 35/4. These are the engine's `_particle` weights: κ_{2V} − d₁ + (d₀ − 2d₁)/3. |
| Thm 1 (1)–(3): c_k from cumulants | proved | **CORRECT** | x⁶: (15, −30, 16); x⁴: c₂ = 3, c₃ = −2. For G_a: n⁴·remainder − c₅/n → c₄ to 0.2%. Control (no 1/J!): c₂ = 6. |
| Thm 2 (4): \|c_k\| ≤ M[4a(1+a)]^k k!, a = min(p,e)/r | proved | **CORRECT** | G₁ and G_{1/2}, k ≤ 7: max ratio 0.03–0.04. Proof re-derived (Cauchy, L_m ≤ (m−1)!2^{m−1}, (k+J)!/J! ≤ k!2^{k+J}). |
| Thm 3 (11): all-order remainder with the global bound L | proved | **CORRECT** | Holds at n = n₀, 2n₀, 8n₀ for q = 1, 2 (err/bound ≤ 10⁻³). Steps (12)–(20) re-derived. |
| "No threshold from (p, r, M, c₂) alone" (§6.1, needs L) | proved | **CORRECT** (refutes the target as posed) | F_m = x⁴ + (1 − r⁴)(x/r)^{2m}: R₈ = 32, 4·10⁵, 7·10¹², 2·10²⁷ for m = 3, 6, 12, 24, with c₂ = 3 fixed. |
| Cor. 4–5 (22)–(24), sharper (25); Cor. 6 (26)–(28), noise (29) | proved | **CORRECT, vacuous at engine scale** | See the threshold note below the table. |
| §6.2: x⁶ has c₂ = 0 and R_V = 5(3V² − 21V + 28)/V⁵ | proved | **CORRECT** | Exact. |
| §6.3: shrinking radius a_V = 1/(8V); remainder > 3/(4V²) at every V | proved | **CORRECT** | Every even V ≤ 512: min remainder 0.750 ≥ 1021/4096, while the comparator is ≤ 3/16. |
| §7.1 (36): (−1)^k c_k > 0, \|c_k\| ≥ (2k−1)!! a^{−2k} | proved | **CORRECT** | k ≤ 7, a = 1 and ½. Factorial growth is necessary. |
| §7.2 (37): optimal truncation | proved | **CORRECT** | G₁ at n = 200, 400, 800. |
| §7.3 (38)–(40): r⁻⁶ threshold necessary; ratio → 20/(a⁶V) | proved | **CORRECT** | (38) holds at V = 8 … 2048. The comparator last fails at V = 416 (predicted 20/a⁶ = 429, a = 0.6) and V = 2398 (2409, a = 0.45). |
| §5 limitation (x + x⁴, all +1) | proved | **CORRECT** | Trivial. |

Threshold note for Cor. 4–6. Each inequality holds where it is measurable: at V = 32ρ the error is 3.6·10⁻⁸ against B_R = 7·10⁻³, and |ĉ₂ − c₂| ≤ 15C/(2V). But the certified thresholds are far from the truth:

| Function | Certified V ≥ | Comparator actually holds from |
|---|---|---|
| G₁ | 1.5·10⁷ | V = 2 |
| G_{1/2} | 5.6·10⁷ | V = 2 |
| Engine-like normaliser (0.1 + x)^{−½} | 2.6·10⁹ | V = 18 |

For the normaliser at V = 64: 5C/V³ = 1.3·10³, while the true remainder is 5·10⁻⁶, which is 0.16 × |c₂|/(4V²).

**GAP (engine applicability, not an error).** The theorems assume a single mean of *bounded* i.i.d. vectors passed through one analytic F. The engine's particle program differs in three ways:

- its particles are Gaussian (unbounded);
- its nested normalisers make it a V-statistic, not F(Z̄);
- κ_V is a ratio of expectations.

**Corrected statement for the engine:** `_particle`'s remainder |d₀ − 2d₁|/6 = |c₂|/(4V²) stays a Stated assumption. Local analyticity cannot certify it (§6.1, §6.3); a global bound L can, but the certified V is ≳ 10⁷.

## P115: the full-goal estimator

Setup: a one-hidden-layer μP toy whose limit is known exactly (`toy.py`): h = relu(Wx), R ~ N(0, 1/n²), an SGD step on W at lr λn.

- The limit tangent is exactly P115 (22), with k_ai = ⟨x_a, x_i⟩·P(g_a > 0, g_i > 0) (an arcsine closed form).
- Exact particles are Z = w·X.
- The network-curvature term is exactly 0 (relu is piecewise linear in the step).
- Labels are Zipf over K; up to 512 training and 512 held-out tokens.

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| §1.1: κ∞ uses r₀, H₀ exactly; ‖r(f) − r₀‖ ≤ ½‖f‖; row sums of \|H\| ≤ ½ | proved (+ given NC → 0) | **CORRECT** | 2000 random cases. Against the **actual network** (realised r(f), H(f), sampled R) at n = 64…512, K = 4, 16: the three-width extrapolate of E a_n, E b_n matches A, B within 2σ. The finite-n bias is +20% (K = 4) and +69% (K = 16) at n = 64, so the limit is genuinely different. |
| §1.2 (1)–(3): class identities; λ_min(C_D) = 389/393 at D = 512 | proved | **CORRECT** | Exact. |
| §2.1 (5)–(6) = P110 (4)–(5); §2.4 (8)–(9) | proved | **CORRECT** | P115's D₁, D₂ (L_z form) equal P110's (27) pointwise to 4·10⁻¹⁵. |
| §2.2: Q does not determine finite-tape NC; E[rᵀf] = s² E tr H | proved | **CORRECT** | Stein identity by MC (z < 1). |
| §3.1 (10): exchangeability/Laplace reduction to 1-D Gaussian transforms | proved | **CORRECT** | E p₁² at K = 50304: 4.01403·10⁻¹⁰ (Laplace) vs 4.01403·10⁻¹⁰ ± 6·10⁻¹⁶ (MC via S₂). K = 8, 512 also agree. Control (L^K in place of L^{K−1}) fires. |
| §3.2 (11)–(12): event-basis generator identities | proved | **CORRECT** | Finite differences to 10⁻⁵ (ΔS₂, Δp_y, cross term on pᵀq). Control (−2Σ_u in place of −2aΣ_u) fires. |
| (13): K-uniform heat-semigroup remainder | proved | **CORRECT, vacuous at large K** | The bound is 1.5·10³ × E S₂ at K = 50304 (it is not relative to the K^{−q} scale). |
| (15): E C_E ≤ K^{−q′} e^{s²d′²/2}; first-order coefficient | proved | **CORRECT** | (15) is tight: 2.019·10⁻⁵ ≤ 2.051·10⁻⁵. First-order term s²(K−1)/K² matches to 1%. (16) not run. |
| §3.3 (18)–(20): pointwise bounds and truncation | proved | **CORRECT** | 300 random cases (max curvature/bound 0.03). |
| §4.1–4.2 (21)–(26): limit-readout compressed estimator; gain mean, curvature U-statistic | proved | **CORRECT** | Unbiased for K ∈ {2, 8, 64, 512, 50304} × V ∈ {2, 4, 64}: all z < 4, 3000 or 800 replicas each. The streaming form (26) is used throughout. |
| §4.3 (27)–(29): Var Û = 4μᵀΣμ/V + 2trΣ²/(V(V−1)); Var Â; Cov | proved | **CORRECT** | Within 1–2% over 20000 replicas (V = 4, 16). Control (2/V in place of 4/V) fires. |
| §4.4 (30)–(31): range and relative-variance bound | proved | **CORRECT** | Every replica lies in the range; range/B ≈ 250–1300. (31) re-derived. |
| §5.1 (32)–(33): plug-in bias trΣ/V exactly; A₁ = 0 | proved | **CORRECT** | Exact E‖F‖² via trivariate orthant probabilities. (E plug − B)/B at V = 2 is 0.68–0.85 for every K: the relative bias is K-uniform once the readout is in the limit. |
| §5.2 (34)–(36): relative remainder not K-uniform after *finite-V* readout integration | proved | **CORRECT** | MC z < 1; (36) exact. This is P86's affine-in-K bias seen from the other side. |
| §5.3 (37)–(46): smooth-mean c₁, c₂, C₂, C₃; Richardson (43)–(44); ratio coefficients | proved | **CORRECT** | F = sin with an exact characteristic function: V²\|R₂\| = 0.004 ≤ C₂ = 0.067 and V³\|R₃\| = 0.002 ≤ C₃ = 0.050. (46) re-derived. |
| §6.1–6.3: Bernoulli obstruction; U-statistics; collision partition (48); Hoeffding (49); Bernstein optimum (50)–(51) | proved | **CORRECT** | (48) exact for d = 3; the rest re-derived (standard). |
| §6.4 (52)–(54): bounded inverse-normaliser series | proved | **CORRECT** | Mean = truncated series; 0 ≤ bias ≤ bound; variance bound holds (loose: 0.014 ≤ 31). |
| §7.1 (55)–(58): RMSNorm and LayerNorm kernels and tangents | proved | **CORRECT** | Finite differences to 10⁻⁸. |
| §7.2 (59): E‖σG_d‖^{−s} | proved | **CORRECT** | MC z < 1. |
| §7.3 (60)–(65): exact covariance recursions; delta-rule state bound | proved (conditional on independence) | **CORRECT** | Re-derived; not run. |
| §7.4 (66)–(67): Beta–Gamma unbiased normaliser | proved | **CORRECT** | MC. |
| §8.1 (68)–(73): Gaussian regression; sign moments | proved | **CORRECT** | 4·10⁶ draws, 4 correlations; (73) by quadrature to 10⁻⁹. |
| §8.2 (74)–(75): zero gradients need the tie law | proved | **CORRECT** | (75) exact. |
| §8.3 (76)–(77): Hoeffding and margin-density sign bias | proved | **CORRECT** | Bounds hold, loose by 2–10×. |
| §8.4 (78): Edgeworth sign at a local margin | proved (given an Edgeworth bound) | **CORRECT** | Exact Gamma law (skewness 2), V = 16 … 4096, t = 0, 0.5, 1, 2: V·residual ≤ 0.1 and stable. √V·E sign → −0.2660 = −γφ(0)/3. Control (drop the V^{−½} term) fires. |
| (79)–(80): ratio V^{−½} term; half-power extrapolation | proved (conditional) | **CORRECT as conditional; GAP as an engine rule** | (79): √V(κ_V − κ) = 0.267 vs 0.266. At μ = 0, V·error ≤ 4·10⁻⁴. At **fixed** μ = 0.05, V·error grows 9.8 → 17 → 41 → 186, and the extrapolate leaves [−1, 1] (1.159). The hypothesis "fixed a_{½} + O(1/V)" fails uniformly near zero margin. |
| §8.5 (81)–(83): damped Adam bias ≤ σ²/(ε²V); V^{−3/2} term at μ = 0 | proved | **CORRECT** | (83): 0 ≤ r_V ≤ 9a⁴ at V = 4 … 1024. Control (no a³ term) fires at V = 256 and 1024. |
| §9.1 (84)–(86): Poisson–Gamma unbiased normaliser | proved | **CORRECT** | Mean, second moment and E N by MC. |
| §9.2 (87)–(91): randomised telescoping | proved | **CORRECT** | Unbiased (1.0004 ± 0.0003); variance bound holds; E count 21.3 vs 21.7. The count has infinite variance at γ = 3/2, so its sample mean converges slowly. |
| §10.1 (92)–(93): ratio certificate | proved | **CORRECT** | Re-derived. |
| §10.2: Student-t not valid for skewed replicas | proved | **CORRECT** | At R = 32 on a Bernoulli(0.03) law, the "3σ" t-interval misses 38% of the time (nominal 0.27%). |
| §10.3–10.4 (95)–(98): empirical Bernstein; clipping | proved | **CORRECT, vacuous at arm (d)** | Coverage holds (0 misses in 4·10⁴; the bound allows 2.5%). At arm (d) with the certified range (30), e_A/A = 319 and e_B/B = 799, so (92) cannot even be applied. |
| §10.5: rare-label variance 4K | proved | **CORRECT** | Re-derived. |
| §11.1: memory and count table | proved (arithmetic) | **CORRECT** | 32 KiB, 256 KiB, 2 MiB, 0.768 MiB, 24.563 MiB, 16 777 216 and 536 870 912 all reproduced. Measured accumulator: 1.33 MiB (D = 323). |
| §11.2 / "what I would implement" | — | **GAP** | See *failing steps*. |

**Failing steps and corrected statements (P115).**

1. **Target 1, softmax reduction.** The reductions in §3 are correct but unnecessary for κ∞: at the limit the logits are exactly 0 (§1.1). (13) is vacuous relative to the K^{−q} scale; (15) and (16) are the usable ones.
2. **Target 3, normalisers (GAP).** RMSNorm, LayerNorm, MLP and SwiGLU get exact kernel recursions. Attention and the gated delta rule get "exact finite-dimensional integrals": 2·d_head·T-dimensional at T = 256, with no closure. In the particle program, layer ℓ's law depends on S^ℓ, a population statistic estimated from particles and then passed through nonlinear maps. So the particle law is not exact, and P115's unbiasedness theorem (21) does not apply to these architectures as shipped.
   - *Corrected statement:* the estimator is exact or unbiased for the readout and class part, and for every hidden statistic with an exact recursion. Elsewhere it carries an O(1/V) bias whose relative coefficients are K-free (up to O(1/K)).
3. **Target 4, sign (GAP).** (77) is the only bound uniform in the margin, and it needs a margin-density constant C that nothing in the engine certifies. (80) holds only at an exact zero margin or a local margin.
   - *Corrected statement:* keep the engine's refusal of non-linear steps on particle-averaged entries (`_averaged`). Sign and Adam on matrices with a growing dimension are pointwise per particle, so their expectations are sampled without bias (§6.1's distinction); the §8.1 regression formulas apply to them.
4. **Target 5, confidence statement (GAP).** The certified chain (95)+(92) is valid but vacuous at R = 32. The certified range λ²L²/K exceeds B ≈ λ²L²/(K·N_eff) by about N_eff (here 250–1300×). Student-t is heuristic (§10.2, and my 38% miss example).
   - *Corrected statement:* the engine can certify bias, not sampling error, at R = 32. The sampling term stays a Stated normal-approximation assumption, and the training-label randomness must be integrated (below) so that replicas are not rare-event dominated.
5. **Cost (GAP).** §11.1 counts only the aggregation. Feature generation for a 256-token transformer is not costed; with heads as particles, attention probabilities need about 64 × 2 × 256² floats per layer per replica.
   - *Corrected statement:* see the estimator section below.

## Reconciliation

**Finite-V readout vs limit readout.** P110, P115 §2 and P86 are three exact treatments of the *finite-V* readout:

- Sampling R is unbiased for E b_V.
- Integrating R exactly (P110) gives the same mean with lower variance.
- Either way, E b_V = B + trΣ/V + (K/V)·E‖F‖². I derived this identity for the sampled-readout program and checked it against brute force over R at K = 2, 8, 64 (z < 2). Its relative bias is ≥ K/V: **1767 at K = 50304, V = 64** in the toy, the same order as the prompt's 970 for its own model.

Only P115 §1 + §4 removes the K/V term: replace the readout by its limit before introducing particles. Then:

- the realised-residual integration (P110), the softmax reductions (P115 §3) and the K-dimensional logits all disappear from the κ∞ computation;
- P110 and P115 §2–3 remain correct and are the right tools only for *finite-width* κ_n (the P84 object);
- P112 then matters only for the hidden statistics that stay inexact, and there it is a Stated assumption, not a certificate.

**The prompt's premises.**

- Fact 4 ("exact readout integration gives K-affine curvature coefficients") is consistent: it is the finite-V readout.
- Fact 6 (the Richardson remainder) is now settled: provably uncertifiable without global bounds, and vacuous with them.

## The estimator the engine should implement

For a group h with an SGD step and a BP-like readout (untied, read only at the output), under a DataLaw with targets i.i.d. from π and independent of the inputs:

1. **Limit readout (exact).**
   - Use r₀ = 1/K − e_y and H₀ = I/K − 11ᵀ/K² (P115 §1.1, given that NC → 0).
   - The limit tangent is ḟ_a = −λ Σ_i q_i k_ai r_{c_i}, with k_ai the group's hidden kernel (for the readout's own update, ⟨h_a, h_i⟩/n); see P115 (22).
   - All class contractions use (1): r_cᵀr_d = δ_cd − 1/K and r_cᵀH₀r_d = (δ_cd − 1/K)/K.
   - No logits, no R, no K-sized array. This deletes `_readout_ratio` and its refusal.
2. **Labels integrated (exact; derived by me, checked in `p115_estimator.py` §5).**
   - A = λ(‖π‖² − 1/K) Σ_a v_a Σ_i q_i k_ai.
   - B = (λ²/K) Σ_a v_a [(1 − 1/K) Σ_i q_i² k_ai² + (‖π‖² − 1/K) Σ_{i≠j} q_i q_j k_ai k_aj].
   - Against 2000 label draws at K = 8, 512 and 200 at 50304: all z < 3 (max 2.5).
   - This removes the label-draw noise the engine now samples: s.d. over label draws was 10% (A) and 13% (B) at arm (d) with Zipf labels, and 90% / 45% at K = 8.
   - Uniform π gives A = 0 exactly, which is the existing `_NO_GRADIENT` refusal.
   - Needs linearity in the backward signal (SGD). For Adam or sign, the hidden law depends on the label equality pattern, so sample training labels there.
3. **Hidden kernel.**
   - (a) Use the exact deterministic recursion (cl-kappa-exact-a) where one exists: computed exactly, zero particle bias.
   - (b) Otherwise, for statistics with an exact particle law, write A and B as polynomials in population means: k is one mean, or a product of two (a hidden matrix's ⟨g_a, g_i⟩⟨x_a, x_i⟩/n²). Estimate each monomial by the distinct-index U-statistic (47), evaluated by the collision-partition identity (48) and streamed per particle. Degree 2 (one-mean kernels) is P115 (25)–(26). Degree 4 (two-mean kernels) needs the 15 set partitions of 4. Unbiased at every V ≥ degree.
   - (c) Population statistics with neither an exact value nor an exact law (attention or delta-rule layer covariances at finite T; normalisers downstream of them) make the law inexact. Use three widths V/2, V, 2V with weights (1/3, −2, 8/3) on the *same* estimator; its relative coefficients are now K-free.
4. **Reported error.**
   - Exact parts: bias 0.
   - (c) parts: the extrapolated bias plus |d₀ − 2d₁|/6 (= |c₂|/(4V²)) under `KAPPA_PARTICLE_BIAS` as a **Stated** assumption (P112: no certificate is possible at this scale).
   - Sampling: t-quantile × delta-method se over R replicas, with the normal approximation **Stated**. The certified (95) range bound is valid but vacuous here.
   - Ratio: (92), requiring Ā > e_A, plus the existing O(1/R) delta bias and the h² stencil term.
5. **Cost at arm (d)** (K = 50304, V = 64, R = 32, B·T = 512 + 512 tokens).
   - Aggregation: O(V·N_H·N_T) = 1.7·10⁷ per partition term per replica, so about 5·10⁸ over 32 replicas (degree 2). Measured 0.43 s per replica in numpy on one core, including the toy's feature generation.
   - Memory: the N_H × N_T kernel weights (2 MiB) plus per-particle tape fields (V × 512 × fields per layer). With label integration nothing scales with K or with the number of distinct labels D (without it, the accumulators are N_H × D ≤ 2 MiB).
   - Old representation: ≥ 160 GB and relative bias 1767. New: MiB-scale and bias 0 for the exact parts.
   - Measured per-replica relative s.d. (toy): 0.17 for B̂ and 0.08 for Â, so κ's sampling se is about 3–4% at R = 32.

## Lean candidates (each tied to an engine computation)

1. `limit_readout_class_identities`: P115 (1)–(2) and H₀r_d = r_d/K. Ties to step 1 (class compression).
2. `iid_label_integration`: E[1{c_i = c_j}] − 1/K equals ‖π‖² − 1/K (i ≠ j) and 1 − 1/K (i = j). Ties to step 2's A and B.
3. `ustat_unbiased` and `collision_partition` (P115 (47)–(48)) with the degree-2 Hoeffding variance (27). Ties to step 3b and to the replica se.
4. `softmax_hessian_bounds`: H ⪯ ½I, row sums ≤ ½, ‖r(f) − r₀‖ ≤ ½‖f‖ (P110 (13), P115 §1.1). Ties to using r₀, H₀ exactly.
5. `wishart_self_term`: E_W[WHW] = n(n+1)H + n tr(H)I, giving E b_V = B + trΣ/V + (K/V)E‖F‖² for the sampled readout. Ties to a regression test that the old path's bias is what is removed.
6. `richardson_weights`: λ_k and the 5C/V³ triangle inequality (P112 Cor. 5, (25)). Ties to `_particle`. Also the *negative* result, P112 §6.1 with exact Rademacher arithmetic, which justifies keeping the remainder Stated.
7. `ratio_certificate`: P115 (92). Ties to the κ error assembly.
8. `polynomial_expectation_obstruction`: P115 §6.1. Ties to the rule that nonlinear population statistics cannot be made unbiased at fixed V (the case 3c branch).

## Open gaps: givens for the next round

1. **Inexact hidden laws (case 3c).**
   - Given: the recursions (60)–(65); attention at fixed head dimension is a finite random operation; heads ∝ n are the particles.
   - Needed: an exact or unbiased scheme for layer covariances S^ℓ at T = 256 (attention, gated delta rule), or a bias bound for nested exact-law Monte Carlo with fresh particles per layer. In either case the coefficients must be shown K-free and computable from the run.
2. **Certified sampling error at R = 32.**
   - Given: (30) range λ²L²/K vs B ≈ λ²L²/(K·N_eff), and (95).
   - Needed: a structural variance or range bound for Û, e.g. via the class multiplicities of the training labels, tight enough that e_B ≪ B.
3. **Adam or sign on growing-dim matrices with label integration.**
   - Given: (68)–(69); hidden Gaussians with covariance ∝ r_{c_i}ᵀr_{c_j} = δ − 1/K.
   - Needed: a closed form for E over i.i.d. labels (sum over equality patterns) of the curvature U-statistic.
4. **Degree-4 streaming.**
   - Given: (48) and kernels that are products of two particle means.
   - Needed: a proof that the 15-partition U-statistic streams in O(V·N_H·N_T), with its Hoeffding variance (49) in closed form.
5. **P112 for the engine's programs.**
   - Given: Gaussian (sub-Gaussian) particles, nested V-statistics, a ratio of expectations.
   - Needed: a remainder theorem with constants computable from the run. P112 §6.3 and §7.3 show it must use a global bound, and its r⁻⁶ threshold dependence is necessary.
6. **Sign on averaged entries (currently refused).**
   - Given: (77) with margin-density constant C.
   - Needed: a model-derived C, or keep the refusal.