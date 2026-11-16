# P95 / P96 / P113 referee report: sign-descent first-step atoms, round 2

**Bottom line.** Most proofs in the three answers are correct. Every step I re-derived holds, and every numerical
claim I tested reproduces. The answers' errors are mostly of scope: a claim right for one model that is wrongly
applied to another. Four findings change the engine:

1. **Partial atoms (P96 Thm 5, confirmed).** The prompt's partial-atom rule B_true = B_lead + E[WᵀH₀W] is false at
   maximal-update rates. The curvature also contains a mixed acceleration 2E[r₀ᵀQ(L, A)]: here L is the leading
   (non-atom) part of the step direction and A the part on the atom coordinates. Simulation of P96's example:
   E[b_true − b_lead] = 1.12829 ± 0.00020 at m = 4096 against 2/√π = 1.1284, while E[WᵀH₀W] = 1/(2m) → 0.
   - In a natural partial atom (a trained embedding table) the mixed term does vanish, at rate m^{-1/2}. I derive
     the condition and confirm it numerically: the mixed term is −0.0018 ± 0.0001 at m = 2048, and ΔB extrapolates to 0.03858 ± 0.00020 against 0.03840.
2. **Detector bug (P95 §2.2, P113 (52), confirmed).** Softmax attention satisfies Att(q; A, B) = Att(q; A, A, B, B).
   Canonicalising key sets as *multisets*, as the engine's classifier does (given 10), therefore misses exact ties,
   and the classifier then reports them as limit-only.
   - In a depth-2 causal transformer, over all prefixes of length ≤ 4, multisets miss 36 of 144 equal pairs at
     layer 1 and 18 of 18 at layer 2.
   - Canonicalising by *normalised key histograms* (counts / gcd) misses none and merges nothing wrongly.
3. **The general hidden-group theorem at depth is still unproved.** Both answers say so. I derived its depth-2
   instances myself and confirmed them, which turns them into goldens:
   - exact tie on a first-layer matrix under a tanh layer: B = η²λ²μ⁴·E[φ′²]/K = 0.08550 (MC 0.08533 ± 0.00010, m = 2048). The one-layer
     formula carried over unchanged, 0.06400, is excluded.
   - limit-only tie, attention followed by tanh: E b = 0.0218 (MC 0.02178 ± 0.00038, m = 2048). The prediction needs a backward-field
     fluctuation term; without it the prediction is 0.0258, which is excluded. The conjecture's ΔE a = 0 holds:
     √m·E a stays bounded (0.1533, 0.1536, 0.1518, 0.1543 (± 0.0016) at m = 128 … 2048).
4. **Second-order-resolved ties (P96 Thm 9, P113 (29), confirmed: 0.07785).** These exist, but every example needs
   rows that are exact negatives of each other (−e). The engine's i.i.d.-embedding grammar has no primitive that
   produces them. With independent embeddings the first correction resolves the tie, and the local-averaging w(F)
   rule matches simulation (0.06602).

The detection theory is settled at a fixed width: P95 Thm 8 gives a terminating differential-ideal decision procedure.
That supersedes P113's statement that a complete procedure is open. The procedure has no complexity bound, and it is
not uniform in m. The cancelling-batch problem is NP-complete (P113). I strengthen this to *strongly* NP-complete with
0/1 signatures (X3C).

**Scripts** (branch `cl-referee-sign-atoms-r2`, which also carries the prior rounds' scripts):
- `referee/sign_atoms_r2/hidden_mc.py`;
- `referee/sign_atoms_r2/theory_checks.py`;
- the prior scripts, rerun unchanged as the regression for the P113 givens.

Raw logs are in `referee/sign_atoms_r2/logs/`. Summary lines:

- `hidden_mc.py` (full):
  - pooled 17 PASS, tanh2 25, deep 9, attn 25, embed 6, attn_deep 9;
  - each ends `ALL CHECKS PASSED`, with 0 FAIL.
- `theory_checks.py`: 36 PASS, `ALL CHECKS PASSED`.
- Prior regressions:
  - p80: 161 PASS; p87: 103; p88: 54; all `ALL CHECKS PASSED`;
  - p89 attention: 75 PASS; p89 Ex14: 5; both `ALL PASS`;
  - p90 known 10, k4 7, partial 6, sec7 6, sbfail 2; each `ALL PASS`.
- Total: 0 FAIL anywhere.

Common setting: the P113 setting, with λ = λ_R = η = 1 and σ = 1 unless stated. Tolerances are fixed a priori at
4 SE + |pred|/√m, as in the earlier rounds. An extrapolated intercept is checked within 4 SE.

### The P113 givens, reproduced

Every given number was rerun on this branch with the prior rounds' scripts, unchanged; their logs are
`logs/prior_*.log`.

| Given | Claim | This run |
|---|---|---|
| 3 known | 0.3671 / 0.6367 vs 0.3692 / 0.6366 | E b zero 0.3682 ± 0.0016, gauss 0.6367 ± 0.0001 (m = 4096) |
| 3 K=3, B=3 | 0.1377 / 0.1548 | 0.1383 ± 0.0004 / 0.1556 ± 0.0005 |
| 3 rank-2 | 0.1421 / 0.1620 | 0.1413 ± 0.0006 / 0.1610 ± 0.0006 |
| 3 ReLU | 0.1057 / 0.1124; ΔB = 0.006714 | 0.1059 ± 0.0003 / 0.1127 ± 0.0003; closed form = stratum enumeration 0.006714 |
| 4 intermediate ε | between 0.6366 and 0.3692 | 0.4866 ± 0.0010 vs the limit 0.4915 (ε_A = 0.1·s_m/√m) |
| 7 gates | m·E[τ²] = 6.55 | 6.5492 ± 0.0341 vs 6.5465 |
| 7 outside μP | P87 CE1, P89 Ex14 | CE1 intercept 0.5923 ± 0.0095 vs 0.5984. Ex14 E a_H = −0.3652 ± 0.0014 vs −0.36755 (m = 16384) |
| 8 matrix | B_lead 0.0350, B_true 0.0427, a₁ 0.0178 | 0.0350 / 0.0427; a₁ intercept 0.0177 ± 0.0001 |
| 8 tanh bias | ΔB 0.0098, a₁ 0.0100 (0.0114 ± 0.0006) | a₁ intercept 0.0114 ± 0.0006 (all P87 checks pass) |
| 8 ReLU bias | ΔB 0.0034, a₁ 0.0095 | ΔB 0.0034 ± 0.0001 (m = 4096); a₁ intercept 0.0093 ± 0.0001 |
| 9 A1 | λ ratio 8.2e-3 (tanh), 8.6e-3 (SiLU) | 8.20e-3, 8.62e-3 (m = 2048) |
| 11 strata | 13/32 | 0.4059 ± 0.0016 vs 0.40625 (m = 64) |
| 13 AB/BA | 0.05067 vs 0.05066 | 0.05067 ± 0.00016; block 0.07966 vs 0.07958 |
| 14 (SB) fails | m^{-0.28} | fitted exponent −0.280 |
| 15 boundary | 0.3308; K = 4: 0.6577 vs 0.6564; (c) 1.0147, b₁ = −1.015; (d) 0.0551; b₁(K = 4) 0.023 | 0.3306 / 0.3309 (population), 0.3285 ± 0.0033 (m = 4096); 0.6577 ± 0.0022 (m = 65536); a₁ − α = 1.1544 − 0.1397 = 1.0147, finite √m(E b − B) → −0.977 at m = 4096; (d) 0.0551 via (59) (`boundary`); 0.0224 ± 0.0004 |
| 16 particle | √V·E sign → −0.2047 (Edgeworth −γφ(0)/3) | The formula is confirmed with γ = 2: −0.2651 vs −0.2660 (V = 64). The original law is not in the repo (P84–P86 report). |

---

## P95: finite-width atom independence

### Verdict table

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| Target as posed (no relations beyond linearity and the two ridge identities) is false | proved | **CORRECT** | The decisive linear counterexample is softmax replication (2.5). See the `replication` run: A ~ AA, AB ~ AABB, … |
| (2.1)–(2.4): RMS is odd; LN is shift-invariant; LN coordinates sum to 0; LN at m = 1 is 0 | proved | **CORRECT** | Re-derived. (2.1) and (2.2) are row relations only when rows differ by a sign or by a multiple of **1**. (2.3)–(2.4) relate coordinates within a row. |
| (2.5)–(2.7): replication, common key shift, single key | proved | **CORRECT**; engine bug (W-1) | Re-derived. `replication`: key-multiset value numbering misses 36/144 equal pairs at layer 1 and 18/18 at layer 2. |
| (2.8) tanh addition identity | proved | **CORRECT**, but it does not bear on the linear detector | Residual 3e-16. It is a polynomial relation: tanh u, tanh v and tanh(u+v) are *linearly* independent (numerical rank 3). |
| Thm 1 (3.2): a.s. rational relations = analytic identities; ideal I_F is prime | proved | **CORRECT** | Analytic zero-set induction re-derived. It is the same theorem as P113 Thm 8.1. |
| (4.2)–(4.4) Taylor coefficients of tanh, g_S, g_G | proved | **CORRECT** | The recursion follows from tanh′ = 1 − tanh². SiLU = t/2 + (t/2)·tanh(t/2). The GELU series was re-derived. |
| Lemmas 2–3, Thm 4 (4.9)–(4.11): exact linear relations of one Gaussian ridge layer | proved | **CORRECT** | Vandermonde determinant (4.8) re-derived. `kernels`, directions v₁, −v₁, v₂, −v₂, v₁+v₂, −(v₁+v₂), 2v₁: rank 4 (tanh), 6 (SiLU), 6 (GELU), as predicted. σ_min/σ_max ≤ 2e-16 on the predicted null directions. |
| Thm 5 (5.2)–(5.5): kernel nullspaces; rank C + rank Q_B | proved | **CORRECT** | Same run. Prior P88 log: SiLU/GELU with −(X+Y) singular (2e-17), and PD without it. |
| (5.1) uncentred Gram criterion; (5.6) sufficient, not necessary; (5.7) no uniform margin | proved | **CORRECT** | Re-derived. P88 log: RMS_ε "PD but no margin", ratio 2.1e-9. |
| §5.3–5.4 exact nullspace recursion (restricted class); normalisation kernel table | proved | **CORRECT** for the stated class | (5.8)–(5.9) are rational linear algebra. The LN entry needs convergent channel means. |
| Thm 6 (6.1)–(6.8): polynomial relations of a tanh layer are an integer-lattice ideal | proved | **CORRECT** | (6.4) and (6.6) re-derived: exponential monomials and distinct exponents. The saturation (6.8) was checked in outline, not line by line. |
| Thm 7 (7.1)–(7.6): a singular limit kernel need not mean a finite-width atom | proved | **CORRECT** | Moments re-derived: E‖e₁‖²‖u‖⁴ = 4m(m+2)²; (7.5) = C/(2m)·(1+2/m)(1+4/m). |
| Thm 8: differential-ideal decision of P(Z(θ)) ≡ 0 at a fixed width | proved | **CORRECT**; GAP for the engine (W-2) | Stabilisation (Noether), closure under D_j on generators, and Taylor/analytic continuation re-derived. No complexity bound; not uniform in m. |
| Thm 9 (8.5)–(8.7): all rational linear relations computable | proved | **CORRECT** | The degree-one extraction argument was re-derived. |
| 9.1 witness determinant; 9.2 (9.2) certified PD; 9.4 (9.3) Pr(g = 0) = Σ p_d·1{g_d ≡ 0} | proved | **CORRECT** | Standard. (9.3) is what the atom-probability enumeration uses. |
| 9.3: the 8.2e-3 / 8.6e-3 references | numerical (not reproduced) | **UNVERIFIED** in P95; reproduced in the prior P88 log | P88 rerun `a1_checks`: PASS. |
| NNGP analogue and decision procedure from the kernel recursion (target) | — | **GAP** (W-2) | Given only for the restricted class of §5.4. Thm 7 correctly shows that a kernel test cannot decide exactness. |

### Failing steps and corrected statements

**W-1 (engine bug, confirmed): key multisets are the wrong canonical form for softmax attention.**
- *Failing step.* Given 10's finite-level classifier canonicalises attention key sets as multisets. Softmax attention
  depends on its key/value multiset M only through the normalised measure M/|M| (P95 (2.5)).
- *Corrected statement.* Value-number an attention output by its query value number together with its normalised key
  histogram: key value numbers with multiplicities divided by their gcd.
  - This is exactly the identity (2.5). It is sound by (2.5).
  - Completeness (W-2) is supported by the following check, not proved.
- *Evidence* (`theory_checks.py --only=replication`).
  - Model: a depth-2 causal transformer with no positions, a residual stream, RMSNorm (ε = 0.01) and a tanh MLP, at
    m = 96.
  - Data: all 120 prefixes of length ≤ 4 over {A, B, C}.
  - Numerical equality classes: 144 equal pairs at layer 1, 18 at layer 2.
  - Multisets miss 36 and 18 respectively (example: A ~ AA).
  - Normalised histograms miss 0, with 0 false merges, at both layers.
- *Consequence.* The engine currently files these pairs as limit-only ties, then refuses them or applies the
  limit-only correction. In fact they are exact ties and fall under the exact-tie rule.

**W-2 (GAP): the decision procedure the engine can run.**
- *What P95 proves.* Thm 8 decides P(Z(θ)) ≡ 0 at one width, for any analytic graph with an effective field.
  - It gives no complexity bound: ideal chains can be very long.
  - It does not decide identities at all m at once. "Exact" in the engine means "at every finite m".
- *Corrected engine statement.* Use the two certificate types that P95 Thm 1, 9.1 and P113 Thm 8.1 already make sound:
  - **Identity certificate (symbolic).** Value numbering with linear expansion, normalised key histograms (W-1), and
    the ridge parity rules: tanh(−t) = −tanh t, φ(t) − φ(−t) = t, RMS(−x) = −RMS(x), and LN(x + c**1**) = LN(x).
    Every rule is an identity at every m, so the certificate is sound uniformly in m.
  - **Non-identity certificate (numeric).** Evaluate the candidate relation once, at a random parameter draw at
    the check width, in interval arithmetic. If the enclosure excludes 0, the relation is a.s. nonzero at that
    width (P95 Thm 1).
  - If neither certificate applies, refuse.
- *Open.* Completeness of the symbolic rules for the whole grammar (gap O-5).

---

## P96: hidden sign atoms at maximal update

### Verdict table

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| Lemma 1 (1)–(3): ‖H‖ ≤ ½, ‖H(f) − H₀‖ ≤ ‖Pf‖, ‖p(f) − p₀ − H₀Pf‖ ≤ ½‖Pf‖² | proved | **CORRECT** | Re-derived via ‖D²p[u,v]‖₁ ≤ 2√(Var u·Var v) ≤ ‖u‖‖v‖. Sharper than P113's 3/2. |
| Lemmas 2–3 (4)–(6): a = rᵀT, b = TᵀHT + rᵀQ; exact atom ⟺ coefficient identity | proved | **CORRECT** | Chain rule; a conditional Gaussian has no atom unless C_α = 0. |
| Thm 4 (7)–(11): exact decomposition; under R ↦ −R the mixed acceleration 2E[r₀ᵀD²f[L,A]] survives | proved | **CORRECT** | Parities re-derived: V even, W odd, C = D²f[L,A] even, U = D²f[A,A] odd. Agrees with P113 Thm 4. |
| (12)–(13) transfer to the true direction | proved | **CORRECT** | Uses ‖r‖ ≤ √2 and ‖H‖ ≤ ½. |
| **Thm 5 (14)–(29): μP-legal pooled atom; E[b_true − b_lead] → 2/√π while E[WᵀH₀W] = 1/(2m)** | proved | **CORRECT**; refutes the prompt's target 3 | `pooled` (torch autograd, no hand gradient). The exact signs (16) and the leading atom mask hold on every draw. E[b_true − b_lead]: 1.13591 ± 0.0016, 1.13077 ± 0.0008, 1.12913 ± 0.0004, 1.12829 ± 0.0002 at m = 64, 256, 1024, 4096, against (23) 1.13619, 1.13033, 1.12887, 1.12850. The rule's value 1/(2m) is excluded. Null (held s + b, affine): 0.0068, 0.0024, 0.00058, 0.00006 ± 0.00009, i.e. O(1/m) → 0. |
| Thm 6 (30)–(34): whole-tie class-permutation symmetry, at every residual order | proved | **CORRECT** | g(ΠZ) = g(Z) because the labels drop out of (34). |
| Cor 7 (35)–(37) | proved | **CORRECT** | Follows from Thm 6 and Lemma 1. |
| Cor 8 (38)–(39): on a whole tie, E CE_y(f_H(c)) ≥ log K for every c | proved | **CORRECT** | `tanh2`: E CE₁(f_H(1)) − log 3 = +0.035 ± 0.002 (m = 4096) ≥ 0. The null (label-imbalanced, no tie) fires at −0.32. |
| **Thm 9 (40)–(49): whole tie with identically vanishing first correction; W even in F; E b → 2κ²/(3π)** | proved | **CORRECT**; scope GAP (W-3) | `tanh2`: the first-correction score is exactly 0 on every draw; E b = 0.07836, 0.07795, 0.07792, 0.07786 ± 0.00002 (m = 64 … 4096) vs 0.07785. The leading model and the first-correction rule both give 0. |
| Thm 9 obstruction: a fixed-law w₁(F) is odd in F, the true W is even | proved | **CORRECT** | Immediate. |
| Lemma 10 (50)–(53) sign stability with explicit error | proved | **CORRECT** | \|sgn(s+e) − sgn s\| ≤ 2·1{\|s\| ≤ \|e\|}, then split at δ. |
| Thm 11 (54)–(57) empirical-kernel criterion; (58) Gaussian kernel | proved | **CORRECT** (conditional) | Weak convergence plus a weighted boundary condition; (58) by Gaussian regression. |
| Matrix-group remark (m⁻² double sum; per-unit integration needs the outer product) | proved | **CORRECT** | `deep` confirms the matrix version: the local readout is the backward field β_a (W-4). |
| Thm 12 (59)–(60): order-r resolution, remainder 3^{r+1}; parity by r | proved | **CORRECT** | A_r ≤ 1 + Σ_s C(r,s)·A_{r−s} ≤ 3^r·r! re-derived. For r even the atom tangent is readout-even, so the cross term 2E[T₀ᵀH₀W] survives and the mean gain can move on partial atoms. |
| Thms 13–14 (61)–(68): Q = o(√m) certificates; explicit tanh-MLP constant | proved | **CORRECT** | (61) re-derived. Operator-norm tail: 1/4-nets on both sides give 2exp(2m·log 9 − mz²/8σ²); spot-checked, tail integral not line by line. |
| (69) ReLU: Q = 0 at c = 0 | proved | **CORRECT** | Locally affine. |
| (70) RMSNorm: ‖D²N_ε[v,v]‖ ≤ 6‖v‖²/(√m·ε) | proved | **CORRECT** | The three-term second derivative was re-derived and each term bounded. |
| (71) one-query attention second variation | proved | **CORRECT** | ‖p″‖₁ ≤ 2Var(s′) + 2max\|s″\| re-derived. |
| Thm 15 (72)–(76): scalar tangent O(m^{-1/2}); Stein identity for E b | proved | **CORRECT** | ∂r_k/∂Z_kj = (λ/m)·x_j·H_kk. Prior P80 log: m·E[τ²] = 6.5492 ± 0.034 vs 6.5465 (the given 6.55). |
| Thm 16 (77)–(85): separable bias model; D²f[L,A] = 0 | proved | **CORRECT** | Prior P87 log reproduces the givens ΔB = 0.0098 and a₁ = 0.0100 (tanh bias), and ΔB = 0.0034 and a₁ = 0.0095 (ReLU bias). |
| Target 1 (W = w(F) at any depth) | — | **GAP** | Not proved. Refuted only for negated embeddings (W-3). Supported numerically at depth 2 (W-4). |

### Failing steps and corrected statements

**W-3 (scope GAP): the second-order counterexamples need exactly negated rows.**
- *Failing step.* Thm 9 (and P113's (29)) needs rows whose features are exact negatives: tanh(±e). The engine's
  grammar has i.i.d. token embeddings, sums and means (convex combinations), attention (convex), norms, activations
  and linear maps. None of these produces a row equal to the negative of another.
  - Under that grammar, take a whole tie on signatures s with N_s rows each. The first-correction score of
    coordinate α is a quadratic form in the readout. It vanishes identically iff
    Σ_s N_s·(J_sα·x_sᵀ + x_s·J_sαᵀ) = 0.
  - For a bias-type column J_sα = φ′_sα·e_α this reduces to Σ_s N_s·φ′_sα·x_s = 0. That is a positive combination of
    row features with φ′ > 0, impossible for linearly independent signatures.
  - The example works only because x₋ = −x₊.
  - The general case (matrix columns, limit-level relations) is heuristic.
- *Corrected statement.*
  - The first correction is checked at the finite level as a value-numbered identity.
  - If it is not identically zero, the w(F) rule applies. `tanh2` control (independent embeddings, the same batch):
    E b = 0.06591 ± 0.00011 at m = 4096 against the w(F) value 0.06602 (P96 (80) with ν = E tanh²).
  - If it is identically zero, take the first nonzero jet (P96 Thm 12, P113 Thm 5). W is then even in F at r = 2;
    derive from the order-2 score or refuse.

**W-4 (new result, numerical): whole-tie local averaging at depth uses the backward field.**
- Model: one token; x = tanh(W₁W₀e + ½); W₀ is the trained group under sign descent, a full m×m matrix; labels {1, 2}.
- Per unit a of W₀'s output, the local readout is β_a = m·(R·diag φ′·W₁)_{:a}. Given the hidden state it is exactly
  Gaussian with variance λ²·(1/m)Σ_j W₁_{ja}²φ′_j² → λ²E[φ′²]. The forward factor sign(e_b) integrates to μ.
- Hence W = −ηλμ²√(E φ′²)·F̂ and **B = η²λ²μ⁴E[φ′(g)²]/K**. The one-layer rule of given 8, κ = ημ²λE φ′, does not
  transfer: E φ′ becomes √(E φ′²).
- `deep`: E b = 0.08420, 0.08523, 0.08529, 0.08533 ± 0.00010 at m = 128, 512, 1024, 2048 vs 0.08550. The one-layer transfer, 0.06400, is excluded. E a = O(m^{-1/2}).

---

## P113: the complete theory and the engine rule

### Verdict table

| Claim | Label | Verdict | Evidence |
|---|---|---|---|
| Thm 1 (1)–(3) exact identities and transfer bounds; (4) logit bound | proved | **CORRECT** | Constants re-derived: ‖r₀‖² = (K−1)/K, ‖H − H₀‖ ≤ 3‖p − q‖ ≤ (3/2)‖f‖. P96 Lemma 1 is sharper. |
| Thm 2 (5)–(7) class-permutation cancellation | proved | **CORRECT** | Given 5. |
| Cor 2.1 (8)–(11) whole-tie bounds without first proving W = w(F) | proved | **CORRECT** | Follows. The conclusion is confirmed in `tanh2` and `deep`: E a = O(m^{-1/2}), and E b → E[TᵀH₀T]. |
| Thm 3 (12)–(14) conditional local averaging; (15) dim = rank(C_train)(K−1) for F-only representations | proved (conditional) | **CORRECT**; target 1 **GAP** | The arbitrary-depth representation (12) is not proved, and P113 says so. W-4 gives depth-2 evidence. |
| Thm 3.1 (16) arcsine reduction | proved | **CORRECT** | Pr(signs differ) = arccos ρ/π. |
| Thm 4 (17)–(19): partial atoms, ΔA = 0, ΔB = E[WᵀH₀W] + 2E[r₀ᵀQ(S₀, S_A)] | proved | **CORRECT** | Same parities as P96 Thm 4. |
| "Heuristic: maximal update forces (19)" | heuristic | **resolved: FALSE in general** (P96 Thm 5); true for local-readout atoms (W-5) | `pooled` and `embed`. |
| (20)–(22) separable subclass | proved | **CORRECT** | Same as P96 Thm 16. |
| Thm 4.1 (23)–(25) limit-only correction incl. cross term 2T₀ᵀH₀W_o | proved | **CORRECT** | Parities re-derived: S_e even, S_o odd, W_e odd, W_o and T₀ even. The surviving acceleration is 2Q(S₀ + S_o, S_e). Adds the cross term to given 12; it vanishes under the Y-reversal. |
| Thm 5 (26) first-nonzero-jet rule | proved | **CORRECT** | |
| Thm 5.1 (27)–(28) frozen-tape softmax jet order ≤ K^N − 1 | proved | **CORRECT**; limited use | The numerator expansion (28) and the Vandermonde step were re-derived. Width fluctuations are not covered, as stated. |
| (29) K = 3 bias example resolved at t² | proved | **CORRECT**; scope as W-3 | D²p(0)[F,F]_k = (F_k² − ‖F‖²/K)/K re-derived. |
| Thm 6 (30) Y_m ⇒ Y independent of the readout F | proved | **CORRECT** | Characteristic functions. |
| (31) the coordinate correction has kurtosis 9 | proved | **CORRECT** | `scores`: 8.91 (10⁶ draws). This refutes a coordinate-level Gaussian reading of given 12, as the P89 referee (C4) already noted; the global factor D is Gaussian. |
| "First jets are linear, so the primitives preserve innovation reversal at first order" | proved | **CORRECT but insufficient** (GAP, W-6) | The conjecture also needs V, Q and the leading signs to depend on the innovations only at o(1). That is not addressed. |
| ReLU of a width-pooled scalar is non-centred | proved | **CORRECT**; outside the grammar | In the listed primitives, pooled scalars pass only through smooth maps (softmax, ε > 0 rsqrt). |
| (32)–(33) Γ notation; exchangeable covariance identity | proved | **CORRECT**; Γ beyond one layer **GAP** | |
| Thm 7 (34)–(36) score covariance | proved | **CORRECT** | `scores`: max\|m·Cov − pred\| = 0.017 on a scale of 1.10 (2·10⁴ draws, m = 64). |
| Thm 7.1 (37)–(42): general-batch W_V / W_O formula, residual, Q = 0, A = 0 | proved | **CORRECT** | `attn`, K = 2, AB/BA: at m = 16384: W_V without residual 0.05115 ± 0.00018 (pred 0.05066; within tolerance, 2.7 SE, and the block value 0.07958 is excluded); W_V with residual 0.05989 ± 0.00018 (pred 0.05935); W_O with residual 0.05946 ± 0.00018 (pred 0.05935). In each case the alternative that ignores the residual, 0.05066, is excluded. √m·E a is stable (0.199, 0.243, 0.243), so E a = O(m^{-1/2}). |
| (43)–(45) W_Q / W_K: A₀ = B₀ = 0 in one layer | proved | **CORRECT** | Hölder with ‖RW_Ov_s‖ = O(m^{-1/2}). κ is 0/0 at leading order for these groups. |
| (46)–(48) AB/BA constants v/(v+q) and arctan(v/q) | proved | **CORRECT** | They reproduce the given 13 numbers. The prior P89 log has 0.05067 and 0.07966 (block). |
| Thm 8 (49)–(50); Thm 8.1 (51) | proved | **CORRECT** | |
| (52) replication counterexample | proved | **CORRECT** | W-1. |
| RMSNorm with ε > 0 is not scale-invariant: (c² − 1)ε = 0 | proved | **CORRECT**; corrects given 9 | Re-derived. "Norms make scale-only differences identical" holds only at ε = 0. |
| Whole-group ReLU ties exist (identical rows, balanced labels) | proved | **CORRECT**; corrects given 8 | 2^{-m} is only the all-inactive event. |
| Ridge independence (directional derivatives); (53) NNGP eigenvalue bound; the X₃ = X₁ + X₂ example | proved | **CORRECT** | Gram spectrum {0, 1, 3} re-derived. |
| QE decidability for semialgebraic graphs; "complete analytic procedure: unproved" | proved / heuristic | **CORRECT**; the heuristic part is superseded by P95 Thm 8 at fixed m | |
| (55) count vectors; (56) independent-signature generating function, O(SB² + SKB) | proved | **CORRECT** | `counting`: (56) equals brute force to 1e-14 for (S,K,B) = (2,2,4), (3,2,6), (2,3,6). |
| Cancelling batch NP-complete; exact probability #P-hard (SUBSET SUM) | proved | **CORRECT**; strengthened (W-7) | `counting`: number of cancelling count vectors = number of subset-sum solutions (2 = 2). |
| Thm 10 (57)–(58) boundary derivative | proved | **CORRECT** | Re-derived: 2∫_{−δ}^0 j, with a J₁δ² remainder. |
| (59) α_bd = continuous part + atom part | proved | **CORRECT** in structure; **GAP** for hidden groups (W-8) | `boundary`: on the P90 partial tie, (59) gives E[G₂δ(G₁)] = −0.11511 (MC) vs −(K−2)/(2√(2πK(K−1))) = −0.11516. Then α_bd = 0.0551 and a₁ = 0.2757 + 0.0551 = 0.3308, the given values; the prior P90 log measures 0.3306–0.3319. |
| (60)–(62) b₁ from boundary jumps; (63)–(64) smooth parts | proved | **CORRECT** | Δ_jΨ = 4Σ_{k≠j}M_{jk}u_k. Also T₀ᵀH₁T₀ = Σ_kF_kT₀k²/K. |
| (65) a bounded density with no first-order coefficient | proved | **CORRECT** | `smallball`: it integrates to 1, is bounded by 2, and the closed form is exact. |
| (66) coupling counterexample; (67)–(68) safe bounds; sharpness | proved | **CORRECT** | E\|Δ\| = 0.0100, disagreement 0.2002 = 2√t at t = 0.01. |
| (69) Gaussian-mixture SB constant; (70) bilinear rank criterion | proved | **CORRECT** | E χ_r^{-1} = Γ((r−1)/2)/(√2·Γ(r/2)). |
| (71) s·log(1/s) small ball of XY | proved | **CORRECT** | Quadrature within the bounds at s = 1e-1 … 1e-6. |
| "Such products occur in hidden matrix-entry gradients, so the perturbation is t·log(1/t)" | — | **GAP** (misapplied, W-8) | For one signature the first correction shares the forward factor h_b. Then sgn(G + tG₁) = sgn h_b·sgn(β·r₀ + tβ·H₀F), and only the Gaussian β's small ball enters, which is linear. |
| Thm 11 (72)–(75) damped-Adam directions; crossover kernel k | proved | **CORRECT**; target 6 explicit E a(ε*), E b(ε*) **GAP** | (75) re-derived. The prior P80 log checks the intermediate scale with this kernel: 0.4866 ± 0.0010 vs 0.4915 at κ = 0.1. (74): fixed ε* > 0 gives O(t) in general; O(1/m) needs a certified cancellation. |
| Thm 12 (76)–(77) exact Gaussian particle formulas | proved | **CORRECT** | Orthant decomposition. |
| (78)–(79): smooth h gives a V^{-1} gain bias, no V^{-1/2} | proved | **CORRECT** | `particle`: V(a_V − a_∞) = −0.4924, −0.4955, −0.4958 vs −h′(0) = −0.4958 (V = 10², 10³, 10⁴). |
| (80) one-sided limits restore V^{-1/2} | proved | **CORRECT** | Re-derived: 2(h₋ − h₊)·t·E Z₊. |
| (81) the curvature has a V^{-1/2} term; κ_V does not cancel it | proved | **CORRECT** | √V(1 − E u₁u₂) = 0.7500, 0.7529, 0.7532 vs 4f(0)√((1−ρ)/π) = 0.7533 (ρ = 0.3; Plackett quadrature). |
| Lattice obstruction; (82)–(83) fractional exponent | proved | **CORRECT** | Rademacher: √V(b_V − 1) = −0.7977 (V = 1000), −0.7979 (V = 10⁴), 0 (odd V). (82) matches to 1e-9 at V = 10², 10⁴, 10⁶. |
| (84) conditional Edgeworth sign expansion | proved (conditional) | **CORRECT** | Mean of V Exp(1) draws, γ = 2: √V·E sign = −0.2647 (V = 16), −0.2651 (V = 64) vs −2φ(0)/3 = −0.2660. The given −0.2047 (prior P84–P86 report) is the same formula with that test's γ = 1.54. |
| (85)–(88) Richardson weights, remainder 5/8; ratio coefficient and bound | proved | **CORRECT** | Weights re-derived; (88) by multiplying through. |
| Thm 13 sound derive-or-refuse procedure | proved (conditional) | **CORRECT** as a soundness skeleton | Completeness is not claimed. It omits the W-1 canonical form and the W-5 certificate. |

### Failing steps and corrected statements

**W-5 (the open heuristic of Thm 4, resolved): when does the mixed acceleration vanish?**
- *Fact (P96 Thm 5, confirmed).* At maximal-update rates 2E[r₀ᵀQ(L, A)] can be Θ(1) while E[WᵀH₀W] → 0.
  - The mechanism: the atom coordinates enter through a width-pooled scalar s = 1 + mean(a).
  - Their first-correction score is (s·t²)/(4m), where t is a *global* readout Gaussian. Its sign, sgn s, is the
    same for every atom coordinate and is even in F.
  - Its pooled effect therefore does not average out, and it multiplies the leading tangent.
- *Corrected statement (referee; heuristic plus numerical).* Suppose each atom coordinate's first-correction score
  has the form β_αᵀ(H₀F), with β_α a *local* readout contraction (its own Gaussian, asymptotically independent of F;
  P113 Thm 6). Then the involution F ↦ −F with the local tapes held fixed reverses A and fixes L and Q_R, so the
  mixed term vanishes in the limit.
  - It fails when the atom coordinates' readout contraction is pooled. Examples: parameters that enter only through
    a width mean, or through attention scores (W_Q, W_K, learned pooling queries), within a group that also has
    non-atom coordinates.
- *Evidence (`embed`).* A natural partial atom with Q ≠ 0:
  - setup: the embedding table (e_A, e_B) is trained; x = tanh(W·mean(emb)); rows A(1), A(2), B(1), so e_A is
    an atom and e_B is not; held row AB with label law (0.7, 0.3);
  - mixed term −0.0077, −0.0035, −0.0029, −0.0018 at m = 128, 512, 1024, 2048, i.e. ≈ −0.09/√m → 0;
  - E[b_true − b_lead] 0.03008, 0.03479, 0.03536, 0.03656 ± 0.00011, extrapolated 0.03858 ± 0.00020, slope −0.094, against the closed form E[W_AᵀH₀W_A] = μ²c²/8 = 0.03840
    with c = E[sech²X·sech²((X+Y)/2)]/√(E sech⁴X).
- *Engine rule.* Use ΔB = E[WᵀH₀W] only with one of these certificates:
  - Q = 0 (affine group, readout, or ReLU at c = 0);
  - disjoint supports with a diagonal Hessian (separable);
  - local-readout atom scores (above).

  Otherwise compute the mixed term or refuse.

**W-6 (GAP): the limit-only symmetry conjecture at depth.**
- *What P113 proves.*
  - Readout independence (Thm 6).
  - The non-Gaussianity of coordinate-level corrections (31).
  - Linearity of first jets.
- *What it does not prove.* That the held tangent map, the acceleration and the leading signs depend on the hidden
  innovations only at o(1). That is the property ΔE a = 0 needs.
- *Evidence at depth 2 (`attn_deep`; referee-derived limit).*
  - Model: attention followed by tanh(W₁·), sign step on W_V; rows AB(1) and BA(2).
  - Estimator: 4-way antithetic (Z ↦ −Z, W_Q ↦ −W_Q). It is unbiased because both maps preserve the law.
  - E a: √m·E a = 0.1533, 0.1536, 0.1518, 0.1543 (± 0.0016) at m = 128 … 2048 stays bounded, so ΔE a = 0 holds.
  - E b = 0.02237, 0.02196, 0.02132, 0.02178 ± 0.0004 at m = 128 … 2048 against my prediction 0.0218. The prediction without the backward-field fluctuation, 0.0258, is
    excluded.
- *Derivation.* Per W_V entry (a, b), the first-order score is

  B_a·(G₁s₋ + G₂s₊) + C_a·s₊·G₁/2,

  with these ingredients:
  - B_a = ê·β_a ~ N(0, E sech⁴ g) is the backward field;
  - C_a = ê·γ_a ~ N(0, 2E[(tanh″ g)²]) is the backward-field fluctuation, from φ′ differing between AB and BA by
    O(m^{-1/2}). It is independent of B_a: Cov ∝ E[φ′φ″]·E[W₁(v_A − v_B)] = 0, and the W₁-reuse term is
    O(m^{-1/2});
  - s_± = (ξ_A ± ξ_B)/√2 are the input-column locals;
  - G₁ = (L_AA − L_AB − L_BA + L_BB)/4 ~ N(0, ¼) and G₂ = ê·F/√2 are the global innovations;
  - g ~ N(0, ½).

  Then T_ê = −E_loc[B·s₊·sgn(score)]/√2 and E b = E_glob[T_ê²]/2.
- The prior round's Γ for uniform attention therefore does not suffice at depth: Γ must include the backward-field
  fluctuation. This is gap O-2.

**W-7 (strengthening): the cancelling-batch problem is strongly NP-complete.**
- Reduce from exact cover by 3-sets with 0/1 signatures:
  - label-1 cells carry the indicators 1_S;
  - one label-2 cell carries **1**;
  - batch size q + 1.
- Cancellation forces exactly one label-2 row, and then an exact cover. The numbers are bounded, so pseudo-polynomial
  algorithms do not help.
- These signatures are realised by sum-pooled bags of three tokens.
- `counting`: number of cancelling count vectors = number of exact covers, 3 = 3.

**W-8 (GAP): boundary terms for hidden groups.**
- (59) is correct, and it reproduces the readout givens (0.0551 / 0.3308).
- It is not a graph-level formula. It needs:
  - C¹ bounded conditional weighted densities of G at 0 (Thm 10's j, J₀, J₁);
  - on the atom, the joint law of (G₁, G₂).

  P113 does not evaluate either for any hidden group.
- The (71) remark is misapplied. A one-signature matrix-entry gradient is β_aᵀr₀·h_b, and its first correction
  carries the same h_b. Only rank-1 perturbations *not* sharing the forward factor produce t·log(1/t). Limit-only
  ties are an example, since there δτ_i is not proportional to τ.

---

## Reconciliation of the three answers

| Topic | P95 | P96 | P113 | Reconciled |
|---|---|---|---|---|
| Linear row relations | complete for one ridge layer (exact sign classes; v vs 2v independent) | — | ridge independence for non-parallel directions only | P95 Thm 4 governs. |
| Attention identities | replication, key shift, single key | — | replication | Normalised key histograms (W-1). |
| Decidability | fixed-m differential-ideal procedure (Thm 8) | — | semialgebraic QE only; analytic "open" | P95 Thm 8 at fixed m. Uniform-in-m and practical completeness open (O-5). |
| Kernel vs exact | Thm 7: the kernel cannot certify exactness | — | Thm 8.1 | Agree: exact needs a symbolic certificate. |
| Softmax bounds | — | ‖H − H₀‖ ≤ ‖Pf‖ | ≤ (3/2)‖f‖ | Use P96. |
| Whole tie, curvature | — | Thm 6 / Cor 7: all orders | Thm 2 / Cor 2.1 | Agree: A_atom = 0 and B = E[TᵀH₀T] with the true tangent. |
| Whole tie, W = w(F) | — | refuted via the r = 2 example | open | Refuted only with negated rows (W-3); depth-2 support (W-4). |
| Partial atoms | — | counterexample to the simple rule | general formula; (19) "heuristic" | Mixed term required; local-readout certificate (W-5). |
| Limit-only ties | Thm 7 (finite vs limit) | — | Thm 4.1, 7.1 | One layer proved (7.1, confirmed with residual and W_O); depth open (W-6). |
| Detection complexity | — | — | (55)–(56); NP-complete / #P-hard | Strongly NP-complete (W-7). |

---

## Reconciled engine rule

This applies to a pure-sign or damped-Adam group h, for each positive-probability data event: each count vector over
(sequence, label) cells.

### 1. Detector

1. **Value-number rows at the finite level.**
   - Use linear expansion, residual sums, and mean/sum pooling as rational combinations.
   - Canonicalise softmax attention by query value number plus *normalised key histogram* (W-1).
   - Apply the parity rules: tanh odd, φ(t) − φ(−t) = t for SiLU/GELU, RMS odd, LN shift-invariant.
   - Masks and ReLU strata are recorded per coordinate.
2. **Limit level.**
   - Additionally rewrite μP softmax attention at init to the uniform mean over its normalised histogram.
3. **Classify each coefficient** a_kα = Σ_i r₀ᵢₖ J_i[:, α] (P113 (50); P96 Lemma 3):
   - **harmless**: J ≡ 0 (inactive stratum);
   - **exact atom**: the finite-level identity holds;
   - **limit-only**: only the limit-level identity holds, and a non-identity witness at the check width exists
     (interval evaluation at one random draw, P95 Thm 1);
   - **non-atom**: a witness exists at the limit level;
   - **unresolved** otherwise: REFUSE.
   - Whole-group or partial (per stratum).
4. **Atom probability.**
   - Use the exact rational sum over count vectors when C(L + B − 1, B) is enumerable.
   - With independent signatures, use (56); the cost is O(SB²).
   - Otherwise the problem is strongly NP-complete (W-7): report "atom probability not computed" and refuse the
     correction.
5. **First correction.**
   - Check whether Σ_i (H₀F_i)ᵀ·C_iα is identically zero, as a finite-level identity.
   - If it is, take the next jet (P96 Thm 12): derive from the order-2 score, or refuse. This does not happen in the
     i.i.d.-embedding grammar (W-3).

### 2. Derive or refuse

| Event | Derive | Stated assumption | Refuse when |
|---|---|---|---|
| Readout group, exact atom | P80 rule: A = A_zero, B = B_zero + E[WᵀH₀W] by arcsine | — | — |
| Hidden group, whole exact tie | A = A_lead, B = B_lead + E[WᵀH₀W], W = −η·E_loc[b·sgn(qᵀF)] by (58)/(16), with the backward field per unit as local readout | conditional local averaging at depth (P113 Thm 3 hypotheses); proved for one layer and separable groups; numerically at depth 2 (W-4) | first correction ≡ 0 and no order-2 derivation |
| Hidden group, partial exact atom | the same, plus 2E[r₀ᵀQ(L,A)] (and 2E[T₀ᵀH₀W] if r is even) | the mixed term is zero only under a W-5 certificate | pooled atom contraction with no mixed-term evaluation |
| Limit-only tie, one attention layer (W_V or W_O, ± residual) | P113 Thm 7.1: Gaussian integral (39) over (F, L), with Cov F by (41) and Γ_L by (35); A = A_lead | — (proved) | — |
| Limit-only tie, deeper | refuse by default; the W-6 formula for attention followed by an elementwise layer is a golden, not yet a rule | the Y-reversal symmetry (holds numerically at depth 2) | always, until O-2 |
| W_Q / W_K at uniform attention | report A₀ = B₀ = 0, so κ is undefined at leading order | — | κ requested |
| Damped Adam, ε* > 0 | no correction | an O(m^{-1/2}) error (not O(1/m)) unless a cancellation is certified | — |
| Damped Adam, ε_A/s_m ≍ m^{-1/2} | replace μ by k(c/‖v‖) (75) in W | as for sign | as for sign |

### 3. What to report

- A, B and κ = B/A, only when A is certified nonzero; c* only when A > 0 and B > 0.
- ΔB split into tangent-square, tangent-cross and mixed-acceleration parts.
- The atom probability.
- The Gaussian environment: covariance and rank. This is rank(C_train)(K−1) for F-only representations; add
  rank Γ_L for limit-only ties.
- a₁:
  - only on fully tied events;
  - or with α_bd from (59) where its density hypotheses are checked (readout identical rows: the closed form of P90
    W-3).
- An error rate m^{-1/2} only under a certified (SB): Gaussian-mixture inverse moment (69), or bilinear rank ≥ 2 (70).
- Particle estimates: no V-extrapolation without an expansion certificate (P113 §12).

### 4. Regression goldens

Each golden is an exact finite-width MC that reproduces at the largest m; numbers are from this round's logs.

| Golden | Limit | Largest-m MC | Excluded alternative |
|---|---|---|---|
| `pooled` E[b_true − b_lead] | 2/√π·(1 − 2Φ(−√m)) + 1/(2m) → 1.1284 | 1.12829 ± 0.00020 (m = 4096) | 1/(2m) |
| `tanh2` antisymmetric E b | 2κ²/(3π) = 0.07785, κ = E sech²Z | 0.07786 ± 0.00002 (4096) | 0 |
| `tanh2` control E b (w(F) rule) | 0.06602 | 0.06591 ± 0.00011 (4096) | 0 |
| `deep` E b | μ⁴E sech⁴(G + ½)/2 = 0.08550 | 0.08533 ± 0.00010 (2048) | 0.06400 |
| `attn` W_V, no residual | (1/π²)·½ = 0.05066 | 0.05115 ± 0.00018 (16384) | 0.07958 |
| `attn` W_V, residual | (1/π²)·√2/(√2 + 1) = 0.05935 | 0.05989 ± 0.00018 (16384) | 0.05066 |
| `attn` W_O, residual | 0.05935 | 0.05946 ± 0.00018 (16384) | 0.05066 |
| `embed` E[b_true − b_lead] | μ²c²/8 = 0.03840 | extrapolated 0.03858 ± 0.00020 | 0 |
| `attn_deep` E b | 0.0218 (referee) | 0.02178 ± 0.00038 (2048) | 0.0258 |
| `replication` | normalised histograms = numerical classes (144 / 18 pairs) | 0 missed | multisets miss 36 / 18 |
| `boundary` | E[G₂δ(G₁)] = −0.11516 (K = 4); α_bd = 0.0551; a₁ = 0.3308 | −0.11511 | — |
| `counting` | (56) = brute force | 1e-14 | — |

---

## Lean candidates (each tied to an engine computation)

1. `whole_tie_logK` (P96 Cor 8). If the law of the logits is invariant under class permutations, then
   E CE_y(f) ≥ log K for every y, because the average over y of CE_y is logsumexp − mean ≥ log K. This backs the
   engine's A_atom = 0 and its refusal to predict any expected gain on whole ties.
2. `perm_cancel` (P113 Thm 2 / P96 Thm 6, finite form). If E T is a class-constant vector and 1ᵀr₀ = 0, then
   E[r₀ᵀT] = 0. This backs A_atom = 0 and dropping r₀ᵀQ on whole ties.
3. `partial_atom_parity` (P113 Thm 4 / P96 Thm 4). Take an involution under which V and Q are odd, L is odd and A is
   even. Then ΔE a = 0 and ΔE b = E[WᵀH₀W] + 2E[r₀ᵀQ(L, A)]. This backs the engine's split of ΔB and keeps the mixed
   term in the rule.
4. `softmax_bounds` (P96 Lemma 1): ‖H(f)‖ ≤ ½, ‖H(f) − H₀‖ ≤ ‖Pf‖, ‖p(f) − p₀ − H₀Pf‖ ≤ ½‖Pf‖². These back every
   transfer bound the engine reports. It extends P89 candidate 4.
5. `attn_replication` (P95 (2.5)): softmax-weighted averages are invariant under replicating every key/value pair a
   times. This backs W-1's normalised-histogram canonical form, which is the soundness half of the detector.
6. `balanced_batch_gf` (P113 (56)): the coefficient-extraction formula for the balanced-batch probability, an
   identity over ℚ. This backs the engine's exact atom probability with independent signatures.
7. `gauss_sign_projection` and `damped_kernel` (P96 (58), P113 (75)): E[b·sgn(qᵀF)] = √(2/π)·Σ_bqF/√(FᵀΣ_qqF), and
   E[Z·ZᵀV/(\|ZᵀV\| + c)] = (V/‖V‖)·k(c/‖V‖). These are the evaluators of W(F) for sign and intermediate-ε damped
   Adam.
8. `richardson_three_point` (P113 (85)–(86)): weights (1/3, −2, 8/3), with a 5/8 remainder. Use it only under an
   expansion certificate.

---

## Open gaps (givens for the next round)

**O-1. Whole-tie local averaging at arbitrary depth.**
- Known: the curvature identity B_atom = E[TᵀH₀T] with the true tangent (P96 Thm 6, P113 Cor 2.1). The
  representation W = E_loc[b·sgn(qᵀF)] is proved for one layer and for separable groups (P96 Thm 16).
- Needed: the conditional empirical law of (backward field, forward input) per unit at any depth, plus the weighted
  boundary condition (P96 Thm 11).
- Numbers:
  - the depth-2 first-layer matrix under tanh(W₁· + ½), one token, K = 2, labels {1, 2}: B = μ⁴E sech⁴(G + ½)/2 =
    0.08550 (MC 0.08533 ± 0.00010, m = 2048). The one-layer formula (E φ′)² gives 0.06400 and is excluded.
  - Two independent tokens, K = 3, labels {1,2,3} on each, tanh bias: B = 0.06602 by w(F) (MC 0.06591 ± 0.00011 at m = 4096).

**O-2. Limit-only ties beyond one attention layer.**
- Known: one layer, a general batch, W_V or W_O, with or without residual (P113 Thm 7.1). Confirmed: 0.05066,
  0.05935 and 0.05935.
- Depth 2 (attention, then tanh(W₁·), step on W_V, rows AB(1)/BA(2), σ = 1): E b = 0.0218 by the referee formula
  of W-6, which includes the backward-field fluctuation C_a ~ N(0, 2E[tanh″(g)²]) independent of B_a. MC: 0.02237, 0.02196, 0.02132, 0.02178 ± 0.0004 at m = 128 … 2048.
  Without C_a the formula gives 0.0258, which is excluded. √m·E a = 0.1533, 0.1536, 0.1518, 0.1543 (± 0.0016) at m = 128 … 2048.
- Needed:
  - a general Γ that includes backward-field fluctuations;
  - a proof that the held tangent map, the acceleration and the leading signs depend on the innovations only at
    o(1). This gives ΔE a = 0 (Y-reversal) in μP graphs.
- Coordinate-level corrections are non-Gaussian (kurtosis 9). Only the global innovations are Gaussian.

**O-3. Partial atoms: which groups have a vanishing mixed term.**
- Known: ΔB = E[WᵀH₀W] + 2E[r₀ᵀQ(L,A)] (+ 2E[T₀ᵀH₀W] at even resolution order).
- P96's pooled counterexample: 2E[r₀ᵀQ] → 2/√π = 1.1284 (MC 1.12829 ± 0.00020 (m = 4096)).
- The natural embedding partial atom: the mixed term is ≈ −0.09/√m → 0, and ΔB → 0.03840 (MC 0.03858 ± 0.00020, slope −0.094).
- Conjecture (W-5): the mixed term vanishes whenever every atom coordinate's first-correction score is β_αᵀH₀F with
  a local readout contraction β_α. A proof is needed, together with a graph-level test for pooled contractions:
  W_Q, W_K, learned pooling queries, width-mean parameters.

**O-4. Even-order resolution.**
- Known: when Σ_i(H₀F_i)ᵀC_iα ≡ 0, the atom tangent is even in F at r = 2 (P96 Thm 9: 2κ²/(3π) = 0.07785).
- Known: for partial atoms with r even, the cross term 2E[T₀ᵀH₀W] and the gain −E[r₀ᵀW] can survive.
- Needed:
  - a proof that the i.i.d.-embedding grammar never yields r ≥ 2 on non-harmless strata, or an example where it
    does;
  - the r = 2 closed form for partial atoms.

**O-5. Detection: completeness and uniformity in m.**
- Known:
  - at a fixed m, a.s. relations = analytic identities, and they are decidable (P95 Thms 1 and 8);
  - normalised-histogram value numbering matches numerical equality on all prefixes of length ≤ 4 in the depth-2
    test transformer: 144 / 18 equal pairs, 0 missed, 0 false;
  - the cancelling-batch problem is strongly NP-complete.
- Needed:
  - completeness of the symbolic rule set (linear expansion, normalised histograms, ridge parities, RMS sign, LN
    shift) for the full grammar, uniformly in m;
  - a practical exact certificate for limit-level relations (the kernel nullspace by rational recursion, P95 §5.4)
    with attention and norms.

**O-6. First-order terms for hidden groups.**
- Known: the readout (59) closed form for identical rows: α_bd = −λλ_Rμ·Σ_{k tied}(1/K − q_k)(K−2)/√(2πK(K−1)),
  which gives 0.0551 and a₁ = 0.3308. Also b₁ = 0.023 (K = 4) and −1.015 (P90 §7).
- Needed:
  - α_bd and b₁ for hidden groups, from the local-tape law;
  - which hidden groups satisfy linear (SB).
- A one-signature matrix group shares its forward factor, so only the backward Gaussian's small ball matters (W-8).
  Limit-only ties are where t·log(1/t) can appear.

**O-7. Damped Adam.**
- Known: the direction hierarchy and the crossover kernel k (P113 Thm 11, (75)). The prior P80 check at κ = 0.1
  gives 0.4866 ± 0.0010 vs 0.4915.
- Needed:
  - E a(ε*) and E b(ε*) in closed form on hidden atoms;
  - whether the O(1/m) error at fixed ε* > 0 (given 4) holds beyond the readout example, since (74) gives only O(t).

**O-8. Particle estimator.**
- Known: there is no universal V^{-1/2} expansion (lattice, fractional exponent). For smooth h the gain bias is
  −σ²h′(0)/V. A curvature V^{-1/2} term arises from coincident means, 4f(0)√((1−ρ)/π)·σ/√V. The ratio does not cancel.
- Needed: a certificate the engine can check, from the particle program's own law, that selects the extrapolation
  (V^{-1/2}, V^{-1}, or none).
