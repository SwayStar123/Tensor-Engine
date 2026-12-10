# R4 -- adversarial referee of O8 (W08a, W08b)

Read and thought only; every check below is by hand. Sources read: spec v2 Task 5 item 5 / `INIT_NONATOMIC` / §C, R-T3 (wins),
P452 T3 (Lemma 2.2, Thm 2.1, Prop 2.5, E1, Ex 1.6, FB-G), W08a, W08b. Not re-read in full (cited through the workers and R-T3):
T1c, RESULT.md, W3, dichotomy_referee. Verdicts: HOLDS / HOLDS-with-fix / OVERCLAIM / WRONG / COND (conditional, correctly labelled).

## 0. Headlines

1. O8 as worded ("ν(ρ̄ = 0) = 0 on release-like data, p_k ≥ 1 − Ct") is **false for token data** and for scalar-type cells, **true
   with a certificate** for a list of matrix-vector classes. Both provers agree; the combined result (§4) is an interval plus class theorems.
2. W08a's "REFUTATION at k ≥ 3" is **correct but not new and mis-framed**: it is the constant-kernel (scalar) case of T3 §2.6 FB-G
   (continuous ν, p₃ → ½) and T3 Prop 2.5; the "analytic on an open full-measure set ⇒ ν(zero) = 0" form it refutes is a strawman
   (a function ≡ 0 on a component is analytic). The real requirement, "≢ 0 on every component", fails for data-independent kernels.
3. Two real errors: W08a §8(i)/(ii) (overlap ⟺ ρ̄ ≠ 0 for hidden Gaussian-column matrices ignores row dependence: CE rows sum to 0,
   flat-histogram zeros, W08b Prop M) and W08b's spec rewrites (#1 drops (J) and "B·P = 1"; #3/#4 say lim p_k = q_k, false when Z ⊋ Z_ex).
4. Exponent: the first-layer / embedding unseen-token mass is Σπ_j(1−π_j)^N, **N = (k−1)·B·P_in** (every input position of every training
   sequence feeds some loss). The spec's (k−1)B is the P = 1 case. W08a is right, W08b agrees (N = training input-token occurrences).

## 1. Verdict table

| # | Claim | Verdict | Note |
|---|---|---|---|
| a1 | W08a Thm 1 (Route 1: degree ≤ 2 in η̂, Fubini, ν arbitrary) | HOLDS | §2.1 |
| a2 | W08a Ex 1 (tie η̂_a = η̂_b ⇒ ρ̄ = 0) | HOLDS | all numbers re-derived, §2.1 |
| a3 | W08a Ex 2 (scalar sign, ν(dead) = C(k−1,(k−1)/2)2^{-(k−1)}, p₃ = 1 − Φ(tη̂)) | HOLDS, **not new**, class = constant kernel | §2.2 |
| a4 | W08a Ex 1.6 constant 2.4504 (Prop 8) | HOLDS | exact: √(2/π)(1 + √(2/π) + 4/π) |
| a5 | W08a Prop 3 (overlap kernel) incl. its own GELU correction | HOLDS | needs positive attention weights, H_unif |
| a6 | W08a Thm 4 (Gaussian-column k = 2 criterion) | HOLDS | the criterion; its use in §8 is WRONG (M1) |
| a7 | W08a Cor 4a / 4b (LM head, unused label) | HOLDS | |
| a8 | W08a Prop 5 (embedding row exact zero) | HOLDS-with-fix | needs untied readout (M2) |
| a9 | W08a Ex 3, Ex 4 | HOLDS | Ex 3 ⊂ W08b Prop M |
| a10 | W08a Thm 5 (k = 2, ν ≪ Leb) | HOLDS (redundant) | W08b Thm 4 gives it with no analyticity |
| a11 | W08a Prop 2, Prop 8, "p_k ≥ 1 − Ct only under margin" | HOLDS | add: Ex 1.6 itself satisfies 1 − Ct, §2.3 |
| a12 | W08a Prop 7, O-L1 | COND (unrefereed) | multi-argument Adam kernel at k ≥ 3 is M3a, §2.5 |
| a13 | W08a §8 (i)(ii) certificate, hidden matrices | **WRONG** | M1 |
| b1 | W08b Thm 1 (Bell(M) reduction) | HOLDS | with (T); finer S_V × S_V for untied |
| b2 | W08b Thm 2 / Cor 2.1 (interval; ≥ 1 − Ct refuted for atomic) | HOLDS | but §0 "p_k constant below t₀" OVERCLAIM (M4) |
| b3 | W08b Prop M, CE1 (5/8, 3/8), CE2 (3/8), CE3 (1/4) | HOLDS | all re-derived, §3 |
| b4 | W08b Thm 3a (independence zero) | HOLDS | centring needed (N) |
| b5 | W08b Thm 3b (k = 2 criterion) | HOLDS | Adam = sign only at ε̃ = 0 (S3) |
| b6 | W08b Thm 3c (support semiring) | HOLDS in class 𝒯 | |
| b7 | W08b Prop 3.4 (position mixing) | HOLDS | abstract sentence ambiguous (S1) |
| b8 | W08b Thm 4 (SGD ± mom, any k, B, atomless labels) | HOLDS given G2-linear | G2 for SGD not refereed (flagged by W08b) |
| b9 | W08b Thm 5 (k = 2 sign-type) | HOLDS | |
| b10 | W08b Thm 7 (sign, one gradient term per batch, (J)) | HOLDS under (J) | "pure input event" claim OVERCLAIM (M3) |
| b11 | W08b Thm 6 (margin lemma) | COND | (U) missing, honestly stated |
| b12 | W08b spec changes #1, #3, #4 | WRONG as worded | M3, M4 |

## 2. Re-derivations and attacks

### 2.1 Route 1 and the tie example (a1, a2)
Thm 1: P(η̂, δ) = N·D₁·D₂ polynomial in η̂ with jointly Borel coefficients; A = {δ : P(·,δ) ≡ 0}. For δ ∉ A the section is a nonzero
polynomial on open B, Lebesgue-null; Tonelli gives ∫_B ν(Z_η̂)dη̂ = Leb(B)·ν(A) and ν(Z_η̂) ≥ ν(A) pointwise, so equality a.e. HOLDS. Degree:
(full, trained): N linear; (trained, trained): bilinear; matrix-vector: L²-norm², degree 2 in η̂ but ρ̄ for a single tensor is η̂-free. Correct and
W08a's list of what it does not give is complete. Ex 1 re-derived: ⟨R,R⟩/n = 1, ⟨R,R'⟩/n = 1, ‖R'‖² = 3, ⟨u,R⟩ = 1, ⟨u,R'⟩ = 1 − 2 = −1, ‖u‖² = 3;
S → −ts(η̂_a − η̂_b), ‖Δy‖² = t²(η̂_a² + 2η̂_aη̂_b + 3η̂_b²) ✓; at the tie S/n = −tsη⟨R−e, 2R+e⟩/n = 0 exactly in the limit ✓. Genuine: a tied group
ratio can sit on the exceptional hyperplane. It is a constructed cell (u engineered), but nothing forbids it.

### 2.2 W08a Ex 2 and the "item-5 cell?" question (a3)
Hand check. α₀ = 0, χ_m = α_{m−1} − ℓ_m, α_m = α_{m−1} − a·sign(χ_m), a = tη̂. α₂ = 0 ⟺ (ℓ₁>0, ℓ₂<a) or (ℓ₁<0, ℓ₂>−a): probability
½Φ(a) + ½Φ(a) = Φ(a) ✓, so p₃ = 1 − Φ(tη̂) ✓ (T3 FB-G has the same event with A = 1: P(E) = Φ(tA) ✓). First order: T = η̂Σ_{m<k}sgn ℓ_m, dead iff the
k−1 signs balance: C(k−1,(k−1)/2)2^{-(k−1)} (k = 3: ½; k = 5: 6/16 = 3/8 ✓), 0 for k even ✓. Stronger than W08a says: for k even the tangent is dead **never,
also at finite t** (α_{k−1} is an odd multiple of a, parity), and for k odd the first-order zero is exact up to O(t): flips need |ℓ_m| < (m−1)a, so
Z = Z_ex up to O(t) and lim p_k = 1 − C(k−1,(k−1)/2)2^{-(k−1)}. Thm 2.1 hypotheses hold (NA₀(iii): scalar gradient χ̊_m = −ℓ_m ≠ 0 a.s., deterministic limit),
so it is **not** an in-law cell (item 6 needs a zero-limit gradient) and not excluded. It is an item-5-family cell as a scalar gate / residual multiplier
with nonzero deterministic gradient (T3 §2.6 treats exactly this under item 2). The class: parameters whose gradient kernel is **data-independent**
(scalar, bias, shared direction): c_m ≡ const and (J) fails (no row variability), so Σ_m ε_m c_m balances on sign patterns of positive probability
under any ν, atomless included. For data-dependent kernels the same sum is Σε_mκ(ξ_k,ξ_m), a hypersurface for each sign pattern, null once ≢ 0 on that
pattern (T3 Lemma 3.5): the true O8 sub-question is that witness per component, which neither file proves for deep programs. Verdict: HOLDS; relabel
"REFUTED for constant-kernel cells (T3 FB-G, Prop 2.5, R-T3 §8.2 already say so); (AN) ⇒ ν(zero) = 0 is not a theorem and was never proved at k ≥ 3".
Adam/Lion remarks check against T3 Prop 2.5 (λ* null for atomless ratios; Lion positive mass for every β).

### 2.3 The Ct form and Ex 1.6 (a4, a11, b11)
C = 2φ(0)E[A], A = 1 + √(2/π)(1 + |ξ|), ξ ~ N(0,I₃): E|ξ| = 2√(2/π) = 1.5958, E[A] = 1 + 0.79788 + 1.27324 = 3.07112, C = 0.797885·3.07112 = **2.4504** ✓.
Series 1 − p₃ = Ct − (φ(0)/3)E[A³]t³: E[A³] = c³ + 3c²bE|ξ| + 3cb²E|ξ|² + b³E|ξ|³ with c = 1.79788, b = 0.79788, E|ξ|² = 3, E|ξ|³ = 4·E|ξ| = 6.383:
5.811 + 12.347 + 10.301 + 3.242 = 31.70; t = 0.05: 0.12252 − 0.13298·31.70·1.25e-4 = 0.12252 − 0.00053 = 0.1220 ✓ (T3's quadrature).
**Missing observation (both files):** 2Φ(x) − 1 ≤ √(2/π)x for x ≥ 0, so in Ex 1.6 p₃(t) ≥ 1 − Ct holds for **every** t > 0 with C = 2.4504. Ex 1.6 refutes a
uniform t₀ (and the order better than t), not the form 1 − Ct. The form is false only when ν(Z) > 0; the correct general form is p_k(t) ≥ 1 − ν(Z) − C't
under the margin premise (W08a Prop 8, W08b Thm 6). Prop 8's proof (ν(|s| ≤ tL) ≤ E[2tLM]) is correct.

### 2.4 Embedding-row mass: which exponent (a8)
Row j of an untied embedding gets a gradient from position p iff the input token at p is j, and every input position of a training sequence feeds its own
loss term (attention mixing only adds more positions). So the zero event is "t' ∉ the (k−1)·B·P_in training input tokens" and the first-position mass is
Σπ_j(1−π_j)^{(k−1)BP_in} (iid tokens). A sequence of P+1 tokens has P_in = P inputs (the last token is label only). **Decision: all B·P positions count;
spec's (k−1)B is the P = 1 special case.** Muon: X ↦ p(XXᵀ)X and exact polar G(GᵀG)^{+1/2} both keep a zero column zero ✓; Adam 0/(0+ε) = 0 ✓; sign(0) = 0 ✓.
**Hypothesis missing in W08a Prop 5:** untied readout. With a tied table every row of E also receives the softmax gradient (1/V − 1[y=v]) from the head, so the
zero fails for E (the diagonal S_V reduction of W08b Thm 1 still holds; W08a's open item 5 is thereby closed). Weight decay: ΔE e = −η̂λ(k−1)E₀e ≠ 0, and for a read
that is E₀e itself the coherent response is nonzero, so Prop 5 is an AdamW exclusion, not just a statement about the update norm.
Pooled over BP read tokens (first-layer matrices): zero iff all unseen, P = E_S[(1−π(S))^{BP}] ✓ (W08b); uniform π: (1−N/V)^{BP} ≤ P because |S| ≤ N ✓.
W08b's "P ≤ (1−1/V)^N" and "e^{-8} at V = 2^17, N = 2^20" hold for uniform π only: Σπ_j(1−π_j)^N ≥ (1−Σπ_j²)^N by Jensen, and a Zipf tail has far more
unseen mass (Good-Turing) than e^{-N/V}. The "rare-token event" conclusion is right, the number is not for real corpora (S1).

### 2.5 Thm T scope
Dichotomy Thm T: SGD any k; Adam/sign/Lion only level L1; fixed batch. Both files lift to ρ̄_*^{(k)} for every k and fresh batches via "init-limit object" (W08a O-L1,
W08b Prop 3.4'). The history map Q₀(G^{(1..m)}) for Adam at k ≥ 3 is a *joint* function of several kernel arguments from different batches (M3a), and positive
homogeneity used in W08b 3.4'(d) (Q₀(v₀h) = sign(v₀)Q₀(h)) needs ε̃ = 0; with ε̃ > 0 it fails. Both are labelled conditional: correct. The engine must not cite Prop 7 /
Prop 3.4' as proved. SGD any k is inside T-S; fresh batches are the unrefereed lift.

## 3. Hand checks of masses and examples (all exact)

- CE1: V=3, π=(½,¼,¼), B=P=1, k=2. P(tok₂ ≠ tok₁) = 1 − Σπ² = 1 − (¼+1/16+1/16) = 5/8 = Σπ_j(1−π_j) = ¼ + 3/16 + 3/16 ✓. Seen: w = 1/3·1 − e_y ≠ 0. p₂ = 3/8 ✓ for all t < t₀; Z = Z_ex (independence, exact).
- CE2: V=2, pairs (x₁→x₂),(x₂→x₃), read b. Pairs (x₁,x₂): (a,a) unseen, prob ¼; (b,a),(a,b): occ one, w = ½1 − e_y ≠ 0; (b,b): occ 2, labels (b, x₃): w = (1−c_a, 1−c_b), c_b ≥ 1, zero iff x₃ = a: prob ¼·½ = ⅛. ν(Z) = ¼ + ⅛ = **3/8** ✓.
- CE3: V=2 ⇒ δ(p) = c(p)(R₁−R₂) is rank one, c keeps its sign (±½ + O(t)), so on E = {x₃ = x₁, x₄ ≠ x₂} sign(G₂) = −sign(G₁) entrywise, W₂ = W₀ exactly. P(E) = ½·½ = **¼** ✓. The stated reason ("logit gradients keep their sign") is correct only because V=2 makes δ rank one (otherwise Θ(t) entries of D(r) flip sign), see S2. V ≥ 3: w² = −λw¹ with λ > 0 impossible on a coordinate outside {y₁,y₂} ✓.
- W08a: (3/4)⁴ = 81/256 = 0.3164 ✓; (49/50)^10 = 0.8171 ✓; Ex 3: a^{(1)} = (−½,½), a^{(2)} = (½,−½), ⟨a,C⟩ = 0 ✓ (needs every label used, BP ≥ V).
- Prop M: D_b = ⟨r,w_b⟩, w_b = (|occ|/V)1 − c; SGD ρ̄ = ‖D_b‖/(Σ‖D_a‖²)^{½}; sign: Stein E[sign(g)x_b] = √(2/π)D_b/‖D‖ ✓; Muon: polar(D)e_b = D(DᵀD)^{+½}e_b = 0 ⟺ e_b ∈ ker D ⟺ w_b = 0 ✓.

## 4. Reconciliation

Where they differ: (i) W08a says Q1 REFUTED at k ≥ 3, W08b says scalar-type OPEN: W08a settles the constant-kernel case negatively, data-dependent kernels remain open. (ii) W08a proves exact zero masses for E rows (Prop 5), W08b the pattern reduction and the semiring; W08b's "position mixing kills the first-layer zero" concerns matrices **reading** RMSNorm(E_tok+pos) (post-attention and with absolute positions / BOS), while W08a's E-row zero survives positions and BOS (only unseen non-BOS tokens). Complementary. (iii) W08a treats hidden Gaussian-column matrices as "overlap ⟺ ρ̄ ≠ 0"; W08b (Thm 3b + H-bwd, Prop M) is correct that this needs backward-row independence. (iv) W08a: tied embeddings break the reduction; W08b: diagonal S_V works (untied has the finer S_V × S_V, so fewer patterns).

**Best combined statements (for RESULT.md).** Setting: width limit at init, H_unif, μP head (χ̊ = 1/V − e_y), Thm 2.1 hypotheses, Z = {ρ̄ = 0 or undefined}, Z_ex ⊂ Z the exact zeros.
- **R1 (interval).** Token data (finite support): ∃ t₀ > 0 uniform in δ with 1 − ν(Z) ≤ p_k(t) ≤ 1 − ν(Z_ex) for t < t₀ (needs NA_t at each atom of Z^c); equality of the ends iff Z = Z_ex. For ν(Z_ex) > 0, p_k ≥ 1 − Ct fails for every C (CE1: p₂ = 3/8). Continuous ν: lim inf p_k ≥ 1 − ν(Z), no uniform t₀ (Ex 1.6); p_k ≥ 1 − ν(Z) − Ct under the margin premise, and Ex 1.6 attains it with C = 2.4504.
- **R2 (reduction).** Under (T) the cell depends on δ only through the coincidence partition of token occurrences (S_V diagonal; S_V × S_V for untied): ≤ Bell(M) patterns, independent of V.
- **R3 (exact zeros).** (a) Untied embedding row, any optimizer, any depth, no decay: zero iff the read token ∉ the (k−1)BP training input tokens, mass Σπ_j(1−π_j)^{(k−1)BP} (pooled: E_S[(1−π(S))^{BP}]). (b) Independence zero: read column independent of all training columns and centred ⇒ ρ̄ = 0 for every optimizer and k. (c) Gaussian-column matrix, k = 2, sign/Lion/Adam(Q_ε̃): ρ̄ = 0 ⟺ Σχ̊_uC_ur_u = 0 in L²(r) (or G ≡ 0); under K_ρ ≻ 0 on {C_u ≠ 0} ⟺ every C_u = 0. (d) LM head with an unused label: k = 2 any Q above, and sign at every k: ρ̄ ≠ 0 ⟺ some training position overlaps the read (positive cross-Gram); GELU/relu MLP before the head makes overlap automatic. (e) Flat histograms (Prop M, Ex 3) and V = 2 cross-step cancellation (CE3) are further zeros in Λ-type models; in a transformer unproved.
- **R4 (nonvanishing).** SGD ± momentum, any k, B, atomless labels, linear cells: ν(ρ̄ = 0) ≤ ν(∀u C_u = 0) (given G2-linear). Sign with one gradient term per batch under (J): ρ̄ = 0 ⟺ c_m = 0 for all m, or a parallel-row class balances (an input × label-sign event, **not** a pure input event). k = 2 sign-type any B (Thm 5/Thm 3b).
- **R5 (scalar / constant-kernel cells).** Sign: ν(first-order dead) = C(k−1,(k−1)/2)2^{-(k−1)} for odd k, 0 for even k (exact by parity); p₃ = 1 − Φ(tη̂). Adam: dead only at the root λ*(β) (null for atomless ratios); Lion: positive mass for every β.
- **R6 (multipliers).** For a.e. η̂ ∈ B (per-group constants, degree ≤ 2 polynomial): ν(Z_η̂) = ν(A), A = {P(·,δ) ≡ 0}; not true at tied ratios (Ex 1).
- **R7 (engine).** Report p_k as the interval [1 − ν(Z), 1 − ν(Z_ex)] with ν(Z_ex) from exact certificates; a data-event zero never yields K_S = ∅ unless ν(Z_ex) = 1 (a.e.-valid).

## 5. MUST-FIX (exact corrected statements)

**M1 (W08a §0 Q2, §8(i), §8(ii) certificate, §3 "mass").** Replace "ρ̄ ≠ 0 ⟺ token-set overlap of the read prefix with training prefixes at positions with χ̊_u ≠ 0" for Gaussian-column hidden matrices by: "non-overlap ⇒ ρ̄ = 0 (sound ZERO tag, Thm 3a/3c). Overlap ⇒ ρ̄ ≠ 0 only (i) for the LM head with an unused label (Cor 4a/4b) or (ii) when the backward rows satisfy K_ρ ≻ 0 on {u : C_u ≠ 0} (H-bwd, W08b Cor 3b); with CE the rows of χ̊ sum to 0, K_ρ has rank ≤ V−1, and flat-histogram zeros (W08b Prop M, W08a Ex 3) occur with overlap present. Elsewhere the NONZERO tag is unavailable (PATTERN_NONZERO)." The mass E_{S'}[(1−π(S'))^N] is then a **lower bound** on ν(Z), exact only under (i)/(ii).

**M2 (W08a Prop 5).** Add "untied readout (no gradient to E's rows other than through the gather)". Corrected: "A read token j ∉ the (k−1)·B·P_in training input tokens has ΔE e_j = 0 exactly at every finite n under sign, Adam (no decay), Lion, Muon, SGD; mass Σπ_j(1−π_j)^{(k−1)BP_in}; pooled over BP independent read tokens E_S[(1−π(S))^{BP}]. Tied embeddings and decoupled decay give ΔE e_j ≠ 0 (O3)." The spec sentence becomes: "a first-layer table row at a token unseen in the (k−1)BP_in training input slots is exactly zero".

**M3 (W08b §0 Q1, Thm 7 use, spec change #1 and #5).** Thm 7's hypotheses are: sign descent, **one gradient term per batch (B·P = 1)**, matrix-vector cell, (J). Corrected: "Under (J), ρ̄ = 0 ⟺ c_m = 0 for all m < k. If (J) fails by parallel rows (same input, or a linear segment to a shared readout, or no rows at all: scalar), ρ̄ = 0 ⟺ Σ_{m ∈ class} ±ε_mc_m = 0, an event in the label signs ε and the inputs, of positive probability for data-independent kernels (R5) and a hypersurface per sign pattern otherwise, so (AN)-type witnesses are **not** avoided there." Delete "contained in a pure input event" from the abstract. Spec #1's last sentence: "sign descent at one gradient term per batch under (J)". Causal-LM batches have P ≥ 1 terms per sequence: Thm 7 does not cover release data.

**M4 (W08b §0 Q3, spec changes #1, #3, #4, Thm 2).** (a) "p_k(t) is constant below it" holds only when Z = Z_ex (Thm 2(c)); say "p_k(t) ∈ [1 − ν(Z), 1 − ν(Z_ex)] for t < t₀". (b) Replace "for a continuous data law the probability tends to q_k as the base lr goes to 0" by "lim inf_{t→0} p_k(t) ≥ 1 − ν(Z) and lim sup ≤ 1 − ν(Z_ex) (Adam's Θ(t²) first-order zeros keep Z ⊋ Z_ex possible); equality when Z = Z_ex". (c) Define q_k := 1 − ν(Z) (lower end), not "the attainment probability" in the same sentence that reports an interval. Same fix to W08a spec #3 "for every small base lr" (valid only for finite support).

**M5 (W08a §0, Q1, Ex 2 label).** Replace "REFUTED for k ≥ 3 in the form (AN) ⇒ ν(zero) = 0" by "ν(ρ̄ = 0) > 0 for constant-kernel cells under sign at odd k (Ex 2 = T3 FB-G with A ≡ 1; also T3 Prop 2.5, R-T3 §8.2); the remaining target is ≢ 0 on every component of the data domain for data-dependent kernels". Cite FB-G.

**M6 (both: the Ct form).** State that Ex 1.6 satisfies p₃(t) ≥ 1 − 2.4504t for all t (concavity of 2Φ − 1), that the form fails only through ν(Z) > 0, and the corrected O8 target "p_k(t) ≥ 1 − ν(Z) − Ct" (§4 R1). The spec's O8 line should be replaced by the pair: certify ν(Z) by class theorems (R3, R4) and the margin premise for C.

## 6. SHOULD-FIX

- S1 (W08b Prop 3.4, §0): (a) "position mixing kills the first-layer zero" means matrices reading attention/post-attention or position-augmented features; the table row E and pre-attention W_Q/W_K/W_V with RoPE keep token zeros. (b) The e^{-8} estimate and "P ≤ (1−1/V)^N" are uniform-π only; give Σπ_j(1−π_j)^N and the Good-Turing reading for Zipf.
- S2 (W08b CE3): justify by V = 2 ⇒ δ(p) = c(p)(R₁−R₂) rank one with c keeping its sign; for V ≥ 3 sign(D(r)) flips on an O(t) row fraction, so "U₂ = −U₁ entrywise" is not available.
- S3 (W08b Thm 3b, 3.4'(d)): "Adam/Lion at step 1 are sign" only at ε̃ = 0; at fixed relative ε̃ use Q_ε̃ (odd increasing: W08a Thm 4 covers it). The homogeneity step Q₀(v₀h) = sign(v₀)Q₀(h) needs ε̃ = 0.
- S4 (W08a Thm 5): mark as superseded by W08b Thm 4 (labels-Fubini needs no analyticity); keep only for non-atomless-label cases if any.
- S5 (both): Muon at k ≥ 2 beyond Prop M and Thm 3a is open; say it once in the cell table, not in prose.
- S6 (W08b Thm 4): the cell "own-W φ change" with two trained factors has a quadratic numerator aᵀAa; nullness still holds if A ≢ 0 but "linear in a" is not the statement; restrict to one trained factor or add "A ≢ 0".
- S7 (W08a §9 #5): "ν enters only as π and the coincidence structure" is true only under (T) and iid tokens; say so.
- S8 (certificate size): per-pattern enumeration is Bell(M); the Lean checker must verify a class-level formula (closed-form mass, certified partition), not a list; the mass identity Σmasses = 1 with symbolic exponent is a polynomial identity only at fixed numeric (k,B,P).

## 7. Engine consequences (sound? decidable?)

1. **No K_S = ∅ from a data event: sound in both files** (W08a §8, W08b 5.1). Keep: a ZERO cell with ν(Z_ex) < 1 lowers the *upper* end of p_k and never removes k from K_S; with ν(Z_ex) = 1 it is the existing a.e.-valid certificate.
2. **Attainment as an interval for token data:** sound (R1). The lower end needs a NONZERO tag on every atom outside Z; atoms without a tag go into Z (conservative) or into stated `PATTERN_NONZERO` (then the lower bound is conditional and reported so).
3. **Certificates.** Sound and decidable as checks: support-disjointness (existing fact (a), extended with the ⊤ class and BOS/pos), exact label-sign/histogram equalities (rational), partition + mass (finite Boolean algebra, class-level formula, S8). Sound only with their hypotheses made syntactic: positive attention weights (H_unif), fresh independent matrices, centring for the independence zero (Thm 3a), "unused label" counting fact for the LM-head NONZERO, H-bwd for hidden-matrix NONZERO (M1). W08a's "matmul-once typing" has no executable checker (dichotomy G1); without it the NONZERO tags are undetermined.
4. **Scalar / constant-kernel cells** (R5) must be classified from the graph (a parameter whose gradient column is data-independent and which has no row axis): sign at odd k gets the Σsign = 0 event, Lion the mass of T3 Prop 2.5, Adam the λ* null set; the spec's INIT_NONATOMIC premise is false there and must not be stated as holding for them.
5. **Dichotomy citations:** Thm T within scope = SGD any k (T-S) and Adam/sign/Lion level L1 at fixed batch; every use for ρ̄_*^{(k)} at k ≥ 3 with fresh batches (Prop 7, O-L1, 3.4') is COND and must be a stated premise, not a certificate.
6. **Pooling convention** (W08b Lemma P: ρ̄²_pool = 0 iff every position zero) is an assumption about `onset`; check before the engine reports a pooled mass.

## 8. Ten-line summary

1. O8 as worded is false for token data and for constant-kernel scalar cells; both provers agree, and the combined result is an interval plus class theorems.
2. W08a Ex 2 (sign scalar, ν(dead) = C(k−1,(k−1)/2)2^{-(k−1)}, p₃ = 1 − Φ(tη̂)) re-derived and correct; it is T3 FB-G with A ≡ 1, a genuine item-5-family cell (Thm 2.1 holds), not new; relabel (M5).
3. Ex 1.6 constant 2.4504 exact (√(2/π)(1+√(2/π)+4/π)); Ex 1.6 itself satisfies p₃ ≥ 1 − Ct for all t, the form fails only through ν(Z) > 0 (M6).
4. Embedding mass exponent: N = (k−1)·B·P_in, all positions count; W08a right, spec's (k−1)B is P = 1; Prop 5 needs an untied readout (M2).
5. W08a §8 "overlap ⟺ ρ̄ ≠ 0" for hidden matrices is WRONG (flat-histogram zeros, CE rows sum to 0); W08b Prop M/Thm 3b is right (M1).
6. W08b Thm 7 needs (J) and one gradient term per batch; "pure input event" is false in the parallel-row class (M3); (AN)-type witnesses are not avoided there.
7. W08b spec rewrites #3/#4 say lim p_k = q_k and "constant below t₀": only when Z = Z_ex; correct to lim inf ≥ 1 − ν(Z), lim sup ≤ 1 − ν(Z_ex) (M4).
8. All hand masses re-derived exactly: 5/8, 3/8 (CE1, p₂), 3/8 (CE2), 1/4 (CE3), 81/256, 0.8171; W08b Thm 1/2 and Prop M HOLD, Thm 3c HOLDS in class 𝒯.
9. Route 1 (degree ≤ 2, Fubini, a.e. multipliers) HOLDS; the tie example HOLDS and shows an engine-tied ratio can be exceptional.
10. Engine: no K_S = ∅ from data events (sound), attainment reported as an interval, certificates sound only with syntactic hypotheses; Prop 7/O-L1/3.4' stay conditional premises.
