# R1: adversarial referee of W01a_O1.md and W01b_O1.md (open problem O1, 5c, p = 1, fresh batches, V-way head)

Read only; nothing run. Every check is by hand. Sources read: both files, `P452_referee_T3.md`, `P452_referee_T1.md` (these win
over P452), T1c's NA₀ text (lines 51, 100-147, 194-195). Not re-read: `dichotomy_referee.md`, `generic_dichotomy/RESULT.md`
(claims resting on DICH Thm B/T are marked UNCHECKABLE here; both files already mark them CONDITIONAL). Labels:
CONFIRMED / CONFIRMED WITH GAP / WRONG / UNCHECKABLE. "a" = W01a, "b" = W01b.

## 1. Verdict table

| # | Claim | a | b | Verdict |
|---|---|---|---|---|
| 1 | Euler: S_u = ⟨y_u, ∂L/∂y_u⟩ = φ(z_u), φ(z) = ⟨softmax z − e_ℓ, z⟩, exactly at every n (final norm, y_u feeds only z_u) | §1 | F3 | CONFIRMED (⟨χ, R y/n⟩ = ⟨χ, z⟩; gain case ⟨x̂, g⊙dy⟩ = ⟨y, dy⟩) |
| 2 | Thm 1(a)/(b) sequential quotient, init term, order of limits | Thm 1 | Thm 1 | CONFIRMED WITH GAP (G1, G2 below) |
| 3 | C^{1,1} bound removes the O_P(1/n) init term from the increment, for every t_n → 0 | Step 2-3 | (b) | CONFIRMED (re-derived: ‖∇φ − χ̊‖ ≤ ‖χ(z) − χ(0)‖ + ‖Hz‖ ≤ 2‖z‖, ‖H‖_op ≤ 1, norm convex on the segment) |
| 4 | Exact law √n⟨χ̊, z₀⟩ ~ N(0, σ²‖χ̊‖² rms(y)²) | (b) | (c) | CONFIRMED WITH GAP: "iid symmetric R" gives it only asymptotically; exact needs Gaussian R and ε_norm = 0, unit gain |
| 5 | (NS+) is a hypothesis of Thm 1 | (h2) | "NOT needed" | b RIGHT. (NS+) only certifies a descent pairing (lost under FB). Q₀ for Muon is a continuous polynomial map normalised by ‖M‖_F, so only ‖M‖_F > 0 is used. a's (NS+) is superfluous |
| 6 | Weights under FB: a w_{l,k} = Σ_{m=l}^{k−1} β^{m−l}; b W_{k−1,l} = Σ_{m=l}^{k−1} a_{m,l} | §1 | §2 | CONFIRMED, same object. Coefficient of g_l in θ_{k−1} − θ₀ for a linear step filter; c_m = Σ_l a_{m,l} only on a constant history. Dampening (a_{m,1} = β^{m−1}, a_{m,l} = (1−d)β^{m−l}, l>1) and Nesterov (β^{m−l+1} + [l=m]) are all > 0, so b's version is the general one and a's is its heavy-ball case |
| 7 | Lemma D: decoupled weight decay invisible to c_{u,k} (untied independent readout) | Lemma D | excl. | CONFIRMED WITH GAP (G3: only decoupled decay) |
| 8 | Prop 2 (causal centring): T_u independent of ℓ_u, c(ℓ) = T̄ − T_ℓ, Σ_ℓ c = 0, unseen labels share T_∅, c(unseen) = (1/V)Σ_seen(T_v − T_∅) | Prop 2 | — | CONFIRMED (re-derived; unseen rows get gradient (1/V)Σy, so T_∅ ≠ 0 in general) |
| 9 | Thm 3 SGD ± momentum kernel form, V-diagonal Θ | Thm 3 | Thm 3 | CONFIRMED. Both V-diagonality arguments (R_v ↦ −R_v with J forward-only; ∂_{R_{v''}}z_v = δ y/n) hold. T1 Prop 2.2 check redone: c_{u'} = −[1/2 − 1/4 + 1/8] = −3/8, c_u = −[1/2 − 1/4 − 1/4] = 0 |
| 10 | Thm 4 (b): k = 2, B·T = 1 in batch 1, five optimizers: c = −G(ℓ_u, ℓ_1) A(u,1), A label-free | — | Thm 4 | CONFIRMED WITH GAP (G4: Adam at H_ε is not sign) |
| 11 | Thm 4' (b): sign with B·T = 1 per step, any k: c = −Σ_m G(ℓ_u, ℓ_{u_m}) A(u, u_m) | — | Thm 4' | CONFIRMED (memoryless sign: U_*^{(m)} = sign G0^{(m)}, additive over m; CE3 consistent) |
| 12 | Prop 4 (a): sign-type readout-only Gaussian class, k = 2 | Prop 4 | — | CONFIRMED (E[y sign G] = Cov/sd·√(2/π); T_v = −η̂√(2/π) γ_{κ₀,v}/σ_v) |
| 13 | Thm 4 (a) Route 1: c = Σ_g η̂_g c^g, a.e. multipliers | Thm 4 | Lemma 1 | CONFIRMED WITH GAP (G5: a.e. needs the ≥ step; vacuous on a tied ray, both say so) |
| 14 | Thm 5 (a): continuous ν, SGD ± mom, ν(c = 0) = 0 under (AN-Θ) | Thm 5 | — | CONFIRMED (conditional on stated (AN-Θ) incl. strict PD of Θ_train, Θ continuous on the diagonal, analytic off it, Ω connected). No divisibility condition needed |
| 15 | Thm 6 (b): continuous ν, sign (B·T = 1) or plain SGD, ν(c = 0) = 0 when V ∤ (k−1) | — | Thm 6 | CONFIRMED conditional on (AN). The diagonal value −A(ξ,ξ)(N_{ℓ_u} − (k−1)/V) ≠ 0 is right. The V ∤ (k−1) hypothesis is sufficient only; for SGD a's Thm 5 removes it |
| 16 | Q3: P452 T1 §1 "verbatim" fails at the NA₀(ii) check; fix on label-aggregated classes | PARTIAL | PROVED+A1-A4 | CONFIRMED WITH GAP: the same finding. See §3 for the exact condition (a right, b's necessity marks overclaim) |
| 17 | Z1 decoupled read context ⇒ c = 0 and s̄ ≡ 0 for every t, k, optimizer (odd networks) | Prop 6/7a | Z1 | CONFIRMED for odd bias-free nets (flip of E_τ, τ ∈ ctx(u); trajectory invariant). Non-odd SwiGLU: CONFIRMED WITH GAP (G6) |
| 18 | Trained hidden layers/attention do not remove Z1; shared mean-carrying component, BOS, positional table, bias do | Prop 7 | Thm 5 | CONFIRMED (both agree; a's remark that rotary is "not odd" is WRONG, see S5) |
| 19 | Z2/Bal weighted label balance ⇒ c = 0 (SGD; sign at B·T = 1); empty if (k−1)BT < V | Z2 | Bal | CONFIRMED (a's weighted form is the general one). "Impossible" needs the ℚ-independence premise on Θ values |
| 20 | Z3/Z5 cross-batch cancellation (sign: U_2 = −U_1) | Z3 | Z5 | WRONG as stated for V ≥ 3 (M4) |
| 21 | Z4 (a) readout-row balance, in law (CE-C) | Z4/CE-C | A1/CE1 | CONFIRMED (outside Thm 1) |
| 22 | b's Z4 support events (relu active sets disjoint, antipodal) | — | Z4 | CONFIRMED (T3 Prop 3.3 necessity); a's zero list omits it |
| 23 | Lemma 2 (pattern invariance): c depends on δ only through (token/position pattern, label partition) | — | Lemma 2 | CONFIRMED for iid Gaussian-type tables, untied (relabel E and R by bijections; E and R independent, so label-vs-input coincidences are irrelevant) |
| 24 | "k ∈ K_S for ν-a.e. δ iff ν(c = 0) = 0" and "p_k(t) → 1 − ν(c = 0)" | no | R1, §6.3, §9.1 | WRONG (M1) |
| 25 | Decision rule NZ step 4: no Z1/Z2/Z3 in support + ℚ-independence ⇒ k ∈ K_S | §6 | D3 | WRONG/UNSOUND for a (M3); b's D3 is a stated premise with enclosures, acceptable |
| 26 | Engine consequence: never K_S = ∅ from a data event | yes | yes | CONFIRMED |
| 27 | Thm 4 dichotomy transfer (a.e. constants, fresh batches) | CONDITIONAL | "says nothing" | UNCHECKABLE here (DICH not re-read); both labels cautious and correct |

## 2. Hand checks of every counterexample

- **CE-A (a), CE4 (b).** V = 2, k = 2, readout-only, y = x/rms x, x = E_tok iid. Update row v is Q(χ̊_v y_a)_i, a function of y_a only.
  z_{b,v} change = ⟨Q, y_b⟩/n → E[Q]E[y_b] = 0 (y_b independent, mean 0) for every Q. So T = 0, c = 0, s̄ ≡ 0. CONFIRMED.
  Same token: for SGD c = −η̂(δ_{ℓ,1} − ½) = ∓η̂/2 CONFIRMED; for sign c = ∓η̂√(2/π) (T_v = −η̂ m₁ sign χ̊_v), not ∓η̂/2.
  a's "any optimizer, c = −η̂(δ − ½)" is true for SGD only (S3).
- **CE-B (a).** z̄₁ = −tχ̊₁ = (t/2, −t/2). χ₂ = (σ(t), −σ(t)) (softmax(z̄₁) = (σ(t), 1−σ(t)), minus e₂). z̄₂ = (t/2 − tσ(t), ·) = (−a, a),
  a = t(σ(t) − ½) = (t/2)tanh(t/2) = t²/4 + O(t⁴). ⟨p, z̄₂⟩ = a tanh a. S = a(1 + tanh a) (ℓ=1), −a(1 − tanh a) (ℓ=2). c = −Θ[(δ_{ℓ1} − ½) + (δ_{ℓ2} − ½)] = 0.
  Heavy ball: w_{1,3} = 1 + β, w_{2,3} = 1, c = ∓Θβ/2. CONFIRMED. V = 2 only; it exhibits c = 0 with s̄ = Θ(t²) ≠ 0 under FB.
- **CE-C (a), CE1 (b), CE5 (b).** CE-C: Σχ = 2p − 1 = tanh(ε'/2)(1, −1) with ε' = O_P(n^{-1/2}); SGD moves z by O(t n^{-1/2}) → 0;
  sign rows move ∓tτ sign(y), so z̄ = (−b, b), b = tτ m₁, φ = b tanh b, S = b(1 + tanh b) (ℓ=1), τ = ±1 w.p. ½. CONFIRMED, two-point law. Adam at H_ε
  (ε ≫ n^{-1/2}): step g/(|g| + ε) = O(n^{-1/2}) → 0. Under H_ε Adam the map is continuous at 0, so NA₀(ii) is not even needed for Adam (T1c line 141);
  CE-C then says: Adam-H_ε on a balanced class is deterministic (s̄ = 0), not in law. CE1: zero-init readout, χ̊₁ + χ̊₂ = (−½, ½) + (½, −½) = 0,
  R = 0 ⇒ every gradient exactly 0, θ₁ = θ₀ for all optimizers (sign 0 = 0, Adam 0/(0+ε) = 0). CONFIRMED. CE5 CONFIRMED (same mechanism, relu, Gaussian R).
- **CE-D (a).** x = E_tok + E₀: ‖x‖²/n → 2, K_{ab} = 1/2, K_aa = 1. SGD: T = −η̂·½·χ̊₁ = (η̂/4)(1, −1); c = −T_ℓ = ∓η̂/4. CONFIRMED.
- **CE-E (a).** Rests on T3 E1 (sign E[qs′] = 0, referee-confirmed; Adam nonzero). The value 0.34625 at (0.9, 0.999): UNCHECKABLE by hand here. The referee's β₁ = 0, β₂ ↑ 1 value is √(2/π) − √π/2 = −0.0884 ≠ 0, which already
  shows the structural claim (sign 0, Adam ≠ 0). Structural claim CONFIRMED.
- **CE2 (b), R-T1 V = 3.** φ(tw) with w = (0, 1/3, −1/3): ⟨p, tw⟩ = t(p₂ − p₃)/3 = (2t/3)sinh(t/3)/(1 + 2cosh(t/3)) = 2t²/27 + O(t⁴); w recomputed from
  Σ_w K_{uw}χ̊_w = (−2/3, 1/3, 1/3) + (2/3)(1, −1, 0) = (0, −1/3, 1/3). c_u = −2/3·... = 0. CONFIRMED, but it is a **fixed-batch** instance (u is in the batch, K_uu = 1);
  under FB use CE-B, or the FB V = 3 instance Θ(u,·) = (½ at the label-1 training position, ⅓ at the other three). b should say so (S6).
- **CE3 (b).** Same context thrice, labels (+,−), V = 2, sign: c = −(G₁ + G₂)A = −(½ − ½)A = 0, U₂ = −U₁ since χ₂ = (σ, −σ) = −λχ̊₁. CONFIRMED (V = 2 only, M4).
- **Relu → RMSNorm readout example (b).** K^y = E[y y′] = 2(E relu g)² = 2/(2π) = 1/π ✓. c_{u,2} = −G η/π with G = ±½ = ∓η/(2π) = ∓0.1592 η.
  b writes 0.0796, which is 1/(4π): numeric slip (S4). Statement "same label negative, different positive" CONFIRMED.

## 3. Reconciling the two files

**3.1 FB history weights.** Same object (row 6). Best statement: for the SGD family with linear filter a_{m,l}, D*_{k−1} = −η̂_p Σ_{l<k} W_{k−1,l} G₀^{p,(l)},
W_{k−1,l} = Σ_{m=l}^{k−1} a_{m,l} > 0; heavy ball W = (1 − β^{k−l})/(1 − β). Sign/Adam/Lion/Muon: Q₀ on the history (T3 Lemma 2.2). "C_{k−1} = Σ c_m" only for a constant history. a says "C_{k−1} holds only for a constant history": RIGHT.

**3.2 NA₀(ii) condition (the corrected one).** Classes κ = maximal sets of positions with a.s. identical limit data at the tensor's input; γ_κ := Σ_{u∈κ} χ̊_u = (N_κ/V)1 − n_κ.
- Hidden tensor: G₀ = Σ_{κ∈A}(Σ_v γ_{κ,v} b_{κ,v}) ⊗ a_κ. Jointly nondegenerate columns ⇒ G₀ = 0 iff γ_κ = 0 for every κ in the active set A. NA₀(ii) fails iff **some nonempty positive-probability active set consists only of balanced classes (γ_κ = 0)**. a's caveat ("necessary up to another class active wherever κ is") is exactly right; for a linear tensor with another class present, a balanced class is harmless.
  b's "[N]: X_K ≠ 0 for each class K" overclaims necessity (witness needs K to be the only active class); it is a sufficient, conservative check.
- Readout row v: gradient Σ_κ γ_{κ,v} Y_κ; fails iff γ_{κ,v} = 0 for **all** κ in the batch. a is exact; b's per-class "(X_K)_v ≠ 0" is sufficient only.
- Adam at H_ε: not needed at all (continuous map). Sign/Muon/Adam(ε→0): per batch. Lion: on the Lion combination Σ_l a_l γ^{(l)}_κ, a_l = β₁(1−β₂)β₂^{m−1−l} (l<m), 1−β₁ (l=m), which is the formula of T3 Lemma 2.2 (checked). a's statement that Lion needs the cross-batch form and that T3's "χ̊_u ≠ 0 + Gram ≻ 0" is not sufficient for a repeated class: CONFIRMED.
  At B·T = 1 per batch the per-batch test is automatic (entries 1/V, 1/V − 1 ≠ 0), Lion's cross-batch test is not (V = 2: γ¹ = −γ², zero iff a₁ = a₂).
- b's A2 (logit bias / scale scalar breaks NA₀(iii)) is right; a lists it in step 1 of NZ. Fine.
- NA₀(i), (ii), (iii) are data-event conditions; **for atomic ν the failure of (CB) has positive probability** (M2).

**3.3 Zero events.** Exact set, unified: (Z1) decoupled read (a Z1 = b Z1; b's proof by flip is the cleanest); (Bal) weighted balance, a's Z2 is the general form (weights W_{k−1,l}, per-batch counts), b's Bal the unweighted special case;
(Z3) cross-batch cancellation, V = 2 only; (Z4a) readout-row balance, in law, outside Thm 1; (Z4b) disjoint relu active sets (b only, null for continuous ν, absent for iid-Gaussian token embeddings); (QD) ℚ-dependent kernel values, which exist.
Neither list is proved exhaustive. a's rule "no Z1/Z2/Z3 in support ⇒ k ∈ K_S" is therefore unsound (M3). b is careful ("none claimed absent ...").
Sign-type single-class check: c ∝ mean_v sign γ_v − sign γ_ℓ ≠ 0 for every nondegenerate histogram (Σγ_v = 0 forces both signs present), so for sign-type with B·T > 1 the zero set is NOT Bal; a's `LOGIT_FIRST_ORDER` list (weighted label balance) is SGD-specific (S8).

**3.4 Trained layers / attention.** Both: the CE 3.2 zero persists at any depth (flip symmetry of the init law and invariance of the trajectory under flipping rows never used in training); removed by a shared mean-carrying component. Re-derived: scores bilinear in flipped x_i, x_j are even, outputs odd; residual, tanh, RMSNorm (ε_norm > 0 too) odd; unseen embedding rows get exactly zero update (Adam 0/(0+ε), sign(0) = 0; AdamW decay is linear in the row, so oddness persists). Relu/GELU/softplus outputs (a₀ ≠ 0), BOS, learned/sinusoidal additive position table break it. Real LM data carry BOS in every context, so Z1 is empty for them.

**3.5 Continuous ν.** Consistent after correction: SGD ± momentum: a's Thm 5 (needs (AN-Θ), strict PD of Θ_train, no divisibility). Memoryless sign, B·T = 1: b's Thm 6 (needs (AN), V ∤ (k−1); at V | (k−1) evaluate at another point or use the PD argument if sign had a kernel form, which it does not).
a's remark that "sign-type continuous is witness-only because far-apart inputs do not decouple" is about a different witness; b's diagonal witness is valid for memoryless sign at B·T = 1 and for plain SGD. Adam/Lion/Muon at k ≥ 3 and sign at B·T > 1: UNDETERMINED in both (agree).

**3.6 Fubini over lr groups.** Linear in η̂ because Q₀, the histories, the weights and G₀ do not depend on η̂ (ε tracks the gradient scale, not lr). ∫ν(c(η̂) = 0)μ(dη̂) = ν(c⃗ = 0) and ν(c(η̂) = 0) ≥ ν(c⃗ = 0) pointwise give equality μ-a.e. The theorem is first order. When the engine ties ratios (one ray) it says nothing: ⟨ratio, c⃗⟩ = 0 is one linear relation and the zero set does not move with the base lr. Only per-group free base constants give genericity; at the user's single point it needs an enclosure. Both state this.

**3.7 Weight decay.** a's Lemma D re-derived: decoupled decay adds −tη̂λθ₀. Upstream: pairing ⟨R_v, ẏ_p⟩/n, ẏ_p = J_pθ₀ forward only, independent of R_v, → 0 (variance σ²‖ẏ‖²/n²). Readout: −λη̂ z₀ → 0. So T_u unchanged. Needs R independent of the forward (untied) and the decay linear in θ. b excluded decay (O3), consistent.

## 4. MUST-FIX (each with the corrected statement)

**M1 (b §8 R1, §6.3 last paragraph, §9.1, `LOGIT_FIRST_ORDER`; a §6 wording).** WRONG: "k ∈ K_S for ν-a.e. δ iff ν(c = 0) = 0" and "p_k(t) → 1 − ν(c = 0)". Contradicts b's own Thm 1(f), CE2, a's CE-B.
Correct: **ν(c_{u,k} = 0) = 0 ⇒ lim_{t→0} p_k(t) = 1 (needs NA_t; without it "(LA) up to ε"). In general liminf_{t→0} p_k(t) ≥ 1 − ν(c = 0) and limsup p_k(t) ≤ 1 − ν(E), E = data events on which s̄_{u,k} ≡ 0 is certified (Z1; zero-init exact cancellation, CE1; V = 2 sign cancellation).** The converse direction of the iff is false (second order Var_p(z) ≠ 0 on Bal events for V ≥ 3, Θ(t²) in CE-B).

**M2 (both Thm 1).** The hypothesis NA₀(ii)^V (class-aggregated, Lion: combined) is a data-event condition. State: **"for ν-a.e. δ in the event E_CB where NA₀(i), NA₀(ii)^V, NA₀(iii) hold for batches 1..k−1 (and NA₀(i) at the read position)". On the complement (positive probability for atomic ν) Thm 1 says nothing; the cell is in-law there (CE-C), never ∅.** b's requirement of NA₀(ii),(iii) on the read batch is unnecessary (the read batch is never trained on).

**M3 (a §6 rule 4, §8, spec change 1; b D3 wording).** The ℚ-independence premise is false in models the files themselves use: T1 Prop 2.2 check and CE-D have rational kernel values with c_u = 0 and unbalanced labels (labels (1,2,2), K = ½, ½, ¼). Also Z-lists are non-exhaustive.
Correct rule: **for atomic ν, "k ∈ K_S" is certified only per data pattern by an exact-rational/enclosure certificate that the Thm 3 sum c = −Σ_{κ'} Θ_{κ₀κ'} b_{κ'} (or sign analogue) is nonzero (accept iff the enclosure excludes 0), or for continuous ν by Thm 5/6. Z_all = Z1 ∪ Bal only under (QI). No "no Z-pattern in support ⇒ k ∈ K_S".**

**M4 (a Prop 6 Z3 and `LOGIT_FIRST_ORDER` "opposing batches"; b Z5).** Exact sign cancellation U₂ = −U₁ needs χ₂(t) ∝ −χ̊₁ coordinatewise. χ₂ has V−1 positive entries and one negative; −χ̊₁ = e_{ℓ₁} − 1/V has one positive and V−1 negative. Equality forces V − 1 = 1.
Correct: **Z3/Z5 (exact cross-batch sign cancellation) occurs only for V = 2 (readout and hidden tensors); for V ≥ 3 coordinates v ∉ {ℓ₁, ℓ₂} keep the same sign and no exact cancellation follows. Lion's inequality (1−β₁)λ > β₁(1−β₂) applies per coordinate with the same V = 2 restriction.**

**M5 (a Lemma D, Q1' row, spec change 2, "any decay").** Restrict to decoupled decay (AdamW-type, θ ← θ − tη̂λθ). L2 regularisation inside the gradient (g + λθ) changes G₀ by an O(1) term and enters Q₀, and is not covered.
Correct: **"decoupled weight decay is invisible to c_{u,k} for an untied independent mean-zero finite-variance readout"; coupled decay: stated.**

**M6 (a Thm 1(d)).** "c_{u,k} = 0 gives ρ̄ = o(t), never ρ̄ = 0" contradicts a's own Z1 (ρ̄ ≡ 0 at every t). Correct: **c = 0 gives ρ̄ = o(t); ρ̄ ≡ 0 only on certified exact-identity events (Z1, V = 2 sign cancellation, zero-init cancellation); otherwise ρ̄ = Θ(t²) is possible (CE-B).**

## 5. SHOULD-FIX

- S1 (a Thm 1 label "PROVED"; §8 lists "T3 Thm 2.1 beyond Tier 1" as unrefereed). Label "PROVED given T3 Thm 2.1/Lemma 2.2 for P_δ with V readout rows (Tier 1); I re-checked the vector extension line by line (Lemma 2.2 only uses linear combinations of init gradients; Lemmas 1.2-1.5 are program-level) but no independent referee had". Same for b's "PROVED (Prop V)".
- S2 b's NA₀(ii) "[N]" marks (§3.4, §4 H2): sufficient only; see 3.2. Under H_ε Adam not needed.
- S3 a CE-A "any optimizer c = −η̂(δ − ½)": SGD only; sign gives ∓η̂√(2/π) for V = 2.
- S4 b numeric: 1/(2π) = 0.1592, not 0.0796.
- S5 a Prop 7a "rotary (not odd)": RoPE rotates q and k linearly, scores stay even in the token flip, outputs odd; only additive learned/sinusoidal tables (and BOS) break it. Remove the "unrefereed for rotary" worry or restate.
- S6 b CE2 is a fixed-batch instance; add the FB instance (CE-B or the V = 3 FB kernel above).
- S7 b Thm 4 for Adam at H_ε: the first step is ψ(g) = g/(|g| + ε̃), not sign. Result survives: Σ_v χ̊_{u,v}F(χ̊_{1,v}) = −χ̊_{u,ℓ₁}[F(1/V) + F(1 − 1/V)] = G(ℓ_u, ℓ₁)[F(1/V) + F(1 − 1/V)], F(a) = E[y_u ψ(a y_1)]; hidden tensors: Gaussian regression gives G × a label-free factor (‖χ̊_1‖² = (V−1)/V). State this instead of "first step = sign".
- S8 a `LOGIT_FIRST_ORDER` "nonzero iff no zero pattern" → "if"; the listed patterns (weighted balance) are SGD-specific; sign-type B·T > 1 has the z-score form (Prop 4) with no balance zeros in the single-class case.
- S9 a/b "exact N(0, …)" needs Gaussian R, ε_norm = 0, unit gain; else a variance mixture/CLT.
- S10 a drop (NS+) from (h2); b's remark is right.
- S11 a Route 1: add the pointwise inequality ν(c(η̂) = 0) ≥ ν(c⃗ = 0) so "μ-a.e." follows from equality of the integral.
- S12 b Z1 "PROVED" covers odd networks by the flip; the SwiGLU (mean-zero, non-odd) case is argued via factorisation of E_j[col_u[j]·…] with col_u independent mean-zero (I checked it for the two tensor types W_down, W_up under Master-theorem row/column independence); label it the "mean-zero factor certificate", not the flip theorem.
- S13 a Thm 5 and b Thm 6: state both, with b's hypotheses (V ∤ (k−1), memoryless sign) and a's (PD) side by side (3.5).
- S14 b Prop V item 7: the loss-descent identity is fixed-batch; do not present it as holding under FB.

## 6. Engine consequences and certificates

- No K_S = ∅ from a data event: both state it; CONFIRMED against R3 §7 (C3 can never certify ∅ under FB).
- "k ∈ K_S" without a certificate: a's NZ rule 4 and "Λ = atomic ... ⇒ k ∈ K_S" violates this (M3). b's R3 is acceptable once D3's QI/enclosure is the only route.
- a decoupling certificate (disjoint token atoms + (odd flip or mean-zero symmetric u-side column factor)): sound. Accept condition checkable from parity/atoms (an exact finite check); rotary sound, additive positional table or BOS rejects.
- a/b Bal certificate: exact rational accept iff all coupled-class weighted b = 0, which implies c = 0. SOUND. Its converse (nonzero) is only an interval enclosure of the finite sum; SOUND as an enclosure and must replace the Z-list rule.
- b Factor certificate (k = 2, B·T = 1, A ≠ 0 via positivity class): SOUND given Thm 4; positivity of every Θ^p (kernels ≥ 0, softmax weights ≥ 0, RMSNorm correction → 0, silu·b products) re-checked for the value/MLP path; excluded for trained W_Q, W_K (stated). The accept condition must also include "at least one live tensor with positive diagonal".
- (CB) integer test (n_{κ,v} = N_κ/V for all v; per-row test; Lion combination): SOUND and decidable; it certifies NA₀(ii)^V, it does not certify any K_S.
- New premise names: `LOGIT_FIRST_ORDER` (M1/S8 wording), `INIT_NONATOMIC` gains the class-balance sentence in its exact form (3.2). `DECAY_DESCENT` removed from this cell only for decoupled decay (M5).

## 7. Reconciled best statements for a final RESULT.md

**R-Thm 1 (limit).** V ≥ 2 fixed, untied independent iid mean-zero finite-variance readout, final RMSNorm feeding only z_u, Tier 1, sign / Adam(H_ε, β₂ > 0 unless β₁ = 0) / Lion / Muon (‖M‖_F > 0) / SGD ± heavy-ball/dampened/Nesterov; decoupled decay allowed; fresh batches. For ν-a.e. δ in E_CB (M2):
(a) c_{u,k}(δ) = ⟨χ̊_u, T_u⟩, T_u = −Σ_p η̂_p E[∂_p z_u · Σ_{m<k} U_*^{p,(m)}], χ̊ = 1/V·1 − e_ℓ, U_*^{p,(m)} = Q₀^p(G₀^{(1)},…,G₀^{(m)}); linear in η̂.
(b) for every t_n ↓ 0: (S_u(θ_{k−1}(t_n)) − S_u(θ₀))/t_n → c_{u,k} in probability.
(c) S_u(θ₀) = ⟨χ̊_u, z_{u,0}⟩ + O_P(n⁻¹); √n⟨χ̊_u, z_{u,0}⟩ → N(0, σ²((V−1)/V) rms(y)²) (exact for Gaussian R, ε_norm = 0, unit gain). S_u/t_n → c iff √n t_n → ∞; if √n t_n → a, √n S_u ⇒ N(a c, σ²((V−1)/V)rms(y)²).
(d) n → ∞ then t → 0: ρ̄_k(t)/t → c/(rms(y_u)σ√((V−1)/V)) where the limit exists; otherwise the ε/t₀ uniform form.
(e) ν(c = 0) = 0 ⇒ lim p_k(t) = 1. c = 0 decides nothing (CE-B, CE2); Z1 gives ρ̄ ≡ 0 for every t.
Sources used: T3 Thm 2.1/Lemma 2.2 (vector extension checked here), T1c Lemmas 1.2-1.5, R1 Lemma E.

**R-Thm 2 (structure).** c(ℓ) = T̄ − T_ℓ, Σ_ℓ c = 0, T_ℓ = T_∅ on unseen labels. c = Σ_g η̂_g c^g, a.e.-in-η̂ equality ν(c = 0) = ν(c⃗ = 0) (free group multipliers; vacuous on a tied ray). c depends on δ only through (token/position coincidence pattern, label partition) (Lemma 2).
**R-Thm 3 (SGD family, all k, B·T).** c = −Σ_{l<k} W_{k−1,l} Σ_{u'∈B_l} Θ(u,u')(δ_{ℓ_uℓ_{u'}} − 1/V) = −(a_{ℓ_u} − ā).
**R-Thm 4 (k = 2, B·T = 1 in batch 1; five optimizers incl. H_ε Adam).** c = −G(ℓ_u, ℓ_1)A(u,1), G = [ℓ = ℓ'] − 1/V ≠ 0, A label-free: c = 0 iff A = 0 (pure feature geometry). **R-Thm 4' (sign, B·T = 1 per step).** c = −Σ_m G A.
**R-Prop 5 (zero events).** Z1 (read decoupled; odd nets by flip, mean-zero-factor nets by certificate; ρ̄ ≡ 0); Bal (weighted, SGD family, and sign at B·T = 1 per step; empty if (k−1)BT < V unless no coupled position, given (QI)); V = 2-only cross-batch cancellation; row-balance in law; disjoint relu supports (null for continuous ν); rational-kernel (QD) zeros. No exhaustiveness claim.
**R-Prop 6 (trained layers/attention).** Z1 and Bal invariant under hidden layers, attention (RoPE included), residual, gains; removed by BOS, additive position tables, non-centred activation, bias.
**R-Thm 7 (continuous ν).** SGD ± momentum: ν(c = 0) = 0 under (AN-Θ) (strict PD Θ_train). Memoryless sign at B·T = 1 and plain SGD: under (AN), V ∤ (k−1)BT. All others: undetermined.
**R-Q3.** Vector-χ extension of T1c/T3: holds; the NA₀(ii) check is on label-aggregated classes (3.2); bias/scale scalars break NA₀(iii); Lion on the combined class vector.
**R-Engine.** Output "k ∈ K_S" only from (i) Thm 7 under its stated premises or (ii) a per-pattern nonzero certificate; data-event zeros are reported with probability, never ∅.

## 8. Not checked

DICH Thm B/T transfer to FB (rows 27); numeric 0.34625 (CE-E); W03_O3 cross-claim in a's header; T3 Lemma G (AN) class; whether attention with trained W_Q, W_K stays Tier 1.
