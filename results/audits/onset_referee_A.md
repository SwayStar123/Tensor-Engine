# Onset referee A: O1, O2, O3, O8 of `results/research/onset_open_problems/RESULT.md`

Read: RESULT, W01a/b, W02, W03, W08a/b, R1, R2, R4, R7; spec v2; P450 T1c §1; P452 T3 (Ex 1.6, FB-G); engine
`primitives/norm.py`. Nothing run; every check by hand. Verdicts: CONFIRMED / GAP (with fix) / WRONG (with counterexample).

## O1

**1.1 FB limit, history filter — CONFIRMED (limit); GAP (RESULT's formula).** Re-derived: S_u = φ(z_u) exactly;
‖∇φ(z) − χ̊‖ ≤ ‖p(z) − p(0)‖ + ‖H z‖ ≤ 2|z|, so |ΔS − ⟨χ̊,Δz⟩| ≤ 2 max(|z₀|,|z_{k−1}|)|Δz| = O_P(t_n(n^{−½} + t_n)) = o_P(t_n)
for every t_n ↓ 0. Heavy ball: θ_{k−1} − θ₀ = −tη̂Σ_l g_l Σ_{m=l}^{k−1}β^{m−l}, so W_{k−1,l} = (1 − β^{k−l})/(1 − β).
Gap: RESULT Thm O1.1(a) writes T_u = −Σ_p η̂_p E[∂_p z_u · Σ_{l<k} W_{k−1,l} U_*^{p,(l)}]. With U_*^{(l)} = Q₀(G₀^{(1..l)}) (the
definition everywhere else) this counts momentum twice for SGD and applies a filter to Adam / Lion / Muon, which have none.
Fix: T_u = −Σ_p η̂_p E[∂_p z_u · Σ_{m<k} U_*^{p,(m)}]; for a linear Q₀ (SGD family) Σ_m U_*^{(m)} = Σ_l W_{k−1,l} G₀^{(l)}
(R1's R-Thm 1(a)). Nonlinear maps have no filter; "history enters through a linear filter" is SGD-family only.

**1.2 Init term exactly Gaussian — GAP (minor).** Given y, √n⟨χ̊,z₀⟩ ~ N(0, σ²‖χ̊‖²rms(y)²) exactly for Gaussian R, any
ε_norm, any gain. Unconditional exactness needs rms(y) deterministic: ε_norm = 0 and a **constant** gain c·1 (variance × c²),
not only unit gain; ε_norm > 0 gives a scale mixture (kurtosis > 3). Gaussian R is necessary (Cramér; every χ̊_v ≠ 0).
Exact is ⟨χ̊,z₀⟩; √n S_u(θ₀) adds √n·Var_U(z₀) = O_P(n^{−½}).

**1.3 Refutation of "ν(c = 0) = 0" for token data — CONFIRMED; GAP on the V = 2 exact zero.**
- Z1: V = 2, k = 2, readout only, y = RMSNorm(E_tok), batch 1 = (token a, label 1), read token b ≠ a. Row update
  Q(χ̊_v y_a) is a function of y_a; Δz_{b,v} = ⟨Q, y_b⟩/n → E[Q(χ̊_vY_a)]E[Y_b] = 0. So z̄_b(θ₁) = 0 for every t and every
  Q: c = 0, s̄ ≡ 0. Mass 1 − Σπ_j² (3/4 at uniform π on 4 tokens). BOS or an additive position table couples every pair
  (R1 3.4), so Z1 is empty on release LMs; their refutation rests on Bal and rational-kernel coincidences only.
- Bal: SGD, V = 3, k = 2, readout only, single-token contexts, batch 1 = three positions of token a with labels (1,2,2),
  read token a with label 1: c = −Θ_aa[(1 − ⅓) − ⅓ − ⅓] = 0; w = (0,1,−1), Pw ≠ 0, so 2 ∈ K_S at level 2. Sign at
  B·T = 1 per step: V = 3, k = 4, token a in three batches with labels 1, 2, 3: c = −A(⅔ − ⅓ − ⅓) = 0.
- V = 2 cancellation: sign, B·T = 1, token a at steps 1, 2 with labels 1, 2. z̄₁ = t m₁(1,−1), χ₂ = (σ, −σ) ∝ −χ̊₁, so
  sign G₂ = −sign G₁ entrywise and R₂ = R₀ exactly (finite n too: any softmax − e₂ has sign (+,−)). V ≥ 3: χ₂ has V − 1
  positive entries, −χ̊₁ one: impossible. **Gap:** exactness (θ₂ = θ₀, s̄ ≡ 0, membership of E_ex) holds only when no tensor
  upstream of the readout trains. A trained hidden tensor or gain has backward row (R₁ᵀχ₂)_i ∝ R₀_{1i} − R₀_{2i} + 2t sign y_i
  vs (R₀ᵀχ̊₁)_i ∝ R₀_{2i} − R₀_{1i}: the sign flip fails on the O(t) row fraction |R₀_{1i} − R₀_{2i}| < 2t, so only c = 0
  (first order) survives. Fix: list V = 2 cancellation in E_ex only for readout-only (frozen-upstream) graphs; else in Z.
- What is refuted is "ν(c = 0) = 0 is a graph property"; per (graph, finite π) ν(c = 0) is a finite pattern sum,
  semi-decidable (nonzero by enclosure, zero only by an identity). Say so.

**1.4 Interval [1 − ν(Z), 1 − ν(Z_ex)] — GAP.** Upper end: on E_ex, s̄ ≡ 0 for all t, so p_k(t) ≤ 1 − ν(E_ex) at every t
(not only limsup). Lower end: Fatou plus NA_t at δ ∉ Z. But c is defined only on E_CB; for sign / Lion / Muon / Adam
(ε → 0) E_CB^c has positive mass on token data, in law there (CE-C) or dead (CE1), so "liminf p_k ≥ 1 − ν(c = 0)" is unsound.
Fix: Z := {c = 0} ∪ E_CB^c (not needed for SGD, H_ε Adam: continuous maps); NA_t at atoms of Z^c, else "(LA) up to ε".

## O8

**2.1 Embedding-row zero mass — GAP.** Absent ⇒ zero re-derived: the gather is the only path to row j (untied), sign 0 = 0,
Adam m = v = 0 ⇒ 0/(0+ε) = 0, Lion sign(0) = 0, Muon rows of X·p(XᵀX) stay zero. N = (k−1)·B·P_in slots; mass Σπ_j(1−π_j)^N
needs iid slots independent of the read token (state it: Markov corpora refuse a number). Untied is [N] (a tied row gets
(1/V − [y = v])·y from the head). Fixes: (i) "zero iff absent" is false in the ⇒ direction: a seen row is exactly zero at
k = 2 under a zero-init readout (upstream gradient Rᵀχ = 0) and when its occurrences form a balanced class (V = 2, labels
1, 2: Rᵀ(χ̊₁ + χ̊₂) = 0): the mass is a lower bound on ν(Z_ex); say "absent ⇒ zero". (ii) "No decay" is needed only for
the literal total change; under the engine's §6 reading (trained part W_{k−1} − a^{k−1}W₀) the unseen row's trained part
−tη̂Σ_m a^{k−1−m}U_m e_j = 0 exactly. Replace by "no decay, or the trained-part reading".

**2.2 p_k ≥ 1 − ν(Z) − Ct, C = 2.4504 — CONFIRMED.** Ex 1.6: ν(Z) = 0 and 1 − p₃ = E[2Φ(tA) − 1], A = 1 + √(2/π)(1 + |ξ|),
E|ξ| = 2√(2/π) (χ₃). 2Φ(x) − 1 ≤ √(2/π)x on x ≥ 0 (concave), so 1 − p₃ ≤ √(2/π)E[A]t = Ct for every t, with C = √(2/π)(1 +
√(2/π) + 4/π) = 0.797885 × 3.071125 = 2.4504. (1 − p₃)/t → C: sharp. For finite support the "PROVED" form holds with a
non-explicit C = (1 − ν(Z))/t₀, and t₀ is not computable: the engine must not print a C there.

**2.3 "Overlap ⇒ nonzero" is false — CONFIRMED.** LM head ΔR·y_read, V = 2, batch 1 = two single-token positions of token
a with labels 1, 2, read token a: full overlap, yet row v's gradient y_a(χ̊₁ + χ̊₂)_v = 0 (zero-init readout: exact, every
optimizer; Gaussian readout: SGD / H_ε Adam 0, sign in law). V = 3: labels 1, 2, 3 (K_ρ rank ≤ V − 1). Case (d) holds:
an unused row v₀ gets (1/V)Σ_u y_u, one sign.

## O2

**3.1 λ₂ = ⟨χ̊,w₂⟩ + Var_U(w) — CONFIRMED.** p − 1/V = (P/V)z + O(|z|²) ⇒ ⟨p − 1/V, z⟩ = |Pz|²/V + O(3); λ₂ = [L̄_u]₂ + ½Var_U(w).

**3.2 Ex A, Ex C — CONFIRMED.** Ex A: unit norms 1/16 + 9/16 + 6/16; X = (0,2,0); b = (0,3/2,3/2,1/2,1/2); (Kb)_u = ¾ − ¾ = 0;
½tanh(3t/4) − (3/2)tanh(t/4) = −t³/16 + O(t⁵); m_u = t⁴/16; s̄ = −mσ(−m) = −t⁴/32. Ex C: w = (0,1,−1), w_p = −(1/13)(52,−106,54),
K(u,·)·w = (−8, 225/13, −121/13) (mean 0), w₂ = (8/3, −75/13, 121/39), ⟨χ̊_u,w₂⟩ = (−208 − 225 + 121)/117 = −8/3 =
−Var_U(2w). Scope note: both are fixed-batch Grams (u in the batch); under FB they are the repeated-batch pattern (B₁ =
B₂, read u's context), positive mass only for atomic data. Ex A uses K = −¾, outside the K ≥ 0 class of token
transformers (W01b Thm 5(ii)); Ex C has K ≥ 0. Neither changes the engine (λ₂ = 0 is undetermined anyway).

**3.3 Adam t² log(1/t) at ε̃ = 0 — CONFIRMED on a degenerate history; GAP on scope.** Re-derived: Q = sign(g₁)h(g₂/g₁),
h′(1) = a₂ − b₂ = (β₂ − β₁)/((1+β₁)(1+β₂)); E[Y γ/|g|; |g| > t] = κ·2p_g(0)log(1/t) + O(1), 2p_g(0) = √(2/π)/N; remainders
O(t). So s̄ = 2tc + t²log(1/t)h′(1)Θ_x + O(t²). The log needs g²(0) ∝ g¹ (fixed batch, or one context repeated across
batches) with κ ≠ 0. Under FB with distinct contexts the pair has a density, ∂Q ~ 1/r is integrable in ℝ² and the
Taylor remainder is O(t²log(1/t)): a jet exists (W02 Prop 4(b), R2 S2). So §0's "Adam at ε̃ = 0: t²log(1/t), no jet" and
spec change 2's "non-proportional history" (an FB history of distinct batches is non-proportional and has a jet) are
wrong as worded. Fix: "on draws whose per-row init gradients are proportional across steps (ratio r) and whose O(t)
changes are not: coefficient h′(r)·(…), = (a₂ − b₂)Θ_x at r = 1; a data event under FB".

**3.4 k = 2, V = 2, c = 0 dead — CONFIRMED.** c = 0 ⇔ w ∝ 1 ⇒ φ(tw) = ⟨softmax(α1) − e_ℓ, α1⟩ = 0 for every t. Needs
s̄ = φ(tw) exactly: class R or zero-init readout, no decay ([N]: decayed upstream moves y at step 1).

## O3

**4.1 Tangent continuity — CONFIRMED (proof below); drop the COND.** No rescaled base point is needed. Keep base θ₀ and
write T1c Lemma 1.2's program with decay: W_m x = a^m W₀x + tV^a_m x, V^a_m = −(η̂/n)Σ_{l≤m}a^{m−l}U^{(l)} (Outer kernel times
input scalars). Vectors are a^mθ₀ + tD^a_m, and δ(Wx) = a^{k−1}W₀δx + ((a^{k−1} − 1)/t)W₀x₀ + V^a_{k−1}x_{k−1}. The new
objects are input scalars (t, a^m, (a^m − 1)/t) → (0, 1, −mη̂λ) and the plain MatMul W₀x₀ already in the program, all
Tier 1 linear growth. (A)'s parametric form admits them. At c̊ the plain recursion is the undecayed one, so kink sets,
NA₀ and Lemma 1.3's cases are unchanged. The quotient recursion is the tangent along D* − γθ₀, linear. z_u: Θ_R z = z₀ → 0
and Θ_p z = ⟨R_v, Θ_p y⟩/n → 0 (Θ_p y forward-only, independent of R). Hypotheses to state: decoupled decay, lr-coupled (a
= 1 − tη̂λ) [N: an lr-independent decay leaves a fixed dilation as t → 0, the fixed-ND regime]; Tier 1 (else (MB)).

**4.2 Tied-head term −γ_E(φ + Var_p)(z̄₀) — CONFIRMED (formula); GAP (use).** ∂_jφ = χ_j + p_j(z_j − E_p z), so ⟨∇φ,z⟩ = φ +
Var_p; V = 2 check 2γb(1−s)(1 − 2bs). But for a single-token context z̄₀ = a e_τ gives φ = a(p_τ − [ℓ = τ]) ≠ 0 for every
a ≠ 0: always level 0, so the term changes the first-order correction and never K_S. "≠ 0" also fails at isolated points
(V = 2: aσ(a) = 1). A decayed final gain adds γ_g. Fix: state level 0. The level-1 relevance needs multi-token tied contexts,
where the formula is unchecked (keep "tied heads: undetermined").

**4.3 "Decay breaks y₁ = y₀ unless the pre-norm stack is multi-homogeneous in the decayed tensors" — WRONG (necessity).**
Counterexample: x = W₁e + W₂e, e undecayed, W₁, W₂ decayed at the same rate η̂λ (same group). x(a₁W₁, a₂W₂) = a₁W₁e + a₂W₂e
is not multi-homogeneous per tensor, yet a₁ = a₂ = a gives x₁ = a x₀ and y₁ = y₀ exactly. Fix (for branches in general
position): y₁ ∝ y₀ for all small t iff, for each class of decayed tensors with equal rate η̂_pλ_p, the pre-norm input is
homogeneous of a common degree in that class (log-expand Π_p(1 − tr_p)^{d_p} in t). This holds for any ε_norm:
RMSNorm(cx) ∝ x. Equality y₁ = y₀ additionally needs ε_norm = 0 and an undecayed final gain (else y₁ = a_g y₀). Engine
impact: none (DECAY_FREE's per-tensor degree 0 is a sufficient, conservative test).

**4.4 Decay revokes the C3 mean-type zero — CONFIRMED.** Re-derived: h₁ = ah₀ + Δh, Δh_i = −tη̂‖x‖₁s_i1[h₀ > 0]; S/t →
−η̂λσ_h/√(2π) − η̂‖x‖₁E[s]/2; rms(Δφ)/t → η̂√((‖x‖₁² + λ²σ_h²)/2) (cross term E s = 0); ρ̄₂ = −λσ_h/√(π(‖x‖₁² + λ²σ_h²)).
Odd φ keeps the zero: −γE[φ′(Z)Z] = −γσ²E[φ″] = 0. The engine revocation over-revokes odd φ: sound.

**4.5 Two-point readout, E sign = 2/27 — CONFIRMED.** T = −2R₁ + R₂ + R₃; R₁ = 2: T ∈ {0,−3,−6} (1/9, 4/9, 4/9), E sign = −8/9;
R₁ = −1: T ∈ {6,3,0}, E sign = 5/9; ⅓(−8/9) + ⅔(5/9) = 2/27. Scalar head: E sign R = −⅓. Symmetry is [N] for parity zeros.

## Engine: Stated premises and the ν input

- **`LOGIT_FIRST_ORDER` — GAP.** W01b's wording ("nonzero for a.e. draw. It vanishes on events of positive probability")
  contradicts itself, and W01a's "nonzero iff no zero pattern" claims an exhaustive list. The theorem needs: Thm O1.1's graph
  hypotheses (decided) and ν(E_CB^c ∪ {c_{u,k} = 0}) = 0 (stated), with NA_t or "(LA) up to ε". Text: "for almost every
  draw, (CB) holds and c_{u,k}(δ) ≠ 0; false for token data when a decoupled read, weighted label balance (SGD family;
  sign at B·T = 1), V = 2 opposing batches, a (CB) failure or an uncertified kernel coincidence has positive probability".
- **`PATTERN_NONZERO` — GAP.** Read: "every positive-mass pattern outside Z_ex and the undefined / in-law events has
  ρ̄_*^{(k)} ≠ 0 (NA_t there)"; then p_k = 1 − ν(Z_ex) for t < t₀ (finite support).
- **`SECOND_ORDER_JET` — GAP (redundant as Stated).** λ₂ is emitted only where w₂ is computable (class R; zero-init k = 2).
  There (J2) is proved for SGD ± HB (any k), sign / Lion (k ≤ 3), Adam at ε̃ > 0 (Q_ε smooth) and Adam at ε̃ = 0 on
  non-degenerate draws. It fails only for Adam ε̃ = 0 on the degenerate-history event (3.3). So make it decided per (optimizer,
  pattern), using the Λ certificate on that event and "undetermined" at β₁ = β₂. λ₂ only with no decayed tensor in z's cone
  (R2 M8).
- **`DECAY_TANGENT_CONTINUITY` — drop** (4.1); decided checks instead: decoupled lr-coupled decay, untied independent readout.
- **`DECAY_FREE` (decided) — GAP, soundness.** `RMSNorm.rescaling` gives degree 0 in x only under `NORM_EPS_NEGLIGIBLE`
  when ε_norm > 0. There Θy = y·ε/(ms + ε) ≠ 0, so the decay tangent is −γ·ε/(ms + ε)·y₀ ≠ 0 and a parity zero read
  through it is false. Fix: DECAY_FREE accepts only exact degrees (no `stated` entry on any slot in the cone). Otherwise it
  revokes. Keep R2 M3 (cone, mixed degrees refuse).
- **ν input — proposed sound default.** No law given: the report is symbolic. Per cell it lists the certified exact-zero
  predicates (unseen token among (k−1)·B·P_in slots; decoupled read; label balance; V = 2 opposing batches, readout-only;
  constant-kernel sign parity at odd k) and the certified-nonzero classes. "k ∈ K_S a.e." comes only from an a.e.-valid
  certificate or under the named premise above. Never state the premise when a certified Z_ex event has positive mass
  under every nondegenerate finite-support law (unseen rows, odd-k constant-kernel sign): there the cell reads "aligned
  except on <event>" (undetermined for `Orders.first`), never ∅. Optional input: a user-declared iid finite-support token
  law (π, B, P_in, k) as an assumption (never estimated). From it the core computes class-level closed-form masses
  (exact rationals for rational π) and the interval, with every atom lacking a NONZERO certificate counted in Z. Non-iid
  corpora: no number.

**MUST-FIX:** 1.1 formula; 1.4 Z ⊇ E_CB^c; 1.3 V = 2 in E_ex only readout-only; 2.1 "absent ⇒ zero", decay clause; 3.3 log
scope; 4.3 necessity; `DECAY_FREE` exact degrees; drop `DECAY_TANGENT_CONTINUITY`, Thm O3.1 → PROVED given T1c (A), Tier 1.
