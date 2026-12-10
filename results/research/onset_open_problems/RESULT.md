# Onset open problems O1–O3, O8–O12 (spec v2 §C): RESULT

Sources: provers `W01a/W01b_O1.md`, `W02_O2.md`, `W03_O3.md`, `W08a/W08b_O8.md`, `W09_O9.md`, `W10_O10_O11.md`,
`W12a/W12b_O12.md`; adversarial referees `R1`…`R6_*_referee.md` (they win over the provers); plan `PLAN.md`. Inputs:
`origin/pro-answers` spec v2 (`results/specs/p450_followups_v2.md`), P452 + R-T1…R-T5 (`results/audits/P452_referee_T*.md`,
winning over P452), P450 T1c, dichotomy `results/research/generic_dichotomy/RESULT.md` + `results/audits/dichotomy_referee.md`
(DICH). Nothing was run; every number below was derived by hand by a prover and re-derived by a referee. Labels: PROVED
(prover + referee), COND (on the named premise), OPEN, REFUTED. Hypothesis marks: [N] necessary (witness), [S] sufficient,
[C] convenience. Every must-fix of R1–R6 is folded in; where a W-file disagrees with this file, this file holds.

## 0. Verdicts

| Target | Verdict | One line |
|---|---|---|
| O1 limit S_u/t → c_{u,k}(δ) under FB | **PROVED** (on the NA₀^V event) | every listed optimizer; history weights W_{k−1,l}, not C_{k−1}; vector-χ extension holds with a class-balance NA₀(ii) |
| O1 decide ν(c_{u,k} = 0) = 0 from (graph, token law) | **REFUTED** for token data; **COND on (AN)** for continuous inputs (SGD ± mom; sign at B·T = 1); (AN) proved only in T3's Lemma-G class | positive-mass zero events Z1 (decoupled read), Bal (label balance), V = 2 cancellation; decision is per pattern, by certificate |
| O12 per-quantity lower bound, any signs/gates | **PROVED** | T_i ≥ c n^{L_i^all}, upper cap of (S) only; replaces spec's "T_i ≥ c n^{σ_lo} only" |
| O12 signed per-quantity upper bound | **PROVED** with staged box certificates (D^Z); general **OPEN** | box (D) is not necessary (CE-B, Ex 2.3) |
| O12 polylog window of later T_i | **PROVED** | c n^{L_i} ≤ T_i ≤ N C n^{L_i} ln n, one ln n, both ends attained |
| O12 finite K (T2b 3.1(d) fix) | **PROVED** (Euler exact; ODE exponent level) | k̄ = 1 + max K **full-system** steps, not \|K\| steps (deciding example §2) |
| O12 F-dominators of unknown sign | **PARTIAL**: PROVED (ODE, first onset, isolated F-row) | readers of \|x_i\| with unsigned terms, F-cycles, Euler: OPEN |
| O12 gain-1 rows at \|m\| = 1 | **PARTIAL** | m = −1 with monotone forcing: bracket, upper end may be ∞; O(1) interval ∋ 1: undetermined (proved undecidable from orders) |
| O8 ν(ρ̄_*^{(k)} = 0) = 0 on release-like data | **REFUTED as worded**; class theorems **PROVED** | token data have positive-mass exact zeros; report p_k as an interval [1 − ν(Z), 1 − ν(Z_ex)] |
| O8 data-uniform p_k(t) ≥ 1 − Ct | **REFUTED** when ν(Z_ex) > 0; corrected form p_k ≥ 1 − ν(Z) − Ct **PROVED** for finite support, COND (margin premise) for continuous ν | Ex 1.6 attains C = √(2/π)(1 + √(2/π) + 4/π) = 2.4504 |
| O2 c_u = 0 at level 2 | **PARTIAL** | λ₂ = ⟨χ̊,w₂⟩ + Var_U(w); λ₂ ≠ 0 certifies; λ₂ = 0 decides nothing (Ex A, Ex C); Adam at ε̃ = 0: t² log(1/t), no jet |
| O3 AdamW decay | **COND** (tangent continuity at the rescaled point) for c_u: unchanged for an untied, independent, zero-mean readout; **REFUTED** "unchanged" elsewhere | decay revokes parity zero certificates (C3), changes tied heads (C1), breaks y₁ = y₀ (C2) |
| O10 falling-step history bound | **PROVED** (matched memory) / **REFUTED** without it | #670's cap reading sound only for `every = 1`; constant is off by C_m ≥ 1 with momentum |
| O10 exact ε-leader orders | **PARTIAL** | 2nd generation at step 2 (off exponent ties), smooth non-product sources (degree j/2), row cells: PROVED; matrices, CLT-cancellation, ties: no exact order derivable |
| O11 FB, regime (b), atoms at k = 2, 3 | **PROVED** (Model F, k = 3 under (INN)); type T COND | sign / Adam: no atom except β₁ = 0 with ĝ₂ = −ĝ₁; Lion keeps atoms; not uniform in ε̃ |
| O9 mean-type k = 3, Adam / Lion, FB | **PROVED** in MM (iid relu-Gaussian columns, frozen features) | Lion ≠ 0 for every Σ_X ≻ 0 (μ < 0: a t² log(1/t) term that exists only under FB); Adam: t² log(1/t) coefficient L_A (also at a fixed batch), ≠ 0 off a null hypersurface Z_A |

## 1. A cross-cutting tool and its limits (lr-group Fubini)

**Lemma G (PROVED; W01a Thm 4, W02, W08a; R1, R2, R4).** At small lr the first-order coefficient of every cell is a
polynomial in the per-group lr multipliers η̂ = (η̂_g) with η̂-free coefficients: linear for c_{u,k} (U_* is built from
init-limit gradients by degree-0/1 transforms), degree ≤ 2 for ρ̄_*'s numerator (two trained factors), a quadratic form for
O2's λ₂. By Fubini over (η̂, δ): for Lebesgue-a.e. η̂, ν(P(η̂, δ) = 0) = ν(P(·, δ) ≡ 0). Limits: (i) it removes only
cross-group coincidences, never structural zeros (CE-A below); (ii) on a tied ray (one group, or engine-fixed ratios) it is
vacuous, and a tied ratio can sit on the exceptional set (W08a Ex 1: ρ̄ = 0 exactly at η̂_a = η̂_b); (iii) a user's tuned
constant is not a random point: "a.e. η̂" is always a Stated premise, never a certificate. DICH Thm B is a statement in the
full constant space and says nothing on a ray; only its evaluation/jet certificates are usable per ray.

## 2. O12 — onset windows (spec Task 6)

Model: ẋ_i = Σ_p c_p n^{−e_p} Π_j x_j^{A_j^{(p)}} (ODE or unit Euler), x(0) ≍ n^{−d}, A ≥ 0; σ(Z; d) = max{σ : δ ∈ [0,d], δ_Z = 0,
e_p + M_pδ ≥ σ ∀ p with row ∉ Z}; L_i = max_{Z∌i} σ(Z); (S): upper cap K after onset [hyp. U], lower half |x_j| ≥ κ₀ ∈ (0, ε₀]
after onset [hyp. L].

**Thm O12.1 (sign-free per-quantity lower bound; PROVED, ODE and Euler).** Hyp: |c_p| ≤ c₊ [S], gates in [0,1], any signs,
seeds in the n^{−d} class, A ≥ 0 [N for the bootstrap: T2a's ẋ₁ = n⁻²x₂⁻¹ example], (U) [N: without a cap the uncapped
majorant blows up, W12a CX1]. For every Z ∌ i and rational (δ, σ) feasible for σ(Z): T_i ≥ c n^σ. Hence T_i ≥ c n^{L_i^all}
(L over all pairs); sharp (positive systems attain it). Proof: bootstrap |x_j| ≤ 2bn^{−δ_j} (j ∉ Z), ≤ K (j ∈ Z), using
only |c| ≤ c₊; first exit (ODE), finite induction (Euler).

**Thm O12.2 (polylog window of later T_i; PROVED).** Positive system (c ∈ [c₋, c₊] on every pair, x(0) > 0, every quantity
has a pair) in (S) (both halves [N]: T2a E3 exponent 3 → 4 without (L)): c n^{L_i} ≤ T_i ≤ N C n^{L_i} ln n. Proof: stages
between successive onsets; each stage's dual potential starts from the initial profile x ≥ x(0) (monotone), so stage s lasts
≤ C n^{σ(Z_s)} ln n with Z_s ∌ i, σ(Z_s) ≤ L_i; ≤ N stages add (no compounding). Both ends attained (E3: no log; a decoupled
E4 copy: the log). Dijkstra form: L_i = max{σ(Z) : Z ⊆ J_i}, J_i = {j ≠ i : L_j ≤ L_i}; the engine may prune Z only to subsets
of a **superset** of J_i (rows not primal-excluded at the target level), never to a primal-certified-small subset.

**Thm O12.3 (signed per-quantity upper certificate; PROVED).** Pairs split into coherent P (c ∈ [c₋, c₊]) and unsigned U
(|c| ≤ c₊); hyp: (S) both halves [N] (as Thm O12.2), c₋ > 0; notation: P_k the coherent pairs of row k, Δ(P_k) the
rational simplex on them, Ā, ē the λ-weighted averages of A^{(p)}, e_p over P_k, x⁺ = max(x, 0). Certificate at level τ̄ for quantity i: (a) every row outside J ⊇ J_i primal-excluded (σ_j > τ̄); (b) for every
Z ⊆ J∖{i} and every U-pair (k, m′) with k ∉ Z, rational λ ∈ Δ(P_k) with γ_Z(λ) = e′ − ē − Σ_{j∉Z}(Ā − A′)_j⁺ d_j > 0 (strict
[N]: x′ = c₁x² − c₂x² cancels at γ = 0); (c) for every such Z a dual y^Z ≥ 0, Σy = 1, supp ⊆ P ∩ P_Z, value
y·e + Σ_{j∉Z} d_j(Σ_p y_pM_{pj})⁺ ≤ τ̄. Then T_i ≤ N C n^{τ̄} ln n, and under (b) σ_P(Z) = σ_all(Z). Without certificates
only Thm O12.1. Box (D) is not necessary (T2b CE-B, Ex 2.3): the path (time-dependent lower envelope) version is OPEN.

**Thm O12.4 (finite gate sets; PROVED).** Euler, pair p active only on finite K_p (c = 0 off K_p), all other pairs
c ∈ [c₋, c₊]. Trace d′(0) = d, d′(k+1)_i = min(d′(k)_i, min_{p of row i active at k}(e_p + (A^{(p)}d′(k))_i)) for
k < k̄ := 1 + max(sup of finite K_p, max of complements of cofinite K_p), with **every** pair active at its own steps.
Exact at order level because all active terms are ≥ 0 (a sum of positive terms is within constants of its largest).
If d′(k̄) > 0 [N: an O(1) seed's position relative to ε₀/2 is not decided by orders] and no onset before k̄:
c n^{σ̄} ≤ T − k̄ ≤ C n^{σ̄} ln n, σ̄ = σ(∅; S_∞; d′(k̄)) ∈ [σ*_all, σ(S_∞; d)]; gated pair p matters iff d′(k̄) ≠ d′_{∖p}(k̄) (the trace without p).
ODE: exponent level only, d′ = Γ_{S_r} ∘ … ∘ Γ_{S_1}(d), Γ_S(δ) = largest pre-fixed point ≤ δ of Φ_S (Kleene limit), one
per constant-active-set interval; finitely many steps do not suffice (sublinear 2-cycle, W12a CX4c). Coefficients in [0, c₊]
off K: bracket by d^up (pairs with c ≥ c₋) and d^lo (all possibly active). FB, K data-dependent inside {0..k̄−1}:
σ̄ ∈ [σ(·; d′_lo), σ(·; d′_hi)]. **Deciding example (R3):** x_{k+1} = x_k + x_k² + c₁n⁻¹1[k=0] + c₂n^{−½}1[k=5], d = 3:
k̄ = 6, d′ = ½, true exponent ½ (x(6) ≍ n^{−½}); "|K| = 2 steps" predicts 1; no recompute predicts 3. Referee cases: (a)
x + x² + c1[k=0], d = 3 → d′ = 0, T = O(1); (b) ẋ = x² + n⁻¹1_{[0,1]} → d′ = 1, exponent 1 ∈ (½, 3). R-T2's "|K| steps" holds
only when K is an initial segment.

**Thm O12.5 (F-dominator of unknown sign; PROVED, ODE, first onset).** One row i with an F-term sκτ₀ (s = ±1 unknown,
κ ∈ [c₋, c₊], A⁰_ii = 0), its remainder |R_i| ≤ θc₋τ₀ certified by (D) with λ = e_{m₀}, θ < 1; every other row positive
coherent (may read |x_i|). Then σ*_all = Σ* (the LP with the F-pair counted coherent) and c n^{σ*} ≤ T_first ≤ (1 + Λ)T_z ≤
C n^{σ*} ln n, Λ = 4c₂/c₁. T2b 2.6.1's step "x_i ≥ (1 − 6η)x_i(0) persists" is REFUTED (W12a CX2). Euler: not written.

**Thm O12.6 (|m| = 1, Euler; PROVED parts).** m = 1: no pair. m = 1 + cn^{−γ}: a pair with e = γ (c > 0); c < 0: (G1) test.
m = −1 exactly: y_k = (−1)^k x_k gives x_k = (−1)^k(x₀ + S_k), S_k = Σ_{l<k}(−1)^{l+1}F_l. If F ≥ 0 is nondecreasing on
[0, T*) (T* = first onset among F's inputs; derived from positive coherence of those rows): |x_k| ≤ |x₀| + F_{k−1} (k < T*),
max(|x_k|, |x_{k+1}|) ≥ F_k/2, so T_i ∈ [first F ≥ ε₀ − |x₀|, 1 + first F ≥ 2ε₀] (upper end possibly ∞). Counterexample to
"T_i ≍ T_F" (R3): F_l = min(ls, 1.5ε₀), x₀ = 0, s < ε₀/4 → 2-cycle at ≈ 0.75ε₀, T_i = ∞. |m| ≤ q < 1: slaved, any signs (LP′:
δ_i ≤ min(d_i, min_{p∈F_i}(e_p + Aδ)_i)). Endogenous non-monotone F, state-dependent m_k, an O(1) interval ∋ 1:
undetermined (T2b Prop 4.6; W12a CX5, CX6).

**Engine (Task 6).** Report: [n^{L_i^all}, ∞) for every quantity (one row-masked primal), under `ONSET_SATURATION`'s
upper-cap half (U) [N]; [n^{L_i}, n^{L_i} ln n] for positive
systems with both halves of (S) stated; the signed window only with Thm O12.3's data; the Euler finite-K window from the trace;
Thm O12.5's class; Thm O12.6's bracket. **Core certificates (all finite ℚ checks):** row-masked primal (δ ∈ [0,d] ∩ ℚ^N,
δ_Z = 0, min_{P_Z}(e_p + M_pδ) ≥ σ; sound by bootstrap); bare dual per Z (no optimality needed; sound by weak duality +
Jensen per stage, Lemma 0.3); (D^Z) margins (strict rationals); pruning primals; min-plus trace (each step a rational
equality, upper/lower variants); ODE pre-fixed vector δ ≤ min(d, Φ_S(δ)).

## 3. O1 — p = 1 at the final RMSNorm under FB (Task 5 item 4)

**Thm O1.1 (limit; PROVED given T3 Thm 2.1 / Lemma 2.2 for P_δ with V readout rows, whose vector extension R1 re-checked
line by line).** Hyp: V ≥ 2 fixed; untied readout, iid, zero mean, finite variance, independent of the rest [N for z̊ = 0:
tied embeddings give level 0, R-T1 C5]; y_u feeds only z_u [N: R-T1 C1]; Tier 1; sign / Adam (H_ε, β₂ > 0 unless β₁ = 0) /
Lion / Muon (‖M‖_F > 0; (NS+) not needed) / SGD ± heavy-ball, dampened or Nesterov momentum; decoupled decay only under Thm O3.1's COND;
FB. For ν-a.e. δ in the event E_CB where NA₀(i), NA₀(ii)^V, NA₀(iii) hold on batches 1..k−1 (NA₀(i) at the read position;
the read batch needs nothing else):
(a) c_{u,k}(δ) = ⟨χ̊_u, T_u⟩, T_u = −Σ_p η̂_p E[∂_p z_u · Σ_{l<k} W_{k−1,l} U_*^{p,(l)}], χ̊_u = 1/V − e_{ℓ_u}; W_{k−1,l} is the
transform's linear history filter (heavy ball Σ_{m=l}^{k−1}β^{m−l}); C_{k−1} = Σ_l W_{k−1,l} only on a constant history.
(b) (S_u(θ_{k−1}(t_n)) − S_u(θ₀))/t_n → c_{u,k} in probability for every t_n ↓ 0 (C^{1,1} bound on φ, |∇φ − χ̊| ≤ 2|z|).
(c) √n S_u(θ₀) → N(0, σ²((V−1)/V)rms(y)²) (exact Gaussian only for Gaussian R, ε_norm = 0, unit gain); S_u/t_n → c iff
√n t_n → ∞.
(d) ν(c_{u,k} = 0) = 0 ⇒ lim_{t→0} p_k(t) = 1 (NA_t; else "(LA) up to ε"). In general liminf p_k ≥ 1 − ν(c = 0) and
limsup p_k ≤ 1 − ν(E_ex), E_ex the certified exact-zero events. c = 0 gives ρ̄ = o(t), not ρ̄ = 0 (CE-B: Θ(t²)).
**Vector-χ (Q3).** T1c Lemmas 1.2–1.5 and T3 Thm 2.1 carry over; NA₀(ii) does not verbatim. Correct form (class balance,
(CB)): a hidden tensor's active set fails only if it consists solely of position classes (identical column law) whose label
histogram is uniform; a readout row v fails only if balanced in every class; Lion on the combined cross-batch class vector.
Logit-bias / scale scalars break NA₀(iii) (in-law). (CB) is a decidable integer test; it certifies the premise, not K_S.

**Thm O1.2 (structure; PROVED).** Causality: T_u does not read ℓ_u, so c(ℓ) = T̄ − T_ℓ and Σ_ℓ c(ℓ) = 0; unseen labels share
T_∅. c = Σ_g η̂_g c^g (Lemma G). c depends on δ only through (token/position coincidence pattern, label partition).
SGD family, any k, B·T: c = −Σ_{l<k}W_{k−1,l}Σ_{u′∈B_l}Θ(u,u′)(δ_{ℓ_uℓ_{u′}} − 1/V), Θ the label-free vocab-diagonal NTK.
k = 2, B·T = 1 in batch 1, all five optimizers (Adam at H_ε via ψ(g) = g/(|g| + ε̃)): c = −G(ℓ_u, ℓ₁)A(u,1), G = [ℓ = ℓ′] − 1/V
≠ 0, A label-free: c = 0 iff A = 0. Sign, B·T = 1 per step: c = −Σ_m G(ℓ_u, ℓ_m)A(u, u_m).

**Zero events (PROVED; not exhaustive).** Z1 (read context decoupled from every training context, read features mean-zero:
odd nets by the token flip, SwiGLU by a mean-zero-factor certificate): s̄ ≡ 0 for every t, k; this is T3 CE 3.2, and trained
hidden layers, attention (RoPE included), residuals and gains do **not** remove it; a shared BOS, an additive position table,
a non-centred activation or a bias **do** (CE-D). Bal (weighted label balance, SGD family; sign at B·T = 1 per step): pure
data, no architecture removes it. V = 2 cross-batch cancellation U₂ = −U₁ (needs χ₂ ∝ −χ̊₁, which forces V = 2). Row balance
(in law), disjoint relu supports (null for continuous ν), rational-kernel coincidences (T1 Prop 2.2's K = ½, ½, ¼ with labels
(1,2,2): c = 0 with unbalanced labels).
**Counterexamples (exact).** CE-A: V = 2, readout-only, x = E_tok, train token a (label 1), read token b ≠ a: c = 0 for every
η̂ and ℓ_b, s̄ ≡ 0, mass 1 − Σπ_j² (Lemma G cannot help); same token: c = −η̂(δ_{ℓ1} − ½) (SGD; sign ∓η̂√(2/π)). CE-B: V = 2,
SGD, same context, labels 1 then 2, k = 3: z̄₂ = (−a, a), a = (t/2)tanh(t/2), c = 0, S = ±t²/4 + O(t⁴): 3 ∈ K_S with c = 0;
heavy ball β > 0 gives c = ∓(β/2)Θ ≠ 0. CE-D: x = E_tok + E₀ (shared frozen): c = ∓η̂/4 at an unseen token.
**Thm O1.3 (continuous ν; COND on (AN)).** SGD ± momentum: ν(c = 0) = 0 under (AN-Θ) (strictly PD training kernel).
Memoryless sign at B·T = 1, and plain SGD: ν(c = 0) = 0 when V ∤ (k−1)BT [S] (the V-way label factor never vanishes).
Others: undetermined. (AN) is proved only in T3's Lemma-G class.

**Engine procedure NZ(u,k).** Output "k ∈ K_{S_u}" only from (i) Thm O1.3 under its stated premises, or (ii) a per-pattern
certificate: exact rational / interval enclosure of the Thm O1.2 sum excluding 0 (plus one live tensor with positive diagonal
for the factor form). Data events: Z1 certificate (disjoint token atoms + odd flip or mean-zero factor; finite check;
rejected by BOS or an additive position table) and Bal (integer arithmetic) lower the upper end of p_k; never K_S = ∅.
Everything else: undetermined, stated as `LOGIT_FIRST_ORDER`. The rule "no Z-pattern in support ⇒ k ∈ K_S" is unsound
(lists not exhaustive; rational kernel values).

## 4. O2 — c_u = 0 (level 2, k ≥ 3, FB)

**Thm O2.1 (PROVED given a second-order jet (J2)).** φ(z) = ⟨χ̊,z⟩ + Var_U(z) + ½mean((Pz)³) + O(|z|⁴), P the centring. If
z_{u,k−1}(t) = tw + t²w₂ + o(t²): s̄ = tc + t²λ₂ + o(t²), c = ⟨χ̊,w⟩, λ₂ = ⟨χ̊,w₂⟩ + Var_U(w) = [L̄_u]₂ + ½Var_U(w),
Var_U(w) = ‖Pw‖²/V. No cancellation if [L̄_u]₂ ≥ 0.
**Thm O2.2 (k = 2; PROVED).** Readout-only (class R) or zero-init readout with any upstream, no decay: s̄ = φ(tw) exactly;
with c = 0, 2 ∈ K_{S_u} iff Pw ≠ 0, otherwise dead at every t; for V = 2, c = 0 forces w ∝ 1, so 2 ∉ K_{S_u} (decided).
**Thm O2.3 (V = 2, SGD, k = 3, class R; PROVED).** m^{(2)} = 2τb − τK^e tanh(τb/2), τ = tη̂; level 3 ≡ 0; s̄ ≡ 0 iff b_u = 0
and every tanh-group sum A_β = 0; else 3 ∈ K_S for small t. Class R SGD: s̄ analytic in τ, so one rational witness decides.
**Thm O2.4 (Adam, no jet; PROVED at ε̃ = 0, class R, degenerate (non-proportional) history).** s̄ = 2tc + t²log(1/t)Λ_u + O(t²),
Λ_u = (a₂ − b₂)Θ_u (β₁ ≠ β₂). At fixed ε̃ > 0 a jet exists with ε̃-dependent w₂: undetermined. Proportional gradients:
Θ(t²) (T3 Rem 3.6). So the spec's "Adam: Θ(t²)" holds only for proportional histories.
**Counterexamples (exact).** Ex A (V = 2, 5 positions): c = λ₂ = level 3 = 0, s̄_{u,3} = −t⁴/32 + O(t⁶). Ex C (V = 3, 13
positions): ⟨χ̊,w₂⟩ = −8/3 cancels Var_U(2w) = 8/3 with Pw ≠ 0 — so "Var ≢ 0 ⇒ level 2 ≢ 0" is REFUTED (also kills Lemma G's
quadratic-form shortcut: ⟨χ̊,w₂⟩ is indefinite). Ex B: exact dead position at every k, t.
**Engine.** "Alive" from a certified nonzero c or λ₂ (enclosures of w, w₂; class R or zero-init k = 2 only — w₂ is not
available for general networks). λ₂ = 0, Pw = 0 or a vanishing level: undetermined. ∅ only from Cert Z: class R (verified:
no upstream tensor trains), features jointly Gaussian with block A independent of the rest (zero covariance suffices only for
SGD), Σ_{w∈A∩B_m} χ̊_w Y_w = 0 in L² for every batch — a realised-pattern statement, ∅ for ν-a.e. δ only where it follows
from token structure (repeated tokens, balanced histogram). With decay on any tensor in z's cone and c = 0: undetermined
(the level-2 certificate is not emitted). New Stated `SECOND_ORDER_JET` (false for Adam at ε̃ = 0).

## 5. O8 — ν(ρ̄_*^{(k)} = 0) on release-like data (Task 5 item 5)

Setting: width limit at init, H_unif, μP head, T3 Thm 2.1 hypotheses; Z = {ρ̄ = 0 or undefined}, Z_ex ⊆ Z exact zeros.
**Thm O8.1 (interval; PROVED).** Finite-support ν: ∃ t₀ > 0 uniform in δ with 1 − ν(Z) ≤ p_k(t) ≤ 1 − ν(Z_ex) for t < t₀
(NA_t at each atom of Z^c); ends equal iff Z = Z_ex. If ν(Z_ex) > 0, p_k ≥ 1 − Ct fails for every C. Continuous ν: liminf
p_k ≥ 1 − ν(Z), no uniform t₀ (Ex 1.6), and p_k ≥ 1 − ν(Z) − Ct under a margin premise (`UNIFORM_MARGIN`); Ex 1.6 itself
satisfies p₃ ≥ 1 − 2.4504t for every t (concavity of 2Φ − 1).
**Thm O8.2 (reduction; PROVED).** Under iid tokens, H_unif, untied exchangeable init: the cell depends on δ only through the
coincidence partition of token occurrences (S_V-diagonal; S_V × S_V untied): ≤ Bell(M) patterns, independent of V.
**Thm O8.3 (exact zeros; PROVED).** (a) Untied embedding row, any optimizer, no decay: zero iff the read token is absent from
the N = (k−1)·B·P_in training input slots; mass Σπ_j(1−π_j)^N (spec's (k−1)B is P = 1); tied embeddings / decay give ΔE e_j ≠ 0.
(b) Read column independent of every training column and centred ⇒ ρ̄ = 0 for every optimizer and k. (c) Gaussian-column
matrix, k = 2, sign / Lion / Adam(Q_ε̃): ρ̄ = 0 iff Σ_u χ̊_u C_u r_u = 0 in L²(r); under K_ρ ≻ 0 on {C_u ≠ 0} iff every C_u = 0.
(d) LM head, label unused in training: k = 2 any Q above, sign at every k: ρ̄ ≠ 0 iff some training position overlaps the read
(a GELU/relu MLP before the head makes overlap automatic). (e) Flat histograms and V = 2 cross-step cancellation are further
zeros (Λ model: unseen token 5/8 so p₂ = 3/8; balanced histogram 3/8; V = 2 cancellation 1/4); in a transformer unproved.
Overlap ⇒ ρ̄ ≠ 0 holds only in (d) or under K_ρ ≻ 0 (CE rows sum to 0, so K_ρ has rank ≤ V − 1).
**Thm O8.4 (nonvanishing; PROVED).** SGD ± momentum, any k, B, atomless labels, one trained factor: ν(ρ̄ = 0) ≤ ν(∀u C_u = 0)
(labels-Fubini, no analyticity). k = 2 sign-type, any B, Gaussian columns: (c). Sign, one gradient term per batch, under (J):
ρ̄ = 0 iff all c_m = 0, or a parallel-row class balances — an input × label-sign event, not a pure input event; release LM
batches (P > 1 terms per sequence) are outside.
**Thm O8.5 (constant-kernel cells; PROVED, = T3 FB-G with A ≡ 1).** Sign on a scalar: ν(first-order dead) =
C(k−1,(k−1)/2)2^{−(k−1)} for odd k, 0 for even k; p₃(t) = 1 − Φ(tη̂) → ½. Adam: dead only at λ*(β) (null); Lion: positive
mass for every β. `INIT_NONATOMIC` must not be stated on these cells.
**Engine.** Report p_k as [1 − ν(Z), 1 − ν(Z_ex)]; ν(Z_ex) from exact certificates; atoms without a NONZERO tag go into Z or
into a stated `PATTERN_NONZERO`. K_S = ∅ only if ν(Z_ex) = 1 (a.e.-valid). Core checks: support disjointness per pattern
(semiring: gather, attention = union over the causal prefix, SwiGLU identity, relu/GELU MLP adds a common class ⊤, BOS and
absolute positions meet everything), exact histogram / label-sign equalities, partition + closed-form mass (class-level
formula, not a Bell(M) list). DICH Thm T is cited only within scope (SGD any k; Adam / sign / Lion level L1; fixed batch):
its FB lift and k ≥ 3 use are Stated premises. (AN) for deep programs under continuous ν: COND on DICH Thm B with the data
adjoined to the constants (not checked by DICH; input-layer coefficients ξ_u·x make it a moving-direction case, DICH O1).

## 6. O3 — AdamW decay

Engine scaling (`weight_decay`, `DECAYED_UPDATE_OPERATOR`): lr·wd has exponent ≤ 0, worst case 0; then a hidden matrix's
decay displacement exceeds the update entrywise and in Frobenius by √n, equal in operator norm.
**Lemma O3.0 (PROVED).** θ_{k−1} = a^{k−1}θ₀ + H_{k−1}, a = 1 − tη̂λ, H/t → D*: first-order direction D^{AW} = D* − γθ₀,
γ_p = (k−1)η̂_pλ_p; tangents add: T[D^{AW}] = T[D*] − Σ_pγ_pΘ_p (Θ_p the log-scale derivative; Euler degree d_p for
homogeneous Y).
**Thm O3.1 (COND on tangent continuity of T1c Lemmas 1.2–1.4 at the rescaled point a^{k−1}θ₀, unrefereed).** Untied readout,
iid zero mean finite variance, independent, V fixed, logits read only by the loss, **decoupled** decay [N: coupled L2 enters
Q₀ at O(1)]: the decay tangent of z_u is O_P(t n^{−½}), so c_u, D, the history weights and "c_u ≠ 0" are the no-decay ones;
Lemma 1.3′ (descent) keeps D; T3 Thm 3.1's c_k unchanged. On the 5c head `DECAY_DESCENT` becomes the narrower Stated `DECAY_TANGENT_CONTINUITY` ("the first-order limit program is continuous in the base point a^{k−1}θ₀; assumed"), dropped once Thm O3.1 is refereed.
**Counterexamples (exact).** C1 (tied embeddings, single-token context): c₁ gains −γ_E(φ + Var_p)(z̄₀) ≠ 0. C2: y₁ = y₀ (T1
Thm 1.2(a)) fails unless the pre-norm stack is multi-homogeneous in the decayed tensors (any degrees: RMSNorm removes every
positive scalar); embedding + one decayed residual branch: ρ₂ = −√(2/π)(1 + a)/√(2(1 + a²)): 2 ∈ K_S survives for t < t₀ only.
C3: sign-type, relu, decay on U: mean-type ρ̄₂ = −λσ_h/√(π(‖x‖₁² + λ²σ_h²)) ≠ 0 — item 3's "2 ∉ K_S" is REFUTED under decay
(odd φ such as tanh keeps the zero, by Stein). C4: the literal total change W_{k−1} − W₀ reads unaligned: ρ² = (γ² + τ²)/
(γ²n + τ²) → 0; the trained part W_{k−1} − a^{k−1}W₀ keeps ρ̄_* of ΔW·x and ΔWᵀ·dz. Parity (R ↦ −R) arguments need the readout
law **symmetric**, not only zero-mean (V = 3, R ∈ {2 w.p. ⅓, −1 w.p. ⅔}: E sign(dy) = 2/27 ≠ 0, so the mean-type zero fails
even without decay).
**Engine.** Read a matrix's trained part as W_{k−1} − a^{k−1}W₀. Revoke every parity/zero certificate whose factor's
**dependency cone** (forward inputs and, for backward factors, every tensor to the loss) contains a decayed tensor of nonzero
multi-degree; mixed-degree sums refuse. Decided `DECAY_FREE` when every decayed tensor in the cone is absent or of
multi-degree exactly 0. Stated `DECAY_TANGENT`: "the first-order numerator is the parity-selected polynomial of degree ≤ 2 in
the base decays; assumed not identically zero and the base decays off its zero set" (for differing parities it is linear in
γ; for equal parities a certified γ bound discharges the second clause). Tied heads: c_u undetermined.

## 7. O10, O11 — ε at the exact order (Task 3)

**Thm O10.1 (falling steps; PROVED).** Q_ε(h) = N(W + ε)^{−q}, N = Σa_lh_l, W = Σb_l|h_l|^p, q = (1−d)/p, d ≤ 0, ε a constant
of the transform. (i) |Q| ≤ ε^{−q}max_l|h_l|. (ii) If a_l > 0 ⇒ b_l > 0 (matched memory) then for every history
|Q| ≤ C_m K(d,p)ε^{d/p}, sharp, C_m = (Σa_l^{p′}b_l^{−p′/p})^{1/p′} ≥ 1 (= 1 iff a = b), K = (−d)^{−d/p}(1−d)^{−(1−d)/p}.
Kronecker, p = 2, e_l + e_r ≥ ½: ‖Q‖_op ≤ Cε^{d/2}, d = 1 − 2(e_l + e_r). Without matched memory only (i) (CE-F2: cap exceeded
by n^{½}); reading the current gradient is no bound (CE-F1). #670's `_step_order` (`mu + (eps_at − sized_by)·degree`) is (ii)
in orders, but it never tests matched memory, and `Kronecker.every` defaults to 10, which breaks it; `falling_step_cap` is the
C_m = 1 constant (C_m is a k → ∞ supremum: β₁ = 0.9, β₂ = 0.95 gives 1.165; β₁ = 0 with β₂ = 0.95 gives 4.47). The cap also feeds the unaligned recurrence as an upper bound, so gradients
it produces are upper readings (`unattained_gradients`).
**Thm O10.2 (leader orders; PROVED parts).** Second generation, first read: exact power max(ord d_n, −½) off a tie; at
ord d_n = −½ the size is lim √n d_n (sequence level, R-T5 Rule R), so the regime label is undetermined unless that limit is
derived (premises ‖w‖ > 0, ρ_w ≠ 0). CE-S: from step 3 a memoryless reader (sign with ε, Adam numerator at β₁ = 0) sees an
event-valued leader (0 or −½, probability arccos(r₁₂)/π; needs an atom in the source law, regime (a)). Thm Z: a smooth
function of first-generation scalars with first non-vanishing full differential of order j (q ≢ 0 on supp Σ) has degree j/2
(generalises products and loss zeros); CLT-cancellation zero variance: no exact order (CE-Z: limits and covariances cannot
decide; graph exponents sometimes can). Row cells: degree 0 or ½ per cell, tensor rms = max over positive-mass cells, regime
label per cell; FB cell masses are data-region certificates. Matrices: Outer step-1 entry leader derivable; after one
discontinuous level simple zeros give n^{−½}log n (T4b CE1), order-m zeros only an upper bound n^{−1/(2m)}: no exact order.
The spec's "n^{−¼} (CE1)" is a misattribution: CE1 is n^{−½}log n; n^{−¼} is T4b's CE1-power (numerical constant only).
**Thm O11 (PROVED in Model F at k = 3 under (INN) |r̂₁₂| < 1; type T COND on Program G's γ₁ ≠ 0 a.e. under FB).** Fixed
ε̃ > 0, FB: sign and Adam (β₂ < 1) have no atom at k = 2 (χ̄₀ ≠ 0) and none at k = 3, except β₁ = 0 with ĝ₂ = −ĝ₁ (r̂ = −1:
an odd feature kernel with ξ² = −ξ¹ gives atom mass 1; relu kernels ≥ 0 exclude it). Adam β₂ > 0 has no atom in (a) under
(INN) either; sign in (a): arccos(r̂)/π; Lion: arccos(ρ_L)/π for ρ_L < 1 at every ε. Not uniform in ε̃: mass near arccos(r̂)/π
within O(ε̃) of 0 as ε̃ ↓ 0. Label (b) only where the leader's exact order equals ord ε (log/power-inflated sources sit in (a)).
**Engine.** `FALLING_STEP`: "read at its cap; sound only with matched memory (every momentum entry in the damped statistic,
root refreshed every step); the largest step is C_m·K(d,p)·ε^{d/p} (`falling_step_cap` at C_m = 1)": refuse, or read Thm
O10.1(i) with the history max of upper readings, when `every > 1` (an upper reading: ε is never sized at it). `EPS_DAMPED_ONSET` stays on ties, CLT-cancellation, matrix
and order ≥ 2 sources; Thm Z gives ε rows for smooth sources. `IN_LAW_ALIGNMENT`: "(b) under FB: no atom at steps 2, 3 for
sign and Adam unless β₁ = 0 and the two batch gradients are exactly antiparallel" (Model F; type T stated).

## 8. O9 — mean-type k = 3 under Adam / Lion with FB (Task 5 item 3)

Scope: MM model, B = 1, relu gate, iid relu-Gaussian columns with Gram Σ_X ≻ 0, frozen features (`FROZEN_COLUMNS` [N for the
certificate: trained upstream is a conjecture]), ε = 0, n → ∞ then t → 0, μ = y₂/y₁.
**Thm O9.1 (PROVED).** m₂ = t²γcΔ_Ψp(0)/2 + tγP₁₂R_t + O(t³log(1/t)), c = γE[sgnX₁X₂], Ψ(λ) = E[Q^{(2)}(X₁, λX₂)X*],
R_t = ∫₀^∞φ(v)[Ψ(μ(1 + tb/v)) − Ψ(μ(1 − tb/v))]dv; reproduces T3 Prop 4.3 (sign), Prop 4.2's Lion 0.0112237 and R2-C Thm M2.
The log comes from the 1/|V| relative readout shift of the row ratio.
Sign: m₂ = t²γsgn(μ)e₂*[γe₁₂p(0)/2 + 2bφ(0)P₁₂] + O(t³) (t³ coefficient −sgn(μ)γ²e₂*e₁₂bφ(0)p(0)). Lion, μ > 0:
t²[γ²e₁₂e_bp(0)/2 + γbφ(0)P₁₂J], J = 2μE[X*X₂/(μX₂ + κX₁)] ≥ 0. Lion, μ < 0: −L_L t²log(1/t), L_L > 0 (b > 0): **absent at a
fixed batch**. Adam (β₂ > 0): m₂ = L_A t²log(1/t) + O(t²), L_A = 2γbφ(0)P₁₂E[1{X₁X₂ > 0}X*D(μX₂/X₁)],
D(ρ) = ρ(β₂ − β₁ρ)√(1+β₂)/((1+β₁)(β₂ + ρ²)^{3/2}). SGD: t²η_Wκ₂*y₁y₂[η_Wκ₁₂p(0)/2 + η_vσ_H(1 + r_H)/(2√(2π))] + O(t³).
Sign descent at every K ≥ 2 steps: m_K = t²Σ_{2≤l≤K}s_lc_{l*}Σ_{m<l}s_mB_ml + O(t³), B_ml ≥ 0: every k ≥ 3 ∈ K_S (same-sign labels).
**Thm O9.2 (nonvanishing; PROVED).** Lion ≠ 0 for every Σ_X ≻ 0, μ ≠ 0, b ≥ 0. Sign ≠ 0 for Σ_X ≻ 0. Adam ≠ 0 for μ < 0, and
for μ > 0, b = 0, β₂ ≥ β₁²; for μ > 0, b > 0 off the null analytic hypersurface Z_A = {Θ_A = 0} (witness Σ_X → all-ones:
Θ_A → D(μ)/√(2π), nonzero iff μ ≠ β₂/β₁; Z_A = ∅ for β₁ = 0). Exact zeros (data events): EZ1 antipodal read (ξ* = −cξ₂):
m₂ ≡ 0 for all three; EZ2 Lion, b = 0, μ > 0, e_b = 0 (e.g. ξ* ∈ cone{ξ₁, −ξ₂}).
**Engine.** Item 3: "k = 3 ∈ K_S" (single term) certified by a sign-pattern certificate; k ≥ 4 under sign descent only on the
same-label-sign event (positive mass under FB; else `PATTERN_NONZERO`). The certificate: every term of
one sign and the Gram its nonvanishing term needs positive definite (pairs: rational r > −1; triples e_b, L_L, Δ_Ψ: rational
leading minors of Σ_X; counterexample to the pairwise test: Z* = (Z₁ − Z₂)/√2). Adam μ > 0, b > 0: stated `MEAN_K3_DATA`
(data off Z_A). EZ1/EZ2 are refusal events (data probabilities), not premises. Under `FROZEN_COLUMNS` only; trained upstream,
ε > 0, decay (C3!): stated.

## 9. Spec v2 changes

1. §0 FB: "lim_{t→0}p_k(t) = 1" → "liminf ≥ 1 − ν(Z), limsup ≤ 1 − ν(Z_ex); for finite-support ν a uniform t₀ exists".
2. Item 2: "Adam: Θ(t², P452 T3 Rem 3.6)" → "Adam: Θ(t²) for proportional gradients; t²log(1/t) at ε̃ = 0 with a
   non-proportional history (O2 Thm O2.4); ε̃ > 0: ε̃-dependent jet, undetermined".
3. Item 3: add "under decay on a tensor of the factor's cone: no C2 zero (O3 C3)"; "zero-mean symmetric" (symmetry [N]); k = 3
   for sign / Lion / Adam / SGD in MM: certified by §8's sign-pattern certificate under `FROZEN_COLUMNS`; Adam μ > 0, b > 0:
   `MEAN_K3_DATA`; k ≥ 4 only on the same-label-sign event; drop "Adam, Lion … at k = 3: undetermined" for MM.
4. Item 4: "C_{k−1} = Σc_m" → the history filter W_{k−1,l}; "V-way form unwritten, O1" → Thm O1.1 on E_CB; "c_u = 0 is
   undetermined" kept, plus "λ₂ ≠ 0 certifies (class R, zero-init k = 2)"; `DECAY_DESCENT` → `DECAY_TANGENT_CONTINUITY` on
   untied, independent, zero-mean heads (§6); "for one-hot data in any case" → NZ(u,k) of §3.
5. Item 5: one-hot exponent (k−1)B → (k−1)·B·P_in, untied, no decay; constant-kernel cells excluded from `INIT_NONATOMIC`;
   p_k reported as the §5 interval.
6. `INIT_NONATOMIC`: NA₀(ii) by class balance (CB); last clause → "… nonzero outside a data event Z; p_k ∈ [1 − ν(Z),
   1 − ν(Z_ex)] below a data-uniform t₀ for finite-support data".
7. `DECAY_DESCENT` → `DECAY_TANGENT_CONTINUITY` (5c head, Stated until Thm O3.1 is refereed); new `DECAY_TANGENT` (Stated), `DECAY_FREE` (decided, cone + multi-degree 0).
8. Task 3 `FALLING_STEP` "no bound covers it" → §7 wording; add the matched-memory check and the C_m constant; "n^{−¼} (CE1)"
   → "n^{−½}log n (CE1); n^{−¼} for order-2 zeros (CE1-power, upper bound only)".
9. 3b: add Thm Z's degree j/2 rule; ties ord = −½ → regime undetermined; `IN_LAW_ALIGNMENT` (b)-under-FB sentence of §7.
10. Task 6 item 4: "|K| exact max-plus steps" → k̄ = 1 + max K full-system steps, d′(k̄) > 0; ODE composition of Γ_S.
11. Task 6 item 5: "Signed or gated: T_i ≥ c n^{σ_lo} only" → "T_i ≥ c n^{L_i^all} (upper cap only); upper end from Thm
    O12.3 data; positive systems: window [n^{L_i}, n^{L_i} ln n]"; "2^{N−1} LPs" → subsets of a primal-certified superset of J_i.
12. Task 6 item 6: |m| = 1 per Thm O12.6; T2b 2.6.1 → Thm O12.5's class.
13. New Stated: `LOGIT_FIRST_ORDER`, `SECOND_ORDER_JET`, `PATTERN_NONZERO`, `UNIFORM_MARGIN`, `MEAN_K3_DATA`, `FROZEN_COLUMNS`,
    `DECAY_TANGENT`. New plants: §2 deciding example (fault: |K| steps → 1; clean: ½); F_l = min(ls, 1.5ε₀) at m = −1 (fault
    T_i ≍ T_F); Kronecker `every = 10` read at the cap (fault); C3 decay zero (fault: 2 ∉ K_S claimed); two-point readout parity
    zero (fault); pairwise Gram test on Z* = (Z₁ − Z₂)/√2 (fault).

## 10. Open problems (sharpest obstruction)

- O1/O8, token data: deciding ν(c = 0) or ν(ρ̄ = 0) exactly needs ℚ-independence of class kernels (false in general:
  rational kernels) or per-pattern enclosures over Bell(M) patterns; a class-level certificate is the missing piece.
- Nonlinear history maps (Adam / Lion / Muon at k ≥ 3, sign at B·T > 1): no kernel form; nonnegative correlations give no
  sign control. (AN) for deep programs under continuous ν: DICH's moving-direction obstruction (input coefficients ξ_u·x).
- O2: a second-order TP tangent (self-curvature through relu flip surfaces, RMSNorm, attention) for w₂; Muon; Adam β₁ = β₂;
  λ₂ under decay; no finite level decides (Ex A, Ex C).
- O3: a.e.-in-data nonvanishing of the decayed numerator; fixed-t regime lr·wd = Θ(1); coupled L2 with Adam / sign / Lion;
  general tied contexts; tangent continuity at the rescaled point (the COND of Thm O3.1).
- O9: Adam on Z_A (next coefficient M_A is a principal-value integral); k ≥ 4 for Adam / Lion; Muon; trained upstream layers.
- O10: CLT-cancellation zero variance (no rate from the Master Theorem); order-≥ 2 matrix zeros; exponent ties.
- O11: type T under FB (Program G constants); k ≥ 4.
- O12: signed per-quantity upper bounds beyond staged box (D^Z) (the critical phase is not an envelope phase: x′ = x²,
  x(0) = n⁻¹); F-dominators with unsigned readers of |x_i| or cycles; Euler Thm O12.5; ODE finite-K log window; endogenous
  m = −1.

## 11. Referee record

R1 (O1): 6 must-fix folded (iff → interval; E_CB event; no ℚ-independence rule; V = 2-only cancellation; decoupled decay only;
ρ̄ ≡ 0 only on certified events). R2 (O2, O3): 8 folded (symmetric readout law; multi-homogeneity; cone not upstream; decay
polynomial wording; COND labels; Adam log at ε̃ = 0 only; Cert Z scopes; λ₂ not under decay). R3 (O12): 6 folded (k̄ not |K|;
m = −1 bracket; monotone-F premise; superset pruning; d′ > 0; σ_P = σ_all line). R4 (O8): 6 folded (overlap ⇏ nonzero; N =
(k−1)BP_in, untied; Thm 7 scope; interval not limit; Ex 2 = FB-G; Ct form). R5 (O9): 6 folded (O(t³) remainder; Glivenko–
Cantelli for relu columns; exact decomposition; Gram test by term; `FROZEN_COLUMNS`; refusal events). R6 (O10/O11): 4 folded
(matched-memory check + C_m; ties; type-T COND; rank-one atom). Cold referee R7 (`R7_cold_referee.md`, ACCEPT WITH
CORRECTIONS; 9 of 11 hand checks held): 8 must-fix folded (O1.3 COND on (AN); `DECAY_TANGENT_CONTINUITY` kept Stated; O9 log
terms (Adam's also at a fixed batch); sign descent k ≥ 4 on the same-sign event only; V = 2 at k = 2 decided dead; O12.3
hypotheses and notation; (U) on the lower-bound report; "pair matters" against the trace without p). SHOULD-FIX left open:
an upper certificate for the ODE finite-K case; `IN_LAW_ALIGNMENT`'s (b) sentence is Model F only; the engine takes no ν, so
the O8 interval needs an input rule (user-declared token law or a stated data premise); wording for the new Stated premises;
C2/C3/Λ-model constants need their models restated to be checked from this file.
