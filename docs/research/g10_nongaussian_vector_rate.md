# G10: Õ(n^{-1/2}) vector rate for non-Gaussian NE⊗OR⊤ programs (TP4b Rem 2.6.11)

Self-contained proof bundle. Part I proves G10 for every program; it uses Part II and the cited lemmas of Appendices
A–C. File names in the text (F4_general.md, F1_stein.md, A_lindeberg.md, ...) refer to the parts below. Referee
reports (REF_*.md), citation checks (CITATIONS.md, TP4B_CHECK.md) and numerics scripts are not included.

| text reference | part here |
|---|---|
| F4 / F4_general.md | Part I |
| F1 / F1_stein.md | Part II |
| A / A_lindeberg.md | Appendix A |
| B / B_single_orientation.md | Appendix B |
| C / C_both_orientations.md | Appendix C |


---

# Summary and verdict

*Source: 00_SUMMARY.md*

## P443: non-Gaussian vector rate for NE⊗OR⊤ programs (TP4b Rem 2.6.11, vector half). Answer

**Verdict: G10 holds in full.**

Let q ≥ 1 be finite. Take any NE⊗OR⊤ program under Setup 2.6.4, with initial scalars Õ(n^{-1/2}) around c₀.
Matrix reuse is unrestricted: both orientations, tied weights, backprop through the same W, Wφ(Wx), chains,
OuterNonlin and Avg feedback are all allowed. No non-degeneracy hypothesis is needed. Then

W_q(Law V_n, Law(n iid rows of the joint ket at c₀)) = Õ(n^{-1/2}).

- **Proof.** F4_general.md, Corollary G10, via Theorem T. It builds on F1_stein.md, Theorem V′.
- [fix4 R1 S1] **Scope of this bundle.** Optimality/necessity/empirical-law claims (Theorems 5–7), EQ (F3_reduction.md), Theorem 4 (D_dependent_both.md), earlier referee logs (REF_*.md), and external check logs (CITATIONS.md, TP4B_CHECK.md) reside in files not included in this bundle; none of them is used by G10's proof in Part I.

**What it rests on.**
- The givens G1 and G2 in the L^p form stated in PROBLEM.md (PROMPT §3). TP4b's own text states the rates almost surely (see §3).
- TP4b Lemma 4.9.2 (𝒫 = ∅, a priori coordinate moments), taken as a given (PROMPT §3; see §3 below for the r ≥ 2 caveat).
- [fix4 R1 S1, R3 G-5] Classical results (exact book/paper numbering unverified against the original texts except where noted):
  - Meyer's inequalities (continuity of the Skorokhod divergence δ : 𝔻^{i+1,q}(H) → 𝔻^{i,q}, q > 1, dimension-free): Nualart 2006, §1.5 (cited as Thm 1.5.1, Props 1.5.4 and 1.5.7; numbering unverified);
  - Ambrosio–Gigli–Savaré 2008, Thm 8.3.1 (converse part; hypotheses checked in F1 8.4a);
  - Villani 2009, Cor 5.22 (measurable selection of optimal plans), and Villani 2003, Lemma 7.6 (gluing) (numbering unverified);
  - Latała 2005, Thm 2 (numbering unverified);
  - Talagrand's convex concentration inequality, via Ledoux 2001, Cor 4.10 (numbering unverified);
  - Horn–Johnson (2nd ed.), Thm 4.5.9 (Ostrowski's theorem; numbering unverified).
- **The proof of G10 does not use FSWW** (arXiv:2610.35354, unrefereed). FSWW is needed only by the earlier
  alternative proofs, which give explicit couplings: Theorems 1 and 4 and Appendices B and C (and external note D).

Status tags:
- [proved]: follows from the givens plus classical facts, and has been refereed.
- [FSWW]: also rests on Fang–Su–Wang–Wang Prop 3.1.

### 1. Theorems

| # | Statement (Setup 2.6.4; initial scalars Õ(n^{-1/2}) around c₀; every finite q unless said) | Status | File |
|---|---|---|---|
| **G10** | **Every program.** W_q(Law V_n, iid ket rows) = Õ(n^{-1/2}). The proof has three steps. (1) Freeze the scalars. (2) Reduce linearly dependent MatMul inputs (Lemma RED, strong induction on program length). (3) Transport all MatMul outputs jointly along Y_s = √sW + √(1−s)G, conditionally on x⁰ (Theorem T: conditional Euclidean W_q(S(W), S(G)) ≤ Cn^δ). | [proved] | F4_general.md §8 |
| V′ | **WᵀWx, and backprop through the same W** (T1: z = Wᵀψ(Wx,e); T2 transposed). Full rate. ±1 and other lattice entries are allowed. The F1-only version needs (H_ψ′) and σ_ψ > 0; F4 removes both. | [proved] | F1_stein.md (statement block), F4 §0 |
| 1 | **Combined class.** Each non-Gaussian W is (S) single-orientation or (T) stage-wise; Gaussian matrices are unrestricted. Full rate, with explicit row-completion and Stein couplings. Superseded by G10. | [FSWW] | B, C (combined note REF_B.md not in bundle; not used by G10) |
| EQ | **Structural reduction** (external note, not in this bundle; not used by G10). G10 ⟺ L*_G. | [external, not in bundle] | F3_reduction.md |
| 2 | **Every program, elementary route.** Lindeberg: W_1 = Õ(n^{-(1/2−1/k*)}) and W_q = Õ(n^{-(1/2−1/k*)/q}). | [proved] | A_lindeberg.md |
| 3 | **Smooth observables, every program**, at Õ(n^{-1/2}) (class 𝓕(L), which includes row averages). | [proved] | A_lindeberg.md Thm B |
| 4 | **Backprop through the same W**, n^{-1/6} via a column-block coupling. Superseded by V′ (external note, not in bundle; not used by G10). | [FSWW; external] | D_dependent_both.md |
| 5 | **Optimality** (external note, not in bundle; not used by G10). | [external, not in bundle] | O_obstructions.md §1 |
| 6 | **Necessity** (external note, not in bundle; not used by G10). | [external, not in bundle] | O_obstructions.md §5 |
| 7 | **Empirical law of rows** (external note, not in bundle; not used by G10). | [external, not in bundle] | O_obstructions.md §2 |

### 2. How the full proof works, and why the earlier routes stopped

**Earlier routes and where they stopped** ([fix4 R1 S1] items marked D or F2 refer to external notes not in this bundle and not used by G10).
- **Lindeberg (Theorem 2)** loses the order-k* term against a Lipschitz test function in dimension na.
- **Adapted couplings** cost √n (external note D, not in bundle).
- **For ±1 entries, W is determined by Wx** (external note D, not in bundle), which kills condition-then-couple schemes.
- **Stein's method conditioned on W** meets a Wishart fluctuation of HS size √n (F1 §2.1; external note D).
- **No martingale structure** exists for the hybrid chain (external note F2, not in bundle).

**What the transport route does.**
- **Interpolation.** It interpolates the matrix itself, Y_s = √sW + √(1−s)G. The velocity field is v_s = E[Ṡ_s | S_s],
  and AGS Thm 8.3.1 bounds W_q by ∫‖v_s‖.
- **Main term.** The main term is removed by Malliavin integration by parts on the Gaussian component, which works
  for any entry law because only G is differentiated. Meyer's inequalities control the iterated divergences.
- **Exact cancellations.** The carré-du-champ factorisation Γ₀ = 𝓛C𝓛ᵀ has kernel spanned exactly by the bilinear
  identities ⟨u,Wx⟩ = ⟨Wᵀu,x⟩. Splitting along the tangent and normal directions of these constraint hypersurfaces
  turns √n-size terms into exact cancellations.
- **Smoothing and cutoffs.** Output smoothing at ε = n^{-1/2+δ}, a smooth cutoff χ in place of negative moments,
  and Lemma TRUNC (a full-matrix perturbation bound) handle lattice entries and heavy tails.
- **General programs.** F4 needs three more pieces:
  - a reduction of degenerate MatMul inputs (Lemma RED);
  - an exact normal frame for every program (Lemma NF);
  - a closure calculus for frame derivative bounds (Lemmas TC, PV, GF, PB, ℓ¹). It includes Hilbert–Schmidt bounds
    (B-HS) and (B-HS′) for the derivatives where some arguments come from the Gaussian part.
- **Rate.** The only loss is n^δ, which is the Õ.

### 3. Givens used, and checks done

**G1, G2.**
- They are used in the L^p form of PROBLEM.md.
- TP4b states its Õ almost surely (tex:433–435, 1227–1233). The L^p rate is the problem's given, not a literal
  TP4b statement. TP3b's interpolation bound gives L^p rates for the non-Gaussian-to-Gaussian step.

**TP4b Lemma 4.9.2** [fix4 R1 S1, R4 N1] is taken as a given of the problem statement (PROMPT §3; used in the form 𝒫 = ∅: sup_n sup_α E|x_α|^p < ∞ for any Setup 2.6.4 sequence).
- Caveat: TP4b proves Lemma 4.9.2 by a brief adaptation of TP3b, so OuterNonlin of order r ≥ 2 rests on that sketch in TP4b (relative to the givens of PROMPT §3, the proof here is complete). The exact TP4b TeX is not included in this bundle.
- The diagonal arguments in A Lemma 2 and Part I LOC(ii) do not assume Lemma 4.9.2's constant is oblivious across entry-law sequences (only that it holds for every Setup 2.6.4 sequence).

**Citations** [fix4 R1 S1, R3 G-5] (original books/papers not included in this bundle; numbering unverified except where stated):
- **Gluing lemma:** Villani 2003, *Topics*, Lemma 7.6 (numbering unverified), and Villani 2009, Cor 5.22 (measurable selection; numbering unverified).
- **Meyer:** Nualart 2006, §1.5 — continuity of δ : 𝔻^{i+1,q}(H) → 𝔻^{i,q} (q > 1, dimension-free), cited as Thm 1.5.1, Prop 1.5.4 and Prop 1.5.7 (numbering unverified).
- **AGS 8.3.1:** converse part needs narrow continuity and L^1(L^q) velocity integrability, which F1 8.4a checks explicitly.
- **Other classical results:** Latała 2005 Thm 2, Ledoux 2001 Cor 4.10 (Talagrand), Horn–Johnson Thm 4.5.9 (Ostrowski), and (in Appendices B and C only, not used by G10) Kallenberg FMP Lemma 3.22 / Thm 6.4 — all numbering unverified against the original books/papers.

### 4. Priority 2 map

All three cases are covered by G10. Explicit alternative couplings:
- **(i) Both orientations on inputs independent of W:** C Theorem A [FSWW].
- **(ii) g² = Wφ(Wx):** B Theorem 1 [FSWW].
- **(iii) Uses separated by other instructions:** B Theorem 2 [FSWW].

### 5. Going further, and the most valuable next results

**Already done.**
- **Non-identical entry laws:** handled everywhere (independence plus ν_k).
- **Empirical law of rows:** Theorem 7 (in external note O_obstructions.md, not in this bundle; not used by G10) [fix4 R1 S1].
- **Uniformity:** constants name their dependencies (F4 §8: q, δ, K, (ν_k)_{k ≤ k₀}, the ψ-profile up to 2P+3, the
  program, and the entry-law sequence via G2 and A Lemma 2). Uniformity over all entry laws with the same (ν_k) would
  need both G2 and Lemma 4.9.2 to be uniform in that sense.

**Next results, most valuable first.**
1. **Lean formalisation.** Start with F4's finite-dimensional lemmas (NF, B-HS/B-HS′, TRUNC, RED), then F1's
   transport inequality. This needs AGS 8.3.1 and the Malliavin divergence, which are not in Mathlib.
2. **Remove the n^δ.** That needs an exact rather than Õ rate: P = ∞, δ′ = 0. The route as written does not give
   it.
3. **Extend to Setup 4.9.1** (variances ≤ ν₂/n). This needs G1/G2 there, and Hat covariances that depend on the
   variance profile.
4. **Program length growing with n.** Quantify the length ≍ c·log n threshold where constants blow up (noted in external note O_obstructions.md, not in bundle) [fix4 R1 S1].
5. **Make the TP4b givens explicit.** State and prove G2 in L^p form, and Lemma 4.9.2 for OuterNonlin of order ≥ 2,
   rather than relying on the TP3b sketch.

### Lean routes (`formal/.../OuterNG/General/`)

- `theorem_T_cond`: Appendix A's Lindeberg route does not reach it. A1 gives only n^{-1/6} (n^{-1/4} if μ₃ ≡ 0) in
  W_1, via Kantorovich–Rubinstein, and §9 shows Lipschitz test functions block n^{-1/2}. Appendices B and C cover only
  restricted orientations. So the F1/Part I transport route stands; it needs AGS 8.3.1, a Gaussian divergence with a
  Meyer-type bound, and LOC, none of which is in Mathlib. It stays an isolated `sorry`.
- `theorem_T`: no measurable selection. Countable x⁰-cells of side n^{-D-1} each carry one matrix coupling, lifted
  through `condKernel` gluing from a strictly near-optimal S-coupling at a representative chosen outside B. The cells
  are glued by `Kernel.ofFunOfCountable`. A one-endpoint x⁰-perturbation bound (`lemma_trunc_x0`) pays for the
  move to the representative, and Hölder pays for B.
- `lemma_red`: substitute each redundant MatMul (ket-level dependence on earlier same-(w, t) inputs) by an appended
  linear register line. The defect is Õ(n^{-1/2}) pathwise by `ih` (W ↔ G), then `rows_wasserstein` (G ↔ iid kets,
  where it vanishes a.s.). Iterate on the count of MatMul lines.

### Files

[fix4 R1 S1] Only F4, F1, A, B and C are included in this bundle; all other files listed below are historical external notes not in the bundle and not used by G10.

| file | content | in this bundle? |
|---|---|---|
| F4_general.md | **G10 for every program** | Part I |
| F1_stein.md | Theorem V′ (WᵀWx, T1, T2) | Part II |
| A_lindeberg.md | Theorems 2 and 3; Lemmas 1–8 | Appendix A |
| B_single_orientation.md, C_both_orientations.md | (S) and (T) alternative routes [FSWW]; B Lemma F | Appendices B, C |
| F3_reduction.md, F2_pieces.md, D_dependent_both.md, O_obstructions.md, REF_*.md, CITATIONS.md, TP4B_CHECK.md | external notes / logs | no (not used by G10) |

---

# Part I. G10 for every program (Theorem T, Corollary G10)

*Source: F4_general.md*

## F4: Theorem V′ for every NE⊗OR⊤ program, and G10 in full

**Status labels** follow PHASE2:
- **[proved]**: proved from the givens, the cited lemmas (A, B, C, F1) and classical facts.
- **[calc]**: leading order computed, remainder not bounded.
- **[heur]**, **[open]**.
- **[num]**: numerical check, f4/chk.py and f4/chk2.py, under 1 min CPU in total.

F1 is cited as it stands in F1_stein.md, including the Phase-4 repairs D1–D5 (8.4b, 8.5′, 8.7c, 8.9). This file does
not edit F1.

### 0. Verdict

**G10 holds for every program**: reuse, both orientations, chains, OuterNonlin and Avg are all allowed. **No
non-degeneracy hypothesis is needed.**

The route:
1. **Freeze** the scalars (B Lemma F).
2. **Reduce** linearly dependent MatMul inputs. Their kets are dependent in the limit even when the finite-n vectors
   are not. This step is a strong induction on program length (§2).
3. **Transport** all MatMul outputs of the reduced program jointly along Y_s = √sW + √(1−s)G, conditionally on x⁰,
   with F1's Malliavin machinery.

The three open items of F1 §8.11 are closed as follows.

| item | how it is closed | status |
|---|---|---|
| (G-a) degenerate / near-singular Grams | Lemma RED (§2): after reduction every limit Gram K̊ is nonsingular. Lemma LOC (§3): a smooth cutoff χ makes λ̄ ≥ n^{-cδ′} deterministic on supp χ, and P(χ < 1) ≤ n^{-K}. This needs no negative moments, no max-leverage bound and no (H_ψ′). | proved |
| (G-c) normal frame | Lemma NF (§4): ∇Q_ab = 𝓛^{-T}n_ab exactly. ker Γ₀ = span{∇Q^ℓ_ab}, of dimension Σ_ℓk_ℓm_ℓ. The Gram is NᵀN ⪰ n·Ω^{-c}, ∇^{≥2}Q obey ℓ¹-type multilinear bounds, and normal components of pure vectors are ≤ n^{-1/2}Ω^c, Malliavin derivatives included. | proved |
| (G-b) mixed-derivative frame bounds | Lemma TC (§5.1): a closure calculus for frame families (per-entry, column and frame bounds) under the generators that occur. Lemma GF (§5.2): Gaussian-tangent covariance bounds ‖E_Ĝ uuᵀ‖_op ≤ Ω^c. Together they give 8.5′(ii)–(iv) and 8.6(d) for every program, with no row-locality. | proved |
| Theorem T (§8): conditional W_q^{Eucl}(S(W), S(G)) ≤ Cn^δ | F1 §8 assembled with the above. Remainders use the cutoff at the displaced point (Lemma DISP), so no exponential moments are needed. | proved (inputs listed in §8) |
| Corollary G10 (§8) | Theorem T, then RED, freezing, Π-Lipschitz post-processing and G1, by strong induction on program length | proved |

**Referee rounds** [fix4 R1 S1] (earlier logs REF_F4a, REF_F4b are historical notes not included in this bundle and carry no evidential weight here). Round 1–2 tags `[fix …]`, `[fix2 …]`, `[fix3 …]` are logged in §9.1–§9.3; round 3 (P443 five-referee repair) tags `[fix4 …]` are logged in §9.4.

Round 1's main changes:
- Lemma TRUNC replaces F1's withdrawn truncation event;
- an explicit x⁰-event;
- GF(c) is restricted to forms with one non-(G) argument, and the all-(G) scale is √n;
- rules 7ᵀ and 8 and the identity (∗) in the frame calculus.

**By-products.**
- (H_ψ′) and σ_ψ > 0 are no longer needed for T1/T2. Any ψ with polynomially bounded derivatives works, including
  ψ flat on an interval and σ_ψ = 0, since σ_ψ = 0 is removed by RED.
- The (calc) derivative bound on split coefficients in F1 8.7c becomes proved (NF(f), GF(c)).
- F3's L* is not needed for G10 (choice (A), §1.2).

### 1. Setting

#### 1.1 Programs and hypotheses

**Program.** A program 𝒫 is as in A §0.1: matrices 𝒲 = {W_ℓ}_{ℓ≤L}, and instructions MatMul (y = W_ℓx or
z = W_ℓᵀu), Avg, and OuterNonlin y_α = n^{-r}Σ_{β∈[n]^r}ψ(x_α; x_{β_1}; …; c), with Nonlin as the case r = 0.

**Hypotheses.**
- **(H1)** Setup 2.6.4. The W_ℓ are independent, with independent entries, E W_e = 0, E W_e² = 1/n and
  E|√nW_e|^k ≤ ν_k. Entries need not be identically distributed; lattice laws are included.
  G = (G_ℓ) has iid N(0, 1/n) entries and is independent of everything.
- **(H2)** The initial vectors x⁰ have iid N(0, Σ⁰) rows and are independent of 𝒲 and G. The initial scalars are
  deterministic; random ones are handled by A Lemma 8. [fix4 R5 (H2)] Writing x⁰ = x̃⁰(Σ⁰)^{1/2} (a linear Nonlin on iid
  N(0, 1) initial vectors x̃⁰) reduces (H2) to Setup 2.6.4's iid N(0, 1) initial vectors, so G1, G2, TP4b Lemma 4.9.2,
  A Lemma 2 and B Lemma F apply directly.
- **(H3)** [fix b-m4] Every ψ is C^∞ with polynomially bounded partials (as G1, G2 require). The constants of
  this file use only the profile up to order K₀ := 2P + 3 (P is fixed in §8):
  |∂^γψ(u)| ≤ C_{K₀}(1 + |u|)^{d_{K₀}} for |γ| ≤ K₀.
  - The order 2P + 3 suffices because ν-derived slots need ∇^{m+1}Q at Y-order m ≤ 2P (ψ-order ≤ 2P + 1), and
    P_N inside D^iA needs one more.
  - C^∞ (rather than C^{K₀}) is needed for Lemma RED's induction hypothesis, which is G10 "for every δ" on prefixes
    [fix5 R6 S1].

**Size parameter.** Λ(Y) is A §0.2's:
`Λ(Y) := 1 + Σ_ℓ‖Y_ℓ‖_op + max_{x∈𝐱}‖x(Y)‖_∞`.

[fix a-M7] Its vector part `Λ_vec := 1 + max_{x∈𝐱}‖x‖_∞` (initial vectors included) is a function of (x⁰, S) alone;
Λ is not, because of Σ‖Y_ℓ‖_op.

**Frozen program 𝒫̊** (B Lemma F) [fix4 R1 S1]. Every Avg-scalar is replaced by its deterministic limit c̊. Then:
- ‖V − V̊‖_F = Õ(1) [B Lemma F; G2];
- 𝒫̊ has the same kets as 𝒫;
- 𝒫̊ consists of MatMul, Nonlin and OuterNonlin only.

From here on, programs are frozen.

**MatMul outputs.** S(Y) ∈ ℝ^{n_S}, n_S = nN_S, is the vector of all MatMul outputs in program order. For matrix ℓ:
- X_ℓ = [x^ℓ_1 … x^ℓ_{k_ℓ}] (n×k_ℓ) holds the inputs of the W_ℓ-MatMuls, with outputs y^ℓ_a = Y_ℓx^ℓ_a;
- U_ℓ = [u^ℓ_1 … u^ℓ_{m_ℓ}] holds the inputs of the W_ℓᵀ-MatMuls, with outputs z^ℓ_b = Y_ℓᵀu^ℓ_b.

Each input, and every other vector, is a composition of Nonlin and OuterNonlin maps applied to (x⁰, earlier
coordinates of S). Call such a composition a *W-free map* G(S); it contains no MatMul.

**Interpolation.** Y_s := √sW + √(1−s)G, with all matrices interpolated simultaneously. The Malliavin calculus is in
γ := √nG (H := ℝ^𝓔, 𝓔 = {(ℓ, i, j)}), with D_f = σ_s∂_f and σ_s := √((1−s)/n), conditionally on (x⁰, W). This is
F1 §8.6–8.7 with 𝓔 extended to all matrices.

#### 1.2 What is transported: choice (A)

**(A): the whole S of the frozen, reduced program**, jointly over all matrices, conditionally on x⁰.

Reasons:
1. All three open items become statements about S(Y) and the explicit identities Q^ℓ_ab ≡ 0 (§4). (G-c) then has an
   exact answer.
2. Program vectors are Π-Lipschitz functions of (x⁰, S), so Theorem T gives G10 directly with G1. F3's equivalence
   G10 ⟺ L* and F1's remaining question ("is every statistic of L* of MatMul-output form?") are not needed.
3. (B), F3's per-matrix L* statistics, carries independent-copy fillers (F3 §1.3). The fillers are extra Gaussian
   or non-Gaussian rows that are not program-generated.
   - Their directions enter the carré du champ with no bilinear identity behind them.
   - So a (G-c)-type normal frame would have to be found separately.
   - F3 §8.5's negative example shows that leave-one-out statements stripped of program structure can be false.

So (A) is the choice that makes (G-a) to (G-c) provable.

#### 1.3 Linear-algebra objects (all deterministic functions of Y and x⁰)

**Jacobian.** J := (∂_eS)_e ∈ ℝ^{n_S×|𝓔|}, and Γ₀ := n^{-1}JJᵀ.

**Prop 8.11 (F1) [proved there].** J = 𝓛J_d with:
- J_d E := ((E_ℓx^ℓ_a)_a, (E_ℓᵀu^ℓ_b)_b)_ℓ;
- 𝓛 := (I − 𝓑)^{-1}, where 𝓑 := ∂F/∂S is strictly block-lower-triangular and F(S) := (Y_ℓx^ℓ_a(S), Y_ℓᵀu^ℓ_b(S));
- Γ₀ = 𝓛C𝓛ᵀ, with C = n^{-1}J_dJ_dᵀ = ⊕_ℓC_ℓ.

**Gram matrices.** K^X_ℓ := n^{-1}X_ℓᵀX_ℓ and K^U_ℓ := n^{-1}U_ℓᵀU_ℓ. Their limits K̊^X_ℓ, K̊^U_ℓ (G2) are the ket
Grams.

**Size quantities.**
- `λ̄ := min(1, min_ℓ min(λ_min K^X_ℓ, λ_min K^U_ℓ)/‖𝓛^{-1}‖²)`.
- `Ω := Λ^{c₀}(1 + ‖𝓛‖ + ‖𝓛^{-1}‖)λ̄^{-1}`, with c₀ fixed large.
- "Ω^c" means CΩ^c, where C and c depend only on (𝒫, profile order, derivative order).

‖𝓛^{±1}‖ ≤ CΛ^d, because 𝓑's blocks are products of Y_ℓ, ψ-partial diagonals and OuterNonlin Jacobians (whose
n^{-r}-dense parts have operator norm ≤ CΛ^d), and 𝓑 is nilpotent of order ≤ N.

### 2. Reduction of degenerate inputs: (G-a), part 1

**Definition 2.1 (redundant MatMul).** Fix a matrix ℓ and an orientation, and list its MatMul inputs x_1, x_2, … in
program order. Index a is *redundant* if Z^{x_a} ∈ span{Z^{x_b} : b < a, b non-redundant} in L². Then
Z^{x_a} = Σ_b c_abZ^{x_b}, with unique deterministic c_ab, because the Gram of the earlier non-redundant inputs is
nonsingular by construction.

**Definition 2.2 (non-degenerate).** A frozen program is non-degenerate if no MatMul is redundant. Equivalently, every
K̊^X_ℓ and K̊^U_ℓ is nonsingular. Set λ̊ := min over all of these Grams of λ_min > 0.

**Reduced program 𝒫_red.** Replace each redundant MatMul y_a = Y_ℓx_a by the linear Nonlin ỹ_a := Σ_b c_abỹ_b. Do the
same for the transposed orientation.

**Lemma RED [proved].**

(a) 𝒫_red is a non-degenerate frozen program with at most as many instructions as 𝒫̊ and the **same number of vectors a**
(each redundant MatMul is replaced by one linear Nonlin; freezing removed only Avg scalars) [fix4 R2 m4]. Every vector
of 𝒫_red has the same ket as the corresponding vector of 𝒫̊.

(b) Assume G10 for every program with fewer instructions than 𝒫̊, under (H1)–(H3) with the same (ν_k). Then for M = W
and for M = G:
`‖V_{𝒫̊}(M) − V_{𝒫_red}(M)‖_F = Õ(1)`.

*Proof.*

(a) [fix a-M3] The ket calculus is linear in MatMul inputs, and representation-free. The proof has three steps.

*Ẑ part.* Ẑ^{W·} is a linear isometry on the input kets.

*Ż part.* Write Z^x = g(Ẑ^{Wᵀ·}, ξ), where Ẑ^{Wᵀ·} := (Ẑ^{Wᵀu})_{u∈𝒰} is the jointly Gaussian family of the
transposed MatMuls of W. Its covariance E[Z^uZ^{u′}] may be degenerate. It is independent of the other variables ξ [fix2 a-r1]:
the forward family (Ẑ^{Wx})_x of the same matrix (independent of Ẑ^{Wᵀ·} by TP's construction), the other matrices'
Ẑ's, and the initial vectors. Set Ż^{Wx} := Σ_{u∈𝒰}Z^uE[∂_{Ẑ^{Wᵀu}}g].

For every w ∈ 𝒰, Gaussian integration by parts (valid for degenerate Gaussian vectors: write Ẑ = AN with N standard and
apply Stein to N, conditionally on ξ) gives
`⟨Ż^{Wx}, Z^w⟩_{L²} = Σ_uE[Z^uZ^w]·E∂_ug = E[Ẑ^{Wᵀw}·Z^x]`.

The right-hand side depends only on the random variable Z^x, linearly. An element of span{Z^u : u ∈ 𝒰} is determined by
its inner products with all Z^w, w ∈ 𝒰. So Ż^{Wx} does not depend on the representation g, and it is linear in Z^x.
(The sentence "a zero ket has zero partials" in the first version was false: g = Ẑ₁ − Ẑ₂ with Ẑ₁ = Ẑ₂ a.s. vanishes, but
∂g/∂Ẑ₁ = 1. The characterisation above is what is needed.)

*Conclusion.* Z^{Yd} = 0 whenever Z^d = 0, and in particular Z^{y_a} = Σ_b c_abZ^{y_b}. Induction over instructions
then shows that every vector has the same ket in both programs.
- The Ẑ^{Yᵀu_a} removed from 𝒫_red equal Σ_b c_abẐ^{Yᵀu_b} a.s.
- By representation-independence, the Ż's of later MatMuls agree after substitution.
- Non-redundancy holds by construction.

(b) Let d_a := x_a − Σ_b c_abx_b, computed in 𝒫̊. The prefix 𝒫̊_{<a} (the instructions before y_a) has fewer
instructions and contains x_a and the x_b. [fix4 R1 R-1] Since |d_a| is a deterministic function of V_{<a}(M) alone,
fix any finite p ≥ 1 and apply the prefix G10 hypothesis at exponent p to get a (p-dependent) coupling of V_{<a}(M)
with iid ket rows V′ such that ‖‖V_{<a}(M) − V′‖_F‖_{L^p} = Õ(1). Because the d_a-combination of V′'s columns vanishes
a.s., |d_a| ≤ (1 + Σ_b|c_ab|)‖V_{<a}(M) − V′‖_F on that coupling, hence
`‖ |d_a| ‖_{L^p} ≤ (1 + Σ_b|c_ab|)‖‖V_{<a}(M) − V′‖_F‖_{L^p} = Õ(1)` for every finite p ≥ 1.
(No simultaneous coupling across p or across a is needed: the Hölder step below uses only the marginal L^p norms of
|d_a|, ‖M‖_op and Λ on the common probability space of M and x⁰.)

For M = G this is G1, so the hypothesis is only used for M = W.

Now compare the two runs instruction by instruction, writing E_x := |x^{𝒫̊} − x^{red}|.
- Kept MatMul: E_y ≤ ‖M‖E_x.
- Redundant MatMul: y_a − ỹ_a = Md_a + Σ_b c_ab(y_b − ỹ_b), so E_{y_a} ≤ ‖M‖|d_a| + ΣE.
- Nonlin and OuterNonlin: E_y ≤ C(1 + Λ + ΣE)^{d}ΣE_x. This is the computation of A Lemma 3(a): along the segment,
  sup-norms are ≤ Λ + ΣE, and the OuterNonlin cross terms cost n^{-1/2}·√n.

By induction, E ≤ Q(Λ + Σ_a‖M‖|d_a|)·Σ_a‖M‖|d_a| for a polynomial Q. Λ has moments Õ(1) (A Lemma 2), and Hölder
concludes. ∎

**Example 2.3 (why the reduction is needed; freezing alone does not suffice).**

[fix a-M4] Program: x¹ = x⁰; d_α := sin(x⁰_α)·n^{-1}Σ_β((x⁰_β)² − 1) (an OuterNonlin with r = 1 and
ψ(a, b) = sin(a)(b² − 1), so it is *not* frozen); x² := x⁰ + d; y₁ = Wx¹, y₂ = Wx².

- Z^d = sin(Z^{x⁰})·E[(Z^{x⁰})² − 1] = 0, so K̊^X is singular.
- At finite n, |d| = |sin x⁰|·|n^{-1}|x⁰|² − 1| ≍ √n·n^{-1/2} = 1, and d is not parallel to x⁰. Hence
  det K^X = n^{-2}(|x⁰|²|d|² − ⟨x⁰, d⟩²) ≍ n^{-1}, so λ_min(K^X) ≍ n^{-1} while K^X stays nonsingular. Γ₀ then has
  full rank and a tiny λ⁺: REF_F4a's numerics P7 give rank 24/24 with λ⁺ = 1.2e-5 at n = 12.
- The first version used d_α = x⁰_α·n^{-1}Σ_β((x⁰_β)² − 1). That d is parallel to x⁰, so it gives an *exact*
  finite-n rank loss (REF_F4a P6) rather than a near-singular Gram; it was the wrong example.
- Without reduction, ‖A‖ ≍ √n. F1's pull-back then loses √n per tangent slot, and the max-leverage route of F1 8.11
  fails (cf. C Lemma 3.1(d)'s example, max ℓ = 0.85).
- RED replaces y₂ by y₁ at cost ‖W‖|d| = Õ(1).

F1's example (x¹, x¹ + c y with c̊ = 0) is already removed by freezing.

**Non-degeneracy hypothesis: not needed.** Theorem T (§8) uses λ̊ > 0, and RED supplies it for every program. The
"perturbation reduction as η → 0" asked for is RED performed at the ket level: the kets are projected exactly, and the
finite-n remainder d_a = Õ(1) is controlled by the induction hypothesis. Nothing finite-n is added. A finite-n
perturbation x² + η g would not help: it changes the kets unless η → 0, and λ⁺ ≍ η² brings back the condition number.

### 3. Localisation: (G-a), part 2, replacing negative moments and (H_ψ′)

Fix a non-degenerate frozen program and δ′ ∈ (0, 1/8). Put k := max(⌈1/δ′⌉, ⌊log₄L⌋ + 1), so that 4^k > L
[fix a-minor]. Let χ₀ ∈ C^∞(ℝ, [0,1]) equal 1 on (−∞, 1] and 0 on [2, ∞).

**The cutoff.**
- `c_op(Y) := Σ_ℓ n^{-1}tr(Y_ℓY_ℓᵀ)^k`, threshold θ_op := (2C₁)^{2k}.
  C₁ := sup_n(E‖W̃‖_op + E‖G‖_op) + 2 < ∞ (Latała 2005, Thm 2; W̃ from F1 8.2).
- `c_∞(Y) := Σ_{x∈𝐱} n^{-1}Σ_α x_α(Y)^{2k}`, threshold θ_∞ := c̊_∞ + 1. Here c̊_∞ is the Avg limit of the augmented
  program with Nonlins x ↦ x^{2k} and an Avg.
- `κ(Y) := Σ_ℓ(‖K^X_ℓ − K̊^X_ℓ‖_F² + ‖K^U_ℓ − K̊^U_ℓ‖_F²)`, threshold η² with η := λ̊/4.
- `χ := χ₀(c_op/θ_op)·χ₀(c_∞/θ_∞)·χ₀(κ/η²)`.

χ is a C^∞ function of Y (given x⁰), built from scalar functionals of the program.

**Lemma LOC [proved].** Let M := n^{δ′}.

(i) *(deterministic)* On supp χ:
- ‖Y_ℓ‖_op ≤ 2C₁(2n)^{1/(2k)} ≤ CM;
- ‖x‖_∞ ≤ (2nθ_∞)^{1/(2k)} ≤ CM for every vector;
- λ_min(K^{X/U}_ℓ) ≥ λ̊/2.

Hence Λ ≤ CM, ‖𝓛^{±1}‖ ≤ CM^c, λ̄ ≥ cλ̊M^{-c} and Ω ≤ CM^{c₁}, with c₁ depending only on 𝒫. Also Γ̄ (§6) is invertible
on an open neighbourhood of supp χ.

(ii) *(probabilistic)* For every K: `sup_{s∈[0,1]} P(χ(Y_s) < 1) ≤ C_Kn^{-K}`, with W replaced by W̃ (F1 8.2).

(iii) *(derivatives)* For all i, j ≤ P, all e and every configuration in supp χ:
- |∂_e^jχ| ≤ CM^c;
- ‖D^i∂_e^jχ‖_{H^{⊗i}} ≤ CM^c.

All derivatives of χ are supported in supp χ.

*Proof.*

(i) tr(YYᵀ)^k ≤ 2nθ_op gives ‖Y‖^{2k} ≤ 2n(2C₁)^{2k}. Likewise Σ_αx_α^{2k} ≤ 2nθ_∞. Next, κ ≤ 2η² gives
‖K − K̊‖ ≤ √2λ̊/4, and Weyl's inequality gives λ_min ≥ λ̊/2. Then apply §1.3 for ‖𝓛^{±1}‖. Openness holds because λ̄
is continuous.

(ii) *Operator norm.* On {‖Y_{s,ℓ}‖ ≤ C₁ ∀ℓ} we have c_op ≤ LC₁^{2k} < (2C₁)^{2k} = θ_op (since 4^k > L), so
χ₀(c_op/θ_op) = 1. Also
‖Y_s‖ ≤ ‖W̃‖ + ‖G‖. Talagrand's inequality for the convex 1-Lipschitz map W̃ ↦ ‖W̃‖_op, with entries bounded by
n^{-1/2+δ₃} (Ledoux 2001, Cor. 4.10), and the Gaussian analogue give P(‖Y_s‖ > C₁) ≤ 2e^{-cn^{1−2δ₃}}, uniformly in s.

*c_∞ and κ.* These are Avg-scalars of an augmented frozen program: Nonlins x ↦ x^{2k} and x_a ⊙ x_b, then Avg. G2
along the path gives ‖c(Y_s) − c̊‖_{L^p} ≤ C_pn^{-1/2+δ}, uniformly in s ∈ [0,1].
- Y_s satisfies Setup 2.6.4 with ν′_k := (ν_k^{1/k} + γ_k^{1/k})^k.
- The limits c̊ do not depend on s, since only the variance enters.
- Uniformity is the diagonal argument of A Lemma 2: if the bound failed along (n_k, s_k), the sequence of entry laws
  "Y_{s_k} at width n_k" would violate G2.

Markov's inequality concludes.

(iii) *c_op* [fix4 R1 L-1]. Fix a matrix ℓ and put Y := Y_ℓ, f(Y) := n^{-1}tr((YYᵀ)^k). On supp χ, tr((YYᵀ)^k) ≤ 2nθ_op
and ‖Y‖_op^{2k} ≤ 2nθ_op. For i, j ≥ 0 with 1 ≤ m := i + j ≤ 2k (for m > 2k the derivative vanishes; for m = 0,
c_op ≤ 2θ_op), ∂_{f_1}⋯∂_{f_i}∂_e^jf(Y) vanishes unless e (when j ≥ 1) and f_1..f_i belong to matrix ℓ, and is a sum
of at most (2k)^m terms of the form T = n^{-1}tr(B_1M_1B_2M_2⋯B_mM_m), where {M_1..M_m} consists of j copies of E_e^#
and one copy of each E_{f_l}^# (E^# ∈ {E, Eᵀ}), and each B_r is a product of Y, Yᵀ of degree d_r ≥ 0 with Σ_{r=1}^md_r
= 2k − m. Writing M_r = e_{a_r}e_{b_r}ᵀ gives the exact product
`T = n^{-1}Π_{r=1}^m(B_r)_{b_{r−1},a_r}` (indices mod m, b_0 := b_m).
- *i = 0, j ≥ 1:* every index is fixed, so |T| ≤ n^{-1}Π_r‖B_r‖_op ≤ n^{-1}‖Y‖_op^{2k−j} ≤ n^{-1}(2nθ_op)^{1−j/(2k)}
  = n^{-j/(2k)}(2θ_op)^{1−j/(2k)} ≤ 2θ_op.
- *i ≥ 1, j ≥ 0:* the 2i free summation indices (row and column of each f_1..f_i) are partitioned into disjoint pairs
  across the m factors (B_r)_{b_{r−1},a_r} (even at m = 1, where b_0 = b_1 and a_1 are the two indices of f_1). Hence
  `Σ_{f_1..f_i}T² = n^{-2}Π_{r=1}^m S_r`, where:
  - if both (b_{r−1}, a_r) are free (s_2 such factors, with s_2 ≤ i): S_r = ‖B_r‖_F² ≤ n‖B_r‖_op² ≤ n‖Y‖_op^{2d_r}
    (at j = 0, i = 1, the sharper trace bound S_1 = tr((YYᵀ)^{2k−1}) ≤ ‖Y‖_op^{2k−2}tr((YYᵀ)^k) ≤ (2nθ_op)^{2−1/k}
    even saves a factor n);
  - if one or neither index is free: S_r ≤ ‖B_r‖_op² ≤ ‖Y‖_op^{2d_r} (squared row/column norm or entry square).
  Multiplying over r gives Σ_{f_1..f_i}T² ≤ n^{-2+s_2}‖Y‖_op^{2(2k−m)} ≤ n^{-2+s_2}(2nθ_op)^{2−m/k}
  = n^{s_2−m/k}(2θ_op)^{2−m/k}. Multiplying by σ_s^{2i} = (1 − s)^i n^{-i} yields
  `σ_s^{2i}Σ_{f_1..f_i}T² ≤ (1 − s)^i n^{(s_2−i)−m/k}(2θ_op)^{2−m/k} ≤ (1 − s)^i(2θ_op)²`,
  since s_2 ≤ i and m ≥ 1. Thus ‖D^i∂_e^jc_op‖_{H^{⊗i}} ≤ (1 − s)^{i/2}C(k, i, j, L)θ_op (M-exponent 0).

*c_∞ and κ: one bound for all (i, j)* [fix a-M9]. By the Ĝ-trick of §5.2,
`‖D^i∂_e^jc‖²_{H^{⊗i}} = (1−s)^iE_Ĝ(∇^{i+j}c[E_e^{⊗j}, Ĝ_1..Ĝ_i])²`.

For c = n^{-1}Σ_αx_α^{2k}, Faà di Bruno writes ∇^{i+j}c[E_e^{⊗j}, Ĝ_1..Ĝ_i] as a sum of terms
`T = n^{-1}Σ_α w_αΠ_{B∈π}t_{B,α}`, with w := x^{2k−m} and m := |π| ≤ min(2k, i + j).

Each t_B = ∇^{|B|}x[directions in B] is one of:
- deterministic, with |t_B| ≤ Ω^c (it contains an E_e and no Ĝ);
- (E), with E|t_B|² ≤ Ω^c (GF(b));
- (G), with ‖E t_Bt_Bᵀ‖ ≤ Ω^c (GF(a)).

The factors involve disjoint Ĝ-sets, hence are independent, so
`E T² = n^{-2}wᵀ(⊙_BM_B)w ≤ n^{-2}|w|²Π_B‖M_B‖_op ≤ n^{-2}|w|²Ω^c`.
Here M_B := E t_Bt_Bᵀ, with ‖M_B‖ ≤ Ω^c in all three cases (Schur's bound for the Hadamard product of PSD matrices).

The weight w is **never** bounded by Λ^{2k−m}, which on supp χ is n^{2kδ′} ≈ n². It is bounded by Hölder on
supp χ, using Σ_αx_α^{2k} ≤ 2nθ_∞ and ‖x‖_∞ ≤ (2nθ_∞)^{1/(2k)}:
- m ≤ k: |w|² = Σ_αx_α^{4k−2m} ≤ ‖x‖_∞^{2k−2m}Σ_αx_α^{2k} ≤ (2nθ_∞)^{2−m/k};
- m > k: |w|² ≤ n‖x‖_∞^{4k−2m} ≤ n(2nθ_∞)^{2−m/k}.

So n^{-2}|w|² ≤ C(1 + θ_∞)²n^{-m/k} if m ≤ k, and ≤ C(1 + θ_∞)²n^{1−m/k} if m > k; both are ≤ C(1 + θ_∞)².
Hence |∂_e^jc_∞| ≤ CΩ^c (i = 0, t_B deterministic)
and ‖D^i∂_e^jc_∞‖ ≤ (1 − s)^{i/2}CΩ^c, with Ω^c ≤ CM^c on supp χ.

For κ the same computation applies with w ∈ {x_b, 1-weights}, |w|² ≤ nM², giving n^{-2}|w|²Ω^c ≤ n^{-1}M^c and
‖D^i∂_e^jκ‖ ≤ (1 − s)^{i/2}Cn^{-1/2}M^c.

*χ.* Faà di Bruno. Every M^c above absorbs the powers of Λ (while θ_op, θ_∞, η and C_k are n-independent constants;
the M-exponent of χ-derivatives depends only on (𝒫, P), not on k). In particular, for i ≥ 1, ‖D^i∂_e^jχ‖ ≤
(1 − s)^{i/2}CM^c. ∎

**Lemma DISP (displaced points) [proved].** Let Y′ ∈ supp χ, and let Y differ from Y′ only in entry e, by
|t| ≤ n^{-1/2+δ₃}. Then:
- Λ(Y) ≤ Q(Λ(Y′) + 1) ≤ CM^c;
- |S(Y) − S(Y′)| ≤ |t|Q(Λ(Y′) + 1) ≤ Cn^{-1/2+δ₃}M^c;
- max_{m≤P}|∂_e^mS(Y′)| ≤ CM^c.

*Proof.* A Lemma 3(a) and A Lemma 4(i). Both are deterministic, for every configuration. ∎

This replaces the exponential-moment step of F1 8.4c. That step needs E exp(c n^{-2(δ₂−δ₃)}Θ_e²), and Θ_e is a
polynomial in (‖G‖, |x|, …) of degree > 2 for general programs, so the exponential moment is infinite.

### 4. The normal frame (G-c) [proved]

**Bilinear identities.** For a matrix ℓ, a ≤ k_ℓ and b ≤ m_ℓ:
`Q^ℓ_ab(S) := ⟨u^ℓ_b(S), y^ℓ_a⟩ − ⟨z^ℓ_b, x^ℓ_a(S)⟩`.
Here y_a and z_b are coordinate blocks of S, and x_a(S), u_b(S) are W-free maps. Q^ℓ_ab(S(Y)) = ⟨u_b, Yx_a⟩ − ⟨Yᵀu_b, x_a⟩ ≡ 0 for every Y.

The vector n^ℓ_ab ∈ ℝ^{n_S} has u^ℓ_b in the y^ℓ_a-block, −x^ℓ_a in the z^ℓ_b-block, and 0 elsewhere.

Put R := Σ_ℓk_ℓm_ℓ, N := [∇Q^ℓ_ab] ∈ ℝ^{n_S×R}, Ñ := N(NᵀN)^{-1/2} (orthonormal columns ν̃_r) and P_N := ÑÑᵀ.

**Lemma ℓ¹ (W-free maps) [proved].** Let G be a W-free map. There are C and d (depending on G and the profile order)
such that for j ≥ 1 and all vectors h_l:
- (B∞) `‖∇^jG[h_1..h_j]‖_∞ ≤ CΛ^dΠ_l‖h_l‖_∞`;
- (B2) `‖∇^jG[h_1..h_j]‖_2 ≤ CΛ^d|h_1|Π_{l≥2}‖h_l‖_∞`;
- (B1) `‖∇^jG[h_1..h_j]‖_1 ≤ CΛ^d|h_1||h_2|Π_{l≥3}‖h_l‖_∞` for j ≥ 2, and `‖∇G[h]‖_1 ≤ CΛ^d‖h‖_1`.
- (B1′) [fix4 R1 ℓ-1] `‖∇^jG[h_1..h_j]‖_1 ≤ CΛ^d‖h_1‖_1Π_{l≥2}‖h_l‖_∞` for every j ≥ 1.
- The transposed Jacobian maps sup to sup: `‖(∇G)ᵀw‖_∞ ≤ CΛ^d‖w‖_∞`.
- (B-HS) [fix2 R1] For a common vector y with ‖y‖_∞ ≤ Λ and j ≥ 1, the weighted tensor ∇^j⟨y, G⟩ and, for j ≥ 2, the
  slot tensor Σ_αe_α ⊗ ∇^{j−1}G_α satisfy `‖·‖²_HS ≤ CnΛ^d`. Here ‖·‖_HS is the Euclidean norm of all entries.
  Consequently `‖∇^jQ_r‖²_HS ≤ CnΛ^d` for every j ≥ 1. This holds because, by NF(d)'s decomposition, ∇^jQ_r is a sum of
  finitely many weighted tensors ⟨∇^ju_b, y_a⟩ and slot tensors (the h_{l,y_a} terms), plus the x/z analogues.
  [fix3 3] For j = 1, ∇Q_r also has the bare vectors u_b and x_a (from differentiating y_a and z_b); by (B∞),
  |u_b|² ≤ n‖u_b‖²_∞ ≤ nΛ^d.
- (B-HS′) [fix3 1] *One slot contracted with a fixed vector.* For every vector h:
  - `‖∇^kG[h, ·, …, ·]‖_HS ≤ CΛ^d|h|` and `‖∇^k⟨h, G⟩‖_HS ≤ CΛ^d|h|`, for G vector-valued and k ≥ 1;
  - `‖∇^j⟨y, G⟩[h, ·, …, ·]‖_HS ≤ CΛ^d|h|`, for ‖y‖_∞ ≤ Λ and j ≥ 2;
  - hence `‖∇^jQ_r[h, ·, …, ·]‖_HS ≤ CΛ^d|h|` for j ≥ 2.

  For j = 1 the weighted bound fails: ∇⟨y, G⟩ has size up to √nΛ^d. Contracting further slots with vectors h′
  multiplies the bound by |h′| (Cauchy–Schwarz).

*Proof.*
- **Nonlin.** Coordinatewise: (∇^jψ[h..])_α = ∂^jψ·Πh_{l,α}.
- **OuterNonlin.** Every term is n^{-r}Σ_βa_{αβ}Π_l(products of h's at α or at β-coordinates), with |a| ≤ CΛ^d. Each
  coordinate placed at a β costs n^{-1}‖·‖_1 ≤ n^{-1/2}|·|. Summing over α with the remaining weights gives (B2),
  (B1) and (B∞) exactly as in A Lemma 4's case list. [fix4 R1 ℓ-1] For (B1′), bound h_l (l ≥ 2) by ‖h_l‖_∞ and sum
  |h_{1,γ_1}| over (α, β) with weight n^{-r}: whether γ_1 = α or γ_1 = β_m, the sum equals ‖h_1‖_1.
- **Transpose.** The diagonal part is trivial, and the dense part has entries ≤ CΛ^d n^{-1}.
- **Compositions.** Faà di Bruno, inducting on depth. For (B1′), apply (B1′) to the outer map on the inner block
  containing h_1, (B1′) to that inner block, and (B∞) to the other blocks. For (B1), if h_1 and h_2 fall in one inner
  block, apply (B1′) to the outer map and (B1) to that inner block; if they fall in two different blocks, apply (B1) to
  the outer map and (B2) to each of those two blocks [fix4 R1 ℓ-1].
- **Instruction types** [fix3 3]. G and Q_r are functions of S; the W-free maps inside them are compositions of the
  following, and the counts below cover all of them:
  - Nonlin, including linear combinations, is r = 0;
  - OuterNonlin is r ≥ 1;
  - a MatMul output, and an input vector, is a coordinate block of S or of x⁰, i.e. a *selection*: its Jacobian has
    operator norm 1 and its higher derivatives vanish;
  - Avg was frozen into deterministic constants (B Lemma F), so it contributes no derivative.
- **(B-HS), one instruction** [fix2 R1]. Take u_α = n^{-r}Σ_βψ(x_α; x_{β_1}; …; x_{β_r}); r = 0 is Nonlin. An index
  tuple (γ_1..γ_j) of a derivative is assigned a *pattern*, recording which of the r + 1 positions (α, β_1..β_r) each
  γ_i occupies. Let d ≥ 1 be the number of distinct positions the pattern uses. There are ≤ (r + 1)^j patterns.
  - *Weighted shape* Σ_αy_α∇^ju_α. The unused positions are summed with weight n^{-r}, so an entry is
    ≤ ‖y‖_∞CΛ^dn^{-r}n^{r+1−d}. There are ≤ n^d tuples, so the pattern contributes ≤ CΛ^dn^{2−d} ≤ CΛ^dn to the HS².
  - *Slot shape*: HS² = Σ_α‖∇^{j−1}u_α‖²_HS. For fixed α, a pattern using d′ β-positions has entries ≤ CΛ^dn^{-d′} on
    ≤ n^{d′} tuples, so it contributes ≤ CΛ^dn^{-d′} ≤ CΛ^d. The sum over α is ≤ CΛ^dn.
  - Tuple arguments (components of several vectors) only multiply the pattern count by a constant.
- **(B-HS), compositions.** Faà di Bruno writes ∇^ju as a sum of terms T_out∘(A_{B_1} ⊗ … ⊗ A_{B_q}). Here T_out is the
  last instruction's tensor (weighted or slot shape) and A_B := ∇^{|B|}G_in.
  - Each term obeys ‖T_out∘(⊗_BA_B)‖_HS ≤ ‖T_out‖_HS·Π_B‖A_B‖_op, where ‖A_B‖_op is the operator norm of the
    *flattened* map (ℝ^{n_S})^{⊗|B|} → ℝ^n.
  - These flattened norms are ≤ CΛ^d:
    - for |B| = 1, this is (B2) with j = 1;
    - for |B| ≥ 2, a Nonlin factor is a diagonal selection with norm ≤ max|∂^{|B|}ψ|;
    - [fix4 R1 ℓ-2] for an OuterNonlin factor A_B = ∇^{|B|}u (|B| ≥ 2), split patterns into three types (d′ = number of
      distinct β-positions used; tuple arguments multiply the pattern count by a constant):
      - *own-only* (d′ = 0, only α used): diagonal selection with coefficient |ā_α| ≤ CΛ^d, so ‖A_pat‖_op ≤ CΛ^d;
      - *β-only* (α unused, d′ ≥ 1): each of the n rows has ≤ n^{d′} entries ≤ CΛ^dn^{-d′}, so
        ‖A_pat‖_op² ≤ ‖A_pat‖_F² ≤ CΛ^dn^{1−d′} ≤ CΛ^d;
      - *mixed* (both α and d′ ≥ 1 β-positions used): for each α, (A_pat[T])_α reads only the α-slice T^{(α)} (slots at
        position α fixed to α), which are disjoint across α; Cauchy–Schwarz over the n^{d′} β-tuples (coefficients
        ≤ CΛ^dn^{-d′}) gives |(A_pat[T])_α|² ≤ CΛ^dn^{-d′}‖T^{(α)}‖_F², and summing over α gives
        ‖A_pat[T]‖_2² ≤ CΛ^dn^{-d′}‖T‖_F² ≤ CΛ^d‖T‖_F² (its squared Frobenius norm is also ≤ CΛ^dn^{1−d′} ≤ CΛ^d);
    - compositions multiply.
- **(B-HS′), one instruction** [fix3 1]. Use the same patterns, with the slot γ_1 contracted against h, at position
  p_1. Bound a sum Σ_ph_pa_p by ‖a‖_∞‖h‖_1 ≤ √n‖a‖_∞|h|.
  - *Weighted shape, j ≥ 2.*
    - If p_1 is shared with another γ_i, an entry is ≤ CΛ^dn^{1−d}|h_{p_1}|. The squared sum over the n^d tuples is
      ≤ CΛ^dn^{2−2d}·n^{d−1}|h|² = CΛ^dn^{1−d}|h|².
    - If p_1 is used by γ_1 only, then d ≥ 2 (since j ≥ 2) and an entry is ≤ CΛ^dn^{-r}n^{r+1−d}√n|h|. There are
      n^{d−1} tuples, so the contribution is ≤ CΛ^dn^{2−d}|h|².
    - Both are ≤ CΛ^d|h|².
  - *Vector-valued G, ∇^ku[h, ·]* (the slot shape Σ_αe_α ⊗ ∇^ku_α[h, ·]). For fixed α, let d′ be the number of
    β-positions used.
    - p_1 = α: the contribution is ≤ h_α²CΛ^dn^{-d′}.
    - p_1 a shared β: it is ≤ CΛ^dn^{-2d′}n^{d′−1}|h|².
    - p_1 a lone β (d′ ≥ 1): it is ≤ CΛ^dn^{1−2d′}n^{d′−1}|h|².
    - Summing over α gives ≤ CΛ^d(|h|² + n^{-d′}|h|² + n^{1−d′}|h|²) ≤ CΛ^d|h|². For k = 1 this is (B2).
  - *⟨h, ∇^ku⟩* (h in the output slot), k ≥ 1.
    - If α is used by some γ: CΛ^dn^{2−2d}n^{d−1}|h|².
    - If α is unused: entries ≤ CΛ^dn^{1/2−d}|h| on n^d tuples, giving CΛ^dn^{1−d}|h|².
    - Both are ≤ CΛ^d|h|².
- **(B-HS′), compositions** [fix3 1]. Induct on depth. Write the term as T_out∘(A_{B_1} ⊗ …), with h in block B_1.
  - |B_1| = 1: g := ∇G_in[h] has |g| ≤ CΛ^d|h| by (B2). Then ‖T_out[g, ·]‖_HS ≤ CΛ^d|g| (one instruction), and the
    other blocks cost their flattened operator norms.
  - |B_1| ≥ 2: let T̂_out be T_out flattened as a map from slot 1 to all the remaining slots. The one-instruction bound
    says ‖T̂_out‖_op ≤ CΛ^d. Then ‖T_out∘(A_{B_1}[h, ·] ⊗ …)‖_HS ≤ ‖T̂_out‖_op‖A_{B_1}[h, ·]‖_HS·Π_{B≠B_1}‖A_B‖_op, and
    ‖A_{B_1}[h, ·]‖_HS ≤ CΛ^d|h| by induction.
  - Weighted terms with a single block (q = 1): ⟨y, ∇u_out[A]⟩ = ⟨∇u_outᵀy, A⟩, with ‖∇u_outᵀy‖_∞ ≤ CΛ^d by the
    transposed sup bound. So the weight moves inward. Since j ≥ 2, the recursion ends at an instruction with ≥ 2 slots.
  - ⟨h, ·⟩ in the output slot: the same with |∇u_outᵀh| ≤ CΛ^d|h|.
  - For Q_r: h in a y_a-slot of a slot tensor gives ∇^{j−1}⟨h, u_b⟩; h in a derivative slot gives ∇^{j−1}u_b[h, ·];
    the weighted terms ⟨∇^ju_b, y_a⟩ use the weighted bound. All are covered above. ∎

**Lemma NF [proved].** For every configuration with all X_ℓ and U_ℓ of full column rank (in particular on supp χ):

(a) **Gradient.** `𝓛ᵀ∇Q^ℓ_ab = n^ℓ_ab`, i.e. ∇Q^ℓ_ab = 𝓛^{-T}n^ℓ_ab.

(b) **Kernel.** ker Γ₀ = span{∇Q^ℓ_ab}, of dimension R; range Γ₀ = N^⊥; and λ⁺(Γ₀) ≥ λ̄.

(c) **Gram of the frame.** NᵀN ⪰ n·min_ℓ(λ_min K^X_ℓ + λ_min K^U_ℓ)/‖𝓛‖² ⪰ nΩ^{-c}. Also |N| ≤ √nΩ and
‖∇Q_r‖_∞ ≤ CΛ^d.

(d) **Hessians.** For j ≥ 2: `|∇^jQ_r[h_1..h_j]| ≤ CΛ^d|h_1||h_2|Π_{l≥3}‖h_l‖_∞`. In particular, ∇^jQ_r[h_1..h_{j−1}, ·]
has Euclidean norm ≤ CΛ^dΠ_l|h_l|.

(e) **Normal components of pure vectors** (pure vectors are defined in §5.1). If V = ∇^a_YS[F_1..F_a] with a ≥ 1 and
every F_l a matrix unit or a frame direction, then:
- ⟨∇Q_r, V⟩ = 0 if a = 1;
- |⟨∇Q_r, V⟩| ≤ Ω^c if a ≥ 2;
- hence `|ÑᵀV| ≤ n^{-1/2}Ω^c`.

(f) **ν-derived vectors.** For b ≥ 1, `‖∇^b_SÑ[h_1..h_b]‖ ≤ n^{-1/2}Ω^cΠ|h_l|`. Hence ∇^b_Y[Ñ(S(Y))] in matrix-unit or
frame directions has norm ≤ n^{-1/2}Ω^c. For a common vector w, the Malliavin derivative satisfies
‖⟨DÑ, w⟩‖_{H⊗ℝ^R} ≤ √(1−s)‖Γ₀‖^{1/2}n^{-1/2}Ω^c|w|.

*Proof.*

(a) Inject sources w ∈ ℝ^{n_S} into the MatMul outputs: S_w solves S = F(S) + w, so ∂S_w/∂w = 𝓛. Then
`Q_ab(S_w) = ⟨u_b(S_w), Yx_a(S_w) + w_{y_a}⟩ − ⟨Yᵀu_b(S_w) + w_{z_b}, x_a(S_w)⟩ = ⟨u_b(S_w), w_{y_a}⟩ − ⟨w_{z_b}, x_a(S_w)⟩`.
Differentiate at w = 0. The w-dependence of u_b and x_a multiplies w, which vanishes, so ∇Q_abᵀ𝓛 = n_abᵀ.

(b) First, range Γ₀ = 𝓛 range C. Next, ker C = ker J_dᵀ. Since J_dᵀ(A, B) = Σ_aα_ax_aᵀ + Σ_bu_bβ_bᵀ per matrix, we
have (A, B) ∈ ker iff AXᵀ = −UBᵀ. For X and U of full rank this forces A = UM and B = −XMᵀ with M ∈ ℝ^{m×k}. So
ker C_ℓ = span{n_ab} has dimension km, and ker Γ₀ = 𝓛^{-T}ker C = span ∇Q_ab by (a).

The nonzero eigenvalues of C_ℓ are those of n^{-1}J_dᵀJ_d: E ↦ (UUᵀ/n)E + E(XXᵀ/n). These are μ_i + μ′_j, so they are
≥ min(λ_min K^U, λ_min K^X). Ostrowski (Horn–Johnson Thm 4.5.9, applied to 𝓛C^{1/2}) gives λ⁺(Γ₀) ≥ λ⁺(C)/‖𝓛^{-1}‖².

(c) N = 𝓛^{-T}N₀ with N₀ = [n_ab], so NᵀN ⪰ N₀ᵀN₀/‖𝓛‖². We have ⟨n_ab, n_{a′b′}⟩ = δ_{aa′}⟨u_b, u_{b′}⟩ + δ_{bb′}⟨x_a, x_{a′}⟩.
So N₀ᵀN₀ = n(K^U ⊗ I_k + I_m ⊗ K^X) (a Kronecker sum) blockwise in ℓ, with λ_min = n(λ_min K^U + λ_min K^X).

The sup bound uses the formula ∇Q = (∇u_b)ᵀy_a ⊕ u_b|_{y_a} − (∇x_a)ᵀz_b ⊕ −x_a|_{z_b} directly in S, together with the
transposed-Jacobian bound of Lemma ℓ¹. (Going through 𝓛^{-T}, which contains Yᵀ, would lose the sup bound.)

(d) ∇^jQ consists of terms ⟨∇^ju_b[h..], y_a⟩ (bounded by ‖y_a‖_∞‖∇^ju_b[h..]‖_1, then (B1)) and bare terms
⟨∇^{j−1}u_b[h_{−l}], h_{l,y_a}⟩ (1 ≤ l ≤ j), plus the symmetric x/z terms. [fix4 R1 N-1] For l ∈ {1, 2}, Cauchy–Schwarz
and (B2) (putting the other of {h_1, h_2} in the ℓ² slot) give CΛ^d|h_1||h_2|Π_{r≥3}‖h_r‖_∞. For l ≥ 3 (so j − 1 ≥ 2),
ℓ¹/ℓ^∞ Hölder gives ‖∇^{j−1}u_b[h_{−l}]‖_1‖h_{l,y_a}‖_∞, and (B1) at order j − 1 ≥ 2 (with h_1, h_2 in the two ℓ² slots)
gives the same bound.

(e) Apply ∇_Y^a in the directions F_1..F_a to Q(S(Y)) ≡ 0 (Faà di Bruno):
`⟨∇Q, V⟩ = −Σ_{π, |π|≥2}∇^{|π|}Q[(∇^{|B|}S[F_B])_{B∈π}]`.
Every h_B = ∇^{|B|}S[F_B] satisfies |h_B| ≤ Ω^c (Lemma PV(i) below; this is direction-only when B ∌ 1). Then apply (d).

For a = 1 the sum is empty. Finally |ÑᵀV| ≤ ‖(NᵀN)^{-1/2}‖√R max_r|⟨∇Q_r, V⟩| ≤ n^{-1/2}Ω^c.

(f) We have ∇^jN[h..] = ∇^{j+1}Q[h.., ·], bounded by (d) (‖∇^jN[h_1..h_j]‖ ≤ CΛ^dΠ|h_l| for j ≥ 1). For
g(G) := G^{-1/2} on G ⪰ g_0I with g_0 := nΩ^{-c} (by (c)), G^{-1/2} = π^{-1}∫_0^∞t^{-1/2}(G + tI)^{-1}dt gives
‖d^qg(G)‖ ≤ C_qg_0^{-1/2−q} ≤ C_qn^{-1/2−q}Ω^c for all q ≥ 0. Also ‖∇^i(NᵀN)[h_1..h_i]‖ ≤ C√nΩ^cΠ|h_l| for all i ≥ 1,
since every Leibniz term of ∇^i(NᵀN) has at most one undifferentiated N (norm ≤ √nΩ) and at least one differentiated
∇^{≥1}N.

[fix4 R1 N-2] By Faà di Bruno, for every b ≥ 1 each partition π of [b] with q = |π| ∈ {1..b} blocks contributes
‖d^qg(NᵀN)‖Π_{B∈π}‖∇^{|B|}(NᵀN)[h_B]‖ ≤ C n^{-1/2−q}Ω^c·(√nΩ^c)^qΠ|h_l| = C n^{-1/2−q/2}Ω^cΠ|h_l| ≤ C n^{-1}Ω^cΠ|h_l|
(attained at q = 1). Hence ‖∇^b((NᵀN)^{-1/2})[h_1..h_b]‖ ≤ n^{-1}Ω^cΠ|h_l| for all b ≥ 1 (and ‖(NᵀN)^{-1/2}‖ ≤
n^{-1/2}Ω^c for b = 0). Leibniz on Ñ = N(NᵀN)^{-1/2} then gives, for every b ≥ 1:
‖∇^bÑ[h_1..h_b]‖ ≤ ‖N‖·n^{-1}Ω^cΠ|h_l| + Σ_{a≥1}(CΛ^d)(n^{-1/2}Ω^c)Π|h_l| ≤ n^{-1/2}Ω^cΠ|h_l|.
For the Malliavin derivative, D_fÑ = ∇Ñ[σ_s∂_fS]. Hence Σ_f|⟨∇Ñ[σ_s∂_fS], w⟩|² ≤ σ_s²‖J‖²‖∇Ñ‖²_op|w|². Only the
operator norm of ∇Ñ enters, because w is a single vector. ∎

**[num] f4/chk.py.** Program: y₁ = Yx, h₁ = tanh y₁, z₁ = Yᵀh₁, h₂ = tanh z₁ + x, y₂ = Yh₂, h₃ = sin(y₂)h₁, z₂ = Yᵀh₃.
This is a chain in both orientations and not row-local; k = m = 2, R = 4.

| n | |𝓛ᵀ∇Q − n_ab|_max | rank Γ₀ (expected 4n − 4) | |Γ₀∇Q|/|∇Q| | λ⁺(Γ₀) | Ostrowski bound | max|Ñᵀ∂_e∂_fS|·√n |
|---|---|---|---|---|---|---|
| 20 | 2.5e-9 | 76/80 | 1.4e-9 | 0.035 | 0.013 | 0.85 |
| 40 | 5.6e-9 | 156/160 | 2.9e-9 | 0.045 | 0.022 | 0.25 |
| 80 | 1.6e-8 | 316/320 | 8.2e-9 | 0.040 | 0.014 | 0.25 |

### 5. Frame bounds for non-row-local programs: (G-b) [proved]

#### 5.1 The frame-family calculus

**Definition (frame family).** Fix a configuration Y and write Ω for Ω(Y). A family (v_e)_{e∈𝓔} of vectors (in ℝ^n
or ℝ^{n_S}) is in 𝔉 = 𝔉(Ω^c) if:
- (i) per entry: `max_e|v_e| ≤ Ω^c`;
- (ii) column: `max_α Σ_e v_{e,α}² ≤ nΩ^c`;
- (iii) frame: `|Σ_eξ_ev_e| ≤ √nΩ^c|ξ|` for all ξ ∈ ℝ^𝓔. Equivalently, the Bessel constant
  sup_{|g|≤1}Σ_e⟨g, v_e⟩² is ≤ nΩ^c.

A *common* vector c is e-independent. It is *bounded* if ‖c‖_∞ ≤ Ω^c, and then |c| ≤ √nΩ^c. A scalar family (s_e)
is *admissible for c* if max_e|s_e||c| ≤ Ω^c, ‖c‖_∞²Σ_es_e² ≤ nΩ^c and |c|²Σ_es_e² ≤ nΩ^c.

**Frame directions.** These are e-indexed random matrices (one n×n matrix per ℓ) of the form
`F^{(e)} = n^{-1}Σ_{r≤r₀}a_{r,e}b_{r,e}ᵀ`.
For each r, each of a_r and b_r is either a bounded common vector or a family in 𝔉, **and at least one of a_r, b_r is
a family in 𝔉** [fix a-M5 = b-M1].

*Why the requirement holds for every direction that occurs (induction on creation order)* [fix5 R6 NF-ind]. At depth 0, the initial slots
from F1 3.4 are ∂_e^mS, which use only E_e (no frame directions) and lie in 𝔉 by PV(i) (rules 1, 2, 7 only). Inducting
on depth d: if v_e ∈ 𝔉 has depth ≤ d (pure of depth ≤ d, or ν-derived via TC rule 8), then
σ_sAv_e = n^{-1}Σ_ap_{a,e}x_aᵀ + n^{-1}Σ_bu_bq_{b,e}ᵀ with (p_e, q_e) = 𝓛ᵀΓ̄^{-1}v_e is *linear in v_e*, so every
rank-one term carries a factor linear in v_e (in 𝔉 by rule 1), making σ_sAv_e a frame direction of depth d + 1. Every
Y-derivative of it along E_e or a frame direction of depth ≤ d (Lemma PB(c)) is again a frame direction (using PV(ii) and
TC rules 1, 2, 3, 3ᵀ, 7, 7ᵀ, 8 at depth ≤ d), and PV(i)–(ii) then places the resulting depth-(d + 1) pure and
direction-only families in 𝔉. An IBP step also differentiates the older directions (depth ≤ d) along the newest one
(depth d + 1); Lemma PB(c) covers Y-derivatives along any frame direction, of any depth, so these are again frame
directions by the same rules. Inducting on creation order (each new direction is created from, and differentiated
along, directions created before it or itself), the requirement is preserved at every IBP step.

*Consequence.* ‖F^{(e)}‖_op ≤ n^{-1}·max|a||b| ≤ n^{-1}·Ω^c·√nΩ^c = n^{-1/2}Ω^c. Without the requirement (two common
factors) ‖F‖_op ≍ 1 and |∇S[F]| ≍ √n, and rule 3, PV(ii), GF(b) and NF(e) would all fail.

The non-e-indexed matrix F_v = n^{-1}Jᵀv of PB(d) is used only through ‖F_v‖_op ≤ ‖F_v‖_F ≤ n^{-1/2}‖Γ₀‖^{1/2}|v|,
which is all GF(b) needs.

**Lemma TC (closure) [proved].** 𝔉 is closed under the following operations, with c changing by a constant depending
only on the operation:
1. **Common operators.** v_e ↦ Mv_e for common M with ‖M‖_op ≤ Ω^c. (ii) follows from
   Σ_e⟨M_{α·}, v_e⟩² ≤ |M_{α·}|²·Bessel ≤ Ω^c·nΩ^c.
2. **Matrix unit.** v_e ↦ E_ew_e = e_i(w_e)_j for e = (ℓ, i, j), whenever max_e‖w_e‖_∞ ≤ Ω^c, and likewise E_eᵀ.
   Here (ii) is Σ_j(w_{(α,j)})_j² ≤ nΩ^c, and (iii) is |Σ_iΣ_jξ_{ij}(w_{ij})_je_i| ≤ √n max‖w‖_∞|ξ|.
3. **Frame direction.** v_e ↦ F^{(e)}w_e, whenever w is common with |w| ≤ √nΩ^c, or w ∈ 𝔉 [fix b-rule3: a family
   with only |w_e| ≤ √nΩ^c is not enough]. The term n^{-1}a_{r,e}⟨b_{r,e}, w_e⟩:
   - if a_r ∈ 𝔉, it is a scalar ≤ n^{-1}|b||w| ≤ Ω^c times an 𝔉-family, so rule 4 applies;
   - if a_r = c is common, the scalar s_e = n^{-1}⟨b_{r,e}, w_e⟩ is admissible for c: |s_e| ≤ n^{-1/2}Ω^c, and
     Σ_es_e² ≤ n^{-2}|w|²·Bessel(b) ≤ Ω^c for common w. If b is common and w ∈ 𝔉, exchange the roles of b and w.
     When both b and w are families, |s_e| ≤ n^{-1}Ω^c and Σ_es_e² ≤ Ln²·n^{-2}Ω^c. Rule 5 applies.
   - a_r and b_r both common is excluded by the definition. In that case s_e ≡ s would be constant with Σ_es² ≍ n².
   The transposed direction F^{(e)ᵀ} = n^{-1}Σb_{r,e}a_{r,e}ᵀ has the same form, so rule 3 also covers F^{(e)ᵀ}w_e
   (rule 3ᵀ).
4. **Scalars on families.** v_e ↦ s_ev_e with |s_e| ≤ Ω^c, since (iii) holds with coefficients ξ ⊙ s.
5. **Scalars on common vectors.** (s_ec)_e ∈ 𝔉 when s is admissible for c. (iii) is |c||Σξ_es_e| ≤ |c|(Σs_e²)^{1/2}|ξ|.
6. **Hadamard products.** v_e ⊙ w_e with v, w ∈ 𝔉; also v_e ⊙ c with c a bounded common vector. (i) uses ‖w_e‖_∞. (ii)
   uses max_e‖w_e‖_∞² × column(v). For (iii), apply Cauchy–Schwarz over e:
   `|Σ_eξ_ev_{e,α}w_{e,α}|² ≤ (Σ_eξ_e²v_{e,α}²)(Σ_ew_{e,α}²)`.
   Sum over α, using column(w) ≤ nΩ^c and Σ_α Σ_eξ_e²v_{e,α}² ≤ Ω^c|ξ|².
7. **W-free derivatives.** v_e ↦ ∇^jG[h^1_e, …, h^j_e] (G W-free, each h^l a family in 𝔉 or a bounded common vector,
   at least one a family). The case list is A Lemma 4's OuterNonlin list, with blocks replaced by the h^l.
   - Nonlin, and OuterNonlin terms whose families sit at (α, β) or at a single β-slot, reduce to rules 1 and 6, using
     the common operators M_{αγ} = n^{-r}Σ_{β:β_l=γ}a_{αβ} with ‖M‖ ≤ ‖M‖_F ≤ CΛ^d.
   - [fix b-rule7] Two families in **different** β-slots (r ≥ 2) give a bilinear form
     n^{-2}Σ_{β₁β₂}a_{αβ₁β₂}h¹_{e,β₁}h²_{e,β₂}, not a Hadamard product. Use A Lemma 4's (iii) step, the ℓ¹
     Cauchy–Schwarz over e: per α,
     `|Σ_eξ_e·| ≤ CΛ^dn^{-2}Σ_{β₁β₂}(Σ_eξ_e²(h¹_{e,β₁})²)^{1/2}(Σ_e(h²_{e,β₂})²)^{1/2}`
     `≤ CΛ^dn^{-2}·√n(Σ_eξ_e²|h¹_e|²)^{1/2}·n(nΩ^c)^{1/2} ≤ Ω^c|ξ|`.
     Hence the bound is ≤ √nΩ^c|ξ| in ℓ² over α. (i) and (ii) are the same with ξ = δ_e and with a single coordinate.
     More slots are the same with sup bounds on the extra factors.
7ᵀ. **Transposed W-free derivatives** [fix b-M2]. If the h^l and w are families in 𝔉 or bounded common vectors, with at
   least one a family, then ((∇^jG[h¹_e, …, h^{j−1}_e, ·])ᵀw_e)_e ∈ 𝔉, and ((∇G)ᵀw_e)_e ∈ 𝔉.
   *Proof.* The same case list. In coordinates, the transpose of an OuterNonlin term is again a sum of Hadamard products
   and common operators n^{-r}Σa of norm ≤ CΛ^d. For r = 1:
   `(∇²G[h, ·]ᵀw)_γ = w_γh_γ·n^{-1}Σ_βψ₁₁(γ, β) + n^{-1}Σ_αw_αh_αψ₁₂(α, γ) + w_γ(Ψ₁₂h)_γ + h_γ(Ψ₂₂ᵀw)_γ`,
   with Ψ_{ij} the n^{-1}-dense kernel matrices (operator norm ≤ CΛ^d). Each term is covered by rules 1 and 6.
   [fix2 b-r1] For r ≥ 2, take the free slot and a family in different β-slots. The transpose is again a bilinear form
   in the remaining β-slots, and rule 7's ℓ¹ step (A Lemma 4) bounds it, not rules 1 and 6 alone. ∎
8. **Small families** [fix b-m2]. Any family with max_e|v_e| ≤ n^{-1/2}Ω^c is in 𝔉:
   - (iii): |Σ_eξ_ev_e| ≤ Σ_e|ξ_e||v_e| ≤ √(Ln²)|ξ|·n^{-1/2}Ω^c;
   - (ii): Σ_ev_{e,α}² ≤ Ln²·n^{-1}Ω^c.
   In particular, ν-derived families (W_e = ∇ν̃_r[P_TV_e] and its derivatives, |W_e| ≤ n^{-1/2}Ω^c by NF(f)) and all
   P_N-derivative terms (NF(f)) are in 𝔉. So σ_sAW_e is a frame direction. ∎

**Pure vectors.** V = ∇_Y^aS[F_1, …, F_a], where F_1 = E_e and each F_l (l ≥ 2) is E_e or a frame direction F^{(e)}.
The e-family (V_e)_e is a *pure family*. ∂_e^mS = ∇^mS[E_e^{⊗m}] is pure.

**Lemma PV [proved].** For every pure family, and every configuration:

(i) (V_e) ∈ 𝔉. In particular, F1 8.5′(ii) |V_e| ≤ Ω^c and F1 8.5′(iii) sup_{|g|≤1}Σ_e⟨g, V_e⟩² ≤ nΩ^c both hold.

(ii) Direction-only tangents (no E_e) of common vectors, ∇^bx[F^{(e)}_1, …], are in 𝔉 and have sup norms ≤ Ω^c.

(iii) F1 8.8's (F2), ‖Σ_eV_e ⊗ V_e‖_HS ≤ n^{3/2}Ω^c, holds.

*Proof.* Tangent recursion over instructions. Write x^B := ∇^{|B|}x[F_B] for B ⊂ [a]. Then:
- MatMul: `y^B = Yx^B + Σ_{l∈B}F_lx^{B∖l}`, and the transpose is analogous;
- Nonlin and OuterNonlin: Faà di Bruno.

Induct on B (and on instructions) for the claims "x^B ∈ 𝔉 with sup norms ≤ Ω^c" when B ≠ ∅. The step Yx^B is rule 1.
The steps E_ex^{B∖1} and F^{(e)}x^{B∖l} are rules 2 and 3; their sup inputs come from the induction, or are ≤ Λ when
B∖l = ∅. Nonlin and OuterNonlin are rule 7. Then (iii) follows from ‖M‖_HS ≤ √n_S‖M‖_op. ∎

**[num] f4/chk2.py** (same program): ‖(∂_e²S)_e‖²_op/n = 119, 76, 67 at n = 20, 40, 60. This is bounded, consistent
with (iii) of the frame definition.

#### 5.2 Gaussian tangents

Let Ĝ_1, Ĝ_2, … be independent tuples (one n×n matrix per ℓ) with iid N(0, 1/n) entries, independent of everything,
and write E_Ĝ for expectation over them. The Ĝ-trick is

`Σ_{f_1..f_c}A[E_{f_1}, …]B[E_{f_1}, …] = n^cE_Ĝ A[Ĝ_1..Ĝ_c]B[Ĝ_1..Ĝ_c]`

for multilinear A and B. Hence for any smooth vector functional V,
`‖D^cV‖²_HS = σ_s^{2c}n^cE_Ĝ|∇^cV[Ĝ_1..Ĝ_c]|² = (1−s)^cE_Ĝ|∇^cV[Ĝ_1..Ĝ_c]|²`.

A *mixed tangent* is ∇^b_Y(·)[directions], where the directions are drawn from {E_e} ∪ {frame directions} ∪
{Ĝ_1..Ĝ_c}, and each Ĝ_l occurs at most once. It is of class:
- **(G)** if it contains Ĝ's only;
- **(E)** if it contains at least one E_e or frame direction.

**Lemma GF [proved].** For every configuration Y (deterministically):

(a) **(G)-tangents u of program vectors and W-free maps G(S)** (in particular ψ-partials evaluated along the program)
[fix4 R1 G-2] satisfy `‖E_Ĝ[uuᵀ]‖_op ≤ Ω^c`. Hence max_αE u_α² ≤ Ω^c and E|u|² ≤ nΩ^c.

(b) **(E)-tangents u** (vectors of S, of the program, or of W-free maps G(S), in frame or matrix-unit directions plus
Ĝ's) [fix4 R1 G-2] satisfy `E_Ĝ|u|² ≤ Ω^c`.

(c) **ℓ¹-forms** [fix b-M4: hypothesis added; fix3 1: j ≥ 2]. Let T = ∇^jQ_r or ⟨∇^jG[·], w⟩ with j ≥ 2 (w bounded
common, G W-free),
evaluated on arguments that are independent (G)- or (E)-tangents (each Ĝ_l in one argument only) or deterministic.
Assume **at least one argument is deterministic or (E)**. Then
`E_Ĝ T[h_1..h_j]² ≤ Ω^cΠ_{h deterministic or (E)}(E|h|²)`.
That is, (G)-arguments cost Ω^c, not their Euclidean size √n. The vector form ∇^jQ_r[h_1..h_{j−1}, ·] satisfies
E|·|² ≤ Ω^cΠ(E|h|²) if at least one of h_1..h_{j−1} is deterministic or (E).

(c′) **All arguments (G): the bound fails, and the correct scale is √n.**
- *Counterexample.* For z = WᵀWx, Q = |y|² − ⟨z, x⟩ and ∇²Q[u₁, u₂] = 2⟨Ĝ₁x, Ĝ₂x⟩, with variance 4|x|⁴/n ≍ n.
- [fix2 R1] *The first version's proof is replaced.* It conditioned on all but one argument and used "|c| ≤ √nΩ^c in
  L²". That works only for j ≤ 2: for j ≥ 3, NF(d) bounds the coefficient only by n^{(j−2)/2}.
- **Lemma HS-cov [proved].** Let h_1..h_m be (G)-tangents of S with disjoint Ĝ-sets, so they are independent given Y,
  with ‖E h_lh_lᵀ‖ ≤ Ω^c by (a). Let T be an (m+1)-tensor that is a function of S (so it does not depend on the Ĝ's).
  Then `E|T[h_1..h_m, ·]|² ≤ Π_l‖E h_lh_lᵀ‖·‖T‖²_HS`.
  *Proof.* Fix h_2..h_m and put M := T[·, h_2..h_m, ·]. Then E_{h_1}|Mh_1|² = tr(M E[h_1h_1ᵀ]Mᵀ) ≤ ‖E h_1h_1ᵀ‖‖M‖²_HS.
  Next, ‖M‖²_HS = |T′[h_2..h_m, ·]|², where T′ merges the first and last slots of T into one output slot, and
  ‖T′‖_HS = ‖T‖_HS. Iterate over h_2, …, h_m. Only independence is used. ∎
- *(c′) at every order.* HS-cov with (B-HS) of Lemma ℓ¹ gives, for every j ≥ 1 and all-(G) arguments with disjoint
  Ĝ-sets:
  `E|∇^jQ_r[h_1..h_{j−1}, ·]|² ≤ CnΩ^c` and `E(∇^jQ_r[h_1..h_j])² ≤ CnΩ^c`.
  The scalar form is HS-cov with a one-dimensional output slot.
- **Consequence for Ñ [proved]** [fix2 R1]. For 1 ≤ i ≤ 2P + 2, at every configuration where N has full rank (in
  particular on supp χ and on U_1) [fix5 R6 scope],
  `E_Ĝ‖∇^i(Ñ∘S)[Ĝ_1..Ĝ_i]‖² ≤ C_iΩ^c`,
  the O(1) scale. C_i depends on i, 𝒫 and the profile up to order i + 1 ≤ K₀.
  *Proof.*
  - Faà di Bruno over S: ∇^i(Ñ∘S)[Ĝ..] = Σ_π∇^{|π|}Ñ[h_{B_1}, …], with h_B := ∇^{|B|}S[Ĝ_B]. These are (G)-tangents with
    disjoint Ĝ-sets and ‖E h_Bh_Bᵀ‖ ≤ Ω^c, by (a).
  - Write Ñ = N·g(NᵀN) with g(G) := G^{-1/2}. On supp χ, NᵀN ⪰ nΩ^{-c} (NF), so ‖g^{(q)}(NᵀN)‖ ≤ C(nΩ^{-c})^{-1/2−q}.
  - Each factor ∇^aN[h_A] has L² size ≤ √nΩ^c: by (c′) for a ≥ 1 (its columns are ∇^{a+1}Q_r[h_A, ·]), and by
    |N| ≤ √(Rn)Λ^d for a = 0.
  - ∇^b(NᵀN)[h_B] is a sum of products of two such factors with disjoint arguments, hence O(nΩ^c) in L².
  - So every term of ∇^l(g∘NᵀN) is O(n^{-1/2−q}·n^q) = O(n^{-1/2}Ω^c), and every term of ∇^iÑ is
    O(√n·n^{-1/2}Ω^c) = O(Ω^c).
  - The factors of one term have disjoint Ĝ-sets, so they are independent given Y, and their L² norms multiply
    (E‖XY‖² ≤ E‖X‖²E‖Y‖²). No hypercontractivity is needed. ∎
  - *Range of i.* The Malliavin order used is ≤ P: D^iA in PB(d), and D^c in Cor 5.3(i) and (iii). With the mixed
    directions, the total argument count of ∇^kÑ is ≤ 2P + 1, at ψ-order ≤ 2P + 2 ≤ K₀. So i ≤ 2P + 2 covers both
    counts.
  - With at least one deterministic or (E) argument among the arguments, the scale is n^{-1/2}Ω^c, as in NF(f) and (c):
    in Leibniz on ∇^i(N·g(NᵀN)), if the non-(G) argument sits in ∇^aN (a ≥ 1), GF(c) gives O(Ω^c) instead of O(√nΩ^c),
    times O(n^{-1/2}Ω^c) from g; if it sits in a block B_0 of ∇^l(g∘NᵀN) (with q ≥ 1 blocks), one of B_0's two N-factors
    contains it and is O(Ω^c) by GF(c) while the other is O(√nΩ^c), making that block O(√nΩ^c) instead of O(nΩ^c), so
    the product is √n·n^{-1/2−q}·√n·n^{q−1} = n^{-1/2}Ω^c.
  - [num] REF_F4a's dn.py (y = Yx, z = Yᵀtanh y) and REF_F4b's chk3.py and chk4.py (an OuterNonlin Y,Yᵀ,Y,Yᵀ chain)
    find ‖D^iP_N[Ĝ..]‖ flat in n for i = 1, 2, 3, and O(n^{-1/2}) with one matrix-unit direction.

*Uses checked* [fix b-M4; fix3 1: bounds re-checked against the new proof]:
- Corollary 5.3(iii): every Faà di Bruno term is a vector form ∇^jQ_r[h_0, g.., ·] with j ≥ 2 and h_0 the block of
  index 1 (E_e), deterministic or (E) with E|h_0|² ≤ Ω^c. The term is ≤ Ω^c in L², as 5.3(iii) needs.
- 5.3(iv) and the derivatives of ν-derived vectors: b ≥ 1 deterministic directions h_0 with |h_0| ≤ Ω^c, and j ≥ 2.
  Each term is ≤ Ω^c in L², times n^{-1/2} from ‖(NᵀN)^{-1/2}‖, as stated there.
- GF(d)'s (∇J[Ĝ])ᵀ bullet: w_Ĝ ∋ ⟨Yᵀp, ∇²x_a[S^Ĝ, ·]⟩, the output-slot form of (B-HS′) with h = Yᵀp, under HS-cov.
  This gives E|w_Ĝ|² ≤ Ω^c|Yᵀp|² ≤ Ω^c|p|², as used.
- LOC(iii): no use of (c) (§3 uses the w-weighted second moments directly).
- The all-(G) case (c′) enters only through D^iP_N, inside D^iΓ̄^{-1} in PB(d) and GF(d). There the O(1) scale of
  E‖∇^iÑ[u..]‖² is exactly what is needed (it plays the role of ‖∇Ñ‖_op·‖J‖σ_s = O(1)).

(d) **Tame operators.** Let 𝔐 be the set of finite expressions in:
- the generators Y_ℓ, Y_ℓᵀ, diag(∇-of-W-free maps), OuterNonlin Jacobians and their transposes;
- n^{-1}abᵀ with bounded common a and b (C ∈ 𝔐: its blocks are K_{aa′}I and n^{-1}u_bx_aᵀ);
- [fix b-M5] P_N = ÑÑᵀ (equivalently Ñ), with its Ĝ-derivatives of every order i ≤ 2P + 2 bounded at the O(1) scale by
  (c′)'s consequence for Ñ [fix2 R1];
- [fix b-M5] the maps v ↦ (∇J[E])ᵀv and v ↦ ∇J[E]·F, given explicitly by the identity (∗) below;
- inverses of such expressions with σ_min ≥ Ω^{-c} (i.e. ‖M^{-1}‖_op ≤ Ω^c) [fix4 R1 G-3]: 𝓛, Γ̄^{-1}, (NᵀN)^{-1/2}.

**Identity (∗)** [fix b-M5]. Differentiating S = F(S, Y) twice, with S^E := ∇S[E] = 𝓛J_dE, x′_a := ∇_Sx_a,
x″_a := ∇²_Sx_a and (p, q) := 𝓛ᵀv:
`⟨v, ∇²S[E, F]⟩ = Σ_a[⟨p_a, Ex′_a[S^F]⟩ + ⟨p_a, Fx′_a[S^E]⟩ + ⟨Yᵀp_a, x″_a[S^E, S^F]⟩]`
`              + Σ_b[⟨q_b, Eᵀu′_b[S^F]⟩ + ⟨q_b, Fᵀu′_b[S^E]⟩ + ⟨Yq_b, u″_b[S^E, S^F]⟩]`.

Hence, as a matrix in the F-slot,
`(∇J[E])ᵀv = Σ_ap_a(x′_a[S^E])ᵀ + Σ_bu′_b[S^E]q_bᵀ + J_dᵀ𝓛ᵀw_E`, with
`w_E := Σ_a[(x′_a)ᵀEᵀp_a + x″_a[S^E, ·]ᵀYᵀp_a] + Σ_b[(u′_b)ᵀEq_b + u″_b[S^E, ·]ᵀYq_b]`.

*Proof of (∗).* S^{EF} = 𝓑S^{EF} + r with r_{y_a} = Ex′_a[S^F] + Fx′_a[S^E] + Yx″_a[S^E, S^F] (and the analogue for
z_b). So ⟨v, S^{EF}⟩ = ⟨𝓛ᵀv, r⟩. The F-linear terms give the matrix by ⟨w, S^F⟩ = ⟨w, 𝓛J_dF⟩ = ⟨J_dᵀ𝓛ᵀw, F⟩. ∎

For M ∈ 𝔐 and v independent of the Ĝ's: `E_Ĝ|∇^cM[Ĝ_1..Ĝ_c]v|² ≤ Ω^c|v|²`. The same holds with some directions E_e
or frame directions included.

*Proof.*

(a) Induct over instructions and over the subset B of Ĝ's, as in Lemma PV.

*MatMul.* `y^B = Yx^B + Σ_{l∈B}Ĝ_lx^{B∖l}`. The vector x^{B∖l} does not involve Ĝ_l, so
E[Ĝ_lw(Ĝ_lw)ᵀ] = n^{-1}E|w|²·I ≤ n^{-1}·n‖Eww^T‖ ≤ Ω^c I. The transpose is the same.
Then (Σ_{k≤K}a_k)(Σa_k)ᵀ ⪯ KΣa_ka_kᵀ, and E[Yx(Yx)ᵀ] ⪯ ‖Y‖²‖Exxᵀ‖.

*Nonlin.* A Faà di Bruno term is c ⊙ u^{B_1} ⊙ … ⊙ u^{B_q}, with c common and bounded, and with the factors
independent (disjoint Ĝ-sets). Its second moment is diag(c)(⊙_iE[u^{B_i}u^{B_iᵀ}])diag(c). Schur's bound
‖P ⊙ P′‖ ≤ ‖P‖ max_iP′_ii ≤ ‖P‖‖P′‖ for PSD P, P′ concludes.

*OuterNonlin* [fix b-M3: rewritten; the first version kept undifferentiated slots as factors "M^{(l)} of the common
vector", for which ‖xxᵀ‖ = |x|² ≍ n].

Fix a Faà di Bruno term of y_α = n^{-r}Σ_{β∈[n]^r}ψ(x_α; x_{β₁}; …; x_{β_r}). It assigns disjoint Ĝ-sets (blocks) to
the own coordinate or to slots l ∈ L′ ⊂ [r]. Slots without blocks are **undifferentiated**: their x_{β_l} sits inside
the coefficient a_{αβ} := ∂^πψ(…), |a| ≤ CΛ^d.

Put:
- p := the Hadamard product of the own blocks (or 1);
- v^{(l)} := the Hadamard product of the blocks on slot l ∈ L′;
- M^{(l)} := E v^{(l)}v^{(l)ᵀ}. By Schur and induction, ‖M^{(l)}‖ ≤ Ω^c and max_γM^{(l)}_{γγ} ≤ Ω^c.

Sum the undifferentiated slots into the coefficient: ã_{αβ_{L′}} := Σ_{β_{[r]∖L′}}a_{αβ}, with |ã| ≤ CΛ^dn^{r−|L′|}.
Then 𝒜_α = n^{-r}Σ_{β_{L′}}ã_{αβ_{L′}}Π_{l∈L′}v^{(l)}_{β_l}, and the v^{(l)} are independent. For |g| ≤ 1:

`E(gᵀ𝒜)² = n^{-2r}⟨b, (⊗_{l∈L′}M^{(l)})b⟩ ≤ n^{-2r}Ω^c|b|²`, where `b_{β_{L′}} := Σ_αg_αã_{αβ_{L′}}`.

By Cauchy–Schwarz over α, |b|² ≤ n^{|L′|}·n·(CΛ^dn^{r−|L′|})². Hence:
- ‖E𝒜𝒜ᵀ‖ ≤ n^{1−|L′|}Ω^c;
- with g = e_α: E𝒜_α² ≤ n^{-|L′|}Ω^c.

The three cases:
1. **No own block.** Then |L′| ≥ 1, so ‖E𝒜𝒜ᵀ‖ ≤ Ω^c.
2. **Own blocks, L′ = ∅.** 𝒜 is deterministic with ‖𝒜‖_∞ ≤ CΛ^d, so E[(p⊙𝒜)(p⊙𝒜)ᵀ] = D_𝒜E[ppᵀ]D_𝒜 has norm
   ≤ CΛ^{2d}‖Eppᵀ‖.
3. **Own blocks, L′ ≠ ∅.** p ⊥ 𝒜, so E[(p⊙𝒜)(p⊙𝒜)ᵀ] = E[ppᵀ] ⊙ E[𝒜𝒜ᵀ], with norm ≤ ‖Eppᵀ‖·max_αE𝒜_α² ≤ Ω^c.

[fix4 R1 G-2] *W-free maps G(S).* Any W-free map (e.g. a ψ-partial evaluated along the program) is a finite composition
of Nonlin and OuterNonlin instructions applied to (x⁰, S), so the Nonlin and OuterNonlin induction steps above apply to
it verbatim.

(b) The same induction (also covering W-free maps G(S) by the same Nonlin/OuterNonlin steps) [fix4 R1 G-2]. The new
steps are as follows.
- E_ew with w a (G)-tangent: E|e_iw_j|² = Ew_j² ≤ Ω^c by (a).
- F^{(e)}w with w a (G)-tangent: E|F^{(e)}w|² ≤ ‖F‖²_op E|w|² ≤ n^{-1}Ω^c·nΩ^c.
- Ĝ_lw with w an (E)-tangent: E|Ĝ_lw|² = E|w|².
- Hadamard products of an (E)- and a (G)-factor (independent): Σ_αE v_α²E w_α² ≤ E|v|²·max_αEw_α².
- [fix4 R1 G-1] Hadamard products of two (E)-factors: the two factors have disjoint Ĝ-sets (one or both may contain Ĝ's,
  or be deterministic), hence are independent given Y, so
  `E|v ⊙ w|² = Σ_α Ev_α² Ew_α² ≤ (Σ_α Ev_α²)(Σ_α Ew_α²) = E|v|² · E|w|² ≤ Ω^c`.
- OuterNonlin: as in (a), with tr M^{(l)} = E|v^{(l)}|² ≤ Ω^c replacing ‖M^{(l)}‖ in the (E)-slot. The same
  computation gives E|𝒜|² ≤ n^{1−|L′|}Ω^c.

(c) [fix3 1: proof replaced] The first version conditioned on all but one argument and used |c| ≤ CΛ^dΠ|other args|.
With two or more (G)-arguments that gives n^{(#−1)/2}, the same flaw R1 fixed in (c′).

The proof now uses Lemma HS-cov (stated under (c′) below; it does not use (c)) and (B-HS′).
- Let h_0 be one deterministic or (E) argument, h′ the other non-(G) arguments, and g_1..g_m the (G)-arguments. All
  have disjoint Ĝ-sets, so they are independent given Y.
- Condition on Y, h_0 and h′. Then T′ := T[h_0, h′, ·, …] (with the m (G)-slots and the output slot, if any, free) is
  independent of the g's. HS-cov gives E_g|T′[g_1..g_m(, ·)]|² ≤ Ω^c‖T′‖²_HS.
- By (B-HS′) and Cauchy–Schwarz on the h′-slots, ‖T′‖_HS ≤ CΛ^d|h_0|Π|h′|. For ⟨∇^jG[·], w⟩ this uses the weighted
  form with ‖w‖_∞ ≤ Λ.
- Average over h_0 and h′, which are independent: E T² ≤ Ω^cΠ_{h deterministic or (E)}E|h|², using Λ ≤ Ω^c on
  supp χ. The vector form is the same, with the output slot free.

*Result.* `E_Ĝ|T[h_0, h′, g_1..g_m(, ·)]|² ≤ Ω^cE|h_0|²ΠE|h′|²` for every m ≥ 0 and j ≥ 2.
- (j = 1 is never used as an ℓ¹-form: ⟨∇Q_r, h⟩ is the tangency pairing.)
- m = 0 is the deterministic bound of (B-HS′).

(d) Induct on the expression (first for all-Ĝ directions; the mixed case with some E_e or frame directions is checked
alongside).
- *Products and inverses.* For M_1, M_2 ∈ 𝔐, Leibniz gives ∇^c(M_1M_2)[Ĝ_{1..c}]v = Σ_{A⊂[c]}(∇^{|A|}M_1[Ĝ_A])(∇^{|A^c|}M_2[Ĝ_{A^c}]v).
  Conditioning on Ĝ_{A^c} (independent of Ĝ_A) gives E|·|² ≤ Ω^{c_1}E|∇^{|A^c|}M_2[Ĝ_{A^c}]v|² ≤ Ω^{c_1+c_2}|v|².
  For M^{-1} with ‖M^{-1}‖_op ≤ Ω^c, Faà di Bruno writes ∇^c(M^{-1})[Ĝ_{1..c}]v as a sum of chains
  ±M^{-1}(∇^{|B_1|}M[Ĝ_{B_1}])M^{-1}⋯(∇^{|B_q|}M[Ĝ_{B_q}])M^{-1}v with disjoint Ĝ-sets; conditioning right to left
  gives E|·|² ≤ Ω^{c′}|v|².
- *Y_ℓ, Y_ℓᵀ.* ∇Y[Ĝ] = Ĝ (E|Ĝv|² = |v|²); ∇Y[E_e] = E_e (‖E_e‖_op = 1); ∇Y[F^{(e)}] = F^{(e)} (‖F^{(e)}‖_op ≤
  n^{-1/2}Ω^c); higher derivatives vanish.
- *diag(c(S))* (c(S) a W-free vector, e.g. a ψ-partial). ∇^k(diag(c(S)))[dirs]v = diag(u)v where u := ∇^k(c∘S)[dirs] is
  a (G)- or (E)-tangent of a W-free map; by (a) and (b) [fix4 R1 G-2], max_αEu_α² ≤ Ω^c, so E|diag(u)v|² = Σ_αv_α²Eu_α²
  ≤ Ω^c|v|².
- [fix4 R1 G-2] *OuterNonlin Jacobians ∇_SG(S) and their transposes (∇_SG(S))ᵀ* (any W-free map G : ℝ^{n_S} → ℝ^n).
  By Faà di Bruno over S, for any order c ≥ 1 and deterministic v:
  - `∇_Y^c(∇_SG(S))[dirs]v = Σ_π ∇_S^{|π|+1}G(S)[v, (h_B)_{B∈π}]`, with h_B := ∇_Y^{|B|}S[dirs_B];
  - `∇_Y^c((∇_SG(S))ᵀv)[dirs] = Σ_π ∇_S^{|π|+1}⟨v, G⟩[(h_B)_{B∈π}, ·]`.
  For all-Ĝ directions, the h_B are independent (G)-tangents with ‖Eh_Bh_Bᵀ‖_op ≤ Ω^c by (a). Applying Lemma HS-cov
  (under (c′)) to the (|π| + 1)-tensors T_v := ∇_S^{|π|+1}G(S)[v, ·, …, ·] and T′_v := ∇_S^{|π|+1}⟨v, G⟩ (independent of
  Ĝ) together with (B-HS′) of Lemma ℓ¹ (‖T_v‖_HS ≤ CΛ^d|v| and ‖T′_v‖_HS ≤ CΛ^d|v| at order |π| + 1 ≥ 2) yields
  `E_Ĝ|∇_Y^c(∇_SG(S))[Ĝ_{1..c}]v|² ≤ Ω^{c′}|v|²` and `E_Ĝ|∇_Y^c((∇_SG(S))ᵀv)[Ĝ_{1..c}]|² ≤ Ω^{c′}|v|²`.
  If some directions are E_e or frame directions, the blocks B containing them are deterministic or (E)-class (with
  E|h_B|² ≤ Ω^c by PV/(b)) and independent of the remaining (G)-blocks; conditioning on the non-(G) blocks and
  contracting them into T_v or T′_v via Cauchy–Schwarz bounds the residual HS norm by CΛ^d|v|Π_{non-(G)}|h_B|, after
  which HS-cov over the (G)-blocks and averaging over the independent non-(G) blocks give ≤ Ω^{c′}|v|².
- *n^{-1}abᵀ and Gram blocks K_{aa′}I = (n^{-1}⟨x_a, x_{a′}⟩)I.* For n^{-1}abᵀ, Leibniz gives
  n^{-1}(∇^{|A|}a)(∇^{|A^c|}b)ᵀv with disjoint (independent) direction sets; using |b| ≤ √nΩ^c, E|∇^{≥1}a|² ≤ nΩ^c
  (by (a)/(b)), and E⟨∇^{≥1}b, v⟩² ≤ Ω^c|v|² (by (a)/(b)) gives E|·|² ≤ Ω^c|v|². For the scalar Gram block
  (n^{-1}⟨x_a, x_{a′}⟩)I of C, Leibniz gives terms n^{-1}⟨u_A, u_{A^c}⟩ with disjoint direction sets: if one block is
  empty, E⟨x_a, u⟩² ≤ |x_a|²Ω^c ≤ nΩ^c; if both are nonempty, independence gives E⟨u_A, u_{A^c}⟩² =
  tr(E[u_Au_Aᵀ]E[u_{A^c}u_{A^c}ᵀ]) ≤ nΩ^c; dividing by n² gives E|·|² ≤ n^{-1}Ω^c ≤ Ω^c.
- *P_N.* ∇^cP_N[dirs]v = Σ_{A⊂[c]}(∇^{|A|}Ñ[dirs_A])(∇^{|A^c|}Ñ[dirs_{A^c}])ᵀv; disjoint Ĝ-sets are independent, and
  each factor has L² norm ≤ Ω^c (or ≤ n^{-1/2}Ω^c when a deterministic/(E) direction enters) by the consequence for Ñ
  under (c′) [fix3 2].
- *(∇J[Ĝ])ᵀv via (∗)* with E = Ĝ, applied to a Ĝ-free vector w′:
  - n^{-1}p_a⟨x′_a[S^Ĝ], w′⟩ has L² size ≤ n^{-1}|p|Ω^c|w′|, using GF(a) on the (G)-tangent x′_a[S^Ĝ];
  - n^{-1}J_dᵀ𝓛ᵀw_Ĝ applied to w′ is n^{-1}Σ_a(𝓛ᵀw_Ĝ)_{y_a}⟨x_a, w′⟩ + …, with E|w_Ĝ|² ≤ Ω^c|p|² by E|Ĝᵀp|² = |p|²
    and (c) (deterministic argument Yᵀp; see the uses of (c)) [fix3 1];
  - so its L² size is ≤ n^{-1}·Ω^c|v|·√nΛ|w′|.
  Hence `E_Ĝ|n^{-1}(∇J[Ĝ])ᵀv·w′|² ≤ n^{-1}Ω^c|v|²|w′|²`. (The same holds for higher c via Faà di Bruno on (∗) and
  independence across Ĝ_l.) This is what "differentiating a frame direction along Ĝ" costs (used in Corollary 5.3(i)). ∎

**[num] f4/chk.py** (Monte Carlo over 300 draws of Ĝ, same program; the operator norm of a 300-sample covariance is
biased upward):

| n | D z₂: ‖Euuᵀ‖_op, E|u|²/n | D²z₂: ‖Euuᵀ‖_op, E|u|²/n |
|---|---|---|
| 100 | 6.9, 1.25 | 61, 9.4 |
| 400 | 8.2, 1.04 | 74, 9.6 |

Both are flat in n, as (a) predicts.

**[num] f4/chk2.py.** max_eΣ_f|∂_f∂_eS|²/n = 27, 36, 9 at n = 20, 40, 60. This is bounded, as Corollary 5.3(i)
requires. Row-local programs give this trivially; this program is not row-local.

#### 5.3 Consequences used in the IBP

**Corollary 5.3 [proved].** For every configuration in supp χ (so Ω ≤ CM^{c₁}):

(i) F1 8.5′(iv) for pure vectors: `‖D^cV_e‖_HS ≤ (1−s)^{c/2}Ω^c` for c ≤ P. This is the identity of §5.2 plus GF(b),(d).
[fix b-M5, re-checked against (∗)] ∇^cV_e[Ĝ..] contains terms ∇^aS[.., ∇^{c′}F^{(e)}[Ĝ_I], ..], in which a Ĝ-derivative
of a frame direction F^{(e)} = n^{-1}JᵀΓ̄^{-1}V′_e acts on an independent tangent w′ (common, (E), or (G), with disjoint
Ĝ-set from I). Its three Leibniz pieces satisfy E_{Ĝ_I}|(∇^{c′}F^{(e)}[Ĝ_I])w′|² ≤ n^{-1}Ω^c|w′|²:
- ∇^{c_1}J[Ĝ]ᵀ by (∗) and GF(d): n^{-1}Ω^c|v|²|w′|² in L²;
- ∇^{c_2}Γ̄^{-1}[Ĝ] by GF(d) (since Γ̄ = 𝓛C𝓛ᵀ + P_N ∈ 𝔐 and σ_min(Γ̄) ≥ λ̄ by PB(a), using no PB(d)) and
  n^{-1}|Jᵀu·w′| ≤ n^{-1/2}‖Γ₀‖^{1/2}|u||w′|;
- ∇^{c_3}V′_e[Ĝ] by induction on (i) / GF(b) and the same n^{-1}|Jᵀu·w′| bound.

Conditioning on w′ and averaging over w′ (using E|w′|² ≤ nΩ^c for common or (G)-class w′, or ≤ Ω^c for (E)-class w′,
by GF(a)/(b)) gives E|(∇^{c′}F^{(e)}[Ĝ_I])w′|² ≤ Ω^c. So each such term is (E)-class with E|·|² ≤ Ω^c, and GF(b)'s
induction covers it.

(ii) (MF): `Σ_{e,f}⟨∂_e∂_fS, w⟩² = n²E⟨∇²S[Ĝ_1, Ĝ_2], w⟩² ≤ n²Ω^c|w|²`, by GF(a). Higher orders are analogous.

(iii) Normal coefficients and their derivatives: for pure V_e = ∇_Y^aS[F_1, …, F_a] (F_1 = E_e, F_l ∈ {E_e, frame
directions}) and 0 ≤ i ≤ P,
`‖D^i⟨ν̃_r, V_e⟩‖_{H^{⊗i}} ≤ n^{-1/2}Ω^c`.
[fix4 R1 C-1] *Proof.* i = 0 is NF(e). For 1 ≤ i ≤ P, the Ĝ-trick on ÑᵀV_e = (NᵀN)^{-1/2}(NᵀV_e) gives
`‖D^i(ÑᵀV_e)‖²_{H^{⊗i}⊗ℝ^R} = (1 − s)^i E_Ĝ|∇_Y^i((NᵀN)^{-1/2}NᵀV_e)[Ĝ_1..Ĝ_i]|²`.
Expand by Leibniz into a sum over ordered partitions (A, B, C) of [i] of
`(∇_Y^{|A|}((NᵀN)^{-1/2})[Ĝ_A]) · W_{B,C}`, where `W_{B,C} := (∇_Y^{|B|}Nᵀ[Ĝ_B])(∇_Y^{|C|}V_e[Ĝ_C])`.
The sets A, B, C are pairwise disjoint, so the two factors are independent given Y.
1. *First factor.* By the proof of GF(c′)'s consequence for Ñ, E_Ĝ‖∇_Y^{|A|}((NᵀN)^{-1/2})[Ĝ_A]‖² ≤ n^{-1}Ω^c for
   every |A| ≥ 0.
2. *Second factor W_{B,C}, case B = ∅.* Here W_{∅,C} = Nᵀ∇_Y^{|C|}V_e[Ĝ_C]. Differentiating both S and the Y-dependent
   frame directions F_2..F_a (F_1 = E_e is constant) expands ∇_Y^{|C|}V_e[Ĝ_C] as a sum of terms
   `∇_Y^{a+|I_0|}S[E_e, ∇^{|I_2|}F_2[Ĝ_{I_2}], …, ∇^{|I_a|}F_a[Ĝ_{I_a}], Ĝ_{I_0}]`
   over partitions (I_0, I_2, …, I_a) of C (with ∇^0F_l = F_l). Since Q_r(S(Y)) ≡ 0 holds identically in Y, holding the
   matrix arguments H_1 = E_e, H_l = ∇^{|I_l|}F_l[Ĝ_{I_l}] (l ≥ 2), and Ĝ_{I_0} fixed during Y-differentiation gives the
   deterministic Faà di Bruno identity
   `⟨∇Q_r, ∇_Y^{a+|I_0|}S[H_1..H_a, Ĝ_{I_0}]⟩ = −Σ_{π, |π|≥2} ∇_S^{|π|}Q_r[(h_D)_{D∈π}]`,
   with h_D := ∇_Y^{|D|}S[arguments in D]. Because I_0, I_2, …, I_a are disjoint, distinct blocks D carry disjoint
   Ĝ-sets and are independent given Y. The block containing H_1 = E_e is deterministic or (E)-class (and every block
   containing any ∇^{|I_l|}F_l[Ĝ_{I_l}] is deterministic or (E)-class with E|h_D|² ≤ Ω^c, by PV(i)–(ii) and part (i)
   above), while any block containing only indices from I_0 is a (G)-tangent. Since |π| ≥ 2 and at least one block (that
   of H_1 = E_e) is deterministic or (E)-class, GF(c) gives E_Ĝ|W_{∅,C}|² ≤ Ω^c (for C = ∅ this is NF(e)).
3. *Second factor W_{B,C}, case B ≠ ∅.* Condition on U := ∇_Y^{|C|}V_e[Ĝ_C], which is independent of Ĝ_B and satisfies
   E|U|² ≤ Ω^c by part (i). The r-th coordinate of W_{B,C} is
   `∇_Y^{|B|}⟨∇Q_r(S(Y)), U⟩[Ĝ_B] = Σ_{π of B} ∇_S^{|π|+1}Q_r(S)[U, (h_D)_{D∈π}]`.
   Since |B| ≥ 1 we have |π| + 1 ≥ 2, the h_D are independent (G)-tangents, and U acts as a deterministic argument given
   Ĝ_C, so GF(c) gives E_{Ĝ_B}|W_{B,C}|² ≤ Ω^c|U|²; averaging over U gives E_Ĝ|W_{B,C}|² ≤ Ω^c.
4. Multiplying the independent factors gives E_Ĝ|∇_Y^i(ÑᵀV_e)[Ĝ_1..Ĝ_i]|² ≤ n^{-1}Ω^c, hence the claim [fix b-§4].

This proves for all programs the "[calc]" item of F1 8.7c, the derivative bound on split coefficients.

(iv) ν-derived vectors W: |W| ≤ n^{-1/2}Ω^c, ‖D^cW‖_HS ≤ n^{-1/2}Ω^c and |ÑᵀW| ≤ n^{-1/2}Ω^c, by NF(f), GF(c),(d). This
is F1 8.7c's list of facts on ν-derived vectors.

### 6. The pull-back for general programs [proved]

Put `Γ̄ := Γ₀ + P_N` and `A := (n(1−s))^{-1/2}χ̃JᵀΓ̄^{-1}`.

[fix a-M6] The cutoff χ̃ is explicit (λ̄ is not smooth, so χ̃ cannot be a function of λ̄):
`χ̃ := χ₀(c_op/(3θ_op))·χ₀(c_∞/(3θ_∞))·χ₀(κ/(3η²))`.
- χ̃ ≡ 1 on the open set U₁ := {c_op < 3θ_op, c_∞ < 3θ_∞, κ < 3η²}. U₁ contains supp χ ⊂ {c_op ≤ 2θ_op, c_∞ ≤ 2θ_∞,
  κ ≤ 2η²}, so χ̃ ≡ 1 on a *neighbourhood* of supp χ.
- On supp χ̃: c_op ≤ 6θ_op, c_∞ ≤ 6θ_∞ and κ ≤ 6η². So ‖K − K̊‖_F ≤ √6λ̊/4 < 0.62λ̊, λ_min(K) ≥ 0.38λ̊ and Λ ≤ CM.
- Hence X_ℓ and U_ℓ have full rank on the open set {λ_min K > 0.3λ̊} ⊃ supp χ̃. There N has full rank, NᵀN is
  invertible, Γ̄ is invertible, and P_N, Γ̄^{-1} are C^∞.
- So χ̃JᵀΓ̄^{-1} (extended by 0) is C^∞ on all of configuration space, with λ̄ ≥ cλ̊M^{-c} on its support.
- [fix4 R2 m1] Every use of A below is multiplied by a factor ζ_e supported in supp χ ⊂ U_1, where χ̃ ≡ 1 and all its
  derivatives vanish. Because the finite-dimensional divergence δ(u) = Σ_f(u_fγ_f − D_fu_f) is local (F1 8.7e) and
  Meyer's inequality is always applied to u = ζ_eAV_e (and its iterated products, never to AV_e without the ζ_e factor),
  u and all its D-derivatives vanish outside supp χ, so χ̃ never contributes derivative terms; it only makes A globally
  smooth.

**Lemma PB.**

(a) λ_min(Γ̄) ≥ λ̄ (NF(b): Γ₀ acts on N^⊥ and P_N acts on N).

(b) On supp χ: DS·Au = P_Tu := (I − P_N)u, and ‖A‖_op ≤ ((1−s)λ̄)^{-1/2}.

(c) On supp χ: σ_sAu = n^{-1}JᵀΓ̄^{-1}u. As a matrix this is, for each ℓ:
`n^{-1}Σ_ap_ax_aᵀ + n^{-1}Σ_bu_bq_bᵀ`, where (p, q) := 𝓛ᵀΓ̄^{-1}u.
So σ_sAv_e is a frame direction whenever (v_e) ∈ 𝔉: the common operator 𝓛ᵀΓ̄^{-1} has norm ≤ Ω^c, x_a and u_b are
bounded common vectors, and each rank-one term has the 𝔉-factor p_{a,e} or q_{b,e}.

[fix b-M5] Its Y-derivatives along a matrix unit or frame direction E = E^{(e)} are again frame directions:
- *∇J[E]ᵀ part*, by (∗) with v = Γ̄^{-1}V_e:
  - p, q ∈ 𝔉 (rule 1);
  - x′_a[S^E], u′_b[S^E] ∈ 𝔉 (PV(ii), rule 7);
  - w_E ∈ 𝔉: Eᵀp_a by rule 2 or 3ᵀ, (x′_a)ᵀ(·) by rule 7ᵀ, x″_a[S^E, ·]ᵀYᵀp_a by rules 1 and 7ᵀ;
  - so n^{-1}(∇J[E])ᵀv = n^{-1}Σp_a(x′_a[S^E])ᵀ + n^{-1}Σu′_b[S^E]q_bᵀ + n^{-1}J_dᵀ𝓛ᵀw_E has an 𝔉-factor in every
    rank-one term.
- *∇Γ̄^{-1} part*: −Γ̄^{-1}(∇Γ₀[E] + ∇P_N[E])Γ̄^{-1}V_e.
  - ∇Γ₀[E]v = ∇²S[E, F_v] + ∇S[n^{-1}(∇J[E])ᵀv] with F_v = n^{-1}Jᵀv. For v = Γ̄^{-1}V_e, F_v is a frame direction, so
    both terms are direction tangents (PV(ii)) [fix2 b-r2: not
    "pure (PV(i))"; it is pure only when E = E_e]. Both are in 𝔉.
  - ∇P_N[E]v has per-entry size ≤ n^{-1/2}Ω^c|v| (NF(f)), so it is in 𝔉 by rule 8.
- *∇(Γ̄^{-1}V_e)* along E: Γ̄^{-1}∇V_e[E] is rule 1 applied to a pure family.

This is the "Closure" paragraph of F1 8.7c for every program. The earlier wording ("GF(d) and rules 1–7") did not
cover the ∇J[E]ᵀ term; (∗) and rule 7ᵀ do.

(d) [fix4 R2 m2] For 1 ≤ i ≤ P and every configuration in U_1 ⊃ supp χ (where χ̃ ≡ 1): `‖D^iA‖_op ≤ Ω^c`, with no factor
(1 − s)^{-1/2}. (The same bound also holds on all of supp χ̃, since LOC(iii) at thresholds 3θ gives
‖D^jχ̃‖ ≤ (1 − s)^{j/2}CM^c for j ≥ 1, whose (1 − s)^{j/2} cancels the (1 − s)^{-1/2} in A.)

*Proof of (d).*

*Explicit verification at i = 1.* On U_1 (χ̃ ≡ 1), D_fA = (n(1 − s))^{-1/2}[σ_s(∂_fJ)ᵀΓ̄^{-1} − JᵀΓ̄^{-1}(D_fΓ̄)Γ̄^{-1}].
- *First part.* (n(1 − s))^{-1/2}σ_s = n^{-1}, and (Σ_{e,f}⟨∂_f∂_eS, Γ̄^{-1}u⟩²)^{1/2} ≤ nΩ^c|u| by Corollary 5.3(ii).
- *Second part.* (n(1 − s))^{-1/2}‖Jᵀ‖ ≤ (1 − s)^{-1/2}‖Γ₀‖^{1/2}, so it suffices to show
  sup_{|v|≤1}(Σ_f|D_fΓ̄v|²)^{1/2} ≤ √(1 − s)Ω^c. Write D_fΓ₀v = σ_sn^{-1}[(∂_fJ)(Jᵀv) + J(∂_fJᵀv)].
  - Jᵀv = n·F_v as a matrix, where F_v = n^{-1}Jᵀv satisfies ‖F_v‖_F ≤ n^{-1/2}‖Γ₀‖^{1/2}|v|. So
    Σ_f|(∂_fJ)Jᵀv|² = n²·nE|∇²S[Ĝ, F_v]|² ≤ n³Ω^c|v|² by GF(b).
  - Σ_f|J∂_fJᵀv|² ≤ ‖J‖²Σ_{e,f}⟨∂_f∂_eS, v⟩² ≤ nΩ^c·n²Ω^c|v|².
  - Both are multiplied by σ_s²n^{-2} = (1 − s)n^{-3}.
  - D_fP_N [fix b-m1; fix4 R2 m2]. D_fP_Nv = ∇Ñ[σ_s∂_fS]Ñᵀv + Ñ⟨∇Ñ[σ_s∂_fS], v⟩. So
    (Σ_f|D_fP_Nv|²)^{1/2} ≤ σ_s‖J‖_op·(‖h ↦ ∇Ñ[h]c‖_HS + ‖h ↦ Ñ⟨∇Ñ[h], v⟩‖_HS), with c := Ñᵀv (|c| ≤ |v|).
    - Expand ∇Ñ[h]c = Σ_r(∇²Q_rh)((NᵀN)^{-1/2}c)_r + N·∇((NᵀN)^{-1/2})[h]c:
      - First term: ‖∇²Q_r‖_HS ≤ √nΛ^d (Lemma ℓ¹ (B-HS), j = 2) and ‖(NᵀN)^{-1/2}‖ ≤ n^{-1/2}Ω^c (NF(c)), so its HS
        norm is ≤ √R·√nΛ^d·n^{-1/2}Ω^c|c| ≤ Ω^c|v|.
      - Second term: with g(G) = G^{-1/2}, ∇((NᵀN)^{-1/2})[h] = dg(NᵀN)[∇(NᵀN)[h]]. Each entry of ∇(NᵀN)[h] is
        ⟨∇Q_r, ∇²Q_{r′}h⟩ + ⟨∇²Q_rh, ∇Q_{r′}⟩, so ‖h ↦ ∇(NᵀN)[h]‖_HS ≤ 2‖N‖Σ_r‖∇²Q_r‖_HS ≤ nΩ^c (even ≤ √nΩ^c using
        ‖∇²Q_r‖_op ≤ CΛ^d from NF(d)). With ‖dg(NᵀN)‖ ≤ Cλ_min(NᵀN)^{-3/2} ≤ n^{-3/2}Ω^c (NF(c),(f)) and ‖N‖ ≤ √nΩ,
        the HS norm of h ↦ N·∇((NᵀN)^{-1/2})[h]c is ≤ (√nΩ)(n^{-3/2}Ω^c)(nΩ^c)|c| ≤ Ω^c|v|.
    - The second piece h ↦ Ñ⟨∇Ñ[h], v⟩ has rank ≤ R (image in range Ñ), so its HS norm is ≤ √R‖∇Ñ‖_op|v| ≤
      √Rn^{-1/2}Ω^c|v| ≤ Ω^c|v| by NF(f).
    - Multiplying by σ_s‖J‖_op = √(1 − s)‖Γ₀‖^{1/2} gives ≤ √(1 − s)Ω^c|v|.

*Complete proof for all 1 ≤ i ≤ P* [fix4 R2 m2]. Fix a configuration in U_1 (so χ̃ ≡ 1 on a neighbourhood) and |u| ≤ 1.
By the Ĝ-trick (§5.2) and the identity ‖v‖_H² = nE_{Ĝ_0}⟨v, Ĝ_0⟩² (for an independent copy Ĝ_0 of Ĝ_1..Ĝ_i),
`‖D^i(Au)‖²_{H^{⊗(i+1)}} = (1 − s)^i·(n(1 − s))^{-1}·n·E_{Ĝ_0..Ĝ_i}⟨∇_Y^i(JᵀΓ̄^{-1}u)[Ĝ_1..Ĝ_i], Ĝ_0⟩²`.
Since ⟨J(Y)ᵀw, Ĝ_0⟩ = ⟨∇_YS(Y)[Ĝ_0], w⟩, differentiating |A| times along Ĝ_A (with w, Ĝ_0 fixed) gives
⟨(∇_Y^{|A|}Jᵀ[Ĝ_A])w, Ĝ_0⟩ = ⟨∇_Y^{|A|+1}S[Ĝ_0, Ĝ_A], w⟩. Expanding by Leibniz yields
`⟨∇_Y^i(JᵀΓ̄^{-1}u)[Ĝ_1..Ĝ_i], Ĝ_0⟩ = Σ_{A⊂[i]} ⟨∇_Y^{|A|+1}S[Ĝ_0, Ĝ_A], ∇_Y^{|A^c|}(Γ̄^{-1})[Ĝ_{A^c}]u⟩`.
For each A ⊂ [i], w := ∇_Y^{|A^c|}(Γ̄^{-1})[Ĝ_{A^c}]u is independent of (Ĝ_0, Ĝ_A), and u_A := ∇_Y^{|A|+1}S[Ĝ_0, Ĝ_A]
is a (G)-tangent of S of order |A| + 1 ≤ P + 1. Conditioning on Ĝ_{A^c} and applying GF(a) gives
E_{Ĝ_0,Ĝ_A}⟨u_A, w⟩² ≤ ‖Eu_Au_Aᵀ‖_op|w|² ≤ Ω^c|w|². Next, Γ̄ = 𝓛C𝓛ᵀ + P_N ∈ 𝔐 and σ_min(Γ̄) = λ_min(Γ̄) ≥ λ̄ ≥ Ω^{-c}
by PB(a) (no PB(d) used), so Γ̄^{-1} ∈ 𝔐 and GF(d) gives E_{Ĝ_{A^c}}|w|² ≤ Ω^{c′}|u|². Summing over the 2^i subsets by
Cauchy–Schwarz gives `‖D^i(Au)‖²_{H^{⊗(i+1)}} ≤ 2^i(1 − s)^{i−1}Ω^{c″}|u|² ≤ C_iΩ^{c″}|u|²` (since i ≥ 1, no negative
power of 1 − s appears). ∎

### 7. The main terms with the cutoff [proved, given the cited F1 lemmas]

Fix s ∈ (0, 1−τ] and φ ∈ C_c^∞ with ‖φ(S_s + εZ)‖_{L^{q′}} ≤ 1, ε = n^{-1/2+δ₂}. All statements are conditional on x⁰.

**7.1 Split.** `E⟨Ṡ_s, φ_ε(S_s)⟩ = Σ_eE[Ẏ_{s,e}F_e(Y_s)] + E[(1−χ(Y_s))⟨Ṡ_s, φ_ε(S_s)⟩]`, with
F_e := χ⟨∂_eS, φ_ε(S)⟩.

The last term is ≤ ‖Ṡ_s‖_{L^{2q}(·|x⁰)}P(χ(Y_s) < 1 | x⁰)^{1/(2q)}. Here |Ṡ_s| = |∇S[Ẏ_s]| ≤ √n(s^{-1/2} + (1−s)^{-1/2})Ξ_s
with Ξ_s := CΛ(Y_s)^c(‖W̃‖_op + ‖G‖_op). This involves no λ̄. Its x⁰-conditional moments are controlled off the event 𝓑_Λ
of §8 [fix a-M2 = b-m6].

**7.2 Expansion.** [fix4 R4 GAP-1, GAP-2] F_e := χ⟨∂_eS, φ_ε(S)⟩ is a C^∞ function of Y with polynomially bounded
derivatives (χ is smooth, φ_ε ∈ C_b^∞, and A is not involved). Applying A Lemma 7 in its general-family form (with W̃
satisfying Setup 2.6.4 and |√nW̃_e| ≤ n^{δ₃} a.s.; G-part by exact Stein, W̃-part by cumulant expansion to order P; the
second cumulants cancel identically because Var W̃_e = 1/n) gives:
- main terms `Σ_{p=3}^P Σ_e E[ξ_{e,p} ∂_e^{p−1}F_e(Y_s)]`, where ξ_{e,p} is W̃_e-measurable (deterministic given W̃, so
  Dξ_{e,p} = 0 in the γ-Malliavin calculus, and purely deterministic for p = 3) and obeys the deterministic bound
  |ξ_{e,p}| ≤ Cn^{-p/2+Pδ₃} a.s. by truncation;
- remainders R_e at the displaced points Y′ = Ŷ^{(e)}(a_e + r′b_e) (A Lemma 7).

**7.3 Main terms.** By Leibniz, ∂_e^{p−1}F_e = Σ_jbinom(p−1, j)(∂_e^jχ)·∂_e^{p−1−j}⟨∂_eS, φ_ε(S)⟩. The second factor
expands (F1 3.4) into frame terms whose slots are ∂_e^mS (pure). The coefficient is ζ_e := ξ_{e,p}binom·∂_e^jχ, which:
- is supported in supp χ;
- satisfies |ζ_e| ≤ Cn^{-p/2+Pδ₃}M^c;
- satisfies ‖D^iζ_e‖ ≤ Cn^{-p/2+Pδ₃}M^c (LOC(iii)).

Run F1 Lemma 8.7c's procedure with these substitutions:
- the single ν becomes the R common vectors ν̃_r, so the split is V = P_TV + Σ_r⟨ν̃_r, V⟩ν̃_r;
- 8.5′(i) becomes NF(e) and Corollary 5.3(iii), with coefficients ≤ n^{-1/2}Ω^c in place of Ω^c/|x|;
- 8.5′(ii)–(iv) become PV(i) and Corollary 5.3(i);
- 8.6(c),(d) become PB(b)–(d);
- the facts on ν-derived vectors become Corollary 5.3(iv);
- the closure of directions becomes PB(c);
- the final pairing (8.4b with Δ = 0 and hypercontractivity) is unchanged: |w| = |Σ_eζ^{fin}_eV^{fin}_e| ≤ √nΩ^c‖ζ^{fin}‖₂ by PV(i).

[fix a-C1; fix4 R2 m1] *Why χ-derivative coefficients lose nothing, and why Dχ̃ never appears.* Unlike F1's split
coefficients, Dζ_e carries no n^{-1/2}. This is harmless:
- Every δ-step of 8.7c is per e: δ(u) = ζ_eδ(AV_e) − ⟨Dζ_e, AV_e⟩_H with u := ζ_eAV_e. Because δ is local in finite
  dimensions (F1 8.7e) and Meyer's inequality is applied directly to u = ζ_eAV_e (supported in supp χ ⊂ U_1, where
  χ̃ ≡ 1 and D^kχ̃ ≡ 0), no Dχ̃ term ever enters.
- Since Dξ_{e,p} = 0 (ξ_{e,p} is W̃-measurable) and |ξ_{e,p}| ≤ Cn^{-p/2+Pδ₃}, LOC(iii) gives
  ‖D^iζ_e‖ ≤ Cn^{-p/2+Pδ₃}M^c per e, the same size as |ζ_e|.
- So every per-e coefficient keeps the size n^{-p/2+Pδ₃}M^c(1−s)^{-(#δ-steps)/2}.
- The *only* sum over e is the final slot-0 frame bound |Σ_eζ^{fin}_eV^{fin}_e| ≤ √nΩ^c‖ζ^{fin}‖₂, with
  ‖‖ζ^{fin}‖₂‖_{L^q} ≤ n·max_e‖ζ^{fin}_e‖_{L^q} by Minkowski in L^{q/2} (q ≥ 2).
- A √n loss would arise only from summing per-e absolute values without the slot-0 frame bound, which 8.7c never does.

[fix b-m2] Directions generated from ν-derived slots, σ_sAW_e with W_e = ∇ν̃_r[P_TV_e] (and derivatives), are frame
directions. Any family with per-entry size ≤ n^{-1/2}Ω^c is in 𝔉 (TC rule 8), and |W_e| ≤ n^{-1/2}Ω^c by NF(f).

[fix4 R3 G-5] The domain/regularisation step of F1 8.7e, which needed conditional negative moments of Γ̄^{-1} given W,
is replaced by LOC(i). Every functional is (smooth, supported in supp χ) × (smooth on a neighbourhood U_1 of supp χ),
hence in 𝔻^∞ given W̃. All its 𝔻-norms are deterministic multiples of M^c, except the divergences, which Meyer bounds
in L^q.

The result is the analogue of F1 Proposition 8.8′ [fix4 R4 GAP-2]:
`|Σ_e E[ξ_{e,p} ∂_e^{p−1}F_e(Y_s)]| ≤ Cn^{(3−p)/2+Pδ₃+cδ′}Σ_{k≤p−1}(1−s)^{-k/2}·Σ_{j}(n^{-δ₂}M^c)^j`.
(Minkowski in L^{q/2} at q ≥ 2 gives n·max_e‖ζ^{fin}_e‖_{L^q} with no extra n^{δ/4} loss, and §8 sets
Pδ₃ + c_*δ′ ≤ δ/4.) Each normal slot costs ε^{-1}·n^{-1/2}Ω^c = n^{-δ₂}M^c ≤ 1 once c_*δ′ < δ₂.

Terms with j ≥ 1 χ-derivatives have fewer derivatives on ⟨∂_eS, φ_ε⟩ and the same coefficient size, so the same bound
holds. The k = 0 case uses only PV(i) (F1 Lemma 8.8, condition (F3)) [fix4 R2 m6].

**7.4 Remainders.** R_e = η∫w(r)∂_e^PF_e(Y′)dr, with |η| ≤ Cn^{-(P+1)/2+(P+1)δ₃}. Each term of ∂_e^PF_e(Y′) carries a
factor ∂^jχ(Y′), which is supported in supp χ(Y′). On that set Lemma DISP gives:
- Δ := S(Y′) − S(Y_s), with |Δ|/ε ≤ Cn^{-δ₂+δ₃}M^c ≤ 1;
- tensors Ξ_e with ‖Ξ_e‖_HS ≤ CM^c.

F1 8.4b (Girsanov in Z, D1) then gives |E R_e| ≤ Cε^{-P}n^{-(P+1)/2+(P+1)δ₃}M^c·e^{(2q−1)/2}, so
`Σ_e|E R_e| ≤ Cn^{3/2−P(δ₂−δ₃)+δ₃+cδ′} ≤ n^{-1}` for P ≥ P₀. No exponential moments are taken.

### 8. Main theorem and G10

**Constants.** Given δ ∈ (0, 1):
- δ₂ := δ/2, τ := n^{-1+δ};
- P := ⌈12/δ⌉ (so Pδ₂ ≥ 6);
- δ₃ := δ/(8P);
- δ′ := δ/(8P·c_*), where c_* ≥ max(c₁, c) collects the M-exponents of §§3–7. [fix4 R2 m3] **Non-circularity (c_* is
  independent of k):** in LOC(i), Λ ≤ CM has M-exponent 1 (only the n-independent prefactor C depends on k), so
  Ω ≤ CM^{c₁} with c₁ depending only on 𝒫; in LOC(iii), c_op-derivatives have M-exponent 0 (their C(k, i, j, L)θ_op
  prefactor depends on k, not the M-power), and c_∞- and κ-derivatives inherit M-exponents only from Ω^c. Thus c_*
  depends only on (𝒫, P), and the parameters are chosen in the non-circular order P → c_* → (δ₃, δ′) → k.

Then P(δ₂ − δ₃) − δ₃ − c_*δ′ ≥ 5/2, the main terms carry n^{Pδ₃ + c_*δ′} ≤ n^{δ/4}, and n^{-δ₂}M^{c_*} ≤ 1.

**Moment order** [fix b-m3, fix2 a-r2, a-r3]. k₀ := max(2q(P + 2), 4, k_{G2}(𝒫_aug, δ), ⌈8q(K + 2)/δ₃⌉, k_Λ).
- k_{G2}(𝒫_aug, δ) is the moment order G2 and A Lemma 2 need for the augmented program of LOC(ii) with p = K/δ.
- ⌈8q(K + 2)/δ₃⌉ is F1 8.2's truncation, made explicit in Lemma TRUNC below. Since δ₃ = δ/(8P) and P ≍ 1/δ, it is
  O(qK/δ²).
- k_Λ is the order at which A Lemma 2 gives sup_sE[Ξ_s^{2qm}] ≤ C_mn^{δ/2} for m = ⌈2(K + 1)/δ⌉. Step 0's Markov
  bound for 𝓑_Λ needs it, and it also covers step 5's moments of order max(q, 2r). It is moot under Setup 2.6.4,
  where every ν_k is finite.

**Lemma TRUNC (full-matrix perturbation; truncation for every program) [proved]** [fix a-M1 = b-m5].

(a) *Deterministic.* For any two configurations Y, Y′ (all matrices) and the same x⁰:
`|S(Y) − S(Y′)| ≤ ‖V(Y) − V(Y′)‖_F ≤ Q(Λ(Y) + Λ(Y′))·√n·max_ℓ‖Y_ℓ − Y′_ℓ‖_op`,
with Q a polynomial depending on (𝒫, profile of order 1).

(b) *Truncation.* Let W̃ be F1 8.2's coupled truncation (independent, mean 0, variance 1/n, |√nW̃_e| ≤ n^{δ₃}, moments
≤ 2ν_k). If ν_k < ∞ for some k ≥ 8q(K + 2)/δ₃ [fix2 a-r2], then
`‖ |S(W) − S(W̃)| ‖_{L^{2q}} ≤ Cn^{-K}`.

*Proof.*

(a) Induction over instructions, writing D_x := |x(Y) − x(Y′)|.
- MatMul y = Y_ℓx: y − y′ = Y_ℓ(x − x′) + (Y_ℓ − Y′_ℓ)x′, so D_y ≤ ‖Y_ℓ‖D_x + ‖Y_ℓ − Y′_ℓ‖_op√nΛ_vec(Y′). The
  transpose is the same.
- Nonlin and OuterNonlin: apply the mean value theorem coordinatewise between x(Y) and x(Y′). All arguments are
  ≤ max(Λ_vec(Y), Λ_vec(Y′)), so D_y ≤ C(Λ(Y) + Λ(Y′))^dΣD_x. The OuterNonlin cross terms cost n^{-1}‖·‖₁ ≤ n^{-1/2}|·|,
  as in A Lemma 3(a).
- No bootstrap is needed, since both endpoints' sup norms enter.

(b) [fix4 R2 g1] F1 8.2's construction has W_e − W̃_e = (W_e − T_e)1_{B_e} + (T_e − W̃_e), with |T_e| ≤ n^{-1/2+δ₃} < |W_e|
a.s. on B_e and P(B_e) ≤ ν_kn^{-kδ₃}. Hence
`‖W − W̃‖_F² ≤ Σ_{e∈𝓔}(4(|W_e|² + |T_e|²)1_{B_e} + 2|W̃_e − T_e|²) ≤ Σ_{e∈𝓔}(8|W_e|²1_{B_e} + 2|W̃_e − T_e|²)`.
Hölder per entry (with L := |𝒲|, so |𝓔| = Ln²) gives
`E[(Σ_{e∈𝓔}|W_e|²1_{B_e})^{p}] ≤ (Ln²)^p max_e (E|W_e|^{4p})^{1/2} P(B_e)^{1/2} ≤ L^p ν_{4p}^{1/2} ν_k^{1/2} n^{p − kδ₃/2}`.
The recentring and rescaling term satisfies |W̃_e − T_e| ≤ Cn^{-1/2−(k−3)δ₃} deterministically (F1 8.2), contributing
O(n^{1/2−(k−3)δ₃}) in every L^p. So, with p = 2q (4p = 8q ≤ k), ‖‖W − W̃‖_F‖_{L^{4q}} ≤ Cn^{1/2−kδ₃/(8q)}.
Then (a), Hölder, and A Lemma 2 for Λ(W), Λ(W̃) give ‖|S(W) − S(W̃)|‖_{L^{2q}} ≤ Cn^{1+δ−kδ₃/(8q)} ≤ Cn^{-K}. ∎

This replaces the claim "W = W̃ off an event of probability n^{-K}", which F1 withdrew (Phase 4, D5). F1 proved the L^p
form only for T1.

**Theorem T (transport for non-degenerate programs) [proved].**

*Hypotheses.* (H1)–(H3) hold (ψ ∈ C^∞, constants using the profile up to K₀ = 2P + 3), with ν_k < ∞ for k ≤ k₀.
𝒫 is a frozen non-degenerate program (Def. 2.2), with λ̊ > 0.

*Conclusion.* For every q ≥ 1, r ≥ 1, δ > 0 and K > 0 there is an x⁰-event 𝓑 with P(𝓑) ≤ Cn^{-K}. For x⁰ ∉ 𝓑
there is a coupling of Law(S(W) | x⁰) and Law(S(G) | x⁰) with
`‖ |S(W) − S(G)| ‖_{L^q} ≤ Cn^δ`.
The same holds in L^r over x⁰, with the independent coupling on 𝓑.

*Constant* [fix a-M8]. C = C(q, r, δ, K, 𝒫, profile up to order K₀, λ̊, (W_n)_n), where (W_n)_n is the entry-law
sequence. The dependence on (W_n) enters only through:
- the G2 bounds along Y_s and the moments of Λ (A Lemma 2), whose s-uniformity comes from the diagonal argument and is
  therefore a statement about the fixed sequence;
- (ν_k)_{k≤k₀}, through F1 8.2, Latała and Talagrand.

The constant is uniform over all sequences with the same (ν_k) only if G2's and (A0)'s constants are; the givens do not
say this. Both G10 and RED's induction hypothesis use one fixed sequence, so this is enough.

*The coupling* is the composite of five pieces:
1. S(W) ↔ S(W̃): F1 8.2's coupling on one probability space, with L^{2q} cost n^{-K} (Lemma TRUNC; not "equal off an
   event") [fix a-M1];
2. S(W̃) ↔ S(Y_{1−τ}) on one probability space (Y_{1−τ} = √(1−τ)W̃ + √τG);
3. S_s ↔ S_s + εZ at s ∈ {0, 1−τ}, on one probability space;
4. an optimal W_q plan π_{x⁰} between μ^ε_0(x⁰) and μ^ε_{1−τ}(x⁰), whose cost the AGS flow bounds (F1 8.4a(ii));
5. Y_0 = G.

*Measurable selection and gluing* [fix a-M7].
- Pieces 1–3 and 5 are explicit maps on common probability spaces, so their conditional laws given x⁰ are measurable
  kernels (disintegration).
- Piece 4 is a measurable selection x⁰ ↦ π_{x⁰} of optimal plans (Villani 2009, Cor. 5.22). It applies because
  x⁰ ↦ (μ^ε_0(x⁰), μ^ε_{1−τ}(x⁰)) is measurable into the space of laws.
- [fix2 a-r5] Glue on the extended Polish spaces X⁰ × ℝ^{n_S}, using the *unconditional* gluing lemma (Villani 2003, *Topics in Optimal Transportation*,
  Lemma 7.6; unnumbered Gluing Lemma in Villani 2009 Ch. 1).
  - The joint couplings are Law(x⁰) ⊗ π_{x⁰} for piece 4 and the explicit couplings of pieces 1–3 and 5.
  - Each has x⁰ as a common coordinate, with the same marginal Law(x⁰) and the x⁰-coordinates equal almost surely.
  - The glued measure keeps the x⁰-coordinates equal along the chain.
  - Its disintegration in x⁰ gives, for almost every x⁰, a coupling of μ_W(x⁰) and μ_G(x⁰) with the required
    conditional marginals. The conditional L^q triangle inequality then holds for almost every x⁰.

*Proof.*
0. **The x⁰-event** [fix a-M2 = b-m6]. 𝓑 := 𝓑_χ ∪ 𝓑_Λ ∪ 𝓑_tr, where:
   - 𝓑_χ := {∫_0^1p_s(x⁰)ds > n^{-2qK′}} with p_s(x⁰) := P(χ(Y_s) < 1 | x⁰) and K′ := K + 1 (step 4);
   - 𝓑_Λ := {𝓜(x⁰) > n^{δ}}, where
     𝓜(x⁰) := ∫_0^1E[Ξ_s^{2q} | x⁰]ds + E[Q(Λ(W̃) + Λ(Y_{1−τ}))^{2q}(‖W̃‖ + ‖G‖)^{2q} | x⁰];
   - 𝓑_tr := {E[|S(W) − S(W̃)|^{2q} | x⁰] > n^{-2qK+K}}.

   *Probabilities.*
   - Jensen and A Lemma 2 (uniform in s) give E[𝓜^m] ≤ C_mn^{δ/2} for every m. Markov with m := ⌈2(K + 1)/δ⌉ gives
     P(𝓑_Λ) ≤ n^{-K}.
   - Markov and Lemma TRUNC(b) give P(𝓑_tr) ≤ n^{-K}.
   - P(𝓑_χ) ≤ n^{-K} as in step 4.

   So P(𝓑) ≤ 3n^{-K}. All conditional moments below are bounded for x⁰ ∉ 𝓑. The main terms and remainders (§7.3–7.4)
   need nothing here: on supp χ their bounds are deterministic.
1. **Truncation.** For x⁰ ∉ 𝓑_tr, ‖|S(W) − S(W̃)|‖_{L^{2q}(·|x⁰)} ≤ n^{-K+K/(2q)} by Lemma TRUNC(b). LOC is applied
   with W̃.
2. **Cut.** By Lemma TRUNC(a) with Y = W̃ and Y′ = Y_{1−τ}, using ‖W̃ − Y_{1−τ}‖_op ≤ √τ(‖W̃‖ + ‖G‖):
   |S(W̃) − S(Y_{1−τ})| ≤ Q(Λ(W̃) + Λ(Y_{1−τ}))√(nτ)(‖W̃‖ + ‖G‖). For x⁰ ∉ 𝓑_Λ its conditional L^{2q} norm is
   ≤ √(nτ)n^{δ/(2q)} ≤ n^{δ/2+δ/(2q)}. No segment and no λ̄ are involved.
3. **Smoothing** (F1 8.4a(i)): cost Cn^{δ₂}.
4. **Transport** (F1 8.4a(ii)): W_q(μ^ε_0, μ^ε_{1−τ}) ≤ ∫_0^{1−τ}sup_φ E⟨Ṡ_s, φ_ε(S_s)⟩ds. By §7:
   - main terms: ∫n^{(3−p)/2+δ/2}(1 + (1−s)^{-(p−1)/2})ds ≤ Cn^{δ/2}(log n·1_{p=3} + (τn)^{(3−p)/2}) ≤ Cn^{δ/2}log n;
   - remainders ≤ n^{-1};
   - the (1−χ)-term: by §7.1 and Hölder in s (exponents r₁ for the s-weight, 2q for E[Ξ_s^{2q}|x⁰]^{1/(2q)}, 4q for p_s^{1/(2q)}),
     ∫_0^1‖Ṡ_s‖_{L^{2q}(·|x⁰)}p_s^{1/(2q)}ds ≤ √n·‖s^{-1/2} + (1−s)^{-1/2}‖_{L^{r₁}(ds)}·𝓜(x⁰)^{1/(2q)}·(∫p_s ds)^{1/(4q)}.
     Here 1/r₁ = 1 − 1/(2q) − 1/(4q) > 1/2 (so the s-weight is in L^{r₁}) needs q ≥ 2 (take q ≥ 2 w.l.o.g.; W_q is
     monotone in q), and the p-factor uses ∫p_s² ≤ ∫p_s. For x⁰ ∉ 𝓑_Λ ∪ 𝓑_χ
     this is ≤ Cn^{1/2+δ/(2q)−K′/2} ≤ 1. Fubini and Markov give P(𝓑_χ) ≤ n^{2qK′}sup_sP(χ(Y_s) < 1) ≤ n^{-K}
     (LOC(ii) with exponent 2qK′ + K). This uses no grid in s, unlike F1 8.9(1).
5. **Triangle inequality** for x⁰ ∉ 𝓑. On 𝓑, use the independent coupling [fix2 a-r4]:
   `‖1_𝓑‖S − S′‖_{L^q(·|x⁰)}‖_{L^r(x⁰)} ≤ P(𝓑)^{1/(2r)}‖|S(W)| + |S(G)|‖_{L^{max(q,2r)}} ≤ Cn^{-K/(2r)}n^{1/2+δ}`.
   This uses moments of order max(q, 2r) from A Lemma 2, which k₀ covers. K ≥ r(1 + 2δ) makes it O(1). ∎

**Corollary G10 (every program) [proved].**

*Hypotheses.* (H1)–(H3), any NE⊗OR⊤ program 𝒫: MatMul in both orientations with arbitrary reuse (tied weights,
backprop through the same W, W φ(W x), chains), Nonlin, OuterNonlin and Avg. Initial scalars are deterministic, or
random with Õ(n^{-1/2}) deviation (A Lemma 8).

*Conclusion.* For every finite q, `W_q(Law V_n, Law(n iid rows of the joint ket)) = Õ(n^{-1/2})` in G10's metric
d = n^{-1/2}‖·‖_F.

*Proof.* Strong induction on the number of instructions N.
- If 𝒫 has no MatMul, V is a function of x⁰ only, and G1 applies (the W- and G-runs coincide).
- Otherwise:
  - Freeze: d(V, V̊) = Õ(n^{-1/2}) (B Lemma F).
  - Reduce 𝒫̊ to 𝒫_red: Õ(1) in Frobenius, hence Õ(n^{-1/2}) in d. This uses the induction hypothesis on prefixes
    (Lemma RED(b)).
  - [fix4 R2 m4] *Column count preserved.* Freezing removes only Avg instructions (which produce scalars, not vectors),
    and RED replaces each redundant MatMul by one linear Nonlin. Hence V_𝒫, V_{𝒫̊}, V_{𝒫_red} and V′ all have the same
    number of columns a (in one-to-one correspondence), so all four laws live on ℝ^{n×a} with the same metric d.
  - [fix4 R2 m4] *Quantifier order and post-processing.* Given target q ≥ 1 and δ > 0, apply Theorem T to the
    non-degenerate program 𝒫_red (RED(a)) at exponent **2q** (in place of q, with r = 2q over x⁰ and δ/2 in place of δ)
    to obtain one glued coupling of (x⁰, S(W), S(G)) with ‖|S(W) − S(G)|‖_{L^{2q}} ≤ Cn^{δ/2}. Every vector of 𝒫_red is
    Φ(x⁰, S) with Φ W-free, and
    [fix a-M7] `|Φ(x⁰, S) − Φ(x⁰, S′)| ≤ Q(Λ_vec(x⁰, S) + Λ_vec(x⁰, S′))|S − S′|`.
    This is the coordinatewise mean value theorem, with OuterNonlin cross terms costing n^{-1/2}·√n (A Lemma 3(a)).
    The constant involves only Λ_vec, a function of (x⁰, S), since T's coupling lives on the S-space. Λ_vec has Õ(1)
    moments under each marginal (A Lemma 2, applied at exponent δ/2), so Cauchy–Schwarz on that fixed 2q-coupling gives
    ‖d(V_red(W), V_red(G))‖_{L^q} = n^{-1/2}‖|Φ(x⁰, S(W)) − Φ(x⁰, S(G))|‖_{L^q} ≤ Cn^{-1/2+δ}.
  - G1 for 𝒫_red (Gaussian matrices) against iid ket rows. These are 𝒫̊'s and 𝒫's ket rows (RED(a), freezing).
  - Conclude by the W_q triangle inequality. ∎

**Corollary (T1/T2 without (H_ψ′)) [proved].** F1's Theorem V′ holds for every ψ that is C^∞ in its first argument
with polynomially bounded derivatives (constants use the profile up to K₀) [fix b-m4]. Neither σ_ψ > 0 nor (H_ψ′) is assumed.
- If σ_ψ = 0, RED replaces z = Wᵀa by 0 at cost ‖W‖|a| = Õ(1). G10 for the prefix (h = Wx, a = ψ(h, e)) is G3 or the
  induction.
- If σ_ψ > 0, LOC replaces the small-ball argument of F1 8.9: λ_min K^U = n^{-1}|a|² ≥ σ_ψ²/2 on supp χ.

This covers, for example, ψ that vanish on an interval, which F1 8.9a excludes.

### 9. Status, inputs, and what a referee should check

| item | status |
|---|---|
| Choice (A) (§1.2) | argument |
| Lemma RED (reduction, induction on length), Example 2.3 | proved |
| Lemma LOC (cutoff: deterministic bounds, P(χ < 1) ≤ n^{-K} uniformly in s, derivative bounds); Lemma DISP | proved |
| Lemma ℓ¹; Lemma NF (a)–(f): exact normal frame, kernel, Gram ⪰ nΩ^{-c}, Hessians, normal components, ν-derived bounds | proved; [num] chk.py |
| Lemma TC (frame-family closure); Lemma PV (pure families, frame directions) | proved; [num] chk2.py |
| Lemma GF (Gaussian-tangent covariance (a), mixed (b), ℓ¹-forms (c), tame operators (d)); Corollary 5.3 | proved; [num] chk.py, chk2.py |
| Lemma PB (pull-back, ‖D^iA‖_op ≤ Ω^c for every program) | proved |
| §7 main terms and remainders with cutoff | proved, given F1 3.3, 3.4, 8.4a, 8.4b, 8.7a, 8.7c (procedure), 8.7e [fix4 R3 G-5] |
| Lemma TRUNC (full-matrix perturbation; L^p truncation for every program) | proved |
| Theorem T; Corollary G10; T1/T2 without (H_ψ′) | proved from the above and the inputs below |

**Inputs** [fix4 R2 m5, R3 G-5, R4 N1, R5 Lemma P].
- **Givens (PROMPT §3):** G1 (Gaussian W_q rate), G2 (L^p scalar rate, used along Y_s uniformly in s via the diagonal
  argument of A Lemma 2 and for augmented programs), and TP4b Lemma 4.9.2 (𝒫 = ∅, a priori coordinate moments, used via
  A Lemma 2 and B Lemma F; caveat: TP4b proves Lemma 4.9.2 for OuterNonlin of order r ≥ 2 via a brief adaptation of
  TP3b, while PROMPT §3 lists it as a given). G3 is mentioned only optionally in the T1 corollary.
- **Internal lemmas (all included in this bundle):** A Lemmas 1–4, 7 (general-family form), 8; B Lemma F (general
  programs; B Lemma P is not used by Part I, and C Lemma 3.1 is illustrative only — NF(b) proves the kernel/spectral
  bound directly); Part II (F1) Prop 8.11, Lemmas 3.3, 3.4, 8.2 (L^p construction), 8.4a, 8.4b, 8.7a, 8.7c (procedure),
  8.7e, 8.8 (conditions (F2), (F3); (F2) via PV(iii)) [fix5 R6 m5].
- **External classical results** (book/paper numbering unverified against the original texts except AGS 8.3.1, whose
  hypotheses are verified in F1 8.4a):
  - Nualart (2006), *The Malliavin Calculus and Related Topics* (2nd ed.): Prop 1.2.1 (closability, via F1 8.7e),
    Props 1.3.2/1.3.3 (commutation and product rule for δ), Thm 1.4.1 (hypercontractivity), §1.5 Meyer continuity of δ
    (𝔻^{i+1,q}(H) → 𝔻^{i,q}, q > 1, dimension-free; cited as Thm 1.5.1, Props 1.5.4/1.5.7, numbering unverified);
  - AGS (2008), Thm 8.3.1 (converse part; narrow continuity and velocity integrability checked in F1 8.4a);
  - Latała (2005), Thm 2 (numbering unverified);
  - Talagrand's convex concentration inequality, via Ledoux (2001), Cor 4.10 (numbering unverified);
  - Horn–Johnson (2nd ed.), Thm 4.5.9 (Ostrowski's theorem; numbering unverified);
  - Villani (2009), Cor 5.22 (measurable selection of optimal plans) and Villani (2003), Lemma 7.6 (gluing lemma)
    (numbering unverified).

**What a referee should check first.**
1. **GF(a), OuterNonlin step.** The quadratic-form computation with ⊗_lM^{(l)} and the "own blocks" Schur step. These
   are where non-row-locality is paid for. The numerics are flat in n, but a 300-sample Monte Carlo is crude.
2. **PB(c) via (∗), rules 7ᵀ and 8.** Rule 3 no longer admits two common factors; ∇J[F^{(e)}] is handled by (∗), whose
   terms are rule-7ᵀ or rule-8 families.
3. **Corollary 5.3(iii) and GF(c)/(c′).** Every Faà di Bruno term has the deterministic or (E) block E_e, so the
   restricted GF(c) applies. The all-(G) case enters only D^iÑ at the O(1) scale, now proved for all i ≤ 2P + 2 by
   Lemma HS-cov, (B-HS) and the Faà di Bruno counting for N·g(NᵀN) [fix2 R1].
4. **LOC(iii) for c_op.** The threshold θ_op is n-independent, and the bound uses Talagrand for W̃ (bounded entries
   after 8.2), not for W.
5. **RED(b).** The induction is on the instruction count of the frozen program. The prefix inherits (H1)–(H3), and G10
   is applied to the prefix with the same entry laws. Using it at width n with constants uniform in n is what G10's
   "Õ" provides.
6. **§7.3** [fix3 5] inherits 8.7c's term bookkeeping.
   - 8.7c's former [calc] step is proved in F1 as it stands here; §7.3's transcription and exponents were re-checked
     in the P443 referee rounds (R2, R6) [fix5 R6 S1].
   - The only structural changes from F1 are the R-dimensional frame and the χ-factors in ζ_e. Neither changes the
     counting: a normal slot costs n^{-δ₂}M^c, and a χ-derivative costs nothing (a-C1).

7. **Lemma TRUNC and step 0 of Theorem T.** The x⁰-event 𝓑 = 𝓑_χ ∪ 𝓑_Λ ∪ 𝓑_tr and the Hölder exponents in step 4.

#### 9.1 Referee round 1: fixes

Tags in the text name each fix ("a-" = REF_F4a, "b-" = REF_F4b), using each report's own item numbers. The fix
request's "b-m1 (k₀)", "b-m3 ((H3))" and "b-m4 (HS)" are REF_F4b's m3, m4 and m1.

| item | fix | where |
|---|---|---|
| a-M1 = b-m5 | Lemma TRUNC: full-matrix perturbation and the L^p truncation; the withdrawn "equal off an event" removed | §8 |
| b-m3 (k₀) | k₀ includes ⌈8q(K + 2)/δ₃⌉ = O(qK/δ²) [fix3 4] | §8, Moment order |
| a-M2 = b-m6 | x⁰-event 𝓑 = 𝓑_χ ∪ 𝓑_Λ ∪ 𝓑_tr, which covers the (1−χ) term, the cut, W ↔ W̃ and Ṡ_s | §7.1, §8 step 0 |
| a-M3 | Ż characterised by Gaussian IBP; the false "zero ket has zero partials" removed | §2, RED(a) |
| a-M4 | Example 2.3 now uses d_α = sin(x⁰_α)·mean((x⁰)² − 1), with det K̊-deficit ≍ n^{-1} | §2 |
| a-M5 = b-M1 | at least one 𝔉 factor per rank-one term; linearity in v_e; ν-derived directions via rule 8 | §5.1, §7.3 |
| a-M6 | explicit χ̃ (no function of λ̄) | §6 |
| a-M7 | Λ_vec; Lipschitz constant uses only Λ_vec(x⁰, S); measurable selection and gluing | §1.1, §8 |
| a-M8 | constants depend on the entry-law sequence | §8, Constant |
| a-M9 | x^{2k−m} weights bounded by Hölder, never by Λ^{2k} | §3, LOC(iii) |
| a-C1 | per-e divergence; the only e-sum is the slot-0 frame bound | §7.3 |
| a-minor | k includes ⌊log₄L⌋ + 1 | §3 |
| b-rule7 | different β-slots via A Lemma 4's ℓ¹ Cauchy–Schwarz | §5.1 rule 7 |
| b-rule3 | rule 3 restricted; rule 3ᵀ | §5.1 |
| b-M2 | rule 7ᵀ, used in PB(c) | §5.1, §6 |
| b-M3 | GF(a) OuterNonlin rewritten; ‖E𝒜𝒜ᵀ‖ ≤ n^{1−|L′|}Ω^c | §5.2 |
| b-M4 | GF(c) needs one deterministic or (E) argument; (c′) with the WᵀWx counterexample; uses checked | §5.2 |
| b-M5 | P_N and ∇J[·]ᵀ in GF(d); identity (∗); PB(c) and Cor 5.3(i) re-checked | §5.2, §5.3, §6 |
| b-m1 (HS) | HS norm in PB(d) for D_fP_N | §6 |
| b-m2 | rule 8 (small families) | §5.1, §7.3 |
| b-m4 ((H3)) | ψ ∈ C^∞; constants use the profile up to 2P + 3 | §1.1, §8 |
| b-§4 | Cor 5.3(iii) via ‖(NᵀN)^{-1/2}‖² | §5.3 |

*Note.*
- a-M8 is closed as a statement of dependence. Uniformity over entry-law sequences with equal (ν_k) would need G2 and
  (A0) to be uniform, which the givens do not say. G10 does not need it.

#### 9.2 Referee round 2: fixes (tags "[fix2 …]")

| item | fix | where |
|---|---|---|
| R1 (both referees) | (B-HS) added to Lemma ℓ¹ with the pattern count (n^{2−d} weighted; Σ_α‖∇^{j−1}u_α‖²_HS slot) and flattened operator norms for compositions. Lemma HS-cov replaces (c′)'s proof. The consequence for Ñ is proved for all i ≤ 2P + 2. GF(d)'s P_N generator cites it. | §4 Lemma ℓ¹; §5.2 (c′), (d) |
| a-r1 | ξ includes the forward family (Ẑ^{Wx})_x of the same matrix | §2 RED(a) |
| a-r2 | TRUNC(b): "for some k ≥ 8q(K + 2)/δ₃", exponent kδ₃/(8q) | §8 |
| a-r3 | k₀ includes k_Λ for step 0's Markov step | §8, Moment order |
| a-r4 | step 5 uses moments of order max(q, 2r); K ≥ r(1 + 2δ) | §8 step 5 |
| a-r5 | gluing on X⁰ × ℝ^{n_S} with the unconditional gluing lemma, then disintegration | §8 |
| b-r1 | rule 7ᵀ, different β-slots: rule 7's ℓ¹ step | §5.1 |
| b-r2 | PB(c): ∇²S[E, F_v] is direction-only (PV(ii)), pure only for E = E_e | §6 |


#### 9.3 Fix-2 transcription check: fixes (tags "[fix3 …]")

| item | fix | where |
|---|---|---|
| 1 (GF(c), mixed case) | (B-HS′): one slot contracted with h gives HS ≤ CΛ^d\|h\| (j ≥ 2 for Q_r and weighted forms; k ≥ 1 vector-valued), proved by the pattern count and depth induction. GF(c) is now restricted to j ≥ 2 and proved by HS-cov plus (B-HS′). Its uses are re-checked. | §4 Lemma ℓ¹; §5.2 (c) |
| 2 | GF(d)'s P_N bullet cites the consequence for Ñ, not (c′) | §5.2 (d) |
| 3 | (B-HS): the j = 1 bare vectors via (B∞); instruction types (Nonlin, OuterNonlin, MatMul/input selections, frozen Avg) | §4 Lemma ℓ¹ |
| 4 | round-1 table: k₀ entry now 8q | §9.1 |
| 5 | check item 6 updated: 8.7c checked by REF_F1b, §7.3 by REF_F4b | §9 |

### 9.4 Referee round 3 (fix4): fixes

Tags `[fix4 <ref>]` mark each repaired passage from the P443 five-referee report. The re-referee (R6, R7) found no
new error; its residual bookkeeping and wording items are fixed under `[fix5 R6 …]` / `[fix5 R7 …]`.

| item | where | how fixed |
|---|---|---|
| R1 N-2 | Part I §4, Lemma NF(f) | Replaced false ∇^b(NᵀN)^{-1/2} = O(n^{-1/2−b/2}Ω^c) by the exact Faà di Bruno rate O(n^{-1}Ω^c) (attained at q = 1) and re-derived ‖∇^bÑ‖ ≤ n^{-1/2}Ω^c via Leibniz. |
| R1 G-2 | Part I §5.2, Lemma GF(a),(b),(d) | Extended GF(a)/(b) to W-free maps (e.g. ψ-partials) and proved GF(d) for OuterNonlin Jacobians ∇_SG(S) and transposes (∇_SG(S))ᵀ (all orders c ≥ 1, all-Ĝ and mixed) via Faà di Bruno, Lemma HS-cov and (B-HS′); added Gram-block K_{aa′}I and right-to-left conditioning. |
| R1 C-1 | Part I §5.3, Cor 5.3(i),(iii) | Proved Cor 5.3(iii) for all 0 ≤ i ≤ P via Leibniz on ÑᵀV_e = (NᵀN)^{-1/2}(NᵀV_e), explicitly handling Ĝ-derivatives of the Y-dependent frame directions inside ∇^{|C|}V_e[Ĝ_C] (by Q_r∘S ≡ 0 + GF(c)) and contraction of U into ∇^{|B|}Nᵀ[Ĝ_B]; cited GF(d) (not PB(d)) in 5.3(i). |
| R1 L-1 | Part I §3, Lemma LOC(iii) | Proved ‖D^i∂_e^jc_op‖ ≤ (1 − s)^{i/2}C(k, i, j, L)θ_op for all i, j ≥ 0 via the cyclic rank-one trace factorisation T = n^{-1}Π_r(B_r)_{b_{r−1},a_r} (plus trace bound at j = 0, i = 1 and σ_s^{2i} = (1 − s)^in^{-i} cancelling n^{s_2}). |
| R1 N-1 | Part I §4, Lemma NF(d) | Split bare terms ⟨∇^{j−1}u_b[h_{−l}], h_{l,y_a}⟩ into l ∈ {1, 2} (Cauchy–Schwarz + (B2)) and l ≥ 3 (ℓ¹/ℓ^∞ Hölder + (B1) at order j − 1 ≥ 2). |
| R1 G-1 | Part I §5.2, Lemma GF(b) | Bounded Hadamard products of two (E)-factors by independence across disjoint Ĝ-sets: E\|v ⊙ w\|² = Σ_αEv_α²Ew_α² ≤ E\|v\|²·E\|w\|² ≤ Ω^c. |
| R1 G-3 | Part I §5.2, Lemma GF(d) | Replaced λ_min ≥ Ω^{-c} by σ_min ≥ Ω^{-c} (i.e. ‖M^{-1}‖_op ≤ Ω^c), since 𝓛 is non-symmetric. |
| R1 R-1 | Part I §2, Lemma RED(b) | Explained that \|d_a\| is a function of V_{<a}(M) alone, so applying the prefix G10 hypothesis separately at each exponent p ≥ 1 gives ‖\|d_a\|‖_{L^p} = Õ(1) without needing a simultaneous coupling across p or a. |
| R1 ℓ-1 | Part I §4, Lemma ℓ¹ | Added (B1′) (‖∇^jG[h_1..h_j]‖_1 ≤ CΛ^d‖h_1‖_1Π_{l≥2}‖h_l‖_∞ for all j ≥ 1) to statement and proof (OuterNonlin and compositions). |
| R1 ℓ-2 | Part I §4, Lemma ℓ¹ | Wrote out the three-way pattern split (own-only diagonal selection, β-only Frobenius, mixed α-slice selection × β-Frobenius) for the flattened operator norm of OuterNonlin factors A_B. |
| R1 S1 | Summary; Part I §0, §1.1, §9 | Marked claims from files absent from the bundle (O_obstructions, F3, D, F2, REF_*, CITATIONS.md, TP4B_CHECK.md) as external and not used by G10; marked unverified book/paper numbers explicitly as "numbering unverified". |
| R2 g1 | Part I §8, Lemma TRUNC(b); Part II §8.2 | Restored the \|T_e\|²1_{B_e} term (4(\|W_e\|² + \|T_e\|²)1_{B_e} ≤ 8\|W_e\|²1_{B_e} since \|T_e\| < \|W_e\| a.s. on B_e) and the L^p and max_e factors. |
| R2 m1 | Part I §6, §7.3 | Stated that finite-dimensional δ is local (F1 8.7e) and Meyer is applied to u = ζ_eAV_e supported in supp χ ⊂ U_1 where χ̃ ≡ 1 and D^kχ̃ ≡ 0, so Dχ̃ never enters. |
| R2 m2 | Part I §6, Lemma PB(d) | Restricted scope explicitly to U_1 ⊃ supp χ (noting extension to supp χ̃ via (1 − s)^{j/2} in LOC(iii)); wrote out the N·∇((NᵀN)^{-1/2})[h]c HS bound at i = 1; gave a complete proof for all 1 ≤ i ≤ P via the Ĝ-trick, Leibniz, GF(a) and GF(d). |
| R2 m3 | Part I §8, Constants | Explained why c_* is independent of k (LOC(i) M-exponent 1; LOC(iii) M-exponent 0 for c_op and Ω^c-exponents for c_∞, κ), making P → c_* → (δ₃, δ′) → k non-circular. |
| R2 m4 | Part I §2 Lemma RED(a); §8 Cor G10 | Stated that column count a is preserved one-to-one by freezing and RED, and made the quantifier order (q → 2q → Theorem T coupling at (2q, r = 2q, δ/2) → Cauchy–Schwarz with Λ_vec) explicit. |
| R2 m5 | Part I §9, Inputs & Final status | Aligned the two input lists (givens, internal bundle lemmas, external classical results); F1 Lemma 8.8 added in fix5. |
| R2 m6 | Part I §7.3 | Clarified "(F3)" as "(F1 Lemma 8.8, condition (F3))". |
| R3 G-1 | Part II Statement block, 8.3(i), 8.4c, 8.6(d), 8.7c, 8.8′, 8.9, 8.10 | Tracked explicit Ω- and remainder exponents c_IBP(P), c_rem(P, κ), c_Ω = 3κ + 1; eliminated 8.7c's dropped n^δ via Minkowski in L^q (q ≥ 2); replaced the two false 8.9 inequalities by the true norm forms ‖λ_*^{-1}‖_{L^r}, ‖λ̄^{-1}‖_{L^r} ≤ C_rn^{2κ(δ₄+δ′)} and ‖Ω^c‖_{L^r} ≤ C_{c,r}n^{c·c_Ω(δ₄+δ′)}; set δ₄ = δ′ := δ/(16P·c_tot(P)) in 8.10 and verified every exponent closes. |
| R3 G-2 | Part II Statement block, 8.9(1)(a), 8.10 | Proved G2 uniformity in s ∈ [0, 1] along Y_s across all grid points s_k by the diagonal argument (cf. A Lemma 2), and corrected constants to depend on (W_n)_n through G2 for T1 with ψ ≠ id (and only on (ν_k)_{k≤k₀} for ψ = id). |
| R3 G-3 | Part II header, Statement block, 3.1, Cor V′, 8.2, 8.10 | Replaced all load-bearing citations to absent D_dependent_both.md with direct MVT / Part I Lemma TRUNC(a), fixed the dropped \|T_e\|²1_{B_e} term and restored the √n factor in 8.2's Lipschitz bound. |
| R3 G-4 | Part II 8.5′(iv), 8.6(d), 8.7d(3),(5) | Corrected 8.6(d)'s D_f(ννᵀ) claim (O(√(1 − s)Ω^c), not O(n^{-1/2})), and wrote out the full higher-order inductions for 8.5′(iv), 8.6(d) (D^rJᵀ, D^bΓ₀, D^mν, D^kΓ̄^{-1}, D^iA for all 1 ≤ i ≤ P), and 8.7d(5) (ν-derived W and D^c⟨ν, W⟩ for all c ≤ P). |
| R3 G-5 | Part I §7.3, §9; Part II Statement block, 8.7 Inputs, 8.7e, 8.10, 8.12 | Removed stale citations to deleted 8.7b, Phase-4 text, and "Conditioning" of 8.7c (replaced by actual items 3.3, 3.4, 8.2, 8.4a, 8.4b, 8.7a, 8.7c procedure, 8.7e, Prop 8.11); removed Prop. 1.5.8 and unified Meyer's citation (numbering unverified). |
| R3 G-6 | Part II Statement block Cor V′; §5 Cor V′ | Restricted Corollary V′ explicitly to e initial (or built from initial vectors and Gaussian matrices independent of W) and later instructions using only initial vectors and Gaussian matrices, deferring general multi-matrix programs to Part I Cor G10. |
| R3 G-7 | Part II Statement block, 8.10 | Updated k₀ to max(2q(P + 2), 4, ⌈8q(K + 2)/δ₃⌉, ⌈(2K + 2κ + 2)/δ₄⌉, k_{G2}) (and max(2q(P + 2), 4, ⌈8q(K + 2)/δ₃⌉) for ψ = id). |
| R3 cosmetic | Part II 8.3(i), 8.4c | Restricted 8.3(i)'s \|q_a\| bound to a ≥ 1; replaced A Lemma 1's n^δ clash in 8.4c with Latała's E‖W̃‖_op ≤ C(ν₄). |
| R4 GAP-1 | Appendix A §5 Lemma 7; Part I §7.2 | Restated A Lemma 7 for arbitrary smooth families (F_e) with polynomially bounded derivatives (taking F_e = ∂_eH as the gradient special case) and explicit bounds for truncated Setup 2.6.4 entries. |
| R4 GAP-2 | Part I §7.2, §7.3; Appendix A §5 Lemma 7 | Moved ξ_{e,p} inside E[ξ_{e,p}∂_e^{p−1}F_e(Y_s)] and stated that ξ_{e,p} is W̃_e-measurable (deterministic given W̃, so Dξ_{e,p} = 0, and bounded a.s. by truncation). |
| R4 N1 | Summary §3; Part I §9 Inputs; Appendix A §0.3 | Reconciled provenance of (A0) = TP4b Lemma 4.9.2 across all three locations and recorded the r ≥ 2 OuterNonlin TP3b-adaptation caveat in Part I §9 Inputs. |
| R4 N2 | Appendix A Lemma 2 | Replaced unnecessary continuity in t with finiteness at fixed n and stated that Lemma 2 applies to any Setup 2.6.4 sequence (including W̃ and its interpolation). |
| R5 Lemma P | Part I §9 Inputs; Appendix B heading, §3 difference calculus & Lemma P | Stated standing hypotheses (i)–(iii) and added the Wᵀ-MatMul rule to B Lemma P; removed unused B Lemma P from Part I's Input list. |
| R5 C-scalars | Appendix C Cor 3.4, Lemmas 5.1 & 6.1, Thm B, §9 | Added explicit independence of initial scalars from 𝒲 (e.g. deterministic c₀) to Cor 3.4, Lemmas 5.1 and 6.1, and added Step 0 to C Thm B reducing arbitrary initial scalars to deterministic c₀ via A Lemma 3(b) + C Lemmas 5.1–5.3 (keeping G2 unused). |
| R5 (H2) | Part I §1.1 (H2); Appendix B Lemma F | Explained reduction of iid N(0, Σ⁰) initial rows to iid N(0, 1) via the linear Nonlin x⁰ = x̃⁰(Σ⁰)^{1/2}, and noted Lemma 4.9.2 covers MatMul outputs via an identity Nonlin. |

**Final status** [fix4 R2 m5, R1 S1, R3 G-5]. Theorem T and Corollary G10 rest on the exact input list above:
- **Givens (PROMPT §3):** G1, G2, and TP4b Lemma 4.9.2 (𝒫 = ∅; r ≥ 2 caveat noted above);
- **Internal bundle lemmas:** A Lemmas 1–4, 7, 8; B Lemma F; F1 Prop 8.11, Lemmas 3.3, 3.4, 8.2, 8.4a, 8.4b, 8.7a,
  8.7c (procedure), 8.7e, 8.8;
- **External classical results:** Nualart (2006) Props 1.2.1, 1.3.2, 1.3.3, Thm 1.4.1 and §1.5 Meyer continuity of δ
  (Thm 1.5.1, Props 1.5.4/1.5.7, numbering unverified); AGS (2008) Thm 8.3.1 (hypotheses checked in F1 8.4a); Latała
  (2005) Thm 2 (numbering unverified); Talagrand via Ledoux (2001) Cor 4.10 (numbering unverified); Horn–Johnson
  Thm 4.5.9 (numbering unverified); Villani (2009) Cor 5.22 and Villani (2003) Lemma 7.6 (numbering unverified).

(Historical referee logs REF_F4a/b and external check logs CITATIONS.md, TP4B_CHECK.md are not in this bundle and carry
no evidential weight here.)

**Open.** None for G10 under (H1)–(H3). The only route-specific loss is n^δ (Õ). Exact n^{-1/2} without the δ would
need P = ∞ and δ′ = 0, which this route does not give.

---

# Part II. Theorem V′: the transport proof for WᵀWx, T1, T2 (cited by Part I)

*Source: F1_stein.md*

## F1 — z = WᵀWx and T1 z = Wᵀψ(Wx): Stein / transport at full rate

Status tags: **[proved]** complete here from cited inputs; **[calc]** explicit computation, not every line written;
**[open-tech]** precisely stated technical lemma with a proof plan, not proved; **[num]** numerical check.
Inputs: A_lindeberg.md (Lemma 4 frame bounds, Lemma 7 interpolation identity, Λ of §0.2), C §2 (FSWW Prop 3.1, only
for the rejected §2 route), G1, G2. [fix4 R3 G-3] External note D_dependent_both.md is not in this bundle; its uses in
3.1, 8.2 and Corollary V′ are replaced by direct bounds / Part I Lemma TRUNC(a). Numerics scripts and earlier referee
logs (REF_F1*.md, CITATIONS.md) are not in this bundle.

### Main result (Phase 4 statement block; proof in §8 with the Phase 4–5 and fix4 repairs)

**Theorem V′ [proved; external book/paper numbering unverified except AGS 8.3.1 — see 8.4a, 8.7e] [fix4 R3 G-5].**
*Hypotheses.*
(a) W ∈ ℝ^{n×n} has independent entries with E W_ij = 0, E W_ij² = 1/n, E|√nW_ij|^k ≤ ν_k for all k (Setup 2.6.4;
    not identically distributed; Rademacher ±n^{-1/2} and other lattice laws included). G has iid N(0,1/n) entries.
(b) x ∈ ℝⁿ has iid N(0,1) entries; e = (e_α)_{α≤n}, e_α ∈ ℝ^{a₀}, is independent of W and G (initial vectors or
    vectors computed without W); (x, e), W, G independent. For T1 moreover sup_α E|e_α|^p ≤ C_p for every p, and the
    averages n^{-1}Σ_α(1 + |e_α|)^c are within Õ(n^{-1/2}) of constants in every L^p (true for program vectors: TP4b
    Lemma 4.9.2 and G1/G2) [Phase 5, REF_F1b B3].
(c) ψ : ℝ × ℝ^{a₀} → ℝ is jointly C^∞ with polynomially bounded partials (Setup 2.6.4; needed for G2), and
    |∂_t^kψ(t,u)| ≤ C_k(1 + |t| + |u|)^κ for k ≤ 2P + 2; the constants depend only on these C_k and on G2's constant for ψ.
(d) σ_ψ² > 0, where σ_ψ² is the Avg limit (G2) of n^{-1}|ψ(Wx, e)|².
(e) (H_ψ′) of §8.9: a per-row small-ball bound for ψ(·, e_α) on a fraction c₀ > 0 of rows (exponent θ, constant C_ψ).
    For ψ = id (z = WᵀWx), (c)–(e) hold automatically (σ_ψ = 1, θ = c₀ = 1).
*Conclusion.* Put S(Y) := (Yx, Yᵀψ(Yx, e)) ∈ ℝ^{2n} and |·| the Euclidean norm. For every q ≥ 1, δ > 0, K > 0 there
is an (x, e)-event 𝓑 with P(𝓑) ≤ C n^{-K} (it contains {max_j|x_j| > n^{δ′}}, {s_x ∉ [½, 2]}, the e-events of (b)
and the small-ball and mean events of 8.9), and for (x, e) ∉ 𝓑 a coupling of Law(S(W) | x, e) and Law(S(G) | x, e)
with `‖ |S(W) − S(G)| ‖_{L^q} ≤ C n^{δ}`, i.e. `W_q^{Eucl}(Law(S(W) | x,e), Law(S(G) | x,e)) ≤ C n^{δ}`.
The same bound holds in L^r over (x, e) for every r < ∞, 𝓑 included (trivial coupling on 𝓑).
*Constants* [fix4 R3 G-1, G-2, G-7]. For T1 (ψ ≠ id),
`C = C(q, r, δ, K, (ν_k)_{k ≤ k₀}, (C_k)_{k ≤ 2P+2}, κ, a₀, θ, c₀, C_ψ, σ_ψ, (W_n)_n)`,
where dependence on the entry-law sequence (W_n)_n enters only through G2 in 8.9(1)(a) (via the diagonal argument;
uniformity over all laws with equal (ν_k) holds if G2's constant is uniform). For ψ = id, G2 is not used
(μ(s) = s_x² directly) and C depends on the entry laws only through (ν_k)_{k ≤ k₀}. Parameters (§8.10):
P := ⌈12/δ⌉, δ₂ := δ/2, δ₃ := δ/(8P), δ₄ = δ′ := δ/(16P·c_tot(P)), and
`k₀ = max(2q(P + 2), 4, ⌈8q(K + 2)/δ₃⌉, ⌈(2q(K + κ + 2) + 1)/δ₄⌉, k_{G2})` (for ψ = id:
`k₀ = max(2q(P + 2), 4, ⌈8q(K + 2)/δ₃⌉, ⌈(2q(K + 1) + 1)/δ₄⌉)`), where k_{G2} is the moment order G2 needs, at the
exponent 8.9(1)(a) uses, for the program of T1 along Y_s; finite under Setup 2.6.4 [fix5 R7 G-7].
*Inputs* [fix4 R3 G-3, G-5]. G1, G2, A Lemmas 1, 2, 4, 7, Part I Lemma TRUNC(a) (or direct MVT in 3.1/8.2), Nualart
(2006) Prop 1.2.1 (closability), Prop 1.3.3, Thm 1.4.1 (Nelson hypercontractivity) and §1.5 Meyer continuity of δ
(cited as Thm 1.5.1, Props 1.5.4/1.5.7; numbering unverified, see 8.7e), AGS (2008) Thm 8.3.1 (hypotheses checked in
8.4a), Talagrand's concentration inequality (Ledoux 2001, Cor. 4.10; numbering unverified), Latała (2005, Thm 2;
numbering unverified).

**Corollary V′ (G10 for z = WᵀWx, T1 and T2)** [fix4 R3 G-6, G-3]. For the programs (i) h = Wx, z = Wᵀh; (ii) T1:
h = Wx, a = ψ(h, e), z = Wᵀa; (iii) T2 = T1 with W and Wᵀ exchanged; where **e is initial (or built from initial
vectors and Gaussian matrices independent of W, obeying (b))** and each program is followed by **any instructions using
only initial vectors and Gaussian matrices (no further non-Gaussian matrices)** (general multi-matrix programs are
covered by Part I, Corollary G10):
`W_q(Law V_n, Law(n iid rows of the joint ket)) = Õ(n^{-1/2})` for every finite q, in G10's metric d.
*Route.* d = n^{-1/2}·(Euclidean norm on the n×a array), so Theorem V′ gives d-distance Õ(n^{-1/2}) between the W-run
and the G-run of S. The program's vectors are Π-Lipschitz functions of (x, e, S) (direct MVT / Part I Lemma TRUNC(a),
with Π = Λ(W) + Λ(G) having polynomial moments in both runs), and later W-free instructions (using only Gaussian
matrices and initial vectors) are handled by C Lemma 5.4. G1 gives Õ(n^{-1/2}) for the all-Gaussian G-run against iid
ket rows; the W_q triangle inequality concludes (proof of Corollary V′ in §5, with Theorem V′ in place of Theorem V).
For T1 the hypotheses (c)–(e) are imposed; (e) covers backprop ψ(h, u) = f(h)u with Gaussian u and f any of
id, polynomials, tanh, tanh′, sigmoid′, GELU′, SiLU′ (Lemma 8.9a and its corollary).

### 0. Verdict

1. **FSWW / Föllmer route (§1–2): exact structure verified, obstruction made exact, route rejected.**
   PHASE2 fact 2 is true with an explicit remainder (Lemma 1.1): for S̃ = (h, z − x),
   `E[S̃′ − S̃ | W] = −N^{-1}(ΛS̃ − (0, x⊙d))`, Λ = diag(I, 2I), d_β = Σ_α(W_αβ² − 1/n); for (h, T) the regression is
   exactly linear (R = 0) and Cov(h, T) = 0, Cov(T) = s_x²I + xxᵀ/n − 2diag(x²)/n for **every** entry law.
   The kernel obstruction is **not a non-Gaussian effect**: the Stein kernel has the Wishart fluctuation with HS ≍ √n for
   Gaussian W too (§2.1). For Gaussian W the fluctuation splits *exactly* into a part independent of (S, Z) plus HS Õ(1)
   (Lemma 2.2), so E[·|F_t] kills it; for non-Gaussian W the needed estimate is
   `‖E[(τ(W) − Σ)Z | F_t]‖_{L^p} ≲ n^δ(1 + b_t^{-1})` for all t (Prop 2.3, sharp requirement: an a priori bound
   b_t^{-k} gives only n^{-1/(2k)}). Comparing this functional with the Gaussian case by Lindeberg costs b_t^{-3}
   (skewed) / b_t^{-4} (symmetric) [heur, Prop 2.3]. So the route needs a posterior-level universality statement;
   not pursued further.
2. **New route (§3–5): transport from Law S(W) to Law S(G) directly, along Y_s = √s W + √(1−s) G, with integration by
   parts in the interpolation's own Gaussian component.** It never compares S with a Gaussian vector, so the Wishart
   kernel never appears: the variance terms cancel identically and only entry cumulants of order ≥ 3 remain. Each
   cumulant term is a tensor `K = Σ_e ξ_e ⊗ ∂_e^{m_i}S` paired with derivatives of the test field; A's frame bounds give
   `‖K‖_HS = Õ(n^{(3−p)/2})` for **every program** (Lemma 4.2), and each derivative is moved onto the Gaussian component
   at cost (1−s)^{-1/2} times the inverse square root of the carré-du-champ matrix. For T1 this matrix factorises
   exactly, `n^{-1}Σ_e ∂_eS ∂_eSᵀ = L_ψ C_ψ L_ψᵀ` (Lemma 4.3), with nonzero spectrum ≥ min(s_x², |a|²/n)/(1+‖Ψ′Y‖)²
   — the one null direction is the exact identity ⟨x, z⟩ = ⟨h, ψ(h)⟩. The s-integral is Õ(1) (log n from p = 3, the
   other orders decay), after the affordable cut τ = n^{-1+δ} of D (O-d).
3. **Theorem V′ (statement block at the top; proof §8, Phases 3–5)**: for z = WᵀWx with Setup 2.6.4 entries (±1
   included) and for T1 under (H_ψ′), conditionally on (x, e) off a small event: `W_q^{Eucl}(Law S(W), Law S(G)) ≤ Cn^{δ}`
   for all q, δ, hence T1, T2 and WᵀWx at Õ(n^{-1/2}) in every W_q by G1. It bypasses Lemma L and Prop R of D.
4. **Program structure is used, as it must be** (F3's abstract counterexample): the order-p terms with no
   φ-derivative are `Σ_e ξ_{e,p} ∂_e^p S`, bounded by A's frame bound (iii); F3's input m₃(M)𝟙 violates the scalar frame
   bound and the same term then has norm ≍ |κ₃|√n — the method reproduces F3's gap (§6.1).
5. **General programs (§6.2)**: Lemmas 4.1, 4.2 and the k = 0 terms hold verbatim for every program (A Lemma 4). The
   one new program-dependent input is a lower bound on the nonzero spectrum of the carré-du-champ matrix
   C(V) = n^{-1}Σ_e ∂_eV∂_eVᵀ along the program (a Malliavin nondegeneracy, the analogue of FSWW's Σ†). For T1/T2 it is
   explicit; in general it is the open item, and FSWW's leverage trick handles one pulled-back slot but not several.

No counterexample: every check is consistent with G10 for WᵀWx (§1.3).

### 1. Exact structure for ψ = id

Condition on x throughout (x ⊥ W). Entries W_αβ independent, mean 0, variance 1/n, E|W|^k ≤ ν_k n^{-k/2}. h := Wx,
z := WᵀWx = Wᵀh, column c_β, h^{[β]} := h − x_βc_β, s_x² := |x|²/n, N := n².

**Lemma 1.1 (Hoeffding structure, regression) [proved].**
(a) `z = x + x⊙d + T`, d_β := Σ_α(W_αβ² − 1/n), `T_β := Σ_α Σ_{k≠β} W_αβW_αk x_k = ⟨c_β, h^{[β]}⟩`.
h and x⊙d have Hoeffding order 1, T is homogeneous of order 2 (products of two distinct entries).
(b) `E‖x⊙d‖² = n^{-1}Σ_β x_β² Σ_α n(E W_αβ⁴ − n^{-2}) ≤ (ν₄ − 1)s_x²`; zero for ±1 entries.
(c) Cov(h, T) = 0; Cov(h) = s_x²I; `Cov(T) = s_x²I + n^{-1}xxᵀ − 2n^{-1}diag(x²)` — independent of the entry laws.
(d) Entry-resampling pair (e uniform over the N entries, W′ = W with entry e redrawn independently): for S̃ := (h, z − x),
`E[S̃′ − S̃ | W] = −N^{-1}(ΛS̃ + R)`, Λ = diag(I_n, 2I_n), R = −(0, x⊙d), ‖R‖_{L^p} = Õ(1); for S := (h, T),
R = 0 and Λ commutes with Cov S.
*Proof.* (a) z_β = Σ_α W_αβ Σ_k W_αk x_k; split k = β. (b) independence over α. (c) different Hoeffding orders are
orthogonal; E T_β² = Σ_α E W_αβ² E(h_α^{[β]})² = (|x|² − x_β²)/n; for β ≠ γ the only pairing in
E[W_αβW_αkW_α′γW_α′l] with k ≠ β, l ≠ γ is α = α′, l = β, k = γ, giving Σ_α n^{-2}x_βx_γ. (d) with E_e = integration
over entry e, `E[F′ − F | W] = N^{-1}Σ_e(E_e − I)F` and Σ_e(E_e − I)F^{(k)} = −kF^{(k)} on Hoeffding order k (D O-b). ∎
PHASE2 fact 2 is therefore correct (Λ = diag(1, 2); R = −(0, x⊙d), zero for symmetric two-point laws).

**1.2 Gaussian side [proved, D Lemmas 1–2].** For G: z_G = x|h_G|²/|x|² + P^⊥G̃ᵀh_G with G̃ ⊥ h_G, and
(h, T) ≈ N(0, s_x²I)⊗N(0, s_x²I) at Euclidean Õ(1). Note ⟨x, z⟩ = |h|² for **every** matrix (exact quadric).

**1.3 Consistency checks (no counterexample) [calc].** For ±1 entries, E|T|² is law-independent (c); the marginal of T_β
has excess kurtosis 3(m₄ − 1)/n vs 6/n for Gaussian (difference O(n^{-1}) per coordinate, Euclidean O(n^{-1/2}) in
aggregate); third cumulants κ(h_α,h_α,T_β) = 2x_βs_x²/n coincide with the Gaussian ones up to O(μ₃); the O-c identity
⟨x, T⟩ = |h|² − |x|² is the exact quadric and costs O(1). F3's abstract gap needs an input outside the program class.

### 2. The FSWW / Föllmer route and its exact obstruction

Notation of C §2: F_t = e^{-t}S + b_tΣ^{1/2}Z, b_t := (1 − e^{-2t})^{1/2}, ρ_t as in FSWW (3.3); by Tweedie
`ρ_t(y) = Σ^{1/2}(∇log p_t(y) + Σ^{-1}y)` (p_t the density of F_t) — the score discrepancy of F_t.

**Lemma 2.0 (matrix-Λ score identity) [calc].** If E[D | W] = −λΛS with Λ ≻ 0 symmetric commuting with Σ, then
FSWW Lemma 3.1 holds with D_t ⊗ D_t^{⊗(k−1)} replaced by (Λ^{-1}D_t) ⊗ D_t^{⊗(k−1)} and kernel
`τ(W) := (2λ)^{-1}E[Λ^{-1}DDᵀ | W]`, `E τ = Σ` (exchangeability gives E[DDᵀ] = λ(ΛΣ + ΣΛ) = 2λΛΣ). The Fang–Koike
antisymmetry step uses only E⟨Λ^{-1}D, φ(S′) + φ(S)⟩ = 0 and λE⟨S, φ(S)⟩ = ½E⟨Λ^{-1}D, φ(S′) − φ(S)⟩; I did not
re-derive the chaos expansion. Not used below.

**2.1 The kernel fluctuation exists for Gaussian W [proved].** One move e = (i,j), D := W′_e − W_e:
ΔS = D(x_je_i ; h_ie_j + x_jW_iᵀ) (+ D² x_j e_j in z). The z–z block of τ is
`τ_zz = ¼Σ_{ij}(W_ij² + 1/n)(h_ie_j + x_jW_iᵀ)(h_ie_j + x_jW_iᵀ)ᵀ`, whose dense part ¼Σ_i(Σ_j(W_ij²+1/n)x_j²)W_iᵀW_i
≈ ½s_x²WᵀW has fluctuation ½s_x²(WᵀW − I), ‖·‖_HS ≍ √n — for every entry law, Gaussian included. Likewise the h–z
block contains ½s_x²W (HS ≍ √n). The Malliavin–Stein kernel for Gaussian W has the same form. So any bound that
Jensens the kernel to W (FSWW (3.5), Ledoux–Nourdin–Peccati W₂ ≤ ‖τ − Σ‖) is ≍ √n even for Gaussian W, where the truth
is Õ(1): O-b is an artefact of comparing S with N(0,Σ) through a W-measurable kernel, not of non-Gaussianity.

**Lemma 2.2 (Gaussian decorrelation is exact) [proved].** G iid N(0,1/n) ⊥ x. Put M := GP^⊥ (P^⊥ = I − x̂x̂ᵀ),
v := Mᵀh, ĥ := h/|h|, M̃ := (I − ĥĥᵀ)M. Then (i) `GᵀG = x|h|²xᵀ/|x|⁴ + (xvᵀ + vxᵀ)/|x|² + vvᵀ/|h|² + M̃ᵀM̃`;
(ii) M̃ᵀM̃ is independent of (h, v), hence of S = (h, x|h|²/|x|² + v) and of any Z ⊥ G;
(iii) `GᵀG − I = (M̃ᵀM̃ − E M̃ᵀM̃) + B`, `‖B‖_HS = Õ(1)`; similarly G = hxᵀ/|x|² + ĥvᵀ/|h| + M̃ for the h–z block.
*Proof.* (i) G = hxᵀ/|x|² + M, hᵀM = vᵀ, M = ĥvᵀ/|h| + M̃, ĥᵀM̃ = 0. (ii) M ⊥ h (jointly Gaussian, uncorrelated);
given h, M = G′P^⊥ with G′ iid, and ĥᵀG′ ⊥ (I−ĥĥᵀ)G′; G′ᵀQG′ has the same law for every rank-(n−1) projection Q, so
M̃ᵀM̃ = P^⊥G′ᵀ(I−ĥĥᵀ)G′P^⊥ is independent of h, and of v = |h|P^⊥G′ᵀĥ. (iii) E M̃ᵀM̃ = (1 − 1/n)P^⊥; the rank-≤4 terms
have HS ≤ |h|²/|x|² + 2|v|/|x| + |v|²/|h|² = Õ(1). ∎
So for Gaussian W, E[(τ − Σ)Z | F_t] = E[B̃Z | F_t] with ‖B̃‖_HS = Õ(1), and the FSWW integral is Õ(1). [calc: the
full kernel is GᵀCG with row weights plus localized parts; each extra piece has HS O(1) or rank ≤ 2 (REF_F1 §5).]

**Prop 2.3 (what the route needs for non-Gaussian W) [heur; REF_F1 §5].** (Phase 4 note: the Lindeberg line below
drops prefactors; with the n^{-1/2} of the q = 4 term restored the symmetric case gives n^{-1/4}, matching A Thm A1
(k* = 4), so the stated rates n^{-1/8} / n^{-1/6} and their ordering are not reliable. Only the qualitative conclusion
"Lindeberg on this functional does not reach n^{-1/2}" is claimed.) In FSWW, the kernel term enters
`∫₀^∞(1 − e^{-2t})‖ρ_t‖_p² dt` with weight `e^{-4t}‖E[A_tZ | F_t]‖_p²`, A_t := (truncated kernel) − Σ. Moves are all
truncated for t ≤ c/n (|Σ^{-1/2}D| ≍ n^{-1/2}), so the Jensen bound ‖A_t‖_HS² ≍ n costs ∫_{1/n}^{∞}e^{-4t}n dt ≍ n:
the loss sits at t = O(1), not at small t. Jensen is affordable on [0, n^{-1+2δ}] (cost n^{2δ}). A full-rate proof
needs, for t ≥ n^{-1+2δ}, `‖E[A_tZ | F_t]‖_p ≤ Cn^δ(1 + b_t^{-1})` (any bound C b_t^{-k} gives Euclidean n^{(1−1/k)/2},
i.e. n^{-1/(2k)} in d). Gaussian IBP in Z gives the exact form
`E[AZ | F_t] = −b_t(∇a_t + a_t∇log p_t)(F_t)`, `a_t(y) := E[A | F_t = y]`, and the L² dual
`‖E[AZ | F_t]‖_2 = sup{E⟨A(W), M(e^{-t}S(W))⟩_HS : M = E[Φ(· + b_tZ)Zᵀ], E|Φ(F_t)|² ≤ 1}`.
*Lindeberg on this functional [calc]:* the order-q term is Σ_e κ_{q,e}⟨A, ∇^{q}M[(∂_eS)^{⊗q}]⟩ + …, HS-paired:
|·| ≤ ‖A‖_HS ‖Σ_e κ_{q,e}(∂_eS)^{⊗q}‖_HS ‖∇^qM‖_HS ≈ √n · n^{(2−q)/2}·√n-type · b^{-q}: O(b^{-3}) (q = 3), O(b^{-4})
(q = 4). With Jensen below t₁: cost n t₁ + t₁^{-3} (symmetric entries) ⇒ Euclidean n^{3/8}, d-rate n^{-1/8}; skewed:
n^{-1/6}. The sup over M can align with A when F_t nearly determines W (O-c), so HS pairing is not wasteful at small
b: a proof needs posterior-level universality of E[A | F_t] (an MMSE statement at O(1) precision in n² dimensions).
**Route rejected.** §3 avoids A altogether.

### 3. Transport along the matrix interpolation

Fix x (and e), deterministic for this section. Y_s := √s W + √(1−s) G, s ∈ [0,1], G iid N(0,1/n) ⊥ W.
S(Y) := (Yx, Yᵀψ(Yx, e)) ∈ ℝ^{2n} (ψ = id: S = (Yx, YᵀYx)); a := ψ(h, e), Ψ′ := diag ∂₁ψ(h, e), h := Yx.
μ_s := Law S(Y_s). Index e = (i, j) for entries (no clash with the input vector e: write ε for it if needed).

**3.1 Cut [proved]** [fix4 R3 G-3]. τ := n^{-1+δ} (the value used throughout §8). ‖Y_{1−τ} − W‖_op ≤ (1 − √(1−τ))‖W‖_op + √τ‖G‖_op = Õ(√τ), so
`‖S(W) − S(Y_{1−τ})‖ ≤ ‖ΔY‖_op(|x| + |a|) + ‖Y‖_op CΠ^κ‖ΔY‖_op|x| = Õ(√(τn)) = Õ(n^{δ/2})` (direct MVT / Part I Lemma
TRUNC(a), with Π := Λ(W) + Λ(Y_{1−τ}) from A §0.2 covering both configurations). This is the main place the n^δ loss of
Theorem V′ comes from (besides maxima).

**3.2 Transport inequality [ext].** For s ∈ (0,1), Ṡ_s := Σ_e ∂_eS(Y_s)Ẏ_{s,e}, Ẏ_s = W/(2√s) − G/(2√(1−s)),
`v_s := E[Ṡ_s | S_s]`. For smooth compactly supported f, d/ds E f(S_s) = E⟨∇f(S_s), v_s(S_s)⟩, so (μ_s) solves the
continuity equation with velocity v_s, and (Ambrosio–Gigli–Savaré 2008, Thm 8.3.1, p > 1, μ_s narrowly continuous,
∫‖v_s‖_{L^p(μ_s)}ds < ∞) `W_p(μ_0, μ_{1−τ}) ≤ ∫₀^{1−τ}‖v_s‖_{L^p(μ_s)} ds`, with
`‖v_s‖_{L^p(μ_s)} = sup{E⟨Ṡ_s, φ(S_s)⟩ : φ ∈ C_c^∞(ℝ^{2n};ℝ^{2n}), ‖φ(S_s)‖_{L^{p′}} ≤ 1}` (density of C_c^∞ in
L^{p′}(μ_s)). Same statement as D (O-f); the difference is how the right side is bounded.

**Lemma 3.3 (weak velocity expansion) [proved from A Lemma 7].** Let P ≥ 3, φ ∈ C_c^∞,
F_e(Y) := ⟨∂_eS(Y), φ(S(Y))⟩. Then for s ∈ (0,1)
`E⟨Ṡ_s, φ(S_s)⟩ = Σ_{p=3}^{P} Σ_e E[ξ_{e,p} ∂_e^{p−1}F_e(Y_s)] + Σ_e E R_e`,
with ξ_{e,p} of A Lemma 7(b) (ξ_{e,3} = κ_{2,e}(s) = √s μ_{3,e}/4 deterministic; ξ_{e,p} a polynomial in b_e = √sW_e,
`|ξ_{e,p}| ≤ C_P(1 + |√nW_e|)^{P}n^{-p/2}`), and R_e finite sums of `η∫₀¹w(r)∂_e^{P}F_e(Ŷ^{(e)}(a_e + r′b_e))dr`,
`‖η‖_{L^q} ≤ C(P,q,ν_{(P+1)q})n^{-(P+1)/2}`.
*Proof.* E⟨Ṡ_s, φ(S_s)⟩ = Σ_e E[Ẏ_{s,e}F_e(Y_s)] (chain rule; S is a polynomial in Y on the support of φ∘S). A Lemma 7
uses of H only that f_e(y) := ∂_eH(Ŷ^{(e)}(y)) is a C^{P+1} random function independent of (W_e, G_e) with polynomially
bounded derivatives; f_e(y) := F_e(Ŷ^{(e)}(y)) has these properties, and f_e^{(m)}(Y_{s,e}) = ∂_e^mF_e(Y_s). ∎
The order-2 (variance) terms cancel exactly (κ_{1,e} ≡ 0): this is where the Wishart kernel of §2 disappears.

**3.4 Leibniz decomposition [proved].** ∂_e^{p−1}F_e = Σ ⟨∂_e^{m₀}S, ∇^kφ(S)[∂_e^{m₁}S, …, ∂_e^{m_k}S]⟩ over finitely many
(k; m₀..m_k) with m_i ≥ 1, Σm_i = p (Faà di Bruno; coefficients depend on p only). So
`Σ_e E[ξ_{e,p}∂_e^{p−1}F_e(Y_s)] = Σ_{(k;m)} c_{k,m} E⟨K_{k,m}(Y_s), ∇^kφ(S_s)⟩`,
`K_{k,m} := Σ_e ξ_{e,p} ∂_e^{m₀}S ⊗ ∂_e^{m₁}S ⊗ … ⊗ ∂_e^{m_k}S` (a (k+1)-tensor on ℝ^{2n}; slot 0 pairs with φ).
k = 0 occurs only with m₀ = p; for ψ = id it vanishes (S quadratic: ∂_e^mS = 0 for m ≥ 3, ∂_e²S = (0, 2x_je_j)).

### 4. The three estimates

**Lemma 4.1 (k = 0 terms) [proved].** `|Σ_e ξ_{e,p}⟨∂_e^pS(Y_s), φ(S_s)⟩| ≤ ‖Σ_eξ_{e,p}∂_e^pS‖·|φ|`, and by A Lemma 4(iii)
(deterministic, any configuration) `‖Σ_e ξ_{e,p}∂_e^pS‖ ≤ √(2n) CΛ^d ‖ξ_p‖₂`, `‖ξ_p‖₂ ≤ C n^{1−p/2} max_e(1+|√nW_e|)^P`.
Hence `|E⟨Σ_eξ_{e,p}∂_e^pS, φ(S_s)⟩| ≤ C n^{(3−p)/2} ‖Λ(Y_s)^d max_e(1+|√nW_e|)^P‖_{L^p}‖φ(S_s)‖_{L^{p′}} = Õ(n^{(3−p)/2})`
(A Lemma 2 for moments of Λ along Y_s; Y_s has Setup 2.6.4 entries with ν* = max(ν, Gaussian)). No (1−s) loss.

**Lemma 4.2 (HS coherence of cumulant tensors; every program) [proved].** For k ≥ 1:
`‖K_{k,m}‖_HS ≤ C n^{(3−p)/2} Λ^{d} max_e(1+|√nW_e|)^P` with C, d from A Lemma 4 (b_max = P).
*Proof.* Write u_e := ∂_e^{m₀}S, w_e := ∂_e^{m₁}S, y_e^{(l)} := ∂_e^{m_l}S (l ≥ 2). Then
`‖K‖_HS² = Σ_{e,f} ξ_eξ_f ⟨u_e,u_f⟩⟨w_e,w_f⟩Π_{l≥2}⟨y_e^{(l)},y_f^{(l)}⟩`
`≤ max|ξ|² (max_e‖y_e‖)^{2(k−1)} (Σ_{e,f}⟨u_e,u_f⟩²)^{1/2}(Σ_{e,f}⟨w_e,w_f⟩²)^{1/2}` (Cauchy–Schwarz over (e,f)).
`Σ_{e,f}⟨u_e,u_f⟩² = ‖Σ_e u_eu_eᵀ‖_HS² ≤ 2n‖Σ_e u_eu_eᵀ‖_op² = 2n B_{m₀}(S)²` with the frame constant of A §3,
B_b(S) ≤ 2n C²Λ^{2d} (A Lemma 4(iii)); max_e‖y_e‖ ≤ CΛ^d (A Lemma 4(i)). So ‖K‖_HS² ≤ C max|ξ|² Λ^{d′} n³,
max|ξ| ≤ Cn^{-p/2}max(1+|√nW_e|)^P. ∎
For T1 a direct case analysis (e_i-, e_j-, Y_i-type factors of ∂_eS, Schur's bound ‖(YYᵀ)^{∘c}‖_op ≤
(max_i|Y_i|²)^{c−1}‖YYᵀ‖_op) gives the sharper n^{-1/2} for p = 3, 4 when entries are identically distributed and x ⊥ W.
[num] f1/chk.py: ±1 entries, constant κ: ‖Σ_e n^{-3/2}(∂_eS)^{⊗3}‖_HS·√n = 19.2, 15.0, 11.1, 11.2 and
‖Σ_e n^{-2}(∂_eS)^{⊗4}‖_HS·√n = 17.0, 15.3, 13.4, 14.2 at n = 20, 40, 60, 80.

**Lemma 4.3 (carré-du-champ matrix of T1) [proved].** Γ₀(Y) := n^{-1}Σ_e ∂_eS(Y)∂_eS(Y)ᵀ. Then exactly
`Γ₀ = L_ψ C_ψ L_ψᵀ`, `L_ψ = [[I, 0], [YᵀΨ′, I]]`, `C_ψ = [[s_x² I, n^{-1} a xᵀ], [n^{-1} x aᵀ, (|a|²/n) I]]`
(blocks indexed (h, z)). C_ψ has a one-dimensional kernel spanned by (a, −x); eigenvalue s_x² + |a|²/n on the partner
direction (a, x)-type, s_x² on a^⊥ ⊕ 0 and |a|²/n on 0 ⊕ x^⊥. Consequently on range Γ₀ = L_ψ·range C_ψ:
`Γ₀ ⪰ λ_* Π_{range}`, `λ_* := min(s_x², |a|²/n)/(1 + ‖Y‖_op‖Ψ′‖_∞)²`, and every ∂_eS lies in range Γ₀.
The null direction is the exact identity ⟨x, Yᵀa⟩ = ⟨Yx, a⟩ (for ψ = id: ⟨x, z⟩ = |h|²): S(Y) lies on this hypersurface
for every Y.
*Proof.* DS(Y)[E] = (Ex, Eᵀa + YᵀΨ′Ex) = L_ψ(u, w) with (u, w) := (Ex, Eᵀa); for E = E_{ij}: u = x_je_i, w = a_ie_j, so
n^{-1}Σ_{ij}(u,w)(u,w)ᵀ = C_ψ. The 2×2 block of C_ψ on span{(a/|a|, 0), (0, x/|x|)} is
[[s_x², |a||x|/n], [|a||x|/n, |a|²/n]], of determinant 0; the other eigenvalues are read off. L_ψ^{-1} =
[[I,0],[−YᵀΨ′, I]]. ∂_eS = Γ₀-range since it is a column of DS. ∎
[num] f1/chk.py (±1, n = 40, ψ = id): ‖Γ₀ − LCLᵀ‖_max = 9e-16; eigenvalues 0 (once), then 0.138 ≥ λ_* = 0.081;
⟨x,z⟩ − |h|² = −4e-15.

*Lemmas 4.4, M and CM (Phase 2) are deleted [Phase 5, REF_F1b B7]: superseded by Lemma 8.9 (negative moments),
Lemmas 8.7a, 8.7c–e (integration by parts) and Lemma 8.4 (output smoothing; CM withdrawn).*

### 5. Theorem V

*Theorem V and its proof (Phase 2, modulo Lemmas M and CM) are deleted [Phase 5]: superseded by Theorem V′ (statement
block at the top, proof §8.10).*

**Corollary V′ (T1, T2 at full rate) [proved from Theorem V′, §8.10]** [fix4 R3 G-6, G-3]. For T1/T2 under Setup 2.6.4,
with e initial (or built from initial vectors and Gaussian matrices independent of W, obeying (b)) and any further
instructions using only initial vectors and Gaussian matrices (general multi-matrix programs are covered by Part I,
Corollary G10): W_q(Law V_n, iid ket rows) = Õ(n^{-1/2}) for every finite q. *Proof.* Measurable selection (Villani
2009 Cor 5.22; cf. C Cor 3.4) gives, conditionally on (x, e), a coupling of S(W) and S(G) with ‖S(W) − S(G)‖ = Õ(1) in
L^{2q}. V(Y) = [x, e, h, ψ(h,e), z] is a function of (x, e, S(Y)) with
‖V(W) − V(G)‖ ≤ (1 + CΠ^κ)‖S(W) − S(G)‖ (direct MVT / Part I Lemma TRUNC(a), Π := Λ(W) + Λ(G)); further W-free
instructions (using only Gaussian matrices and initial vectors) by C Lemma 5.4 at the endpoints; G1 for the all-Gaussian
run V(G). T2 is T1 with W replaced by Wᵀ (which satisfies the same Setup 2.6.4 hypotheses). ∎
This bypasses Lemma L/Prop R of D: no Gaussian approximation of S is ever needed, only of the Gaussian program (G1).

### 6. Scope

**6.1 Why the method does not prove F3's false abstract statement [calc].** With input u = m₃(M)𝟙,
m₃ := n^{-1/2}Σ_{e∈M}M_e³ (M a block of entries), the statistic C_β = m₃Σ_αW_αβ has ∂_e³C ∋ 6n^{-1/2}Σ_αW_αβ, so the
k = 0 term Σ_e ξ_{e,3}∂_e³C has coordinates ≍ |κ₃|·O(1) and Euclidean norm ≍ |κ₃|√n, with no (1−s) factor to integrate
away: the bound reproduces F3's gap. The scalar m₃ violates A's scalar frame bound |T₃(ξ)^c| ≤ CΛ^d‖ξ‖₂ (it gives
|κ₃| ≫ n^{-1/2}); program scalars (Avg) satisfy it. So Theorem V′ uses exactly the program structure that F3 shows is
necessary: A Lemma 4 (frame bounds) for the k = 0 terms and Lemma 4.2, and the program-specific Lemma 4.3.

**6.2 General programs [open].** The proof of Theorem V′ uses about the program only: (a) S is a smooth function of the
matrices with A Lemma 4 bounds (all programs); (b) the τ-cut (all programs, D O-d / O Lemma 3.2); (c) a lower bound
λ_* ≥ Λ^{-d} (in all L^r) on the nonzero spectrum of Γ₀ = n^{-1}Σ_e∂_eV∂_eVᵀ restricted to where the slots ∂_eV live;
(d) Lemmas M, CM (generic once (c) holds). Only (c) is program-specific. For T1/T2 it is Lemma 4.3. In general Γ₀ can
be near-singular (C Lemma 3.1(d): nearly collinear inputs, singular ket covariances). With one pulled-back slot the
leverage identity of C Lemma 3.2 makes the condition number irrelevant
(Σ_{e,f}⟨u_e,u_f⟩ n P_{ef} with P the projector onto range of [∂_eV]_e, Σ P_{ef}² = rank ≤ 2nM, gives the same n³
scale as Lemma 4.2); with k ≥ 2 slots the products P_{ef}^k lose a factor n^{(k−1)}·… and the bound degrades to
(1−s)^{-k/2}·O(1), which is not integrable for k ≥ 3. So the natural next lemma for G10 is: **(c) for every program, or
a leverage-type replacement of (c) for several slots.** Polynomial/smooth ψ needs no separate treatment (no Hoeffding
grading is used).

**6.3 Relation to earlier obstructions.** O-a (adapted couplings): the transport coupling is global (Benamou–Brenier),
not adapted. O-b: avoided (§2.1: the kernel is never formed). O-c: not felt (Lemma CM withdrawn; output smoothing 8.4 replaces it). O-d: used as
the cut. O-f: this is the velocity route of D; the missing step there ("conditional expectation must remove ‖DV[M_s]‖ ≍
√n") is replaced by the weak form + cumulant cancellation + IBP in the Gaussian component. A's route (a) loses at
n^{-1/6} because it smooths the test function at one fixed scale σ in output space and bounds ∇^kF_σ in operator norm;
here the smoothing scale √(1−s) varies along the path (only the first-order quantity ‖v_s‖ is integrated, ∫(1−s)^{-1}ds
= log), and derivatives are paired in HS norm with the coherent tensors of Lemma 4.2.

### 7. What a referee should check first

Superseded by the referee reports REF_F1.md and REF_F1b.md.

---------------------------------------------------------------------------------------------------------------------

## PHASE 3 ADDITIONS (new; supersede Lemmas M, CM, 4.4 and the proof of Theorem V above)

### 8.0 What changed

* **Lemma CM is replaced by output smoothing.** CM as stated (change of measure for one displaced entry) is not the
  right tool: for ±1 entries the per-entry route genuinely fails near s = 1 (8.1), and the output-space route needs exponential
  moments of a Skorokhod integral. The minimal fix is **one extra Gaussian smoothing of the output at scale
  ε = n^{-1/2+δ₂} per coordinate** (Euclidean cost Õ(n^{δ₂})): the Taylor remainders are then bounded without any
  Malliavin calculus, by ε^{-P} and an explicit Gaussian shift (Lemma 8.4), after truncating entries (Lemma 8.2) and ψ
  (Lemma 8.3). Lattice entries are harmless.
* **Lemma M is proved** for ψ = id and for T1 (8.5–8.8): exact iterated IBP identity, Meyer bounds (now Lemmas 8.7c–e), operator bounds on
  the pull-back A and its derivatives, HS bounds for all tensors that occur (derivative slots, normal slots).
  New point found while proving it: second derivatives ∂_e²S are **not tangent** to the hypersurface
  𝓗 = {⟨x,z⟩ = ⟨h,ψ(h)⟩}; their normal parts (size n^{-1/2}) are paid with the output smoothing (ε^{-1}·n^{-1/2} = n^{-δ₂}).
* **Negative moments of the smallest nonzero eigenvalue along Y_s are proved** (Lemma 8.9), under (H_ψ′) for T1.
* **Theorem V′ (8.10)**: the statement of Theorem V, now with a complete proof (modulo the cited Meyer inequality and AGS
  Thm 8.3.1). For T1 it adds hypothesis (H_ψ′) (per-row small ball of ψ(·,e_α) on a positive fraction of rows, 8.9).
* **Phase 4 (referee REF_F1 repairs, marked "[Phase 4, Dk]" below).** D1: Lemma 8.4b rewritten (the r = 1 case was
  false), 8.4c adapted. D2 + D3: new Lemmas 8.5′ (exact normal components) and 8.7c (IBP in frame form with
  re-splitting at use; only the common vector ν is ever frozen), which replace 8.7b and 8.8(ii)–(iv) in the proof.
  D4 + REF_F1 §3: §8.9 rewritten with (H_ψ′), the Bernstein split for ψ = id too, and the bad (x, e)-event.
  D5: profile order 2P + 2, Lemma 8.2 restated, 8.1 relabelled. (G-c) added to 8.11.
* **Phase 5 (second referee REF_F1b, items B1–B7).** B1: new χ in 8.3 and Lemma 8.3′ (ψ̃ inherits (H_ψ′)). B2: 8.7e
  (𝔻^{k,p} regularity via the regularised inverse; Meyer citation). B3: (x, e)-events and the moment hypothesis on e.
  B4: G2 applied to ψ and the s-grid in 8.9 (proved). B5: AGS hypotheses in 8.4a. B6: Lemma 8.7d (split coefficients,
  proved). B7: stale Phase 2 text and 8.7b, 8.8(ii)–(iv), 8.8′'s old argument deleted; Ω and τ harmonised.
* **General programs (8.11)**: the carré-du-champ matrix always factorises as 𝓛 C 𝓛ᵀ with 𝓛 unit-triangular and C the
  covariance of the stage-wise statistic (GX, GᵀU), so its nonzero spectrum is bounded below by the smallest nonzero
  eigenvalue of the **fixed-size** Gram matrices of the MatMul inputs (C Lemma 3.1(d)) divided by ‖𝓛^{-1}‖². That reduces
  the spectral question to a fixed-dimensional one. Two items stay open for general programs: (G-a) degenerate
  ket Grams (near-singular finite-n Grams; a max-leverage bound would suffice), (G-b) HS bounds for mixed-derivative
  slots ∂_f∂_eV when the program is not row-local.

Notation as in §3–4. σ_s := √((1−s)/n) and Y_s = √s W + σ_s γ, γ := √n G ∈ ℝ^{n×n} iid N(0,1). Malliavin calculus is in γ with W, x, e frozen (conditional on them); D_f := σ_s∂_f (f an entry), H :=
ℝ^{n²}. J := [∂_eS]_e : H → ℝ^{2n}, so DS = σ_sJ and the Malliavin matrix is 𝔐 = σ_s²JJᵀ = (1−s)Γ₀.
Q(h,z) := ⟨x,z⟩ − ⟨h,ψ(h,e)⟩, ν := ∇Q(S)/|∇Q(S)|, ∇Q = (−(a + Ψ′h), x) (ψ = id: (−2h, x)), |∇Q| ≥ |x|.
Constants C, d depend only on the parameters listed in each lemma; "Õ(1)" bounds hold in every L^r.

### 8.1 Why the per-entry change of measure fails for ±1 entries [calc; a statement about one method — Phase 4, D5]

Entry law at time s (unit scale u = √n y): p_s = ½(φ_ς(u−√s) + φ_ς(u+√s)), ς² = 1−s. Tweedie:
m̃_s(u) = E[√nẎ | √nY = u] = (tanh(√s u/ς²)/√s − u)/(2ς²) (direct computation). Any identity E[m(Y_e)F] = E[G_k(Y_e)∂_e^kF]
at the actual point needs the iterated antiderivatives G₁ = ∂_sP_s/p_s (continuity equation of the marginal) and
G₂ = −∂_sE[(u−U)_+]/p_s; at u = 0, ∂_sE[(−U)_+] = ½∂_sE|U| ≠ 0 while p_s(0) ≍ ς^{-1}e^{-s/2ς²}, so
E|G₂(U)|^q = ∞-like (≍ e^{(q−1)s/2ς²}) for q > 1 when ς² ≤ τ = n^{-1+δ}. Displaced-point versions (A Lemma 7
remainders) need the density ratio of N(√sW_e r′, ς²/n) to N(√sW_e, ς²/n), i.e. e^{c(1−r′)²s/ς²}: same blow-up. So any
remainder control must use smoothing from outside entry e.

### 8.2 Truncation of entries [proved]

**Lemma 8.2.** Fix δ₃ > 0, K > 0. There are independent W̃_e with mean 0, variance 1/n, |√nW̃_e| ≤ n^{δ₃} a.s., moments
≤ 2ν_k, coupled with W so that ‖ ‖S(W) − S(W̃)‖ ‖_{L^p} ≤ Cn^{-K}, C = C(K, p, δ₃, ν_{k(K,p,δ₃)}, profile).
[Phase 4, D5: the earlier claim P(W ≠ W̃) ≤ n^{-K} is false (W̃ is recentred and rescaled); only this L^p bound is used.]
*Proof.* [fix4 R3 G-3, R2 g1] B_e := {|√nW_e| > n^{δ₃}}, P(B_e) ≤ ν_k n^{-kδ₃}. Let T_e ~ L(W_e | B_e^c), coupled
maximally with W_e (T_e = W_e on B_e^c, and |T_e| ≤ n^{-1/2+δ₃} < |W_e| a.s. on B_e). m_e := E T_e, v_e := Var T_e:
|m_e| ≤ E|W_e|1_{B_e}/P(B_e^c) ≤ 2ν_k^{1/k}n^{-1/2}P(B_e)^{1−1/k}, |nv_e − 1| ≤ Cν_k n^{-(k−2)δ₃}.
W̃_e := (T_e − m_e)/(√n·√(v_e)). Then |√nW̃_e| ≤ n^{δ₃}(1 + o(1)) (rename δ₃), |W̃_e − T_e| ≤ Cn^{-1/2−(k−3)δ₃}
deterministically, and W_e − W̃_e = (W_e − T_e)1_{B_e} + (T_e − W̃_e) gives
`‖W − W̃‖_F² ≤ Σ_e(4(|W_e|² + |T_e|²)1_{B_e} + 2|W̃_e − T_e|²) ≤ Σ_e(8|W_e|²1_{B_e} + 2|W̃_e − T_e|²)`,
which has L^{2p} norm ≤ Cn^{1/2 − kδ₃/(4p)} (see Part I Lemma TRUNC(b)). Directly (or by Part I Lemma TRUNC(a), with
Π := Λ(W) + Λ(W̃)):
`‖S(W) − S(W̃)‖ ≤ CΠ^c(1 + ‖W‖_op + ‖W̃‖_op)√n‖W − W̃‖_F`
(since |h(W) − h(W̃)| ≤ ‖W − W̃‖_op|x| ≤ √nΠ‖W − W̃‖_F and |z(W) − z(W̃)| ≤ ‖W − W̃‖_op|a(W)| + ‖W̃‖_op CΠ^c|h(W) − h(W̃)|).
Hölder with k ≥ 4p(K + 2)/δ₃ (specifically k ≥ 8q(K + 2)/δ₃ at p = 2q) absorbs √n and Π^c and gives ‖|S(W) − S(W̃)|‖_{L^p} ≤ Cn^{-K}. ∎
The same applies to G (trivially) — not needed. From now on |√nW_e| ≤ n^{δ₃}.

### 8.3 Truncation of ψ [proved]

**Lemma 8.3 (ψ truncation) [proved; Phase 5, REF_F1b B1: χ is now strictly increasing].** R := n^{δ₄}. Fix
g₀ ∈ C^∞([0, ∞)), nonincreasing, g₀ = 1 on [0, 1], g₀(u) = e^{-4(u−1)} for u ≥ 3/2, g₀(u) ≥ e^{-4u}; put
χ(t) := sign(t)·R∫_0^{|t|/R}g₀(u)du. Then χ is C^∞, odd, strictly increasing, χ(t) = t on [−R, R], χ(ℝ) ⊂ (−2R, 2R)
(∫_1^∞g₀ ≤ ½ + e^{-2}/4 < 1), χ′(t) = g₀(|t|/R) ≥ e^{-4|t|}, |χ^{(k)}| ≤ C_k and |t χ^{(k)}(t)| ≤ C_kR for k ≥ 1
(u|g₀^{(k−1)}(u)| is bounded). Put ψ̃(t, e) := ψ(χ(t), e). Then
(i) [fix4 R3 cosmetic, G-1] |∂_t^kψ̃(t, e)| ≤ C_kR^κ(1 + |e|)^κ (k ≥ 0) and, for **a ≥ 1**,
    |q_a(t)| = |∂_t^a(tψ̃(t, e))| ≤ C_aR^{κ+1}(1 + |e|)^κ (each term of tψ̃^{(a)}(t) for a ≥ 1 contains a factor
    χ^{(m)}, m ≥ 1, and |tχ^{(m)}| ≤ C_mR; q_0 = tψ̃ is unbounded and never used), as 8.5′ and 8.6 need;
(ii) for Y ∈ {W, G} and every Y_s, S_ψ(Y) = S_ψ̃(Y) on {max_α|h_α| ≤ R}, whose complement has probability ≤ C_Kn^{-K},
    and ‖S_ψ(Y) − S_ψ̃(Y)‖_{L^p} ≤ Cn^{-K}.
*Proof of (ii).* h_α = ⟨Y_α, x⟩ has all moments O(1) (B Lemma LF); union bound over α. On the bad event Hölder with
‖Y‖_op(|ψ(h)| + |ψ̃(h)|) (polynomial moments). ∎
Theorem V′ for ψ̃ (constants polynomial in R) transfers to ψ by the triangle inequality. For ψ = id no truncation is needed.

**Lemma 8.3′ (ψ̃ inherits (H_ψ′)) [proved; REF_F1b B1].** If ψ satisfies (H_ψ′) (8.9) with (θ, c₀, C_ψ), then ψ̃
satisfies (H_ψ′) on the same good rows with θ′ := λθ, λ := (1 + 600C_ψ)^{-1}, and a constant C′_ψ = C(C_ψ) that does
not depend on R. (Without this, a zero of ψ(·, e_α) at χ's old constant values ±c could make ψ̃ ≡ 0 on {|t| ≥ 2R},
so λ_* = 0 with positive probability.)
*Proof.* Fix a good row α, |t₀| ≤ T, σ ∈ (0, 2], η ∈ (0, 1]; h := t₀ + σξ; write ψ for ψ(·, e_α). Since ψ̃ = ψ on
[−R, R], P(|ψ̃(h)| ≤ η) ≤ P(|ψ(h)| ≤ η) + P(|h| > R, χ(h) ∈ Z_η), Z_η := {R < |u| < 2R : |ψ(u)| ≤ η}. The first term
is ≤ C_ψe^{C_ψT²}η^θ/σ. The second is ≤ min(A, B):
A := P(|h| > R) ≤ 2e^{-(R−T)_+²/8} (σ ≤ 2).
B := P(χ(h) ∈ Z_η) ≤ sup_u p(u)·Leb(Z_η), p the density of χ(h): p(u) = φ_{t₀,σ}(v)/χ′(v), v = χ^{-1}(u), and
φ_{t₀,σ}(v)e^{4|v|} ≤ σ^{-1}e^{4|t₀| + 4|v−t₀| − (v−t₀)²/(2σ²)} ≤ σ^{-1}e^{4T + 8σ²} ≤ e^{32}σ^{-1}e^{4T}.
Leb(Z_η): cover {R ≤ |u| ≤ 2R} by at most 2R + 2 unit intervals I_k with centres |u_k| ≤ 2R + 1. The N(u_k, 1) density
is ≥ φ(½) > ⅓ on I_k, so (H_ψ′) with t₀ = u_k, T = 2R + 1, σ = 1 gives Leb(Z_η ∩ I_k) ≤ 3C_ψe^{C_ψ(2R+1)²}η^θ.
Hence B ≤ Ce^{4T}σ^{-1}Re^{9C_ψR²}η^θ (R ≥ 1).
Case T ≤ R/2: A ≤ 2e^{-R²/32} and min(A, B) ≤ A^{1−λ}B^λ ≤ C e^{-R²/64 + 9λC_ψR²}R^λe^{4λT}σ^{-λ}η^{λθ}; since
9λC_ψ ≤ 9/600 < 1/64, this is ≤ Ce^{4T}σ^{-1}η^{λθ} (σ^{-λ} ≤ 2σ^{-1}).
Case T > R/2: B alone, with R < 2T: ≤ Cσ^{-1}e^{(36C_ψ+6)T²}η^θ ≤ Cσ^{-1}e^{(36C_ψ+6)T²}η^{λθ}.
Both cases and the first term give C′_ψσ^{-1}e^{C′_ψT²}η^{λθ}. ∎

### 8.4 Output smoothing and the Taylor remainders [proved]

Fix δ₂ > 0, ε := n^{-1/2+δ₂}, Z ~ N(0, I_{2n}) independent of everything. μ_s^ε := Law(S_s + εZ).

**Lemma 8.4a (cost and transport).** (i) W_p(μ_s, μ_s^ε) ≤ ε‖|Z|‖_{L^p} ≤ C_pn^{δ₂}. (ii) For q ≥ 2,
`W_q(μ_0^ε, μ_{1−τ}^ε) ≤ ∫₀^{1−τ} sup{E⟨Ṡ_s, φ_ε(S_s)⟩ : φ ∈ C_c^∞, ‖φ(S_s + εZ)‖_{L^{q′}} ≤ 1} ds`,
φ_ε(y) := E_Zφ(y + εZ).
*Proof.* (i) Coupling S_s ↔ S_s + εZ. (ii) [Phase 5, REF_F1b B5: the hypotheses of AGS (2008) Thm 8.3.1, converse part,
checked one by one.] Fix q ≥ 2, 0 < a < 1−τ, I := (a, 1−τ).
(1) Narrow continuity in P_q: s ↦ Y_s is continuous in every L^p, and S is a polynomial (ψ = id), resp. a smooth
function with polynomially bounded derivatives (ψ̃), of Y; so s ↦ S_s + εZ is L^q-continuous and s ↦ μ^ε_s is
W_q-continuous on [0, 1−τ].
(2) Borel velocity: v^ε_s(y) := E[Ṡ_s g_ε(y − S_s)]/E[g_ε(y − S_s)], g_ε the N(0, ε²I) density; it is jointly continuous
on I × ℝ^{2n}, and v^ε_s(S_s + εZ) = E[Ṡ_s | S_s + εZ] (Z ⊥ (W, G)).
(3) Continuity equation: for f ∈ C_c^∞(ℝ^{2n}), d/ds E f(S_s + εZ) = E⟨∇f(S_s + εZ), Ṡ_s⟩ (differentiation under E;
Ṡ_s = DS(Y_s)[W̃/(2√s) − G/(2√(1−s))] is dominated on compact subsets of I by an integrable variable)
= E⟨∇f(S_s + εZ), v^ε_s(S_s + εZ)⟩ (tower property). Integrating against φ ∈ C_c^∞(I) gives
∂_sμ^ε + ∇·(v^εμ^ε) = 0 in 𝒟′(ℝ^{2n} × I).
(4) A priori integrability (a hypothesis of Thm 8.3.1, checked independently of the bound being proved): by Jensen
‖v^ε_s‖_{L^q(μ^ε_s)} ≤ ‖Ṡ_s‖_{L^q} ≤ C_n(s^{-1/2} + τ^{-1/2}), C_n < ∞ (|DS(Y)[E]| ≤ CR^cΠ^c|x|(1 + ‖Y‖_op)‖E‖_op), so
∫_I‖v^ε_s‖_{L^q(μ^ε_s)}ds < ∞. Thm 8.3.1 gives W_q(μ^ε_a, μ^ε_{1−τ}) ≤ ∫_a^{1−τ}‖v^ε_s‖_{L^q(μ^ε_s)}ds.
(5) Endpoint: a ↓ 0, using (1).
(6) Duality: ‖v^ε_s‖_{L^q(μ^ε_s)} = sup{E⟨v^ε_s(S_s + εZ), φ(S_s + εZ)⟩ : φ ∈ C_c^∞, ‖φ(S_s + εZ)‖_{L^{q′}} ≤ 1} (C_c^∞ is
dense in L^{q′}(μ) for a finite Borel μ), and E⟨v^ε_s(S_s + εZ), φ(S_s + εZ)⟩ = E⟨Ṡ_s, φ(S_s + εZ)⟩ = E⟨Ṡ_s, φ_ε(S_s)⟩.
(7) q ∈ [1, 2): W_q ≤ W_2. ∎

**Lemma 8.4b (smoothed derivatives) [proved; Phase 4, D1 — replaces the earlier M_r version, false at r = 1].**
Let q ∈ [2, ∞), Z ~ N(0, I_{2n}) independent of (W, G, r′), and let y, Δ ∈ ℝ^{2n} and Ξ ∈ (ℝ^{2n})^{⊗(1+k)} be
(W, G, r′)-measurable; slot 0 of Ξ pairs with the value of φ_ε, slots 1..k with ∇^kφ_ε. Then
`|E⟨Ξ, ∇^kφ_ε(y + Δ)⟩| ≤ C_{k,q} ε^{-k} ‖φ(y + εZ)‖_{L^{q′}} · ‖ ‖Ξ‖_HS (1 + |Δ|/ε)^k exp((2q−1)|Δ|²/(2ε²)) ‖_{L^q}`.
In particular (Δ = 0): `|E⟨Ξ, ∇^kφ_ε(y)⟩| ≤ C_{k,q} ε^{-k} ‖φ(y+εZ)‖_{L^{q′}} ‖ ‖Ξ‖_HS ‖_{L^q}` (the HS form REF_F1 D3 asks for).
*Proof.* Gaussian IBP: ∇^kφ_ε(u) = ε^{-k}E_Z[φ(u + εZ) ⊗ H_k(Z)], H_k the Hermite tensor (E H_k ⊗ H_k = k!·Sym).
Conditionally on (W, G, r′) substitute Z = Z′ − Δ/ε (Cameron–Martin): E_Z F(Z) = E_{Z′}[F(Z′ − Δ/ε)ρ(Z′)],
ρ(z) = exp(⟨Δ, z⟩/ε − |Δ|²/(2ε²)). So E⟨Ξ, ∇^kφ_ε(y+Δ)⟩ = ε^{-k}E[⟨φ(y + εZ′), Ξ[H_k(Z′ − Δ/ε)]⟩ρ(Z′)] (Ξ[H]
contracts slots 1..k), and Hölder over (W, G, r′, Z′) jointly gives the first factor times
‖ |Ξ[H_k(Z′−Δ/ε)]| ρ(Z′) ‖_{L^q}. Conditionally on (W, G, r′): Appell's identity H_k(z − w) =
Σ_l binom(k,l) Sym((−w)^{⊗l} ⊗ H_{k−l}(z)); for a fixed tensor B, B[H_m(Z′)] is a vector in the m-th Wiener chaos with
E|B[H_m]|² ≤ m!‖B‖_HS², and hypercontractivity coordinatewise (‖F_a‖_{L^{2q}} ≤ (2q−1)^{m/2}‖F_a‖_{L^2}, the chaos
corollary of Nelson's hypercontractivity, Nualart Thm 1.4.1) plus Minkowski in L^q (‖Σ_aF_a²‖_{L^q} ≤ Σ_a‖F_a‖²_{L^{2q}}) give ‖ |B[H_m]| ‖_{L^{2q}} ≤
(2q−1)^{m/2}√(m!)‖B‖_HS. With B = Ξ contracted with (Δ/ε)^{⊗l}, ‖B‖_HS ≤ ‖Ξ‖_HS(|Δ|/ε)^l. Cauchy–Schwarz with
(E_{Z′}ρ^{2q})^{1/(2q)} = exp((2q−1)|Δ|²/(2ε²)). ∎
Also `E|φ(S_s + εZ)|^{q′}` is the normalisation of 8.4a(ii), so ‖φ(S_s+εZ)‖_{L^{q′}} ≤ 1 throughout.

**Lemma 8.4c (remainders)** [fix4 R3 G-1, cosmetic]. With Lemma 3.3 applied to F_e = ⟨∂_eS, φ_ε(S)⟩ (φ ∈ C_c^∞, so φ_ε
has bounded derivatives of all orders and A Lemma 7 applies), and ‖φ(S_s+εZ)‖_{L^{q′}} ≤ 1, on (x, e) ∉ 𝓑 (so
max_j|x_j|, max_α|e_α| ≤ n^{δ′}, s_x ∈ [½, 2]): provided `δ₃ + (κ + 1)(δ₄ + δ′) < δ₂/4`, there is an explicit
exponent `c_rem = c_rem(P, κ)` (independent of δ₂, δ₃, δ₄, δ′, n) such that
`Σ_e|E R_e| ≤ C n^{3/2 − P(δ₂ − δ₃) + (P+1)δ₃ + c_rem(P, κ)(δ₄ + δ′)}` uniformly in s ∈ (0,1),
C = C(P, q, δ's, ν_{(P+2)·2q}, profile_{2P+2}). Under §8.10's parameter choice this is ≤ n^{-1}.
*Proof.* R_e is a finite sum of η∫w(r)∂_e^PF_e(Y′)dr, Y′ := Ŷ^{(e)}(a_e + r′b_e), |η| ≤ C|W_e|^{P+1} ≤ Cn^{-(P+1)/2+(P+1)δ₃}.
∂_e^PF_e(Y′) = Σ⟨Ξ_e, ∇^kφ_ε(S(Y′))⟩ with Ξ_e := (∂_e^{m₀}S ⊗ … ⊗ ∂_e^{m_k}S)(Y′), k ≤ P, and
‖Ξ_e‖_HS ≤ B_e := (1 + max_{m≤P}|∂_e^mS(Y′)|)^{P+1}. [Phase 4, D1: 8.4b is applied with y = S_s and Δ below.]
Δ := S(Y′) − S(Y_s): Y′ and Y_s differ only in entry e, by t := −(1−r′)b_e, |t| ≤ n^{-1/2+δ₃}. ψ = id: exactly
Δ = t∂_eS(Y_s) + t²(0, x_je_j), ∂_eS = (x_je_i ; h_ie_j + x_jY_iᵀ), so
|Δ|/ε ≤ n^{-δ₂+δ₃}(2|x_j|(1 + ‖Y_s‖_op) + |h_{s,i}|) =: n^{-δ₂+δ₃}Θ_e.
T1 (with ψ̃ of 8.3): Δ = t∫₀¹∂_eS(Y_s + utE_e)du and |∂_eS| ≤ CR^κ(1 + |e_i|)^κ(|x_j| + 1 + |x_j|‖Y‖_op), same form
with Θ_e ≤ CR^κ(1 + |e_i|)^κ(1 + |x_j|)(1 + ‖Y_s‖_op) + |h_{s,i}|.
Then by 8.4b (r′ and the weight w(r) are part of the randomness), with |Δ|/ε ≤ n^{-δ₂+δ₃}Θ_e:
|E[η∂_e^PF_e(Y′)]| ≤ C ε^{-P}‖ |η| B_e (1 + Θ_e)^P e^{(2q−1)n^{-2(δ₂−δ₃)}Θ_e²/2} ‖_{L^q}·‖φ(S_s+εZ)‖_{L^{q′}}.
Exponential moments, given (x, e) ∉ 𝓑 (max_j|x_j|, max_α|e_α| ≤ n^{δ′}):
R^κ(1 + |e_i|)^κ(1 + |x_j|) ≤ C n^{κδ₄+(κ+1)δ′}; h_{s,i} given x is a sum of independent terms bounded by
n^{-1/2+δ₃}|x_l| plus a Gaussian, so sub-Gaussian with variance proxy ≤ 2n^{2δ₃}s_x² (Hoeffding);
‖Y_s‖_op ≤ √s‖W̃‖_op + ‖G‖_op, where E‖W̃‖_op ≤ C(ν₄) by Latała (2005, Thm 2, as in 8.9(0)) and ‖W̃‖_op − E‖W̃‖_op has
sub-Gaussian tails at scale n^{-1/2+δ₃} (Talagrand's concentration for convex 1-Lipschitz functions of independent
bounded variables, Ledoux 2001 Cor. 4.10; numbering unverified). Since δ₃ + (κ + 1)(δ₄ + δ′) < δ₂/4, Cauchy–Schwarz
splits Θ_e² into terms whose exponential moments at parameter cn^{-2(δ₂−δ₃)} are ≤ 2 for n ≥ n₀. Count: n² entries ×
n^{-(P+1)/2+(P+1)δ₃} × ε^{-P} = n^{3/2−P(δ₂−δ₃)+(P+1)δ₃}, while ‖B_e(1 + Θ_e)^P‖_{L^{2q}} ≤ C n^{c_rem(P, κ)(δ₄+δ′)}
(collecting the polynomial powers of R, max|x|, max|e|). ∎
No property of the entry law beyond Lemma 8.2 is used: ±1 entries are covered.

### 8.5 Main terms: tangent/normal split [proved]

In 3.4 each slot vector is ∂_e^mS. For m = 1 it is a column of DS, hence tangent to 𝓗 at S (range Γ₀ = ν^⊥, Lemma 8.6).
For m ≥ 2 it is not: differentiating Q(S(Y)) ≡ 0 twice in entry e gives ⟨∇Q, ∂_e²S⟩ = −∇²Q[∂_eS, ∂_eS]; ψ = id:
∇²Q = −2I ⊕ 0 and ⟨ν, ∂_e²S⟩ = 2x_j²/|∇Q|; T1: |⟨ν, ∂_e^mS⟩| ≤ CR^cΠ^{c}/|x| (m ≥ 2). [num] f1/chk2.py: ⟨∇Q,∂_eS⟩
= 1e-9, ⟨∇Q,∂_e²S⟩ = 2x_j² exactly, null vector of Γ₀ ∥ ∇Q.
Write each slot with m ≥ 2 as P_T v + ⟨ν, v⟩ν (P_T := I − ννᵀ, a function of S) and expand multilinearly. A term
with normal slots J ⊂ {1..k} is `E⟨T_J, ∇^kφ_ε(S)⟩`, T_J := Σ_e ξ_{e,p} c_{e,J} ⊗(tangent slots) ⊗ ν^{⊗J},
|c_{e,J}| ≤ (CR^cΠ^c/|x|)^{|J|}. The tangent slots are removed by Lemma 8.7 (IBP); the remaining ∇^{|J|}φ_ε[ν^{⊗|J|}]
is bounded by 8.4b (Δ = 0, HS form): C ε^{-|J|}·(HS norm of the reduced tensor, D2 below). Since ε^{-1}/|x| = n^{-δ₂}/s_x, normal slots are cheaper than tangent ones.
**Re-splitting after differentiation.** In 8.7 the divergence differentiates the other slots, so a differentiated
slot is no longer tangent. [Phase 4, D3: the earlier sketch here is replaced by Lemma 8.5′ and Lemma 8.7c. Slots are
kept unprojected and split only at the moment they are integrated by parts; the only frozen slot is the common
vector ν.]

**Lemma 8.5′ (exact normal components and frame bounds for pure vectors) [proved; Phase 4, D2/D3].** T1 with ψ̃
(ψ = id included). Call V *pure at e = (i, j)* if V = ∇_Y^aS(Y)[F_1, …, F_a] with a ≥ 1, F_1 = E_e (the matrix
unit of e), and each F_l either E_e or a *direction*: a random matrix with ‖F_l‖_F ≤ n^{-1/2}Ω^c and
‖D^cF_l‖_{F⊗HS} ≤ n^{-1/2}Ω^c (c ≤ P). (∂_e^mS = ∇^mS[E_e^{⊗m}] is pure.) Put q_a(t) := ∂_t^a(tψ̃(t, e_α)). Then:
(i) `⟨∇Q(S), V⟩ = Σ_α q_a(h_α) Π_{l≤a}(F_lx)_α = q_a(h_i) x_j Π_{l≥2}(F_lx)_i` for a ≥ 2, and = 0 for a = 1.
    Hence |⟨ν, V⟩| ≤ CR^c|x_j|Π_{l≥2}(|x_j| + s_xΩ^c)/|x| ≤ Ω^c/|x|.
(ii) V depends on Y only through (h_i, Y_{i·}) and on the F_l only through their i-th rows:
    V = α_V e_j + β_V Y_{i·}ᵀ + Σ_{l≥2} γ_{V,l} F_{l,i·}ᵀ in the z-block (plus x_je_i in the h-block if a = 1),
    with |α_V|, |β_V|, |γ_{V,l}| ≤ Ω^c(1 + |x_j|)^a. Hence |V| ≤ Ω^c.
(iii) (F3) for pure families: if V_e is pure at e for every e (with e-dependent directions), then
    `sup_{|g|≤1} Σ_e⟨g, V_e⟩² ≤ nΩ^c`.
(iv) ‖D^cV‖_HS ≤ Ω^c for c ≤ P.
Here Ω is the single quantity defined in 8.6(d) (moments: 8.9).
*Proof.* (i) Q(S(Y)) ≡ 0 for every Y, since ⟨x, Yᵀψ̃(Yx)⟩ = ⟨Yx, ψ̃(Yx)⟩. Apply ∇_Y^a in the fixed directions
F_1..F_a (Faà di Bruno): Σ_π ∇^{|π|}Q(S)[(∇^{|B|}S[F_B])_{B∈π}] = 0. For b ≥ 2, ∇^bQ(S)[v_1..v_b] =
−Σ_α q_b(h_α)Π_l v^h_{l,α} sees only h-blocks, and the h-block of ∇^{|B|}S[F_B] is F_Bx if |B| = 1 and 0 if |B| ≥ 2
(h = Yx is linear in Y). So only π = {[a]} and π = singletons survive: ⟨∇Q, V⟩ = −∇^aQ[F_1x, …, F_ax]; F_1x = x_je_i
selects α = i. |(F_lx)_i| ≤ |F_{l,i·}||x| ≤ s_xΩ^c for directions, = |x_j| for F_l = E_e; |∇Q| ≥ |x|.
[num] f1/chk3.py (ψ(t) = t + 0.3t³, Rademacher W, n = 9; a = 2, 3 with directions): both sides agree to 6 digits.
(ii) ∂_eS = (x_je_i ; ψ̃(h_i)e_j + ψ̃′(h_i)x_jY_{i·}ᵀ) is a function of (h_i, Y_{i·}); differentiating in a direction F
brings (Fx)_i = ⟨F_{i·}, x⟩ (via h_i) or F_{i·} (via Y_{i·}); |⟨F_{i·}, x⟩| ≤ s_xΩ^c, |Y_{i·}| ≤ ‖Y‖_op.
(iii) By (ii), Σ_e⟨g, V_e⟩² ≤ 4Σ_{i,j}[α²g_{z,j}² + β²⟨g_z, Y_{i·}⟩² + Σ_lγ_l²|F^{(e)}_{l,i·}|²|g|² + x_j²g_{h,i}²]
≤ Ω^c|g|²[n + ‖Y‖²_op·n + Σ_{i,j}(1+|x_j|)^{2a}n^{-1} + |x|²] ≤ nΩ^c|g|² (|F^{(e)}_{l,i·}|² ≤ ‖F^{(e)}_l‖_F² ≤ n^{-1}Ω^c).
(iv) [fix4 R3 G-4, G-1] D_f = σ_s∂_f. Expanding D_{f_1}⋯D_{f_c}V by the product rule gives a sum over ordered
partitions (I_0, B_2, …, B_a) of [c] (with m := |I_0|) of
`∇_Y^{a+m}S[E_e, D^{B_2}F_2, …, D^{B_a}F_a, (σ_sE_{f_r})_{r∈I_0}]`.
By (ii) (row-locality), the term vanishes unless every f_r (r ∈ I_0) lies in row i. Each f_r = (i, l_r) ∈ I_0 brings
either σ_sx_{l_r} (via h_i, squared sum over l_r equal to σ_s²|x|² = (1 − s)s_x²) or σ_se_{l_r} (via Y_{i·}, squared sum
σ_s²n = 1 − s). Each block B_l (l ≥ 2) brings the i-th row of D^{B_l}F_l (either paired with x or as a vector), whose HS
norm over B_l is ≤ |x|‖D^{|B_l|}F_l‖_{F⊗HS} ≤ s_xΩ^{α_{|B_l|}} (using ‖D^{|B_l|}F_l‖_{F⊗HS} ≤ n^{-1/2}Ω^{α_{|B_l|}} and
|x|n^{-1/2} = s_x). Because I_0, B_2, …, B_a are disjoint index sets, their HS norms multiply, yielding
`‖D^cV‖_HS ≤ C_{a,c}(1 − s)^{m/2}Ω^{β_{a,c}} ≤ C_{a,c}Ω^{β_{a,c}}` with an explicit exponent β_{a,c} depending only on
(a, c, κ, α). ∎

### 8.6 The pull-back and its derivatives [proved]

**Lemma 8.6.** (a) rank Γ₀ = 2n − 1 and range Γ₀ = ν^⊥ whenever a ≠ 0 and x ≠ 0.
(b) Γ̄ := Γ₀ + ννᵀ is invertible, λ_min(Γ̄) ≥ λ̄ := min(1, λ_*), λ_* := min(s_x², |a|²/n)/(1 + ‖Y‖_op‖Ψ′‖_∞)².
(c) A := (n(1−s))^{-1/2} JᵀΓ̄^{-1} : ℝ^{2n} → H satisfies DS·Au = u for u ⊥ ν, and ‖A‖_op ≤ ((1−s)λ̄)^{-1/2}.
(d) [fix4 R3 G-1, G-4] For 1 ≤ i ≤ P: `‖D^iA‖_op ≤ C_i Ω^{c_i}` (with explicit c_i = c_i(i, κ), independent of n, δ's),
where ‖B‖_op := sup_{|u|≤1}‖Bu‖_{HS} for B : ℝ^{2n} → H^{⊗(i+1)} and
`Ω := λ̄^{-1}(1 + s_x + s_x^{-1} + ‖Y_s‖_op + max_j|x_j| + max_α|e_α|)·R^{κ+1}` (with R = 1 for ψ = id), which bounds
‖Ψ̃^{(k)}‖_∞ ≤ C_kΩ^κ and |q_a| ≤ C_aΩ^{κ+1} for 1 ≤ a ≤ 2P + 2 (Lemma 8.3(i)); this is the only Ω used in §8
[Phase 5, B7]. (No factor (1 − s)^{-1/2}.)
*Proof.* (a) Lemma 4.3: Γ₀ = L C Lᵀ, C has one-dimensional kernel spanned by (a, −x) (a ≠ 0), L invertible, so rank
2n − 1; range Γ₀ ⊂ ∇Q^⊥ because Q(S(Y)) ≡ 0 gives ⟨∇Q, ∂_eS⟩ = 0; equal dimensions. (b) Γ₀ maps ν^⊥ to itself and
kills ν; on ν^⊥ its eigenvalues are the nonzero ones, ≥ λ_min^+(C)/‖L^{-1}‖² by Ostrowski's theorem (Horn–Johnson,
*Matrix Analysis*, Thm 4.5.9, numbering unverified: eigenvalues of LCLᵀ are those of C times factors in
[σ_min(L)², σ_max(L)²]); λ_min^+(C) = min(s_x², |a|²/n) (Lemma 4.3) and ‖L^{-1}‖ ≤ 1 + ‖Y‖‖Ψ′‖. (c) DS·A u =
σ_s(n(1−s))^{-1/2}JJᵀΓ̄^{-1}u = Γ₀Γ̄^{-1}u = u on ν^⊥ (Γ̄ = Γ₀ there). ‖A‖² = ‖Γ̄^{-1}Γ₀Γ̄^{-1}‖/(1−s) ≤ 1/((1−s)λ̄).
(d) [fix4 R3 G-4, G-1] Expand `D^iA = (n(1 − s))^{-1/2} Σ_{r=0}^i binom(i, r)(D^rJᵀ)(D^{i−r}Γ̄^{-1})` for 1 ≤ i ≤ P.
We bound each piece for all orders r, b ≥ 1 (with explicit Ω-exponents depending only on the derivative order and κ):
1. *D^rJᵀ (r ≥ 1).* By row-locality of ∂_eS = (x_je_i ; ψ̃(h_i)e_j + ψ̃′(h_i)x_jY_{i·}ᵀ), ∂_{f_1}⋯∂_{f_r}∂_eS vanishes
   unless e = (i, j) and f_1 = (i, l_1), …, f_r = (i, l_r) all share row i, in which case its h-block is 0 and its
   z-block is a sum of terms ψ̃^{(r+1)}(h_i)x_jx_{l_1}⋯x_{l_r}Y_{i·}ᵀ and
   ψ̃^{(r)}(h_i)x_{l_1}⋯x̂_{l_m}⋯x_{l_r}x_je_{l_m} (or with j, l_m swapped). Pairing with w and squaring/summing over
   i, j, l_1, …, l_r yields Σ_{e,f_1..f_r}⟨∂_{f_1}⋯∂_{f_r}∂_eS, w⟩² ≤ C_rΩ^{γ_r}n^{r+1}|w|². Multiplying by
   (n(1 − s))^{-1}σ_s^{2r} = (1 − s)^{r−1}n^{-(r+1)} cancels n^{r+1} exactly and gives
   `(n(1 − s))^{-1/2}‖(D^rJᵀ)w‖_HS ≤ C_r(1 − s)^{(r−1)/2}Ω^{γ_r/2}|w|`.
2. *D^bΓ₀ (b ≥ 1).* D^bΓ₀ = n^{-1}Σ_{a=0}^b binom(b, a)(D^aJ)(D^{b−a}Jᵀ). For a = 0 (and symmetrically a = b),
   ‖n^{-1}J(D^bJᵀu)‖_HS ≤ n^{-1}(√n‖Γ₀‖^{1/2})(σ_s^b·C_bn^{(b+1)/2}Ω^{γ_b/2}|u|) ≤ C_b(1 − s)^{b/2}Ω^{γ′_b}|u|.
   For 1 ≤ a ≤ b − 1, row-locality forces f_1, …, f_b and e = (i, j) all to lie in the same row i: writing f_m = (i, l_m),
   we have |∂_{f_{1..a}}∂_{ij}S| ≤ Ω^c(|x_j| + 1)Π_{m≤a}(|x_{l_m}| + 1), while summing |⟨∂_{f_{a+1..b}}∂_{ij}S, u⟩|
   against (|x_j| + 1) over j ∈ [n] by Cauchy–Schwarz and then squaring and summing over i, l_1, …, l_b gives
   ≤ C_bΩ^{c′}n^{b+2}|u|². Multiplying by n^{-2}σ_s^{2b} = (1 − s)^bn^{-(b+2)} cancels n^{b+2} exactly and yields
   `‖D^bΓ₀u‖_HS ≤ C_b(1 − s)^{b/2}Ω^{γ″_b}|u|`.
3. *D^b(ννᵀ) (b ≥ 1).* Write ν = N_Q^{-1/2}∇Q with ∇Q = (−q_1(h), x) and N_Q = |∇Q|² ≥ |x|² = ns_x². For every m ≥ 1,
   D_{f_1}⋯D_{f_m}(∇Q) vanishes unless f_1 = (i, l_1), …, f_m = (i, l_m) share row i, where it equals
   (−q_{m+1}(h_i)σ_s^mx_{l_1}⋯x_{l_m}e_i, 0); hence
   ‖D^m(∇Q)‖_HS² = σ_s^{2m}|x|^{2m}Σ_iq_{m+1}(h_i)² ≤ C_m(1 − s)^mnΩ^{2(κ+1+m)}.
   By 8.7d(2)–(3) below (which use only Q and h_i, not 8.6(d)), ‖D^r(N_Q^{-1/2})‖_HS ≤ C_r(1 − s)^{r/2}N_Q^{-1/2}Ω^{c_r}
   for all r ≥ 0. Since N_Q^{-1/2}|∇Q| = 1 and N_Q^{-1/2}√n ≤ s_x^{-1} ≤ Ω, Leibniz on ν = N_Q^{-1/2}∇Q gives
   `‖D^mν‖_HS ≤ C_m(1 − s)^{m/2}Ω^{α_m}` for every m ≥ 1 (in particular, at m = 1, the piece ∇ν[D_fS]⟨ν, u⟩ of
   D_f(ννᵀ)u has HS norm O(√(1 − s)Ω^{α_1}|u|), not O(n^{-1/2}), while ν⟨∇ν[D_fS], u⟩ is O(√(1 − s)n^{-1/2}Ω^c|u|)).
   Leibniz on ννᵀ then gives `‖D^b(ννᵀ)u‖_HS ≤ C_b(1 − s)^{b/2}Ω^{α′_b}|u|` for every b ≥ 1.
4. *D^kΓ̄^{-1} (k ≥ 1) and assembly.* Combining steps 2 and 3 gives ‖D^bΓ̄u‖_HS ≤ C_b(1 − s)^{b/2}Ω^{c̃_b}|u| for b ≥ 1.
   Faà di Bruno on Γ̄^{-1} (using ‖Γ̄^{-1}‖_op ≤ λ̄^{-1} ≤ Ω) gives `‖D^k(Γ̄^{-1})u‖_HS ≤ C_k(1 − s)^{k/2}Ω^{β_k}|u|` for
   k ≥ 1 (and ≤ Ω|u| for k = 0). Plugging into D^iA (i ≥ 1): the r = 0 term is bounded by
   (n(1 − s))^{-1/2}‖Jᵀ‖_op‖D^i(Γ̄^{-1})u‖_HS ≤ (1 − s)^{-1/2}‖Γ₀‖^{1/2}·C_i(1 − s)^{i/2}Ω^{β_i}|u| =
   C_i(1 − s)^{(i−1)/2}Ω^{β′_i}|u|, and each r ≥ 1 term by step 1 × step 4, giving
   `‖D^iA‖_op ≤ C_i(1 − s)^{(i−1)/2}Ω^{c_i} ≤ C_iΩ^{c_i}` with explicit c_i = c_i(i, κ). Moments of Ω: Lemma 8.9. ∎

### 8.7 Iterated integration by parts (Lemma M, proved) [proved; Meyer inequality cited]

**Inputs** [fix4 R3 G-5]. (Nualart 2006, *The Malliavin Calculus and Related Topics*, 2nd ed.; proposition/theorem
numbering unverified against the book.) Duality E⟨D F, U⟩_H = E[F δ(U)]; commutation D_fδ(U) = U_f + δ(D_fU)
(Prop. 1.3.2); Meyer continuity of δ: for a separable Hilbert space V and q > 1,
`‖δ(U)‖_{𝔻^{i,q}(V)} ≤ c_{i,q} ‖U‖_{𝔻^{i+1,q}(V⊗H)}` (in particular at i = 0,
‖δ(U)‖_{L^q(V)} ≤ c_q(‖E U‖ + ‖DU‖_{L^q(V⊗H⊗H)})) for U ∈ 𝔻^{i+1,q}(V⊗H) (§1.5, cited as Thm 1.5.1, Props 1.5.4 and
1.5.7, and their V-valued forms; c_{i,q} independent of V and of dim H; see 8.7e). Here everything is finite-dimensional
and in 𝔻^{k,p} via 8.7e.

**Lemma 8.7a (identity).** Let g ∈ C_b^∞(ℝ^{2n}; V) and T a smooth random tensor in V* ⊗ (ℝ^{2n})^{⊗k} whose last slot is
a.s. in ν^⊥. Then `E⟨T, ∇^kg(S)⟩ = E⟨δ_{last}(T ⊙_k A), ∇^{k−1}g(S)⟩`, where T ⊙_k A maps the last slot by A into H and
δ_{last} is the divergence in that H-slot.
*Proof.* For fixed vectors in the other slots, ∇^kg(S)[…, u] = ⟨D(∇^{k−1}g(S)[…]), Au⟩_H because D(∇^{k−1}g(S)) =
∇^kg(S)[…, DS·] and DS·Au = u (Lemma 8.6c). Duality. ∎
Iterating over the tangent slots (any order) gives `E⟨T, ∇^kg(S)⟩ = E⟨Ξ, ∇^{|J|}g(S)⟩` with Ξ := δ∘⊙A∘…∘δ∘⊙A (T),
k − |J| times.

*Lemma 8.7b (HS-norm Meyer recursion) is deleted [Phase 5, B7]: superseded by Lemma 8.7c.*

**Lemma 8.7c (frame-form IBP with re-splitting at use) [proved; Phase 4, D3 — replaces 8.7b and 8.8(ii)–(iv) in the
proof of Theorem V′].** T1 with ψ̃ (ψ = id included), s ∈ (0, 1−τ], g := φ_ε. A *frame term* is
`E Σ_e ζ_e⟨V^0_e, ∇^rg(S)[V^1_e, …, V^r_e]⟩`, ζ_e scalar functionals, slot 0 pure at e (8.5′), and each slot l ≥ 1
of one of three types: *pure* at e; *ν*, the common vector ν(S); *ν-derived*: ∇_Y^b[ν(S)] evaluated in directions,
b ≥ 1 (e.g. ∇ν(S)[P_TV]). Facts: ‖∇^bν‖ ≤ C_bR^cΩ^c/|x| (ν = ∇Q/|∇Q| and ∇^{≥2}Q is the diagonal h-block with
entries q_b(h_α)), so a ν-derived vector W has |W|, ‖D^cW‖_HS ≤ Ω^c/|x| and |⟨ν, W⟩| ≤ Ω^c/|x|.
*One step on slot r (any slot l ≥ 1 that is pure or ν-derived; the order is free since ∇^rg is symmetric):*
(a) *Split.* V^r = P_TV^r + ⟨ν, V^r⟩ν. The ν-part is a frame term with slot r = ν (frozen for good) and coefficient
    ζ_e⟨ν, V^r_e⟩, which is ≤ |ζ_e|Ω^c/|x| (8.5′(i) for pure, the facts above for ν-derived), with all its Malliavin
    derivatives ≤ Ω^c/|x| (Lemma 8.7d).
(b) *IBP of the tangent part.* Let E_e := σ_sAV^r_e. Then ‖E_e‖_F ≤ n^{-1/2}λ̄^{-1/2}|V^r_e| (‖σ_sA u‖_F² =
    n^{-1}⟨Γ̄^{-1}u, Γ₀Γ̄^{-1}u⟩), ‖D^cE_e‖ ≤ n^{-1/2}Ω^c (8.6(c,d), 8.5′(iv)), so E_e is a direction; AV = AP_TV
    (Aν = 0 because Jᵀν = 0), and JE_e = σ_sJAV^r_e = Γ₀Γ̄^{-1}V^r_e = P_TV^r_e. Lemma 8.7a pointwise in e (the other
    slots frozen), the product rule and duality E⟨DF, u⟩_H = E[Fδ(u)] with u = ζ_eAV^r_e give
    `E[ζ_e⟨V^0, ∇^rg(S)[V^1..V^{r−1}, P_TV^r]⟩] = E[δ(ζ_eAV^r_e)⟨V^0, ∇^{r−1}g(S)[V^1..V^{r−1}]⟩]`
    `   − Σ_{l=0}^{r−1} E[ζ_e⟨V^0, ∇^{r−1}g(S)[V^1..V^{r−1}]⟩ with slot l replaced by ∇_YV^l_e[E_e]]`,
    ∇_YV[E] := Σ_fE_f∂_fV = ⟨DV, AV^r⟩_H. This is δ(FU) = Fδ(U) − ⟨DF, U⟩_H (Nualart Prop 1.3.3) in frame form. In
    particular for a ν slot the replaced vector is ∇ν(S)[JE_e] = ∇ν(S)[P_TV^r_e]: this is the term Σ_f U_f D_fν of the
    identity `⟨δ(U), ν⟩ = δ(⟨U, ν⟩) + Σ_f U_f D_fν` (REF_F1 D3), and δ(⟨U, ν⟩) = 0 because only P_TV^r enters U.
*Closure.* A pure vector differentiated along a direction is a sum of pure vectors (∇(∇^aS[F..])[E] = ∇^{a+1}S[F.., E] +
Σ_l∇^aS[.., ∇F_l[E], ..], and ∇(σ_sAV′)[E] = σ_s(∇A[E])V′ + σ_sA∇V′[E] is again a direction by 8.6(c,d), 8.5′(ii,iv));
ν and ν-derived vectors differentiated along a direction are ν-derived. So slot 0 stays pure.
*Procedure.* Start from the terms of 3.4 (all slots ∂_e^{m_l}S, pure) with ζ_e = ξ_{e,p}, which is W-measurable,
|ξ_{e,p}| ≤ Cn^{-p/2+Pδ₃}. Repeat (a)+(b) on a pure or ν-derived slot until every slot l ≥ 1 is ν. Each (b) removes one
slot and (a) keeps the count, so there are at most k steps (b) and at most C(k) terms. Every final term is
`E⟨w ⊗ ν^{⊗j}, ∇^jg(S)⟩`, w := Σ_e ζ^{fin}_e V^{0,fin}_e, with V^{0,fin}_e pure at e.
*Coefficient bounds* [fix4 R3 G-1]. Let d be the number of δ-steps in the history of a term (d ≤ k − j). Collecting the
explicit Ω-exponents from 8.5′, 8.6(d) and 8.7d across the at most k ≤ P − 1 steps yields an explicit finite exponent
`c_IBP(P) = c_IBP(P, κ)` (depending only on P and κ, independent of n, q, δ₃, δ₄, δ′) and an explicit moment order
q₂ = q₂(q, P) such that for i ≤ P − k and q₁ := 2q,
`max_e ‖ ‖D^iζ^{fin}_e‖_HS ‖_{L^{q₁}(·|x,e)} ≤ C n^{-p/2+Pδ₃}(1−s)^{-d/2} ‖Ω^{c_IBP(P)}|x|^{-j}‖_{L^{q₂}(·|x,e)}`.
Proof by induction. A δ-step: the Meyer continuity of 8.7e (δ continuous 𝔻^{i+1,r}(H) → 𝔻^{i,r}, constants depending on
(i, r) only) and ‖D^l(ζAV)‖ ≤ Σ_{a+b+c=l}‖D^aζ‖‖D^bA‖_op‖D^cV‖_HS ≤ (1−s)^{-1/2}Ω^{c_b+β}Σ_{a≤l}‖D^aζ‖ (8.6(c): only
b = 0 costs (1−s)^{-1/2}; 8.6(d), 8.5′(iv), the ν-facts). A derivative-step keeps ζ_e. A split multiplies by a factor
≤ Ω^c/|x| with derivatives ≤ Ω^c/|x| (8.7d); such a factor stays in ζ even when its ν slot is later differentiated (that
slot then carries its own factor Ω^c/|x| and is integrated by parts later, a bonus). Hölder for products. Each step uses
one more derivative order of ζ and of the slots, whence the profile order 2P + 2 (D5).
*Final pairing* [fix4 R3 G-1]. Fix q ≥ 2. By 8.4b (Δ = 0): |E⟨w ⊗ ν^{⊗j}, ∇^jg(S)⟩| ≤ C_{j,q}ε^{-j}‖ |w| ‖_{L^q(·|x,e)},
and by 8.5′(iii), |w| ≤ (nΩ^{c_0})^{1/2}(Σ_e|ζ^{fin}_e|²)^{1/2}. By Cauchy–Schwarz,
‖ |w| ‖_{L^q(·|x,e)} ≤ √n ‖Ω^{c_0/2}‖_{L^{2q}(·|x,e)} · ‖ (Σ_e|ζ^{fin}_e|²)^{1/2} ‖_{L^{2q}(·|x,e)}.
By Minkowski's inequality in L^q (q ≥ 2) applied to the n² summands |ζ^{fin}_e|²,
`‖ (Σ_e|ζ^{fin}_e|²)^{1/2} ‖_{L^{2q}} = (‖Σ_e|ζ^{fin}_e|²‖_{L^q})^{1/2} ≤ (Σ_e‖ζ^{fin}_e‖²_{L^{2q}})^{1/2} ≤ n max_e‖ζ^{fin}_e‖_{L^{2q}}`,
with no n^δ loss. Hence, absorbing c_0/2 into c_IBP(P) and using (ε|x|)^{-1} = n^{-δ₂}/s_x, for each (k; m) term of 3.4:
`|E⟨T, ∇^kφ_ε(S_s)⟩| ≤ C n^{(3−p)/2+Pδ₃} Σ_{j≤k}(1−s)^{-(k−j)/2}(ε|x|)^{-j}‖Ω^{c_IBP(P)}‖_{L^{q₂}(·|x,e)}`.
Regularity of all functionals and the exact Meyer statement: 8.7e.
Note: for general programs the step (F3) of 8.5′(iii) for directional derivatives is exactly (G-b), and 8.5′(i) needs
(G-c) (8.11). ∎

**Lemma 8.7d (derivatives of the split coefficients) [proved; REF_F1b §3, B6].** For V pure at e = (i, j) (8.5′) and
c ≤ P: `‖D^c⟨ν(S), V⟩‖_HS ≤ CΩ^{c′}/|x|`; the same holds for ν-derived W.
*Proof.* By 8.5′(i), ⟨ν, V⟩ = N·N_Q^{-1/2} with N := q_a(h_i)x_jΠ_{l≥2}(F_lx)_i and N_Q := |∇Q(S)|² =
|x|² + Σ_αq_1(h_α)² ≥ |x|². Dh_α = σ_s(x ⊗ e_α) (row α equal to x, other rows 0): H-norm σ_s|x| = √(1−s)s_x, and
these are orthogonal in H for different α.
(1) D^bq_a(h_i) = q_a^{(b)}(h_i)(σ_sx ⊗ e_i)^{⊗b}, HS ≤ |q_a^{(b)}(h_i)|((1−s)s_x²)^{b/2} ≤ Ω^c;
D^b(F_lx)_i = ((D^bF_l)x)_i, HS ≤ ‖D^bF_l‖_{F⊗HS}|x| ≤ s_xΩ^c (for F_l = E_e the factor is the constant x_j). Leibniz:
‖D^bN‖_HS ≤ Ω^c.
(2) D^bN_Q = Σ_α(q_1²)^{(b)}(h_α)(σ_sx ⊗ e_α)^{⊗b}; by orthogonality ‖D^bN_Q‖_HS = ((1−s)s_x²)^{b/2}
(Σ_α[(q_1²)^{(b)}(h_α)]²)^{1/2} ≤ √nΩ^c (ψ = id: (q_1²)^{(b)} ∈ {8h_α, 8, 0}, and Σ_α ≤ 64|h|² ≤ 64ns_x²‖Y‖²; ψ̃:
|q|'s ≤ CR^c). Since N_Q ≥ ns_x², ‖D^bN_Q‖_HS/N_Q ≤ n^{-1/2}Ω^c.
(3) Faà di Bruno: D^cN_Q^{-1/2} = Σ_πc_πN_Q^{-1/2}Π_{B∈π}(D^{|B|}N_Q/N_Q), so
‖D^cN_Q^{-1/2}‖_HS ≤ C_c(1 − s)^{c/2}N_Q^{-1/2}Ω^{c_c} ≤ C_c(1 − s)^{c/2}Ω^{c_c}/|x| [fix4 R3 G-4].
(4) Leibniz on N·N_Q^{-1/2} gives the claim for pure V.
(5) [fix4 R3 G-4] ν-derived W = ∇_Y^b[ν(S)][E_1..E_b] (b ≥ 1, with directions E_l having ‖D^rE_l‖_{F⊗HS} ≤ n^{-1/2}Ω^c,
so ‖D^r(E_lx)‖_HS ≤ s_xΩ^c): differentiating ∇Q = (−q_1(h), x) and N_Q along E_1..E_b gives
‖D^r∇_Y^b(∇Q)[E_{1..b}]‖_HS ≤ Ω^{c′} (since |E_1x| ≤ s_xΩ^c and ‖E_lx‖_∞ ≤ s_xΩ^c) and
‖D^r∇_Y^b(N_Q)[E_{1..b}]‖_HS/N_Q ≤ Ω^{c′}/|x| (by Cauchy–Schwarz against ‖(q_1²)^{(b)}(h)‖_2 ≤ √nΩ^c, divided by
N_Q ≥ ns_x²). Faà di Bruno and Leibniz on ν = N_Q^{-1/2}∇Q then yield |W|, ‖D^rW‖_HS ≤ C_rΩ^{c″}/|x| for all r ≤ P
(this also verifies the 8.7c facts on ν-derived vectors). By 8.6(d) step 3, ‖D^mν‖_HS ≤ C_m(1 − s)^{m/2}Ω^{α_m} for
every m ≥ 1 (note √n/|x| = s_x^{-1} ≤ Ω, so no √n loss occurs). Hence Leibniz on ⟨ν, W⟩ gives, for every c ≤ P,
`‖D^c⟨ν, W⟩‖_HS ≤ Σ_{m=0}^c binom(c, m) ‖D^mν‖_HS ‖D^{c−m}W‖_HS ≤ C_c Ω^{c‴}/|x|`. ∎

**8.7e Regularity and the Meyer citation [Phase 5, REF_F1b B2].** All Malliavin calculus is in γ given (W, x, e),
with D_f = ∂_{γ_f} = σ_s∂_{Y_f}; in finite dimension δ(u) = Σ_f(u_fγ_f − D_fu_f) for smooth polynomially bounded u.
We work in 𝔻^{k,p} with k ≤ 2P and p = p(q, P) fixed, **not** in 𝔻^∞: for ψ = id, E[|h_s|^{-2r} | W] = ∞ for
r ≥ n/2 and det Γ̄ ≍ (|a|²/n)^{n−1}, so finiteness of conditional negative moments of all orders is false (the earlier
sentence "finite a.s., so in 𝔻^∞" is withdrawn).
*Regularised inverse.* Γ̄_ϑ := Γ̄ + ϑI (ϑ > 0) is a C^∞ function of γ with ‖Γ̄_ϑ^{-1}‖ ≤ λ̄^{-1} and polynomially
bounded derivatives (resolvent formula DΓ̄_ϑ^{-1} = −Γ̄_ϑ^{-1}(DΓ̄)Γ̄_ϑ^{-1}), hence in 𝔻^∞. As ϑ ↓ 0 its derivatives
of order ≤ k converge pointwise on {a ≠ 0} (full measure: given W, h_s has a density) and are dominated by
λ̄^{-(k+1)}·poly(‖Y_s‖_op, |x|, R), which is in L^p for n ≥ n₀(k, p) by Lemma 8.9. Closability of D (Nualart Prop
1.2.1) and dominated convergence give Γ̄^{-1} ∈ 𝔻^{k,p} with the expected derivatives; likewise A and the coefficients
of 8.7c. The identities DS·AV = P_TV hold on {a ≠ 0}.
*Duality* E⟨DF, u⟩_H = E[Fδ(u)] needs only F ∈ 𝔻^{1,q′} and u ∈ 𝔻^{1,q}(H) (q > 1).
*Meyer* [fix4 R3 G-5]. Used: `‖δ(u)‖_{𝔻^{i,q}} ≤ c_{i,q}‖u‖_{𝔻^{i+1,q}(H)}` for q > 1, with c_{i,q} independent of
dim H. Citation (numbering unverified against the book): Nualart (2006), §1.5 — Meyer's inequalities (Thm 1.5.1),
continuity of δ : 𝔻^{1,q}(H) → L^q (Prop 1.5.4) and higher-order continuity 𝔻^{i+1,q}(H) → 𝔻^{i,q} (Prop 1.5.7); all
dimension-free. The expectation over W is taken last (Hölder).

### 8.8 HS bounds for every tensor that occurs [proved]

**Lemma 8.8 (frame families).** Call a family (X_e)_{e} of vectors in a Hilbert space 𝒱 *admissible* if
(F1) max_e|X_e| ≤ Ω^c and (F2) ‖Σ_e X_e ⊗ X_e‖_HS ≤ n^{3/2}Ω^c. Then for any coefficients ζ_e and admissible families
X^{(0)}, …, X^{(k)} (k ≥ 0): `‖Σ_e ζ_e X_e^{(0)} ⊗ … ⊗ X_e^{(k)}‖_HS ≤ n^{3/2} max_e|ζ_e| Ω^{c}`, provided for k = 0
the family satisfies (F3) sup_{|g|≤1}Σ_e⟨g, X_e⟩² ≤ nΩ^c.
*Proof.* k ≥ 1: Lemma 4.2's Cauchy–Schwarz over (e, e′) with slots 0, 1 and (F1) for the others. k = 0: ‖Σζ_eX_e‖ ≤
(F3)^{1/2}‖ζ‖₂ ≤ √n Ω^c · n max|ζ|. ∎
Only the k = 0 case (F3) is used in the proof of Theorem V′, for pure slot-0 families (8.5′(iii)) [Phase 5, B7: the
former list of admissible families (i)–(v) and its "Consequence" line are deleted]. D2's correction is kept in 8.7c:
the normal slots are exactly the common unit vector ν, which factors out of the HS norm, and their coefficients carry
the factor Ω^c/|x| (8.5′(i), 8.7d).

**Proposition 8.8′ (main-term bound)** [fix4 R3 G-1]. For q ≥ 2, s ∈ (0, 1−τ], p ∈ {3..P}, (x, e) ∉ 𝓑, and
‖φ(S_s+εZ)‖_{L^{q′}} ≤ 1:
`|Σ_e E[ξ_{e,p}∂_e^{p−1}F_e(Y_s)]| ≤ C n^{(3−p)/2 + Pδ₃ + c_IBP(P)c_Ω(δ₄ + δ′)}(1 + (1−s)^{-(p−1)/2})`,
where c_IBP(P) is Lemma 8.7c's explicit Ω-exponent and c_Ω := 3κ + 1 is Lemma 8.9's norm exponent (c_Ω = 1, δ₄ = 0 for
ψ = id).
*Proof.* 3.4: terms (k; m). k = 0: Lemma 8.8 (k = 0) with 8.5′(iii) (using Ω directly) gives
C n^{(3−p)/2 + Pδ₃}‖Ω^{c_0}‖_{L^q(·|x,e)}. k ≥ 1 (k ≤ p − 1): Lemma 8.7c, summed over j ≤ k with
(ε|x|)^{-1} = n^{-δ₂}/s_x ≤ 2n^{-δ₂} ≤ 2 off 𝓑, gives
C n^{(3−p)/2 + Pδ₃}(1 + (1 − s)^{-(p−1)/2})‖Ω^{c_IBP(P)}‖_{L^{q₂}(·|x,e)}. Apply Lemma 8.9's norm bound
‖Ω^{c_IBP(P)}‖_{L^{q₂}(·|x,e)} ≤ C n^{c_IBP(P)c_Ω(δ₄ + δ′)}. ∎
[Phase 5, B7: the Phase 3 argument through 8.7b and the withdrawn M_{q′} form of 8.4b is deleted.]

### 8.9 Negative moments along the path [proved; rewritten in Phase 4 per REF_F1 D4 and §3]

Notation: t_{0,α} := √s(W̃x)_α (W-measurable), σ := √(1−s)s_x, ξ_α := (Gx)_α/s_x. Given (x, e, W) the ξ_α are iid
N(0,1) and h_{s,α} = t_{0,α} + σξ_α.

**Hypothesis (H_ψ′)** (T1 only; replaces (H_ψ), which as stated excluded backprop ψ = φ′(h)u, REF_F1 §3). There are
θ ∈ (0,1], c₀ ∈ (0,1], C_ψ ≥ 1 and, for every K, C_K such that for every n, outside an (x, e)-event 𝓑_ψ with
P(𝓑_ψ) ≤ C_Kn^{-K}, at least c₀n rows α are *good*: for all T ≥ 1, |t₀| ≤ T, σ ∈ (0, 2], η ∈ (0, 1],
`P_ξ(|ψ(t₀ + σξ, e_α)| ≤ η) ≤ C_ψ e^{C_ψT²} η^θ σ^{-1}`, ξ ~ N(0,1).

**Lemma 8.9a (sufficient condition) [proved].** Let f : ℝ → ℝ be measurable and L_f(η, R′) := Leb{|t| ≤ R′ : |f(t)| ≤ η}.
If L_f(η, R′) ≤ C_fη^{θ_f} for all η ∈ (0,1] and R′ ≤ 1 + c_f√(log(1/η)), then for |t₀| ≤ T, σ ∈ (0,2]:
`P(|f(t₀ + σξ)| ≤ η) ≤ (4 + C_f)e^{T²}η^{θ}σ^{-1}`, θ := min(θ_f, c_f²/16).
*Proof.* With R′ := 1 + c_f√(log(1/η)): P(|t₀+σξ| > R′) ≤ 2e^{-(R′−T)_+²/8} ≤ 2e^{T²/8 − R′²/16} ≤ 2e^{T²}η^{c_f²/16}
((R′−T)² ≥ R′²/2 − T² if R′ ≥ T; trivial if R′ < T), and P(|t₀+σξ| ≤ R′, |f| ≤ η) ≤ L_f(η, R′)(2πσ²)^{-1/2}. Use 1 ≤ 2/σ. ∎
*Examples.* If f has finitely many zeros, each of finite order ≤ D, and |f(t)| ≥ c e^{-C₁t²} for |t| ≥ t₁, the
condition holds with θ_f = 1/D, c_f = (4C₁)^{-1/2} (on |t| ≤ t₁, |f| ≥ c′dist(t, zeros)^D; on t₁ ≤ |t| ≤ R′,
|f| ≥ ce^{-C₁R′²} > η once η is below a constant). This covers ψ = id, nonconstant polynomials, tanh, tanh′ = sech²
(no zeros, ≥ e^{-2|t|}), sigmoid′, GELU′ (one simple zero near −0.75, |f| ≍ |t|e^{-t²/2} as t → −∞), SiLU′.
It excludes f vanishing on an interval or with a zero of infinite order (e.g. e^{-1/t²}); for those the route of this
lemma genuinely fails (λ_* can be tiny with non-negligible probability, REF_F1 §3).
*Corollary (backprop).* If ψ(h, u) = f(h)u with e_α = u_α iid N(0,1) and f as in 8.9a, (H_ψ′) holds with c₀ = 0.3:
the good rows are {|u_α| ≥ 1} (P(|N(0,1)| ≥ 1) = 0.317…, so #good ≥ 0.3n off an event of probability e^{-cn}, by
Hoeffding), and on them P(|f(t₀+σξ)u_α| ≤ η) ≤ P(|f(t₀+σξ)| ≤ η). The same holds for ψ(h, e) = f(h)g(e_α) whenever
P(|g(e_α)| ≥ c) ≥ p > 0 with the e_α independent. If ψ does not depend on e, (H_ψ′) is the condition of 8.9a for ψ.

**Lemma 8.9 (negative moments and Ω-norms) [proved]** [fix4 R3 G-1, G-2]. T1 with ψ̃, where ψ satisfies (H_ψ′), σ_ψ > 0
and hypotheses (b), (c) of the statement block (so ψ̃ satisfies (H_ψ′) with θ′ = λθ, C′_ψ, Lemma 8.3′); or ψ = id.
For every r ≥ 1, c ≥ 1 and K > 0 there are n₀, C — depending on (r, c, K, θ, c₀, C_ψ, σ_ψ, ν₄, κ, profile) and, for
T1 (ψ ≠ id), on the entry-law sequence (W_n)_n through G2 in step (1)(a) (for ψ = id, G2 is not used) — and an
(x, e)-event 𝓑 ⊇ 𝓑_ψ with P(𝓑) ≤ C_Kn^{-K}, such that for n ≥ n₀, s ∈ [0, 1−τ] and (x, e) ∉ 𝓑:
- `‖λ_*(Y_s)^{-1}‖_{L^r(·|x,e)} ≤ C_r n^{2κ(δ₄ + δ′)}` (and `≤ C_r` for ψ = id);
- `‖λ̄(Y_s)^{-1}‖_{L^r(·|x,e)} ≤ C_r n^{2κ(δ₄ + δ′)}`;
- `‖Ω^c‖_{L^r(·|x,e)} ≤ C_{c,r} n^{c·c_Ω(δ₄ + δ′)}`, where `c_Ω := 3κ + 1` (for ψ = id: c_Ω = 1, δ₄ = 0).
(Note: for unbounded ψ′, λ_*^{-1} carries ‖Ψ̃′‖_∞² ≲ n^{2κ(δ₄+δ′)}, and Ω ≥ max|e| is deterministic given (x, e) up to
n^{δ′}, so the norm forms above are the true statements.)
𝓑 := 𝓑_ψ ∪ 𝓑′ ∪ {s_x ∉ [1/2, 2]} ∪ {max_j|x_j| > n^{δ′}} ∪ {max_α|e_α| > n^{δ′}} ∪ {n^{-1}Σ_α(1 + |e_α|)^{4κ} > C_e}
(REF_F1b B3; P ≤ 2ne^{-n^{2δ′}/2} for the x-event, ≤ C_Kn^{-K} for the e-events by the moment hypothesis (b)), 𝓑′
defined in step (1); on 𝓑′ \ 𝓑_ψ the moments are still finite (≤ Cn^{2r+m/4}),
on 𝓑_ψ nothing is claimed; Theorem V′ handles 𝓑 by the trivial coupling.
*Proof.* (0) [fix4 R3 G-1] λ_*^{-1} ≤ (1 + ‖Y_s‖_op‖Ψ̃′‖_∞)²(s_x^{-2} + (|a_s|²/n)^{-1}) (8.6(b)). ‖Y_s‖_op ≤ ‖W̃‖_op + ‖G‖_op:
E‖W̃‖_op ≤ C(ν₄) by Latała (2005, Thm 2, numbering unverified: E‖X‖ ≤ C[max_i(Σ_jEX_ij²)^{1/2} + max_j(Σ_iEX_ij²)^{1/2} +
(Σ_{ij}EX_ij⁴)^{1/4}] for independent centred entries), and ‖W̃‖_op − E‖W̃‖_op is sub-Gaussian at scale n^{-1/2+δ₃}
(Talagrand, as in 8.4c), so E e^{a‖W̃‖_op²} ≤ C(a) for n ≥ n₀(a) and ‖‖Y_s‖_op‖_{L^p} ≤ C_p. Off 𝓑, s_x ∈ [1/2, 2] and
‖Ψ̃′‖_∞ ≤ C_1R^κ(1 + max_α|e_α|)^κ ≤ C n^{κ(δ₄+δ′)} (8.3(i); for ψ = id, ‖Ψ̃′‖_∞ = 1). Once steps (1)–(4) show
‖(n^{-1}|a_s|²)^{-1}‖_{L^{2r}(·|x,e)} ≤ C_r (independent of n, R, δ′), Cauchy–Schwarz gives
‖λ_*(Y_s)^{-1}‖_{L^r(·|x,e)} ≤ C_r n^{2κ(δ₄+δ′)}, hence ‖λ̄(Y_s)^{-1}‖_{L^r} ≤ 1 + ‖λ_*^{-1}‖_{L^r} ≤ C_r n^{2κ(δ₄+δ′)}.
For Ω = λ̄^{-1}(1 + s_x + s_x^{-1} + ‖Y_s‖_op + max|x| + max|e|)R^{κ+1}, Cauchy–Schwarz gives
‖Ω‖_{L^r(·|x,e)} ≤ C_r n^{2κ(δ₄+δ′)}·n^{δ′}·n^{(κ+1)δ₄} ≤ C_r n^{c_Ω(δ₄+δ′)} (c_Ω = 3κ + 1), whence
‖Ω^c‖_{L^r(·|x,e)} = ‖Ω‖^c_{L^{cr}(·|x,e)} ≤ C_{c,r} n^{c·c_Ω(δ₄+δ′)}. It remains to prove E[(|a_s|²/n)^{-2r} | x, e] ≤ C_r.
(1) Mean [Phase 5, REF_F1b B4; fix4 R3 G-2]. X_α := ψ̃(h_{s,α}, e_α)² ≥ 0 are independent over α
given (x, e); μ(s) := n^{-1}ΣE[X_α | x, e]. ψ = id: μ(s) = s_x² ≥ 1/4 and 𝓑′ := ∅. T1:
(a) [fix4 R3 G-2] *G2 uniformly in s ∈ [0, 1] via the diagonal argument (cf. A Lemma 2).* For every s ∈ [0, 1],
Y_s = √sW̃ + √(1 − s)G has independent mean-zero entries with variance exactly 1/n and moments ≤ ν′_k n^{-k/2},
ν′_k := ((2ν_k)^{1/k} + γ_k^{1/k})^k (Minkowski; γ_k = E|N(0, 1)|^k); the Avg limit σ_ψ² of n^{-1}|ψ(h_s, e)|² depends
only on the variance 1/n, not on s. Fix p ≥ 1 and ε ∈ (0, 1/2) (take ε = 1/4). At each fixed n,
sup_{s∈[0,1]} E|n^{-1}|ψ(h_s, e)|² − σ_ψ²|^p < ∞ (polynomial growth of ψ and finite moments of x, e, W̃, G). If
sup_n sup_{s∈[0,1]} n^{(1/2−ε)p} E|n^{-1}|ψ(h_s, e)|² − σ_ψ²|^p = ∞, we could pick strictly increasing n_j → ∞ and
s_j ∈ [0, 1] along which it diverges; then the single matrix sequence "Y_{s_j} at width n_j, G otherwise" satisfies
Setup 2.6.4 with (ν′_k), contradicting G2 in L^p. Hence
`sup_{s∈[0,1]} ‖n^{-1}|ψ(h_s, e)|² − σ_ψ²‖_{L^p} ≤ C_{p,ε} n^{-1/2+ε}`,
with C_{p,ε} depending on the sequence (W_n)_n through G2. Put K₁ := K + κ + 1 and apply Markov at p = ⌈8K₁⌉ (ε = 1/4):
`sup_{s∈[0,1]} P(|n^{-1}|ψ(h_s, e)|² − σ_ψ²| > σ_ψ²/4) ≤ C_{K₁} n^{-2K₁}`.
On {max_α|h_{s,α}| ≤ R} (complement ≤ C_{K₁}n^{-2K₁} uniformly in s, Lemma 8.3(ii), using moments up to
⌈(2K₁ + 1)/δ₄⌉) we have ψ̃ = ψ, so `sup_{s∈[0,1]} P(n^{-1}|ψ̃(h_s, e)|² < 3σ_ψ²/4) ≤ 2C_{K₁} n^{-2K₁}` uniformly in s.
(b) Lipschitz in s. With f_α := ψ̃(·, e_α)², u := (W̃x)_α, ξ ~ N(0,1) ⊥ u, ς_s² := (1−s)s_x²: μ_α(s) =
E f_α(√su + ς_sξ), and Gaussian IBP in ξ gives μ_α′(s) = E[uf_α′(√su + ς_sξ)]/(2√s) − (s_x²/2)E f_α″(√su + ς_sξ).
With F(v) := E_ξf_α′(v + ς_sξ), E u = 0 and u ⊥ ξ: |E[uF(√su)]| = |E[u(F(√su) − F(0))]| ≤ √sE[u²]sup|f_α″|, and
E u² = s_x². So |μ_α′(s)| ≤ s_x²sup_t|∂_t²ψ̃(t, e_α)²| ≤ Cs_x²R^{2κ}(1 + |e_α|)^{2κ} on [0, 1] (no endpoint singularity),
and off the x- and e-events of 𝓑 (where n^{-1}Σ(1 + |e_α|)^{4κ} ≤ C_e), μ is L-Lipschitz with L ≤ CR^{2κ}.
(c) Grid. s_k := kh, h := σ_ψ²/(16L) (at most Cn^{2κδ₄} points), 𝓑′ := ∪_k{(x, e) : P(n^{-1}|ψ̃(h_{s_k}, e)|² < 3σ_ψ²/4 |
x, e) > 1/2}; by (a) (uniform in s across all grid points s_k) and Markov,
P(𝓑′) ≤ Cn^{2κδ₄}·4C_{K₁}n^{-2K₁} ≤ C′_Kn^{-K} (since 2K₁ − 2κδ₄ ≥ 2K + 2 > K). Off 𝓑′, μ(s_k) ≥ (3/4)σ_ψ²·½ for
every k, hence μ(s) ≥ 3σ_ψ²/8 − Lh ≥ 5σ_ψ²/16 =: μ₀ (independent of n, R, δ′) for all s ∈ [0, 1].
Also, since |χ(t)| ≤ |t| implies |ψ̃(t, e_α)| ≤ C(1 + |t| + |e_α|)^κ (independent of R),
v := n^{-1}ΣE[X_α² | x, e] ≤ C_v (independent of n, R, δ′, by Rosenthal for h_{s,α} given x and the e-event of 𝓑).
(2) Lower tail (one-sided Bernstein for nonnegative summands: E e^{-λX} ≤ exp(−λEX + λ²EX²/2)):
P(n^{-1}ΣX_α ≤ μ₀/2 | x, e) ≤ exp(−nμ₀²/(8v)) =: e^{-c₂n}.
(3) Small ball. Given (x, e, W), the rows with |t_{0,α}| > T number at most ‖W̃x‖²/T² ≤ c₀n/2 for
T := 1 + (2/c₀)^{1/2}‖W̃‖_op s_x. So off 𝓑_ψ there is a W-measurable set 𝓢 of m := ⌈8r/θ′⌉ + 1 good rows with
|t_{0,α}| ≤ T (n ≥ 2m/c₀). By (H_ψ′) for ψ̃ (Lemma 8.3′: exponent θ′ = λθ, constant C′_ψ; for ψ = id, θ′ = 1) and the
independence of (ξ_α) given W,
P(Σ_{α∈𝓢}X_α ≤ η² | x, e, W) ≤ (C′_ψe^{C′_ψT²}η^{θ′}/σ)^m, hence (substituting η = t^{-1/(8r)})
E[(Σ_{α∈𝓢}X_α)^{-4r} | x, e, W] ≤ 1 + (C′_ψe^{C′_ψT²}/σ)^m∫_1^∞t^{-mθ′/(8r)}dt ≤ C(e^{C′_ψT²}/σ)^m, finite a.s.
(4) Combine: E[(n^{-1}|a_s|²)^{-2r} | x, e] ≤ (μ₀/2)^{-2r} + n^{2r}e^{-c₂n/2}(E[(Σ_{α∈𝓢}X_α)^{-4r} | x, e])^{1/2}.
For s ≤ 1−τ and s_x ≥ 1/2, σ ≥ n^{-(1−δ)/2}/2, so σ^{-m/2} ≤ Cn^{m/4}; and E[e^{mC′_ψT²} | x] ≤ C for s_x ≤ 2 by step (0).
So the second term is ≤ Cn^{2r+m/4}e^{-c₂n/2} ≤ 1 for n ≥ n₀. ∎
ψ = id is the same proof with θ = c₀ = 1 and 𝓑_ψ = 𝓑′ = ∅ [Phase 4, D4: Anderson's inequality alone gives
((1−s)s_x²)^{-2r}, which is not uniform at s = 1−τ; the Bernstein split is needed for ψ = id too].

### 8.10 Theorem V′ (replaces the proof of Theorem V)

**Theorem V′ [proved; inputs: G1, G2, A Lemmas 1, 2, 4, 7, Part I Lemma TRUNC(a) (or 3.1/8.2 direct MVT), Nualart
Props 1.2.1, 1.3.3, Thm 1.4.1, §1.5 Meyer continuity of δ (numbering unverified), AGS Thm 8.3.1, Talagrand concentration
(numbering unverified), Latała 2005 (numbering unverified)]. (Self-contained statement at the top of Part II.)**
[fix4 R3 G-1, G-2, G-3, G-5, G-7] Setup 2.6.4 (independent, not identically distributed, ±1 included), x initial, e ⊥ W,
ψ jointly C^∞ with polynomially bounded partials, the moment hypothesis on e, (H_ψ′) and σ_ψ > 0 (statement block (b)–(e);
for ψ = id: nothing). For every q ≥ 2, δ > 0, K > 0, conditionally on (x, e) ∉ 𝓑 (8.9; P(𝓑) ≤ C_Kn^{-K}) and in every
L^r over (x, e):
`W_q^{Eucl}(Law(Wx, Wᵀψ(Wx,e)), Law(Gx, Gᵀψ(Gx,e))) ≤ C n^{δ}`,
with C as in the statement block (depending on (W_n)_n through G2 for T1 with ψ ≠ id, and only on (ν_k)_{k≤k₀} for
ψ = id). Hence (Corollary V′) T1, T2 and z = WᵀWx satisfy G10's bound Õ(n^{-1/2}) in every W_q.
*Proof* [fix4 R3 G-1]. Fix δ ∈ (0, 1) and choose parameters in the non-circular order:
- δ₂ := δ/2, τ := n^{-1+δ};
- P := ⌈12/δ⌉ (so Pδ₂ ≥ 6);
- c_tot(P) := max(c_IBP(P)c_Ω, c_rem(P, κ), c_cut, 3κ + 1), where c_IBP(P) (8.7c), c_Ω = 3κ + 1 (8.9), c_rem(P, κ)
  (8.4c) and c_cut = κ + 1 (3.1) depend only on (P, κ) and not on δ₃, δ₄, δ′;
- δ₃ := δ/(8P), and δ₄ = δ′ := δ/(16P·c_tot(P)).
Then δ₄ = δ′ ≤ δ₃, δ₃ + (κ + 1)(δ₄ + δ′) < δ₂/4 (8.4c's exponential-moment condition),
Pδ₃ + c_IBP(P)c_Ω(δ₄ + δ′) ≤ δ/8 + δ/(8P) ≤ δ/4, and
3/2 − P(δ₂ − δ₃) + (P + 1)δ₃ + c_rem(P, κ)(δ₄ + δ′) ≤ 3/2 − 6 + δ/4 + δ/48 < −4 < −1.
(1) Lemmas 8.2, 8.3: replace W by W̃ and ψ by ψ̃ (cost Cn^{-K} in L^q(·|x, e) off 𝓑, using k₀ moments).
(2) Cut (3.1): ‖S(W̃) − S(Y_{1−τ})‖_{L^q(·|x,e)} ≤ C√(τn)·n^{c_cut(δ₄+δ′)} ≤ Cn^{δ/2 + δ/(8P)} ≤ Cn^{3δ/4}.
(3) Smoothing at both ends: W_q(μ_s, μ_s^ε) ≤ Cn^{δ₂} = Cn^{δ/2} (8.4a(i)), s ∈ {0, 1−τ}.
(4) W_q(μ_0^ε, μ_{1−τ}^ε) ≤ ∫₀^{1−τ}sup_φ E⟨Ṡ_s, φ_ε(S_s)⟩ds (8.4a(ii)). By Lemma 3.3 with F_e = ⟨∂_eS, φ_ε(S)⟩ the
integrand is Σ_{p=3}^P(main term p) + Σ_e E R_e. Remainders ≤ n^{-1} (8.4c). Main terms (Prop 8.8′):
`∫₀^{1−τ} n^{(3−p)/2 + δ/4}(1 + (1 − s)^{-(p−1)/2}) ds ≤ C n^{δ/4}(log n·1_{p=3} + (τn)^{(3−p)/2}) ≤ C n^{δ/4} log n ≤ C n^{δ/2}`.
(5) Triangle inequality: W_q(Law S(W), Law S(G)) ≤ Cn^{δ} for (x, e) ∉ 𝓑. On 𝓑 use the independent coupling:
‖ |S(W)| + |S(G)| ‖_{L^{2q}} ≤ C√n·Π-moments, and P(𝓑)^{1/(2r)} ≤ Cn^{-K/(2r)} with K ≥ 2r makes the L^r-over-(x, e)
contribution ≤ C. Corollary: as Corollary V′ in §5 (measurable selection, Π-Lipschitz post-processing, G1). ∎
The ψ = id case uses no truncation of ψ (δ₄ = 0) and (H_ψ′) is automatic; it needs entries' moments up to
k₀ = max(2q(P + 2), 4, ⌈8q(K + 2)/δ₃⌉) [fix4 R3 G-7].

### 8.11 General programs: what the spectral lemma reduces to

**Prop 8.11 (factorisation, every program) [proved].** Let W be one non-Gaussian matrix (others Gaussian or also
interpolated: treat the concatenation), S := the vector of all W- and Wᵀ-MatMul outputs of the program (in program
order), X := the n×k array of inputs of the W-MatMuls, U := the n×l array of inputs of the Wᵀ-MatMuls (Nonlin, Avg and
other matrices are functions of earlier S-coordinates and of W-independent data). Then
DS(Y)[E] = 𝓛(Y)(EX, EᵀU) with 𝓛 = I + (strictly block-lower-triangular), and
`Γ₀ = n^{-1}Σ_e ∂_eS∂_eSᵀ = 𝓛 C 𝓛ᵀ`, C = Cov(GX, GᵀU | X, U) (the Σ of C Lemma 3.1).
Hence (Ostrowski) the nonzero spectrum of Γ₀ is ≥ min(λ⁺(XᵀX/n), λ⁺(UᵀU/n))/‖𝓛^{-1}‖² (C Lemma 3.1(d)), and
range Γ₀ = 𝓛·range C. ‖𝓛^{-1}‖ ≤ (1 + Λ^d)^{k+l} (each block of 𝓛 − I is a product of operator norms of matrices and
ψ-derivative diagonals).
*Proof.* Chain rule in program order: the m-th MatMul output y_m = Y x_m (or Yᵀu_m) has
∂y_m[E] = E x_m + Y∂x_m[E] (resp. Eᵀu_m + Yᵀ∂u_m[E]); ∂x_m[E] is a linear function of earlier ∂y's (x_m is a function
of earlier MatMul outputs, scalars included). So (∂y_m)_m = 𝓛(Ex_m, Eᵀu_m)_m with 𝓛 unit-triangular. For E = E_{ij}:
n^{-1}Σ_{ij}(E_{ij}X, E_{ij}ᵀU)(…)ᵀ is the covariance of (GX, GᵀU) for G iid N(0,1/n). ∎
For T1 this is Lemma 4.3 (k = l = 1, X = x, U = a). So the spectral input is a statement about the **fixed-size**
(k×k and l×l) Gram matrices of MatMul inputs along the path Y_s.

**Corollary 8.11′ (non-degenerate programs) [proved modulo (G-a), (G-b), (G-c); the small-ball step is calc].** If, after the rewrite ρ of C §5 (splitting
scalar-weighted linear combinations) and removal of exact linear dependencies, the ket Gram matrices
(⟨x_a|x_b⟩)_{a,b≤k} and (⟨u_a|u_b⟩) are nonsingular, then λ⁺(XᵀX/n) ≥ ½λ_min(ket Gram) off an event of probability
≤ C_Kn^{-K} (G2: the finite-n Gram is an Avg-matrix within Õ(n^{-1/2})), and the small-ball argument of 8.9 with the
Gaussian component (the inputs' first MatMul ancestors carry it) gives negative moments; Lemma 8.6(b) follows with
λ_* := min(λ⁺'s)/‖𝓛^{-1}‖². [Phase 4, REF_F1 §4: the earlier sentence "the remaining items use only A Lemma 4,
8.2–8.4, 8.7" was inaccurate — 8.5, 8.5′, 8.6(a,b,d), 8.7c and 8.8(iv) use the single explicit constraint Q of T1.]
The remaining items of §8 then give Theorem V′ for every such program, except for:
* **(G-c) [open] normal frame.** For a general program, ker Γ₀ = 𝓛^{-T}ker C contains one direction per pair
  (W-input x_m, Wᵀ-input u_{m′}), from the exact identities Q_{m,m′} := ⟨u_{m′}, Yx_m⟩ − ⟨Yᵀu_{m′}, x_m⟩ = 0. Needed:
  ker Γ₀ is spanned by the gradients of these k·l bilinear constraints; their Gram matrix is well-conditioned at scale
  n (all negative moments); their Hessians are O(Λ^d). Then the normal parts of ∂_e^mV and of differentiated slots are
  O(n^{-1/2}) (the analogue of 8.5′(i)), which is what the ε-payment needs. For T1, k = l = 1 and this is 8.5′/8.6.
* **(G-b) [open]** admissibility (F2) of derivative slots (D_f∂_e^mV)_f. For ψ = id / T1 it follows from row-locality of
  ∂_f∂_eS; for deeper reuse (e.g. Wψ(Wx) with a later Wᵀ) ∂_f∂_eV is not row-local and (F2) needs a mixed-derivative
  version of A Lemma 4 (frame bounds for Σ_e ∂_f∂_eV-type families). I expect the A-Lemma-4 induction to extend
  (one more index carried through each instruction), but it is not written.
* **(G-a) [open]** degenerate programs: ket Grams singular but finite-n Grams not exactly (e.g. inputs x¹ and
  x¹ + c y with an Avg scalar c, c̊ = 0, giving λ⁺ ≍ n^{-1}). FSWW's leverage identity removes the condition number for
  one pulled-back slot. With k slots, write the pull-back via the projector P onto range Jᵀ:
  ‖K⊙A^{⊗k}‖_HS² = Σ_{e,e′}ξ_eξ_{e′}⟨u_e,u_{e′}⟩(nP_{ee′}/(1−s))^k. It is bounded by the Lemma 4.2 scale **iff**
  max_e ℓ_e = max_e P_{ee} ≤ Cn^{-1}Ω^c (then |P_{ee′}| ≤ max ℓ and Σ|P|^k ≤ (max ℓ)^{k−2}·rank). So the precise next
  lemma for degenerate programs is a **max-leverage bound** ℓ_e ≤ n^{-1+δ} along the path; it holds when λ⁺ ≥ n^{-δ}
  (ℓ_e ≤ n^{-1}|∂_eV|²/λ⁺) and fails in C Lemma 3.1(d)'s numerical example (max ℓ = 0.85). Whether a re-parametrisation
  of near-degenerate inputs (expanding c around c̊) restores it is open. The derivative terms D^iA also involve Γ̄^{-1}
  and would need the same.
* Combined with F3's reduction (G10 ⟺ L*), Theorem V′ for all non-degenerate programs would give G10 for them; I have
  not checked that every statistic in F3's L* is of the "MatMul outputs of one program" form covered by Prop 8.11.

### 8.12 Status table (Phase 5)

| item | status |
|---|---|
| Lemma 1.1, 2.2, Lemmas 3.3, 4.1, 4.2, 4.3 | proved (Lemma 2.2's closing Gaussian remark: calc) |
| Prop 2.3 | heur (Phase 4) |
| 8.1 (per-entry route fails for ±1) | calc (Phase 4) |
| 8.2 (restated), 8.3 (new χ, B1), 8.3′ (ψ̃ inherits (H_ψ′)); 8.4a (AGS hypotheses, B5), 8.4b (D1), 8.4c | proved |
| 8.5, 8.5′ normal components (D2); 8.6 pull-back; 8.7a, 8.7c frame-form IBP (D3), 8.7d (B6), 8.7e (B2); 8.8 (k = 0 case) | proved (Meyer numbering unverified; higher-order inductions and Ω-exponents completed in [fix4 R3 G-1, G-4, G-5]) |
| 8.9 negative moments and Ω-norms under (H_ψ′) incl. s-grid (B4), diagonal G2 uniformity ([fix4 R3 G-2]) and (x, e)-events (B3); Lemma 8.9a; backprop corollary | proved |
| Theorem V′ (ψ = id; T1 under (H_ψ′)); Corollary V′ (T1, T2, WᵀWx at full rate, scope pinned in [fix4 R3 G-6]) | proved from the above ([fix4 R3 G-1..G-7]) |
| old Lemmas 4.4, M, CM; Theorem V (§5); Lemma 8.7b; 8.8(ii)–(iv) | deleted (Phase 5, B7) |
| Prop 8.11 factorisation (all programs) | proved |
| Cor 8.11′ non-degenerate programs | proved modulo (G-a), (G-b), (G-c); small-ball step calc |
| (G-b) mixed-derivative frame bounds ((F3) of directional derivatives); (G-c) normal frame | open |
| (G-a) degenerate programs: max-leverage lemma | open |

---

# Appendix A. Lindeberg route and the frame lemmas (A Lemmas 1–4, 7–8, cited by Parts I–II)

*Source: A_lindeberg.md*

## P443 chunk A — route (a): entry Lindeberg + Gaussian smoothing, for every program

Status (revised after referee report REF_A.md): proofs complete modulo G1, (A0) = TP4b Lemma 4.9.2 with 𝒫 = ∅
(§0.3), and the classical facts of §0.3. Outputs (k* := order of the first entry moment differing from N(0,1/n);
k* = 3 is the general Setup 2.6.4 case, k* = 4 when every entry has μ_3 = 0, e.g. symmetric laws incl. Rademacher):

* **Theorem A1(k*)**: `W_1(Law V(W), Law V(G)) ≤ C n^{-(1/2−1/k*)+δ}`: n^{-1/6} in general, n^{-1/4} for μ_3 ≡ 0.
* **Theorem A** (every program, every q ≥ 1): `W_q(Law V_n, iid ket rows) ≤ C n^{-(1/2−1/k*)/q+δ}`.
* **Theorem B** (smooth observables, class 𝓕(L) ∋ row-additive `n^{-1}Σ_α f(V_α)`, f ∈ C⁴_b):
  `|E F(V_n) − E F(V')| ≤ C L n^{-1/2+δ}`.
* **§9**: the remaining loss is the order-k* term against a merely Lipschitz F (sharp configuration-wise); W_q via Hölder.

Mechanism: Gaussian interpolation `Y_t = √t W + √(1−t) G`; the cumulant expansion is taken first about the
per-entry displaced point (exact deterministic coefficients κ_k, vanishing for Gaussian-matched moments), then
re-expanded to the common point Y_t, where the frame bounds of Lemma 4 make the entry sum summable (Lemma 6); per-entry
remainders are pushed to an order where crude bounds suffice. Lemma 4 is deterministic, polynomial in one random
quantity Λ (operator norms + sup-norms of program vectors).

---------------------------------------------------------------------------------------------------------------------

### 0. Setting, notation, inputs

#### 0.1 Program and configuration
A program 𝒫 at width n has matrices 𝒲 (|𝒲| finite), M vectors 𝐱 (initial vectors 𝐱⁰ among them), scalars 𝐜 (initial
scalars 𝐜⁰ among them), instructions MatMul (`y = Wx` or `y = Wᵀx`), Avg (`c = n^{-1}Σ_α x_α`), OuterNonlin
(`y_α = n^{-r}Σ_{β∈[n]^r} ψ(x_α; x_{β_1}; …; x_{β_r}; c)`, x = tuple of earlier vectors, c = tuple of earlier
scalars; r = 0 is Nonlin). Reuse, both orientations, scalar feedback are allowed.

*Configuration*: `Y = (Y_W)_{W∈𝒲}`, arbitrary real n×n matrices; initial vectors x⁰ ∈ ℝ^{n×M₀}; initial scalars fixed
to the deterministic c₀ unless said otherwise. `V(Y) ∈ ℝ^{n×M}` is the array of all program vectors (columns), a C^∞
function of the entries of Y (finite composition of linear maps and C^∞ maps). Entry index set
`𝓔 = {(W,i,j)}`, `|𝓔| = |𝒲| n²`; `∂_e` = partial derivative of the **program map** `Y ↦ V(Y)` (and of the scalars
`Y ↦ c(Y)`) w.r.t. entry e, with x⁰, c₀ held fixed. Scalars computed by Avg are intermediate quantities of this map, so
`∂_e` is the total derivative through scalar feedback (the repo caution about partial vs total derivative does not
arise: no input of the map depends on Y; random initial scalars are handled separately by a coupling, Lemma 8).

Metric: `d(X,X') = n^{-1/2}‖X−X'‖_F` on ℝ^{n×M}. A d-1-Lipschitz F is Euclidean-Lipschitz with constant n^{-1/2}.

*Smoothness profile* (order K): constants (C_K, d_K) with `|∂^γ ψ(u)| ≤ C_K (1+|u|)^{d_K}` for every ψ of 𝒫 and every
multi-index |γ| ≤ K. Theorem A1(k*) uses K = ⌈3k*/2⌉ (K = 5 for k* = 3), Theorem B uses K = 4.

*Entry laws.* Setup 2.6.4: independent entries, mean 0, variance 1/n, `E|W_e|^k ≤ ν_k n^{-k/2}`. G = independent
Gaussian entries N(0,1/n), independent of W and x⁰. Throughout, `ν'_k := (ν_k^{1/k} + γ_k^{1/k})^k`,
`γ_k = E|N(0,1)|^k`; every `Y_t := √t W + √(1−t) G` (t∈[0,1]) satisfies Setup 2.6.4 with (ν'_k) (Minkowski).

#### 0.2 The random size parameter
`Λ(Y) := 1 + max_{c∈𝐜⁰}|c₀| + Σ_{W∈𝒲} ‖Y_W‖_op + max_{x∈𝐱} ‖x(Y)‖_∞`.
Every Avg-scalar satisfies |c| ≤ Λ, so every argument of every ψ (coordinates and scalars) is ≤ Λ in absolute value,
and every partial of order ≤ K of every ψ, evaluated along the program, is ≤ C_K (1+Λ)^{d_K} ≤ C Λ^{d_K}.

Below, "C, d" denote constants depending only on (𝒫 — its instruction list, M, |𝒲|, the r's —, the smoothness profile
up to the stated order, the derivative order b_max); dependences on ν, p, δ, q, c₀ are written when they enter.


#### 0.3 Inputs used
* **G1** (black box): `W_q(Law V(G; x⁰, c₀), Law V') ≤ C(𝒫,profile,q,δ) n^{-1/2+δ}` for all q ≥ 1, δ > 0, where V'
  = n iid rows of the joint ket at c₀ (deterministic initial scalars c₀ are Õ(n^{-1/2}) around c₀ trivially).
* **(A0)** [fix4 R4 N1]: TP4b Lemma 4.9.2 (`lemma:apriori_moment_control`) in the case 𝒫 = ∅, taken as a given of the
  problem statement (PROMPT §3). Under the non-Gaussian setup (Setup 2.6.4 / Setup 4.9.1: independent mean-zero
  entries, variance (≤) 1/n, k-th moments ≤ ν_k n^{-k/2}; Gaussian initial vectors; ψ polynomially smooth; initial
  scalars with moments of all orders bounded in n), its used form is: for every program vector x and p < ∞,
  `sup_n sup_α E|x_α|^p < ∞` for any sequence of entry laws satisfying Setup 2.6.4, deterministic c₀. MatMul outputs are
  covered by appending an identity Nonlin (which changes no other vector). Caveat: TP4b proves Lemma 4.9.2 for
  OuterNonlin of order r ≥ 2 via a brief adaptation of TP3b, and the exact TP4b TeX is not included in this bundle
  (consistent with Summary §3 and Part I §9; the proof here is complete relative to the given in PROMPT §3).
* Classical facts: Rademacher's theorem (Lipschitz F on ℝ^D is differentiable a.e., ‖∇F‖ ≤ Lip); Gaussian
  integration by parts (Stein's identity `E[a f(a)] = s² E f'(a)` for a ~ N(0,s²), f C¹ with polynomial growth);
  Kantorovich–Rubinstein duality `W_1(μ,ν) = sup_{F 1-Lip} ∫F d(μ−ν)` for μ,ν with finite first moments on a Polish
  space (Villani, *Optimal Transport: Old and New*, 2009, Thm 5.10 and Remark 6.5); Faà di Bruno's formula; Taylor's
  formula with integral remainder.

No other result (no Latała, no Bandeira–van Handel, no Lemma 4.9.3) is used; the operator-norm bound is proved (Lemma 1).

---------------------------------------------------------------------------------------------------------------------

### 1. Probabilistic inputs

**Lemma 1 (trace moments).** Let X be n×n with independent entries, `E X_e = 0`, `E|X_e|^a ≤ κ_a n^{-a/2}` for
2 ≤ a ≤ 2k. Then `E tr (XXᵀ)^k ≤ C_k n` with `C_k = B_{2k} · max(1, max_{a≤2k} κ_a)^k` (B_{2k} = Bell number).
Hence for every p and δ > 0: `E‖X‖_op^p ≤ C(p,δ,(κ_a)_{a≤2k}) n^{δ}`, k = ⌈max(p, p/δ)/2⌉.

*Proof.* `tr(XXᵀ)^k = Σ X_{i_1j_1}X_{i_2j_1}X_{i_2j_2}X_{i_3j_2}⋯X_{i_1j_k}`, a sum over closed bipartite walks of
length 2k. By independence and mean zero, the expectation of a term vanishes unless every distinct entry (edge) e
occurs with multiplicity a_e ≥ 2; then `|E Π| ≤ Π_e κ_{a_e} n^{-a_e/2} = (Π κ_{a_e}) n^{-k}` since Σ a_e = 2k. Then the
number m of distinct edges is ≤ k, the walk's graph is connected, so it has ≤ m+1 ≤ k+1 distinct vertices. Group the
index tuples by the partition of the 2k index positions into equal-value classes (≤ B_{2k} partitions); a partition
with v classes accounts for ≤ n^v tuples, and only v ≤ k+1 contribute. Hence `E tr ≤ B_{2k} max(1,maxκ)^k n^{k+1}n^{-k}`.
For the norm: `‖X‖_op^{2k} ≤ tr(XXᵀ)^k`, so `‖ ‖X‖_op ‖_{L^p} ≤ (C_k n)^{1/(2k)}` for 2k ≥ p; take k ≥ p/(2δ). ∎

**Lemma 2 (moments of Λ)** [fix4 R4 N2]. Under Setup 2.6.4 with (ν_k), deterministic c₀, and (A0): for every p, δ > 0,
`sup_n sup_{t∈[0,1]} n^{-δ} E Λ(Y_t)^p < ∞`. The same holds for any matrix sequence satisfying Setup 2.6.4 (e.g. the
truncated matrix W̃ of F1 8.2 / Part I Lemma TRUNC(b) and its interpolation √tW̃ + √(1 − t)G). The bound depends on the
sequence of entry laws (not only on ν).

*Proof.* Y_t has independent mean-zero entries with κ_a = ν'_a: Lemma 1 bounds `E‖Y_{t,W}‖_op^p ≤ Cn^δ` uniformly in t.
Sup-norms: `E max_α|x_α|^p ≤ (Σ_α E|x_α|^{pm})^{1/m} ≤ (n A)^{1/m}`, m = ⌈1/δ⌉, provided
`A := sup_n sup_{t∈[0,1]} sup_α E|x_α(Y_t)|^{pm} < ∞`. Diagonal argument: at each fixed n,
`sup_{t∈[0,1], α≤n} E|x_α(Y_t)|^{pm} < ∞` (since x_α(Y_t) is polynomially bounded in (Y_t, x⁰) and every moment of
(W, G, x⁰) is finite). Hence if A = ∞, there are strictly increasing n_k → ∞ and (t_k, α_k) with
E|x_{α_k}(Y_{t_k})|^{pm} → ∞; the sequence of laws "Y_{t_k} at width n_k, W otherwise" satisfies Setup 2.6.4 with
(ν'_a), contradicting (A0). ∎
(Displaced configurations of §5 are reduced to Y_t by Lemma 3(a), not by Lemma 2.)

---------------------------------------------------------------------------------------------------------------------

### 2. Deterministic perturbation lemma

**Lemma 3 (one entry, one initial scalar).** There is a polynomial Q (depending on 𝒫 and the profile of order 1) such
that for all n, all configurations Y, x⁰:
(a) if Y' differs from Y only in entry e, `Y'_e = Y_e + Δ`, then `‖V(Y')−V(Y)‖_F ≤ |Δ| Q(Λ(Y)+|Δ|)` and
`Λ(Y') ≤ Q(Λ(Y)+|Δ|)`;
(b) if the initial scalars change from c₀ to c' (same Y, x⁰), then
`d(V(c'), V(c₀)) ≤ |c'−c₀| Q(Λ(Y;c₀) + √n|c'−c₀|)`.
(The √n in (b) is necessary: c₀ = 0, x⁰ ∈ {±1}ⁿ, u = c·x⁰, z = Wu, w = z³ with W one row n^{-1/2}sgn(x⁰_j) gives
Λ(c₀) = O(1) but d ≥ n|Δc|³.)

*Proof (a).* Write `D_x = ‖x(Y')−x(Y)‖_2`, `D_c = |c(Y')−c(Y)|`, λ = Λ(Y)+|Δ|. Induction over instructions, claim
`D ≤ |Δ| Q_•(λ)`. Initial: D = 0. MatMul `y = Wx`: `y'−y = Y_W(x'−x) + 1_{e∈W} Δ e_i x'_j`, so
`D_y ≤ λ D_x + |Δ|(λ + D_x)` (using `|x'_j| ≤ ‖x‖_∞ + D_x`); transpose identical with `e_j x'_i`. Avg:
`D_c ≤ n^{-1/2}D_x`. OuterNonlin: by the mean-value theorem along the segment, every first partial of ψ is
≤ C(1+λ+ΣD)^{d_1} there (sup-norms along the segment are ≤ Λ + D), so
`|y'_α−y_α| ≤ C(1+λ+ΣD)^{d_1} (|x'_α−x_α| + n^{-r}Σ_β Σ_l |x'_{β_l}−x_{β_l}| + Σ|c'−c|)` and
`n^{-r}Σ_β|x'_{β_l}−x_{β_l}| = n^{-1}Σ_γ|x'_γ−x_γ| ≤ n^{-1/2}D_x`; taking ℓ² over α:
`D_y ≤ C(1+λ+ΣD)^{d_1}(2ΣD_x + √n ΣD_c)` and `√n D_c ≤ D_{x(c)}` for the vector whose average c is. All bounds are
|Δ| times a polynomial in λ (as |Δ| ≤ λ). Finally `Λ(Y') ≤ Λ(Y) + |Δ| + Σ_x D_x`.
(b) Same induction with λ := Λ(Y;c₀) + √n|Δc|, Δc = c'−c₀: the perturbation enters through the scalar slots, each
contributing ≤ C(…)^{d_1}√n|Δc| to D_y; the claim is `D ≤ √n|Δc| Q_•(λ)` (sup-norms along the segment are ≤ Λ + D ≤
poly(λ)), and d = n^{-1/2}(Σ_x D_x²)^{1/2}. ∎

---------------------------------------------------------------------------------------------------------------------

### 3. Deterministic derivative lemma (the frame bounds)

For b ≥ 1, a vector x and ξ ∈ ℝ^𝓔 put `T_b(ξ)^x := Σ_e ξ_e ∂_e^b x ∈ ℝⁿ` (diagonal b-th derivative), similarly for
scalars; for the array, `T_b(ξ)^V ∈ ℝ^{n×M}`. Define
`B_b(V) := sup_{‖ξ‖_2 ≤ 1} ‖T_b(ξ)^V‖_F² = sup_{‖g‖_F ≤ 1} Σ_e ⟨g, ∂_e^b V⟩²` (the frame / Bessel constant of the
family (∂_e^b V)_e).

**Lemma 4.** Fix b_max. There are C, d (depending on 𝒫, b_max, profile of order b_max) such that for all n, all
configurations Y, x⁰ and every b ≤ b_max, every vector x and every scalar c of 𝒫:

| | vectors | scalars |
|---|---|---|
| (i) per entry | `max_e ‖∂_e^b x‖_2 ≤ CΛ^d` | `max_e |∂_e^b c| ≤ n^{-1/2} CΛ^d` |
| (ii) column | `max_α Σ_e (∂_e^b x_α)² ≤ n CΛ^d` | `Σ_e (∂_e^b c)² ≤ CΛ^d` |
| (iii) frame | `‖T_b(ξ)^x‖_2 ≤ √n CΛ^d ‖ξ‖_2` | `|T_b(ξ)^c| ≤ CΛ^d ‖ξ‖_2` |

Consequently `‖∂_e^b V‖_F ≤ √M CΛ^d` and `B_b(V) ≤ M n C²Λ^{2d}`.

(Sharpness: for `y = Wx`, x initial, `∂_{ij}y = e_i x_j` and `Σ_{ij}⟨g,e_ix_j⟩² = ‖g‖²‖x‖²`, so B_1 ≥ ‖x‖² ≈ n: the
factor n in (iii)² is attained, by the *localized* parts.)

*Proof.* Outer induction on b, inner induction over instructions in program order; at order b all bounds of orders
< b are available for all vectors and scalars, and all bounds of order b for earlier ones. Λ-powers are merged freely
(Λ ≥ 1). Write `u_e := ∂_e^{b'} z` for derivatives of earlier objects. Elementary facts used: ‖u‖_∞ ≤ ‖u‖_2;
`|a_α| ≤ CΛ^d` for every ψ-partial a evaluated along the program (§0.2).

Initial vectors / scalars: all derivatives vanish.

*MatMul `y = Wx`.* Since Y_W is linear in its entries, Leibniz gives, for e = (W',i,j),
`∂_e^b y = 1_{W'=W} b e_i (∂_e^{b−1}x)_j + Y_W ∂_e^b x` (with `∂^0 x = x`). Let
`s_{b−1} := max_{e,γ}|(∂_e^{b−1}x)_γ|`; s_0 ≤ Λ, and for b ≥ 2 `s_{b−1} ≤ max_e‖∂_e^{b−1}x‖_2 ≤ CΛ^d` by (i).
(i) `‖∂_e^b y‖ ≤ b s_{b−1} + Λ‖∂_e^b x‖`.
(ii) `Σ_e(∂_e^b y_α)² ≤ 2b² Σ_j ((∂^{b−1}_{(W,α,j)}x)_j)² + 2Σ_e⟨w_α, ∂_e^b x⟩² ≤ 2b² n s_{b−1}² + 2Λ² B_b(x)`
(w_α = row α of Y_W, ‖w_α‖ ≤ Λ; `Σ_e⟨g,∂^b_e x⟩² ≤ ‖g‖²B_b(x)`, B_b(x) ≤ nCΛ^d by (iii)).
(iii) `T_b(ξ)^y = b Σ_{(i,j)} ξ_{W,ij} e_i (∂^{b−1}_{ij}x)_j + Y_W T_b(ξ)^x`; the first vector has i-th coordinate
≤ b‖ξ_{W,i·}‖_2 √n s_{b−1}, so its norm is ≤ b√n s_{b−1}‖ξ‖_2.
`y = Wᵀx`: identical with `∂_{(W,i,j)}` producing `e_j x_i`.

*Avg `c = n^{-1}Σ_α x_α`.* `∂_e^b c = n^{-1}⟨1,∂_e^b x⟩`: (i) ≤ n^{-1/2}‖∂^b_e x‖; (ii) `Σ_e ≤ n^{-2}‖1‖² B_b(x)
≤ n^{-1}B_b(x)`; (iii) `|T_b^c| ≤ n^{-1/2}‖T_b^x‖`.

*OuterNonlin `y_α = n^{-r}Σ_β ψ(x_α; x_{β_1};…;x_{β_r}; c)`.* Faà di Bruno: `∂_e^b y_α = n^{-r}Σ_β Σ_π Σ_slots
a^π_{αβ} Π_{B∈π} u^B_{e,γ_B}`, π ranging over set partitions of [b], each block B assigned an argument slot: an
"own" coordinate (γ_B = α), an "other" coordinate (γ_B = β_l), or a scalar (u^B_e = ∂_e^{|B|}c, no coordinate);
`|a^π_{αβ}| ≤ CΛ^d`. Finitely many terms; treat each.

Single block (|π| = 1, the derivative has order b):
* own: coefficient `ā_α = n^{-r}Σ_β a_{αβ}`, |ā_α| ≤ CΛ^d; all three bounds follow from those of x at order b
  ((ii): `Σ_e (ā_α ∂^b_e x_α)² ≤ CΛ^{2d} S_b(x)` with S_b the column bound).
* other: the term is `⟨g^α, ∂_e^b x⟩` with `g^α_γ = n^{-r}Σ_{β:β_l=γ} a_{αβ}`, `|g^α_γ| ≤ CΛ^d/n`,
  `‖g^α‖ ≤ CΛ^d n^{-1/2}`. (i): ℓ² over α of `|⟨g^α,u⟩| ≤ CΛ^d n^{-1/2}‖u‖` is ≤ CΛ^d‖u‖. (ii):
  `Σ_e⟨g^α,∂^b_e x⟩² ≤ ‖g^α‖²B_b(x) ≤ CΛ^d`. (iii): `|⟨g^α, T_b^x⟩| ≤ CΛ^d n^{-1/2}‖T_b^x‖`, ℓ² over α ≤ CΛ^d‖T_b^x‖.
* scalar: coordinate `ā_α ∂_e^b c`: (i) ℓ² ≤ √n CΛ^d n^{-1/2}CΛ^d; (ii) `Σ_e ≤ CΛ^d Σ_e(∂^b_e c)²`; (iii) ℓ² ≤
  √n CΛ^d |T_b^c| ≤ √n CΛ^d ‖ξ‖.

Several blocks (|π| ≥ 2; every block has order < b, so (i)–(iii) hold for it; any block's factor is bounded in sup by
CΛ^d — for vectors by (i), for scalars by (i) as n^{-1/2}CΛ^d ≤ CΛ^d). Pick a block B_1, vector-valued if one exists.
* (i): coordinate α ≤ CΛ^d n^{-r}Σ_β|u^{B_1}_{e,γ_1}|: if γ_1 = α, ℓ² ≤ CΛ^d‖u^{B_1}_e‖; if γ_1 = β_l, it is
  ≤ CΛ^d n^{-1/2}‖u^{B_1}_e‖ per coordinate, ℓ² ≤ CΛ^d‖u^{B_1}_e‖; if all blocks are scalars, coordinate
  ≤ CΛ^d n^{-1/2}, ℓ² ≤ CΛ^d.
* (ii): `Σ_e (coord α)²`: γ_1 = α: ≤ CΛ^d S(u^{B_1}) ≤ nCΛ^d. γ_1 = β_l: `(n^{-1}Σ_γ|u_{e,γ}|)² ≤ n^{-1}Σ_γ u_{e,γ}²`,
  summed over e ≤ n^{-1}·n·S ≤ nCΛ^d. All scalar: `Σ_e Π(∂c)² ≤ CΛ^d Σ_e (∂^{|B_1|}_e c)² ≤ CΛ^d`.
* (iii): pick two blocks B_1, B_2. By Cauchy–Schwarz over e,
  `|Σ_e ξ_e Π_B u^B_{e,γ_B}| ≤ CΛ^d A_{γ_1} (Σ_e (u^{B_2}_{e,γ_2})²)^{1/2} ≤ CΛ^d A_{γ_1} (nCΛ^d)^{1/2}` with
  `A_γ := (Σ_e ξ_e² (u^{B_1}_{e,γ})²)^{1/2}` (for a scalar block drop γ; the column factor of a scalar block is
  ≤ (CΛ^d)^{1/2} ≤ (nCΛ^d)^{1/2}). Now `Σ_γ A_γ² = Σ_e ξ_e²‖u^{B_1}_e‖² ≤ CΛ^d‖ξ‖²`, and for a scalar block
  A ≤ n^{-1/2}CΛ^d‖ξ‖. Coordinate α of `T` is ≤ CΛ^d √n · n^{-r}Σ_β A_{γ_1(α,β)}:
  γ_1 = α ⇒ ℓ² ≤ CΛ^d√n (Σ_αA_α²)^{1/2} ≤ √n CΛ^d‖ξ‖; γ_1 = β_l ⇒ coordinate ≤ CΛ^d√n·n^{-1/2}(Σ_γA_γ²)^{1/2},
  ℓ² ≤ √n CΛ^d‖ξ‖; scalar B_1 ⇒ coordinate ≤ CΛ^d√n n^{-1/2}‖ξ‖, ℓ² ≤ √n CΛ^d‖ξ‖.

Nonlin is the case r = 0. Every bound is of the claimed form; the array bounds follow by summing over the M columns. ∎

Remarks. (1) Lemma 4 is purely deterministic: it holds for every configuration, so it applies verbatim at the
displaced configurations of §5. (2) Only |∂_e c| ≲ n^{-1/2} is used (weaker than TP4b Lemma 4.9.3's n^{-1}); it is
exactly what keeps the ℓ² size of `∂_c ψ · ∂_e c` of order one. (3) The per-entry ℓ² bound (i) is *not* enough for
any summed estimate: Σ_e of per-entry bounds loses √n (see §6); the frame bound (iii) is the essential content.

---------------------------------------------------------------------------------------------------------------------

### 4. Gaussian smoothing of Lipschitz test functions

Let D = nM, Z standard Gaussian on ℝ^D, φ its density. For w_1..w_m ∈ ℝ^D let
`h_m(z; w_1..w_m) := (−1)^m (∂_{w_1}⋯∂_{w_m}φ)(z)/φ(z)` (a polynomial of degree m with top part Π_l⟨z,w_l⟩, by
induction from `∂_w(pφ) = (∂_w p − ⟨z,w⟩p)φ`).

**Lemma 5.** Let F: ℝ^D → ℝ be L-Lipschitz (Euclidean), σ > 0, `F_σ(x) := E F(x+σZ)`. Then F_σ ∈ C^∞ and
(a) `|F_σ − F| ≤ Lσ E‖Z‖ ≤ Lσ√D`;
(b) for k ≥ 1: `∇^kF_σ(x)[v_1,…,v_k] = σ^{-(k−1)} E[⟨∇F(x+σZ), v_1⟩ h_{k−1}(Z; v_2..v_k)]`;
(c) `E h_m(Z;w)² ≤ m! Π_l ‖w_l‖²`; hence `|∇^kF_σ(x)[v_1..v_k]| ≤ σ^{-(k−1)} L √((k−1)!) Π_l‖v_l‖`.
For d-1-Lipschitz F: L = n^{-1/2}, and (a) reads `|F_σ − F| ≤ σ√M`.

*Proof.* (a) trivial. (b) By Rademacher, ∇F exists a.e. with ‖∇F‖ ≤ L; x+σZ has a density, so
`∂_{v_1}F_σ(x) = E⟨∇F(x+σZ),v_1⟩` by dominated convergence (difference quotients bounded by L‖v_1‖). With
`g := ⟨∇F,v_1⟩` bounded measurable, `G(x) = ∫ g(y) σ^{-D}φ((y−x)/σ) dy`, and differentiating under the integral
(derivatives of φ are integrable with locally uniform domination) each `∂_{v}` in x produces `−σ^{-1}(∂_vφ)`; this
gives (b). (c) Gaussian IBP m times: `E[h_m(Z;w) f(Z)] = E[∂_{w_1}⋯∂_{w_m} f(Z)]` for polynomial f. With
f = h_m(·;w) only the top part survives m derivatives: `∂_{w_1..w_m}Π_l⟨z,w_l⟩ = Σ_{π∈S_m}Π_l⟨w_l,w_{π(l)}⟩`, each term
≤ Π‖w_l‖². The bound on ∇^kF_σ is Cauchy–Schwarz in (b). ∎

**Lemma 6 (summed bound at a common point).** In the setting of Lemma 5, for x ∈ ℝ^D, finitely many indices e, vectors
`v^{(1)}_e..v^{(k)}_e` and reals ξ_e:
`|Σ_e ξ_e ∇^kF_σ(x)[v^{(1)}_e,…,v^{(k)}_e]| ≤ σ^{-(k−1)} L B^{1/2} √((k−1)!) (Σ_e ξ_e² Π_{l≥2}‖v^{(l)}_e‖²)^{1/2}`,
`B := sup_{‖g‖≤1} Σ_e ⟨g, v^{(1)}_e⟩²`. (For k = 1: `|⟨∇F_σ(x), Σ_eξ_e v_e⟩| ≤ L B^{1/2}‖ξ‖_2`.)

*Proof.* By (b) the sum is `σ^{-(k−1)} E[Σ_e ξ_e ⟨∇F(x+σZ), v^{(1)}_e⟩ h_{k−1}(Z; v^{(≥2)}_e)]`. Cauchy–Schwarz in e
inside E: `≤ σ^{-(k−1)} E[(Σ_e⟨∇F,v^{(1)}_e⟩²)^{1/2}(Σ_e ξ_e² h²)^{1/2}] ≤ σ^{-(k−1)} L B^{1/2} (Σ_e ξ_e² E h²)^{1/2}`,
then (c). ∎

The key structural point: Lemma 6 needs the **same** x (one configuration) for all e.

---------------------------------------------------------------------------------------------------------------------

### 5. Interpolation identity: displaced point first, then common point

W, G, x⁰ independent; Y_t as in §0.1; `a_e := √(1−t) G_e`, `b_e := √t W_e` (Y_{t,e} = a_e + b_e),
`Ẏ_{t,e} := b_e/(2t) − a_e/(2(1−t))`; `μ_{m,e} := E W_e^m` (μ_1 = 0, μ_2 = 1/n, |μ_m| ≤ ν_m n^{-m/2});
`Ŷ^{(e)}(y)` := Y_t with entry e replaced by y.

**Lemma 7 (general families and gradient case)** [fix4 R4 GAP-1, GAP-2]. Let P ≥ 2, and let (F_e)_{e∈𝓔} be functions of
(Y, x⁰) (independent of (W, G)) such that for each e, `f_e(y) := F_e(Ŷ^{(e)}(y))` is C^P in y with derivatives of order
≤ P polynomially bounded in (y, Ŷ^{(e)}, x⁰) at fixed n. Then for t ∈ (0, 1):
(a) `Σ_e E[Ẏ_{t,e} F_e(Y_t)] = Σ_e Σ_{k=2}^{P−1} κ_{k,e}(t) E f_e^{(k)}(a_e) + Σ_e E R^{(1)}_e`, with the
deterministic coefficients
`κ_{k,e}(t) = (t^{(k−1)/2}/2) [μ_{k+1,e}/k! − μ_{2,e} μ_{k−1,e}/(k−1)!]`
(κ_1 ≡ 0; κ_2 = √t μ_3/4; κ_3 = t(μ_4 − 3μ_2²)/12). κ_{k,e} = 0 whenever μ_{j,e} equals the N(0, 1/n) moment for
j ≤ k + 1 (Stein: μ^{Gauss}_{k+1} = k μ_2 μ^{Gauss}_{k−1}); |κ_{k,e}| ≤ C(ν_{k+1}) n^{-(k+1)/2}.
(b) Consequently,
`Σ_e E[Ẏ_{t,e} F_e(Y_t)] = Σ_{p=3}^{P} Σ_e E[ξ_{e,p} ∂_e^{p−1} F_e(Y_t)] + Σ_e E R_e`,
where `ξ_{e,p} = Σ_{k=2}^{p−1} κ_{k,e}(t) (−b_e)^{p−1−k}/(p−1−k)!` is **W_e-measurable** (deterministic given W, and
purely deterministic for p = 3: ξ_{e,3} = κ_{2,e}(t); for p ≥ 4 it depends on b_e = √t W_e and belongs inside E),
`‖ξ_{e,p}‖_{L^r} ≤ C(P, r, ν_{≤ max(P, Pr)}) n^{-p/2}`, and ξ_{e,p} ≡ 0 for p < k* if every entry's moments of order
≤ k* − 1 are Gaussian.
R^{(1)}_e and R_e are finite sums of terms `η ∫_0^1 w(s) ∂_e^P F_e(Ŷ^{(e)}(a_e + s'b_e)) ds` (0 ≤ w ≤ 1,
s' ∈ {s, 1 − s}), η a monomial in b_e times a deterministic factor, `‖η‖_{L^r} ≤ C(P, r, ν_{≤(P+1)r}) n^{-(P+1)/2}`.
All constants are uniform in t ∈ (0, 1).
- *Gradient special case.* If H ∈ C^{P+1} has polynomially bounded derivatives (e.g. H = F_σ∘V for d-1-Lipschitz F, or
  H = F∘V for F ∈ 𝓕(L) in §7), taking F_e := ∂_eH gives d/dt E H(Y_t) = Σ_e E[Ẏ_{t,e} ∂_eH(Y_t)] (dominated convergence
  on compacts of (0, 1)), with ∂_e^{p−1}F_e = ∂_e^pH and ∂_e^PF_e = ∂_e^{P+1}H.
- *Truncated entries.* When W is replaced by a Setup 2.6.4 matrix W̃ with |√nW̃_e| ≤ n^{δ₃} a.s. (and Var W̃_e = 1/n, so
  κ_{1,e} = 0 still holds), |b_e| ≤ n^{-1/2+δ₃} a.s. yields the deterministic bounds
  `|ξ_{e,p}| ≤ C_P n^{-p/2 + Pδ₃}` and `|η| ≤ C_P n^{-(P+1)/2 + (P+1)δ₃}` a.s.

*Proof.* (a) Fix e and drop the index. Notice f_e is independent of (W_e, G_e) and f_e^{(m)}(Y_{t,e}) = ∂_e^m F_e(Y_t).
Stein for a ~ N(0, (1 − t)/n), independent of b and f: `E[a f(a + b)]/(2(1 − t)) = (1/2n) E f'(a + b)`. Taylor in b
about the displaced point a, independence of b from f^{(m)}(a), and E b^j = t^{j/2}μ_j:
`E[b f(a + b)]/(2t) = Σ_{m=1}^{P−1} (t^{(m−1)/2} μ_{m+1}/(2·m!)) E f^{(m)}(a) + E[b^{P+1}∫_0^1(1−s)^{P−1}f^{(P)}(a+sb)ds]/(2t(P−1)!)`,
`(1/2n)E f'(a + b) = Σ_{j=0}^{P−2} (μ_2 t^{j/2}μ_j/(2·j!)) E f^{(j+1)}(a) + (μ_2/2) E[b^{P−1}∫_0^1(1−s)^{P−2}f^{(P)}(a+sb)ds]/(P−2)!`.
Subtracting and collecting E f^{(k)}(a) (m = k, j = k − 1) gives κ_k; `b^{P+1}/t = t^{(P−1)/2}W^{P+1}`. Summing over e
proves (a).
(b) Re-expand each f^{(k)}(a), 2 ≤ k ≤ P − 1, about the common point a + b:
`f^{(k)}(a) = Σ_{l=0}^{P−1−k} ((−b)^l/l!) f^{(k+l)}(a + b) + ((−b)^{P−k}/(P−1−k)!)∫_0^1(1−s)^{P−1−k}f^{(P)}(a+(1−s)b)ds`,
where `f^{(k+l)}(a + b) = ∂_e^{k+l} F_e(Y_t)` (equals ∂_e^{k+l+1}H(Y_t) when F_e = ∂_eH); collect by p = k + l + 1.
Moments: `|b|^l ≤ |W_e|^l`, `‖W_e^l‖_{L^r} ≤ ν_{lr}^{1/r} n^{-l/2}`; each coefficient has total order p (resp. P + 1).
The re-expanded coefficients depend on b_e, hence on Y_t; this is harmless because Lemma 6 is deterministic in ξ and the
expectation is taken afterwards with Hölder (and in Part I §7 / F1 §8 the Malliavin calculus is conditional on W, so
Dξ_{e,p} = 0). ∎

Remark. Expanding about the common point first (the earlier draft) produces a random order-3 coefficient −b_e/(2n) for
every law, hiding the matched-moment cancellation; expanding about the displaced point first makes the leading
coefficient deterministic and exactly zero up to the first non-Gaussian moment.

---------------------------------------------------------------------------------------------------------------------

### 6. Theorem A1 (Lindeberg comparison in W_1)

**Theorem A1(k\*).** Setup 2.6.4 with (ν_k), deterministic initial scalars c₀, (A0). Let k* ≥ 3 be such that for every
n and e, `E W_e^j = E N(0,1/n)^j` for j ≤ k*−1 (no extra condition for k* = 3; k* = 4 iff all μ_{3,e} = 0). Let
P := ⌈3k*/2⌉ − 1 and assume a smoothness profile of order P+1 = ⌈3k*/2⌉. For every δ > 0 there is C (depending on
𝒫, profile_{P+1}, c₀, M, δ, the entry-law sequence through (A0), and ν_a for a ≤ a₀(𝒫,P,δ): ν_{2(P+1)} from Lemma 7
and ν'_a, a ≤ 2k(p,δ), from Lemma 1) such that for all n and σ ∈ (0,1]
`sup_{F d-1-Lip} |E F_σ(V(W)) − E F_σ(V(G))| ≤ C n^{δ}(Σ_{p=k*}^{P} σ^{-(p−1)} n^{1−p/2} + σ^{-P} n^{1−P/2})`, hence
`W_1(Law V(W;x⁰,c₀), Law V(G;x⁰,c₀)) ≤ C' n^{-(1/2−1/k*)+δ}` (σ = n^{-(1/2−1/k*)}).
k* = 3: P = 4, profile order 5, `2√Mσ + Cn^δ(σ^{-2}n^{-1/2} + σ^{-3}n^{-1} + σ^{-4}n^{-1})`, rate n^{-1/6}.
k* = 4 (μ_3 ≡ 0, e.g. symmetric or Rademacher entries): P = 5, profile order 6,
`2√Mσ + Cn^δ(σ^{-3}n^{-1} + σ^{-4}n^{-3/2} + σ^{-5}n^{-3/2})`, rate **n^{-1/4}**.

*Proof.* Lemma 7(b); integrate t over (0,1). Write ∂_e^p H by Faà di Bruno:
`∂_e^p H = Σ_π ∇^{|π|}F_σ(V)[∂_e^{|B_1|}V, …, ∂_e^{|B_k|}V]`, k = |π|.

*Main terms (k* ≤ p ≤ P), common point Y_t.* For a partition with k blocks, Lemma 6 with v^{(1)}_e = ∂_e^{|B_1|}V,
L = n^{-1/2}, B = B_{|B_1|}(V) ≤ MnC²Λ^{2d} and ‖∂^{|B_l|}_eV‖ ≤ √M CΛ^d (Lemma 4 at Y_t, b_max = P+1) gives
`|Σ_e ξ_{e,p} ∇^k F_σ[…]| ≤ C σ^{-(k−1)} Λ(Y_t)^{d'} ‖ξ_p‖_2`, `‖ξ_p‖_2 := (Σ_e ξ_{e,p}²)^{1/2}`
(k = 1: `n^{-1/2}‖T_p(ξ_p)^V‖_F ≤ n^{-1/2}(B_p)^{1/2}‖ξ_p‖_2`). By Minkowski in L^{r/2},
`‖ ‖ξ_p‖_2 ‖_{L^r} ≤ (Σ_e ‖ξ_{e,p}‖²_{L^r})^{1/2} ≤ C n^{1−p/2}`. Hölder and Lemma 2:
`|E Σ_e ξ_{e,p} ∂^p_e H(Y_t)| ≤ C n^{δ} σ^{-(p−1)} n^{1−p/2}` (σ ≤ 1); terms with p < k* vanish.

*Remainders (order P+1), displaced points.* By Lemma 5(c) and Lemma 4(i) at Y' = Ŷ^{(e)}(a_e+s'b_e):
`|∂_e^{P+1} H(Y')| ≤ C σ^{-P} n^{-1/2} Λ(Y')^{d}`; by Lemma 3(a) (|Δ| ≤ |W_e|), `Λ(Y') ≤ Q(Λ(Y_t) + |W_e|)`, with
moments ≤ Cn^δ (Lemma 2 and entry moments). Hence `Σ_e |E R_e| ≤ |𝒲| n² · C n^{-(P+1)/2} σ^{-P} n^{-1/2} n^δ =
Cσ^{-P}n^{1−P/2+δ}`.

Rate: at σ = n^{-θ}, θ = 1/2 − 1/k*, the order-p term is `n^{-θ} n^{1−p/k*} ≤ n^{-θ}` for p ≥ k* (each extra order
gains σ^{-1}n^{-1/2} = n^{-1/k*}), and the remainder is `n^{1−P/k*} ≤ n^{-θ}` iff P+1 ≥ 3k*/2. Add `|F − F_σ| ≤ σ√M`
twice (Lemma 5(a)) and use Kantorovich–Rubinstein. The constant does not depend on F. ∎

Why the remainder order: a per-entry bound of an order-q term costs `n^{(3−q)/2}σ^{-(q−1)}`, a summed bound (Lemma 6,
common point only) costs `σ^{-(q−1)}n^{1−q/2}`, √n less.

---------------------------------------------------------------------------------------------------------------------

### 7. Theorem B (smooth test functions: n^{-1/2})

Let `𝓕(L)` be the set of F ∈ C⁴(ℝ^{n×M}) with `|∇F(x)[v]| ≤ L n^{-1/2}‖v‖` and
`|∇^kF(x)[v_1..v_k]| ≤ L n^{-1} Π‖v_l‖` for k = 2,3,4 (norms Frobenius). It contains:
row-additive `F = n^{-1}Σ_α f(X_α)` with `‖f^{(k)}‖_∞ ≤ L` (k = 1..4), since
`n^{-1}Σ_α Π_l‖v_{l,α}‖ ≤ n^{-1}Π_l‖v_l‖_F` for k ≥ 2 (Hölder, ‖·‖_k ≤ ‖·‖_2); smooth functions Φ of finitely many
such row averages (chain rule; constants depend on Φ); every F with `|∇^kF[v]| ≤ L n^{-k/2}Π‖v_l‖` (k ≤ 4), i.e. C⁴
with bounded derivatives in the d-geometry.

**Theorem B.** Setup 2.6.4, profile of order 4, (A0), initial scalars c⁰ with `‖c⁰−c₀‖_{L^p} ≤ K_p n^{-1/2+δ}`
for all p, δ. Then for every δ > 0, `sup_{F∈𝓕(L)} |E F(V_n) − E F(V')| ≤ C L n^{-1/2+δ}`,
C = C(𝒫, profile_4, c₀, (K_p), M, δ, entry laws via (A0), ν_a for a ≤ max(8, 2k(p,δ))), V' = iid ket rows at c₀.

*Proof.* (1) Initial scalars: F is L-Lipschitz in d, so `|E F(V(W;c⁰)) − E F(V(W;c₀))| ≤ L E d ≤ C L n^{-1/2+δ}`
(Lemma 8). (2) Lemma 7(b) for H = F∘V with P = 3 (no smoothing); ξ_{e,3} = κ_{2,e} is deterministic. Main terms
(p = 3, Y_t): k = 1: `|⟨∇F, T_3(ξ_3)^V⟩| ≤ Ln^{-1/2}B_3^{1/2}‖ξ_3‖_2` ⇒ `CLn^{-1/2+δ}`; k = 2,3: per entry
`|ξ| L n^{-1} Π‖∂V‖`, summed `≤ L n^{-1} Σ_e|κ_{2,e}| CΛ^d ≤ CLn^{-1/2}Λ^d`. Remainders (order 4, displaced): k = 1:
`|𝓔| n^{-2} L n^{-1/2}`; k ≥ 2: `|𝓔| n^{-2} L n^{-1}`; both ≤ CLn^{-1/2+δ} (Lemmas 4(i), 3(a), 2).
(3) `|E F(V(G;c₀)) − E F(V')| ≤ L W_1(…) ≤ CLn^{-1/2+δ}` by G1. ∎

---------------------------------------------------------------------------------------------------------------------

### 8. From W_1 to W_q, initial scalars, final theorem

**Lemma 8 (initial scalars).** If `‖c⁰−c₀‖_{L^p} ≤ K_p n^{-1/2+δ}` for all p, δ (c⁰ may depend arbitrarily on W, x⁰),
then on the common probability space `‖d(V(W;c⁰), V(W;c₀))‖_{L^q} ≤ C n^{-1/2+δ}`
(C depends on 𝒫, profile_1, c₀, (K_p), q, δ and Lemma 2's constant); in particular W_q of the two laws obeys the same.

*Proof.* Lemma 3(b): `d ≤ |c⁰−c₀| Q(Λ(W;c₀) + √n|c⁰−c₀|)`. Since `‖√n|c⁰−c₀|‖_{L^p} ≤ K_p n^{δ}` and
`E Λ(W;c₀)^p ≤ Cn^δ` (Lemma 2, t = 1), Hölder gives `‖Q(…)‖_{L^{2q}} ≤ Cn^{δ'}` and the claim. ∎

**Lemma 9 (W_1 → W_q).** If `E d(X,0)^ρ, E d(X',0)^ρ ≤ A_ρ` and W_1(Law X, Law X') ≤ ε, then for 1 < q < ρ,
`W_q ≤ ε^{(ρ−q)/(q(ρ−1))} (2^ρ A_ρ)^{(q−1)/(q(ρ−1))}`.

*Proof.* Take a coupling with `E d(X,X') ≤ ε + η` (η ↓ 0; no optimal plan needed). Hölder with exponents
(ρ−1)/(ρ−q), (ρ−1)/(q−1) applied to `d^q = d^{(ρ−q)/(ρ−1)} d^{ρ(q−1)/(ρ−1)}` gives
`E d^q ≤ (E d)^{(ρ−q)/(ρ−1)}(E d^ρ)^{(q−1)/(ρ−1)}`, and `E d(X,X')^ρ ≤ 2^{ρ−1}(E d(X,0)^ρ + E d(X',0)^ρ)`. ∎

Moments: for ρ ≥ 2, Jensen gives `d(V,0)^ρ = (n^{-1}Σ_α‖V_α‖²)^{ρ/2} ≤ n^{-1}Σ_α‖V_α‖^ρ`, so A_ρ = O(1) for V(W) and
V(G) by (A0).

**Theorem A (vector rate, every program).** Setup 2.6.4 with (ν_k), (A0), initial scalars Õ(n^{-1/2}) around c₀ in
every L^p, k* and profile order ⌈3k*/2⌉ as in Theorem A1(k*). For every q ∈ [1,∞) and δ > 0,
`W_q(Law V_n, Law V') ≤ C n^{-(1/2−1/k*)/q+δ}`: n^{-1/(6q)} in general, n^{-1/(4q)} if all μ_{3,e} = 0;
V' = n iid rows of the joint ket at c₀. All reuse patterns (Wφ(Wx); Wx and Wᵀy together; tied weights; backprop
through the same W), scalar feedback and OuterNonlin are covered.

*Proof.* Triangle inequality for W_q:
`W_q(V(W;c⁰), V(W;c₀))` [Lemma 8: Õ(n^{-1/2})] `+ W_q(V(W;c₀), V(G;c₀))` [Theorem A1(k*) + Lemma 9, ρ large]
`+ W_q(V(G;c₀), V')` [G1: Õ(n^{-1/2})]. Given δ, choose ρ with `θ(ρ−q)/(q(ρ−1)) ≥ θ/q − δ/2`, θ = 1/2 − 1/k*. ∎

---------------------------------------------------------------------------------------------------------------------

### 9. What blocks n^{-1/2} in this route

**(O1) The order-k\* term against a Lipschitz F (proved sharpness, configuration-wise only).** After Lemma 7(a) the
leading coefficient κ_{k*−1,e} is deterministic, and Theorem A1 is limited exactly by bounding
`E[Σ_e κ_{k*−1,e} ∂_e^{k*}H(·)]` by its configuration-wise size `σ^{-(k*−1)}n^{1−k*/2}`. Lemma 6 is sharp at fixed
configurations: for k* = 3, take x = φ(x⁰) with E φ(g)³ ≠ 0, y = Wx, `μ_{3,e} = κ n^{-3/2}` (κ ≠ 0),
`F(V) = (σ/n)Σ_i cos(y_i/σ)` (d-1-Lipschitz). Then `F_σ = e^{-1/2}F`, `∂_eV = e_i x_j` (y column), and
`Σ_e κ_{2,e} ∂_e³F_σ(V) = (√t/4) e^{-1/2} σ^{-2} n^{-1} Σ_i sin(y_i/σ) Σ_j κ n^{-3/2}x_j³
≈ (√t/4) e^{-1/2} κ Eφ³ · σ^{-2}n^{-1/2} · (n^{-1}Σ_i sin(y_i/σ))`,
which is ≍ σ^{-2}n^{-1/2} at configurations with sin(y_i/σ) ≈ 1 for most i. At typical configurations it is
exponentially small (y_i has a smooth law), so beating θ = 1/2 − 1/k* needs an integration by parts against
Law V(Y_t) in the directions where F is rough. Law V is singular for general programs (Nonlin columns are functions of
others), so this would be a Malliavin-type IBP in the entry / initial-vector variables; we do not see how to do it
uniformly over programs. For every finite k* the exponent stays < 1/2.

**(O2) W_q, q > 1.** The W_q-dual potentials are not globally Lipschitz, so the route reaches W_q only through W_1 plus
moments (Lemma 9), dividing the exponent by q.

**Exchangeability (proved, no gain).** Under Setup 2.6.4 entries are independent but not identically distributed, so
Law V need not be row-exchangeable. With iid entries it is (V(PWPᵀ, Px⁰) = PV), and the Kantorovich–Rubinstein
supremum may be restricted to permutation-symmetric F; the (O1) example is symmetric.

**Heuristic (unproved) remarks.**
* Smoothing only in spread directions: the (O1) example has only localized derivatives (`∂_eV = e_i x_j`).
* Small Gaussian component (`√(1−τ)W + √τ G'`, then IBP in G'): our accounting gives an O(τ^{-1}) bound for the
  order-3 term (each entry-space IBP costs `τ^{-1/2} n|G'_e|`, and `‖DV[Δ]‖` can be ≍ √n through the localized part),
  i.e. no rate.
* Otto–Benamou–Brenier (`W_2 ≤ ∫‖v_t‖_{L²(μ_t)}dt`, `v_t = E[∂_tV(Y_t)|V(Y_t)]`): bounding ‖v_t‖ requires testing
  against rough L² fields, which differentiates them in the cumulant expansion — (O1) again.

**What would reach n^{-1/2} along this line.** Either a quantitative regularity statement for Law V(Y_t) strong enough
to integrate the order-k* term by parts down to first derivatives of F at cost O(n^{-1/2}) uniformly in σ, or an
explicit coupling (route (b)/G3 type), where the moment mismatch is paid per row in L^p rather than against a rough
test function.

---------------------------------------------------------------------------------------------------------------------

### 10. Dependencies and formalisation notes

* Constant chains: Lemma 1 ← (ν'_a)_{a≤2k}, k = k(p,δ); Lemma 2 ← Lemma 1, (A0) (diagonal argument; constants depend
  on the entry-law sequence); Lemma 3 (a),(b) deterministic — (a) supplies Λ at the displaced points of Lemma 7;
  Lemma 4 deterministic (𝒫, b_max, profile_{b_max}); Lemmas 5–6 pure analysis on ℝ^D (dimension-free constants);
  Lemma 7 ← ν_a, a ≤ (P+1)r; Theorem A1(k*) ← all with P = ⌈3k*/2⌉ − 1, profile order P+1; Theorem B ← P = 3,
  profile order 4; Theorem A ← A1(k*), Lemmas 8–9, G1.
* Lean: Lemmas 1, 3, 4 (finite combinatorics; finite-dimensional calculus by induction over the instruction list),
  5–7 (Taylor, Gaussian IBP, Rademacher — Mathlib has `LipschitzWith.ae_differentiableAt` in finite dimension) are
  formalisable. Kantorovich–Rubinstein duality (direction W_1 ≤ sup_F) is, as far as I know, not in Mathlib.
* Not used: TP4b Lemma 4.9.2 for 𝒫 ≠ ∅, Lemma 4.9.3, any operator-norm theorem beyond Lemma 1, G3.

---

# Appendix B. Single-orientation programs (B Lemma F, cited by Part I)

*Source: B_single_orientation.md*

## B — Single-orientation programs under Setup 2.6.4: W_q rate Õ(n^{-1/2})

### 0. Result in one paragraph

**Theorem B (main).** Consider a NE⊗OR⊤ program under Setup 2.6.4 in which every matrix is used only as `W` (never
`Wᵀ`) or only as `Wᵀ`, any number of times, on vectors that may depend on it (Nonlin, OuterNonlin, Avg feedback, other
matrices, in any order). Then for every finite q ≥ 1,
W_q(Law V_n, Law(n iid rows of the joint ket at c₀)) = Õ(n^{-1/2}).
More generally it suffices that every **non-Gaussian** matrix is single-orientation; Gaussian matrices may be used in
both orientations.

**Dependencies.**
- Givens: G1, G2, and Lemma 4.9.2 with 𝒫 = ∅ as packaged in G2.
- **FSWW Prop 3.1** (arXiv:2610.35354, unrefereed), through Lemma C\*. The result rests on it. Theorem 1 (§4) also
  needs it, with k = 2.
- Two classical measure-theory facts (§2, Lemma C′).
Everything else is proved here.

Contents:
- §1 setting and reductions;
- §2 tools;
- §3 construction and difference calculus;
- §4 Theorem (ii) `g² = Wφ(Wx)`;
- §5 KEY lemma and Theorem B;
- §6 Theorem (iii) and other instances;
- §7 where the method stops for `W` and `Wᵀ` together;
- §8 constants, dependencies, Lean notes.

Kets: in a single-orientation program no MatMul input depends on any `Ŵᵀz` for the same `W`, so every Dot part
(TP4b Def 2.6.5, eq. `eqn:dotket`; Rem 2.6.6) vanishes. The proof does not use this: it compares with the Gaussian
program and hands that to G1.

**Approach.**
1. Freeze the scalars once.
2. Replace one matrix at a time.
3. For one matrix `W`, build the Gaussian `G` row by row. Row α is coupled (Lemma C\*) against the MatMul inputs
   evaluated in a **hybrid cavity** run: rows < α already Gaussian, row α a fresh Gaussian row `Z_α`, rows > α still
   `W`.
4. Everything reduces to `‖(W−G)y(G)‖ = Õ(1)` for each `W`-input `y` (KEY lemma). Expanding `y(G) − y(cavity)` along
   the program DAG leaves three kinds of terms:
   - the coordinate-α source, paired with an 𝓕_α-measurable vector: small by independence;
   - mean-value corrections: small by an ℓ^∞ bound on `Mᵀ(W_α−G_α)` for 𝓕_α-measurable `M`;
   - masked sources `1(β>α)` with α-independent operators: these sum to nested triangular truncations, bounded by
     `⌈log₂ n⌉‖·‖_op` (Lemma KP).

Only coordinatewise moments are used (Lemma 4.9.2 with 𝒫 = ∅). The CAUTION in G2 about finer derivative bounds does
not arise.

---

### 1. Setting, notation, reductions

**Notation.**
- `‖·‖` is the Euclidean norm (Frobenius for arrays); `‖·‖_op` is the operator norm.
- `e_α` is a basis vector; `Π_{>α} = diag(1(β>α))_β`.
- `T_>(Y)_{αβ} = Y_{αβ}1(β>α)`.
- `M_α` is row α of the matrix M.
- `X = Õ(n^a)` (X possibly indexed by α) means: ∀p ∈ [1,∞), δ > 0 ∃C = C(p,δ,data) with `‖X‖_{L^p} ≤ C n^{a+δ}` for
  all n (and α). *data* = ((ν_k), profile, program, q).
- Õ is closed under finite sums and, by Hölder, finite products.
- **p-range caveat.** The coupling of Lemma C′ is built for one exponent p₀ (it is an optimal plan for |·|^{p₀}).
  Every Õ statement below holds for p ≤ p₀/c(N): the proof uses at most c(N) Hölder splittings. For target q and δ,
  fix p₀ = p₀(q, δ, program) large. So "Õ" means: for all p up to that bound.

**Runs.** Initial vectors `x⁰` (iid N(0,1)) and matrices 𝒲 give program vectors `u¹,…,u^N`.
`V = [u¹…u^N] ∈ ℝ^{n×N}` and `d(V,V') = n^{-1/2}‖V−V'‖`. Every coupling gives W_q ≤ ‖d‖_{L^q}, so

> it suffices to build couplings with `‖V − V'‖ = Õ(1)`.  (1.1)

**R1 (freeze the scalars, once, on the original program).** Let P̊ be P with every scalar argument of every ψ
replaced by its deterministic limit: initial scalars by c₀, Avg outputs by c̊. Then `ψ̃(·) := ψ(·; c̊)` is C^∞ with
the same polynomial profile, so P̊ is a legitimate program. It has no random scalars, and its kets equal P's
(Def 2.6.5 uses only c̊).

*Lemma F.* For the original matrices 𝒲 (Setup 2.6.4), `‖V − V̊‖ = Õ(1)`.
*Proof.* Induction over instructions with Δ^i = u^i − ů^i.
- MatMul: `‖MΔ‖ ≤ ‖M‖_op‖Δ‖`, with ‖M‖_op = Õ(1) by Lemma OP.
- Nonlin ψ(x;c): by the coordinatewise mean-value theorem,
  `|Δ_β| ≤ CΠ^m(Σ_l|Δ^{j_l}_β| + |c−c̊|)`, where Π = 1 + max_{i,β}(|u^i_β|+|ů^i_β|) + |c| + |c̊|.
  Hence `‖Δ‖ ≤ CΠ^m(Σ_l‖Δ^{j_l}‖ + √n|c−c̊|)`.
- OuterNonlin: each coordinate is bounded by `CΠ^m(|Δ_β| + r·n^{-1}Σ_γ|Δ_γ| + |c−c̊|)`, and
  `n^{-1}Σ_γ|Δ_γ| ≤ n^{-1/2}‖Δ‖`; then square and sum.
- Bounds used: Π = Õ(1) by Lemma 4.9.2 (𝒫 = ∅, inside G2) and Lemma M (both programs run on the same Setup 2.6.4
  matrices). [fix4 R5 (H2)] MatMul outputs are covered by Lemma 4.9.2 by appending an identity Nonlin; initial vectors
  with iid N(0, Σ⁰) rows (Part I (H2)) reduce to iid N(0, 1) initial vectors x̃⁰ via the linear Nonlin
  x⁰ = x̃⁰(Σ⁰)^{1/2}. `|c−c̊| = Õ(n^{-1/2})` by G2 for scalars computed by the program, and by hypothesis for initial
  scalars. Finally `√n·Õ(n^{-1/2}) = Õ(1)`.
- Only sup-norms of each run (Π) and ℓ²-norms of the perturbation are used. ∎

G1 applies to P̊ with Gaussian matrices (initial scalars deterministic). So, by Lemma F and the W_q triangle
inequality, **it suffices to treat P̊**. From now on every program is frozen. Avg instructions are dropped (their
outputs are unused), and no scalars remain. This order (freeze first) avoids any assumption on the joint law of initial
scalars and matrices in the hybrids below.

**R2 (orientation).** If a matrix `A` is used only as `Aᵀ`, rename `B := Aᵀ`: it has independent entries with the same
moments, and the ket rules depend only on the symbol. **WLOG every non-Gaussian matrix is used only forward.**

**R3 (one matrix at a time).** Let 𝒲_ℓ = (G¹,…,G^ℓ, W^{ℓ+1},…,W^L) be mutually independent and independent of x⁰, with
G^i iid N(0,1/n) entries; each 𝒲_ℓ satisfies Setup 2.6.4. Then
W_q(Law V̊(𝒲_0), kets) ≤ Σ_ℓ W_q(Law V̊(𝒲_{ℓ−1}), Law V̊(𝒲_ℓ)) + W_q(Law V̊(𝒲_L), kets),
and the last term is Õ(n^{-1/2}) by G1. So it suffices to prove:

> **Theorem R (one-matrix replacement).** Frozen program; 𝒲 under Setup 2.6.4; `W ∈ 𝒲` used only forward;
> `E := (x⁰, 𝒲∖{W})`. There is a coupling of (E,W) with a matrix G with iid N(0,1/n) entries, independent of E,
> such that `‖V(E,W) − V(E,G)‖ = Õ(1)`.

Environment matrices may be used in either orientation in Theorem R. Gaussian matrices are never replaced, which gives
the "more generally" clause.

---

### 2. Tools

**Lemma M (max of many).** Let K ≤ n^κ, let p ≥ 1 and δ > 0, and let m ≥ max(p, κ/δ). If
`sup_i‖X_i‖_{L^m} ≤ C_m n^a`, then `‖max_{i≤K}|X_i|‖_{L^p} ≤ C_m n^{a+δ}`.
*Proof.* `‖max‖_p ≤ ‖max‖_m ≤ (Σ_iE|X_i|^m)^{1/m} ≤ K^{1/m}C_m n^a ≤ C_m n^{a+κ/m}`. ∎

**Lemma OP (operator norm, moment method).** Let X be n×n with independent mean-zero entries,
`E|X_{ij}|^k ≤ ν_k n^{-k/2}` (k ≤ 2m); zero entries are allowed. Then
`E‖X‖_op^{2m} ≤ E tr(XXᵀ)^m ≤ c(m,ν_2..ν_{2m}) n`, so `‖X‖_op = Õ(1)` (take m ≥ max(p/2, 1/(2δ))).
*Proof.* Expand tr(XXᵀ)^m over closed walks of length 2m in the bipartite graph rows×columns.
- A term has nonzero mean only if every edge it uses is used at least twice. Then the walk has ≤ m distinct edges and,
  being connected, ≤ m+1 distinct vertices.
- |E term| ≤ Π_eν_{m_e}n^{-m_e/2} = c·n^{-m}.
- There are ≤ (2m)^{2m} coincidence patterns, each realised by ≤ n^{m+1} index tuples. ∎

It applies to W, G, the environment matrices, the hybrids H^α (Lemma Q), the masks T_>(W) and T_>(G), and
transposes of all of these.

**Lemma KP (triangular truncation).** For every n×n matrix Y, `‖T_>(Y)‖_op ≤ ⌈log₂ n⌉‖Y‖_op` (for n = 1, T_> = 0).
*Proof.* Relabel the indices 1..n as 0..n−1 and write them in binary with L = ⌈log₂n⌉ bits.
- For i < j let b(i,j) be the top bit where they differ: i has 0 there, j has 1.
- P_ℓ(Y) keeps the entries with b(i,j) = ℓ. Grouped by the common prefix p above bit ℓ, they form the blocks R_p×C_p
  (R_p: bit ℓ = 0; C_p: bit ℓ = 1).
- These blocks have disjoint rows and disjoint columns, so ‖P_ℓ(Y)‖ = max_p‖1_{R_p}Y1_{C_p}‖ ≤ ‖Y‖.
- Finally T_> = Σ_{ℓ<L}P_ℓ. ∎

**Lemma LF (linear forms of an independent row).** Let 𝓕 be a σ-field and ρ ∈ ℝⁿ a random row independent of 𝓕, with
independent mean-zero entries and `E|ρ_β|^k ≤ ν_k n^{-k/2}` (N(0,I/n) included). Let m, M be 𝓕-measurable.
- (a) For p ≥ 2, `E[|⟨ρ,m⟩|^p | 𝓕] ≤ C_p(ν_2^{p/2}+ν_p)‖m‖^p n^{-p/2}`. For p < 2 use monotonicity.
- (b) `‖max_γ|⟨ρ,M_{·γ}⟩|‖_p ≤ C n^{-1/2+δ}‖‖M‖_op‖_{p′}`; i.e. `‖Mᵀρᵀ‖_∞ = Õ(n^{-1/2})` if `‖M‖_op = Õ(1)`.

*Proof.*
- (a) Apply Rosenthal's inequality conditionally on 𝓕 (Rosenthal 1970, Israel J. Math. 8, 273–303;
  C_p = O(p/log p)): E|Σξ_β|^p ≤ C_p[(ΣEξ_β²)^{p/2} + ΣE|ξ_β|^p]. Then use Σ|m_β|^p ≤ ‖m‖^p.
- (b) Apply (a) to the columns M_{·γ} (‖M_{·γ}‖ ≤ ‖M‖_op), then take the max over the n columns conditionally,
  E[max^m|𝓕] ≤ Σ_γE[·^m|𝓕], as in Lemma M. ∎

(b) is the ℓ^∞ input of the proof. It holds because M is independent of the row ρ.

**Lemma A (a priori coordinate moments).** For every p:
`sup_n max_α sup_{i,β} E|u^i_β(H^α)|^p < ∞`, and the same holds for the G-run and the W-run.
Consequently (Lemma M) `Π(run) := 1 + max_{i,β}|u^i_β(run)| = Õ(1)`, uniformly in α.
*Proof.*
- The G-run and the W-run are frozen programs under Setup 2.6.4, so Lemma 4.9.2 with 𝒫 = ∅ (as packaged in G2)
  applies.
- Hybrids (§3): every H^α has independent entries, mean 0, variance exactly 1/n, and moments ≤ ν′_k n^{-k/2} with
  ν′_k := max(ν_k, E|N(0,1)|^k) (Lemma Q; row α is the Gaussian Z_α). So (x⁰, E, H^α) is a Setup 2.6.4 law.
- Fix p. For each n pick α_n attaining max_α sup_{i,β}E|u^i_β(H^α)|^p (there are finitely many α). Then
  (x⁰, E, H^{α_n})_{n≥1} is a single Setup 2.6.4 sequence (constants ν′), and Lemma 4.9.2 bounds it uniformly in n. ∎
If Lemma 4.9.2 itself is not counted as given, Theorem B is conditional on it. Theorem 1 (§4) does not use it.

**Lemma C\* (k linear forms; from FSWW Prop 3.1).** Let w ∈ ℝⁿ have independent entries with mean 0, variance exactly
1/n and `E|w_β|^j ≤ ν_j n^{-j/2}`. Let u = (u_1..u_k) ∈ (ℝⁿ)^k with `max_{j,β}|u_{jβ}| ≤ M`. Define
- `U_β := (u_{1β},…,u_{kβ}) ∈ ℝ^k` and `A := Σ_βU_βU_βᵀ`;
- `S_u := (⟨w,u_j⟩)_j`, and `Σ_u := A/n = Cov(S_u)`.
Then, for p ≥ 2,
`W_p(Law S_u, N(0,Σ_u)) ≤ C_p(4√ν₄·k + 4ν_{p+2}^{1/p}k^{1/2+1/p}) M n^{-1/2}`,
where C_p is FSWW's constant.

*Outside result used (FSWW Prop 3.1, as recorded verbatim in C_both_orientations.md §2, Thm 2.1).* For independent
mean-zero X_1..X_N in ℝ^d, with W_N = N^{-1/2}ΣX_i, Σ = Cov W_N, Δ_i = X_i′−X_i (X_i′ an independent copy), and the
right side finite:
`W_p(L(W_N),N(0,Σ)) ≤ (C_p/√N){((1/N)Σ_iE[|Δ_i|²Δ_iᵀΣ^†Δ_i])^{1/2} + ((1/N)Σ_iE[|Δ_i|^pΔ_iᵀΣ^†Δ_i])^{1/p}}`.
Two reductions are proved in C_both_orientations.md §2:
- singular Σ is reduced to a positive definite one on range Σ (Lemma 2.2, which applies since X_β ∈ range A a.s.);
- laws without density are handled by Gaussian smoothing η→0 (Lemma 2.3).

*Proof.* Take d = k, N = n and X_β := √n w_βU_β, so N^{-1/2}ΣX_β = S_u and Cov = Σ_u (this uses Var w_β = 1/n exactly).
With D := w′_β − w_β:
- `|Δ_β|² = nD²|U_β|² ≤ nD²kM²`;
- `Δ_βᵀΣ_u^†Δ_β = n²D²h_β`, with leverage scores `h_β := U_βᵀA^†U_β ≥ 0` and `Σ_βh_β = rank A ≤ k`;
- first term: `n²Σ_βED⁴|U_β|²h_β ≤ 16ν₄k²M²` (ED⁴ ≤ 16ν₄n^{-2});
- second term: `n^{1+p/2}Σ_βE|D|^{p+2}|U_β|^p h_β ≤ 2^{p+2}ν_{p+2}k^{1+p/2}M^p`.
Take roots and multiply by C_p/√n. ∎
The identity Σh_β ≤ k is what makes the scale max|u| rather than ‖u‖.

**Lemma C′ (one-row coupling with exact Gaussian completion, conditional form).** Let 𝓕 be a σ-field and w as in C\*,
independent of 𝓕. Let u be 𝓕-measurable with law λ on (ℝⁿ)^k, and let V ~ Unif[0,1] be independent of σ(𝓕,w). Fix
p₀ ≥ 2. There is **one** Borel map `Γ = Γ_{λ,p₀}: (ℝⁿ)^k×ℝⁿ×[0,1] → ℝⁿ` such that `g := Γ(u,w,V)` satisfies:
- (i) conditionally on 𝓕, g ~ N(0,I/n); hence g is independent of 𝓕;
- (ii) `U_mᵀ(w − g) = S_u − T` with `E[|S_u−T|^{p₀} | 𝓕] ≤ (C*_{p₀} k M_u n^{-1/2})^{p₀}` a.s., where
  `M_u := max_{j,β}|u_{jβ}|` and `U_m := [u_1…u_k]`.
So `‖⟨w−g,u_j⟩‖_{L^p} ≤ C*k n^{-1/2}‖M_u‖_{L^p}` for p ≤ p₀.

*Construction.*
1. **Measurable optimal plans.** u ↦ μ_u := Law S_u and u ↦ ν_u := N(0,Σ_u) are weakly continuous. By Villani,
   *Optimal Transport: Old and New* (2009), Cor 5.22 there is a measurable u ↦ π_u, optimal for |s−t|^{p₀}.
   Cor 5.22: measurable selection of optimal plans for Polish spaces, a continuous cost bounded below, and
   measurable u ↦ (μ_u,ν_u). This statement is quoted from memory, as in REF_C.
2. **Disintegration.** Disintegrate Λ(du,ds,dt) := λ(du)π_u(ds,dt) (standard Borel) as λ(du)μ_u(ds)κ((u,s),dt). By
   uniqueness of disintegration, μ_u⊗κ(u,·) = π_u for λ-a.e. u.
3. **Randomisation.** By the randomisation lemma (Kallenberg, *Foundations of Modern Probability*, 2nd ed., Lemma 3.22:
   every probability kernel into a Borel space is f(s,ϑ) for a measurable f and ϑ ~ U[0,1]), take
   `T := f((u,S_u),V₁)`.
4. **Gaussian completion.** Split V into independent uniforms (V₁, V₂) by a Borel isomorphism [0,1] ≅ [0,1]^{1+n} (ξ uses n of them), and take
   `ξ := n^{-1/2}Φ^{-1}(V₂-coordinates)` ~ N(0,I/n) (a Borel map of V₂). With `P := U_mA^†U_mᵀ` set
   `g := U_mA^†T + (I−P)ξ`.

*Proof.*
- Freezing lemma (Kallenberg FMP 2nd ed., Thm 6.4, independent case): if X ⊥ 𝓕 and Y is 𝓕-measurable, then
  E[f(X,Y)|𝓕] = E f(X,y)|_{y=Y}. Apply it to X = (w,V) and Y = u: given 𝓕, the law of (S_u,T) is μ_u⊗κ(u,·) = π_u,
  for λ-a.e. u. Hence T|𝓕 ~ N(0,Σ_u), and E[|S_u−T|^{p₀}|𝓕] = W_{p₀}^{p₀}(μ_u,ν_u), which Lemma C\* bounds.
- T ∈ range A a.s. (the support of N(0,Σ_u)), so `U_mᵀg = AA^†T = T`.
- Given 𝓕, (T,ξ) is jointly Gaussian and independent, with Cov(g) = U_mA^†(A/n)A^†U_mᵀ + (I−P)/n = P/n + (I−P)/n
  = I/n. ∎

Γ depends on (λ, p₀). This is harmless: Γ is built separately for each n and α, and p₀ is fixed by the target q
(§1, p-range caveat).

---

### 3. The construction and the difference calculus

Fix the frozen program, `E` and `W` (used only forward) as in Theorem R. The W-MatMuls are, in program order,
`s = 1..S`, with input vectors `v_s` (so `u = W v_s`). Write `u(M)` for a run with the matrix M in W's slot and the
same E.

**Construction (sequential Gaussian completion).** Take `Z_1,…,Z_n` iid N(0,I/n) rows and `V_1,…,V_n` iid
Unif[0,1], all independent of each other and of (E, W). For α = 1..n:
- `H^α` := the matrix with rows `G_β` (β < α), row α = `Z_α`, rows `W_β` (β > α). This is the **hybrid cavity**.
- `𝓕_α := σ(E, G_{<α}, Z, W_{>α}, V_{>α})` (all of Z; H^α only reads Z_α).
- Coupling inputs `u^α := (v_1(H^α),…,v_S(H^α))`. They are 𝓕_α-measurable, with law λ_α.
- `G_α := Γ_{λ_α,p₀}(u^α, W_α, V_α)` (Lemma C′ with k = S).

**Lemma Q.** For every α:
- (i) `G_1,…,G_α` are iid N(0,I/n) and independent of `(E, Z, W_{>α}, V_{>α})`;
- (ii) `(W_α, V_α) ⊥ 𝓕_α`;
- (iii) `G_α ⊥ 𝓕_α`.
Consequently G has iid N(0,1/n) entries and is independent of E, so V(E,G) has the law of the program with W
Gaussian. Every H^α has independent entries with variance exactly 1/n and moments ≤ ν′_k n^{-k/2}, i.e. it is in
Setup 2.6.4. (Rows G_{<α}, Z_α and W_{>α} are mutually independent families with independent entries, by (i).)

*Proof.* Induction on α; assume (i) for α−1 (vacuous for α = 1).
- Then G_{<α} ⊥ (E, Z, W_{≥α}, V_{≥α}), and within that tuple the entries W_α, V_α, (E, Z, W_{>α}, V_{>α}) are
  mutually independent. So (W_α,V_α) ⊥ 𝓕_α: this is (ii).
- Lemma C′ with 𝓕 = 𝓕_α gives G_α | 𝓕_α ~ N(0,I/n), i.e. G_α ⊥ 𝓕_α: this is (iii).
- Since 𝓕_α ⊇ σ(G_{<α}, E, Z, W_{>α}, V_{>α}), (iii) gives law(G_α, G_{<α}, E, Z, W_{>α}, V_{>α})
  = law(G_α) ⊗ law(G_{<α}, E, Z, W_{>α}, V_{>α}), and (i) for α−1 factorises the second factor; this is (i) for α. ∎

**Lemma C″ (coupling error).** `|⟨W_α − G_α, v_s(H^α)⟩| = Õ(n^{-1/2})`, uniformly in α and s.
*Proof.* Lemma C′(ii) with Lemma Q(ii); `max_β|v_{sβ}(H^α)| = Õ(1)` by Lemma A. ∎

**Difference calculus.** Let M, M′ be two matrices for W's slot. Put `Δ^i := u^i(M) − u^i(M′)`. By induction over
instructions, Δ obeys a linear recursion:
- initial vector: `Δ = 0`;
- environment MatMul `u = A u^j` (A or Aᵀ, A ∈ E): `Δ = A Δ^j`;
- W-MatMul `u = W v_s`: `Δ = (M − M′) v_s(M) + M′ Δ^{v_s}` (and for a Wᵀ-MatMul `u = Wᵀ z`:
  `Δ = (M − M′)ᵀ z(M) + (M′)ᵀ Δ^z` [fix4 R5 Lemma P]). The first term is the **source** σ_s, the second is
  propagation by **M′** (resp. **(M′)ᵀ**);
- Nonlin `u = ψ(u^{j_1},…,u^{j_r})`: `Δ = Σ_l D_l Δ^{j_l}`, with
  `D_l = diag(∫₀¹ ∂_lψ(u′_β + tΔ_β) dt)_β`, where u′ = u(M′) and Δ is the tuple of argument differences;
- OuterNonlin `u_β = n^{-r}Σ_{β⃗} ψ(x_β; x_{β_1};…;x_{β_r})` (x a tuple of earlier vectors):
  `Δ = D Δ^x + Σ_{i=1}^r K_i Δ^x`, with `D_β = n^{-r}Σ_{β⃗}∫₀¹∂_0ψ(·)dt` (diagonal) and
  `K_i[β,γ] = n^{-r}Σ_{β⃗: β_i=γ}∫₀¹∂_iψ(·)dt` (dense), all evaluated on the segment between the two runs.

Call D, D_l *diagonal-type*, K_i *dense-type*, A *environment*, M′ *slot* operators. Then
`Δ^y = Σ_s Σ_{paths p: s→y} O^p_1 O^p_2 ⋯ O^p_{m_p} σ_s`, a finite sum over directed paths in the instruction DAG.
`O_1` is the operator nearest y, and the number of paths is ≤ c(program).

**Lemma B (operator bounds).** Let Π = Π(u(M)) + Π(u(M′)) and let m be the polynomial degree of the profile. Then:
- diagonal-type: `‖D‖_op ≤ CΠ^m`;
- dense-type: `‖K_i‖_op ≤ ‖K_i‖_F ≤ CΠ^m`, since every entry is ≤ n^{-1}CΠ^m;
- slot and environment: Lemma OP.
Replacing the mean-value point by the M′-run itself (the **cavity / reference version** Ô) changes them by:
- diagonal-type: `D − D̂ = diag(d)` with `|d_β| ≤ CΠ^{m}(Σ_l|Δ^{j_l}_β| + r n^{-1}Σ_γ|Δ^x_γ|)`, so
  `‖d‖ ≤ CΠ^m(1+r)Σ‖Δ‖`;
- for OuterNonlin, the diagonal term averages over the other indices; with
  `n^{-1}Σ_γ|Δ_γ| ≤ n^{-1/2}‖Δ‖` this gives `‖d‖ ≤ CΠ^m(‖Δ_x‖ + r‖Δ_x‖)` after squaring and summing;
- dense-type: `|K_i[β,γ] − K̂_i[β,γ]| ≤ n^{-1}CΠ^m(|Δ_β| + |Δ_γ| + r n^{-1/2}‖Δ‖)`, so
  `‖K_i − K̂_i‖_op ≤ ‖·‖_F ≤ C′Π^m n^{-1/2}‖Δ‖`.
(Second derivatives of ψ enter here: the profile gives `|∂²ψ| ≤ C(1+|·|)^m`.)
*Proof.* Mean-value theorem coordinatewise, then sum the squares. For dense-type,
Σ_{β,γ}(|Δ_β| + |Δ_γ| + c)² ≤ 3(2n‖Δ‖² + n²c²) with c = rn^{-1/2}‖Δ‖. ∎

**Lemma P (propagation)** [fix4 R5 Lemma P]. *Hypotheses:* (i) frozen program (W may be used in either orientation via
the Wᵀ-rule above; in §3–§5 below W is forward-only); (ii) `Π(u(M)) + Π(u(M′)) = Õ(1)` (a priori coordinate moments of
both runs, e.g. Lemma A / Lemma 4.9.2); (iii) `‖M′‖_op = Õ(1)` and all environment matrix operator norms are Õ(1)
(Lemma OP). *Conclusion:* If `‖σ_s‖ = Õ(1)` for all s, then `‖u(M) − u(M′)‖ = Õ(1)` (Frobenius over all program
vectors). *Proof.* Path expansion and Lemma B: every operator along each of the ≤ c(program) paths has operator norm
Õ(1), so Hölder closes the bound. (Note: Part I does not invoke Lemma P; its perturbation bounds use A Lemma 3(a) and
Part I Lemma TRUNC(a).) ∎

**Proof of Theorem R from the KEY lemma.** Take M = G, M′ = W. The sources are `σ_s = (G − W)v_s(G)`, so Lemma P and the
KEY lemma (§5: `‖(W−G)v_s(G)‖ = Õ(1)` for every s) give `‖V(E,G) − V(E,W)‖ = Õ(1)`. Then use (1.1). ∎

---
### 4. Theorem (ii): `g² = Wφ(Wx)`

Program: initial `x` (iid N(0,1)); `h = Wx`; `a = φ(h)`; `g = Wa`. Any further instructions that do not use W are
covered by Lemma P. Hypotheses: W satisfies Setup 2.6.4 (moments ν_k); φ ∈ C¹ with
`|φ(t)|+|φ′(t)| ≤ C_φ(1+|t|)^m`. Here S = 2, `v_1 = x`, `v_2 = a`.

**Theorem 1.** Let G be as in §3, with inputs `u^α = (x, φ(H^α x))`. Then `‖V(W) − V(G)‖ = Õ(1)` for
V = [x,h,a,g], under C¹. If φ is also C^∞ with polynomially bounded derivatives (Setup 2.6.4, needed only for G1), then
W_q(Law V(W), Law(iid kets)) = Õ(n^{-1/2}) for every q. The constants depend on (p, δ, ν_k for k ≤ k₀(p,δ), ν_{p₀+2},
C_φ, m) and on FSWW's C_{p₀}.

*Inputs:* Lemma C′ with k = 2, which rests on FSWW. Lemma A is not needed. Each `h_β(H) = ⟨H_β,x⟩` has a row
independent of x, so `sup_β‖h_β‖_p ≤ C_p` by Lemma LF(a), and `max_β|h_β| = Õ(1)` by Lemma M, for H ∈ {W, G, H^α}
(row α of H^α is Z_α, independent of x).

*Proof.* Put `ρ_α := W_α − G_α`.

**Step 1 (first use).** `((W−G)x)_α = ⟨ρ_α, x⟩` and x = v_1(H^α) is a coupling input. By Lemma C″,
`‖(W−G)x‖² = Σ_α⟨ρ_α,x⟩² = Õ(1)`: in L^p, `‖Σ_α X_α²‖_p ≤ Σ_α‖X_α‖²_{2p} ≤ n·C n^{-1+2δ}`.
So `‖h(W)−h(G)‖ = Õ(1)`, and `‖D‖ = Õ(1)` with `D := a(G) − a(W) = φ(Gx) − φ(Wx)`, since
`|D_β| ≤ C_φ(1+|h^W_β|+|h^G_β|)^m|h^G_β−h^W_β|`.

**Step 2 (second use: the cavity identity).** Coordinate β of `a(H) = φ(Hx)` depends on H only through row β.
Since G and H^α agree on rows < α,
`a(G) − a(H^α) = e_α(φ(h^G_α) − φ(⟨Z_α,x⟩)) + Π_{>α} D`  (exact).
Hence
`((W−G)a(G))_α = ⟨ρ_α, a(H^α)⟩ + ρ_{αα}(φ(h^G_α) − φ(⟨Z_α,x⟩)) + (T_>(W−G) D)_α =: X_α + Y_α + Q_α`.
- `X_α = Õ(n^{-1/2})` by Lemma C″ (a(H^α) = v_2(H^α) is a coupling input).
- `|Y_α| ≤ (|W_{αα}| + |G_{αα}|)·2C_φ(1+|h^G_α|+|⟨Z_α,x⟩|)^{m} = Õ(n^{-1/2})` by Hölder.
- `‖Q‖ ≤ ‖T_>(W)‖_op‖D‖ + ‖T_>(G)‖_op‖D‖ = Õ(1)`. Use Lemma OP applied to the masked matrices T_>(W), T_>(G),
  or Lemma KP.
So `‖(W−G)a(G)‖² ≤ 3Σ_α(X_α² + Y_α²) + 3‖Q‖² = Õ(1)`.

**Step 3 (assemble).** `g(W) − g(G) = (W−G)a(G) + W(a(W) − a(G))`, so
`‖g(W) − g(G)‖ ≤ Õ(1) + ‖W‖_op‖D‖ = Õ(1)`. With Step 1 this gives ‖V(W)−V(G)‖ = Õ(1). Finally use (1.1) and G1. ∎

**Remark (why the triangular mask is needed).** D is computed from rows of both W and G, and every G_β with β > α
depends on W_α through its coupling inputs. So D is *not* independent of ρ_α, and ⟨ρ_α, D⟩ cannot be bounded
row by row: Cauchy–Schwarz only gives O(1) per row, Θ(n) in total. The identity `a(G) − a(H^α) = … + Π_{>α}D` turns
the sum over α into the single vector `T_>(W−G)D`, which is bounded by an operator norm.

---
### 5. The KEY lemma (general single-orientation W)

Setting of §3: frozen program, environment E (any orientations), W used only forward, G from the sequential
construction. Write `ρ_α := W_α − G_α`.

**Three runs.** Each vector u has three versions:
- the **G-run** u(G);
- the **cavity run** u(H^α), which is 𝓕_α-measurable because H^α and E are;
- the **W-run** u(W).
Along any DAG path, operators come in three versions:
- *mixed* O (mean-value points between the G-run and the cavity run; slot operator H^α);
- *cavity* Ô (derivatives evaluated at the cavity run; slot operator H^α; environment A). Every Ô is 𝓕_α-measurable;
- *reference* Ǒ (derivatives evaluated at the G-run; slot operator G; environment A). These are α-independent.
All three have `‖·‖_op = Õ(1)` uniformly in α (Lemma B, Lemma OP, Lemma A for the runs G and H^α).

**KEY Lemma.** For every W-MatMul s: `‖(W−G) v_s(G)‖ = Õ(1)`.

*Proof.* Strong induction on s. For s = 1, v_1(G) = v_1(H^α) (no W-use precedes it), so
`((W−G)v_1(G))_α = ⟨ρ_α, v_1(H^α)⟩ = Õ(n^{-1/2})` by Lemma C″. Sum the squares as in Theorem 1, Step 1.

Fix s and assume the claim for all s′ < s. Put `y := v_s` and `f_{s′} := (G−W)v_{s′}(G)`. These are α-independent
and `‖f_{s′}‖ = Õ(1)` by the induction hypothesis.

**Step 0 (cavity split).** `r_α := ((W−G)y(G))_α = ⟨ρ_α, y(H^α)⟩ + ρ_α δ^α`, with `δ^α := y(G) − y(H^α)`.
The first term is Õ(n^{-1/2}) by Lemma C″.
Apply the difference calculus with M = G, M′ = H^α. Since `G − H^α = e_α(G_α − Z_α) + Π_{>α}(G−W)`, the sources are
`σ^α_{s′} = e_α γ^α_{s′} + Π_{>α} f_{s′}` (s′ < s), with `γ^α_{s′} := ⟨G_α − Z_α, v_{s′}(G)⟩`.
Here `|γ| ≤ |(Gv_{s′}(G))_α| + |⟨Z_α,v_{s′}(G)⟩|`. The first is a G-run coordinate (Lemma A), and the second is Õ(1) by LF(a), since Z ⊥ (G, E) (Lemma Q(i) at α = n) and ‖v‖ = Õ(√n). Hence `|γ| = Õ(1)`, `‖σ^α_{s′}‖ = Õ(1)`, and Lemma P gives
`‖u(G) − u(H^α)‖ = Õ(1)` uniformly in α, for all vectors before y.  (5.1)
Hence the mean-value corrections of Lemma B satisfy, uniformly in α:
`‖d‖ = Õ(1)` (diagonal-type, both mixed−cavity and cavity−reference) and `‖K−K̂‖_op, ‖K̂−Ǩ‖_op = Õ(n^{-1/2})`. (5.2)
Then `ρ_αδ^α = Σ_{s′<s} Σ_{paths} ρ_α O_1⋯O_m σ^α_{s′}`.

**Step 1 (mixed → cavity).** `O_1⋯O_m = Ô_1⋯Ô_m + Σ_k Ô_1⋯Ô_{k−1}(O_k−Ô_k)O_{k+1}⋯O_m`. This is exact; the terms
with a slot or environment O_k vanish. Three kinds of terms arise.

- **(T1) coordinate source, all cavity:** `ρ_α (Ô_1⋯Ô_m e_α) γ^α_{s′}`. The vector `Ô_1⋯Ô_m e_α` is 𝓕_α-measurable
  with norm Õ(1), and W_α, G_α are each independent of 𝓕_α (Lemma Q). By Lemma LF(a) the term is
  Õ(n^{-1/2})·Õ(1) = **Õ(n^{-1/2}) per α**. (For m = 0 it is `ρ_{αα}γ`.)
- **(T2) one mean-value correction:** `ρ_α Ô_{<k}(O_k − Ô_k) w`, with `w := O_{>k}σ^α_{s′}` and `‖w‖ = Õ(1)`.
  - Diagonal-type, `O_k − Ô_k = diag(d)` (a tuple of diagonals for several arguments): the term equals
    `⟨z, d⊙w⟩` with `z := (Ô_{<k})ᵀρ_αᵀ`, so `|·| ≤ ‖z‖_∞‖d‖‖w‖`. Since Ô_{<k} is 𝓕_α-measurable with
    ‖·‖_op = Õ(1), **Lemma LF(b)** (applied to W_α and to G_α) gives `‖z‖_∞ = Õ(n^{-1/2})`. With (5.2):
    **Õ(n^{-1/2}) per α**.
  - Dense-type: `|·| ≤ ‖ρ_α‖‖Ô_{<k}‖_op‖K−K̂‖_op‖w‖ = Õ(1)Õ(1)Õ(n^{-1/2})Õ(1)`: **Õ(n^{-1/2}) per α**.
- **(T3) masked source, all cavity:** `ρ_α Ô_1⋯Ô_m Π_{>α} f_{s′}`. This is handled in Step 2.

**Masked words.** A *masked word* is a family of vectors R = (R^α)_α generated by the rules
`R^α = Π_{>α} f` (f ∈ {f_{s′}}), `R^α = Ǒ R′^α`, `R^α = Π_{>α}(W−G) R′^α`.
Every factor has op norm Õ(1), so `‖R^α‖ = Õ(1)` uniformly in α.

**Lemma T (nested truncations).** For every α-independent n×n matrix Y and masked word R, the vector
`t(Y,R) := ((Y R^α)_α)_{α=1..n}` equals `Z f` for an n×n matrix Z with
`‖Z‖_op ≤ ⌈log₂ n⌉^{j} ‖Y‖_op Π‖Ǒ‖_op ‖W−G‖_op^{j−1}`, where j is the number of masks in R.
Hence `‖t(Y,R)‖ = Õ(1)` if ‖Y‖_op = Õ(1).
*Proof.* Induction on the word.
- If `R^α = Π_{>α}f`: `(YΠ_{>α}f)_α = Σ_β Y_{αβ}1(β>α)f_β = (T_>(Y)f)_α`.
- If `R^α = ǑR′^α`: `t(Y,R) = t(YǑ,R′)`.
- If `R^α = Π_{>α}(W−G)R′^α`: `(YΠ_{>α}(W−G)R′^α)_α = (T_>(Y)(W−G)R′^α)_α`, so `t(Y,R) = t(T_>(Y)(W−G), R′)`.
Each mask costs one T_>, which Lemma KP bounds by ⌈log₂ n⌉. ∎

**Step 2 (cavity → reference, recursion).** Consider a term `τ_α = ρ_α Ô_1⋯Ô_k R^α` with R a masked word and k ≥ 0.
T3 is of this form with `R^α = Π_{>α}f_{s′}`.
- If k = 0: `(τ_α)_α = t(W−G, R)`, which is **Õ(1) as a vector** (Lemma T).
- If k ≥ 1: `Ô_1⋯Ô_k = Ǒ_1⋯Ǒ_k + Σ_{i≤k} Ô_{<i}(Ô_i − Ǒ_i)Ǒ_{i+1}⋯Ǒ_k`.
  - All-reference: `ρ_αǑ_1⋯Ǒ_kR^α`, and `Ǒ_1⋯Ǒ_kR` is a masked word. **Õ(1) as a vector** by Lemma T.
  - Diagonal-type `Ô_i − Ǒ_i = diag(d̂)`: `|·| ≤ ‖(Ô_{<i})ᵀρ_αᵀ‖_∞‖d̂‖‖Ǒ_{>i}R^α‖`, which is **Õ(n^{-1/2}) per α**
    by LF(b) and (5.2).
  - Dense-type: **Õ(n^{-1/2}) per α** as in T2.
  - Environment: zero.
  - Slot: `Ô_i − Ǒ_i = H^α − G = e_α(Z_α − G_α) + Π_{>α}(W−G)`.
    - The e_α part gives `(ρ_αÔ_{<i}e_α)·⟨Z_α − G_α, Ǒ_{>i}R^α⟩`. The first factor is Õ(n^{-1/2}) by LF(a) (an
      𝓕_α-measurable vector). The second is ≤ (‖Z_α‖+‖G_α‖)‖Ǒ_{>i}R^α‖ = Õ(1). So **Õ(n^{-1/2}) per α**.
    - The mask part gives `ρ_α Ô_1⋯Ô_{i−1} R′^α`, with `R′ = Π_{>α}(W−G)Ǒ_{i+1}⋯Ǒ_kR` a masked word. This has the
      form τ with **i−1 < k** cavity factors: recurse.
  The recursion terminates after at most k levels. The number of terms is at most c(program).

**Conclusion.** `r = (r_α)_α` is a finite sum (the number of terms depends only on the program) of vectors of two
kinds. Either every coordinate is Õ(n^{-1/2}) uniformly in α, so the squared norm is Σ_α Õ(n^{-1}) = Õ(1)
(Minkowski in L^{p/2}); or the whole vector is Õ(1) by Lemma T. Hence `‖(W−G)y(G)‖ = Õ(1)`. ∎

**Proof of Theorem B.**
- R1 (Lemma F) reduces to the frozen program.
- R2 handles the Wᵀ-only matrices.
- Theorem R (§3: KEY with Lemma P) holds for each replacement step of R3.
- G1 handles the all-Gaussian frozen program, and the W_q triangle inequality chains the steps. The W_q bound for any finite q follows from (1.1). ∎

---
### 6. Theorem (iii) and other instances

**Theorem 2 ((iii): uses separated by other instructions).** Theorem B covers, with rate Õ(n^{-1/2}) in every W_q,
q < ∞, among others the following programs (W non-Gaussian, used only forward; A, B any other matrices, non-Gaussian
ones single-orientation):
- `W φ(A φ(Wx))`; `W φ(B ψ(A φ(Wx), Wx'))`;
- `W ψ(Wx; c)` with `c = Avg ϑ(Wx)` fed back; scalars are frozen by Lemma F;
- `W y` with `y_β = n^{-r}Σ_{β⃗} ψ(h_β; h_{β_1};…;h_{β_r})` and `h = Wx` (OuterNonlin between the uses);
- weight-tied recurrences `h_{t+1} = W φ(h_t) + U x_t`, `t ≤ T`, for any fixed T, and deep weight-tied forward
  passes; several tied matrices;
- forward passes of any architecture built from the primitives in which each non-Gaussian matrix appears in one
  orientation. A **backward** pass uses Wᵀ and is excluded, unless that W is Gaussian.

*Proof.* Each is a single-orientation program (after R2). Apply Theorem B. ∎

**How the terms look for `y = φ(Aφ(Wx))` (W-input of the second use).**
`δ^α = y(G) − y(H^α) = D̄_2 A D̄_1 (e_α(h^G_α − ⟨Z_α,x⟩) + Π_{>α}(G−W)x)`, where D̄_i are mixed mean-value diagonals.
- T1: `ρ_α D̂_2 A D̂_1 e_α (h^G_α − ⟨Z_α,x⟩)`, a linear form of ρ_α against the 𝓕_α-measurable vector `D̂_2A_{·α}(D̂_1)_{αα}`.
- T2: `⟨D̂_2ᵀρ_αᵀ, d_2 ⊙ A D̄_1σ⟩` (‖D̂_2ρ_α‖_∞ ≤ ‖D̂_2‖_∞‖ρ_α‖_∞ = Õ(n^{-1/2})), and
  `⟨(D̂_2A)ᵀρ_αᵀ, d_1⊙σ⟩`, where `‖Aᵀ D̂_2 ρ_αᵀ‖_∞ = Õ(n^{-1/2})` by LF(b). This is the step that would need
  "delocalisation" if the cavity were not 𝓕_α-measurable.
- T3 → reference word: `T_>((W−G)D_2^G A D_1^G)(G−W)x`.
Note: in this example G depends on A through the coupling inputs, so D = φ(Gx)−φ(Wx) is *not* independent of A. The
proof never needs it to be.

---

### 7. Where the method stops once W and Wᵀ are both used

This is a limit of **row-wise couplings** (§3), not of the target statement. For inputs independent of W, FSWW
Prop 3.1 applied to (Wx, Wᵀy) ∈ ℝ^{2n}, followed by exact Gaussian completion of G given (Gx, Gᵀy), *is* a
whole-matrix coupling that controls both orientations (C_both_orientations.md, Thm A).

**Proposition 7.1 (independent inputs; proved).** Program: initial vectors x and y; instructions Wx and Wᵀy. Suppose
the entries satisfy √n·W_{αβ} ~ μ̃ ≠ N(0,1), and set c_μ := W₂(μ̃, N(0,1)) > 0. Let G be the §3 construction with
coupling inputs u^α = x (the row forms used by Wx). Then
`E‖(W−G)ᵀy‖² ≥ c_μ² n`, so `E d(V(W),V(G))² ≥ c_μ²` and the coupling gives no rate.

*Proof.*
- Here G_α = Γ(x, W_α, V_α), so given x the pairs (W_α, G_α) are independent across α, and E[ρ_α | x] = 0.
- y is independent of (x, W, G). So the cross terms of `‖Σ_α y_α ρ_α‖²` vanish in expectation, and
  `E‖(W−G)ᵀy‖² = Σ_α E y_α² E‖ρ_α‖²`.
- In any coupling, E‖ρ_α‖² ≥ Σ_β W₂²(Law W_{αβ}, N(0,1/n)) = c_μ². ∎

**Dependent inputs (heuristic, not proved).** For general row-wise schemes and W-dependent inputs:
- The coupling of row α controls only the S directions v_s(H^α).
- The rest of ρ_α is an O(1)-norm vector of nearly independent noise across rows, so one expects
  ‖(W−G)ᵀv‖ ≍ √n as in Prop 7.1.
- Structurally, a Wᵀ-use makes row α reach every coordinate (through `W_{αβ}v_α`). So H^α no longer differs from the
  G-run by "coordinate α plus masked rows", and T1/T3 have no analogue.

What would be needed is a whole-matrix coupling that controls the row forms `⟨ρ_α,v⟩` and the column forms
`⟨ρ_{·β},y⟩` together, for vectors that depend on W. The Dot parts (Rem 2.6.6) are the W↔Wᵀ correlation that such a
coupling must reproduce.

---

### 8. Constants, dependencies, Lean notes

**Constants.** Fix q and δ, and choose p₀ = p₀(q,δ,N) (see the p-range caveat in §1). Then
`‖V(W)−V(G)‖_{L^q} ≤ C n^{δ}` with `C = C(q, δ, (ν_k)_{k≤k₀}, ν_{p₀+2}, profile, N, r_max, C^{FSWW}_{p₀}, S)`, where:
- k₀ is the number of moments Lemmas M, OP and LF use;
- profile means the polynomial bounds on ∂^aψ for |a| ≤ 2;
- S ≤ N is the number of W-uses (k in Lemma C\*).
Losses absorbed into n^δ: `⌈log₂n⌉^{≤N}` (Lemma KP) and `n^{O(1/m)}` (Lemmas M, OP). The number of expansion terms is
≤ (cN)^{cN}. All constants are uniform in α.

**Dependencies.**
| input | used in | status |
|---|---|---|
| G1 | R1, R3 | given |
| G2 (scalar rate) | Lemma F, once, on the original program | given |
| Lemma 4.9.2, 𝒫 = ∅ (inside G2) | Lemma A (diagonal argument over hybrids, all in Setup 2.6.4) | given; Theorem 1 does not need it |
| FSWW Prop 3.1 (with Lemmas 2.2/2.3 of C_both_orientations.md) | Lemma C\* | **unrefereed**; B rests on it |
| Villani 2009 Cor 5.22; disintegration; Kallenberg FMP Lemma 3.22, Thm 6.4 | Lemma C′ | classical (numbering unverified) |
| Rosenthal 1970 | Lemma LF | classical |
| Lemmas M, OP, KP, LF, A, Q, B, P, T, F, C\*, C′ | throughout | proved here |
Not used: Lemma 4.9.3, finer bounds on ∂_{W_ij}u_β (G2's CAUTION), Lindeberg, Stein, Baranyai. The earlier
Sakhanenko / Einmahl / Zaitsev citations are dropped; none of them fits the hypotheses here.

**Why the hybrid, not a W-cavity, supplies the inputs.** G_α must be independent of the σ-field that its inputs are
measurable for, *jointly* with G_{<α} (Lemma Q). With W-cavity inputs v(W^{(−α)}), each G_α is N(0,I/n), but G_1 and
G_2 need not be independent, because G_2's inputs depend on W_1. The hybrid costs the masks Π_{>α}, and Lemma T
absorbs them.

**Scope.**
- Single orientation is needed only for the matrix being replaced.
- The result is W_q for every finite q (p₀ depends on q), not W_∞.

**Lean.**
- Finite, Mathlib-friendly: path expansion, telescoping identities, Lemma KP (combinatorics plus the block-diagonal
  norm), Lemma T (induction on words), Lemma Q (iIndepFun + condDistrib), the Gaussian completion (linear algebra),
  disintegration (`condKernel`).
- New infrastructure needed: Lemma OP in the moment version (closed-walk count), and Rosenthal (for even p, a direct
  moment expansion).
- Black boxes: FSWW Prop 3.1, Villani Cor 5.22, G1, G2, Lemma 4.9.2.
- Formal statement: Theorem R as "∃ coupling with E‖V(W)−V(G)‖^p ≤ C n^{pδ}", with Lemma C\* as a hypothesis carrying
  its explicit constant.

---

# Appendix C. Both orientations on independent inputs (C Lemma 3.1, cited by Part I)

*Source: C_both_orientations.md*

## C — Both orientations of one matrix on independent inputs; stage-wise programs

Chunk: Priority 2 (i). Status of each piece is marked **[proved]** (complete proof here, elementary inputs only),
**[ext]** (rests on a cited outside result, hypotheses checked) or **[open]**.

### 0. Results in one paragraph

**Dependence on an unrefereed result.** Theorems A and B rest on Fang–Su–Wang–Wang, arXiv:2610.35354v1, Prop. 3.1
(Oct 2026, unrefereed, AI-assisted proofs). Independently re-derived (by me and by the referee, REF_C.md): Prop 3.2
(Föllmer transport inequality), the exchangeable-pair regression, Bessel (3.7), the Rosenthal/truncation bounds
(3.8)–(3.12), all Step 4 integrals. **Not re-derived:** Lemma 3.1's chaos expansion (quoted from Fang–Koike 2023
(6.6)–(6.12)) and the Hermite-chaos moment bound (Bonis 2020 Lemma 3); the referee checked that adding the order-2 chaos
term that FSWW omits changes only C_p. Two presentational gaps of FSWW are closed here (§2: moment hypothesis; laws
without density, Lemma 2.3). Without FSWW, Theorem B is open in this class (§7 is an unproved sketch).

* **Theorem A [ext: FSWW Prop 3.1].** Conditionally on inputs X ∈ ℝ^{n×k}, Y ∈ ℝ^{n×m} independent of W (Setup 2.6.4
  entries), S = (WX, WᵀY) can be coupled with an exact N(0, Cov(S|X,Y)) vector, i.e. with (GX, GᵀY), G iid N(0,1/n)
  independent of everything else, such that for every p ≥ 2
  `E[‖S − S_G‖_F^p | X,Y]^{1/p} ≤ K_p · R`, `R := max_j |X_{j·}| + max_i |Y_{i·}|`,
  `K_p = C_p ( √((2ν_4+6)(k+m)) + (2^{p+2} ν_{p+2} (k+m))^{1/p} )`, C_p the FSWW constant (depends on p only).
  No condition number of the Gram matrices enters: the pseudoinverse Σ† is handled by a leverage-score identity
  (Lemma 3.2), so near-singular / singular covariance (including the exact kernel ⟨y,Wx⟩ = ⟨x,Wᵀy⟩) costs nothing.
  Normalised: if R = Õ(1) in all L^r (true for program inputs, Lemmas 5.1–5.2), then
  d(S, S_G) = n^{-1/2}‖S − S_G‖_F = Õ(n^{-1/2}) in every L^q.
* **Theorem B [proved from Thm A + G1].** For every *stage-wise* program (§5: in the instruction dependency graph, no
  input of a W- or Wᵀ-MatMul descends from a W- or Wᵀ-MatMul, after rewriting scalar-weighted linear combinations
  Σ c_s z_s as Σ c_s (W z_s)), under Setup 2.6.4 with initial scalars Õ(n^{-1/2}) around c₀:
  `W_q(Law V_n, Law(n iid rows of the joint ket)) = Õ(n^{-1/2})` for every finite q ≥ 1.
  Covers: W x and Wᵀ y together with x, y from other branches; any number of uses of W, at any point of the program,
  on vectors not descending from W; forward pass of any feed-forward net; backprop of **deep linear** nets at init, at
  any depth (§6.3). Does **not** cover Wᵀ(φ'(Wx)⊙u) (nonlinear backprop), W φ(Wx), tied embeddings on W-dependent
  vectors.
* **Ket check [proved; consistency only, not used by Theorem B, which gets the ket from G1].** Every Dot term vanishes,
  and the finite-n cross-covariance between (WX) and (WᵀY) costs only Õ(1) Euclidean (Powers–Størmer, Lemma 4.2): the
  ket needs nothing beyond hats, with hats of W and Wᵀ independent.
* **Rate:** the full Õ(n^{-1/2}); nothing blocks it in this class. The only n^ε losses are max-coordinate and
  operator-norm moments.
* **Stretch [open]:** dependent inputs. Exact missing lemma stated in §8 (operator-level coupling of W with G on the
  Gaussian program's own vectors); why FSWW / entry-resampling Stein does not give it (regression defect of size √n).

### 1. Notation and conventions

* Arrays: an n×a array has rows A_α ∈ ℝ^a. ‖A‖ := Frobenius norm. The brief's metric is d(A,B) = n^{-1/2}‖A − B‖.
  W_q below is w.r.t. d unless "Euclidean" (w.r.t. ‖·‖) is said.
* "Z = Õ(1) in all L^r": ∀ r ≥ 1, ∀ ε > 0, ∃ C = C(r, ε, ·) with ‖Z‖_{L^r} ≤ C n^ε. Õ(n^{-1/2}) likewise.
* Setup 2.6.4: entries of each matrix independent, mean 0, variance 1/n, E|W_ij|^r ≤ ν_r n^{-r/2} (r ≥ 3; set ν_2 = 1).
  Write ν_r^* := max(ν_r, E|N(0,1)|^r) so Gaussian matrices satisfy the same bounds (hybrids, §6).
* X ∈ ℝ^{n×k}: the k inputs of W-MatMuls (columns x^1..x^k); Y ∈ ℝ^{n×m}: the m inputs of Wᵀ-MatMuls.
  X_{j·} = row j of X. S := (WX, WᵀY) ∈ ℝ^{n×(k+m)}, a vector of dimension d_S = n(k+m).

### 2. The outside result and its verification

**Theorem 2.1 (Fang–Su–Wang–Wang, arXiv:2610.35354v1, Prop. 3.1; verbatim content).** Let p ≥ 2. Let X_1..X_N be
independent mean-zero random vectors in ℝ^d with finite p-th moments [as printed; the proof assumes the RHS below
finite, i.e. (p+2)-type moments — state it with that hypothesis], W_N = (X_1+…+X_N)/√N, Cov(W_N) = Σ, X_i' an
independent copy of X_i, Δ_i = X_i' − X_i, Σ† the Moore–Penrose pseudoinverse. Then
```
W_p(L(W_N), N(0,Σ)) ≤ (C_p/√N) { ( (1/N) Σ_i E[|Δ_i|² Δ_iᵀΣ†Δ_i] )^{1/2} + ( (1/N) Σ_i E[|Δ_i|^p Δ_iᵀΣ†Δ_i] )^{1/p} },
```
Euclidean W_p, C_p depending only on p (non-explicit except C_2 = 1/√2). Non-identical summands allowed; no
boundedness. Used below with the hypothesis "RHS finite".

Status: unrefereed (Oct 2026; the paper flags AI-assisted proofs). What I checked line by line in the arXiv text:
1. **Prop 3.2 (Föllmer transport inequality).** W − Σ^{1/2}Z = ∫₀¹ v_u du with v the (martingale) Föllmer drift,
   v_0 = EW = 0; ∫₀^T v_u du = ∫₀^T (T−u) dv_u; BDG, ∫(T−u)²d[v] = 2∫(T−u)[v]_u du, Minkowski in L^{p/2},
   reverse BDG + Doob give ‖W − Σ^{1/2}Z‖_p² ≤ K_p ∫₀¹(1−u)‖v_u‖_p² du; the Gaussian-convolution score identity
   ∇log f_u(x) = a E[W̄ − (a/b)Z₂ | ·], a = √u, b = √(1−u), equals Σ^{-1/2}e^t ρ_t after u = e^{-2t}. All correct.
   (Dimension-free: BDG/Doob for Hilbert-valued continuous martingales.) Laws without density (our S is lattice-valued
   for Rademacher entries) are not discussed in FSWW; Lemma 2.3 below removes the issue.
2. **Exchangeable pair** W' = W + (X_I' − X_I)/√N, I uniform: E[D|W] = −W/N exactly. Correct.
3. **Bessel inequality (3.7)**: uses Σ_i E[Δ_iΔ_iᵀ] = 2NΣ, so (Σ^{-1/2}Δ_I)_j/√2 is orthonormal in L². Correct.
4. **(3.8), (3.10), (3.12)**: Jensen to condition on (X_i), symmetry of Δ_i (so truncated centred terms have mean 0),
   Pinelis' Hilbert-space Rosenthal inequality (Pinelis 1994, Ann. Probab. 22; FSWW cite "Thm 5.2"; in the arXiv
   version 1208.2200 the independent-sum Hilbert-space bound is Thm 5.3, derived from Thm 4.1; journal numbering not
   checked; dimension-free), truncation
   |Σ^{-1/2}Δ_t|² ≤ N(e^{2t}−1), powers n^{-(k+3)/2}, series Σ_k (1−k(k−1)/4)²(p−1)^k/k! < ∞. Correct.
5. **Step 4 integrals** (u = e^{2t}−1; weights du/(2(1+u)²), du/(4(1+u)³)…, du/(2u²(1+u)²), u^{1−2/p}/(2(1+u)³)
   with the concavity bound): all four checked. Correct.
6. **Not independently re-derived:** Lemma 3.1's representation e^tρ_t(F_t) = E[R_t|F_t] (quoted from Fang–Koike
   2023 (6.6)–(6.12)) and the chaos bound from Bonis 2020 Lemma 3. In the isotropic case these are the ingredients of
   Bonis 2020 Thm 9 / Lemma 10 (refereed, PTRF 178); the referee checked that the order-2 chaos term present in Bonis
   and absent in FSWW has zero mean (Δ_i symmetric) and a centred part of the same order as existing terms, so an
   error here would change only C_p.
7. "WLOG Σ positive definite": not used — replaced by Lemma 2.2 below for our summands.

**Lemma 2.2 (range reduction) [proved].** In Thm 2.1 suppose every X_i ∈ R := range(Σ) a.s. Let U ∈ ℝ^{d×r} have
orthonormal columns spanning R, Σ̄ := UᵀΣU ≻ 0, X̄_i := UᵀX_i. Then Thm 2.1 for (X̄_i) in ℝ^r with Σ̄ yields the same
bound for (X_i) with Σ†.
*Proof.* |UᵀΔ| = |Δ| and (UᵀΔ)ᵀΣ̄^{-1}(UᵀΔ) = ΔᵀΣ†Δ for Δ ∈ R, since Σ† = UΣ̄^{-1}Uᵀ. Given a coupling (W̄, Z̄),
Z̄ ~ N(0,Σ̄), the pair (UW̄, UZ̄) has UW̄ = W_N (W_N ∈ R), UZ̄ ~ N(0,Σ), |UW̄ − UZ̄| = |W̄ − Z̄|. (r = 0: W_N = 0.) ∎

**Lemma 2.3 (laws without density) [proved from Thm 2.1 for laws with smooth positive density].** Thm 2.1 holds as
stated (RHS finite, Σ̄ ≻ 0 after Lemma 2.2) for arbitrary laws of the X̄_i.
*Proof.* For η ∈ (0,1] let G_i be iid N(0,I_r), independent of everything, and X̄_i^η := X̄_i + ηG_i. Then
W^η := N^{-1/2}Σ X̄_i^η = W̄ + ηZ' with Z' ~ N(0,I_r) independent of W̄, Cov = Σ̄_η = Σ̄ + η²I, and W^η has a smooth
positive density (Gaussian convolution), so Prop 3.2's Föllmer process exists. Apply Thm 2.1 to (X̄_i^η).
RHS: Δ_i^η = Δ_i + η(G_i' − G_i) → Δ_i pointwise, Σ̄_η^{-1} ⪯ Σ̄^{-1} and Σ̄_η^{-1} → Σ̄^{-1}, and the integrands are
dominated by ‖Σ̄^{-1}‖(|Δ_i| + |G_i' − G_i|)^{p+2}, integrable; dominated convergence gives RHS(η) → RHS(0).
LHS: W_p(L(W̄), N(0,Σ̄)) ≤ W_p(L(W̄), L(W^η)) + W_p(L(W^η), N(0,Σ̄_η)) + W_p(N(0,Σ̄_η), N(0,Σ̄)); the first and third
are ≤ η‖Z'‖_{L^p} ≤ η c_p√r (couple W̄ with W̄ + ηZ', and Σ̄^{1/2}Z with Σ̄^{1/2}Z + ηZ''). Let η → 0. An optimal
coupling attaining W_p exists (Villani 2009, Thm 4.1). ∎

Why not the refereed alternatives (non-load-bearing): Zhai 2018 Thm 1.1 (I read its statement in the arXiv PDF text,
1602.05565v2; SOURCES.md lists abstract only) needs a *common* covariance Σ for all summands; EMZ 2020 is i.i.d.;
Bonis 2020 Thm 11 (independent, non-identical) needs Σ_i E X_i^{⊗2} = N·I, and my rough order count (not shown) for
our rank-one summands after whitening gives Euclidean W_2 ≲ √n (normalised O(1)) — the loss being the HS norm of
rank-one summand covariances, which FSWW avoids by Bessel.

### 3. The core coupling (inputs independent of W)

Fix X, Y (conditioning on them; §3.4 removes this). For (i,j) ∈ [n]² let v_ij ∈ ℝ^{n×(k+m)} be the array whose
row i of the first block is X_{j·}, whose row j of the second block is Y_{i·}, and which is 0 elsewhere.

**Lemma 3.1 (structure) [proved].**
(a) S = Σ_{i,j} W_ij v_ij — a sum of N = n² independent mean-zero terms; |v_ij|² = |X_{j·}|² + |Y_{i·}|² ≤ R².
(b) Σ := Cov(S) = (1/n) Σ_{ij} v_ij v_ijᵀ = VVᵀ with V the d_S × N matrix of columns n^{-1/2}v_ij.
(c) S ∈ range(Σ) a.s.; (GX, GᵀY) ~ N(0,Σ) for G iid N(0,1/n) independent of (X,Y).
(d) The kernel contains the k·m vectors encoding ⟨Y_{·b}, (WX)_{·a}⟩ − ⟨X_{·a}, (WᵀY)_{·b}⟩ = 0; nonzero eigenvalues
    lie in [min(λ⁺(K_X), λ⁺(K_Y)), λ_max(K_X) + λ_max(K_Y)], K_X = XᵀX/n, λ⁺ = smallest nonzero eigenvalue.
*Proof.* (a) (WX)_{ia} = Σ_j W_ij X_{ja}, (WᵀY)_{jb} = Σ_i W_ij Y_{ib}. (b) Var W_ij = 1/n, independence. (c) each
v_ij ∈ range V = range Σ; same first two moments. (d) The map L(M) = (MX, MᵀY) has kernel {M: MP_X = 0, P_YM = 0};
on its complement M = MP_X + P_Y M P_X^⊥ (orthogonal pieces) and ‖L(M)‖² ≥ σ⁺(X)²‖MP_X‖² + σ⁺(Y)²‖P_YMP_X^⊥‖²;
Σ = (1/n)LLᵀ. Upper bound: ‖L(M)‖² ≤ (‖X‖²_op + ‖Y‖²_op)‖M‖². ∎
(d) is not used by Theorem A; it shows Σ† can be arbitrarily large (near-dependent inputs). Numerical check
(n=12, k=m=2, x² = x¹ + 10^{-3}·noise): λ⁺(Σ) = λ⁺(K_X) = 4.6·10^{-7} exactly, rank Σ = n(k+m) − km.

**Lemma 3.2 (leverage identity) [proved].** Let ℓ_ij := (1/n) v_ijᵀ Σ† v_ij. Then 0 ≤ ℓ_ij ≤ 1 and
Σ_{ij} ℓ_ij = rank Σ ≤ n(k+m).
*Proof.* With compact SVD V = UDQᵀ, Vᵀ(VVᵀ)†V = QQᵀ, the orthogonal projector onto range Vᵀ; ℓ_ij is its
(ij,ij) diagonal entry, and its trace is rank V = rank Σ. ∎
(Numerical check above: Σℓ = 44 = rank, max ℓ = 0.85 in the near-degenerate case — so leverage is *not* uniformly
small; Theorem A only uses the trace.)

**Lemma 3.3 (conditional Euclidean bound) [ext: Thm 2.1 + Lemmas 2.2–2.3].** For p ≥ 2 (for non-integer p read
ν_{p+2} as ν_{⌈p⌉+2}^{(p+2)/(⌈p⌉+2)}, by Lyapunov),
`W_p^{Eucl}(L(S | X,Y), N(0,Σ)) ≤ K_p R` with K_p as in §0 (depends on p, k+m, ν_4, ν_{p+2}).
*Proof.* Apply Thm 2.1 (via Lemmas 2.2–2.3; summands lie in range Σ by Lemma 3.1(c)) with N = n², X_ij = n W_ij v_ij,
so S = N^{-1/2}Σ X_ij. With D_ij = W'_ij − W_ij: Δ_ij = n D_ij v_ij, |Δ_ij|² = n²D²|v_ij|²,
Δ_ijᵀΣ†Δ_ij = n² D² · n ℓ_ij. Moments: E D⁴ = 2E W⁴ + 6(EW²)² ≤ (2ν_4+6)n^{-2};
E|D|^{p+2} ≤ 2^{p+1}(E|W'|^{p+2} + E|W|^{p+2}) ≤ 2^{p+2}ν_{p+2} n^{-(p+2)/2} (convexity of |·|^{p+2}). Both finite, so the RHS of Thm 2.1 is finite.
* T₁ := (1/N)Σ E|Δ|²ΔᵀΣ†Δ = n³ Σ_ij E[D⁴]|v_ij|²ℓ_ij ≤ (2ν_4+6) n R² Σℓ ≤ (2ν_4+6)(k+m) n² R².
* T₂ := (1/N)Σ E|Δ|^pΔᵀΣ†Δ = n^{p+1} Σ_ij E|D|^{p+2}|v_ij|^p ℓ_ij ≤ 2^{p+2}ν_{p+2}(k+m) n^{p/2+1} R^p.
Hence W_p ≤ (C_p/n){T₁^{1/2} + T₂^{1/p}} ≤ C_p R{√((2ν_4+6)(k+m)) + (2^{p+2}ν_{p+2}(k+m))^{1/p} n^{1/p−1/2}} ≤ K_p R. ∎
Remarks. (i) Using Σ|v_ij|²ℓ_ij ≤ Σ|v_ij|² instead of R²Σℓ would give √n: the leverage trace is essential.
(ii) Cross-check with the colleague's estimate in SOURCES.md (unit-norm x, y): R ~ n^{-1/2}·polylog, so Euclidean
O(n^{-1/2}) — consistent. (iii) Heuristic remark: row-wise couplings cannot reach this (‖Σ_α y_α(W_α − G_α)‖ ≍ √n
Euclidean for independently coupled rows, since W_2(row law, Gaussian row)² ≍ 1); the FSWW coupling is global
(Föllmer), not entrywise. (iv) Sanity (referee): x = e_1 gives a Rademacher column, Euclidean W_2 ≍ 1 = Θ(R): the
bound is attained in order.

#### 3.4 Unconditional, F-measurable version

Let F be a σ-field-generating random element independent of W such that X, Y are F-measurable (in programs: initial
vectors, all other matrices, and **initial scalars assumed independent of 𝒲 — e.g. deterministic c₀**) [fix4 R5 C-scalars].

**Corollary 3.4 [ext].** On an extension there is S_G with (F, S_G) =ᵈ (F, GX, GᵀY) for G iid N(0,1/n) independent of F,
(F, S) =ᵈ (F, WX, WᵀY), and E[‖S − S_G‖^p | F] ≤ (K_p R)^p a.s.; so ‖S − S_G‖_{L^p} ≤ K_p ‖R‖_{L^p}.
*Proof.* F ↦ μ_F := L(Σ W_ij v_ij(F)) and F ↦ ν_F := N(0, Σ(F)) are measurable kernels into P(ℝ^{d_S}). By measurable
selection of optimal plans (Villani, *Optimal Transport: Old and New*, 2009, Cor. 5.22: for Polish spaces, continuous
cost, measurable ω ↦ (μ_ω, ν_ω), an optimal plan can be chosen measurably in ω) take π_F optimal for |·|^p (one fixed p); sample F,
then (S, S_G) ~ π_F. Lemma 3.3 bounds the conditional cost. ∎
Note S_G is only a vector, not a matrix G; that suffices because every use of W is contained in S (§6).

### 4. Ket check (Dot part and cross-covariance)

Lemmas 4.1–4.2 are consistency checks with TP4b's ket; Theorem B does not use them (it gets the ket from G1).

**Lemma 4.1 (Dot = 0) [proved].** If x, y do not descend from any W- or Wᵀ-MatMul, then in Def 2.6.5 Dot|Wx⟩ =
Σ_z |z⟩ E ∂|x⟩/∂ hat|Wᵀz⟩ = 0 and Dot|Wᵀy⟩ = 0.
*Proof.* |x⟩ is built (Def 2.6.5) from initial kets, constants and hats of the MatMuls among x's ancestors; none of
these is a W- or Wᵀ-MatMul. ∎
So the joint ket of (x^a, y^b, Wx^a, Wᵀy^b) is: earlier kets, plus hats with Cov(hat|Wx⟩, hat|Wx'⟩) = ⟨x|x'⟩,
Cov(hat|Wᵀy⟩, hat|Wᵀy'⟩) = ⟨y|y'⟩, independent of each other and of earlier kets (TP4b Hat rule, eqn:hatketcovar:
1(W=U) for program symbols; W and Wᵀ count as distinct symbols in NETSOR⊤ — this is what makes hats of Wx and Wᵀy
independent; Lemma 4.2 shows this is the right convention at the level of rates).

**Lemma 4.2 (finite-n cross-covariance is negligible) [proved].** Let Σ₀ be Σ with the cross block
C = Cov(WX, WᵀY), C_{(i,a),(j,b)} = X_{ja}Y_{ib}/n, set to 0 (= covariance of (GX, G̃ᵀY), G̃ an independent copy).
Then W_q^{Eucl}(N(0,Σ), N(0,Σ₀)) ≤ c_q (2√(km)·‖X‖‖Y‖/n)^{1/2}, which is Õ(1) in L^r (‖X‖,‖Y‖ ≍ √n).
*Proof.* Couple via Σ^{1/2}Z, Σ₀^{1/2}Z: L^q error ≤ c_q‖Σ^{1/2} − Σ₀^{1/2}‖_HS. Powers–Størmer (Comm. Math. Phys. 16
(1970), Lemma 4.1: ‖A^{1/2} − B^{1/2}‖_HS² ≤ ‖A − B‖_{trace} for A,B ⪰ 0). The difference has trace norm 2‖C‖_tr ≤
2√(rank C)‖C‖_HS, rank C ≤ km, ‖C‖_HS² = ‖X‖²‖Y‖²/n². ∎
Consequence: for this step, G1 is only needed for the Gaussian program with *two independent* matrices; the
re-identification G ↔ (G, G̃) is explicit.

### 5. Post-processing lemmas (stage-wise programs)

**Dependency graph.** Nodes: the program's vectors and scalars (initial ones included); edges from each argument of
an instruction (vectors and scalars) to its output. A node *descends from W* if some ancestor (or itself) is the output
of a W- or Wᵀ-MatMul. Since W enters the computation only through those MatMuls, a node not descending from W is a
deterministic function of F_W := (initial vectors, initial scalars, matrices ≠ W).

**Rewrite ρ.** If a W- (or Wᵀ-) MatMul's input y is the output of a Nonlin y = Σ_s c_s z_s (linear in vectors z_s,
arbitrary scalar arguments c_s), replace the MatMul by the MatMuls W z_s followed by the Nonlin Σ_s c_s (W z_s);
apply recursively in program order. Finite-n values of the original vectors are unchanged; the ket is unchanged
(§6.3). The original array is a sub-array of the rewritten one.

A program π is **stage-wise** if after ρ, for every W ∈ 𝒲, no input of a W- or Wᵀ-MatMul descends from W.
Enumerate 𝒲 = (W¹, …, W^L) in any order. (Scalars may descend from anything; they may enter W-inputs only as the
coefficients c_s of ρ.)

**Lemma 5.1 (a-priori moments) [proved].** In a stage-wise program under Setup 2.6.4 (matrices may also be Gaussian),
**with initial scalars independent of 𝒲 (e.g. deterministic c₀)** [fix4 R5 C-scalars], for every vector z and r ≥ 2:
sup_{n,α} E|z_α|^r < ∞; every scalar has sup_n E|c|^r < ∞. Constants depend on r, the program, the growth constants of
the ψ's and ν^*_r.
*Proof.* Induction over instructions (of the rewritten program). MatMul z = Ux: x does not descend from U, hence is
independent of U. Even moment count, r even (odd r by Lyapunov): conditionally on x,
E(Σ_β U_{αβ}x_β)^r = Σ_{β_1..β_r} E[Π_t U_{αβ_t}] Π_t x_{β_t}; a term vanishes unless every value of β occurs ≥ 2
times, so grouping by the set partition P of [r] into blocks b (|b| ≥ 2) of equal indices,
|E(Ux)_α^r | x| ≤ Σ_P Π_{b∈P} ν^*_{|b|} n^{-|b|/2} Σ_β|x_β|^{|b|} = Σ_P Π_b ν^*_{|b|} n^{1−|b|/2} A_b,
A_b := n^{-1}Σ_β|x_β|^{|b|}, and n^{1−|b|/2} ≤ 1. Hölder (exponents r/|b|, summing to 1) and Jensen
(A_b^{r/|b|} ≤ n^{-1}Σ_β|x_β|^r) give E|(Ux)_α|^r ≤ Bell(r)·max_P Π_b ν^*_{|b|} · sup_β E|x_β|^r.
Same for Uᵀ (columns). Nonlin/OuterNonlin:
|ψ(w)| ≤ C(1+|w|^K), Jensen over the n^{-r}Σ_β average, Hölder. Avg: Jensen. Initial vectors N(0,1); initial
scalars bounded moments (Setup 2.6.4). ∎
(This replaces G2's Lemma 4.9.2 in this class; it needs no derivative bounds.)

**Lemma 5.2 (maxima) [proved].** If sup_α E|Z_α|^r ≤ m_r for all r, then M := max_{α ≤ n}|Z_α| satisfies
‖M‖_r ≤ m_{r'}^{1/r'} n^{1/r'} for every r' ≥ r; hence M = Õ(1) in all L^r. In particular R = Õ(1).
*Proof.* E M^{r'} ≤ Σ_α E|Z_α|^{r'}; Lyapunov. ∎

**Lemma 5.3 (operator norm) [proved].** For U with Setup 2.6.4 entries and integer s ≥ 1,
E‖U‖_op^{2s} ≤ E tr (UUᵀ)^s ≤ (2s)^{2s} (max_{Σm_e=2s, m_e≥2} Π_e ν^*_{m_e}) · n. Hence ‖U‖_op = Õ(1) in all L^r.
*Proof.* Expand tr(UUᵀ)^s as a sum over closed bipartite walks of length 2s. Independence and mean 0 kill walks with
an edge used once; a walk with e ≤ s distinct edges has ≤ e+1 ≤ s+1 distinct vertices, so ≤ n^{s+1} index choices per
pattern, ≤ (2s)^{2s} patterns, and each term is ≤ Π_e ν_{m_e} n^{-m_e/2} = Π ν · n^{-s}. Then
‖‖U‖‖_r ≤ ‖‖U‖‖_{2s} ≤ C_s n^{1/(2s)} with s ≥ max(r/2, 1/(2ε)). ∎

**Lemma 5.4 (propagation) [proved].** Let F be independent of W^ℓ and let Φ be the (deterministic) map sending
(F, S) to the full array of program vectors and scalars of a stage-wise program, where S collects all W^ℓ-MatMul
outputs (Lemma 6.1). Let (F, S) and (F, S̃) be on one space, E_S := ‖S − S̃‖, and suppose both (F,S) and (F,S̃) are
distributed as (F, outputs) of stage-wise programs (Setup 2.6.4, possibly Gaussian matrices) with the same Φ. Then
for every vector z and scalar c of the program:
`‖z − z̃‖ ≤ Λ_z E_S`, `|c − c̃| ≤ n^{-1/2} Λ_c E_S`, with Λ_z, Λ_c = Õ(1) in all L^r.
*Proof.* Induction over instructions in program order.
* Nodes not descending from W^ℓ (functions of F): equal, Λ = 0.
* W^ℓ-MatMul outputs: coordinates of S: Λ = 1.
* MatMul z = Ux, U ≠ W^ℓ (U is a component of F, identical in both): ‖U(x − x̃)‖ ≤ ‖U‖_op‖x − x̃‖, Λ_z = ‖U‖_opΛ_x.
* Avg: |c − c̃| = |n^{-1}Σ_α(x_α − x̃_α)| ≤ n^{-1/2}‖x − x̃‖, Λ_c = Λ_x.
* OuterNonlin y_α = n^{-r}Σ_{β}ψ(x_α; x_{β_1}; …; x_{β_r}; c) with |∇ψ(w)| ≤ C(1+|w|^K): by the mean value theorem
  |ψ(w) − ψ(w̃)| ≤ C(1+|w|^K+|w̃|^K)|w − w̃|; with M := max over coordinates of all inputs of both realisations and
  |c|, |c̃| (Lemma 5.2, Õ(1)), and n^{-1}Σ_β|x_β − x̃_β| ≤ n^{-1/2}‖x − x̃‖,
  `|y_α − ỹ_α| ≤ C'(1+M^K)(|x_α − x̃_α| + r n^{-1/2}‖x − x̃‖ + |c − c̃|)`, so by Minkowski in ℓ²(α)
  `‖y − ỹ‖ ≤ C'(1+M^K)((1+r)‖x − x̃‖ + √n|c − c̃|)`, Λ_y = C'(1+M^K)((1+r)Σ_xΛ_x + Σ_cΛ_c).
Each Λ is a finite sum of finite products of ‖U‖_op's (Lemma 5.3) and (1+M^K)'s (Lemmas 5.1–5.2): Õ(1) by Hölder. ∎

### 6. Stage-wise programs: Theorem B

**Lemma 6.1 (all uses of W^ℓ are in S) [proved].** Let X^ℓ (resp. Y^ℓ) collect the distinct inputs of W^ℓ- (resp.
W^ℓᵀ-) MatMuls, k_ℓ resp. m_ℓ of them (≤ program size). Then every W^ℓ-MatMul output is a column of
S^ℓ := (W^ℓX^ℓ, W^ℓᵀY^ℓ), X^ℓ, Y^ℓ are F_ℓ-measurable (F_ℓ := initial vectors, initial scalars, matrices ≠ W^ℓ;
independent of W^ℓ when initial scalars are independent of 𝒲, e.g. deterministic c₀ [fix4 R5 C-scalars]), and the
program array is V = Φ_ℓ(F_ℓ, S^ℓ) for a deterministic Φ_ℓ that does not depend on the law of W^ℓ.
*Proof.* Stage-wise: W^ℓ-inputs do not descend from W^ℓ, hence are functions of F_ℓ (dependency graph, §5). Every
other node is computed from F_ℓ and S^ℓ by the program's instructions. ∎

**Theorem B.** Let π be stage-wise; Setup 2.6.4 with initial scalars Õ(n^{-1/2}) around c₀; ψ's polynomially smooth.
Then for every q ≥ 1, W_q(Law V_n, Law(n iid rows of the joint ket at c₀)) = Õ(n^{-1/2}) (metric d).
Constants depend on q, ε, the program (size, k_ℓ+m_ℓ, ψ-growth constants), and finitely many ν_r (r depending on
q, ε, program).
*Proof.* [fix4 R5 C-scalars] **Step 0 (initial scalars).** If initial scalars c⁰ are not assumed independent of 𝒲, first
replace c⁰ by deterministic c₀ on the same probability space using A Lemma 3(b):
`d(V(W; c⁰), V(W; c₀)) ≤ |c⁰ − c₀| Q(Λ(W; c₀) + √n|c⁰ − c₀|)`.
For the deterministic-c₀ stage-wise run V(W; c₀), initial scalars are trivially independent of every matrix, so
Lemmas 5.1–5.3 give Λ(W; c₀) = Õ(1) in all L^r (without G2 or Lemma 4.9.2); since √n|c⁰ − c₀| = Õ(1) in all L^r by
hypothesis, Hölder gives `‖d(V(W; c⁰), V(W; c₀))‖_{L^q} = Õ(n^{-1/2})`. Thus WLOG initial scalars are deterministic c₀
(hence independent of every W^ℓ).

Now form the hybrids H_ℓ (ℓ = 0..L) at deterministic c₀: W¹..W^ℓ replaced by independent Gaussian G¹..G^ℓ, the rest
unchanged. Each H_ℓ is a stage-wise Setup 2.6.4 program (ν → ν^*) with the same instruction list and deterministic c₀
(so F_ℓ ⊥ W^ℓ). Fix ℓ ≥ 1 and use Corollary 3.4 for W^ℓ with
F = F_ℓ (in hybrid H_{ℓ−1}), p := 2q: (F, S) =ᵈ (F, S^ℓ in H_{ℓ−1}), (F, S_G) =ᵈ (F, S^ℓ in H_ℓ), so by Lemma 6.1
Φ_ℓ(F,S) =ᵈ V(H_{ℓ−1}) and Φ_ℓ(F,S_G) =ᵈ V(H_ℓ). Lemma 5.4 (applied to all vectors; scalars enter V only through
vectors, or directly with weight n^{-1/2}) and Hölder:
‖d(V(H_{ℓ−1}), V(H_ℓ))‖_{L^q} ≤ n^{-1/2} Σ_z ‖Λ_z‖_{L^{2q}} ‖E_S‖_{L^{2q}} ≤ n^{-1/2} Õ(1) · K_p ‖R‖_{L^p} = Õ(n^{-1/2}),
using Lemma 5.2 for R (X^ℓ, Y^ℓ have Lemma 5.1 moments). Triangle inequality for W_q over ℓ = 1..L, then G1 for the
all-Gaussian H_L (deterministic c₀); the ket (Def 2.6.5) does not depend on the matrix law, so H_L and H_0 have the
same ket. Results for the rewritten program (ρ) restrict to the original array (projection onto a sub-array is
1-Lipschitz for d). The stage-wise property is a property of the graph, so every H_ℓ is stage-wise and the swap order
is irrelevant. ∎

#### 6.3 The rewrite ρ preserves the ket; deep linear backprop [proved]
For y = Σ_s c_s z_s with z_s not descending from W: finite-n, W y = Σ_s c_s (W z_s) exactly (ψ(·; c) = Σ c_s · is
linear, polynomially smooth). Ket: |y⟩ = Σ c̊_s|z_s⟩ contains no W-hats, so Dot = 0, and hat|Wy⟩ − Σ c̊_s hat|Wz_s⟩ is
a centred Gaussian of variance ⟨y|y⟩ − 2Σc̊_s⟨y|z_s⟩ + Σc̊_sc̊_t⟨z_s|z_t⟩ = 0.
Example (any depth L): forward h^l = W^l h^{l−1}; backward dh^L = χ·v (χ the loss derivative, a scalar descending from
all W^l; v the readout, independent), dh^{l−1} = (W^l)ᵀ dh^l. After ρ (applied from l = L down), dh^{l−1} = χ·u^{l−1}
with u^L := v, u^{l−1} := (W^l)ᵀu^l. The inputs of W^l are h^{l−1} (descends only from W^{<l}) and u^l (descends only
from W^{>l}, v): neither descends from W^l. So the program is stage-wise for every L. (Under the earlier
program-order definition this failed already for L ≥ 2 hidden matrices: t_{W²} < t_{W³} < t_{W²}; referee's M1.)

### 7. Refereed-only route [open — unproved sketch, not used anywhere]

Bonis 2020 Thm 9 (refereed; general exchangeable pairs, standard Gaussian target, W_p) applied to the whitened vector
Σ^{+1/2}S in range coordinates, with the integrand bounded as in FSWW Steps 3–4 with Σ = I (elementary, checked), gives
Euclidean W_p ≲ ‖Σ‖_op^{1/2}(Σ_ij ℓ_ij²)^{1/2} + … ≤ C (λ_max/λ⁺)^{1/2} R, i.e. it needs the Gram matrices well
conditioned (λ⁺ from Lemma 3.1(d)). For programs this can be arranged: K_X → K̊_X at rate Õ(n^{-1/2}) (G2), K̊_X has
eigenvalues 0 or ≥ c₀; for a ∈ ker K̊_X the inductive coupling X ≈ X' (iid ket rows, X'a = 0 a.s.) gives
|Xa|² ≤ |a|²‖X − X'‖² = Õ(1), so by Ky Fan the small eigenvalues of K_X sum to Õ(1/n); split X along the spectral
projector at c₀/4, couple the small part independently (cost ‖WX₀‖ = Õ(1), Zhai's Lemma 2.1 gluing), the large part
via whitened Bonis; bad events have polynomially small probability (Markov on G2's L^r bounds) and cost Õ(√n) each.
This would make Theorem B independent of the unrefereed FSWW, at the price of an induction over stages that uses the
theorem for the inputs. None of the displayed bounds in this section is proved: the Bonis-Thm-9 integrand for the
truncated pair, the gluing and the bad-event costs are not written out.

### 8. Stretch: inputs depending on W (both orientations) [open]

What Theorem A gives and does not give: a coupling of the *linear image* (WX, WᵀY), via an abstract Föllmer coupling,
not a coupling of W itself. Re-execution needs more.

**Why the natural extensions fail.**
1. *Row decomposition.* For z = Wᵀψ(Wx), ψ(h) = φ'(h)⊙u (nonlinear backprop), (Wx, z) = Σ_i Ξ_i with
   Ξ_i = (⟨W_i,x⟩e_i, W_iᵀψ_i(⟨W_i,x⟩)) independent over rows — a sum of N = n terms in dimension 2n with dense
   covariances; FSWW / Zhai give only Euclidean √n (normalised O(1)).
2. *Entry-resampling Stein pair* (the FSWW pair with T(W) nonlinear; heuristic order counts, not proved). The moment terms are still fine (resampling
   W_ij moves z by a dense vector W_iᵀδψ_i of size n^{-1/2}, same order as the direct move; Σ†-weighted fourth moment
   stays O(n²), giving O(1) Euclidean). The obstruction is the **regression defect**: E[T(W^{(I)}) − T(W) | W] =
   −λ(T − Dot) + λR with R ≈ −Wᵀ(h⊙ψ'(h)) + (|x|²/n)Wᵀψ''(h)/2 + …, a vector of Euclidean size ≍ √n (new program
   vectors), whereas Lemma 3.1 of FSWW (and Bonis Thm 9, first term of S_p(t)) needs ‖R‖_p = Õ(1). T is approximately
   Gaussian only through the *conditioning* structure (Gaussian: W restricted to P_Y^⊥·P_X^⊥ is independent of
   (WX, WᵀY)), not through a linear regression identity.
3. *Exact conditioning* is unusable for non-Gaussian W: for Rademacher entries, L(W | Wx = s) is lattice-constrained,
   so no conditional CLT holds pointwise in s; any proof must smooth.

**Missing Lemma (operator-level coupling, OPEN).** For a fixed program π using one non-Gaussian matrix W (any reuse)
plus F independent of W: there is a coupling of W with G (iid N(0,1/n), independent of F) such that for every vector z
of the *Gaussian* program π(G, F),
`‖(W − G) z‖ + ‖(W − G)ᵀ z‖ = Õ(1)` in all L^r (Euclidean).
*Sufficiency [sketch].* Induct over instructions: if ‖y − ỹ‖ = Õ(1) (y from W, ỹ from G), then
W y − G ỹ = W(y − ỹ) + (W − G)ỹ, bounded by ‖W‖_op Õ(1) + Õ(1) (Lemma 5.3 + the Missing Lemma); Nonlin/OuterNonlin/
Avg by Lemma 5.4. So the Missing Lemma + G1 ⇒ G10 for single-matrix programs; with hybrids (§6), for all programs.
*Status.* For F-measurable z, Theorem A gives the Missing Lemma after two steps: put z among the inputs X, Y, and
glue — given (F, S, S_G), sample W from L(W | F, S) and G from L(G | F, S_G) conditionally independently. The
general case asks that W − G nearly annihilate, from both sides, a G-dependent finite-dimensional subspace. A
sequential construction (TP's conditioning order: couple the image on round-r vectors conditionally on rounds < r)
would need a *conditional* version of Theorem A — the law of W given its image on earlier vectors coupled with the
Gaussian conditional law — which fails pointwise (item 3); a smoothed/averaged conditional coupling (e.g. Föllmer
coupling of the whole program vector against a Gaussian *subordinated* target, or a martingale W_p CLT along an
entry-revealing filtration: Fang–Koike–Su arXiv:2609.11557 [abstract read only] — its conditional-covariance term
would have to be shown Õ(1) after Σ†-weighting) is the plausible route. I could not close it.

### 9. Dependency summary

| Item | Uses |
|---|---|
| Thm A / Lemma 3.3 | FSWW Prop 3.1 (unrefereed; steps 1–5 of §2 re-derived, step 6 quoted), Lemmas 2.2, 2.3, 3.1, 3.2; Villani Thm 4.1 |
| Cor 3.4 | Villani 2009 Cor 5.22 (measurable selection; numbering unverified) |
| Lemma 4.2 | Powers–Størmer 1970 (numbering unverified) |
| Lemmas 5.1–5.4 | elementary (moment and walk counting, MVT, Hölder) |
| Theorem B | Thm A, Lemmas 5.x, 6.1, A Lemma 3(b) (initial-scalar reduction if c⁰ depends on 𝒲), G1 (Gaussian rate) |
| Not used | G2, G3, Lemma 4.9.2/4.9.3 derivative bounds, Lemmas 4.1–4.2, §7 |
