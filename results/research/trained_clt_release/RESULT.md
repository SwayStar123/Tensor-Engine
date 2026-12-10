# Trained CLT for the release models: result

Scope: P450 §C O4–O7 and the item-5 discharge, grounded in `experiments/models/{llama,deepseek,kimi}.py` and the engine
on origin/master. Nothing was executed. The worker files are in this folder: G, O4a/b, O5a/b, O6, O7a/b, RE_a/b, ADV
(adversarial referee), COLD (cold referee; its must-fix items M1–M9 are folded in here).

**Labels.** PROVED (full proof in the cited file, re-derived by a second agent); CONDITIONAL (given a named premise);
OPEN; REFUTED (hand-checked counterexample). Hypotheses are tagged [H·]. "Exponent" = lim log(size)/log n, what the
engine reads. **Conventions.** τ = ε_n/s_n = n^{−γ}, s_n the rms of the trained-scale gradient entry at the step read;
e1 = ½ − γ (e1 = 0: ε at the CLT scale).
**Engine names.** In master: `TRAINED_RANDOM_BACKWARD_INDEPENDENCE`, `RANDOM_BACKWARD_INDEPENDENCE`,
`BOUNDARY_AVOIDANCE`, `ROUTE_MARGIN`, `TWO_SCALE_SELECTION`, `EPS_DAMPED_ONSET`, `EPS_BELOW_TRAINED_GRADIENT`,
`HEAD_AVERAGED_SCORES`, `PRODUCT_SCALE_COEFFICIENT`, `held_selection`. Proposed, not in master: `TRAINED_CLT`,
`trainedCltClass` (spec v2 D0), `RSDecide`/CERT, `selectionClass`, `RANDOM_LIMIT_ENVIRONMENT` (this round).
"Supports X" for a proposed X means "would support X once X exists".

## 0. Headline

1. **Dense Llama is inside the class, up to stated premises.**
   - head_dim = 64 is fixed and the number of heads grows, so per-head scores are O(1) and random. W_Q and W_K are
     therefore not damped, and the H_unif premise of the brief does not hold for the shipped model.
   - Heads, GQA and rectangular matrices reduce exactly to square-matrix programs (§3.1).
   - The remaining premises are ε matched to the trained gradient on every group, (RS) on the limit Grams, fixed K and
     B with n ≫ Q, and n ≫ n_c. Fresh batches are lifted (§3.7).
2. **For every V4.1/K3 read that depends on the environment ξ, the trained CLT centred at a deterministic TP limit is
   REFUTED.** ξ is the environment created by three things:
   - fixed-fan-out readouts followed by an RMSNorm over their fixed output dimension (`wkv`→`kv_norm`, `c_norm`, the
     indexer's q/k norms, `wkv_global`; K3 `wkv_a`→`kv_norm`). At init their output is a scale-free random direction,
     for n ≪ n*.
   - router ties at init: the pattern is exactly uniform at every n.
   - a router ε at its CLT-scale gradient (e1 = 0). Then the step-1 router move is Θ(1) and random. This rests on the
     toy `moe` golden; the release models' per-group ε is not committed.

   ξ-invariant reads, such as expert-symmetric one-token sums, keep a deterministic limit. ξ-dependent reads fluctuate
   at relative size Θ(1). §3.11 gives the replacement: a quenched CLT at n^{−½}, CONDITIONAL.
3. **O7's one-level rate law.**
   - After one discontinuous level, the zero-limit matrix–vector rms has exponent −min(a,2)/4, where a is the
     small-ball exponent of the limit discriminant. The upper bound holds for all a and is sharp under (L).
   - Two provers obtained it, both building on T4b Prop 3.2, and the adversarial referee re-derived it.
   - Adam with τ = n^{−γ} interpolates as −½ + ½·min(γ,½)·(2 − min(a,2)). The lower bound of this interpolation is
     proved only at a = 1.
   - For LM batches a = B_eff ≥ 3, so vectors stay at −½.
4. **(RS) is not necessary.** It is REFUTED as a necessary condition by two counterexamples, and the frozen-tensor reading
   is off by an O(1) variance factor. The dividing line for damped sources is e1.

## 1. Verdict per target

| Target | Verdict |
|---|---|
| O4(a) damped sources, fixed ε̃ | Rate PROVED under rescaled (RS); CLT PROVED for linearly updated damped tensors and CONDITIONAL for AdamW-damped ones (§3.2); (RS) not necessary (§3.4). Not binding on any release W_Q/W_K |
| O4(b) τ → 0 on damped sources | Dichotomy in e1: toy PROVED, general CONDITIONAL; e1 ≤ 0 gives a random limit (§3.3) |
| O4(c) decision procedure | CERT/RSDecide specified (§6.2), sound given primitive predicates; not implemented |
| O5 top-k | Every release top-k is scalar-level (PROVED from code). The positive-margin CLT is unchanged (§3.5), but the margin premise is false for every shipped selection. Atomless walls are derivable at k = 0 (§3.6). Beyond that, the random environment (§3.11, CONDITIONAL) |
| O6 fresh-batch lift | PROVED for scalars; vectors CONDITIONAL on (T) (§3.7) |
| O7 sign/Lion/H_ε | One-level law PROVED (§3.8); nested CONDITIONAL in the chain class, pair level OPEN (§3.9) |
| Item 5 | Exponent part discharged in the smooth class at fixed K and B, n ≫ Q (§3.10) |

## 2. Facts from the code (origin/master; checked by G, ADV, COLD)

- **Llama** (`llama.py:22-50`): heads = width/64, kv_heads = heads/4, per-head qk `rms_norm` over 64 channels, SDPA
  scale 1/8. Each head score is 8 cos θ (sd(cos θ) = 1/8): O(1), random. The score gradient contracts over 64 fixed
  channels, the same order as W_V's: no damped source. No kinks (SiLU, SwiGLU, RMSNorm, softmax, CE are PC^{1,1}).
- **V4.1 / K3 fixed-fan-out readouts with RMSNorm.**
  - Sites: `deepseek.py:214,234` (`kv = kv_norm(wkv(x))`, `wkv = Linear(d, 64)`); `:217-220` (`wkv_c`/`wgate_c` →
    `c_norm`); `:181,186` (indexer `rms_norm`); `:373-385` (`wkv_global` → `kv_global_norm`); `kimi.py:90,98`
    (`wkv_a = Linear(d, KV_RANK)` → `kv_norm`).
  - The pre-norm value is n^{−½}ζ, so the output is √m ζ/|ζ|. This holds at init while n ≪ n* = n₀/(3ε_norm), which is
    1.4·10⁹ in fp32 and 2.2·10⁴ in bf16 at n₀ = 512.
- **Routers** `Linear(d, E)`, E = 8, k = 2. The engine arm applies the derived readout init (`arms.initialize` →
  `traced.init_`): σ ∝ n⁻¹, logits n^{−½} (toy golden `moe.txt:4,15`). Rows are exchangeable, so the init pattern is
  uniform at every n and init scale. The `balance` buffers (`deepseek.py:118`, `kimi.py:159`) are zeros, never written.
- **Further candidate O(1)-acting sources** (G §6; unclassified, since no engine pass exists):
  - V4.1: mHC `fn`/`alpha`/`base` (`:57-75`), Collapse, `sink`, and `Indexer.weights = Linear(d, 4)` (`:167,188`). The
    last feeds `mix(w, relu(·))` and then a top-k with no norm, and the ranking is scale-invariant.
  - K3: `q_mixer`, `q_out` (AttnRes logits) and KDA `f_down`.
  - Whether each acts at O(1) (§3.11 [H0]) or at n^{−½} (§3.2) has to be decided per derivation.
- **Kinks** (G, O5a, O5b): the router top-k (V4.1, K3), and the indexer relu and top-k (V4.1).
  - Every kink argument is scalar-level: a width contraction over fixed index sets. There is no row-level or
    pair-level kink.
  - A growing `experts`/`granularity` axis is not covered.
- **ε.** `EPS_DAMPED_ONSET` (`assumptions.py:901`) sizes ε at the smallest gradient reading. In the toy golden the router
  gets ε at n^{−½} against a trained gradient at n⁰ (`moe.txt:303`): e1 = 0, and `EPS_BELOW_TRAINED_GRADIENT` is
  stated. The release models' per-group ε is not committed.
- **Optimizers.** Llama and V4.1 release arms: AdamW. K3 (reduced replica, no priced arm): `MOONLIGHT`, Muon where both
  fans grow, AdamW elsewhere (router and `wkv_a` included).
- **Non-asymptotic regime.** Fixed-ε̃ asymptotics need n ≫ n_c = (rms g/ε)². Every theorem has a fixed number Q of
  retained queries; the release has Q ≥ 8192 against n ≤ 2048. **n ≫ Q is a premise** (cf. `PRODUCT_SCALE_COEFFICIENT`'s
  d* ≥ 4Q − 2).

## 3. Theorems

**3.1 Block-row reduction** (ADV A6). PROVED by construction for exchangeable blocks; written and checked by one author.
- [H1] The aspect ratio q/p of every growing matrix is a fixed rational, with the divisibility the constructors enforce.
- [H2] Per-head and per-channel structure is indexed by the vector label. Each block's limit Gram is nonsingular; it
  equals the original Gram when the blocks are exchangeable, as they are for every Llama MatMul input.

The program is then exactly a square NE⊗OR⊤ program with pq independent Gaussian N′×N′ blocks on N′ = n/p iid
super-rows.
*Supports:* T4a Thm A and T4b Thm B for Llama's attention (heads, GQA) and SwiGLU (11/4). O6's H-rect flag is discharged
for Llama only. For V4.1 the rotary channels get an inverse rotation before `wo`, so per-block (RS) has to be certified.
Fixed-fan-out readouts are initial rows, not blocks (§3.11).

**3.2 Damped sources at fixed ε̃** (O4a A1, A2, D1, D2; ADV A5).
- [H1] T4b Thm B's class, with some loss factors damped (χ̊_a = 0, χ_a = n^{−½}Z_a).
- [H2] Rescaled (RS): the limit Gram of the retained inputs together with the damped limit rows D̊_a is nonsingular.
- [H3] Fixed ε̃ > 0, fixed K and B.

Results:
- (i) PROVED. c(x + ru) = c(x) + rc(u), d(x + ru) = rd(u), s(x + ru) = rs(u). The exact split
  Q(g^N + Σχ_aγ_a) − Q(g^N) = Σ_aχ_aΨ_a, with Ψ_a = ∫₀¹∇Q(g^N + sg^V)ds·γ_a, is a legitimate Outer kernel that is
  Lipschitz in the χ's.
- (ii) PROVED. Every scalar is Θ̊ + O_P(n^{−½}), and the weighted L¹ and L² vector rates hold (T4b Thm B applied to the
  rewrite; no (WS) needed).
- (iii) CLT with IF = IF_{T4a} + Σ_a∂_{χ_a}Θ̊·IF_{χ_a}. PROVED for linear damped updates (SGD ± momentum ± decay).
  CONDITIONAL on Lemma N (O4a) or on (TL)/(PB) (O4b) for an AdamW-damped tensor.

*Caveat:* for the release models (ii) is CONDITIONAL on [H2], which only the unimplemented RSDecide would certify. O4b's
class-K route excludes SwiGLU and attention and rests on (WS) there.
*Supports:* replacing (C4) by rescaled (RS) in the proposed `trainedCltClass`.

**3.3 Damped-source scale dichotomy** (O4b §3, O4a B1). The toy is PROVED and was re-derived by ADV; the general case is
CONDITIONAL on (ST) and (H♯). For a zero-limit scalar with sensitivity D̊ ≠ 0 to the source, the fluctuation is:

| Regime | Fluctuation |
|---|---|
| e1 ≥ ½ | Gaussian at n^{−½} |
| 0 < e1 < ½ | Gaussian at n^{−e1} |
| e1 ≤ 0 | Θ_n ⇒ Θ̊(ζ): non-Gaussian, no LLN |

Toy (b_i, c_i iid N(0,1), θ = n⁻¹Σb_ic_i, loss θ²/2, one Adam step): γ = 0: θ′ = θ(1 − η/ε̃) + O(n⁻¹);
γ ∈ (0, ½): θ′ = −(η/ε̃)n^{γ−½}ζ(1 + o(1)); γ = ½: θ′ → −ηh(ζ) with h(0.1ε̃) ≤ 0.1, h(100ε̃) ≥ 0.718; γ > ½:
θ′ = ±η√(2/π) w.p. ½ each.

*Supports:* where ε sits at a zero-limit source's CLT-scale gradient, `TRAINED_CLT` would be a **false** premise.

**3.4 (RS) is not necessary.** The claim "(RS) is necessary" is REFUTED (O4a CE-A1, O4b CE-B; ADV re-derived both).
- CE-A1: Z = n^{−½}xᵀv, x′ = x + n^{−½}Zu, Θ = ⟨Wx′, Wu⟩/n. Then E‖WᵀW‖²_F = 2n + 1 and √nΘ ⇒ N(0, 3), while the frozen
  reading gives N(0, 2), although the limit Gram of (x, x′) is singular.
- CE-B: two tanh layers with an SGD factor θ₀. (RS) fails, yet √nΘ ⇒ N(0, μ²σ₂⁴m²) with m = σ₁²E sech⁴(σ₁Z).

*Supports:* the decision procedure tests base-program (RS) (RS_Λ), not the T4a form.

**3.5 Scalar-level selection with a positive margin** (O5a T1, O5b Thm 1). CONDITIONAL on T4a Thm A (refereed); the
polynomial rate is also conditional on [H-E].
- [S] Scores have no growing dimension: members, k, positions, batch and K are fixed.
- [T] The program with selections frozen lies in T4a Thm A's class, with (RS) on the cell Grams.
- [M] Deterministic limit scores with gap m > 0, and |θ̊| > 0 at every relu.
- [B] The bias is constant or a function of the cell history.

Results:
- Exactly, Θ_n = Σ_π 1{sel = π}Θ_n^π.
- P(sel ≠ σ̊) → 0, and it is O(n^{−q/2}) for every q under [H-E].
- T4a Thm A and T4b Thm B hold for the frozen program, with no flip-surface term.
- If the margin is random with density p₀ at 0, then P(flip) = p₀σ/√(2πn), and T·L flips give a centring bias of CLT
  size.

*Supports:* (C3′) "kinks only at scalar level with a deterministic positive margin". [M] fails for every shipped selection.

**3.6 Ties at init** (O5a T2; O5b Thm 2, Lemma G, Prop 3; ADV A1).
- [H1] iid rows and equal biases. Then the pattern is uniform over C(E,k) at every n. PROVED.
- [H2] Gaussian rows. Then ζ = √n·logits ~ N(0, G_n ⊗ I_E) exactly, and P(gap ≤ ε) ≤ C(N,2)ε/(σ√π). PROVED.
- [H3] For the init forward and the init gradient (k = 0), given ξ: a CLT centred at Θ̊^{σ(ξ)}(n^{−½}G_n^{½}ξ), and
  unconditionally a mixture. CONDITIONAL on T4a Thm A and Cor 3.4.

*Supports:* `ROUTE_MARGIN` β = 1 and `BOUNDARY_AVOIDANCE` at init. `held_selection` is false exactly in the tied case.

**3.7 Fresh-batch lift** (O6 Lemma L, Thms 1–3, Prop 4; ADV A7).
- [F1–F7] The T4a Thm A hypotheses hold for ν-a.e. δ, with the data as n-independent constants (T3 Lemma 1.1).
- Lemma L (Fubini, reverse Fatou, dominated convergence; no uniformity in δ) is PROVED.
- √n(Θ_n − Θ̊(D)) → N(0, Σ(D)) σ(D)-stably, and Θ_n − Θ̊(D) = O_P(n^{−½}). PROVED.
- Vectors: CONDITIONAL on (T), a Borel-in-δ coupling (unrefereed).
- The engine reads Θ̊(D). The exponent −½ is attained iff ν(Σ(D) = 0) = 0; examples E1 (atom) and E2 (E_νΘ̊ = 0) are
  hand-checked.

*Supports:* the FB clause of the proposed `TRAINED_CLT`, and the ν-a.e. lift used in §§3.2, 3.5, 3.11.

**3.8 One discontinuous level** (O7a Thms 1–3, O7b Thms 1–2; ADV A4; both provers build on T4b Prop 3.2).
- [H1] F is 0-homogeneous, |F| ≤ M and |∇F(ρ)| ≤ L/|ρ|. This covers sign, Lion and Adam at ε = 0 on Gaussian columns.
- [H2] P(|β|/|ρ̊| > s) ≤ Cs^{−a}.

Result (PROVED):
- E|D|² ≲ n^{−a/2} for a < 2, n⁻¹log n for a = 2, and n⁻¹ for a > 2.
- Under (L) this is sharp: the rms exponent is −min(a,2)/4, and it equals −½ iff a ≥ 2.
- Scalars need only a ≥ 1.

Adam with τ = n^{−γ}:
- vector exponent −½ + ½·min(γ,½)·(2 − min(a,2));
- scalar exponent −½ + min(γ,½)·(1 − min(a,1)).
The upper bound is PROVED; the lower bound is proved only at a = 1.

Values of a: tanh-type rows ∞; SiLU, GELU, RMSNorm-fed and SwiGLU rows B_eff, the number of independent live backward
coordinates with a nonsingular batch Gram (log³ at B_eff = 2 for ψ′·b rows); a zero of order m gives B_eff/m; an Adam
history m ≥ 2 does not raise a.

**At B_eff = 1 the exponent is −¼ even with every loss factor live** (ADV must-fix 5). O7a Cor 1.3 holds only in the
one-hidden-layer CE1 model.
*Supports:* the reading rule of §6.4. This section does not cover Muon (a matrix map, which needs (H-Mu)).

**3.9 Nested discontinuities** (O7a Thm N; CONDITIONAL on (FI), fresh innovations per level).
- The exponents follow r_j = a_j·min(1, r_{j−1}) under shift coupling and min(r_{j−1}, a_j·min(1, r_{j−1})) under row
  coupling.
- If every a_j ≥ 1, depth costs nothing (CX5: −¼ at every depth). One codim-1 row kink upstream caps vectors at −¼.
- Exponents worse than −¼ appear in two cases:
  - Hölder composition with a < 1 (CX4: −a^j/4, so −1/8 and −1/16 at a = ½; not release-relevant, since SiLU zeros are
    simple);
  - coincident nested zeros at program level (CE-N: E v² = √(ε/π), rms 0.751·n^{−1/8}). Whether a training trajectory
    realises CE-N is OPEN.
- O7b M2H (exact): under scalar coupling the exponents stay, the dead factor grows like (log n)^k, and the CLT size is
  lost near k ≈ log n/log log n.

**3.10 Trained backward independence, exponent level** (O6 Cor 5–6; ADV A7). PROVED in the smooth class under [F1–F7],
[H-g] and [H-g₀] (the T4a/T4b inputs are refereed).
- [H-g] g is a retained query in program order, or an exact combination of such queries.
- [H-g₀] ms̊(g) > 0 for ν-a.e. δ.
- Block form as in §3.1.

Then R_n = ‖W₀ᵀg‖²/(σ²‖g‖²) → r̊, with r̊ ≥ ms̊(g − Gc̊)/ms̊(g) > 0 and fluctuation O_P(n^{−½}).
- An exact repeat gives r̊ ≥ ā²s²_{j*}/ms̊(g).
- Sums over U fixed uses are covered (Cor 6).

*Supports:* discharges the exponent part of `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` (in master) for Llama under the §5
premises. The following stay stated: the coefficient (r̊ ≠ 1, e.g. 2 for W₀ᵀW₀x), finite width, n ≫ Q, e1 ≤ 0 sources,
random environments, and sign/Lion/H_ε.

**3.11 Random environment** (RE_a L1/T3, RE_b E1/T/Thm RE; two independent provers, consistent).
- *Lemma E1* (PROVED). Let an m×n matrix with fixed m and iid N(0, I_m) rows be queried in program order, forward or
  transposed. Its standardised answers ξ_1..ξ_J are exactly iid N(0, I) at every n and independent of all other
  initial rows. Rᵀv equals an answer-determined part plus a fresh Gaussian. After step 1 a trained readout is a set of
  queries of R₀ plus Moments, since its summed index is the fixed token index.
- *Lemma T* (PROVED, exact). Given the answers A, the rows are w_i = w′_i + x_iᵀG_n⁻¹(n^{−½}A − P_n[xw′ᵀ]), with w′
  fresh. The conditioned program lies in T4a's class, with a constant c_n = n^{−½}A → 0 (Cor 3.4).
- *Theorem RE* (CONDITIONAL). Hypotheses:
  - [H0] Every O(1)-acting scalar is a readout answer or a Gaussian-linear gradient in one init tensor whose coefficient
    is computed without it. It enters through an RMSNorm over the fixed dimension, through Q_ε̃ at e1 = 0, or through a
    top-k / relu pattern of an analytic argument.
  - [H-J] J answers, with n ≫ J.
  - [H-T] For a.e. ξ (and δ), the frozen program 𝒜^ξ satisfies T4a Thm A, including (RS) on its own Grams.
  - [H-W] The walls are zero sets of non-constant analytic functions of ξ. Non-constancy is a per-batch check, since
    discrete token data have atoms (O5a).
  - [H-N] ε_norm = 0, or n ≪ n* at init.

  Then (ξ_n, √n(Θ_n − Θ̊(ξ_n))) ⇒ (ξ, N^ξ), where ξ ~ N(0, I) and N^ξ | ξ ~ N(μ(ξ), Σ(ξ)), with Σ(ξ) = Var IF of 𝒜^ξ.
  - μ(ξ) = ∂_cΘ̊·A is the tilt term of n^{−½}-scale answers. For O(1)-acting answers the shift is already in the centre.
  - Θ_n ⇒ Θ̊(ξ), a continuous mixture, and Θ_n − Θ̊(ξ_n) = O_P(n^{−½}) unconditionally.
  - There is no L^q rate for q ≥ m (constants ∝ |z|^{−q}; P(|z| < t) = t²/2 at m = 2). A wall within n^{−½} of ξ
    biases means at CLT size.
- *Adjudication.* RE_b assumes a uniformity H-U, and its H-E event. RE_a's route needs neither (COLD S4 agrees): Lemma E1
  gives an explicit conditional law for every ξ, so per-ξ convergence plus dominated convergence (as in T3 Prop 6.1)
  suffices. H-U remains needed only for misselection rates with explicit margin dependence.
- *Supports:* the proposed `RANDOM_LIMIT_ENVIRONMENT`, read as Θ(1) unconditionally and n^{−½} quenched. Exponents
  survive iff P(Θ̊(ξ) = 0) = 0. A `tp` run evaluates one ξ, so conformance has to be checked per draw or averaged.

## 4. Hand-checked counterexamples not shown in §3 (each re-checked by a second agent)

| Id | Statement | Numbers | File |
|---|---|---|---|
| CE-A | E = 2, k = 1, two tokens, ρ = ½: Θ_n ⇒ ½·Bern(2/3) | P(same) = ½ + arcsin(½)/π; mean ⅓, var 1/18 | O5a, ADV |
| CE-T1 | E = 8, k = 2: P(expert 1 selected) = 1/4 at every n | relative sd √3 | O5b, ADV |
| CE-B | sigmoid scores, E = 2: √n(Θ_n − ½) ⇒ max(Z₁, Z₂)/4 | mean 1/(4√π) = 0.141, skewed | O5a, O5b, COLD |
| CX1 | jump class: E D² = 2θ^a exactly | rms √2·ζ^{a/2}·n^{−a/4} | O7a |
| CX2 | a = 2, 2-d density: E D² = (3/8)ε² log(1/ε) | E cos⁴ = 3/8 | O7a, ADV |
| CX3 / CE1 | a = 1 (line): E D² = 2p(0)\|B\| | SiLU p₀ = 0.809 | O7a, O7b, R-T4 |
| B1-live | B_eff = 1, all factors live, deeper net: rms n^{−¼} | P(flip) ∝ ε\|ζ_d\|E\|ψ(h)\|p_b(0)/\|χ\| | ADV |
| E1 / E2 | FB: an atom gives Θ_n = 0 w.p. ½; E_νΘ̊ = 0 with Θ_n → ȳ ≠ 0 | explicit | O6, ADV |
| RE-toy | readout + norm + one SGD step: random one-step limit | gain 0.342 / 0.712 / 0 at a = (1,1), (½,1), (2,0) | RE_b |

## 5. Per-release-model table

Premises: [P1] ε exponent = trained-gradient exponent on every group; [P2] (RS) or RS_Λ on the limit Grams (§6.2);
[P3] n ≫ Q and n ≫ n_c; [P4] fixed K and B.

| Read | Dense Llama | DeepSeek-V4.1-Flash (AdamW arm) | Kimi K3 (`MOONLIGHT` replica) |
|---|---|---|---|
| Deterministic TP limit | yes, under [P1–P4] | **no** for ξ-dependent reads; yes for ξ-invariant reads | as V4.1 |
| Trained scalar sums, CLT at n^{−½} around Θ̊ | **licensed**: T4a A + §3.1 + §3.7 under [P1–P4] | **refuted** for ξ-dependent reads (CE-A, CE-T1); quenched n^{−½} around Θ̊(ξ) CONDITIONAL (§3.11) | as V4.1 |
| Trained matrix–vector sums | n^{−½} (T4b B; FB vectors CONDITIONAL on (T)) | quenched n^{−½} per ξ, CONDITIONAL | AdamW groups as V4.1; Muon hidden matrices: not analysed (needs (H-Mu)) |
| Damped / e1 = 0 sources | none (W_Q, W_K not damped) | router e1 = 0, random (§3.3; toy golden); mHC, `sink`, `Indexer.weights`: candidates | router and `wkv_a` are AdamW: same e1 reading; AttnRes and KDA gates: candidates |
| Pre-asymptotic AdamW (n ≲ n_c) | e(a, γ) with a = B_eff ≥ 3, so −½; −¼ only at B_eff = 1 | the same rule, per ξ | AdamW groups only |
| Top-k | none | scalar-level; [M] false; selection = π(ξ) a.s. | router only |
| Backward independence (exponent) | **discharged** under [P1–P4] (§3.10) | per ξ only, CONDITIONAL | per ξ only |

## 6. Engine decision procedures (all proposed, none implemented)

1. **`trainedCltClass` (D0).**
   - (C1) Gaussian or zero init, fixed rational ratios, with exchangeable blocks or certified per-block (RS).
   - (C2) ε̃ fixed on every group, or e1 ≥ ½ on fully damped groups. For 0 < e1 < ½, withhold the n^{−½} reading and
     state n^{−e1} (CONDITIONAL). For e1 ≤ 0, state `RANDOM_LIMIT_ENVIRONMENT`.
   - (C3′) Kinks only at scalar level, with a deterministic positive margin.
   - (C4′) RS_Λ via CERT.
   - (C5) Fixed K and B, n ≫ Q.
   - (C6, new) No fixed-fan-out output enters an O(1)-acting map: a norm over its fixed dimension, a top-k, or Q_ε at
     e1 ≤ 0.
2. **CERT / RSDecide** (O4a §4, O4b §7). Each MatMul input is EX (exact repeat in the base program), FR (a private
   fresh coordinate, by a triangular freshness test on the `tp` series) or UN (withhold). Soundness (PROVED given
   primitive predicates): never licenses a read where RS_Λ fails; a false UNKNOWN is allowed.
3. **`selectionClass`** (O5b §5): DET (license, §3.5); TIE_ND (mixture, §§3.6, 3.11); GROWING, RANDOM_LIMIT,
   TIE_DEGENERATE (withhold).
4. **Vector reading rule** under sign / Lion / H_ε, or pre-asymptotic Adam: e(a, γ) = −½ + ½·min(γ,½)·(2 − min(a,2)).
   - a = B_eff/(zero order), from spec Task 7(b)'s data ("batch Gram nonsingular, every χ_u nonzero").
   - The measured γ_eff = log(rms g/ε)/log n.
   - Crossovers: n_c = (rms g/ε)², and n* = n₀/(3ε_norm) at init.

## 7. Lean-formalisable statements

"Proposed" means the statement verifies a computation that is not yet in the engine. By CLAUDE.md it counts as a
separate model until that computation exists.

| # | Statement | Engine computation verified |
|---|---|---|
| L1 | small ball → rate: μ{W > s} ≤ Cs^{−a} ⇒ ∫min(1, ε²W²) ≤ ε² + Cε^aJ_a(ε) (layer cake) | proposed rule §6.4 |
| L2 | modulus: \|F(ρ+u) − F(ρ)\| ≤ max(2M, 2L)·min(1, \|u\|/\|ρ\|) | proposed rule §6.4 (input to L1) |
| L3 | Adam scaling: Q_τ(g) = Q₁(g/τ) | proposed rule §6.4 (γ dependence); check overlap with `Calculus.adam_damping` |
| L4 | jump rate: P(sign(x+θ) ≠ sign x) = θ^a/2 | lower bound of §6.4 |
| L5 | chain recursion (Thm N on real sequences) | proposed nested reading (§3.9) |
| L6 | cell lemma: ‖θ − θ̊‖_∞ < m/2 ⇒ topk θ = topk θ̊ | non-tie case of `tp/select.py:topk_mask`; extends the existing `Proofs/RouteFlips/TwoScale.lean` (do not duplicate) |
| L7 | partition Θ = Σ_π 1{sel = π}Θ^π | proposed `selectionClass` |
| L8 | Gaussian gap bound P(gap ≤ ε) ≤ C(N,2)ε/(σ√π) | **closes the existing "NOT proved" gap in `Generated/RouteFlips.lean:158`** (`ROUTE_MARGIN` exponent) |
| L9 | an exchangeable iid-row ranking gives a uniform pattern | `held_selection` false at init |
| L10 | Lemma L (Fubini, reverse Fatou) | proposed FB clause of `TRAINED_CLT` |
| L11 | Lemma E1 / Lemma T (Gaussian conditioning, exact tilt) | proposed `RANDOM_LIMIT_ENVIRONMENT`; extends `GenX.resampleGen_law`, which covers answer-driven inputs only |
| L12 | rmsnorm scale invariance; angle uniform at m = 2 | proposed `RANDOM_LIMIT_ENVIRONMENT` |
| L13 | rescaled Lemma R algebra | proposed RSDecide |
| L14 | `gram_pos_of_fresh` | proposed RSDecide (soundness core) |
| L15 | block-reduction index bookkeeping | `HEAD_AVERAGED_SCORES` layout feeding (C1) |

Moderate: stable convergence of kernel mixtures. Not clean: T4a Thm A itself, Lemma N, (T), and the analyticity in [H-W].

## 8. Open problems

1. **Lemma N.** A pointwise O(n⁻¹) remainder in a MatMul query should change every scalar's law by only o(n^{−½}). This
   would give the CLT for AdamW-damped tensors (alternatively O4b's (TL)/(PB)).
2. **(WS).** Weighted stability of SwiGLU and attention under damped deformation. This would make O4b's route and §3.3
   unconditional for the release models.
3. **Necessity.** Is any nonsingularity condition necessary when the innovation has no limit direction (O4a D4)?
4. **[H-T] across ξ.** Nonsingular Grams of 𝒜^ξ for a.e. ξ at k ≥ 2, where the selected-token Grams depend on the cell.
   Also: per-block (RS) for V4.1's rotary channels.
5. **The environment beyond answers.** An O(1)-acting scalar that is a nonlinear CLT-scale sum (RE-1), and a wall within
   n^{−½} of ξ at k ≥ 1 (RE-2).
6. **(FL) pair-level nesting** (T4a Conj G / T4b (X*)). Also: whether a trajectory realises CE-N.
7. **H5 at depth 2.** ψ′(h + y) should have a bounded density near its zero set, so that a = B_eff persists.
8. **Q → ∞.** All results hold at fixed Q = B·T·K with n ≫ Q, while the release has Q > n. P60c shows that Q ≳ n can
   break the gain. This is the largest gap between this theory and the release runs.
9. **Fixed ε_norm at init.** For n ≫ n*, a normalised readout is a zero-limit smooth map, which gives a different limit
   program, not analysed here.
10. **Engine data.** Per-group ε exponents from a cloud derivation of the three models decide [P1] for Llama and the e1
    of every candidate source in §2.
11. **Muon on K3 hidden matrices.** Vector rates under the polar map (H-Mu); §3.8 does not apply.
