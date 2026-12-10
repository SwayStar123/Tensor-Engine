# Many tokens per step (Q ≫ n): RESULT

**Question.** Every TP theorem behind the engine's width rules takes n → ∞ at fixed Q = B·T. The release trains at
Q = 262144 with n ∈ [256, 2048]. Find the framework for (n, Q) → ∞ jointly and decide what it says about the coefficients.

**Sources** (this folder):
- Literature: LA `lit_A.md`, LB `lit_B.md`.
- Engine facts: EM `engine_map.md`, DP `demo_protocol.md`, QX `q_axis.md`.
- Proofs: PA `prover_A.md` and PB `prover_B.md` (independent).
- Attack and review: ADV `adversary.md`; REF `referee_proofs.md`, whose 15 must-fix items are folded in; COLD
  `referee_cold.md`, cold referee of the draft, whose must-fix items are folded in.

Nothing was run.

**Labels.**
- PROVED: complete argument in the cited file, re-derived by REF.
- SKETCH: an argument with a named gap.
- CONDITIONAL: holds given a named hypothesis.
- CONJECTURE.
- QUOTED.

## 0. Verdict

1. **Inside the TP input model, Q is the wrong variable.** F2 = data from a fixed law, entering through width-n maps, so
   every limit kernel is an n-free function on data space. The joint limit is then governed by one n-free number per
   read: its **population pairing c_pop**, the coherence of the update with the tested input once the batch average
   becomes an expectation over the data.
   - SGD: c_pop(x) = Λ_pop(x) = E_ν[g(ξ)K(ξ, x)].
   - Sign / Adam step 1: c_pop(x) = Corr_j(sign μ_ij, h_j(x)), with μ = E_ν[g hᵀ].
   - Outside F2, Q is the variable (CE-1): token laws with V_eff ≳ n, and rare tokens (Λ ∝ token frequency), which are
     CLT-class at every release width.
2. **Exponents survive, asymptotically in n.** If c_pop ≠ 0 with an n-free law, every class-T read (§3) keeps its
   fixed-Q TP width exponent along every path Q(n) → ∞, including Q ≫ n. Q then moves only constants.
   - PROVED at step 1 for reads whose coordinates are iid given their inputs: the first layer, lookup reads, and the
     per-token backward at step 0.
   - CONDITIONAL on [IH]: hidden layers after any update, and every step ≥ 2.
   - Adam is covered at step 1 only. Its EMA clocks and k growing (the release has k = 512) are not.
3. **What Q actually does: the crossover is in P_eff(∞)/n, not Q/n.**
   - Q enters through P_eff(Q), which falls toward P_eff(∞) = 1/Corr² (lookup reads: 107/68/51/42 at 1/16/64/256
     sequences). The crossover is the sign law A² = n(1 + (2/π)(n−1)/P_eff).
   - Lookup reads: P_eff ≈ 42, meeting fan ≈ 65, below every release width.
   - Deeper matrices: 700–3,900 measured at one batch size, meeting fans 1,099–6,125, inside or above [256, 2048].
   - So the release window can be pre-asymptotic for deeper sign reads. The engine already reports this
     (`finite_width`: undetermined); it is not a Q effect.
4. **Obstruction (exact).** If c_pop = 0, or c_pop = O(1/n) under an input law that scales with n, the exponent depends
   on the path. CE-1: a hidden SGD layer's maximal-update lr exponent is 0 at fixed Q and +1 along Q ≳ n.
5. **No new axis.** Q's three channels already exist in the engine:
   - batch noise through `sde`;
   - P_eff(Q) in `finite_width`;
   - the rank min(Q, fans) in `calculus.read_rank`.
   Needed: two premises reworded, one decided structural check, and spec v3's "n ≫ Q" replaced by (C5′) (§5).
6. **Protocol.** Keep Q fixed. Fixed Q/n makes the batch-noise ratio drift like n^{−½}. The demo's Q/n ∈ [128, 1024]
   never crosses 1, and that is harmless. The effects in the window are the P_eff(∞)/n crossover (item 3) and the Adam
   random walk c√(k/n) at k = 512. Neither is a Q effect.

## 1. Literature

Quotes come from `docs/papers` notes or from ≤125-char web fragments taken from LA/LB; re-check the fragments against
TeX before reuse.

| Source | Joint limit | Quote | Bearing |
|---|---|---|---|
| TP2 note `tp2.md` item 8 | n only | "**Fixed quantities:** depth, sequence length $T$, batch size $B$, input dimension $d$ are fixed as $n\to\infty$" | the gap |
| TP4 [TP4:436-440] | n only | "our results only concern training time independent of width" | t(n) "straightforward", not done |
| TP4b note `tp4b.md`:26 (repo note, not TeX) | n only | "Depth L, training time t, and batch size are fixed constants" | Adam at fixed Q |
| DMFT [D:495] (2205.09653) | N, P fixed | "Our theory holds in the $T,P = \mathcal{O}_N(1)$ and may break down" | the gap |
| Bordelon–Pehlevan 2304.03408 | N, P | "has an additional variance on the order of $O(P/N)$" | loss variance at P ~ N, not exponents |
| Atanasov et al. 2212.12147 | N, P | "More feature learning (small alpha) delays the transition to the variance limited regime." | onset (constants) |
| Vyas et al. 2305.18411 | N, online data | "widths as narrow as 128 are essentially consistent with infinite width-behavior"; "with the training time held fixed" | the online-data n-limit is the early reference; k caveat |
| Bordelon–Atanasov–Pehlevan 2402.01092 | N, P, t | "there is no longer a data bottleneck regime" (online SGD) | population program |
| Mei–Misiakiewicz–Montanari 1902.06015 | N, population data | "each data point is visited once"; minimum neurons "is independent of the dimension" | data-first limit, bound free of sample count; 2-layer SGD |
| Nguyen–Pham 2001.11443 | N, online data | "we draw independently a data sample"; "dimension-free quantitative bounds" | multilayer population mean field; SGD only |
| Sakai–Imaizumi (`shallow_horizons.md`) | n, T | "We prove fast learning-rate transfer as $n,T\to\infty$ whenever $T=o(\sqrt{n})$." | only rigorous joint-axis transfer; duration, not Q |
| Lingle 2404.05728 (`mup_lr_empirical.md`) | n up to 8192, 2¹⁸–2²¹ tokens/step | "the $4\times$ larger batch size admits transfer of the learning rate via $\mu$P"; "a slight drift in the optimum $\alpha$" | empirical support at the release Q |
| Zhang et al. 2410.21676 (`critical_batch.md`) | n, B | "we would expect that the critical batch size won't scale with model width beyond a point" | CBS width-invariance expected; no rate |
| Complete(d)P (`complete_d_p.md`) | B, D | "We expect this transfer to break at larger batch-sizes" | SDE side, separable from width (assumed) |
| Ba et al. 2205.01445 | n, d, N proportional | "jointly tend to infinity"; gradient "approximated in operator norm by a rank-1 matrix" | spike = LLN, bulk = CLT; ratios move constants |
| Dandi et al. 2305.18270 | batch ~ d^ℓ | "Surpassing the single direction approximation with a single step requires a larger batch size" | batch decides which higher-order signal is visible |
| Arnaboldi et al. 2406.02157 | batch ≤ d^{ℓ/2} | "minimizes the training time without changing the total sample complexity" | lr exponent in batch; 2-layer |
| Koltchinskii–Lounici 1405.2468 (PA:63) | samples vs r(Σ) | "\asymp \|\Sigma\|\biggl(\sqrt{\frac{{\bf r}(\Sigma)}{n}}\bigvee \frac{{\bf r}(\Sigma)}{n}\biggr)" | effective rank, not dimension, sets the spectral error |

Paquette et al. (2205.07069, 2405.15074) are omitted: no quote was retrieved (LA 7a/7b). In linear models, n/d enters
only the noise factor.

**Synthesis (LA, LB).** No source covers multi-layer feature-learning μP with Adam at joint (n, Q). Where samples or
batch enter, they enter as constants or crossovers: P/N, √N onsets, T = o(√n), BBP thresholds. Exponent changes in the
batch size occur only for null or higher-order signals (Dandi, Arnaboldi). That is the c_pop = 0 case.

## 2. Verdicts on 2(a)–(c)

**(a) Update sizes, alignment and coherence at Q ≥ n** (PA T1–T6, PB Thms 1–6, corrected by REF Part 1).

| Read | SGD | Adam / sign (step 1) |
|---|---|---|
| Update entry size | Unchanged if c_pop ≠ 0. When the population update has stable rank ~ n (c_pop = O(1/n)), −1 → −3/2 (CE-4) | Unchanged: entries are ±η at every Q. With ε > 0 the constant moves with \|μ\|/τ |
| ΔW x on an in-batch input | Own term is relative 1/Q, so in-batch = fresh at Q ≫ n. LLN iff c_pop ≠ 0 | Own-term advantage Q^{−½}. LLN iff n ≫ (π/2)P_eff(∞) |
| ΔW x on a fresh input | LLN iff Λ_pop(x) ≠ 0 and n-free. Otherwise path-dependent (CE-1, CE1) | LLN iff Corr(μ_i·, h(x)) ≠ 0. **Not** "iff P(μ = 0) = 0": PB Thm 5 is wrong there (REF) |
| W0ᵀg, ρ < 1 | Every g, Q, k: band [(1−√ρ)², (1+√ρ)²] (PROVED, Davidson–Szarek; init matrix only) | same |
| W0ᵀg, ρ ≥ 1, step 0 | [1−ε, 1+ρ+ε] per token for all Q tokens at once. Needs W0 used once and a token-separable downstream (PB Thm 2) | same |
| W0ᵀg, ρ ≥ 1, trained | Upper bound always. The lower bound stays a premise (P60c). Natural runs: [0.58, 3.6] | same |
| Gram rank min(Q, n) | Frobenius and averaged reads are Q-uniform when c_pop ≠ 0. The op norm is set by the population stable rank, not min(Q, n) | Polar (Muon): the fresh-input effect goes √(Q/n) → 1 at Q ≥ n. Encoded by `read_rank` (R = use count, then a min with fans) |
| Per-entry SNR | n/a | √(Q/B_noise). The transition sits at Q ~ B_noise, not at a power of n (ADV, QX). B_noise n-free: ASSUMED, not verified (ADV) |

Answer: when c_pop ≠ 0, per-step sizes and alignment classes do not change at Q ≥ n. Rank saturation and noise
averaging change only reads the engine does not use for coefficients (op norm, stable rank, inverse, bulk), except
polar updates, whose rank the engine already reads.

**(b) Constants or exponents?** Constants, asymptotically, under c_pop ≠ 0. The correction ratios are
(log Q/n)^½, r_∞/n, P_eff(∞)/n, the sampling ratio sd_ν(gK)/(Λ_pop√Q), V_eff/n and k/n.
- r_∞ and P_eff(∞) are n-free in F2. B_noise being n-free is ASSUMED.
- Exponents change only if c_pop = 0 or c_pop = O(1/n) (CE-1, CE1, CE-4), or for type-B reads (CE-2).
- A crossover whose n-free scale lies inside [256, 2048] still changes the window's local slope (§0.3, §0.6). Tuning at
  d256 does not remove that.

**(c) Q fixed or Q/n fixed; the demos** (DP, PB §6, PA §6).
- **What the demos do.** Q = 262144 is held fixed (B 256, T 1024, 512 steps, D = 2²⁷ at every width). Q/n goes from
  1024 to 128 and never crosses 1. T/n crosses 1 at d1024, k/n at d512, and D/params at n ≈ 949.
- **Fixed Q is right.**
  - P_eff(Q) for lookup reads changes by under ~20% beyond 64 sequences, so fixed Q and fixed Q/n see nearly the same
    P_eff/n.
  - Fixed Q keeps the noise ratio width-free. Fixed Q/n confounds the transfer with noise-dependent hyperparameters (lr,
    ε, critical batch).
- **The plateau check** (`predictions.plateau`) uses the hard use count P_eff = Q (meeting fan 411,774). That is the
  c_pop = 0 worst case, not the population value. No protocol change is required (§5.6).

## 3. Theorem

**Setting.**
- A TP-class program; the data law ν is fixed as n → ∞ (F2).
- A mean-reduced loss over Q fresh iid tokens per step.
- Gaussian init; SGD, or sign/Adam at step 1.
- k fixed, and log Q = o(n).

**Class-T reads:**
- token averages;
- coordinate sums with Lipschitz summands;
- top-r spectral data with r n-free.

**Excluded reads:**
- bulk, inverse or rank reads of the Q × Q Gram (CE-2);
- lower bounds on W0ᵀg at ρ ≥ 1 after training (P60c);
- summed backward products Σ_q c_q W0ᵀg_q;
- reads with token mixing downstream of the read matrix (attention over T = 1024 ≥ n): not covered (PB G6).

**Hypotheses.**

| Tag | Statement | Engine |
|---|---|---|
| [H-F2] | Fixed data law and TP-class (pseudo-Lipschitz) primitives | structural from the graph, plus declared data |
| [H-T] | The read is class T: no spectral, inverse, sort or rank op over the token axis, and no batch-coupled loss | decidable by a token-axis taint pass |
| [H-c] | c_pop(x) ≠ 0 with an n-free law for the mass-weighted tested input, and c_pop ≫ (log Q/n)^½ | a structural zero is decidable (§5.3); nonzero is a premise |
| [H-sep] | Step-0 backward: W0 used once and a token-separable downstream | structural; fails upstream of attention |
| [IH] | Coordinates stay iid given n-free data-indexed fields, uniformly in Q (PA G2 = PB G2) | unproved |

**Theorem.** Under [H-F2], [H-T] and [H-c], along every path Q(n) → ∞:

  read_{n,Q(n)} = read_pop · (1 + O(ε_{n,Q}/c_pop)),  with ε_{n,Q} = (log Q/n)^½ + r_∞/n + Q^{−½}·sd_ν(gK).

So the width exponent equals the fixed-Q TP exponent (Moore–Osgood, PB Thm 0, applied to the read normalised by
|read_{∞,Q}|, with inf_Q |read_{∞,Q}| > 0).

Proof status:
- PROVED at step 1 for reads of a layer whose coordinates are iid given its inputs: PB Thm 1 (Bernstein with a union
  bound over Q ≤ e^{cn}), PB Thms 2–3 and PA T2. Coordinate sums beyond row-separable summands are SKETCH (PB Thm 4).
- SKETCH: top-r spectral reads. PA T3 needs a non-degenerate top value for its Weyl step, and its error is
  O(n^{−½}) + r/n for a spike-dominated K (REF).
- CONDITIONAL on [IH]: hidden layers after any update, and steps ≥ 2.

**Sign read at step 1.** Exactly A² = n(1 + (2/π)(n−1)/P_eff(Q)).
- P_eff(Q) → P_eff(∞) = (2/π)/c_sign² = 1/Corr(μ, h(x))² for a Gaussian pair. The engine's expectation-of-ratio differs
  from the ratio of expectations by 18% (41.6 against 35.1).
- In the one-row model 1/P_eff(Q) = (Λ + g/Q)²/(V_μ + τ²/Q).
- The TP slope holds iff n ≫ (π/2)P_eff(∞).

**Obstruction (PROVED, exact).** If c_pop = 0, P_eff(Q) grows at least linearly in Q, and the SGD in-batch response hits
the 1/n floor of CE-1. The exponent then changes along Q(n) ≫ n. No theorem holds without [H-c].

**Status.**
- Fixed V: uniformity in Q follows from compactness and equicontinuity of the limit recursion (REF).
- V(n) ≫ n, as in the release vocabulary: this needs the master-theorem constant C(V, k) (PA G1). At step 1 PB Thm 1
  covers any V, and the sign collision law is exact for any V and n.
- Not covered:
  - k growing (Gronwall e^{Ck}; the Adam walk; Sakai–Imaizumi's T = o(√n) is the template);
  - attention with T ~ n (PB G6);
  - Adam's EMA clocks at Q ≥ n (PB G3).

## 4. Counterexamples (hand-checked by REF)

| Id | Statement | Numbers | Class |
|---|---|---|---|
| CE-1 (PA) | Linear autoencoder, inputs uniform on S^{n−1}(√n): in-batch (1/n)E\|Δh_p\|² = η̂²c²[1/Q² + 3(Q−1)/(nQ²) + (Q−1)(Q−2)/(n²Q²)]. The lr exponent is 0 at fixed Q and +1 along Q ≳ n | Q = 1 → 1; Q = 2, n = 4 → 0.4375; fresh input: 1/(nQ) + (Q−1)/(n²Q) | Outside F2; the exact negation of [H-c]. Real for flat V ≫ n token laws (Zipf-1 has V_eff = 79 ≪ n) |
| CE1 (PB) | Linear loss with fair ±1 labels independent of x: update rms ηQ^{−½}, against Θ(η) at fixed Q. With label bias m the crossover is at Q ~ m^{−2} | Q = 100 → 0.1η | c_pop = 0 (every stationary point) |
| CE-2 (PB) | An inverse or spectral read of K_Q at γ = Q/n: Marchenko–Pastur edges (1 ± √γ)², hard edge at γ = 1, rank n < Q beyond | γ = ¼ → [0.25, 2.25] | Type-B read; the engine derives none from mean-reduced losses |
| CE-3 (P60c, QUOTED) | "no dimension-free lower bound on the backward gain holds once the transcript can recover W0" | gain d^{−2} at k = d | Adaptive, batch-coupled loss; violates [H-T] |
| CE-4 (PA, REF) | Frobenius entry exponent −1 → −3/2 when the population update has stable rank ~ n | crossover Q ~ B_noise ~ n | c_pop = O(1/n) |
| ADV §A | Noise-gradient operator norm 2/√(nQ) and stable rank n/4 at Q ≫ n | 2.44e−4 at n = 256 | Real, but not a coefficient read |
| ADV §B | Polar update: fresh-input effect √(Q/n) → 1 at Q ≥ n | coherent share √(n/Q) = 0.031–0.088 | Real; already encoded by `read_rank` |

The adversary tried 10 routes on the dense Llama release (ADV §L). None broke an exponent the engine derives.

## 5. What the engine should do

1. **No Q axis.** `AXIS_SYMBOLS` stays as it is. Joint (n, Q) monomials would only appear if c_pop ∝ n^a with a ≠ 0,
   which F2 excludes. QX §4(B) is the design to use if a counterexample inside F2 appears.
2. **Reword `UPDATE_INPUT_ALIGNMENT`** (assumptions.py:1482). This is the premise SGD's `ALIGNED` default rests on. Keep
   the first sentence; replace the rest with:
   > "... its action sums over fan-in like a law of large numbers (gain fan_in, claims.ALIGNED_UPDATE_ACTION). This
   > needs the update's population pairing with the tested input (its average over the data law, which the batch average
   > approaches as tokens per step grow) to be nonzero with a width-free law; the batch's own inputs stand in for it only
   > while tokens per step are below ~fan_in. It fails if the tested input is unrelated to the update's input side (then
   > fan_in/2, CLT, at fixed tokens per step; undetermined along growing tokens per step), and the maximal-update
   > coefficients read from it overstate the update's effect."
3. **Decided structural check, new, in the verified core.**
   - Placement: a `formal/TensorEngine/Core/` module with soundness proofs. It is sound when it never certifies a read
     wrongly; each decision gets its own planted fault (`tests/plants/`).
   - (i) Token-axis taint, an input from the graph. No spectral, inverse, sort or rank op over the token axis and no
     batch-coupled loss gives [H-T]; otherwise the read stays on its current premises.
   - (ii) Structural zero of c_pop, inputs from the graph and init. Exchangeable or identical rows with equal init (tied
     rows, a zero init with zero broadcast mean) are reported **undetermined along tokens per step ≳ fan_in**: never
     ALIGNED, and not CLT either. Data facts such as an unseen row stay out of the check.
   - (iii) Token mixing downstream of the read matrix, an input from the graph. Step-0 backward reads stay on
     `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` / `SUMMED_BACKWARD_NONCANCELLATION`.
4. **`PRODUCT_SCALE_COEFFICIENT`.** Its "Q" counts causal-product queries, not tokens. Add one clause, and leave the
   ρ ≥ 1 trained lower bound stated (it is a revealing read, P60c):
   > "At step 0, where W0 is used once and no op downstream of it mixes tokens, each token's W0^T g stays within
   > [1−ε, 1+ρ+ε] of its CLT size for every token of any batch (many_tokens_limit PB Thm 2); tokens per step do not count
   > as queries there. Per token only: the summed vector and trained steps stay under the premises below."

   The rule change and its test belong to an implementation task.
5. **Finite width.** A derived P_eff(∞) would locate each sign read's step-one crossover at (π/2)P_eff(∞) − 1. It does
   not by itself derive the drift of the loss-optimal lr: the PROTOCOL notes that a toy on its plateau drifts −0.27 and
   −0.17 octaves per doubling. Today's theory kernels also read 1.1–1.7× high on deeper blocks (findings 2026-11-23).
   This stays an open item; the measured 700–3,900 are validation, never an input.
6. **Demo protocol.** No change to the registered plan. As optional validation: P_eff per matrix at two batch sizes and
   two widths (cheap, CPU), to test saturation in Q for deeper reads. If P_eff still grows with Q there, those reads
   are on the c_pop = 0 side and the plateau check's Q is the right count. DP's Q-ladder arm (~$90) is low value.

## 6. What this unblocks

- **Trained CLT** (`trained_clt_release` §2 and §8.8; its referee §6).
  - Replace "n ≫ Q" ([P3], (C5)) by **(C5′)**: [H-T] and [H-c] with k fixed and Q free, for class-T reads. This is
    PROVED at step 1 for iid-coordinate reads and CONDITIONAL on [IH] for dense Llama's hidden and trained reads.
  - The CLT scale stays n^{−½}, with a constant uniform in Q (PB Thm 1, PA T2).
  - Lemma E1 (J ≤ n) is **not** rescued. CONJECTURE: past J ≈ n the random environment becomes a data-indexed Gaussian
    process ξ(·) with n-free covariance K ⊗ I_m. On that view, revealing at J ≥ n is the finite-n rank-n artefact of a
    class-B read, and class-T reads converge to the GP-environment mixture. Route: PA T2 plus Lemma T's conditioning,
    restricted to class-T functionals.
- **Compute-not-prove** (its §0 "identification gap").
  - For class-T reads with c_pop ≠ 0, the finite-width object at Q ≫ n is the **population (M → ∞)** program, not the
    fixed-M limit, with the errors of §3.
  - So its "class / population reduction" is the right target. It is also cheaper: class sums become expectations.
  - Status: PROVED at step 1 for iid-coordinate reads, CONDITIONAL on [IH] beyond.
- **Spec v3 §C "Q ≫ n (top)"** splits into three parts:
  - (C5′) becomes the D0 condition;
  - the structural-zero check (§5.3) becomes a decided input;
  - the ρ ≥ 1 revealing premise stays as stated.

  The router ε sized at its init CLT gradient sits at a structural zero at init: tied rows give c_pop = 0 until the
  ties break. The check therefore reports it undetermined, not via n ≫ Q. Its trained value is open.
- **Still open:** the items in §3 Status, plus P_eff(∞) for deeper reads (§5.5).
