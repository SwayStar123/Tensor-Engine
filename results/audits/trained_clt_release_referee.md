# Referee: trained CLT for the release models (`results/research/trained_clt_release/`)

Read: RESULT, PLAN, all worker files, ADV, COLD; givens on origin/pro-answers (P452, `audits/P452_referee_T4.md`, spec v2).
Code: origin/master @ 15411d06e4 via `git show`; nothing executed. Re-derived by hand: O4 toy rows, CE-A1, CE-B, the O7
layer cake, the Adam upper bound, Lemma T, the DCT step.

## Verdicts

| # | Claim | Verdict |
|---|---|---|
| 1 | V4.1 / K3 have no deterministic TP limit for ξ-dependent reads | **CONFIRMED** (precisions on (a) and (c) below). It does **not** threaten exponent transfer |
| 1′ | Conformance gates would or did catch it | They neither did nor could, and they do not need to (below) |
| 2 | Dense Llama: W_Q / W_K are not damped | **CONFIRMED.** The wrong statement is spec v2's, not the T4 referee's |
| 3 | Theorem RE (quenched CLT at n^−½) | Lemma E1 **CONFIRMED** with precisions; Lemma T **CONFIRMED** for forward constraints, **GAP** for transposed ones; DCT without uniformity **CONFIRMED** for laws and O_P only. Correctly labelled CONDITIONAL |
| 4 | O4: e1 dichotomy, CE-A1 (3 vs 2), CE-B, (RS) not necessary | Toy, CE-A1 and CE-B **CONFIRMED**; general dichotomy CONDITIONAL as labelled; "(RS) not necessary" **CONFIRMED** but of little consequence |
| 5 | O7: vector exponent −min(a,2)/4; Adam formula in γ | Upper bounds **CONFIRMED**. Applying "a = B_eff ≥ 3, so −½" to the release is a **GAP** |
| 6 | Fixed Q with n ≫ Q, against the release's Q ≥ 8192 > n | **GAP**, serious for CLT-scale reads and for Theorem RE, moderate for exponents. The engine already states it where it reads CLT sizes |

## 1. The random environment in V4.1 / K3

**Fixed dims on the release width axis** (width {256, …, 2048}, experts held at 8, `sweep.py:78` head_dim 64, index_dim
32, index_heads 4). Growing: d, heads = d/64, latents and ff d/2, `GroupedOutput` rank d/4. Fixed: the single shared K = V
head (`deepseek.py:214`), `wkv_c`, `wkv_global` (:373), the indexer's q/k and `weights = Linear(d, 4)`, the router
`Linear(d, 8)`, mHC `fn = Linear(4d, 24)` / Collapse. K3 (`kimi.py:39-40,90,98`): HEAD_DIM = KV_RANK = 16, one shared
`wkv_a → kv_norm` latent read by every head. Llama has none of these.

**Source (a): CONFIRMED, with a precision.**
- The engine inits `wkv` at σ = n⁻¹ (`propagation_preregistered.json`, deepseek_v41/adam): the pre-norm is n^−½ζ and
  `kv_norm` returns √m ζ/|ζ|. All heads read this one direction set, so the Gram ⟨kv_t, kv_s⟩ (O(1) random at m = 64)
  survives the head average.
- Precision: only for n ≪ n* = n₀/(3ε_norm). At fixed ε_norm the n → ∞ limit differs (output → 0 deterministically); the
  engine already refuses this branch (`require_branch`, `todo.md` "Release gate 1a.1"). The n⁻¹ gauge creates the
  crossover; whether a Θ(1) pre-norm gauge is the derived choice is not settled.
- RESULT's bf16 n* ≈ 2.2·10⁴ puts the eps share at ~9 % at width 2048 vs 1 % at 256 (a 4 % rms drift), if RMSNorm runs
  in bf16 under autocast (unchecked).

**Source (b): CONFIRMED, and intrinsic to the model.**
- Router rows are iid and the `balance` buffers are zeros nothing writes, so the per-token top-k is uniform over C(8,2)
  at every n and init scale; CE-T1 (1/4, relative sd √3) and CE-A (½·Bern(2/3)) are right. This holds for any fixed-E MoE
  with exchangeable experts, not an engine artefact, and the engine already models it:
  `TWO_SCALE_SELECTION` (lexicographic top-k with a fresh readout), `ROUTE_MARGIN` β = 1 ("Gaussian scores at init"),
  `tp/select.py` (logits separated by their r^−½ term).
- The indexer's `weights` (σ = n^−½: an O(1) random output) and its normalised q/k make the key top-k a second such source.

**Source (c): mechanism CONFIRMED; the golden dependence is narrower than RESULT says.**
- `moe.txt:303`: router ε at n^−½ against a trained gradient of n⁰ (e1 = 0); the O4b toy is exact (step 1 = −η h(ζ)). The
  step is Θ(1) and random for **every** e1 ≤ 0 (any ε at or below the CLT gradient, e.g. sign regime ±η√(2/π)). The uncommitted release ε decides only e1 = 0 versus e1 < 0, not whether
  the first step is random. Only ε far above the CLT scale avoids it, which `EPS_DAMPED_ONSET` never picks.

**Does it threaten width transfer of the coefficients? No mechanism found.**
- The init environment's law is exactly n-independent (Lemma E1); at trained steps in law, given Theorem RE. An exponent
  read is quenched, attained whenever P(Θ̊(ξ) = 0) = 0; base constants tuned on E_seed[loss] transfer with the mixture law.
- Nothing in master reads a ξ-dependent coefficient *value* as deterministic in a way that sets an exponent:
  `PRODUCT_SCALE_COEFFICIENT` states "coefficient 1" as assumed; the router ε read at init is the exact Gaussian CLT size;
  `ROUTE_MARGIN` and `BOUNDARY_AVOIDANCE` are stated; `EPS_BELOW_TRAINED_GRADIENT` already says the router's base ε does
  not transfer.
- Wording over-claim: `HEAD_AVERAGED_SCORES` says head averages "converge", citing P43 on frozen tokens of Gram C. With a
  shared normalised K = V head (V4.1) or KV latent (K3) they converge only given ξ, to a random limit.
- Not in master but would be unsound: D0 / `TRAINED_CLT` licensing a ξ-dependent V4.1/K3 read (spec v2 already fails them
  via top-k (C3)). `tp/` evaluates one ξ per run: exponent comparisons stand, value comparisons need per-draw readings.

**Gates (R9, `tests/test_conformance_*`).** `validate` puts a Student-t band on per-seed slopes (`validate.py:2134-2167`).
A width-independent ξ spread inflates their variance without biasing the mean, so the gate cannot fire on it, and should
not. It did not: DeepSeek and K3 fail `test_conformance_coverage_replica.py` for listed coverage reasons (R9, O21, O31).
Hypothesis worth one check: the 55 920-seed DeepSeek pilot is set by "Engine keymask_1" (`findings.md:118`), the indexer
top-k, a ξ source; if its per-seed spread does not decay with width, the environment is the cause.

## 2. Llama W_Q / W_K: CONFIRMED

- `llama.py:22-50,130`: head_dim = 64 fixed, heads = width/64, kv_heads = heads/4, `qk_norm=True`, SDPA scale 1/8: a score
  is 8 cos θ, sd ≈ 1. The W_Q gradient contracts over 64 fixed channels like W_V's: no zero-limit source. H_unif is false
  (`rms_norm` makes the score init-scale-free; only a zero W_Q init would make it uniform). The engine agrees
  (`transformer_heads_qk_glu.txt`: W_q σ = n^−½, `forward scores0: 1`, ε(W_q) = ε(W_v) = n⁻¹).
- Per-head q is structurally source (a), but iid over n/64 heads, so the §3.1 block-row reduction makes it a row-wise
  instruction on super-rows (I checked the 64² block bookkeeping). The limit is deterministic.
- The T4 referee gave "W_Q/W_K under H_unif" only as a conditional example. The error is spec v2 "Release models" (line
  173): "AdamW fails D0 (ii) in all three (W_Q/W_K under H_unif …)", wrong for Llama and for the per-head queries of
  V4.1 and K3. Llama's remaining premises are [P1]–[P4]; [P1] is not given, since the qk Adam golden states
  `eps below the trained gradient` on some group.

## 3. Theorem RE

- **Lemma E1** is exact, with three precisions.
  - (i) The iid N(0, I) objects are the standardised innovations (I − P_V)ξ_k / |Π^⊥x_k|, not the raw answers.
  - (ii) After transposed queries R^T v only the V^⊥ part is fresh (RE_a L1). RESULT's "forward or transposed … exactly
    iid N(0, I)" holds only after padding with auxiliary Gaussians.
  - (iii) It needs linearly independent queries, J ≤ n. With J ≥ n tokens the m × n readout is fully revealed and later
    answers are deterministic. This bites at the release (§6).
- **Lemma T.** w_i = w′_i + x_iᵀG_n⁻¹(n^−½A − P_n[xw′ᵀ]) satisfies n^−½Σx_iw_iᵀ = A identically: the exact Gaussian
  conditional law for adaptive forward queries. It adds one fresh vector w′, one zero-limit Moment and c_n, so it stays
  inside T4a's class, given G_n invertible with a nonsingular limit. GAP: it omits the R^T v constraints (needs RE_a L1's
  V-projection).
- **DCT.** For bounded f, g the integrand is bounded and per-ξ convergence holds for a.e. ξ. The conditional law is
  explicit for every ξ because ξ ⊥ (R′, fresh vectors) exactly. So stable convergence and O_P(n^−½) need no uniformity;
  RE_b's H-U is needed only for moments, Berry–Esseen bounds and misselection rates, as RESULT says.
- **Open:** [H0], [H-T] and [H-W] are hypotheses, not checks. Q_ε(g) = g/(|g| + ε) is not analytic at 0, so [H-W] must
  read "piecewise analytic" (RE_a E4). The theorem is in law, not in mean: a wall within n^−½ of ξ costs CLT-size bias in
  means (COLD S4).

## 4. O4

- **Toy** (θ′ = θ − η n⁻¹Σc_iQ(g_i), g_i = n^−3/2 ζc_i): γ = 0: θ(1 − η/ε̃) + O(n⁻¹); 0 < γ < ½: −(η/ε̃)n^{γ−½}ζ;
  γ = ½: −η E[ζc²/(|ζc| + ε̃)], h(100ε̃) ≥ 0.788 > 0.718; γ > ½: ±η√(2/π).
- **CE-A1:** E‖WᵀW‖²_F = n(1 + 2/n) + (n − 1) = 2n + 1; given (x, W), √nT₁ ⊥ Z_n Gaussian: variance 3. **CE-B:**
  ‖r‖ = O(n^−½), ‖W₂‖²_op‖r‖‖v‖/n = O(n⁻¹), giving N(0, μ²σ₂⁴m²).
- **"(RS) not necessary"** is true, but (RS) was only ever a sufficient condition of the proof method. The engine reads
  exponents, not variances, so the 3-vs-2 factor matters only if a future `TRAINED_CLT` computes Σ.

## 5. O7

- **Layer cake:** E min(1, W²/n) ≤ ∫₀¹ min(1, C(nt)^{−a/2})dt gives n^{−a/2} (a < 2), n⁻¹log n (a = 2), n⁻¹ (a > 2), so
  the rms exponent is −min(a,2)/4. Correct.
- **Adam with τ = n^−γ:** the cap |∇Q_τ| ≤ 1/τ gives E D² ≲ n⁻¹τ^{a−2}, i.e. −½ + ½·min(γ,½)(2 − min(a,2)), matching
  −a/4 at γ = ½. Upper bound correct; lower bound proved only at a = 1, as labelled.
- **GAP: "LM batches have a = B_eff ≥ 3, so −½".** B_eff needs a bounded joint density of the live backward coordinates
  near 0: H5 at depth (open), and false with discrete-token atoms or repeated tokens. At the release B·T ≫ n, outside
  fixed-B theory. Keep it a stated reading, not a discharge.

## 6. Q ≫ n

- **Size.** One trace step has Q = 8 × 1024 = 8192 > n; a training step at batch 512 has ~5·10⁵ tokens, for thousands of
  steps. Theorem RE: by (iii), ξ is not finite-dimensional there (readout revealed after n tokens, G_n singular).
- **CLT-scale reads:** P60c (cited in `TRAINED_RANDOM_BACKWARD_INDEPENDENCE`) shows a growing query budget breaks the
  backward gain; the router's ε sized at its init CLT gradient is the most exposed coefficient.
- **Already stated** where the engine reads a CLT size (`PRODUCT_SCALE_COEFFICIENT`: "d* ≥ 4Q − 2 … not across a duration
  or batch transfer"; `TRAINED_RANDOM_BACKWARD_INDEPENDENCE`): no over-claim in master. **Exponents:** moderate;
  conformance measures at Q ≥ 8192 > n, the empirical evidence at the steps it reads; nothing covers long horizons.
- **Routes** (none in the folder; from memory, not checked against `docs/papers/`): (i) proportional asymptotics (data ∝
  width), where one-step feature learning and DMFT with proportional data exist for shallow models only; (ii) in the
  engine, Q as an axis next to `sde`'s batch / duration axes, deriving coherence exponents jointly in (n, Q) as P60c does
  for W₀ᵀg. "n ≫ Q" must stay a premise on every theorem cited for the release, not a footnote.

## What, if anything, the engine or the release must change now

1. **No coefficient changes.** No exponent in master is shown wrong by this round. Dense Llama's R1 demo is unaffected;
   V4.1 and K3 stay blocked by R9 for unrelated reasons.
2. **Spec v2 "Release models" (line 173).** Delete "W_Q/W_K under H_unif" for all three models, and correct the Llama D0
   failure list to [P1] (per-group ε), (RS)/RS_Λ, the fresh-batch lift and n ≫ Q, before anyone implements D0 from it.
3. **Before `TRAINED_CLT` / D0 lands:** add (C6) as a structural graph test (a fixed-fan-out output feeding a
   scale-invariant op over a non-growing axis, a selection, or an e1 ≤ 0 update). Read every V4.1/K3 ξ-dependent
   quantity quenched (`RANDOM_LIMIT_ENVIRONMENT`), never at a deterministic centre. Fix Lemma T for transposed
   constraints, and state J ≤ n (really n ≫ Q) as a hypothesis of Lemma E1.
4. **Wording, not blocking.** `HEAD_AVERAGED_SCORES`: "converge, given any shared fixed-dim key/value (V4.1's K = V head,
   K3's KV latent), to a random limit".
5. **Measurements, when the DeepSeek/K3 gates are worked:** the per-width seed spread of ξ-dependent rows (keymask,
   route, kv) against the "seed spread does not decay" prediction; seed counts from the measured spread; and whether
   RMSNorm's eps runs in bf16 under autocast, which decides n* inside the release range.
6. **RESULT.md labels:** the (c) source holds for every e1 ≤ 0, not only at the golden's e1 = 0; headline 1 should list
   n ≫ Q first among the premises.
