# Referee: many tokens per step (`results/research/many_tokens_limit/`)

Read: RESULT, PLAN, LA, LB, EM, DP, QX, PA, PB, ADV, REF, COLD. On origin/pro-answers: trained_clt_release RESULT and
its referee, compute_not_prove RESULT, spec v3 §C with v2. Code on origin/master @ 9f24a76 (`git show`): `assumptions.py`
(:702-735, :1458-1490, :1883), `calculus.read_rank` / `_outer_products`, findings_log 2026-09-30, 11-23, 11-24.
Nothing was run. CE-1, CE1, PB Thm 1-2, the sign second moment and the meeting fans were re-derived by hand.

## Verdicts

| # | Claim | Verdict |
|---|---|---|
| 1 | Under F2 the joint limit is governed by an n-free c_pop, not Q/n | **GAP.** Holds for SGD and sign class-T reads with B growing at fixed T. False for polar steps; ill-posed for growth in T (§1, §5) |
| 2 | c_pop ≠ 0 and n-free ⇒ fixed-Q exponent on every path; step 1 proved | **GAP.** The step-1 argument is sound. The fixes are scope, the path restriction log Q = o(n), and n-free c_pop being a hypothesis (§1) |
| 3 | c_pop = 0 is an exact obstruction; example 0 → +1 | **GAP.** The obstruction is right. The example is the wrong case and the "1/n floor" is wrong inside F2 (§2) |
| 4 | No Q axis; Q acts through noise, P_eff, rank | **CONFIRMED.** `read_rank`'s R is "batch x positions" (calculus.py:2163), so polar rank min(BT, fans) is already read |
| 5 | Keep Q fixed; Q/n ≥ 128 harmless | **CONFIRMED** for the protocol. "Harmless" covers only Q/n: the window also crosses T/n = 1 (d1024), k/n = 1 (d512) and the deeper sign reads' P_eff(∞)/n, and no theorem here covers those |
| 6 | Two premise rewordings; a core check for c_pop zeros | **GAP.** Alignment text: approve a shorter form. Product-scale clause: reject. Check: (ii) does not decide what it claims (§6) |
| 7 | (C5′) replaces "n ≫ Q" in trained CLT | **WRONG as a replacement.** It relocates the revealing objection into [IH], drops K, and excludes the very read [P3] was for (§4) |

## 1. Step-1 proof, line by line (PB Thm 0-2, PA T2)

- **Thm 0 (Moore–Osgood).** Correct once applied to the normalised read (REF). PB Thm 1's error (log Q/n)^½ is not
  uniform over all Q, so "every path Q(n)" means log Q(n) = o(n). RESULT has this in the setting but writes "every path"
  in the theorem, §0.2 and §6. Say so, or use [H1′] or a finite vocabulary (a union over V atoms needs no Q).
- **Kernel step.** For h = φ(W0 x) the coordinates are iid given x. Layer by layer at init (Gaussian given the layer
  below, Lipschitz kernel maps), an MLP at init is also covered by induction. Two corrections: after RMSNorm the
  coordinates are exchangeable on the √n-sphere, not iid (sphere concentration gives the same rate); with attention they
  are iid per head block. The proof needs nothing from g (R_i ≤ t·mean|g| for any g). So "coordinates independent given
  inputs" is true for the named forward reads, up to the RMSNorm fix.
- **Batch → population.** Λ^Q → Λ^pop is a law of large numbers conditional on all weights, never on the transcript, so
  revealing W0 with Q ≫ n tokens cannot touch it (also PA CE-5: size reads need no freshness). This is the step's real
  strength. But the iid unit is the sequence: with attention or within-document dependence the rate is set by B (256),
  not Q, and the own-sequence advantage is ~1/B, not 1/Q. Along Q = B·T with T growing, ν itself changes (a law on
  length-T sequences) and F2 fails. **Fix:** state every result along B(n) → ∞ at fixed T.
- **Is c_pop width-free through the n-dim embedding?** In the limit, yes: K^n(t, t′) → δ, so c_pop(u) = f_u·ḡ_u. At
  finite n the pairing carries √(p_c/n) cross-talk (ADV §E); its mass-weighted cross/self mean square is π₂/(n π₃). On the
  FineWeb table (π₂ = 0.0076041, π₃ = 0.0002272; findings 2026-11-24) that is 0.131 at d256 and 0.016 at d2048: a small
  finite-width SGD drift, not 0 (RESULT and REF use Zipf-1's V_eff = 79; the corpus gives 1/π₂ = 131.5). For hidden
  fields over contexts (V^T atoms), c_pop's n-freeness is exactly PA G1. [H-c] assumes it, so the theorem proves "Q drops
  out down to the finite-n population value", not that this value is n-free.
- **Per-token backward at step 0 (PB Thm 2).** The decomposition and χ² bounds are correct, but only under [H-sep]. In
  dense Llama that leaves the last block's MLP and the head; every other matrix has attention downstream.
- **What is actually proved for the release model:** step-1 forward-update reads of block 0's Q/K/V and the step-0
  backward of the last MLP and the head, for SGD or ε → 0 sign. The release (AdamW, k = 512) is CONDITIONAL or uncovered.

## 2. Obstruction

- CE-1 (**) checks: E|XXᵀx_p|² = n³ + 3n²(Q−1) + n(Q−1)(Q−2); 1 at Q = 1, 0.4375 at Q = 2, n = 4; in η̂ = nη the
  exponent moves 0 → +1. But CE-1 has Λ_pop(x) = c x/n: the c_pop = O(1/n) case with an n-scaling input law, outside F2. Claim (3)'s "c_pop = 0
  … example 0 → +1" pairs the wrong example with the case. The c_pop = 0 example inside F2 is CE1: response ηQ^{-½}, so
  along Q = n^a the exponent moves by a/2, with no 1/n floor. Any floor is the finite-n pairing: exactly 0 for a symmetry
  zero (labels independent of x), O(n^{-½}) for an accidental one.
- **Fix** RESULT §0.4 / §3: "c_pop = 0: response ∝ Q^{-½} (CE1), path-dependent. c_pop = O(1/n) under an n-scaling
  input law: the 1/n floor and 0 → +1 (CE-1)."

## 3. Adam

- The second moment is right: E y² = n(1 − 2/(πP)) + (2/π)n²/P. The meeting at n = (π/2)P_eff − 1 matches
  `effective_positions` and findings 2026-11-23. "Exactly" holds in the Gaussian-positions model only.
- The condition is stated two ways: Corr_j(sign μ, h(x)) in §0.1 and Corr(μ_i·, h(x)) in §2. Neither is right. The right
  object is the uncentred response μ_E = E_j[sign(μ_ij) h_j(x)]: a common mean of h (SiLU) with a dominant row sign is
  LLN at zero correlation, and for activated coordinates covariance misjudges coherence
  (`CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE`, :1464). Use μ_E, as the engine does.
- Adam step 1 is sign only where ε ≪ |G|; ε-dominated groups (`EPS_DAMPED_ONSET`) follow SGD's Λ_pop. |G| moves from
  τ/√Q to |μ| as Q grows, so a group's branch is Q-dependent unless |μ| and τ share width exponents. That is ADV §F's
  unverified n-free B_noise assumption; RESULT should name it. The step-1-only scope is stated correctly (§0.2, §3).

## 4. Trained CLT, P60c, (C5′)

- **What [P3] counts.** Trained CLT's Q is B·T·**K** (its RESULT :341; compute_not_prove :23). (C5′) frees B·T but keeps
  k fixed. The release has k = 512 (k/n ∈ [0.25, 2]); `PRODUCT_SCALE_COEFFICIENT`'s budget counts steps, and
  d* ≥ 4·512 − 2 = 2046 fails below d2048.
- **The excluded read.** Trained CLT used [P3] to discharge `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` (§3.10), the trained
  W0ᵀg at ρ ≥ 1. Class T excludes exactly that lower bound, and summed backward products (compute-not-prove's
  `SUMMED_BACKWARD_NONCANCELLATION` row keeps its Q ≫ n gap). For the reads [P3] was for, (C5′) replaces nothing.
- **Revealing.** At step 1, first-order class-T reads do get past "J ≥ n ⇒ revealed", because the LLN conditions on the
  weights, not the transcript. From step 2 on, [IH] is uniform-in-Q propagation of chaos over a data-indexed field that
  spans Rⁿ, which is the same question as whether a ≥ n-query transcript perturbs the read: a restatement. The
  GP-environment conjecture is sound at init (R h(·) is exactly a GP given h) and open after.
- **The CLT scale.** "The CLT scale stays n^{-½}, constant uniform in Q (PB Thm 1, PA T2)" is unsupported: PB Thm 1 is a
  first-order bound carrying √log Q, and PA T2 is the init forward Gram. No uniform-in-Q CLT (limit law, Σ) is proved.
  Strike the sentence.
- **P60c's CE-3.** RESULT calls it "adaptive, batch-coupled; violates [H-T]". Its most natural variant (PB CE3, p60c
  Y(7): one query per step on a trainable vector) is not batch-coupled: it satisfies [H-T] and breaks only "k fixed", the
  axis the release crosses. Reclassify it as a k-growing obstruction.
- **Agreement.** The ρ ≥ 1 trained lower bound stated, E1 unrescued, the tall band init-only: consistent with P60c and
  the trained-CLT referee. **Fix:** add (C5′) as the premise for first-order class-T reads; keep (C5) (n ≫ K, and n ≫ B·T for CLT laws and the
  ρ ≥ 1 trained backward); spec v3 §C stays open on the k axis.

## 5. The adversary on Llama

"Broke nothing" is a failed hand search, not evidence: the theorem does not cover Llama's hidden matrices. Missed:
1. **Q via T.** Growing T changes ν and attention (PB G6, uncovered). ADV §H dismisses T ≥ n as "unread"; the claim's
   "every path" silently means B-paths.
2. **Late-training SNR.** c_pop(t) falls toward a population stationary point (PB's own CE1 remark), and the
   data-limited window (D/N 0.33–4.6) makes that bind, so P_eff(∞, t) ∝ 1/c_pop(t)² grows with t. ADV evaluated SNR at
   init only; nothing bounds the late-training sign crossover below 2048 (n-free, so asymptotically harmless, but inside
   the window).
3. **k/n for the ρ ≥ 1 backward** (§4): the P60c mechanism lives on the axis the window crosses, not on Q.
Also unsettled: ADV's own OPEN #1, resolved by REF only as "crossover in P_eff(∞)/n", and n-free B_noise is assumed.

## 6. Premise texts and the core check

- **`UPDATE_INPUT_ALIGNMENT`.** The clause "the batch's own inputs stand in for it only while tokens per step are below
  ~fan_in" is the CE-1 mechanism (n-dim distinct inputs), outside F2: in F2 the own term is relative 1/Q at every n.
  COLD item 9 flagged it and then kept it. Minimal sound text, appended to the current premise:
  > "At many tokens per step this needs the update's population pairing with the mass-weighted tested input (the
  > data-law average the batch average approaches) to have a nonzero width-free limit; where that limit is zero the
  > exponent depends on how the batch grows with width, and the coefficient is undetermined."
- **`PRODUCT_SCALE_COEFFICIENT` clause: reject.** It states a proved step-0 fact that no decision reads. Its band
  [1−ε, 1+ρ+ε] contradicts the premise's "coefficient 1" for ρ ≥ 1 (up to 3.67 at ρ = 8/3). It also adds a third meaning
  of "Q" to a text whose Q counts steps. If wanted, make it a claim plus a `backward_scale` certificate for [H-sep] uses.
- **Core check.**
  - (i) Token-axis taint is decidable if the IR marks batch and position axes, but nothing consumes [H-T] (necessary,
    not sufficient; no coefficient changes). Defer until a consumer exists.
  - (ii) does **not** decide c_pop zeros from the graph. Exchangeable iid rows do not make a row's pairing zero. The
    router example is a zero-limit pairing c_pop ~ n^{-½} at init, already the engine's e1 / (C6) territory, not "tied
    rows". The real zeros are data or training-state facts (CE1, stationary points) a graph check cannot see. Only exact
    parameter ties are graph-decidable (identical init copies: their difference direction has c_pop = 0).
  - (iii) Token mixing downstream is decidable, and useful only as the [H-sep] gate of that certificate.

## 7. P_eff numbers and literature

- **Sourced, not invented** (findings_log 2026-11-24, 11-23): 107/68/51/42 at 1/16/64/256 sequences; 41.6 ± 1.1 measured
  and 42.12 derived, against 35.1 for the ratio of expectations (RESULT credits 41.6 to "the engine"; it is the referee's
  measurement); 700–3,900 "at the proxy shape", one batch size; meeting fans (π/2)P − 1 = 65 / 1,099 / 6,125
  (re-computed). RESULT omits `wo` (11–48) and the 41–93 at 128 tokens. All are step-one quantities; HDiT's P_eff after
  100 Adam steps (2026-09-30) is the only trained datum.
- **Quotes verified against the TeX in `references/papers/`:** TP4.tex:438 "our results only concern training time
  independent of width" ✓; DMFT neurips_2022.tex:495 ✓; Sakai–Imaizumi main.tex:48 "We prove fast learning-rate transfer
  as $n,T\to\infty$ whenever $T=o(\sqrt{n})$" ✓; Lingle neurips_2024.tex:282 ✓ (2¹⁸ tokens/batch at :182);
  Complete(d)P completedp.tex:173 ✓; Zhang 5-theory.tex:21 ✓. TP2 item 8 and tp4b.md:26 are the repo's notes, labelled
  as such ✓.

## Engine changes I would approve

1. **No Q axis**: approve (no code). 2. **`UPDATE_INPUT_ALIGNMENT`**: approve §6's one-sentence append, not "~fan_in".
3. **`PRODUCT_SCALE_COEFFICIENT` clause**: reject as prose. Approve instead an implementation task: a claim for PB Thm 2
   plus a `backward_scale` certificate for step-0 uses gated by (iii) [H-sep], with Lean or tests and a planted fault.
4. **Core check**: (iii) approve with item 3; (i) defer until a consumer exists; (ii) reject as specified. Approve only
   an exact-tie decider (identical init copies → their difference direction is "undetermined along batch growth") and
   route zero-limit pairings through the existing e1 / (C6) analysis.
5. **RESULT text, before any task cites it**: "every path" → "every B-path at fixed T with log Q = o(n)"; polar excluded
   from claim 1; CE-1 relabelled as c_pop = O(1/n) (CE1 is the c_pop = 0 example); Adam's condition as μ_E, with the ε
   branch; CE-3 reclassified as a k-axis obstruction; strike "CLT constant uniform in Q"; and a scope line: the release
   (AdamW, k = 512, attention) is CONDITIONAL or uncovered throughout.
6. **Trained CLT / spec v3 §C**: add (C5′) for first-order class-T reads only. Keep (C5) with K in it, Lemma E1's J ≤ n,
   and the ρ ≥ 1 trained backward stated. Do not mark §C "Q ≫ n (top)" resolved: its k part remains.
7. **Demo protocol**: no change (approve); the optional P_eff-at-two-batches check is fine as validation.
