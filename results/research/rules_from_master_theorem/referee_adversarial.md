# Adversarial referee of RESULT.md (read-only; nothing run; line numbers are into the master checkout)

Tags: MUST-FIX = changes a conclusion; SHOULD-FIX = wrong or loose but the verdict survives; NIT.

## A. Verdict / plan (RESULT §0, §5, §7)

**M1 MUST-FIX. "Turns ~64 open obligations into ~10 lemmas" is unsupported (§0.2, §7 payoff).**
- `docs/formalization.md:2369-2371`: the 64 open are "in prose, none local; every one names the fact no certificate
  carries" (position independence, non-parameter draws, a change certificate carrying law/sources, order lowering, UNKNOWN
  gaps). Instruction lemmas supply none of those facts. The open ones belong to the hard kinds (route, mix, delta_rule,
  growing keys; `formalization.md:2388-2406`).
- The 22 "U" kinds already have proved obligations: `formalization.md:2372-2385` lists bias, add, offset, lerp, concat, gain,
  expand, rope, keymask, zero, spatial_transform, mul, act, grouped, shortconv, each init and step. Only dropout and
  depth_stack lack one (`census.md` table).
- So Theorem U re-proves what is proved (maintenance gain) and adds ~no certified kinds.
- Fix: "would re-derive the 50 proved obligations of the easy kinds from ~10 lemmas; it adds new certified kinds only for
  dropout, depth_stack and what the `Cert` extension (nu, Gram, hc_p) newly allows; the 64 open need facts it does not supply."

**M2 MUST-FIX. Theorem U does not have the shape `absint_of_kinds` consumes (§0.2, §2, §7.2).**
- `AbsInt/Cert.lean` `Cert`/`Within`: explicit constants `hi`, `lo`, `N0`, with `lo = some` meaning two-sided and the
  witnesses "all two-sided" (`formalization.md:2386-2392`). `KindSound` (`Obligation.lean:14-16`) must produce those exact
  constants (`Within.mul`: `hi = a * hi0`, `lo = b * lo0`).
- Theorem U is one-sided with existential `C, N0`; the lower side is Tier L and needs per-node certificates. Replacing
  `KindSound` by Tier-U lemmas therefore loses every `lo` the certificates carry today (sinkhorn `lo 1/(4n^2)`, tanh's
  `1/11258`, "two-sided add").
- Fix: state that the instruction lemmas must be explicit-constant, two-sided where the kind's current obligation is, and
  that extending `Cert` (nu, Gram, hc_p) touches `Compose.lean` (AbsInt is 18k lines). Resize "4-6 PRs" accordingly.

**M3 MUST-FIX. Plan item 1 conflates R0's checker with a research domain (§0.2, §7.1).**
- `todo.md:36-47` and `findings_log.md:47-53` say R0 needs "a core `coherent_reads`": a verified decider of
  `provenance.coherent_reads` (graph-structure read: averaged counts, shared means, rolled copies, repeated sources;
  `findings_log.md:155-165`).
- A Mehler/Hermite Gram domain is a different semantics. It must agree with `init_parity` on all 42 kinds and needs Hermite
  orthogonality for Lipschitz/PL maps on conditionally Gaussian pairs in Lean. "1 lead, 2-3 PRs" is optimistic.
- It also fails to cover what the decider decides without a theorem: shared means (`tests/test_shared_mean.py`) and
  copies/regroups stated rather than derived.
- Fix: "R0's init-coherence checker is a port of `coherent_reads` (smaller, targeted); the Gram domain is a possible later
  replacement, not the checker."

**S1 SHOULD-FIX. Plan item 3 gives Nz certificates only on proportional rays (§2 Theorem B, §7.3).**
- B1 needs every axis proportional to N. The engine's rays have axes at different exponents (heads, experts, d_ff, vocab,
  `adversary.md` O-4).
- A nonzero limit kernel at proportional axes says nothing about N^{s_a} ratios -> infinity, where the constant can vanish or
  blow up. Nz(c) from Theorem B is not an Nz for the engine's ray.
- B1 is also unverified: `master_initial_vectors_ae` is "forward only" (`formalization.md:1053`); no single theorem carries
  transposes + feedback + Gaussian vectors + random scalars (RESULT admits it, T2 B1).
- Fix: add "applies on the proportional ray only; off-ray Nz is an input".

**S2 SHOULD-FIX. "~27k Lean lines reducible" is overclaimed (§0.3).**
- It adds RuleCheck glue 13.6k (census marks that figure `[inf]`: "≈13.6k of the 21.3k") and AbsInt kinds 13.1k. It is
  attributed to all 44 kinds.
- By the table, hits are 62% in the 17 class-C kinds that the theorem does not cover; U kinds are ≈7%+31% of hits.
- Fix: scale by covered-kind share and mark `[inf]`. The result is a few k lines of glue plus the easy-kind AbsInt, not 27k.

**S3 SHOULD-FIX. Both "12" and "22" are wrong (§0.3, §1).**
- "Twelve of them [the 22 U kinds] already have no kind-specific claim": the census's 12 are stream, stop_gradient, zero,
  unfold, spatial_pool, spatial_transform, depth_stack, depth_push, position_reduce, feature_reduce, scan, stream_map.
  Only 7 are in the RESULT's U set. U also contains act (~24 claims, 24 Lean files), bias, gain, lerp, mul, concat, rope.
- The header says "taking the more conservative where they differ". It is not followed for dropout (T2 fixed-arity,
  adversary "given inputs"), keymask (T2 fixed-arity), grouped (adversary given inputs; engine's point is growing G),
  depth_stack, spatial_pool, unfold, score_bias (adversary given inputs). Following the rule gives U ≈ 14.
- Fix: recount, or drop the rule. Use one criterion: grouped, expand, concat, shortconv, softmax are all fixed-arity-only
  for the engine's growth regimes.

## B. Theorem rows (RESULT §2)

**S4 SHOULD-FIX. MM^T Dot row (§2 transfer; §3 backward).**
- True as an upper bound on the total, but it is not new and "Dot" is mislabelled.
  - The operator-norm bound ||W^T g|| <= ||W||_op ||g|| gives exactly sigma + (fo + max(fo,fi))/2 - fi/2 + e_g. That equals
    the fresh term for fo <= fi and `sigma + fo - fi/2 + e_g` for fo > fi.
  - It needs neither conditioning nor Cauchy-Schwarz on z.g, and it is the shipped `PROPAGATION_SPLIT`
    (`claims/trained_rules.py:136-175`: "max(fan_in/2, fan_in - fan_out/2 + share)", proved for any built part) with the
    fans swapped.
- The rank-1 form "Dot <= sigma + fo - fi/2 + e_g" is false for fo < fi once the constraint set has rank ~ fi (P ~ fi
  positions): ||P_X W^T g|| <= ||W P_X||_op ||g|| ~ N^{sigma + fi/2} ||g||. Only "<= CLT when fo <= fi" survives, which is
  the op-norm bound.
- Corrected row: `MM^T(W,g) <= sigma + fo/2 + (fo-fi)^+/2 + e_g` (T2's row), stated for the total. Drop "New:" in §3.
- Also, the engine's Lean bound is on an event: `E[1_E ms(z)]`, `Pr(E^c) <= (9e^-8)^(m+n)`
  (`trained_rules.py:109-123`, `:150-155`). Theorem U is in expectation (`Cert.Holds`), so an expectation operator-norm lemma
  (E||W||^4 plus CS with hc of the built part) is new Lean, not "generalising the 50 proved".

**S5 SHOULD-FIX. Adam bound needs its hypothesis and a stated constant (§2 optimizer table).**
- "|m|/(sqrt v + eps) <= min(C, |m|/eps), pathwise" is false at b2 = 0 < b1: `findings_log.md:19-22` ("a dying row reads
  a1 g / eps"; `adam_step_bound` proved only for `0 < b2 ∨ b1 = 0`).
- For b2 > 0 and fixed T, Cauchy-Schwarz over the history gives C ≈ (1-b1)/sqrt(1-b2) * sum_k (b1/sqrt b2)^k: uniform in T
  only for b1^2 < b2, else it grows geometrically with T.
- Fix: "C = C(b1, b2, T), finite iff b2 > 0 or b1 = 0".

**S6 SHOULD-FIX. `Mo(signed psi)` fluctuation row says "uncorrelated along a" (§2).**
- The fluctuation e_psi - s_a/2 needs the psi-values pairwise uncorrelated, not the entries of x. Counterexample: x_a = r g_a
  with a shared non-concentrated scalar r (a softmax weight, a head gate, a Mo over a fixed axis) and psi = x^2 - mean: entries
  are uncorrelated, Mo(psi) fluctuates at O(1).
- Fix: "conditionally independent along a given the program's scalars, with exactly zero conditional mean (UNC must be an
  invariant of `Co`, which it is not for uncorrelatedness)".

**S7 SHOULD-FIX. hc / m4 is not propagated, so U for mul after anything but a Gaussian MM is open (§1 mul, §2 H_reg).**
- No row yields hc_{2p} through `Upd_Adam` (entries of Delta W y are sums of dependent sign terms; only Minkowski gives them).
- None yields it through norm: it needs E m^-2, the open inverse-moment bound (`formalization.md:2400`, "a norm carries no
  law, so mul after a pre-norm is UNKNOWN"; the parallel-block witness excludes pre-norm for this reason).
- So `mul` (SwiGLU after pre-norm), U in the table, fails in the transformer it exists for. The "needs m4" note contradicts
  U's definition "no named input".
- Fix: mul -> I (m4 input) and list "hc through norm / Adam" as a missing lemma.

**S8 SHOULD-FIX. Step-indexing contradiction in §3.**
- The softmax bullet derives "after a step <dq|k> aligned ... k = -d (1/d)" and T2 §8 says delta s = Theta(1) at step 1.
- `formalization.md:1873-1875`: "limit scores are still 0 after one SGD step and nonzero after two (dP_0 is a contraction
  of independent Gaussians)". §2 itself says certificates cannot be hoisted.
- Fix: "after step 2; step 1 is 0 in the limit".

**S9 SHOULD-FIX. F6 / obstruction 2 mixes two quantities (§2, §4 F6, §6.2).**
- In the theorem's own quantity (finite-N E ms, D1), the CLT-level contract score is exact:
  E s^2 = k^2 d ms_q ms_k for fresh operands (`claims/attention.py` contract identity), which is the Mo orthogonal row (two-sided).
- The "only upper" statement holds for in-probability Theta_P only. The RESULT states Theorem L in expectation yet calls
  F6 a theorem gap.
- Fix: "gap only for P-level (Paley-Zygmund gives positive probability)".

## C. Classification (§1 table), 10+ spot checks

- **concat U is wrong (S10).** `primitives/concat.py:30-47` and `formalization.md:2385`: the forward rule is size-weighted and
  "exact only at k = 2 or full-size parts". The backward slice needs "g's entries alike over the parts" (`SLICE`,
  `solve._concat_built`), and `CONCAT_PARTS` and `CONTRACTED_CONCAT_AXIS` are stated. -> I.
- **grouped U is inconsistent.** Backward is `GROUPED_MEMBER_SUM` (coherent_members, active members, routed (k+G)/2), and its
  engine purpose is growing G (experts, heads; `audit_B`). -> FA/I.
- **dropout U is inconsistent.** `MASK_INDEPENDENT_GRADIENT` is a stated approximation (`dropout.py:50-57`, `audit_A` D3). The
  engine derives r's exponent, whereas U is "fixed rate". -> I.
- **keymask.** Forward is -inf on hidden entries, not x*0 (`keymask.py:21-24`). Its content is visible/attending counts
  (`KEYMASK_VISIBLE_COUNTS`) plus a hidden-diagonal "lower bound whose P is stated". "U, fixed 0/1 mask" misdescribes it.
  `AbsInt` says "upper only"; the lower side is stated.
- **depth_stack, stream U** are trivial but `depth_stack`'s step rule "is the uniformly-read share, not the executed change"
  (`formalization.md:2405`). NIT.
- **act U.** exp/log/1/x and the relu' discontinuity are listed in the C4 column, so "no named input" is false for those; a
  φ-profile table is an input.
- Checked and consistent: norm I, position_reduce I (`INDEPENDENT_POSITIONS`), scan FA (`scan.py:33-37`), mix I, expand I,
  feature_reduce I (audit_B item 8: the engine reads a CS upper bound).

## D. Disagreement table (§4)

**M4 MUST-FIX. F3 mislabels init coherence as a "stated premise" and "engine conservative".**
- `findings_log.md:47-53`: init coherence is decided by Python (`provenance.coherent_reads`) and "the absent op's incoherent
  (CLT) reading is the smaller, unsafe one where a correlation was missed (statement review; `feature_reduce`, `mix`,
  `position_reduce` read it under no premise)".
- So it is a decided fact whose default under-states: not conservative, not a premise. A Gram derivation could expose engine
  errors there; RESULT's "no engine bug found" is unearned for these three kinds.

**M5 MUST-FIX. F1 is also an open init-time engine defect, and the table says otherwise.**
- `findings_log.md:167-168`: "a tied W^T W h over f ~ fx derives fx^-1/2 and executes slope -0.01 ... its Z-dot part, f/d of
  the CLT part, grows when f and d grow along different axes". Open on master.
- At init, g = W h has Stein coefficient 1, so parity does not kill the Dot term (T2 §8's "at init it vanishes by parity" is
  false for tied reuse). F1 is not "after step 0, premise stated".
- The Dot row is a direct test of the theorem, and the `assumptions.py:742-760` text covers only the single-pass
  `TRANSPOSE_EVENT_PROGRAM` (ordering, cap) case.
- Fix: F1 -> "known open engine miss at init (tied W^T W) and after step 0; the op-norm row bounds it". "No engine bug
  found" -> "no new bug; two recorded misses (below) a decomposition would expose".

**S11 SHOULD-FIX. Disagreements dropped from `adversary.md` §2 and audits (the table has 11 rows, adversary D1-D15).**
- D6, lineage growth: executed 0.45 vs derived 0 (`tests/known_misses.py:352-358`); the calculus's copy Gram addresses it.
  It is not an "expand growing copy FA" footnote.
- D7: tied-head final-norm per-copy Stein term dropped from the INIT reading, Theta(1) relative defect (`tp_calculator.md:125-131`).
- D5 (delta_rule W_out, -0.6..-0.7 vs 0, `known_misses.py:270-273`); audit_A D2 (normalised read at the first position has
  infinite second moment, the rule sizes from the bulk); audit_A D3 (dropout, growing r).
- D13 (alpha prefix bound) and D15 (T_eff > D keys/values meet, `claims/attention.py:236-241`: "missed once T_eff > D").
- Fix: add them as "known engine misses; theorem's role: expose D6/D7, silent on D5/D13".

**S12 SHOULD-FIX. F2 is not only output format (§3 norm, F2).**
- `parameterization.py:91-100`: past the crossover the multiplier / init_std / lr / eps / weight_decay are undetermined by
  design (one monomial per parameter coefficient). The attenuation exponent is already recorded as a "non-binding
  diagnostic" (`PastCrossover.limit`, 1/2 min(a,0)).
- So the engine already reads the m << eps branch as a diagnostic, and the calculus adds nothing consumable. "Output-format
  choice" is right only in that sense.
- Fix: "engine records the attenuation as a diagnostic; coefficients past it are undetermined by design; no gain."

**S13 SHOULD-FIX. F5 "engine conservative" is partly false.**
- The contract/attend backward identity "takes dS as fixed"; `claims/attention.py:229-241`: the init reading "is an assumption
  on how dS correlates with the keys", "treating it as independent ... is the gradient-independence approximation", and
  keys/values from one x give a T_eff/D mean "missed once T_eff > D" (an under-statement).
- Only the aligned (training) reading is an upper bound.

**F4 / F7-F11.** Checked: F4 (refusal vs saturation) fine; F7 `tests/references.py:196-204` correct; F8-F11 as recorded.

## E. Citations and smaller items

- **N1 NIT.** `tp4b.md:93` Remark 2.2.6 says only that, for eps > 0, scaling g by n^d is equivalent to scaling eps by n^-d. It
  does not state "regularity e_eps = e_G"; that is T2's inference. Attribute it so (CLAUDE.md "check every rule you
  attribute to a paper").
- **N2 NIT.** "MT with transposes is false at (N, N^2)" (`formalization.md:1063`): what is false is the deterministic-limit
  conclusion (the average is exactly N(0,1)). Exponent upper bounds are not refuted; say so, else the reader infers more.
- **N3 NIT.** The unchecked ingredients should be tagged "(unchecked)": Davidson-Szarek / operator norm is in Lean only on an
  event (see S4). T2 says "NOT checked against a source". The RESULT drops that flag.
- **N4 NIT.** Statement "KindSound ... 50 proved, 64 open" is `formalization.md:2369-2371`, correct; the "50" counts init and
  step obligations together.
- **N5 NIT.** Per-primitive percentages: census §0 says "≈85%", §4 "≈87%"; RESULT uses 87% for Python only. Keep one figure.

## F. Verdict check (§0, §7)

- "As posed it does not pay" is supported (87% of per-primitive Python has no exponent theorem behind it; 3 independent
  attempts converge). Not too optimistic there.
- "The narrower version is worth doing" is too optimistic as sized. After M1-M3 the narrower theorem: (i) re-proves proved
  obligations, (ii) must repair two-sidedness and explicit constants, (iii) needs hc lemmas it does not have, (iv) does not
  deliver R0's checker. Its best demonstrated value is as a differential oracle: the Dot row and the copy Gram expose the
  recorded engine misses (tied W^T W, D6, D7) and mix/feature_reduce/position_reduce coherence.
- Suggested plan order:
  1. Port `coherent_reads` to the core (R0, as scheduled).
  2. Use the op-norm / Dot row and a copy Gram as a Python-side diagnostic on the three misses above (cheap, theory-only).
  3. Only then the `Cert` extension (nu, Gram, hc_p) and ~10 explicit-constant lemmas, behind the hc-through-norm /
     Adam lemma.
  4. Theorem B last, proportional ray only.
