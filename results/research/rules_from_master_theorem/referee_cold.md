# Cold referee report on RESULT.md (read-only; nothing run)

## A. Independent verification (14 claims checked)

| # | claim | verdict | evidence |
|---|---|---|---|
| 1 | `absint_of_kinds` at `AbsInt/Obligation.lean:22` | confirmed | theorem at line 22; takes `hkind : ∃ pre, KindSound kind pre ∧ pre ...` per node, as RESULT says |
| 2 | `RANDOM_BACKWARD_INDEPENDENCE` at `assumptions.py:742`; quote "A fan ratio growing with width has only the operator-norm upper bound" | confirmed | line 742; the sentence is at 752-753 (verbatim). The trained variant is at 726 with the P60c text, as cited |
| 3 | `norm.py:131-139` (engine reads one branch, past-crossover undetermined) | confirmed | `through_floor` docstring: "Past the branch's crossover ... the coefficients resting on it are undetermined" |
| 4 | `formalization.md:1063`, "at (N, N²) the average is exactly N(0, 1)" | confirmed | row 1063: "with transposes no coupling helps: at (N, N²) the average is exactly N(0, 1) (CE 21)" |
| 5 | `formalization.md:1873` step-1/2 kernel | confirmed in content, mislabelled | line 1873: "limit scores are still 0 after one SGD step and nonzero after two". The declaration `attention_adam_step1_pivot_vanishes` is at 2069 and is about a W_O pivot under Adam, not the SGD score claim. RESULT binds the decl name to the 1873 sentence |
| 6 | `formalization.md:2386` causal softmax ms ≥ H_T/T² | confirmed | line 2386 verbatim |
| 7 | `tests/references.py:196-204` (H growing at fixed head_dim vs CompleteP) | partly wrong | those lines are `_COMPLETEP_LITERAL_SCORE`: "CompleteP divides fixed-head-dimension attention scores by model width N ... query/key path differs from Table 1" for W_q/W_k lr/eps/wd. It is about the imposed 1/N score factor, not about "H growing". F7 should say which |
| 8 | 44 kinds in `primitives/__init__.py` | confirmed | the `PRIMITIVES` tuple lists 44 primitives (counted); `KINDS = frozenset(PRIMITIVES)` |
| 9 | classification counts U22+I7+FA9+Dp5+X1 = 44 | confirmed | counted rows of the §1 table: 22/7/9/5/1 |
| 10 | R0 checker order in `docs/todo.md` | confirmed | todo R0: "init coherence, desideratum coverage, update attained / rank / structure and propagation share together (9), then floor bound and norm's saturate replay (53)". But see C4 (order vs plan) |
| 11 | "50 proved, 64 open" KindSound | confirmed with omission | `formalization.md:2369`: 50 stated in Lean, all proved, 46 local; 64 open in prose, "none local; every one names the fact no certificate carries". RESULT omits that the 64 are open for a missing fact, not a missing instruction lemma |
| 12 | `Rules/Gen.lean` 895 lines | confirmed | `wc -l` 895 |
| 13 | `scan.py:35-37` (cumsum ~n^1/2 too high) | confirmed | `GROWING_FEATURES` at 35 |
| 14 | `tp5.md:46` (1/d attention) | confirmed | line 46 quotes "1/d attention instead of 1/√d" |
| 15 | `tp5.md:125` "agrees" with readout σ ≤ −fi−dz−k | unverifiable/weak | line 125 is the unembedding row (Adam lr η/d̃, init σ²/(d_model d̃)); it supports a readout scaling but not literally "σ ≤ −fi−dz−k" |
| 16 | `tp4b.md:93` Remark 2.2.6 | confirmed | line 93 is Remark 2.2.6 (ε multiplied by n^{-d_l}) |
| 17 | `tp/program.py:645` positions growing with width | weakly confirmed | line 645 is `LimitRefusal("input ... has a width-growing dim")`; supports "not a TP axis" only as a refusal |
| 18 | `claims/norm.py:104-108` tangential slope -1/4 | confirmed | text at lines ~100-108 |
| 19 | `tp/compare.py` harness | confirmed exists (788 lines); "137 primitive tests" unverifiable |
| not checked | "5.5% / 7.5% / 87%", "≈27k / 16k / 13.6k Lean lines", "≈32/150/302 rule hits", "12 kinds with no kind-specific claim": rest on `census.md`, unseen; no way to verify from RESULT alone |

## B. Clarity (cold reader)

- MUST-FIX: the report depends on unseen files by short handles: `T1 §5`, `T2 §3`, `T2 B1`, `T2 §4`, `worked #6`, `audit_A D6`, `census.md §4`, `adversary §3`. Proposed text: either a one-line gloss per handle at first use, or replace each by the claim itself. Minimum: define T1/T2 in line 4 ("theorem_1.md = Theorem attempt 1").
- MUST-FIX: the theorem section uses undefined objects. Define in a short notation box: `Co`, `Mo`, `Sum_a`, `Li`, `MM^T` (are these NETSOR/NETSOR⊤ instructions? say "Moment" and "Matmul"); `Cert` and `Cert.deps/law` (engine certificate type: cite the file); `hc_p` (hypercontractivity of order p?); `Nz`, `Z-dot`/"Dot (Stein) part", `Ẑ + Σ c_k Z^{v_k}`, `PL_p`, `EndGoal`, `LexMax`, `RankStableG`, `Lean-covered class A`, `G` (genericity) vs `G10`/`G5` (todo items) vs `D`. "G" is used for three different things.
- SHOULD-FIX: undefined abbreviations: `P_eff`, `F1..F11` (introduced only in §4, used in §0.4 first), `NE⊗OR⊤`, `O30`, `D1`, `FLAT`, `Saturate`, `TRANSPORT`, `SPREAD_ATTENTION`, `INIT_COHERENT`, `B1-B4` (B3/B4 reused in prose as "B3's regularity condition", while Theorem B lists B1..B4 ahead of that use). One glossary table of ≤15 rows fixes all.
- SHOULD-FIX: "exponent" conventions: e = RMS exponent but the table says "σ + fi/2 + x + k" mixing symbols x/k/g/dz (x is an exponent here, a tensor elsewhere). State once that bare letters are exponents.
- SHOULD-FIX: §0.2 "Its abstract domain also derives init-time alignment ... exactly R0's first unchecked fact family" is a forward reference to todo R0; add one sentence what R0 is (certified derivations) and what "fact checker" means.
- NIT: "(inf)" and "(own)" are announced in line 5 but never appear later; either use them or drop the sentence.
- NIT: the table header "class (audits): C0..C5" is defined in one dense paragraph; a 6-line list reads faster.

## C. Internal consistency

1. MUST-FIX: coverage counts contradict each other. §1 says "taking the more conservative where they differ", yet it reports U=22 while adversary.md's "covered" is 19 and theorem_1's ~19. Second table: adversary 19 / 16 given inputs / 9 not covered (sum 44) versus the main table 22 / 7 (I) / 15 (FA+Dp+X not covered). Neither "covered given inputs" (16 vs 7) nor "not covered" (9 vs 15) matches. Fix: derive one table from the other (state which kinds the 22 minus 19 are, and map FA/Dp/X to the adversary's three columns), or drop the table and say which source the 22 follows.
2. MUST-FIX: §0.3 and §7.2 call the 22 U kinds "no named input beyond the class hypotheses", yet the table lists named inputs for U rows: act (φ profile table; exp/log/1/x range input), mul (m4 / delocalisation), score_bias (P input), dropout (fixed rate), keymask (top-k mode is X), grouped (backward I). Either move these rows to I (then I grows, U shrinks) or redefine U as "inputs are class data, not Gram/kernel premises" and say so. As is, §7.2's "discharge KindSound for the 22 U kinds by composition" overstates.
3. SHOULD-FIX: §0.2 sells replacing "50 proved, 64 open" obligations. The 50 are already proved; the 64 are open because "no certificate carries" a named fact (formalization.md:2369), and none is local. Say how many of the 64 belong to the 22 U kinds; if few, the headline "turn ~64 open obligations ... into ~10 lemmas" (§7 payoff) is not supported. Also "Twelve of the 22 already have no kind-specific claim" means the generation gain on U is partly empty: state the net count of U kinds with a hand-written rule that would be deleted.
4. SHOULD-FIX: §7 last bullet: "schedule items 1 and 3 behind R0's current order (init coherence is first there anyway)". Item 1 is R0's first item, so it cannot sit behind R0's order. Intended meaning is probably "item 1 is R0 work; item 3 (R3) is behind R3's G-items; defer item 2". Rewrite as an explicit order: 1 (inside R0), then 2 (deferred past release), 3 (behind R3 G-items).
5. SHOULD-FIX: §0.3 says the exponent rule text is 5.5% of Python and that structural hooks add 7.5%, then the "payoff" says items 1-2 make exponent rules "free" for C0-C2. Make explicit that the realistic LOC saving is bounded by ≈13% of per-primitive Python even at full success (§0.3 gives this but §7 omits it next to the "worth doing" verdict).
6. NIT: §5 table rows say "class A 14 / class B 13 / class C 17" = 44, a third classification (A/B/C) on top of C0-C5 and U/I/FA/Dp/X. Name the mapping or use one scheme.
7. NIT: F5 says "engine conservative" and cites "measured −0.45 vs −1/4"; −0.45 below −1/4 means the shipped Cauchy–Schwarz bound is the wider (conservative) one: fine, but say which of the two numbers is the engine's.
8. NIT: §0.4 "No engine bug found" while §4 F8 (feature_softmax exponent 0 vs measured −0.49) and F11 list measured misses. State "no NEW bug; F8 and F11 are known misses (todo O30, scan refusal)".

## D. Mathematical sanity (own checks)

Confirmed by hand:
- `MM^T` fresh part σ+fo/2+e_g and Stein part σ+fo−fi/2+e_g: Σ_i W_ij g_i has conditional correction fo·N^{2σ}·x_j·∂g/∂h with h of size σ+fi/2+e_x, giving 2σ+fo+e_x+e_g−σ−fi/2−e_x. Dot ≤ CLT iff fo ≤ fi. Correct, but it assumes ∂g/∂h ≈ g/h (no extra suppression), which is the upper-bound reading; say so.
- Built-input forward σ+fi/2+(fi−fo)⁺/2+e_x equals σ+fi−fo/2+e_x for fi>fo: Gaussian operator norm N^{σ+max(fi,fo)/2}. Correct.
- Adam: |m|/(√v+ε) ≤ min(C, |m|/ε) pathwise: correct only with the bias-corrected EMA constant, which needs β1² < β2 (else C depends on the ratio and can blow up). State C = C(β1, β2) and the condition.
- Muon: ‖UVᵀ‖_op = 1 gives action lr+(fi−fo)/2+e_y. Correct (flat spectrum is not needed for the upper bound).
- RMSNorm: ms(y)=g²m/(m+ε) exactly per sample; E[m/(m+ε)] ≤ min(1, E m/ε) by concavity/Jensen. Correct, so the forward is Tier U with no Paley–Zygmund; PZ only enters Tier L.
- Mehler Gram transfer: E φ(X)φ(Y) = Σ c_k² ρ^k, leading ρ^k with first nonzero Hermite k. Correct, but only for jointly Gaussian pre-activations (so only at the first nonlinearity after fresh matmuls). Beyond that the Gram table is propagated through non-Gaussian vectors: state that the Gram transfer is applied to conditionally Gaussian pairs only, which is what the planned Lean item says in §7.1 but §2 does not.

Doubtful or underspecified:
- SHOULD-FIX: Theorem U says "E ms(x) ≤ C N^{2e⁺} for N ≥ N₀ along every ray" for any PL_p Co composed K times. Composing PL_p maps K times gives degree p^K; hc_{2p} per step is not enough, hc_{2p^K} is. Either bound K and p in the statement or require Lipschitz.
- SHOULD-FIX: "ε > 0 at every divisor" plus "E 1/(m+ε) ≲ 1/max(m, ε) needs a lower tail of m". With ε>0, 1/(m+ε) ≤ 1/ε trivially, so the lower tail is only needed to get the m ≫ ε branch exponent (Tier L / sharper U). Conversely "fixed-group qk-norm is excluded (E 1/m = ∞ at small dof)" is true only for dof ≤ 2 (χ² with k dof has E 1/χ² finite for k > 2); head_dim 64 is fine. The "shipped refusal is right" verdict is not justified by this argument: say the exclusion is the ε→0 / small-dof corner, not head_dim 64, or give the real reason.
- SHOULD-FIX: Theorem B "rms(x)/N^{e_x} → √E(Z̃)² a.s." needs the rescaled program to be in the MT's class including **every axis proportional to N**. Section 0.1 itself says the real programs need axes N^{s_a}; so Theorem B applies only after rescaling to one proportional axis, which the report states (B1) but the plan (§7.3) treats as feeding R3→coefficients for the engine's general graphs. State that unbalanced-axis graphs get no Nz from B.
- SHOULD-FIX: "Both attempts reached this independently" (§0.1) is the evidence that the MT adds nothing to soundness. The argument (finite-N elementary tools) is sound for upper bounds. It does not cover Theorem L, where the report itself says B is the only source of Nz; the verdict "MT contributes almost nothing" should be "nothing to U, everything to L at proportional axes".
- NIT: Corollary "Paley–Zygmund gives Θ with positive probability (not w.h.p.)": E ms ≥ c N^{2e⁻} is a statement about the mean; PZ needs a fourth-moment bound, which is the hc_p item. State it.
- NIT: tropical blindness example y = WᵀWx/(s² fo) − x: correct and a good illustration (equal exponents, exact cancellation in the limit, for fo ≫ fi at N→∞ the cancellation is only to O(√(fi/fo))); say "to leading order".

## E. Plan and candour

- Follows from the verdict: yes (do the narrow version, defer depth/route/growing softmax). Item 3 correctly admits it feeds R3 only.
- SHOULD-FIX: sizes are given as "1 lead, ~2-3 PRs / ~4-6 PRs" with no deliverable test. Add acceptance per item: item 1 = the Gram table decides the same set as today's `coherent_reads` on the grid graphs (diff against the behaviour goldens), item 2 = per-kind diff clean against `Gen.lean` (as stated), plus a negative control (planted fault the generated rule must reject).
- SHOULD-FIX: ordering relative to the release: §7 says defer item 2 only "if the release is the priority". CLAUDE.md and todo state release focus (R1 demos, R9 coverage). Say plainly: items 1-3 are post-release unless R0's first checker is already on the release path, and name which. Also note that R0's own text says init coherence uses `coherent_reads` "in the core": item 1 may be a rewrite of an item R0 already schedules, so check duplication before opening a lead.
- SHOULD-FIX: the deletion table cannot support "deleted" claims: for class B the confidence is "medium", for C "low", and the final gain is "C0/C1/C2 ops get exponent rules and AbsInt soundness free". Make the verdict number explicit: what fraction of the 50 + 64 obligations and of the ~27k Lean lines is plausibly removed (a range with the reasoning), so the owner can price it.
- Candour is good: the verdict is negative on the posed question, the 87% unaffected figure and the "new op needs ~30 hooks" are stated plainly, and the unchecked status of own derivations is flagged. Weak spots: "nothing was run" and "(inf)/(own)" tags are announced but not used, so the reader cannot tell which §3 numbers are code-checked; and the F6/F10 "theorem cannot produce the steady reading" is a negative result about the engine's `TRAINED_ALIGNMENT` that deserves a todo/findings line, not just a table row.

## Summary (MUST-FIX)

Verified claims: 18 of 19 citations hold (Obligation.lean:22, assumptions.py:742, norm.py:131-139, formalization.md 1063/1873/2386, tests/references.py:196-204 partly, 44 kinds, R0 order, Gen.lean 895 lines). Wrong or weak: 1873 is bound to a declaration name that lives at line 2069; references.py:196-204 concerns CompleteP's imposed 1/N score factor, not H growth; tp5.md:125 does not literally say σ ≤ −fi−dz−k.

MUST-FIX:
1. Coverage counts disagree: "more conservative of sources" yet U=22 > 19; second table 19/16/9 vs 22/7/15. Reconcile or cite one source.
2. "U = no named input" contradicts the table (act, mul, score_bias, dropout, grouped list inputs); plan item 2 inherits the overstatement.
3. Undefined notation (Co, Mo, Li, Cert, Nz, hc_p, G used three ways, Z-dot, P_eff, F1..F11 used before definition): add a notation box.
4. Reliance on unseen handles (T1 §5, T2 §3/B1/§4, worked #6, audit_A D6, census §4): gloss or inline each.

SHOULD-FIX highlights: the 64 open obligations are open for missing facts, not missing lemmas (how many belong to U kinds?); §7 "items 1 and 3 behind R0's order" contradicts "init coherence is first there"; Theorem U needs hc of order p^K or Lipschitz; qk-norm E 1/m=∞ only for dof ≤ 2; Adam constant needs β1² < β2; Theorem B gives Nz only at proportional axes, so the verdict should read "nothing to U, essential to L"; add acceptance tests and release placement per plan item.
