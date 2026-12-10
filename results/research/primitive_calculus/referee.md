# Referee report on `RESULT.md` (cold read first, then sources; nothing run, master b544cda399)

## Verdict

Fund stages 0-3 now; do not fund 4a (the Lean-heavy coherence core) as sized until it is re-costed and gated. The report's
core finding is sound and candid in its obstructions (§7): a single `Ein`-centred definition derives the structural
hooks (labels, counts, reads, layout, zero trio, key/floor facts) and the coherence verdicts the Gram designs cover,
and the sixteen engine findings are real (all eight I re-read at the cited lines say what the report says). But the
headline numbers are not the "adjudicated" ones they claim to be. The constants share is Moment A's undiscounted figure,
premises are double-counted, the Lean cost is understated by about 2x, the per-op saving mixes denominators, "net Python"
is stated two different ways, and the report asserts that a referee's MUST-FIX items "are applied" before any referee
existed. Corrected, the answer is **about 3.7k of 8.5k audited hook lines (≈43%), ≈4.3k of 12.4k hook-plus-rule lines
(≈35%), ≈22% of 19.9k**: the same "a third, not most" conclusion, with about 10% fewer derived lines.

## MUST-FIX

1. **`RESULT.md:6` claims "`referee.md` (cold referee; its MUST-FIX items are applied)".** At the time of writing it
   did not exist. Delete the clause, or add it only after the items below are applied. A funder reading it would assume
   an independent check already happened.

2. **Premises are double-counted (§1 row "stated premises" and §4).** `audit_structure.md:124,139` puts the
   `own_stated / upstream_stated / post_solve_premises / certificates / param_stated` hooks (247 lines) inside G4's
   2,687, and its G4 estimate (`audit_structure.md:233`) already includes "premises attachment ~40%". `RESULT.md:47` lists
   them again as a separate 247-line row with ≈90 derived. Summing the table's totals gives 8,900, not the ≈8.5k of §0
   (1,288 + 2,123 + 5,241 − 100 = 8,552). Correction: drop the premises row (or mark it "inside G4"), remove its 90
   derived lines from the 4.1k.

3. **Constants share is taken from the most optimistic designer, undiscounted.** §1 rows 2-3 give 400-500 + 250-350 =
   650-850 of 2,123 (31-40%; midpoint 35%), while §0 says "≈30%". The sources: audit 370 + 120 = ~490, **23%**
   (`audit_constants.md:148-150`); Moment B 575, 27% (`design_moment_B.md:~200`); Moment A says 25-30% at
   `design_moment_A.md:11` and 34-39% (730-830) at `:134`. The report's range is Moment A's `:134`, which the
   adversary never discounted (`adversary.md` last section lists A ~35%, B 27%, audit 23% as disjoint denominators). The
   first-step row alone (400-500) exceeds the audit's 372 for the whole hook set. Also, per `audit_constants.md:90` and
   `adversary.md` item xiii, `first_step` is diagnostic only, so most of this derived mass is off the coefficient path.
   Correction: constants ≈500-600 (23-28%); say so in §0.1, and keep Moment A's 35% as the stated upper bound.

4. **G4 and G3 exceed the audit's own calibration.** G4 derived "≈1,000-1,300" (37-48%) vs the audit's calibrated ~35%
   (≈940) and the structure designer's 57% (`design_structure.md:213`); the report notes `run` "moves into definitions, not
   saved" yet keeps the range above 940. G3 300 (65%) vs the audit's 50-60% (≈255). Correction: G4 ≈940, G3 ≈255. With items
   2-4 the derived total is ≈3.6-3.8k (not 4.1k); the sum of the §1 midpoints is actually 4.37k before overlaps (≈4.27k
   after), so even the table's own rows do not add to the stated 4.1k.

5. **"Thirteen engine findings are confirmed in the code" (§0.5) does not match §5.** §5 lists 16 rows (E1-E16) under a title
   "confirmed in the code by the adversary". The adversary's Part 2 checked 13 claims (i-xiii) of which one was refuted
   (viii, `base_gain`) and one is a non-finding (xiii, `first_step` off the path): 11 findings confirmed (E1-E7, E8-E11;
   E12-E16 come from the audits). §0 "4 + 2 + 2" accounts for 8. Correction: "eleven confirmed by the adversary, five more
   from the audits (each re-read by me)"; account for all 16.

6. **Internal contradiction on timing.** §0.5 says the findings "are fixable now, without the calculus"; §6 stage 0 says
   "E6-E8, E11 wait for stage 2". E8 is the one direct coefficient-path bug (attend is `unit_constant`,
   `attend.py:60`; the gauge is `1/y[0]`, `torch_model.py:358`). Its fix is small and already half-present: `attend.first_step`
   computes the key-centred law (`attend.py:276-283`, `classified(...)`) while `predict` reads the uncentred RMS stored
   by `softmax.predict` (`softmax.py:209-213`) and `contract.predict` returns ρ = 0 (`contract.py:304`). Correction: move E8
   to stage 0 (pass ρ and the centred RMS through `ctx.notes`), likewise E6 (closed form in `design_moment_A.md:100-101`);
   leave only E11's certified quadrature for stage 2, or retract §0.5's "fixable now".

7. **"Net Python" is stated two incompatible ways.** §0.2: "Net lines are roughly neutral". §4/§0 table: "net Python ≈ −1k
   to −3k". The −1k to −3k exists only if stage deletes (§6 sums to 6.2k) count helpers outside the hook set (≈2k:
   `constants.py` 383, `provenance.py` ≈600, etc.) against 0.5k definitions + "3-4k Python". But the structure design alone
   adds ~0.53k definitions + 2.9k Python (`design_structure.md:214`), before the Gram glue and the certified-evaluator
   searcher, so 3-4k is the structure design's figure, not the total. The adversary's own arithmetic (`adversary.md:54`) is
   "neutral". Correction: hook lines net ≈ −0.2k to −0.7k (4.3k derived − 0.5k − 3.5-4.5k); with helpers ≈ −1k to −2k; state both
   once, state the Python adds as ≥4k, and list the intentional golden changes separately (see SHOULD 5).

8. **Lean cost is understated, and no offset is given.** §0.2 says "≈5-15k Lean". Components in the report's own sources:
   4a ≈11k (`RESULT.md:206`), Gram B 2.2k exec + 9-11k proof for coherence alone (`design_gram_B.md:243`; items 3-4, Jet and Sym
   ≈4.4k, are 4b), moment evaluator 4-5k (`RESULT.md:142`), `Core/Defn` + reads composition + key/scalar domains ≈1k
   (`design_structure.md:215`; stage 3's own size is never estimated). Sum for stages 1, 2, 3, 4a, 4b: **≈20k+**, with proofs
   dominant. The previous round put per-primitive Lean at ≈46k (27k rule-specific, `rules_from_master_theorem/census.md`); the
   report never says what Lean this replaces (`Rules/Gen.lean` shrinking, `KindSound` obligations) or whether it adds on top.
   Correction: state ≈20k+ and the Lean deleted (or "none identified").

9. **The per-op saving mixes denominators (§0.2).** "≈120 hook lines + rule text → ≈15 + ≈45-60 residue" is G1-G4 only
   (5,241/44 = 119; residue 2,010/44 = 46, `design_structure.md:9,213`). The coherence and constants hooks (3,411 lines) are not in
   the 120. On the report's own figures: ≈195 hook lines per kind today (8.5k/44); residue ≈100 per kind (4.8k/44) + ≈12
   definition lines ⇒ ≈110, a ≈40% cut per new op, and the residue (premises, refusals, gains, P_eff, bounds) is the
   per-op expertise. Correction: restate on the all-hooks basis.

10. **Stage 4a is overclaimed as "the highest single value ... the certified-derivations blocker" (§6 last para).** Per
    `docs/findings_log.md:6-14`, init coherence is one of six families **each necessary** for any coefficient to certify
    (desideratum coverage, init coherence, propagation share, update attained, rank, structure); no coefficient certifies
    on 4a alone. The earlier blocker count lists 157 floor-bound reads against 56 init-coherence reads
    (`findings_log.md` 2026-12-09 "Duals over the rows ..."). `docs/todo.md:36-48` asks only for "`coherent_reads` in the core";
    a verified port of the shipped decision on the bound graph would satisfy it at far lower cost, and
    `findings_log.md:47-53` shows the shipped CLT default is the unsafe part (E2/E3 in stage 0 fix that). The report
    never prices this narrower option, and 4a also depends on stage 1's IR (words need `Ein` labels), so R0's init-coherence
    blocker is gated behind stage 1 plus unproved fixes (b) and (f). Correction: "necessary, not sufficient; one of six; the
    narrow option costs X; the full κ calculus is justified by single-source and safety, not by R0 alone".

## SHOULD-FIX

1. **Headline mixes three denominators.** "About a third" matches none of 48% (audited hooks), 38% (hooks + rules, 12.4k),
   23% (modules). Quote one primary (hooks + rules) and give the others as footnotes. The 12.4k itself is right (census
   11.3k method lines + 1.1k rule text).
2. **E7 is a stated assumption, not a hidden bug.** `route.py:714-715` comments "uniform: the stated assumption" and
   `SPREAD_ROUTING` states it; `route.unit_constant = False` (`route.py:408`). E6 likewise reaches the gauge only through
   downstream `unit_constant` ops (act, attend). So "four on the coefficient path" is two direct (E8, E11) and two
   constant-level downstream (E6, E7). The ≈6% RMS figure for E7 is a hand estimate (`design_moment_A.md:111`, N = k = 2, i.e. no
   selection); label it (inf) as the table does, but do not feature it.
3. **§1 first column mixes census approximations with audit-measured totals** (execution "≈1.7k" vs 2,687; keys "≈0.6k" vs 465;
   Lipschitz "≈0.7k" vs 1,560). Use only measured totals.
4. **§2.3 heading "Exact finite-width transfers"** contradicts adversary MB3: A1/A2 also enter m4 and the coupling Γ, so the
   "exact" statements hold given an `Iso` input. Rename "exact given an Iso input; A1/A2 stated".
5. **Behaviour changes are not separated from replacements** (adversary S1, `adversary.md:54`): norm Lipschitz up to 2× looser
   without the `nrm` summary (D10), `base_counts` on 40 more kinds (E13 `def base_counts` exists on 4 kinds only), dtype floors,
   `KeyRestriction.empty`. §6 stage 1 says "assert derived = shipped on all 44 kinds, then delete" and "derivation goldens
   change" in one cell. Add a list of intentional differences with their golden shards.
6. **"≈480 if the two open proofs fail" (§1, §7.1) has no stated basis.** The 480 is the audit's "Gram proper" figure
   (`audit_coherence.md:168`), which excludes index algebra (307) and the AD template that survive a failed overlap lemma.
   Derive the fallback or drop the number.
7. **"Safe by construction" and "no twin" need scoping** (§0.2, §2.3). They hold for decisions made in Lean `Core` with an
   OPEN default. They do not hold for (a) fixes (b) and (f), unproved; (b) the gauge multipliers, which §1 row 3 puts in
   "cert-Py" with a stated libm premise, i.e. the coefficient path is not in the core; (c) faithfulness: §7.8 moves the trust root to
   the matcher and `executes_as`, which the adversary showed a sampled differential misses (E10).
8. **Obstructions missing from §7:** two views, limit vs exact Supp (B5); dropout / Bernoulli-mixture laws (B6, MB6, MA6);
   optimizer polar/Muon updates are outside the term language (A5, S7; say "out of scope"); fixed-size groups (qk-norm
   head_dim, MLA latent) appear only in §3's gaps but are a genuine O(1) error source (MA2, ≈10× cost).
9. **No decision gate.** Add the cheapest discriminating experiment (stage 0 plus stage 1 on six kinds: linear, norm, attend,
   route, delta_rule, act, "derived = shipped" on the derivation goldens) and a stop rule for 4a ("if (b) and (f) are not proved in
   N weeks, coherence derives ≈480 and 4a is not worth ≈11k Lean").
10. **Gram merge.** I found no hidden disagreement: Gram B's word domain as exact core with Gram A's exponent table as the
    quantitative layer matches both designs, and the adversary's A1, A3, B1, B2, B3 fixes are applied at §2.2 (a)-(f). Two
    gaps: Gram A's Isserlis/Gaussian-conditioning proof cost (+1,200 lines, the "hard part", `design_gram_A.md` §7) is not
    carried into 4a's size, and the designers' 83-85% coherence coverage is replaced by 750-900 without saying which discount
    was used. For moments, Moment B's `Iso` law and Moment A's evaluator are merged compatibly. 4a also omits `Core/Phi.lean` (Γ_φ checker, `design_gram_B.md`) which `Co(φ)` parity needs.

## Verified correct

- Audit totals: coherence 1,288 (`audit_coherence.md:8`); constants 2,123 (`audit_constants.md:62`); G1 1,560, G2 529, G3 465,
  G4 2,687, sum 5,241 (`audit_structure.md:13`). The "≈1.2k first-step" row is the family 1,142 + 44 + 21 + 14 + 23 = 1,244; 2,123 − 1,244
  = 879 ≈ 880. Overlap ≈100 is plausible (`eps_moment` 43, `capture_write_*` 26, `base_gain` 22).
- 12.4k = 11.3k method lines + 1.1k rule text (`census.md` §4); 4.7/12.4 = 38%; 4.7/19.9 = 23.6%; 6-7k/19.9k = 30-35%;
  the 4.7k is 4.1k + 250 (exponent class A) + ≈370 (`rescaling` 111, `carried` 129, `keeps_entries` 130).
- E1: `contract.py:266` returns `{}` after a Contraction whose verdict may be CLT; `linear.py:440` `return {}`;
  `delta_rule.py:755` returns `par_mul(s["v"], gates)`, dropping q and k; `mix.py:428` keeps `par_mul(xs[0], xs[1])`.
- E3: `provenance.py:1082` records only if the mean is SHARED; `position_reduce.py:176-182` records coherent unless ZERO.
- E8: `softmax.py:209-213` stores RMS and visibility only; `contract.py:303-304` ρ = 0.0; `attend.py:60` `unit_constant = True`;
  `torch_model.py:352-359` `op_scale = 1/y[0]`; comment `attend.py:279-283` states the centred/uncentred split.
- E9: `norm.py:430-436` no-step path returns `self.floored(op)`, dtype test only on the step branch; `floored`
  (`norm.py:507-510`) is `default_eps or eps != 0` with eps defaulting 1e-12; `route.py:650-663` same shape.
- E10/E14: `fused_reference.py:66-68` fills all-hidden rows with 0; `softmax.py:232-236` refuses a fully masked row as NaN
- E12: `act.py:266-272` grid 0.01 on [−8, 8]; two sign changes inside a cell give `zeros == 0` ⇒ `math.inf` (the unsafe direction);
  consumed via `norm.py:1066`.
- E13: `def base_counts` exists in `base.py:576` plus `depth_read.py:248`, `linear.py:494`, `route.py:532`, `shortconv.py:146`
- Adversary top-5 are all addressed: A1/B2/B3 by fixes (a), (b), (f) (§2.2); MB1/A2 by `Param` identity plus fix (e) and §7.2;
  MA1/MB3 by the `limit`/`finite-N` typing and §7.3; S2 by §7.8; B1/A3 by fixes (c), (d).
- §3 worked derivations agree with the designs and adversary (E6 gap (2/n)t(1−t), E7 `SPREAD_ROUTING` guard refutes Moment A's
  "unguarded", E8 O(ρ_k), `Dependence()` ambiguity left unresolved as in the adversary's contradictions list).
- R0 does call for a core `coherent_reads` (`todo.md:36-48`; `findings_log.md:47-53`), so 4a is the right shape of R0's
  init-coherence item; only the "highest single value / blocker" strength is wrong (MUST 10).
