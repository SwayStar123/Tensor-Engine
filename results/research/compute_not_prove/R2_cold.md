# R2 cold referee of RESULT.md

Read only RESULT.md and CLAUDE.md. No citation was spot-checked (none needed to judge structure; the citations the
conclusions lean on are flagged below as unverified by me).

## Must-fix

1. **Deletion list overclaims against the Lean table (§6 vs §7).** §6 says items "become decided checks" (READOUT at
   k <= 3 SGD, k <= 2 Adam, SQ smooth phi, v3 DECAY_TANGENT etc.). §7 says today Lean covers steps <= 1, Adam/nested and
   strip trapezoid are stage 5 (XL), smooth atoms stage 4 (L), and until stages 1-3 land a Python enclosure is only
   CHECKABLE. So nothing in §6 is decided today, and the Adam k = 2 and smooth-phi rows cannot be decided before
   stages 4-5. §6 must carry, per item, the stage that gates it, or be retitled "become decided checks once stage N lands".
   The same applies to S6 in §4 ("verified in Lean for the certified tier"): the tier does not yet exist.
2. **Dimension budget contradicts the inventory (§0.3, §1 row 1, §5).** §0 says D_site <= 2M(k) and deterministic
   quadrature handles D <= 5-6. Row 1 claims "yes at M <= 2, k <= 3 (SGD/Muon)". With u = k-1 = 2 and M = 2, 2M(u+1) = 12,
   above the budget. §5 itself says Adam k = 3 at M_c = 1 is already 6-D. The reason SGD escapes (finite-rank Gram
   algebra, §2.2, no integration?) is never stated at the row. Either explain it there or shrink the claim. Also row 1
   says "~3 per layer at M = 1, u = 1" while §5 says "2 / 4 / 6" for Adam k = 1/2/3: two different numbers for the same cell.
3. **The verdict ("exactly one thing") conflicts with the body.** §0 Net says computation replaces "exactly one thing".
   §6 also deletes RR open problem 9, v3 hand certificates (Task 5, MEAN_K3_DATA, DECAY_TANGENT, LOGIT), and says certain
   theorem chases stop; §2.6.3 gives an axis transfer (pair types for every M) computation itself yields. Either these
   are all the "one thing" (say so) or the sentence is false. Also "PARTIAL" is not defined: say what fraction of
   inventory rows are decided (count them: rows 1-7 partial, row 8 yes, row 9 no).
5. **Undefined terms block reading** (see list below). The worst: Q (in "Q >> n"), CHECKABLE, REP, Tier 1/2 and (MB),
   "M" (three meanings), "check shape", "data pattern", LimitIR as a name before §2.2.
4. **No stated build order or stop list in the verdict.** The owner must dig through §6-§7 to infer it. See Actionability.

## Should-fix

- **"M" is overloaded:** tokens per batch (B*P), the methods file (source list line 6, "M §1", "M §5"), and the tied set
  M in MOMENTUM (row 2), plus M(k) in §0.3. Rename two of them.
- **Sources are unreadable to the owner:** I1, I2, M, T, D, X, A1, A2, R1, R2 are "in this directory" but are cited as
  authorities (§1, §2.6, §5, §8). Fine for provenance, but key claims (D §2 witness lemma, A2 §1.5 existential top level,
  T grep of Mathlib) are labelled "PROVED ... checked by the lead" with no argument in this file. The owner cannot judge
  them. Put the 3-line argument for §2.4 inline (the whole soundness of the top level hangs on it) or downgrade the label.
- **"CONJECTURE" count carries the whole verdict.** D_site <= 2M(k) is a CONJECTURE (§0.3, §1) yet is the stated reason the
  release is "five orders of magnitude" out of reach. Say what happens if the bound is off by a constant: the verdict
  survives (M = 2.6e5 against a budget of 6), so state that robustness explicitly; it is the real support.
- **§2.6.1 asserts "Lean cannot check a probabilistic claim"** as the reason randomized certificates are excluded. That
  is stronger than CLAUDE.md supports (a measure-theoretic statement is formalisable; the objection is that the checker's
  RNG is not the object verified). Reword to the true reason (a seeded sample is not a certificate; O17 removed it).
- **§5 cost is dimensions and node counts, not cost.** The task asked cost per release model. No wall time, flops or
  memory for the M_c = 1 reduced check (even a rough one), so the owner cannot tell if building it is cheap. Add one
  column, or one sentence ("seconds in Python oracle; Lean checker cost unknown").
- **§5 premise lists are "ESTIMATED" and goldens were not read.** Fine as disclosure, but the table then states
  "Deterministic certified feasible" per model as if firm. Mark the column ESTIMATED too.
- **Kimi K3 row** has "batch not verified", "scan length 1": the row decides nothing and is mostly assertion. Compress.
- **Soundness (§4) lists S3 as "QUOTED ... the lead did not re-read it".** The conclusion's linkage to the Lean AboveP
  form depends on it. Acceptable only if the owner is told this is the load-bearing unverified link. Put it in the verdict.
- **Row 9 of §1** (UNIFORM_MARGIN etc.) says "computable? no" but the verdict says "every premise splits into (L) and
  (U)". Those have no (L). Fix the sentence in §0.
- **§9 is an empty placeholder.** Remove it (R1/R2 are separate files) or fill with dispositions after this pass.

## Note

- Consistent and well-judged: refusal enum (§2.1), refusing sampled credit (§2.6.1), "STRADDLE or ZERO is a refusal,
  never evidence", per-pattern data rule, honest Python-twin rule in §7. Verdict direction (PARTIAL, does not reach
  release) is supported by §0.3-0.4 and §5, and no section contradicts that direction.
- The strongest, most actionable finding is buried: isolated zero at c0 (findings_log 2026-10-31) is decidable only by
  an enclosure; RR 6.1a says no a.e. theorem can. Lead with it.
- Underclaim: §0 hedges "feasible" yet §5 plainly says for all three release models the check is a reduced program that
  "decides nothing about the shapes they run at". Put that sentence in the verdict; it is the answer to the owner.
- O-7 (population limit M -> inf) is the only research item named and is a conjecture with a known partial refutation
  (RR E3 Thm 2); the file should say it is a bet, not a plan.

## Undefined or late-defined terms
- Q (Q >> n, "v3 (C5)"): never defined. Tier 1 / Tier 2, (MB): never defined. REP, S5: undefined. CHECKABLE / Rung:
  used in §2.6 without definition (CLAUDE.md does not define it either).
- check shape: used in the title question and §0 before §2.1 gives (B_c, P_c, L). data pattern / coincidence pattern /
  label partition: only gestured at in §1 notation. LimitIR: first named in the §2 heading.
- WB, PL, CF, SQ: defined in the §1 key, after the verdict that uses "WB" only in §2. (L)/(U): defined in §0 (ok).
- u: defined in §1 notation (u = k-1) but §0.3 uses M(k) with k. Reconcile.
- Not defined at all: c0, GRAM pivot, NA / NA0 / ATOM, STRADDLE, OuterNonlin, zeta (readout row), Gamma_k, AboveP, ZERO
  vs SIGN credit, "tied set", Beta, NZ/BAND, "tp parity ledger", "support semiring", "class balance".

## Required-content check
- Premise table: present (§1), has all five columns, plus (U). Good. Missing: a count of premises and a column of
  verdict status today (decided / checkable / blocked on stage).
- Design: §2 present and clear. Soundness: §4 present, honest about non-implications. Cost: §5, dims only.
- Deletion list: §6, overclaimed (must-fix 1). Obstructions: §8 present but repeats §0.1-0.5 and §4 "does not imply".
- Composition with Lean core: §7 present, staged with sizes; good, but not tied to which premises each stage unlocks.

## Actionability
Owner can infer: (stage 1 first = zero/sign report, cheap, in core); stop dichotomy rounds aimed at c0; start O-7.
Missing: (a) explicit "build first" with the first premise decided and its expected Lean size; (b) which existing
Stated premises get re-worded when stage 1-3 land, today; (c) a stop list stated in the verdict, not §6; (d) what the
M_c = 1 reduced check is worth to the user (does it change any shipped coefficient's status? name one);
(e) a go/no-go: is stage 2-3 worth building when it decides nothing at release shapes? The file never answers; it must.

## Bloat (374 lines; target < 300)
- §8 duplicates §0.1-0.5 and §4 "does not imply": delete §8 or fold §0.1-0.5 into it (-20).
- §6 "Not deleted" duplicates §0 Net (-12). §0 "Net" list likewise.
- §2.6 and §3 overlap on data object / fixed vs fresh batch (merge, -15). §3 T3 bullet block is long.
- §5 notes and Kimi row; §9 placeholder; §2.3 per-node list partially restates §7 stages (-15).
- Source and label preamble (lines 6-17) can be half the size.

## Verdict
1. Direction is right and supported: PARTIAL, decider at tiny shapes, nothing at release shapes. No self-contradiction
   on direction.
2. Overclaims: §6 "become decided" ignores that Lean covers steps <= 1 only; D <= 6 budget contradicts M <= 2, k <= 3.
3. Terminology is the main readability failure (Q, CHECKABLE, REP, Tier, M x3, check shape).
4. Missing a go/no-go and build-first line; cost lacks time or memory.
5. Cut about 80 lines (§8, §6 not-deleted, §9, §2.6/§3 merge) and fix the must-fix items before it is acted on.
