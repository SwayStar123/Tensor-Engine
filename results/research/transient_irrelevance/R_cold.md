# R_cold: cold referee of RESULT.md

Read-only, by hand, nothing run. Read RESULT.md first, then master `onset.py` (`_step_order` 892-905, `_recurrence`
1179-1277, `peak_gradients` 1098, `_damps_nothing` ~917, `Orders.first/fixed_point` ~777-815), `solve.py`
(`labelled_eps_readings`, `eps_readings`, `size_eps`, `_peak_sized_steps`), spec v3 (`origin/pro-answers`), A2 and R_adv
where they feed a number, and `TP4b.tex` lines 200, 1066, 1380, 1422, 1490 (all as quoted).

## Verdict: ACCEPT WITH CORRECTIONS

The core argument holds on the code. The undamped sizing run (`orders(..., damping=False)`, solve.py ~3712) gets
`eps_at = None` for every degree >= 0 step, so ε is sized from a run in which ε plays no role. Hence not circular.
`_step_order` returns exactly `mu + (g - sized)*0 = mu` whenever `eps_at is None` or `eps_at.le(g)`, and `size_eps`
enforces ε <= every reading (`mono_min`). No path gives an update above mu for a degree-0 step (the damped branch adds
`(g - max(g, eps))*damped <= 0` for `damped >= 0`). Note this makes Theorem A's claims 1, 2 and 4 near-definitional for
degree 0: the content is H2 (all ε sized, run bracketed) plus `_damps_nothing`. Say so (SHOULD-FIX 1).
The problems are in the falling-step clause, in several deletion recommendations, and in a few unqualified sentences.

## MUST-FIX

1. **"Exactly mu" is false for the matched-memory falling steps that §0 and H1 put in the collapse class.**
   `_step_order` for degree d < 0 with `eps_at = sized <= g` returns `mu + (g - sized)*d`. Since g >= sized and d < 0
   that is <= mu, strictly below wherever g exceeds the sizing gradient, so the state is not σ_k. Also, for falling
   steps `_eps_at` reads ε even undamped (docstring: "always for a falling step"), and `eps_readings` sizes them as
   `size if all(size.le(g) ...)`: that is a self-consistency check against a run that already uses ε = training
   gradient, not sizing before the run. Matched memory is also #670, not master.
   - §0 replace "- matched-memory falling steps." with: "- matched-memory falling steps (#670): their update is at most mu, so
     they give no overstep, but their states are bounds, not the staircase; they are not in the collapse."
   - §3 Claim item 2 replace with: "Each degree-0 q in the cone has update order exactly mu_q from τ_q on. Each
     matched-memory falling q has update <= mu_q (equal only where its reading equals its sizing gradient). Neither oversteps,
     and the run converges at K+1."
   - §3 H1: delete the "Alternatively ... falling step" sentence from H1 and list it as a separate hypothesis (H1f) used
     only for "no Overstep", not for "state = σ_k".

2. **"proven 0" misreports A2.** A2 line 170: 0 rows are *proven*, because no text gives one; 51 of 63 are UNKNOWN, the
   Muon/hyperp/ngpt per-row counts are UNKNOWN, and 5 are candidates. §1 table row 1, last column, replace with: "none
   shown (no text decides; 12 attention rows hand-derived as the init-scale steady min; 5 candidates (attnres zero-init
   `read_*`); 46 undecidable from text; Muon/hyperp/ngpt rows not counted)". Same for the `EPS_DAMPED_ONSET` row ("0:" ->
   "none shown:").

3. **Release membership is asserted, not established, and A2 contradicts the #670 deletion rationale.** §0 says "on the
   class that holds the release models", but §1 says they are UNKNOWN by count, H2 is unverified, and A2 lines 204-209
   report #670 already falls back to the "upper order" on DeepSeek/Kimi depth stacks (`NORMALISER_ATTAINED`: "the corners
   reach no finite state"). Under the spec's own rule (§0 "ε rule", Task 3: upper-only readings are never sized at) that
   is exactly a case where H2 can fail or where an exact staircase reading would be lower than the upper one. So §6 "not
   needed for degree-0 cones" is a coefficient-changing replacement there, not a deletion.
   - §0 replace "on the class that holds the release models" with: "on the class that the release models are expected to
     be in (degree-0 Adam/Muon; H2, H4, H5 are not yet checked on them: §7 O-a)".
   - §6, #670 bullet, append: "On DeepSeek/Kimi depth stacks #670 currently falls back to the upper order (A2); replacing it
     by staircase readings can lower their ε. It is a change to be diffed in O-a, not a deletion."

4. **`linearized_log_growth_factor` has a live consumer that §6 misses.** §6 says `seeded.py:5` mentions it "only in a
   docstring". `tests/test_seeded.py` imports it (line 20) and calls it at 51 and 74 as the λ fed to `escape_steps` and
   `momentum_log_growth`; `seeded.py` docs it as its no-curvature λ and `linting.py:535` uses `seeded`. It is a
   seeded-escape eigenvalue (executed bilinear pair), independent of the width-window use. Replace the bullet's first
   sentence: "`onset.LogarithmicOnset` and `linearized_logarithmic_onset` (window coefficients): delete with their tests in
   `tests/test_provenance.py` ~953-1069 (these call the log-onset function at 953, 998, 1069 as well as the factor) and
   plants `refusals_3.py` 506. `linearized_log_growth_factor` and `_linearized_log_increment` are seeded-escape code
   (`tests/test_seeded.py` 20, 51, 74): keep them or move them to `seeded.py` first; their plants (502-504) stay."

5. **"`first` = None ⇔ dead at every fixed T" is false as coded.** `Orders.first` returns None also when the run is
   `not converged` (cut run), i.e. a refusal-like unknown, besides exact zero and width-growing deficits. §3 Theorem C (N),
   §6 (`Orders.fixed_point` bullet, Task 6 bullet) and §7 item 8 use the equivalence. Replacement in §6 `Orders.fixed_point`
   bullet: "reduce to a three-valued flag per parameter: attained at a finite static step / dead at every fixed T (exact
   zero, or a deficit closing only after a width-growing number of steps) / unknown (run cut, `not converged`). Only the
   second is Theorem C's `first` = None."

6. **Task 5 / Task 6 deletions need their dependencies and the "reporting" label corrected.**
   - Spec v3 §B: `5a → 5c-Python, 5d, 5e, 7(d)` (`trainedCltClass`, per-cell predicate type) and `5d → 7(b)`. §6 deletes
     Task 5 yet keeps 7(d) (and 7(a,c,d) "keep"); 7(d)'s discharge of `TRAINED_RANDOM_BACKWARD_INDEPENDENCE` is built
     on D0 (ii)/(C1)-(C6), which Task 5 supplies. Add to §6: "7(d) depends on 5a's `trainedCltClass`; either re-base it or
     keep that part of 5a."
   - Task 3b is kept, but its exact-order rules use k = 2, 3 alignment/atom facts ("from step 3 a memoryless reader of an
     atomic source", Task 3 Decision 3b); those are K_S facts. Add: "3b's step >= 3 clauses use K_S; list which survive."
   - §1 labels 5, 6a, 6b, 7 "class S (reporting)", but Corollary A2 (§3) says K_S and windows can raise ε toward E1 and an
     SGD lr toward steady, i.e. move coefficients (upward). Replace §1's "are reporting (class S)" with: "do not affect
     soundness; they can only raise ε / SGD lr (Cor A2); on release models their lines say no coefficient moves". In §6
     Task 5, replace "it can only raise ε ... and its own release line says 'No coefficient moves'" by "deleting it forgoes
     those raises on non-release graphs (sound, not maximal); on release models its line says no coefficient moves".

7. **§0 transfer sentences state conjectures and sketches as facts.** §4 itself marks: Prop M (alive set monotone in ε)
   CONJECTURE for divisors and falling steps; the absorbed over-step converse CONJECTURE; the ε-at-min Adam/sign/Lion/relu′/
   top-k scope only a SKETCH (P2a Lemma E); and an exception where deficits enter the limit (normaliser divisor with damped
   numerator). §0 paragraph 3 omits all of it. Replace §0's "On transfer ..." paragraph by: "On transfer (§4), under the Master
   Theorem's hypotheses and strong stability (S_T), the fixed-T width limit depends on transients only through which
   directions are alive (Boolean closure, needs generic constants) and through randomness; deficits only change rates,
   except at a normaliser divisor with a damped numerator. No step-independent lr, multiplier or wd exponent revives a dead
   direction (proved for degree-0 and gradient-linear steps by P2a Thm 4; the ε-monotonicity for divisors and falling steps
   is a conjecture, and the engine's ε-at-min Adam is outside the literal Master Theorem, covered by a sketch)."

## SHOULD-FIX

1. State plainly in §3 that Theorem A is a statement about the engine's model (self-consistency of the exponent recurrence),
   not about the training dynamics: H4/H5 and the unchecked `Grafted` sign carry the soundness load and are not checked by
   code. The sentence "engine arithmetic ... update = mu at an n^-1/2 first gradient" is right but easy to over-read.
2. §3 H2: the all-or-nothing unsizing is a global, not per-cone, event (`size_eps` returns `names` on any refusal; R_adv C1.6).
   Deleting the recurrence "for cones in the collapse class" is therefore not local: a tier-3 parameter elsewhere in a mixed
   derivation (SGD group + Adam group) makes the sizing run refuse and unsizes the Adam cones. Add to §6 that the
   recurrence deletion is per derivation (all trained parameters in the class), not per cone.
3. §6 first bullet lists `Overstep for degree 0` and "`_damps_nothing`'s second run" as unnecessary. `_damps_nothing`'s
   check (ε <= every met gradient, both brackets, layer copies) is the sound refusal for non-`mono_min` sizes (falling steps,
   envelopes); keep the check even if the second recurrence goes.
4. §6 Task 6: spec v3 names K3's depth stack as the candidate whose `first` is None (Task 6 release line). By Theorem C that
   would be a direction dead at every fixed T on a release model. §0/§7 should flag it as a release-relevant finding to be
   checked in O-a, not only as "windows are rate reports".
5. §2 verdict (1) says "true ... for degree 0 under (H1)-(H5)" but H1 includes the falling clause (see MUST 1); reword after
   fixing.
6. §5 item 1 and §3 "What it removes" both rest on C2; R_adv shows it is a prediction with a competing prediction. §3's
   "B1's C2 corner is simply σ_1" reads as settled; add "(prediction, O-a plant)".
7. §1 "Only three paths": `alignment_params` feeds a coupled-L2 decay's rule with the gradient's alignment status
   (onset.py 832-846). That is a statement attached to a coefficient rule, not just reporting; list it as a premise path.
8. Line 11 admits an empty `python` heredoc was started; fine, but "Nothing was run" should read "nothing was run except
   one empty interpreter session".
9. §6 numbers "37/39, 81/83, 58/60" come from #670's PR body via A2 (not from a derivation dump); cite A2 line 204.

## Checked and fine

- §1 numbers 88 sections, 22 per optimizer, 63 Adam rows, 12/5/46 split, 10 SGD lr rows in 2 sections, 8 `readout_stack*`
  sections: all match A2 (apart from the "proven" wording).
- §1 path table matches `labelled_eps_readings` (both scales, layers, slices, every step of both brackets) and
  `_peak_sized_steps`/`peak_gradients`; `orders()` with `peak=None` calls `peak_gradients` (onset ~1072), so a peak refusal
  reaches every caller, as stated.
- Corollary A1: lr <= steady-only (peak starts at `r.grad`), ε <= steady-only (`mono_min` over a superset), wd = 2·ratio − lr;
  unsized fallback is the only raise and is group-wide. Matches R_adv C3.
- Paper anchors: TP4b.tex 200, 1066, 1380, 1422, 1490 read as cited (fixed training time; initial scalars to 0; "unfaithful";
  relaxation to relu/sgn only "likely"; stable-during-training definition).
- §0 versus §§1-7: the first paragraph is a fair summary of the staircase collapse, of Theorem B's one-extreme claim and of
  the deletion list, except for the points above (items 1, 3, 7). The final bullet "K_S, windows, ν masses ... never needed
  for a sound coefficient or refusal" is correct about soundness; it must not be read as "never moves a coefficient"
  (MUST 6). "Task 3b is the one exception" is consistent with §3 A2 and §7 item 5.
