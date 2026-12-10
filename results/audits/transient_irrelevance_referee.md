# Transient irrelevance: independent referee

Read: the material dir; origin/master 9f24a76cf9 (`onset`, `solve`, `calculus`, `assumptions`, `sde`, `claims/core`,
consumers); #670; spec v3; T5 and onset referees. Nothing run. "Model" = the exponent recurrence; "sound" = real training.

## Verdicts

| Item | Verdict |
|---|---|
| Thm A in the model | CONFIRMED; weaker than it reads (§1.1) |
| Thm A as soundness | GAP: H6 (attained minimum) and H7 (coherence corners) missing (§1.2) |
| "Degree 0" as hypothesis | CONFIRMED, read as degree 0 jointly in the gradient history (§1.3) |
| C1, C3, C4, C5, dead ReZero gate | CONFIRMED (C4 recomputed: n^{0.696c} excess for a fall by n^{-c} at (0.9, 0.5)) |
| C2 | GAP: a prediction (as R_adv says); tier 3 only |
| Class boundary | GAP: incomplete; counterexamples inside the class in §2 |
| Cor A1 | CONFIRMED (relative to a hypothetical steady-only sizing) |
| Cor A2 | GAP: true only under H6 and H7; K_S facts bear on soundness exactly where those fail (§3) |
| Candidate 2 (RESULT §4 form) | CONFIRMED with two GAPs (§4) |
| Consistency with P452 / onset referees | CONFIRMED, except T5's B2 not folded in (§5) |
| Two pre-deletion checks | GAP: needed for the code changes, not sufficient; the C2 plant gates no degree-0 deletion (§6) |

## 1. Theorem A, line by line

**1.1 In the model it is close to a tautology.** `_step_order` returns `mu + (g - sized)*0 = mu` whenever `eps_at` is
None, and `_eps_at` is None for every degree ≥ 0 step at `damping=False`. So in the undamped run that sizes ε
(solve.py:3712), each degree-0 parameter steps at mu from `on.moved` on with no ε hypothesis at all. H2 is used only
for "damped = undamped" (`_damps_nothing`) and for "ε is sized". The loop already stops at k = K+1
(`fixed_start = max(1, last)`): exactly the ≤ K+1 evaluations per bracket the "static replacement" would make.
"Bracketed" and "sized" are decidable, but only after those evaluations: at degree 0 `converged` always holds (no
feedback), so bracketed ⇔ no lower-bracket state refused, and sized ⇔ no None reading, column blocks read, `other`
settled. Class membership costs what the recurrence costs (§7 item 5).

**1.2 Soundness: missing hypotheses.**
- **H6 (attained minimum).** "ε ≤ every reading ⇒ no damping" needs the minimum reading to be a lower bound, not an O_P
  upper bound. Counterexample inside the class: T5 B2 / Ex Z. All Adam, ε sized at the CLT reading n^{-½}s, run
  bracketed; a scalar MSE loss input with a zero-limit factor makes the truth n^{-1}, so step 1 is damped by n^{-½}.
  `EPS_DAMPED_ONSET` (assumptions.py:901) says "damps no step", which is false there, and `TRANSIENT_PROPAGATION`
  (onset.py:52) itself calls transient orders upper bounds "not derived as one". Fix: add H6 to the theorem and make
  spec 3b an **allowlist** (`EPS_DAMPED_ONSET` wherever no exact order is certified, not only in the listed cases).
- **H7 (coherence corners).** Each bracket sets one coherence flag for every built sum (`built_by`); real alignment is
  per sum (K_S). A reading that rises in one sum's coherence and falls in another's is not enclosed by the two corners.
  The code knows readings can fall (solve.py:3927: "behind a normaliser the unaligned one may be the larger").
  - Candidate inside the class: a gradient (backward sum S_b) / rms(x), where x is built by a trained change through
    sum S_u (a small- or zero-init producer before a norm, B1-C2-like). The state (S_u aligned, S_b unaligned) reads
    n^{½} below both brackets at ratios n^{½} per sum, so ε damps it. It is reachable when S_b ∉ K_S at a step where
    S_u ∈ K_S (spec 5 item 3: mean-type sums with 2 ∉ K_S). Unexecuted: it needs a plant.
  - Fix, one of: (a) P1b Cor 3a's box over the coherence coordinates too (sound whatever K_S is); (b) a stated premise
    (each reading monotone in every sum's alignment, or the sums align together); (c) keep per-sum K_S.
- **ε_norm > 0 at staircase states.** `NORM_EPS_NEGLIGIBLE` (assumptions.py:2036) covers rows "at init and in training"
  only. A norm input built only by an unaligned change is width-small at a lower-bracket state: the truth is x/√ε_norm,
  while the ρ = 0 reading gives Θ(1) output and a 1/rms Jacobian, an over-read in the unsafe direction for ε.
  `eps_dominated` covers exactly-zero inputs at init only. Fix: widen the premise to every staircase state, or extend
  `eps_dominated`.

**1.3 The probes.**
- **Adam bias correction at small k: no break.** The filters a_l, b_l each sum to 1, step 1 is g/(|g|+ε), and
  |m̂/√v̂| ≤ C_m(k) = (Σa_l²/b_l)^{½}, finite at fixed k when β₂ > 0. β₂ = 0 < β₁ is a fixed-k failure (not
  "run-long"), refused by `check_betas` (claims/core.py:414). β₂ ≥ β₁² is checked nowhere; C4 needs T ≳ ln n, and at
  equality the excess is only √ln n. H4 must hold along the memory clocks (slow β₁ with a fixed β₂ breaks it as D/B
  grows) and per step for any scheduled β₂. An uncorrected v under a long clock is already refused (sde.py:1182).
- **Degree 0 is joint in the history.** After a falling reading, √v̂ holds the history maximum for ~H·ln n steps. The
  order stays mu, but the step points in the stale direction and the new gradient's share is n^{-c}·mu: a ln n window
  inside the class. "Changed = TRAINING with the current gradient" is then a premise: state it, or show the two
  directions coincide.
- **Muon / Newton–Schulz at step 1.** Rank ≤ B·P with singular ratios ≥ (B·P)^{-½} is inside the band, so the polar
  reading holds. CLT singular values (~n^{-½}) are under-stepped: the safe direction, already declared
  (`newton_schulz_band`). Check that no Muon μ row reads the lag-lifted rank at k below the lag count: under slow
  memory that is a deficit along the clock axis (safe direction, but not "exactly mu").
- **History-max readings.** They enter only the damped recurrence, which H2 never enters. The current reading is ≤ the
  history max, so sizing at current readings is conservative. Consistent with T5 Thm 6 and O10.
- **Zero-init gates:** a scalar gate under Adam takes a Θ(1) random-sign step (W-B1′, in law), Ex Z excepted; vector
  gates and LoRA B = 0 are alive at a finite K (W-B3). **Shared parameters / depth copies:** the executed sum over uses
  is ≥ each use's reading, and the `update_early` copies are in the minimum; CONFIRMED given H6. **Weight decay:**
  decoupled decay rescales an unmoved init by (1 − lr·wd)^k (exponent-invisible, init-coherent); coupled L2 into a
  normalised step is H5, stated (`ZERO_PRODUCTS`), not checked. **H3:** sound for finite-n zeros; data zeros fall under H6.

## 2. Counterexamples and class boundary

- **C1, C3** CONFIRMED (agree with onset_referee_B (a)-(d)); **C4** CONFIRMED (§1.3); **C5** a stated null set; **C2** a
  prediction about SGD and Theorem B's box, not the collapse class.
- **W-B1:** CONFIRMED by re-deriving the a/b recursion (n^{-½} seeds, growth μ, T ≈ ½ ln n / ln μ; the limit is the exact
  fixed point a = b = 0). The aligned run's `Orders.first` says "alive at 2"; only `lower.first` is None (§4).
- **Counterexamples inside "degree 0, sized, bracketed, β₂ ≥ β₁², H5":** Ex Z (H6, by T5's algebra); the coherence
  corner (H7, candidate); ε_norm at width-small staircase inputs (candidate); β₂ ≥ β₁² failing along a clock. Add H6,
  H7, clock-wise H4 and the `NORM_EPS_NEGLIGIBLE` scope to the class definition.

## 3. Corollaries and reports

- **A1: CONFIRMED.** The sized ε is `mono_min` over a superset of the steady readings; lr = mu − step_entry(P) with
  P ≥ `r.grad`; wd = 2·ratio − lr, so lr·wd is fixed. The only raise is the group-wide unsized fallback. Separately, an
  unsized ε's damped run can lift a gradient behind a divisor and trigger `_peak_holds_damped`: a refusal, not a raise.
- **A2: GAP.** "Pruning" assumes the real state is a uniform corner and that each corner reading is attained. Per-sum
  K_S creates mixed states (H7), and Task 5 items 1 and 6 (exact zeros, atoms) are exactly where a CLT reading
  over-reads (H6). True once 3b is an allowlist and H7 is stated or boxed: K_S then only removes statements or raises
  ε. The windows part: CONFIRMED.
- **Reports (user-facing loss).** Task 5 feeds `Orders.first` per cell, `NEVER_ALIGNED` → decided, ν reports, and D0's
  licence for 7(d)'s discharge of `TRAINED_RANDOM_BACKWARD_INDEPENDENCE`. There is no soundness loss (the premises stay
  stated), but Task 5 is the only decider of Candidate 2's alive/dead flag for `TRAINED_ALIGNMENT` directions (W-B1:
  aligned run alive at 2, lower run never, truth dead). Task 6 gives rates; W-B2(ii) shows HP drift at
  (T, n) = (1e4, 1e4), which a three-valued flag loses. Readers of per-step `Orders`: `tp/compare.py:174, 457-464`,
  `provenance.first_steps` (:1270), `solve._peak_onset` (:3935), `validate.first_step*`, `bounds._unbuilt`,
  `step_damping`. Certificates read none of it.

## 4. Candidate 2

- (E) under S_T: CONFIRMED in the model; in the collapse class S_T holds at fixed T given β₂ > 0. ε-at-minimum Adam's
  rescaled update tends to sgn, outside the literal Master Theorem (TP4b.tex:1422 "likely"): agreed, a SKETCH.
- **GAP 1.** "K ≤ |state|" fails under data arrival (a row first seen at step 500): say "a finite, data-set step".
- **GAP 2.** The engine cannot compute Theorem C's flag without K_S. Aligned `first` finite with lower `first` None is
  `TRAINED_ALIGNMENT`, i.e. undetermined; "dead" needs the aligned run's deficit too, which rests on
  `TRANSIENT_PROPAGATION`. So the flag is attained / undetermined / dead-in-the-model, and RESULT's "`first` = None
  carries the limit content" is wrong for the aligned run (W-B1).
- In the collapse class CLT seeds are amplified to Θ(1); dead directions are only effects whose sums never align.

## 5. Consistency

Consistent with O10 (falling steps out), T5 Thm 6 / O10.1(i) (history max only when damped), `check_betas`, matched
memory. Not folded in: T5 B2 (H6). onset_referee_B (c)'s √H concerns falling steps only.

## 6. Pre-deletion checks

Both are needed for the **code** changes only (not for dropping unbuilt spec tasks), and they are not sufficient.
- **Dump:** run on #670 as it will merge, not on master. Add: unsized groups and `EPS_DAMPED_ONSET` (H2);
  `NORMALISER_ATTAINED` sites with their staircase ε; `first` / `lower.first` = None sites (K3's depth stack); betas
  along the clocks (H4); `stepping` parameters (H5); norm inputs below n⁰ at any staircase state; Muon rows reading a
  lifted rank.
- **Plants before deleting Task 5:** Ex Z (fault: "damps no step" claimed; clean: `UNIT_LOSS_GRADIENT` /
  `EPS_DAMPED_ONSET` stated); the H7 corner, executed at two widths under Adam (fault: a step damped with ε at the
  bracket minimum).
- **C2 plant:** keep for tier 3 (O-g); it gates nothing here. **Names:** write "spec v3 §C O13–O19"; `docs/todo.md`
  O13–O19 are unrelated live items (O17 had #681 land).

## 7. Deletion list, item by item

1. **Spec v3 Task 5 except (e): APPROVE removal from the coefficient plan**, after 3b is an allowlist and H7 is stated
   or boxed. Keep (e), `trainedCltClass` with its (C6) test, and the per-cell predicate type. Re-base 7(d) first: spec
   §B also routes `alignment_steps.py`, `unaligned_sums` and the decay gate into it. Log alive/dead for
   `TRAINED_ALIGNMENT` directions as an attainment O-item, not erased.
2. **Task 6 (6a, 6b): APPROVE** once the dump classifies K3's depth stack; the cost is user-facing rates.
3. **Spec v3 §C O13–O15, O17, O19: APPROVE archiving.** O16 in part: keep coupled L2 under Adam/sign/Lion and lr·wd = Θ(1).
4. **Window code: APPROVE.** Delete `LogarithmicOnset`, `linearized_logarithmic_onset`, their tests (test_provenance
   ~948-1069) and plant refusals_3:506. Keep `linearized_log_growth_factor` / `_linearized_log_increment`
   (test_seeded:20, 51, 74; plants 502-504).
5. **Recurrence for degree-0 models: REJECT.** It is the same ≤ K+1 evaluations, and membership is known only after
   them. SGD, falling steps and unsized ε keep the recurrence, so this adds a second path. At most document the
   collapse, and keep `_damps_nothing`.
6. **#670's box for collapse parameters: not a deletion**: it changes ε on V4.1 / K3 depth stacks; diff from the dump.
7. **`Orders.first` / `fixed_point` as a flag: REJECT** (§3's readers). 8. **Dropping `TRANSIENT_PROPAGATION`'s caveat:
   REJECT** until H6 holds.
