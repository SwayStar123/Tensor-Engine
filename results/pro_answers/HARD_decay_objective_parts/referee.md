# Referee report: `HARD_decay_objective.md`

Independent review, 2026-11-24. Read only: no pytest, Lean, training or derivation was run. Table numbers were
recomputed from `HARD_decay_objective_scripts/out/*.jsonl`; paper quotes were checked against `docs/papers/*.md` and
the four fetched TeX trees; engine claims against master `7c59478` and `origin/cl-fix-postnorm`.
"doc:N" is a line of `results/pro_answers/HARD_decay_objective.md`. The `LONGRUN_TABLE` placeholder is ignored.

Verdict: the paper survey, the engine reading and the table arithmetic are mostly sound. The theory section
overclaims in four places that carry the recommendation, one formula that goes into the proposed `Stated` text has
the wrong sign, and section 6 leaves out the rows that cut against the recommendation. Not mergeable as is.

## MUST-FIX

**M1. Proposition 3 does not show "P on the stream is T"; it shows it only at alpha = 1/2 and along width.**
doc:208-214 derives `d_net = L^(1-k) * d_copy` with `d_copy = L^(a-b)`, `b = 1`, `k = 1/2`. With branch multiplier
`L^-alpha` (`a = alpha`) that is `d_copy = L^(alpha-1)` and `d_net = L^(alpha-1/2)`. So `P_net = T` only at
alpha = 1/2. At alpha = 1 the held init sum is `L^-1/2`, `P_net = L^(+1/2)` (infeasible) and it is `P_copy` that
equals T. T is therefore not "P at a fixed locus". Affected:
- doc:12-13 ("measured on the stream after the copies are summed, is this rule (Proposition 3)");
- doc:14-16 (the per-step reading "is the same comparison made before the sum");
- the `P_net` column of the table, rows doc:73, 75, 78 (alpha = 1 rows are `L^(1/2)` along depth, not 1);
- doc:315 (`P_net = T`);
- the proposed CLAUDE.md step 6 wording, doc:334-337.
An inequality version ("the decay's stream displacement is at most the update's") does hold at every alpha in
[1/2, 1] and may be what is meant; it is not what is written.

**M2. Sign error in the transfer window, in three places including the proposed `Stated` text.**
doc:247 gives the crossing time `t*d = rho ln(X/X_0) + ln(1/Pi_0)`, and doc:249 the range
`X/X_0 <~ (Pi_0 e^c)^(1/rho)`. Both say the remnant dominates while `c + ln(Pi_0) < rho ln(X/X_0)`.
doc:23, doc:314 and `DECAY_BOX` (doc:349-350) write `c + ln(1/Pi_0)`. The two differ by `2 ln Pi_0`.

**M3. Theorem 2 is an upper bound; "does not transfer" and "the radius falls as X^-rho" are not proved, and the
document's own run contradicts the stronger reading.**
The Lemma (doc:239) is correct. What follows from it is `|W| <= s (a^t + Pi)`. doc:24 ("the group's radius falls as
`X^-rho`"), doc:248-249 ("its tuned `c` does not transfer over the range ...") and `DECAY_BOX` (doc:349-351) need
the learned part to sit at a size-independent fraction of the box, i.e. updates coherent over `1/d` steps. That
premise is not stated, and it is the engine's own open `K_a` question (doc:321).
- At `c = 1`, 400 steps, post-norm gains: base `lr*wd = 1/400`, so `Pi_0 = 1e-2 / 2.5e-3 = 4`. By doc:248-249 this
  base "is not in the limit's regime at all" and should not transfer below ratio `4e = 10.9`. Measured radius under
  T: 0.372, 0.345, 0.365, 0.365 (slope +0.00), the pure remnant `e^-1`. doc:420 calls this same run "limit regime".
- At `c = 40` the measured slope is -2.0, at `c = 10` (the long run's jsonl) -1.76, #421 measured -1.57. The
  prediction at doc:256 is -1. A miss of 0.6 to 1.0 against a 0.25 allowance. doc:24 renders it "measured -1 to -2",
  which reads as confirmation.
Retag 4.4 as PROVED (bound) plus CONDITIONAL (collapse), state the saturation premise, and reword `DECAY_BOX` as a
bound.

**M4. Section 6.2 omits rows that are in the jsonl, and they are the ones unfavourable to the recommendation or to
the theory.** From `radius_alpha_half_depth_40.jsonl`, `radius_postnorm_depth_40.jsonl`:

| class, c = 40 | objective | radius at ratio 1, 2, 4, 8 | slope | in the doc |
|---|---|---|---|---|
| pre-norm gains (`rho = 1/2`) | T | 0.0133, 0.0061, 0.0023, 0.0012 | -1.19 +- 0.06 (bound slope -1/2) | no |
| pre-norm gains | P_copy | 0.0133, 0.0131, 0.0096, 0.0095 | -0.19 +- 0.05 | no |
| pre-norm gains | "init" | 0.0133, 0.0246, 0.0342, 0.0545 | +0.66 +- 0.04 | no |
| post-norm block matrices | T | 0.0083, 0.0077, 0.0081, 0.0080 | -0.01 +- 0.01 | no |
| alpha = 1/2 block matrices | P_copy | 2.3e-8, 2.1e-7, 6.2e-7, 9.1e-6 | +3.3 | no |
| alpha = 1/2 block matrices | "init" | 2.3e-8, 4.1e-4, 1.9e-3, 8.8e-3 | +6.4 | no |

The pre-norm-gain rows are the cleanest evidence in the whole run: at `c = 40` the per-copy rule holds the radius
(a factor 1.4 over depth 8x) where the shipped rule loses a factor 11. That supports 4.5 and weakens item 10 of
section 5; it must be shown. The `c = 1` rows for pre-norm gains (T slope -0.04) and post-norm block matrices
(T slope -0.13) are also omitted.

**M5. The post-norm `c = 40` rows for P_copy and "init" are reported as slopes of curves that are not power laws.**
doc:440: P_copy radii 0.023, 0.0030, 0.0019, 0.0091 are V-shaped; "-0.47 +- 0.07" is a line through a V and happens
to sit next to the predicted -1/2 of doc:256. The upturn is init retention, not a held box: the effective horizon is
`40/ratio = 5` at ratio 8, `e^-5 = 0.0067`. Likewise "init" (doc:441): `e^(-40/ratio^2)` = 0.082, 0.535 against the
measured 0.088, 0.53. Neither row tests the equilibrium slopes of doc:256, and P_copy losing a factor 7.5 from
ratio 1 to 2 under a constant box (0.1) is an unreported miss of "P_copy holds the box".

**M6. Section 6.1 has one measurement per row, not three.** The script sets `lr*wd = base * ratio^exponent`
(`decay_objective.py:111`) and the statistic is linear in `lr*wd` at these sizes. So the P_copy and "init" columns
equal the T column plus the imposed exponent: e.g. width, 16 steps: -0.02, -0.56, -1.08. "The detector fires: the
three objectives are separated" (doc:412) is linear response, and doc:17 and doc:27 cite these imposed exponents as
measurements ("measured: the decay's function-space size falls as `L^-1/2`, `L^-1`, `n^-1/2`"). The informative
content is the T column alone (the effect of a fixed `lr*wd` is size-independent). Say so, and drop the
parenthetical "measured" claims in section 0.

**M7. Misses beyond the stated 0.25 allowance that are not in bold.** Width, 1 step: P_par -0.85 for -0.5 (0.35 off)
and "init" -1.37 for -1 (0.37 off), doc:402. The text excuses them ("keep their spacing"), which by M6 is automatic.

**M8. Section 5 item 10 contradicts section 4.4.** doc:379-380: the per-copy rule's regime `K >~ X^rho` is one "the
engine's axes do not contain". In the engine's duration family the per-copy rule's horizon is `c X^-rho`, which
stays above 1 for `X/X_0 <= c^(1/rho)`; with the document's own `c ~ 5 to 100` (doc:262-265) that is a size ratio of
5 to 100 at `rho = 1` and 25 to 10^4 at `rho = 1/2`. Conversely doc:264-265 says that at `c >= 5` the operating
regime of `rho > 0` groups under T "is the box, not the limit". So the default is justified by the regime the
document says practice is not in, and the alternative is dismissed for a regime it does cover. The choice of
default is a judgement the theory leaves open; present it as that (see R1).

**M9. Exactly scale-invariant groups: the document's own formulas single out E, and the conclusion ignores it.**
doc:253-256 (gauge model) and doc:303-304 (equilibrium angle `sqrt(2d/K_a)` "whatever the lr") give, in
equilibrium, a summed functional step `L sqrt(2d)`: `Theta(L)` under T, `Theta(L^1/2)` under P_copy, size-free only
under `d ~ L^-2`, the "init" reading. In general the equilibrium rotation matches the lr rule's functional step
`X^-rho` iff `d ~ X^(-2 rho) = q`. So for an exactly scale-invariant `rho > 0` group in the long-run regime, T and
P_copy both override the engine's lr rule and E does not. This contradicts doc:26-29 and the E row of doc:318 as
stated, and "two invariants, one knob" (doc:282): section 1 defines three numbers (`c`, `Pi`, `q`) and the gauge
case needs the third (`d/q`). `6806e41` chose exactly this for the in-stream gain ("decays at its init radius ...
executed long-run on the shipped optimizer") and the document does not discuss why that was dropped. Caveat to
state: under Adam the step is not tangent (`DECAY_EQUILIBRIUM`, `decay_adam_tangent_orbit`), so `K_a = Theta(1)` is
itself unproved there.

**M10. A statement about the papers that section 3 itself refutes.** doc:381-382: leaving gains and biases undecayed
"is what every paper in section 3 does". Complete(d)P decays them ("Rest x1", doc:112, `complete_d_p.md:87`), and
D'Angelo tests decaying LayerNorm weights (doc:133). doc:151 says "most".

## SHOULD-FIX

**S1. Theorem 1 (ii) uses an unstated premise.** The inequality (doc:190) is correct for a fixed sequence `u`
(`|a^K - 1| <= dK`, `sum_j (1 - a^(K-1-j)) <= d K^2 / 2`). The conclusion needs the map from weights to updates to
be stable uniformly in size over `K` steps; premises (a)-(c) (doc:195-199) do not list it, and Adam's direction at
small eps is not Lipschitz. (i): "the undecayed program with other O(1) scalars" is a different program of the same
class, not the same program; fine for Tensor Programs, say it that way.

**S2. `Pi` has two definitions.** Section 1 (doc:45) defines it per entry (`eta U / (d s)`), which gives `n^-1/2` for
a hidden matrix along width; 4.4 needs it at the use's output ("in operator terms", doc:258). `decay_box`
(doc:338-339) uses the second. Define it once, at the use.

**S3. "Decay toward the init holds both" (doc:282-284).** It bounds `|W - W_0| <= Pi s` with `Pi ~ X^-rho`; `Pi` is
not held. What is held is the radius at `Theta(s)` with a `Theta(1/d)` memory on the learned part. Reword.

**S4. The sphere claim (doc:305-308)** holds for incoherent steps only (memory `1/q`); with a persistent direction
the angle accumulates linearly and the memory is `q^-1/2`. It sits under a header that assumes centred updates;
say so in the bullet, since section 5 item 6 proposes to write it into `Assignment.weight_decay`.

**S5. Calibration.** The null that is checked is determinism (two undecayed runs bit-equal). The slope statistic's
finite-size bias is not calibrated: the allowance is the engine's `SMALL_SIZES`, borrowed, and the width 1-step row
exceeds it under the rule that is supposed to be exact. "Calibrated" should be claimed for the zero only.

**S6. The in-stream gain rows do not test the disputed cell.** `conformance_graph` has no norm after the last map
(`stream_map.py:195` on the branch), so the T slope 0 can be the last gain alone; doc:416-417 admits it. Then the
gain rows support nothing about interior gains, and 4.3's claim (zero first-order effect) is untested. The run also
decays `ln1`, `ln2` but not `b1`, `b2`, while 4.3's exactness argument assumes both decay.

**S7. The engine already has groups that do not share `lr*wd`.** `Chain.weight_decay` (`calculus.py:3239-3245`)
forces the "init" reading for a weight-relative step, and the gradient-coupled L2 branch
(`parameterization.py:238-240`) bypasses `Optimizer.weight_decay`. "The same exponent for every group" (doc:10) and
`DECAY_HORIZON` "(every decayed rule)" need these two carve-outs; `engine_reader.md:14, 19` lists both.

**S8. The list of what a per-group exponent breaks (doc:370-376) is incomplete.** Also touched:
`DECAYED_UPDATE_OPERATOR` (`assumptions.py:986-990`, which already states "lr wd = Theta(1) sizes it by the init,
not the update (~sqrt(L) ...)", i.e. `rho`); `step_correlation.decay_correlation_factor` (a user of the claim);
`rules_data` and every derivation golden (a new `Rule` field and a new `Stated` on every decayed rule change all of
them, not "only these two"); the generated claim files and their staleness tests; `tests/test_stream_map_decay.py`
and `tests/test_references_completep.py` on the branch. The claim about the Lean hypothesis itself is right (S9).

**S9. `claims/trained_stack.py:799-804` is spun.** The text says the alpha = 1/2 reduction needs steps
`O(L^-1/2)` and "fails" under a depth-independent `lr*wd`. Under the per-copy rule the decays are `O(L^-1/2)` like
the steps. That is a point for the per-copy rule in the formal work, not "consistent with T" (doc:375-376).

**S10. CompleteP's locus is the document's, not the note's.** `completep.md:154` says only "the decay term
`eta lambda h^{l+1}` is on the same scale as the gradient term"; `h^{l+1}` is the stream in that note's recursion
(`completep.md:149`). The proposed record (doc:157-158) attributes "at one block's output" to the paper with that
anchor. Mark it as the engine's reading of the outcome `L^(alpha-1)`.

**S11. Loshchilov & Hutter.** doc:136 says `d ~ K^-1/2` is "none of the four objectives"; it is the exponent of the
document's own P row on batch and duration (doc:96). Say it matches P's exponent at a fixed lr, by coincidence or
not.

**S12. SGD cells exist.** doc:101 calls SGD depth, batch and duration "not derived: OPEN". The shipped goldens have
them (`tests/golden/derivation/deep_alpha_half.txt:1-232`: e.g. `W_q` lr `L`, wd `L^-1`; batch and duration lr
`B^2 D^-3/2`, wd `B^-1 D^1/2`, so `d = B/D`). The brief asked for these.

**S13. Specification gaps in section 5.** (a) `decay_box` is defined on width and depth only; along batch and
duration `Pi ~ K^(1/2)` (the box opens), which composes with the window and is not mentioned. (b) `FIXED_POINT`
under the weight-relative override and under coupled L2 is unspecified. (c) `DECAY_BOX` reads `Pi_base`, a number
no rule exports. (d) `decay_box` is the exponent of `Pi` only under T; under `FIXED_POINT` `Pi` is `ONE`. Name it
for what it is (the step's share at the use).

**S14. Bordelon et al. is gradient flow / SGD** (`depthwise.md:129`); used as "the opposite side to CompleteP"
(doc:149-150, 163-164) without saying the optimizer differs.

**S15. A rule the document does not weigh.** At alpha = 1 no block matrix or pre-norm gain has `rho > 0`
(doc:49-52), so the conflict is specific to alpha < 1 and to in-stream gains; for the latter a fixed radius
(the engine's sphere) removes the knob. Neither is stated as the route that transfers in both regimes.

## NIT

- Quotation marks around note paraphrases: `adamw_wd.md:40`, `completep.md:154`, `moe_mss.md:62`,
  `rotational_equilibrium.md:21`, `tp6.md:19` are the note's wording, not the paper's.
- doc:197-198 cites `tp4b.md:249` for "numbered only for the NT limit" and "analogous modifications"; those are
  `tp4b.md:293` and `:347`.
- doc:111 anchors the CompleteP WD row at `[main:206-208]`; the note has `[206]`.
- doc:112 quotes `complete_d_p.md:189` without its "SUSPECTED" tag.
- doc:203 writes the per-step decay as `c` (`retract((1-c) W ...)`); `c` is the horizon everywhere else.
- Undefined or overloaded: `tau` (doc:245-246), `K_a` (doc:64), `kappa` (share at doc:65, bias at doc:62,
  `kappa_nh`), `rho_k` (doc:296, clashes with `rho`), `k_0`, "function-times", `T` (objective, step count in the
  6.1 header, epochs), `P_fn` (script) for `P_copy` (doc). "Mapped gain" is defined after the table that uses it.
- Numbering: Theorem 1, Proposition 3, Theorem 2; there is no 2nd proposition.
- doc:86-87: "init" gives "hidden 1" only at alpha = 1 (`L^-1/2` at alpha = 1/2).
- The Lemma bounds entries by `s`; a Gaussian init is bounded in RMS, not per entry.
- The box column uses `|u|max = 1`; the Lemma uses `adam_step_bound`'s `U` (betas 0.9, 0.99 here).
- Slopes "+0.41", "+0.45", "+0.21", "+0.31" in the `c = 1` table are fits to saturating curves `e^(-c/ratio^k)`.
- doc:263-264: the Wang & Aitchison `c ~ 8 to 128` is marked UNVERIFIED and still used in the argument.
- Length: 469 lines. Section 3's table cells and section 5 items 5 and 8 can lose half their words.

## Checked and found correct

- Tables 6.1 and 6.2: every printed number matches the jsonl to rounding (40 cells recomputed), including the
  0.47 / 0.43 / 0.46 and the 1% remark. The script uses `GraphModel`, `param_groups`, `EngineOptimizer`, seeds
  0, 1, 2, ratios 1, 2, 4, 8, exponents computed from `parameterize` (default and `decay_radius="init"`); nothing is
  fitted. No rule in sections 0-5 is derived from the runs.
- Section 2: every `d` cell recomputed from lr and init and from BRIEF's wd columns; all agree (the Adam `W_q`
  row against `deep_alpha_half.txt:348`). The two-component radius formula and `d ~ max(q, sqrt(kappa q))` follow.
  Batch / duration rows follow.
- 4.2's exact model and the batch / duration scalar example; 4.3's homogeneity argument (exact, given that gain and
  bias decay together and the branch is degree 1); the Lemma; the chain bound `L^((1-p)/2) d^-p` as an upper bound;
  the gauge model's two limits and the `ln L` crossover; 4.5's bias argument; 4.6's formulas (`K = k_0/q` radius,
  the frozen-sign example, `1/q` list).
- Section 3: all `docs/papers` line numbers and anchors open on the cited content, apart from the items above;
  Power Lines' `c ~ 4.5 to 40` recomputes (4.47, 40.0); the four fetched papers' quotes are at the cited lines; the
  van Laarhoven `sqrt(eta/lambda)` inconsistency is real in the fetched TeX (lines 1364-1365).
- Section 5: `parameterization.py:231-236`, `sde.py:1286-1288`, `seeded.py:397-399`, `AdamW.lean:34-35` (`Sched`,
  `0 <= eta wd <= 2`, existential per layer in `AWLay` / `AWVec`), `tests/test_claims_trained_substack.py:78`,
  `tests/test_attention_coherence.py:99-104`, `trained_stack.py:799-804`, `_update_share` in `904a097`
  (`parameterization.py:334-338` there), the four commit messages, and the two goldens moved by `904a097` are as
  described. "The trained-substack theorem needs nothing" is right for the Lean hypotheses.

## R1. On the recommendation

Keeping T as the default is defensible only as "the rule exact in the engine's fixed-step limit, shipped with a
stated bound", not as "the only rule that transfers". By the document's own 4.4 and practice numbers the `rho > 0`
groups run outside T's window, the omitted `c = 40` rows show the per-copy rule holding what T loses, and M9 shows
a third reading for gauge groups. After M1-M3 and M8-M9 are fixed, the honest summary is: three dimensionless
numbers, one knob, the default is a choice; the engine states which one it holds and exports the other two
exponents per group. That is implementable and general as specified, once S7, S8 and S13 are closed.

## Re-review

Second pass, 2026-11-24, on the rewritten document (522 lines). Same rules: read only. "doc:N" now refers to the
rewrite. Every row of 6.1, 6.2 and 6.3 was recomputed from the jsonl files, including
`radius_postnorm_depth_10_2000.jsonl` and the alpha = 1/2 pre-norm gain rows.

Verdict: M1-M10 are resolved. One new must-fix came in with the rewrite (R-M1), plus four should-fix items.
Sections 0 and 5 now state the recommendation as a judgement, with the case against it, which is what the theory
supports.

### Status of the first report's items

| item | status | where |
|---|---|---|
| M1 P_net = T | resolved: Proposition 1 is now the inequality `d <~ 1` on the stream, the `P_net` column is gone | doc:220-229; residue in R-S2 |
| M2 window sign | resolved: `c + ln(Pi_0)` in 4.4 and 4.7; `DECAY_BOX` now says "where exp(-c) is below P" | doc:261, 329, 374 |
| M3 bound vs collapse | resolved: Lemma PROVED, collapse CONDITIONAL, the `Pi_0 = 4` run named; residue in R-S1 | doc:254-276 |
| M4 omitted rows | resolved: all radius rows are in the tables | doc:454-482 |
| M5 V-shaped slopes | resolved: reported as "V-shaped" / "retention", the factor 7.5 called a miss | doc:477-478, 491-493 |
| M6 one measurement per row | resolved: only the T column is tabled, linearity said outright | doc:421-444 |
| M7 unbolded misses | resolved | doc:443-444 |
| M8 item 10 vs 4.4 | resolved: 4.5 gives the range, section 5 gives the case against T | doc:292-295, 351-353 |
| M9 gauge radius and E | resolved, with a norm problem: R-M1 | doc:313-321 |
| M10 "every paper" | resolved: "most papers" | doc:163-164, 407-408 |
| S1, S3-S5, S7-S11, S13-S15 | resolved | doc:203-206, 336-338, 322-323, 417-419, 97-99, 398-404, 395-397, 123, 148, 362-380, 132, 334-338 |
| S2 two definitions of `Pi` | mostly resolved (doc:49-55); `q` stays entrywise, which causes R-M1 | |
| S6 gain rows | disclosed, not fixed (no new run): acceptable | doc:445-446, 512 |
| S12 SGD cells | pointed to, not tabulated: acceptable | doc:110-113 |

Arithmetic checked and correct: 4.5's range (`c^(1/rho)`: 5 to 40 at `rho = 1`, 25 to 1600 at `rho = 1/2`); the box
columns (pre-norm gains 0.1, 0.071, 0.05, 0.035 and 0.1, 0.14, 0.2, 0.28); the retention figures (`e^(-10/4)` = 0.08,
`e^(-10/8)` = 0.29, `e^(-40/16)` = 0.08, `e^(-40/64)` = 0.54); the factors 1.4, 11 and 7.5; every tabled radius
and slope. `torch_bridge.py:91` is as cited.

### Remaining MUST-FIX

**R-M1. "For `rho = 0` every objective is the shipped rule" is false by the document's own table, and 4.6 mixes
norms.**
- doc:11-13 says all objectives coincide on `rho = 0` groups, "hidden matrices along width" included. doc:82-84
  has, for exactly those rows, T `1`, P_par `n^-1/2`, E `n^-1`. doc:95-97 repeats it ("init" gives hidden `1` where
  T gives `n`).
- doc:22 states the equilibrium rule as `lr*wd ~ X^(-2 rho)`, and doc:315 writes `X^(-2 rho) = q`. `q` is defined
  entrywise (doc:54), so `q = n^-1 X^(-2 rho)` for a matrix; the identity holds for gains and vectors only.
- The same slip is in 4.6's argument: the equilibrium angle `sqrt(2d/K_a)` is a Frobenius angle, the "design
  step `X^-rho`" is read at the use. For a matrix the two differ by `n^-1/2`, so the "iff" as written would also
  demand `d ~ n^-1` on a scale-invariant hidden matrix along width, where `rho = 0`. Either that is the claim
  (then item 1 of section 0 is wrong for every weight feeding a norm), or the argument needs the aligned
  low-rank step's large `K_a` to rescue it (then say so and restrict the "iff" to vector groups).
Fix: item 1 should read "T, P_copy and N coincide; P_par and E differ on width and are not transfer rules there
(4.5, 4.6)", and 4.6 should state its norm and its scope.

### Remaining SHOULD-FIX

**R-S1. The conditional-collapse paragraph contradicts itself.** doc:271-273: the radius falls as `X^-rho` "only
if" the learned part is a size-free fraction of the box. doc:274: with an incoherent learned part the weight is
`eta U sqrt(K_a/(2d))`, "also `~ X^-rho` under T". So the exponent of the fall is the same in both cases once the
remnant is gone; what coherence decides is the level, hence the `c` at which the remnant loses. (The incoherent
level fits the base: `1e-2 * sqrt(1/0.2) = 0.022` against the measured 0.023 at `c = 40`.) Reword: the fall is
conditional on a learned part that carries the lr's exponent; its onset depends on coherence. The measured
exponent is still about twice that, as doc:488-490 says.

**R-S2. doc:228-229, "at alpha = 1 both are `L^0`".** Per copy, yes. On the stream the first-step match would be
`L^(1/2)`; `L^0` is the bound `d <~ 1`, reached only once the trained part of the held content is `Theta(1)`.
Say "the bound", not "the match".

**R-S3. "Collapse" in section 5 (doc:352-353) is measured on the radius only.** No run measures the function or
the loss under T at `c = 40`; for a near-gauge radius (4.3) a small radius is not by itself a failure. Say "a
shrinking radius (function effect not measured)".

**R-S4. doc:451 still labels the `c = 1`, `Pi_0 = 4` run "limit regime".** By 4.4 it is remnant-dominated with the
box open; use that wording.

### NIT

- doc:3-4: "ten must-fix items, all applied" belongs in the commit message, not the document.
- doc:39: "lr-consistent" should carry 4.6's Adam caveat in a word ("under tangent steps").
- doc:508: "The run was stopped after the gains' rows" explains nothing a reader needs.
- `T` is still the objective, the step count (doc:422) and, in the Loshchilov-Hutter line, epochs.
