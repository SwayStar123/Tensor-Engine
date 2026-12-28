# Per-role lr diagnostic of the ViT width gap: pre-registration

**Post hoc:** designed after a matched follow-up showed the transferred engine trailing tuned SP at
ViT d 512 (test 1.720 ± 0.064 vs 1.632 ± 0.035, 3 seeds; ε and ≥2-D decay ruled out by its diagnostic). Written and
committed before any run of `experiments/hf_pergroup.py` and before phase A's runs. Changes after the first run go in
the change log at the end, each with its reason; the rules are never edited after a run.

## Question

Is the gap a wrong derived width exponent in one parameter role's step size (an engine finding), or an O(1) per-role
base constant that tuning at the target recovers and transfer, by design, does not?

## Setting

- `Protocol(**FOLLOWUP)` of `experiments/hf_transfer.py`, unchanged: models, data, splits, batches, 400 steps,
  warmup + cosine schedule, AdamW β (0.9, 0.95), matched policies (no arm clips; no ndim < 2 tensor is decayed),
  L 2, widths 128 and 512, seeds 1-3 (a seed sets init and data order). fp32, CPU, one thread per run, 4 workers.
- Val selects everything (base lr, per-role optima, combined multipliers, tuned points); test is only reported.
- A run whose training or val loss is non-finite has val = ∞; a non-finite test loss is test = ∞. A mean over seeds
  with any ∞ is ∞.

## Roles (`experiments.release.arms.engine_roles`; graph dims and stream side, never names)

Definitions as `arms.engine_roles` (write: output carried into the residual stream, `stream_contacts == {out}`). Traced at the proxy (tracing is not a run); lr
exponents in brackets; each block's parameters as block 0's:

| role | ViT (timm) | Llama (HF) |
|---|---|---|
| in | `patch_embed.proj.weight`, `cls_token`, `pos_embed` [1] | `embed_tokens` [1] |
| hidden | `attn.qkv.weight`, `mlp.fc1.weight` [n⁻¹] | `q/k/v/gate/up_proj` [n⁻¹] |
| write | `attn.proj.weight`, `mlp.fc2.weight` [L⁻¹n⁻¹] | `o_proj`, `down_proj` [L⁻¹n⁻¹] |
| out | `head.weight` [n⁻¹] | `lm_head` [n⁻¹] |
| vector | every norm gain / bias and linear bias [1 or L⁻¹] | RMSNorm gains [1] |
| other | `head.bias` (10 entries) [1] | none |

ViT "other" is the **null role**: a 10-entry logit bias on balanced classes should barely matter.

## Phase A: reproduce the matched follow-up (existing code)

- `python -m experiments.hf_transfer run --model vit --sweep W --followup --out results/hf_transfer_matched --data
  <cifar>`, exactly its schedule and fits (SP, μP, engine; d 128 and 512).
- **Base lr** of phase B: the engine's proxy-optimal grid point (`transfer_indices`), read from phase A's run files by
  code. If it is undetermined, phase B does not run and this is reported. The residual (fitted optimum − grid point,
  ≤ 0.25 octave) is reported.
- **Reproduction check** (reported, gates nothing): a loss agrees with the follow-up's iff its mean is within the larger of its
  range and the follow-up's range of the follow-up's mean, for engine-transfer and tuned SP at d 512; the proxy optimum
  agrees iff it is the same grid point (-10.0).
  Runs are not bit-reproducible across processes, so agreement is statistical.
- The engine's global shift (phase A fit, d 512 − d 128) is reported beside the per-role shifts: a global drift
  enters every role's shift.

## Phase B: per-role lr multipliers (`experiments/hf_pergroup.py`)

- **Treatment** (role r, exponent j in octaves): every group of role r at its engine lr × 2^j, every other group at its
  engine lr; init, ε, β and decay coefficient the engine's. AdamW's decay is lr-coupled, so for ≥2-D tensors (in,
  hidden, write, out) the multiplier also scales lr·wd: the treatment is the role's whole AdamW step. Vector and other
  are 1-D, undecayed under matched policies. j = 0 ("all at 1") is one shared set of runs for every role.
- **Order:** width 128 (all roles), then 512, then the combined points.
- **Seed-1 grid** per role and width: j ∈ {-2, -1, 0, 1, 2}, not centred on anything measured. If seed 1's best is at
  an end, add the next point outward (1 octave), at most 2 times.
- **Seeds 2 and 3** at seed 1's best j and its two neighbours (seed 1 runs any of these it lacks). If the
  seed-averaged best of these points is at an end, all seeds run the next point outward, at most 2 times
  (`hf_transfer.plan` with a 1-octave step; j stays within ±7). j = 0 always runs seeds 1-3.
- "Best" is the lowest loss; ties go to the lower j (`hf_transfer._best`).

## Fit

- V(j): seed-averaged val loss. o(r, w): vertex of the parabola through V at the seed-averaged best j and its two
  neighbours. Undetermined, with a reason and direction, if: the best is an end of the 3-seed points ("edge", toward
  that end); one of the three is ∞ ("diverged neighbour", toward the ∞ side, none if both); the curvature is ≤ 0 ("not
  convex", none); no V is finite.
- Per-seed optimum o_s(r, w): `hf_transfer.seed_optimum` on the same three j (vertex if convex and strictly inside,
  else that seed's best of the three).
- Shifts: s(r) = o(r, 512) − o(r, 128); per seed s_s(r) = o_s(r, 512) − o_s(r, 128), paired by seed.
- Gain: g(r, w) = V(0) − V(best), best as in the fit; per seed g_s likewise (may be negative).

## Verdict per role (T = 0.5 octave; over two doublings, the follow-up's 0.25 per doubling)

"Positive" means > 0, "negative" < 0; an exact 0 is neither. The first rule that applies is the verdict:

1. **undetermined**: o(r, 128) or o(r, 512) undetermined (each width's reason and direction reported);
2. **width exponent off**: |s| ≥ T, and the three s_s are all positive or all negative;
3. **base constant off**: |o(r, 128)| ≥ T and |o(r, 512)| ≥ T with the same sign, all six o_s strictly on that
   side of 0, and |s| < T;
4. **consistent with the engine**: |o(r, 128)| < T, |o(r, 512)| < T, |s| < T and min s_s ≤ 0 ≤ max s_s;
5. **inconclusive**.

- **Noise-limited** (suffix on 2-4): a per-seed value falls on the other side of a threshold the verdict used: (2) any
  |s_s| < T; (3) any |o_s| < T; (4) any |o_s| ≥ T or |s_s| ≥ T.
- **Null role:** ViT "other" gets a verdict like every role. If it is 2 or 3, every ViT verdict 2 or 3 is suffixed
  "(null fired)". A role's gain at w is "above null" iff g(r, w) > g(other, w) and all three g_s > 0. Llama has no
  null role; its gains carry no label.
- An exponent verdict becomes an open theory item naming the role and the rules that set its step (lr, and
  for ≥2-D roles weight decay). Nothing measured is fed back into the engine.

## Gap accounting (test loss, 3-seed mean ± range, paired-seed differences)

Points at width w, all chosen on val:
- **E**: phase B's j = 0, the engine at the base lr (at d 512 this is engine-transfer);
- **C_T(w)**: every role at 2^o(r, w) at width w (undetermined: its seed-averaged best grid j; no finite V: 0);
- **C_P(512)**: every role at 2^o(r, 128), at width 512 (the per-role constants transferred; C_P(128) = C_T(128));
- **tuned engine** and **tuned SP**: phase A's seed-averaged best grid points at w.

Rules, at each width:
- closes(X) iff mean(X) − mean(tuned SP) ≤ max(range X, range tuned SP) (the follow-up's claim rule, one-sided).
- The gap is present iff not closes(E). Fraction closed (E − X) / (E − tuned SP) on means only when the gap is
  present; per seed (E_s − X_s) / (E_s − SP_s), undefined where the denominator is ≤ 0.
- Reading at 512: gap absent: "gap not reproduced". Else closes(C_T) and closes(C_P): "per-role base constants, and
  they transfer"; closes(C_T) only: "per-role lr, width-dependent"; neither: "not per-role lr: init or interactions";
  closes(C_P) only: "inconclusive".

## Phase C: Llama contrast

Phases A and B for `--model llama` (TinyStories shard), same widths, grids and rules, started only after phases A
and B on ViT finish. If phase C does not finish, its partial runs are reported as "not run", without verdicts.

## Budget (single-thread timing on this box, engine arm, 10 steps; no lr selected)

ViT d 512 ≈ 8.5 min per run, d 128 ≈ 0.8 min; 4 workers. Phase A ≈ 45 d 512 runs ≈ 2 h. Phase B ≈ 6 roles × ~10
+ 6 combined ≈ 70 d 512 runs ≈ 2.5-3 h; d 128 adds ~10%. Phase C (Llama d 512 ≈ 9 min per run) ≈ 4.5 h. Nothing in
phases A-B is dropped.

## Known limits, stated now

- Power: 3 seeds, so "all s_s one sign" has a best two-sided sign-test p of 1/4, over 5 tested roles per model.
  The follow-up's
  per-seed engine shifts on ViT spanned +0.07..+1.00 octave on a finer grid; many verdicts may be noise-limited or
  inconclusive. A positive verdict is a lead for theory, not a fix.
- A shift between two widths at 400 steps, far below TP5.tex:626's minimum scale, can be finite-width rather than a
  wrong exponent; the theory item checks the derivation first. A shift is a two-point difference, not a slope.
- One-at-a-time optima are conditional on the other roles at 1; C_T measures them jointly.
- The base-lr residual (≤ 0.25 octave, common to all roles) cancels in s but biases base-constant reads.
- The null role's curve is nearly flat, so its location is poorly determined: it calibrates the selection bias of
  gains, not the noise of other roles' locations (read from per-seed straddles instead).
- Init is not probed: a gap that C_T does not close points at init or interactions.
- The follow-up's limits: a quarter epoch of CIFAR-10, early-training optima.

## Follow-up: extended search for the undetermined roles (registered 2026-11-01, after every phase B result; before its own runs)

Post hoc to phase B, whose read-out chose the targets. Setting, base lr, treatment, seeds, fit and verdict rules as
phase B; its run files are read, never written; its verdicts, C_T, C_P and gap readings stand (no new combined points).
- **Targets:** ViT write, d 128 and d 512 (edge toward down at -5 and -7); Llama vector, d 512 (edge toward up at 7)
  and d 128 (determined at -0.13, but its 3-seed points stop at 2).
- **Schedule** per target: J = the j where all 3 seeds ran or any seed's val is ∞; b = `_best` of V over J; the
  missing seeds run at whichever of b ± 1 is not in J; repeat. |j| ≤ 13 at both widths (6 octaves past phase B's
  ±7); a neighbour beyond it is not run, so b stays an edge. Llama vector d 128 first runs j = 3..7, all seeds.
- **Frozen point:** ViT write at multiplier 0 (lr 0, so no decay: the j → −∞ limit of the treatment), 3 seeds,
  both widths. It feeds no fit.
- **Floor F** (phase B's post-hoc max |Δval|, fixed now): ViT 0.0047 (d 128), 0.0084 (d 512); Llama 0.0070, 0.0047.
  It is the largest of three single-pair |Δ|; a mean of three paired differences spreads ~1/√3 of one pair, so
  comparing it with F errs toward "not distinguishable". Seed × treatment noise is left to the per-seed signs.
- **Read-out** ("Follow-up (post hoc to phase B)" in `analyze`): per target V(j) over J, b, o over b ± 1 with the
  registered undetermined reasons, `seed_optimum` per seed, g = V(0) − V(b) and g_s; o is "flat" (location is
  noise) if both V(b ± 1) − V(b) ≤ F. These o give each role's shift and verdict 1-5, ViT's with "(null fired)".
- **ViT write**, at a width where o is undetermined at the low edge: Δ = V(frozen) − V(min J), Δ_s paired by seed.
  Δ > F and all Δ_s > 0: "optimum below 2^min J, above 0"; Δ < −F and all Δ_s < 0: "frozen best at this horizon";
  else "not distinguishable from frozen at this horizon". Elsewhere Δ is only reported.
- **Llama vector:** d 512 at the edge j = 13: "no optimum up to 2^13"; diverged neighbour toward up: "best at 2^b,
  the next octave diverges". d 128 "improves at high multipliers" iff b ≥ 3, g > F and all g_s > 0.
- **Divergence:** an ∞ V is never b; as b's neighbour it makes o undetermined (diverged neighbour) and closes that
  side; elsewhere in J it is only reported. A mean or Δ with any ∞ is ∞.
- **Budget**, worst case in the target directions: 39 d 512 runs (ViT write -8..-13 plus frozen, 21 × 8.5 min; Llama
  vector 8..13, 18 × 9 min), ≤ 8 d 512 gap fills (ViT -2, -1; Llama 1, 2), ≈ 60 short d 128 runs. Each extension
  waits on the last: ≈ 2 h wall on 4 workers, expected far less.

## Follow-up 2: is Llama's vector gain an interaction with out? (registered 2026-11-01, after follow-up 1; before its own runs)

Post hoc to follow-up 1, whose read-out chose the points: the final RMSNorm gain scales the logits, so a fast gain may
stand in for the head's step (out wants 2^4.03 at d 512 and was at 1 throughout the vector sweep). Setting, base lr,
treatment and seeds as phase B; earlier run files are read, never written; follow-up 1's verdict stands as registered.
- **Points:** Llama d 512, out at 2^o(out, 512) = 2^4.03 (phase B's fit, as in C_T), vector at j = 0, 4 and 8
  (follow-up 1's b, and a point between in case the optimum moves with out); every other role at 1; seeds 1-3: 9 runs.
- **Read-out** (by code from the run files): Δ_j = V(j, out*) − V(0, out*) for j = 4, 8, Δ_j,s paired by seed, F =
  0.0047. Some Δ_j < −F with all its Δ_j,s < 0: "vector gain persists with out at its optimum" (the width-exponent
  verdict stands as a theory lead); both Δ_j ≥ −F: "no vector gain at 2^4 or 2^8 beyond the floor with out at its
  optimum: an interaction with out" (follow-up 1's verdict does not become an exponent item); else "inconclusive". A Δ
  with any ∞ is ∞; V(0, out*) = ∞: "inconclusive".
- **Reported beside it** (gates nothing): follow-up 1's contrast with out at 1, −0.0756 (−0.0836, −0.0632, −0.0799),
  the difference of the two contrasts (the interaction term), and both points' test losses (mean ± range).
- **Limits:** one rival at one width (vector at d 128 with out at its optimum is not run), and two vector points:
  "an interaction" does not show that no other j gains.
- **Budget:** 9 Llama d 512 runs ≈ 9 min each on 4 workers, ≈ 30 min.

## Change log
- Before any phase B run (phase A running; none of its results read), from the code review: a gap row whose test
  mean is ∞ never closes; no fraction, paired difference or "above null" label is computed from a non-finite mean.
  This applies "a mean with any ∞ is ∞" to the gap rules, which were silent on it.
- After the ViT results were seen (Llama phase C running): `analyze` prints a section headed "Post hoc (not
  registered)": V(j) per role and width, paired C_T − C_P, and the cross-process noise floor (phase A's engine run
  against phase B's j = 0 run, same configuration). It changes no registered rule, verdict or output. Also found
  then: each seed's optimum is fitted on the three j around the seed-averaged best, so where the two widths' bests
  differ by ≥ 2 grid points all three per-seed shifts share a sign by construction (rule 2 cannot be noise-limited
  there; vector). Reported, not changed.
