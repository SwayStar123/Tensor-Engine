# Engine reader: the weight-decay path, what pins a shared lr·wd, and what PR #421 tried

Read-only. Nothing was run. "master" = the checkout, `7c59478` (Train v42) = `origin/master`. `origin/cl-fix-postnorm`
is based on Train v43 (`10bb50f`), which is NOT on master: `Gauge.unit`, `UNIT_BASE_RATIOS`, `parameterization._rendered`
exist only there. Line numbers are master's unless a ref is given. d = lr·wd (exponents: `lr + wd`).

## 1. The path of one weight-decay coefficient (master)

| stage | file:line | what it computes | objective realised |
|---|---|---|---|
| claim | `claims/schedules.py:392-441`, terms `:441` `(("ratio", 2), ("lr", -1))` | `wd = 2·ratio − lr`, ratio = step/radius | E (equilibrium radius), with the radius a free argument |
| base rule | `calculus.py:276-294` | `ratio = r.mu - r.sigma if radius == "init" and r.sigma is not None else ONE` (`:293`), returns `WEIGHT_DECAY_EQUILIBRIUM.exponent(ratio, lr)[0]` | "update": ratio 1, so `wd = −lr`, d ~ 1 on every axis for every group (E with radius := step; equivalently T at fixed K). "init": `d = 2(mu − sigma)` = E at the init radius; zero init falls back to "update" |
| enum | `calculus.py:297-300` `DecayRadius` UPDATE / INIT | one setting for all groups | |
| weight-relative override | `calculus.py:3239-3245` (`Chain.weight_decay`) | forces INIT when `transform.weight_relative` "whatever ``radius`` asks" | `lr wd = lr^2` (`relative.py:31-33`, stated `RELATIVE_WEIGHT_SCALE`) |
| manifold override | `calculus.py:3618-3622` (`Assignment.weight_decay`) | `None` on a `fixed_radius` manifold; a spectral ball keeps the optimizer's decay | radius replaces decay (claim part (c)) |
| other classes | none: only these three `def weight_decay` in `calculus.py` (`:276`, `:3239`, `:3618`) | | |
| render | `parameterization.py:231` `wd = optimizer.weight_decay(r, lr, DecayRadius(decay_radius).value)`; lr passed is the gauge's stored lr (`:230`) | per parameter, reads only `r.mu`, `r.sigma`, `lr` | no graph position / use information reaches the rule |
| schedule | `parameterization.py:236` `wd = _schedule_factor(wd, extra.weight_decay)`; `_schedule_factor` `:59-65` returns `base + factor` (exponent sum), passing `None`/`Undetermined` through | batch/duration factor multiplied on | see 5 |
| coupled-L2 branch | `parameterization.py:238-240`: `wd = alpha + r.grad + extra.weight_decay_gradient_coupled`; only with `training`; replaces, does not use, `optimizer.weight_decay` | N-like force balance (`COUPLED_L2_BALANCE`, `sde.py:193-196`: "lambda * theta scales as the first-moment scale") | |
| assumptions attached | `parameterization.py:241`, `:256-271` | `decayed = wd is not None and not Undetermined and not coupled_l2`; then `decay = (DECAY_STEP_STATIONARITY,) + (() if tangent and name in invariant else (DECAY_EQUILIBRIUM,))`; `DECAY_EQUILIBRIUM_TANGENT` recorded in `Rule.decided` (never stated) for a one-pole linear, non-relative, no-manifold step on an exactly scale-invariant weight | |
| sde | `sde.py:1283-1288`: `trained = _trained_scale(scale.displacement, zero_init)`; `decoupled = SDE_DECAY_DISPLACEMENT.exponent(horizon, displacement, trained)`; `decay = ... decoupled - lr` | `weight_decay_decoupled` = d's batch/duration exponent = `h + Δ − s` (`claims/schedules.py:159-175`); `weight_decay` = that minus the schedule's lr | "decay the size of the update along batch and duration": `s·K·d = Δ` over the run: T (d·K fixed) when Δ = 1 |
| `_trained_scale` | `sde.py:928-939` | `displacement` if zero init or Δ = 1; else max(init's scale (none on B, D), Δ); Undetermined if they cross or `zero_init is None` | |
| coupled L2 in sde | `sde.py:1289-1299` | `a - parameter_scale - trained - shift`; Undetermined for fixed/fast/declared response; states `COUPLED_L2_BALANCE` | |
| groups | `torch_bridge.py:25`, `:90-91`: `group["weight_decay"] = 0.0 if no_decay else base_weight_decay * rule.weight_decay.value(ratios)`; same float through `frontend.py:831-845`, `torch_model.py:605-611`, `codegen.py:211`, `:257-259` | ONE base constant for all groups; `None` → 0 for every group; Undetermined wd raises (`torch_bridge.py:60-63`, `codegen.py:221-227`) | |
| execution | `torch_optim.py:238-246`: `keep = 1 - group["lr"] * group["weight_decay"]`; `p.mul_(keep)` before the direction's step (AdamW order); coupled L2: `grad.add(p, alpha=wd)` (`:239-240`) | | |
| sphere refusal | `torch_optim.py:172-175` `_validate_decay` ("weight_decay ... on a sphere; its radius replaces decay, so it must be 0"), also on `load_state_dict` (`:185-187`) | | |
| radius near `:267` | `torch_optim.py:264-267`: sphere radius = init norm; spectral ball `state["radius"] = matrix_norm(matrix, 2) / (1 - lr * wd)` (undoes the decay already applied at step 1); `:243-245` refuses `lr*wd >= 1` on a ball's first step | no decay-equilibrium radius logic anywhere in the optimizer | |
| export | `rules_data.py:26` `COEFFICIENTS` includes `weight_decay`; `export_rules(..., decay_radius=...)` `:400-414` re-renders and refuses a mismatch; provenance ablations re-render with the same radius `:387` | the JSON carries the expression only; UNVERIFIED whether `decay_radius` itself is written to the JSON | |
| `relative.py` | `:26-33` `RELATIVE_WEIGHT_SCALE` | relative step: decay decoupled, before the step; init reading forced | |
| `step_correlation` | `:50-70` `decay_correlation_factor(transform, betas, a, rows, cols)` = `1 + 2 Σ a^d f(rho_d)` | numeric K_a for tests/experiments only; no rule reads it | |
| `linting.py` | `:320-324` `_gauge_fix` (recommends the rules' wd or a sphere); `:354-371` `_seeded`: tries `escape_scaling(decayed=False)` then with decay, and reports "at base weight decay 0 ...; under a nonzero one undetermined" | degrades to a conditional finding, no crash | |
| `cross_arch.py` | `:32` `STEP_COEFFICIENTS = ("lr", "eps", "weight_decay")`, compared cell by cell at `:138`, `:417` | no lr·wd identity assumed | |
| `min_width.py` | `:33`, `:89-91`: every optimizer field is `Undetermined(STATE_REASON)` | no decay content | |
| `seeded.py` | see below | | |
| `solve.py` | `:3596` `gradient_coefficients`: `decay = (lr and optimizer.weight_decay(r, ONE) is not None) or coupled L2` (existence only); `:3406-3407`, `:3436`: states `DECAYED_UPDATE_OPERATOR` on every grown map without a fixed radius | `assumptions.py:986-990`: "The engine's lr wd = Theta(1) sizes it by the init, not the update (~sqrt(L) over an update at depth L)" (prose that names the shipped objective) | |

Stated on a decayed rule: `DECAY_STEP_STATIONARITY` (`assumptions.py:1316-1320`: stationary U, constant lr over the
memory 1/(1−a), `0 < lr wd < 1` at base constants) always; `DECAY_EQUILIBRIUM` (`:1287-1303`: K_a = Θ(1) along every
axis) unless decided as `DECAY_EQUILIBRIUM_TANGENT` (`:1307`). With `training`: the schedule's `extra.assumes`
(`ISO_HORIZON` `sde.py:115-124`, "The constant decay horizon is a trajectory-matching choice, not by itself a claim of
final-loss optimality"), `OPTIMUM_TRANSFER`, `COUPLED_L2_BALANCE` for coupled L2. Per derivation: `DECAYED_UPDATE_OPERATOR`
in `d.param_stated`. Relative steps: `RELATIVE_WEIGHT_SCALE`.

`seeded.py` lambda: the per-step log growth of a symmetric factor pair's saddle (`seeded.py:1-8`), not a decay
coefficient. `EscapeScaling.growth` `:360-363` = `min(x/2, x − momentum, x − decay)`; `decay` is the pair's d exponent.
It assumes (a) both factors share d: `escape_scaling` `:397-399` collects `rule.lr + rule.weight_decay` per factor and
raises "lambda is undetermined: {left} and {right} have different 1 - beta1 or lr wd exponents"; (b) d does not grow on
any axis (`:346-348`, "the decay leaves [0, 1)"); (c) `(1−β1)·d` does not outgrow the coupling x (`:350-352`). Only
gradient-linear, manifold-free pairs get that far (`:171-178`). It is a pairwise requirement, not a global one, and
"init" already violates it for a (random-init, zero-init) pair.

## 2. Where "same d for every group" (or d ~ n^0 L^0) is assumed or tested

Candidate: `d_g = c L^-rho_g K^-1`, rho = 1−alpha for alpha<1 blocks, 1 for in-stream post-norm gains, 0 elsewhere.

| place | quote / content | breaks under per-group depth rho? |
|---|---|---|
| `calculus.py:283-284` docstring, `parameterization.py:185-188`, `claims/schedules.py:436-441` ("the lr * wd invariant behind calculus' radius=\"update\" default"; "A hidden matrix's decay is weaker by N^(2(mu-sigma)) than lr*wd = const") | prose | text only; the claim's exponent identity `wd = 2 ratio − lr` still holds at ratio = L^(−rho/2) (how `e1ad890` encoded the share) |
| `sde.py:1286-1288` | reads no width/depth | no: composes (5) |
| `seeded.py:397-399` | pairwise equality of d | only for a pair with different rho (the branch log blames this: "`lambda is undetermined`"); `linting._seeded` then reports the conditional finding. `EscapeScaling` itself accepts any non-growing d |
| `assumptions.py:986-990` `DECAYED_UPDATE_OPERATOR` | "lr wd = Theta(1) sizes it by the init" | prose becomes false for lazy groups (their decay operator shrinks: the stated premise gets weaker, nothing computes from it) |
| `rescaling.py:261-276` `moved_rule` | "the coupled weight decay keeps lr * wd" | no, provided rho is a property of the function (gauge-invariant); a rule reading stored `sigma` (P_par) would make `tests/test_half_depth_scores.py:23-31` (q/k gain split trained "with weight decay unchanged" to 1e-12) and `tests/test_tied_head_gauge.py:132` depend on the gauge |
| `claims/trained_stack.py:708-715` `prenorm_transformer_trained_alpha_one` `used_by`: "lr n^-1 and decay n, gains' lr and decay 1" | alpha = 1 only | no (rho = 0 at alpha = 1) |
| `claims/trained_stack.py:742-750` `prenorm_transformer_hypotheses_satisfiable` | "constants c, w with 0 <= c w <= 2 ... learning rate c N^-1 and decay w N for every block matrix, c and w for the embedding and every gain"; Lean `0 ≤ c * w → c * w ≤ 2` | witness has ONE (c, w) for all families, alpha = 1: unaffected. It is a witness, not a hypothesis of the theorem |
| `claims/trained_stack.py:926-937` `prenorm_transformer_alpha_half_conditional_bound` | "block learning rate c N^-1 and decay w N, 0 <= c w <= 2" (`netHalf`, N is width and depth together) | theorem stays true; its witness would no longer be the engine's alpha = 1/2 decay (it is not the engine's lr either: the engine's block lr is L^-1/2 n^-1) |
| `claims/trained_stack.py:802-804` `prenorm_transformer_alpha_half_reduction` | "under the engine's alpha = 1/2 decay (lr wd depth-independent) it fails: decaying W_o, W_v alone gives exactly (P_o P_v - γ) Q_l, the other decays are O(1) and not multiples of Q_l" | statement text names the shipped rule; with d ~ L^-1/2 on alpha = 1/2 blocks the stated obstruction changes (text must be re-derived; the Lean identity is deterministic and has no decay hypothesis) |
| Lean hypotheses `formal/TensorEngine/Proofs/TrainedStack/AdamW.lean:33-35` | `def Sched (η wd : ℕ → ℝ → ℝ) (t) (mm) := ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ mm N ∧ 0 ≤ η s N * wd s N ∧ η s N * wd s N ≤ 2` | no: inequalities, and `AWLay` / `AWVec` (`:186-191`) are `∃ (η wd ...)` PER LAYER / PER GAIN VECTOR (`AttnNet.lean:247-251`, `TfNet.lean:182-185`: `∀ l, AWLay (Ma.Wq l) ...`). Any per-family, per-layer, per-step `0 ≤ d_g(L) ≤ 2` satisfies `PAAdamW`/`PMAdamW`/`PTAdamW` |
| Lean witness `TrainedStack/TfWitness.lean:143`, `:150`, `:223`; `HalfWitness.lean:23`, `:35` | `lr_wd : c * N ^ a * (w * (N ^ a)⁻¹) = c * w ∨ ... = 0`; `(hcw : 0 ≤ c * w ∧ c * w ≤ 2)` | single shared (c, w), d exactly constant: a witness family only |
| other Lean with a decay hypothesis | `Proofs/SchedulesWd.lean:23-316` (one weight, `0 < η*wd < 2`), `Proofs/Decay.lean` (one weight, `0 < a < 1`), `AdamSdeLimit/Rates.lean:50` (retention of ℓ/K, batch/duration) | no: single-parameter statements. No Lean statement found that equates d across families (grep `-w decay|wd` over `Proofs/`; the `-i "decay\|wd"` list is mostly `fwd`/`bwd`/`Wd` matches) |
| `tests/test_claims_trained_substack.py:55`, `:78` | `"lr times decay": (0, 0)  # AWLay: 0 <= eta wd <= 2`; `assert rules[k].lr + rules[k].weight_decay == assumed["lr times decay"]` for mats + gains + embed, alpha in {"1", "1/2"} | YES at alpha = "1/2" (W_v, W_o, W_up, W_down, ln_attn, ln_mlp get d ~ L^-1/2). The Lean hypothesis is an upper bound, so the test can become `.le(...)`, as it already does for lr at `:72-75` ("which the hypotheses (`Upper` bounds) admit") |
| `tests/test_attention_coherence.py:99-103` | `products = {g["lr"] * g["weight_decay"] ...}`; `assert max(products) - min(products) < 1e-12 and abs(min(products) - 0.1) < 1e-12` on `dc.build("transformer", "B", "adam", 8, 0)`; arm B = `Mono.of(depth="-1/2")` (`experiments/depth_coherence.py:49`) | YES (alpha = 1/2). Purpose is the reduction claim's "(lr wd depth-independent)" premise above |
| `tests/test_weight_decay.py:45-51` | `assert r.weight_decay == -r.lr` on `deep_transformer(modern=True)` (derived alpha = 1) for ADAM, SGD, MUON | not by rho = 1−alpha (alpha = 1); yes if any group there is classed lazy |
| `tests/test_weight_decay.py:336-345`, `:347-355`, `:358-365` | "init" reading: `wd == (mu − radius)*2 − lr`; gauge invariance of `lr + wd` | no ("init" untouched; gauge test holds if rho is gauge-invariant) |
| `tests/test_references_completep.py:126-129` + `tests/references.py:179-184` | `assert got != claimed, "... now agrees; remove its disagreement"`; `assert got == (-rule.lr if quantity == "weight_decay" else ...)`; reason text "CompleteP explicitly gives AdamW lambda no depth correction, so lr*lambda scales as L^-1/2. The engine's update-radius decay rule keeps lr*weight_decay constant" | YES: with rho = 1/2 on alpha = 1/2 hidden weights the engine equals CompleteP's `n(1)` (`references.py:69`), so the 4 non-QK disagreement entries must be deleted (as `904a097` did). W_q/W_k stay under `_COMPLETEP_LITERAL_SCORE` (`:192`) |
| `tests/test_seeded.py:323-324`, `:576-585` | "lr wd fixed in width (decay radius "update")": width only, MLP chain | no (depth-only rho) |
| `tests/test_grown_map.py:747-765` | "the engine's decay is sized by the init (lr wd = ...)" | depends on its graph; UNVERIFIED |
| `tests/test_batch_duration.py`, `test_duration_exponent.py:56`, `test_adam_sde_limit.py:20`, `test_claims_schedules.py:122-125` | `weight_decay_decoupled == B − D`, `weight_decay == decoupled − lr` on `sde.schedule` alone | no |
| goldens `tests/golden/derivation/*.txt` (25 files, every rule table has a `wd` column), `execution_rules.json` (`"weight_decay"` per param) | exact text | every table containing a lazy group moves. `904a097`'s per-step rule moved only `deep_alpha_half.txt` and `deep_normalized_alpha_half.txt`. `execution.txt` is Windows-only (CLAUDE.md); UNVERIFIED whether it executes decay |
| branch only: `origin/cl-fix-postnorm:tests/test_stream_map_decay.py` | `assert {rules[name].lr + rules[name].weight_decay for name in rules} == {ONE}` | YES (written to pin the shipped rule on the mapped gains) |

## 3. What PR #421's lead tried (`origin/cl-fix-postnorm`)

Sequence (commit subjects): `5465b92` stream_map introduced → `6806e41` "decay at the init radius" → `904a097` "one
per-step rule ... no override" → `e1ad890` share enters the claim as its ratio → `8131d09` revert to the shipped rule.

**(i) `6806e41`: init radius for mapped gains only.** `parameterization.py`:
```
+    maps = stream_maps(d.graph)
+    mapped = {op.param.name for op in d.graph.ops if op.param is not None and id(op) in maps}
+        radius = DecayRadius.INIT if name in mapped else DecayRadius(decay_radius)
+        wd = optimizer.weight_decay(r, lr, radius.value)
```
Message: "An in-stream gain decays at its init radius (wd L^-1, was L); executed long-run on the shipped optimizer."
Its test (`6806e41:tests/test_stream_map.py:163-204`, later deleted): 800 AdamW steps, 3 seeds, depth ratios 2/4/8,
base lr 0.02, `base_weight_decay=25.0`, gains only: asserts the gains' RMS slope over depth equals the init's (0) at
the derived decay and falls by more than `2*SMALL_SIZES` at the mutant `wd + L^2` (d free of depth). A role-specific
override (name set from `roles.stream_maps`): removed in the next round.

**(a) `904a097` + `e1ad890`: per-step share "where the weight acts", engine-wide.**
```
+def _update_share(d: Derivation, name: str) -> Mono:
+    """One step's own change of what parameter ``name`` holds at a use's output, relative to that output (at most 1):
+    the least over its uses, the one its decay disturbs most."""
+    return mono_min((ONE, *(d.own[op.output.name] - d.forward[op.output.name].min(ONE) for op in d.graph.ops
+                            if op.param is not None and op.param.name == name and d.own.get(op.output.name) is not None)))
```
and in `Optimizer.weight_decay(..., share)` (`e1ad890` form):
```
+        if r.sigma is None:
+            ratio = ONE
+        else:
+            ratio = r.mu - r.sigma if radius == "init" else share * Fraction(1, 2)
+        return WEIGHT_DECAY_EQUILIBRIUM.exponent(ratio=ratio, lr=lr)[0]
```
So d = share = own/forward at the use's output (P_fn), 1 for zero init. Result in `deep_alpha_half` (Adam, mup),
master → `904a097`:

| param | lr | wd master | wd share rule | d share rule |
|---|---|---|---|---|
| ln_attn, ln_mlp | L^-1/2 | L^1/2 | 1 | L^-1/2 |
| W_v, W_o, W_up, W_down | L^-1/2 n^-1 | L^1/2 n | n | L^-1/2 |
| W_q, W_k | n^-1 | n | n | 1 |
| q_norm, k_norm | L^-1/4 | L^1/4 | L^1/4 | 1 |
| embed, ln_f, unembed | unchanged | | | 1 |

Note W_q, W_k and the q/k gains are NOT lazy under this rule (rho = 0), unlike "all alpha<1 block params rho = 1−alpha".
Goldens changed: exactly `deep_alpha_half.txt` and `deep_normalized_alpha_half.txt` (wd cells; `git show --stat
904a097`). `tests/references.py` dropped the CompleteP alpha-half wd disagreement. Mapped gain: wd L^0 (d ~ L^-1).

**(b) "read at the parameter" (step / weight entrywise, P_par).** No commit contains it. Only the findings line:
"Read at the parameter (step / weight entrywise) it moves 22 goldens' width cells." UNVERIFIED from code (consistent
with d = lr·U/s = n^-1/2 for every Adam hidden matrix, which touches nearly every golden).

**What failed.** No test log is on the branch. Recorded reasons: `8131d09` message "it breaks the one lr wd every group
shares (duration rules, the trained-substack theorem's hypotheses)"; findings: "breaks the one lr·wd shared by every
group that the duration rules (`lambda is undetermined`), the trained-substack theorem's hypotheses and
`tests/test_attention_coherence.py` rest on". Mapped to code (inferred, not run): `seeded.py:399` (this is the seeded
saddle escape, not `sde.py`: "duration rules" is loose); `tests/test_claims_trained_substack.py:78` at alpha = 1/2 (an
equality test on an upper-bound hypothesis); `tests/test_attention_coherence.py:99-103` (arm B). The Lean hypotheses
themselves are not broken (table 2). `8131d09` also restored the CompleteP disagreement and `solve.py:3556` upstream
premises on frozen parameters (unrelated).

**`origin/cl-fix-postnorm:tests/test_stream_map_decay.py` (final).** (1) `parameterize` equals `ADAM.weight_decay` for
both radii on `conformance_graph(weights=True)` and all `lr + wd == ONE`. (2) One AdamW step on the gains-only graph
(`bias=False`, matrices frozen), `GraphModel` + `EngineOptimizer(param_groups(model, 1e-3, BASE_EPS, optimizer=ADAM,
base_weight_decay=None | 1.0, base_betas=DEFAULT_BETAS))`, depth ratios (1, 2, 4, 8) of base depth 2, same seed; decay
displacement = decayed step minus undecayed step; asserts slope(update) = lr's depth exponent and slope(decay) = (lr +
wd)'s, within `SMALL_SIZES`, at wd shifted by L^0, L^+1, L^-1. (3) `conformance(TRAINED(), ADAM, "depth", **DEPTH,
base_weight_decay=100.0)` has no off-slope check. (4) A branch's wd or lr a depth factor too large fires at its output.

## 4. Mapped gains versus the other gains; the blind solver

- **Mapped (in-stream) gain** (branch only): the gain of the one normaliser of `x = T(x + f(x))` admitted by
  `roles.maps_stream` (`origin/cl-fix-postnorm:tensor_engine/roles.py:463-500`: a chain reading only the stream, identity-
  at-init ops plus at most one `NORMALISER` "at a uniform positive gain" or one `RECTIFIER`). `stream_map` reads it as
  the residual `x + (T(x) − x)`; "the changes its own parameters' updates build, one write per block, add over depth as a
  residual's" (`primitives/stream_map.py:6-9`, delta rule `Sum(SumGains(DEPTH, ...), Change(1))`). Hence sigma = 1,
  lr L^-1, and it is allowed to be lazy by the stream's depth only (`solve._own_budget`, branch `solve.py:553-563`).
- **Pre-norm block gain** (`ln_attn`, `ln_mlp`): inside the branch; its change reaches the stream through the branch
  multiplier L^-alpha. alpha = 1: lr 1, wd 1. alpha = 1/2: lr L^-1/2 (golden above), the depth factor needed for the
  L-sum of own changes; share L^-1/2.
- **Final-norm gain** (`ln_f`): after the stream, one use, lr 1, wd 1, non-lazy.
- **q/k-norm gain**: at alpha = 1/2 init L^-1/4, lr L^-1/4 (sigma = mu: step relative to weight Θ(1)), wd L^1/4, d ~ 1
  under both tried rules.
- **Unit gauge**: master `UnitInit.multiplier = ONE if r.sigma is None else r.sigma` (`parameterization.py:51-56`); stored
  init 1, stored lr = (mu − sigma) − step. `weight_decay` reads only mu − sigma and the stored lr, so d is the same as
  in the mup gauge (claim text `schedules.py:438-439`: "wd is gauge-invariant given the stored lr";
  `tests/test_weight_decay.py:358-365`). `Gauge.unit` / `Rule.unit` / `UNIT_BASE_RATIOS` exist only on the branch's
  base (`origin/cl-fix-postnorm:tensor_engine/assumptions.py:1095-1101`): "one base lr, eps and weight decay serve every
  group ... a choice of O(1) constants, not derived". In the unit gauge every stored weight has s = 1, so P_par gives
  d = stored lr there and d = lr/s in mup: the same number, so P_par is gauge-consistent but equals E's square root.
- **Blind solver, wave 6** (`origin/cl-blind-w6:results/blind/P420_bert/`). The objective was GIVEN in the prompt
  (`blind_prompt.md:47-49`): "Decay stays the size of the update, measured where it matters: one step's decay of P
  (`lr * wd * P`) changes the output of the layer P feeds by the same order as one step's gradient-driven update of P
  does in the trained (aligned) regime". The derivation (`blind_answer.md:48-52`, `:58`, `:73`):
  > "These sit on the stream, and there are 2L of them. A gain or bias step of `lr` changes the stream by `lr`, so lr ∝ L⁻¹."
  > "Gain decay: the gain stays about 1, so decay moves the stream by lr·wd·1 against an update of lr. That gives wd (0, 0)."
  > "Bias decay: the bias is zero-init, so its magnitude is about lr ≈ 1/L. Decay of lr·wd·(1/L) against an update of lr gives wd L⁺¹."
  > "For gains, I take |P| ≈ 1; decay pulls towards 0 rather than towards the init value of 1, so rule 5 is only loosely meaningful there."
  > "**LayerNorm gain wd.** As noted above, the criterion is ambiguous; I used (0, 0)."
  So wd ~ L^0 is P (per-step match, |P| = 1), flagged ambiguous by the solver. The same answer keeps d fixed for the
  branch-output weights: "wd is n·L, so lr·wd is fixed" (`:43`; init L^-1 n^-1/2, lr L^-1 n^-1: step/weight Θ(1)).
  Referee (`referee_answer.md:93`): "the gain sits at 1, so its wd stays 0 (agreed)". The engine frozen for that case
  (master, pre-fix) gave the in-block norms lr 1, wd 1 (`engine/table.txt`), i.e. the post-norm bug, not a decay verdict.

## 5. Composition with batch/duration

Yes, multiplicative, with no change to `sde.py`. `parameterize` computes the width/depth `wd` first (`:231`), then
`wd = _schedule_factor(wd, extra.weight_decay)` (`:236`), `lr = _schedule_factor(lr, extra.lr)` (`:234`), where
`_schedule_factor` returns `base + factor` (`:59-65`). `extra.weight_decay = decoupled − lr_sched` (`sde.py:1288`), so
rendered `lr + wd = (lr + wd)_{n,L} + weight_decay_decoupled`: a per-group L^-rho rides through and gives
`d = L^-rho · (B/D)` at Δ = 1. `sde.schedule` takes no width/depth input except the coupled-L2 `parameter_scale`
(`parameterization.py:208-209`: `r.sigma - gauge.multiplier(r)`), and `zero_init=r.sigma is None` (`sde.py:97` of
`parameter_schedules`). Caveats: (1) the coupled-L2 branch (`:238-240`) overwrites wd and never calls
`Optimizer.weight_decay`, so a new rule does not reach gradient-coupled L2; (2) an `Undetermined` on either side wins
(unasserted duration exponent: `decay = unasserted`); (3) with Δ ≠ 1 `_trained_scale` picks max(init, Δ) on B, D only: the
batch/duration "trained scale" and a depth "lazy" share are two separate notions of the weight's scale that the code
never reconciles; (4) `ISO_HORIZON`'s "decay fixed in normalised time" then holds along B, D only (d·K ~ L^-rho).

## 6. Reusable executed-decay code (all CPU)

| what | entry | size | how groups are built |
|---|---|---|---|
| `experiments/wd_momentum_equilibrium.py` | `python -m experiments.wd_momentum_equilibrium` | 64x64 float64 weight, 8000 steps (4000 burn), 3 seeds, 13 cases | raw dict group: `dict(params=[W], lr=ETA, direction=..., weight_decay=ETA_WD/ETA, eps=1e-12, betas=...)` → `EngineOptimizer([group])`; noise or scale-invariant gradients; ratio vs `decay_correlation_factor`. No engine rules, one weight |
| `tests/test_weight_decay.py:503-528` (`slow`) | `test_shipped_optimizer_momentum_inflates_weight_decay_equilibrium` | 64x64, burn ≥ 1000 + 2000 steps, 5 params | raw dict group with `"sphere": False, "out_ndim": 1`; asserts measured K within 3% |
| `tests/test_weight_decay.py:443-469`, `:287`, `:216-251` | radius recursion, Adam tangent orbit, sign-teacher / iid-mean counterexamples | small | raw groups |
| branch `tests/test_stream_map_decay.py` | `_displacements` / `_slopes` | post-norm stack d_model 64, d_ff 128, depth 2·(1, 2, 4, 8), batch 4, seq 1; ONE step per depth | `GraphModel(graph, derivation, rules, shape)`; `EngineOptimizer(param_groups(model, 1e-3, BASE_EPS, optimizer=ADAM, base_weight_decay=decay, base_betas=DEFAULT_BETAS))` (`tensor_engine.torch_model.param_groups`); rules edited with `tests.test_conformance._shifted` |
| `6806e41:tests/test_stream_map.py:163-204` (deleted) | `_gain_radius` / `_radius_slope` | same stack, 800 steps × 3 seeds × ratios (2, 4, 8), base lr 0.02, base wd 25.0 | same `GraphModel` + `param_groups` path; measures gains' RMS slope over depth: the long-run E-versus-P discriminator (findings: slope +0.02 at wd L^-1, −0.64 at L^0, −1.57 at L) |
| branch `validate.conformance(..., base_weight_decay=100.0)` | `tests/test_stream_map_decay.py:decayed_depth_checks` | conformance case sizes above, `powered_seeds(10)` | shipped conformance path with decay on every group |
| `experiments/depth_coherence.py:72-85` `build(arch, arm, opt, depth, seed)` + `tests/test_attention_coherence.py:99-103` | alpha = 1 (arm A) or 1/2 (arm B) transformer `Probe` | depth 8 in the test | `param_groups(model, 0.003, BASE_EPS, optimizer=optimizer, base_weight_decay=0.1 / 0.003, base_betas=(0.9, 0.99))` |
| `tests/test_half_depth_scores.py:23-31` | `experiment.train(GRAPH, derivation, DEPTH, 0, 3, base_weight_decay=0.1)` | 3 Adam steps | gauge-exactness check with decay |
