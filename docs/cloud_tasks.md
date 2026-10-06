# Cloud tasks

Self-contained work packages, each a few hours of work for cloud agents (CPU only, no GPU, own copy of the repo). Launch one with:

> Read docs/cloud_tasks.md and do task Tn.

Each task is partitioned to touch its own files, so the tasks can run in parallel and merge cleanly. **Wave 1**
tasks can start from master now. **Wave 2** tasks wait until the `frontier-arch` branch and the maintenance pass
have landed on master; their brief says so.

## Rules for every task

- **Read first:** `CLAUDE.md`, then the docs your task names. The rules there apply in full:
  - fully general, with no architecture-, layer-role- or optimizer-specific code outside its primitive or
    transform;
  - theory-only: never fit a constant;
  - published rules are references, not ground truth;
  - three seeds before an experimental claim.
- **Branch:** start from master and work on a new branch. Commit messages end with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. When done, push and open a PR titled `[Tn] <title>`.
- **Stay in scope.** Edit only the files your task names, plus new files.
  - Shared registries such as `tensor_engine/claims/__init__.py` (area list) and `formal/TensorEngine.lean` (root
    imports) are append-only: add your lines and touch nothing else.
  - Regenerate generated files with the generator commands; never hand-edit them.
- **Don't edit `docs/findings.md`, `docs/findings_log.md`, `docs/todo.md` or `docs/formalization.md`.** Write `docs/drafts/Tn.md`
  instead, with three sections: a findings entry, todo changes, and formalization-checklist changes. The main
  session folds it in.
- **Lean on Linux:**
  - install elan with Lean 4.34.1;
  - in `formal/`, run `lake exe cache get` (prebuilt Mathlib), then `lake build`;
  - only the axioms propext, Classical.choice and Quot.sound are allowed, with no `sorry` and no `native_decide`;
  - the `/d/Lean/...` paths and the lake lock in CLAUDE.md are for the local Windows machine, not for you.
- **Claims are single-source.** Each claim lives in `tensor_engine/claims/<area>.py`. Regenerate with
  `python -m tensor_engine.claims --write [--area X]` and `python -m tests.gen_rulecheck_claims`.
  - Size convention: never state exact laws `(n N : ℝ) = c·N^v` on growing rays. Use `Rules.SizeTheta` bounds,
    and give every headline theorem a non-vacuity witness on a growing ray.
  - Say exactly what a theorem bounds: the executed values or the engine's decomposition, with probability one or
    on an event.
- **Engine bugs:** if you find one, fix it generally, add a regression test, and describe it in your draft.
  - The behaviour dump (`tests/test_behaviour_dump.py`) must stay byte-identical unless your fix intentionally
    changes it. If it does, explain every changed line.
- **Tests:** run targeted tests while iterating, then the full `python -m pytest` once at the end (~20-30 min).
  Report the counts in the PR.
- **Statement quality bar.** Lean checks proofs, not statements. Before opening the PR, review every headline
  theorem adversarially and put a table in the PR body. For each theorem give:
  - what it bounds: the executed network, the engine's model, a closed form, or the limit;
  - its hypotheses, and which of them could fail at a Gaussian init or in real training;
  - whether its witness is nondegenerate: not a one-point space, not a zero or constant history, not a probability
    bound that only becomes nontrivial at astronomical width;
  - whether the prose overstates it.

  If a statement is weak and a stronger one is reachable, prove the stronger one rather than documenting the
  weakness. If it is not reachable, don't present it as a headline result.
- **Subagents:** if you can spawn them, workers use Sonnet. Their output is checked by tests and Lean.

## Wave 1 (start now)

Wave 1 (T1–T7) landed in PR #2 (2026-10-03).

### T1 — Depth α on both sides: pre-norm limits for α ∈ [½, 1) and the trained stack
One agent owns all pre-norm stack theory: the limit side and the trained side share the stack's definitions.

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: Depth limits for α ∈ [½, 1)
Todo P0.7.4. Every Lean limit is a width limit; round 5's pre-norm limit (`claims/prenorm_limit.py`) has a
depth-uniform bound only at α = 1.
- Template: the width limit at fixed depth L, then prove the limit object is Θ(L^e) with e the engine's exponent.
- Do α ∈ [½, 1) for the pre-norm residual stack: forward, and one SGD / Adam step.
- Also: ε = 0 in training for pre-norm (round 5 left it open).
- This is the CompleteP vs Complete(d)P question on the limit side. Say exactly which exponents hold at α = ½ and
  what extra condition, if any, they need.
- Scope: `claims/prenorm_limit.py`, `Proofs/PreNormLimit*`, new files.

#### Part B: α = ½ in the trained stack: derive HDEPTH
Round 5's `prenorm_adam_trained_alpha_half` assumes HDEPTH: different blocks' propagated changes add incoherently,
up to a constant κ. Either derive it from the graph's structure and the init (a high-probability event), or prove it
can fail, with a counterexample history.
- Add α = ½ with a nonzero training history, as round 5 did for α = 1.
- Scope: `claims/trained_deep.py`, `Proofs/TrainedDeep*`, new files.

#### Part C: Muon, norm gains and attention inside the trained stack
Round 5's trained pre-norm stack covers Adam, relu MLP blocks and gain-free RMS norms. Extend it to:
- Muon updates;
- learned norm gains;
- an attention sublayer inside the block.

Reuse round 4's Muon trained bounds and round 5's trained attention block.
- Scope: new `claims/trained_stack.py` and `Proofs/TrainedStack*`. Import from TrainedDeep / TrainedAttention; don't
  edit them.

### T2 — Attention theory: a real witness, step 2, Adam, and the `unit_scores` puzzle
Trained attention and the attention limits share their setup.

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: A nondegenerate attention witness
Round 5's trained attention theorem has a weak non-vacuity witness: a one-point space, H = 1, attention weights
zero.
- Give a Gaussian-init witness with nonzero attention weights.
- Bound the probability of the norm-input lower-bound event, which is currently a hypothesis.
- Scope: `claims/trained_attention.py`, `Proofs/TrainedAttention*`.

#### Part B: Attention after step 1, and the `unit_scores` discrepancy
- Round 5 proved attention is exactly uniform after step 1 in the μP limit. Prove the scores are nonzero at
  step 2.
- Add Adam to the attention limit (now SGD only).
- Investigate todo P0.5's `unit_scores` puzzle: the limit says scores grow ~ r^½ at step 2, but finite width shows
  none up to r = 64 over 3 steps. Either the coefficient is tiny or the limit is wrong. Resolve it, in theory first,
  then with CPU numerics.
- Scope: `claims/attention_limit.py`, `claims/attention_heads.py`, `Proofs/AttentionLimit*`,
  `Proofs/AttentionHeads*`. Touch `tensor_engine/tp/` only to fix a bug: T5 restructures it.

### T3 — Optimizer limits: reuse coherence, singular batches, rank-capped Muon and its regime
Adam's coherence for reused weights and Muon's rank-capped limit come from the same batch / position machinery, and the rank-capped limit tells the transform when to switch rank regime.

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: Adam / sign coherence for reused weights and positions > 1
Todo P0.7.3. A reused weight's gradient sums over its uses (positions, tied weights, shared heads), and the
engine's sign-coherence law (fan_in / √P_eff) rests on the unproved hypothesis `sign_coherent_actions` (engine
finding 6 in docs/formalization.md).
- Prove the sign / Adam update's action on a weight used at P > 1 positions with batch > 1, in the
  infinite-width limit, extending `claims/adam_batch.py` / `Proofs/AdamBatch`. Derive P_eff, or show what replaces
  it.
- If the derived law differs from `calculus.py`'s, fix the transform's rule generally.
- Scope: `claims/adam_batch.py`, new `claims/adam_positions.py`, `Proofs/AdamBatch*`, new Lean files, and
  `calculus.py` only if the rule changes.

#### Part B: Singular-Gram batches and rank-capped Muon
Round-4 leftovers:
- the batch limits assume a nonsingular Gram matrix; cover the singular case;
- Muon whose update rank is capped by batch × positions < width (the rank-one regime).
- Scope: `claims/batch_limit.py`, `claims/muon_batch.py`, their Proofs.

#### Part C: Muon's rank regime from structure
Todo P0.5: choose Muon's rank regime (flat spectrum vs `rank="one"`) from batch × positions against width, in the
transform's rule. Validate the switch point with CPU measurements of Newton–Schulz updates on small matrices.

### T4 — Gaussian constants: the remaining coefficients and accurate quadrature
Both are about certified Gaussian expectations: atoms for the coefficient certificates, and quadrature that is accurate at every scale.

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: Certify the remaining 18 limit coefficients
74 of 92 limiting coefficients are certified (`claims/coefficients.py`, `tools/coefficient_certificates.py`,
`Proofs/Coefficients`). Certify the other 18, adding new atoms as needed, the way Φ and arctan were added. Where one
can't be certified, say why.
- Scope: those files, plus `claims/coefficient_certificates.py`.

#### Part B: Quadrature accuracy at large input scale
Todo P0: `constants.gaussian_mean` / `act_rms` (120-node Gauss–Hermite) are inaccurate for input_rms ≳ 4, because
kinks at scale 1/r fall between nodes (`tests/test_claims_act_lower.py` records it).
- Replace them with a composite or rescaled rule that is accurate at every scale, with an error bound.
- Unit-scaling outputs at rms ≈ 1 must not change beyond ~1e-10.
- Scope: `constants.py`, `tests/test_constants.py`, `tests/test_claims_act_lower.py`.

### T5 — LoRA and pretrained graphs: the limit, A's init, and the frozen-parameter leftovers
Everything about adapters on a frozen pretrained base. Part B edits `rules.py` / `solve.py` lightly; keep those edits minimal and local, since the frontier branch and the maintenance pass also touch them.

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: LoRA in the Tensor Programs limit, and the A-init question
- Todo: the TP limit can't represent LoRA's adapters. A's CLT init makes A x a fixed-dimensional O(1) Gaussian
  fluctuation (rank r is fixed), whose LLN limit is 0, so in the limit the adapters never move. Represent
  fixed-dimension CLT outputs as random variables in `tensor_engine/tp/`, so the LoRA limit is nontrivial.
- Then use it on the open question in findings (2026-10-03, "LoRA gap"): the engine gives A init std n^-1 (readout
  geometry, fixed fan-out), while reference LoRA uses n^-1/2.
  - In the limit, which is maximal?
  - Does the engine's rule miss an effect: the adapter path's init output feeding B's update, with B zero-init?
  - If the theory says the engine is wrong, fix the rule generally (geometry, not a LoRA special case).
  - CPU coordinate checks at small widths are fine.
- Scope: `tensor_engine/tp/`, `tests/test_tp*.py`, and the linear primitive's rule only if the theory demands it.

#### Part B: Pretrained-graph leftovers
From todo P0, "Frozen parameters":
- free multipliers in a fine-tuning graph are re-derived, but should be pinned to the pretraining derivation's;
- `rules.forward` of a linear op with a random part ignores its grown part, so a pretrained head's init logits are
  reported n^-1/2 when they are O(1);
- the last block's c_out adapter changes ~n^-1 slower than predicted: explain it.

### T6 — Theory of the anytime schedule: averaging power and decay exponent
Both live in one noisy-quadratic model with a power-law spectrum and polynomial averaging: build it once.

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: Averaging power r from theory
Todo P1.9. The anytime recipe evaluates a polynomial weight average x ← x + c(W − x), c = (r+1)/(t+r+1), with r
chosen on validation (r = 16 almost everywhere, sometimes 8).
- In the noisy-quadratic model with a power-law spectrum and the anytime schedule η ∝ t^-α, derive the optimal r:
  bias lag against the (r+1)²/(2r+1) noise cost.
- Is it constant? Does it depend on the spectrum exponent, α, or the switch time?
- Check the derivation numerically on CPU simulations of the noisy quadratic. If it gives a rule, add it to
  `sde.py` as a function with a test. Don't change the shipped default without evidence.
- Scope: `sde.py`, new `experiments/averaging_theory.py`, tests.

#### Part B: Why α = γ is falsified (duration exponent)
Findings 2026-10-02: the tuned peak lr's horizon exponent γ is ~0.36. The noisy-quadratic prediction that the anytime
decay exponent should equal γ is falsified: α = 1/3 loses to α = ½ at 8000 steps. The candidate causes are:
- the weight averaging, which per-length cosine doesn't use;
- the switch transient;
- γ varying with T.

Analyse each in the noisy-quadratic model with averaging, then confirm with CPU simulations. Deliver a theory of
the right decay exponent for averaged anytime training, and say what it predicts for the transformer runs.
- Scope: new `experiments/anytime_theory.py`, `sde.py` only if a rule changes, and the draft.

### T7 — Random-matrix statistics of optimizer updates: SOAP's spread and the confinement detector's null
Both predict statistics of orthogonalised / rotated update matrices from random-matrix models and check them on CPU.

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: Predict SOAP's rotated-gradient spread
CLAUDE.md open question: SOAP's lr drift comes from the rotated gradient's spread, a structural input
`Rotated(spread=...)` measured ~(0.75, 0.2). Predict it from theory: the gradient's spectrum in the
preconditioner's eigenbasis under random-matrix models of the gradient covariance. Validate on CPU with small
matrices.
- Scope: `calculus.py` (`Rotated`), new `experiments/soap_spread_theory.py`, tests.
- Note: a previous measurement ran at ε = 1e-8, below float32 resolution there. Use ε ≥ 1e-5 or float64.

#### Part B: Confinement detector follow-ups
From todo P1.11a:
- Model Adam's early-step preconditioner, sign-like for ~10 steps, in the transform's rule, so the first window can
  start at step 0.
- Give the null's spread model for sign (Lion) steps, which is untested.
- Derive a floor on the null's own accuracy, or a threshold that doesn't tighten below it.
- Make the noise walk use the per-shape orthogonalisation map, not the shape-independent table.

All on CPU.
- Scope: `walk.py`, `calculus.py` (transform rules only), `tests/test_confinement*.py`,
  `experiments/confinement_null.py`.

## Wave 1b (start once PR #2 is merged on master): strengthen wave 1's weak results

An adversarial statement review of PR #2 (findings 2026-10-03, cloud tasks T1-T4) found headline results that are
correct but weaker than advertised. These two tasks make them strong. **T13 can start once PR #2 is on master.
T14 waits for the maintenance pass to land:** its scope (`tools/behaviour_dump.py`, `tests/golden/`,
`tests/test_rulecheck*.py`) overlaps that branch.

### T13 — The pre-norm stack, strengthened: gradient-based histories, ε = 0 training, depth bounds without 1/ε
Do the parts in order; your branch may touch the union of their scopes.

#### Part A: HDEPTH for gradient-based histories
`prenorm_hdepth_from_symmetry` assumes BSym (`Proofs/TrainedDeep/Sym.lean`): every step and grown part must be fixed
under a flip of W0_B,l. Every gradient-based history breaks that at step 1, so for real training α = ½ still rests on
HDEPTH (measured κ ≈ 1.0-1.5).
- Prove HDEPTH / κ = O(1) w.h.p. for the first gradient step (t = 1) from a Gaussian init of the pre-norm stack, by
  exact Gaussian conditioning or a leave-one-out argument. Then extend to a fixed number of steps t if you can.
- Restate the α = ½ trained theorem under it, with a witness whose history is the real backprop gradient.
- If t = 1 fails, find why, and give a counterexample or a sharper hypothesis.

#### Part B: ε = 0 training with HPOS beyond t = 0
`prenorm_t_steps_eps0` discharges HPOS (norm moments bounded below) only at T = 0. Prove HPOS for t ≥ 1 for small
enough learning rates and finite T (continuity of the limit moments in η, with an explicit radius), and give a
nonzero-lr instance.

#### Part C: a depth-uniform bound that is not void
`prenorm_depth_incoherence` has the constant exp(128·κ0·c0²A²·4γ²/ε), about exp(1e15) at ε = 1e-12.
- Redo it with the norm-input lower bound ρ (round 5's `prenorm_step_*_scaled`: Jacobian ≤ 2|γ|/ρ) in place of 1/ε.
- Discharge the backward bound D at α = 1 instead of assuming it.
- State the constant numerically at a realistic configuration.

#### Part D: Muon with real steps
The Muon trained-stack theorems' only witness is the zero history. Give a witness with nonzero Newton–Schulz steps,
ideally of the backprop gradient (then of a fixed matrix, if that is all you can reach). Do the same for the gain
theorems' Muon part.

Scope: `claims/prenorm_limit.py`, `trained_deep.py`, `trained_stack.py`, their Proofs, and new files.

### T14 — Attention, coefficients and the rule model, strengthened
Do the parts in order; your branch may touch the union of their scopes.

#### Part A: step 2 as a theorem about the limit
`attention_step2_closed_form` proves `ring` identities on hand-defined polynomials
(`Proofs/AttentionLimit/Step2.lean`).
- Prove that the limit calculus's step-2 score moment (`attnMomStar` at step 2) equals the closed form, so "scores
  are nonzero at step 2 in the μP limit" is a theorem about the limit object.
- Reconcile the finite-width gap: 9-15% at η = 1.0, against 1-3% for Monte Carlo of the limit. Is it a finite-n
  correction, or a model mismatch?

#### Part B: a witness that tests 1/T and the event's mass at real widths
- **Witness:** `trained_attention_gaussian_witness` uses V = H = T = 2, where the value-independence hypothesis
  reduces to Jensen. Give a witness at general T (and H ≥ 2) that exercises the 1/T averaging.
- **Probability bound:** the lower-event bound P(Eᶜ) ≤ … drops below ½ only at N ≈ 2^24. Sharpen it with
  chi-square tails instead of the crude union bound, so the event has proved mass at realistic widths (N ≤ 4096).
  State the N where it crosses ½.

#### Part C: query/key independence
`contract_init_forward` (`Generated/Attention.lean`) assumes the query and key rows are unconditionally independent.
That fails for the self score, where q and k read the same token. T4 cites it under the conditional reading
`qk_independence`.
- Restate it conditionally: independent W_q and W_k given the input, with the self score handled.
- Fix every reader: the rule, the coefficient certificates and the attention proofs.

#### Part D: the coefficient certificates, strengthened
- Prove `elementary_sup_bounds` in Lean instead of grid-checking it.
- Tighten the boxes or intervals where the enclosures are tiny (e.g. `mu[W_o]` ≥ 2.9e-25), so each lower bound is
  a meaningful constant.
- Try to reach the remaining 9 of 92.
- Say precisely, per coefficient, which readings remain assumptions.

#### Part E: close the Python-Lean rule drift
T5 made `rules.forward` add a grown-part change term for a pretrained weight with a random part. The Lean rule model
(`Rules/Model.lean`, `Proofs/RuleCheck`) has no such term, and the differential test misses it.
- Add a behaviour-dump graph with a pretrained random weight; the differential test should fail.
- Add the term to the model with its soundness proof, so the test passes.
- Extend `tests/test_rulecheck.py`'s coverage gate so that every branch of a primitive's rule, not just every kind,
  is exercised by some differential query.

Scope: `claims/attention*.py`, `trained_attention.py`, `coefficients.py`, `coefficient_certificates.py`,
`tools/coefficient_certificates.py`, `rulecheck.py`, their Proofs, `formal/TensorEngine/Rules/`, `tests/test_rulecheck*.py`,
`tools/behaviour_dump.py` (to add the graph) and `tests/golden/`.

## Wave 2 (after `frontier-arch` and the maintenance pass land on master)

### T8 — Uniqueness, part 2: explain the anomalies, state the desiderata, make the order irrelevant
Continues PR #1 (`tensor_engine/uniqueness.py`).

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: Explain the uniqueness certificates' anomalies
From the uniqueness findings (2026-10-03), using `tensor_engine/uniqueness.py`:
- Why does grouped K/V remove the attention branch's depth trade-off on the depth axis alone, but not on depth +
  width?
- What is nGPT's bounded `sigma[unembed]` trade-off with the embedding lr and the residual steps? It bears on the
  open question of whether HyperP's logits grow as √width.

This is analysis, plus tests that pin the explanation.
- Scope: `tests/test_uniqueness.py`, new tests, and the draft. Engine changes only for a bug.

#### Part B: State the implicit desiderata; make the order irrelevant
From the uniqueness findings. The solver's priority order silently enforces two desiderata:
- hidden tensors are Θ(1), not just O(1) (nondegeneracy wherever a non-homogeneous op reads them);
- blocks are not lazy (a branch's own update is Θ(1) relative to its own init contribution).

State both as constraints or derived structure. Then rerun the uniqueness certificates until every axis is
order-independent up to a reported gauge, and make `derive` report undetermined objectives. Expected: α = 1 then
follows from the non-laziness desideratum; say so in the draft.
- Scope: `solve.py`, `uniqueness.py`, solver certificates, tests.

### T9 — Derive the propagation reading instead of choosing it
The highest-leverage correctness item; large on its own (rules core, provenance, the Lean rule model, pre-registered predictions).

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: Derive the propagation reading instead of choosing it
Todo P0.7.1, the highest-leverage correctness item.
- Rule-level claim: exponent(W₀ Δx) = max(CLT gain · |Δx|, coherent gain · |W₀ᵀ-built part of Δx|). Prove it sound
  from the Ż theorem (`netsor_yang_zdot`).
- Extend `provenance.py` to carry the size of each transpose-built part.
- Remove the `delta_propagation` knob, or make it a derived default.
- Pre-register the engine's current predictions first. Expected changes: readouts (engine finding 7), tied blocks
  (finding 8), tied heads / shared QK (todo P0.5), GQA's shared K/V.
- Scope: `rules.py` (`propagation_gain`), `provenance.py`, `assumptions.py`, the linear primitive, claims, the Lean
  rule model.

### T10 — The master theorem for real transformers: rectangular weights, then per-head blocks
Sequential within one agent: per-head blocks build on the rectangular extension.

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: Rectangular weights in the master theorem
Todo P0.7.2, part 1. Extend the resampling law and NETSOR⊤+ to dimension classes n_a = ρ_a n: rectangular weights
and MLP expansion ratios.
- Scope: `claims/limits.py`, `claims/gaussian.py`, `claims/programs.py`, their Proofs, new files.

#### Part B: Per-head blocks: attention as H → ∞
Todo P0.7.2, part 2. Fixed-size per-head coordinate blocks in the master theorem, so a
softmax acts per head. Redo the attention-heads limit with head_dim fixed and H ∝ n. Also covers GQA / MQA and MoE
experts.

### T11 — O(1) constants from the limit
Large on its own. Starts after T3 and T4 merge (it uses their coherence results and Gaussian atoms), ideally after T10.

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: O(1) constants from the limit
Todo P0.7.6. Add a claim family for each primitive's and transform's step-1 limit coefficients (forward, backward,
update; e.g. a sign step's E|Z| = √(2/π)), proved in Lean and computed by the engine. Turn them into per-group
function-space lr constants.
- The question they answer: do theory-derived per-group constants explain the measured spread (hidden / embedding /
  vector up to ~5x; on the sphere: head ~4x smaller angle, vectors ~1.5x larger lr)? Predict the numbers. GPU
  validation happens locally.

### T12 — Primitive coverage: Tensor Programs limits for the frontier primitives, and the dropout leftovers
Both add the missing limits / frontend support for primitives that lack them.

Do the parts in order; each part is a self-contained piece with its own scope. Your branch may touch the union of the parts' scopes.

#### Part A: Tensor Programs limits for the frontier primitives
Add `Primitive.limit` for the frontier primitives that lack one: top-k `route`, `grouped`, `hyper_residual` /
`sinkhorn` / `mix`, `delta_rule`, `pool` / `keymask`, and `depth_stack` / `depth_read`. Run the TP-vs-engine
comparison (`tensor_engine/tp/compare.py`) on the DeepSeek / Kimi replicas' block graphs, and report any exponent the
limit contradicts.

#### Part B: Dropout leftovers
From todo P0, "Dropout":
- trace `nn.Dropout` / `F.dropout` (p > 0) and drop-path in the frontend as dropout ops;
- add the TP limit and nondegeneracy rows for dropout graphs;
- add attention-probability dropout (a mask on the softmax output) and its sequence-length rule.
