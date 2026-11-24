# Shared brief: what should the engine's weight-decay rule preserve?

Repo: /home/user/Tensor-Engine (read CLAUDE.md first; its rules bind you). You are a worker for a research lead.
**Binding rules for you:** theory only, nothing fitted to data; papers are references, not ground truth, and every
rule attributed to a paper must be quoted with its source anchor from `docs/papers/<paper>.md` (never from memory);
do NOT run pytest, lake, lean, builds, benchmarks, training runs or engine derivations (the lead runs those); do NOT
edit engine code, tests or docs; do NOT commit or push; never kill processes you did not start. You may read any
file, and `git show origin/cl-fix-postnorm:<path>` / `git show origin/cl-blind-w6:<path>` for the two fetched
branches. Write your report to the file named in your assignment (under
`results/pro_answers/HARD_decay_objective_parts/`), and return a <=300-word summary. Be precise and short: state
premises, give exponents as tables, mark anything you could not verify as UNVERIFIED. Use they/them for people.

## Setup and notation
One parameter group with stored weight W (entry scale s; zero-init has no s), step
`W <- (1 - d) W - eta u`, where `d = lr*wd` is the per-step decay fraction (the engine's `EngineOptimizer` executes
PyTorch-AdamW-style decay: the shrink is lr*wd), eta = lr, u = the optimizer's direction (Adam: entries Theta(1);
SGD: the gradient). K = D/B = number of steps (D tokens, B batch). Scaling axes: width n, depth L, batch B,
duration D. "Exponent" always means the power of the axis variable.

## The shipped rule (master)
`calculus.Optimizer.weight_decay` + claim `weight_decay_equilibrium` (`tensor_engine/claims/schedules.py:392`),
`parameterization.parameterize(decay_radius=...)`, assumptions `DECAY_EQUILIBRIUM`, `DECAY_STEP_STATIONARITY`
(`tensor_engine/assumptions.py:1287`), batch/duration `SDE_DECAY_DISPLACEMENT` (`claims/schedules.py:159`,
`sde.py:1283-1290`), Lean-backed decay claims in `tensor_engine/claims/decay.py`.
- Default reading "update": d = lr*wd has exponent 0 on width and depth for EVERY group (wd = 1/lr in exponents).
- Reading "init": d = (step/radius)^2 with step = eta*U, radius = init entry scale (random-walk equilibrium at
  the init radius); zero-init falls back to "update".
- Batch/duration (noise-dominated matched scale): Adam lr ~ (B/D)^(1/2), d = lr*wd ~ B/D = 1/K for every group.
- Fixed-radius sphere / manifold groups: no wd (the radius replaces it).

Engine tables the lead produced (Adam, muP gauge; n = width, L = depth; "wd" columns are update / init readings):

| class (example) | init std | lr | wd "update" | wd "init" |
|---|---|---|---|---|
| embedding | 1 | 1 | 1 | 1 |
| hidden matrix, alpha=1 block (W_up, W_o, W_q...) | n^-1/2 | n^-1 | n | 1 |
| hidden matrix, alpha=1/2 block (branch multiplier L^-1/2) | n^-1/2 | L^-1/2 n^-1 | L^1/2 n | L^-1/2 |
| readout (unembed) | n^-1 | n^-1 | n | n |
| bias (zero init) | 0 | 1 | 1 | 1 |
| pre-norm gain, alpha=1 | 1 | 1 | 1 | 1 |
| pre-norm gain, alpha=1/2 (ln_attn, ln_mlp) | 1 | L^-1/2 | L^1/2 | L^-1/2 |
| q/k norm gain, alpha=1/2 | L^-1/4 | L^-1/4 | L^1/4 | L^1/4 |
| final norm gain ln_f | 1 | 1 | 1 | 1 |
| post-norm in-stream ("mapped") LayerNorm gain, PR #421 branch cl-fix-postnorm | 1 | L^-1 | L | (L^-1) |
| post-norm in-stream bias (zero init), PR #421 | 0 | L^-1 | L | L |
SGD (MLP): W_in init 1, lr n, wd n^-1; hidden init n^-1/2, lr 1, wd 1 (init reading n^-1); readout init n^-1,
lr n^-1, wd n.

## The dispute
`docs/findings_log.md` on `origin/cl-fix-postnorm` (entry "2026-11-23 — A post-norm block's stream ended at its
first norm", bullet "Decay") : the post-add LayerNorm gain has radius Theta(1) and lr L^-1; the shipped rule gives
wd ~ L (d ~ 1); "decay the size of the update" read per parameter gives wd ~ 1 (d ~ L^-1), the blind solver's value;
the init-radius equilibrium gives wd ~ L^-1 (d ~ L^-2). The per-step objective tried engine-wide moves the wd cells
of `deep_alpha_half` / `deep_normalized_alpha_half` to CompleteP's lr*lambda ~ L^-1/2 and breaks the one shared lr*wd
that the duration rules and the trained-substack theorem's hypotheses use.

## Candidate objectives (names used in the final document)
- **T (timescale / EMA):** d*K (or d alone at fixed K) invariant: AdamW weights are an EMA of updates with memory
  1/d steps; the memory is a fixed number of steps or a fixed fraction of the run.
- **P (per-step size match):** one step's decay displacement d*|W| matches one step's update displacement, measured
  (P_par) at the parameter, entrywise/Frobenius: d = eta*U/s; or (P_fn) at the output of the weight's use
  (function space / spectral): d = relative change of the layer's output per step.
- **E (equilibrium radius):** d chosen so the random-walk balance R^2 = eta^2 U^2 K_a / (1 - (1-d)^2) holds R at
  the init radius: d ~ (eta U / s)^2.
- **N (norm-of-weights fixed point):** the stationary point where decay cancels the mean update, d W* = -eta E[u]
  (for Adam |u_ij| <= 1 gives the box |W_ij| <= 1/wd); the objective holds this fixed point (or box) at the
  weight's functional scale.
