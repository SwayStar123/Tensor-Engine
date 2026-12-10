# Transient irrelevance: plan

Question: is there a higher-level fact that makes most of the onset / transient machinery (onset.py, #670, P448/P450/P452,
spec v3 tasks 3, 5, 6, 7, §C O13-O19) unnecessary for coefficients and refusals? Candidates: (1) monotone onset,
(2) transients irrelevant to width transfer, (3) a small decidable class where transients matter.

Rules (all workers): read and think only; no python, tests, lean, lake (grep / sed / git show for reading are fine);
`git show origin/<b>:<path>`, never checkout; never kill foreign processes; write only the assigned file here; papers
quoted exactly from `docs/papers/` or `references/papers/`.

Lead's starting observations (to be checked, not trusted):
- `onset._step_order`: update = mu + (g - sized_by)·degree (+ damping). Degree 0 (Adam/sign/Lion/Muon undamped) gives
  update = mu exactly, so the parameter-level `Overstep` can fire only for degree > 0 (SGD: peak sizing) or degree < 0
  (falling steps: ε cap).
- Coefficients touched by transients: ε (`solve.eps_readings` = min over steady readings at both gradient scales,
  layer / slice readings, and every onset step of both brackets), SGD lr (`onset.peak_gradients` history max), and
  unsettled/refusals (`Overstep`, `_peak_holds_damped`). Everything else (TRAINED_ALIGNMENT, PEAK_STEP_ONSET,
  K_S, windows) is stated / reported.
- Spec v3 says "Release models: no coefficient moves" for tasks 3, 5, 6, 7; PR #670 says no release coefficient changed.

## Wave 1 (parallel): audit + break-it
- A1_code_audit.md: every engine decision that reads onset output, classified (coefficient / refusal / stated / static
  structural zero), master and #670.
- A2_golden_audit.md: counts on goldens, zoo and release models: which ε / lr exponents or refusals are set by a transient
  (per-step onset) reading strictly beyond the two steady readings.
- B1_break_monotone.md: counterexamples to (1).
- B2_break_transfer.md: counterexamples to (2).

## Wave 2: provers (two independent per hard part)
- P1a/P1b: coefficient-relevance theorem (candidates 1 and 3).
- P2a/P2b: transfer theorem (candidate 2) in the Tensor Programs limit.

## Wave 3: adversarial referee (R_adv.md), then RESULT.md, then cold referee (R_cold.md); fold must-fixes.

## Log
- 2026-12-10: inputs surveyed; plan written; wave 1 dispatched.
- Wave 1 done (A1, A2, B1, B2); wave 2 done (P1a, P1b, P2a, P2b); R_adv must-fixes folded; RESULT drafted; R_cold
  ACCEPT WITH CORRECTIONS, 7 must-fix folded (falling steps out of the collapse class, "none shown" not "proven 0",
  release membership unestablished, keep `linearized_log_growth_factor`, three-valued flag, keep 5a's (e) for 7(d),
  §0 conjectures labelled). Process slip: P2a started an empty python heredoc (no code, no output). Done.
