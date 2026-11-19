# P134c — Why the tuned branch-factor depth exponent sits below the per-step-coherence prediction

You are a research mathematician with read access to the Tensor Engine repository (current directory). Do not run
tests, builds or training; tiny numpy sanity checks of a formula are fine. Write the complete answer in your reply.
Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the
counterexample and the strongest true replacement. Go beyond the targets where the mathematics leads.

## Established (refereed or measured; take as given)

Read with `git show <branch>:<path>`:
- Refereed theory, on branch `pro-answers`: `pro_answers/verify/p134.md`, `pro_answers/verify/p134b.md`, and the answers
  `pro_answers/p134-*.txt` and `pro_answers/p134b-*.txt` there.
  - Maximal-update branch factor: α + γ = β, β = ½ d log S / d log L, S(L) = Gram sum of the per-block update
    directions transported to the logits.
  - At constant ρ: S = L(1 + (L−1)ρ), so β_eff = ½ + ½·Lρ/(1 + (L−1)ρ).
  - ρ is not determined by init, graph, optimizer or data rank.
- Measured, pre-registered (branch `cl-rho-width-batch`, `research/rho_width_batch/REPORT.md` and its code). Pre-norm
  byte-level LM under the engine's Adam rules, widths 32–128, depths 4 and 16, 3 seeds:
  - Late per-step transported ρ is 0.28–0.43, nearly independent of width, batch and depth. At init it is 0.75–0.84.
  - The implied 4→16 β is 0.82–0.92.
  - Cumulative transported ρ (θ_l(t) − θ_l(0), transported at θ(t)) is −0.17…−0.29 at L = 4, near the −1/(L−1) floor,
    and ≈ 0 at L = 16. The blocks' accumulated logit-space changes nearly cancel.
  - Split-half: two halves of one block's update agree at 0.73–0.91, two blocks at R ≈ 0.4 of that.
- Measured tuned optima (branches `cl-branch-depth-exponent`, `research/branch_depth_exponent/REPORT.md`, and
  `cl-mhc-transfer`, `research/mhc_transfer/REPORT.md`). Branch factor scanned at the tuned base lr, depth 4→32,
  width 64, Adam:
  - pre-norm −0.66 ± 0.12 (val) / −0.95 ± 0.17 (test);
  - Block AttnRes −0.74 ± 0.06;
  - planted control −0.57;
  - mHC −0.09 ± 0.21.
  - Earlier "coherence 0.07–0.14" numbers were cosines of untransported write changes, a different estimand.

## The discrepancy

Per-step coherence predicts a tuned exponent of 0.82–0.92. The tuned optimum is 0.57–0.74 (pre-norm val, AttnRes,
control), and 0.95 on pre-norm test. The movement criterion with per-step ρ does not reproduce the optimum.

## Targets

1. **Which objective sets the tuned optimum?**
   - Is the loss-optimal branch factor the maximal-update factor at all?
   - Derive the loss-optimal factor's depth exponent when per-step updates are coherent (ρ_step = Θ(1)) but the
     accumulated changes cancel (cumulative ρ → −1/(L−1)).
     - For example, the final norm projects out the common stream-growth direction, or the blocks differentiate.
   - Which coherence enters: per-step, cumulative, or a horizon-weighted mixture? Give the exact functional, if there
     is one.
2. **Explain the numbers.** Reproduce 0.57–0.74 from measured quantities (per-step ρ, cumulative ρ, split-half R,
   anything else in the reports) without back-solving. Otherwise say which further measured statistic is needed and
   what it would have to be.
3. **Engine consequence.** The engine is about to emit the depth factor 1/√(L(1 + (L−1)ρ)), with ρ a user-asserted
   premise. Is that the right closed form, and which ρ must the user assert?
   - If the correct factor needs a different functional, give it in closed form with its premises.
   - It must stay coefficient-only: no fitting, no measurement inside the engine.
4. **Decisive check.** A cheap CPU experiment (sizes, seeds, statistic, pass/fail) that separates your account from
   "the optimum follows per-step coherence".
