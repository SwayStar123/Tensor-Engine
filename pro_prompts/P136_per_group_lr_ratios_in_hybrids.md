# P136 — What sets the optimal per-group learning-rate ratios inside a hybrid architecture

You are a research mathematician with read access to the Tensor Engine repository (the current directory). Do not run
tests, builds or training; read code, docs and result files freely. Write the complete answer in your reply. Label every
claim **proved**, **heuristic** or **numerical (from the cited measurements)**, with explicit hypotheses. For any
target that is false, give the counterexample and the strongest true replacement. Go beyond the targets where the
mathematics leads.

## Setting

The engine derives each parameter group's lr *exponents*; the O(1) per-group *constants* are tuned (or one shared base
constant is used). The owner's hypothesis: "within a graph, the ratios of learning rates that maximise feature learning
are determined by the graph; the dataset contributes one scalar." Evidence (tiny byte-level LMs, width 64, 4 layers;
dense, GDN×3+attention, KDA×3+attention; Adam; two corpora):
- `pro_answers/verify/p132.md` (branch `cl-verify-p132`, plus `p132_checks/`; also `results/pro_answers/p132.txt` and
  `results/pro_prompts/P132_graph_ratios_times_one_data_scalar.md` locally):
  - The data half holds: within each architecture, one corpus's freely tuned per-group ratios plus one rescanned scalar
    match the other corpus's free tuning within noise.
  - The graph half fails as 1/κ at init: on hybrids the per-group first-step movement at the free optimum spreads
    3.6–5 octaves (std 1.1–1.4), MLP groups want 3–7× the median movement; no init statistic predicts it
    (gradient SNR Spearman −0.45…+0.94). Finite-difference κ at init doesn't converge for delta-rule mixers.
  - One shared base lr on the engine's rules is within 0.008 nats of free tuning in 3 of 4 hybrid cases.
- A whole-model loss-rate κ failed a pre-registered replication (`research/model_kappa_replication/REPORT.md` on
  `cl-model-kappa-replication`).
- Bounded Adam response (`research/absolute_lr_adam/REPORT.md` on `cl-absolute-lr-adam`; `results/pro_answers/p60c*`
  are unrelated). The theory of Adam's bounded, state-carrying response is in `results/codex62/adam/gpt-6.2-sol.md` on
  branch `pro-answers` (formula (6)) with its referee `verify/codex62_adam.md` on `cl-verify-codex62-adam`.

## Targets

1. **What determines the ratios.** Derive what sets each group's optimal lr constant relative to the others in a
   trained network, beyond init statistics: e.g. the trajectory-averaged response, the group's share of the loss
   decrease over the horizon, Adam's saturation (sign regime) for high-SNR groups, interaction between groups through
   the stream. Which of these are graph-determined and which are data/trajectory-determined?
2. **A computable predictor.** Is there a quantity the engine could compute from the graph and stated assumptions (no
   training, no fitting) that predicts the ratio pattern, at least its order (which groups want more)? If not, prove
   what extra information is necessary and minimal.
3. **Why the delta-rule mixers spread.** Explain the 3.6–5 octave spread and the MLP groups' 3–7× excess in the hybrids,
   and why dense shows only 0.4–0.6 octaves.
4. **Check.** A decisive pre-registered experiment for your predictor.
