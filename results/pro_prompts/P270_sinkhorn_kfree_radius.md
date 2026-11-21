# P270 — Executed Sinkhorn: a K-uniform lower radius for the doubly-centred Jacobian, and its trained-scale form

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
In DeepSeek-V4.1 (and V4), the gradient of the mixing logits reaches `hc.base_res` and the res slice of `hc.fn` only through the Sinkhorn backward. The engine reads that backward as an upper bound: `SINKHORN_STEP_DERIVATIVE` (`tensor_engine/claims/streammix.py:136-176`) carries `unattained` (:150-158). The rows therefore rest on `one_sided_gradient_coefficients` (`tensor_engine/assumptions.py:399`).

P168 (refereed) proved the lower bound ‖ΠJ_Z H‖, ‖ΠJ_Z* H‖ ≥ (λ/2)‖H‖ on the doubly-centred subspace D. It holds only for a within-row logit range ω ≤ ω* = log(1 + 1/(2u₀))/(m(1+4Km)), which is 3.2e-4 at m = 4, K = 20 (sol's radius is 5.0e-6). Both radii shrink with K. Init ω is 0.18-0.95 at d = 32..1024, so the lemma covers no reachable width: it would need d ≳ 1e8. Measured, the c = ½ radius is about 0.75 for every K.

This lemma is the one step between P168 work item 2 (a two-sided `SINKHORN_CENTRED_JACOBIAN` claim for the T4 (dev, c) operand, `primitives/sinkhorn.py:241-266`) and an attainment certificate at base width, not only asymptotically. P168's predicted moves once that claim lands (after P165 item 1):
- V4.1 `hc.base_res` ε: L^-1 n^-1/2 → L^-1 n^-3/2 (`results/pro_answers/P156-engine-9ca8e43e5.txt:98, 120, 141, 160`).
- Conformance `S_res`/`W_res`: −1 → −3/2.

Llama, GDN, KDA and Kimi K3 have no Sinkhorn: no rows move there.
Target: **for the executed `torch_ops.sinkhorn` (row softmax + η, one column division, then K − 1 row/column pairs, each divisor + η), prove the following for every K ≥ 1, η ∈ [0, 1e-3] and every logit matrix with within-row range ≤ ω ≤ ω₀: ‖ΠJ_Z H‖_F ≥ c(ω)λ‖H‖_F and ‖ΠJ_Z* H‖_F ≥ c(ω)λ‖H‖_F on D, with c(ω) explicit, and ω₀ and c independent of K. Then give the strongest trained-scale (ω = Θ(1)) statement, or the obstruction to one.**

Out of scope:
- the P165 / P168 ε rules (base-slope sizing, overshoot budget, routed ε, the ε^K floor of P165 W1(b));
- the T4 operand law and the isotypic non-cancellation (given below);
- P262 (mHC slice constants under Balanced);
- P268 (plain hyper-connections without Sinkhorn).

## Givens (refereed; take as given)
- **`verify/P168.md` rows 10-11 and Target 2.**
  - λ = u_{2K−1}/(m u₀), with u₀ = 1 + mη and u_{t+1} = u_t/(u_t + η). Exact to 2e-16 at m = 2, 4; K = 1, 2, 20; η ∈ {0, 1e-6, 1e-3}.
  - J₀ = λI on D, and J₀ preserves the four isotypic subspaces; the off-block entries are ≤ 5e-17.
  - astra's radius proof (`results/pro_answers/P168-astra.txt:95-125`): N = 2K log-coordinate maps, mixed Hessian ≤ 2m, row-gauge invariance d ≤ mω/2, and a telescoped product. It is numerically correct, but the proof was not checked line by line.
- **Adversarial σ_min/λ** (m = 4, η = 1e-6, `jac.log`), at ω = 0.05 / 0.25 / 0.5 / 1 / 2 / 3 / 4:

  | K | 0.05 | 0.25 | 0.5 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|---|---|
  | 1 | 0.975 | 0.867 | 0.735 | 0.471 | 0.176 | 0.064 | 0.000 |
  | 2 | 0.974 | 0.854 | 0.685 | 0.380 | 0.126 | 0.030 | 0.008 |
  | 20 | 0.975 | 0.869 | 0.686 | 0.361 | 0.063 | 0.009 | 0.002 |

- **Init ω** (`t4.log`) at d = 32 / 64 / 128 / 256 / 512 / 1024:
  - median 0.945 / 0.711 / 0.510 / 0.360 / 0.258 / 0.181;
  - max 1.98 / 1.16 / 1.03 / 0.65 / 0.43 / 0.33.
  - The per-position min of |ΠJ*T4|/(λ|T4|) is ≥ 0.73 (K = 1) and ≥ 0.76 (K = 20).
- **`verify/P165.md` W1.**
  - The projective diameter is ≤ 2ω, so the contraction is tanh(ω/2), not tanh(ω/4). The checkerboard witness attains σ₂(B) = tanh(Δ/2).
  - The finite-K marginal constants are n-free.
  - Lean item 3 (σ₂² ≤ tanh²(ω/2) via `crossRatio_tv` + `dobrushin_osc` on B and Bᵀ with `balanced_scaling`) is planned, not written.
- **Probes** under `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/`:
  - `P168/jac.py`: an exact float64 autograd port and the adversarial search;
  - `P165/skdec.py`, `validate.py`: a Decimal port matching torch to 1e-16;
  - `P165/witness.py`.

Do not re-derive any of these.

## Code
- `tensor_engine/torch_ops.py:61-68`; Lean `formal/TensorEngine/Ops/Sinkhorn.lean:17-37`, in the same order as torch.
- `primitives/sinkhorn.py`:
  - :22-29: BOUNDED_LOGITS, |Z| ≤ H with 4e^{8H}η ≤ 1;
  - :37-40: UNIFORM_INIT_MIXING;
  - :173-185: the rule set's backward via SINKHORN_STEP_DERIVATIVE;
  - :241-266: `copy_backward`, `_source_constant`.
- `claims/streammix.py:177` (SINKHORN_EXECUTED); `claims/sinkhorn_sensitivity.py:39`.
- `primitives/hyper_residual.py:285-299`.
- `solve.py:3076-3114` (EPS_DAMPED_ONSET).

## Targets
1. **K-uniform theorem.** Prove the target bound with ω₀, c(ω) independent of K, explicit in m, for η ∈ [0, 1e-3].
   - Suggested route (the referee's): each half-step contracts the non-gauge part of the log-potential perturbation by tanh(ω_t/2) (Birkhoff–Hopf, with the ranges ω_t non-increasing along the iteration). The accumulated deviation from the uniform trajectory is then a geometric series, not a 2K-fold product. Write ΠJ_ZΠ = λ(I + E) on D with ‖E‖ ≤ f(ω) < 1 explicit.
   - Alternatively, compare with the K = ∞ fixed point's implicit-function Jacobian and add a K-uniform distance to it.
   - Add the matching upper bound C(ω)λ if cheap.
2. **Constants.** Give c(ω) at m = 4, and compare with the table above at ω = 0.25 (≥ 0.85) and 0.75 (≥ ½) for K ∈ {1, 2, 20}. State the gap between the proved and the measured constant.
3. **Trained scale.** The K = 1 entry at ω = 4 reads 0.000.
   - Is ΠJ_Z singular on D at some finite ω? If so, give the explicit Z: near-permutation logits, sharpening.
   - Or does c(ω) stay positive with explicit decay (e.g. e^{−cω})?
   - Give the strongest statement under the engine's premise BOUNDED_LOGITS (|Z| ≤ H). Say whether degeneracy coincides with the mixing approaching a permutation.
4. **Engine rule.**
   - What `SINKHORN_CENTRED_JACOBIAN` reads: the declared logit-range envelope (the operand's scale at init and its trained reading).
   - What it reports: a two-sided bound with c(ω₀), for the D channel only.
   - When it refuses, or which Stated it adds: a range beyond ω₀.
   - Which part of SINKHORN_STEP_DERIVATIVE's `unattained` text it removes.
   - Base-width certificate: does the bound cover V4.1's base n = 64 (ω max 1.16 at d = 64) outright, or only under a stated premise? Take P168's predictions as given; do not hand-write new ones.
   - Executed test: through the shipped `torch_ops.sinkhorn` autograd (as in `jac.py`), on random and adversarial Z for K ∈ {1, 2, 20} and η ∈ {0, 1e-6, 1e-3}, check σ_min/λ ≥ c(ω), with c read from the claim. Negative control that must fire: a Z just past your obstruction, or your singular witness.
5. **Lean.** `sinkhorn_centred_jacobian_lower`, with K-uniform hypotheses.
   - Reuse:
     - `crossRatio_tv`, `dobrushin_osc` (`Proofs/SinkhornSensitivity/Oscillation.lean:77, 181`);
     - `balanced_scaling` (`Balanced.lean:152`);
     - `sinkhorn_eq_scaled`, `scaled_initPot` / `scaled_rowPot` / `scaled_colPot` (`Potential.lean:90, 14, 25, 51`);
     - `scaled_cross_ratio` (`Conditional.lean:13`);
     - `lse_hasDerivAt`, `variance_le_osc_sq`, `logInput_line` (`LogSumExp.lean:33, 137, 197`);
     - `rowPot_second` / `colPot_second` (`SweepHessian.lean:11, 58`);
     - `sweep_hasDerivAt` (`SweepJacobian.lean:54`);
     - `coord_mvt` (`Segment.lean:29`);
     - `executed_interval` (`Executed.lean:74`);
     - `sinkhorn_eps_step_hasDerivAt` (`Proofs/StreamMix.lean:1700`);
     - Mathlib's geometric-series lemmas.
   - Name what is missing, e.g. the Frobenius-norm definition (P168 Lean item 3).

If the mathematics leads beyond these targets — a more general theorem, a sharper constant, a different engine reading — go there and say what it changes.
