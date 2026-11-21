# P304 — mHC T4 attainment and residual ε

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 3e44c256d). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters

The engine's mHC mixing backward still reads the source-centred but target-uncentred operand `grad=g` (`tensor_engine/primitives/hyper_residual.py:281-296`). The archived V4.1 Adam rows put `hc.base_res` at `L^-1 n^(-1/2)` and `hc.alpha_res` at `L^-1 n^-1` (`results/pro_answers/P156-engine-9ca8e43e5.txt:114-120,135-141,154-160`). Llama dense, GDN/KDA hybrids and Kimi K3 supply controls (`results/pro_answers/P157-{llama,gdn,kda,kimi_k3}-engine.txt`).
Target: **Prove the live mHC doubly-centred init T4 CLT with strictly positive explicit n^-3 variance, determine scalar alpha_res attainment and the applicable W1 small-logit rate, and give the exact conditions under which S_res/W_res can drop their ε onset premise.**

Out of scope: round 9, especially P270's K-uniform Jacobian radius, P262's slice constants, P268's plain HC and P276's copy-gradient flips. The round-9 answers are unrefereed. Do not read `results/pro_answers/P26*/P27*` answers or redo those scopes. P303 and P300 are also excluded.

## Givens (refereed; take as given)

Do not re-derive these results. Paths are relative to `results/pro_answers/` unless specified.

- `verify/P165.md` W1, W2, verdicts and Next with `P165-{astra,sol}.txt`: four-channel identity (astra (6)), cotangent deviation, and position-keyed double centring. Take the range envelope q = a² tanh²(ω/2) + 2η and the exact checkerboard and uniform-logit witnesses as given. The /16 uses projective diameter, the /4 uses within-row range. The pointwise spectral replacement fails. Finite-K W1 bounds passed the grids. Proofs were unchecked line by line. The positive-η floor can make strict width order −1. The live K = 20 port fits T4 −1.54 and W_res −1.55, copied blocks give −1.06/−2.00 for K = 1/2 with η = 1e-6 and exact zero at η = 0. Scalar alpha_res −2 was UNVERIFIED.
- `verify/P168.md` rows 1–8, 10–15 and mHC work items with `P168-{astra,sol}.txt`: weighted base slope, non-cancellation and bounded overshoot govern sizing. Take J₀|_D = λI and the fixed-K radius result as givens (at m = 4, K = 20, astra's radius is about 3.2e-4). The iid-pair CLT of row 13 has variance σ_D²σ_C²(1−1/m)² n^-3. The skew-R and exact-copy examples rule out inference from marginals. `COEFFICIENT_GRADIENT` already implies a noise second-moment lower bound under its gradient-independence approximation.
- P168 port acceptance data at n = 32, 64, 128, 256, 512, 1024: n³E[T4²] ×10⁵ = 1.68, 1.42, 1.59, 0.95, 1.46, 1.71. Median ω = 0.95, 0.71, 0.51, 0.36, 0.26, 0.18. Projected adjoint ratios were at least 0.73 (K = 1) and 0.76 (K = 20). At uniform logits the channels are orthogonal. Port |ρ₄₃| ≤ 0.06 and |ρ₄₂| ≤ 0.01.
- Probes under `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/` in `P165/` (`bounds.py`, `witness.py`, `channels.py`) and `P168/` (`t4.py`, `cross.py`, `jac.py`). Archived conformance rows: `results/pro_answers/verify/mhc_eps.md:13-16`.

Code: `experiments/models/deepseek.py:62-79` and `tensor_engine/claims/streammix.py:68-96`, `tensor_engine/copies.py:226-259`, `tensor_engine/primitives/hyper_residual.py:212-218,281-300,450-473`, `tensor_engine/primitives/sinkhorn.py:235-260` and `tensor_engine/torch_ops.py:61-68`. For coefficient emission use `tensor_engine/solve.py:3061-3150` and `tensor_engine/assumptions.py:401,785,817`.

## Targets

1. **T4 joint-law theorem.** At fixed stream count m and K, let n be feature width, d_j the source stream deviation and c_k the target cotangent deviation. Under live-block engine init, including shared randomness, normalization and loss, prove a nondegenerate limit for n^(3/2)(⟨d_j,c_k⟩−E⟨d_j,c_k⟩). Specify centring and any conditional or mixture law. Give an explicit quadrature for n³ variance, a second-moment limit and a positivity witness. Track feature dependence. If init marginals or the actual joint law do not suffice, identify the obstruction and give the sharp conditional version. Compare its constant with the port values on the matching fixture.
2. **Pullback and W1.** Deduce attainment for S_res and W_res through the projected Jacobian, position reduction and feature outer product. Analyze the scalar `alpha_res` contraction against the unscaled res projection of the *same* draw, including radial or row-gauge cancellation and when −2 is attained. Establish the applicable W1 small-logit sensitivity rate for this declared init, from the given envelopes. State a logit-range rate with tail control and where the logit term or η floor governs T1–T3. Handle K = 1 ties and total-gradient non-cancellation. Give explicit constants and a width or probability threshold where the existing fixed-K Jacobian result applies.
3. **Engine rule.** Specify the operand/T4 certificate `derive_for` would consume, its inputs and rejection cases, and predict conformance and archived V4.1 ε rows at η = 0 and η = 1e-6 for live versus copied blocks, including justified α rows. Apply the given sizing contract with certified constants. Distinguish finite-base and asymptotic attainment. Trace `one_sided_gradient_coefficients` and `EPS_DAMPED_ONSET` separately and identify exactly which condition each lower bound clears. Cover other releases and goldens without an mHC producer.
4. **Executed-path test design.** Use the shipped `GraphModel` conformance graph and the depth-transfer check (`tests/test_streammix.py:431-445`). Design a backward/Adam fixture measuring T4, full residual grads and scalar α at the first live block. Read slope and ε predictions from `derive_for`. Require a must-fire control at exact copies (η = 0) or null α and a detector for substituting the uncentred T4 operand. Give cloud acceptance thresholds.
5. **Lean.** Give a statement for the projected operand's second moment and the certified pullback lower bound. Reuse `coefficient_gradient_identity_holds`, `fixed_sum_annihilation_identity_holds`, `hyper_stream_deviation_identity_holds` and `sinkhorn_eps_step_hasDerivAt` (`formal/TensorEngine/Proofs/StreamMix.lean:91,1909,1923,1700`). Name the missing CLT lemmas.

If the mathematics leads beyond these targets — a more general theorem, a sharper constant, a different engine reading — go there and say what it changes.
