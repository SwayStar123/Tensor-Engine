# P273 — Near identity at alpha = 1 for attention and GLU blocks: a width-uniform RMS-Lipschitz bound, the GLU sup-norm factor, and decay via PROP

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
Every growing stream with a grown map states `grown-map near identity` (`tensor_engine/assumptions.py:866-878`, appended at `solve.py:7009-7011`). This is the statement q(A_l − I) ≤ K/L for all L and l on one event. It sits in 65 golden sections and in the Llama, ViT, ResNet and Kimi K3 renderings (`results/pro_answers/P157-llama-engine.txt` etc., V4.1 `P156-engine-9ca8e43e5.txt`).

P239 (refereed) found one step that would discharge it for every α = 1 stack. At κ = L^-1 and fixed T, the crude bound q(A − I) = κ q(B − B0) ≤ κ (q(B) + q(B0)) needs only a width-uniform RMS-Lipschitz bound on the block, in terms of its weights' operator norms.
- That bound holds for MLP blocks.
- It is open for attention and for gated (GLU) MLPs.
- Those two block types are what the α = 1 deep grid (31 sections, per verify/P239.md Next) and Llama ADAMW (wo, w2 init L^-1 n^-½: α = 1) contain.

Target: **a width-uniform RMS-Lipschitz bound q(J_block) ≤ Λ(q(W_i), gains, ε, T), with an explicit Λ, for pre-norm attention and GLU blocks at fixed sequence length, valid on an init-only event uniformly over adaptive inputs and training times. Either it makes `grown-map near identity` DERIVED at α = 1, or an executed counterexample shows which factor is a genuine obstruction. In addition: either route decay's multiple of the init at α < 1 to the PROP channel, or prove that it cannot be routed.**

Out of scope (routed P239 work items; take their outcomes as given):
- the sign operator at the use's own P_eff;
- decay decided by exponents (31 DERIVED, 6 FAILED);
- the raw-sphere retraction bound;
- zero-writer near identity (`readout_stack*`).

Also out of scope: `grown-map attainment` and the depth coherence policy (both stay stated per P239), P162's ρ_T, and the other round-9 scopes (P262's mHC constants and P268's plain-HC mixing bound touch multi-stream transport; do not redo them).

## Givens (refereed; take as given; do not re-derive)
From `results/pro_answers/P239-astra.txt` §1-2 with `verify/P239.md`:
- **Three-part expansion (1).** q(B − B0) ≤ pβ(a2g1 + g2a1 + a2a1) + q(W2⁰(D − D0)W1⁰P) + q(W2⁰D⁰W1⁰(P − P0)). Here q(P) ≤ ‖γ‖∞/r and r ≥ √ε. Executed exact/b ≤ 0.53.
- **Common-event theorem (3).** L(|κ|b + |κ − κ0| q(B0)) ≤ K implies q(A − I) ≤ K/L simultaneously, which feeds `forced_response_near_identity`.
- **Transport and producers.**
  - The engine's A is the *same-input* transport. The different-input one grows like √L at α = ½.
  - The α-producer K = k p0[β(c2G1 + G2c1 + c1c2) + G1G2MR0c1].
  - For entry-flat (sign/Adam) updates, Hölder gives ‖Δz‖∞ ≤ T·lr·n·‖γ‖∞ = O(L^(α−1)). Executed: L^(1−α) max ‖Δz‖∞ is flat at 3.4-5.6 (`gate_inf.out`).
  - The spectral-ball producer is K = 2βG²/√ε.
- **Init-only common event.** G_δ² = 8(2 log 9 + log(8/δ) + 3/e) for n ≥ L. It reads only the initialisation, so it survives adaptive training and input selection.
- **Obstruction at κ = L^-½:** q(A − I) ≥ (1 − sech²1)/√(2L).
- **Decay at α = ½ refutes K/L.** With lr·wd = 0.01, L·max q(A − I) = 5.68, 5.09, 7.82, 14.82 at L = 4, 16, 64, 256, against 6.14, 4.52, 5.36, 5.90 without decay. At α = 1 it stays flat at 4.7-5.5 (`decay_probe.out`).
- **Probes** (torch float64, MLP blocks only): `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/P239/{block_probe,gate_inf,decay_probe,permatrix}.py`.

## Code to tie to
- **Statements:** `assumptions.py:853-859` `DEPTH_COHERENCE` (HDEPTH/HORTH, sign-flip symmetric init), `:866-878` `GROWN_MAP_NEAR_IDENTITY`, `:917-921` `DECAYED_UPDATE_OPERATOR` ("~sqrt(L) over an update at depth L").
- **Solver:** `solve.py:3353-3390` `_descriptor_operators`, `:6939-6958` `_grown_maps`, `:6995-7021` `_stated`, `:7051` `_bounds_grown_response`; `rules.py:409-422` `grown_operator`, `:273-284` `depth_coherence` (PROP independent unless tied, PROP_GROWN aligned).
- **Claims:** `claims/grown_map.py:52-120` (`GROWN_BLOCK_JACOBIAN`, `GROWN_STEP_CERTIFICATE`, `GROWN_DEPTH_CERTIFICATE`).
- **Blocks:** `model_zoo/models.py:76-156` `deep_transformer` (QK-norm, heads growing at fixed head_dim; score scale `:130`; SwiGLU + RoPE under `modern`, `:142`); Llama `experiments/models/llama.py` (Attention `:31-58`: sdpa at 1/sqrt(head_dim), RoPE, GQA, `qk_norm` optional; SwiGLU `:139-149`); executor `torch_optim.py:226-270` (decoupled decay `:238`).
- **Lean:** `Proofs/HDepth/ForcedResponse.lean:218` `forced_response_near_identity`; `Proofs/GrownMap/Core.lean:108` `jacChange_le`, `:190` `gate_budget_necessary`, `:204` `gate_change_le`, `:230` `depth_certificate`; `Proofs/AttentionLimit/Softmax.lean:61` `softmaxBack_abs_le`, `:88` `softmaxRow_lip`; `Proofs/NormLimit/NetGrad.lean:23` `hasDerivAt_rmsGain_path`; `Proofs/TrainedDeep/Gauss.lean:101` `measure_pnEvent_compl`; `TrainedDeep/Sym.lean:174` `BSymAt`, `:232` `horth_of_sym`; `TrainedDeep/ThmHalf.lean:54` `PNHalf0`.

## Targets
1. **Attention block.** Bound the RMS operator norm of the Jacobian of x ↦ W_o Attn(·) ∘ N, in the (positions × width) RMS norm, at fixed T and with causal softmax. Give Λ explicitly in the q(W_q), q(W_k), q(W_v), q(W_o), gains, ε, T and the score scale. Cover:
   - (a) QK-norm with growing heads at fixed head_dim (the deep grid);
   - (b) no QK-norm, with heads growing (Llama). Here the score derivative carries per-head ‖q_h‖ and ‖k_h‖. Deterministically, sup over adaptive inputs gives up to √(n/head_dim): is that a GLU-type sup factor?
   - (c) RoPE and GQA repetition (`expand`).

   Is P239's "2G²" right? Prove the sharp order two-sided, with a family that attains it. If the bound is false, give the counterexample and the strongest true replacement.
2. **GLU block.** J = W2[diag(φ′(z1) ⊙ z3)W1 + diag(φ(z1))W3]P, with z_i = W_i N(x).
   - Decide whether q of the diagonal terms needs ‖z3‖∞ and ‖φ(z1)‖∞, or whether a sharper Hölder / 2→4 route avoids the sup norm.
   - Split z = z⁰-part + update part. The update part is covered by the given Hölder bound. The question is sup ‖W3⁰ N(x)‖∞ over the *reachable* inputs. Over all inputs it is √h deterministically.
   - Prove either:
     - **(i)** a polylog(width) bound on an init-only event that is uniform over every input the executed training can produce (state what "reachable" requires: fixed T, the shipped step, the init law), giving exponent-level PROVABLE; or
     - **(ii)** an obstruction: an executed or constructible trajectory under the shipped Adam/Muon on which ‖W3⁰N(x_t)‖∞/RMS grows polynomially in h, with the exponent.
3. **Decay at α < 1 via PROP.** Write W_t = (1 − c_t)W⁰ + H_t. Can the decayed-init part of B − B0 be read as a PROP (init-map, independent over depth) contribution under `DEPTH_COHERENCE`'s hypotheses instead of being refuted? Check:
   - whether the history keeps the sign-flip symmetry of `BSymAt`;
   - the gate change D(·) − D0 that a rescaled pre-activation causes;
   - the resulting depth exponent;
   - consistency with `decay_probe`'s growth.

   Give the theorem, or a counterexample with the strongest replacement.
4. **Engine rule.**
   - Per CLAUDE.md, the knowledge lives in per-primitive rules: each primitive declares an RMS-Jacobian operator bound in its weights' operator norms, gains and ε, plus any sup factor it needs. The branch's bound is their composition.
   - `_stated` (`solve.py:7009-7011`) records `Decided(DERIVED)` for `grown-map near identity` when all of the following hold:
     - κ's depth exponent ≤ −1;
     - every grown use's operator parts are decided (routed items);
     - every primitive on the branch has a width-uniform bound;
     - T does not grow;
     - the init event holds (log L = O(width)).
   - Refusals, each naming its primitive: α < 1, a growing seq, an uncertified sup factor.
   - Predict the sections that drop it (list them from the goldens and check against the referee's 31) and Llama ADAMW / MUON. Predictions are read from `derive_for`, never hand-written. No coefficient changes.
5. **Executed test** through `EngineOptimizer` on small `deep_transformer` builds at α = 1, both `modern=False` and `modern=True`:
   - L·max q(A − I) over L ∈ {4, 16, 64}, with the same-input transport, stays below the derived K.
   - Negative controls that must fire: α = ½ with decay (growth as `decay_probe`); a planted input aligned with a W3⁰ row (the √h factor); a growing seq.
6. **Lean.**
   - The attention and GLU Jacobian bounds as `ContinuousLinearMap` norm inequalities (softmax via `softmaxRow_lip` / `softmaxBack_abs_le`).
   - Their composition into `jacChange_le`'s left side.
   - The full statement feeding `depth_certificate` / `forced_response_near_identity` on the init event (`measure_pnEvent_compl` pattern).

If the mathematics leads beyond these targets (a more general theorem, a sharper constant, a different engine reading), go there and say what it changes.
