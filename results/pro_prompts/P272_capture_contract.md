# P272 — Muon capture contract derived from its obligations: ORTHOGONAL_INPUT_CAPTURE as Decided(DERIVED) inside the rank window

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
`ORTHOGONAL_INPUT_CAPTURE` (`tensor_engine/calculus.py:2066-2071`) is the stated contract under every Muon lr width exponent. It assumes κ_in = Θ(1) for the executed damped NS5 update; κ_in ~ n^-z would add +z/2. It appears in 35 golden and 4 release Muon sections: Llama, GDN and KDA under Moonlight (`results/pro_answers/P157-{llama,gdn,kda}-engine.txt`) and DeepSeek-V4.1 (`P156-engine-9ca8e43e5.txt`). Kimi K3 (`P157-kimi_k3-engine.txt`) lists it too. Its name has 1 526 reads (P236 row 15).

Its text defers to the per-parameter obligations (own, population, persistence, depth) that `capture.certificates` builds (`capture.py:392-460`: `_capture` :284-322, `_persistence` :325-347, depth :438-456). Nothing proves that the obligations imply the contract. P236 reduced the gap to one inequality: inside the rank window the premises give κ_C ≥ c²q0. Target: **prove that, per parameter, its `Derivation.capture` obligations imply κ_in = Θ(1) for the executed damped NS5 update, with explicit constants. The premises are a κ-balanced flat spectrum in the window r ≤ v0²/(κδ²), share Q_C ≥ q0, floor v ≥ v0, and each obligation's own premises. Decide per obligation and per release parameter class: DERIVED or CONDITIONAL. Where it holds, replace the contract by `Decided(DERIVED)` conditional on exactly those premises; where it fails, give the strongest true replacement.**

Out of scope:
- P160's capture constants (Gaussian q, NS5 gain, leverage count; routed to `_row_space_share`).
- P236's routed work items. Item 1: `capture_necessary` and the per-parameter drop of share and floor. Item 2, V3: the flat obligation at `capture.py:287-290` lacks FLAT_SPECTRUM and `spectrum_assumption`. Take V3 as given and build on the corrected list.
- P274, P266, P273.
- P236 (4)'s 1/min(B,p) rate, which was rejected as an lr exponent (V2).

## Givens (refereed; take as given, do not re-derive)
- `results/pro_answers/verify/P236.md` (whole) and `P236-astra.txt` §1.
  - (1): κ_C = Σ b_i q(t_i)², Q_C = Σ b_i, E_U = Σ q(t_i)². Here t_i = σ_i/(‖Y‖_F+ε), b_i = v_iᵀCv_i/tr C, v = ‖Y‖_F/(‖Y‖_F+ε). It matches the executed map to 1.6e-15.
  - (2): min(g⁵t, c) ≤ q(t) ≤ min(At, H), with c = 17/25, H = 121/100, g = 321/100, A = 3.4445⁵, δ = 1/500.
  - V1: share and floor are necessary.
  - V3: σ_i = i⁻² with C on the weakest direction has share 1 and floor 1, yet κ = 5.1e-5, falling like r⁻⁴.
  - V4: base checks do not transfer (i⁻¹ passes at 256, fails at 1024; q(1/√r) is not monotone).
  - The per-name table: flat spectrum, the saturated branch and `full_rank_gradient` STAY STATED.
- Probes: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/P236/{capture_probe,scalar_window,cancel,colist}.{py,txt}`.
- `verify/P160.md`:
  - Gaussian-feature capture q = d/R + (r/p)(1 − d/R), d = min(m, R), r = min(p, d), the declared-law Q_C;
  - leverage 1.882B at step 5 and 3.197B stationary (`independent history tokens`);
  - attention wk/wv are not Gaussian (measured 0.62 vs 0.80), so their kernel must be declared.

## Code
- `capture.py`:
  - `Outcome` / `Obligation` (83-97), `Capture.stated` (118-122);
  - premises 125-192 (`OWN_FRAME_GAP`, `NORMALISATION_FLOOR`, `DICTIONARY_GAP`, `ROW_SPACE_SHARE` 167-175, `MOMENTUM_LEDGER`, depth);
  - `_rank` (262-271), `_capture`, `_persistence`, `certificates` (as above).
- `calculus.py`:
  - `FLAT_SPECTRUM` (1554-1561), `UNCERTIFIED_INPUT_CAPTURE` / `ORTHOGONAL_INPUT_CAPTURE` (2060-2071), `reduced` (825-829);
  - `Orthogonal.spectrum_assumption` / `capture_assumptions` / `assumes` (2161-2186).
- `newton_schulz.py:156-176` (saturated branch, window text).
- `solve.py:3338-3347` (`capture_stated` joins `d.stated` by `dict.fromkeys`, not `reduced`).
- `assumptions.py`: `Decided` (299-317), `Stated.entails` (241).
- Claims: `claims/capture.py` (`CAPTURE_FRAME` :11, `CAPTURE_DESCENT` :32, `LEDGER_BOUND` :75), `claims/step_share.py:75` (`RANK_WINDOW`).
- Tests: `tests/test_capture.py:520-566`.

## Targets
1. **Window theorem.** Name the C of each obligation: own inputs, population, the momentum-persisted inputs, and the depth tangent. Prove κ_C ≥ c(δ)²q0 under three hypotheses:
   - s_max² ≤ κ s_min² on the counted rank r;
   - rκδ² ≤ v0²;
   - Q_C ≥ q0 and v ≥ v0.
   Take c(δ) = min of q over [δ, 1] and say whether δ = 1/500 is optimal at release ranks. Prove the upper bound κ_C ≤ H²Q_C. Then give the weakest hypothesis that works (e.g. a fraction of the band directions carrying C) that V3 still refutes.
2. **Obligations ⇒ contract.** Prove one theorem with explicit constants that composes the four:
   - own and population, through `_capture`'s frame/rank order;
   - persistence, through `LEDGER_BOUND` (is κ kept up to (1 − ℓ)²?);
   - depth, through `CAPTURE_DESCENT` and the cone premises.
   Say where each `Stated` premise enters. If it fails (obligations satisfied while κ_in → 0), give the counterexample and the missing premise.
3. **Release decisions.** For each Muon parameter class, give by code reading the law `input_laws` derives, `_rank`'s order, and each obligation's outcome and premises. These are predictions the test below confirms. Classes:
   - Llama/GDN/KDA `wq`, `wk`/`wv` (n64), `wo`, `w1`/`w3`/`w2`, the GDN gates, `g_proj`;
   - V4.1's NS5-Muon flat matrices (check that its `Balanced` rows carry no contract).
   Then the verdict per class: DERIVED, CONDITIONAL (named premises) or UNDETERMINED, with the cause (FRAME, MEAN, DIFFUSE or UNKNOWN law; a transposed use; unordered ranks). Can the window hold at the release counted ranks, and for which κ and v0?
4. **Engine rule.**
   - The change: emit `Decided(ORTHOGONAL_INPUT_CAPTURE.name, DERIVED, reason)` per parameter whose obligations close (`capture.py`, or `solve.py:3338-3347` via `solve.decide`).
   - Its premises join `param_stated[name]`, and the contract leaves `d.stated` per parameter only (never across the union).
   - New or removed `Stated`.
   - The predicted name changes on the 35 golden and 4 release sections, coefficients unchanged, read from the derivation.
   - Executed test (`derive_for`, `EngineOptimizer`, executed `orthogonalise`): κ_C on a law meeting the premises is ≥ c(δ)²q0.
   - Negative control that must refuse: V3's i⁻² weakest-direction history (κ = 5e-5, share 1, floor 1).
5. **Lean.** State the window theorem and the composition. Reuse:
   - `rank_window_all` (`formal/TensorEngine/Proofs/StepShare/RankWindow.lean:44`);
   - `orthogonalise_quad_ge` (`Proofs/Capture.lean:88`), summed over an eigenbasis with `exists_orth_diag` (`Proofs/UpdateActions/NewtonSchulz.lean:20`);
   - `newton_schulz_spectral_identity_holds` / `newton_schulz_band_identity_holds` (`Proofs/Updates.lean:289,305`);
   - `nsIter_gram` / `phi_iterate_eq_sq` (`NewtonSchulz.lean:145,128`).
   Name the new scalar lemma (q ≥ c(δ) on [δ, 1]).

If the mathematics leads beyond these targets (a more general theorem, a sharper constant, a different engine reading), go there and say what it changes.
