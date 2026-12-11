# Binding rules for every moment_calculus subagent (read fully)

Repo: /home/user/Tensor-Engine (SwayStar123/Tensor-Engine, master c2b094b). Read CLAUDE.md first; it binds you, especially:
theory-only (rules come from structure + proofs, never fits); "Formal work verifies the engine" (a proof counts only as far as
it is tied to shipped code); "Verified core, single source" (soundness-critical deciders are written once in executable Lean in
formal/TensorEngine/Core/, with soundness proofs, compiled into the native library; no Python twin); "Proofs replace tests"
(logic compiled from the core is tested only at boundaries; moving logic into the core deletes the redundant tests);
"Fully general, no special cases" (no per-architecture / per-activation special cases; knowledge lives in per-primitive rules).

- RESEARCH ONLY. Do not edit tracked source files, do not open PRs, do not delete anything, do not push. Write only to the
  output file named in your prompt (under results/research/moment_calculus/) or to scratch under that directory.
- Never kill processes you did not start. Never run heavy jobs in parallel: at most ONE `lake`/Lean build at a time, with
  LEAN_NUM_THREADS<=6, and only via `python tools/lean_cache.py build <targets>` (PATH must include ~/.elan/bin). Never `sorry`,
  never `native_decide` (forbidden axiom Lean.ofReduceBool); `decide +kernel` is allowed.
- Never propose generating tests. The goal is a calculus proved once whose implementation (compiled from Lean into the verified
  core) replaces whole classes of hand-written claims and proofs, with redundant tests deleted.
- Label every claim you make QUOTED (path:line), PROVED (you give or cite the argument and checked it) or CONJECTURE.
  Numbers you measured: say how (command). Do not state a paper's rule from memory.
- Out of scope (sibling swarms): per-architecture x optimizer limit proofs (limit calculus); steps/batch/duration/beta/eps/onset
  (time calculus); premises/statements/dispositions (assumption calculus); frontend shapes/layouts/roles (axis calculus). You may
  classify such claims as out of scope, but do not design for them.
- Given (do not redo): origin/pro-answers:results/research/primitive_calculus/RESULT.md §2.3 "Moment calculus" (law domain
  Iso/Co/Prod/Sum/Atoms/Dict/Opaque; evaluator tiers: closed-form schemas (Isserlis, Gaussian shift, truncated moments,
  orthant/arcsine, relu/abs pair kernels, Price/Stein recursion, chi2/Gamma/Dirichlet, sphere coordinate), certified analytic
  quadrature, Laplace/Fourier for ratios; Lean checker by dyadic intervals, no twin). Also
  origin/pro-answers:results/research/compute_not_prove/RESULT.md: computation decides a value at one point (L), never
  uniformity over a growing axis (U).
- Data: results/research/moment_calculus/claims.json (all 1421 Claim objects at master: area, module, name, used_by, statement,
  lean (the Lean Prop), library, bounds, activation, facts, evaluator, constants). Claims are defined in
  tensor_engine/claims/<module>.py; generated statements in formal/TensorEngine/Generated/<Area>.lean; proofs
  `<name>_identity_holds` etc. under formal/TensorEngine/Proofs/ (grep for the name). Existing core: formal/TensorEngine/Core/
  (Gauss.lean = certified Gaussian expectation by dyadic cells, #695/#699; Cert.lean; Dyadic.lean), soundness in
  formal/TensorEngine/Proofs/Core/. Exact softmax-of-Gaussian moments: tensor_engine/softmax_moments.py (#681).
- Be concise. Your output file is read by the lead; put the numbers and tables first.
