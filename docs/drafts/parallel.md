# Parallel batch: McCandlish noise-scale claim, formalization map, weight decay principle, codegen

Draft for the main session to fold into `docs/findings.md`, `docs/todo.md` and `docs/formalization.md`. Each item below has
up to three parts: a findings entry, todo changes, formalization-checklist changes.

## 1. Gradient noise scale claim (todo P1.9a, formal side item 1)

### Findings entry

**2026-10-04: McCandlish's quadratic-model result is a proved claim; the noise / signal boundary is derived from it.**
New claim `gradient_noise_scale` (`tensor_engine/claims/schedules.py`; proof `formal/TensorEngine/Proofs/SchedulesNoise.lean`).
- **What is proved.** One minibatch SGD step on an exactly quadratic loss, θ1 = θ0 − ε g with g = (1/B) Σ_b (G + ξ_b),
  where the B per-sample noises are independent, mean zero, in L² and share the covariance Σ. Only these moments are
  assumed: no Gaussianity, no identical law.
  - (a) E[L(θ1)] − L(θ0) = −ε|G|² + (ε²/2)(GᵀHG + tr(HΣ)/B), exactly.
  - (b) If GᵀHG > 0 and tr(HΣ) ≥ 0, the expected change has a unique minimiser ε* = ε_max/(1 + B_noise/B), and its
    minimum is ΔL_max/(1 + B_noise/B), with B_noise = tr(HΣ)/(GᵀHG). Every other ε is strictly worse.
  - (c) If B_noise and the best step's progress are constant and step counts are real numbers (McCandlish's
    continuum reading), then (S/S_min − 1)(E/E_min − 1) = 1, with S > S_min and E > E_min. Also S → S_min as
    B → ∞ and E → E_min as B → 0⁺, so S_min and E_min are the infima.
  - Exponent reading: max(1, B_noise/B) ≤ 1 + B_noise/B ≤ 2 max(1, B_noise/B).
- **Engine.** `sde.regime(batch, noise_scale)` and `TrainingScale.measured(batch, noise_scale)` take the regime from
  the claim's terms. The run is in the noise regime when the batch-reading term B_noise/B dominates (B < B_noise), and
  in the signal regime otherwise; at B = B_noise the constant term is taken. The stated regime
  (`TrainingScale("noise" | "signal")`) is unchanged, so the behaviour dump is byte-identical.
- **Cross-check (test).** Two independent derivations agree for SGD at fixed tokens. The SDE iso-horizon rule's learning
  rate has batch exponent 1 in the noise regime and 0 in the signal regime, and so does McCandlish's
  ε* = ε_max/max(1, B_noise/B).
- `claim_readers` now also scans `sde.py` (`RULE_MODULES`), so the schedules claims print their readers
  (`sde.schedule`, `sde.anytime`, `sde.regime`). Before this, they showed none.
- **Not claimed:**
  - the per-transform (Adam / sign / Muon) version, which is formal item 2 and waits for the GPU test;
  - B_noise varying during training, under which (c) holds only piecewise;
  - real losses being quadratic beyond second order in the step.

### Todo changes

- P1.9a "Formal side", item 1: done (2026-10-04). The claim is `gradient_noise_scale`. `sde.regime` /
  `TrainingScale.measured` derive the regime from a measured B_noise. The measurement itself (the two-micro-batch
  estimator) is still the GPU item.

### Formalization checklist changes

- Schedules: + `gradient_noise_scale_identity_holds` (minibatch SGD step on a quadratic: expectation, unique minimiser,
  minimum, steps / examples hyperbola with its limits) and `gradient_noise_scale_scaling_holds` (the denominator within a
  factor 2 of max(1, B_noise/B)). Proofs in `Proofs/SchedulesNoise.lean`. Axioms: propext, Classical.choice and
  Quot.sound only.

## 3. Weight decay from a principle (todo P2.16)

### Findings entry

**2026-10-04: weight decay derived from "equilibrium radius = the weight's scale".** The derived rule disagrees with the
lr·wd invariant for hidden matrices. It ships as a choice, with the old rule as default, until the wd-transfer
experiment decides.
New claim `weight_decay_equilibrium` (`claims/schedules.py`; proof `formal/TensorEngine/Proofs/SchedulesWd.lean`).
- **What is proved.** Take the PyTorch-coupled step W ← (1 − ηλ)W − ηu, where u is orthogonal to W and has constant
  norm U.
  - (a) Exactly, |W_t|² − r*² = (1 − ηλ)^(2t)(|W_0|² − r*²), with r*² = η²U²/(1 − (1 − ηλ)²); and |W_t|² → r*².
  - (b) λ = (1 − √(1 − x))/η with x = (ηU/r0)² makes the equilibrium radius exactly r0, and x/2 ≤ ηλ ≤ x.
  - (c) On a fixed-radius sphere, coupled decay is a pure lr rescaling: retracting W − η(u + λW) gives the same point
    as retracting W − η/(1 − ηλ) u. A sphere needs no wd; its radius replaces it.
  - Exponent reading: wd = 2·step − lr − 2·radius. It is gauge-invariant given the gauge's lr.
- **Assumptions (stated in the claim).**
  - ⟨W, u⟩ = 0. This is exact for gradients of scale-invariant weights; it is approximate for Adam / Muon directions
    and for weights that are not scale-invariant.
  - |u| is constant. Muon makes this exact; Adam makes it approximate.
- **Engine.** `Optimizer.weight_decay` now computes from the claim. The radius is a choice
  (`parameterize(decay_radius=...)`, `DecayRadius`):
  - **"update" (default):** the radius is the accumulated updates' scale (one update's, mu). This gives back exactly
    wd = −lr, the old lr·wd invariant (a fixed decay timescale in steps). It is also the only reading available to a
    zero-initialised weight.
  - **"init":** the radius is the init scale (sigma), which is the principle as stated.
- **Where the readings differ.** Only where mu < sigma, i.e. hidden matrices.
  - μP Adam MLP: hidden wd goes from n to n⁰, so λ is constant and ηλ ~ n⁻¹. Readout, embeddings and biases are
    unchanged.
  - SGD: hidden wd goes from n⁰ to n⁻¹.
  - Read the other way: under the lr·wd invariant, the equilibrium radius of a hidden matrix shrinks below its init
    scale by n^(mu − sigma) = n^(−1/2) in μP. With constant ηλ, the decay holds W at the update scale n⁻¹ per entry,
    not at n^(−1/2).
- **Why the default was not flipped.**
  1. The behaviour dump's golden files belong to T14 in this batch. Flipping changes every hidden-matrix wd cell (the
     "init" reading's dump diff is mechanical: wd += 2(mu − sigma)).
  2. The two readings are different principles, and only an experiment can choose between them. Fixed equilibrium
     radius versus fixed decay timescale is exactly the question of Wang & Aitchison (2024) and of Kosson et al.
     (2025, "weight decay may matter more than μP"); those papers are references, not ground truth. The latter's
     empirical result favours the fixed timescale (the current default).
- **One principle on every axis.** On the batch / duration axes (radius fixed, per-step noise √tau), the same claim
  gives `sde_weight_decay`'s wd = tau − lr for every update degree. Test:
  `test_sde_weight_decay_is_the_same_principle`.
- On a sphere the engine sets no wd (`Assignment.weight_decay`), and part (c) now proves why.

**GPU experiment (spec): wd transfer across width.**
- **Setup:**
  - the small-GPT text task of the transfer sweeps; widths 128, 256, 512, 1024; depth fixed;
  - AdamW (PyTorch-coupled wd, `codegen.generate(..., base_weight_decay=...)` or `param_groups` plus the rule);
  - engine μP lr, with base lr tuned once at width 128;
  - token budget fixed, long enough that the decay reaches equilibrium at the base width:
    steps ≥ 5/(η_base λ_base);
  - 3 seeds per cell.
- **Arms:**
  - (A) `decay_radius="update"`;
  - (B) `decay_radius="init"`;
  - (C) wd = 0.
- **Sweep:**
  - base wd on a √10 grid of 6 values per arm and width;
  - a joint lr × wd sweep at widths 128 and 1024, to check that the tuned lr does not move with wd.
- **Measured:**
  - (1) the tuned base wd per width: transfer means the slope of log wd* against log width is ≈ 0 (report the slope
    with its seed spread);
  - (2) the loss at the tuned wd against width, against arm C;
  - (3) the hidden matrices' RMS at the end over their init RMS: B predicts O(1) and width-independent; A predicts it
    falls like n^(−1/2) once t ≫ 1/(ηλ);
  - (4) the mean cos(W, u) over training, to check the orthogonality assumption, per param group.
- **Pre-registered:**
  - if A's wd* transfers and B's drifts (B's decay timescale grows like n, so wd* drifts up like n), flip nothing and
    record that the fixed-timescale principle is the right one;
  - if B transfers and A drifts, flip the default (one line in `parameterize`, then regenerate the golden dumps).

### Todo changes

- P2.16: the derivation is done (2026-10-04; claim `weight_decay_equilibrium`, `parameterize(decay_radius=...)`). The
  wd-transfer GPU experiment (spec in this draft) is open; it decides the default reading. After it, flip the default
  or record the finding.

### Formalization checklist changes

- Schedules: + `weight_decay_equilibrium_identity_holds` (the exact norm recursion of coupled decay with orthogonal
  constant-norm updates, its limit, the decay that places the equilibrium at a given radius with its two-sided bound,
  and the sphere lr-rescaling identity) and `weight_decay_equilibrium_scaling_holds`. Proofs in
  `Proofs/SchedulesWd.lean`.

## 4. Codegen (todo P3.19)

### Findings entry

**2026-10-04: codegen.** `tensor_engine/codegen.py`: `generate(traced, model, rules, width, base_lr, base_eps,
depths, factors, base_weight_decay)` evaluates the engine's setup of one concrete model. `Generated.source()` / `write()`
emit a standalone module that imports only torch and provides:
- `INIT`, `init_`: the same RNG calls as `Traced.init_`, so the same tensors bit for bit;
- `GROUPS`, `param_groups`: the same groups as `Traced.param_groups`, optionally with each rule's weight decay;
- `FACTORS`, `apply_factors`: forward hooks applying the derived multipliers of `free` modules;
- `MULTIPLIERS`, `set_multipliers`: the marker multipliers.

`tests/test_codegen.py` checks exact reproduction on the README's MLP and on a small GPT (the tied head with a derived
`lm_head` factor, and a depth-traced GPT with weight decay). It also runs the written file in a fresh interpreter, where
`tensor_engine` is never imported.
- Only plain torch optimizer groups are emitted. `EngineOptimizer` update configs (sphere, transform objects) stay with
  the engine.
- **Frontend gaps found (not fixed; `frontend.py` is out of scope here):**
  - `Traced` never applies the derived factors of `free` modules. `Traced.set_multipliers` covers only
    `frontend.multiplier` markers, and `trace` never fills `Traced.multiplier_names`, so the marker path looks
    vestigial. A user of `trace(free=...)` had to apply the factor by hand; codegen's `apply_factors` now does.

### Todo changes

- P3.19 codegen: done (2026-10-04, `tensor_engine/codegen.py`).
- New (P2 or P3, frontend): `Traced` should apply the `free` modules' derived factors itself (as codegen's
  `apply_factors` does), and the unused `multiplier_names` / marker path should be either wired into `trace` or removed.
