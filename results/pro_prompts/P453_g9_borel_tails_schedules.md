# P453 — G9: exact tails and almost-sure schedules for Borel (non-PL) VarDim Tensor Programs

You are a research mathematician (probability, random matrices, Tensor Programs) helping finish a Lean 4 + Mathlib
formalisation of Greg Yang's Tensor Programs Master Theorems (TP1–TP4b). One question about the VarDim (several
widths) master theorem is open: **for programs whose nonlinearities are only Borel and polynomially bounded (not
pseudo-Lipschitz), along which width schedules does the class average converge almost surely?** For PL programs it is
settled (Givens G2). Settle it for the Borel classes, with sharp exponents and boundary counterexamples.

## Setting

Read `docs/formalization.md`, section "L4 — Master Theorem coverage", rows "TP1 VarDim" and "TP3 VarDim NETSOR⊤ / ⁺",
and gap "G9" in `/home/user/Tensor-Engine`, for the exact objects: VarDim NETSOR⊤(⁺) programs with width classes c and
widths n_c, a balanced box 𝓑_R (all n_c within a factor R of ν = min n), ratio schedules (n_c(m) / w_m → ρ_c ∈ (0, ∞)
with w_m → ∞), the moving centre (TP3's Z at the profile's ratios), and the couplings (product coupling of independent
draws per profile; P72's shared-innovation coupling). The answers cited below define the program classes precisely:
𝒫 (Borel, polynomially bounded φ and ψ), TP1's controlled class 𝒞, and P446's feedback class Hyp(K) (Borel φ with
moment feedback through Φ continuous at θ*, conditions (H1-comp), (H2)(a'-red)).

## Givens (refereed or proved in Lean; cite, do not re-prove)

- **G1 (Lean).** `vardim_borel_balanced_rate`, `vardim_borel_ratio_tendsto`, `vardim_borel_balanced_as_of_summable`
  (`formal/TensorEngine/Proofs/VardimRate/`): for Borel 𝒫 with transposes, moment-free, P(|dev| ≥ ε) ≤ K ν^{−s} for
  every s on 𝓑_R around the moving centre; a.s. on a ratio schedule when Σ_m w_m^{−s} < ∞ for some s.
  `vardim_borel_forward_rate` (forward, 𝒫 and 𝒞, every positive profile, no ratio condition).
- **G2 (P445, refereed: `results/pro_answers/P445-neon.md`, `P445b-neon.md`, referee `P445b-referee.md` §5
  "Established (C)").** PL(p) VarDim NETSOR⊤ with feedback and transposes, PL(p_ψ) test, on 𝓑_R:
  P(|dev| ≥ ε) ≤ C exp(−c ν^{β*}), β* = min(1, (p+1)^{−⌊D/2⌋}, 2/((p_out+1)(p+1)^{⌊(D−1)/2⌋})), matching witnesses;
  a.s. on a ratio schedule under every coupling ⇔ Σ_m exp(−c w_m^{β*}) < ∞ for every c > 0.
- **G3 (P444, `P444-neon.md` / `P444-carbon.md`; Lean `vardim_*_stretched_iff`).** Forward moment-free PL sharp
  stretched rates; degree-0 Lipschitz with transposes β = 1.
- **G4 (Lean).** `vardim_slow_min_not_as` (TP1's product space: minimum-width growth alone does not give a.s.),
  `vardim_shared_adversarial_fields` (two-atom fields: the a.s. conditional mode fails without summability, even under
  shared innovations), `vardim_shared_innovations_as` / `_rate` (a.s. on the whole width lattice under shared
  innovations for Borel 𝒞 maps continuous a.e. under the limit law), `vardim_unbalanced_transpose_not_prob` (C5 /
  CE 21: at widths (N, N²) with a transpose the average is exactly N(0, 1)).
- **G5 (P446 / P449 consolidated, `P446b-referee.md` "Consolidated status", `P449d2-referee.md` T6–T7).** VarDim
  feedback Thms 3.1–3.3 (rate O(ν^{−s}) every s around the moving centre on 𝓑_R, a.s. on summable schedules); T6, T7.
- **G6.** tp1 §9a#13 (`docs/papers/tp1.md`): a sketched, unproved claim that some bounded Borel test with a Lipschitz
  gate fails a.s. even under shared innovations.

## Targets, in priority order

1. **Exact tail order for 𝒫 (moment-free, transposes, 𝓑_R).** Decide whether a stretched-exponential bound
   P(|dev| ≥ ε) ≤ C exp(−c ν^β) holds for some β > 0 uniformly over the class, per program, or not at all. Discontinuous
   φ, ψ can concentrate mass near a jump; decide whether that costs only constants or changes the order. Give the sharp
   class exponent (or the sharp super-polynomial-but-not-stretched order, e.g. exp(−c (log ν)^γ)) with matching
   witnesses, and its dependence on ε.
2. **The a.s. schedule iff for 𝒫**, under every coupling and under the product coupling separately: the exact
   condition on (w_m) (the analogue of G2's Σ exp(−c w^{β*}) < ∞), with a witness failing a.s. just beyond it.
   Settle G6 (prove or refute) on the way.
3. **The same two questions for P446's feedback class Hyp(K) and for TP1's controlled class 𝒞** (forward and with
   transposes), and for the square case (`netsor_measurable_master_rate` gives O(n^{−s}) for every s; is it
   stretched-exponential?).
4. **Unify:** state one theorem giving the tail order of a VarDim program as a function of its regularity class (PL
   degree / Borel / controlled) and its graph, with G2 as the PL case.

## Working rules (binding)

- You work on paper. Files on this machine: `/home/user/pa` is a read-only checkout of the `pro-answers` branch
  (earlier prompts in `results/pro_prompts/`, answers and referee reports in `results/pro_answers/`);
  `/home/user/Tensor-Engine` is the repository at `master` (Lean in `formal/TensorEngine/`, coverage table in
  `docs/formalization.md` section "L4 — Master Theorem coverage", paper transcriptions in `docs/papers/tp*.md`).
  Modify neither. Never run `pytest`, `lake` or `lean`. Small numeric sanity checks are fine with
  `/home/user/venv/bin/python` (at most 2 cores, 10 minutes each); numerics are evidence, never proof.
- Never kill a process you did not start.
- Write your full answer to the file named at the end of this prompt (Markdown, ASCII or Unicode maths). Write it
  incrementally as you go, so a partial answer survives; the last version of the file is your answer.
- Label every claim **PROVED** (complete enough for a hostile referee), **OPEN**, or **REFUTED** (with an explicit
  counterexample, numbers checked). "Standard arguments" is not acceptable at a central step; cite outside results
  with their exact statement and hypotheses.
- Givens listed below are refereed: use them freely, citing them by file and number. Do not re-prove them.
- Aim at the complete end-goal theorem stated in the Target, not the next increment. If the full goal is out of reach,
  prove the strongest sharp partial result and give a counterexample marking its boundary. Then go further: generalise,
  harden, and say what the most valuable next result would be.
- End with a section "Formalisation plan": for each PROVED result, the Lean statement shape over the repository's
  existing objects (name the Lean definitions and theorems you would build on, after checking that they exist with
  `grep` in `/home/user/Tensor-Engine/formal`), the lemma list in dependency order, and the Mathlib-missing pieces with a
  rough size.

Write your answer to `/home/user/lead/answers/P453-{MODEL}.md`.
