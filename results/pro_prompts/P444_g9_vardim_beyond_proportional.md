# P444: G9, Tensor Programs VarDim beyond proportional schedules

You are a research mathematician. Each item below is an open problem in a Lean formalization of Greg Yang's Tensor Programs master theorems. I want proofs (or counterexamples) complete enough that a formalizer can follow them lemma by lemma. Work in plain mathematics: no Lean is needed.

The repository is in your working directory and you may read it with read-only commands (`git show`, `rg`, `cat`). Never modify any file. Useful sources, all on branch `origin/claude/stoic-mccarthy-g877iz` (read them with `git show origin/claude/stoic-mccarthy-g877iz:<path>`):
- `docs/formalization.md`: the "G9 (Lean partial) VarDim" section and the coverage-table rows "TP1 VarDim", "TP3 modes", "TP3 VarDim NETSOR⊤ / ⁺". These list exactly what is proved.
- `docs/papers/tp1.md`, `docs/papers/tp2.md`, `docs/papers/tp3.md`: source-anchored summaries of the papers, including their errata (§9a).
- `tensor_engine/claims/vardim.py`, `vardim_pl.py`, `programs_modes.py`: the proved statements, with the exact Lean form in `lean_identity`.

## Setup (VarDim NETSOR⊤ with moment feedback)

- **Classes and widths.** There is a finite set C of dimension classes. A profile n : C → ℕ assigns a width to each class, and min n = min_c n_c.
- **Matrices.** Each matrix A maps class c to class c′. Its entries are i.i.d. N(0, σ_A²/n_c), independent across matrices. Instructions may use A or Aᵀ, and may reuse a matrix any number of times.
- **Initial vectors.** These are constant vectors, so there are no random inputs, unless a target says otherwise.
- **Program.** There are T instructions. Each instruction is either:
  - a MatMul g = A h (or Aᵀ h), or
  - a Nonlin h = φ(g_1, …, g_k; μ), applied row-wise in one class.

  Here μ ∈ ℝ^M collects scalar moments μ_j = (1/n_c) Σ_α f_j(row α of earlier vectors in class c). Every φ and every f_j is jointly pseudo-Lipschitz of degree p: |φ(x) − φ(y)| ≤ L‖x − y‖(1 + ‖x‖^p + ‖y‖^p).
- **Limit.** For ratios ρ ∈ (0, ∞)^C, the frozen program replaces each moment by its deterministic limit scalar at ρ. Its class-row limit is the law of the limiting row Z_c(ρ), given by Yang's Z recursion, with Ż for transposes. For a PL test ψ, ℓ_c(ρ; ψ) = E ψ(Z_c(ρ)). A forward program uses no transposes, and for it ℓ is ratio-free.
- **Class average.** Ave_c(n; ψ) = (1/n_c) Σ_α ψ(row α of class c at profile n).

**Already proved, and you may use these as givens** (statements are in `docs/formalization.md`, G9):
- (G1) **Balanced-box tails at every order.** For every R ≥ 1 and s, there is K with P(|Ave_c(n; ψ) − ℓ_c(n/min n; ψ)| ≥ ε) ≤ K (min n)^{−s} uniformly over profiles whose ratios lie in [1, R]. The centre moves with the profile's own ratios, and ρ ↦ ℓ_c(ρ; ψ) is continuous.
- (G2) **Consequently:** a.s. convergence under every coupling on summable schedules (Σ_m (min n(m))^{−s} < ∞ for some s), on one draw per profile in a balanced box, and on ratio schedules n_c(m)/w_m → ρ_c > 0 with Σ w_m^{−s} < ∞.
- (G3) **On positive proportional schedules,** n_c(m)/m → ρ_c, the full TP3 modes hold (`vardim_modes`):
  - L^r convergence for every r;
  - uniform single-row expectations;
  - B_m-conditional averages converge in L¹ and a.s. under any coupling;
  - exchangeability within a class;
  - distinct rows converge jointly in law to i.i.d. rows of the frozen limit.
- (G4) **Under the product coupling, a.s. convergence fails on a slow schedule.** Independent draws are taken at each profile. A one-layer witness tests (⌊log(k+3)⌋, k+3) (`vardim_slow_min_not_as`).
- (G5) **P72's shared-innovation coupling.** Every profile reads the first max_c n_c rows of one shared i.i.d. N(0, I) sequence through a Cholesky resampling, so each profile's marginal is exact. For moment-free forward programs with Borel controlled gates and tests (|f| ≤ A exp(B‖u‖^β), β < 2), each continuous almost everywhere under its limit row law, class averages converge a.s. on the whole width lattice (`vardim_shared_innovations_as`). The rate P*(∃ n: min n ≥ N, |dev| ≥ ε) ≤ K N^{−s} is proved only for PL gates and PL tests (`vardim_shared_innovations_rate`).

## Targets, in priority order

### T1. The sharp schedule condition for a.s. convergence on ratio schedules (most important)

On ratio schedules n_c(m)/w_m → ρ_c > 0, with w_m not necessarily monotone, a.s. convergence of Ave_c(n(m); ψ) → ℓ_c(ρ; ψ) is proved under every coupling when Σ w_m^{−s} < ∞ for some s. That condition is far from necessary. Under the independent (product) coupling, a.s. convergence is equivalent, by the second Borel–Cantelli lemma, to Σ_m P(|dev_m| ≥ ε) < ∞ for every ε > 0.

**(a) Concentration.** Prove stretched-exponential concentration, uniformly on balanced boxes:

P(|Ave_c(n; ψ) − ℓ_c(n/min n; ψ)| ≥ ε) ≤ C exp(−c (min n)^β ε^γ) for min n ≥ N₀(ε)

- β > 0 and γ must be explicit in the PL degree p, the program depth T, and whether moment feedback or transposes occur.
- Then deduce that a.s. convergence holds under every coupling whenever Σ_m exp(−c w_m^β) < ∞ for every c > 0. For example, w_m ≥ (log m)^{1/β + δ}.
- Separate the honest Lipschitz case from the PL case. When p = 0, with no feedback and no transposes, I expect β = 1: Gaussian concentration of a Lipschitz function of n·(entries) Gaussians, with a bias term. Treat the bias (finite-n centring) explicitly.

**(b) Sharpness.** Give witness programs, ideally one Gaussian matrix and a simple φ, ψ, for which under the product coupling a.s. convergence fails on some ratio schedule with Σ exp(−C w_m^{β′}) = ∞. Identify the sharp exponent at least in the Lipschitz case. The ideal result is an "iff" characterisation for Lipschitz programs: a.s. under every coupling ⇔ w_m / log m → ∞, or whatever the truth is.

**(c) Shared-innovation coupling.** Under P72's coupling (G5), a.s. convergence already holds on the whole lattice, so the schedule condition matters only for "every coupling". Say whether the "every coupling" statement on ratio schedules is exactly equivalent to complete convergence.

### T2. The remaining TP3 modes beyond proportional schedules

Extend (G3) from proportional schedules to:
- (i) ratio schedules with Σ w_m^{−s} < ∞, and then under your T1 condition;
- (ii) balanced boxes, tracking the moving centre ℓ_c(n/min n) uniformly over the box.

The modes to cover are: L^r convergence for every r; uniform single-row expectations; conditional L¹ and a.s. under any coupling for an arbitrary sequence of sub-σ-algebras B_m; exchangeability; and joint convergence in law of any fixed number of distinct rows to i.i.d. frozen-limit rows, uniformly over index choices.

State each result with the exact hypotheses and give the proof structure, saying which steps follow from (G1) by uniform integrability and which need new estimates. If any mode genuinely fails beyond proportional schedules (for example conditional a.s. for adversarial B_m), give the counterexample.

### T3. A rate for the Borel a.e.-continuous class under shared innovations

`vardim_shared_innovations_rate` is proved only for PL gates and tests. For Borel controlled gates and tests that are continuous a.e. under the limit law:
- (a) Either prove that no rate is possible in general (a counterexample where P*(∃ n: min n ≥ N, |dev| ≥ ε) decays slower than any prescribed rate), or prove one.
- (b) Under a quantitative margin condition, prove P*(∃ n: min n ≥ N, |dev| ≥ ε) ≤ K N^{−s} for every s, or the best rate the condition supports. A margin condition of this kind: the limit law gives mass at most C δ^κ to the δ-neighbourhood of each map's discontinuity set. Can the proof avoid PL "pivots", meaning a Lipschitz comparison at the discontinuity?

## What to deliver

- For each target, a clearly stated theorem, or a counterexample, with every hypothesis explicit.
- A lemma-by-lemma proof. Each lemma has a precise statement and a proof detailed enough to formalize. Constants should be explicit or traceable, and every use of a known inequality (Gaussian Poincaré, Borell–TIS, Hanson–Wright, hypercontractivity, Latała's chaos tails, Borel–Cantelli) should be cited by name with its exact form.
- Where you rely on a given (G1)–(G5), say which.
- Mark any step you are not certain of as such. Do not paper over gaps; an honest "this step is open, here is why" is worth more than a false proof.
- Then go further. If you see the most valuable generalisation, for example T1's characterisation for PL degree p, or a cleaner route that subsumes several givens, pursue it and say what it would buy.
