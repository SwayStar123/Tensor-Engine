"""Borel moment-free tracking on the Dyck region under input normalization."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "DyckTracking"
LEAN_IMPORTS: tuple[str, ...] = (
    "TensorEngine.Proofs.DyckTracking.EmpThreshold",
    "TensorEngine.Proofs.DyckTracking.LocalWitness",
    "TensorEngine.Proofs.DyckTracking.Matrices",
    "TensorEngine.Proofs.DyckTracking.ReuseFloor",
    "TensorEngine.Proofs.DyckTracking.ReuseSharp",
    "TensorEngine.Proofs.DyckTracking.ReuseWitness",
    "TensorEngine.Proofs.DyckTracking.RootBounds",
    "TensorEngine.Proofs.DyckTracking.RootWitness",
    "TensorEngine.Proofs.DyckTracking.Source",
    "TensorEngine.Proofs.DyckTracking.SqrtWitness",
)
LEAN_OPENS: tuple[str, ...] = ("MeasureTheory", "ProbabilityTheory", "Matrix", "TensorEngine.Programs",
                               "TensorEngine.DyckTracking", "TensorEngine.BorelFeedback.VarDim",
                               "TensorEngine.Programs.Measurable", "TensorEngine.VardimReal",
                               "TensorEngine.VardimReal.Forward", "TensorEngine.VardimRate")
EXTRA_THEOREMS: tuple[str, ...] = (
    "DyckTracking.Rare.sharp",
    "DyckTracking.polynomial_eval_energy",
    "DyckTracking.reuse_polynomial_floor",
    "DyckTracking.li_polynomial",
    "DyckTracking.square_floor_witness",
    "DyckTracking.PathJet.usage_refocus",
    "DyckTracking.AllRoots.borel_population",
    "DyckTracking.AllRoots.reuse_borel_region",
    "DyckTracking.AllRoots.reuse_borel_regression",
    "DyckTracking.AllRoots.reuse_borel_floors",
    "DyckTracking.AllRoots.borel_witness",
    "DyckTracking.AllRoots.reuse_relative_region",
    "DyckTracking.AllRoots.relative_coefficients",
    "DyckTracking.AllRoots.CovClose.rapid",
    "DyckTracking.PathJet.labelled_variation",
    "DyckTracking.PathJet.price_path_floor",
    "DyckTracking.Empirical.ranked_support",
    "DyckTracking.Empirical.Basis.active",
    "DyckTracking.Empirical.Basis.local_floor",
    "DyckTracking.Empirical.fitted_tail",
    "DyckTracking.Empirical.frozen_tracking",
    "DyckTracking.Empirical.threshold_test",
    "DyckTracking.Empirical.frozen_witness",
    "DyckTracking.Empirical.relative_witness",
    "DyckTracking.Empirical.diagnostic_success",
    "DyckTracking.Empirical.diagnostic_failure",
    "DyckTracking.Empirical.threshold_exponential",
    "DyckTracking.Empirical.threshold_variance",
    "DyckTracking.Empirical.threshold_population",
    "DyckTracking.Empirical.threshold_tracking",
    "DyckTracking.Empirical.threshold_cube_factor",
)

DYCK_PROJECTED_EXPONENTIAL = Claim(
    name="dyck_projected_exponential",
    used_by="No rule reads it: the bounded part of the projected fluctuation estimate",
    statement=(
        "For the engine's standardised projected innovations with leverages at most one half. "
        "For Borel tests bounded by B, the average centred at the standard Gaussian means has two-sided "
        "tail at most 2 exp(-n eta^2/(4 B^2)), with no rank restriction."),
    terms=(),
    lean_identity="""
∀ {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ}, Pᵀ = P → P * P = P → (∀ i, P i i ≤ 1 / 2) →
  ∀ {f : Fin n → ℝ → ℝ}, 0 < n → (∀ i, Measurable (f i)) → ∀ {B η : ℝ},
  0 < B → (∀ i x, |f i x| ≤ B) → 0 < η →
  stdPi n {e | η ≤ |deviation P f e|} ≤ ENNReal.ofReal (2 * Real.exp (-(n * η^2) / (4 * B^2)))
""",
)

DYCK_PROJECTED_VARIANCE = Claim(
    name="dyck_projected_variance",
    used_by="No rule reads it: the unbounded part of the projected fluctuation estimate",
    statement=(
        "Mehler variance estimate for the same innovations. For square-integrable Borel tests the mean square "
        "deviation is at most 2/n times the average marginal second moment, for projections of any rank."),
    terms=(),
    lean_identity="""
∀ {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ}, Pᵀ = P → P * P = P → (∀ i, P i i ≤ 1 / 2) →
  ∀ {f : Fin n → ℝ → ℝ}, (∀ i, Measurable (f i)) → (∀ i, MemLp (f i) 2 (gaussianReal 0 1)) →
  ∫ e, deviation P f e ^ 2 ∂stdPi n ≤ 2 / (n : ℝ)^2 * ∑ i, ∫ x, f i x ^ 2 ∂gaussianReal 0 1
""",
)

DYCK_PROJECTED_CUBE = Claim(
    name="dyck_projected_cube",
    used_by="No rule reads it: the fluctuation bound for variable-width Borel tests on projected rows",
    statement=(
        "Uniformly over the full parameter cube. Family supplies Borel mixed partials with absolutely continuous "
        "sections and a measurable common envelope D per row. With the row-average q-th envelope moment at most M, "
        "truncation at L gives the displayed two-term bound for the supremum of the centred average. "
        "The costs depend only on cube dimension and moment order. Any rank and real q >= 2 suffice."),
    terms=(),
    lean_identity="""
∀ {n p : ℕ} {P : Matrix (Fin n) (Fin n) ℝ} {G : Fin n → ℝ → Jet p} {D : Fin n → ℝ → ℝ} {M L η q : ℝ},
  Pᵀ = P → P * P = P → (∀ i, P i i ≤ 1 / 2) → 0 < n → (∀ i, Family (G i) (D i)) →
  (∀ i, Measurable (D i)) → 2 ≤ q → (∀ i, MemLp (D i) (ENNReal.ofReal q) (gaussianReal 0 1)) →
  (∑ i, ∫ y, D i y ^ q ∂gaussianReal 0 1) ≤ n * M → 0 < η → 0 < L → ∀ r : ℕ,
  stdPi n {e | η ≤ ⨆ x : {x : Param p // inside x}, |fieldAvg P G e (base p) x|} ≤
    ENNReal.ofReal (boundedCost p r * (L^2 / (n * η^2))^r + tailCost p * M / (n * η^2 * L^(q-2)))
""",
)

DYCK_PROJECTED_FLOOR = Claim(
    name="dyck_projected_floor",
    used_by="No rule reads it: the every-order CLT-scale application of dyck_projected_cube",
    statement=(
        "For any positive natural m and class width n, the parameter-uniform fluctuation at threshold "
        "eta sqrt(m/n) has probability O(m^(-s)) at every order s given an average envelope moment of order "
        "4s+4. No relation between m and n is required."),
    terms=(),
    lean_identity="""
∀ {n p m : ℕ} {P : Matrix (Fin n) (Fin n) ℝ} {G : Fin n → ℝ → Jet p} {D : Fin n → ℝ → ℝ} {M η : ℝ},
  Pᵀ = P → P * P = P → (∀ i, P i i ≤ 1 / 2) → 0 < n → 0 < m → (∀ i, Family (G i) (D i)) →
  (∀ i, Measurable (D i)) → ∀ s : ℕ, (∀ i, MemLp (D i) (4*s+4 : ℕ) (gaussianReal 0 1)) →
  (∑ i, ∫ y, D i y ^ (4*s+4) ∂gaussianReal 0 1) ≤ n * M → 0 < η →
  stdPi n {e | η * Real.sqrt ((m : ℝ) / n) ≤ ⨆ x : {x : Param p // inside x}, |fieldAvg P G e (base p) x|} ≤
    ENNReal.ofReal ((boundedCost p (2*s) / η^(4*s) + tailCost p * M / η^2) / m^s)
""",
)

DYCK_POPULATION = Claim(
    name="dyck_population",
    used_by="No rule reads it: per-profile population bounds for variable-width programs with scalar feedback",
    statement=(
        "Under input normalization (`.input`), consider a simple admissible prefix with Borel gates, declared "
        "reads, locally bounded scalar maps and polynomial theta-jets of gates and moments (Jetted: one "
        "positive radius per profile, covering each gate's own and later centres and each moment's "
        "population inputs). Fix a family of positive profiles and a scale rho bounding the size of the first k "
        "instructions: one plus the summed refocusing-tree monomials, divided by the smallest positive pivot "
        "capped at one. Each scalar map sends "
        "input families of norm polynomially bounded in rho to outputs polynomially bounded in rho (MapsCtl). "
        "This holds for polynomially Lipschitz maps, or for bounded rho by local boundedness. At each step before "
        "k, whenever the preceding row laws are regular, the pivot is null on all profiles or on none. "
        "Then the row laws at every prefix up to k are regular (mutually absolutely continuous with moments "
        "polynomially bounded in rho). The population scalars and pivots are polynomially bounded in rho, and "
        "each return coefficient is bounded by a polynomial in rho times its refocusing sum. For a test with "
        "polynomially weighted oscillations, the cross moment with a first use and the oscillation of its "
        "conditional expectation in that coordinate are controlled by the read-path budget times a polynomial "
        "in rho. The conditional expectation is specified by pairing with polynomially bounded Borel tests."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {U : Usage C M L},
  Admissible U K → ∀ {ι : Type} (N : ι → PosProfile C) (ρ : ι → ℝ) (k : ℕ), k ≤ K → Jetted U K N →
  MapsCtl U ρ → (∀ i, size U k (N i) ≤ ρ i) → (∀ j < k, Branched U N ρ j) →
  Population U N ρ k ∧ ∀ t (ht : t < k), Backward U N ρ k t ht
""",
)

DYCK_REUSE_POPULATION = Claim(
    name="dyck_reuse_population",
    used_by="No rule reads it: the population bounds of dyck_population for arbitrary matrix reuse",
    statement=(
        "On a reusable executed prefix (no scalars: moment-free Borel gates that are polynomially bounded as "
        "functions of the row, respecting the declared reads, any "
        "reuse of the matrices) with no zero pivot among the first k (every population Gram-Schmidt pivot "
        "positive; the "
        "zero-pivot terms are not covered; positive pivots exclude a reused matrix seeing an input "
        "already in the span of its earlier same-orientation inputs, e.g. a literally repeated input, that zero-pivot "
        "case is not covered), at the exact input-normalized ratios, for any family of positive "
        "profiles and any bound rho on the profiles' size: the Gaussian hats push forward to the population row "
        "law; the absolute Yang link from each earlier position t to each step j < k is at most B rho^c times the "
        "refocusing sum of the pair (t, j), for one B >= 0 and c; at every level j < k the pivots, the regression "
        "coefficient sums and the absolute Yang link sums are at most a polynomial in rho, and at every "
        "level j <= k so "
        "is every polynomial moment of the hats and of the row (constants depending on j and the moment "
        "order); and for every degree q there are B >= 0 and c such "
        "that, for every position t < k, every profile and every Borel row test R with |R(u)| <= "
        "A(1+||u||)^q (||u|| = max_i |u_i|, "
        "A >= 0) and nonnegative row weights w, its change in slot j at most A w_j (1+||(u,v)||)^q, the "
        "expectation over "
        "the Gaussian hats of Y_t R(row), with Y_t the t-th coordinate of the inverse hat covariance applied to the "
        "hats, is at most B rho^c A times the read-path budget of w along the absolute Yang links. Constants "
        "are polynomial in the size; dyck_reuse_region gives the pivot and Gram floor that makes these constants "
        "uniform on the Dyck region, and the composition is not stated."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {U : Usage C M 0},
  FreeReusable U K → ∀ {ι : Type} (N : ι → PosProfile C) (ρ : ι → ℝ) (k : ℕ), k ≤ K →
  (∀ i, ∀ j < k, 0 < pivot U (N i) j) → (∀ i, size U k (N i) ≤ ρ i) →
    ReusePopulation U N ρ k ∧ (∀ i, lawAt U (N i) k = (hatLaw U (N i) k).map (rowOf U (N i) k)) ∧
      DualCancellation U N ρ k
""",
)

DYCK_REUSE_REGION = Claim(
    name="dyck_reuse_region",
    used_by="No rule reads it: quantitative nondegeneracy for the population bounds under matrix reuse",
    statement=(
        "On a reusable executed prefix with no scalars and polynomially bounded Borel gates respecting their "
        "declared reads, positivity of all population pivots at a profile is equivalent to linear independence "
        "within each orientation modulo row "
        "Lebesgue null sets. If true at one profile it holds at all. On the Dyck region of finite radius R, "
        "reuseFloor bounds every pivot and retained population Gram quadratic form below (relative to squared "
        "coefficient norm). Starting at 1, step k takes the minimum of the old floor d and "
        "b exp(-k B (L_(k-1)/d)^a L_k^2), where L_j is one plus the count of refocusing trees ending before j "
        "times max(R,0). The positive b, nonnegative B and natural a are fixed per step independently of R. "
        "The first two floors are constant in R. Zero pivots and scalar feedback are not covered."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {U : Usage C M 0} (h : FreeReusable U K),
  (∀ n₀ : PosProfile C, (∀ j < K, 0 < pivot U n₀ j) ↔ GateIndep U K) ∧
    (∀ hn₀ : (∃ n₀ : PosProfile C, ∀ j < K, 0 < pivot U n₀ j),
      (∀ n : PosProfile C, ∀ j < K, 0 < pivot U n j) ∧ ∀ R : ℝ,
        let ℓ := reuseFloor h hn₀ R K
        0 < ℓ ∧
        ∀ n ∈ DyckRegion U K (R : WithTop ℝ), (∀ j < K, ℓ ≤ pivot U n j) ∧
          ∀ k < K, ∀ w : Fin (2 * M), ∀ v : ℕ → ℝ,
            ℓ * ∑ a ∈ U.skeleton.keep (moving U n) k w, v a ^ 2 ≤
              ∑ a ∈ U.skeleton.keep (moving U n) k w, ∑ b ∈ U.skeleton.keep (moving U n) k w,
                v a * v b * popGram (moving U n).σ (frz U n) (lawAt U n k) a b)
""",
)

DYCK_REUSE_ZERO = Claim(
    name="dyck_reuse_zero",
    used_by="No rule reads it: population bounds under input normalization (`.input`)",
    statement=(
        "With moment-free pseudo-Lipschitz gates, arbitrary reuse and zero pivots, a solution on all opposite "
        "uses obeys pairwise tree bounds polynomial in the refocusing mass. Retained Yang links give the "
        "population shift a.s. and are bounded on each finite Dyck region by a constant times the all-root sum."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M K : ℕ}
  {hd_usage : Usage C M 0} (hd_moment_free_reuse : FreeReusable hd_usage K)
  (hd_pl_gates : ∀ j < K, PolyLip (gate₀ hd_usage j)),
    (∀ k (hd_program_index : k < K), AllRoots.TreeBound hd_usage K k) ∧
    ∀ R : ℝ, ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion hd_usage K (R : WithTop ℝ),
      ∀ k (hk : k < K),
      AllRoots.Normal hd_usage n K k (AllRoots.retainedLink hd_usage n K k) ∧
      (∀ᵐ ξ ∂stdPi K, rowAt hd_usage n K ξ ⟨k, hk⟩ = hatAt hd_usage n K k ξ +
        ∑ r ∈ hd_usage.partners k, AllRoots.retainedLink hd_usage n K k r * xAt hd_usage n K r ξ) ∧
      ∀ t, |AllRoots.retainedLink hd_usage n K k t| ≤ B * ∑ r ∈ hd_usage.partners k, hd_usage.refocusSum n k r
""",
)

DYCK_REUSE_ZERO_WITNESS = Claim(
    name="dyck_reuse_zero_witness",
    used_by="No rule reads it: the retained bound needs other roots",
    statement=(
        "Reading only a zero pivot gives links -1 and 1 on two retained roots with empty tree sets. Both "
        "roots are read later. All profiles lie in the unit region despite an unbounded edge ratio at step 5."),
    terms=(),
    lean_identity="""
FreeReusable AllRoots.cancelUsage 7 ∧
  (∀ j (hd_program_index : j < 7), PolyLip (gate₀ AllRoots.cancelUsage j)) ∧
  AllRoots.cancelUsage.reads 3 = ∅ ∧ AllRoots.cancelUsage.reads 4 = {3} ∧
  AllRoots.cancelUsage.reads 6 = {1,2} ∧
  (∀ hd_positive_profile : PosProfile (Fin 2), hd_positive_profile ∈ DyckRegion AllRoots.cancelUsage 7 1 ∧
    (∀ j (hd_program_index : j < 3), 0 < pivot AllRoots.cancelUsage hd_positive_profile j) ∧
    pivot AllRoots.cancelUsage hd_positive_profile 3 = 0 ∧
    AllRoots.basisAt AllRoots.cancelUsage hd_positive_profile 4 = {1,2} ∧
    AllRoots.cancelUsage.refocusSum hd_positive_profile 4 1 = 0 ∧
    AllRoots.cancelUsage.refocusSum hd_positive_profile 4 2 = 0 ∧
    (AllRoots.retainedLink AllRoots.cancelUsage hd_positive_profile 7 4 1 = -1 ∧
      AllRoots.retainedLink AllRoots.cancelUsage hd_positive_profile 7 4 2 = 1) ∧
    ∀ t, AllRoots.retainedLink AllRoots.cancelUsage hd_positive_profile 7 5 t = 0) ∧
  Filter.Tendsto (fun j => AllRoots.cancelUsage.edgeRatio 5 (wideProfile j)) Filter.atTop Filter.atTop
""",
)

DYCK_PATH_JETS = Claim(
    name="dyck_path_jets",
    used_by="No rule reads it: Gaussian-weighted input integral with compatible tables",
    statement="A nonzero response jet needs a read path with one derivative per use of each zero-valued parameter.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M K L : ℕ}
  {hd_usage : Usage C M 0} (hd_moment_free_reuse : FreeReusable hd_usage (K+1))
  {B : PathJet.Table L} {d : BorelFeedback.Row K}
  {hd_row_projection : BorelFeedback.Row K →L[ℝ] BorelFeedback.Row K}
  (hd_compatible_shift : PathJet.Compatible hd_usage B d hd_row_projection (xg hd_usage K))
  (hd_hat_whitener : BorelFeedback.Row K ≃L[ℝ] BorelFeedback.Row K) (c : ℝ),
  PathJet.HasJets (PathJet.inputMean hd_usage B d hd_row_projection hd_hat_whitener c) ∧
  ∀ (α : List (Fin L)) (p : PathJet.Knobs L),
    PathJet.response α (PathJet.inputMean hd_usage B d hd_row_projection hd_hat_whitener c) p = 0 ∨
    ∃ ls, PathJet.Path hd_usage B d K ls ∧ ∀ i, p.2 i = 0 → ls.count i ≤ α.count i
""",
)

DYCK_PATH_JETS_WITNESS = Claim(
    name="dyck_path_jets_witness",
    used_by="No rule reads it: the number of occurrences matters",
    statement="For a threshold on a copied row, the first label derivative at zero vanishes; the second is positive.",
    terms=(),
    lean_identity="""
FreeReusable PathJet.repeatUsage 7 ∧ ¬ Continuous (gate₀ PathJet.repeatUsage 2) ∧
  (∀ hd_positive_profile : PosProfile Bool, pivot PathJet.repeatUsage hd_positive_profile 1 = 0) ∧
  ¬ Function.Injective PathJet.copyRow ∧
  PathJet.Compatible PathJet.repeatUsage PathJet.twice PathJet.both PathJet.copyRow (xg PathJet.repeatUsage 6) ∧
  PathJet.HasJets PathJet.repeatMean ∧
  (¬ ∃ ls, PathJet.Path PathJet.repeatUsage PathJet.twice PathJet.both 6 ls ∧ ∀ i, ls.count i ≤ [0].count i) ∧
  PathJet.response [0] PathJet.repeatMean 0 = 0 ∧ 0 < PathJet.response [0,0] PathJet.repeatMean 0
""",
)

DYCK_REUSE_BOREL = Claim(
    name="dyck_reuse_borel",
    used_by="No rule reads it: moment-free input normalization (`.input`) with reuse and zero pivots",
    statement="With polynomial-growth Borel gates, retained Yang links obey the all-root bound on finite Dyck regions.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M K : ℕ}
  {hd_usage : Usage C M 0} (hd_moment_free_reuse : FreeReusable hd_usage K) (R : ℝ),
    (∀ k (hd_program_index : k < K), AllRoots.Priced hd_usage (fun i : Region hd_usage K R => i.val) k) ∧
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion hd_usage K (R : WithTop ℝ), ∀ k (hk : k < K),
      AllRoots.Normal hd_usage n K k (AllRoots.retainedLink hd_usage n K k) ∧
      (∀ᵐ ξ ∂stdPi K, rowAt hd_usage n K ξ ⟨k, hk⟩ = hatAt hd_usage n K k ξ +
        ∑ r ∈ hd_usage.partners k, AllRoots.retainedLink hd_usage n K k r * xAt hd_usage n K r ξ) ∧
      ∀ t, |AllRoots.retainedLink hd_usage n K k t| ≤ B * ∑ r ∈ hd_usage.partners k, hd_usage.refocusSum n k r
""",
)

DYCK_REUSE_BOREL_WITNESS = Claim(
    name="dyck_reuse_borel_witness",
    used_by="No rule reads it: a discarded read transfers a threshold response to a retained root",
    statement="A threshold on a copy yields a positive retained link with zero tree sum at every positive profile.",
    terms=(),
    lean_identity="""
FreeReusable PathJet.repeatUsage 7 ∧ ¬ Continuous (gate₀ PathJet.repeatUsage 2) ∧
  PathJet.repeatUsage.reads 2 = {1} ∧
  (∀ w : ℕ, (⟨fun _ => w + 1, fun _ => Nat.succ_pos w⟩ : PosProfile Bool) ∈ DyckRegion PathJet.repeatUsage 7 1) ∧
  ∀ hd_positive_profile : PosProfile Bool, pivot PathJet.repeatUsage hd_positive_profile 1 = 0 ∧
    PathJet.repeatUsage.refocusSum hd_positive_profile 2 0 = 0 ∧
    0 < AllRoots.retainedLink PathJet.repeatUsage hd_positive_profile 7 2 0
""",
)

DYCK_REUSE_RELATIVE = Claim(
    name="dyck_reuse_relative",
    used_by="No rule reads it: perturbations of the moment-free population recursion on finite Dyck regions",
    statement="Compatible table and covariance changes preserve the incoming path weights up to the class floor.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M K k : ℕ}
  {hd_usage : Usage C M 0} (hd_moment_free_reuse : FreeReusable hd_usage K)
  (hd_program_index : k < K) (R : ℝ),
  ∃ (a : Region hd_usage K R → AllRoots.Entries k) (D : ℝ),
    AllRoots.Ready hd_usage (fun i => i.val) a D ∧
    ∀ A : ℝ, 0 < A → ∃ c : ℝ, 0 ≤ c ∧
    ∀ t : AllRoots.Trial hd_usage K k R A (AllRoots.liftEquiv hd_moment_free_reuse hd_program_index.le),
      ∃ b : BorelFeedback.Row k,
        (∀ j, |b j| ≤ c * t.δ * AllRoots.tolerance hd_usage t.profile k j) ∧
        (∀ j : Fin k, j.val ∈ hd_usage.partners k →
          hd_usage.edgeRatio k t.profile * |b j| ≤ c * t.δ * (1+k) * AllRoots.linkBudget hd_usage t.profile k j) ∧
        ∀ d, AllRoots.project hd_usage t.profile k d = d → t.gap (a t.i) d = b ⬝ᵥ d
""",
)

DYCK_FROZEN_TRACKING = Claim(
    name="dyck_frozen_tracking",
    used_by="No rule reads it: neither a conditional guarantee nor a general guarantee of passing the checks",
    statement="The joint probability of passing checks and exceeding the frozen-law tolerance decays to every order.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M K k : ℕ}
  {hd_usage : Usage C M 0} (hd_moment_free_reuse : FreeReusable hd_usage K)
  (hd_program_prefix : k ≤ K) (R : ℝ) (a : C) (f : BorelFeedback.Row k → ℝ)
  (hr_measurable : Measurable f) (hd_polynomial_test : PolyBounded f)
  (hd_class_test : Reads hd_usage a f) (l B : ℝ) (hd_fitted_scale : 0 < l) (hd_fitted_bound : 0 < B) (s : ℕ),
  ∃ r : ℕ, ∀ H η : ℝ, 0 ≤ H → 0 < η → ∃ (N : ℕ) (D : ℝ), 0 ≤ D ∧
    ∀ i : Region hd_usage K R, N ≤ least i →
      seedLaw i k {e | let y : Sample hd_usage K R k := ⟨i,e⟩
        Empirical.Checks r l B H y ∧ η * floorScale i a ≤ |emp y a f - Empirical.frozen y f|} ≤
        ENNReal.ofReal (D / (least i : ℝ)^s)
""",
)

DYCK_FROZEN_THRESHOLD = Claim(
    name="dyck_frozen_threshold",
    used_by="No rule reads it: a discarded copy with an unconditional population estimate in the unit region",
    statement="Checks pass with probability at least 1/2, and the copied threshold average has exponential tails.",
    terms=(),
    lean_identity="""
∀ (hd_dyck_profile : Region PathJet.repeatUsage 7 1) (r : ℕ),
  1 / 2 ≤ (seedLaw hd_dyck_profile 2).real {e |
    Empirical.Checks r 1 1 (Empirical.checkCap r) (⟨hd_dyck_profile,e⟩ : Sample PathJet.repeatUsage 7 1 2)} ∧
  pop hd_dyck_profile Empirical.threshold = 1 / 2 ∧
  ∀ (η : ℝ) (hd_positive_tolerance : 0 < η),
    seedLaw hd_dyck_profile 2 {e | η ≤
      |emp (⟨hd_dyck_profile,e⟩ : Sample PathJet.repeatUsage 7 1 2) true Empirical.threshold -
        pop hd_dyck_profile Empirical.threshold|} ≤
      ENNReal.ofReal (2 * Real.exp (-(width hd_dyck_profile true * η^2))) ∧
    (∫ e, (emp (⟨hd_dyck_profile,e⟩ : Sample PathJet.repeatUsage 7 1 2) true Empirical.threshold -
      pop hd_dyck_profile Empirical.threshold)^2 ∂seedLaw hd_dyck_profile 2) ≤ 1 / (2 * width hd_dyck_profile true)
""",
)

DYCK_SOURCE_OBSTRUCTION = Claim(
    name="dyck_source_obstruction",
    used_by="No rule reads it: distinguishes source-normalized (`.source`) from input-normalized (`.input`) execution",
    statement=(
        "vardim_dyck_moment_free_rate with `.input` replaced by `.source` is false. On a simple one-step "
        "prefix, one transpose applied to ones at widths m and m squared has no return, yet the source-normalized "
        "output average is exactly standard normal for every m. So the bound fails at every tolerance, order and "
        "centre; the statement is tolerance one, order one, any centre, in particular the balanced realLimit. "
        "This is not a counterexample to input normalization."),
    terms=(),
    lean_identity="""
Admissible oneUsage 1 ∧ (Measurable fun u => firstRead (u,0)) ∧ (PolyBounded fun u => firstRead (u,0)) ∧
  (∀ j, wideTarget j ∈ DyckRegion oneUsage 1 1 ∧ minDim (stepProfile j) = j+1 ∧
    (matsLaw 1 (Width (wideTarget j))).map
      (oneUsage.skeleton.average .source (wideTarget j) false firstRead) = gaussianReal 0 1) ∧
  ∀ a : PosProfile Bool → ℝ, ¬ ∃ B : ℝ, ∀ n ∈ DyckRegion oneUsage 1 1, matsLaw 1 (Width n)
    {W | 1 ≤ |oneUsage.skeleton.average .source n false firstRead W - a n|} ≤ ENNReal.ofReal (B / minDim n.val)
""",
)

DYCK_RATE_UNIFORM = Claim(
    name="dyck_rate_uniform",
    used_by="No rule reads it: the quantitative rate at every positive profile with feedback scalars",
    statement=(
        "Under input normalization (`.input`), consider an admissible simple finite prefix with L scalars, every "
        "scalar available by step K, and a family of positive profiles N i with an inactivity radius r i "
        "(positive, at most one) around the population scalars of each profile within which a zero-pivot gate "
        "vanishes almost everywhere. The gates and moments have polynomial theta-jets on the closed balls of radius "
        "r i around the population inputs (JetBoxes: one jet set per gate or moment). Scalar maps preserve "
        "polynomial bounds in size/r (MapsCtl); their difference quotients from "
        "each population input to points within r i are polynomially bounded in the input norms (MapsLipAt). "
        "Fix a class a, an envelope A (1 + ||u||)^q (2 + ||c||)^e, a set S0 containing the radius-r i "
        "balls about the final population scalars, and the observables whose scalar dependence has a polynomial "
        "theta-jet under it on S0 (PolyJetBy, with ||u|| = max_i |u_i|). There are natural exponents cc and c0, "
        "and a constant C0 > 0 "
        "(depending on the program, a, the family with its radius r, which is both the inactivity and the jet "
        "radius, and the envelope) such that for every order s there is a "
        "K' (also depending on s, and not "
        "on kappa or the observables) such that for every kappa in (0, 1/8), every family of such observables "
        "(one per index) and every index whose profile has minimum width nu >= 2 "
        "and (size/r)^c0 <= sqrt(nu)/C0, either the class average deviates from its population centre by "
        "nu^(-kappa) (size/r)^cc or more, or the final scalars "
        "deviate from the population scalars by that much, with probability at most K'/nu^s. The bound is "
        "informative only where (size/r)^cc = o(nu^kappa); dyck_rate_subpoly is the asymptotic headline."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_nonempty_classes : Nonempty C] {M L K : ℕ} {U : Usage C M L} {ι : Type}
  {N : ι → PosProfile C} {r : ι → ℝ},
  Admissible U K → MapsCtl U (fun i => size U K (N i) / r i) → MapsLipAt U N r →
  InactiveRadius U K N r → JetBoxes U K N r →
  ∀ {S₀ : Set (BorelFeedback.Row L)}, (∀ i, Metric.closedBall (thetaStar U (N i) K) (r i) ⊆ S₀) →
  (∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K) → ∀ (a : C) (A : ℝ) (q e : ℕ),
  ∃ (cc c₀ : ℕ) (C₀ : ℝ), 0 < C₀ ∧ ∀ s : ℕ, ∃ K' : ℝ, ∀ κ : ℝ, 0 < κ → κ < 1 / 8 →
    ∀ F : ι → Observable K L, (∀ j, PolyJetBy A q e S₀ fun u θ => F j (u, θ)) → ∀ i : ι,
    2 ≤ (minDim (N i).val : ℝ) → (size U K (N i) / r i) ^ c₀ ≤ Real.sqrt (minDim (N i).val : ℝ) / C₀ →
    matsLaw M (Width (N i)) {W | (minDim (N i).val : ℝ) ^ (-κ) * (size U K (N i) / r i) ^ cc ≤
        |U.skeleton.average .input (N i) a (F i) W - U.skeleton.realLimit (moving U (N i)) a (F i)| ∨
      (minDim (N i).val : ℝ) ^ (-κ) * (size U K (N i) / r i) ^ cc ≤
        ‖U.skeleton.parameters .input (N i) K W - thetaStar U (N i) K‖} ≤
      ENNReal.ofReal (K' / (minDim (N i).val : ℝ) ^ s)
""",
)

DYCK_RATE_SUBPOLY = Claim(
    name="dyck_rate_subpoly",
    used_by="No rule reads it: every-order tracking when size/r is subpolynomial in the width",
    statement=(
        "Under the hypotheses of dyck_rate_uniform (including MapsCtl at size/r and MapsLipAt within r i), "
        "for every order s there is a K', independent of the "
        "filter, the tolerance and the observables, such that along any filter on the indices whose minimum width nu "
        "tends to infinity and whose size/r (size of the first K instructions) is nu^o(1) (at most nu^delta "
        "eventually for every delta > 0), for every tolerance eventually every such observable family, and the "
        "final scalars, deviate from their population values by that tolerance with probability at most "
        "K'/nu^s."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_nonempty_classes : Nonempty C] {M L K : ℕ} {U : Usage C M L} {ι : Type}
  {N : ι → PosProfile C} {r : ι → ℝ},
  Admissible U K → MapsCtl U (fun i => size U K (N i) / r i) → MapsLipAt U N r →
  InactiveRadius U K N r → JetBoxes U K N r →
  ∀ {S₀ : Set (BorelFeedback.Row L)}, (∀ i, Metric.closedBall (thetaStar U (N i) K) (r i) ⊆ S₀) →
  (∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K) → ∀ (a : C) (A : ℝ) (q e s : ℕ), ∃ K' : ℝ,
  ∀ {l : Filter ι},
  Filter.Tendsto (fun i => (minDim (N i).val : ℝ)) l Filter.atTop →
  (∀ δ : ℝ, 0 < δ → Filter.Eventually (fun i => size U K (N i) / r i ≤ (minDim (N i).val : ℝ) ^ δ) l) →
  ∀ {ε : ℝ}, 0 < ε → Filter.Eventually (fun i => ∀ F : ι → Observable K L,
    (∀ j, PolyJetBy A q e S₀ fun u θ => F j (u, θ)) →
    matsLaw M (Width (N i))
      {W | ε ≤ |U.skeleton.average .input (N i) a (F i) W - U.skeleton.realLimit (moving U (N i)) a (F i)| ∨
        ε ≤ ‖U.skeleton.parameters .input (N i) K W - thetaStar U (N i) K‖} ≤
      ENNReal.ofReal (K' / (minDim (N i).val : ℝ) ^ s)) l
""",
)

DYCK_FEEDBACK_RATE = Claim(
    name="dyck_feedback_rate",
    used_by=("No rule reads it: the rate on the Dyck region with feedback scalars "
             "(vardim_dyck_moment_free_rate at L = 0)"),
    statement=(
        "Under input normalization (`.input`), on an admissible simple finite prefix with L scalars, every scalar "
        "available by step K, "
        "whose gates have polynomial theta-jets on an open set around the centres of the gate's step and its later "
        "steps k to K, and whose scalar moments have them around the centres of the moment's inputs (LocalJets: "
        "regular mixed-derivative jets in theta, each coordinate differentiated at most once with absolutely "
        "continuous slices, with polynomial envelopes in the row and amplitude polynomial in the norm of the centre "
        "on every closed ball of radius at most one inside that open set; not globally polynomial), "
        "in which each gate of the prefix is inactive (vanishing almost everywhere, against the active Lebesgue "
        "measure, at every scalar vector of an open set containing the centres, the closure of the population "
        "scalars over the region) or active (nonnull against it at every point of the centres), and every scalar "
        "map is locally bounded and continuous at each point of the closure, over the region, of its population "
        "inputs (MapsCont, with no rate on its modulus). After "
        "choosing the tolerance, one may select a "
        "different observable for each profile in the Dyck region, subject to a common polynomial theta-jet "
        "envelope on an open set around the centres of the final scalars. At each inverse minimum-width order a "
        "single constant bounds, uniformly over the region, the probability that the class average or the final "
        "scalars deviate from their population values by the tolerance."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {R : ℝ} {U : Usage C M L},
  Admissible U K → LocalJets U K R → MapsCont U K R → Dich U K R → (∀ ℓ : Fin L, U.skeleton.time ℓ ≤ K) →
  ∀ (c : C) {ε : ℝ}, 0 < ε →
  ∀ F : PosProfile C → Observable K L,
  (∃ (A : ℝ) (q e : ℕ), ∃ S ∈ nhdsSet (centres U K R K), ∀ n ∈ DyckRegion U K R,
    PolyJetBy A q e S fun u θ => F n (u, θ)) →
  ∀ s : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
    {W | ε ≤ |U.skeleton.average .input n c (F n) W - U.skeleton.realLimit (moving U n) c (F n)| ∨
      ε ≤ ‖U.skeleton.parameters .input n K W - thetaStar U n K‖} ≤
      ENNReal.ofReal (B / (minDim n.val : ℝ) ^ s)
""",
)

DYCK_DICHOTOMY = Claim(
    name="dyck_dichotomy",
    used_by="No rule reads it: what the gate dichotomy of dyck_feedback_rate gives uniformly on the Dyck region",
    statement=(
        "Under input normalization (`.input`), consider an admissible simple finite prefix with local polynomial "
        "theta-jets near the centres (LocalJets) and each gate of the first K instructions inactive or active "
        "on the Dyck region of finite radius R (Dich, as in dyck_feedback_rate; dich_of_zero_iff gives Dich when "
        "whether each gate is zero does not depend on the scalars). The pivot of every inactive step vanishes at "
        "every profile of the region. The pivot of every active step is bounded below by a positive constant, "
        "one per step, at every profile of the region. The size at step K (refocus mass over pivot floor) is "
        "bounded over the region, and the profiles share one inactivity radius, at most one: at a zero pivot "
        "the gate vanishes almost everywhere at every scalar vector within that radius of the population one. "
        "The scalar maps are not assumed continuous. dyck_feedback_witness has a program at L = 1 meeting "
        "Admissible, LocalJets and Dich on every region of finite radius."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ} {R : ℝ}
  {hd_usage : Usage C M L} (hd_admissible_usage : Admissible hd_usage K) (hd_local_jets : LocalJets hd_usage K R)
  (hd_gate_dichotomy : Dich hd_usage K R),
  (∀ k (hd_program_index : k < K) (hd_dichotomy_branch : Inactive hd_usage K R k) hd_positive_profile
    (hd_dyck_profile : hd_positive_profile ∈ DyckRegion hd_usage K R), pivot hd_usage hd_positive_profile k = 0) ∧
  (∀ k (hd_program_index : k < K) (hd_dichotomy_branch : Active hd_usage K R k),
    ∃ δ > 0, ∀ n ∈ DyckRegion hd_usage K R, δ ≤ pivot hd_usage n k) ∧
  (∃ r : ℝ, ∀ n ∈ DyckRegion hd_usage K R, size hd_usage K n ≤ r) ∧
  ∃ r > 0, InactiveRadius hd_usage K (fun i : Region hd_usage K R => i.val) (fun _ => r)
""",
)

VARDIM_DYCK_MOMENT_FREE_RATE = Claim(
    name="vardim_dyck_moment_free_rate",
    used_by="No rule reads it: the in-probability tracking rate on the executed rectangular Borel program",
    statement=(
        "The in-probability rate under input normalization (`.input`); a sample-coefficient version is not "
        "formalised. On simple usages with moment-free Borel gates, measurable and polynomially bounded at "
        "theta = 0 (MomentFreeRegular, no jet condition), respecting the declared reads, every polynomially bounded "
        "Borel class average tracks its population centre at the exact input/output ratios. For each positive "
        "tolerance and every order s, the failure probability is at most B times the minimum width to power -s "
        "uniformly over the Dyck region. B may depend on the gates, but not on the width profile. Individual Stein "
        "ratios need not be bounded (dyck_region_unbounded_witness)."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {R : ℝ} {U : Usage C M 0},
  Admissible U K → MomentFreeRegular U.skeleton K → ∀ (c : C) (f : Observable K 0),
  (Measurable fun u => f (u,0)) → (PolyBounded fun u => f (u,0)) →
  ∀ {ε : ℝ}, 0 < ε → ∀ s : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
    {W | ε ≤ |U.skeleton.average .input n c f W - U.skeleton.realLimit (moving U n) c f|} ≤
      ENNReal.ofReal (B / (minDim n.val : ℝ)^s)
""",
)

DYCK_SCHEDULE_AS = Claim(
    name="dyck_schedule_as",
    used_by="No rule reads it: the almost sure form of vardim_dyck_moment_free_rate under every coupling",
    statement=(
        "On every schedule of profiles in the Dyck region whose inverse minimum width is summable at some order, "
        "the class average tracks the moving population centre almost surely under every coupling of draws with "
        "the right matrix laws (Borel-Cantelli on the rate of vardim_dyck_moment_free_rate)."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {R : ℝ} {U : Usage C M 0},
  Admissible U K → MomentFreeRegular U.skeleton K → ∀ (c : C) (f : Observable K 0), (Measurable fun u => f (u,0)) →
    (PolyBounded fun u => f (u,0)) →
  BoxAS.{0} U.skeleton .input c f (DyckRegion U K R) (moving U) (allDraws M)
""",
)

DYCK_REGION_UNBOUNDED_WITNESS = Claim(
    name="dyck_region_unbounded_witness",
    used_by="No rule reads it: shows the Dyck region does not bound individual Stein ratios",
    statement=(
        "A forward bridge A, B followed by B transpose, A transpose on two classes is a simple admissible "
        "usage with a return each of whose refocusing trees has monomial one, so the width profiles with one "
        "class growing quadratically lie in the Dyck region with R = 1, while the return's own Stein ratio grows "
        "without bound. Whether the return's Stein coefficient is nonzero is not formalised."),
    terms=(),
    lean_identity="""
Admissible exampleYUsage 4 ∧ Nonempty (Refocusing exampleYUsage 3 0) ∧
  (∀ j, wideProfile j ∈ DyckRegion exampleYUsage 4 1) ∧
  (∀ j (T : Refocusing exampleYUsage 3 0), T.monomial exampleYUsage (wideProfile j) = 1) ∧
  Filter.Tendsto (fun j => exampleYUsage.edgeRatio 3 (wideProfile j)) Filter.atTop Filter.atTop
""",
)

DYCK_REUSE_WITNESS = Claim(
    name="dyck_reuse_witness",
    used_by=("No rule reads it: shows dyck_reuse_region's hypothesis is satisfiable, and that the hypothesis fails "
             "for a sum of earlier gates of one orientation"),
    statement=(
        "One matrix A used forward on the constant 1, transposed on the first output z0, forward on the transposed "
        "output z1, with no scalars, is reusable (FreeReusable) over three steps and every pivot is positive at "
        "every profile (the gates 1 and z1 of the reused orientation are independent), so dyck_reuse_region applies. "
        "Adding a fourth use of A forward on 1 + z1 (the sum of two earlier gates of its orientation) is reusable "
        "over four steps and makes the fourth pivot zero at every profile."),
    terms=(),
    lean_identity="""
FreeReusable liUsage 3 ∧ (∀ n : PosProfile Bool, ∀ j < 3, 0 < pivot liUsage n j) ∧ FreeReusable liUsage 4 ∧
  ∀ n : PosProfile Bool, pivot liUsage n 3 = 0
""",
)

DYCK_FEEDBACK_WITNESS = Claim(
    name="dyck_feedback_witness",
    used_by=("No rule reads it: shows the scalar-feedback hypotheses of dyck_population, dyck_rate_uniform and "
             "dyck_feedback_rate are satisfiable at L = 1"),
    statement=(
        "One matrix used forward then transposed, with a single moment scalar (the mean square of the first row "
        "coordinate) read by the transposed use through an RMS-normalised gate u_0 / sqrt(max(theta, 0) + 1), clamped "
        "at theta >= 0, is a simple admissible usage on the first two instructions. Its gate depends on the scalar, "
        "every family of profiles is branched at both gates, the zero set of each gate does not depend on the scalar "
        "and every gate is inactive or active on every Dyck region of finite radius, and the scalar is available by "
        "step K = 2. It has no scalar maps, so its maps are polynomially Lipschitz and continuous at every centre, "
        "and its gate and moment are regular polynomial jets near the centres (LocalJets). Taking as one family all "
        "positive width profiles, each indexed by itself, it has inactivity radius one and is jetted and jet-boxed "
        "at radius one (the jet hypotheses of dyck_population and dyck_rate_uniform). The structural hypotheses of "
        "dyck_population, dyck_rate_uniform and dyck_feedback_rate are therefore not vacuous at L = 1."),
    terms=(),
    lean_identity="""
Admissible rmsUsage 2 ∧ InactiveRadius rmsUsage 2 (fun n => n) (fun _ => 1) ∧
  Jetted rmsUsage 2 (fun n : PosProfile Bool => n) ∧
  JetBoxes rmsUsage 2 (fun n : PosProfile Bool => n) (fun _ => 1) ∧
  (∀ ℓ : Fin 1, rmsUsage.skeleton.time ℓ ≤ 2) ∧ (∀ R : ℝ, Dich rmsUsage 2 R) ∧
  (∃ (u θ θ' : BorelFeedback.Row 1), rmsUsage.skeleton.gate 1 u θ ≠ rmsUsage.skeleton.gate 1 u θ') ∧
  (∀ {ι : Type} (N : ι → PosProfile Bool) (ρ : ι → ℝ), ∀ k < 2, Branched rmsUsage N ρ k) ∧
  PolyMaps rmsUsage ∧ (∀ R, MapsCont rmsUsage 2 R) ∧ ∀ R, LocalJets rmsUsage 2 R
""",
)

DYCK_CONT_MAP_WITNESS = Claim(
    name="dyck_cont_map_witness",
    used_by="No rule reads it: dyck_feedback_rate needs continuity only at the map centres",
    statement=(
        "The transpose gate reads u_0 times rmsScale(Phi(x)) of the forward mean square x, where "
        "Phi(x) = sqrt |x - c| + 1{x >= 2}. For any c, Phi is continuous at the population input 1 but jumps "
        "at 2. On each finite-radius Dyck region the transpose average and both scalars track jointly at every order. "
        "Regions of radius at least one contain all positive constant widths. The map preserves polynomial "
        "bounds on every scale at least one. On any family with a positive radius somewhere, its slopes from "
        "the population input satisfy MapsLipAt exactly when c differs from 1."),
    terms=(),
    lean_identity="""
∀ c : ℝ, Admissible (sqrtUsage c) 2 ∧ (∀ ℓ, (sqrtUsage c).skeleton.time ℓ ≤ 2) ∧
  (∀ R : ℝ, LocalJets (sqrtUsage c) 2 R ∧ MapsCont (sqrtUsage c) 2 R ∧ Dich (sqrtUsage c) 2 R) ∧
  (∀ (R : ℝ) (hd_dyck_radius : 1 ≤ R) (w : ℕ) (hd_positive_width : 0 < w),
    (⟨fun _ => w, fun _ => hd_positive_width⟩ : PosProfile (Fin 2)) ∈ DyckRegion (sqrtUsage c) 2 R) ∧
  (∀ hd_width_profile, thetaStar (sqrtUsage c) hd_width_profile 1 = ![1, √|1 - c|]) ∧
  (∀ (hd_width_profile : PosProfile (Fin 2)) (hd_row_sample : Fin (Width hd_width_profile) → BorelFeedback.Row 1)
      (u : BorelFeedback.Row 1),
    (sqrtUsage c).skeleton.gate 1 u ((sqrtUsage c).skeleton.scalars hd_width_profile hd_row_sample) =
      u 0 * rmsScale (sqrtMap c (fun _ => winAvg (hd_width_profile.1 1) fun i => hd_row_sample i 0 ^ 2))) ∧
  (∀ (t : ℝ) (hd_positive_increment : 0 < t), √t ≤ sqrtMap c (fun _ => c + t) - sqrtMap c (fun _ => c) ∧
    ∀ a : ℝ, (sqrtUsage c).skeleton.gate 1 1 ![a, sqrtMap c (fun _ => c + t)] <
      (sqrtUsage c).skeleton.gate 1 1 ![a, sqrtMap c (fun _ => c)]) ∧
  ¬ ContinuousAt (sqrtMap c) (fun _ => 2) ∧ ¬ Continuous (sqrtMap c) ∧ ¬ PolyMaps (sqrtUsage c) ∧
  (∀ {ι : Type} {ρ : ι → ℝ} (hd_scale_base : ∀ i, 1 ≤ ρ i), MapsCtl (sqrtUsage c) ρ) ∧
  (∀ {ι : Type} (hd_width_profile : ι → PosProfile (Fin 2)) (r : ι → ℝ),
    MapsLipAt (sqrtUsage c) hd_width_profile r ↔ c ≠ 1 ∨ ∀ i, r i ≤ 0) ∧
  ∀ (R ε : ℝ) (hd_positive_tolerance : 0 < ε) (s : ℕ), ∃ B : ℝ, 0 ≤ B ∧
    ∀ n ∈ DyckRegion (sqrtUsage c) 2 R, matsLaw 1 (Width n) {W |
      ε ≤ |(sqrtUsage c).skeleton.average .input n 0
        (fun x : BorelFeedback.Row 2 × BorelFeedback.Row 2 => x.1 1) W -
        (sqrtUsage c).edgeRatio 1 n * rmsScale (√|1 - c|)| ∨
      ε ≤ ‖(sqrtUsage c).skeleton.parameters .input n 2 W - ![1, √|1 - c|]‖} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ) ^ s)
""",
)

DYCK_LOCAL_JET_WITNESS = Claim(
    name="dyck_local_jet_witness",
    used_by=("No rule reads it: shows the local jet hypothesis of dyck_feedback_rate is strictly weaker than a global "
             "polynomial theta-jet"),
    statement=(
        "One matrix used forward then transposed, one moment scalar (the mean square E u_0^2 of the first row "
        "coordinate, nonnegative) and a second gate u_0 exp(-theta) of the scalar, is a simple admissible usage on "
        "its first two instructions. Its second gate is a regular polynomial jet on the open half-line theta > -1, "
        "which contains every centre because the scalar is a mean square, so on every Dyck region of finite radius the "
        "local jet hypothesis of dyck_feedback_rate holds together with continuity of the maps (there are none) and "
        "the gate dichotomy; the second gate takes different values at different scalars; and every Dyck region of "
        "finite radius at least one contains the constant profile of every positive width. But the gate grows faster "
        "than any polynomial in theta as theta tends to minus infinity, so it is not a polynomial jet on the whole "
        "scalar space and the global jet hypotheses fail."),
    terms=(),
    lean_identity="""
Admissible expUsage 2 ∧ (∀ ℓ : Fin 1, expUsage.skeleton.time ℓ ≤ 2) ∧
  (∀ R : ℝ, LocalJets expUsage 2 R ∧ MapsCont expUsage 2 R ∧ Dich expUsage 2 R) ∧
  (∀ R : ℝ, 1 ≤ R → ∀ (w : ℕ) (hd_positive_width : 0 < w),
    (⟨fun _ => w, fun _ => hd_positive_width⟩ : PosProfile Bool) ∈
    DyckRegion expUsage 2 R) ∧
  (∃ (u θ θ' : BorelFeedback.Row 1), expUsage.skeleton.gate 1 u θ ≠ expUsage.skeleton.gate 1 u θ') ∧
  ¬ PolyJet Set.univ (expUsage.skeleton.gate 1)
""",
)

CLAIMS = (DYCK_PROJECTED_EXPONENTIAL, DYCK_PROJECTED_VARIANCE, DYCK_PROJECTED_CUBE, DYCK_PROJECTED_FLOOR,
          DYCK_POPULATION, DYCK_REUSE_POPULATION, DYCK_REUSE_REGION, DYCK_SOURCE_OBSTRUCTION, DYCK_RATE_UNIFORM,
          DYCK_RATE_SUBPOLY, DYCK_FEEDBACK_RATE, DYCK_DICHOTOMY, VARDIM_DYCK_MOMENT_FREE_RATE, DYCK_SCHEDULE_AS,
          DYCK_REGION_UNBOUNDED_WITNESS, DYCK_FEEDBACK_WITNESS, DYCK_CONT_MAP_WITNESS, DYCK_LOCAL_JET_WITNESS,
          DYCK_REUSE_WITNESS, DYCK_REUSE_ZERO, DYCK_REUSE_ZERO_WITNESS,
          DYCK_PATH_JETS, DYCK_PATH_JETS_WITNESS, DYCK_REUSE_BOREL, DYCK_REUSE_BOREL_WITNESS,
          DYCK_REUSE_RELATIVE, DYCK_FROZEN_TRACKING, DYCK_FROZEN_THRESHOLD)

__all__ = claim_exports(globals())
