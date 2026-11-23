"""TP4 exponent classification, its analytic layer on the executed SGD MLP, and the solver certificate."""

from .core import Claim, claim_exports

AREA = "TP4Class"
LEAN_MODULES = (
    "TensorEngine.Proofs.TP4Class.Analytic.Classification",
    "TensorEngine.Proofs.TP4Class.Analytic.Maximal",
    "TensorEngine.Proofs.TP4Class.Analytic.Standard",
    "TensorEngine.Proofs.TP4Class.Analytic.ShippedSGD",
)
LEAN_IMPORTS = LEAN_MODULES
LEAN_OPENS = (
    "TensorEngine.TP4Class",
    "TensorEngine.TP4Class.AbcParam",
    "TensorEngine.TP4Class.MlpSgd",
    "TensorEngine.TP4Class.Analytic",
    "TensorEngine.Solver",
    "TensorEngine.Solver.MlpSgd (lp0 u0)",
    "Set",
    "MeasureTheory",
)
EXTRA_THEOREMS = ()

_NO_RULE = "No rule consumes this claim"
_CERTIFICATE = "Solver.MlpSgd (width LP certificate for derive_for(mlp(), SGD))"
_PAPER = ("For the bias-free MLP with L = k+1 hidden layers and input dimension d ≥ 1, trained by the "
          "executed SGD step on independently drawn widths, for φ = tanh and for σ-gelu at every "
          "sufficiently small σ > 0 (eventually in paperActivations)")

TP4_MUP_CHARACTERIZATION = Claim(
    name="tp4_mup_characterization",
    used_by=_NO_RULE,
    statement=("For any positive hidden depth L, a real abc-parametrization is pseudostable, has r_i = 0 "
               "at every hidden matrix, and satisfies both readout equalities 2a_out+c = a_out+b_out+r = 1 "
               "iff it is a shared SGD shift of μP. The shift adds the same θ to each a, subtracts θ from "
               "each b (including the readout), and subtracts 2θ from c. This is the exponent form of "
               "TP4 Thm 5.6 (thm:MUPvertex, [TP4:1009–1013]), making the omitted modulo explicit [TP4:967,1012]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L] (p : AbcParam L), p.FullyMaximal ↔ SameOrbit (muP L) p
""",
)

TP4_MUP_LITERAL_COUNTEREXAMPLE = Claim(
    name="tp4_mup_literal_counterexample",
    used_by=_NO_RULE,
    statement=("At every positive hidden depth L, μP and its shared SGD shift by 1 are distinct real abc "
               "tuples, both pseudostable with every matrix's update test and the readout initialization "
               "test tight. The uniqueness in thm:MUPvertex [TP4:1012] uses the quotient of [TP4:967,2503]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L],
  (muP L).FullyMaximal ∧ ((muP L).shift 1).FullyMaximal ∧ (muP L).shift 1 ≠ muP L
""",
)

TP4_NTP_CHARACTERIZATION = Claim(
    name="tp4_ntp_characterization",
    used_by=_NO_RULE,
    statement=("At every positive hidden depth L, the pseudostable real abc-parametrizations with r_i = r "
               "for all hidden matrices, both readout equalities tight, and critical readout initialization "
               "a_out+b_out = 1/2 are exactly the shared SGD shifts of NTP. The last test is the variance "
               "exponent condition [MP:278] for the initial GP clause of thm:NTPvertex [TP4:2524–2530]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L] (p : AbcParam L),
  p.UniformMaximal ∧ p.CriticalReadoutInit ↔ SameOrbit (ntp L) p
""",
)

TP4_UNIFORM_CHARACTERIZATION = Claim(
    name="tp4_uniform_characterization",
    used_by=_NO_RULE,
    statement=("For every positive hidden depth L, real abc-parametrization p and real t, p is pseudostable "
               "with both readout equalities tight and all hidden rates equal to their minimum r = t iff "
               "0 ≤ t ≤ 1/2 and p is a shared SGD shift of UP_t. In the c = 0 representative, "
               "a_i = t − 1_{i=1}/2 for hidden matrices, a_out = 1/2, and b_j = 1/2 − t for every matrix "
               "including the readout (thm:uniformparam, [TP4:2532–2537], §9a-16)."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L] (p : AbcParam L) (t : ℝ),
  p.UniformMaximal ∧ p.r = t ↔ t ∈ Set.Icc (0 : ℝ) (1 / 2) ∧ SameOrbit (uniform L t) p
""",
)

TP4_STANDARD_POSITIVE_RATE = Claim(
    name="tp4_standard_positive_rate",
    used_by=_NO_RULE,
    statement=("For standard parametrization at every positive hidden depth and any real shared SGD "
               "exponent c, pseudostability implies c ≥ 1 and r > 0, the exponent content of "
               "TP4 Thm 4.1 [TP4:829–831,895–898]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L] {c : ℝ} (h : (standard L c).Pseudostable),
  1 ≤ c ∧ 0 < (standard L c).r
""",
)

TP4_STANDARD_ONE_LAYER_TABLE = Claim(
    name="tp4_standard_one_layer_table",
    used_by=_NO_RULE,
    statement=("At one hidden layer, standard parametrization with c = 1 is pseudostable and satisfies "
               "2a_out+c = 1. The corrected Table 1 entries are r = 3/2 and a_out+b_out+r = 2 "
               "[TP4:646,649], using the input-layer indicator in def:rMain [TP4:678–683]."),
    terms=(),
    lean_identity="""
(standard 1 1).Pseudostable ∧ (standard 1 1).ReadoutMaxUpdate ∧
  (standard 1 1).r = 3 / 2 ∧ (standard 1 1).initCost 1 + (standard 1 1).r = 2
""",
)

TP4_SINGLE_LAYER_SHIFT_COUNTEREXAMPLE = Claim(
    name="tp4_single_layer_shift_counterexample",
    used_by=_NO_RULE,
    statement=("For the width-two scalar-input, one-hidden-layer tanh MLP, start with μP and shift "
               "only the input matrix by θ = 1 while decreasing the shared c by 2. The original is pseudostable "
               "and passes every maximality exponent test. The shifted tuple fails the logit exponent test. "
               "With shared Gaussian draws, one SGD step on both stored weights at input 1, base rate 1 "
               "and loss derivative 1 gives different logits at input 1 with positive probability. This refutes the "
               "single-layer reading of stmt:SGDsymmetry [TP4:658–666, §9a-1]."),
    terms=(),
    lean_identity="""
let p := muP 1
let q : AbcParam 1 := ⟨fun j => if j.val = 0 then p.a j + 1 else p.a j,
  fun j => if j.val = 0 then p.b j - 1 else p.b j, p.c - 2⟩
let f₁ := fun (z : AbcParam 1) (E : Fin 2 → Fin 2 → ℝ) =>
  storedWeightStep z Ops.tanhAct (Ops.tanhVjp 1) (fun _ => 1) 1 E (fun _ => 1) (fun _ => 1)
p.FullyMaximal ∧ ¬ q.LogitStable ∧ 0 < (Limits.weightLaw 2 2) {E | f₁ p E ≠ f₁ q E}
""",
)

TP4_QUOTIENT_CHART = Claim(
    name="tp4_quotient_chart",
    used_by=_NO_RULE,
    statement=("At every positive hidden depth L, two pseudostable real abc-parametrizations have the same "
               "coordinates (s,y,d) iff they differ by a shared SGD shift, and every point of poly L has a "
               "pseudostable preimage. Here s = a_out+b_out, y = 2a_out+c and d_i = 2a_i+c−1+1_{i=1}. "
               "The polyhedron imposes s ≥ 1/2, y ≥ 1, and s+d_i ≥ 0, y+d_i ≥ 0, 2s+d_i ≥ 1 for every "
               "hidden i [MP:49–75, TP4:2502–2505]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L],
  (∀ p q : AbcParam L, p.Pseudostable → q.Pseudostable → (coords p = coords q ↔ SameOrbit p q)) ∧
  (∀ x ∈ poly L, ∃ p : AbcParam L, p.Pseudostable ∧ coords p = x)
""",
)

TP4_UPDATE_FACET_SPAN = Claim(
    name="tp4_update_facet_span",
    used_by=_NO_RULE,
    statement=("For every positive hidden depth L, the readout update face of poly L is exposed and spans "
               "the hyperplane y = 1 [TP4:711–713,2510]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L],
  IsExposed ℝ (poly L) (updateFacet L) ∧
  (affineSpan ℝ (updateFacet L) : Set (Coord L)) = {q | q.2.1 = 1}
""",
)

TP4_INIT_FACET_SPAN = Claim(
    name="tp4_init_facet_span",
    used_by=_NO_RULE,
    statement=("For every positive hidden depth L and each hidden matrix i, the readout initialization "
               "face indexed by i is exposed and spans the hyperplane 2s+d_i = 1. It differs from the "
               "update face and from the initialization face for each j ≠ i, giving L+1 distinct faces "
               "with the update face and correcting the two-facet count [TP4:2510]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L] (i : Fin L),
  IsExposed ℝ (poly L) (initFacet i) ∧
  (affineSpan ℝ (initFacet i) : Set (Coord L)) = {q | 2 * q.1 + q.2.2 i = 1} ∧
  initFacet i ≠ updateFacet L ∧ ∀ j : Fin L, j ≠ i → initFacet i ≠ initFacet j
""",
)

TP4_NONTRIVIAL_FACETS = Claim(
    name="tp4_nontrivial_facets",
    used_by=_NO_RULE,
    statement=("For any pseudostable real abc-parametrization at positive hidden depth L, the readout "
               "update equality holds iff its quotient coordinate lies on the update facet, and the "
               "readout initialization equality holds iff it lies on some hidden-indexed initialization "
               "facet. At least one equality holds exactly on their union of L+1 facets, correcting "
               "[TP4:2510] at the exponent level (thm:nontriviality, [TP4:711–713, MP:84–87])."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L] {p : AbcParam L} (h : p.Pseudostable),
  (p.ReadoutMaxUpdate ↔ coords p ∈ updateFacet L) ∧
  (p.ReadoutMaxInit ↔ ∃ i : Fin L, coords p ∈ initFacet i) ∧
  (p.ReadoutTight ↔ coords p ∈ updateFacet L ∪ ⋃ i : Fin L, initFacet i)
""",
)

TP4_TWO_LAYER_INIT_BOUNDARY_COUNTEREXAMPLE = Claim(
    name="tp4_two_layer_init_boundary_counterexample",
    used_by=_NO_RULE,
    statement=("At two hidden layers, u = (3/4,2,(-1/2,0)) and v = (3/4,2,(0,-1/2)) lie on "
               "their respective initialization facets and off the update facet, and w = (3/4,1,(0,0)) "
               "lies on the update facet. All three pairwise midpoints are interior and the midpoint "
               "of u and v lies outside the tight union. These points refute the two-facet cover "
               "of the exponent locus in [TP4:2510]."),
    terms=(),
    lean_identity="""
let u : Coord 2 := (3 / 4, 2, fun i => if i.val = 0 then -(1 / 2) else 0)
let v : Coord 2 := (3 / 4, 2, fun i => if i.val = 1 then -(1 / 2) else 0)
let w : Coord 2 := (3 / 4, 1, fun _ => 0)
u ∈ initFacet (0 : Fin 2) ∧ v ∈ initFacet (1 : Fin 2) ∧ w ∈ updateFacet 2 ∧
  u ∉ updateFacet 2 ∧ v ∉ updateFacet 2 ∧
  (1 / 2 : ℝ) • (u + w) ∈ interior (poly 2) ∧
  (1 / 2 : ℝ) • (v + w) ∈ interior (poly 2) ∧
  (1 / 2 : ℝ) • (u + v) ∈ interior (poly 2) ∧
  (1 / 2 : ℝ) • (u + v) ∉ updateFacet 2 ∪ ⋃ i : Fin 2, initFacet i
""",
)

TP4_UNIFORM_SLICE = Claim(
    name="tp4_uniform_slice",
    used_by=_NO_RULE,
    statement=("For each positive hidden depth L, repeating the sole hidden coordinate gives a bijection "
               "from the one-hidden-layer polyhedron to the constant-hidden-coordinate slice of poly L. "
               "For every point in the one-hidden-layer coordinate space, membership in the polyhedron, "
               "each corresponding initialization facet and the update facet is preserved in both "
               "directions. The two-facet description applies on this slice [TP4:2541–2543,2554–2559]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L],
  BijOn (uniformLift L) (poly 1) {q ∈ poly L | ∀ i j : Fin L, q.2.2 i = q.2.2 j} ∧
  ∀ q : Coord 1, (uniformLift L q ∈ poly L ↔ q ∈ poly 1) ∧
    (∀ i : Fin L, uniformLift L q ∈ initFacet i ↔ q ∈ initFacet (0 : Fin 1)) ∧
    (uniformLift L q ∈ updateFacet L ↔ q ∈ updateFacet 1)
""",
)

TP4_UNIFORM_EXPOSED_EDGE = Claim(
    name="tp4_uniform_exposed_edge",
    used_by=_NO_RULE,
    statement=("For every positive hidden depth L, the common face of the readout update facet and all "
               "hidden-indexed readout initialization facets is the exposed segment joining the distinct "
               "μP and NTP quotient coordinates [TP4:2513,2550–2553]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L],
  IsExposed ℝ (poly L) (segment ℝ (coords (muP L)) (coords (ntp L))) ∧
  uniformEdge L = segment ℝ (coords (muP L)) (coords (ntp L)) ∧
  coords (muP L) ≠ coords (ntp L)
""",
)

TP4_MUP_NTP_VERTICES = Claim(
    name="tp4_mup_ntp_vertices",
    used_by=_NO_RULE,
    statement=("At every positive hidden depth L, the μP and NTP quotient coordinates are both extreme "
               "points of the pseudostable polyhedron [TP4:2513]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L],
  coords (muP L) ∈ (poly L).extremePoints ℝ ∧ coords (ntp L) ∈ (poly L).extremePoints ℝ
""",
)

TP4_CERTIFIED_MUP = Claim(
    name="tp4_certified_mup",
    used_by=_CERTIFICATE,
    statement=("Decoding the certified width LP solution for the two-hidden-layer SGD MLP at shared "
               "c = 0 gives the TP4 μP tuple for its input, interior and readout matrices "
               "[TP4:334,1009–1013]."),
    terms=(),
    lean_identity="readAbc solution 0 = muP 2",
)

TP4_CERTIFIED_OPTIMUM = Claim(
    name="tp4_certified_optimum",
    used_by=_CERTIFICATE,
    statement=("The two-hidden-layer SGD MLP solution lexicographically maximizes the certificate's objectives "
               "over its feasible union with its pins. The algebraic gradient decoder agrees for all three "
               "matrices with the generated backward and parameter rules at the solution. Its c = 0 "
               "matrix exponents pass the TP4 pseudostability and maximality tests [TP4:1005–1013]."),
    terms=(),
    lean_identity="""
LexMaxS u0 u0.lp.pins u0.lp.order solution ∧ GradientAgreement solution ∧ (readAbc solution 0).FullyMaximal
""",
)

TP4_CERTIFIED_GAUGES_VS_TP4 = Claim(
    name="tp4_certified_gauges_vs_tp4",
    used_by=_CERTIFICATE,
    statement=("All nonnegative combinations of the two certified gauge directions from the SGD MLP optimum "
               "remain feasible in the LP union. For any common learning-rate exponent c, the resulting matrix "
               "exponents pass TP4's initialization stability test exactly at s = t = 0 [MP:60–63]."),
    terms=(),
    lean_identity="""
∀ (s t : ℝ) (hs : 0 ≤ s) (ht : 0 ≤ t),
  FeasibleS u0 (u0.orbit [s, t]) ∧
  ∀ c : ℝ, (readAbc (u0.orbit [s, t]) c).InitStable ↔ s = 0 ∧ t = 0
""",
)

TP4_FEASIBLE_WITHOUT_MAX_INIT = Claim(
    name="tp4_feasible_without_max_init",
    used_by=_CERTIFICATE,
    statement=("The certified two-hidden-layer SGD MLP admits a point feasible for the selected LP rows and "
               "their feasible union where the matrix decoder agrees with the executed parameter-gradient rules. "
               "The c = 0 exponents pass pseudostability and all three maximal update tests while the readout "
               "initialization test is slack [TP4:1005–1007]. The witness lowers the readout initialization "
               "and its forward bound by δ = 1."),
    terms=(),
    lean_identity="""
∃ x, Feasible lp0.rows x ∧ FeasibleS u0 x ∧ GradientAgreement x ∧
  (readAbc x 0).Pseudostable ∧ (∀ j, (readAbc x 0).MaxUpdated j) ∧ ¬ (readAbc x 0).ReadoutMaxInit
""",
)

TP4_STABILITY_IFF = Claim(
    name="tp4_stability_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ": the network is stable (defn:stability with almost-sure starred bounds) iff its "
               "abc-parametrization is pseudostable and a_{L+1}+b_{L+1} > 1/2. TP4 Thm 3.3 "
               "[TP4:685–702, MP:56–75] also admits a_{L+1}+b_{L+1} = 1/2 (§9a-20)."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [NeZero d],
  ∀ᶠ φ in paperActivations, Stable (model p d φ) ↔ p.Pseudostable ∧ 1 / 2 < p.initCost (Fin.last _)
""",
)

TP4_STABLE_OF_CONDITIONS = Claim(
    name="tp4_stable_of_conditions",
    used_by=_NO_RULE,
    statement=("For every differentiable activation that is not identically zero and whose value and "
               "derivative are pseudo-Lipschitz, a pseudostable network with a_{L+1}+b_{L+1} > 1/2 is "
               "stable on independently drawn widths (prop:pseudostable=>stable [MP:606–611])."),
    terms=(),
    lean_identity="""
∀ {k d : ℕ} [NeZero d] (N : Network k d), Smooth N.act → (∃ x, N.act x ≠ 0) →
  N.param.Pseudostable → 1 / 2 < N.param.initCost (Fin.last _) → Stable N
""",
)

TP4_UNIFORM_STABILITY_IFF = Claim(
    name="tp4_uniform_stability_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ": for 0 ≤ t ≤ 1/2 the uniform parametrization UP_t is stable iff t < 1/2, so "
               "its NTP endpoint t = 1/2 is unstable (§9a-20)."),
    terms=(),
    lean_identity="""
∀ (k d : ℕ) [NeZero d] {t : ℝ}, t ∈ Set.Icc (0 : ℝ) (1 / 2) →
  ∀ᶠ φ in paperActivations, Stable (model (uniform (k + 1) t) d φ) ↔ t < 1 / 2
""",
)

TP4_NTP_BOUNDARY_KERNEL = Claim(
    name="tp4_ntp_boundary_kernel",
    used_by=_NO_RULE,
    statement=(_PAPER + ": NTP is not stable, yet it is in the kernel regime with a positive kernel "
               "[MP:384–409, 725–736] (§9a-20)."),
    terms=(),
    lean_identity="""
∀ (k d : ℕ) [NeZero d], ∀ᶠ φ in paperActivations,
  ¬ Stable (model (ntp (k + 1)) d φ) ∧ KernelRegime (model (ntp (k + 1)) d φ)
""",
)

TP4_NONTRIVIALITY_IFF = Claim(
    name="tp4_nontriviality_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ": a stable network is nontrivial iff a_{L+1}+b_{L+1}+r = 1 or 2a_{L+1}+c = 1 "
               "(TP4 Thm 3.4, thm:nontriviality [TP4:711–713, MP:84–87])."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [NeZero d],
  ∀ᶠ φ in paperActivations, Stable (model p d φ) →
    (Analytic.Nontrivial (model p d φ) ↔ p.ReadoutTight)
""",
)

TP4_FEATURE_LEARNING_IFF = Claim(
    name="tp4_feature_learning_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ": a stable nontrivial network moves its last-layer features, and separately its "
               "last-layer feature kernel, iff r = 0 (TP4 Thm 3.6, thm:featurelearningMain [TP4:720–732])."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [NeZero d],
  ∀ᶠ φ in paperActivations, Stable (model p d φ) → Analytic.Nontrivial (model p d φ) →
    (Moves (model p d φ) .post .displacement (Fin.last k) ↔ p.r = 0) ∧
    (Moves (model p d φ) .post .kernel (Fin.last k) ↔ p.r = 0)
""",
)

TP4_KERNEL_REGIME_IFF = Claim(
    name="tp4_kernel_regime_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ": a stable nontrivial network is in the kernel regime iff r > 0 "
               "(TP4 Thm 3.8, thm:kernelregimeMain [TP4:745–747])."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [NeZero d],
  ∀ᶠ φ in paperActivations, Stable (model p d φ) → Analytic.Nontrivial (model p d φ) →
    (KernelRegime (model p d φ) ↔ 0 < p.r)
""",
)

TP4_DYNAMICAL_DICHOTOMY = Claim(
    name="tp4_dynamical_dichotomy",
    used_by=_NO_RULE,
    statement=(_PAPER + ": a stable nontrivial network either moves its last-layer features or is in the "
               "kernel regime, and not both (TP4 Cor 3.9, cor:dichotomyMain [TP4:766–768, MP:183–185])."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [NeZero d],
  ∀ᶠ φ in paperActivations, Stable (model p d φ) → Analytic.Nontrivial (model p d φ) →
    (Moves (model p d φ) .post .displacement (Fin.last k) ∨ KernelRegime (model p d φ)) ∧
    ¬ (Moves (model p d φ) .post .displacement (Fin.last k) ∧ KernelRegime (model p d φ))
""",
)

TP4_CLASSIFICATION = Claim(
    name="tp4_classification",
    used_by=_NO_RULE,
    statement=(_PAPER + ", every stable nontrivial network satisfies thm:main (1)–(5) [MP:146–178]. For each "
               "of pre- and post-activations and each of displacement and kernel, some layer moves iff the "
               "last layer moves iff r = 0, and every layer is fixed iff the last layer is fixed iff r > 0. "
               "Movement in one layer implies movement of every kind in every later layer, and the network "
               "is in the kernel regime iff r > 0. If r = 0 the initial logits tend to 0 and every logit has "
               "an almost-sure limit. If r > 0, a_{L+1}+b_{L+1}+r > 1 and 2a_{L+1}+c = 1, the logits follow "
               "kernel dynamics with the last-layer feature covariance (the NNGP limit)."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [NeZero d],
  ∀ᶠ φ in paperActivations, Stable (model p d φ) → Analytic.Nontrivial (model p d φ) →
    LayerClassification (model p d φ) ∧ (KernelRegime (model p d φ) ↔ 0 < p.r) ∧
    (p.r = 0 → (∀ ξ, AtLimit (initialLogit (model p d φ) ξ) 0) ∧
      ∀ u t ξ, ∃ a, AtLimit (logits (model p d φ) u t ξ) a) ∧
    (0 < p.r → 1 < p.initCost (Fin.last _) + p.r → p.stepCost (Fin.last _) = 1 →
      KernelDynamics (model p d φ) (featureCov φ (k + 1)))
""",
)

TP4_MAXIMAL_HIDDEN_IFF = Claim(
    name="tp4_maximal_hidden_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ": in a stable network, hidden matrix W^l is updated maximally (its update applied "
               "to the current layer input is Θ(1) for some routine, step and input) iff r_l = 0 "
               "(TP4 Prop 5.3, prop:maximalupdate [TP4:983–991])."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (l : Layer k),
  ∀ᶠ φ in paperActivations, Stable (model p d φ) →
    (Maximal (model p d φ) (.hidden l) ↔ p.layerR l = 0)
""",
)

TP4_MAXIMAL_READOUT_IFF = Claim(
    name="tp4_maximal_readout_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ": in a stable network the readout is updated maximally iff 2a_{L+1}+c = 1 and "
               "initialized maximally iff a_{L+1}+b_{L+1}+r = 1 (TP4 Prop 5.5, prop:lastlayermaximal "
               "[TP4:1001–1007])."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [NeZero d],
  ∀ᶠ φ in paperActivations, Stable (model p d φ) →
    (Maximal (model p d φ) .readout ↔ p.stepCost (Fin.last _) = 1) ∧
    (Maximal (model p d φ) .initialReadout ↔ p.initCost (Fin.last _) + p.r = 1)
""",
)

TP4_MAXIMAL_MUP_ORBIT = Claim(
    name="tp4_maximal_mup_orbit",
    used_by=_NO_RULE,
    statement=(_PAPER + ": a stable network updates every matrix maximally and initializes the readout "
               "maximally iff its parametrization is a shared SGD shift of μP (TP4 Thm 5.6 on the executed "
               "network, thm:MUPvertex [TP4:1010–1013], modulo §9a-17)."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [NeZero d],
  ∀ᶠ φ in paperActivations, Stable (model p d φ) →
    (((∀ l, Maximal (model p d φ) (.hidden l)) ∧ Maximal (model p d φ) .readout ∧
      Maximal (model p d φ) .initialReadout) ↔ SameOrbit (muP (k + 1)) p)
""",
)

TP4_STANDARD_PARAMETRIZATION = Claim(
    name="tp4_standard_parametrization",
    used_by=_NO_RULE,
    statement=(_PAPER + ", standard parametrization with shared learning-rate exponent c: finite limiting "
               "second moments of every logit for every routine force c ≥ 1; for routines whose loss "
               "derivatives grow polynomially they hold iff c ≥ 1; and for c ≥ 1 the network is in the "
               "kernel regime and moves no layer's features (TP4 Thm 4.1 [TP4:829–831, 895–898])."),
    terms=(),
    lean_identity="""
∀ (k d : ℕ) [NeZero d] (c : ℝ), ∀ᶠ φ in paperActivations,
  ((∀ u t ξ, FiniteSecondLimit (logits (model (standard (k + 1) c) d φ) u t ξ)) → 1 ≤ c) ∧
  ((∀ u, PolySlope u → ∀ t ξ, FiniteSecondLimit (logits (model (standard (k + 1) c) d φ) u t ξ)) ↔
    1 ≤ c) ∧
  (1 ≤ c → KernelRegime (model (standard (k + 1) c) d φ) ∧
    ∀ l, ¬ Moves (model (standard (k + 1) c) d φ) .post .displacement l)
""",
)

TP4_ENGINE_STEP = Claim(
    name="tp4_engine_step",
    used_by=_NO_RULE,
    statement=("At every positive width, each abc SGD step of the analytic trajectory equals the engine's "
               "shipStep on the flattened parameters, with σ exponents −(a_j+b_j) and μ exponents "
               "g_j − (2a_j+c), for any gradient exponents g [MP:355–361]."),
    terms=(),
    lean_identity="""
∀ {k d n : ℕ} (p : AbcParam (k + 1)) (φ : ℝ → ℝ), Differentiable ℝ φ →
  ∀ (u : Routine d) (t : ℕ) (w : Weights k d n), 0 < n → ∀ g : Fin (k + 2) → ℝ,
    parameters (w.step φ p u t) = parameters w +
      (engineSetup φ u t).shipStep g (engineExponents p g) (parameters w)
""",
)

TP4_CERTIFIED_MATRIX_TRAJECTORY = Claim(
    name="tp4_certified_matrix_trajectory",
    used_by=_CERTIFICATE,
    statement=("For any shared c, the certified two-hidden-layer SGD MLP solution decodes to engine "
               "exponents equal to its σ and μ columns, and its abc trajectory equals μP's on every draw, "
               "routine and step [TP4:1009–1013]."),
    terms=(),
    lean_identity="""
∀ {d n : ℕ} (c : ℝ) (φ : ℝ → ℝ) (u : Routine d) (z : Draw 1 d n) (t : ℕ),
  (∀ j, engineExponents (readAbc solution c) (grad solution) (j, .sigma) = sigma solution j ∧
    engineExponents (readAbc solution c) (grad solution) (j, .mu) = mu solution j) ∧
  trajectory (readAbc solution c) φ u z t = trajectory (muP 2) φ u z t
""",
)

TP4_TRAJECTORY_MUP = Claim(
    name="tp4_trajectory_mup",
    used_by=_NO_RULE,
    statement=("At one hidden layer and positive width n, for a routine with a fixed input and loss, the "
               "μP abc trajectory has the input matrix and n^{-1} times the readout of Training.traj with "
               "rate ηn, and the same logits on every input [TP4:1035–1043]."),
    terms=(),
    lean_identity="""
∀ {d n : ℕ} (φ : ℝ → ℝ) (u : Routine d) (ξ : Input d) (loss : ℝ → ℝ),
  (∀ t, u.sample t = ξ) → (∀ t, u.loss t = loss) → 0 < n → ∀ (z : Draw 0 d n) (t : ℕ),
    (trajectory (muP 1) φ u z t).input = (Programs.Training.traj φ (deriv φ) (deriv loss) u.η ξ z.1 t).1 ∧
    (trajectory (muP 1) φ u z t).readout =
      (fun i => (1 / n : ℝ) * (Programs.Training.traj φ (deriv φ) (deriv loss) u.η ξ z.1 t).2 i) ∧
    ∀ ζ, (trajectory (muP 1) φ u z t).f φ ζ =
      Programs.Training.out φ (1 / n) (Programs.Training.traj φ (deriv φ) (deriv loss) u.η ξ z.1 t).1
        (Programs.Training.traj φ (deriv φ) (deriv loss) u.η ξ z.1 t).2 ζ
""",
)

CLAIMS = (
    TP4_MUP_CHARACTERIZATION, TP4_MUP_LITERAL_COUNTEREXAMPLE, TP4_NTP_CHARACTERIZATION,
    TP4_UNIFORM_CHARACTERIZATION, TP4_STANDARD_POSITIVE_RATE, TP4_STANDARD_ONE_LAYER_TABLE,
    TP4_SINGLE_LAYER_SHIFT_COUNTEREXAMPLE,
    TP4_QUOTIENT_CHART, TP4_UPDATE_FACET_SPAN, TP4_INIT_FACET_SPAN, TP4_NONTRIVIAL_FACETS,
    TP4_TWO_LAYER_INIT_BOUNDARY_COUNTEREXAMPLE, TP4_UNIFORM_SLICE, TP4_UNIFORM_EXPOSED_EDGE,
    TP4_MUP_NTP_VERTICES, TP4_CERTIFIED_MUP, TP4_CERTIFIED_OPTIMUM,
    TP4_CERTIFIED_GAUGES_VS_TP4, TP4_FEASIBLE_WITHOUT_MAX_INIT,
    TP4_STABILITY_IFF, TP4_STABLE_OF_CONDITIONS, TP4_UNIFORM_STABILITY_IFF, TP4_NTP_BOUNDARY_KERNEL,
    TP4_NONTRIVIALITY_IFF, TP4_FEATURE_LEARNING_IFF, TP4_KERNEL_REGIME_IFF, TP4_DYNAMICAL_DICHOTOMY,
    TP4_CLASSIFICATION, TP4_MAXIMAL_HIDDEN_IFF, TP4_MAXIMAL_READOUT_IFF, TP4_MAXIMAL_MUP_ORBIT,
    TP4_STANDARD_PARAMETRIZATION, TP4_ENGINE_STEP, TP4_CERTIFIED_MATRIX_TRAJECTORY, TP4_TRAJECTORY_MUP,
)

__all__ = claim_exports(globals())
