"""TP4 exponent classification, its analytic layer on the executed SGD MLP, and the MLP+SGD certificate's decoded
exponents; its rule-model tie is in `tp4_class_cert.py`."""

from .core import Bounds, Claim, claim_exports

AREA = "TP4Class"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.TP4Class.Analytic.Classification",
    "TensorEngine.Proofs.TP4Class.Analytic.Maximal",
    "TensorEngine.Proofs.TP4Class.Analytic.Standard",
    "TensorEngine.Proofs.TP4Class.Analytic.ShippedSGD",
    "TensorEngine.Proofs.TP4Class.Geometry",
)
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
CERTIFICATE = "Proofs/TP4Class/MlpSgdSolve (width LP certificate for derive_for(mlp(), SGD), claims.tp4_fixture)"
_PAPER = ("For the bias-free MLP with L = k+1 hidden layers and input dimension d ≥ 1, trained by the "
          "executed SGD step on independently drawn widths, for φ = tanh and for σ-gelu at every "
          "sufficiently small σ > 0 (the threshold may depend on the parametrization, depth, input "
          "dimension and other parameters fixed before the activation)")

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
∀ {L : ℕ} [hd_hidden_depth : NeZero L] (p : AbcParam L), p.FullyMaximal ↔ SameOrbit (muP L) p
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
∀ {L : ℕ} [hd_hidden_depth : NeZero L],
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
∀ {L : ℕ} [hd_hidden_depth : NeZero L] (p : AbcParam L),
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
∀ {L : ℕ} [hd_hidden_depth : NeZero L] (p : AbcParam L) (t : ℝ),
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
∀ {L : ℕ} [hd_hidden_depth : NeZero L] {c : ℝ} (h : (standard L c).Pseudostable),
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

TP4_STORED_WEIGHT_SHIFT = Claim(
    name="tp4_stored_weight_shift",
    used_by=_NO_RULE,
    statement=("For the scalar-input, one-hidden-layer MLP with stored weights initialized from fixed draws at "
               "n^-b and updated by one SGD step at rate n^-c, a shared SGD shift of the abc-parametrization "
               "leaves the stored-weight step's logit unchanged for every width, activation, loss derivative, "
               "base rate, draw and pair of inputs. This is the executed form of the shared shift "
               "of stmt:SGDsymmetry [TP4:664]."),
    terms=(),
    lean_identity="""
∀ {n : ℕ} (p : AbcParam 1) (θ : ℝ) (φ φ' dloss : ℝ → ℝ) (η : ℝ) (E : Fin n → Fin 2 → ℝ) (ξ ξ' : Fin 1 → ℝ),
  storedWeightStep (p.shift θ) φ φ' dloss η E ξ ξ' = storedWeightStep p φ φ' dloss η E ξ ξ'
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
∀ {L : ℕ} [hd_hidden_depth : NeZero L],
  (∀ p q : AbcParam L, p.Pseudostable → q.Pseudostable → (coords p = coords q ↔ SameOrbit p q)) ∧
  (∀ x ∈ poly L, ∃ p : AbcParam L, p.Pseudostable ∧ coords p = x)
""",
)

TP4_STABLE_POLYHEDRON = Claim(
    name="tp4_stable_polyhedron",
    used_by=_NO_RULE,
    statement=("For every positive hidden depth L, the quotient polyhedron poly L is unbounded [TP4:2506–2508]. "
               "Convexity and full affine span are implicit in TP4's \"polyhedron\" and \"facets\" [TP4:2502–2503,2510] "
               "(TP4 states neither); full span makes the faces of tp4_update_facet_span and tp4_init_facet_span "
               "facets."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hd_hidden_depth : NeZero L],
  Convex ℝ (poly L) ∧ affineSpan ℝ (poly L) = ⊤ ∧ ¬ Bornology.IsBounded (poly L)
""",
)

TP4_NONTRIVIAL_FACETS_UNBOUNDED = Claim(
    name="tp4_nontrivial_facets_unbounded",
    used_by=_NO_RULE,
    statement=("For every positive hidden depth L, the readout update facet and each hidden-indexed readout "
               "initialization facet of poly L are unbounded. A corollary not stated in TP4, which says only "
               "that its two nontrivial facets are unbounded \"for the same reason\" as the polyhedron "
               "[TP4:2506–2508,2510–2511]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hd_hidden_depth : NeZero L],
  ¬ Bornology.IsBounded (updateFacet L) ∧ ∀ i : Fin L, ¬ Bornology.IsBounded (initFacet i)
""",
)

TP4_UPDATE_FACET_SPAN = Claim(
    name="tp4_update_facet_span",
    used_by=_NO_RULE,
    statement=("For every positive hidden depth L, the readout update face of poly L is exposed and spans "
               "the hyperplane y = 1 [TP4:711–713,2510]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hd_hidden_depth : NeZero L],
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
∀ {L : ℕ} [hd_hidden_depth : NeZero L] (i : Fin L),
  IsExposed ℝ (poly L) (initFacet i) ∧
  (affineSpan ℝ (initFacet i) : Set (Coord L)) = {q | 2 * q.1 + q.2.2 i = 1} ∧
  initFacet i ≠ updateFacet L ∧ ∀ (j : Fin L) (hd_distinct_indices : j ≠ i), initFacet i ≠ initFacet j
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
∀ {L : ℕ} [hd_hidden_depth : NeZero L] {p : AbcParam L} (h : p.Pseudostable),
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
∀ {L : ℕ} [hd_hidden_depth : NeZero L],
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
∀ {L : ℕ} [hd_hidden_depth : NeZero L],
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
∀ {L : ℕ} [hd_hidden_depth : NeZero L],
  coords (muP L) ∈ (poly L).extremePoints ℝ ∧ coords (ntp L) ∈ (poly L).extremePoints ℝ
""",
)

TP4_CERTIFIED_MUP = Claim(
    name="tp4_certified_mup",
    used_by=CERTIFICATE,
    statement=("Decoding the certified width LP solution for the two-hidden-layer SGD MLP at shared "
               "c = 0 gives the TP4 μP tuple for its input, interior and readout matrices "
               "[TP4:334,1009–1013]."),
    terms=(),
    lean_identity="readAbc solution 0 = muP 2",
)

TP4_CERTIFIED_GAUGES_VS_TP4 = Claim(
    name="tp4_certified_gauges_vs_tp4",
    used_by=CERTIFICATE,
    statement=("All nonnegative combinations of the two certified gauge directions from the SGD MLP optimum "
               "remain feasible in the LP union. At common learning-rate exponent c = 0, the resulting matrix "
               "exponents pass TP4's initialization stability test exactly at s = t = 0 [MP:60–63]."),
    terms=(),
    lean_identity="""
∀ (s t : ℝ) (hs : 0 ≤ s) (ht : 0 ≤ t),
  FeasibleS u0 (u0.orbit [s, t]) ∧ ((readAbc (u0.orbit [s, t]) 0).InitStable ↔ s = 0 ∧ t = 0)
""",
)

TP4_STABLE_OF_CONDITIONS = Claim(
    name="tp4_stable_of_conditions",
    used_by=_NO_RULE,
    statement=("For every differentiable nonzero activation whose value and derivative are pseudo-Lipschitz, "
               "the printed pseudostability inequalities suffice for stability. Each starred constant is a "
               "nondecreasing function of the width-n initial logits on a finite input panel. This includes "
               "readout cost 1/2 [MP:32–46, 56–75, 384–409, 606–611]."),
    terms=(),
    lean_identity="""
∀ {k d : ℕ} [hr_at_least_one_term : NeZero d] (N : Network k d), Smooth N.act → (∃ x, N.act x ≠ 0) →
  N.param.Pseudostable → Stable N
""",
)

TP4_STABILITY_IFF = Claim(
    name="tp4_stability_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ", the network is stable iff it is pseudostable, including a_out+b_out = 1/2 (TP4 "
               "Thm 3.3). Each starred constant is a nondecreasing function of the width-n initial logits on a "
               "finite input panel [TP4:685–702, MP:20–22, 32–75, 384–409]."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d],
  ∀ᶠ φ in paperActivations, Stable (model p d φ) ↔ p.Pseudostable
""",
)

TP4_UNIFORM_STABLE = Claim(
    name="tp4_uniform_stable",
    used_by=_NO_RULE,
    statement=(_PAPER + ", all uniform parametrizations UP_t with 0 ≤ t ≤ 1/2 are stable, including the NTP "
               "endpoint with its Gaussian initial logits [TP4:685–702, 2532–2537]."),
    terms=(),
    lean_identity="""
∀ (k d : ℕ) [hr_at_least_one_term : NeZero d] {t : ℝ}, t ∈ Set.Icc (0 : ℝ) (1 / 2) →
  ∀ᶠ φ in paperActivations, Stable (model (uniform (k + 1) t) d φ)
""",
)

TP4_NTP_KERNEL = Claim(
    name="tp4_ntp_kernel",
    used_by=_NO_RULE,
    statement=(_PAPER + ", NTP is stable and has a Gaussian initial law with positive variance at input one. "
               "Every finite logit panel converges in distribution to the recursion from that law "
               "with its positive semidefinite tangent kernel, whose diagonal at input one is positive "
               "[TP4:745–747, MP:384–409, 725–736]."),
    terms=(),
    lean_identity="""
∀ (k d : ℕ) [hr_at_least_one_term : NeZero d], ∀ᶠ φ in paperActivations, let N := model (ntp (k + 1)) d φ
  Stable N ∧ PositiveKernel (tangentKernel N) ∧ 0 < tangentKernel N 1 1 ∧
  ∃ (law : ProbabilityMeasure (Input d → ℝ)) (q : NNReal), q ≠ 0 ∧
    (law : Measure (Input d → ℝ)).map (fun g => g 1) = ProbabilityTheory.gaussianReal 0 q ∧
    GaussianInitialization N law ∧ PanelDynamics N (tangentKernel N) law
""",
)

TP4_POSITIVE_R_KERNEL = Claim(
    name="tp4_positive_r_kernel",
    used_by=_NO_RULE,
    statement=("For any smooth activation and pseudostable exponents with r > 0, finite logit panels converge "
               "in distribution to descent with the positive semidefinite tangent kernel. One-step residuals "
               "vanish in probability, including at critical initialization [MP:133–141, 725–765]."),
    terms=(),
    lean_identity="""
∀ {k d : ℕ} (N : Network k d), Smooth N.act → N.param.Pseudostable → 0 < N.param.r →
  PositiveKernel (tangentKernel N) ∧ KernelDynamics N (tangentKernel N) ∧ KernelResidual N (tangentKernel N)
""",
)

TP4_GRAM_CHANGE_VANISHES = Claim(
    name="tp4_gram_change_vanishes",
    used_by=_NO_RULE,
    statement=("For any smooth activation and pseudostable exponents with r > 0, every fixed-time change of a "
               "feature or pre-feature Gram entry tends to zero in probability, including at a_out+b_out = 1/2. "
               "This is the no-feature-kernel-evolution direction of TP4 Thm 3.6 [MP:114–128, 612–618]."),
    terms=(),
    lean_identity="""
∀ {k d : ℕ} (N : Network k d), Smooth N.act → N.param.Pseudostable → 0 < N.param.r →
  ∀ kind l u t ξ ζ, Programs.CvP (drawLaw k d) (gramChange N kind u t l ξ ζ) 0
""",
)

TP4_TRIVIAL_OF_STRICT_FACETS = Claim(
    name="tp4_trivial_of_strict_facets",
    used_by=_NO_RULE,
    statement=("For any smooth activation and pseudostable exponents with both readout inequalities slack, "
               "every fixed-time change in the logit tends to zero in probability. With strict readout "
               "initialization this convergence holds almost surely [MP:598–604]."),
    terms=(),
    lean_identity="""
∀ {k d : ℕ} (N : Network k d), Smooth N.act → N.param.Pseudostable →
  ¬ N.param.ReadoutTight →
  (∀ u t ξ, Programs.CvP (drawLaw k d) (fun n z => logits N u t ξ n z - initialLogit N ξ n z) 0) ∧
  (1 / 2 < N.param.initCost (Fin.last _) → Trivial N)
""",
)

TP4_FIXES_OF_PREFIX_POS = Claim(
    name="tp4_fixes_of_prefix_pos",
    used_by=_NO_RULE,
    statement=("For any smooth activation with pseudostable exponents and strict readout initialization, a positive "
               "minimum rate through layer l gives almost-sure vanishing of its pre- and post-activation mean-square "
               "changes and empirical Gram changes [MP:612–618]."),
    terms=(),
    lean_identity="""
∀ {k d : ℕ} (N : Network k d), Smooth N.act → N.param.Pseudostable →
  1 / 2 < N.param.initCost (Fin.last _) → ∀ l : Layer k, 0 < prefixRate N.param l →
    ∀ kind o, Fixes N kind o l
""",
)

TP4_ACTION_UPPER = Claim(
    name="tp4_action_upper",
    used_by=_NO_RULE,
    bounds=Bounds.UPPER,
    statement=("For any smooth activation with pseudostable exponents and strict readout initialization, each local "
               "weight action is eventually bounded almost surely by a constant times n to the negative of its "
               "action rate [TP4:983–991, 1001–1007]."),
    terms=(),
    lean_identity="""
∀ {k d : ℕ} (N : Network k d), Smooth N.act → N.param.Pseudostable →
  1 / 2 < N.param.initCost (Fin.last _) → ∀ (a : Action k) (u : Routine d) (t : ℕ) (ξ : Input d),
    Upper (Action.stat N u t ξ a) (Action.rate N.param a)
""",
)

TP4_DETERMINISTIC_OF_ZERO_R = Claim(
    name="tp4_deterministic_of_zero_r",
    used_by=_NO_RULE,
    statement=("For any smooth activation with pseudostable exponents and r = 0, initial logits tend almost surely "
               "to zero. For every routine, time and input the trained logit has a deterministic almost-sure limit "
               "[MP:172–175]."),
    terms=(),
    lean_identity="""
∀ {k d : ℕ} (N : Network k d), Smooth N.act → N.param.Pseudostable → N.param.r = 0 →
  (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧ ∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a
""",
)

TP4_NONTRIVIAL_OF_READOUT_TIGHT = Claim(
    name="tp4_nontrivial_of_readout_tight",
    used_by=_NO_RULE,
    statement=(_PAPER + ", a tight readout inequality implies nontrivial logit dynamics throughout the pseudostable "
               "region [MP:84–87, 766–772, 1079–1085]."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d], p.Pseudostable → p.ReadoutTight →
  ∀ᶠ φ in paperActivations, Analytic.Nontrivial (model p d φ)
""",
)

TP4_MAXIMAL_OF_RATE_ZERO = Claim(
    name="tp4_maximal_of_rate_zero",
    used_by=_NO_RULE,
    statement=(_PAPER + ", a zero action rate anywhere in the pseudostable region supplies a routine, positive time and "
               "input at which the local weight action has order one almost surely [TP4:983–991, 1001–1007]."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d], p.Pseudostable →
  ∀ a : Action k, Action.rate p a = 0 → ∀ᶠ φ in paperActivations, Maximal (model p d φ) a
""",
)

TP4_NONTRIVIALITY_IFF = Claim(
    name="tp4_nontriviality_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ", on the full pseudostable region, some fixed-time logit change fails to vanish "
               "in probability iff a_out+b_out+r = 1 or 2a_out+c = 1. With strict readout scaling the "
               "same criterion characterizes almost-sure nontriviality [TP4:711–713, MP:80–87]."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d], p.Pseudostable →
  ∀ᶠ φ in paperActivations, let N := model p d φ
    (¬ TrivialInProbability N ↔ p.ReadoutTight) ∧
    (1 / 2 < p.initCost (Fin.last _) → (Analytic.Nontrivial N ↔ p.ReadoutTight))
""",
)

TP4_MOVES_OF_ZERO_PREFIX = Claim(
    name="tp4_moves_of_zero_prefix",
    used_by=_NO_RULE,
    statement=(_PAPER + ", a zero minimum rate through a layer gives a routine with a positive lower "
               "bound for its displacement or feature Gram change, for pre- and post-activations. "
               "The witness satisfies both the starred (panel-envelope) and the width-uniform lower bounds [MP:89–128, 1086–1104]."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d], p.Pseudostable →
  ∀ l : Layer k, prefixRate p l = 0 → ∀ᶠ φ in paperActivations, ∀ kind o,
    UniformMoves (model p d φ) kind o l ∧ Moves (model p d φ) kind o l
""",
)

TP4_FEATURE_LEARNING_IFF = Claim(
    name="tp4_feature_learning_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ", on the full pseudostable region, some last-layer feature displacement is Ω_*(1) iff r = 0: "
               "its positive lower bound stays away from zero while the width-n initial logits on a finite panel "
               "stay bounded. The same equivalence holds for the last-layer feature Gram change (TP4 Thm 3.6) "
               "[TP4:720–732, MP:89–128]."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d], p.Pseudostable →
  ∀ᶠ φ in paperActivations,
    (Moves (model p d φ) .post .displacement (Fin.last k) ↔ p.r = 0) ∧
    (Moves (model p d φ) .post .kernel (Fin.last k) ↔ p.r = 0)
""",
)

TP4_KERNEL_REGIME_IFF = Claim(
    name="tp4_kernel_regime_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ", a nontrivial pseudostable network is in the finite-panel kernel regime iff r > 0, including "
               "on the Gaussian face. The panels converge in distribution and the tangent-kernel residuals "
               "vanish in probability. KernelRegime alone admits the zero kernel, so the almost-sure "
               "nontriviality hypothesis carries the content. At a_out+b_out = 1/2 only in-probability triviality "
               "of slack readout facets is proved, so whether almost-sure nontriviality forces a tight facet "
               "there is open [TP4:745–747, MP:133–141, 725–765]."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d], p.Pseudostable →
  ∀ᶠ φ in paperActivations, Analytic.Nontrivial (model p d φ) →
    (KernelRegime (model p d φ) ↔ 0 < p.r)
""",
)

TP4_DYNAMICAL_DICHOTOMY = Claim(
    name="tp4_dynamical_dichotomy",
    used_by=_NO_RULE,
    statement=(_PAPER + ", on the full nontrivial pseudostable region, exactly one of two properties holds. Some "
               "last-layer feature displacement is Ω_*(1), or the logit panels follow a kernel recursion in "
               "distribution [TP4:766–768, MP:183–185]."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d], p.Pseudostable →
  ∀ᶠ φ in paperActivations, Analytic.Nontrivial (model p d φ) →
    (Moves (model p d φ) .post .displacement (Fin.last k) ∨ KernelRegime (model p d φ)) ∧
    ¬ (Moves (model p d φ) .post .displacement (Fin.last k) ∧ KernelRegime (model p d φ))
""",
)

TP4_CLASSIFICATION = Claim(
    name="tp4_classification",
    used_by=_NO_RULE,
    statement=(_PAPER + ", on the full nontrivial pseudostable region a layer has a width-uniform positive "
               "movement witness exactly when its prefix rate is zero, for both pre- and post-activations "
               "and for displacement and Gram changes. On the strict readout face, positive prefix rate "
               "also gives almost-sure fixing. Kernel dynamics hold iff r > 0. At r = 0 the initial logits "
               "vanish and fixed-time logits have deterministic limits. If r > 0, a_out+b_out+r > 1 "
               "and 2a_out+c = 1, the recursion uses the last-layer feature covariance [MP:146–178]."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d],
  p.Pseudostable → ∀ᶠ φ in paperActivations, Analytic.Nontrivial (model p d φ) →
    (∀ l kind o, UniformMoves (model p d φ) kind o l ↔ prefixRate p l = 0) ∧
    (1 / 2 < p.initCost (Fin.last _) → UniformLayerClassification (model p d φ)) ∧
    (KernelRegime (model p d φ) ↔ 0 < p.r) ∧
    (p.r = 0 → (∀ ξ, AtLimit (initialLogit (model p d φ) ξ) 0) ∧
      ∀ u t ξ, ∃ a, AtLimit (logits (model p d φ) u t ξ) a) ∧
    (0 < p.r → 1 < p.initCost (Fin.last _) + p.r → p.stepCost (Fin.last _) = 1 →
      KernelDynamics (model p d φ) (featureCov φ (k + 1)))
""",
)

TP4_MAXIMAL_HIDDEN_IFF = Claim(
    name="tp4_maximal_hidden_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ", in a pseudostable network, hidden matrix W^l is updated maximally (its update applied "
               "to the current layer input is Θ(1) for some routine, step and input) iff r_l = 0 "
               "(TP4 Prop 5.3, prop:maximalupdate [TP4:983–991])."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d], p.Pseudostable → ∀ l : Layer k,
  ∀ᶠ φ in paperActivations,
    (Maximal (model p d φ) (.hidden l) ↔ p.layerR l = 0)
""",
)

TP4_MAXIMAL_READOUT_IFF = Claim(
    name="tp4_maximal_readout_iff",
    used_by=_NO_RULE,
    statement=(_PAPER + ", in a pseudostable network the readout is updated maximally iff 2a_{L+1}+c = 1 and "
               "initialized maximally iff a_{L+1}+b_{L+1}+r = 1 (TP4 Prop 5.5, prop:lastlayermaximal "
               "[TP4:1001–1007])."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d], p.Pseudostable →
  ∀ᶠ φ in paperActivations,
    (Maximal (model p d φ) .readout ↔ p.stepCost (Fin.last _) = 1) ∧
    (Maximal (model p d φ) .initialReadout ↔ p.initCost (Fin.last _) + p.r = 1)
""",
)

TP4_MAXIMAL_MUP_ORBIT = Claim(
    name="tp4_maximal_mup_orbit",
    used_by=_NO_RULE,
    statement=(_PAPER + ", a pseudostable network updates every matrix maximally and initializes the readout "
               "maximally iff its parametrization is a shared SGD shift of μP (TP4 Thm 5.6 on the executed "
               "network, thm:MUPvertex [TP4:1010–1013], modulo §9a-17)."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (p : AbcParam (k + 1)) (d : ℕ) [hr_at_least_one_term : NeZero d], p.Pseudostable →
  ∀ᶠ φ in paperActivations,
    (((∀ l, Maximal (model p d φ) (.hidden l)) ∧ Maximal (model p d φ) .readout ∧
      Maximal (model p d φ) .initialReadout) ↔ SameOrbit (muP (k + 1)) p)
""",
)

TP4_DETERMINISTIC_POSITIVE_R_EXAMPLE = Claim(
    name="tp4_deterministic_positive_r_example",
    used_by=_NO_RULE,
    statement=("The one-hidden-layer tanh MLP with input dimension one, a = b = (0, 1/2) and c = 0 "
               "has r > 0, zero limiting initial logits and deterministic limiting logits at every fixed "
               "input and time. A unit-rate one-step probe at input one has a nonzero limiting logit, "
               "witnessing the converse failure in thm:main (4) [MP:146–178]."),
    terms=(),
    lean_identity="""
let p : AbcParam 1 := ⟨Fin.lastCases (motive := fun _ => ℝ) (1/2) (fun _ => 0),
  Fin.lastCases (motive := fun _ => ℝ) (1/2) (fun _ => 0), 0⟩
let N := model p 1 Real.tanh
0 < p.r ∧ p.ReadoutMaxUpdate ∧ 1 < p.initCost (Fin.last 1) + p.r ∧
  Stable N ∧ Analytic.Nontrivial N ∧ KernelDynamics N (featureCov Real.tanh 1) ∧
  (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧ (∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a) ∧
  ∃ a, a ≠ 0 ∧ AtLimit (logits N (probe (1 : Input 1) 1) 1 1) a
""",
)

TP4_STANDARD_PARAMETRIZATION = Claim(
    name="tp4_standard_parametrization",
    used_by=_NO_RULE,
    statement=(_PAPER + ", finite limiting logit second moments in SP for every C¹ routine force c ≥ 1. "
               "For polynomially bounded loss derivatives the condition is also sufficient. For c ≥ 1 the network is stable, "
               "hidden RMS displacements vanish in probability and finite logit panels converge in "
               "distribution under the tangent-kernel recursion. The kernel has positive diagonal at "
               "input one when c = 1 and is zero when c > 1 [TP4:829–831, 895–898]."),
    terms=(),
    lean_identity="""
∀ (k d : ℕ) [hr_at_least_one_term : NeZero d] (c : ℝ), ∀ᶠ φ in paperActivations, let N := model (standard (k + 1) c) d φ
  ((∀ u t ξ, FiniteSecondLimit (logits N u t ξ)) → 1 ≤ c) ∧
  ((∀ u, PolySlope u → ∀ t ξ, FiniteSecondLimit (logits N u t ξ)) ↔ 1 ≤ c) ∧
  (1 ≤ c → Stable N ∧ PositiveKernel (tangentKernel N) ∧ KernelDynamics N (tangentKernel N) ∧
    (c = 1 → 0 < tangentKernel N 1 1) ∧ (1 < c → tangentKernel N = 0) ∧
    ∀ (kind : Feature) (u : Routine d) t l ξ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => drawLaw k d n {z | ε ≤ Soundness.rms (change N kind u t l ξ z)})
        Filter.atTop (nhds 0))
""",
)

TP4_ENGINE_STEP = Claim(
    name="tp4_engine_step",
    used_by=_NO_RULE,
    statement=("At every positive width, each bias-free abc SGD step with differentiable activation equals "
               "the engine's shipStep on the flattened matrices. The gradient exponent g_j cancels between "
               "the update exponent g_j − (2a_j+c) and the gradient normalization [MP:355–361]."),
    terms=(),
    lean_identity="""
∀ {k d n : ℕ} (p : AbcParam (k + 1)) (φ : ℝ → ℝ), Differentiable ℝ φ →
  ∀ (u : Routine d) (t : ℕ) (w : Weights k d n), ∀ (hr_at_least_one_term : 0 < n), ∀ g : Fin (k + 2) → ℝ,
    parameters (w.step φ p u t) = parameters w +
      (engineSetup φ u t).shipStep g (engineExponents p g) (parameters w)
""",
)

TP4_CERTIFIED_MATRIX_TRAJECTORY = Claim(
    name="tp4_certified_matrix_trajectory",
    used_by=CERTIFICATE,
    statement=("For the bias-free matrices only, the shipped initializer and iterated SGD shipStep at the "
               "two-hidden-layer certificate's σ, μ and gradient exponents give the μP parameters at each "
               "step. The equality holds for every positive width, draw, routine and differentiable "
               "activation [TP4:275–286, 956–965]. The draw fed to the initializer has the engine's "
               "initialization law. The certificate also has trained bias coordinates."),
    terms=(),
    lean_identity="""
∀ {d n : ℕ}, MeasurePreserving (engineDraw (k := 1) (d := d) (n := n)) (drawLaw 1 d n) (Soundness.law 2 d n) ∧
  ∀ (φ : ℝ → ℝ), Differentiable ℝ φ → ∀ (u : Routine d) (z : Draw 1 d n), ∀ (hr_at_least_one_term : 0 < n),
    ∀ t : ℕ, engineTrajectory φ u (grad solution) certifiedMatrixExponents z t =
      parameters (trajectory (muP 2) φ u z t)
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
  (∀ t, u.sample t = ξ) → (∀ t, u.loss t = loss) → ∀ (hr_at_least_one_term : 0 < n), ∀ (z : Draw 0 d n) (t : ℕ),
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
    TP4_SINGLE_LAYER_SHIFT_COUNTEREXAMPLE, TP4_STORED_WEIGHT_SHIFT,
    TP4_QUOTIENT_CHART, TP4_STABLE_POLYHEDRON, TP4_NONTRIVIAL_FACETS_UNBOUNDED, TP4_UPDATE_FACET_SPAN,
    TP4_INIT_FACET_SPAN, TP4_NONTRIVIAL_FACETS,
    TP4_TWO_LAYER_INIT_BOUNDARY_COUNTEREXAMPLE, TP4_UNIFORM_SLICE, TP4_UNIFORM_EXPOSED_EDGE,
    TP4_MUP_NTP_VERTICES, TP4_CERTIFIED_MUP,
    TP4_CERTIFIED_GAUGES_VS_TP4,
    TP4_STABLE_OF_CONDITIONS, TP4_STABILITY_IFF, TP4_UNIFORM_STABLE, TP4_NTP_KERNEL,
    TP4_POSITIVE_R_KERNEL, TP4_GRAM_CHANGE_VANISHES, TP4_TRIVIAL_OF_STRICT_FACETS, TP4_FIXES_OF_PREFIX_POS, TP4_ACTION_UPPER,
    TP4_DETERMINISTIC_OF_ZERO_R, TP4_NONTRIVIAL_OF_READOUT_TIGHT, TP4_MAXIMAL_OF_RATE_ZERO,
    TP4_NONTRIVIALITY_IFF, TP4_MOVES_OF_ZERO_PREFIX, TP4_FEATURE_LEARNING_IFF, TP4_KERNEL_REGIME_IFF,
    TP4_DYNAMICAL_DICHOTOMY,
    TP4_CLASSIFICATION, TP4_MAXIMAL_HIDDEN_IFF, TP4_MAXIMAL_READOUT_IFF, TP4_MAXIMAL_MUP_ORBIT,
    TP4_DETERMINISTIC_POSITIVE_R_EXAMPLE, TP4_STANDARD_PARAMETRIZATION, TP4_ENGINE_STEP,
    TP4_CERTIFIED_MATRIX_TRAJECTORY, TP4_TRAJECTORY_MUP,
)

__all__ = claim_exports(globals())
