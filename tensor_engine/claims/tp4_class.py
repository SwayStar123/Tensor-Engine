"""TP4 exponent classification and the shipped MLP+SGD solver certificate."""

from .core import Claim, claim_exports

AREA = "TP4Class"
LEAN_MODULES = (
    "TensorEngine.Proofs.TP4Class.Geometry",
    "TensorEngine.Proofs.TP4Class.MlpSgd",
)
LEAN_IMPORTS = LEAN_MODULES
LEAN_OPENS = (
    "TensorEngine.TP4Class",
    "TensorEngine.TP4Class.AbcParam",
    "TensorEngine.TP4Class.MlpSgd",
    "TensorEngine.Solver",
    "TensorEngine.Solver.MlpSgd (lp0 u0)",
    "Set",
    "MeasureTheory",
)
EXTRA_THEOREMS = ()

_NO_RULE = "No rule consumes this claim"
_CERTIFICATE = "Solver.MlpSgd (width LP certificate for derive_for(mlp(), SGD))"

TP4_MUP_CHARACTERIZATION = Claim(
    name="tp4_mup_characterization",
    used_by=_NO_RULE,
    statement=("For any positive hidden depth L, a real abc-parametrization is pseudostable, has r_i = 0 "
               "at every hidden matrix, and satisfies both readout equalities 2a_out+c = a_out+b_out+r = 1 "
               "iff it is a shared SGD shift of μP. The shift adds the same θ to each a, subtracts θ from "
               "each b (including the readout), and subtracts 2θ from c. This is the exponent form of "
               "TP4 Thm 5.6 (thm:MUPvertex, [TP4:1009–1013]), correcting literal uniqueness [TP4:1012]."),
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
               "test tight. This refutes literal tuple uniqueness in thm:MUPvertex [TP4:1012]."),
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

TP4_EXPONENT_DICHOTOMY = Claim(
    name="tp4_exponent_dichotomy",
    used_by=_NO_RULE,
    statement=("For any real abc-parametrization of positive hidden depth with r ≥ 0, either r = 0 and some "
               "hidden matrix has r_i = 0, or r > 0 and every hidden matrix has r_i > 0. This is the "
               "exponent split underlying TP4 Cor 3.9 [TP4:766–768, MP:49–53,183–185]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L] {p : AbcParam L} (h : p.BodyStable),
  (p.r = 0 ∧ ∃ i : Fin L, p.layerR i = 0) ∨
  (0 < p.r ∧ ∀ i : Fin L, 0 < p.layerR i)
""",
)

TP4_INIT_COST_OF_R_ZERO = Claim(
    name="tp4_init_cost_of_r_zero",
    used_by=_NO_RULE,
    statement=("At any positive hidden depth, the logit stability inequalities and r = 0 imply "
               "a_out+b_out ≥ 1. This is the arithmetic step of thm:main(4) [MP:146–178,1143–1156]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [hL : NeZero L] {p : AbcParam L} (h : p.LogitStable) (hr : p.r = 0),
  1 ≤ p.initCost (Fin.last L)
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
               "only the input matrix by θ = 1 while decreasing the shared c by 2. The original is fully "
               "maximal in the exponent tests and the shifted tuple violates logit stability. Under coupled "
               "Gaussian initialization, the logits at input 1 after one SGD step at input 1, base rate 1 "
               "and constant loss derivative 1 differ with positive probability. This refutes the "
               "single-layer reading of stmt:SGDsymmetry [TP4:658–666, §9a-1]."),
    terms=(),
    lean_identity="""
let p := muP 1
let q : AbcParam 1 := ⟨fun j => if j.val = 0 then p.a j + 1 else p.a j,
  fun j => if j.val = 0 then p.b j - 1 else p.b j, p.c - 2⟩
let f₁ := fun (z : AbcParam 1) (E : Fin 2 → Fin 2 → ℝ) =>
  scalarInputStep z Ops.tanhAct (Ops.tanhVjp 1) (fun _ => 1) 1 E (fun _ => 1) (fun _ => 1)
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

TP4_CERTIFIED_FULLY_MAXIMAL = Claim(
    name="tp4_certified_fully_maximal",
    used_by=_CERTIFICATE,
    statement=("For every real shared exponent c, the certified two-hidden-layer SGD MLP solution "
               "decodes to pseudostable matrix exponents with the update test tight for each of the "
               "three matrices and the readout initialization test tight [TP4:658–666,1005–1013]."),
    terms=(),
    lean_identity="∀ (c : ℝ), (readAbc solution c).FullyMaximal",
)

TP4_CERTIFIED_OPTIMUM = Claim(
    name="tp4_certified_optimum",
    used_by=_CERTIFICATE,
    statement=("The two-hidden-layer SGD MLP solution lexicographically maximizes the certificate's objectives "
               "over its feasible union with its pins. The algebraic gradient decoder agrees for all three "
               "matrices with the generated backward and parameter rules at the solution, and the c = 0 "
               "decoding is fully maximal. A real abc tuple of this depth passes the TP4 full maximality "
               "tests iff it equals the decoding of this solution for some real shared c "
               "[TP4:658–666,1005–1013]."),
    terms=(),
    lean_identity="""
LexMaxS u0 u0.lp.pins u0.lp.order solution ∧ GradientAgreement ∧
(readAbc solution 0).FullyMaximal ∧
∀ p : AbcParam 2, p.FullyMaximal ↔ ∃ c : ℝ, p = readAbc solution c
""",
)

TP4_CERTIFIED_GAUGES_VS_TP4 = Claim(
    name="tp4_certified_gauges_vs_tp4",
    used_by=_CERTIFICATE,
    statement=("For every real shared c and TP4 shift θ and all nonnegative coefficients s,t of the "
               "two certified LP gauge directions, the gauge point is feasible in the certificate's "
               "union. Its effective initialization exponents σ on all three matrices equal the negated "
               "initialization costs of the shifted solution decoding iff s = t = 0 "
               "(stmt:SGDsymmetry, [TP4:658–666])."),
    terms=(),
    lean_identity="""
∀ (c θ s t : ℝ) (hs : 0 ≤ s) (ht : 0 ≤ t),
  FeasibleS u0 (u0.orbit [s, t]) ∧
  ((fun j => -(((readAbc solution c).shift θ).initCost j)) = sigma (u0.orbit [s, t]) ↔
    s = 0 ∧ t = 0)
""",
)

TP4_FEASIBLE_WITHOUT_MAX_INIT = Claim(
    name="tp4_feasible_without_max_init",
    used_by=_CERTIFICATE,
    statement=("There is a real point feasible for the certified two-hidden-layer SGD MLP LP rows and "
               "for the certificate's feasible union whose c = 0 decoding is pseudostable and "
               "passes the maximal update test on all three matrices, with a slack readout "
               "initialization test (prop:lastlayermaximal, [TP4:1005–1007])."),
    terms=(),
    lean_identity="""
∃ x, Feasible lp0.rows x ∧ FeasibleS u0 x ∧
  (readAbc x 0).Pseudostable ∧ (∀ j, (readAbc x 0).MaxUpdated j) ∧ ¬ (readAbc x 0).ReadoutMaxInit
""",
)

CLAIMS = (
    TP4_MUP_CHARACTERIZATION, TP4_MUP_LITERAL_COUNTEREXAMPLE, TP4_NTP_CHARACTERIZATION,
    TP4_UNIFORM_CHARACTERIZATION, TP4_EXPONENT_DICHOTOMY, TP4_INIT_COST_OF_R_ZERO,
    TP4_STANDARD_POSITIVE_RATE, TP4_STANDARD_ONE_LAYER_TABLE, TP4_SINGLE_LAYER_SHIFT_COUNTEREXAMPLE,
    TP4_QUOTIENT_CHART, TP4_UPDATE_FACET_SPAN, TP4_INIT_FACET_SPAN, TP4_NONTRIVIAL_FACETS,
    TP4_TWO_LAYER_INIT_BOUNDARY_COUNTEREXAMPLE, TP4_UNIFORM_SLICE, TP4_UNIFORM_EXPOSED_EDGE,
    TP4_MUP_NTP_VERTICES, TP4_CERTIFIED_MUP, TP4_CERTIFIED_FULLY_MAXIMAL, TP4_CERTIFIED_OPTIMUM,
    TP4_CERTIFIED_GAUGES_VS_TP4, TP4_FEASIBLE_WITHOUT_MAX_INIT,
)

__all__ = claim_exports(globals())
