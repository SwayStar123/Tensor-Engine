"""TP4 exponent classification and the MLP+SGD certificate's decoded exponents; its rule-model tie is in
`tp4_class_cert.py`."""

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
CERTIFICATE = "Solver.MlpSgd (width LP certificate for derive_for(mlp(), SGD))"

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
∀ {L : ℕ} [hL : NeZero L],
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
∀ {L : ℕ} [hL : NeZero L],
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
∀ {L : ℕ} [hL : NeZero L],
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

CLAIMS = (
    TP4_MUP_CHARACTERIZATION, TP4_MUP_LITERAL_COUNTEREXAMPLE, TP4_NTP_CHARACTERIZATION,
    TP4_UNIFORM_CHARACTERIZATION, TP4_STANDARD_POSITIVE_RATE, TP4_STANDARD_ONE_LAYER_TABLE,
    TP4_SINGLE_LAYER_SHIFT_COUNTEREXAMPLE, TP4_STORED_WEIGHT_SHIFT,
    TP4_QUOTIENT_CHART, TP4_STABLE_POLYHEDRON, TP4_NONTRIVIAL_FACETS_UNBOUNDED, TP4_UPDATE_FACET_SPAN,
    TP4_INIT_FACET_SPAN, TP4_NONTRIVIAL_FACETS,
    TP4_TWO_LAYER_INIT_BOUNDARY_COUNTEREXAMPLE, TP4_UNIFORM_SLICE, TP4_UNIFORM_EXPOSED_EDGE,
    TP4_MUP_NTP_VERTICES, TP4_CERTIFIED_MUP, TP4_CERTIFIED_GAUGES_VS_TP4,
)

__all__ = claim_exports(globals())
