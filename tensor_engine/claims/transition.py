"""Non-expansive affine state updates. Zero-based steps: write s enters state s+1."""
from ..assumptions import Stated
from .core import Bounds, Claim, F, claim_exports

AREA = "Transition"
LEAN_IMPORTS = ("Mathlib.Analysis.InnerProductSpace.Basic", "Mathlib.Analysis.SpecialFunctions.Pow.Real")
LEAN_OPENS = ("Finset",)
EXTRA_THEOREMS = ()

CROSS_TERM = Stated("transition cross term", "At each step the expected inner product of the propagated old state "
                    "with the write is nonpositive.")
TIED_DIRECTION = Stated("tied write direction", "After decay, the write is β k vᵀ with the unit direction and "
                        "strength of the erasure, 0 ≤ β ≤ 1.")
_SPACE = "∀ {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]"
_RUN = """ (T : ℕ) (A : ℕ → E →ₗ[ℝ] E) (U S : ℕ → E) (r : ℕ → ℝ),
  S 0 = 0 → (∀ j < T, S (j+1) = A j (S j) + U j) →"""
_RADIUS = """
  (∀ j < T, 0 ≤ r j) → (∀ j < T, ∀ x, ‖A j x‖ ≤ r j * ‖x‖) →"""
_USE = "defn.scan.certified_memory (upper powers only)"

TRANSITION_PROPAGATION = Claim(
    name="transition_propagation", bounds=Bounds.UPPER, used_by=_USE,
    statement=("From zero state, each write contributes at most its norm times the product of the later radii. "
               "A read pays its squared gain and the entry-count ratio. Finite changes propagate with the new "
               "radii and old state in the forcing; adjoints propagate with the same radii in reverse."),
    terms=((("write", F(1)), ("length", F(1))),), counts=("length",),
    lean_scaling="""
∀ (N ω τ U L : ℝ), 1 ≤ N → 0 ≤ L → U ≤ N^ω → L ≤ N^τ →
  U * L ≤ N^({c0_write} * ω + {c0_length} * τ)
""",
    lean_identity=_SPACE + _RUN + _RADIUS + """
  ‖S T‖ ≤ ∑ s ∈ range T, (∏ j ∈ Ico (s+1) T, r j) * ‖U s‖
""",
    facts=dict(
        read=_SPACE + """ {F : Type} [NormedAddCommGroup F] [NormedSpace ℝ F] (B : E →ₗ[ℝ] F) (x : E) (b m n : ℝ),
  0 < m → 0 < n → (∀ y, ‖B y‖ ≤ b * ‖y‖) → ‖B x‖^2 / n ≤ m / n * b^2 * (‖x‖^2 / m)
""",
        change=_SPACE + _RUN + """
  ∀ (A' : ℕ → E →ₗ[ℝ] E) (U' S' : ℕ → E) (h : ℕ → ℝ),
  S' 0 = 0 → (∀ j < T, S' (j+1) = A' j (S' j) + U' j) →
  (∀ j < T, 0 ≤ r j) → (∀ j < T, ∀ x, ‖A' j x‖ ≤ r j * ‖x‖) →
  (∀ j < T, ∀ x, ‖A' j x - A j x‖ ≤ h j * ‖x‖) →
  ‖S' T - S T‖ ≤ ∑ s ∈ range T, (∏ j ∈ Ico (s+1) T, r j) * (h s * ‖S s‖ + ‖U' s - U s‖)
""",
        sensitivity="""
∀ (T : ℕ) (ρ u v h : ℝ) (x δ : ℕ → ℝ),
  0 ≤ ρ → ρ ≤ 1 → 0 ≤ u → 0 ≤ v → 0 ≤ h → x 0 = 0 → δ 0 = 0 →
  (∀ j < T, x (j+1) ≤ ρ * x j + u) →
  (∀ j < T, δ (j+1) ≤ ρ * δ j + h * x j + v) →
  let L := if ρ = 1 then (T : ℝ) else min (T : ℝ) (1 / (1-ρ))
  δ T ≤ v * L + h * u * min ((T : ℝ) * (T-1) / 2) (L^2)
""",
        backward=_SPACE + """ (T : ℕ) (A AT : ℕ → E →ₗ[ℝ] E) (G Z : ℕ → E) (r : ℕ → ℝ),""" + _RADIUS + """
  (∀ j < T, ∀ x y, inner ℝ (A j x) y = inner ℝ x (AT j y)) →
  Z T = G T → (∀ j < T, Z j = G j + AT j (Z (j+1))) →
  ∀ t ≤ T, ‖Z t‖ ≤ ∑ s ∈ Icc t T, (∏ j ∈ Ico t s, r j) * ‖G s‖
"""),
)

TRANSITION_ENERGY = Claim(
    name="transition_energy", bounds=Bounds.UPPER, used_by=_USE,
    statement=("On a finite law, a deterministic radius and a nonpositive expected cross term at each step "
               "bound expected state energy by the sum of write energies weighted by squared radius products. "
               "The scalar iteration also applies to general laws given the moment step."),
    terms=(), rests=(CROSS_TERM,),
    lean_identity=_SPACE + """ {Ω : Type} [Fintype Ω] (μ : Ω → ℝ) (T : ℕ)
  (A : ℕ → Ω → E →ₗ[ℝ] E) (U S : ℕ → Ω → E) (r : ℕ → ℝ),
  (∀ w, 0 ≤ μ w) → (∀ w, S 0 w = 0) → (∀ j < T, ∀ w, S (j+1) w = A j w (S j w) + U j w) →
  (∀ j < T, ∀ w x, ‖A j w x‖ ≤ r j * ‖x‖) →
  ∀ (hp_transition_cross_term : ∀ j < T, (∑ w, μ w * inner ℝ (A j w (S j w)) (U j w)) ≤ 0),
  ∑ w, μ w * ‖S T w‖^2 ≤ ∑ s ∈ range T, (∏ j ∈ Ico (s+1) T, r j)^2 * ∑ w, μ w * ‖U s w‖^2
""",
    facts=dict(scalar="""
∀ (T : ℕ) (e q r : ℕ → ℝ), e 0 = 0 → (∀ j < T, e (j+1) ≤ r j ^ 2 * e j + q j) →
  e T ≤ ∑ s ∈ range T, (∏ j ∈ Ico (s+1) T, r j)^2 * q s
"""),
)

TIED_WRITE = Claim(
    name="tied_write", bounds=Bounds.UPPER, used_by="the transition erasure proof (zero write); unit-key refinement only under its own premises",
    statement=("For a unit key and the same direction and gate in the write as in the erase, completing the "
               "square gives the exact energy identity per column. Summing after decay gives the deterministic "
               "Frobenius bound with cost β/(2−β) times the squared value norm."),
    terms=(), rests=(TIED_DIRECTION,),
    lean_identity=_SPACE + """ (x k : E) (β v : ℝ), ‖k‖ = 1 → 0 ≤ β → β ≤ 1 →
  ‖x - (β * inner ℝ k x) • k + (β * v) • k‖^2 =
    ‖x‖^2 + β / (2-β) * v^2 - β * (2-β) * (inner ℝ k x - (1-β) / (2-β) * v)^2
""",
    facts=dict(step=_SPACE + """ (x k : E) (β v : ℝ),
  ‖x - (β * inner ℝ k x) • k + (β * v) • k‖^2 =
    ‖x‖^2 + 2 * β * (v - inner ℝ k x) * inner ℝ k x + (β * (v - inner ℝ k x))^2 * ‖k‖^2
""",
        bound=_SPACE + """ {ι : Type} [Fintype ι] (T : ℕ) (S X : ℕ → ι → E)
  (k : ℕ → E) (v : ℕ → ι → ℝ) (β r : ℕ → ℝ),
  (∀ i, S 0 i = 0) → (∀ j < T, ‖k j‖ = 1) → (∀ j < T, 0 ≤ β j ∧ β j ≤ 1) →
  (∀ j < T, (∑ i, ‖X j i‖^2) ≤ r j ^ 2 * ∑ i, ‖S j i‖^2) →
  ∀ (hp_tied_write_direction : ∀ j < T, ∀ i, S (j+1) i =
    X j i - (β j * inner ℝ (k j) (X j i)) • k j + (β j * v j i) • k j),
  ∑ i, ‖S T i‖^2 ≤ ∑ s ∈ range T, (∏ j ∈ Ico (s+1) T, r j)^2 * (β s / (2-β s) * ∑ i, v s i ^ 2)
"""),
)

TRANSITION_MEMORY = Claim(
    name="transition_memory", bounds=Bounds.UPPER, used_by=_USE,
    statement=("Upper MS powers only. Given a write MS cap W of power ω, the coherent norm recursion gives "
               "W L², the incoherent energy recursion W L. Identity or erasure alone: L=T, power τ. Decay "
               "with or without erasure: L=min(T,1/(1−ρ)), power min(τ,η). No survival or alignment inferred."),
    terms=((("write", F(1)), ("length", F(2))), (("write", F(1)), ("length", F(1)))),
    counts=("length",), terms_kind="alternatives",
    lean_identity="""
∀ (T : ℕ) (ρ u m : ℝ), 0 ≤ ρ → ρ ≤ 1 → 0 ≤ u → 0 < m →
  let L := if ρ = 1 then (T : ℝ) else min (T : ℝ) (1 / (1-ρ))
  (∀ a : ℕ → ℝ, a 0 = 0 → (∀ j < T, 0 ≤ a (j+1) ∧ a (j+1) ≤ ρ * a j + u) →
    a T ^ 2 / m ≤ u^2 / m * L^2) ∧
  (∀ e : ℕ → ℝ, e 0 = 0 → (∀ j < T, e (j+1) ≤ ρ^2 * e j + u^2) → e T / m ≤ u^2 / m * L)
""",
    lean_scaling="""
∀ (N ω τ η W T H : ℝ), 1 ≤ N → 0 ≤ T → 0 ≤ H → W ≤ N^ω → T ≤ N^τ → H ≤ N^η →
  W * T^2 ≤ N^({c0_write} * ω + {c0_length} * τ) ∧ W * T ≤ N^({c1_write} * ω + {c1_length} * τ) ∧
  W * (min T H)^2 ≤ N^({c0_write} * ω + {c0_length} * min τ η) ∧
  W * min T H ≤ N^({c1_write} * ω + {c1_length} * min τ η)
""",
)

CLAIMS = (TRANSITION_PROPAGATION, TRANSITION_ENERGY, TIED_WRITE, TRANSITION_MEMORY)
__all__ = claim_exports(globals())
