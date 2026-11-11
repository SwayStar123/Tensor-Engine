"""Path composition's soundness: when two reaches compose (the row's change has a second difference in them) and
which monomials a row's RMS² can hold. What is proved is the algebra behind the rule's affine-join test and the
clique-pair family; the link from a graph's `Primitive.affine` / `linear_inputs` to the abstract affine map,
`composes` on a graph (including its several-step and shared-parameter verdicts) and the Gram's sign are stated.

Lean: statements generated into `formal/TensorEngine/Generated/PathComposition.lean`; definitions and proofs in
`formal/TensorEngine/Proofs/PathComposition/*.lean` (collected in `Proofs/PathComposition.lean`)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "PathComposition"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.PathComposition.Defs", "Mathlib.Analysis.InnerProductSpace.Basic",
                                 "Mathlib.LinearAlgebra.AffineSpace.AffineMap")
LEAN_OPENS = ("TensorEngine.PathComposition",)

_MODULES = "{A B V W : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W]"

AFFINE_JOIN = Claim(
    name="affine_join_second_difference",
    used_by=("the affine-join rule of `composes` in `path_composition.py` (the algebra only: that a graph's ops "
             "meeting there are such affine maps, `Primitive.affine`, `linear_inputs`, is stated)"),
    statement=("A row Psi(G(a) + H(b)), Psi affine, G and H arbitrary in the two changes, has zero second difference: "
               "the two changes' effects add, whatever each does alone. Distinct slots of an affine op, or one "
               "slot of an op linear there, are such a join."),
    terms=(),
    lean_identity=f"""
∀ {_MODULES}
  (Ψ : V →ᵃ[ℝ] W) (G : A → V) (H : B → V) (a₀ : A) (b₀ : B) (a : A) (b : B),
  secondDiff (fun a b => Ψ (G a + H b)) a₀ b₀ a b = 0
""",
)

AFFINE_COMPOSE = Claim(
    name="affine_compose_second_difference",
    used_by="the affine-join rule of `composes` (algebra only): the join's change continues through further affine ops",
    statement=("An affine map applied to a row whose change has zero second difference leaves it zero: parallel "
               "reaches stay parallel through every affine op after their join (the guard looks only at the ops "
               "where the changes meet)."),
    terms=(),
    lean_identity=f"""
∀ {_MODULES}
  (Φ : V →ᵃ[ℝ] W) (F : A → B → V) (a₀ : A) (b₀ : B) (a : A) (b : B),
  secondDiff F a₀ b₀ a b = 0 → secondDiff (fun a b => Φ (F a b)) a₀ b₀ a b = 0
""",
)

GUARD_TIGHT = Claim(
    name="join_guard_tight",
    used_by=("the affine-join rule of `composes` (algebra only): the ops it does not allow where changes meet (a "
             "product of the two changes; a curved op after a sum, a norm or a square)"),
    statement=("The guard is tight on its three non-affine shapes: for changes a, b != 0 the product join a b has "
               "second difference a b, a square after a sum (a + b)^2 has 2 a b, and the normalisation (a + b) / "
               "||a + b|| of orthogonal nonzero changes in an inner product space has a nonzero one, all from the "
               "base 0."),
    terms=(),
    lean_identity="""
(∀ a b : ℝ, a ≠ 0 → b ≠ 0 → secondDiff (fun a b : ℝ => a * b) 0 0 a b ≠ 0) ∧
(∀ a b : ℝ, a ≠ 0 → b ≠ 0 → secondDiff (fun a b : ℝ => (a + b) ^ 2) 0 0 a b ≠ 0) ∧
(∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (a b : E),
  a ≠ 0 → b ≠ 0 → inner ℝ a b = 0 → secondDiff (fun a b : E => ‖a + b‖⁻¹ • (a + b)) 0 0 a b ≠ 0)
""",
)

PRODUCT_STEPS = Claim(
    name="product_steps_second_difference",
    used_by=("a corollary of the affine join, no longer behind any verdict of `composes`, which composes every pair at "
             "more than one step (`COUPLED_STEPS` is the witness why)"),
    statement=("Two reaches that evolve their own states by their own maps for T steps (x_(t+1) = f_t(x_t) with the "
               "map and the initial state depending on the first change a, y likewise on b), read by an affine row "
               "Psi(P(x_T) + Q(y_T)), have zero second difference for every T: parallel at one step stays parallel "
               "over steps if the states stay separate, which is its hypothesis (separation is not what `composes` "
               "assumes)."),
    terms=(),
    lean_identity=f"""
∀ {{X Y : Type*}} {_MODULES}
  (Ψ : V →ᵃ[ℝ] W) (P : X → V) (Q : Y → V) (x₀ : A → X) (y₀ : B → Y) (f : A → ℕ → X → X)
  (g : B → ℕ → Y → Y) (T : ℕ) (a₀ : A) (b₀ : B) (a : A) (b : B),
  secondDiff (fun a b => Ψ (P (run (f a) T (x₀ a)) + Q (run (g b) T (y₀ b)))) a₀ b₀ a b = 0
""",
)

COUPLED_STEPS = Claim(
    name="coupled_steps_second_difference",
    used_by=("the several-step rule of `composes` in `path_composition.py`: why separate reaches are not assumed "
             "parallel over steps"),
    statement=("A shared curved loss couples the reaches from the second step (a witness that separation fails): "
               "two scalars whose rates a, b scale the "
               "gradient x + y + 1 of the loss (x + y + 1)^2 / 2, read as the row x + y after T steps from 0, have "
               "zero second difference at T = 1 and 2 a b at T = 2 (nonzero for a, b != 0)."),
    terms=(),
    lean_identity="""
∀ a b : ℝ, secondDiff (coupledRow 1) 0 0 a b = 0 ∧ secondDiff (coupledRow 2) 0 0 a b = 2 * (a * b)
""",
)

FAMILY_CONTAINMENT = Claim(
    name="family_containment",
    used_by=("the clique-pair family behind `atoms` in `path_composition.py` and `mix_atoms` in "
             "experiments/release/coord.py: a row's RMS² lies in the nonnegative cone of its monomials (the "
             "twin-class enumeration and `mix_atoms`' kind quantisation are checked against brute force in "
             "tests/test_path_composition.py only)"),
    statement=("Paths i read the factor sets A_i (each a clique of the relation `composes`, `IsClique`) with a "
               "nonnegative Gram G (stated). The row's RMS² = sum_ij G_ij prod_(k in A_i) z_k prod_(k in A_j) z_k "
               "is a combination, with nonnegative coefficients, of the monomials prod z_k^e_k over e in the "
               "`atomFamily` (the exponent vectors of A + B for cliques A, B, enumerated from the relation), and "
               "every monomial with a nonzero coefficient is one of them."),
    terms=(),
    lean_identity="""
∀ (n K : ℕ) (A : Fin n → Finset (Fin K)) (G : Matrix (Fin n) (Fin n) ℝ) (C : Fin K → Fin K → Bool),
  (∀ i j, 0 ≤ G i j) → (∀ i, IsClique C (A i)) →
  ∃ c : (Fin K → ℕ) → ℝ, (∀ e, 0 ≤ c e) ∧ (∀ e, c e ≠ 0 → e ∈ atomFamily C) ∧
    ∀ z : Fin K → ℝ, pathRms2 A G z = ∑ e ∈ atomFamily C, c e * ∏ k, z k ^ e k
""",
)

ATOM_FAMILY = Claim(
    name="atom_family_enumeration",
    used_by=("the clique-pair family of `atoms` in `path_composition.py`: the set {A + B : A, B realizable} (the "
             "twin-class enumeration itself is checked in Python only)"),
    statement=("`atomFamily C`, computed from the relation by enumerating the cliques, is exactly the set of exponent "
               "vectors of A + B for cliques A, B of C (the family `mix_atoms` builds)."),
    terms=(),
    lean_identity="""
∀ (K : ℕ) (C : Fin K → Fin K → Bool) (e : Fin K → ℕ),
  e ∈ atomFamily C ↔ ∃ A B : Finset (Fin K), IsClique C A ∧ IsClique C B ∧ e = atomExp A B
""",
)

CLAIMS = (AFFINE_JOIN, AFFINE_COMPOSE, GUARD_TIGHT, PRODUCT_STEPS, COUPLED_STEPS, FAMILY_CONTAINMENT, ATOM_FAMILY)
EXTRA_THEOREMS: tuple[str, ...] = ("PathComposition.atomFamily_chain",)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
