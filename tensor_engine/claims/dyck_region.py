"""Combinatorics of the Dyck region on the refocusing trees of `Proofs/BorelFeedback/VarDim/Refocusing.lean`.

Lean: statements generated into `formal/TensorEngine/Generated/DyckRegion.lean`; proofs in
`formal/TensorEngine/Proofs/DyckRegion.lean` from `Proofs/DyckRegion/`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "DyckRegion"
LEAN_IMPORTS: tuple[str, ...] = (
    "TensorEngine.Proofs.DyckRegion.PrimitiveBlock",
    "TensorEngine.Proofs.DyckRegion.Eliminate",
)
LEAN_OPENS: tuple[str, ...] = ("TensorEngine.BorelFeedback.VarDim", "TensorEngine.Programs", "TensorEngine.VardimReal",
                               "TensorEngine.VardimReal.Forward", "Finset")
EXTRA_THEOREMS: tuple[str, ...] = ()

DYCK_REFOCUSING_PATH_SUM = Claim(
    name="dyck_refocusing_path_sum",
    used_by="No rule reads it: the tree identity behind the Dyck-region tracking induction",
    statement=(
        "On the engine's refocusing trees, for any earlier opposite use t of a return k: the closing "
        "ratio of k times the sum over the reads v of k of the path weights S_t(v) is the sum of the monomials of "
        "all refocusing trees for (k, t), at every width profile. S_t(v) sums, over chains of (return, partner) "
        "pairs linked through reads of the partners, the product of the tree sums, plus 1 at v = t. On simple "
        "usages the partner is the first use; this form allows arbitrary reuse."),
    terms=(),
    lean_identity="""
∀ {C : Type} {M L : ℕ} (U : Usage C M L) {t k : ℕ}, U.Opp t k → ∀ n : PosProfile C,
  U.edgeRatio k n * ∑ v ∈ U.reads k, U.pathWeight n t v = ∑ T : Refocusing U k t, T.monomial U n
""",
)

DYCK_PRIMITIVE_BLOCK = Claim(
    name="dyck_primitive_block",
    used_by="No rule reads it: the block-to-tree map under the chain converses (`vardim_stein_*_converse`)",
    statement=(
        "For arbitrary reuse. A primitive balanced block [a, b] of a read path v (a matched to b "
        "by opposite uses, its interior a concatenation of primitive blocks) is a refocusing tree for (v_b, v_a) "
        "whose closing instructions are the right ends of its matched pairs, so its monomial is their product."),
    terms=(),
    lean_identity="""
∀ {C : Type} {M L : ℕ} {U : Usage C M L} {v : ℕ → ℕ} {a b : ℕ} {zs : List ℕ},
  (∀ j, a ≤ j → j < b → v j ∈ U.reads (v (j + 1))) → U.Balanced v a b zs → U.Opp (v a) (v b) →
  ∃ T : Refocusing U (v b) (v a), T.right.Perm ((zs ++ [b]).map v) ∧
    ∀ n : PosProfile C, T.monomial U n = (((zs ++ [b]).map v).map fun j => U.edgeRatio j n).prod
""",
)

DYCK_STRUCTURAL_PIVOT = Claim(
    name="dyck_structural_pivot",
    used_by="No rule reads it: removing structural zero pivots under the reuse tracking (`dyck_reuse_region`)",
    statement=(
        "A pivot u over earlier same-matrix, same-orientation uses B whose reads u contains. The "
        "eliminated usage keeps u with a zero gate, no reads and no readers, and every read of u becomes the reads of "
        "B. Every refocusing tree of the eliminated usage maps to one of the original with the same monomial (a "
        "block-mate `Sim` u standing in for u), so the original's Dyck region lies in the eliminated one's. If u's "
        "gate is the combination sum c_a gate_a of B's gates, then at every width, convention and matrix draw the "
        "original's G-var u is sum c_a g^a, and the eliminated run equals it in every other G-var and is zero at u. "
        "If the gates depend only on the reads, so do the eliminated gates."),
    terms=(),
    lean_identity="""
∀ {C : Type} {M : ℕ} [Fintype C] [DecidableEq C] [Nonempty C] (U : Usage C M 0) (u : ℕ) (B : Finset ℕ)
    (c : ℕ → ℝ) (h : U.Pivot u B),
  (∀ {k r : ℕ} (T' : Refocusing (U.eliminate u B c h) k r), ∃ r₀, h.Sim r r₀ ∧
    ∃ T : Refocusing U k r₀, ∀ n, T.monomial U n = T'.monomial (U.eliminate u B c h) n) ∧
  ((∀ (r : BorelFeedback.Row u) (t : BorelFeedback.Row 0), U.skeleton.gate u r t =
      ∑ a ∈ B, c a * U.skeleton.gate a (fun j : Fin a => eg r j.val) t) →
    ∀ (v : Convention) (n : PosProfile C) (W : Draw M n) (i : Fin (Width n)),
      (∀ {k : ℕ} (hu : u < k), U.skeleton.run v n k W i ⟨u, hu⟩ =
        ∑ a ∈ B, c a * eg (U.skeleton.run v n k W i) a) ∧
      ∀ (k : ℕ) (j : Fin k), (U.eliminate u B c h).skeleton.run v n k W i j =
        if j.val = u then 0 else U.skeleton.run v n k W i j) ∧
  ((∀ (j : ℕ) (x y : BorelFeedback.Row j) (t : BorelFeedback.Row 0),
      (∀ i : Fin j, i.val ∈ U.reads j → x i = y i) → U.skeleton.gate j x t = U.skeleton.gate j y t) →
    ∀ (j : ℕ) (x y : BorelFeedback.Row j) (t : BorelFeedback.Row 0),
      (∀ i : Fin j, i.val ∈ (U.eliminate u B c h).reads j → x i = y i) →
      (U.eliminate u B c h).skeleton.gate j x t = (U.eliminate u B c h).skeleton.gate j y t)
""",
)

CLAIMS = (DYCK_REFOCUSING_PATH_SUM, DYCK_PRIMITIVE_BLOCK, DYCK_STRUCTURAL_PIVOT)

__all__ = claim_exports(globals())
