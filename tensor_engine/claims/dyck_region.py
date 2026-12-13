"""P479's combinatorics of the Dyck region on the refocusing trees of `Proofs/BorelFeedback/VarDim/Refocusing.lean`.

Lean: statements generated into `formal/TensorEngine/Generated/DyckRegion.lean`; proofs in
`formal/TensorEngine/Proofs/DyckRegion.lean` from `Proofs/DyckRegion/`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "DyckRegion"
LEAN_IMPORTS: tuple[str, ...] = (
    "TensorEngine.Proofs.DyckRegion.PrimitiveBlock",
    "TensorEngine.Proofs.DyckRegion.EliminateRun",
)
LEAN_OPENS: tuple[str, ...] = ("TensorEngine.BorelFeedback.VarDim", "TensorEngine.Programs", "TensorEngine.VardimReal",
                               "TensorEngine.VardimReal.Forward", "Finset")
EXTRA_THEOREMS: tuple[str, ...] = ()

DYCK_REFOCUSING_PATH_SUM = Claim(
    name="dyck_refocusing_path_sum",
    used_by="No rule reads it: the tree identity of P479 Lemma 1 behind the Dyck-region tracking induction",
    statement=(
        "P479 Lemma 1 on the engine's refocusing trees. For a return k whose earlier opposite use is t, the closing "
        "ratio of k times the sum, over the reads v of k, of the path weights S_t(v) is the sum of the monomials of "
        "all refocusing trees for (k, t), at every width profile. S_t(v) is the sum over chains of returns "
        "s_1 < ... < s_L = v with t read by the partner of s_1 and each s_(l-1) read by the partner of s_l of the "
        "product of the tree sums of the s_l (plus 1 at v = t). Each instruction's partners are its earlier opposite "
        "uses; a simple usage (each matrix used once per orientation) has at most one, its first use "
        "(`Usage.Simple.opp_unique`), and the identity holds for arbitrary reuse."),
    terms=(),
    lean_identity="""
∀ {C : Type} {M : ℕ} (U : Usage C M) {t k : ℕ}, U.Opp t k → ∀ n : PosProfile C,
  U.edgeRatio k n * ∑ v ∈ U.reads k, U.pathWeight n t v = ∑ T : Refocusing U k t, T.monomial U n
""",
)

DYCK_PRIMITIVE_BLOCK = Claim(
    name="dyck_primitive_block",
    used_by="No rule reads it: P479's Lemma A15-fix, the block-to-tree map under Theorem 2's chain converse",
    statement=(
        "P479 Lemma A15-fix, valid for arbitrary reuse. On a read path v (each v_j read by v_(j+1)), a primitive "
        "balanced block [a, b] (a matched to b by opposite uses, its interior a concatenation of primitive blocks, "
        "listed by the right ends of its matched pairs) is a refocusing tree for (v_b, v_a) whose closing "
        "instructions are exactly the right ends of the matched pairs of the block, so its monomial is the product "
        "of their closing ratios."),
    terms=(),
    lean_identity="""
∀ {C : Type} {M : ℕ} {U : Usage C M} {v : ℕ → ℕ} {a b : ℕ} {zs : List ℕ},
  (∀ j, a ≤ j → j < b → v j ∈ U.reads (v (j + 1))) → U.Balanced v a b zs → U.Opp (v a) (v b) →
  ∃ T : Refocusing U (v b) (v a), T.right.Perm ((zs ++ [b]).map v) ∧
    ∀ n : PosProfile C, T.monomial U n = (((zs ++ [b]).map v).map fun j => U.edgeRatio j n).prod
""",
)

DYCK_STRUCTURAL_PIVOT = Claim(
    name="dyck_structural_pivot",
    used_by="No rule reads it: P479's Lemma Z, removing structural zero pivots under Theorem 1R",
    statement=(
        "P479 Lemma Z. A pivot u over earlier same-matrix, same-orientation uses B whose reads u contains. Deleting u "
        "and rewriting every read of u as reads of B gives a usage whose every refocusing tree is matched by a "
        "refocusing tree of the original, with the same monomial at every profile (a block-mate standing in for u); "
        "so the Dyck region of the original lies in that of the rewritten one. If u's gate is the combination "
        "sum c_a gate_a of the gates of B on the truncated row, the executed program of the rewritten usage equals the "
        "original's at every width, convention and matrix draw in every G-var but u, whose G-var is zero."),
    terms=(),
    lean_identity="""
∀ {C : Type} {M : ℕ} [Fintype C] [DecidableEq C] [Nonempty C] (U : Usage C M) (u : ℕ) (B : Finset ℕ)
    (c : ℕ → ℝ) (h : U.Pivot u B),
  (∀ {k r : ℕ} (T' : Refocusing (U.eliminate u B c h) k r), ∃ r₀, h.Sim r r₀ ∧
    ∃ T : Refocusing U k r₀, ∀ n, T.monomial U n = T'.monomial (U.eliminate u B c h) n) ∧
  (∀ (R : ℝ) (n : PosProfile C), (∀ {k r : ℕ} (T : Refocusing U k r), T.monomial U n ≤ R) →
    ∀ {k r : ℕ} (T' : Refocusing (U.eliminate u B c h) k r), T'.monomial (U.eliminate u B c h) n ≤ R) ∧
  ((∀ (r : BorelFeedback.Row u) (t : BorelFeedback.Row 0), U.skeleton.gate u r t =
      ∑ a ∈ B, c a * U.skeleton.gate a (fun j : Fin a => eg r j.val) t) →
    ∀ (v : Convention) (n : PosProfile C) (k : ℕ) (W : Draw M n) (i : Fin (Width n)) (j : Fin k),
      (U.eliminate u B c h).skeleton.run v n k W i j =
        if j.val = u then 0 else U.skeleton.run v n k W i j)
""",
)

CLAIMS = (DYCK_REFOCUSING_PATH_SUM, DYCK_PRIMITIVE_BLOCK, DYCK_STRUCTURAL_PIVOT)

__all__ = claim_exports(globals())
