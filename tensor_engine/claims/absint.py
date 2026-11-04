"""The abstract interpreter (task 70): the composition theorem over a graph and the per-kind obligations proved so far
(`obligations.py`).

Lean: statements in `formal/TensorEngine/Generated/AbsInt.lean` (each proved obligation reads `AbsInt.obl_<id>`,
generated into `AbsInt/Obligations.lean`); proofs in `formal/TensorEngine/Proofs/AbsInt.lean` from
`formal/TensorEngine/AbsInt/`. No rule computes from these claims."""
from __future__ import annotations

from .core import Claim, claim_exports
from .obligations import OBLIGATIONS, generated_files

AREA = "AbsInt"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.AbsInt.Obligations",)
LEAN_OPENS: tuple[str, ...] = ("TensorEngine.AbsInt", "TensorEngine.Rules", "MeasureTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

_USED_BY = ("verification of the engine's composed init derivation (`propagate` over `Rules/Gen.lean`'s rules, as "
            "`solve.evaluate` runs them): every tensor's executed expected mean square within its certificate")

ABSINT_OF_KINDS = Claim(
    name="absint_of_kinds",
    used_by=_USED_BY,
    statement=("Init soundness from per-kind obligations. Along a ray (A, r), r ≥ 0: for a graph whose certificate "
               "run (`certRun`, each node's generated rule and its constants) succeeds, executed by a net whose "
               "inputs hold their certificates and whose nodes compute their executed ops, with every node's kind "
               "locally sound under some precondition holding there (`KindSound`), every tensor's expected mean "
               "square lies within its certificate (or it is UNKNOWN), and when none is UNKNOWN the exponents are "
               "the engine's (`propagate`). Proof: induction over the graph (`absint_init_sound`)."),
    terms=(),
    lean_identity=("∀ {Ω : Type} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}, "
                   "(∀ a, 0 ≤ r a) → ∀ (μ : Measure Ω) (X : Net Ω) (nodes : List (Node Ω)) (env : List Cert) "
                   "(final : List (Except String Cert)), certRun env nodes = some final → "
                   "(∀ i (hi : i < env.length), Conc A r asm μ (X.dim i) (X.val i) env[i]) → "
                   "(∀ k (hk : k < nodes.length), X.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec) → "
                   "(∀ k (hk : k < nodes.length), ∃ pre, KindSound nodes[k].op.op.kind pre ∧ "
                   "pre A r nodes[k] μ (X.inputs nodes[k].op.inputs) (X.dim (env.length + k))) → "
                   "(∀ i (hi : i < final.length), ConcE A r asm μ (X.dim i) (X.val i) final[i]) ∧ "
                   "((∀ v ∈ final, ∃ c, v = .ok c) → ∃ es, propagate (env.map (·.exp)) (nodes.map Node.rule) = "
                   "some es ∧ List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) final es)"),
)

OBLIGATION_CLAIMS: tuple[Claim, ...] = tuple(
    Claim(name=f"obl_{o.id}",
          used_by=f"{_USED_BY}; the local transfer of kind {', '.join(o.kinds)} under `{o.pre}`",
          statement=o.math, terms=(), lean_identity=f"AbsInt.obl_{o.id}")
    for o in OBLIGATIONS if o.proved_by is not None)

CLAIMS: tuple[Claim, ...] = (ABSINT_OF_KINDS, *OBLIGATION_CLAIMS)

extra_generated_files = generated_files


__all__ = claim_exports(globals())
