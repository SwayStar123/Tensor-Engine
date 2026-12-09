"""The interval upper recurrence (P448 T3 §3): max-plus rules read at the box of upper and lower exponents, and the
deterministic per-node and DAG soundness behind it.

A rule max_j (c_j + sum_i a_ji x_i) with real slopes is read at phi^box(u, l) = max_j (c_j + sum_i (a_ji+ u_i - a_ji-
l_i)): a negative slope maps its input's lower exponent into the output's upper one. It replaces onset.peak_gradients'
two-bracket peak.

Lean: statements generated into `formal/TensorEngine/Generated/IntervalBounds.lean`; proofs in
`formal/TensorEngine/Proofs/IntervalBounds.lean`."""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports

AREA = "IntervalBounds"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.IntervalBounds.Defs",)
LEAN_OPENS = ("Filter", "Asymptotics")
EXTRA_THEOREMS: tuple[str, ...] = ()

_RECURRENCE = "the interval upper recurrence replacing onset.peak_gradients' two-bracket peak"

MAXPLUS_BOX_BOUND = Claim(
    name="maxplus_box_bound",
    bounds=Bounds.EXACT,
    used_by=(f"{_RECURRENCE}: solve's `_box` corners (with vertex attainment, the largest gradient over the "
             "corners is the box supremum)"),
    statement=("Max-plus interval arithmetic (T3 Lemma 0): on the box l <= x <= u a max-plus rule "
               "max_j (c_j + sum_i a_ji x_i) with real slopes is at most phi^box(u, l) = max_j (c_j + sum_i "
               "(a_ji+ u_i - a_ji- l_i)), and a nonempty box attains it at the vertex of a maximising j "
               "(x_i = u_i where a_ji >= 0, else l_i)."),
    terms=(),
    lean_identity="""
∀ {ι κ : Type} [Fintype ι] (J : Finset κ) (hJ : J.Nonempty) (c : κ → ℝ) (a : κ → ι → ℝ) (u l : ι → ℝ),
  (∀ x : ι → ℝ, (∀ i, l i ≤ x i) → (∀ i, x i ≤ u i) →
    IntervalBounds.maxPlus J hJ c a x ≤ IntervalBounds.box J hJ c a u l) ∧
  ((∀ i, l i ≤ u i) → ∃ x : ι → ℝ, (∀ i, l i ≤ x i ∧ x i ≤ u i) ∧
    IntervalBounds.maxPlus J hJ c a x = IntervalBounds.box J hJ c a u l)
""",
)

MAXPLUS_NODE_SOUND = Claim(
    name="maxplus_node_sound",
    bounds=Bounds.UPPER,
    used_by=(f"{_RECURRENCE}, one node: onset's `lower_forward` gives the normaliser inputs' lower bounds (the "
             "negative-slope premise) read at solve's `_box` corners"),
    statement=("One node of the interval recurrence, deterministic eventually form (T3 (6)): if a nonnegative "
               "quantity r_v is eventually at most C sum_{j in J} n^c_j prod_i r_i^a_ji (real powers) of nonnegative "
               "inputs, every input read with a positive slope is O(n^u_i), and every input read with a negative "
               "slope is eventually at least c0 n^l_i (c0 > 0, the normaliser-input premise), then r_v is "
               "O(n^phi^box(u, l)). The probabilistic form adds a finite union bound."),
    terms=(),
    lean_identity="""
∀ {ι κ : Type} [Fintype ι] (J : Finset κ) (hJ : J.Nonempty) (C : ℝ) (c : κ → ℝ) (a : κ → ι → ℝ)
  (u l : ι → ℝ) (r : ι → ℕ → ℝ) (rv : ℕ → ℝ),
  (∀ᶠ n : ℕ in atTop, 0 ≤ rv n) → (∀ i, ∀ᶠ n : ℕ in atTop, 0 ≤ r i n) →
  (∀ᶠ n : ℕ in atTop, rv n ≤ C * ∑ j ∈ J, (n : ℝ) ^ c j * ∏ i, r i n ^ a j i) →
  (∀ i, (∃ j ∈ J, 0 < a j i) → r i =O[atTop] fun n => (n : ℝ) ^ u i) →
  (∀ i, (∃ j ∈ J, a j i < 0) → ∃ c₀ > 0, ∀ᶠ n : ℕ in atTop, c₀ * (n : ℝ) ^ l i ≤ r i n) →
  rv =O[atTop] fun n => (n : ℝ) ^ IntervalBounds.box J hJ c a u l
""",
)

MAXPLUS_DAG_SOUND = Claim(
    name="maxplus_dag_sound",
    bounds=Bounds.UPPER,
    used_by=f"{_RECURRENCE}, at a post-fixed peak (T3 §6 Theorem 4)",
    statement=("Interval soundness on an unrolled DAG (T3 Theorem 1, deterministic form): on nodes Fin N, each "
               "non-source node bounded by a max-plus rule over earlier nodes, sources O(n^u_v), every node read with "
               "a negative slope eventually at least c0 n^l_w, and any post-fixed exponents (phi^box_v(u, l) <= u_v "
               "at every rule node, not necessarily least): every node is O(n^u_v). Exponents are real, so structural "
               "zeros (order -inf) come from onset's structural-zero pass, not from this theorem."),
    terms=(),
    lean_identity="""
∀ (N : ℕ) {κ : Type} (src : Fin N → Prop) (J : Fin N → Finset κ) (hJ : ∀ v, ¬ src v → (J v).Nonempty)
  (C : Fin N → ℝ) (c : Fin N → κ → ℝ) (a : Fin N → κ → Fin N → ℝ) (u l : Fin N → ℝ) (r : Fin N → ℕ → ℝ),
  (∀ v, ¬ src v → ∀ j ∈ J v, ∀ w, a v j w ≠ 0 → w < v) →
  (∀ v, ∀ᶠ n : ℕ in atTop, 0 ≤ r v n) →
  (∀ v, src v → r v =O[atTop] fun n => (n : ℝ) ^ u v) →
  (∀ v, ¬ src v → ∀ᶠ n : ℕ in atTop, r v n ≤ C v * ∑ j ∈ J v, (n : ℝ) ^ c v j * ∏ w, r w n ^ a v j w) →
  (∀ v (hv : ¬ src v), IntervalBounds.box (J v) (hJ v hv) (c v) (a v) u l ≤ u v) →
  (∀ v, ¬ src v → ∀ w, (∃ j ∈ J v, a v j w < 0) → ∃ c₀ > 0, ∀ᶠ n : ℕ in atTop, c₀ * (n : ℝ) ^ l w ≤ r w n) →
  ∀ v, r v =O[atTop] fun n => (n : ℝ) ^ u v
""",
)

CLAIMS = (MAXPLUS_BOX_BOUND, MAXPLUS_NODE_SOUND, MAXPLUS_DAG_SOUND)

__all__ = claim_exports(globals())
