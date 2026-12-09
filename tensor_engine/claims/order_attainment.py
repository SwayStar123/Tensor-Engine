"""When the order recurrence reaches its steady point at a width-independent step (P448 T2 §3-4): catch-up of the
lower bracket, max-plus stabilisation, and the cycles a stall forces.

The engine's recurrence is inflationary, x_k = x_{k-1} max Phi(x_{k-1}) (`onset.orders`), and `Orders.first` returns
the first step at the steady order, None on a stall or a cut run.

Lean: statements generated into `formal/TensorEngine/Generated/OrderAttainment.lean`; proofs in
`formal/TensorEngine/Proofs/OrderAttainment.lean`."""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports

AREA = "OrderAttainment"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Algebra.Order.Ring.Rat", "Mathlib.Algebra.Order.Monoid.Unbundled.WithTop",
                                 "Mathlib.Algebra.BigOperators.Fin", "Mathlib.Data.Finset.Lattice.Fold")
EXTRA_THEOREMS: tuple[str, ...] = ()

_STALL = ("what onset.Orders.first's None means on a stalled run: a fixed point short of the steady state forces {} "
          "(None also marks a cut run)")

# Phi_v(x) = b_v max max_w (A_vw + x_w), max-plus linear on the deficit set (T2 (H7))
_PHI = "(b v ⊔ Finset.univ.sup fun w => A v w + ({x} w : WithBot ℚ))"

CATCH_UP = Claim(
    name="catch_up",
    bounds=Bounds.EXACT,
    used_by=("the third recurrence of P448 README §2 (the lower bracket aligned from k_S), which will extend "
             "onset.orders; not there yet: its two brackets are init-coherent throughout and aligned from step 2"),
    statement=("Catch-up (T2 Lemma 3), in any join-semilattice: let Phi be monotone, Psi_k <= Phi pointwise with "
               "Psi_k = Phi from step K on, U_{k+1} = U_k max Phi(U_k) and L_{k+1} = L_k max Psi_k(L_k) from "
               "L_0 = U_0. If U is stationary at m and L at some j >= K, then L_j = U_m: a lower bracket read "
               "unaligned through a window reaches the aligned fixed point once it stops moving after the window."),
    terms=(),
    lean_identity="""
∀ {X : Type} [SemilatticeSup X] (Φ : X → X), Monotone Φ →
  ∀ (Ψ : ℕ → X → X) (K : ℕ), (∀ k x, Ψ k x ≤ Φ x) → (∀ k, K ≤ k → Ψ k = Φ) →
  ∀ U L : ℕ → X, L 0 = U 0 → (∀ k, U (k + 1) = U k ⊔ Φ (U k)) → (∀ k, L (k + 1) = L k ⊔ Ψ k (L k)) →
  ∀ m j : ℕ, U (m + 1) = U m → K ≤ j → L (j + 1) = L j → L j = U m
""",
)

MAXPLUS_STABILISES = Claim(
    name="maxplus_stabilises",
    bounds=Bounds.EXACT,
    used_by=("the `round_limit` cut of onset.orders' recurrence, in the unit-slope max-plus case (slopes >= 2 are "
             "not covered); Proposition 5 gives step N, not README's sharper l + 1"),
    statement=("Max-plus path bound (T2 Proposition 5): over WithBot Q (bottom = an exactly zero order), "
               "x_{k+1} = x_k max b max A x_k with every closed walk of A of weight <= 0 is constant from step N "
               "on, N the number of coordinates: a walk longer than N - 1 repeats a vertex, and deleting the cycle "
               "does not lower its weight."),
    terms=(),
    lean_identity="""
∀ (N : ℕ) (A : Fin N → Fin N → WithBot ℚ) (b : Fin N → WithBot ℚ),
  (∀ (m : ℕ) (c : Fin (m + 2) → Fin N), c 0 = c (Fin.last (m + 1)) →
    ∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ) ≤ 0) →
  ∀ x : ℕ → Fin N → WithBot ℚ,
    (∀ k v, x (k + 1) v = x k v ⊔ b v ⊔ (Finset.univ.sup fun w => A v w + x k w)) →
    ∀ k, N ≤ k → x (k + 1) = x k
""",
)

STALL_ZERO_CYCLE = Claim(
    name="stall_zero_cycle",
    bounds=Bounds.EXACT,
    used_by=_STALL.format("a zero-weight cycle in D_0"),
    statement=("A stall forces a zero-weight cycle (T2 Theorem 7): for Phi_v(x) = b_v max max_w (A_vw + x_w), a "
               "steady point xs fixed by Phi on the deficit set D = {y < xs}, and y post-fixed on D (Phi_v(y) <= y_v "
               "for v in D) with U_1 <= y <= xs, y != xs, D contains a closed walk inside D_0 = {U_1 < xs} along which the deficit "
               "xs - y is a constant delta > 0, every edge is tight at xs and at y, and the total weight is 0."),
    terms=(),
    lean_identity=f"""
∀ (N : ℕ) (A : Fin N → Fin N → WithBot ℚ) (b U1 : Fin N → WithBot ℚ) (xs y : Fin N → ℚ),
  (∀ v, y v < xs v → {_PHI.format(x='xs')} = (xs v : WithBot ℚ)) →
  (∀ v, y v < xs v → {_PHI.format(x='y')} ≤ (y v : WithBot ℚ)) →
  (∀ v, U1 v ≤ (y v : WithBot ℚ)) → y ≤ xs → y ≠ xs →
  ∃ (m : ℕ) (c : Fin (m + 2) → Fin N) (δ : ℚ), 0 < δ ∧ c 0 = c (Fin.last (m + 1)) ∧
    (∀ i, U1 (c i) < (xs (c i) : WithBot ℚ) ∧ xs (c i) - y (c i) = δ) ∧
    (∀ i : Fin (m + 1),
      A (c i.castSucc) (c i.succ) + (xs (c i.succ) : WithBot ℚ) = (xs (c i.castSucc) : WithBot ℚ) ∧
        A (c i.castSucc) (c i.succ) + (y (c i.succ) : WithBot ℚ) = (y (c i.castSucc) : WithBot ℚ)) ∧
    ∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ) = 0
""",
)

STALL_ACTIVE_CYCLE = Claim(
    name="stall_active_cycle",
    bounds=Bounds.EXACT,
    used_by=_STALL.format("a cycle of active positive slopes in the deficit set"),
    statement=("A stall forces an active-support cycle (T2 Theorem 8): for Phi a max of affine pieces with natural "
               "slopes (a tropical polynomial per coordinate), y <= xs, y != xs, and xs fixed and y post-fixed on "
               "the deficit set D = {y < xs}, there is a closed walk in D whose every edge is a positive slope of a "
               "piece active at xs."),
    terms=(),
    lean_identity="""
∀ (N P : ℕ) (a : Fin N → Fin (P + 1) → Fin N → ℕ) (bb : Fin N → Fin (P + 1) → ℚ)
  (Φ : (Fin N → ℚ) → Fin N → ℚ),
  (∀ x v, Φ x v = Finset.univ.sup' ⟨0, Finset.mem_univ _⟩ fun p => ∑ w, (a v p w : ℚ) * x w + bb v p) →
  ∀ xs y : Fin N → ℚ, (∀ v, y v < xs v → Φ xs v = xs v) → (∀ v, y v < xs v → Φ y v ≤ y v) → y ≤ xs → y ≠ xs →
  ∃ (m : ℕ) (c : Fin (m + 2) → Fin N), c 0 = c (Fin.last (m + 1)) ∧
    ∀ i : Fin (m + 1), y (c i.castSucc) < xs (c i.castSucc) ∧
      ∃ p, Φ xs (c i.castSucc) = ∑ w, (a (c i.castSucc) p w : ℚ) * xs w + bb (c i.castSucc) p ∧
        0 < a (c i.castSucc) p (c i.succ)
""",
)

CLAIMS = (CATCH_UP, MAXPLUS_STABILISES, STALL_ZERO_CYCLE, STALL_ACTIVE_CYCLE)

__all__ = claim_exports(globals())
