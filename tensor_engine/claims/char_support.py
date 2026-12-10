"""P450's C2 certificate (character support): the soundness of the verified core's checker (`Core/Support.lean`).

Lean: statement generated into `formal/TensorEngine/Generated/CharSupport.lean`; proof in
`formal/TensorEngine/Proofs/CharSupport.lean` from `Proofs/Core/Support.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "CharSupport"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Core.Support",)
LEAN_OPENS: tuple[str, ...] = ("TensorEngine.Core.Support", "Finset")
EXTRA_THEOREMS: tuple[str, ...] = ()

_SUM = "pair ((values I {flip} prog).getD a 0) ((values I {flip} prog).getD b 0)"

C2_CHARACTER_SUPPORT = Claim(
    name="c2_character_support",
    used_by=("the verified core's C2 checker (`Core/Support.lean`, request op `support`), which decides an alignment "
             "step set empty only with a certificate (P450 Theorem E; follow-up task 5b). No engine caller yet: task "
             "5a emits the unrolled forward, backward and update program"),
    statement=("P450 T2 §4(d) C2, exact at every size. A program's values lie in a commutative ℚ-algebra R; its "
               "generator instructions (centred symmetric init tensors) are multiplied by a sign per generator (a "
               "flip σ), constants are left unchanged, its bilinear ops and maps are arbitrary and its odd (even) "
               "maps odd (even) in their argument list. If the checker certifies values a and b (their character "
               "supports, propagated through polynomial folding, sumsets, spans and the given flip of an odd or even "
               "map, are disjoint), then for any bilinear pairing the sum S(σ) = pair(a(σ), b(σ)) is, at every flip, "
               "a combination with flip-independent coefficients of nontrivial characters only, and its average over "
               "all flips of the generators below any N bounding the program's is 0. Not covered: P450's limit step "
               "(each term is odd under a law-preserving flip, so its normalised sum tends to 0: T2 Lemma 3.9) and "
               "that the emitted program is the engine's. Non-vacuous: CX0, x = (1 + h)(1 + h') - 1 against a "
               "constant with h, h' two generators, is certified, and its sum is 3 at the identity flip."),
    terms=(),
    lean_identity="""(∀ {R : Type} [CommRing R] [Algebra ℚ R] {P : Type} [AddCommGroup P] (prog : List Instr) (a b : ℕ)
    (I : Interp R), check prog a b = .ok true → (∀ k (hk : k < prog.length), I.Parity k prog[k]) →
    ∀ pair : R →+ R →+ P,
      (∃ (T : Finset ℕ) (c : ℕ → P), 0 ∉ T ∧ ∀ σ, Signs σ → """ + _SUM.format(flip="σ") + """ =
        ∑ χ ∈ T, sgn σ χ • c χ) ∧
      ∀ N, (∀ p, Instr.gen p ∈ prog → p < N) →
        ∑ A ∈ (range N).powerset, """ + _SUM.format(flip="(flipSet A)") + """ = 0) ∧
  ∃ prog : List Instr, prog = [.gen 0, .gen 1, .num 1, .lin [(1, 2), (1, 0)], .lin [(1, 2), (1, 1)], .mul 3 4,
      .lin [(1, 5), (-1, 2)], .const] ∧ check prog 6 7 = .ok true ∧
    ∃ I : Interp ℚ, (∀ k (hk : k < prog.length), I.Parity k prog[k]) ∧
      (values I (fun _ => 1) prog).getD 6 0 * (values I (fun _ => 1) prog).getD 7 0 = 3""",
)

CLAIMS = (C2_CHARACTER_SUPPORT,)

__all__ = claim_exports(globals())
