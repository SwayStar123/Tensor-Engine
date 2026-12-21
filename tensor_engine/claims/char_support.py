"""P450's C2 certificate (character support): the soundness of the verified core's checker (`Core/Support.lean`).

Lean: statement generated into `formal/TensorEngine/Generated/CharSupport.lean`; proof in
`formal/TensorEngine/Proofs/CharSupport.lean` from `Proofs/Core/Support.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "CharSupport"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Core.Support",)
LEAN_OPENS: tuple[str, ...] = ("TensorEngine.Core.Support", "Finset", "MeasureTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

_SUM = "pair ((values I {flip} prog).getD a 0) ((values I {flip} prog).getD b 0)"

C2_CHARACTER_SUPPORT = Claim(
    name="c2_character_support",
    used_by=("the verified core's C2 checker (`Core/Support.lean`, request op `support`), which decides an alignment "
             "step set empty only with a certificate (P450 Theorem E; follow-up task 5b). No engine caller yet: task "
             "5a emits the unrolled forward, backward and update program"),
    statement=("P450 T2 §4(d) C2, exact at every size. A program's values lie in a commutative ℚ-algebra R (a "
               "broadcast or contraction is a bilinear op); its generator instructions (symmetric init tensors) are "
               "multiplied by a sign per generator (a flip σ), constants are left unchanged, its bilinear ops and maps "
               "are arbitrary and its odd (even) maps odd (even) under negating their whole argument list. If the "
               "checker certifies values a and b (their character supports, propagated through polynomial folding, "
               "sumsets, spans and the given flip of an odd or even map, are disjoint), then for any bilinear pairing "
               "the sum S(σ) = pair(a(σ), b(σ)) is, at every flip, a combination with flip-independent coefficients of "
               "nontrivial characters only; its average over all flips of the generators below any N bounding the "
               "program's is 0; and its expectation is 0 under any init law the flips preserve (S integrable). Not "
               "covered: P450's limit step (a deterministic limit of a flip-symmetric statistic is 0, P450 Lemma 3.9; "
               "in law T2 Lemma 5.2(i) with T1b's joint convergence) and that the emitted program is the engine's. "
               "Non-vacuous: CX0, x = (1 + h)(1 + h') - 1 against a constant, is certified only through constant "
               "folding, its sum 3 at the identity flip; D2, an even and an odd map of one generator's input, is "
               "certified, its sum -96 there."),
    terms=(),
    lean_identity="""(∀ {R : Type} [CommRing R] [Algebra ℚ R] {P : Type} [AddCommGroup P] (prog : List Instr) (a b : ℕ)
    (I : Interp R), check prog a b = .ok true → (∀ k (hk : k < prog.length), I.Parity k prog[k]) →
    ∀ pair : R →+ R →+ P,
      (∃ (T : Finset ℕ) (c : ℕ → P), 0 ∉ T ∧ ∀ σ, Signs σ → """ + _SUM.format(flip="σ") + """ =
        ∑ χ ∈ T, sgn σ χ • c χ) ∧
      ∀ N (hd_generator_range : ∀ p, Instr.gen p ∈ prog → p < N),
        ∑ A ∈ (range N).powerset, """ + _SUM.format(flip="(flipSet A)") + """ = 0) ∧
  (∀ {R : Type} [CommRing R] [Algebra ℚ R] {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (prog : List Instr) (a b N : ℕ) (pair : R →+ R →+ E) {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (I : Ω → Interp R) (φ : Finset ℕ → Ω ≃ᵐ Ω), check prog a b = .ok true →
    ∀ (hd_generator_range : ∀ p, Instr.gen p ∈ prog → p < N),
    (∀ ω k (hk : k < prog.length), (I ω).Parity k prog[k]) → (∀ A, MeasurePreserving (φ A) μ μ) →
    (∀ A ⊆ range N, ∀ ω, I (φ A ω) = (I ω).flip prog (flipSet A)) →
    Integrable (fun ω => """ + _SUM.format(flip="1").replace("values I", "values (I ω)") + """) μ →
    ∫ ω, """ + _SUM.format(flip="1").replace("values I", "values (I ω)") + """ ∂μ = 0) ∧
  (∃ prog : List Instr, prog = [.gen 0, .gen 1, .num 1, .lin [(1, 2), (1, 0)], .lin [(1, 2), (1, 1)], .mul 3 4,
      .lin [(1, 5), (-1, 2)], .const] ∧ check prog 6 7 = .ok true ∧
    ∃ I : Interp ℚ, (∀ k (hk : k < prog.length), I.Parity k prog[k]) ∧
      (values I (fun _ => 1) prog).getD 6 0 * (values I (fun _ => 1) prog).getD 7 0 = 3) ∧
  ∃ prog : List Instr, prog = [.gen 0, .gen 1, .const, .bil 1 2, .even 2 [3], .odd 2 [3], .bil 0 3, .bil 0 4,
      .mul 6 5, .lin [(1, 7), (-1, 8)]] ∧ check prog 6 9 = .ok true ∧
    ∃ I : Interp ℚ, (∀ k (hk : k < prog.length), I.Parity k prog[k]) ∧
      (values I (fun _ => 1) prog).getD 6 0 * (values I (fun _ => 1) prog).getD 9 0 = -96""",
)

CLAIMS = (C2_CHARACTER_SUPPORT,)

__all__ = claim_exports(globals())
