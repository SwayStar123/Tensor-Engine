"""Init sign-flip facts `measurable` relies on: a law-preserving flip of one tensor's entries zeroes their raw cross
moment with what it leaves unchanged, an uncentred normalisation commutes with signed permutations of its group and
keeps its exchangeability, and a rotation of fixed pairs keeps zero cross moments and equal second moments so.

Lean: statements generated into `formal/TensorEngine/Generated/SignFlip.lean`; proofs in
`formal/TensorEngine/Proofs/SignFlip.lean`; the ops are `Ops.rmsnorm`, `Ops.rmsnormGain`, `Ops.l2norm`,
`Ops.l2normGain` and `Ops.ropeFreq` (over ℝ)."""
from __future__ import annotations

from ..assumptions import FINITE_PRODUCT_MOMENTS
from .core import PROBABILITY, Claim, claim_exports

AREA = "SignFlip"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.IdentDistrib", "TensorEngine.Ops.Norm", "TensorEngine.Ops.Rope",
                                 "TensorEngine.OpsReal")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

_FLIP = PROBABILITY + """
  (X Y : Ω → ℝ),
  ∀ (hf_slice_flip_law : IdentDistrib (fun ω => (X ω, Y ω)) (fun ω => (-X ω, Y ω)) volume volume),
  ∀ (hp_finite_init_product_moments : Integrable (fun ω => X ω * Y ω) volume), ∫ ω, X ω * Y ω = 0"""

SLICE_FLIP_ZERO_CROSS_MOMENT = Claim(
    name="slice_flip_zero_cross_moment",
    used_by=("measurable (`Facts.uncorrelated`: a slice fact's flip negates a tensor's entries at one coordinate of "
             "the axis and leaves the others, so two entries differing along it have zero raw cross moment given the "
             "data, Ω the parameter draws; `measurable.uncorrelated_along` drops `provenance.UNCORRELATED_COORDINATES` "
             "there, stating `finite init product moments`)"),
    statement=("Real random variables X, Y with (X, Y) =d (-X, Y) (negating the parameter slice X reads, a "
               "sign-symmetric draw independent of the rest, preserves the joint law and leaves Y unchanged) and X Y "
               "integrable have raw cross moment E[X Y] = 0 (no means subtracted). The proof does not use integrability: "
               "it only keeps E[X Y] from Lean's convention of 0 for a non-integrable product. Non-vacuous: X ~ N(0, 1), Y = X^2 "
               "(uncorrelated yet dependent) meets every hypothesis."),
    terms=(),
    conditional_on=(FINITE_PRODUCT_MOMENTS.name,),
    facts={"flip_zero_cross_moment": _FLIP},
    lean_identity="(" + _FLIP + """) ∧
  ∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (X Y : Ω → ℝ),
    IdentDistrib (fun ω => (X ω, Y ω)) (fun ω => (-X ω, Y ω)) volume volume ∧
    Integrable (fun ω => X ω * Y ω) ∧ ∫ ω, X ω ^ 2 = 1 ∧ ∫ ω, Y ω = 1 ∧ Y = fun ω => X ω ^ 2
""",
    rests=(FINITE_PRODUCT_MOMENTS,),
)


def _equivariant(op: str) -> str:
    """The op (and its gain variant) negates exactly the flipped outputs, permutes with its input under a constant
    gain, and so maps a group exchangeable given the rest (z) to one."""
    flip = "(Ops.{f} eps{g} x' i = if i ∈ S then -Ops.{f} eps{g} x i else Ops.{f} eps{g} x i)"
    perm = "Ops.{f} eps{g} (fun j => x (σ j)) i = Ops.{f} eps{g} x (σ i)"
    law = ("IdentDistrib (fun ω => (Ops.{f} eps{g} (x ω), z ω)) "
           "(fun ω => (fun j => Ops.{f} eps{g} (x ω) (σ j), z ω)) volume volume")
    gain = f"{op}Gain"
    return f"""
(∀ (n : ℕ) (eps c : ℝ) (g x : Fin n → ℝ) (S : Finset (Fin n)) (σ : Equiv.Perm (Fin n)) (i : Fin n),
  let x' := fun j => if j ∈ S then -x j else x j
  {flip.format(f=op, g="")} ∧ {flip.format(f=gain, g=" g")} ∧
  ({perm.format(f=op, g="")}) ∧ ({perm.format(f=gain, g=" (fun _ => c)")})) ∧
(∀ {{Ω : Type*}} [MeasureSpace Ω] {{n m : ℕ}} (eps c : ℝ) (σ : Equiv.Perm (Fin n)) (x : Ω → Fin n → ℝ)
  (z : Ω → Fin m → ℝ),
  ∀ (hf_exchangeable_norm_input : IdentDistrib (fun ω => (x ω, z ω)) (fun ω => (fun j => x ω (σ j), z ω)) volume volume),
  {law.format(f=op, g="")} ∧
  {law.format(f=gain, g=" (fun _ => c)")})"""


NORM_SIGN_EQUIVARIANT = Claim(
    name="norm_sign_equivariant",
    used_by=("primitives.norm.Norm.sign_equivariant (an uncentred rms / l2 norm with an added eps over one group, "
             "its gain absent or one known value: a slice flip passes it in `measurable`, and the group's entries "
             "it maps from `measurable.IID` rows leave `measurable.EXCHANGEABLE`: their joint law given the rest is "
             "invariant under every permutation of the group, so they share their law and second moment. i.i.d. "
             "rows independent of the rest are exchangeable so, the elementary step the fact starts from, which is "
             "not formalised)"),
    statement=("Over ℝ, for every eps, as executed (`Ops.rmsnorm`, `Ops.rmsnormGain`: x_i / sqrt(mean_j x_j^2 + eps) "
               "(* g_i); `Ops.l2norm`, `Ops.l2normGain`: x_i / sqrt(sum_j x_j^2 + eps) (* g_i)): negating the "
               "entries of any set S of the group negates exactly the outputs in S and leaves the others (any gain "
               "g); and permuting the entries by any σ permutes the outputs by σ (no gain, or a constant one c). So a random "
               "group x exchangeable under σ jointly with the rest z, (x, z) =d (x ∘ σ, z), maps to outputs so "
               "exchangeable (the norm is measurable). One fact per kind; centring (LayerNorm), a clamped eps and "
               "split groups are not covered. Non-vacuous: x = (X, -X), X ~ N(0, 1), is exchangeable under the swap "
               "and not equal to its swap, E (x_0 - x_1)^2 = 4."),
    terms=(),
    facts={"rms_sign_equivariant": _equivariant("rmsnorm"), "l2_sign_equivariant": _equivariant("l2norm")},
    lean_identity=f"({_equivariant('rmsnorm')}) ∧\n({_equivariant('l2norm')}) ∧" + """
∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (x : Ω → Fin 2 → ℝ)
  (z : Ω → Fin 1 → ℝ),
  IdentDistrib (fun ω => (x ω, z ω)) (fun ω => (fun j => x ω (Equiv.swap 0 1 j), z ω)) volume volume ∧
  ∫ ω, (x ω 0 - x ω 1) ^ 2 = 4
""",
)

_ROPE_WITHIN = """(""" + PROBABILITY + """ {h : ℕ}
  (X : Fin (h + h) → Ω → ℝ) (freq : Fin h → ℝ) (scale : ℝ) (inv : Bool) (t : ℕ) (i : Fin h),
  let Y := fun j ω => Ops.ropeFreq freq scale inv t (fun k => X k ω) j
  Integrable (fun ω => X (Fin.castAdd h i) ω * X (Fin.natAdd h i) ω) →
  Integrable (fun ω => X (Fin.castAdd h i) ω ^ 2) → Integrable (fun ω => X (Fin.natAdd h i) ω ^ 2) →
  ∫ ω, X (Fin.castAdd h i) ω * X (Fin.natAdd h i) ω = 0 →
  ∫ ω, X (Fin.castAdd h i) ω ^ 2 = ∫ ω, X (Fin.natAdd h i) ω ^ 2 →
  ∫ ω, Y (Fin.castAdd h i) ω * Y (Fin.natAdd h i) ω = 0 ∧
    ∫ ω, Y (Fin.castAdd h i) ω ^ 2 = ∫ ω, Y (Fin.natAdd h i) ω ^ 2 ∧
    ∫ ω, Y (Fin.castAdd h i) ω ^ 2 = ∫ ω, X (Fin.castAdd h i) ω ^ 2)"""

_ROPE_CROSS = """(""" + PROBABILITY + """ {h : ℕ}
  (X X' : Fin (h + h) → Ω → ℝ) (freq freq' : Fin h → ℝ) (scale scale' : ℝ) (inv inv' : Bool) (t t' : ℕ)
  (i i' : Fin h),
  let Y := fun j ω => Ops.ropeFreq freq scale inv t (fun k => X k ω) j
  let Y' := fun j ω => Ops.ropeFreq freq' scale' inv' t' (fun k => X' k ω) j
  Integrable (fun ω => X (Fin.castAdd h i) ω * X' (Fin.castAdd h i') ω) →
  Integrable (fun ω => X (Fin.castAdd h i) ω * X' (Fin.natAdd h i') ω) →
  Integrable (fun ω => X (Fin.natAdd h i) ω * X' (Fin.castAdd h i') ω) →
  Integrable (fun ω => X (Fin.natAdd h i) ω * X' (Fin.natAdd h i') ω) →
  ∫ ω, X (Fin.castAdd h i) ω * X' (Fin.castAdd h i') ω = 0 →
  ∫ ω, X (Fin.castAdd h i) ω * X' (Fin.natAdd h i') ω = 0 →
  ∫ ω, X (Fin.natAdd h i) ω * X' (Fin.castAdd h i') ω = 0 →
  ∫ ω, X (Fin.natAdd h i) ω * X' (Fin.natAdd h i') ω = 0 →
  ∫ ω, Y (Fin.castAdd h i) ω * Y' (Fin.castAdd h i') ω = 0 ∧
  ∫ ω, Y (Fin.castAdd h i) ω * Y' (Fin.natAdd h i') ω = 0 ∧
  ∫ ω, Y (Fin.natAdd h i) ω * Y' (Fin.castAdd h i') ω = 0 ∧
  ∫ ω, Y (Fin.natAdd h i) ω * Y' (Fin.natAdd h i') ω = 0)"""

_ROTATION_WITHIN = """(""" + PROBABILITY + """
  (a b : Ω → ℝ) (c s : ℝ),
  ∀ (hp_finite_init_product_moments : Integrable (fun ω => a ω * b ω) volume),
  ∀ (hp_finite_init_product_moments : Integrable (fun ω => a ω ^ 2) volume),
  ∀ (hp_finite_init_product_moments : Integrable (fun ω => b ω ^ 2) volume),
  ∀ (hf_rotation_input_moments : ∫ ω, a ω * b ω = 0), ∀ (hf_rotation_input_moments : ∫ ω, a ω ^ 2 = ∫ ω, b ω ^ 2),
  ∀ (hd_plane_rotation : c ^ 2 + s ^ 2 = 1),
  ∫ ω, (c * a ω - s * b ω) * (s * a ω + c * b ω) = 0 ∧
    ∫ ω, (c * a ω - s * b ω) ^ 2 = ∫ ω, (s * a ω + c * b ω) ^ 2 ∧
    ∫ ω, (c * a ω - s * b ω) ^ 2 = ∫ ω, a ω ^ 2)"""

_ROTATION_CROSS = """(""" + PROBABILITY + """
  (a b a' b' : Ω → ℝ) (c s c' s' : ℝ),
  ∀ (hp_finite_init_product_moments : Integrable (fun ω => a ω * a' ω) volume),
  ∀ (hp_finite_init_product_moments : Integrable (fun ω => a ω * b' ω) volume),
  ∀ (hp_finite_init_product_moments : Integrable (fun ω => b ω * a' ω) volume),
  ∀ (hp_finite_init_product_moments : Integrable (fun ω => b ω * b' ω) volume),
  ∀ (hf_rotation_input_moments : ∫ ω, a ω * a' ω = 0), ∀ (hf_rotation_input_moments : ∫ ω, a ω * b' ω = 0),
  ∀ (hf_rotation_input_moments : ∫ ω, b ω * a' ω = 0), ∀ (hf_rotation_input_moments : ∫ ω, b ω * b' ω = 0),
  ∫ ω, (c * a ω - s * b ω) * (c' * a' ω - s' * b' ω) = 0 ∧
  ∫ ω, (c * a ω - s * b ω) * (s' * a' ω + c' * b' ω) = 0 ∧
  ∫ ω, (s * a ω + c * b ω) * (c' * a' ω - s' * b' ω) = 0 ∧
  ∫ ω, (s * a ω + c * b ω) * (s' * a' ω + c' * b' ω) = 0)"""

_ROPE_FACT = " ∧\n".join((_ROPE_WITHIN, _ROPE_CROSS, _ROTATION_WITHIN, _ROTATION_CROSS))

ROPE_PAIR_ZERO_CROSS_MOMENT = Claim(
    name="rope_pair_zero_cross_moment",
    used_by=("measurable (`Facts.uncorrelated`: an op rotating fixed pairs of its one input along a dim, "
             "`index_maps` \"rotate\", keeps the dim's entries uncorrelated given the data, Ω the parameter draws, "
             "where the input is sliced along it, zero cross moments, and alike, equal second moments: i.i.d. rows, "
             "or a norm's exchangeable groups of them. That a \"rotate\" feature is `Ops.ropeFreq`'s fixed disjoint "
             "pairs is the frontend's recognition, not proved; `finite init product moments` is stated)"),
    statement=("Raw moments, products integrable (finite second moments, as in `slice_flip_zero_cross_moment`). (1) "
               "On the executed `Ops.ropeFreq` over ℝ (rotate-half: pair i = entries i and i + h, angle (t scale) "
               "freq_i, negated when inverse), any frequencies, position scale, direction and position: a pair (a, b) "
               "with E[a b] = 0 and E a^2 = E b^2 maps to (p, q) with E[p q] = 0 and E p^2 = E q^2 = E a^2. (2) Pair "
               "i and pair i' (two inputs, each with its own rope, or one with i ≠ i'; the engine reads only one "
               "position) with every cross moment between their entries zero map to pairs with every cross moment "
               "zero. (3) The same for any rotation (a, b) -> (c a - s b, s a + c b), c^2 + s^2 = 1, and across pairs "
               "any two such rotations. Non-vacuous: four independent N(0, 1) (two pairs) meet the hypotheses of "
               "(3), of which (1) and (2) are instances at the rope's angles."),
    terms=(),
    conditional_on=(FINITE_PRODUCT_MOMENTS.name,
                    "an `index_maps` \"rotate\" is `Ops.ropeFreq`'s fixed disjoint pairs"),
    facts={"rotation_keeps_zero_cross_moments": _ROPE_FACT},
    lean_identity=_ROPE_FACT + """ ∧
∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (a b a' b' : Ω → ℝ),
  Integrable (fun ω => a ω * b ω) ∧ Integrable (fun ω => a ω ^ 2) ∧ Integrable (fun ω => b ω ^ 2) ∧
  ∫ ω, a ω * b ω = 0 ∧ ∫ ω, a ω ^ 2 = ∫ ω, b ω ^ 2 ∧ ∫ ω, a ω ^ 2 = 1 ∧
  Integrable (fun ω => a ω * a' ω) ∧ Integrable (fun ω => a ω * b' ω) ∧
  Integrable (fun ω => b ω * a' ω) ∧ Integrable (fun ω => b ω * b' ω) ∧
  ∫ ω, a ω * a' ω = 0 ∧ ∫ ω, a ω * b' ω = 0 ∧ ∫ ω, b ω * a' ω = 0 ∧ ∫ ω, b ω * b' ω = 0
""",
    rests=(FINITE_PRODUCT_MOMENTS,),
)

CLAIMS = (SLICE_FLIP_ZERO_CROSS_MOMENT, NORM_SIGN_EQUIVARIANT, ROPE_PAIR_ZERO_CROSS_MOMENT)

__all__ = claim_exports(globals())
