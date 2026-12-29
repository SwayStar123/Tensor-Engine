/- The claims `Generated.flipShown` names follow from writes that flip over the earlier layers (`Flips`), with their
   branches' finite second moments: every premise the table names is unneeded there (`Cert.flipShows`). The start x0
   is fixed, as in the claims; the flip fixes the stream input, so it holds given x0. Trusted, not proved: that an
   update `DepthTie.decide` marks has `Flips` writes (`Core/DepthTie.lean`'s trusted list: the slice kernels, the
   unroll-and-flip step with its joint flips, the `stream ... own` lines, buffers fixed and independent of the
   draws). `flips_rademacher` shows `Flips` is satisfiable. -/
import TensorEngine.Generated.Rests
import TensorEngine.Proofs.Composition
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.Core.DepthTie

namespace TensorEngine.Core.DepthTie

open MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Layer `l`'s write flips over the earlier layers: one measure-preserving involution negates it and fixes each
    earlier layer's. -/
def Flips {L : ℕ} (μ : Measure Ω) (b : Fin L → Ω → ℝ) (l : Fin L) : Prop :=
  ∃ σ : Ω → Ω, MeasurePreserving σ μ μ ∧ Function.Involutive σ ∧ (∀ ω, b l (σ ω) = -b l ω) ∧
    ∀ l' < l, ∀ ω, b l' (σ ω) = b l' ω

theorem flips_mean_zero {L : ℕ} {b : Fin L → Ω → ℝ} {l : Fin L} (h : Flips μ b l) : ∫ ω, b l ω ∂μ = 0 := by
  obtain ⟨σ, hmp, hinv, hneg, -⟩ := h
  exact flip_mean_zero hmp hinv hneg

theorem flips_cross {L : ℕ} {b : Fin L → Ω → ℝ} (h : ∀ l, Flips μ b l) {l l' : Fin L} (hne : l ≠ l') :
    ∫ ω, b l ω * b l' ω ∂μ = 0 := by
  have over : ∀ x y, y < x → FlipsOver μ b x y := fun x y hlt => by
    obtain ⟨σ, hmp, hinv, hneg, hfix⟩ := h x
    exact ⟨σ, hmp, hinv, hneg, hfix y hlt⟩
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · rw [show (fun ω => b l ω * b l' ω) = fun ω => b l' ω * b l ω from funext fun ω => mul_comm _ _]
    exact flipsOver_cross (over l' l hlt)
  · exact flipsOver_cross (over l l' hgt)

/-- `residual_forward_identity` with its premises replaced by flipping writes. -/
theorem residual_forward_of_flips {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (L : ℕ) (a x0 : ℝ) (b : Fin L → Ω → ℝ) (hL : ∀ l, MemLp (b l) 2 volume) (hf : ∀ l, Flips volume b l) :
    ∫ ω, (Ops.residualStack a x0 (fun l => b l ω)) ^ 2 = x0 ^ 2 + a ^ 2 * ∑ l, ∫ ω, (b l ω) ^ 2 :=
  residual_forward_identity_holds L a x0 b hL (fun _ _ hne => flips_cross hf hne) fun l => flips_mean_zero (hf l)

/-- `residual_depth_bound_identity` with its premises replaced by flipping writes. -/
theorem residual_depth_bound_of_flips :
    (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
        (L : ℕ) (c α x0 slo shi : ℝ) (b : Fin L → Ω → ℝ), (∀ l, MemLp (b l) 2 volume) →
        (∀ l, Flips volume b l) → (∀ l, slo ^ 2 ≤ ∫ ω, (b l ω) ^ 2 ∧ ∫ ω, (b l ω) ^ 2 ≤ shi ^ 2) → 1 ≤ L →
        x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * slo ^ 2)
            ≤ ∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2 ∧
          ∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2
            ≤ x0 ^ 2 + (L : ℝ) ^ (1 - 2 * α) * (c ^ 2 * shi ^ 2) ∧
          (1 / 2 ≤ α →
            ∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2 ≤ x0 ^ 2 + c ^ 2 * shi ^ 2)) ∧
      ∀ (c α x0 slo M : ℝ), α < 1 / 2 → c * slo ≠ 0 → ∃ L0 : ℕ,
        ∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (L : ℕ) (b : Fin L → Ω → ℝ),
          (∀ l, MemLp (b l) 2) → (∀ l, Flips volume b l) → (∀ l, slo ^ 2 ≤ ∫ ω, (b l ω) ^ 2) → L0 ≤ L →
          M < ∫ ω, (Ops.residualStack (c * (L : ℝ) ^ (-α)) x0 (fun l => b l ω)) ^ 2 := by
  obtain ⟨bound, grows⟩ := residual_depth_bound_identity_holds
  refine ⟨fun L c α x0 slo shi b hL hf hb h1 =>
    bound L c α x0 slo shi b hL (fun _ _ hne => flips_cross hf hne) (fun l => flips_mean_zero (hf l)) hb h1,
    fun c α x0 slo M hα hc => ?_⟩
  obtain ⟨L0, h⟩ := grows c α x0 slo M hα hc
  exact ⟨L0, fun L b hL hf hb hle =>
    h L b hL (fun _ _ hne => flips_cross hf hne) (fun l => flips_mean_zero (hf l)) hb hle⟩

/-- `Flips` is satisfiable: an independent sign per layer (counting measure on sign patterns), each layer's write its
    own sign, flipped by toggling that sign. -/
theorem flips_rademacher (L : ℕ) (l : Fin L) :
    Flips (Measure.count : Measure (Fin L → Bool)) (fun l ω => if ω l then 1 else -1) l := by
  let flip : (Fin L → Bool) → Fin L → Bool := fun ω => Function.update ω l (!ω l)
  have inv : Function.Involutive flip := fun ω => by
    ext i
    by_cases h : i = l <;> simp [flip, Function.update, h]
  let e : (Fin L → Bool) ≃ᵐ (Fin L → Bool) := ⟨inv.toPerm, measurable_of_countable _, measurable_of_countable _⟩
  refine ⟨flip, ⟨e.measurable, Measure.ext fun s _ => ?_⟩, inv, fun ω => ?_, fun l' hl ω => ?_⟩
  · rw [show flip = e from rfl, e.map_apply, ← e.image_symm, Measure.count_injective_image e.symm.injective]
  · simp only [flip, Function.update_self]
    cases ω l <;> norm_num
  · simp [flip, hl.ne]

/-- `Generated.flipShown` is exactly these pairs. "writes mean zero over depth" names the mean-zero hypothesis (in
    `residual_depth_bound` also the uncorrelated one), which the theorems above replace by `Flips` with the rest; "per-layer buffers differ" and "depth-tied blocks" have no
    counterpart among either statement's hypotheses (they are the engine's stand-ins for those moments, so `Flips`
    leaves nothing for them). A new pair needs its own bridge here. -/
theorem flipShown_bridged :
    ∀ p ∈ Generated.flipShown, p ∈ [("residual_depth_bound", "per-layer buffers differ"),
      ("residual_depth_bound", "writes mean zero over depth"), ("residual_forward", "depth-tied blocks"),
      ("residual_forward", "per-layer buffers differ"), ("residual_forward", "writes mean zero over depth")] := by
  decide

end TensorEngine.Core.DepthTie
