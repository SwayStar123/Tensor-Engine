import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixTransport
import TensorEngine.Proofs.BorelFeedback.VarDim.CompanionCore
import TensorEngine.Proofs.BorelFeedback.VarDim.DiagonalRegression
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenMoments

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

private lemma measurable_diagonal (σ₀ σ : Fin M → ℝ) {k : ℕ} :
    Measurable (diagonal P σ₀ σ (k := k)) := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [diagonal_apply]
  exact (measurable_pi_apply i).const_mul _

private lemma companion_borel (σ₀ σ : Fin M → ℝ) (h : P.jointBorel K) :
    (P.companion σ₀ σ).jointBorel K := by
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro k hk
    simp only [companion_gate]
    exact (h.1.1 k hk).comp ((measurable_diagonal P σ₀ σ).prodMap measurable_id)
  · intro j
    have hj := h.1.2 j
    simp only [Program.companion]
    cases e : P.scalar j with
    | map => trivial
    | moment ψ =>
      rw [e] at hj
      change Measurable fun x : Row (P.time j) × Row L =>
        ψ (diagonal P σ₀ σ (P.mask (P.momentClass j) x.1), prior j x.2)
      simp only [diagonal_mask]
      exact (show Measurable (P.classTest (P.momentClass j) (momentTest j ψ)) from hj).comp
        ((measurable_diagonal P σ₀ σ).prodMap measurable_id)
  · intro j
    have hj := h.2 j
    simp only [Program.companion]
    cases e : P.scalar j <;> rw [e] at hj <;> exact hj

private lemma companion_law_succ (σ₀ σ : Fin M → ℝ) (hσ : ∀ m, 0 < σ m)
    (hB : P.jointBorel K) {k : ℕ} (hk : k < K)
    (hl : ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).law.map (diagonal P σ₀ σ) =
      (P.pop (sourceScales P σ) k).law)
    (ht : ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).θ =
      (P.pop (sourceScales P σ) k).θ) :
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) (k+1)).law.map (diagonal P σ₀ σ) =
      (P.pop (sourceScales P σ) (k+1)).law := by
  let A := P.companion σ₀ σ
  let p := sourceScales P σ
  let q := companionScales P σ₀ σ
  let d := multiplier P σ₀ σ
  let D := diagonal P σ₀ σ (k := k)
  let μ := (A.pop q k).law
  let ν := (P.pop p k).law
  let X := stepRow P.mat P.tr p.σ (P.freeze p) p.γ ν
  let Y := stepRow A.mat A.tr q.σ (A.freeze q) q.γ μ
  have hd (i : ℕ) : 0 < d i := by
    unfold d multiplier
    split
    · exact hσ _
    · exact one_pos
  have hc (i j : ℕ) (h : cls P.mat P.tr i = cls P.mat P.tr j) : d i = d j := by
    obtain ⟨hm, he⟩ := (cls_eq_iff P.mat P.tr).1 h
    simp only [d, multiplier, hm, he]
  have he (u : Row k) (i : ℕ) : eg (D u) i = d i * eg u i := by
    unfold eg
    split
    · exact diagonal_apply P σ₀ σ u _
    · rw [mul_zero]
  have hm (i : ℕ) : Measurable (inp p.σ (P.freeze p) k i) := by
    by_cases hi : i ≤ k
    · simp_rw [show inp p.σ (P.freeze p) k i =
          fun u => p.σ i * P.gate i (GenX.restrRow hi u) (P.pop p k).θ from
          funext (frozen_window_inputAt p hi)]
      exact ((hB.1.1 i (hi.trans_lt hk)).comp
        ((GenX.measurable_restrRow hi).prodMk measurable_const)).const_mul _
    · unfold inp
      simp only [dite_eq_right hi]
      exact measurable_const
  have hi (u : Row k) (i : ℕ) :
      inp p.σ (P.freeze p) k i (D u) = d i * inp q.σ (A.freeze q) k i u := by
    by_cases h : i ≤ k
    · have hs : p.σ i = d i * q.σ i := by
        by_cases htr : P.tr i = true ∧ σ₀ (P.mat i) = 0
        · simp [p, d, q, multiplier, companionScales, sourceScales, htr.1, htr.2]
        · simp only [d, q, p, multiplier, companionScales, ite_eq_right htr, one_mul]
      rw [frozen_window_inputAt p h, frozen_window_inputAt q h, companion_gate, ht, hs, mul_assoc]
      rfl
    · simp [inp, h]
  have hD : Measurable D := measurable_diagonal P σ₀ σ
  have hstep : diagonal P σ₀ σ ∘ Y = X ∘ Prod.map D id := by
    funext w i
    refine Fin.lastCases ?_ (fun a => ?_) i
    · rw [Function.comp_apply, diagonal_apply]
      exact (stepRow_rescale P.mat P.tr p.σ q.σ p.γ d hd hc (P.freeze p) (A.freeze q)
        μ ν D hD he hl hm hi w.1 w.2).symm
    · simp only [Function.comp_apply, X, Y, stepRow, Prod.map, diagonal_apply, Fin.snoc_castSucc]
      exact (diagonal_apply P σ₀ σ w.1 a).symm
  have hA := companion_borel P σ₀ σ hB
  letI : IsProbabilityMeasure μ := population_probability hA hk.le
  have hX : Measurable X := measurable_population_step hB hk
  have hY : Measurable Y := measurable_population_step hA hk
  have hprod : (μ.prod (ProbabilityTheory.gaussianReal 0 1)).map (Prod.map D id) =
      ν.prod (ProbabilityTheory.gaussianReal 0 1) := by
    rw [← Measure.map_prod_map _ _ hD measurable_id, Measure.map_id, hl]
  rw [population_step_law, population_step_law]
  change ((μ.prod (ProbabilityTheory.gaussianReal 0 1)).map Y).map (diagonal P σ₀ σ) =
    (ν.prod (ProbabilityTheory.gaussianReal 0 1)).map X
  rw [Measure.map_map (measurable_diagonal P σ₀ σ) hY, hstep,
    ← Measure.map_map hX (hD.prodMap measurable_id), hprod]

private lemma companion_scalar_read (σ₀ σ : Fin M → ℝ) (hB : P.jointBorel K)
    {k : ℕ} (j : Fin L) (hj : P.time j = k)
    (hl : ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).law.map (diagonal P σ₀ σ) =
      (P.pop (sourceScales P σ) k).law)
    (hz : ∀ i < j, ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).θ i =
      (P.pop (sourceScales P σ) k).θ i) :
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).θ j =
      (P.pop (sourceScales P σ) k).θ j := by
  subst k
  let q := companionScales P σ₀ σ
  let p := sourceScales P σ
  have he : prior j ((P.companion σ₀ σ).pop q (P.time j)).θ = prior j (P.pop p (P.time j)).θ :=
    funext fun i => hz (Fin.castLT i (i.isLt.trans j.isLt)) i.isLt
  erw [population_read (P.companion σ₀ σ) q j rfl, population_read P p j rfl,
    companion_read P σ₀ σ j, he]
  have hb := hB.1.2 j
  cases es : P.scalar j with
  | map => rfl
  | moment ψ =>
    rw [es] at hb
    have hm : Measurable (P.classTest (P.momentClass j) (momentTest j ψ)) := hb
    have hm' := hm.comp ((measurable_id (α := Row (P.time j))).prodMk
      (measurable_const (a := (P.pop p (P.time j)).θ)))
    change (∫ u, ψ (diagonal P σ₀ σ (P.mask (P.momentClass j) u),
        prior j (P.pop p (P.time j)).θ) ∂((P.companion σ₀ σ).pop q (P.time j)).law) =
      ∫ u, ψ (P.mask (P.momentClass j) u, prior j (P.pop p (P.time j)).θ) ∂(P.pop p (P.time j)).law
    simp only [diagonal_mask]
    rw [← hl]
    exact (integral_map (measurable_diagonal P σ₀ σ).aemeasurable hm'.aestronglyMeasurable).symm

/-- Positive diagonal conjugation preserves the Gaussian population step and scalar block. -/
lemma companion_step_identify (σ₀ σ : Fin M → ℝ) (hσ : ∀ m, 0 < σ m)
    (h : P.scalarRegular (sourceScales P σ) K ∧
      P.integrands (fun k g => Measurable g ∧ PolyBounded (fun u => g (u, (P.pop (sourceScales P σ) k).θ))) K) :
    ∀ k ≤ K,
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).law.map (diagonal P σ₀ σ) =
      (P.pop (sourceScales P σ) k).law ∧
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).θ = (P.pop (sourceScales P σ) k).θ := by
  have hB : P.jointBorel K := by
    refine ⟨⟨fun k hk => (h.2.1 k hk).1, ?_⟩, ?_⟩
    · intro j
      have hj := h.2.2 j
      cases e : P.scalar j with
      | map => trivial
      | moment =>
        rw [e] at hj
        exact hj.1
    · intro j
      have hj := h.1.2 j
      cases e : P.scalar j with
      | map =>
        rw [e] at hj
        exact hj.1
      | moment => trivial
  let A := P.companion σ₀ σ
  let p := sourceScales P σ
  let q := companionScales P σ₀ σ
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    intro hk
    have hl : (A.pop q k).law.map (diagonal P σ₀ σ) = (P.pop p k).law := by
      cases k with
      | zero =>
        change (Measure.dirac (Fin.elim0 : Row 0)).map (diagonal P σ₀ σ) = Measure.dirac Fin.elim0
        rw [Measure.map_dirac, Subsingleton.elim (diagonal P σ₀ σ Fin.elim0) Fin.elim0]
      | succ k =>
        obtain ⟨hl, ht⟩ := ih k (Nat.lt_succ_self k) (Nat.le_of_succ_le hk)
        exact companion_law_succ P σ₀ σ hσ hB hk hl ht
    refine ⟨hl, ?_⟩
    funext j
    induction j using WellFoundedLT.induction with
    | ind j hj =>
      rcases lt_trichotomy (P.time j) k with ht | ht | ht
      · rw [windowPopulation_slot_preserved (P := A) q ht.le j le_rfl, windowPopulation_slot_preserved p ht.le j le_rfl]
        exact congrFun (ih _ ht (ht.le.trans hk)).2 j
      · exact companion_scalar_read P σ₀ σ hB j ht hl hj
      · rw [windowPopulation_future_zero (P := A) q j ht, windowPopulation_future_zero p _ ht]

/-- P449 7.3B: exact positive-scale identification for each prefix and its scalar vector. -/
theorem vardim_companion_identify (σ₀ σ : Fin M → ℝ) (hσ : ∀ m, 0 < σ m)
    (h : P.scalarRegular (sourceScales P σ) K ∧
      P.integrands (fun k g => Measurable g ∧ PolyBounded (fun u => g (u, (P.pop (sourceScales P σ) k).θ))) K) :
    ∀ k ≤ K,
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).law.map (diagonal P σ₀ σ) =
      (P.pop (sourceScales P σ) k).law ∧
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).θ = (P.pop (sourceScales P σ) k).θ :=
  companion_step_identify P σ₀ σ hσ h

#print axioms vardim_companion_identify

end TensorEngine.BorelFeedback.VarDim
