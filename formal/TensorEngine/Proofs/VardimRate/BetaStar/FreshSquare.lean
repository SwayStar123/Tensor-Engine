-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.SpikeExecution
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianMatrixRows

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

private theorem fin_transport_inverse (n : C → ℕ) {a b : C} (e : a = b) (i : Fin (n b)) :
    (e ▸ (e.symm ▸ i : Fin (n a)) : Fin (n b)) = i := by
  cases e
  rfl

/-- A square seed's dependent indices are just one matrix tag and two class coordinates. -/
def squareIndex (S : Spec C) (n : C → ℕ) (c : C)
    (hs : ∀ m, S.source m = c) (ht : ∀ m, S.target m = c) :
    Programs.Idx S.M (n c) ≃ WIdx S n where
  toFun i := ⟨i.1, (ht i.1).symm ▸ i.2.1, (hs i.1).symm ▸ i.2.2⟩
  invFun i := ⟨i.1, ht i.1 ▸ i.2.1, hs i.1 ▸ i.2.2⟩
  left_inv := by
    rintro ⟨m,i,j⟩
    exact congrArg (Prod.mk m) (Prod.ext (fin_transport_inverse n (ht m) i)
      (fin_transport_inverse n (hs m) j))
  right_inv := by
    rintro ⟨m,i,j⟩
    exact congrArg (Sigma.mk m) (Prod.ext (fin_transport_inverse n (ht m).symm i)
      (fin_transport_inverse n (hs m).symm j))

/-- Replace one square matrix, holding the other independent seed entries fixed. -/
def replaceSquare (S : Spec C) (n : C → ℕ) (c : C)
    (hs : ∀ m, S.source m = c) (ht : ∀ m, S.target m = c) (m : Fin S.M)
    (W : WIdx S n → ℝ) (A : Matrix (Fin (n c)) (Fin (n c)) ℝ) : WIdx S n → ℝ :=
  fun i => if i.1 = m then A (ht i.1 ▸ i.2.1) (hs i.1 ▸ i.2.2) else W i

theorem replaceSquare_block (S : Spec C) (n : C → ℕ) (c : C)
    (hs : ∀ m, S.source m = c) (ht : ∀ m, S.target m = c) (m : Fin S.M)
    (W : WIdx S n → ℝ) (A : Matrix (Fin (n c)) (Fin (n c)) ℝ) :
    ∀ i j, matrix S (replaceSquare S n c hs ht m W A) m i j =
      A (ht m ▸ i) (hs m ▸ j) := by intro i j; simp [matrix,replaceSquare]

/-- Replacing a fresh square matrix cannot change any earlier executed row. -/
theorem replaceSquare_prefix (S : Spec C) (n : C → ℕ) (c : C)
    (hs : ∀ m, S.source m = c) (ht : ∀ m, S.target m = c) (m : Fin S.M)
    (W : WIdx S n → ℝ) (A : Matrix (Fin (n c)) (Fin (n c)) ℝ)
    (k : ℕ) (hfresh : ∀ j < k, S.mat j ≠ m) :
    execute S n (replaceSquare S n c hs ht m W A) k = execute S n W k := by
  refine execute_eq_of_weights_agree S n _ _ k fun j hj => ?_
  funext i l
  simp [matrix,replaceSquare,hfresh j hj]

/-- A fixed lower bound after a fresh square-block draw multiplies the probability of its prefix event. -/
theorem fresh_square_section_lower (S : Spec C) (n : C → ℕ) (c : C)
    (hs : ∀ m, S.source m = c) (ht : ∀ m, S.target m = c) (m : Fin S.M)
    {E F : Set (WIdx S n → ℝ)} (hE : MeasurableSet E) (hF : MeasurableSet F)
    (hstable : ∀ W A, replaceSquare S n c hs ht m W A ∈ E ↔ W ∈ E)
    (b : ℝ≥0∞) (hsection : ∀ W ∈ E, b ≤ (Programs.Univ.blockLaw (gaussianReal 0 1) (n c))
      ((replaceSquare S n c hs ht m W) ⁻¹' F)) :
    b*law S n E ≤ law S n F := by
  let I := Programs.Idx S.M (n c)
  let e := squareIndex S n c hs ht
  let A := Matrix (Fin (n c)) (Fin (n c)) ℝ
  let H := Programs.Univ.Rest S.M (n c) m → ℝ
  let μ := Programs.Univ.restLaw (gaussianReal 0 1) S.M (n c) m
  let ν := Programs.Univ.blockLaw (gaussianReal 0 1) (n c)
  let Re (W : WIdx S n → ℝ) := fun i : I => W (e i)
  have hRe : MeasurePreserving Re (law S n) (Programs.Univ.iidLaw (gaussianReal 0 1) S.M (n c)) :=
    ⟨Measurable.of_eval fun i => measurable_pi_apply _,Programs.stdG_map_comp e.injective⟩
  let splitW (W : WIdx S n → ℝ) : H × A :=
    (Programs.Univ.splitEquiv m (Re W)).swap
  have hspl : MeasurePreserving splitW (law S n) (μ.prod ν) :=
    Measure.measurePreserving_swap.comp ((Programs.Univ.measurePreserving_split (gaussianReal 0 1) m).comp hRe)
  let merge (w : H × A) : WIdx S n → ℝ := fun i => Programs.Univ.join m w.2 w.1 (e.symm i)
  have hm : Measurable merge := by
    refine Measurable.of_eval fun i => ?_
    by_cases hi : (e.symm i).1 = m
    · simp only [merge,Programs.Univ.join,dif_pos hi]
      exact ((measurable_pi_apply (e.symm i).2.2).comp
        (measurable_pi_apply (e.symm i).2.1)).comp (measurable_snd : Measurable (Prod.snd : H × A → A))
    · simp only [merge,Programs.Univ.join,dif_neg hi]
      exact (measurable_pi_apply _).comp measurable_fst
  have hmerge (W : WIdx S n → ℝ) : merge (splitW W) = W := by
    funext j
    have hh : Programs.Univ.join m (splitW W).2 (splitW W).1 = Re W := by
      let q := Programs.Univ.splitEquiv m (Re W)
      change Programs.Univ.join m q.1 q.2 = Re W
      exact (Programs.Univ.splitEquiv_symm_apply m q.1 q.2).symm.trans
        ((Programs.Univ.splitEquiv m).left_inv (Re W))
    exact (congrFun hh (e.symm j)).trans (congrArg W (e.apply_symm_apply j))
  have hrep (u : H) (a : A) :
      replaceSquare S n c hs ht m (merge (u,0)) a = merge (u,a) := by
    funext i
    by_cases hi : i.1 = m
    · simp [replaceSquare,merge,Programs.Univ.join,e,squareIndex,hi]
    · simp [replaceSquare,merge,Programs.Univ.join,e,squareIndex,hi]
  let E₀ : Set H := {u | merge (u,0) ∈ E}
  let F₀ : Set (H × A) := merge ⁻¹' F
  have hE₀ : MeasurableSet E₀ := hE.preimage (hm.comp (measurable_id.prodMk measurable_const))
  have hF₀ : MeasurableSet F₀ := hF.preimage hm
  have hsection' (u : H) (hu : u ∈ E₀) : b ≤ ν ((fun a => (u,a)) ⁻¹' F₀) := by
    have he : ((fun a : A => (u,a)) ⁻¹' F₀) = (replaceSquare S n c hs ht m (merge (u,0))) ⁻¹' F := by
      ext a
      change merge (u,a) ∈ F ↔ replaceSquare S n c hs ht m (merge (u,0)) a ∈ F
      rw [hrep]
    exact (hsection (merge (u,0)) hu).trans_eq (congrArg ν he.symm)
  have hProd := product_section_lower μ ν hE₀ hF₀ b hsection'
  have heqF : law S n F = (μ.prod ν) F₀ := by
    have he : splitW ⁻¹' F₀ = F := by
      ext W
      change merge (splitW W) ∈ F ↔ W ∈ F
      rw [hmerge]
    calc
      _ = law S n (splitW ⁻¹' F₀) := congrArg (law S n) he.symm
      _ = _ := hspl.measure_preimage hF₀.nullMeasurableSet
  have heqE : law S n E = μ E₀ := by
    have he : (Prod.fst ∘ splitW) ⁻¹' E₀ = E := by
      ext W
      change merge ((splitW W).1,0) ∈ E ↔ W ∈ E
      rw [← hstable _ (splitW W).2,hrep,Prod.mk.eta,hmerge]
    calc
      _ = law S n ((Prod.fst ∘ splitW) ⁻¹' E₀) := congrArg (law S n) he.symm
      _ = _ := ((measurePreserving_fst (μ := μ) (ν := ν)).comp hspl).measure_preimage
        hE₀.nullMeasurableSet
  rw [heqF,heqE,mul_comm]
  exact hProd

end TensorEngine.VardimReal.BetaStar
