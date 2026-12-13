import TensorEngine.Proofs.DyckTower.Hermite
import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic
import TensorEngine.Proofs.Programs.Measurable.Moments

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable

variable {M K : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {φ : (j : ℕ) → Row j → ℝ}

/-- Simple use through K: no orientation occurs twice. -/
def Once (mat : ℕ → Fin M) (tr : ℕ → Bool) (K : ℕ) :=
  ∀ j < K, ∀ i < j, cls mat tr i ≠ cls mat tr j

/-- Convention II population, allowing even arbitrary edge factors. -/
abbrev law (mat : ℕ → Fin M) (tr : ℕ → Bool) (φ : (j : ℕ) → Row j → ℝ) (γ : ℕ → ℝ) :=
  limLaw mat tr 1 φ γ

/-- The pivot used at a first use or return, and as D at a later return. -/
def pivot (mat : ℕ → Fin M) (tr : ℕ → Bool) (φ : (j : ℕ) → Row j → ℝ) (γ : ℕ → ℝ) (j : ℕ) :=
  qStar mat tr 1 φ (law mat tr φ γ j)

lemma pivot_program {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] (P : Program C M 0) (γ : ℕ → ℝ) (j : ℕ) :
    P.pivot ⟨1, γ⟩ j = pivot P.mat P.tr (fun i u => P.gate i u 0) γ j := by
  let f := fun i u => P.gate i u 0
  have he : P.freeze ⟨1, γ⟩ = f := funext (moment_free_freeze P _)
  rw [Program.pivot, pop_law_of_frozen P _ f (fun _ _ => by rw [he]), he]
  rfl

lemma Once.initial (hs : Once mat tr K) {j : ℕ} (hj : j < K)
    (φ : (j : ℕ) → Row j → ℝ) (ν : Measure (Row j)) :
    retained mat tr 1 φ ν (cls mat tr j) = ∅ :=
  eq_empty_iff_forall_notMem.mpr fun i hi => hs j hj i (mem_retained_iff.mp hi).1
    (mem_retained_iff.mp hi).2.1

lemma Once.unique (hs : Once mat tr K) {i j : ℕ} (hi : i < K) (hj : j < K)
    (he : cls mat tr i = cls mat tr j) : i = j :=
  le_antisymm (le_of_not_gt fun h => hs i hi j h he.symm) (le_of_not_gt fun h => hs j hj i h he)

lemma Once.opening (hs : Once mat tr K) {i j : ℕ} (hj : j < K) (hi : i < j)
    (ho : cls mat tr i = oppClass mat tr j) (t : ℕ) (ht : t < i) (hm : mat t = mat i) : False := by
  obtain ⟨hm',ht'⟩ := (cls_eq_opp_iff ..).mp ho
  have hne : tr t ≠ tr i := fun h => hs i (hi.trans hj) t ht ((cls_eq_iff ..).mpr ⟨hm,h⟩)
  apply hs j hj t (ht.trans hi)
  exact (cls_eq_iff ..).mpr ⟨hm.trans hm',by cases h : tr i <;> simp [h] at hne ht' <;> simp [hne,ht']⟩

lemma pivot_eq (hs : Once mat tr K) {j : ℕ} (hj : j < K) (φ : (j : ℕ) → Row j → ℝ) (γ : ℕ → ℝ) :
    pivot mat tr φ γ j = ∫ u, φ j u ^ 2 ∂law mat tr φ γ j := by
  simp [pivot, qStar, resStar, hs.initial hj, inp]

lemma sqInt (hm : ∀ i, Measurable (φ i)) (hp : ∀ i, PolyBounded (φ i)) {j : ℕ} {f : Row j → ℝ}
    (hf : Measurable f) (hb : PolyBounded f) (γ : ℕ → ℝ) :
    Integrable (fun u => f u ^ 2) (law mat tr φ γ j) :=
  (polyMoments_limLaw hm hp j).integrable (hf.pow_const 2).aestronglyMeasurable
    (by simpa only [sq] using hb.mul hb)

open Polynomial

/-- Recursive top-coefficient form of a nonzero polynomial after deleting zero coordinates. -/
inductive Leading : {j : ℕ} → (Row j → ℝ) → Prop
  | base {f : Row 0 → ℝ} (h : f Fin.elim0 ≠ 0) : Leading f
  | step {j : ℕ} {f : Row (j+1) → ℝ} (m : ℕ) (p : Row j → ℝ[X])
      (hd : ∀ u, (p u).natDegree ≤ m)
      (he : ∀ u x, f (Fin.snoc u x) = (p u).eval x)
      (hm : Measurable fun u => (p u).coeff m)
      (hb : PolyBounded fun u => (p u).coeff m)
      (ht : Leading fun u => (p u).coeff m) : Leading f

private lemma uniformEnergy (hm : ∀ i, Measurable (φ i)) (hp : ∀ i, PolyBounded (φ i))
    {c : ℝ} (hc : 0 < c) {j : ℕ} {f : Row j → ℝ} (hl : Leading f)
    (hf : Measurable f) (hb : PolyBounded f)
    (hq : ∀ γ i, i < j → c ≤ pivot mat tr φ γ i) :
    ∃ b : ℝ, 0 < b ∧ ∀ γ, b ≤ ∫ u, f u ^ 2 ∂law mat tr φ γ j := by
  induction hl with
  | @base f h =>
    exact ⟨_, sq_pos_of_ne_zero h, fun γ => by simp [law, limLaw]⟩
  | @step j f m p hd he hcm hcb _ ih =>
    obtain ⟨b,hb',ih'⟩ := ih hcm hcb fun γ i hi => hq γ i (by omega)
    refine ⟨b * m.factorial * c^m, by positivity, fun γ => ?_⟩
    let μ := law mat tr φ γ j
    have : IsProbabilityMeasure μ := isProbabilityMeasure_limLaw hm j
    let S := stepRow mat tr 1 φ γ μ
    have hs : Measurable S := measurable_stepRow hm μ
    have hi : Integrable (fun u => f u ^ 2) ((μ.prod (gaussianReal 0 1)).map S) :=
      sqInt hm hp hf hb γ
    have hi' : Integrable (fun x => f (S x)^2) (μ.prod (gaussianReal 0 1)) :=
      (integrable_map_measure hi.aestronglyMeasurable hs.aemeasurable).mp hi
    change _ ≤ ∫ u, f u ^ 2 ∂(μ.prod (gaussianReal 0 1)).map S
    rw [integral_map hs.aemeasurable hi.aestronglyMeasurable, integral_prod _ hi']
    apply le_trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_right (ih' γ) (Nat.cast_nonneg m.factorial)) (pow_nonneg hc.le m))
    rw [← integral_mul_const, ← integral_mul_const]
    apply integral_mono (((sqInt hm hp hcm hcb γ).mul_const _).mul_const _) hi'.integral_prod_left
    intro u
    have h := hq γ j (Nat.lt_succ_self j)
    apply le_trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hc.le h m)
      (show 0 ≤ (p u).coeff m ^ 2 * m.factorial by positivity))
    simpa only [S, stepRow, he, pivot, μ] using
      shiftedEnergy m (p u) (hd u) (meanStar mat tr 1 φ γ μ u) _ (hc.trans_le h)

/-- P479 Lemma 2(2′)(a): one constant works simultaneously for every profile and positive step. -/
theorem polynomial_pivot_floor (hs : Once mat tr K) (hm : ∀ i, Measurable (φ i))
    (hp : ∀ i, PolyBounded (φ i)) (hl : ∀ j < K, Leading (φ j)) :
    ∃ c : ℝ, 0 < c ∧ ∀ γ j, j < K → c ≤ pivot mat tr φ γ j := by
  induction K with
  | zero => exact ⟨1, one_pos, fun _ _ h => (Nat.not_lt_zero _ h).elim⟩
  | succ k ih =>
    obtain ⟨c,hc,h⟩ := ih (fun i hi => hs i (by omega)) fun i hi => hl i (by omega)
    obtain ⟨b,hb,h'⟩ := uniformEnergy hm hp hc (hl k (by omega)) (hm k) (hp k) h
    refine ⟨min c b, lt_min hc hb, fun γ j hj => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hlt | rfl
    · exact (min_le_left ..).trans (h γ j hlt)
    rw [pivot_eq hs hj]
    exact (min_le_right ..).trans (h' γ)

end TensorEngine.BorelFeedback.VarDim.Tower
