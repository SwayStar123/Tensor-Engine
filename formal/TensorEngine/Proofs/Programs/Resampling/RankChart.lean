/- Gaussian preimages of resampled rows outside the exceptional columns. -/
import TensorEngine.Proofs.Programs.Resampling.Spec
import TensorEngine.Proofs.Programs.Resampling.FreshColumn
import TensorEngine.Proofs.Programs.Resampling.ColumnDensity
import TensorEngine.Proofs.Programs.Resampling.StageLaws

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open NonSmooth

variable {M : ℕ} (p : Spec M) {n : ℕ}

/-- Solve the starred affine coordinate when its pivot is nonzero. -/
def chartCoordinate (i : Fin n) (k : ℕ) (E : Fin n → Fin k → ℝ)
    (y : Fin k → ℝ) (c : Fin n → ℝ) : ℝ :=
  if p.pivotStar k = 0 then c i
  else (NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i E c -
    p.row (k+1) (Fin.snoc y 0) (Fin.last k)) / p.pivotStar k

/-- At a nondegenerate limit coordinate, the fresh entry must move the resampled coordinate. -/
def chartGood (i : Fin n) (k : ℕ) : Set (Fin n → Fin k → ℝ) :=
  {E | k < p.K ∧ (p.pivotStar k ≠ 0 →
    NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i E (Function.update 0 i 1) ≠
    NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i E (Function.update 0 i 0))}

/-- Exclude prior bad columns, zero fresh slopes, broken exact relations and exceptional limit rows. -/
def chartBad (β : ℕ → ℕ → ℝ) : (k : ℕ) → Set (Fin n → Fin k → ℝ)
  | 0 => ∅
  | k + 1 => {E | initCol E ∈ chartBad β k ∨ ∃ i, initCol E ∉ chartGood p i k ∨
      (p.pivotStar k = 0 ∧
        ¬ RelAt p.mat p.tr β k (resGen p.mat p.tr (xM p.σ p.φ p.ψ) (k+1) E i)) ∨
      (p.pivotStar k = 0 ∧ ¬ RelAt p.mat p.tr β k
        (p.row (k+1) (colRow (chartCoordinate p i) (k+1) E)))}

lemma pivotStar_last (k : ℕ) : pg (p.star (k+1)) 0 k k = p.pivotStar k := by
  change pg (growP (p.star k) (newRowStar p.mat p.tr p.σ p.φ p.ψ p.K k (p.star k))) 0 k k = _
  rw [pg_growP_new _ _ 0 (Nat.lt_succ_self k)] <;> rfl

private lemma row_snoc (k : ℕ) (y : Fin k → ℝ) (x : ℝ) :
    p.row (k+1) (Fin.snoc y x) = Fin.snoc (p.row k y)
      (p.row (k+1) (Fin.snoc y 0) (Fin.last k) + p.pivotStar k * x) := by
  have hrest : restP (p.star (k+1)) = p.star k := restP_growP _ _
  funext j
  refine Fin.lastCases ?_ (fun b => ?_) j
  · rw [Fin.snoc_last]
    have h := zG_update_self p.mat p.tr p.σ p.φ (p.star (k+1)) (Fin.snoc y 0) (Fin.last k) x
    rw [Fin.update_snoc_last, Fin.snoc_last, sub_zero] at h
    change p.row (k+1) (Fin.snoc y x) (Fin.last k) =
      p.row (k+1) (Fin.snoc y 0) (Fin.last k) + pg (p.star (k+1)) 0 k k * x at h
    rwa [pivotStar_last] at h
  · rw [Fin.snoc_castSucc]
    have h := congrFun (init_zGM p.mat p.tr p.σ p.φ (p.star (k+1)) (Fin.snoc y x)) b
    rw [Fin.init_snoc, hrest] at h
    exact h

/-- Each constructed row maps back to the executed row outside the chart failure set. -/
lemma chartRow_exact (β : ℕ → ℕ → ℝ) {u : ℕ} (hu : u ≤ p.K)
    (E : Fin n → Fin u → ℝ) (hE : E ∉ chartBad (n := n) p β u) (i : Fin n) :
    p.row u (colRow (chartCoordinate p i) u E) = resGen p.mat p.tr (xM p.σ p.φ p.ψ) u E i := by
  induction u with
  | zero => exact funext fun j => j.elim0
  | succ k ih =>
    simp only [chartBad, Set.mem_ofPred_eq, not_or, not_exists] at hE
    obtain ⟨hprev, hi⟩ := hE
    obtain ⟨_, hR, hL⟩ := hi i
    let y := colRow (chartCoordinate p i) k (initCol E)
    let c : Fin n → ℝ := fun j => E j (Fin.last k)
    let x := chartCoordinate p i k (initCol E) y c
    have hcol : colRow (chartCoordinate p i) (k+1) E = Fin.snoc y x := rfl
    have hy := ih (Nat.le_of_succ_le hu) (initCol E) hprev
    have hres := resGen_snoc (mat := p.mat) (tr := p.tr) (K := p.K)
      (φ := p.φ) (ψ := p.ψ) p.σ hu E i
    rw [hcol, row_snoc, hy, hres]
    congr 1
    by_cases h0 : p.pivotStar k = 0
    · have hleft := not_not.mp (not_and.1 hL h0)
      rw [hcol, row_snoc, hy, relAt_snoc] at hleft
      have hright := not_not.mp (not_and.1 hR h0)
      rw [hres, relAt_snoc] at hright
      exact hleft.trans hright.symm
    · dsimp [x]
      simp only [chartCoordinate, ite_eq_right h0]
      field_simp [h0] <;> ring

private lemma chart_newCoord_measurable (hA : p.Global) (k : ℕ) (i : Fin n) :
    Measurable fun x : (Fin n → Fin k → ℝ) × (Fin n → ℝ) =>
      NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i x.1 x.2 :=
  (measurable_pi_apply _).comp ((measurable_pi_apply i).comp
    ((measurable_resGen p.mat p.tr _ (meas_xM_A p.σ hA.1 hA.2.1) (k+1)).comp (measurable_snocCol n k)))

/-- The triangular chart is Borel in its three arguments. -/
lemma chartCoordinate_measurable (hA : p.Global) (i : Fin n) (k : ℕ) :
    Measurable fun x : (Fin n → Fin k → ℝ) × (Fin k → ℝ) × (Fin n → ℝ) =>
      chartCoordinate p i k x.1 x.2.1 x.2.2 := by
  unfold chartCoordinate
  by_cases h0 : p.pivotStar k = 0
  · simp only [h0, if_true]
    exact (measurable_pi_apply i).comp (measurable_snd.comp measurable_snd)
  · simp only [h0, if_false]
    have hb : Measurable fun y : Fin k → ℝ => p.row (k+1) (Fin.snoc y 0) (Fin.last k) :=
      (measurable_stG p.mat p.tr p.σ p.φ (fun a m => measurable_of_stacked_right (hA.1 a) m)
        (k+1) (p.star (k+1)) (Fin.last k) 0).comp (continuous_id.finSnoc continuous_const).measurable
    exact (((chart_newCoord_measurable p hA k i).comp
      (measurable_fst.prodMk (measurable_snd.comp measurable_snd))).sub
      (hb.comp (measurable_fst.comp measurable_snd))).div_const _

set_option maxHeartbeats 1000000 in
lemma chartGood_measurable (hA : p.Global) (i : Fin n) (k : ℕ) :
    MeasurableSet (chartGood p i k) := by
  let F (c : Fin n → ℝ) (E : Fin n → Fin k → ℝ) :=
    NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i E c
  have hF (c : Fin n → ℝ) : Measurable (F c) := by
    have hpair : Measurable fun E : Fin n → Fin k → ℝ => (E, c) :=
      measurable_id.prodMk measurable_const
    change Measurable ((fun x : (Fin n → Fin k → ℝ) × (Fin n → ℝ) =>
      NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i x.1 x.2) ∘
      (fun E : Fin n → Fin k → ℝ => (E, c)))
    exact (chart_newCoord_measurable p hA k i).comp hpair
  by_cases hk : k < p.K
  · by_cases h0 : p.pivotStar k = 0
    · rw [show chartGood p i k = Set.univ from Set.eq_univ_of_forall fun _ =>
        ⟨hk, fun h => (h h0).elim⟩]
      exact MeasurableSet.univ
    · let A : Set (Fin n → Fin k → ℝ) :=
        {E | F (Function.update 0 i 1) E ≠ F (Function.update 0 i 0) E}
      have heq : chartGood p i k = A := by
        ext E
        exact ⟨fun h => h.2 h0, fun h => ⟨hk, fun _ => h⟩⟩
      rw [heq]
      exact (measurableSet_eq_fun (hF _) (hF _)).compl
  · rw [show chartGood p i k = ∅ from Set.eq_empty_of_forall_notMem fun _ h => hk h.1]
    exact MeasurableSet.empty

/-- The good-column predicate guarantees a nonzero affine slope on a fresh entry. -/
lemma chartCoordinate_affine (i : Fin n) (k : ℕ) (E : Fin n → Fin k → ℝ)
    (hE : E ∈ chartGood p i k) (y : Fin k → ℝ) :
    ∃ j : Fin n, ∀ c : Fin n → ℝ, ∃ a b : ℝ, a ≠ 0 ∧
      ∀ x, chartCoordinate p i k E y (Function.update c j x) = a * x + b := by
  refine ⟨i, fun c => ?_⟩
  obtain ⟨hk, hs⟩ := hE
  unfold chartCoordinate
  by_cases h0 : p.pivotStar k = 0
  · exact ⟨1, 0, one_ne_zero, fun x => by simp [h0]⟩
  · have hu := fun c x => newCoord_update p.mat p.tr p.σ p.φ p.ψ hk i E c x
    let a := pivHat p.mat p.tr p.σ p.φ p.ψ p.K k E * (1 - oppMass p.mat p.tr p.σ p.φ p.ψ p.K k E i)
    have ha : a ≠ 0 := by
      have hn := hs h0
      rw [hu 0 1] at hn
      change NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i E (Function.update 0 i 0) +
        a * 1 ≠ NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i E (Function.update 0 i 0) at hn
      intro hz
      exact hn (by simp only [hz, zero_mul, add_zero])
    refine ⟨a / p.pivotStar k, (NonSmooth.newCoord p.mat p.tr p.σ p.φ p.ψ k i E (Function.update c i 0) -
      p.row (k+1) (Fin.snoc y 0) (Fin.last k)) / p.pivotStar k, div_ne_zero ha h0, fun x => ?_⟩
    simp only [if_neg h0, hu c x, a]
    ring

lemma chart_allGood (β : ℕ → ℕ → ℝ) (i : Fin n) :
    ∀ k (E : Fin n → Fin k → ℝ), E ∉ chartBad p β k → E ∈ allGood (chartGood p i) k
  | 0, _, _ => Set.mem_univ _
  | k+1, E, hE => by
    simp only [chartBad, Set.mem_ofPred_eq, not_or, not_exists] at hE
    exact ⟨chart_allGood β i k _ hE.1, not_not.mp (hE.2 i).1⟩

/-- Null sets are avoided on all good columns, independently of the chart relation exclusions. -/
lemma chartRow_null_good (hA : p.Global) (i : Fin n) (u : ℕ)
    (N : Set (Fin u → ℝ)) (hN : MeasurableSet N) (hnull : stdPi u N = 0) :
    Limits.weightLaw n u {E | E ∈ allGood (chartGood p i) u ∧ colRow (chartCoordinate p i) u E ∈ N} = 0 :=
  colRow_null (chartCoordinate_measurable p hA i) (chartGood_measurable p hA i)
    (chartCoordinate_affine p i) u N hN hnull

/-- Outside the complete chart exception we can apply the good-column null estimate. -/
lemma chartRow_null (hA : p.Global) (β : ℕ → ℕ → ℝ) (u : ℕ)
    (i : Fin n) (N : Set (Fin u → ℝ)) (hN : MeasurableSet N) (hnull : stdPi u N = 0) :
    Limits.weightLaw n u {E | E ∉ chartBad (n := n) p β u ∧ colRow (chartCoordinate p i) u E ∈ N} = 0 := by
  have hsub : {E | E ∉ chartBad (n := n) p β u ∧ colRow (chartCoordinate p i) u E ∈ N} ⊆
      {E | E ∈ allGood (chartGood p i) u ∧ colRow (chartCoordinate p i) u E ∈ N} := by
    intro E hE
    exact ⟨chart_allGood p β i u E hE.1, hE.2⟩
  exact le_antisymm ((measure_mono hsub).trans_eq (chartRow_null_good p hA i u N hN hnull)) bot_le

end TensorEngine.Programs.GenX.ParamControlled
