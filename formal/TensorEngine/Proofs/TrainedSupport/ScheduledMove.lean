/- Even registers of the scheduled tape. Only the displacement is
   uniformly bounded; the retained draw acts on the current input. -/
import TensorEngine.Proofs.TrainedSupport.ScheduledProbe
import TensorEngine.Proofs.AdamNet.GaugeWitness

open MeasureTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open private offset_bound from TensorEngine.Proofs.AdamNet.GaugeWitness

namespace Net

open GenX
open TensorEngine.Programs.Outer (matM trM sigM ordM frz rowF zRow ket vlim CoordPL)
open private plx_cols plx_events from TensorEngine.Proofs.AdamNet.ProductRows

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ} (σ : Schedule Mat Vec)

lemma vec_moveW (hp : net.Poly) (T t : ℕ) (v : Vec) :
    ∃ B, ∀ ξ : net.Noise T,
      |net.limitW σ T t (.vpar v) ξ -
        (σ.vec v).retain (net.vlr v) t * net.initR (net.limitTape σ T ξ).1 v| ≤ B := by
  obtain ⟨B,hB⟩ := offset_bound (net.acfg (net.veps v)) (σ.vec v) (net.vlr v)
    hp.β₂pos hp.β₂lt (hp.veps v) t
  refine ⟨|net.vlr v| * B, fun ξ => ?_⟩
  change |net.vecW σ (net.limitTape σ T ξ) v t - _| ≤ _
  rw [vecW_eq, sub_right_comm, sub_self, zero_sub, abs_neg, abs_mul]
  exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)

/-- The even register is an integral with one argument fixed. -/
private lemma even_event {j : ℕ} (hj : j < net.K T) (ξ : net.Noise T) :
    let b := 2 * j
    let H := net.frozenW σ T
    let X := rowF H b ∘ zRow (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) (2 * net.K T) b H
    ∃ y, (net.limitTape σ T ξ).2 j = ∫ η, net.pairW σ j (tape b y)
      (tape b (X η)) ∂stdPi b := by
  intro b H X
  have hb : b < 2 * net.K T := by omega
  let Z := zRow (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) (2 * net.K T) (2 * net.K T) H
  let u := fun c : Fin b => Z ξ (Fin.castLE hb.le c)
  have he : (net.limitTape σ T ξ).2 j = net.frozenW σ T b u := by
    simp only [limitTape, tape]
    rw [events, dite_eq_left (by omega)]
    exact Fin.append_right (Z ξ) (fun i : Fin (2 * net.K T) => H i fun l =>
      Z ξ (Fin.castLE i.isLt.le l)) ⟨b, hb⟩
  refine ⟨rowF H b u, ?_⟩
  have ho : ordM b = 1 := ite_eq_left (by omega)
  rw [he, frozenW, Programs.Outer.frz_eq]
  have hk (y : Fin (b+b) → ℝ) (w : Fin (ordM b) → Fin (b+b) → ℝ) :
      net.kernelW σ b y w = net.pairW σ j (tape b y)
        (tape b (w ⟨0, by omega⟩)) := by
    rw [kernelW, dite_eq_left (by omega), show b / 2 = j by omega]
  have one (m : ℕ) (hm : m = 1) (f : (Fin (b+b) → ℝ) → ℝ) :
      vlim X m (fun w => f (w ⟨0, by omega⟩)) = ∫ η, f (X η) ∂stdPi b := by
    subst m
    simp [vlim]
  simp only [hk]
  exact one _ ho (fun z => net.pairW σ j (tape b (rowF H b u)) (tape b z))

/-- All population moments are constants across a steered row. -/
lemma mom_constW (ht : t ≤ T) (i : Tag) (ξ η : net.Noise T) :
    net.momR ((net.limitTape σ T ξ).2) t i = net.momR ((net.limitTape σ T η).2) t i := by
  obtain ⟨_, hx⟩ := even_event σ (slot_lt_K ht i) ξ
  obtain ⟨_, hy⟩ := even_event σ (slot_lt_K ht i) η
  unfold momR
  split
  · next e f h =>
      rw [hx, hy]
      simp only [pairW, lab_slot, h]
  · rfl

/-- Fixed horizon, arbitrary rate. All uses of both orientations may enter the gradients. -/
lemma mat_moveW (hp : net.Poly) (ht : t ≤ T) {i : Tag} {k : Mat} {e : RE Tag Vec}
    (hi : net.ins i = .fwd k e ∨ net.ins i = .bwd k e) :
    ∃ B, ∀ ξ, |net.limitW σ T t (.row i) ξ -
      (σ.mat k).retain (net.mlr k) t * (net.limitTape σ T ξ).1 (net.slot i t)| ≤ B := by
  let j := net.slot i t
  let b := 2 * j
  let H := net.frozenW σ T
  let X := rowF H b ∘ zRow (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) (2 * net.K T) b H
  let f := fun η => net.readW σ (tape b (X η)) t e
  have hH : ∀ a < b, ∃ L p, Limits.PseudoLipschitz (H a) L p :=
    fun a _ => Programs.Outer.frz_pl _ _ (hp.kernelW σ) _ a
  have hX := Programs.Outer.CoordPL.comp (Programs.Outer.coordPL_rowF hH)
    (Programs.Outer.coordPL_zRow (mat := matM (net.pMat T)) (tr := trM net.pTr)
      (σ := sigM fun _ => 1) (2 * net.K T) hH)
  have he : e.Poly := by
    have := hp.ins i
    rcases hi with hi | hi <;> rw [hi] at this <;> exact this
  have hX' : ∀ i, Plx fun η => X η i := fun i => by
    obtain ⟨_,_,hi⟩ := hX i
    exact LocPL.of_pl hi
  have hf : Plx f := hp.readW σ t he _ _ _ (plx_cols hX') (plx_events hX')
  obtain ⟨_, _, hf'⟩ := hf.pl
  have hint : Integrable f (stdPi b) :=
    Programs.integrable_stdPi_of_growth hf'.continuous.aestronglyMeasurable (fun x => hf'.growth x)
  obtain ⟨C,hC⟩ := offset_bound (net.acfg (net.meps k)) (σ.mat k) (net.mlr k)
    hp.β₂pos hp.β₂lt (hp.meps k) t
  refine ⟨|net.mlr k| * ∫ η, C * |f η| ∂stdPi b, fun ξ => ?_⟩
  let z := net.limitTape σ T ξ
  have heq : net.limitW σ T t (.row i) ξ =
      (σ.mat k).retain (net.mlr k) t * z.1 j - net.mlr k * z.2 j := by
    change net.rowVal (net.outputW σ z t) _ _ i = _
    rcases hi with hi | hi
    · simp only [rowVal_of_fwd hi, outputW, hi, j]
    · simp only [rowVal_of_bwd hi, outputW, hi, j]
  obtain ⟨y, hy⟩ := even_event σ (slot_lt_K ht i) ξ
  rw [heq, sub_right_comm, sub_self, zero_sub, abs_neg, abs_mul]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  change |(net.limitTape σ T ξ).2 (net.slot i t)| ≤ _
  rw [hy, ← Real.norm_eq_abs]
  refine norm_integral_le_of_norm_le (hint.abs.const_mul C) (Eventually.of_forall fun η => ?_)
  rw [Real.norm_eq_abs]
  rcases hi with hi | hi <;> simp only [pairW, lab_slot, hi, abs_mul] <;>
    exact mul_le_mul_of_nonneg_right (hC _) (abs_nonneg _)

lemma mat_initialW {i : Tag} {k : Mat} {e : RE Tag Vec}
    (hi : net.ins i = .fwd k e ∨ net.ins i = .bwd k e) (ξ : net.Noise T) :
    net.limitW σ T 0 (.row i) ξ = (net.limitTape σ T ξ).1 (net.slot i 0) := by
  obtain ⟨_, hy⟩ := even_event σ (slot_lt_K (Nat.zero_le T) i) ξ
  have he : (net.limitTape σ T ξ).2 (net.slot i 0) = 0 := by
    rw [hy]
    rcases hi with hi | hi <;> simp [pairW, lab_slot, hi, shiftW, Clock.offset]
  change net.rowVal (net.outputW σ (net.limitTape σ T ξ) 0) _ _ i = _
  rcases hi with hi | hi
  · simp [rowVal_of_fwd hi, outputW, hi, he, Clock.retain]
  · simp [rowVal_of_bwd hi, outputW, hi, he, Clock.retain]

end Net
end TensorEngine.Programs.AdamNet
