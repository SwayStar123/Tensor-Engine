/- Uniform-in-innovation bounds on trained displacements. In a matrix use,
   bound only the Adam term, not W₀ acting on the change in its input. -/
import TensorEngine.Proofs.TrainedSupport.Probe

open MeasureTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open GenX
open TensorEngine.Programs.Outer (matM trM sigM ordM frz rowF zRow ket vlim CoordPL)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ}

omit [Fintype Vec] [Fintype Mat] in
lemma upd_bound (hp : net.Poly) {ε : ℝ} (he : 0 < ε) (t : ℕ) :
    ∃ B, ∀ g, |accUpd (net.acfg ε) t g| ≤ B := by
  choose C hC hc using fun j : Fin t =>
    AdamMlp.adS_bound (c := net.acfg ε) hp.β₂pos hp.β₂lt he (j + 1)
  exact ⟨∑ j, C j, fun g => (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => hc j _)⟩

lemma vec_move (hp : net.Poly) (T t : ℕ) (v : Vec) :
    ∃ B, ∀ ξ : net.Noise T,
      |net.productRow T t (.vpar v) ξ - net.initR (net.raw T ξ) v| ≤ B := by
  obtain ⟨B, hB⟩ := upd_bound hp (hp.veps v) t
  refine ⟨|net.vlr v| * B, fun ξ => ?_⟩
  change |net.vparR (net.raw T ξ) (net.regR T ξ) v t - _| ≤ _
  rw [vparR_eq, sub_right_comm, sub_self, zero_sub, abs_neg, abs_mul]
  exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)

/-- The even register is an integral with one argument fixed. -/
private lemma even_event {j : ℕ} (hj : j < net.K T) (ξ : net.Noise T) :
    let b := 2 * j
    let H := net.frozenR T
    let X := rowF H b ∘ zRow (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) (2 * net.K T) b H
    ∃ y, net.regR T ξ j = ∫ η, net.pair j (cols b y) (events b y)
      (cols b (X η)) (events b (X η)) ∂stdPi b := by
  intro b H X
  have hb : b < 2 * net.K T := by omega
  let Z := zRow (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) (2 * net.K T) (2 * net.K T) H
  let u := fun c : Fin b => Z ξ (Fin.castLE hb.le c)
  have he : net.regR T ξ j = net.frozenR T b u := by
    rw [regR, events, dite_eq_left (by omega)]
    exact Fin.append_right (Z ξ) (fun i : Fin (2 * net.K T) => H i fun l =>
      Z ξ (Fin.castLE i.isLt.le l)) ⟨b, hb⟩
  refine ⟨rowF H b u, ?_⟩
  have ho : ordM b = 1 := ite_eq_left (by omega)
  rw [he, frozenR, Programs.Outer.frz_eq]
  have hk (y : Fin (b+b) → ℝ) (w : Fin (ordM b) → Fin (b+b) → ℝ) :
      net.productKern b y w = net.pair j (cols b y) (events b y)
        (cols b (w ⟨0, by omega⟩)) (events b (w ⟨0, by omega⟩)) := by
    rw [productKern, dite_eq_left (by omega), show b / 2 = j by omega]
  have one (m : ℕ) (hm : m = 1) (f : (Fin (b+b) → ℝ) → ℝ) :
      vlim X m (fun w => f (w ⟨0, by omega⟩)) = ∫ η, f (X η) ∂stdPi b := by
    subst m
    simp [vlim]
  simp only [hk]
  exact one _ ho (fun z => net.pair j (cols b (rowF H b u)) (events b (rowF H b u))
    (cols b z) (events b z))

/-- All population moments are constants across a steered row. -/
lemma mom_const (ht : t ≤ T) (i : Tag) (ξ η : net.Noise T) :
    net.momR (net.regR T ξ) t i = net.momR (net.regR T η) t i := by
  obtain ⟨_, hx⟩ := even_event (slot_lt_K ht i) ξ
  obtain ⟨_, hy⟩ := even_event (slot_lt_K ht i) η
  unfold momR
  split
  · next e f h =>
      rw [hx, hy]
      simp only [pair, lab_slot, h]
  · rfl

/-- Fixed horizon, arbitrary rate. All uses of both orientations may enter the gradients. -/
lemma mat_move (hp : net.Poly) (ht : t ≤ T) {i : Tag} {k : Mat} {e : RE Tag Vec}
    (hi : net.ins i = .fwd k e ∨ net.ins i = .bwd k e) :
    ∃ B, ∀ ξ, |net.productRow T t (.row i) ξ - net.raw T ξ (net.slot i t)| ≤ B := by
  let j := net.slot i t
  let b := 2 * j
  let H := net.frozenR T
  let X := rowF H b ∘ zRow (matM (net.pMat T)) (trM net.pTr) (sigM fun _ => 1) (2 * net.K T) b H
  let f := fun η => net.reR (cols b (X η)) (events b (X η)) t e
  have hH : ∀ a < b, ∃ L p, Limits.PseudoLipschitz (H a) L p :=
    fun a _ => Programs.Outer.frz_pl _ _ hp.kernPL _ a
  have hX := Programs.Outer.CoordPL.comp (Programs.Outer.coordPL_rowF hH)
    (Programs.Outer.coordPL_zRow (mat := matM (net.pMat T)) (tr := trM net.pTr)
      (σ := sigM fun _ => 1) (2 * net.K T) hH)
  have he : e.Poly := by
    have := hp.ins i
    rcases hi with hi | hi <;> rw [hi] at this <;> exact this
  have hf : Plx f := by
    refine hp.reR t he b _ _ (fun d => ?_) (fun d => ?_)
    · unfold cols
      split
      · rename_i hlt
        obtain ⟨_, _, h⟩ := hX ⟨2 * d + 1, by omega⟩
        exact LocPL.of_pl h
      · exact LocPL.const _
    · unfold events
      split
      · rename_i hlt
        obtain ⟨_, _, h⟩ := hX ⟨b + 2 * d, by omega⟩
        exact LocPL.of_pl h
      · exact LocPL.const _
  obtain ⟨_, _, hf'⟩ := hf.pl
  have hint : Integrable f (stdPi b) :=
    Programs.integrable_stdPi_of_growth hf'.continuous.aestronglyMeasurable (fun x => hf'.growth x)
  obtain ⟨C, hC⟩ := upd_bound hp (hp.meps k) t
  refine ⟨|net.mlr k| * ∫ η, C * |f η| ∂stdPi b, fun ξ => ?_⟩
  have heq : net.productRow T t (.row i) ξ = net.raw T ξ j - net.mlr k * net.regR T ξ j := by
    change net.rowVal (net.fbR _ _ _) _ _ i = _
    rcases hi with hi | hi
    · rw [rowVal_of_fwd hi, fbR, hi]
      rfl
    · rw [rowVal_of_bwd hi, fbR, hi]
      rfl
  obtain ⟨y, hy⟩ := even_event (slot_lt_K ht i) ξ
  rw [heq, sub_right_comm, sub_self, zero_sub, abs_neg, abs_mul]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  rw [hy, ← Real.norm_eq_abs]
  refine norm_integral_le_of_norm_le (hint.abs.const_mul C) (Eventually.of_forall fun η => ?_)
  rw [Real.norm_eq_abs]
  rcases hi with hi | hi
  · simp only [pair, lab_slot, hi, oQ_fwd, abs_mul]
    exact mul_le_mul_of_nonneg_right (hC _) (abs_nonneg _)
  · simp only [pair, lab_slot, hi, oQ_bwd, abs_mul]
    exact mul_le_mul_of_nonneg_right (hC _) (abs_nonneg _)

lemma mat_initial {i : Tag} {k : Mat} {e : RE Tag Vec}
    (hi : net.ins i = .fwd k e ∨ net.ins i = .bwd k e) (ξ : net.Noise T) :
    net.productRow T 0 (.row i) ξ = net.raw T ξ (net.slot i 0) := by
  obtain ⟨_, hy⟩ := even_event (slot_lt_K (Nat.zero_le T) i) ξ
  have he : net.regR T ξ (net.slot i 0) = 0 := by
    rw [hy]
    rcases hi with hi | hi <;>
      simp [pair, lab_slot, hi, oQ_fwd, oQ_bwd, kern, accUpd]
  change net.rowVal (net.fbR (net.raw T ξ) (net.regR T ξ) 0) _ _ i = _
  rcases hi with hi | hi
  · simp only [rowVal_of_fwd hi, fbR, hi, he, mul_zero, sub_zero]
  · simp only [rowVal_of_bwd hi, fbR, hi, he, mul_zero, sub_zero]

end TensorEngine.Programs.AdamNet.Net
