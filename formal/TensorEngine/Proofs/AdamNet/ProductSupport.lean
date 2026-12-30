/- A support decision for one structural subclass. On fixed unit inputs Adam can move
   the two projections by only a bounded amount. Their *initial* Gaussian tails then
   force simultaneous nonzero trained rows, even with arbitrary history dependence. -/
import TensorEngine.Proofs.AdamNet.ProductLimit
import TensorEngine.Proofs.NetLaw.Transport

open MeasureTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open GenX

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ}

def initialPair (net : Net Tag Mat Vec) (T : ℕ) (k l : Mat) {n : ℕ} (i : Fin n)
    (W : Idx (net.nMat T) n → ℝ) : Fin 2 → ℝ :=
  ![Ops.linear (1 / Real.sqrt n) (net.W0 T W k) 1 i,
    Ops.linearT (1 / Real.sqrt n) (net.W0 T W l) 1 i]

lemma pair_law {k l : Mat} (h : k ≠ l) {n : ℕ} (i : Fin n) :
    (matsLaw (net.nMat T) n).map (net.initialPair T k l i) = stdPi 2 := by
  let col := univ.map (⟨fun j : Fin n => (net.matIdx T l, j, i),
    fun _ _ e => (Prod.mk.inj (Prod.mk.inj e).2).1⟩ : Fin n ↪ Idx (net.nMat T) n)
  let sel := ![rowSel (net.matIdx T k) i, col]
  have hd : Disjoint (rowSel (net.matIdx T k) i) col := by
    refine disjoint_left.2 fun x hx hx' => ?_
    obtain ⟨j, _, rfl⟩ := mem_map.1 hx'
    exact h (matIdx_inj (mem_rowSel.mp hx).1.symm)
  refine map_matsLaw_sel sel ?_ ?_ (shape := id) measurable_id (by
    rw [Measure.map_id]
    rfl)
    (fun hn => False.elim ((Fin.pos i).ne' hn)) ?_
  · intro hn j
    fin_cases j <;> simpa [sel, col, card_rowSel] using hn
  · intro j j' hne
    fin_cases j <;> fin_cases j'
    · exact (hne rfl).elim
    · exact hd
    · exact hd.symm
    · exact (hne rfl).elim
  · intro W
    funext j
    fin_cases j <;> simp [initialPair, Ops.linear_apply, Ops.linearT_apply, W0, blk, sel,
      rowSel, col, sum_map, div_eq_mul_inv] <;> exact Or.inl rfl

private lemma unit_shift (hp : net.Poly) (T t : ℕ) (k : Mat) :
    ∃ B : ℝ, ∀ {n : ℕ} (W : Idx (net.nMat T) n → ℝ) (i : Fin n),
      let X := net.W0 T W k
      let Y := (net.exRun T W t).W k
      let s := 1 / Real.sqrt n
      |Ops.linear s Y 1 i - Ops.linear s X 1 i| ≤ B ∧
      |Ops.linearT s Y 1 i - Ops.linearT s X 1 i| ≤ B := by
  choose C hC hc using fun j : Fin t =>
    AdamMlp.adS_bound (c := net.acfg (net.meps k)) hp.β₂pos hp.β₂lt (hp.meps k) (j + 1)
  refine ⟨|net.mlr k| * ∑ j, C j, ?_⟩
  intro n W i X Y s
  let Q := fun a b => accUpd (net.acfg (net.meps k)) t fun r =>
    net.mOuterW (net.exRun T W r).W (net.exRun T W r).w k a b
  have he (a b) : Y a b = X a b - net.mlr k / Real.sqrt n * Q a b :=
    net.run_W _ _ (Fin.pos i) t k a b
  have hq (a b) : |Q a b| ≤ ∑ j, C j :=
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => hc j _)
  have bound (z : Fin n → ℝ) (hz : ∀ a, |z a| ≤ ∑ j, C j) (x : ℝ) :
      |x - net.mlr k * ((∑ a, z a) / n) - x| ≤ |net.mlr k| * ∑ j, C j := by
    rw [sub_right_comm, sub_self, zero_sub, abs_neg, abs_mul, abs_div,
      abs_of_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    rw [div_le_iff₀ (Nat.cast_pos.mpr (Fin.pos i) : (0 : ℝ) < n)]
    exact (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun a _ => hz a).trans
      (by simp [mul_comm]))
  simp only [s, Ops.linear_apply, Ops.linearT_apply, act_of_entry _ he, actT_of_entry _ he]
  simp only [Pi.one_apply, mul_one]
  exact ⟨bound _ (hq i) _, bound _ (fun j => hq j i) _⟩

/-- A trained product reading with a fixed input to the gate projection and a fixed
    cotangent to the output matrix. All gradients may use both draws and any earlier rows. -/
theorem unit_mul_backward (hp : net.Poly) (hwf : net.WF) (ht : t ≤ T)
    {a d : Tag} {k l : Mat} (ha : net.ins a = .fwd k (.cst 1)) (hd : net.ins d = .bwd l (.cst 1))
    (hkl : k ≠ l) {φ : ℝ → ℝ} (hφ : Lip φ) (hl : ∀ x, 2 ≤ x → 1 ≤ φ x) :
    let V := fun {n : ℕ} (W : Idx (net.nMat T) n → ℝ) (i : Fin n) =>
      Ops.mulElem (net.trained T t (.row d) W i) (φ (net.trained T t (.row a) W i))
    ∃ c > 0, RowStats (M := net.nMat T) (fun _ W i => V W i ^ 2) c ∧
      ∃ δ > 0, ∀ n (i : Fin n), δ ≤ ∫ W, V W i ^ 2 ∂matsLaw (net.nMat T) n := by
  intro V
  have he := (mul_backward_limit hp hwf ht (dy := .row d) (gate := .lip φ (.row a))
    trivial ⟨hφ, trivial⟩).2.1
  let c := ∫ ξ, Ops.mulElem (net.productRow T t (.row d) ξ)
    (net.productRow T t (.lip φ (.row a)) ξ) ^ 2 ∂stdPi (2 * net.K T)
  have hs : RowStats (M := net.nMat T) (fun _ W i => V W i ^ 2) c := he
  obtain ⟨B, hb⟩ := unit_shift hp T t k
  obtain ⟨D, hd'⟩ := unit_shift hp T t l
  let S := {x : Fin 2 → ℝ | B + 2 < x 0 ∧ D + 1 < x 1}
  have ho : IsOpen S := (isOpen_lt continuous_const (continuous_apply _)).inter
    (isOpen_lt continuous_const (continuous_apply _))
  have := isOpenPosMeasure_stdPi 2
  have hpos : 0 < (stdPi 2).real S := ENNReal.toReal_pos
    (ho.measure_ne_zero _ ⟨![B + 3, D + 2], by
      change B + 2 < B + 3 ∧ D + 1 < D + 2
      constructor <;> linarith⟩)
    (measure_ne_top _ _)
  have lower (n : ℕ) (i : Fin n) :
      (stdPi 2).real S ≤ ∫ W, V W i ^ 2 ∂matsLaw (net.nMat T) n := by
    let P := net.initialPair T k l i
    have hm : Measurable P := by
      refine measurable_pi_iff.2 fun j => ?_
      fin_cases j <;> simp [P, initialPair, Ops.linear_apply, Ops.linearT_apply, W0, blk] <;> fun_prop
    have hm' := ho.measurableSet.preimage hm
    have hmap : (matsLaw (net.nMat T) n).map P = stdPi 2 := pair_law hkl i
    have hpr : (matsLaw (net.nMat T) n).real (P ⁻¹' S) = (stdPi 2).real S := by
      rw [← hmap, measureReal_def, measureReal_def, Measure.map_apply hm ho.measurableSet]
    rw [← hpr, ← integral_indicator_one hm']
    refine integral_mono ((integrable_const _).indicator hm') (hs.integrable n i) fun W => ?_
    by_cases hw : W ∈ P ⁻¹' S
    · rw [Set.indicator_of_mem hw, Pi.one_apply]
      have h1 := (abs_le.mp (hb W i).1).1
      have h2 := (abs_le.mp (hd' W i).2).1
      have hx : B + 2 < Ops.linear (1 / Real.sqrt n) (net.W0 T W k) 1 i ∧
          D + 1 < Ops.linearT (1 / Real.sqrt n) (net.W0 T W l) 1 i := hw
      have hx' : 2 ≤ Ops.linear (1 / Real.sqrt n) ((net.exRun T W t).W k) 1 i := by linarith
      have hy' : 1 ≤ Ops.linearT (1 / Real.sqrt n) ((net.exRun T W t).W l) 1 i := by linarith
      unfold V trained
      rw [reW_row_bwd _ _ hwf hd, reW_row_fwd _ _ hwf ha]
      exact one_le_pow₀ (one_le_mul_of_one_le_of_one_le hy' (hl _ hx'))
    · rw [Set.indicator_of_notMem hw]
      exact sq_nonneg _
  refine ⟨c, ?_, hs, _, hpos, lower⟩
  obtain ⟨n, hn, h⟩ := ((eventually_gt_atTop 0).and (hs.entry _ (half_pos hpos))).exists
  have hε := (abs_lt.mp (h ⟨0, hn⟩)).2
  linarith [lower n ⟨0, hn⟩]

end TensorEngine.Programs.AdamNet.Net
