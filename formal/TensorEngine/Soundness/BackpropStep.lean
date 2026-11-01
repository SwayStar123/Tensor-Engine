/- One backprop step through hidden weight m as a conditioned Gaussian layer: given the draw outside the weight, the
   weight's backprop output is `c n^σ D ⊙ (u (G·y) + |y| (ζ − u (u·ζ)))` (`bp_hid`) with `G` and `ζ` fresh
   standard Gaussians (`law_step`), and the readout's is `c n^σ D ⊙ o` (`bp_top`). -/
import TensorEngine.Soundness.BackpropBasic
import TensorEngine.Soundness.GaussLayer
import TensorEngine.Soundness.GradBasic
import TensorEngine.Soundness.Split

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (stdG)

variable {k d n : ℕ}

/-! ### Unit directions -/

/-- A unit vector along `a` (the uniform one for `a = 0`). -/
def unitDir (a : Fin n → ℝ) : Fin n → ℝ := fun j =>
  if ∑ i, a i ^ 2 = 0 then 1 / Real.sqrt n else a j / Real.sqrt (∑ i, a i ^ 2)

lemma sum_sq_unitDir (hn : 0 < n) (a : Fin n → ℝ) : ∑ j, unitDir a j ^ 2 = 1 := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  unfold unitDir
  split_ifs with h
  · simp only [div_pow, one_pow, Real.sq_sqrt hn'.le, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp
  · have hpos : 0 < ∑ i, a i ^ 2 := lt_of_le_of_ne (Finset.sum_nonneg fun i _ => sq_nonneg (a i)) (Ne.symm h)
    simp only [div_pow, Real.sq_sqrt hpos.le, ← Finset.sum_div]
    exact div_self h

lemma eq_sqrt_mul_unitDir (a : Fin n → ℝ) (j : Fin n) : a j = Real.sqrt (∑ i, a i ^ 2) * unitDir a j := by
  unfold unitDir
  split_ifs with h
  · have := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg (a i)).1 h j (Finset.mem_univ j)
    simp [h, pow_eq_zero_iff two_ne_zero |>.1 this]
  · have hpos : 0 < ∑ i, a i ^ 2 := lt_of_le_of_ne (Finset.sum_nonneg fun i _ => sq_nonneg (a i)) (Ne.symm h)
    field_simp

lemma kurt_nonneg {w : ℕ} (v : Fin w → ℝ) : 0 ≤ kurt v := by
  unfold kurt
  positivity

lemma sum_pow4_unitDir (hn : 0 < n) (a : Fin n → ℝ) : ∑ j, unitDir a j ^ 4 ≤ (kurt a + 1) / n := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  unfold unitDir
  split_ifs with h
  · simp only [div_pow, one_pow, show (4 : ℕ) = 2 * 2 from rfl, pow_mul, Real.sq_sqrt hn'.le, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    refine le_trans (le_of_eq ?_)
      (div_le_div_of_nonneg_right (show (1 : ℝ) ≤ kurt a + 1 by linarith [kurt_nonneg a]) hn'.le)
    field_simp
  · have hr : rms a ≠ 0 := by
      have hpos : 0 < ∑ i, a i ^ 2 := lt_of_le_of_ne (Finset.sum_nonneg fun i _ => sq_nonneg (a i)) (Ne.symm h)
      exact (Real.sqrt_pos.2 (div_pos hpos hn')).ne'
    rw [sum_pow4_unit a hr]
    exact div_le_div_of_nonneg_right (show kurt a ≤ kurt a + 1 by linarith) hn'.le

lemma measurable_unitDir {Ω₀ : Type*} [MeasurableSpace Ω₀] {a : Ω₀ → Fin n → ℝ}
    (ha : ∀ i, Measurable fun ω => a ω i) (j : Fin n) : Measurable fun ω => unitDir (a ω) j := by
  have hs : Measurable fun ω => ∑ i, a ω i ^ 2 := Finset.measurable_sum _ fun i _ => (ha i).pow_const 2
  exact Measurable.ite (measurableSet_eq_fun hs measurable_const) measurable_const
    ((ha j).div hs.sqrt)

/-! ### The hidden weight's step -/

section Hidden

variable (S : Setup k d) (m : Fin (k - 1)) (p : Coord k → ℝ)

/-- φ'(h_m): a function of the draw outside weight m. -/
def hidD (r : HidRest k d n m → ℝ) : Fin n → ℝ := fun j => deriv S.φ (S.hInit p (hidAsm m r 0) m j)

/-- The unit direction of the activation feeding weight m. -/
def hidU (r : HidRest k d n m → ℝ) : Fin n → ℝ := unitDir (hidIn m S p r)

/-- The matrix `G uᵀ`. -/
def rk1 (u G : Fin n → ℝ) : Fin n × Fin n → ℝ := fun ij => G ij.1 * u ij.2

/-- `bp_{m+1}` as a function of the draw outside weight m and `G = W u`. -/
def hidY (r : HidRest k d n m → ℝ) (G : Fin n → ℝ) : Fin n → ℝ :=
  S.bp (S.init p (hidAsm m r (rk1 (hidU S m p r) G))) (m + 1)

/-- `(r, W u, Wᵀ y)` of the split draw `(r, W)`, with `y = bp_{m+1}`. -/
def stepMap (r : HidRest k d n m → ℝ) (b : Fin n × Fin n → ℝ) :
    ((HidRest k d n m → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) :=
  let g : Fin n → ℝ := fun i => ∑ j, b (i, j) * hidU S m p r j
  ((r, g), fun j => ∑ i, b (i, j) * hidY S m p r g i)

variable {S}

lemma measurable_hidD (hS : Hyp S) (j : Fin n) : Measurable fun r : HidRest k d n m → ℝ => hidD S m p r j :=
  (hS.smooth.continuous_deriv le_rfl).measurable.comp
    ((measurable_hInit S hS.smooth.continuous p m j).comp (measurable_hidAsm_left m 0))

lemma measurable_hidU (hφ : Continuous S.φ) (j : Fin n) :
    Measurable fun r : HidRest k d n m → ℝ => hidU S m p r j :=
  measurable_unitDir (fun i => measurable_hidIn_apply m p hφ i) j

private lemma measurable_rk1 (hφ : Continuous S.φ) :
    Measurable fun q : (HidRest k d n m → ℝ) × (Fin n → ℝ) => rk1 (hidU S m p q.1) q.2 :=
  measurable_pi_iff.2 fun ij => ((measurable_pi_apply ij.1).comp measurable_snd).mul
    ((measurable_hidU m p hφ ij.2).comp measurable_fst)

lemma measurable_hidY (hS : Hyp S) (i : Fin n) :
    Measurable fun q : (HidRest k d n m → ℝ) × (Fin n → ℝ) => hidY S m p q.1 q.2 i := by
  have hz : Measurable fun q : (HidRest k d n m → ℝ) × (Fin n → ℝ) =>
      hidAsm m q.1 (rk1 (hidU S m p q.1) q.2) :=
    (hidSplit m).symm.measurable.comp (measurable_fst.prodMk (measurable_rk1 m p hS.smooth.continuous))
  have hθ : Measurable fun q : (HidRest k d n m → ℝ) × (Fin n → ℝ) =>
      S.init p (hidAsm m q.1 (rk1 (hidU S m p q.1) q.2)) :=
    measurable_pi_iff.2 fun e => measurable_const.mul ((measurable_pi_apply e).comp hz)
  exact (measurable_bp S hS _ i).comp hθ

/-- The weight's output `W u` carries all that the layers above read of it (`bp_hidAsm_congr`). -/
lemma hidG_rk1 (hn : 0 < n) (r : HidRest k d n m → ℝ) (b : Fin n × Fin n → ℝ) :
    hidG m S p r b = hidG m S p r (rk1 (hidU S m p r) fun i => ∑ j, b (i, j) * hidU S m p r j) := by
  have ha : ∀ j, hidIn m S p r j = Real.sqrt (∑ i, hidIn m S p r i ^ 2) * hidU S m p r j := fun j =>
    eq_sqrt_mul_unitDir _ j
  set ρ := Real.sqrt (∑ i, hidIn m S p r i ^ 2) with hρ
  set u := hidU S m p r with hudef
  have hu : ∑ j, u j ^ 2 = 1 := sum_sq_unitDir hn _
  funext i
  simp only [hidG, rk1]
  have h1 : ∑ x, (∑ l, b (i, l) * u l) * u x * hidIn m S p r x = (∑ l, b (i, l) * u l) * ρ * ∑ j, u j ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by
      rw [ha j]
      ring
  rw [h1, hu, mul_one, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by
    rw [ha j]
    ring

/-- `bp_{m+1}` of a split draw is `hidY` at `G = W u`. -/
lemma bp_above (hn : 0 < n) (r : HidRest k d n m → ℝ) (b : Fin n × Fin n → ℝ) :
    S.bp (S.init p (hidAsm m r b)) (m + 1) = hidY S m p r fun i => ∑ j, b (i, j) * hidU S m p r j :=
  bp_hidAsm_congr m S p r b _ (hidG_rk1 m p hn r b) (Nat.lt_succ_self _)

/-- `bp_m = c n^σ D ⊙ Wᵀ y` with `y = bp_{m+1}`. -/
lemma bp_hid (hn : 0 < n) (r : HidRest k d n m → ℝ) (b : Fin n × Fin n → ℝ) (j : Fin n) :
    S.bp (S.init p (hidAsm m r b)) m j = S.c (hidL m, .sigma) * (n : ℝ) ^ p (hidL m, .sigma) *
      (hidD S m p r j * ∑ i, b (i, j) * hidY S m p r (fun i => ∑ l, b (i, l) * hidU S m p r l) i) := by
  rw [S.bp_succ _ m.isLt j]
  have e1 : S.pre (S.init p (hidAsm m r b)) (S.init p (hidAsm m r b)) m j = S.hInit p (hidAsm m r 0) m j :=
    congrFun (hInit_hidAsm_le m S p r b 0 le_rfl) j
  have e2 : ∀ i, S.init p (hidAsm m r b) (.inr (.inl (m, i, j))) =
      S.c (hidL m, .sigma) * (n : ℝ) ^ p (hidL m, .sigma) * b (i, j) := fun i => by
    simp [Setup.init, hidAsm_blk, layer, hidL]
  rw [e1, bp_above m p hn r b]
  simp only [e2, hidD]
  simp only [Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- `(r, W u, Wᵀ y)` of a draw has the law `(r, G, lawVec …)` of independent Gaussians (`gaussLayerT`). -/
lemma law_step (hS : Hyp S) (hn : 0 < n) {T : Set (((HidRest k d n m → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ))}
    (hT : MeasurableSet T) :
    law k d n {z | stepMap S m p (hidSplit m z).1 (hidSplit m z).2 ∈ T} ≤
      (((stdG (HidRest k d n m)).prod (stdG (Fin n))).prod (stdG (Fin n)))
        {q | (q.1, lawVec (hidU S m p q.1.1) q.1.2 (hidY S m p q.1.1 q.1.2) q.2) ∈ T} := by
  have hφ := hS.smooth.continuous
  have hU : Measurable (hidU S m p : (HidRest k d n m → ℝ) → Fin n → ℝ) :=
    measurable_pi_iff.2 fun j => measurable_hidU m p hφ j
  have hY : Measurable fun q : (HidRest k d n m → ℝ) × (Fin n → ℝ) => hidY S m p q.1 q.2 :=
    measurable_pi_iff.2 fun i => measurable_hidY m p hS i
  have h := gaussLayerT (stdG (HidRest k d n m)) (hidU S m p) hU (fun r => sum_sq_unitDir hn _)
    (fun q => hidY S m p q.1 q.2) hY
  have hg : Measurable fun w : (HidRest k d n m → ℝ) × (Fin n × Fin n → ℝ) =>
      fun i => ∑ j, w.2 (i, j) * hidU S m p w.1 j :=
    measurable_pi_iff.2 fun i => Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply (i, j)).comp measurable_snd).mul ((measurable_hidU m p hφ j).comp measurable_fst)
  have hYg : ∀ i, Measurable fun w : (HidRest k d n m → ℝ) × (Fin n × Fin n → ℝ) =>
      hidY S m p w.1 (fun i => ∑ j, w.2 (i, j) * hidU S m p w.1 j) i := fun i =>
    Measurable.comp (g := fun q : (HidRest k d n m → ℝ) × (Fin n → ℝ) => hidY S m p q.1 q.2 i)
      (f := fun w : (HidRest k d n m → ℝ) × (Fin n × Fin n → ℝ) =>
        (w.1, fun i => ∑ j, w.2 (i, j) * hidU S m p w.1 j))
      (measurable_hidY m p hS i) (measurable_fst.prodMk hg)
  have hF : Measurable fun w : (HidRest k d n m → ℝ) × (Fin n × Fin n → ℝ) => stepMap S m p w.1 w.2 := by
    simp only [stepMap]
    exact (measurable_fst.prodMk hg).prodMk (measurable_pi_iff.2 fun j => Finset.measurable_sum _ fun i _ =>
      ((measurable_pi_apply (i, j)).comp measurable_snd).mul (hYg i))
  have hy : ∀ i, Measurable fun q : ((HidRest k d n m → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) =>
      hidY S m p q.1.1 q.1.2 i := fun i => (measurable_hidY m p hS i).comp measurable_fst
  have hu : ∀ j, Measurable fun q : ((HidRest k d n m → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) =>
      hidU S m p q.1.1 j := fun j => (measurable_hidU m p hφ j).comp (measurable_fst.comp measurable_fst)
  have hG : ∀ i, Measurable fun q : ((HidRest k d n m → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => q.1.2 i :=
    fun i => (measurable_pi_apply i).comp (measurable_snd.comp measurable_fst)
  have hz : ∀ j, Measurable fun q : ((HidRest k d n m → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) => q.2 j :=
    fun j => (measurable_pi_apply j).comp measurable_snd
  have hF' : Measurable fun q : ((HidRest k d n m → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) =>
      (q.1, lawVec (hidU S m p q.1.1) q.1.2 (hidY S m p q.1.1 q.1.2) q.2) := by
    refine measurable_fst.prodMk (measurable_pi_iff.2 fun j => ?_)
    unfold lawVec
    exact ((hu j).mul (Finset.measurable_sum _ fun i _ => (hG i).mul (hy i))).add
      ((Measurable.sqrt (Finset.measurable_sum _ fun i _ => (hy i).pow_const 2)).mul
        ((hz j).sub ((hu j).mul (Finset.measurable_sum _ fun l _ => (hu l).mul (hz l)))))
  have h' : Measure.map (fun w : (HidRest k d n m → ℝ) × (Fin n × Fin n → ℝ) => stepMap S m p w.1 w.2)
      ((stdG (HidRest k d n m)).prod (stdG (Fin n × Fin n))) =
      Measure.map (fun q : ((HidRest k d n m → ℝ) × (Fin n → ℝ)) × (Fin n → ℝ) =>
        (q.1, lawVec (hidU S m p q.1.1) q.1.2 (hidY S m p q.1.1 q.1.2) q.2))
      (((stdG (HidRest k d n m)).prod (stdG (Fin n))).prod (stdG (Fin n))) := h
  calc law k d n {z | stepMap S m p (hidSplit m z).1 (hidSplit m z).2 ∈ T}
      = law k d n (hidSplit m ⁻¹' ((fun w => stepMap S m p w.1 w.2) ⁻¹' T)) := rfl
    _ ≤ (Measure.map (hidSplit m) (law k d n)) ((fun w => stepMap S m p w.1 w.2) ⁻¹' T) :=
        Measure.le_map_apply (hidSplit m).measurable.aemeasurable _
    _ = ((stdG (HidRest k d n m)).prod (stdG (Fin n × Fin n))) ((fun w => stepMap S m p w.1 w.2) ⁻¹' T) := by
        rw [(mp_hidSplit m n).map_eq]
    _ = Measure.map (fun w => stepMap S m p w.1 w.2) ((stdG (HidRest k d n m)).prod (stdG (Fin n × Fin n))) T :=
        (Measure.map_apply hF hT).symm
    _ = _ := by
      rw [h', Measure.map_apply hF' hT]
      rfl

end Hidden

/-! ### The readout's step -/

section Top

variable (S : Setup k d) (p : Coord k → ℝ)

/-- φ'(h_{k-1}): a function of the draw outside the readout. -/
def topD (r : Rest k d n → ℝ) : Fin n → ℝ := fun j => deriv S.φ (S.hInit p (outAsm r 0) (k - 1) j)

/-- `bp_{k-1} = c n^σ D ⊙ o`. -/
lemma bp_top (r : Rest k d n → ℝ) (o : Fin n → ℝ) (j : Fin n) :
    S.bp (S.init p (outAsm r o)) (k - 1) j = S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) *
      (topD S p r j * o j) := by
  rw [bp_outAsm_last]
  simp only [topD]
  ring

end Top

end TensorEngine.Soundness
