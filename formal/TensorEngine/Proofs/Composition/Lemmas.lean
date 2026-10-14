/- General lemmas for the composition claims (`Proofs/Composition.lean`): second moments of sums whose terms
   are products of two independent random vectors, symmetric laws (joint symmetry from independent symmetric
   coordinates), and the filtration argument (a stream built from the first l weights is independent of the
   l-th). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Sign
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.NormNum
import TensorEngine.OpsReal
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.Common

open MeasureTheory ProbabilityTheory

namespace TensorEngine

set_option linter.unusedSectionVars false

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-! ### Bilinear expansions -/

/-- E[(Σ_i W_i c_i)(Σ_i' W'_i' c'_i')] = Σ_i Σ_i' c_i c'_i' E[W_i W'_i'] for square-integrable terms. -/
theorem integral_sum_mul_sum {ι κ : Type*} [Fintype ι] [Fintype κ] (W : ι → Ω → ℝ) (W' : κ → Ω → ℝ)
    (c : ι → ℝ) (c' : κ → ℝ) (hW : ∀ i, MemLp (W i) 2) (hW' : ∀ i, MemLp (W' i) 2) :
    ∫ ω, (∑ i, W i ω * c i) * (∑ i', W' i' ω * c' i')
      = ∑ i, ∑ i', c i * c' i' * ∫ ω, W i ω * W' i' ω := by
  have hint : ∀ i i', Integrable (fun ω => W i ω * W' i' ω) := fun i i' => (hW i).integrable_mul (hW' i')
  calc ∫ ω, (∑ i, W i ω * c i) * (∑ i', W' i' ω * c' i')
      = ∫ ω, ∑ i, ∑ i', c i * c' i' * (W i ω * W' i' ω) := by
        congr 1; ext ω
        rw [Finset.sum_mul_sum]
        exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun i' _ => by ring
    _ = ∑ i, ∑ i', c i * c' i' * ∫ ω, W i ω * W' i' ω := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ => (hint i i').const_mul _]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [integral_finsetSum _ fun i' _ => (hint i i').const_mul _]
        exact Finset.sum_congr rfl fun i' _ => integral_const_mul _ _

/-- E[(Σ_i W_i c_i)²] = s² Σ c_i² from the cross moments E[W_i W_i'] = s² δ_ii'. -/
theorem second_moment_of_cross {ι : Type*} [Fintype ι] [DecidableEq ι] (W : ι → Ω → ℝ) (c : ι → ℝ) (s : ℝ)
    (hW : ∀ i, MemLp (W i) 2) (hcross : ∀ i i', ∫ ω, W i ω * W i' ω = if i = i' then s ^ 2 else 0) :
    ∫ ω, (∑ i, W i ω * c i) ^ 2 = s ^ 2 * ∑ i, c i ^ 2 := by
  simp_rw [sq (∑ i, W _ _ * c i)]
  rw [integral_sum_mul_sum W W c c hW hW, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [hcross, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  ring

/-- Independent, mean-zero coordinates are uncorrelated. -/
theorem uncorrelated_of_iIndep {ι : Type*} (B : ι → Ω → ℝ) (hB : ∀ j, MemLp (B j) 2) (hind : iIndepFun B)
    (hmean : ∀ j, ∫ ω, B j ω = 0) : ∀ j j', j ≠ j' → ∫ ω, B j ω * B j' ω = 0 := by
  intro j j' h
  rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hB j).aestronglyMeasurable
    (hB j').aestronglyMeasurable, hmean j, zero_mul]

/-- Cross moments of independent, mean-zero coordinates of second moment s². -/
theorem cross_of_iIndep {ι : Type*} [DecidableEq ι] (B : ι → Ω → ℝ) (s : ℝ) (hB : ∀ j, MemLp (B j) 2)
    (hind : iIndepFun B) (hmean : ∀ j, ∫ ω, B j ω = 0) (hvar : ∀ j, ∫ ω, (B j ω) ^ 2 = s ^ 2) :
    ∀ j j', ∫ ω, B j ω * B j' ω = if j = j' then s ^ 2 else 0 := by
  intro j j'
  split_ifs with h
  · subst h; simpa [sq] using hvar j
  · exact uncorrelated_of_iIndep B hB hind hmean j j' h

/-- E[(Σ_j A_j B_j)²] = Σ_j E[A_j²] E[B_j²] when the random vector A is independent of the random vector B
    and B's coordinates are uncorrelated. This is the per-op CLT lemma with a random input: A plays the input,
    B a row of the weights (forward) or the incoming gradient (backward). -/
theorem second_moment_indep_uncorrelated {n : ℕ} (A B : Fin n → Ω → ℝ) (hA : ∀ j, MemLp (A j) 2)
    (hB : ∀ j, MemLp (B j) 2) (hAB : IndepFun (fun ω j => A j ω) (fun ω j => B j ω))
    (hunc : ∀ j j', j ≠ j' → ∫ ω, B j ω * B j' ω = 0) :
    ∫ ω, (∑ j, A j ω * B j ω) ^ 2 = ∑ j, (∫ ω, A j ω ^ 2) * ∫ ω, B j ω ^ 2 := by
  have hAm : AEMeasurable (fun ω j => A j ω) := AEMeasurable.of_eval fun j => (hA j).aemeasurable
  have hBm : AEMeasurable (fun ω j => B j ω) := AEMeasurable.of_eval fun j => (hB j).aemeasurable
  have hprod : ∀ a b, ∫ ω, (A a ω * A b ω) * (B a ω * B b ω)
      = (∫ ω, A a ω * A b ω) * ∫ ω, B a ω * B b ω := by
    intro a b
    exact hAB.integral_fun_comp_mul_comp (f := fun v : Fin n → ℝ => v a * v b)
      (g := fun v : Fin n → ℝ => v a * v b) hAm hBm (by fun_prop) (by fun_prop)
  have hint : ∀ a b, Integrable (fun ω => (A a ω * A b ω) * (B a ω * B b ω)) := by
    intro a b
    have h := hAB.comp (φ := fun v : Fin n → ℝ => v a * v b) (ψ := fun v : Fin n → ℝ => v a * v b)
      (by fun_prop) (by fun_prop)
    exact h.integrable_mul ((hA a).integrable_mul (hA b)) ((hB a).integrable_mul (hB b))
  calc ∫ ω, (∑ j, A j ω * B j ω) ^ 2
      = ∫ ω, ∑ a, ∑ b, (A a ω * A b ω) * (B a ω * B b ω) := by
        congr 1; ext ω
        rw [sq, Finset.sum_mul_sum]
        exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
    _ = ∑ a, ∑ b, (∫ ω, A a ω * A b ω) * ∫ ω, B a ω * B b ω := by
        rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => hint a b]
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [integral_finsetSum _ fun b _ => hint a b]
        exact Finset.sum_congr rfl fun b _ => hprod a b
    _ = ∑ j, (∫ ω, A j ω ^ 2) * ∫ ω, B j ω ^ 2 := by
        refine Finset.sum_congr rfl fun a _ => ?_
        rw [Finset.sum_eq_single a (fun b _ hb => by rw [hunc a b (Ne.symm hb), mul_zero]) (by simp)]
        simp [sq]

/-! ### Symmetric laws -/

/-- Independent coordinates with symmetric laws have a symmetric joint law. -/
theorem map_neg_eq_of_iIndep {n : ℕ} (V : Fin n → Ω → ℝ) (hV : ∀ l, AEMeasurable (V l)) (hind : iIndepFun V)
    (hsym : ∀ l, Measure.map (fun ω => -V l ω) volume = Measure.map (V l) volume) :
    Measure.map (fun ω l => -V l ω) volume = Measure.map (fun ω l => V l ω) volume := by
  have hind' : iIndepFun (fun l ω => -V l ω) := hind.comp (fun _ z => -z) (fun _ => measurable_neg)
  rw [(iIndepFun_iff_map_fun_eq_pi_map (f := fun l ω => -V l ω) (fun l => (hV l).neg)).mp hind',
    (iIndepFun_iff_map_fun_eq_pi_map hV).mp hind]
  simp only [hsym]

/-- Under a symmetric joint law, E[φ(-V)] = E[φ(V)]. -/
theorem integral_comp_neg_eq {n : ℕ} (V : Fin n → Ω → ℝ) (hV : ∀ l, AEMeasurable (V l))
    (hsym : Measure.map (fun ω l => -V l ω) volume = Measure.map (fun ω l => V l ω) volume)
    (φ : (Fin n → ℝ) → ℝ) (hφ : Measurable φ) :
    ∫ ω, φ (fun l => -V l ω) = ∫ ω, φ (fun l => V l ω) := by
  have hm : AEMeasurable (fun ω l => V l ω) := AEMeasurable.of_eval hV
  have hmn : AEMeasurable (fun ω l => -V l ω) := AEMeasurable.of_eval fun l => (hV l).neg
  rw [← integral_map hmn hφ.aestronglyMeasurable, hsym, integral_map hm hφ.aestronglyMeasurable]

/-- relu(z)² + relu(-z)² = z². -/
theorem relu_sq_add_relu_neg_sq (z : ℝ) : Ops.relu z ^ 2 + Ops.relu (-z) ^ 2 = z ^ 2 := by
  simp only [Ops.relu_real]
  rcases le_total z 0 with h | h
  · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]; ring
  · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]; ring

theorem relu_sq_le (z : ℝ) : Ops.relu z ^ 2 ≤ z ^ 2 := by
  have h := relu_sq_add_relu_neg_sq z
  nlinarith [sq_nonneg (Ops.relu (-z))]


theorem ite_neg_sq (c : Prop) [Decidable c] (a : ℝ) : (if c then -a else 0) ^ 2 = (if c then a else 0) ^ 2 := by
  split_ifs <;> ring

/-- If h is square-integrable and relu(-h) has the same second moment as relu(h): E[relu(h)²] = E[h²] / 2. -/
theorem relu_half_of_flip (h : Ω → ℝ) (hL2 : MemLp h 2)
    (hflip : ∫ ω, Ops.relu (-h ω) ^ 2 = ∫ ω, Ops.relu (h ω) ^ 2) :
    ∫ ω, Ops.relu (h ω) ^ 2 = (∫ ω, h ω ^ 2) / 2 := by
  have hm1 : AEStronglyMeasurable (fun ω => Ops.relu (h ω) ^ 2) :=
    ((show Measurable (fun z : ℝ => Ops.relu z ^ 2) by simp only [Ops.relu_real]; fun_prop).comp_aemeasurable
      hL2.aemeasurable).aestronglyMeasurable
  have hm2 : AEStronglyMeasurable (fun ω => Ops.relu (-h ω) ^ 2) :=
    ((show Measurable (fun z : ℝ => Ops.relu (-z) ^ 2) by simp only [Ops.relu_real]; fun_prop).comp_aemeasurable
      hL2.aemeasurable).aestronglyMeasurable
  have hint1 : Integrable (fun ω => Ops.relu (h ω) ^ 2) :=
    hL2.integrable_sq.mono hm1 (Filter.Eventually.of_forall fun ω => by
      simp only [Real.norm_eq_abs, abs_pow, sq_abs]; exact relu_sq_le _)
  have hint2 : Integrable (fun ω => Ops.relu (-h ω) ^ 2) :=
    hL2.integrable_sq.mono hm2 (Filter.Eventually.of_forall fun ω => by
      simp only [Real.norm_eq_abs, abs_pow, sq_abs]
      have := relu_sq_le (-h ω)
      rwa [neg_sq] at this)
  have hsum : ∫ ω, h ω ^ 2 = (∫ ω, Ops.relu (h ω) ^ 2) + ∫ ω, Ops.relu (-h ω) ^ 2 := by
    rw [← integral_add hint1 hint2]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ω => (relu_sq_add_relu_neg_sq (h ω)).symm)
  rw [hflip] at hsum
  linarith

/-- If w is square-integrable, H a.s. nonzero, and flipping the sign of H does not change the second moment of
    the masked w: E[(1[H > 0] w)²] = E[w²] / 2. -/
theorem masked_half_of_flip (H w : Ω → ℝ) (hw : MemLp w 2) (hH : AEMeasurable H) (hnz : ∀ᵐ ω, H ω ≠ 0)
    (hflip : ∫ ω, (if 0 < -H ω then w ω else 0) ^ 2 = ∫ ω, (if 0 < H ω then w ω else 0) ^ 2) :
    ∫ ω, (if 0 < H ω then w ω else 0) ^ 2 = (∫ ω, w ω ^ 2) / 2 := by
  have hpair : AEMeasurable (fun ω => (H ω, w ω)) := hH.prodMk hw.aemeasurable
  have hm1 : AEStronglyMeasurable (fun ω => (if 0 < H ω then w ω else 0) ^ 2) := by
    have hq : Measurable (fun q : ℝ × ℝ => (if 0 < q.1 then q.2 else 0) ^ 2) :=
      Measurable.pow_const (Measurable.ite (measurableSet_lt measurable_const measurable_fst) measurable_snd
        measurable_const) 2
    exact (hq.comp_aemeasurable hpair).aestronglyMeasurable
  have hm2 : AEStronglyMeasurable (fun ω => (if 0 < -H ω then w ω else 0) ^ 2) := by
    have hq : Measurable (fun q : ℝ × ℝ => (if 0 < -q.1 then q.2 else 0) ^ 2) :=
      Measurable.pow_const (Measurable.ite (measurableSet_lt measurable_const measurable_fst.neg) measurable_snd
        measurable_const) 2
    exact (hq.comp_aemeasurable hpair).aestronglyMeasurable
  have hbound : ∀ (c : Prop) [Decidable c] (a : ℝ), ‖(if c then a else 0) ^ 2‖ ≤ ‖a ^ 2‖ := by
    intro c _ a
    split_ifs <;> simp [sq_nonneg]
  have hint1 := hw.integrable_sq.mono hm1 (Filter.Eventually.of_forall fun ω => hbound _ (w ω))
  have hint2 := hw.integrable_sq.mono hm2 (Filter.Eventually.of_forall fun ω => hbound _ (w ω))
  have hsum : ∫ ω, w ω ^ 2
      = (∫ ω, (if 0 < H ω then w ω else 0) ^ 2) + ∫ ω, (if 0 < -H ω then w ω else 0) ^ 2 := by
    rw [← integral_add hint1 hint2]
    refine integral_congr_ae (hnz.mono fun ω hω => ?_)
    rcases lt_or_gt_of_ne hω with h | h
    · simp [h.not_gt, neg_pos.mpr h]
    · simp [h, (neg_neg_of_pos h).not_gt]
  rw [hflip] at hsum
  linarith

/-- A row V of independent entries with symmetric laws, mean zero and second moment s², acting on a fixed x
    with factor k, then relu: E[relu(h)²] = E[h²] / 2 = k² s² |x|² / 2. Only the symmetry is used for the 1/2
    (no Gaussianity): relu(h)² + relu(-h)² = h², and h ↦ -h preserves the law (`map_neg_eq_of_iIndep`). -/
theorem relu_second_moment_of_symmetric {n : ℕ} (k s : ℝ) (V : Fin n → Ω → ℝ) (x : Fin n → ℝ)
    (hV : ∀ l, MemLp (V l) 2) (hind : iIndepFun V) (hmean : ∀ l, ∫ ω, V l ω = 0)
    (hvar : ∀ l, ∫ ω, (V l ω) ^ 2 = s ^ 2)
    (hsym : ∀ l, Measure.map (fun ω => -V l ω) volume = Measure.map (V l) volume) :
    ∫ ω, (Ops.relu ((∑ l, V l ω * x l) * k)) ^ 2 = k ^ 2 * (s ^ 2 * ∑ l, x l ^ 2) / 2 := by
  have hVm : ∀ l, AEMeasurable (V l) := fun l => (hV l).aemeasurable
  have hjoint := map_neg_eq_of_iIndep V hVm hind hsym
  have hφ : Measurable (fun v : Fin n → ℝ => (Ops.relu ((∑ l, v l * x l) * k)) ^ 2) := by
    simp only [Ops.relu_real]; fun_prop
  have hneg := integral_comp_neg_eq V hVm hjoint _ hφ
  simp only [neg_mul, Finset.sum_neg_distrib] at hneg
  have hL2 : MemLp (fun ω => (∑ l, V l ω * x l) * k) 2 :=
    (memLp_finsetSum _ fun l _ => (hV l).mul_const (x l)).mul_const k
  have hh2 : ∫ ω, ((∑ l, V l ω * x l) * k) ^ 2 = k ^ 2 * (s ^ 2 * ∑ l, x l ^ 2) := by
    rw [← second_moment_weighted n s V x hV hind hmean hvar, ← integral_const_mul]
    congr 1; ext ω; ring
  have key := relu_half_of_flip (fun ω => (∑ l, V l ω * x l) * k) hL2 hneg
  rw [key, hh2]

/-- The relu-masked entry of the backward map: with the same row V (independent entries with symmetric laws and
    second moment s²; mean zero is implied by the symmetry and not needed) and a pre-activation
    H = (Σ V x) k that is a.s. nonzero: E[(1[H > 0] V_l)²] = s² / 2. -/
theorem masked_second_moment_of_symmetric {n : ℕ} (k s : ℝ) (V : Fin n → Ω → ℝ) (x : Fin n → ℝ) (l : Fin n)
    (hV : ∀ l, MemLp (V l) 2) (hind : iIndepFun V) (hvar : ∀ l, ∫ ω, (V l ω) ^ 2 = s ^ 2)
    (hsym : ∀ l, Measure.map (fun ω => -V l ω) volume = Measure.map (V l) volume)
    (hnz : ∀ᵐ ω, (∑ l', V l' ω * x l') * k ≠ 0) :
    ∫ ω, (if 0 < (∑ l', V l' ω * x l') * k then V l ω else 0) ^ 2 = s ^ 2 / 2 := by
  have hVm : ∀ l, AEMeasurable (V l) := fun l => (hV l).aemeasurable
  have hjoint := map_neg_eq_of_iIndep V hVm hind hsym
  have hφ : Measurable (fun v : Fin n → ℝ => (if 0 < (∑ l', v l' * x l') * k then v l else 0) ^ 2) := by
    refine Measurable.pow_const (Measurable.ite ?_ (measurable_pi_apply l) measurable_const) 2
    exact measurableSet_lt measurable_const (by fun_prop)
  have hneg := integral_comp_neg_eq V hVm hjoint _ hφ
  simp only [neg_mul, Finset.sum_neg_distrib, ite_neg_sq] at hneg
  have hH : AEMeasurable (fun ω => (∑ l', V l' ω * x l') * k) :=
    ((memLp_finsetSum _ fun l' _ => (hV l').mul_const (x l')).mul_const k).aemeasurable
  have key := masked_half_of_flip (fun ω => (∑ l', V l' ω * x l') * k) (V l) (hV l) hH hnz hneg
  rw [key, hvar l]

theorem abs_relu_le (z : ℝ) : |Ops.relu z| ≤ |z| := by
  simp only [Ops.relu_real]
  rcases le_total z 0 with h | h
  · rw [max_eq_right h]; simp
  · rw [max_eq_left h]

/-! ### Residual stacks -/

/-- `residual_forward` (proved again here, as a lemma): E[(residualStack a x0 b)²] = x0² + L a² s² for independent,
    mean-zero branches of second moment s². -/
theorem residual_stack_second_moment (L : ℕ) (a x0 s : ℝ) (b : Fin L → Ω → ℝ) (hL2 : ∀ l, MemLp (b l) 2)
    (hind : iIndepFun b) (hmean : ∀ l, ∫ ω, b l ω = 0) (hvar : ∀ l, ∫ ω, (b l ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.residualStack a x0 (fun l => b l ω)) ^ 2 = x0 ^ 2 + (L : ℝ) * (a ^ 2 * s ^ 2) := by
  simp only [Ops.residualStack_eq]
  have hT : MemLp (fun ω => ∑ l, b l ω * a) 2 := memLp_finsetSum _ fun l _ => (hL2 l).mul_const a
  have hT2 : ∫ ω, (∑ l, b l ω * a) ^ 2 = s ^ 2 * ∑ _l : Fin L, a ^ 2 :=
    second_moment_weighted L s b (fun _ => a) hL2 hind hmean hvar
  have hT1 : ∫ ω, ∑ l, b l ω * a = 0 := by
    rw [integral_finsetSum _ fun l _ => ((hL2 l).integrable one_le_two).mul_const a]
    simp [integral_mul_const, hmean]
  have hTi : Integrable (fun ω => ∑ l, b l ω * a) := hT.integrable one_le_two
  have hexp : ∀ ω, (x0 + ∑ l, b l ω * a) ^ 2 = (x0 ^ 2 + (2 * x0) * ∑ l, b l ω * a) + (∑ l, b l ω * a) ^ 2 := by
    intro ω; ring
  simp_rw [hexp]
  have hlin : Integrable (fun ω => x0 ^ 2 + (2 * x0) * ∑ l, b l ω * a) :=
    (integrable_const _).add (hTi.const_mul _)
  rw [integral_add hlin hT.integrable_sq,
    integral_add (integrable_const _) (hTi.const_mul _), integral_const, integral_const_mul, hT1, hT2]
  simp
  ring

/-- Filtration: if y is measurable w.r.t. the σ-algebra generated by W_0, ..., W_{l-1} and the W_j are mutually
    independent, then W_l is independent of y. -/
theorem indepFun_of_past {β γ : Type*} [mβ : MeasurableSpace β] [MeasurableSpace γ] (W : ℕ → Ω → β)
    (hWm : ∀ j, Measurable (W j)) (hind : iIndepFun W) (y : Ω → γ) (l : ℕ)
    (hy : @Measurable Ω γ (⨆ j ∈ Set.Iio l, MeasurableSpace.comap (W j) mβ) _ y) : IndepFun (W l) y := by
  have hiI : iIndep (fun j => MeasurableSpace.comap (W j) mβ) volume := (iIndepFun_iff_iIndep _ _ _).mp hind
  have hI := indep_iSup_of_disjoint (fun j => (hWm j).comap_le) hiI (S := {l}) (T := Set.Iio l) (by simp)
  rw [IndepFun_iff_Indep]
  exact indep_of_indep_of_le_right (indep_of_indep_of_le_left hI (le_iSup₂_of_le l rfl le_rfl)) hy.comap_le

/-- A stream x_{l+1} = F(x_l, W_l) started at a constant is measurable w.r.t. the σ-algebra of W_0, ..., W_{l-1}. -/
theorem measurable_past {β γ : Type*} [mβ : MeasurableSpace β] [MeasurableSpace γ] (W : ℕ → Ω → β)
    (x : ℕ → Ω → γ) (F : γ × β → γ) (hF : Measurable F) (x0 : γ) (hx0 : ∀ ω, x 0 ω = x0)
    (hrec : ∀ l ω, x (l + 1) ω = F (x l ω, W l ω)) :
    ∀ l, @Measurable Ω γ (⨆ j ∈ Set.Iio l, MeasurableSpace.comap (W j) mβ) _ (x l) := by
  intro l
  induction l with
  | zero =>
    rw [show x 0 = fun _ => x0 from funext hx0]
    exact measurable_const
  | succ l ih =>
    have hx : @Measurable Ω γ (⨆ j ∈ Set.Iio (l + 1), MeasurableSpace.comap (W j) mβ) _ (x l) :=
      ih.mono (biSup_mono fun j (hj : j < l) => (show j < l + 1 by omega)) le_rfl
    have hW : @Measurable Ω β (⨆ j ∈ Set.Iio (l + 1), MeasurableSpace.comap (W j) mβ) _ (W l) :=
      Measurable.of_comap_le (le_iSup₂_of_le l (show l < l + 1 by omega) le_rfl)
    rw [show x (l + 1) = fun ω => F (x l ω, W l ω) from funext (hrec l)]
    exact hF.comp (hx.prodMk hW)

/-! ### The uniform-gain RMS norm (`rms_norm_output`, proved again here as lemmas) -/

theorem meanSquare_rmsnormGain_eq (n : ℕ) (eps γ : ℝ) (heps : 0 ≤ eps) (v : Fin n → ℝ) :
    Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => γ) v)
      = γ ^ 2 * (Ops.meanSquare n v / (Ops.meanSquare n v + eps)) := by
  have hms := Ops.meanSquare_nonneg n v
  have hpos : 0 ≤ Ops.meanSquare n v + eps := by linarith
  have hR : Real.sqrt (Ops.meanSquare n v + eps) ^ 2 = Ops.meanSquare n v + eps := Real.sq_sqrt hpos
  have key : ∀ i, (Ops.rmsnormGain eps (fun _ => γ) v i) ^ 2
      = γ ^ 2 / (Ops.meanSquare n v + eps) * v i ^ 2 := by
    intro i
    rw [Ops.rmsnormGain_apply, mul_pow, div_pow, hR]
    ring
  rw [Ops.meanSquare_eq n (Ops.rmsnormGain eps (fun _ => γ) v), Finset.sum_congr rfl fun i _ => key i,
    ← Finset.mul_sum, mul_div_assoc, ← Ops.meanSquare_eq]
  ring

theorem meanSquare_rmsnormGain_le (n : ℕ) (eps γ : ℝ) (heps : 0 ≤ eps) (v : Fin n → ℝ) :
    Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => γ) v) ≤ γ ^ 2 := by
  have hms := Ops.meanSquare_nonneg n v
  have hpos : 0 ≤ Ops.meanSquare n v + eps := by linarith
  rw [meanSquare_rmsnormGain_eq n eps γ heps v]
  exact mul_le_mul_of_nonneg_left (div_le_one_of_le₀ (by linarith) hpos) (sq_nonneg γ) |>.trans_eq (mul_one _)

/-- With eps = 0 the norm's output has mean square exactly γ² for every nonzero input. -/
theorem meanSquare_rmsnormGain_of_ne_zero (n : ℕ) (γ : ℝ) (v : Fin n → ℝ) (hv : v ≠ 0) :
    Ops.meanSquare n (Ops.rmsnormGain 0 (fun _ => γ) v) = γ ^ 2 := by
  obtain ⟨i, hi⟩ := Function.ne_iff.mp hv
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos i
  have hsum : 0 < ∑ j, v j ^ 2 :=
    lt_of_lt_of_le (lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hi)))
      (Finset.single_le_sum (f := fun j => v j ^ 2) (fun j _ => sq_nonneg _) (Finset.mem_univ i))
  have hms : 0 < Ops.meanSquare n v := by rw [Ops.meanSquare_eq]; exact div_pos hsum hn
  rw [meanSquare_rmsnormGain_eq n 0 γ le_rfl v, add_zero, div_self hms.ne', mul_one]

/-- Each entry of the normalised vector is bounded: out_i² ≤ n γ². -/
theorem rmsnormGain_sq_le (n : ℕ) (eps γ : ℝ) (heps : 0 ≤ eps) (v : Fin n → ℝ) (i : Fin n) :
    (Ops.rmsnormGain eps (fun _ => γ) v i) ^ 2 ≤ n * γ ^ 2 := by
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos i
  have hle := meanSquare_rmsnormGain_le n eps γ heps v
  rw [Ops.meanSquare_eq, div_le_iff₀ hn] at hle
  have hi : (Ops.rmsnormGain eps (fun _ => γ) v i) ^ 2 ≤ ∑ j, (Ops.rmsnormGain eps (fun _ => γ) v j) ^ 2 :=
    Finset.single_le_sum (f := fun j => (Ops.rmsnormGain eps (fun _ => γ) v j) ^ 2) (fun j _ => sq_nonneg _)
      (Finset.mem_univ i)
  linarith

theorem measurable_rmsnormGain (n : ℕ) (eps γ : ℝ) :
    Measurable (fun v : Fin n → ℝ => Ops.rmsnormGain eps (fun _ => γ) v) := by
  have : (fun v : Fin n → ℝ => Ops.rmsnormGain eps (fun _ => γ) v)
      = fun v i => v i / Real.sqrt ((∑ j, v j ^ 2) / n + eps) * γ := by
    funext v i
    rw [Ops.rmsnormGain_apply, Ops.meanSquare_eq]
  rw [this]
  fun_prop

end TensorEngine
