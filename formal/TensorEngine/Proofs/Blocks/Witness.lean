/- A nondegenerate witness on a growing ray with ratio ρ = d ≠ 1: the MLP-with-expansion backprop program. One
   dense matrix U with d m rows and m columns (block sizes dO = d, dI = 1) is applied forward to the constant
   vector 1 (g1 = U 1/√m, the hidden layer, iid N(0, 1) exactly) and then transposed to its own output
   (g2 = Uᵀ g1/√m, the gradient of ½‖g1‖² at the input). The exact adjoint identity gives avg g2 = d ms(g1)
   (the Ż term of the transposed use carries the ratio d = n_out / n_in), and ms(g1) → 1; the block master
   theorem's limit of the test function "coordinate of g2" is therefore d, not 0 (the gradient-independence
   prediction). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Square
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Programs.K4

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-- Matrix w of the dense family as a function of the family. -/
lemma measurable_wblk {m : ℕ} (w : Fin S.M) : Measurable fun Wd : DIdx S m → ℝ => wblk Wd w :=
  measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _

def wblkLin {m : ℕ} (w : Fin S.M) : (DIdx S m → ℝ) →ₗ[ℝ] (Fin (m * S.dO w) → Fin (m * S.dI w) → ℝ) where
  toFun Wd := wblk Wd w
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- Each dense matrix has iid N(0, 1) entries (the weights of a rectangular layer). -/
theorem denseLaw_map_wblk (m : ℕ) (w : Fin S.M) :
    (denseLaw S m).map (fun Wd => wblk Wd w) = Limits.weightLaw (m * S.dO w) (m * S.dI w) := by
  have hstd : denseLaw S m = stdG (DIdx S m) := rfl
  rw [hstd]
  have hG : HasGaussianLaw (fun (Wd : DIdx S m → ℝ) (i : Fin (m * S.dO w)) (l : Fin (m * S.dI w)) => Wd ⟨w, i, l⟩)
      (stdG (DIdx S m)) :=
    (IsGaussian.hasGaussianLaw_id (μ := stdG (DIdx S m))).map_fun
      (LinearMap.toContinuousLinearMap (wblkLin S (m := m) w))
  have hrows : iIndepFun (fun (i : Fin (m * S.dO w)) (Wd : DIdx S m → ℝ) (l : Fin (m * S.dI w)) => Wd ⟨w, i, l⟩)
      (stdG (DIdx S m)) :=
    hG.iIndepFun_of_covariance_eval
      (X := fun (i : Fin (m * S.dO w)) (l : Fin (m * S.dI w)) (Wd : DIdx S m → ℝ) => Wd ⟨w, i, l⟩)
      fun i j hij k l => by
      rw [cov_coord, ite_eq_right]
      intro h
      exact hij (Prod.mk.inj (eq_of_heq (Sigma.mk.inj_iff.1 h).2)).1
  have hmeas : ∀ i, AEMeasurable (fun (Wd : DIdx S m → ℝ) (l : Fin (m * S.dI w)) => Wd ⟨w, i, l⟩)
      (stdG (DIdx S m)) :=
    fun i => (measurable_pi_iff.2 fun _ => measurable_pi_apply _).aemeasurable
  have hblk : (fun Wd : DIdx S m → ℝ => wblk Wd w) = fun Wd i l => Wd ⟨w, i, l⟩ := rfl
  rw [hblk, (iIndepFun_iff_map_fun_eq_pi_map hmeas).1 hrows]
  show _ = Measure.pi fun _ : Fin (m * S.dO w) => stdG (Fin (m * S.dI w))
  congr 1
  funext i
  exact stdG_map_comp (g := fun l : Fin (m * S.dI w) => (⟨w, i, l⟩ : DIdx S m)) fun a b h => by
    exact eq_of_heq (Sigma.mk.inj_iff.1 h).2 |> fun h' => (Prod.mk.inj h').2


/-- The witness: the matrix U (d m rows, m columns) used forward on the constant 1, then transposed on its own
    output (instruction 1 reads vector 0 as its input). -/
abbrev expSpec (d : ℕ) (hd : 0 < d) : Spec d :=
  Spec.mk' 1 (fun _ => d) (fun _ => 1) (fun _ => 0) (fun k => decide (k = 1)) (fun _ => 1)
    (fun k _ u b => if k = 1 then (if h : 0 < k then u ⟨0, h⟩ b else 0) else if k = 0 then 1 else 0)
    (fun _ _ _ => 0) hd (fun _ => le_rfl) (fun _ => hd)

/-- The matrix of the witness. -/
abbrev expW (d : ℕ) (hd : 0 < d) : Fin (expSpec d hd).M := ⟨0, Nat.one_pos⟩

/-- The hidden layer of the witness: g1 = U 1 / √m, d m coordinates. -/
def expG1 (d m : ℕ) (hd : 0 < d) (Wd : DIdx (expSpec d hd) m → ℝ) : Fin (m * d) → ℝ :=
  Ops.linear (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) (wblk Wd (expW d hd)) (fun _ => 1)

lemma flatIn_const (m d : ℕ) (hd : 0 < d) (c : ℝ) :
    flatIn (D := d) m 1 (fun _ _ => c) = fun _ => c := by
  funext i
  unfold flatIn
  have : ((finProdFinEquiv.symm i : Fin m × Fin 1).2).val < d := lt_of_lt_of_le (Fin.isLt _) hd
  rw [dif_pos this]

lemma flatIn_readOut (m d : ℕ) (v : Fin (m * d) → ℝ) : flatIn (D := d) m d (readOut m d v) = v := by
  funext i
  obtain ⟨⟨j, b⟩, rfl⟩ := finProdFinEquiv.surjective i
  unfold flatIn readOut
  simp only [Equiv.symm_apply_apply, b.isLt, dif_pos]


lemma exp_binp0 (d m : ℕ) (hd : 0 < d) (G : Fin m → Fin 0 → Fin d → ℝ) :
    binp (expSpec d hd) m G = fun _ _ => 1 := by
  funext j b
  simp [binp, expSpec, Spec.mk']

/-- Vector 0 of the witness is the hidden layer g1 (as a block array). -/
lemma exp_bvars1 (d m : ℕ) (hd : 0 < d) (Wd : DIdx (expSpec d hd) m → ℝ) (j : Fin m) :
    bvars (expSpec d hd) m Wd 1 j (Fin.last 0) = readOut m d (expG1 d m hd Wd) j := by
  show bnext (expSpec d hd) m Wd (bvars (expSpec d hd) m Wd 0) j = _
  unfold bnext
  have htr : (expSpec d hd).tr 0 = false := by simp [expSpec, Spec.mk']
  simp only [htr, Bool.false_eq_true, if_false]
  rw [exp_binp0]
  change readOut m d (Ops.linear (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) (wblk Wd (expW d hd))
    (flatIn (D := d) m 1 (fun _ _ => (1 : ℝ)))) j = _
  rw [flatIn_const m d hd]
  rfl


/-- The gradient seeded by the hidden layer: coordinate j of vector 1 (a block array of block size 1). -/
lemma exp_bvars2 (d m : ℕ) (hd : 0 < d) (Wd : DIdx (expSpec d hd) m → ℝ) (j : Fin m) :
    bvars (expSpec d hd) m Wd 2 j (Fin.last 1) ⟨0, hd⟩
      = (∑ p, expG1 d m hd Wd p * Wd ⟨expW d hd, p, finProdFinEquiv (j, (0 : Fin 1))⟩)
        * (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) := by
  show bnext (expSpec d hd) m Wd (bvars (expSpec d hd) m Wd 1) j ⟨0, hd⟩ = _
  unfold bnext
  have htr : (expSpec d hd).tr 1 = true := by simp [expSpec, Spec.mk']
  simp only [htr, if_true]
  have hb : binp (expSpec d hd) m (bvars (expSpec d hd) m Wd 1) = readOut m d (expG1 d m hd Wd) := by
    funext j' b
    have := exp_bvars1 d m hd Wd j'
    simp only [binp, expSpec, Spec.mk', one_mul, if_true]
    rw [dif_pos Nat.one_pos]
    exact congrFun this b
  rw [hb]
  change readOut m 1 (Ops.linearT (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) (wblk Wd (expW d hd))
    (flatIn (D := d) m d (readOut m d (expG1 d m hd Wd)))) j ⟨0, hd⟩ = _
  rw [flatIn_readOut]
  unfold readOut
  rw [dif_pos Nat.one_pos]
  exact Ops.linearT_apply _ _ _ _


/-- The test function: the (only) coordinate channel of vector 1 in a block. -/
def expTest (d : ℕ) (hd : 0 < d) : (Fin 2 → Fin d → ℝ) → ℝ := fun r => r 1 ⟨0, hd⟩

/-- **The adjoint identity**: the average of g2 = Uᵀ g1/√m over the m coordinates is (d m / m) ms(g1) = d ms(g1)
    exactly (⟨Uᵀ g1, 1⟩ = ⟨g1, U 1⟩ and g1 = U 1/√m): the ratio d = n_out / n_in is the Ż coefficient. -/
theorem exp_avg (d m : ℕ) (hd : 0 < d) (hm : 0 < m) (Wd : DIdx (expSpec d hd) m → ℝ) :
    (∑ j, expTest d hd (bvars (expSpec d hd) m Wd 2 j)) / m
      = (d : ℝ) * Ops.meanSquare (m * d) (expG1 d m hd Wd) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hd' : (0 : ℝ) < d := Nat.cast_pos.2 hd
  set f : ℝ := 1 / Real.sqrt ((m * 1 : ℕ) : ℝ) with hf
  have hs : 0 < Real.sqrt ((m * 1 : ℕ) : ℝ) := Real.sqrt_pos.2 (by simpa using hm')
  have hf0 : f ≠ 0 := by rw [hf]; positivity
  set U : Fin (m * d) → Fin (m * 1) → ℝ := fun p q => Wd ⟨expW d hd, p, q⟩ with hU
  have hg1 : ∀ p, expG1 d m hd Wd p = (∑ q, U p q) * f := by
    intro p
    unfold expG1
    exact (Ops.linear_apply _ _ _ p).trans (congrArg (· * f) (Finset.sum_congr rfl fun q _ => mul_one _))
  -- row sums of U in terms of g1
  have hrow : ∀ p, (∑ q, U p q) = expG1 d m hd Wd p / f := by
    intro p
    rw [hg1 p]
    field_simp
  have hcoord : ∀ j : Fin m, expTest d hd (bvars (expSpec d hd) m Wd 2 j)
      = (∑ p, expG1 d m hd Wd p * U p (finProdFinEquiv (j, (0 : Fin 1)))) * f := fun j => exp_bvars2 d m hd Wd j
  simp_rw [hcoord]
  rw [← Finset.sum_mul, Finset.sum_comm]
  simp_rw [← Finset.mul_sum]
  have hq : ∀ p, ∑ j : Fin m, U p (finProdFinEquiv (j, (0 : Fin 1))) = ∑ q, U p q := by
    intro p
    rw [sum_flat m 1 (fun q => U p q)]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp
  simp_rw [hq, hrow]
  rw [Ops.meanSquare_eq]
  have e1 : ∀ x : Fin (m * d), expG1 d m hd Wd x * (expG1 d m hd Wd x / f) = expG1 d m hd Wd x ^ 2 / f := by
    intro x
    ring
  simp_rw [e1, ← Finset.sum_div]
  push_cast
  field_simp


lemma meanSquare_one (n : ℕ) (hn : 0 < n) : Ops.meanSquare n (fun _ => (1 : ℝ)) = 1 := by
  rw [Ops.meanSquare_eq]
  have : (n : ℝ) ≠ 0 := by positivity
  simp [this]

lemma measurable_expG1 (d m : ℕ) (hd : 0 < d) : Measurable (expG1 d m hd) := by
  refine measurable_pi_iff.2 fun p => ?_
  unfold expG1
  simp only [Ops.linear_apply]
  exact (Finset.measurable_sum _ fun q _ => (measurable_pi_apply _).comp
    ((measurable_pi_iff.1 (measurable_wblk (expSpec d hd) (m := m) (expW d hd)) p))
    |>.mul_const _).mul_const _

/-- ms(g1) concentrates at 1 exactly: E (ms(g1) − 1)² = 2 / (d m). -/
theorem exp_concentration (d m : ℕ) (hd : 0 < d) (hm : 0 < m) :
    ∫ Wd, (Ops.meanSquare (m * d) (expG1 d m hd Wd) - 1) ^ 2 ∂(denseLaw (expSpec d hd) m)
      = 2 / ((m : ℝ) * d) := by
  have hlaw : (denseLaw (expSpec d hd) m).map (fun Wd => wblk Wd (expW d hd))
      = Limits.weightLaw (m * d) (m * 1) := denseLaw_map_wblk (expSpec d hd) m (expW d hd)
  have hmeas : Measurable (fun Wd : DIdx (expSpec d hd) m → ℝ => wblk Wd (expW d hd)) :=
    measurable_wblk (expSpec d hd) (expW d hd)
  have hF : Measurable (fun W : Fin (m * d) → Fin (m * 1) → ℝ =>
      (Ops.meanSquare (m * d) (Ops.linear (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) W (fun _ => (1 : ℝ))) - 1) ^ 2) := by
    simp only [Ops.meanSquare_eq, Ops.linear_apply]
    refine Measurable.pow_const ((Measurable.div_const (Finset.measurable_sum _ fun i _ => ?_) _).sub_const _) 2
    exact (((Finset.measurable_sum _ fun q _ => ((measurable_pi_apply q).comp (measurable_pi_apply i)).mul_const _)).mul_const _).pow_const 2
  have h := (Limits.layer_concentration (m := m * d) (d := m * 1) (Nat.mul_pos hm hd) 1 (fun _ => (1 : ℝ))).2
  rw [meanSquare_one (m * 1) (by simpa using hm)] at h
  rw [show (1 : ℝ) ^ 2 * 1 = 1 by norm_num] at h
  rw [← hlaw, integral_map hmeas.aemeasurable hF.aestronglyMeasurable] at h
  exact h.trans (by push_cast; ring)


lemma pl_coord {n : ℕ} (i : Fin n) : PseudoLipschitz (fun v : Fin n → ℝ => v i) 1 0 := by
  intro v v'
  simp only [pow_zero, one_mul, mul_one]
  simpa [Real.norm_eq_abs] using norm_le_pi_norm (v - v') i

lemma pl_const {n : ℕ} (c : ℝ) : PseudoLipschitz (fun _ : Fin n → ℝ => c) 0 0 := by
  intro v v'
  simp

lemma expSpec_blockPL (d : ℕ) (hd : 0 < d) : BlockPL (expSpec d hd) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  by_cases hk : k = 1
  · subst hk
    refine ⟨1, 0, ?_⟩
    have := pl_coord (Fin.natAdd 1 (finProdFinEquiv ((⟨0, Nat.one_pos⟩ : Fin 1), b)) : Fin (1 + 1 * d))
    convert this using 2
    simp [expSpec, viewB]
  · refine ⟨0, 0, ?_⟩
    by_cases h0 : k = 0
    · convert pl_const (n := k + k * d) (1 : ℝ) using 2
      simp [expSpec, hk, h0]
    · convert pl_const (n := k + k * d) (0 : ℝ) using 2
      simp [expSpec, hk, h0]

lemma expSpec_momentFree (d : ℕ) (hd : 0 < d) : BlockMomentFree (expSpec d hd) := by
  intro k m m' u b
  simp [expSpec]

lemma expTest_pl (d : ℕ) (hd : 0 < d) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (expTest d hd)) L p := by
  refine ⟨1, 0, ?_⟩
  have := pl_coord (finProdFinEquiv ((1 : Fin 2), (⟨0, hd⟩ : Fin d)) : Fin (2 * d))
  convert this using 2
  rfl


/-- Limits in probability are unique: if the events {|X_m − c| ≥ ε} have probability → 0 for c = c₁ and c = c₂
    (probability measures μ_m), then c₁ = c₂. -/
lemma prob_limit_unique {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] (μ : ∀ m, Measure (Ω m))
    [∀ m, IsProbabilityMeasure (μ m)] (X : ∀ m, Ω m → ℝ) {c₁ c₂ : ℝ}
    (h₁ : ∀ ε > 0, Tendsto (fun m => μ m {ω | ε ≤ |X m ω - c₁|}) atTop (𝓝 0))
    (h₂ : ∀ ε > 0, Tendsto (fun m => μ m {ω | ε ≤ |X m ω - c₂|}) atTop (𝓝 0)) : c₁ = c₂ := by
  by_contra hne
  have hpos : 0 < |c₁ - c₂| / 2 := by
    have : 0 < |c₁ - c₂| := abs_pos.2 (sub_ne_zero.2 hne)
    positivity
  set ε := |c₁ - c₂| / 2 with hε
  have hlt : ∀ᶠ m in atTop, μ m {ω | ε ≤ |X m ω - c₁|} < 1 / 2 :=
    (h₁ ε hpos).eventually (gt_mem_nhds (by norm_num))
  have hlt' : ∀ᶠ m in atTop, μ m {ω | ε ≤ |X m ω - c₂|} < 1 / 2 :=
    (h₂ ε hpos).eventually (gt_mem_nhds (by norm_num))
  obtain ⟨m, hm1, hm2⟩ := (hlt.and hlt').exists
  have hcover : (Set.univ : Set (Ω m)) ⊆ {ω | ε ≤ |X m ω - c₁|} ∪ {ω | ε ≤ |X m ω - c₂|} := by
    intro ω _
    by_contra hω
    simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hω
    have : |c₁ - c₂| < 2 * ε := by
      calc |c₁ - c₂| = |(X m ω - c₂) - (X m ω - c₁)| := by ring_nf
        _ ≤ |X m ω - c₂| + |X m ω - c₁| := abs_sub _ _
        _ < ε + ε := add_lt_add hω.2 hω.1
        _ = 2 * ε := by ring
    rw [hε] at this
    linarith
  have h1 : (1 : ENNReal) ≤ μ m {ω | ε ≤ |X m ω - c₁|} + μ m {ω | ε ≤ |X m ω - c₂|} := by
    calc (1 : ENNReal) = μ m Set.univ := (measure_univ).symm
      _ ≤ μ m ({ω | ε ≤ |X m ω - c₁|} ∪ {ω | ε ≤ |X m ω - c₂|}) := measure_mono hcover
      _ ≤ _ := measure_union_le _ _
  have h2 : μ m {ω | ε ≤ |X m ω - c₁|} + μ m {ω | ε ≤ |X m ω - c₂|} < 1 / 2 + 1 / 2 :=
    ENNReal.add_lt_add hm1 hm2
  have h3 : (1 / 2 + 1 / 2 : ENNReal) = 1 := ENNReal.add_halves 1
  rw [h3] at h2
  exact absurd h1 (not_le.2 h2)


theorem denseLaw_prob {D : ℕ} (S : Spec D) (m : ℕ) : IsProbabilityMeasure (denseLaw S m) := by
  unfold denseLaw
  infer_instance

/-- The average of the transposed output over the m coordinates converges in probability to d (Chebyshev from the
    exact variance 2 / (d m) of ms(g1) and the adjoint identity). -/
theorem exp_avg_tendsto (d : ℕ) (hd : 0 < d) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw (expSpec d hd) m
      {Wd | ε ≤ |(∑ j, expTest d hd (bvars (expSpec d hd) m Wd 2 j)) / m - d|}) atTop (𝓝 0) := by
  have hd' : (0 : ℝ) < d := Nat.cast_pos.2 hd
  have hbound : ∀ m : ℕ, 0 < m → denseLaw (expSpec d hd) m
      {Wd | ε ≤ |(∑ j, expTest d hd (bvars (expSpec d hd) m Wd 2 j)) / m - d|}
      ≤ ENNReal.ofReal (2 * d / (ε ^ 2 * m)) := by
    intro m hm
    have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
    set μ := denseLaw (expSpec d hd) m with hμ
    haveI : IsProbabilityMeasure μ := denseLaw_prob (expSpec d hd) m
    set f : (DIdx (expSpec d hd) m → ℝ) → ℝ := fun Wd => (Ops.meanSquare (m * d) (expG1 d m hd Wd) - 1) ^ 2 with hf
    have hint : ∫ Wd, f Wd ∂μ = 2 / ((m : ℝ) * d) := exp_concentration d m hd hm
    have hfint : Integrable f μ :=
      Integrable.of_integral_ne_zero (by rw [hint]; positivity)
    set δ : ℝ := (ε / d) ^ 2 with hδ
    have hδpos : 0 < δ := by positivity
    have hcheb := mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun Wd => sq_nonneg _) hfint δ
    rw [hint] at hcheb
    have hsub : {Wd : DIdx (expSpec d hd) m → ℝ |
        ε ≤ |(∑ j, expTest d hd (bvars (expSpec d hd) m Wd 2 j)) / m - d|} ⊆ {Wd | δ ≤ f Wd} := by
      intro Wd hW
      simp only [Set.mem_setOf_eq] at hW ⊢
      rw [exp_avg d m hd hm] at hW
      have h1 : |(d : ℝ) * Ops.meanSquare (m * d) (expG1 d m hd Wd) - d|
          = d * |Ops.meanSquare (m * d) (expG1 d m hd Wd) - 1| := by
        rw [show (d : ℝ) * Ops.meanSquare (m * d) (expG1 d m hd Wd) - d
          = d * (Ops.meanSquare (m * d) (expG1 d m hd Wd) - 1) by ring, abs_mul, abs_of_pos hd']
      rw [h1] at hW
      have h2 : ε / d ≤ |Ops.meanSquare (m * d) (expG1 d m hd Wd) - 1| := by
        rw [div_le_iff₀ hd']
        linarith
      rw [hf, hδ]
      simp only
      calc (ε / d) ^ 2 ≤ |Ops.meanSquare (m * d) (expG1 d m hd Wd) - 1| ^ 2 :=
            pow_le_pow_left₀ (by positivity) h2 2
        _ = (Ops.meanSquare (m * d) (expG1 d m hd Wd) - 1) ^ 2 := sq_abs _
    have hreal : μ.real {Wd | δ ≤ f Wd} ≤ 2 * d / (ε ^ 2 * m) := by
      have e : 2 / ((m : ℝ) * d) / δ = 2 * d / (ε ^ 2 * m) := by
        rw [hδ]
        field_simp
      rw [← e, le_div_iff₀ hδpos]
      linarith [hcheb]
    calc μ {Wd | ε ≤ |(∑ j, expTest d hd (bvars (expSpec d hd) m Wd 2 j)) / m - d|}
        ≤ μ {Wd | δ ≤ f Wd} := measure_mono hsub
      _ = ENNReal.ofReal (μ.real {Wd | δ ≤ f Wd}) := (ofReal_measureReal (measure_ne_top _ _)).symm
      _ ≤ ENNReal.ofReal (2 * d / (ε ^ 2 * m)) := ENNReal.ofReal_le_ofReal hreal
  have hlim : Tendsto (fun m : ℕ => ENNReal.ofReal (2 * d / (ε ^ 2 * m))) atTop (𝓝 0) := by
    have : Tendsto (fun m : ℕ => 2 * (d : ℝ) / ε ^ 2 / (m : ℝ)) atTop (𝓝 0) :=
      tendsto_const_div_atTop_nhds_zero_nat _
    have h2 := (ENNReal.tendsto_ofReal this)
    simp only [ENNReal.ofReal_zero] at h2
    refine h2.congr fun m => ?_
    congr 1
    field_simp
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (Filter.Eventually.of_forall fun m => bot_le) ?_
  filter_upwards [eventually_gt_atTop 0] with m hm
  exact hbound m hm


/-- **The witness: the master theorem's limit of the transposed output of an MLP with expansion d.** The block
    master theorem applies to the witness (`expSpec_blockPL`, moment-free: no hypothesis beyond the dimension
    classes), and its limit E[coordinate of g2] equals d, the ratio n_out / n_in (the gradient-independence
    prediction, a fresh matrix for the transposed use, is 0). -/
theorem exp_blockLimit (d : ℕ) (hd : 0 < d) : blockLimit (expSpec d hd) 2 (expTest d hd) = d := by
  haveI : ∀ m, IsProbabilityMeasure (denseLaw (expSpec d hd) m) := fun m => denseLaw_prob _ m
  refine prob_limit_unique (fun m => denseLaw (expSpec d hd) m)
    (fun m Wd => (∑ j, expTest d hd (bvars (expSpec d hd) m Wd 2 j)) / m) ?_ (exp_avg_tendsto d hd)
  intro ε hε
  exact block_master_free (expSpec d hd) (expSpec_blockPL d hd) (expSpec_momentFree d hd) 2 (expTest d hd)
    (expTest_pl d hd) ε hε

end TensorEngine.Blocks
