/- The depth-coherence predicate DC (`assumptions.DEPTH_COHERENCE`, PROP read independently, with additive slack) on the
   exact sublayer stack, and the stability it buys: the Gronwall closure of `substack_half` with the prefix bound
   k² mxs(Σ_{l<j} v_l) ≤ K0 (Σ_{l<j} mxs s_l + L y) in place of `Prefix` (`substack_slack`), the additive-remainder
   split for the ReLU prop channel (`prefix_split_add`), the α = 1 reading (`prefix_slack_one`: the engine's L^-1/2
   `prop` entry), and the L² and Doob forms that DC stands for (`prefix_l2`, `prefix_max_slack`). -/
import Mathlib.Probability.Martingale.OptionalStopping
import TensorEngine.Proofs.TrainedStack.HalfStack

open Finset

namespace TensorEngine.DepthRay

open MeasureTheory ProbabilityTheory

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n L : ℕ}

local notation "𝔼" => EuclideanSpace ℝ (Fin n)

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- Inner products of L² variables are integrable. -/
theorem integrable_inner_of_memLp {f g : Ω → 𝔼} (hf : MemLp f 2 volume) (hg : MemLp g 2 volume) :
    Integrable (fun ω => inner ℝ (f ω) (g ω)) volume := by
  refine Integrable.mono' ((hf.integrable_norm_pow (by norm_num)).add (hg.integrable_norm_pow (by norm_num))
    |>.const_mul (1 / 2)) (hf.aestronglyMeasurable.inner hg.aestronglyMeasurable) (Filter.Eventually.of_forall fun ω => ?_)
  have := norm_inner_le_norm (𝕜 := ℝ) (f ω) (g ω)
  simp only [Real.norm_eq_abs, Pi.add_apply] at this ⊢
  nlinarith [sq_nonneg (‖f ω‖ - ‖g ω‖), norm_nonneg (f ω), norm_nonneg (g ω), abs_nonneg (inner ℝ (f ω) (g ω))]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- E‖f + g‖² expanded. -/
theorem integral_norm_add_sq {f g : Ω → 𝔼} (hf : MemLp f 2 volume) (hg : MemLp g 2 volume) :
    ∫ ω, ‖f ω + g ω‖ ^ 2 = (∫ ω, ‖f ω‖ ^ 2) + 2 * (∫ ω, inner ℝ (f ω) (g ω)) + ∫ ω, ‖g ω‖ ^ 2 := by
  have h1 : Integrable (fun ω => ‖f ω‖ ^ 2) volume := hf.integrable_norm_pow (by norm_num)
  have h2 : Integrable (fun ω => 2 * inner ℝ (f ω) (g ω)) volume :=
    (integrable_inner_of_memLp hf hg).const_mul 2
  have h3 : Integrable (fun ω => ‖g ω‖ ^ 2) volume := hg.integrable_norm_pow (by norm_num)
  simp_rw [norm_add_sq_real]
  rw [integral_add (f := fun ω => ‖f ω‖ ^ 2 + 2 * inner ℝ (f ω) (g ω)) (g := fun ω => ‖g ω‖ ^ 2) (h1.add h2) h3,
    integral_add h1 h2, MeasureTheory.integral_const_mul]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- Cauchy–Schwarz in L²: (E⟨f, g⟩)² ≤ E‖f‖² E‖g‖². -/
theorem integral_inner_sq_le {f g : Ω → 𝔼} (hf : MemLp f 2 volume) (hg : MemLp g 2 volume) :
    (∫ ω, inner ℝ (f ω) (g ω)) ^ 2 ≤ (∫ ω, ‖f ω‖ ^ 2) * ∫ ω, ‖g ω‖ ^ 2 := by
  set a := ∫ ω, ‖f ω‖ ^ 2
  set b := ∫ ω, ‖g ω‖ ^ 2
  set c := ∫ ω, inner ℝ (f ω) (g ω)
  have h : ∀ t : ℝ, 0 ≤ a * (t * t) + 2 * c * t + b := fun t => by
    have e := integral_norm_add_sq (hf.const_smul t) hg
    simp only [Pi.smul_apply, norm_smul, inner_smul_left, mul_pow, Real.norm_eq_abs, sq_abs, conj_trivial] at e
    rw [MeasureTheory.integral_const_mul, MeasureTheory.integral_const_mul] at e
    have := integral_nonneg (μ := volume) (f := fun ω => ‖t • f ω + g ω‖ ^ 2) fun ω => sq_nonneg _
    nlinarith [e, this]
  have := discrim_le_zero h
  unfold discrim at this
  nlinarith


omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- Minkowski in L²: √E‖f + g‖² ≤ √E‖f‖² + √E‖g‖². -/
theorem integral_norm_add_le {f g : Ω → 𝔼} (hf : MemLp f 2 volume) (hg : MemLp g 2 volume) :
    ∫ ω, ‖f ω + g ω‖ ^ 2 ≤ (Real.sqrt (∫ ω, ‖f ω‖ ^ 2) + Real.sqrt (∫ ω, ‖g ω‖ ^ 2)) ^ 2 := by
  have ha : 0 ≤ ∫ ω, ‖f ω‖ ^ 2 := integral_nonneg fun ω => sq_nonneg _
  have hb : 0 ≤ ∫ ω, ‖g ω‖ ^ 2 := integral_nonneg fun ω => sq_nonneg _
  have hc := integral_inner_sq_le hf hg
  have h2 : ∫ ω, inner ℝ (f ω) (g ω) ≤ Real.sqrt (∫ ω, ‖f ω‖ ^ 2) * Real.sqrt (∫ ω, ‖g ω‖ ^ 2) := by
    rw [← Real.sqrt_mul ha]
    exact Real.le_sqrt_of_sq_le hc
  rw [integral_norm_add_sq hf hg]
  nlinarith [Real.sq_sqrt ha, Real.sq_sqrt hb]

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- The orthogonal sum: the second moment of a sum of pairwise orthogonal L² variables is the sum of second moments. -/
theorem integral_norm_sum_sq {ξ : ℕ → Ω → 𝔼} (hξ2 : ∀ l, MemLp (ξ l) 2 volume)
    (horth : ∀ l j, l ≠ j → ∫ ω, inner ℝ (ξ l ω) (ξ j ω) = 0) (j : ℕ) :
    ∫ ω, ‖∑ l ∈ range j, ξ l ω‖ ^ 2 = ∑ l ∈ range j, ∫ ω, ‖ξ l ω‖ ^ 2 := by
  have e : ∀ ω, ‖∑ l ∈ range j, ξ l ω‖ ^ 2 = ∑ l ∈ range j, ∑ m ∈ range j, inner ℝ (ξ l ω) (ξ m ω) := fun ω => by
    rw [← real_inner_self_eq_norm_sq, sum_inner]
    exact Finset.sum_congr rfl fun l _ => by rw [inner_sum]
  simp_rw [e]
  rw [integral_finsetSum _ fun l _ => integrable_finsetSum _ fun m _ => integrable_inner_of_memLp (hξ2 l) (hξ2 m)]
  refine Finset.sum_congr rfl fun l hl => ?_
  rw [integral_finsetSum _ fun m _ => integrable_inner_of_memLp (hξ2 l) (hξ2 m),
    Finset.sum_eq_single l (fun m _ hm => horth l m hm.symm) (fun h => absurd hl h)]
  simp_rw [real_inner_self_eq_norm_sq]

/-- Cauchy–Schwarz for a finite sum of vectors: ‖Σ_{l<j} v_l‖² ≤ j Σ_{l<j} ‖v_l‖². -/
theorem norm_sum_sq_le (v : ℕ → 𝔼) (j : ℕ) : ‖∑ l ∈ range j, v l‖ ^ 2 ≤ j * ∑ l ∈ range j, ‖v l‖ ^ 2 := by
  have h2 := sq_sum_le_card_mul_sum_sq (s := range j) (f := fun l => ‖v l‖)
  simp only [Finset.card_range] at h2
  exact (pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le (range j) v) 2).trans h2

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- E‖Σ_{l<j} b_l‖² ≤ j Σ_{l<j} E‖b_l‖². -/
theorem integral_norm_sum_sq_le {b : ℕ → Ω → 𝔼} (hb2 : ∀ l, MemLp (b l) 2 volume) (j : ℕ) :
    ∫ ω, ‖∑ l ∈ range j, b l ω‖ ^ 2 ≤ j * ∑ l ∈ range j, ∫ ω, ‖b l ω‖ ^ 2 := by
  have hi : ∀ l, Integrable (fun ω => ‖b l ω‖ ^ 2) volume := fun l => (hb2 l).integrable_norm_pow (by norm_num)
  rw [← integral_finsetSum _ fun l _ => hi l, ← integral_const_mul]
  exact integral_mono_of_nonneg (Filter.Eventually.of_forall fun ω => sq_nonneg _)
    ((integrable_finsetSum _ fun l _ => hi l).const_mul _)
    (Filter.Eventually.of_forall fun ω => norm_sum_sq_le (fun l => b l ω) j)

omit [IsProbabilityMeasure (volume : Measure Ω)] in
/-- **DC's expectation form with the 1/L scalings** (`assumptions.DEPTH_COHERENCE` at either α): orthogonal martingale
    part ξ_l with E‖ξ_l‖² ≤ (V/L) E d_l² (the incoherent prop sum, k = c0 L^-α) plus a coherent part b_l with
    Σ_{l<j} E‖b_l‖² ≤ (B/L²) Σ_{l<j} E d_l² give E‖Σ_{l<j}(ξ_l + b_l)‖² ≤ (√V + √B)² / L · Σ_{l<j} E d_l². -/
theorem prefix_l2 (hL : 0 < L) (ξ b : ℕ → Ω → 𝔼) (d : ℕ → Ω → ℝ) {V B : ℝ}
    (hV : 0 ≤ V) (hB : 0 ≤ B)
    (hξ2 : ∀ l, MemLp (ξ l) 2 volume) (hb2 : ∀ l, MemLp (b l) 2 volume)
    (horth : ∀ l j, l ≠ j → ∫ ω, inner ℝ (ξ l ω) (ξ j ω) = 0)
    (hξ : ∀ l < L, ∫ ω, ‖ξ l ω‖ ^ 2 ≤ V / L * ∫ ω, d l ω ^ 2)
    (hb : ∀ j ≤ L, ∑ l ∈ range j, ∫ ω, ‖b l ω‖ ^ 2 ≤ B / L ^ 2 * ∑ l ∈ range j, ∫ ω, d l ω ^ 2) :
    ∀ j ≤ L, ∫ ω, ‖∑ l ∈ range j, (ξ l ω + b l ω)‖ ^ 2
      ≤ (Real.sqrt V + Real.sqrt B) ^ 2 / L * ∑ l ∈ range j, ∫ ω, d l ω ^ 2 := by
  intro j hj
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  set D := ∑ l ∈ range j, ∫ ω, d l ω ^ 2 with hD
  have hD0 : 0 ≤ D := Finset.sum_nonneg fun l _ => integral_nonneg fun ω => sq_nonneg _
  have hMem : ∀ (f : ℕ → Ω → 𝔼), (∀ l, MemLp (f l) 2 volume) →
      MemLp (fun ω => ∑ l ∈ range j, f l ω) 2 volume := fun f hf => by
    convert memLp_finsetSum' (range j) fun l _ => hf l using 1
    ext ω
    simp
  have ha : ∫ ω, ‖∑ l ∈ range j, ξ l ω‖ ^ 2 ≤ V / L * D := by
    rw [integral_norm_sum_sq hξ2 horth j, hD, Finset.mul_sum]
    exact Finset.sum_le_sum fun l hl => hξ l (lt_of_lt_of_le (Finset.mem_range.1 hl) hj)
  have hb' : ∫ ω, ‖∑ l ∈ range j, b l ω‖ ^ 2 ≤ B / L * D := by
    refine (integral_norm_sum_sq_le hb2 j).trans ?_
    have h1 := mul_le_mul hjL (hb j hj) (Finset.sum_nonneg fun l _ => integral_nonneg fun ω => sq_nonneg _) hLR.le
    have e : (L : ℝ) * (B / L ^ 2 * D) = B / L * D := by field_simp
    exact h1.trans e.le
  have e : ∀ ω, ∑ l ∈ range j, (ξ l ω + b l ω) = (∑ l ∈ range j, ξ l ω) + ∑ l ∈ range j, b l ω :=
    fun ω => Finset.sum_add_distrib
  simp_rw [e]
  refine (integral_norm_add_le (hMem ξ hξ2) (hMem b hb2)).trans ?_
  set q := D / L with hq
  have hq0 : 0 ≤ q := by positivity
  have hsa : Real.sqrt (∫ ω, ‖∑ l ∈ range j, ξ l ω‖ ^ 2) ≤ Real.sqrt V * Real.sqrt q := by
    rw [← Real.sqrt_mul hV]
    exact Real.sqrt_le_sqrt (by rw [hq]; linarith [div_mul_eq_mul_div V L D, mul_div_assoc V D (L : ℝ)])
  have hsb : Real.sqrt (∫ ω, ‖∑ l ∈ range j, b l ω‖ ^ 2) ≤ Real.sqrt B * Real.sqrt q := by
    rw [← Real.sqrt_mul hB]
    exact Real.sqrt_le_sqrt (by rw [hq]; linarith [div_mul_eq_mul_div B L D, mul_div_assoc B D (L : ℝ)])
  have hsum := add_le_add hsa hsb
  have h0 : 0 ≤ Real.sqrt (∫ ω, ‖∑ l ∈ range j, ξ l ω‖ ^ 2) + Real.sqrt (∫ ω, ‖∑ l ∈ range j, b l ω‖ ^ 2) := by
    positivity
  calc _ ≤ ((Real.sqrt V + Real.sqrt B) * Real.sqrt q) ^ 2 := pow_le_pow_left₀ h0 (by linarith) 2
    _ = (Real.sqrt V + Real.sqrt B) ^ 2 / L * D := by
      rw [mul_pow, Real.sq_sqrt hq0, hq]
      ring

/-- **DC's pathwise maximal form with additive slack** (Doob + Markov): if the orthogonal part's squared partial sums
    form a submartingale, the running maximum of ‖Σ_{l<j}(ξ_l + b_l)‖² exceeds y with probability at most
    4 (Σ E‖ξ_l‖² + L Σ E‖b_l‖²) / y: the L·y of `PrefixSlack` is what a martingale maximal bound delivers. -/
theorem prefix_max_slack (ℱ : Filtration ℕ (inferInstance : MeasurableSpace Ω))
    (ξ b : ℕ → Ω → 𝔼) (hξ2 : ∀ l, MemLp (ξ l) 2 volume) (hb2 : ∀ l, MemLp (b l) 2 volume)
    (horth : ∀ l j, l ≠ j → ∫ ω, inner ℝ (ξ l ω) (ξ j ω) = 0)
    (hsub : Submartingale (fun j ω => ‖∑ l ∈ range j, ξ l ω‖ ^ 2) ℱ volume) {y : ℝ} (hy : 0 < y) :
    volume {ω | ∃ j ≤ L, y < ‖∑ l ∈ range j, (ξ l ω + b l ω)‖ ^ 2}
      ≤ ENNReal.ofReal (4 * ((∑ l ∈ range L, ∫ ω, ‖ξ l ω‖ ^ 2) + L * ∑ l ∈ range L, ∫ ω, ‖b l ω‖ ^ 2) / y) := by
  set A := ∑ l ∈ range L, ∫ ω, ‖ξ l ω‖ ^ 2 with hA
  set Bs := ∑ l ∈ range L, ∫ ω, ‖b l ω‖ ^ 2 with hBs
  have hA0 : 0 ≤ A := Finset.sum_nonneg fun l _ => integral_nonneg fun ω => sq_nonneg _
  have hB0 : 0 ≤ Bs := Finset.sum_nonneg fun l _ => integral_nonneg fun ω => sq_nonneg _
  set ε : NNReal := Real.toNNReal (y / 4) with hε
  have hεR : (ε : ℝ) = y / 4 := Real.coe_toNNReal _ (by positivity)
  have hεpos : 0 < (ε : ℝ) := by rw [hεR]; positivity
  have hbi : ∀ l, Integrable (fun ω => ‖b l ω‖ ^ 2) volume := fun l => (hb2 l).integrable_norm_pow (by norm_num)
  set g : Ω → ℝ := fun ω => L * ∑ l ∈ range L, ‖b l ω‖ ^ 2 with hg
  have hgi : Integrable g volume := (integrable_finsetSum _ fun l _ => hbi l).const_mul _
  have hgint : ∫ ω, g ω = L * Bs := by
    rw [hg, integral_const_mul, integral_finsetSum _ fun l _ => hbi l]
  set E1 : Set Ω := {ω | (ε : ℝ) ≤ (range (L + 1)).sup' nonempty_range_add_one
    fun k => ‖∑ l ∈ range k, ξ l ω‖ ^ 2} with hE1
  set E2 : Set Ω := {ω | (ε : ℝ) ≤ g ω} with hE2
  have hsub' : {ω | ∃ j ≤ L, y < ‖∑ l ∈ range j, (ξ l ω + b l ω)‖ ^ 2} ⊆ E1 ∪ E2 := by
    rintro ω ⟨j, hj, hω⟩
    have hs : ∑ l ∈ range j, (ξ l ω + b l ω) = (∑ l ∈ range j, ξ l ω) + ∑ l ∈ range j, b l ω :=
      Finset.sum_add_distrib
    rw [hs] at hω
    have h2 : ‖(∑ l ∈ range j, ξ l ω) + ∑ l ∈ range j, b l ω‖ ^ 2
        ≤ 2 * ‖∑ l ∈ range j, ξ l ω‖ ^ 2 + 2 * ‖∑ l ∈ range j, b l ω‖ ^ 2 := by
      have := norm_add_le (∑ l ∈ range j, ξ l ω) (∑ l ∈ range j, b l ω)
      nlinarith [norm_nonneg ((∑ l ∈ range j, ξ l ω) + ∑ l ∈ range j, b l ω), norm_nonneg (∑ l ∈ range j, ξ l ω),
        norm_nonneg (∑ l ∈ range j, b l ω), sq_nonneg (‖∑ l ∈ range j, ξ l ω‖ - ‖∑ l ∈ range j, b l ω‖)]
    by_cases hM : y / 4 ≤ ‖∑ l ∈ range j, ξ l ω‖ ^ 2
    · left
      show (ε : ℝ) ≤ _
      rw [hεR]
      exact hM.trans (Finset.le_sup' (fun k => ‖∑ l ∈ range k, ξ l ω‖ ^ 2)
        (Finset.mem_range.2 (Nat.lt_succ_of_le hj)))
    · right
      have hB : ‖∑ l ∈ range j, b l ω‖ ^ 2 ≤ g ω := by
        refine (norm_sum_sq_le (fun l => b l ω) j).trans ?_
        have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
        have hsum : ∑ l ∈ range j, ‖b l ω‖ ^ 2 ≤ ∑ l ∈ range L, ‖b l ω‖ ^ 2 :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hj) fun _ _ _ => sq_nonneg _
        exact mul_le_mul hjL hsum (Finset.sum_nonneg fun l _ => sq_nonneg _) (Nat.cast_nonneg _)
      show (ε : ℝ) ≤ g ω
      rw [hεR]
      linarith
  have hE1r : (ε : ℝ) * volume.real E1 ≤ A := by
    have hmax := maximal_ineq hsub (fun j ω => sq_nonneg _) (ε := ε) L
    have hint := integral_norm_sum_sq hξ2 horth L
    have hle : ∫ ω in E1, ‖∑ l ∈ range L, ξ l ω‖ ^ 2 ≤ A :=
      (setIntegral_le_integral (hsub.integrable L) (Filter.Eventually.of_forall fun ω => sq_nonneg _)).trans hint.le
    have hI0 : 0 ≤ ∫ ω in E1, ‖∑ l ∈ range L, ξ l ω‖ ^ 2 :=
      setIntegral_nonneg_of_ae_restrict (Filter.Eventually.of_forall fun ω => sq_nonneg _)
    have h := ENNReal.toReal_le_of_le_ofReal hI0 hmax
    rw [ENNReal.toReal_mul, ENNReal.coe_toReal] at h
    exact h.trans hle
  have hE2r : (ε : ℝ) * volume.real E2 ≤ L * Bs :=
    (mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun ω => ?_) hgi ε).trans hgint.le
  · have hfin : volume.real (E1 ∪ E2) ≤ 4 * (A + L * Bs) / y := by
      refine (measureReal_union_le E1 E2).trans ?_
      have : volume.real E1 + volume.real E2 ≤ (A + L * Bs) / ε := by
        rw [le_div_iff₀ hεpos]
        nlinarith
      refine this.trans (le_of_eq ?_)
      rw [hεR]
      field_simp
    rw [← ENNReal.ofReal_toReal (measure_ne_top volume _)]
    refine ENNReal.ofReal_le_ofReal ((measureReal_mono hsub').trans hfin)
  · exact mul_nonneg (Nat.cast_nonneg _) (Finset.sum_nonneg fun l _ => sq_nonneg _)

end TensorEngine.DepthRay

namespace TensorEngine.Rules.TrainedDeep

variable {T n : ℕ}

section
variable (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ)

/-- DC: the α-uniform prefix predicate with additive slack (independent-reading units; T is the number of tokens). -/
def PrefixSlack (v : ℕ → Fin T → Fin n → ℝ) (L : ℕ) (K0 y : ℝ) : Prop :=
  ∀ j ≤ L, mxs T n (fun i a => ∑ l ∈ range j, k * v l i a)
    ≤ K0 * k ^ 2 * (∑ l ∈ range j, mxs T n (subs S k x0 s0 l) + L * y)

/-- **The DC Gronwall.** If the own channels' depth sums are at most c2 and the prop channel satisfies DC(K0, y), then
    mxs s_j ≤ (4 mxs s_0 + 4 c2 + 4 K0 k² L y) exp(4 K0 k² L) for every j ≤ L: uniform in the depth iff k² L = O(1). -/
theorem substack_slack {c2 K0 y : ℝ} (L : ℕ) (hL : 0 < L) (hK : 0 ≤ K0) (hy : 0 ≤ y)
    (hown : ∀ j ≤ L, k ^ 2 * mxs T n (subsum S k x0 s0 j 0) + k ^ 2 * mxs T n (subsum S k x0 s0 j 1) ≤ c2)
    (hP : PrefixSlack S k x0 s0 (fun l => (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2) L K0 y) :
    ∀ j ≤ L, mxs T n (subs S k x0 s0 j)
      ≤ (4 * mxs T n s0 + 4 * c2 + 4 * K0 * k ^ 2 * L * y) * Real.exp (4 * K0 * k ^ 2 * L) := by
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hk := sq_nonneg k
  have hc2 : 0 ≤ c2 := le_trans (by have := mxs_nonneg (subsum S k x0 s0 0 0)
                                    have := mxs_nonneg (subsum S k x0 s0 0 1); positivity) (hown 0 (Nat.zero_le _))
  have hKk : 0 ≤ K0 * k ^ 2 := by positivity
  set A0 := 4 * mxs T n s0 + 4 * c2 + 4 * K0 * k ^ 2 * L * y with hA0
  have hA0n : 0 ≤ A0 := by have := mxs_nonneg s0; positivity
  have hrec : ∀ j ≤ L, (∀ l < j, mxs T n (subs S k x0 s0 l) ≤ A0 * (1 + 4 * K0 * k ^ 2) ^ L) →
      mxs T n (subs S k x0 s0 j) ≤ A0 + 4 * K0 * k ^ 2 * ∑ l ∈ range j, mxs T n (subs S k x0 s0 l) := fun j hj _ => by
    have hsplit := mxs_split4 s0 (subsum S k x0 s0 j 0) (subsum S k x0 s0 j 1) (subsum S k x0 s0 j 2) k
    rw [← subs_eq] at hsplit
    have h1 := hown j hj
    have h2 : k ^ 2 * mxs T n (subsum S k x0 s0 j 2)
        ≤ K0 * k ^ 2 * (∑ l ∈ range j, mxs T n (subs S k x0 s0 l) + L * y) := by
      have := hP j hj
      simp only [← Finset.mul_sum, mxs_smul] at this
      exact this
    rw [hA0]
    nlinarith
  intro j hj
  have hβ : 0 ≤ 4 * K0 * k ^ 2 := by positivity
  have hg := gronwall_ball hA0n hβ L le_rfl hrec j hj
  refine hg.trans (mul_le_mul_of_nonneg_left ?_ hA0n)
  calc (1 + 4 * K0 * k ^ 2) ^ j ≤ Real.exp (4 * K0 * k ^ 2) ^ j :=
        pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (4 * K0 * k ^ 2)]) j
    _ = Real.exp (j * (4 * K0 * k ^ 2)) := by rw [← Real.exp_nat_mul]
    _ ≤ Real.exp (4 * K0 * k ^ 2 * L) :=
        Real.exp_le_exp.2 (by nlinarith [mul_le_mul_of_nonneg_right (show (j : ℝ) ≤ L by exact_mod_cast hj) hβ])

/-- **The additive-remainder split for the ReLU prop channel**: DC(K0, y) of the base maps on the moved input and an
    additive remainder bound k² L Σ_l mxs(rem_l) ≤ c3 give DC of the prop channel up to 2 γ² K0 and 2 c3. -/
theorem prefix_split_add {L : ℕ} {γ K0 y c3 : ℝ}
    (hQ : PrefixSlack S k x0 s0 (initProp S k x0 s0) L K0 y)
    (hR : k ^ 2 * L * ∑ l ∈ range L, mxs T n (remProp S k x0 s0 γ l) ≤ c3) :
    ∀ j ≤ L, mxs T n (fun i a => ∑ l ∈ range j, k * (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i a)
      ≤ 2 * γ ^ 2 * K0 * k ^ 2 * (∑ l ∈ range j, mxs T n (subs S k x0 s0 l) + L * y) + 2 * c3 := by
  intro j hj
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hk := sq_nonneg k
  have e : (fun i a => ∑ l ∈ range j, k * (S l).db (subx S k x0 s0 l) (subs S k x0 s0 l) 2 i a)
      = fun i a => (∑ l ∈ range j, k * remProp S k x0 s0 γ l i a) + γ * ∑ l ∈ range j, k * initProp S k x0 s0 l i a := by
    funext i a
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun l _ => by simp only [remProp]; ring
  rw [e]
  refine (mxs_split2 _ _ γ).trans ?_
  have hrem : mxs T n (fun i a => ∑ l ∈ range j, k * remProp S k x0 s0 γ l i a)
      ≤ k ^ 2 * L * ∑ l ∈ range L, mxs T n (remProp S k x0 s0 γ l) := by
    have h1 := mxs_sum_range_le j (fun l i a => k * remProp S k x0 s0 γ l i a)
    simp only [mxs_smul (k := k)] at h1
    rw [← Finset.mul_sum] at h1
    have h2 : ∑ l ∈ range j, mxs T n (remProp S k x0 s0 γ l) ≤ ∑ l ∈ range L, mxs T n (remProp S k x0 s0 γ l) :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hj) fun _ _ _ => mxs_nonneg _
    have h3 : 0 ≤ ∑ l ∈ range j, mxs T n (remProp S k x0 s0 γ l) := Finset.sum_nonneg fun l _ => mxs_nonneg _
    have h4 : 0 ≤ ∑ l ∈ range L, mxs T n (remProp S k x0 s0 γ l) := Finset.sum_nonneg fun l _ => mxs_nonneg _
    calc _ ≤ _ := h1
      _ = k ^ 2 * ((j : ℝ) * ∑ l ∈ range j, mxs T n (remProp S k x0 s0 γ l)) := by ring
      _ ≤ k ^ 2 * (L * ∑ l ∈ range L, mxs T n (remProp S k x0 s0 γ l)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul hjL h2 h3 (Nat.cast_nonneg _)) hk
      _ = _ := by ring
  have hQj := mul_le_mul_of_nonneg_left (hQ j hj) (sq_nonneg γ)
  nlinarith

/-- **DC in terms of the largest stream change**: with mxs s_l ≤ M for l < L, DC(K0, y) bounds the prefix sum of any
    changes v_l by K0 k² (j M + L y). -/
theorem prefix_slack_le {v : ℕ → Fin T → Fin n → ℝ} {L : ℕ} {K0 y M : ℝ} (hK : 0 ≤ K0)
    (hM : ∀ l < L, mxs T n (subs S k x0 s0 l) ≤ M) (hP : PrefixSlack S k x0 s0 v L K0 y) :
    ∀ j ≤ L, mxs T n (fun i a => ∑ l ∈ range j, k * v l i a) ≤ K0 * k ^ 2 * (j * M + L * y) := by
  intro j hj
  have hS : ∑ l ∈ range j, mxs T n (subs S k x0 s0 l) ≤ j * M := by
    calc _ ≤ ∑ _l ∈ range j, M :=
          Finset.sum_le_sum fun l hl => hM l (by have := Finset.mem_range.1 hl; omega)
      _ = j * M := by simp
  have := mul_nonneg hK (sq_nonneg k)
  exact (hP j hj).trans (mul_le_mul_of_nonneg_left (by linarith) this)

/-- **α = 1: DC gives the engine's `prop` entry O(L^-1/2) in root mean square.** At k = c0 / L, mxs s_l ≤ M for
    l < L and DC(K0, y): mxs(Σ_{l<j} k v_l) ≤ K0 c0² (M + y) / L for every j ≤ L. Cauchy–Schwarz alone gives only
    O(1) (K0 = L). -/
theorem prefix_slack_one {v : ℕ → Fin T → Fin n → ℝ} {L : ℕ} (hL : 0 < L) {c0 K0 y M : ℝ} (hK : 0 ≤ K0)
    (hM : ∀ l < L, mxs T n (subs S (c0 / L) x0 s0 l) ≤ M) (hP : PrefixSlack S (c0 / L) x0 s0 v L K0 y) :
    ∀ j ≤ L, mxs T n (fun i a => ∑ l ∈ range j, c0 / L * v l i a) ≤ K0 * c0 ^ 2 * (M + y) / L := by
  intro j hj
  have hLR : (0 : ℝ) < L := by exact_mod_cast hL
  have hM0 : 0 ≤ M := (mxs_nonneg _).trans (hM 0 hL)
  have h := prefix_slack_le S (c0 / L) x0 s0 hK hM hP j hj
  refine h.trans ?_
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have : K0 * (c0 / L) ^ 2 * (L * M + L * y) = K0 * c0 ^ 2 * (M + y) / L := by field_simp
  rw [← this]
  exact mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
end

end TensorEngine.Rules.TrainedDeep
