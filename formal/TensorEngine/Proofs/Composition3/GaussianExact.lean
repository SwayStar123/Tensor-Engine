/- Round 3, composition: non-vacuity of the exact form (vi) and the divergence (vii) of `residual_mlp_stream`.

   Under Gaussian init with x0 ≠ 0 and v2 ≠ 0 the stream is a.s. nonzero at every depth, which discharges the
   hypothesis (vi) and (vii) state: given (x_l, U_l), the next stream's first coordinate is x_{l,0} + c (V_l φ)_0
   with (V_l φ)_0 Gaussian of variance v2 |φ|² (V_l ⟂ (x_l, U_l)); if φ = act(h) ≠ 0 it hits the one value that would
   make it 0 with probability 0 (Fubini over the law of (x_l, U_l)), and if φ = 0 then x_{l+1} = x_l. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.Composition3.Claims
import TensorEngine.Proofs.Composition3.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace Comp3

open Ops

set_option linter.unusedSectionVars false

/-- A nonzero linear combination of independent N(0, v) entries (v ≠ 0), scaled by k ≠ 0, avoids any given value
    almost surely. -/
theorem gaussian_lincomb_ne {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {m : ℕ} (v : NNReal) (hv : v ≠ 0) (k : ℝ) (hk : k ≠ 0) (V : Fin m → Ω → ℝ) (x : Fin m → ℝ) (hx : x ≠ 0)
    (b : ℝ) (hlaw : ∀ l, HasLaw (V l) (gaussianReal 0 v)) (hind : iIndepFun V) :
    ∀ᵐ ω, (∑ l, V l ω * x l) * k ≠ b := by
  obtain ⟨hL2, hmean, hvar, _, _⟩ := gaussian_row_hypotheses v k V x hlaw hind
  have hvec : HasGaussianLaw (fun ω => (V · ω)) volume :=
    iIndepFun.hasGaussianLaw (fun l => (hlaw l).hasGaussianLaw) hind
  set L : (Fin m → ℝ) →L[ℝ] ℝ := ∑ l, (x l * k) • ContinuousLinearMap.proj l with hLdef
  have hL : ∀ y : Fin m → ℝ, L y = (∑ l, y l * x l) * k := by
    intro y
    simp only [hLdef, FunLike.coe_sum, Finset.sum_apply, FunLike.coe_smul,
      Pi.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul, Finset.sum_mul]
    exact Finset.sum_congr rfl fun l _ => by ring
  set h : Ω → ℝ := fun ω => (∑ l, V l ω * x l) * k with hhdef
  have hgauss : HasGaussianLaw h volume := by
    have := hvec.map_fun L
    simp only [hL] at this
    exact this
  have hhL2 : MemLp h 2 := (memLp_finsetSum _ fun l _ => (hL2 l).mul_const (x l)).mul_const k
  have hhmean : ∫ ω, h ω = 0 := by
    simp only [hhdef]
    rw [integral_mul_const, integral_finsetSum _ fun l _ => ((hL2 l).integrable one_le_two).mul_const _]
    simp [integral_mul_const, hmean]
  have hh2 : ∫ ω, h ω ^ 2 = k ^ 2 * ((v : ℝ) * ∑ l, x l ^ 2) := by
    have hv' : ∀ l, ∫ ω, (V l ω) ^ 2 = (Real.sqrt v) ^ 2 := fun l => by
      rw [hvar l, Real.sq_sqrt v.coe_nonneg]
    have := Gram.second_moment_orth (Real.sqrt v) V x hL2 (Gram.orth_of_iIndepFun V hL2 hind hmean) hv'
    rw [Real.sq_sqrt v.coe_nonneg] at this
    rw [← this, ← integral_const_mul]
    congr 1; ext ω; simp only [hhdef]; ring
  have hxpos : 0 < ∑ l, x l ^ 2 := by
    obtain ⟨l, hl⟩ := Function.ne_iff.mp hx
    exact lt_of_lt_of_le (lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 hl)))
      (Finset.single_le_sum (f := fun l => x l ^ 2) (fun l _ => sq_nonneg _) (Finset.mem_univ l))
  have hvpos : (0 : ℝ) < v := lt_of_le_of_ne v.coe_nonneg (fun h => hv (by exact_mod_cast h.symm))
  have hVarpos : 0 < Var[h; volume] := by
    rw [variance_of_integral_eq_zero hhL2.aemeasurable hhmean, hh2]
    have : 0 < k ^ 2 := by positivity
    positivity
  have hlawh := hgauss.map_eq_gaussianReal
  rw [hhmean] at hlawh
  have hne : (Var[h; volume]).toNNReal ≠ 0 := by
    simp only [ne_eq, Real.toNNReal_eq_zero, not_le]; exact hVarpos
  have := nullSingletonClass_gaussianReal (μ := 0) hne
  have hzero : volume {ω | h ω = b} = 0 := by
    have hset : MeasurableSet ({b} : Set ℝ) := measurableSet_singleton b
    rw [show {ω | h ω = b} = h ⁻¹' {b} by ext; simp, ← Measure.map_apply_of_aemeasurable hhL2.aemeasurable hset,
      hlawh, measure_singleton]
  rw [ae_iff]
  simpa only [ne_eq, not_not] using hzero

/-- One block keeps the stream a.s. nonzero: Z = (stream, first matrix) is independent of the second matrix V whose
    row i0 has iid N(0, v2) entries (v2 ≠ 0); the next stream is y(Z) + a ((V φ(Z)) k2). -/
theorem step_ae_ne_zero {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {α : Type*} [MeasurableSpace α] {n m : ℕ} (i0 : Fin n) (Z : Ω → α) (V : Ω → Fin n → Fin m → ℝ)
    (hZ : Measurable Z) (hV : Measurable V) (hind : IndepFun Z V) (v2 : NNReal) (hv2 : v2 ≠ 0)
    (hlaw : ∀ j, HasLaw (fun ω => V ω i0 j) (gaussianReal 0 v2)) (hrow : iIndepFun (fun j ω => V ω i0 j))
    (y : α → Fin n → ℝ) (φ : α → Fin m → ℝ) (hy : Measurable y) (hφ : Measurable φ) (a k2 : ℝ)
    (hprev : ∀ᵐ ω, y (Z ω) ≠ 0) :
    ∀ᵐ ω, (fun i => y (Z ω) i + a * ((∑ j, V ω i j * φ (Z ω) j) * k2)) ≠ 0 := by
  by_cases hc : a * k2 = 0
  · filter_upwards [hprev] with ω hω
    have : (fun i => y (Z ω) i + a * ((∑ j, V ω i j * φ (Z ω) j) * k2)) = y (Z ω) := by
      funext i
      have : a * ((∑ j, V ω i j * φ (Z ω) j) * k2) = (∑ j, V ω i j * φ (Z ω) j) * (a * k2) := by ring
      rw [this, hc, mul_zero, add_zero]
    rw [this]; exact hω
  set S : Set (α × (Fin n → Fin m → ℝ)) :=
    {p | φ p.1 ≠ 0 ∧ y p.1 i0 + a * ((∑ j, p.2 i0 j * φ p.1 j) * k2) = 0} with hSdef
  have hS : MeasurableSet S := by
    refine ((measurableSet_eq_fun (hφ.comp measurable_fst) measurable_const).compl).inter ?_
    refine measurableSet_eq_fun ?_ measurable_const
    have h1 : Measurable (fun p : α × (Fin n → Fin m → ℝ) => y p.1 i0) :=
      (measurable_pi_apply i0).comp (hy.comp measurable_fst)
    refine h1.add (Measurable.const_mul ((Finset.measurable_sum _ fun j _ => ?_).mul_const k2) a)
    have h2 : Measurable (fun p : α × (Fin n → Fin m → ℝ) => p.2 i0 j) := by fun_prop
    exact h2.mul ((measurable_pi_apply j).comp (hφ.comp measurable_fst))
  have hslice : ∀ z, (Measure.map V volume) (Prod.mk z ⁻¹' S) = 0 := by
    intro z
    by_cases hz : φ z = 0
    · have : Prod.mk z ⁻¹' S = ∅ := by ext w; simp [hSdef, hz]
      rw [this, measure_empty]
    · have hms : MeasurableSet (Prod.mk z ⁻¹' S) := measurable_prodMk_left hS
      rw [Measure.map_apply hV hms]
      have hnull := gaussian_lincomb_ne v2 hv2 (a * k2) hc (fun j ω => V ω i0 j) (φ z) hz (-(y z i0)) hlaw hrow
      rw [ae_iff] at hnull
      refine measure_mono_null (fun ω hω => ?_) hnull
      simp only [Set.mem_preimage, hSdef, Set.mem_setOf_eq] at hω
      simp only [ne_eq, not_not, Set.mem_setOf_eq]
      linarith [hω.2, show a * ((∑ j, V ω i0 j * φ z j) * k2) = (∑ j, V ω i0 j * φ z j) * (a * k2) by ring]
  have hnull : volume {ω | (Z ω, V ω) ∈ S} = 0 := by
    rw [show {ω | (Z ω, V ω) ∈ S} = (fun ω => (Z ω, V ω)) ⁻¹' S from rfl,
      ← Measure.map_apply (hZ.prodMk hV) hS,
      (indepFun_iff_map_prod_eq_prod_map_map hZ.aemeasurable hV.aemeasurable).mp hind, Measure.prod_apply hS]
    simp only [hslice, lintegral_zero]
  have hae : ∀ᵐ ω, (Z ω, V ω) ∉ S := by
    rw [ae_iff]; simpa only [not_not] using hnull
  filter_upwards [hprev, hae] with ω h1 h2 heq
  have hi := congrFun heq i0
  by_cases hz : φ (Z ω) = 0
  · apply h1
    funext i
    have := congrFun heq i
    simp only [hz, Pi.zero_apply, mul_zero, Finset.sum_const_zero, zero_mul, add_zero] at this
    exact this
  · exact h2 ⟨hz, hi⟩

/-- The two weight matrices of block l on the space of `mlpStreamGaussianInit`. -/
def gU (n m : ℕ) : ℕ → (ℕ → (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ)) → Fin m → Fin n → ℝ :=
  fun l ω j p => (ω l).1 (j, p)

def gV (n m : ℕ) : ℕ → (ℕ → (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ)) → Fin n → Fin m → ℝ :=
  fun l ω i j => (ω l).2 (i, j)

/-- The Gaussian facts of `mlpStreamGaussianInit`. -/
theorem mlpStreamGaussian_facts (n m : ℕ) (v1 v2 : NNReal) :
    (∀ l, Measurable (gU n m l)) ∧ (∀ l, Measurable (gV n m l)) ∧
    iIndepFun (fun l ω => (gU n m l ω, gV n m l ω)) (mlpStreamGaussianInit n m v1 v2) ∧
    (∀ l, IndepFun (gU n m l) (gV n m l) (mlpStreamGaussianInit n m v1 v2)) ∧
    (∀ l j, iIndepFun (fun p ω => gU n m l ω j p) (mlpStreamGaussianInit n m v1 v2)) ∧
    (∀ l j p, HasLaw (fun ω => gU n m l ω j p) (gaussianReal 0 v1) (mlpStreamGaussianInit n m v1 v2)) ∧
    (∀ l i, iIndepFun (fun j ω => gV n m l ω i j) (mlpStreamGaussianInit n m v1 v2)) ∧
    (∀ l i j, HasLaw (fun ω => gV n m l ω i j) (gaussianReal 0 v2) (mlpStreamGaussianInit n m v1 v2)) := by
  set T := ℕ → (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ)
  set μ := mlpStreamGaussianInit n m v1 v2 with hμ
  have hX : ∀ _l : ℕ, Measurable (fun (q : (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ)) =>
      ((fun j p => q.1 (j, p) : Fin m → Fin n → ℝ), (fun i j => q.2 (i, j) : Fin n → Fin m → ℝ))) :=
    fun _ => by fun_prop
  have hev : ∀ l, μ.map (fun ω : T => ω l)
      = (Measure.pi fun _ => gaussianReal 0 v1).prod (Measure.pi fun _ => gaussianReal 0 v2) := fun l =>
    Measure.infinitePi_map_eval _ l
  have hmap1 : ∀ l, μ.map (fun ω : T => (ω l).1) = Measure.pi fun _ => gaussianReal 0 v1 := fun l => by
    rw [show (fun ω : T => (ω l).1) = Prod.fst ∘ (fun ω : T => ω l) from rfl,
      ← Measure.map_map measurable_fst (measurable_pi_apply l), hev l, Measure.map_fst_prod, measure_univ, one_smul]
  have hmap2 : ∀ l, μ.map (fun ω : T => (ω l).2) = Measure.pi fun _ => gaussianReal 0 v2 := fun l => by
    rw [show (fun ω : T => (ω l).2) = Prod.snd ∘ (fun ω : T => ω l) from rfl,
      ← Measure.map_map measurable_snd (measurable_pi_apply l), hev l, Measure.map_snd_prod, measure_univ, one_smul]
  have hc1 := fun l => coords_of_map_eq_pi (μ := μ) (fun ω : T => (ω l).1)
    (measurable_fst.comp (measurable_pi_apply l)) _ (hmap1 l)
  have hc2 := fun l => coords_of_map_eq_pi (μ := μ) (fun ω : T => (ω l).2)
    (measurable_snd.comp (measurable_pi_apply l)) _ (hmap2 l)
  refine ⟨fun l => by unfold gU; fun_prop, fun l => by unfold gV; fun_prop, iIndepFun_infinitePi hX,
    fun l => indepFun_of_map_eq_prod (fun ω : T => ω l) (measurable_pi_apply l) _ _ (hev l)
      (fun (a : Fin m × Fin n → ℝ) (j : Fin m) (p : Fin n) => a (j, p))
      (fun (b : Fin n × Fin m → ℝ) (i : Fin n) (j : Fin m) => b (i, j)) (by fun_prop) (by fun_prop),
    fun l j => (hc1 l).1.precomp (pair_right_injective' j), fun l j p => (hc1 l).2 (j, p),
    fun l i => (hc2 l).1.precomp (pair_right_injective' i), fun l i j => (hc2 l).2 (i, j)⟩

theorem measurable_gaussianMlpStream (n m : ℕ) (a k1 k2 eps γ : ℝ) (act : ℝ → ℝ) (hact : Measurable act)
    (x0 : Fin n → ℝ) : ∀ l, Measurable (gaussianMlpStream n m a k1 k2 eps γ act x0 l) := by
  intro l
  induction l with
  | zero => exact measurable_const
  | succ l ih =>
    have hF := measurable_mlpBranch_block n m a k1 k2 eps γ act hact
    have hP : Measurable (fun ω : ℕ → (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ) => (gU n m l ω, gV n m l ω)) :=
      ((mlpStreamGaussian_facts n m 1 1).1 l).prodMk ((mlpStreamGaussian_facts n m 1 1).2.1 l)
    exact hF.comp (ih.prodMk hP)

end Comp3

open Comp3

/-- Non-vacuity of (vi): Gaussian init with x0 ≠ 0 and v2 ≠ 0 keeps the stream a.s. nonzero at every depth (any
    measurable act, any eps), and for eps = 0 and act in the flip class the exact closed form holds. -/
theorem residual_mlp_stream_gaussian_exact (n m : ℕ) (v1 v2 : NNReal) (a k1 k2 eps γ c : ℝ) (act : ℝ → ℝ)
    (x0 : Fin n → ℝ) (hact : Measurable act) (hx0 : x0 ≠ 0) (hv2 : v2 ≠ 0) :
    (∀ l, ∀ᵐ ω ∂(mlpStreamGaussianInit n m v1 v2), gaussianMlpStream n m a k1 k2 eps γ act x0 l ω ≠ 0) ∧
    ((∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) → eps = 0 → ∀ L : ℕ,
      ∫ ω, Ops.meanSquare n (gaussianMlpStream n m a k1 k2 eps γ act x0 L ω) ∂(mlpStreamGaussianInit n m v1 v2)
        = Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k2 ^ 2 * ((v2 : ℝ) * ((m : ℝ) * (c / 2 * (k1 ^ 2 * ((v1 : ℝ) *
          ((n : ℝ) * γ ^ 2))))))))) := by
  set T := ℕ → (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ)
  set μ := mlpStreamGaussianInit n m v1 v2 with hμ
  let ms : MeasureSpace T := ⟨μ⟩
  have hprob : @IsProbabilityMeasure T _ (@volume T ms) := (inferInstance : IsProbabilityMeasure μ)
  obtain ⟨hUm, hVm, hind, hUV, hUrow, hUlaw, hVrow, hVlaw⟩ := mlpStreamGaussian_facts n m v1 v2
  have G1 := fun l j => @gaussian_row_hypotheses T ms hprob n v1 0 (fun p ω => gU n m l ω j p) (fun _ => 0)
    (fun p => hUlaw l j p) (hUrow l j)
  have G2 := fun l i => @gaussian_row_hypotheses T ms hprob m v2 0 (fun j ω => gV n m l ω i j) (fun _ => 0)
    (fun j => hVlaw l i j) (hVrow l i)
  -- a.s. nonzero, for any act satisfying a square bound (take C large: act is only used through the stream here)
  have hx := measurable_gaussianMlpStream n m a k1 k2 eps γ act hact x0
  obtain ⟨i0⟩ : Nonempty (Fin n) := by
    by_contra h
    exact hx0 (funext fun i => (h ⟨i⟩).elim)
  have hnz : ∀ l, ∀ᵐ ω ∂μ, gaussianMlpStream n m a k1 k2 eps γ act x0 l ω ≠ 0 := by
    intro l
    induction l with
    | zero => exact Filter.Eventually.of_forall fun _ => hx0
    | succ l ih =>
      -- (x_l, U_l) ⟂ V_l: from the block's independence of x_l (filtration) and U_l ⟂ V_l
      have hPx : IndepFun (fun ω => (gU n m l ω, gV n m l ω)) (gaussianMlpStream n m a k1 k2 eps γ act x0 l) μ := by
        have hP : ∀ l, Measurable (fun ω : T => (gU n m l ω, gV n m l ω)) := fun l => (hUm l).prodMk (hVm l)
        have hrec' : ∀ l ω, gaussianMlpStream n m a k1 k2 eps γ act x0 (l + 1) ω
            = (fun q : (Fin n → ℝ) × ((Fin m → Fin n → ℝ) × (Fin n → Fin m → ℝ)) =>
                fun i => Ops.residualAdd (q.1 i) (mlpBranch k1 k2 eps γ act q.2.1 q.2.2 q.1 i) a)
              (gaussianMlpStream n m a k1 k2 eps γ act x0 l ω, (gU n m l ω, gV n m l ω)) := fun _ _ => rfl
        letI := ms
        haveI := hprob
        have hpast := measurable_past (Ω := T) (fun l ω => (gU n m l ω, gV n m l ω))
          (gaussianMlpStream n m a k1 k2 eps γ act x0) _ (measurable_mlpBranch_block n m a k1 k2 eps γ act hact)
          x0 (fun _ => rfl) hrec'
        exact indepFun_of_past (Ω := T) _ hP hind _ l (hpast l)
      have hZV : IndepFun (fun ω => (gaussianMlpStream n m a k1 k2 eps γ act x0 l ω, gU n m l ω)) (gV n m l) μ :=
        indepFun_pair_of_indep (Ω := T) _ _ _ (hx l) (hUm l) (hVm l) hPx.symm (hUV l)
      have hφ : Measurable (fun q : (Fin n → ℝ) × (Fin m → Fin n → ℝ) =>
          fun j => act ((∑ p, q.2 j p * Ops.rmsnormGain eps (fun _ => γ) q.1 p) * k1)) := by
        have hG := measurable_rmsnormGain n eps γ
        refine Measurable.of_eval fun j => hact.comp ((Finset.measurable_sum _ fun p _ => ?_).mul_const k1)
        have h1 : Measurable (fun q : (Fin n → ℝ) × (Fin m → Fin n → ℝ) => q.2 j p) := by fun_prop
        exact h1.mul ((measurable_pi_apply p).comp (hG.comp measurable_fst))
      have := @step_ae_ne_zero T ms hprob _ _ n m i0 _ (gV n m l) ((hx l).prodMk (hUm l)) (hVm l) hZV v2 hv2
        (fun j => hVlaw l i0 j) (hVrow l i0) Prod.fst _ measurable_fst hφ a k2 ih
      refine this.mono fun ω hω => ?_
      convert hω using 1
      funext i
      simp [gaussianMlpStream, Ops.residualAdd, Ops.linear_apply, gU, gV]
  refine ⟨hnz, fun hflip heps L => ?_⟩
  have key := @mlp_stream_init T ms hprob n m a k1 k2 (Real.sqrt v1) (Real.sqrt v2) eps γ c act x0 (gU n m)
    (gV n m) (gaussianMlpStream n m a k1 k2 eps γ act x0) (by rw [heps]) hact (sq_le_of_flip act c hflip) hUm hVm
    hind hUV (fun l j p => (G1 l j).1 p) hUrow (fun l j p => (G1 l j).2.1 p)
    (fun l j p => by rw [Real.sq_sqrt v1.coe_nonneg]; exact (G1 l j).2.2.1 p)
    (fun l i j => (G2 l i).1 j) hVrow (fun l i j => (G2 l i).2.1 j)
    (fun l i j => by rw [Real.sq_sqrt v2.coe_nonneg]; exact (G2 l i).2.2.1 j) (fun _ => rfl) (fun _ _ _ => rfl)
  have := key.2.2.2.2.2.2.2 c hflip (fun l j p => (G1 l j).2.2.2.1 p) heps hnz L
  rw [Real.sq_sqrt v1.coe_nonneg, Real.sq_sqrt v2.coe_nonneg] at this
  exact this

/-- Non-vacuity of (vii): with Gaussian init (v1, v2 ≠ 0), x0 ≠ 0, eps = 0, act in the flip class (c ≠ 0) and
    a = c0 L^-α with α < 1/2, the stream's mean square exceeds every bound from some depth on. -/
theorem residual_mlp_stream_gaussian_diverges (n m : ℕ) (v1 v2 : NNReal) (k1 k2 γ c c0 α M : ℝ) (act : ℝ → ℝ)
    (x0 : Fin n → ℝ) (hact : Measurable act) (hflip : ∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) (hx0 : x0 ≠ 0)
    (hv1 : v1 ≠ 0) (hv2 : v2 ≠ 0) (hm : 0 < m) (hα : α < 1 / 2) (hne : c0 * k1 * k2 * γ * c ≠ 0) :
    ∃ L0 : ℕ, ∀ L : ℕ, L0 ≤ L → M < ∫ ω, Ops.meanSquare n
      (gaussianMlpStream n m (c0 * (L : ℝ) ^ (-α)) k1 k2 0 γ act x0 L ω) ∂(mlpStreamGaussianInit n m v1 v2) := by
  set T := ℕ → (Fin m × Fin n → ℝ) × (Fin n × Fin m → ℝ)
  set μ := mlpStreamGaussianInit n m v1 v2 with hμ
  let ms : MeasureSpace T := ⟨μ⟩
  have hprob : @IsProbabilityMeasure T _ (@volume T ms) := (inferInstance : IsProbabilityMeasure μ)
  obtain ⟨hUm, hVm, hind, hUV, hUrow, hUlaw, hVrow, hVlaw⟩ := mlpStreamGaussian_facts n m v1 v2
  have G1 := fun l j => @gaussian_row_hypotheses T ms hprob n v1 0 (fun p ω => gU n m l ω j p) (fun _ => 0)
    (fun p => hUlaw l j p) (hUrow l j)
  have G2 := fun l i => @gaussian_row_hypotheses T ms hprob m v2 0 (fun j ω => gV n m l ω i j) (fun _ => 0)
    (fun j => hVlaw l i j) (hVrow l i)
  have hn : 0 < n := by
    rcases Nat.eq_zero_or_pos n with h | h
    · subst h; exact absurd (funext fun i => i.elim0) hx0
    · exact h
  have hs1 : Real.sqrt v1 ≠ 0 := by
    rw [Real.sqrt_ne_zero']; exact lt_of_le_of_ne v1.coe_nonneg (fun h => hv1 (by exact_mod_cast h.symm))
  have hs2 : Real.sqrt v2 ≠ 0 := by
    rw [Real.sqrt_ne_zero']; exact lt_of_le_of_ne v2.coe_nonneg (fun h => hv2 (by exact_mod_cast h.symm))
  have hne' : c0 * k1 * k2 * Real.sqrt v1 * Real.sqrt v2 * γ * c * (m : ℝ) * (n : ℝ) ≠ 0 := by
    have hc0 : c0 ≠ 0 := by intro h; apply hne; rw [h]; ring
    have hk1 : k1 ≠ 0 := by intro h; apply hne; rw [h]; ring
    have hk2 : k2 ≠ 0 := by intro h; apply hne; rw [h]; ring
    have hγ : γ ≠ 0 := by intro h; apply hne; rw [h]; ring
    have hc : c ≠ 0 := by intro h; apply hne; rw [h]; ring
    have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
    have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
    simp [hc0, hk1, hk2, hs1, hs2, hγ, hc, hm', hn']
  obtain ⟨L0, hL0⟩ := (residual_mlp_stream_holds.{0, 0}).2 n m k1 k2 (Real.sqrt v1) (Real.sqrt v2) γ c c0 α M x0 hα hne'
  refine ⟨L0, fun L hL => ?_⟩
  exact @hL0 T ms hprob L act (gU n m) (gV n m) (gaussianMlpStream n m (c0 * (L : ℝ) ^ (-α)) k1 k2 0 γ act x0) hL
    hact hflip hUm hVm hind hUV (fun l j p => (G1 l j).1 p) hUrow (fun l j p => (G1 l j).2.1 p)
    (fun l j p => by rw [Real.sq_sqrt v1.coe_nonneg]; exact (G1 l j).2.2.1 p) (fun l j p => (G1 l j).2.2.2.1 p)
    (fun l i j => (G2 l i).1 j) hVrow (fun l i j => (G2 l i).2.1 j)
    (fun l i j => by rw [Real.sq_sqrt v2.coe_nonneg]; exact (G2 l i).2.2.1 j) (fun _ => rfl) (fun _ _ _ => rfl)
    ((residual_mlp_stream_gaussian_exact n m v1 v2 _ k1 k2 0 γ c act x0 hact hx0 hv2).1)

end TensorEngine
