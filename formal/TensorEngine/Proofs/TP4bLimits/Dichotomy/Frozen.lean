import Batteries.Tactic.OpenPrivate
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.LinearCombination
import TensorEngine.OpsReal
import TensorEngine.Proofs.AdamSdeLimit.Rates
import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.TP4bLimits.Clip.Maximal
import TensorEngine.Proofs.Programs.OuterRate.Primitive
import TensorEngine.Proofs.Programs.OddGauss
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.ProgramsAS.Stable
import TensorEngine.Proofs.Programs.Univ.Layered.Block
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Univ.Cavity.Theta
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.Programs.OuterRate.Projection
import TensorEngine.Soundness.DeepInitBasic
import TensorEngine.Soundness.GaussLayer
import TensorEngine.Soundness.GaussLayer2
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.RatesProd
import Mathlib.MeasureTheory.Measure.OpenPos
import Mathlib.Basic.Sign.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.PSeries
import Mathlib.MeasureTheory.Constructions.Polish.Basic
import Mathlib.MeasureTheory.MeasurableSpace.Instances
import Mathlib.Probability.ProductMeasure
import Mathlib.Analysis.InnerProductSpace.GramMatrix
import Mathlib.Algebra.Order.Interval.Finset.SuccPred
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Outcomes

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators ENNReal

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

namespace Experiment

variable (E : Experiment H d B) (p : AbcdParam (H+1))

open private MuSample RowField RowExpr RowExpr.congr RowExpr.sum RowExpr.mul RowExpr.input
  RowExpr.scalar RowExpr.mat RowExpr.map RowExpr.activation RowExpr.swap RowExpr.column
  RowExpr.mean RowExpr.sub RowExpr.probe MuSample.mk MuSample.n MuSample.pos MuSample.c MuSample.z
  matrixEdge compile_row_exprs MuEdge MuEdge.layer MuEdge.atRow MuEdge.input MuEdge.middle
  MuEdge.output
  from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

open private FieldIndex fieldSlot fieldCov fieldGaussian fieldGaussian_pair bp_field_law
  pass_marginals from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private MuState MuState.input MuState.action MuPast mu_initial_state mu_history_state
  from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

open private normal_of_rows from TensorEngine.Proofs.TP4bLimits.NT.Limit

def activeOperator (t : ℕ) (χ : Fin (t+1) → Rows B) : Rows B :=
  fun a => ∑ l : Layer H,
    if (l = Fin.last (H+1) ∧ p.radius l = 0) ∨
        (l ≠ Fin.last (H+1) ∧ p.outInit + p.radius l = 1) then
      NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q t χ (0,a) l else 0

/-- Evaluate the saturated tangent contractions on the original, finite initialization. -/
def empiricalActiveOperator (S : Schedule B) (t : ℕ) (χ : Fin (t+1) → Rows B)
    {n : ℕ} (z : Draw H d n) : Rows B := fun a => ∑ l : Layer H,
  if (l = Fin.last (H+1) ∧ p.radius l = 0) ∨
      (l ≠ Fin.last (H+1) ∧ p.outInit + p.radius l = 1) then
    NT.contraction E.φ E.data (E.routine S) 1 t χ ((0 : Fin 1), a) l z else 0

/-- A fixed polynomial costs an arbitrarily small width power on a sufficiently small cube. -/
theorem polynomial_cube (C : ℝ) (hC : 0 ≤ C) (k : ℕ) {b : ℝ} (hb : 0 < b) :
    ∃ e : ℝ, 0 < e ∧ ∀ᶠ n : ℕ in atTop, C * (1 + 2 * (n : ℝ) ^ e) ^ k ≤ (n : ℝ) ^ b := by
  let e := b / ((k : ℝ) + 1)
  have hd : 0 < (k : ℝ) + 1 := by positivity
  have he : 0 < e := div_pos hb hd
  refine ⟨e, he, ?_⟩
  have hc := ((tendsto_rpow_atTop he).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop
    (C * 3 ^ k)
  filter_upwards [hc, eventually_ge_atTop (1 : ℕ)] with n hn hn₁
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  have hp := Real.one_le_rpow h₁ he.le
  have hexp : e + e * (k : ℝ) = b := by
    rw [show e + e * (k : ℝ) = e * ((k : ℝ) + 1) by ring]
    exact div_mul_cancel₀ _ hd.ne'
  calc
    _ ≤ C * (3 * (n : ℝ) ^ e) ^ k :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) k) hC
    _ = (C * 3 ^ k) * ((n : ℝ) ^ e) ^ k := by rw [mul_pow, mul_assoc]
    _ ≤ (n : ℝ) ^ e * ((n : ℝ) ^ e) ^ k := mul_le_mul_of_nonneg_right hn (by positivity)
    _ = _ := by
      rw [← Real.rpow_mul_natCast (Nat.cast_nonneg n), ← Real.rpow_add (zero_lt_one.trans_le h₁), hexp]

/-- A finite family can share one cube, one exceptional event and a fixed error budget. -/
private theorem common_cube_rate {ι X : Type*} [Fintype ι] [Nonempty ι] (size : X → ℝ)
    (err : ι → (n : ℕ) → Draw H d n → X → ℝ) {C : ℝ} (hC : 0 < C)
    (h : ∀ i, ∃ e : ℝ, 0 < e ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ x, size x ≤ (n : ℝ) ^ e → err i n (z n) x ≤ (n : ℝ) ^ (-e)) :
    ∃ e : ℝ, 0 < e ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ∀ i x,
      size x ≤ (n : ℝ) ^ e → err i n (z n) x ≤ (n : ℝ) ^ (-e) / C := by
  classical
  choose u hu hh using h
  let m := Finset.univ.inf' Finset.univ_nonempty u
  obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty u
  have hm : 0 < m := by
    rw [show m = u j from hj]
    exact hu j
  have he := half_pos hm
  refine ⟨m/2, he, ?_⟩
  have hc := ((tendsto_rpow_atTop he).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop C
  filter_upwards [ae_all_iff.2 hh] with z hz
  filter_upwards [Filter.eventually_all.2 hz, hc, eventually_ge_atTop (1 : ℕ)] with n hn hnC hn₁
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  intro i x hx
  have hmi : m ≤ u i := Finset.inf'_le u (Finset.mem_univ i)
  apply (le_div_iff₀ hC).2
  calc
    err i n (z n) x * C ≤ (n : ℝ) ^ (-u i) * C :=
      mul_le_mul_of_nonneg_right (hn i x (hx.trans
        (Real.rpow_le_rpow_of_exponent_le h₁ (by linarith)))) hC.le
    _ ≤ (n : ℝ) ^ (-m) * (n : ℝ) ^ (m/2) :=
      mul_le_mul (Real.rpow_le_rpow_of_exponent_le h₁ (neg_le_neg hmi)) hnC hC.le (by positivity)
    _ = _ := by rw [← Real.rpow_add (zero_lt_one.trans_le h₁), show -m + m/2 = -(m/2) by ring]

/-- The scalar rate applies to each fixed test of the physical Jacobian entries. -/
private theorem frozen_test_rate (l : Layer H) (F : NT.SiteValues 0 B → ℝ) (hF : NT.SitePL F) :
    Programs.OuterRate.ASRootRate (widthLaw H d) (fun n z =>
      layerSum (fun e => F (NT.baseTangent E.φ E.data 1 (z n) e)) l /
        (n : ℝ)^(2*NT.countExponent l) - ∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l) := by
  let S : Schedule B := ⟨0, fun _ _ _ => 0, fun _ _ => Blocks.PLx.const _⟩
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨A,hA⟩ := NT.jacobian_readout E.φ E.data (E.routine S) hs 1 l F hF
  have hket := NT.jacobian_readout_ket E.φ E.data (E.routine S) hs 1 l F hF A hA
  let X (n : ℕ) (z : (m : ℕ) → Draw H d m) : Draw H d n × Rows 0 := (z n, 0)
  have hm (n : ℕ) : Measurable (X n) := (measurable_pi_apply n).prodMk measurable_const
  have hμ (n : ℕ) : ((widthLaw H d).map (X n)).map Prod.fst = primitiveLaw H (d+1) n :=
    (Measure.map_map measurable_fst (hm n)).trans (Measure.infinitePi_map_eval _ n)
  have hzero : Programs.OuterRate.ASRootRate (widthLaw H d) (fun n z => ‖(X n z).2‖) :=
    ae_of_all _ fun _ _ _ => by
      simp only [X, norm_zero, mul_zero]
      exact tendsto_const_nhds
  obtain ⟨L,k,hk⟩ := A.regular
  have ht : Limits.PLn A.test L k := hk
  have hr0 := Programs.OuterRate.nexort_scalar_rate_as A.program (widthLaw H d) X hm hμ hzero A.K
    (ht.comp_hom (AddMonoidHom.snd (Rows 0) (Rows (A.K+A.K))) norm_snd_le)
  have hr : Programs.OuterRate.ASRootRate (widthLaw H d) (fun n z => A.eval (z n)-A.ket) := by
    refine hr0.mono fun z hz ε hε => ?_
    refine (hz ε hε).congr fun n => ?_
    rfl
  filter_upwards [hr] with z hz
  intro ε hε
  refine (hz ε hε).congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  rw [hA n hn, hket]

/-- Extend a PL test from a ball and pay for the discarded tail with one higher moment. -/
private theorem frozen_lipschitz_truncation {V : Type*} [NormedAddCommGroup V] {F : V → ℝ}
    {L R : ℝ} {k : ℕ} (hL : 0 ≤ L) (hF : Limits.PLn F L k) (h0 : F 0 = 0) (hR : 1 ≤ R) :
    ∃ G : V → ℝ, G 0 = 0 ∧ Limits.PLn G (L*(1+2*R)^k) 0 ∧
      ∀ x, |F x-G x| ≤ (L*(2^k+3^k)/R) * ‖x‖^(k+2) := by
  let s := {x : V | ‖x‖ ≤ R}
  let C := L*(1+2*R)^k
  have hRp := zero_lt_one.trans_le hR
  have hC : 0 ≤ C := mul_nonneg hL (pow_nonneg (by linarith) _)
  have hon : LipschitzOnWith ⟨C,hC⟩ F s := by
    apply lipschitzOnWith_iff_dist_le_mul.mpr
    intro x hx y hy
    rw [Real.dist_eq, dist_eq_norm]
    apply (hF x y).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left _ hL) (norm_nonneg _))
    apply pow_le_pow_left₀ (by positivity)
    change ‖x‖ ≤ R at hx
    change ‖y‖ ≤ R at hy
    linarith
  obtain ⟨G,hG,heq⟩ := hon.extend_real
  have hG0 : G 0 = 0 := (heq (show (0 : V) ∈ s by simpa [s] using hRp.le)).symm.trans h0
  refine ⟨G,hG0,fun x y => ?_,fun x => ?_⟩
  · have h := hG.dist_le_mul x y
    rw [Real.dist_eq, dist_eq_norm] at h
    refine h.trans_eq ?_
    simp only [pow_zero, mul_one]
    rfl
  · by_cases hx : x ∈ s
    · rw [heq hx, sub_self, abs_zero]
      positivity
    change ¬ ‖x‖ ≤ R at hx
    have hout : R ≤ ‖x‖ := (lt_of_not_ge hx).le
    have h₁ : |F x| ≤ L*(2*‖x‖)^k*‖x‖ := by
      have hh := hF x 0
      simp only [h0, sub_zero, norm_zero, add_zero] at hh
      exact hh.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (by linarith : 1+‖x‖ ≤ 2*‖x‖) _) hL) (norm_nonneg _))
    have h₂ : |G x| ≤ L*(3*‖x‖)^k*‖x‖ := by
      have hh : |G x| ≤ C * ‖x‖ := by
        have h := hG.dist_le_mul x 0
        rw [Real.dist_eq, dist_eq_norm] at h
        simp only [hG0, sub_zero] at h
        exact h
      exact hh.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by linarith : 0 ≤ 1+2*R) (by linarith : 1+2*R ≤ 3*‖x‖) _) hL) (norm_nonneg _))
    calc
      _ ≤ L*(2*‖x‖)^k*‖x‖ + L*(3*‖x‖)^k*‖x‖ := (abs_sub _ _).trans (add_le_add h₁ h₂)
      _ = L*(2^k+3^k)*‖x‖^(k+1) := by
        rw [mul_pow,mul_pow,pow_succ]
        ring
      _ ≤ (L*(2^k+3^k)/R) * ‖x‖^(k+2) := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hRp, pow_succ ‖x‖ (k+1)]
        simpa only [mul_assoc] using mul_le_mul_of_nonneg_left hout
          (show 0 ≤ L*(2^k+3^k)*‖x‖^(k+1) by positivity)

/-- Positive layer counting preserves a pointwise absolute error bound. -/
private theorem frozen_sum_bound {n : ℕ} (l : Layer H) (z : Draw H d n)
    (F G W : NT.SiteValues 0 B → ℝ) (c : ℝ) (h : ∀ x, |F x-G x| ≤ c*W x) :
    let eval := fun U : NT.SiteValues 0 B → ℝ =>
      layerSum (fun e => U (NT.baseTangent E.φ E.data 1 z e)) l / (n : ℝ)^(2*NT.countExponent l)
    |eval F-eval G| ≤ c * eval W := by
  classical
  dsimp only
  rw [← sub_div, abs_div, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _), ← mul_div_assoc]
  apply div_le_div_of_nonneg_right _ (Real.rpow_nonneg (Nat.cast_nonneg n) _)
  have sumBound {ι : Type} [Fintype ι] (u v w : ι → ℝ) (hu : ∀ i, |u i-v i| ≤ c*w i) :
      |(∑ i, u i) - ∑ i, v i| ≤ c * ∑ i, w i := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => hu i)
  unfold layerSum
  split
  · exact sumBound _ _ _ fun i => sumBound _ _ _ fun j => h _
  · split
    · exact sumBound _ _ _ fun i => sumBound _ _ _ fun j => h _
    · exact sumBound _ _ _ fun i => h _

namespace FrozenGrid

open scoped Classical

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

private abbrev Nodes (ι : Type*) (m : ℕ) := ι → Fin (2 * (m + 1)^2 + 1)

def radius (m : ℕ) : ℝ := (m : ℝ) + 1

private def point {m : ℕ} (j : Nodes ι m) (i : ι) : ℝ :=
  ((j i).val : ℝ) / radius m - radius m

private def tent {m : ℕ} (j : Nodes ι m) (x : ι → ℝ) : ℝ :=
  max 0 (2 - radius m * ‖x - point j‖)

private def denom (m : ℕ) (x : ι → ℝ) : ℝ := max 1 (∑ j : Nodes ι m, tent j x)

private def bump {m : ℕ} (j : Nodes ι m) (x : ι → ℝ) := tent j x / denom m x

private def count (ι : Type*) [Fintype ι] [DecidableEq ι] (m : ℕ) : ℝ := Fintype.card (Nodes ι m)

def slope (ι : Type*) [Fintype ι] [DecidableEq ι] (m : ℕ) := radius m * (1 + count ι m)

/-- Level zero already covers the unit cube. -/
private theorem radius_one (m : ℕ) : 1 ≤ radius m := by simp [radius]

/-- The constant zero index is available in every dimension. -/
private theorem count_pos (m : ℕ) : 0 < count ι m := by
  letI : Nonempty (Nodes ι m) := ⟨fun _ => ⟨0, Nat.succ_pos _⟩⟩
  unfold count
  exact_mod_cast (Fintype.card_pos : 0 < Fintype.card (Nodes ι m))

/-- The lower cutoff keeps the normalized tents globally Lipschitz. -/
private theorem denom_one (m : ℕ) (x : ι → ℝ) : 1 ≤ denom m x := le_max_left _ _

/-- Each nonnegative tent contributes at most the total height. -/
private theorem bump_bounds {m : ℕ} (j : Nodes ι m) (x : ι → ℝ) :
    0 ≤ bump j x ∧ bump j x ≤ 1 := by
  have hd := zero_lt_one.trans_le (denom_one m x)
  refine ⟨div_nonneg (le_max_left _ _) hd.le, (div_le_one hd).2 ?_⟩
  exact (Finset.single_le_sum (f := fun a => tent a x)
    (fun _ _ => le_max_left _ _) (Finset.mem_univ j)).trans (le_max_right _ _)

/-- Normalizing the tents costs at most one slope per grid node. -/
private theorem bump_lip {m : ℕ} (j : Nodes ι m) (x y : ι → ℝ) :
    |bump j x - bump j y| ≤ slope ι m * ‖x-y‖ := by
  classical
  have hr := zero_le_one.trans (radius_one m)
  have clip (a u v : ℝ) : |max a u - max a v| ≤ |u-v| := by
    rw [max_comm a u, max_comm a v]
    exact abs_max_sub_max_le_abs u v a
  have ht (a : Nodes ι m) : |tent a x - tent a y| ≤ radius m * ‖x-y‖ := by
    apply (clip 0 _ _).trans
    rw [show (2 - radius m * ‖x-point a‖) - (2 - radius m * ‖y-point a‖) =
      radius m * (‖y-point a‖ - ‖x-point a‖) by ring, abs_mul, abs_of_nonneg hr, abs_sub_comm]
    apply mul_le_mul_of_nonneg_left _ hr
    simpa only [sub_sub_sub_cancel_right] using abs_norm_sub_norm_le (x-point a) (y-point a)
  have hd : |denom m x - denom m y| ≤ count ι m * (radius m * ‖x-y‖) := by
    apply (clip 1 _ _).trans
    rw [← Finset.sum_sub_distrib]
    exact (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun i _ => ht i).trans_eq
      (by simp [count, nsmul_eq_mul]))
  have hx := zero_lt_one.trans_le (denom_one m x)
  have hy := zero_lt_one.trans_le (denom_one m y)
  have hb := bump_bounds j y
  have he : (bump j x - bump j y) * denom m x =
      (tent j x - tent j y) + bump j y * (denom m y - denom m x) := by
    unfold bump
    field_simp [hx.ne', hy.ne']
    <;> ring
  calc
    _ ≤ |bump j x - bump j y| * denom m x := le_mul_of_one_le_right (abs_nonneg _) (denom_one m x)
    _ = |(bump j x - bump j y) * denom m x| := by rw [abs_mul, abs_of_pos hx]
    _ ≤ |tent j x - tent j y| + bump j y * |denom m x - denom m y| := by
      rw [he, abs_sub_comm (denom m x)]
      simpa only [abs_mul, abs_of_nonneg hb.1] using abs_add_le (tent j x - tent j y)
        (bump j y * (denom m y - denom m x))
    _ ≤ radius m * ‖x-y‖ + 1 * (count ι m * (radius m * ‖x-y‖)) :=
      add_le_add (ht j) (mul_le_mul hb.2 hd (abs_nonneg _) zero_le_one)
    _ = _ := by unfold slope; ring

/-- Centering the grid places all its nodes in the truncation cube. -/
private theorem point_norm {m : ℕ} (j : Nodes ι m) : ‖point j‖ ≤ radius m := by
  have hr := zero_lt_one.trans_le (radius_one m)
  apply (pi_norm_le_iff_of_nonneg hr.le).2
  intro i
  have h : (j i).val ≤ 2 * (m+1)^2 := Nat.le_of_lt_succ (j i).isLt
  have hc : ((j i).val : ℝ) ≤ 2 * (radius m)^2 := by
    unfold radius
    exact_mod_cast h
  rw [Real.norm_eq_abs, abs_le]
  constructor
  · dsimp [point]
    linarith [div_nonneg (Nat.cast_nonneg (j i).val) hr.le]
  · change ((j i).val : ℝ) / radius m - radius m ≤ radius m
    have := (div_le_iff₀ hr).2 (show ((j i).val : ℝ) ≤ (2*radius m)*radius m by nlinarith)
    linarith

/-- Rounding down each translated coordinate finds a tent of height at least one. -/
private theorem tent_cover (m : ℕ) (x : ι → ℝ) (hx : ‖x‖ ≤ radius m) :
    1 ≤ ∑ j : Nodes ι m, tent j x := by
  classical
  let r := radius m
  have hr : 0 < r := zero_lt_one.trans_le (radius_one m)
  have hcoord (i : ι) : |x i| ≤ r := (norm_le_pi_norm x i).trans hx
  let u := fun i => (x i + r)*r
  have hu (i) : 0 ≤ u i := mul_nonneg (by linarith [(abs_le.mp (hcoord i)).1]) hr.le
  have htop (i) : u i ≤ 2*r^2 := by
    calc
      _ ≤ (r+r)*r := mul_le_mul_of_nonneg_right (add_le_add (abs_le.mp (hcoord i)).2 le_rfl) hr.le
      _ = _ := by ring
  let j : Nodes ι m := fun i => ⟨⌊u i⌋₊, by
    apply Nat.lt_succ_of_le
    have h : (⌊u i⌋₊ : ℝ) ≤ 2*r^2 := (Nat.floor_le (hu i)).trans (htop i)
    dsimp [r, radius] at h
    exact_mod_cast h⟩
  have hnear : ‖x - point j‖ ≤ 1/r := by
    apply (pi_norm_le_iff_of_nonneg (by positivity : 0 ≤ 1/r)).2
    intro i
    change |x i - ((⌊u i⌋₊ : ℝ)/r - r)| ≤ 1/r
    have he : x i - ((⌊u i⌋₊ : ℝ)/r - r) = (u i - ⌊u i⌋₊)/r := by
      dsimp [u]
      field_simp [hr.ne']
      <;> ring
    rw [he, abs_div, abs_of_pos hr]
    apply div_le_div_of_nonneg_right _ hr.le
    rw [abs_le]
    have ha := Nat.floor_le (hu i)
    have hb := Nat.lt_floor_add_one (u i)
    constructor <;> linarith
  have hmul := mul_le_mul_of_nonneg_left hnear hr.le
  rw [mul_one_div_cancel hr.ne'] at hmul
  exact (show 1 ≤ tent j x from (by dsimp [tent]; exact le_max_of_le_right (by linarith))).trans
    (Finset.single_le_sum (f := fun a => tent a x) (fun _ _ => le_max_left _ _) (Finset.mem_univ j))

/-- Interpolation on the cube has mesh error inside and a second-moment bound outside. -/
private theorem approximation (m : ℕ) {F : (ι → ℝ) → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (h0 : F 0 = 0) (hF : Limits.PLn F L 0) (x : ι → ℝ) :
    |F x - ∑ j : Nodes ι m, F (point j) * bump j x| ≤
      (2*L/radius m) * (1+‖x‖^2) := by
  classical
  let r := radius m
  have hr : 0 < r := zero_lt_one.trans_le (radius_one m)
  have lip (u v) : |F u - F v| ≤ L*‖u-v‖ := by simpa using hF u v
  have growth (v) : |F v| ≤ L*‖v‖ := by simpa [h0] using lip v 0
  have hd := zero_lt_one.trans_le (denom_one m x)
  have hsum : ∑ j : Nodes ι m, bump j x ≤ 1 := by
    simp only [bump, ← Finset.sum_div]
    exact (div_le_one hd).2 (le_max_right _ _)
  by_cases hx : ‖x‖ ≤ r
  · have hone : ∑ j : Nodes ι m, bump j x = 1 := by
      have hcov := tent_cover m x hx
      simp only [bump, ← Finset.sum_div, denom, max_eq_right hcov, div_self (zero_lt_one.trans_le hcov).ne']
    have hb (j : Nodes ι m) : |(F x - F (point j)) * bump j x| ≤ (2*L/r)*bump j x := by
      by_cases hz : bump j x = 0
      · simp [hz]
      have hnon : 0 ≤ tent j x := le_max_left _ _
      have ht : 0 < tent j x := lt_of_le_of_ne hnon (fun he => hz (by simp [bump, ← he]))
      have hnear : ‖x-point j‖ ≤ 2/r := by
        apply (le_div_iff₀ hr).2
        have := (lt_max_iff.mp ht).resolve_left (lt_irrefl _)
        linarith only [this, mul_comm (radius m) ‖x-point j‖]
      rw [abs_mul, abs_of_nonneg (bump_bounds j x).1]
      apply mul_le_mul_of_nonneg_right _ (bump_bounds j x).1
      exact (lip x _).trans ((mul_le_mul_of_nonneg_left hnear hL).trans_eq (by ring))
    calc
      _ = |∑ j : Nodes ι m, (F x-F (point j))*bump j x| := by
        simp only [sub_mul, Finset.sum_sub_distrib, ← Finset.mul_sum, hone, mul_one]
      _ ≤ ∑ j : Nodes ι m, (2*L/r)*bump j x :=
        (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hb j)
      _ = 2*L/r := by rw [← Finset.mul_sum, hone, mul_one]
      _ ≤ _ := le_mul_of_one_le_right (by positivity) (by nlinarith [sq_nonneg ‖x‖])
  · have ha : |∑ j : Nodes ι m, F (point j)*bump j x| ≤ L*r := by
      calc
        _ ≤ ∑ j : Nodes ι m, |F (point j)*bump j x| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ j : Nodes ι m, (L*r)*bump j x := Finset.sum_le_sum fun j _ => by
          rw [abs_mul, abs_of_nonneg (bump_bounds j x).1]
          exact mul_le_mul_of_nonneg_right ((growth _).trans (mul_le_mul_of_nonneg_left (point_norm j) hL))
            (bump_bounds j x).1
        _ ≤ _ := by rw [← Finset.mul_sum]; simpa using mul_le_mul_of_nonneg_left hsum (mul_nonneg hL hr.le)
    calc
      _ ≤ L*‖x‖ + L*r := (abs_sub _ _).trans (add_le_add (growth x) ha)
      _ ≤ L*(2*‖x‖) := by nlinarith [mul_le_mul_of_nonneg_left (le_of_not_ge hx) hL]
      _ ≤ _ := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hr]
        have h := mul_le_mul_of_nonneg_left (le_of_not_ge hx) (norm_nonneg x)
        nlinarith [mul_le_mul_of_nonneg_left h hL]

private abbrev Bits (ι : Type*) := (Σ m, Nodes ι m) → Bool

private def budget (m : ℕ) := 1 / (radius m)^2

def weight (ι : Type*) [Fintype ι] [DecidableEq ι] (m : ℕ) :=
  budget m / (count ι m * (1 + slope ι m))

/-- Every probe coefficient can be recovered by division. -/
private theorem weight_pos (m : ℕ) : 0 < weight ι m := by
  have hr := zero_lt_one.trans_le (radius_one m)
  have hc := count_pos (ι := ι) m
  dsimp [weight, budget, slope]
  positivity

/-- The inverse-square level budgets have finite sum. -/
private theorem budget_sum : Summable budget := by
  have h := (summable_nat_add_iff 1).2 (Real.summable_one_div_nat_pow.2 (by norm_num : 1 < 2))
  refine h.congr fun n => ?_
  simp [budget, radius]

def term (s : Bits ι) (m : ℕ) (x : ι → ℝ) :=
  weight ι m * ∑ j : Nodes ι m, if s ⟨m,j⟩ then bump j x else 0

def probe (s : Bits ι) (x : ι → ℝ) := ∑' m, term s m x

/-- The same summable budget controls the values and the slopes of the whole series. -/
private theorem term_bounds (s : Bits ι) (m : ℕ) (x y : ι → ℝ) :
    |term s m x| ≤ budget m ∧ |term s m x - term s m y| ≤ budget m * ‖x-y‖ := by
  classical
  let A := slope ι m
  let N := count ι m
  let w := weight ι m
  have hr := zero_lt_one.trans_le (radius_one m)
  have hN : 0 < N := count_pos m
  have ha : 0 ≤ A := mul_nonneg hr.le (by linarith)
  have hw : 0 < w := weight_pos m
  have hbudget : w * (N*(1+A)) = budget m :=
    div_mul_cancel₀ _ (mul_pos hN (by linarith)).ne'
  have hver (z : ι → ℝ) (j : Nodes ι m) : |if s ⟨m,j⟩ then bump j z else 0| ≤ 1 := by
    split
    · simpa [abs_of_nonneg (bump_bounds j z).1] using (bump_bounds j z).2
    · norm_num
  constructor
  · unfold term
    rw [abs_mul, abs_of_pos hw]
    calc
      _ ≤ w * ∑ j : Nodes ι m, (1 : ℝ) := mul_le_mul_of_nonneg_left
        ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hver x j)) hw.le
      _ = w*N := by simp [N, count]
      _ ≤ _ := by nlinarith [mul_nonneg (mul_nonneg hw.le hN.le) ha]
  · unfold term
    rw [← mul_sub, abs_mul, abs_of_pos hw, ← Finset.sum_sub_distrib]
    have hdiff (j : Nodes ι m) :
        |(if s ⟨m,j⟩ then bump j x else 0) - (if s ⟨m,j⟩ then bump j y else 0)| ≤ A * ‖x-y‖ := by
      cases h : s ⟨m,j⟩ <;> simp only [h, Bool.false_eq_true, ↓reduceIte, sub_self, abs_zero]
      · exact mul_nonneg ha (norm_nonneg _)
      · exact bump_lip j x y
    calc
      _ ≤ w * ∑ _ : Nodes ι m, A * ‖x-y‖ := mul_le_mul_of_nonneg_left
        ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hdiff j)) hw.le
      _ = (w*N*A)*‖x-y‖ := by simp [N, count, nsmul_eq_mul] <;> ring
      _ ≤ _ := mul_le_mul_of_nonneg_right (by nlinarith [mul_nonneg hw.le hN.le]) (norm_nonneg _)

/-- The level budgets dominate the probe series at each site. -/
private theorem term_sum (s : Bits ι) (x : ι → ℝ) : Summable (fun m => term s m x) :=
  budget_sum.of_norm_bounded fun m => (term_bounds s m x x).1

/-- The probes share an integrable constant envelope under every finite tangent law. -/
private theorem probe_bound (s : Bits ι) (x : ι → ℝ) : ‖probe s x‖ ≤ ∑' m, budget m :=
  (norm_tsum_le_tsum_norm ((term_sum s x).norm)).trans
    (((term_sum s x).norm).tsum_le_tsum (fun m => (term_bounds s m x x).1) budget_sum)

/-- Summing the slope budgets gives a single admissible site test for each mask. -/
private theorem probe_lip (s : Bits ι) : Limits.PLn (probe s) (∑' m, budget m) 0 := by
  intro x y
  simp only [probe, pow_zero, mul_one, ← (term_sum s x).tsum_sub (term_sum s y)]
  have h := (term_sum s x).sub (term_sum s y)
  calc
    _ ≤ ∑' m, ‖term s m x - term s m y‖ := norm_tsum_le_tsum_norm h.norm
    _ ≤ ∑' m, budget m * ‖x-y‖ := h.norm.tsum_le_tsum (fun m => (term_bounds s m x y).2)
      (budget_sum.mul_right _)
    _ = _ := tsum_mul_right

/-- Finite masked sums are jointly measurable in the mask and the site. -/
private theorem measurable_probe : Measurable (fun v : Bits ι × (ι → ℝ) => probe v.1 v.2) := by
  classical
  have hb {m} (j : Nodes ι m) : Measurable (bump j) := by
    have h : Limits.PLn (bump j) (slope ι m) 0 := fun x y => by simpa using bump_lip j x y
    exact h.continuous.measurable
  apply Measurable.tsum
  intro m
  apply Measurable.const_mul
  apply Finset.measurable_sum
  intro j _
  exact Measurable.ite (measurableSet_eq_fun
    ((measurable_pi_apply (⟨m,j⟩ : Σ m, Nodes ι m)).comp measurable_fst)
    measurable_const) ((hb j).comp measurable_snd) measurable_const

private def flip {J : Type*} (i : J) (s : J → Bool) (j : J) :=
  if j = i then !(s j) else s j

/-- Switching on one coefficient changes the probe by precisely that weighted tent. -/
private theorem probe_flip (s : Bits ι) (m : ℕ) (j : Nodes ι m)
    (hoff : s ⟨m,j⟩ = false) (x : ι → ℝ) :
    probe (flip ⟨m,j⟩ s) x - probe s x = weight ι m * bump j x := by
  classical
  rw [probe, probe, ← (term_sum _ x).tsum_sub (term_sum _ x)]
  trans ∑' a : ℕ, if a = m then weight ι m * bump j x else 0
  · apply tsum_congr
    intro a
    by_cases h : a = m
    · subst a
      simp only [if_pos rfl, term, ← mul_sub, ← Finset.sum_sub_distrib]
      congr 1
      rw [Finset.sum_eq_single j]
      · simp [flip, hoff]
      · intro b _ hb
        have hn : (Sigma.mk m b : Σ t, Nodes ι t) ≠ ⟨m,j⟩ := by simpa using hb
        simp [flip, hn]
      · simp
    · simp only [if_neg h, term, ← mul_sub, ← Finset.sum_sub_distrib]
      have hn (b : Nodes ι a) : (Sigma.mk a b : Σ t, Nodes ι t) ≠ ⟨m,j⟩ :=
        fun he => h (congrArg Sigma.fst he)
      simp [flip, hn]
  · simp

private def coin : Measure Bool :=
  (2 : ℝ≥0∞)⁻¹ • (Measure.dirac true + Measure.dirac false)

private instance : IsProbabilityMeasure coin :=
  ⟨by norm_num [coin, Measure.smul_apply, smul_eq_mul, ENNReal.inv_two_add_inv_two]⟩

private def coins (J : Type*) : Measure (J → Bool) := Measure.infinitePi fun _ => coin

private instance (J : Type*) : IsProbabilityMeasure (coins J) := by unfold coins; infer_instance

/-- Complementing one fair bit preserves the entire product law. -/
private theorem flip_preserves {J : Type*} (i : J) :
    MeasurePreserving (flip i) (coins J) (coins J) := by
  let f (j : J) (b : Bool) := if j = i then !b else b
  have hf (j : J) : Measurable (f j) := measurable_of_countable _
  have hnot : Measurable Bool.not := measurable_of_countable _
  have he (j : J) : coin.map (f j) = coin := by
    by_cases hj : j = i
    · have h : f j = Bool.not := by funext b; simp [f, hj]
      rw [h]
      simp [coin, Measure.map_smul, Measure.map_add, Measure.map_dirac, hnot, hnot.aemeasurable, add_comm]
    · have h : f j = id := by funext b; simp [f, hj]
      rw [h, Measure.map_id]
  exact ⟨measurable_pi_iff.2 (fun j => (hf j).comp (measurable_pi_apply j)),
    (Measure.infinitePi_map_pi (fun _ : J => coin) hf).trans (by simp only [he, coins])⟩

/-- A set containing more than half of the masks contains both ends of an edge in each direction. -/
private theorem good_flip {J : Type*} {A : Set (J → Bool)} (hA : MeasurableSet A)
    (hm : (1/2 : ℝ≥0∞) < coins J A) (i : J) :
    ∃ s, s i = false ∧ s ∈ A ∧ flip i s ∈ A := by
  classical
  let P := coins J
  have hp := flip_preserves i
  have he : P (flip i ⁻¹' A) = P A := by
    rw [← Measure.map_apply hp.measurable hA, hp.map_eq]
  have hn : ∃ s ∈ A, flip i s ∈ A := by
    by_contra! h
    have hd : Disjoint A (flip i ⁻¹' A) := Set.disjoint_left.2 fun s hs ht => h s hs ht
    have hle := prob_le_one (μ := P) (s := A ∪ (flip i ⁻¹' A))
    rw [measure_union hd (hp.measurable hA), he] at hle
    have hlt : (1/2 : ℝ≥0∞) + 1/2 < P A + P A := ENNReal.add_lt_add hm hm
    rw [ENNReal.add_halves] at hlt
    exact hlt.not_ge hle
  obtain ⟨s, hs, hflip⟩ := hn
  cases hi : s i with
  | false => exact ⟨s, hi, hs, hflip⟩
  | true =>
    refine ⟨flip i s, by simp [flip, hi], hflip, ?_⟩
    have hinv : flip i (flip i s) = s := by
      funext j
      by_cases hj : j = i <;> simp [flip, hj]
    rwa [hinv]

/-- Fubini supplies one width cutoff for extracting every coordinate of a random probe. -/
private theorem simultaneous_flips {J Z : Type*} [MeasurableSpace Z]
    (μ : Measure Z) [IsProbabilityMeasure μ] (err : ℕ → (J → Bool) × Z → ℝ) (a : ℕ → ℝ)
    (hmeas : ∀ n, Measurable (err n)) (h : ∀ s, ∀ᵐ z ∂μ, ∀ᶠ n in atTop, |err n (s,z)| ≤ a n) :
    ∀ᵐ z ∂μ, ∀ᶠ n in atTop, ∀ i : J, ∃ s, s i = false ∧
      |err n (s,z)| ≤ a n ∧ |err n (flip i s,z)| ≤ a n := by
  classical
  let good (p : (J → Bool) × Z) := ∃ N : ℕ, ∀ n ≥ N, |err n p| ≤ a n
  have hg : MeasurableSet {p | good p} := by
    simp only [good, Set.setOf_exists, Set.setOf_forall]
    exact MeasurableSet.iUnion fun N => MeasurableSet.iInter fun n => MeasurableSet.iInter fun _ =>
      measurableSet_le (hmeas n).abs measurable_const
  have hsg : ∀ᵐ s ∂coins J, ∀ᵐ z ∂μ, good (s,z) := ae_of_all _ fun s =>
    (h s).mono fun _ hn => eventually_atTop.1 hn
  filter_upwards [(Measure.ae_ae_comm (p := fun s z => good (s,z)) hg).1 hsg] with z hz
  let A (N : ℕ) := {s : J → Bool | ∀ n ≥ N, |err n (s,z)| ≤ a n}
  have hm (N) : MeasurableSet (A N) := by
    simp only [A, Set.setOf_forall]
    exact MeasurableSet.iInter fun n => MeasurableSet.iInter fun _ =>
      measurableSet_le ((hmeas n).comp (measurable_id.prodMk measurable_const)).abs measurable_const
  have hmono : Monotone A := fun _ _ hNM _ hs n hn => hs n (hNM.trans hn)
  have hunion : coins J (⋃ N, A N) = 1 := by
    have hmem : ∀ᵐ s ∂coins J, s ∈ ⋃ N, A N := hz.mono fun s hs => Set.mem_iUnion.2 hs
    exact (mem_ae_iff_prob_eq_one (MeasurableSet.iUnion hm)).1 hmem
  have ht := tendsto_measure_iUnion_atTop (μ := coins J) hmono
  rw [hunion] at ht
  obtain ⟨N,hN⟩ := (ht.eventually (Ioi_mem_nhds (by norm_num : (1/2 : ℝ≥0∞) < 1))).exists
  filter_upwards [eventually_ge_atTop N] with n hn
  intro i
  obtain ⟨s, hs, hs₁, hs₂⟩ := good_flip (hm N) hN i
  exact ⟨s, hs, hs₁ n hn, hs₂ n hn⟩

/-- The cost of recovering a whole grid grows polynomially in its radius. -/
private theorem grid_cost :
    ∃ (K : ℝ) (p : ℕ), 0 ≤ K ∧ ∀ m, 2 * radius m * count ι m / weight ι m ≤ K*(radius m)^p := by
  let D := Fintype.card ι
  refine ⟨6*(3:ℝ)^(D*3), 4+2*(D*3), by positivity, ?_⟩
  intro m
  let r := radius m
  let N := count ι m
  have hr : 1 ≤ r := radius_one m
  have hrp : 0 < r := zero_lt_one.trans_le hr
  have hN : 1 ≤ N := by
    have h := count_pos (ι := ι) m
    change 0 < ((Fintype.card (Nodes ι m) : ℕ) : ℝ) at h
    have h' : 0 < Fintype.card (Nodes ι m) := by exact_mod_cast h
    change (1 : ℝ) ≤ (Fintype.card (Nodes ι m) : ℝ)
    exact_mod_cast (Nat.succ_le_of_lt h')
  have hNp := zero_lt_one.trans_le hN
  have hform : N = (2*r^2+1)^D := by simp [N, count, Nodes, Fintype.card_fun, r, radius, D]
  have hN' : N ≤ (3*r^2)^D := by
    rw [hform]
    exact pow_le_pow_left₀ (by positivity) (by nlinarith [sq_nonneg (r-1)]) _
  have hs : 1 + r*(1+N) ≤ 3*r*N := by
    nlinarith [mul_le_mul_of_nonneg_left hN hrp.le, mul_le_mul_of_nonneg_right hr (zero_le_one.trans hN)]
  have hs' : 0 < 1+r*(1+N) := by positivity
  calc
    _ = (2*r^3*N^2)*(1+r*(1+N)) := by
      change 2*r*N / ((1/r^2)/(N*(1+r*(1+N)))) = _
      field_simp [hrp.ne', (zero_lt_one.trans_le hN).ne', hs'.ne']
      <;> ring
    _ ≤ (2*r^3*N^2)*(3*r*N) := mul_le_mul_of_nonneg_left hs (by positivity)
    _ = 6*r^4*N^3 := by ring
    _ ≤ 6*r^4*((3*r^2)^D)^3 := mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (zero_le_one.trans hN) hN' _) (by positivity)
    _ = _ := by simp only [pow_add, pow_mul, mul_pow]; ring

end FrozenGrid

section

open FrozenGrid

open private edgeAverage tangent_isFiniteMeasure from TensorEngine.Proofs.TP4bLimits.NT.Limit

/-- The empirical reading is linear in the site test, including both indices of a square layer. -/
private def frozenEval (l : Layer H) {n : ℕ} (z : Draw H d n) : (NT.SiteValues 0 B → ℝ) →ₗ[ℝ] ℝ :=
  (edgeAverage l).comp (LinearMap.pi fun e => LinearMap.proj (NT.baseTangent (T := 0) E.φ E.data 1 z e))

/-- Dropping the scalar rate factor gives the population reading of a fixed test. -/
private theorem frozen_limit (l : Layer H) (F : NT.SiteValues 0 B → ℝ) (hF : NT.SitePL F) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => E.frozenEval l (z n) F) atTop
      (𝓝 (∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l)) := by
  filter_upwards [E.frozen_test_rate l F hF] with z hz
  let I := ∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l
  have h : Tendsto (fun n => E.frozenEval l (z n) F - I) atTop (𝓝 0) := by
    have h := hz (1/2) (by norm_num)
    simp only [sub_self, Real.rpow_zero, one_mul] at h
    exact h
  simpa only [sub_add_cancel, zero_add] using h.add_const I

/-- The site vector of each edge is measurable before choosing a test. -/
private theorem measurable_frozen_site {n : ℕ} (e : Edge H d n) :
    Measurable (fun z : Draw H d n => NT.baseTangent (T := 0) E.φ E.data 1 z e) := by
  let p := AbcdParam.ntp (H+1)
  have hpre := fun k a i => E.measurable_initial_preact p (n := n) k a i
  obtain ⟨C,k,hder⟩ := E.activation.derivative
  have hd : Measurable (deriv E.φ) :=
    (hder.continuous.comp (continuous_pi fun _ => continuous_id)).measurable
  have hup (a : Fin B) (k : ℕ) (i : Fin n) :
      Measurable (fun z : Draw H d n => upstream E.φ E.data (initial p z) k a i) := by
    induction k generalizing i with
    | zero => exact measurable_initial_edge p (.output i)
    | succ k ih =>
      by_cases hk : k < H
      · simp only [upstream, hk, ↓reduceDIte, Ops.linearT_apply, mul_one]
        exact Finset.measurable_sum _ fun j _ => ((ih j).mul (hd.comp (hpre (H-k) a j))).mul
          (measurable_initial_edge p (.middle ⟨H-1-k, by omega⟩ j i))
      · simp [upstream, hk]
  apply measurable_pi_iff.2
  intro a
  simp only [NT.baseTangent, one_pow, one_mul]
  apply Measurable.const_mul
  have hs (k : ℕ) (i : Fin n) := (hup a.2 (H-k) i).mul (hd.comp (hpre k a.2 i))
  have hφ := E.activation.diff.continuous.measurable
  cases e with
  | input i j => exact (hs 0 i).mul_const _
  | middle k i j => exact (hs (k.val+1) i).mul (hφ.comp (hpre k.val a.2 j))
  | output j => exact hφ.comp (hpre H a.2 j)

/-- Scalar rates for the mask and its one-bit flip control every weighted grid coefficient. -/
private theorem frozen_grid_rate (l : Layer H) :
    ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ∀ m (j : Nodes (NT.Site 0 B) m),
      weight (NT.Site 0 B) m * |E.frozenEval l (z n) (bump j) -
        ∫ v, bump j v ∂NT.tangent H 0 E.φ E.data 1 l| ≤ 2*(n : ℝ)^(-(1/4 : ℝ)) := by
  classical
  let μ := NT.tangent H 0 E.φ E.data 1 l
  letI : IsFiniteMeasure μ := tangent_isFiniteMeasure E.φ E.data l
  let I := fun F : NT.SiteValues 0 B → ℝ => ∫ v, F v ∂μ
  let Z := (n : ℕ) → Draw H d n
  let err (n : ℕ) (p : Bits (NT.Site 0 B) × Z) := E.frozenEval l (p.2 n) (probe p.1) - I (probe p.1)
  have hm (n) : Measurable (err n) := by
    have hproj : Measurable (fun p : Bits (NT.Site 0 B) × Z => p.2 n) :=
      (measurable_pi_apply n).comp measurable_snd
    have hsite (e : Edge H d n) := (E.measurable_frozen_site e).comp hproj
    have hterm (e : Edge H d n) := measurable_probe.comp (measurable_fst.prodMk (hsite e))
    apply Measurable.sub
    · change Measurable (fun p : Bits (NT.Site 0 B) × Z =>
        layerSum (fun e => probe p.1 (NT.baseTangent E.φ E.data 1 (p.2 n) e)) l / _)
      apply Measurable.div_const
      unfold layerSum
      split
      · exact Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => hterm (.input i j)
      · split
        · exact Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => hterm (.middle _ i j)
        · exact Finset.measurable_sum _ fun j _ => hterm (.output j)
    · exact (measurable_probe.stronglyMeasurable.integral_prod_right' (ν := μ)).measurable.comp measurable_fst
  have hfixed (s : Bits (NT.Site 0 B)) : ∀ᵐ z ∂widthLaw H d, ∀ᶠ n in atTop,
      |err n (s,z)| ≤ (n : ℝ)^(-(1/4 : ℝ)) := by
    filter_upwards [E.frozen_test_rate l (probe s) ⟨_,_,probe_lip s⟩] with z hz
    have ht := (tendsto_zero_iff_abs_tendsto_zero _).1 (hz (1/4) (by norm_num))
    filter_upwards [ht.eventually (Iio_mem_nhds zero_lt_one), eventually_gt_atTop (0 : ℕ)] with n hn hn₀
    have hp : 0 < (n : ℝ) := by exact_mod_cast hn₀
    change |(n : ℝ)^((1/2:ℝ)-1/4) * err n (s,z)| < 1 at hn
    rw [show (1/2:ℝ)-1/4 = 1/4 by norm_num, abs_mul, abs_of_pos (Real.rpow_pos_of_pos hp _)] at hn
    rw [Real.rpow_neg hp.le, ← one_div]
    exact (le_div_iff₀ (Real.rpow_pos_of_pos hp _)).2 (by simpa only [mul_comm] using hn.le)
  have hf := simultaneous_flips (widthLaw H d) err _ hm hfixed
  have hint (s : Bits (NT.Site 0 B)) : Integrable (probe s) μ :=
    Integrable.of_bound (probe_lip s).continuous.measurable.aestronglyMeasurable _ (ae_of_all _ (probe_bound s))
  filter_upwards [hf] with z hz
  filter_upwards [hz] with n hn
  intro m j
  obtain ⟨s, hs, h₁, h₂⟩ := hn ⟨m,j⟩
  let t := flip ⟨m,j⟩ s
  let w := weight (NT.Site 0 B) m
  have he : probe t - probe s = w • bump j := funext (probe_flip s m j hs)
  have heval := congrArg (E.frozenEval l (z n)) he
  simp only [map_sub, map_smul, smul_eq_mul] at heval
  have hI : I (probe t) - I (probe s) = w * I (bump j) := by
    change (∫ x, probe t x ∂μ) - (∫ x, probe s x ∂μ) = _
    rw [← integral_sub (hint t) (hint s)]
    change (∫ x, (probe t - probe s) x ∂μ) = _
    rw [he]
    exact integral_const_mul _ _
  have hid : w * (E.frozenEval l (z n) (bump j) - I (bump j)) = err n (t,z) - err n (s,z) := by
    dsimp only [err]
    linarith only [heval, hI]
  calc
    _ = |w * (E.frozenEval l (z n) (bump j) - I (bump j))| := by
      rw [abs_mul, abs_of_pos (weight_pos (ι := NT.Site 0 B) m)]
    _ = |err n (t,z) - err n (s,z)| := congrArg abs hid
    _ ≤ _ := (abs_sub _ _).trans ((add_le_add h₂ h₁).trans_eq (two_mul _).symm)

/-- A growing grid balances interpolation, the second-moment tail and the scalar rate. -/
private theorem frozen_lipschitz_rate (l : Layer H) :
    ∃ b : ℝ, 0 < b ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ (F : NT.SiteValues 0 B → ℝ) (L : ℝ), 0 ≤ L → F 0 = 0 → Limits.PLn F L 0 →
        |(∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l) - E.frozenEval l (z n) F| ≤ L * (n : ℝ)^(-b) := by
  classical
  let I := fun F : NT.SiteValues 0 B → ℝ => ∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l
  let W := fun x : NT.SiteValues 0 B => 1 + ‖x‖^2
  have hW : NT.SitePL W := by
    refine ⟨1,1,fun x y => ?_⟩
    calc
      |W x-W y| = (‖x‖+‖y‖)*|‖x‖-‖y‖| := by
        rw [← abs_of_nonneg (add_nonneg (norm_nonneg x) (norm_nonneg y)), ← abs_mul]
        congr 1
        dsimp [W]
        ring
      _ ≤ (1+‖x‖+‖y‖)*‖x-y‖ := mul_le_mul (by linarith) (abs_norm_sub_norm_le x y)
        (abs_nonneg _) (by positivity)
      _ = _ := by simp
  let M := |I W|+1
  have hM : I W < M := (le_abs_self _).trans_lt (lt_add_one _)
  have hM₀ : 0 ≤ M := by dsimp [M]; positivity
  obtain ⟨C,p,hC,hcost⟩ := grid_cost (ι := NT.Site 0 B)
  obtain ⟨u,hu,hcube⟩ := polynomial_cube C hC p (by norm_num : 0 < (1/8:ℝ))
  let v := min u (1/8 : ℝ)
  have hv : 0 < v := lt_min hu (by norm_num)
  have hconst := ((tendsto_rpow_atTop (half_pos hv)).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop
    (4*M+1)
  refine ⟨v/2, half_pos hv, ?_⟩
  filter_upwards [E.frozen_grid_rate l, E.frozen_limit l W hW] with z hz hzw
  filter_upwards [hz, hzw.eventually (Iio_mem_nhds hM), hcube, hconst,
    eventually_ge_atTop (1 : ℕ)] with n hn hm hc hc' hn₁
  have h₁ : (1:ℝ) ≤ n := by exact_mod_cast hn₁
  have hpos := zero_lt_one.trans_le h₁
  let m := ⌊(n:ℝ)^u⌋₊
  let r := radius m
  let N := count (NT.Site 0 B) m
  let w := weight (NT.Site 0 B) m
  have hr : 0 < r := zero_lt_one.trans_le (radius_one m)
  have hw : 0 < w := weight_pos m
  have hlo : (n:ℝ)^u ≤ r := (Nat.lt_floor_add_one _).le
  have hhi : r ≤ 1+2*(n:ℝ)^u := by
    change (⌊(n:ℝ)^u⌋₊:ℝ)+1 ≤ _
    linarith [Nat.floor_le (Real.rpow_nonneg (Nat.cast_nonneg n) u), Real.rpow_nonneg (Nat.cast_nonneg n) u]
  have hprice : 2*r*N/w ≤ (n:ℝ)^(1/8:ℝ) := (hcost m).trans
    ((mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hr.le hhi p) hC).trans hc)
  intro F L hL h0 hF
  let U : NT.SiteValues 0 B → ℝ := ∑ j : Nodes (NT.Site 0 B) m, F (point j) • bump j
  let pop := ∑ j : Nodes (NT.Site 0 B) m, F (point j) * I (bump j)
  let c := 2*L/r
  have hdiff (x) : |F x-U x| ≤ c*W x := by
    simpa only [U, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] using approximation m hL h0 hF x
  have hfin (a : ℕ) (y : Draw H d a) : E.frozenEval l y U =
      ∑ j : Nodes (NT.Site 0 B) m, F (point j) * E.frozenEval l y (bump j) := by
    simp only [U, map_sum, map_smul, smul_eq_mul]
  have hpop : |I F-pop| ≤ c * I W := by
    have hbumps (j : Nodes (NT.Site 0 B) m) : NT.SitePL (bump j) :=
      ⟨slope (NT.Site 0 B) m,0,fun x y => by simpa using bump_lip j x y⟩
    obtain ⟨y,hyF,hyW,hyj⟩ := ((E.frozen_limit l F ⟨_,_,hF⟩).and
      ((E.frozen_limit l W hW).and (ae_all_iff.2 fun j => E.frozen_limit l (bump j) (hbumps j)))).exists
    have hyU : Tendsto (fun a => E.frozenEval l (y a) U) atTop (𝓝 pop) := by
      simp only [hfin, pop]
      exact tendsto_finsetSum _ fun j _ => (hyj j).const_mul _
    exact le_of_tendsto_of_tendsto' (hyF.sub hyU).abs (hyW.const_mul c)
      (fun a => E.frozen_sum_bound l (y a) F U W c hdiff)
  have hmid : |E.frozenEval l (z n) U - pop| ≤ L*(n:ℝ)^(-(1/8:ℝ)) := by
    have hb (j : Nodes (NT.Site 0 B) m) :
        |F (point j) * (E.frozenEval l (z n) (bump j) - I (bump j))| ≤
          (L*r)*(2*(n:ℝ)^(-(1/4:ℝ))/w) := by
      have hcoef : |F (point j)| ≤ L*r := by
        have h := hF (point j) 0
        simp only [h0, sub_zero, pow_zero, mul_one] at h
        exact h.trans (mul_le_mul_of_nonneg_left (point_norm j) hL)
      rw [abs_mul]
      apply mul_le_mul hcoef _ (abs_nonneg _) (mul_nonneg hL hr.le)
      exact (le_div_iff₀ hw).2 (by simpa only [mul_comm] using hn m j)
    calc
      _ = |∑ j : Nodes (NT.Site 0 B) m, F (point j) * (E.frozenEval l (z n) (bump j)-I (bump j))| := by
        simp only [hfin, pop, mul_sub, Finset.sum_sub_distrib]
      _ ≤ ∑ _ : Nodes (NT.Site 0 B) m, (L*r)*(2*(n:ℝ)^(-(1/4:ℝ))/w) :=
        (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hb j)
      _ = L*((2*r*N/w)*(n:ℝ)^(-(1/4:ℝ))) := by simp [N, count, nsmul_eq_mul] <;> ring
      _ ≤ L*((n:ℝ)^(1/8:ℝ)*(n:ℝ)^(-(1/4:ℝ))) := mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_right hprice (Real.rpow_nonneg hpos.le _)) hL
      _ = _ := by rw [← Real.rpow_add hpos]; norm_num
  have hc₀ : 0 ≤ c := div_nonneg (by linarith) hr.le
  have htail : |E.frozenEval l (z n) F - E.frozenEval l (z n) U| ≤ c*M :=
    (E.frozen_sum_bound l (z n) F U W c hdiff).trans (mul_le_mul_of_nonneg_left hm.le hc₀)
  rw [abs_sub_comm] at hmid htail
  have he := (abs_sub_le (I F) pop (E.frozenEval l (z n) F)).trans (add_le_add
    (hpop.trans (mul_le_mul_of_nonneg_left hM.le hc₀))
    ((abs_sub_le pop (E.frozenEval l (z n) U) (E.frozenEval l (z n) F)).trans
      (add_le_add hmid htail)))
  have hrv : (n:ℝ)^v ≤ r := (Real.rpow_le_rpow_of_exponent_le h₁ (min_le_left ..)).trans hlo
  have hinv : 1/r ≤ (n:ℝ)^(-v) := by
    rw [Real.rpow_neg hpos.le, ← one_div]
    exact one_div_le_one_div_of_le (Real.rpow_pos_of_pos hpos _) hrv
  have hmrate : (n:ℝ)^(-(1/8:ℝ)) ≤ (n:ℝ)^(-v) :=
    Real.rpow_le_rpow_of_exponent_le h₁ (neg_le_neg (min_le_right ..))
  calc
    _ ≤ c*M + (L*(n:ℝ)^(-(1/8:ℝ)) + c*M) := he
    _ = L*(4*M*(1/r)+(n:ℝ)^(-(1/8:ℝ))) := by dsimp [c]; ring
    _ ≤ L*(4*M*((n:ℝ)^(-v))+(n:ℝ)^(-v)) := mul_le_mul_of_nonneg_left
      (add_le_add (mul_le_mul_of_nonneg_left hinv (by positivity)) hmrate) hL
    _ = L*((4*M+1)*(n:ℝ)^(-v)) := by ring
    _ ≤ L*((n:ℝ)^(v/2)*(n:ℝ)^(-v)) := mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_right hc' (Real.rpow_nonneg hpos.le _)) hL
    _ = _ := by rw [← Real.rpow_add hpos, show v/2 + -v = -(v/2) by ring]

end

/-- Polynomial dual-Lipschitz discrepancy of the frozen tangent entries at one layer. -/
private theorem frozen_site_discrepancy (l : Layer H) (k : ℕ) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ (F : NT.SiteValues 0 B → ℝ) (L : ℝ), 0 ≤ L → F 0 = 0 → Limits.PLn F L k →
        |(∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l) -
          layerSum (fun e => F (NT.baseTangent E.φ E.data 1 (z n) e)) l /
            (n : ℝ) ^ (2 * NT.countExponent l)| ≤ L * (n : ℝ) ^ (-δ) := by
  classical
  suffices hlip : ∃ b : ℝ, 0 < b ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ (G : NT.SiteValues 0 B → ℝ) (C : ℝ), 0 ≤ C → G 0 = 0 → Limits.PLn G C 0 →
        |(∫ v, G v ∂NT.tangent H 0 E.φ E.data 1 l) -
          layerSum (fun e => G (NT.baseTangent E.φ E.data 1 (z n) e)) l /
            (n : ℝ) ^ (2 * NT.countExponent l)| ≤ C * (n : ℝ) ^ (-b) by
    obtain ⟨b,hb,hbase⟩ := hlip
    let u := b / ((k : ℝ)+1)
    have hu : 0 < u := div_pos hb (by positivity)
    have hprod : u * ((k : ℝ)+1) = b := div_mul_cancel₀ _ (ne_of_gt (by positivity))
    let W := fun x : NT.SiteValues 0 B => ‖x‖^(k+2)
    let μ := NT.tangent H 0 E.φ E.data 1 l
    let I := fun F : NT.SiteValues 0 B → ℝ => ∫ v, F v ∂μ
    let M := |I W|+1
    let D : ℝ := 2^k+3^k
    have hD : 0 ≤ D := by
      dsimp [D]
      positivity
    let eval (n : ℕ) (z : Draw H d n) (F : NT.SiteValues 0 B → ℝ) :=
      layerSum (fun e => F (NT.baseTangent E.φ E.data 1 z e)) l / (n : ℝ)^(2*NT.countExponent l)
    have limit (F : NT.SiteValues 0 B → ℝ) (hf : NT.SitePL F) :
        ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => eval n (z n) F) atTop (𝓝 (I F)) := by
      exact E.frozen_limit l F hf
    have hW : NT.SitePL W := by
      obtain ⟨C,p,h⟩ := Programs.NoRank.pl_normPow 1 (k+2)
      have h' : Limits.PLn (fun x : Rows 1 => ‖x‖^(k+2)) C p := h
      let row := fun (x : NT.SiteValues 0 B) (_ : Fin 1) => ‖x‖
      have hr (x) : ‖row x‖ = ‖x‖ := by simp [row, pi_norm_const]
      refine ⟨|C|, p, fun x y => ?_⟩
      have hd : ‖row x - row y‖ ≤ ‖x-y‖ := by
        change ‖(fun _ : Fin 1 => ‖x‖-‖y‖)‖ ≤ _
        simpa only [pi_norm_const,Real.norm_eq_abs] using (show |‖x‖-‖y‖| ≤ ‖x-y‖ from abs_norm_sub_norm_le x y)
      have hbnd := h'.abs (row x) (row y)
      rw [hr x,hr y] at hbnd
      exact hbnd.trans (mul_le_mul_of_nonneg_left hd (by positivity))
    have population (F G : NT.SiteValues 0 B → ℝ) (hf : NT.SitePL F) (hg : NT.SitePL G)
        (c : ℝ) (hfg : ∀ x, |F x-G x| ≤ c*W x) : |I F-I G| ≤ c*I W := by
      obtain ⟨z,hf',hg',hw'⟩ := ((limit F hf).and ((limit G hg).and (limit W hW))).exists
      exact le_of_tendsto_of_tendsto' (hf'.sub hg').abs (hw'.const_mul c)
        (fun n => E.frozen_sum_bound l (z n) F G W c hfg)
    refine ⟨u/2,half_pos hu,?_⟩
    filter_upwards [hbase, limit W hW] with z hz hzw
    have hM : I W < M := (le_abs_self (I W)).trans_lt (lt_add_one _)
    have hmw := hzw.eventually (Iio_mem_nhds hM)
    have hconst := ((tendsto_rpow_atTop (half_pos hu)).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop
      (2*D*M+3^k)
    filter_upwards [hz,hmw,hconst,eventually_ge_atTop (1 : ℕ)] with n hn hm hc hn₁
    have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
    have hpos := zero_lt_one.trans_le h₁
    let R := (n : ℝ)^u
    have hR : 1 ≤ R := Real.one_le_rpow h₁ hu.le
    have hp := zero_lt_one.trans_le hR
    intro F L hL h0 hF
    obtain ⟨G,hG0,hG,hdiff⟩ := frozen_lipschitz_truncation hL hF h0 hR
    let c := L*D/R
    have hc₀ : 0 ≤ c := div_nonneg (mul_nonneg hL hD) hp.le
    have hC : 0 ≤ L*(1+2*R)^k := mul_nonneg hL (pow_nonneg (by linarith) _)
    have hi : |I F-I G| ≤ c*M := (population F G ⟨_,_,hF⟩ ⟨_,_,hG⟩ c hdiff).trans
      (mul_le_mul_of_nonneg_left hM.le hc₀)
    have he : |eval n (z n) G-eval n (z n) F| ≤ c*M := by
      rw [abs_sub_comm]
      exact (E.frozen_sum_bound l (z n) F G W c hdiff).trans (mul_le_mul_of_nonneg_left hm.le hc₀)
    have hmiddle : |I G-eval n (z n) G| ≤ L*3^k/R := by
      calc
        _ ≤ (L*(1+2*R)^k)*(n : ℝ)^(-b) := hn G _ hC hG0 hG
        _ ≤ (L*(3*R)^k)*(n : ℝ)^(-b) := mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith) (by linarith) k) hL)
          (Real.rpow_nonneg hpos.le _)
        _ = _ := by
          have hcombine : R^k * (n : ℝ)^(-b) = R⁻¹ := by
            change ((n : ℝ)^u)^k * (n : ℝ)^(-b) = ((n : ℝ)^u)⁻¹
            rw [← Real.rpow_mul_natCast hpos.le, ← Real.rpow_add hpos,
              show u*(k : ℝ) + -b = -u by linarith only [hprod], Real.rpow_neg hpos.le]
          rw [mul_pow, div_eq_mul_inv, ← hcombine]
          ring
    have ht : |I F-eval n (z n) F| ≤ c*M + L*3^k/R + c*M :=
      (abs_sub_le (I F) (I G) (eval n (z n) F)).trans ((add_le_add hi
        ((abs_sub_le (I G) (eval n (z n) G) (eval n (z n) F)).trans (add_le_add hmiddle he))).trans_eq
        (add_assoc _ _ _).symm)
    calc
      _ ≤ c*M + L*3^k/R + c*M := ht
      _ = L*(2*D*M+3^k)/R := by
        dsimp [c]
        ring
      _ ≤ L*(n : ℝ)^(u/2)/R := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hc hL) hp.le
      _ = _ := by
        rw [mul_div_assoc, ← Real.rpow_sub hpos, show u/2-u = -(u/2) by ring]
  exact E.frozen_lipschitz_rate l

/-- Freezing the error coordinates in the joint response costs a polynomial in their norm. -/
private theorem frozen_response_modulus (t : ℕ) (l : Layer H) (a : Fin B) :
    ∃ (C : ℝ) (k : ℕ), 0 ≤ C ∧ ∀ χ : Fin (t+1) → Rows B,
      Limits.PLn (fun v : NT.SiteValues 0 B => v (0,a) * NT.response E.Q l t χ v)
        (C * (1 + 2 * ‖χ‖) ^ k) k := by
  let m := (t+1)*B
  let idx : Fin (t+1) × Fin B ≃ Fin m := finProdFinEquiv
  let F (w : Rows (m+B)) := w (Fin.natAdd m a) * E.Q l t (fun u =>
    ∑ j, w ((idx (u,j)).castAdd B) * w (Fin.natAdd m j))
  have hF : Blocks.PLx F := (Blocks.PLx.coord _).mul
    (Blocks.PLx.comp_pl (E.optimizer.regular l t) fun u => Blocks.PLx.sum Finset.univ
      fun j _ => (Blocks.PLx.coord ((idx (u,j)).castAdd B)).mul (Blocks.PLx.coord (Fin.natAdd m j)))
  obtain ⟨L,k,hL⟩ := hF
  have h : Limits.PLn F L k := hL
  refine ⟨|L|, k, abs_nonneg _, ?_⟩
  intro χ
  let pack (v : NT.SiteValues 0 B) : Rows (m+B) :=
    Fin.append (fun j => χ (idx.symm j).1 (idx.symm j).2) (fun j => v (0,j))
  have hread (v) : F (pack v) = v (0,a) * NT.response E.Q l t χ v := by
    simp [F, pack, NT.response, NT.timeIndex]
  have hp (v) : ‖pack v‖ ≤ ‖χ‖ + ‖v‖ := by
    apply (Programs.norm_append_le _ _).trans
    exact add_le_add ((pi_norm_le_iff_of_nonneg (norm_nonneg χ)).2 fun j =>
      (norm_le_pi_norm _ (idx.symm j).2).trans (norm_le_pi_norm χ (idx.symm j).1))
      ((pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun j => norm_le_pi_norm v (0,j))
  have hd (v w) : ‖pack v - pack w‖ ≤ ‖v-w‖ := by
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
    intro i
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · simp [pack]
    · simpa only [pack, Pi.sub_apply, Fin.append_right] using norm_le_pi_norm (v-w) (0,j)
  intro v w
  beta_reduce
  rw [← hread v, ← hread w]
  have hweight : 1 + ‖pack v‖ + ‖pack w‖ ≤ (1 + 2 * ‖χ‖) * (1 + ‖v‖ + ‖w‖) := by
    nlinarith only [hp v, hp w, mul_nonneg (norm_nonneg χ) (norm_nonneg v),
      mul_nonneg (norm_nonneg χ) (norm_nonneg w)]
  calc
    _ ≤ |L| * (1 + ‖pack v‖ + ‖pack w‖) ^ k * ‖pack v - pack w‖ := h.abs _ _
    _ ≤ |L| * ((1 + 2 * ‖χ‖) * (1 + ‖v‖ + ‖w‖)) ^ k * ‖v-w‖ :=
      mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hweight k)
        (abs_nonneg L)) (hd v w) (norm_nonneg _) (by positivity)
    _ = _ := by
      rw [mul_pow]
      ring

/-- The frozen empirical operator is uniformly accurate on a slowly growing cube of error histories. -/
theorem frozen_contraction_cube (S : Schedule B) (t : ℕ) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ χ : Fin (t+1) → Rows B, ‖χ‖ ≤ (n : ℝ) ^ ε →
        ‖E.activeOperator p t χ - E.empiricalActiveOperator p S t χ (z n)‖ ≤ (n : ℝ) ^ (-ε) := by
  classical
  obtain ⟨a₀, _, _⟩ := E.nonzero
  letI : Nonempty (Fin B) := ⟨a₀⟩
  let err (i : Layer H × Fin B) (n : ℕ) (z : Draw H d n) (χ : Fin (t+1) → Rows B) :=
    |NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q t χ (0,i.2) i.1 -
      NT.contraction E.φ E.data (E.routine S) 1 t χ ((0 : Fin 1),i.2) i.1 z|
  have h (i : Layer H × Fin B) : ∃ e : ℝ, 0 < e ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop,
      ∀ χ, ‖χ‖ ≤ (n : ℝ) ^ e → err i n (z n) χ ≤ (n : ℝ) ^ (-e) := by
    obtain ⟨C,k,hC,hF⟩ := E.frozen_response_modulus t i.1 i.2
    obtain ⟨δ,hδ,hsite⟩ := E.frozen_site_discrepancy i.1 k
    obtain ⟨u,hu,hpoly⟩ := polynomial_cube C hC k (half_pos hδ)
    let e := min u (δ/2)
    refine ⟨e, lt_min hu (half_pos hδ), ?_⟩
    filter_upwards [hsite] with z hz
    filter_upwards [hz, hpoly, eventually_ge_atTop (1 : ℕ)] with n hn hp hn₁ χ hχ
    have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
    have hx := hχ.trans (Real.rpow_le_rpow_of_exponent_le h₁ (min_le_left u (δ/2)))
    have hmod : C * (1 + 2 * ‖χ‖) ^ k ≤ (n : ℝ) ^ (δ/2) := by
      apply le_trans _ hp
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith only [hx]) _) hC
    have htest := hn (fun v => v (0,i.2) * NT.response E.Q i.1 t χ v) _
      (mul_nonneg hC (by positivity)) (by simp) (hF χ)
    calc
      err i n (z n) χ ≤ _ := htest
      _ ≤ (n : ℝ) ^ (δ/2) * (n : ℝ) ^ (-δ) := mul_le_mul_of_nonneg_right hmod (by positivity)
      _ ≤ _ := by
        rw [← Real.rpow_add (zero_lt_one.trans_le h₁)]
        exact Real.rpow_le_rpow_of_exponent_le h₁ (by linarith [min_le_right u (δ/2)])
  let N := (H+1)+1
  have hN : 0 < (N : ℝ) := by dsimp [N]; positivity
  obtain ⟨e,he,hall⟩ := common_cube_rate (fun χ : Fin (t+1) → Rows B => ‖χ‖) err hN h
  refine ⟨e, he, ?_⟩
  filter_upwards [hall] with z hz
  filter_upwards [hz] with n hn χ hχ
  apply (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)).2
  intro a
  simp only [Pi.sub_apply, Real.norm_eq_abs, activeOperator, empiricalActiveOperator,
    ← Finset.sum_sub_distrib]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  calc
    _ ≤ ∑ _ : Layer H, (n : ℝ) ^ (-e) / N := by
      apply Finset.sum_le_sum
      intro l _
      split_ifs
      · exact hn (l,a) χ hχ
      · simp [div_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _) hN.le]
    _ = _ := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      change (N : ℝ) * (_ / N) = _
      rw [← mul_div_assoc, mul_div_cancel_left₀ _ hN.ne']

def prescribed (η : ℝ) (χ : ℕ → Rows B) : Schedule B :=
  ⟨η, fun t _ => χ t, fun _ _ => Blocks.PLx.const _⟩

/-- Replaying the realized error sequence reproduces every finite logit on the same draw. -/
theorem f_prescribed (S : Schedule B) {n : ℕ} (z : Draw H d n) (t : ℕ) :
    E.f p (prescribed S.η (fun s => S.error s (E.f p S s z))) t z = E.f p S t z := by
  let T := prescribed S.η (fun s => S.error s (E.f p S s z))
  let past := history p E.φ E.data (E.routine S) 0 (plain H d) z
  have hraw (s : ℕ) (e : Edge H d n) :
      rawUpdate p E.φ E.data (E.routine T) s (past s) e =
        rawUpdate p E.φ E.data (E.routine S) s (past s) e := by
    change E.Q e.layer s _ = E.Q e.layer s _
    congr 1
    funext u
    have he : past s u = E.weights p S u.val z := E.history_entry p S z s u
    simp only [optimizerInput, he, routine, T, prescribed, f]
  have hh (s : ℕ) : history p E.φ E.data (E.routine T) 0 (plain H d) z s = past s := by
    induction s with
    | zero => rfl
    | succ s ih =>
      change Fin.snoc (α := fun _ => Weights H d n) _ _ = Fin.snoc (α := fun _ => Weights H d n) (past s) _
      rw [ih]
      congr 1
      rw [show rawUpdate p E.φ E.data (E.routine T) s (past s) =
        rawUpdate p E.φ E.data (E.routine S) s (past s) from funext (hraw s)]
      rfl
  change logits E.φ E.data (history p E.φ E.data (E.routine T) 0 (plain H d) z t (Fin.last t)) =
    logits E.φ E.data (past t (Fin.last t))
  rw [hh]

/-- Replace exactly one more physical tensor in the logit, in forward order. -/
def layerIncrement (T : Schedule B) (s : ℕ) {n : ℕ} (z : Draw H d n)
    (a : Fin B) (l : Layer H) : ℝ :=
  let fₖ (k : ℕ) := logits E.φ E.data (fun e => if e.layer.val < k then
    E.weights p T (s+1) z e else E.weights p T s z e) a
  fₖ (l.val+1) - fₖ l.val

/-- The mixed-network increments telescope exactly on the same draw. -/
theorem sum_layerIncrement (T : Schedule B) (s : ℕ) {n : ℕ} (z : Draw H d n) (a : Fin B) :
    ∑ l, E.layerIncrement p T s z a l = E.f p T (s+1) z a - E.f p T s z a := by
  let g (k : ℕ) := logits E.φ E.data (fun e => if e.layer.val < k then
    E.weights p T (s+1) z e else E.weights p T s z e) a
  change (∑ l : Layer H, (g (l.val+1) - g l.val)) = _
  rw [Fin.sum_univ_eq_sum_range (fun k => g (k+1) - g k), Finset.sum_range_sub]
  have hfull : g ((H+1)+1) = E.f p T (s+1) z a := by
    have hw : (fun e : Edge H d n => if e.layer.val < (H+1)+1 then
        E.weights p T (s+1) z e else E.weights p T s z e) = E.weights p T (s+1) z :=
      funext fun e => if_pos e.layer.isLt
    simp only [g, hw, f]
  have hstart : g 0 = E.f p T s z a := by simp only [g, Nat.not_lt_zero, if_false, f]
  exact congrArg₂ (fun x y : ℝ => x-y) hfull hstart

/-- Hidden Jacobians also read the trained readout in its initialization units. -/
def freezeLoss (l : Layer H) : ℝ :=
  if l = Fin.last (H+1) then p.r else min p.r (p.c (Fin.last (H+1)) - p.b (Fin.last (H+1)))

/-- The tangent summands are exactly the layers with zero output exponent. -/
theorem active_iff_zero_gain (l : Layer H) :
    ((l = Fin.last (H+1) ∧ p.radius l = 0) ∨
      (l ≠ Fin.last (H+1) ∧ p.outInit + p.radius l = 1)) ↔ logitPower p l = 0 := by
  by_cases hl : l = Fin.last (H+1)
  · simp [logitPower, hl]
  · simp only [hl, false_and, not_false_eq_true, true_and, false_or, logitPower, if_false]
    constructor
    · intro h
      linarith
    · intro h
      exact ⟨hl, by linarith⟩

/-- Every layer has a strict loss from inactivity or from freezing its active Jacobian. -/
theorem tangent_gain_gap (hb : p.TrainBounds) (hr : 0 < p.r) :
    ∃ g : ℝ, 0 < g ∧ ∀ l : Layer H, logitPower p l ≤ 0 ∧
      (logitPower p l = 0 → g ≤ freezeLoss p l) ∧ (logitPower p l ≠ 0 → logitPower p l ≤ -g) := by
  classical
  let o := Fin.last (H+1)
  have hrad (l : Layer H) (hl : l ≠ o) : p.r ≤ p.radius l := by
    obtain ⟨j, rfl⟩ := Fin.eq_castSucc_of_ne_last hl
    exact Finset.inf'_le (fun i : Fin (H+1) => p.radius i.castSucc) (Finset.mem_univ j)
  have hnon (l : Layer H) : logitPower p l ≤ 0 := by
    by_cases hl : l = o
    · rw [logitPower, if_pos hl]
      exact neg_nonpos.mpr (hb.1 l)
    · rw [logitPower, if_neg hl]
      linarith only [hrad l hl, hb.2.1]
  let gap (l : Layer H) := if logitPower p l = 0 then freezeLoss p l else -logitPower p l
  have hpos (l : Layer H) : 0 < gap l := by
    by_cases ha : logitPower p l = 0
    · have hg : gap l = freezeLoss p l := if_pos ha
      rw [hg, freezeLoss]
      by_cases hl : l = o
      · rw [if_pos hl]
        exact hr
      · rw [if_neg hl]
        apply lt_min hr
        have hactive := (active_iff_zero_gain p l).2 ha
        have hh := hactive.resolve_left (fun h => hl h.1)
        have hread := hb.1 o
        have ho : o.val ≠ 0 := Nat.succ_ne_zero H
        rw [AbcdParam.radius, if_neg ho] at hread
        have he : p.a o + p.b o + p.radius l = 1 := hh.2
        change 0 < p.c o - p.b o
        linarith only [he, hread, hrad l hl, hr]
    · have hg : gap l = -logitPower p l := if_neg ha
      rw [hg]
      exact neg_pos.mpr (lt_of_le_of_ne (hnon l) ha)
  let g := Finset.univ.inf' Finset.univ_nonempty gap
  obtain ⟨j,_,hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty gap
  refine ⟨g, by rw [show g = gap j from hj]; exact hpos j, ?_⟩
  intro l
  have hle : g ≤ gap l := Finset.inf'_le gap (Finset.mem_univ l)
  refine ⟨hnon l, fun h => ?_, fun h => ?_⟩
  · simpa only [gap, if_pos h] using hle
  · have hg : gap l = -logitPower p l := if_neg h
    rw [hg] at hle
    linarith

/-- Size of a single tensor replacement and its freezing error, each in its own width units. -/
def scaledSecantSize (S : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    (χ : ℕ → Rows B) {n : ℕ} (z : Draw H d n) : ℝ :=
  let w := logitPower p l
  let D := E.layerIncrement p (prescribed S.η χ) s z a l
  let K := NT.contraction E.φ E.data (E.routine S) 1 s (fun j => χ j.val) ((0 : Fin 1),a) l z
  max ((n : ℝ) ^ (-w) * |D|) ((n : ℝ) ^ (freezeLoss p l - w) * |D + S.η * (n : ℝ)^w * K|)

/-- The line segment joins two successive prefixes of the physical weight update. -/
def secantPath (T : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    {n : ℕ} (z : Draw H d n) (t : ℝ) : ℝ :=
  let W (k : ℕ) (e : Edge H d n) :=
    if e.layer.val < k then E.weights p T (s+1) z e else E.weights p T s z e
  logits E.φ E.data (fun e => (1-t) * W l.val e + t * W (l.val+1) e) a

/-- The same interior slope gives both the increment and its difference from the frozen slope. -/
theorem layerIncrement_eq_slope (T : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    {n : ℕ} (z : Draw H d n) :
    ∃ t ∈ Set.Ioo (0 : ℝ) 1, E.layerIncrement p T s z a l = deriv (E.secantPath p T s a l z) t := by
  let W (k : ℕ) (e : Edge H d n) :=
    if e.layer.val < k then E.weights p T (s+1) z e else E.weights p T s z e
  let U (t : ℝ) (e : Edge H d n) := (1-t) * W l.val e + t * W (l.val+1) e
  have hu (e : Edge H d n) : Differentiable ℝ (fun t => U t e) := by
    dsimp [U]
    fun_prop
  have hpre (j : ℕ) (i : Fin n) : Differentiable ℝ (fun t => preact E.φ E.data (U t) j a i) := by
    induction j generalizing i with
    | zero =>
      simp only [preact, Ops.linear_apply, mul_one]
      exact Differentiable.fun_sum fun b _ => (hu _).mul (differentiable_const _)
    | succ j ih =>
      by_cases hj : j < H
      · simp only [preact, dif_pos hj, Ops.linear_apply, mul_one]
        exact Differentiable.fun_sum fun b _ => (hu _).mul (E.activation.diff.comp (ih b))
      · simpa only [preact, dif_neg hj, Pi.zero_apply] using
          (differentiable_const 0 : Differentiable ℝ (fun _ : ℝ => (0 : ℝ)))
  have hd : Differentiable ℝ (E.secantPath p T s a l z) := by
    change Differentiable ℝ (fun t => logits E.φ E.data (U t) a)
    simp only [logits, Ops.linear_apply, mul_one]
    exact Differentiable.fun_sum fun i _ => (hu _).mul (E.activation.diff.comp (hpre H i))
  obtain ⟨t, ht, he⟩ := exists_deriv_eq_slope (E.secantPath p T s a l z) (zero_lt_one : (0 : ℝ) < 1)
    hd.continuous.continuousOn hd.differentiableOn
  refine ⟨t, ht, ?_⟩
  simpa only [secantPath, layerIncrement, sub_zero, sub_self, zero_mul, one_mul,
    add_zero, zero_add, div_one] using he.symm

open private updatePrefix layerLogit layerLogit_deriv segmentWeights baseSamples edgeAverage
  edgeAverage_mono from TensorEngine.Proofs.TP4bLimits.NT.Limit
open private layerSum_eq_on from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

/-- The head is the mixed Jacobian in optimizer units and the tail is the executed input history. -/
def mixedSlopeSamples (T : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    {n : ℕ} (z : Draw H d n) (t : ℝ) (e : Edge H d n) : Rows ((s+1)+1) :=
  let U := segmentWeights (E.weights p T s z) (E.weights p T (s+1) z) l t
  let past := history p E.φ E.data (E.routine T) 0 (plain H d) z s
  Fin.cons ((n : ℝ)^(p.d e.layer - p.a e.layer) * jacobian E.φ E.data U a e)
    (fun u => optimizerInput p E.φ E.data (E.routine T) u.val (past u) e)

/-- Faithfulness converts the physical step on each tensor to its normalized edge average. -/
theorem secantPath_deriv_eq (hg : p.InitFaithful) (T : Schedule B) (s : ℕ) (a : Fin B)
    (l : Layer H) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (t : ℝ) :
    let X := E.mixedSlopeSamples p T s a l z t
    deriv (E.secantPath p T s a l z) t = (-T.η * (n : ℝ)^(logitPower p l)) *
      edgeAverage l (fun e => X e 0 * E.Q l s (fun u => X e u.succ)) := by
  let W := fun u => E.weights p T u z
  let J := jacobian E.φ E.data (segmentWeights (W s) (W (s+1)) l t) a
  let X := E.mixedSlopeSamples p T s a l z t
  let f := fun e => X e 0 * E.Q l s (fun u => X e u.succ)
  let D := (n : ℝ)^(2 * NT.countExponent l)
  let c := (-T.η * (n : ℝ)^(logitPower p l)) / D
  have hp : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hexp : logitPower p l + (p.d l - p.a l) - 2 * NT.countExponent l =
      -(p.a l + p.c l) := by
    by_cases ho : l = Fin.last (H+1)
    · subst l
      have hlast : (Fin.last (H+1)).val ≠ 0 := Nat.succ_ne_zero H
      simp [logitPower, NT.countExponent, AbcdParam.radius, hg.2, hlast] <;> ring
    · have hd : p.d l = p.a l + p.outInit := by
        obtain ⟨i, rfl⟩ := Fin.eq_castSucc_of_ne_last ho
        exact hg.1 i
      by_cases h₀ : l.val = 0 <;>
        simp [logitPower, NT.countExponent, AbcdParam.radius, ho, h₀, hd] <;> ring
  have hscale : (n : ℝ)^(-(p.a l + p.c l)) =
      ((n : ℝ)^(logitPower p l) * (n : ℝ)^(p.d l - p.a l)) / D := by
    dsimp only [D]
    rw [← Real.rpow_add hp, ← Real.rpow_sub hp, hexp]
  have path : E.secantPath p T s a l z = layerLogit E.φ E.data (W s) (W (s+1)) l a := by
    funext u
    dsimp only [secantPath, layerLogit]
    apply congrArg (fun A : Weights H d n => logits E.φ E.data A a)
    funext e
    change (1-u) * updatePrefix (W s) (W (s+1)) l.val e +
      u * updatePrefix (W s) (W (s+1)) (l.val+1) e =
      updatePrefix (W s) (W (s+1)) l.val e + u *
        (updatePrefix (W s) (W (s+1)) (l.val+1) e - updatePrefix (W s) (W (s+1)) l.val e)
    ring
  have he (e : Edge H d n) (hl : e.layer = l) :
      J e * (W (s+1) e - W s e) = c * f e := by
    let past := history p E.φ E.data (E.routine T) 0 (plain H d) z s
    have hstep : W (s+1) e - W s e = -(T.η * (n : ℝ)^(-(p.a e.layer + p.c e.layer)) *
        rawUpdate p E.φ E.data (E.routine T) s past e) := by
      change (history p E.φ E.data (E.routine T) 0 (plain H d) z (s+1) (Fin.last (s+1))) e -
        past (Fin.last s) e = _
      simp only [history, Fin.snoc_last, sub_zero, one_mul, plain, div_one, past, routine]
      ring
    rw [hstep]
    change J e * -(T.η * _ * E.Q e.layer s (fun u =>
      optimizerInput p E.φ E.data (E.routine T) u.val (past u) e)) =
      c * (((n : ℝ)^(p.d e.layer - p.a e.layer) * J e) *
        E.Q l s (fun u => optimizerInput p E.φ E.data (E.routine T) u.val (past u) e))
    rw [hl, hscale]
    dsimp only [c]
    ring
  rw [path, layerLogit_deriv E.φ E.activation.diff]
  change layerSum (fun e => J e * (W (s+1) e - W s e)) l =
    (-T.η * (n : ℝ)^(logitPower p l)) * (layerSum f l / D)
  calc
    _ = layerSum (fun e => c * f e) l := layerSum_eq_on l he
    _ = c * layerSum f l := by
      unfold layerSum
      split_ifs <;> simp only [Finset.mul_sum]
    _ = _ := by
      dsimp only [c]
      ring

/-- Young's inequality uses only a squared error moment for a pseudo-Lipschitz test. -/
theorem slope_test_energy {j : ℕ} (F : Rows j → ℝ) (hF : Blocks.PLx F) (h₀ : F 0 = 0) :
    ∃ (L : ℝ) (m : ℕ), 0 ≤ L ∧ ∀ (x y : Rows j) (b : ℝ), 0 ≤ b →
      let G := (1 + ‖x‖ + ‖y‖)^m + (b * ‖x-y‖)^2
      |F x| ≤ L * G ∧ b * |F x - F y| ≤ L * G := by
  obtain ⟨L,q,h⟩ := hF
  have hpl : Limits.PLn F L q := h
  refine ⟨|L|, (q+1)*2, abs_nonneg _, ?_⟩
  intro x y b hb
  let A := 1 + ‖x‖ + ‖y‖
  let u := A^(q+1)
  let v := b * ‖x-y‖
  have hA : 1 ≤ A := by
    dsimp [A]
    linarith [norm_nonneg x, norm_nonneg y]
  have hu : 1 ≤ u := one_le_pow₀ hA
  have hq : A^q ≤ u := pow_le_pow_right₀ hA (Nat.le_succ q)
  have hv : 0 ≤ v := mul_nonneg hb (norm_nonneg _)
  change |F x| ≤ |L| * (A^((q+1)*2) + v^2) ∧
    b * |F x - F y| ≤ |L| * (A^((q+1)*2) + v^2)
  rw [pow_mul]
  change |F x| ≤ |L| * (u^2 + v^2) ∧ b * |F x - F y| ≤ |L| * (u^2 + v^2)
  constructor
  · have hsize : (1 + ‖x‖)^(q+1) ≤ u :=
      pow_le_pow_left₀ (by positivity) (le_add_of_nonneg_right (norm_nonneg y)) _
    calc
      |F x| ≤ |L| * (1 + ‖x‖)^(q+1) := by
        simpa only [h₀, abs_zero, zero_add] using hpl.growth x
      _ ≤ |L| * u := mul_le_mul_of_nonneg_left hsize (abs_nonneg _)
      _ ≤ _ := mul_le_mul_of_nonneg_left
        (by nlinarith only [sq_nonneg v, mul_nonneg (zero_le_one.trans hu) (sub_nonneg.mpr hu)])
        (abs_nonneg _)
  · calc
      b * |F x - F y| ≤ b * (|L| * A^q * ‖x-y‖) := mul_le_mul_of_nonneg_left (hpl.abs x y) hb
      _ = |L| * (A^q * v) := by
        dsimp only [v]
        ring
      _ ≤ |L| * (u*v) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hq hv) (abs_nonneg _)
      _ ≤ _ := mul_le_mul_of_nonneg_left
        (by nlinarith only [sq_nonneg (u-v), sq_nonneg u, sq_nonneg v]) (abs_nonneg _)

/-- A positive edge average preserves a two-sided bound. -/
theorem abs_edgeAverage_le {n : ℕ} (l : Layer H) {f g : Weights H d n}
    (h : ∀ e, |f e| ≤ g e) : |edgeAverage l f| ≤ edgeAverage l g := by
  apply abs_le.mpr
  constructor
  · rw [← map_neg]
    exact edgeAverage_mono l fun e => (abs_le.mp (h e)).1
  · exact edgeAverage_mono l fun e => (abs_le.mp (h e)).2

end Experiment
end TensorEngine.TP4bLimits
