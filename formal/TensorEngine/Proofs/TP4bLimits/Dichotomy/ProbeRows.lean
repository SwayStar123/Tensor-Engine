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

/-- Take the width limit at fixed rate before extracting a large-rate coefficient. -/
def ProbeMoment (X : ℝ → Observable H d) (s c : ℝ) : Prop :=
  ∃ m : ℝ → ℝ, (∀ η, 0 < η → Vanishes (fun n z => X η n z - m η)) ∧
    Tendsto (fun η => m η / η ^ s) atTop (𝓝 c)

/-- Each subsequent activation acts on the power inherited from an active hidden layer. -/
def probePower (δ : ℝ) (l : Fin (H+1)) : ℝ :=
  ∑ j : Fin (H+1), if j ≤ l ∧ p.radius j.castSucc = 0 then δ ^ (l.val + 1 - j.val) else 0

/-- The masked column is tested against its initial activation or its initial upstream derivative. -/
def probeLayerPair (a : Fin B) (l : Fin (H+1)) (back : Bool) (g : ℝ → ℝ) (η : ℝ) :
    Observable H d := fun n z =>
  let W := initial p z
  let y := E.feature true l (E.weights p (singleProbe a η) 1 z)
  let x := E.feature true l W
  let D := if l = Fin.last H then fun i => z.1 i (Fin.last d)
    else fun i => (n : ℝ) ^ p.outInit * upstream E.φ E.data W (H-l.val) a i
  (∑ i, if back then D i * (y i a - x i a) else g (x i a) * y i a) / n

/-- The two induction coefficients needed by the next square matrix. -/
def ProbeOverlap (δ : ℝ) (a : Fin B) (l : Fin (H+1)) : Prop :=
  ∀ back : Bool, ∃ c, 0 < c ∧ ProbeMoment (E.probeLayerPair p a l back id) (probePower p δ l) c

/-- The incoming pair law is empirical counting measure at the input and a ket law at square layers. -/
structure ProbeBar where
  μ : Measure (ℝ × ℝ)
  q : ℝ → ℝ
  sign : ∀ x, SignType.sign (q x) = SignType.sign x
  aligned : ∀ᵐ xy ∂μ, 0 ≤ xy.1 * xy.2
  pair_integrable : Integrable (fun xy => xy.1 * xy.2) μ
  pairing : 0 < ∫ xy, xy.1 * xy.2 ∂μ
  integrable : ∀ s : ℝ, Integrable (fun xy => q (s * xy.1) * xy.2) μ
  continuous : Continuous (fun s : ℝ => ∫ xy, q (s * xy.1) * xy.2 ∂μ)

def ProbeBar.eval (A : ProbeBar) (s : ℝ) : ℝ := ∫ xy, A.q (s * xy.1) * xy.2 ∂A.μ

/-- Aligned pairs of either sign contribute strictly on their overlap [lem:Qupdate_sign]. -/
private theorem ProbeBar.eval_sign (A : ProbeBar) (s : ℝ) :
    (0 < s → 0 < A.eval s) ∧ (s ≤ 0 → A.eval s ≤ 0) := by
  have hsign (xy : ℝ × ℝ) : SignType.sign (A.q (s * xy.1) * xy.2) =
      SignType.sign (s * (xy.1 * xy.2)) := by
    rw [sign_mul, A.sign, ← sign_mul, mul_assoc]
  constructor
  · intro hs
    have hge : ∀ᵐ xy ∂A.μ, 0 ≤ A.q (s * xy.1) * xy.2 := by
      filter_upwards [A.aligned] with xy hxy
      rw [← sign_nonneg_iff, hsign, sign_nonneg_iff]
      exact mul_nonneg hs.le hxy
    apply (integral_pos_iff_support_of_nonneg_ae hge (A.integrable s)).2
    have hm := (integral_pos_iff_support_of_nonneg_ae A.aligned A.pair_integrable).mp A.pairing
    refine hm.trans_le (measure_mono fun xy hxy => ?_)
    change A.q (s * xy.1) * xy.2 ≠ 0
    rw [← sign_ne_zero, hsign, sign_ne_zero]
    exact mul_ne_zero hs.ne' hxy
  · intro hs
    apply integral_nonpos_of_ae
    filter_upwards [A.aligned] with xy hxy
    change A.q (s * xy.1) * xy.2 ≤ 0
    rw [← sign_nonpos_iff, hsign, sign_nonpos_iff]
    exact mul_nonpos_of_nonpos_of_nonneg hs hxy

/-- An active layer applies its bar response; an inactive layer retains the transpose correction. -/
private inductive ProbeDrive where
  | active (bar : ProbeBar)
  | inactive (b c k : ℝ) (hk : 0 < k)

def ProbeDrive.eval (A : ProbeDrive) (h w d₀ : ℝ) : ℝ :=
  match A with
  | .active bar => bar.eval d₀
  | .inactive b c k _ => b * h + c * w + k * d₀

/-- The Gaussian coordinates are the initial forward row, an independent hat innovation and the upstream row. -/
structure ProbeRow where
  σ : ℝ
  τ : ℝ
  σpos : 0 < σ
  τpos : 0 < τ
  drive : ProbeDrive

def ProbeRow.pre (R : ProbeRow) (φ : ℝ → ℝ) (v : ℝ) (w : Rows 3) : ℝ :=
  R.drive.eval (R.σ * w 0) (w 1) (deriv φ (R.σ * w 0) * (v * |w 2|))

def ProbeRow.value (R : ProbeRow) (φ : ℝ → ℝ) (δ : ℝ) (post : Bool)
    (v : ℝ) (w : Rows 3) : ℝ :=
  let h := R.pre φ v w
  if post then (max h 0) ^ δ else h

/-- Homogeneity turns one uniform asymptote estimate into a global bounded activation error. -/
private theorem probe_activation_error (δ : ℝ) (hδ : ReluAsymptote E.φ δ) :
    ∃ C : ℝ, ∀ x : ℝ, |E.φ x - (max x 0) ^ δ| ≤ C := by
  obtain ⟨b, hb, h⟩ := hδ.2 1 one_pos
  let t := b / 2
  have ht : 0 < t := half_pos hb
  have hpow := Real.rpow_pos_of_pos ht δ
  refine ⟨1 / t ^ δ, fun x => (le_div_iff₀ hpow).2 ?_⟩
  have hmax : max (t*x) 0 = t * max x 0 := by
    rcases le_total 0 x with hx | hx
    · rw [max_eq_left hx, max_eq_left (mul_nonneg ht.le hx)]
    · rw [max_eq_right hx, max_eq_right (mul_nonpos_of_nonneg_of_nonpos ht.le hx), mul_zero]
  have he : t*x/t = x := by field_simp [ht.ne'] <;> ring
  have herr := h t ht (half_lt_self hb) (t*x)
  rw [he, hmax, Real.mul_rpow ht.le (le_max_right _ _), ← mul_sub, abs_mul, abs_of_pos hpow] at herr
  exact (mul_comm _ _).trans_le herr.le

/-- The uniform asymptote forces a strictly positive derivative somewhere on the positive half-line. -/
private theorem probe_deriv_pos (δ : ℝ) (hδ : ReluAsymptote E.φ δ) :
    ∃ h, 0 < h ∧ 0 < deriv E.φ h := by
  obtain ⟨C, hC⟩ := E.probe_activation_error δ hδ
  obtain ⟨x, hx, hx'⟩ := (((tendsto_rpow_atTop hδ.1).eventually_gt_atTop
    (C + E.φ 0)).and (eventually_gt_atTop (0 : ℝ))).exists
  have herr := (abs_le.mp (hC x)).1
  rw [max_eq_left hx'.le] at herr
  have hinc : E.φ 0 < E.φ x := by linarith
  obtain ⟨u, hu, hd⟩ := exists_deriv_eq_slope E.φ hx' E.activation.diff.continuous.continuousOn
    E.activation.diff.differentiableOn
  refine ⟨u, hu.1, ?_⟩
  rw [hd, sub_zero]
  exact div_pos (sub_pos.mpr hinc) hx'

/-- Fold the upstream normal at zero, keeping the two forward hat coordinates fixed. -/
theorem probe_row_separates (R : ProbeRow) (δ : ℝ) (hδ : ReluAsymptote E.φ δ) :
    (∀ w, R.value E.φ δ true (-1) w ≤ R.value E.φ δ true 1 w) ∧
    ∃ w : Rows 3, 0 < R.σ * w 0 ∧ 0 < |w 2| ∧
      0 < R.pre E.φ 1 w ∧ R.pre E.φ (-1) w ≤ 0 := by
  obtain ⟨h, hh, hd⟩ := E.probe_deriv_pos δ hδ
  have hscale : R.σ * (h / R.σ) = h := by field_simp [R.σpos.ne'] <;> ring
  constructor
  · intro w
    apply Real.rpow_le_rpow (le_max_right _ _) _ hδ.1.le
    have hg := (E.activation.nonneg (R.σ * w 0)).2
    cases hA : R.drive with
    | active bar =>
      have hn : R.pre E.φ (-1) w ≤ 0 := by
        simp only [ProbeRow.pre, hA, ProbeDrive.eval, neg_one_mul]
        exact (bar.eval_sign _).2 (mul_nonpos_of_nonneg_of_nonpos hg (neg_nonpos.mpr (abs_nonneg _)))
      rw [max_eq_right hn]
      exact le_max_right _ _
    | inactive b c k hk =>
      apply max_le_max_right
      simp only [ProbeRow.pre, hA, ProbeDrive.eval, neg_one_mul, one_mul]
      have hle := mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left (neg_le_self (abs_nonneg (w 2))) hg) hk.le
      linarith
  · cases hA : R.drive with
    | active bar =>
      let w : Rows 3 := ![h / R.σ, 0, 1]
      have he (v : ℝ) : R.pre E.φ v w = bar.eval (deriv E.φ h * v) := by
        change R.drive.eval (R.σ * (h / R.σ)) 0 (deriv E.φ (R.σ * (h / R.σ)) * (v * |(1:ℝ)|)) = _
        simp only [hscale, hA, ProbeDrive.eval, abs_one, mul_one]
      have hw₀ : 0 < R.σ * w 0 := hscale.symm ▸ hh
      have hw₂ : 0 < |w 2| := abs_pos.mpr (show (1 : ℝ) ≠ 0 from one_ne_zero)
      refine ⟨w, hw₀, hw₂, ?_, ?_⟩
      · rw [he, mul_one]
        exact (bar.eval_sign _).1 hd
      · rw [he, mul_neg_one]
        exact (bar.eval_sign _).2 (neg_nonpos.mpr hd.le)
    | inactive b c k hk =>
      let v := (|b*h| + 1) / (k * deriv E.φ h)
      have hkd := mul_pos hk hd
      have hv : 0 < v := div_pos (by positivity) hkd
      have heq : k * deriv E.φ h * v = |b*h| + 1 := by
        dsimp [v]
        field_simp [hk.ne', hd.ne'] <;> ring
      let w : Rows 3 := ![h / R.σ, 0, v]
      have he (s : ℝ) : R.pre E.φ s w = b*h + k * (deriv E.φ h * (s*v)) := by
        change R.drive.eval (R.σ * (h / R.σ)) 0 (deriv E.φ (R.σ * (h / R.σ)) * (s * |v|)) = _
        simp only [hscale, hA, ProbeDrive.eval, abs_of_pos hv, mul_zero, add_zero]
      refine ⟨w, hscale.symm ▸ hh, (abs_pos.mpr hv.ne'), ?_, ?_⟩
      · rw [he, one_mul, ← mul_assoc, heq]
        linarith [neg_abs_le (b*h)]
      · rw [he, neg_one_mul, mul_neg, mul_neg, ← mul_assoc, heq]
        linarith [le_abs_self (b*h)]

/-- Each half of the folded row is continuous even for a singular forward hat covariance. -/
theorem probe_value_continuous (R : ProbeRow) {δ : ℝ} (hδ : 0 < δ) (post : Bool) (v : ℝ) :
    Continuous (R.value E.φ δ post v) := by
  obtain ⟨_, _, hpl⟩ := E.activation.derivative
  have hd : Continuous (deriv E.φ) :=
    hpl.continuous.comp (show Continuous (fun x : ℝ => fun _ : Fin 1 => x) by fun_prop)
  have hpre : Continuous (R.pre E.φ v) := by
    cases hA : R.drive with
    | active bar =>
      change Continuous fun w : Rows 3 => R.drive.eval (R.σ * w 0) (w 1) (deriv E.φ (R.σ * w 0) * (v * |w 2|))
      simp only [hA, ProbeDrive.eval]
      exact bar.continuous.comp (by fun_prop)
    | inactive b c k hk =>
      change Continuous fun w : Rows 3 => R.drive.eval (R.σ * w 0) (w 1) (deriv E.φ (R.σ * w 0) * (v * |w 2|))
      simp only [hA, ProbeDrive.eval]
      fun_prop
  cases post
  · exact hpre
  · change Continuous (fun w => (max (R.pre E.φ v w) 0) ^ δ)
    fun_prop (disch := positivity)

/-- Folded moments distinguish the sign-changing upstream probe from the two nonnegative forward halves. -/
def ProbeRow.pairTest (R : ProbeRow) (φ : ℝ → ℝ) (δ : ℝ) (back : Bool)
    (g : ℝ → ℝ) (w : Rows 3) : ℝ :=
  let y := R.value φ δ true 1 w
  let y' := R.value φ δ true (-1) w
  if back then R.τ * |w 2| * (y - y') / 2 else g (φ (R.σ * w 0)) * (y + y') / 2

def ProbeRow.squareTest (R : ProbeRow) (φ : ℝ → ℝ) (δ : ℝ) (post : Bool) (w : Rows 3) : ℝ :=
  (R.value φ δ post 1 w ^ 2 + R.value φ δ post (-1) w ^ 2) / 2

/-- A single sign of the upstream normal, coupled across learning rates on a fixed Gaussian space. -/
structure ProbeKetPath where
  row : ℝ → Rows 3 → Rows 4
  limit : Rows 3 → Rows 4
  measurable : ∀ η, 1 ≤ η → Measurable (row η)
  measurableLimit : Measurable limit
  tends : ∀ w, Tendsto (fun η => row η w) atTop (𝓝 (limit w))
  growth : ∃ C : ℝ, ∃ q : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ w, ‖row η w‖ ≤ C * (1 + ‖w‖)^q

/-- One Gaussian polynomial dominates a PL observable simultaneously along the large-rate path. -/
theorem ProbeKetPath.test_limit (A : ProbeKetPath) {F : Rows 4 → ℝ} (hF : Blocks.PLx F) :
    Integrable (fun w => F (A.limit w)) (Programs.stdPi 3) ∧
      Tendsto (fun η => ∫ w, F (A.row η w) ∂Programs.stdPi 3)
        atTop (𝓝 (∫ w, F (A.limit w) ∂Programs.stdPi 3)) := by
  obtain ⟨L,r,hpl⟩ := hF
  have h : Limits.PLn F L r := hpl
  obtain ⟨C,q,hC,hbd⟩ := A.growth
  let K := (|F 0| + |L|) * (1 + C) ^ (r+1)
  let D := fun w : Rows 3 => K * (1 + ‖w‖) ^ (q * (r+1))
  have hi : Integrable D (Programs.stdPi 3) :=
    (Programs.integrable_one_add_norm_pow_stdPi 3 (q * (r+1))).const_mul K
  have dom (w : Rows 3) (x : Rows 4) (hx : ‖x‖ ≤ C * (1 + ‖w‖)^q) : ‖F x‖ ≤ D w := by
    have hu : 1 ≤ (1 + ‖w‖)^q := one_le_pow₀ (by linarith [norm_nonneg w])
    have hb : 1 + ‖x‖ ≤ (1+C) * (1 + ‖w‖)^q := by linarith
    calc ‖F x‖ ≤ (|F 0| + |L|) * (1 + ‖x‖) ^ (r+1) := h.growth x
      _ ≤ (|F 0| + |L|) * ((1+C) * (1 + ‖w‖)^q) ^ (r+1) :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb _) (by positivity)
      _ = D w := by simp only [D, K, mul_pow, pow_mul, mul_assoc]
  have hlim (w : Rows 3) : ‖A.limit w‖ ≤ C * (1 + ‖w‖)^q :=
    le_of_tendsto (A.tends w).norm ((eventually_ge_atTop (1 : ℝ)).mono fun η hη => hbd η hη w)
  refine ⟨hi.mono' (h.continuous.measurable.comp A.measurableLimit).aestronglyMeasurable
    (ae_of_all _ fun w => dom w _ (hlim w)), ?_⟩
  apply tendsto_integral_filter_of_dominated_convergence D
  · exact (eventually_ge_atTop (1 : ℝ)).mono fun η hη =>
      (h.continuous.measurable.comp (A.measurable η hη)).aestronglyMeasurable
  · exact (eventually_ge_atTop (1 : ℝ)).mono fun η hη => ae_of_all _ fun w => dom w _ (hbd η hη w)
  · exact hi
  · exact ae_of_all _ fun w => (h.continuous.tendsto _).comp (A.tends w)

def probeColumnPower (δ : ℝ) (l : Fin (H+1)) (post : Bool) : ℝ :=
  if post then probePower p δ l else probePower p δ l / δ

def probeColumnSample (a b : Fin B) (l : Fin (H+1)) (post : Bool) (η e : ℝ)
    {n : ℕ} (z : Draw H d n) (i : Fin n) : Rows 4 :=
  let W := initial p z
  let x := E.feature true l W i a
  let D := if l = Fin.last H then z.1 i (Fin.last d)
    else (n : ℝ)^p.outInit * upstream E.φ E.data W (H-l.val) a i
  let y := E.feature post l (E.weights p (singleProbe a η) 1 z) i b
  ![x, D, y / η^e, (y-x) / η^e]

structure ProbeColumnKets (a b : Fin B) (l : Fin (H+1)) (post : Bool) (e : ℝ) where
  half : Bool → ProbeKetPath
  width : ∀ η, 0 < η → ∀ F : Rows 4 → ℝ, Blocks.PLx F →
    Vanishes (fun n z => (∑ i, F (E.probeColumnSample p a b l post η e z i)) / n -
      ((∫ w, F ((half true).row η w) ∂Programs.stdPi 3) +
       (∫ w, F ((half false).row η w) ∂Programs.stdPi 3)) / 2)

def ProbeRow.signedLimit (R : ProbeRow) (φ : ℝ → ℝ) (δ : ℝ) (post v : Bool)
    (w : Rows 3) : Rows 4 :=
  let sign : ℝ := if v then 1 else -1
  let y := R.value φ δ post sign w
  ![φ (R.σ * w 0), R.τ * (sign * |w 2|), y, y]

/-- The two limits in the ReLU asymptote also apply along a varying preactivation. -/
private theorem probe_scaled_activation {δ q : ℝ} (hδ : ReluAsymptote E.φ δ) (hq : 0 < q)
    {h : ℝ → ℝ} {u : ℝ} (hh : Tendsto (fun η => h η / η^(q/δ)) atTop (𝓝 u)) :
    Tendsto (fun η => E.φ (h η) / η^q) atTop (𝓝 ((max u 0)^δ)) := by
  obtain ⟨C,hC⟩ := E.probe_activation_error δ hδ
  have he (η : ℝ) (hη : 0 < η) : (max (h η / η^(q/δ)) 0)^δ = (max (h η) 0)^δ / η^q := by
    have hp := Real.rpow_pos_of_pos hη (q/δ)
    have hm : max (h η / η^(q/δ)) 0 = max (h η) 0 / η^(q/δ) := by
      rcases le_total 0 (h η) with hn | hn
      · rw [max_eq_left (div_nonneg hn hp.le), max_eq_left hn]
      · rw [max_eq_right (div_nonpos_of_nonpos_of_nonneg hn hp.le), max_eq_right hn, zero_div]
    rw [hm, Real.div_rpow (le_max_right _ _) hp.le, ← Real.rpow_mul hη.le, div_mul_cancel₀ _ hδ.1.ne']
  have hdiff : Tendsto (fun η => E.φ (h η) / η^q - (max (h η / η^(q/δ)) 0)^δ)
      atTop (𝓝 0) := by
    apply tendsto_zero_iff_norm_tendsto_zero.mpr
    refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_
      (tendsto_const_nhds.div_atTop (tendsto_rpow_atTop hq) :
        Tendsto (fun η : ℝ => C / η^q) atTop (𝓝 0))
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    rw [Real.norm_eq_abs, he η hη, ← sub_div, abs_div, abs_of_pos (Real.rpow_pos_of_pos hη q)]
    exact div_le_div_of_nonneg_right (hC _) (Real.rpow_nonneg hη.le _)
  have hc : Continuous (fun x : ℝ => (max x 0)^δ) := by
    have := hδ.1
    fun_prop (disch := positivity)
  have hpow : Tendsto (fun η => (max (h η / η^(q/δ)) 0)^δ) atTop (𝓝 ((max u 0)^δ)) :=
    (hc.tendsto u).comp hh
  simpa only [sub_add_cancel, zero_add] using hdiff.add hpow

/-- The selected column sees the initial Gaussian pair and the same preactivation in both readings. -/
def ProbeRow.realizes (R : ProbeRow) (φ : ℝ → ℝ) (δ q : ℝ) (post : Bool)
    (T : Bool → ProbeKetPath) : Prop := ∀ (v : Bool) (w : Rows 3),
  let sign : ℝ := if v then 1 else -1
  let x := φ (R.σ * w 0)
  let e := if post then q else q/δ
  ∃ h : ℝ → ℝ, Tendsto (fun η => h η / η^(q/δ)) atTop (𝓝 (R.pre φ sign w)) ∧
    ∀ᶠ η : ℝ in atTop,
      let y := if post then φ (h η) else h η
      (T v).row η w = ![x, R.τ * (sign * |w 2|), y / η^e, (y-x) / η^e]

/-- Positive rate power erases the initial column from the centered coordinate. -/
theorem probe_selected_limit (R : ProbeRow) {δ q : ℝ} (hδ : ReluAsymptote E.φ δ)
    (hq : 0 < q) (post : Bool) (T : Bool → ProbeKetPath) (hT : R.realizes E.φ δ q post T) :
    ∀ v w, (T v).limit w = R.signedLimit E.φ δ post v w := by
  intro v w
  let sign : ℝ := if v then 1 else -1
  let x := E.φ (R.σ * w 0)
  let e := if post then q else q/δ
  obtain ⟨h,hh,he⟩ := hT v w
  let y := fun η => if post then E.φ (h η) else h η
  have hy : Tendsto (fun η => y η / η^e) atTop (𝓝 (R.value E.φ δ post sign w)) := by
    cases post
    · exact hh
    · exact E.probe_scaled_activation hδ hq hh
  have hpos : 0 < e := by cases post <;> simp [e, hq, div_pos hq hδ.1]
  have hx : Tendsto (fun η : ℝ => x / η^e) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (tendsto_rpow_atTop hpos)
  have hd : Tendsto (fun η => (y η-x) / η^e) atTop (𝓝 (R.value E.φ δ post sign w)) := by
    simpa only [sub_div, sub_zero] using hy.sub hx
  have hvec : Tendsto (fun η => ![x, R.τ * (sign * |w 2|), y η / η^e, (y η-x) / η^e])
      atTop (𝓝 (R.signedLimit E.φ δ post v w)) := by
    apply tendsto_pi_nhds.2
    intro j
    fin_cases j
    · exact tendsto_const_nhds
    · exact tendsto_const_nhds
    · exact hy
    · exact hd
  exact tendsto_nhds_unique ((T v).tends w) (hvec.congr' (he.mono fun _ hv => hv.symm))

/-- At the input the bar integrates against the counting measure on signed data coordinates. -/
theorem probe_input_bar (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) {τ : ℝ} (hτ : 0 < τ) :
    ∃ A : ProbeBar, (∀ x, A.q x = -E.Q 0 0 (fun _ => -(τ*x))) ∧
      ∀ s, A.eval s = ∑ j, A.q (s * E.data a j) * E.data a j := by
  classical
  let q (x : ℝ) := -E.Q 0 0 (fun _ => -(τ*x))
  let atom (j : Fin d) := (E.data a j, E.data a j)
  let μ := ∑ j : Fin d, Measure.dirac (atom j)
  have hint (f : ℝ × ℝ → ℝ) : Integrable f μ :=
    integrable_finsetSum_measure.mpr fun _ _ => integrable_dirac (by simp)
  have heval (f : ℝ × ℝ → ℝ) : ∫ xy, f xy ∂μ = ∑ j, f (atom j) := by
    rw [show μ = ∑ j : Fin d, Measure.dirac (atom j) from rfl,
      integral_finsetSum_measure (f := f) (μ := fun j => Measure.dirac (atom j))
        (fun _ _ => integrable_dirac (by simp))]
    simp
  obtain ⟨_,_,hpl⟩ := E.optimizer.regular 0 0
  have hq : Continuous q :=
    (hpl.continuous.comp (show Continuous (fun x : ℝ => fun _ : Fin 1 => -(τ*x)) by fun_prop)).neg
  have hs (x : ℝ) : SignType.sign (q x) = SignType.sign x := by
    have h := E.optimizer.first 0 (-(τ*x))
    rcases lt_trichotomy x 0 with hx | rfl | hx
    · have hp := sign_eq_one_iff.mp (h.trans (sign_pos (neg_pos.mpr
        (mul_neg_of_pos_of_neg hτ hx))))
      exact (sign_neg (neg_neg_of_pos hp)).trans (sign_neg hx).symm
    · have hz : E.Q 0 0 (fun _ => (0 : ℝ)) = 0 := by
        apply sign_eq_zero_iff.mp
        simpa using h
      simp [q, hz]
    · have hn := sign_eq_neg_one_iff.mp (h.trans (sign_neg (neg_neg_of_pos (mul_pos hτ hx))))
      exact (sign_pos (neg_pos.mpr hn)).trans (sign_pos hx).symm
  refine ⟨{ μ := μ
            q := q
            sign := hs
            aligned := ?_
            pair_integrable := hint _
            pairing := ?_
            integrable := fun _ => hint _
            continuous := ?_ }, fun _ => rfl,
    fun s => heval (fun xy => q (s*xy.1)*xy.2)⟩
  · apply ae_finsetSum_measure_iff.mpr
    intro j _
    simpa [ae_dirac_eq, atom] using mul_self_nonneg (E.data a j)
  · rw [heval]
    obtain ⟨j,hj⟩ := ha
    exact (mul_self_pos.mpr hj).trans_le (Finset.single_le_sum
      (f := fun i => E.data a i * E.data a i) (fun i _ => mul_self_nonneg _) (Finset.mem_univ j))
  · simp_rw [heval]
    exact continuous_finsetSum _ fun j _ =>
      (hq.comp (continuous_id.mul_const (E.data a j))).mul_const (E.data a j)

/-- Change a normalized preactivation row into the corresponding normalized activation row. -/
private def probePostMap (φ : ℝ → ℝ) (δ q η : ℝ) (u : Rows 4) : Rows 4 :=
  let y := φ (η^(q/δ) * u 2) / η^q
  ![u 0, u 1, y, y - u 0 / η^q]

/-- A bounded activation error gives a polynomial envelope uniform in the rate. -/
private theorem probePostMap_growth {δ q : ℝ} (hδ : ReluAsymptote E.φ δ) (hq : 0 < q) :
    ∃ C : ℝ, ∃ k : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ u : Rows 4,
      ‖probePostMap E.φ δ q η u‖ ≤ C*(1+‖u‖)^k := by
  obtain ⟨c,hc⟩ := E.probe_activation_error δ hδ
  obtain ⟨m,hm⟩ := exists_nat_ge δ
  refine ⟨|c|+3, m+1, by positivity, fun η hη u => ?_⟩
  have ht := Real.rpow_pos_of_pos (zero_lt_one.trans_le hη) (q/δ)
  have hs := Real.one_le_rpow hη hq.le
  let M := (1+‖u‖)^(m+1)
  have hbase : 1 ≤ 1+‖u‖ := by linarith [norm_nonneg u]
  have hM : 1 ≤ M := one_le_pow₀ hbase
  have hn : ‖u‖ ≤ M := by
    calc ‖u‖ ≤ (1+‖u‖)^1 := by simp
         _ ≤ M := pow_le_pow_right₀ hbase (by omega)
  have hcoord (j : Fin 4) : |u j| ≤ M := (norm_le_pi_norm u j).trans hn
  have hpow : (max (u 2) 0)^δ ≤ M := by
    calc _ ≤ (1+‖u‖)^δ := Real.rpow_le_rpow (le_max_right _ _) (max_le
            ((le_abs_self _).trans ((norm_le_pi_norm u 2).trans (by linarith))) (by positivity)) hδ.1.le
         _ ≤ (1+‖u‖)^((m+1 : ℕ) : ℝ) := Real.rpow_le_rpow_of_exponent_le hbase (by push_cast; linarith)
         _ = M := Real.rpow_natCast _ _
  have hmax : max (η^(q/δ) * u 2) 0 = η^(q/δ) * max (u 2) 0 := by
    rcases le_total 0 (u 2) with h | h
    · rw [max_eq_left h, max_eq_left (mul_nonneg ht.le h)]
    · rw [max_eq_right h, max_eq_right (mul_nonpos_of_nonneg_of_nonpos ht.le h), mul_zero]
  have he := (abs_le.mp (hc (η^(q/δ) * u 2))).2
  rw [hmax, Real.mul_rpow ht.le (le_max_right _ _), ← Real.rpow_mul (zero_le_one.trans hη),
    div_mul_cancel₀ _ hδ.1.ne'] at he
  let y := E.φ (η^(q/δ)*u 2) / η^q
  have hy : |y| ≤ |c| + M := by
    rw [abs_of_nonneg (div_nonneg (E.activation.nonneg _).1 (zero_le_one.trans hs))]
    apply (div_le_iff₀ (zero_lt_one.trans_le hs)).2
    nlinarith only [he, le_abs_self c, mul_le_mul_of_nonneg_left hpow (zero_le_one.trans hs),
      mul_le_mul_of_nonneg_left hs (abs_nonneg c)]
  have hx : |u 0 / η^q| ≤ M := by
    rw [abs_div, abs_of_pos (zero_lt_one.trans_le hs)]
    exact (div_le_self (abs_nonneg _) hs).trans (hcoord 0)
  have hb : |c| + M + M ≤ (|c|+3)*M := by
    nlinarith only [mul_le_mul_of_nonneg_left hM (abs_nonneg c), hM]
  change ‖probePostMap E.φ δ q η u‖ ≤ (|c|+3)*M
  apply (pi_norm_le_iff_of_nonneg (by positivity)).2
  intro j
  fin_cases j
  · exact (hcoord 0).trans (by linarith [abs_nonneg c])
  · exact (hcoord 1).trans (by linarith [abs_nonneg c])
  · exact hy.trans (by linarith)
  · exact (by simpa only [sub_eq_add_neg, abs_neg] using
        abs_add_le y (-(u 0 / η^q)) : |y - u 0 / η^q| ≤ |y| + |u 0 / η^q|).trans
      ((add_le_add hy hx).trans hb)

/-- Applying the activation to a folded path preserves its pointwise limit and common envelope. -/
private theorem probe_post_path {δ q : ℝ} (hδ : ReluAsymptote E.φ δ) (hq : 0 < q)
    (T : ProbeKetPath) : ∃ U : ProbeKetPath,
      ∀ η w, U.row η w = probePostMap E.φ δ q η (T.row η w) := by
  let y (u : Rows 4) := (max (u 2) 0)^δ
  let lim (u : Rows 4) : Rows 4 := ![u 0, u 1, y u, y u]
  have hlim : Continuous lim := by
    apply continuous_pi
    intro j
    fin_cases j <;> dsimp [lim, y] <;> fun_prop (disch := first | exact hδ.1.le | exact hδ.1)
  have hmap (η : ℝ) : Continuous (probePostMap E.φ δ q η) := by
    have hφ := E.activation.diff.continuous
    apply continuous_pi
    intro j
    fin_cases j <;> dsimp [probePostMap] <;> fun_prop
  refine ⟨{ row := fun η w => probePostMap E.φ δ q η (T.row η w),
            limit := fun w => lim (T.limit w),
            measurable := fun η hη => (hmap η).measurable.comp (T.measurable η hη),
            measurableLimit := hlim.measurable.comp T.measurableLimit,
            tends := ?_, growth := ?_ }, fun _ _ => rfl⟩
  · intro w
    have hi := tendsto_pi_nhds.mp (T.tends w)
    let h (η : ℝ) := η^(q/δ) * T.row η w 2
    have hh : Tendsto (fun η => h η / η^(q/δ)) atTop (𝓝 (T.limit w 2)) := by
      refine (hi 2).congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
      dsimp [h]
      field_simp [(Real.rpow_pos_of_pos hη (q/δ)).ne']
    have hy := E.probe_scaled_activation hδ hq hh
    have hx := (hi 0).div_atTop (tendsto_rpow_atTop hq)
    apply tendsto_pi_nhds.2
    intro j
    fin_cases j
    · exact hi 0
    · exact hi 1
    · exact hy
    · change Tendsto (fun x => E.φ (h x) / x^q - T.row x w 0 / x^q) atTop
        (𝓝 ((max (T.limit w 2) 0)^δ))
      simpa only [sub_zero] using hy.sub hx
  · obtain ⟨C,k,hC,hT⟩ := T.growth
    obtain ⟨D,m,hD,hU⟩ := E.probePostMap_growth hδ hq
    refine ⟨D*(1+C)^m,k*m, by positivity, fun η hη w => ?_⟩
    have h1 : 1 ≤ (1+‖w‖)^k := one_le_pow₀ (by linarith [norm_nonneg w])
    have hbd : 1+‖T.row η w‖ ≤ (1+C)*(1+‖w‖)^k := by
      linarith [hT η hη w]
    calc
      _ ≤ D*(1+‖T.row η w‖)^m := hU η hη _
      _ ≤ D*((1+C)*(1+‖w‖)^k)^m :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbd m) hD
      _ = _ := by rw [mul_pow, pow_mul]; ring

/-- The finite column, the centered coordinate and both folded halves commute with activation. -/
theorem probe_post_kets {δ q : ℝ} (hδ : ReluAsymptote E.φ δ) (hq : 0 < q)
    {a b : Fin B} {l : Fin (H+1)} (R : ProbeRow)
    (T : E.ProbeColumnKets p a b l false (q/δ)) :
    ∃ U : E.ProbeColumnKets p a b l true q,
      R.realizes E.φ δ q false T.half → R.realizes E.φ δ q true U.half := by
  choose half hhalf using fun v => E.probe_post_path hδ hq (T.half v)
  have recover (η : ℝ) (hη : 0 < η) (x : ℝ) : η^(q/δ) * (x / η^(q/δ)) = x := by
    field_simp [(Real.rpow_pos_of_pos hη (q/δ)).ne']
  refine ⟨⟨half, ?_⟩, ?_⟩
  · intro η hη F hF
    have hy : Blocks.PLx (fun u : Rows 4 => E.φ (η^(q/δ)*u 2) / η^q) := by
      simpa only [div_eq_mul_inv] using (Blocks.PLx.comp_pl E.activation.pl
        (fun _ : Fin 1 => Blocks.PLx.const_mul (η^(q/δ)) (Blocks.PLx.coord (2 : Fin 4)))).mul_const (η^q)⁻¹
    have hPL : Blocks.PLx (fun u => F (probePostMap E.φ δ q η u)) := by
      apply Blocks.PLx.comp_pl hF (s := fun j u => probePostMap E.φ δ q η u j)
      intro j
      fin_cases j
      · exact Blocks.PLx.coord 0
      · exact Blocks.PLx.coord 1
      · exact hy
      · change Blocks.PLx fun u : Rows 4 => E.φ (η^(q/δ) * u 2) / η^q - u 0 / η^q
        simpa only [div_eq_mul_inv] using
          hy.sub ((Blocks.PLx.coord (0 : Fin 4)).mul_const (η^q)⁻¹)
    have hs (n : ℕ) (z : Draw H d n) (i : Fin n) :
        probePostMap E.φ δ q η (E.probeColumnSample p a b l false η (q/δ) z i) =
          E.probeColumnSample p a b l true η q z i := by
      funext j
      fin_cases j <;> simp [probeColumnSample, probePostMap, feature, recover η hη, sub_div]
    simpa only [hhalf, hs] using T.width η hη _ hPL
  · intro hT v w
    obtain ⟨h,hh,hrow⟩ := hT v w
    refine ⟨h, hh, ?_⟩
    filter_upwards [hrow, eventually_gt_atTop (0 : ℝ)] with η hrow hη
    rw [hhalf, hrow]
    simp [probePostMap, recover η hη, sub_div]

set_option maxHeartbeats 1200000 in
/-- Every fixed-rate test of the preactivation row has an exact finite primitive readout. -/
theorem probe_column_pre_readout (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a b : Fin B) (l : Fin (H+1)) (η e : ℝ) (F : Rows 4 → ℝ) (hF : Blocks.PLx F) :
    ∃ A : TrainingReadout H d B, ∀ n, 0 < n → ∀ z : Draw H d n,
      A.probeEval η n z = (∑ i, F (E.probeColumnSample p a b l false η e z i)) / n := by
  let nextLayer : Fin (H+1) := ⟨min (l.val+1) H, (min_le_right _ _).trans_lt (Nat.lt_succ_self H)⟩
  obtain ⟨A,hseed,hin,had,hx₀,hgain⟩ := E.probe_seed_inputs p hi hg a b l nextLayer
    (fun j _ => hb.1 j.castSucc)
  obtain ⟨C,hC,hbase⟩ := E.probe_base_reads p hi a b l A hin
  let Y : ProbeField H d := fun s _ z => preact E.φ E.data (E.weights p (singleProbe a s) 1 z) l.val b
  let base : ProbeField H d := fun s _ z => preact E.φ E.data (E.probeBefore p a l s z) l.val b
  let gain : ProbeField H d := fun s n _ _ => s*(n : ℝ)^(-p.radius l.castSucc)
  let seed : ProbeField H d := fun s _ z => E.probeSeed p a b s z l.val
  have hy : ProbeReads C Y := by
    have hr := probe_reads_map (A := C) (X := ![base,gain,seed]) (fun j => by
      fin_cases j
      · exact hbase
      · exact hC _ hgain
      · exact hC _ hseed)
      ((Blocks.PLx.coord (0 : Fin 3)).add ((Blocks.PLx.coord 1).mul (Blocks.PLx.coord 2)))
    apply hr.congr
    intro s n hn z i
    have h := E.probeSeed_spec p hg a b s hn z l (E.probeBefore p a l s z)
      (E.weights p (singleProbe a s) 1 z) (fun w hw => ⟨if_pos hw,rfl⟩)
      (fun w hw => ⟨if_neg (by simpa only [hw, Fin.val_castSucc] using lt_irrefl l.val),rfl⟩) i
    change preact E.φ E.data (E.probeBefore p a l s z) l.val b i +
      (s * (n : ℝ)^(-p.radius l.castSucc)) * E.probeSeed p a b s z l.val i = _
    dsimp only [Y]
    linarith only [h]
  let D : ProbeField H d := fun _ n z i => if l = Fin.last H then z.1 i (Fin.last d)
    else (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H-l.val) a i
  obtain ⟨U,hU,hD⟩ : ∃ U : TrainingReadout H d B, ProbeKeeps C U ∧ ProbeReads U D := by
    by_cases hl : l = Fin.last H
    · obtain ⟨U,hU,hnoise⟩ := probe_emit_reads C (probe_reads_const C 0) (.input (Fin.last d))
      exact ⟨U,hU,hnoise.congr (fun _ _ _ _ _ => by simp only [D, if_pos hl, probeLineValue])⟩
    · have hlH : l.val < H := (show l < Fin.last H from lt_of_le_of_ne (Fin.le_last l) hl)
      let m : Fin H := ⟨l.val,hlH⟩
      obtain ⟨U,hU,hm⟩ := probe_mat_reads p hi C m true (hC _ had)
      refine ⟨U,hU,hm.congr ?_⟩
      intro s n hn z i
      have hnext : nextLayer.val = l.val+1 := min_eq_left (Nat.succ_le_of_lt hlH)
      have hrev : H-l.val = (H-(l.val+1))+1 := by omega
      have hlt : H-(l.val+1) < H := by omega
      have hidx : (⟨H-1-(H-(l.val+1)), by omega⟩ : Fin H) = m := Fin.ext (by dsimp [m]; omega)
      simp only [D, if_neg hl, if_true, hnext, hrev, upstream, dif_pos hlt, Ops.linearT_apply,
        mul_one, Finset.mul_sum, hidx, show H-(H-(l.val+1)) = l.val+1 by omega]
      exact Finset.sum_congr rfl fun j _ => by simp only [sensitivity]; ring
  let test (w : Rows 3) := F ![w 0,w 1,w 2 / η^e,(w 2-w 0) / η^e]
  have htest : Blocks.PLx test := by
    apply Blocks.PLx.comp_pl hF (s := fun j (w : Rows 3) =>
      (![w 0,w 1,w 2 / η^e,(w 2-w 0) / η^e] : Rows 4) j)
    intro j
    fin_cases j
    · exact Blocks.PLx.coord 0
    · exact Blocks.PLx.coord 1
    · change Blocks.PLx fun w : Rows 3 => w 2 / η^e
      simpa only [div_eq_mul_inv] using (Blocks.PLx.coord (2 : Fin 3)).mul_const (η^e)⁻¹
    · change Blocks.PLx fun w : Rows 3 => (w 2 - w 0) / η^e
      simpa only [div_eq_mul_inv] using
        ((Blocks.PLx.coord (2 : Fin 3)).sub (Blocks.PLx.coord 0)).mul_const (η^e)⁻¹
  let x₀ : ProbeField H d := fun _ _ z i => E.φ (preact E.φ E.data (initial p z) l.val a i)
  have hx := probe_reads_map (A := U) (X := ![x₀,D,Y]) (fun j => by
    fin_cases j
    · exact hU _ (hC _ hx₀)
    · exact hD
    · exact hU _ hy) htest
  obtain ⟨R,_,hR⟩ := probe_emit U hx .register
  refine ⟨R,fun n hn z => ?_⟩
  change (∑ i, R.P.rows R.K (R.inputs η n 0) z i R.coord) / n = _
  apply congrArg (fun v : ℝ => v / n)
  apply Finset.sum_congr rfl
  intro i _
  exact (hR η n hn z i).trans rfl

/-- Project the transported feature increment onto the reused matrix's reverse operand. -/
def probeTransposeSlope (a : Fin B) (j : Fin H) (τ η : ℝ) : Observable H d := fun n z =>
  let W := initial p z
  let dx (b : Fin n) := E.feature true j.castSucc (E.weights p (singleProbe a η) 1 z) b a -
    E.feature true j.castSucc W b a
  let D (i : Fin n) := (n : ℝ)^p.outInit * sensitivity E.φ E.data W (j.val+1) a i
  τ * ((∑ i, D i * ∑ b, W (.middle j i b) * dx b) / n) / E.frozenBackEnergy p a (j.val+1) n z

/-- Matrix adjunction identifies the projected slope at finite width and in both successive limits. -/
theorem probe_transpose_moment (hi : p.InitStable) (a : Fin B) (j : Fin H) (τ : ℝ)
    {s c : ℝ} (hm : ProbeMoment (E.probeLayerPair p a j.castSucc true id) s c)
    (henergy : 0 < ∏ m ∈ Finset.Icc (j.val+1) H, E.slopeEnergy a m) :
    ProbeMoment (E.probeTransposeSlope p a j τ) s
      (τ*c / ∏ m ∈ Finset.Icc (j.val+1) H, E.slopeEnergy a m) := by
  let energy := ∏ m ∈ Finset.Icc (j.val+1) H, E.slopeEnergy a m
  have he (η : ℝ) (n : ℕ) (z : Draw H d n) :
      E.probeTransposeSlope p a j τ η n z =
        τ * E.probeLayerPair p a j.castSucc true id η n z / E.frozenBackEnergy p a (j.val+1) n z := by
    let W := initial p z
    have hj := j.isLt
    have hr : H-j.val = (H-(j.val+1))+1 := by omega
    have hu : H-(j.val+1) < H := by omega
    have hidx : (⟨H-1-(H-(j.val+1)), by omega⟩ : Fin H) = j := by
      apply Fin.ext
      change H-1-(H-(j.val+1)) = j.val
      omega
    have hback (b : Fin n) : upstream E.φ E.data W (H-j.val) a b =
        ∑ i, sensitivity E.φ E.data W (j.val+1) a i * W (.middle j i b) := by
      rw [hr, upstream, dif_pos hu, Ops.linearT_apply, mul_one]
      simp only [hidx, show H-(H-(j.val+1)) = j.val+1 by omega, sensitivity]
    have adj (v : Rows n) :
        (∑ i, ((n : ℝ)^p.outInit * sensitivity E.φ E.data W (j.val+1) a i) *
          ∑ b, W (.middle j i b) * v b) =
        ∑ b, ((n : ℝ)^p.outInit * upstream E.φ E.data W (H-j.val) a b) * v b := by
      simp only [hback, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun i _ => by ring
    simp only [probeTransposeSlope, probeLayerPair, Fin.castSucc_ne_last, if_false, if_true,
      Fin.val_castSucc]
    rw [adj]
  obtain ⟨m, hw, hc⟩ := hm
  refine ⟨fun η => τ*m η / energy, fun η hη => ?_, ?_⟩
  · filter_upwards [tends_of_vanishes_sub (hw η hη),
      E.initial_sensitivity_moment p hi a (j.val+1) j.isLt] with z hz hD
    change Tendsto (fun n => E.frozenBackEnergy p a (j.val+1) n (z n)) atTop (𝓝 energy) at hD
    have ht := ((hz.const_mul τ).div hD henergy.ne').sub_const (τ*m η / energy)
    simpa only [he, sub_self, Pi.div_apply] using ht
  · apply ((hc.const_mul τ).div_const energy).congr'
    exact Eventually.of_forall fun η => by ring

/-- Choose a sign for the upstream coordinate while holding the forward coordinates fixed. -/
def probeFold (v : Bool) (w : Rows 3) : Rows 3 :=
  let reflected := Programs.flipA {(2 : Fin 3)} w
  if 0 ≤ w 2 then (if v then w else reflected) else (if v then reflected else w)

/-- The last coordinate is the signed magnitude of the original upstream normal. -/
theorem probeFold_coords (v : Bool) (w : Rows 3) :
    probeFold v w = ![w 0, w 1, (if v then 1 else -1) * |w 2|] := by
  by_cases h : 0 ≤ w 2
  · cases v <;> funext j <;> fin_cases j <;> simp [probeFold, Programs.flipA, h, abs_of_nonneg h]
  · cases v <;> funext j <;> fin_cases j <;> simp [probeFold, Programs.flipA, h, abs_of_neg (lt_of_not_ge h)]

/-- Folding the upstream normal preserves the polynomial bound of an entire rate path. -/
def ProbeKetPath.fold (T : ProbeKetPath) (v : Bool) : ProbeKetPath := by
  have hs : MeasurableSet {w : Rows 3 | 0 ≤ w 2} :=
    measurableSet_le measurable_const (measurable_pi_apply _)
  have hr := (Programs.flipA_measurePreserving {(2 : Fin 3)}).measurable
  have hm : Measurable (probeFold v) := by
    cases v
    · exact hr.ite hs measurable_id
    · exact measurable_id.ite hs hr
  have hb (w : Rows 3) : ‖probeFold v w‖ ≤ ‖w‖ := by
    have h : ‖Programs.flipA {(2 : Fin 3)} w‖ ≤ ‖w‖ := by
      apply (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2
      intro j
      by_cases hj : j = 2 <;> simpa [Programs.flipA, hj] using norm_le_pi_norm w j
    cases v <;> by_cases hw : 0 ≤ w 2 <;> simp [probeFold, hw, h]
  refine { row := fun η w => T.row η (probeFold v w)
           limit := fun w => T.limit (probeFold v w)
           measurable := fun η hη => (T.measurable η hη).comp hm
           measurableLimit := T.measurableLimit.comp hm
           tends := fun w => T.tends (probeFold v w)
           growth := ?_ }
  obtain ⟨C,k,hC,hT⟩ := T.growth
  exact ⟨C,k,hC,fun η hη w => (hT η hη _).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (hb w)) k) hC)⟩

/-- Reflection expresses each integrable Gaussian test as the mean over its two folded halves. -/
theorem probe_fold_integral {f : Rows 3 → ℝ} (hf : Integrable f (Programs.stdPi 3)) :
    (∫ w, f w ∂Programs.stdPi 3) =
      ((∫ w, f (probeFold true w) ∂Programs.stdPi 3) +
       (∫ w, f (probeFold false w) ∂Programs.stdPi 3)) / 2 := by
  let r := Programs.flipA {(2 : Fin 3)}
  have hr : MeasurePreserving r (Programs.stdPi 3) (Programs.stdPi 3) :=
    Programs.flipA_measurePreserving _
  have hi : Integrable f ((Programs.stdPi 3).map r) := by rwa [hr.map_eq]
  have hir : Integrable (fun w => f (r w)) (Programs.stdPi 3) :=
    (integrable_map_measure hi.aestronglyMeasurable hr.measurable.aemeasurable).1 hi
  have he : (∫ w, f (r w) ∂Programs.stdPi 3) = ∫ w, f w ∂Programs.stdPi 3 := by
    rw [← integral_map hr.measurable.aemeasurable hi.aestronglyMeasurable, hr.map_eq]
  have hs : MeasurableSet {w : Rows 3 | 0 ≤ w 2} :=
    measurableSet_le measurable_const (measurable_pi_apply _)
  have halves (v : Bool) : Integrable (fun w => f (probeFold v w)) (Programs.stdPi 3) := by
    cases v
    · refine (Integrable.piecewise hs hir.integrableOn hf.integrableOn).congr
        (Eventually.of_forall fun w => ?_)
      by_cases h : 0 ≤ w 2 <;> simp [probeFold, Set.piecewise, h, r]
    · refine (Integrable.piecewise hs hf.integrableOn hir.integrableOn).congr
        (Eventually.of_forall fun w => ?_)
      by_cases h : 0 ≤ w 2 <;> simp [probeFold, Set.piecewise, h, r]
  have add (w : Rows 3) : f (probeFold true w) + f (probeFold false w) = f w + f (r w) := by
    by_cases h : 0 ≤ w 2 <;> simp [probeFold, h, r, add_comm]
  have h := congrArg (fun g : Rows 3 → ℝ => ∫ w, g w ∂Programs.stdPi 3) (funext add)
  change (∫ w, f (probeFold true w) + f (probeFold false w) ∂Programs.stdPi 3) =
    ∫ w, f w + f (r w) ∂Programs.stdPi 3 at h
  rw [integral_add (halves true) (halves false), integral_add hf hir, he] at h
  linarith

open private normal_of_rows from TensorEngine.Proofs.TP4bLimits.NT.Limit

open scoped MatrixOrder in
/-- Two input preactivations need at most two normals, even for collinear data. -/
private theorem probe_input_forward_pair (a b : Fin B) :
    ∃ C : Matrix (Fin 2) (Fin 2) ℝ,
      (b = a → ∀ w, C.mulVec w = fun _ => E.initDeviation a 0 * w 0) ∧
      MeasurePreserving C.mulVec (Programs.stdPi 2)
        ((NT.preLaw 0 E.φ E.data 1 0).map (fun x => ![x (0,a), x (0,b)])) := by
  classical
  let X : Matrix (NT.Site 0 B) (Fin d) ℝ := fun s j => E.data s.2 j
  let A : Matrix (Fin 2) (Fin d) ℝ := ![E.data a, E.data b]
  let σ := E.initDeviation a 0
  let C : Matrix (Fin 2) (Fin 2) ℝ :=
    if b = a then fun _ => ![σ,0] else CFC.sqrt (A * A.transpose)
  have gram : A * A.transpose = C * C.transpose := by
    by_cases h : b = a
    · subst b
      have hs : σ ^ 2 = ∑ i, E.data a i ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      ext i j
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      fin_cases i <;> fin_cases j <;>
        simpa [A, C, Fin.sum_univ_two, pow_two] using hs.symm
    · have hC : C = CFC.sqrt (A * A.transpose) := if_neg h
      rw [hC]
      exact (CLT.sqrt_mul_transpose (Blocks.posSemidef_mul_transpose A)).symm
  let pick (x : NT.SiteValues 0 B) : Rows 2 := ![x (0,a), x (0,b)]
  have hp : Measurable pick := by
    apply measurable_pi_iff.2
    intro j
    fin_cases j <;> exact measurable_pi_apply _
  have hx : MeasurePreserving X.mulVec (Programs.stdPi d) (NT.preLaw 0 E.φ E.data 1 0) := by
    have hg : X * X.transpose = NT.decayCov 1 (fun i j : NT.Site 0 B =>
      ∑ t, E.data i.2 t * E.data j.2 t) := by
      ext i j
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      simp [X, NT.decayCov]
    simpa only [NT.preLaw, hg] using normal_of_rows X
  have hproj : pick ∘ X.mulVec = A.mulVec := by
    funext w j
    fin_cases j <;> rfl
  refine ⟨C, fun h w => ?_, ⟨Blocks.measurable_mulVec _, ?_⟩⟩
  · funext j
    simp [C, σ, h, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · change _ = (NT.preLaw 0 E.φ E.data 1 0).map pick
    rw [← hx.map_eq, Measure.map_map hp hx.measurable, hproj]
    exact (Blocks.map_rows_eq A C gram).symm

/-- At the input the independent upstream normal carries exactly the slopes of the later layers. -/
private theorem probe_input_reverse_marginal (a : Fin B) :
    (NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr (Fin.last H)))).map
        (fun y => y (0,a)) = (gaussianReal 0 1).map
          (fun u => Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j) * u) := by
  cases H with
  | zero =>
    let X : Matrix (NT.Site 0 B) (Fin 1) ℝ := fun _ _ => 1
    have he : fieldCov (T := 0) E.φ E.data 1 (.inr (Fin.last 0)) = X * X.transpose := by
      ext i j
      simp only [Matrix.mul_apply, Matrix.transpose_apply]
      simp [fieldCov, NT.decayCov, X]
    rw [he, probe_normal_coord (Blocks.posSemidef_mul_transpose X)]
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    simp [X, Finset.Icc_eq_empty_of_lt (Nat.zero_lt_succ 0)]
  | succ h =>
    let K := NT.second (NT.backLaw (h+1) 0 E.φ E.data 1 h)
    have he : fieldCov (T := 0) E.φ E.data 1 (.inr (Fin.last (h+1))) = K := by
      ext i j
      simp [fieldCov, K, NT.decayCov]
    have hv : K (0,a) (0,a) = ∏ j ∈ Finset.Icc 1 (h+1), E.slopeEnergy a j := by
      simpa only [K, NT.second, Nat.succ_sub_one, pow_two] using
        E.backLaw_probe_second a 1 (Nat.succ_le_succ (Nat.zero_le h))
    rw [he, probe_normal_coord (E.initial_back_psd a h (Nat.le_succ h))]
    exact congrArg (fun t => (gaussianReal 0 1).map (fun y => Real.sqrt t * y)) hv

/-- Project the joint BP limit onto the two input columns and the ungated upstream coordinate. -/
private theorem probe_input_triple (hi : p.InitStable) (a b : Fin B) :
    let τ := Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j)
    ∃ C : Matrix (Fin 2) (Fin 2) ℝ,
      (b = a → ∀ w, C.mulVec w = fun _ => E.initDeviation a 0 * w 0) ∧
      ∀ F : Rows 3 → ℝ, Blocks.PLx F → ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
        (∑ i, F ![preact E.φ E.data (initial p (z n)) 0 a i,
          preact E.φ E.data (initial p (z n)) 0 b i,
          (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) H a i]) / n) atTop
        (𝓝 (∫ w, F (Fin.snoc (C.mulVec (fun j => w j.castSucc)) (τ*w (Fin.last 2))) ∂Programs.stdPi 3)) := by
  classical
  dsimp only
  let τ := Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j)
  obtain ⟨C,hC,hfor⟩ := E.probe_input_forward_pair a b
  refine ⟨C,hC,fun F hF => ?_⟩
  let i₀ : NT.Site 0 B := (0,a)
  let pick (x : NT.SiteValues 0 B) : Rows 2 := ![x (0,a),x (0,b)]
  have hp : Measurable pick := by
    apply measurable_pi_iff.2
    intro j
    fin_cases j <;> exact measurable_pi_apply _
  let μ := NT.preLaw 0 E.φ E.data 1 0
  let ν := NT.normal (fieldCov (T := 0) E.φ E.data 1 (.inr (Fin.last H)))
  have hrev : MeasurePreserving (fun v : ℝ => τ*v) (gaussianReal 0 1) (ν.map (fun y => y i₀)) :=
    ⟨measurable_const_mul _, (E.probe_input_reverse_marginal a).symm⟩
  haveI : IsFiniteMeasure μ := (multivariateGaussian 0 _).isFiniteMeasure_map WithLp.ofLp
  haveI : IsFiniteMeasure ν := (multivariateGaussian 0 _).isFiniteMeasure_map WithLp.ofLp
  have hP := ((hp.measurePreserving μ).prod ((measurable_pi_apply i₀).measurePreserving ν)).comp
    (fieldGaussian_pair (T := 0) E.φ E.data 1 (0 : Fin (H+1)) (Fin.last H))
  have hG := hfor.prod hrev
  let f (xy : Rows 2 × ℝ) := F (Fin.snoc xy.1 xy.2)
  obtain ⟨L,m,hpl⟩ := hF
  have hf : Measurable f := by
    apply hpl.continuous.measurable.comp
    apply measurable_pi_iff.2
    intro j
    refine Fin.lastCases ?_ (fun k => ?_) j
    · simpa only [Fin.snoc_last] using (measurable_snd : Measurable (Prod.snd : Rows 2 × ℝ → ℝ))
    · simp only [Fin.snoc_castSucc]
      exact (measurable_pi_apply k).comp (measurable_fst : Measurable (Prod.fst : Rows 2 × ℝ → Rows 2))
  let q := Fintype.card (BPIndex H B)
  let input (w : Rows q) := (pick (fieldGaussian (T := 0) E.φ E.data 1 (.inl (0 : Fin (H+1))) w),
    fieldGaussian (T := 0) E.φ E.data 1 (.inr (Fin.last H)) w i₀)
  let g (w : Rows 3) := (C.mulVec (fun j => w j.castSucc), τ*w (Fin.last 2))
  have hI : (∫ w, f (input w) ∂Programs.stdPi q) = ∫ w, f (g w) ∂Programs.stdPi 3 := by
    let S (x : Rows 2 × ℝ) : Rows 3 := Fin.snoc x.1 x.2
    have hS := Programs.measurePreserving_snocRow 2
    have hfg : Measurable (fun w => f (g w)) := hf.comp (by
      exact ((Blocks.measurable_mulVec C).comp (measurable_pi_iff.2 fun j =>
        measurable_pi_apply j.castSucc)).prodMk (by fun_prop))
    calc
      _ = ∫ x, f x ∂((Programs.stdPi q).map input) :=
        (integral_map hP.measurable.aemeasurable hf.aestronglyMeasurable).symm
      _ = ∫ x, f (C.mulVec x.1, τ*x.2) ∂(Programs.stdPi 2).prod (gaussianReal 0 1) := by
        rw [show (Programs.stdPi q).map input = _ from hP.map_eq, ← hG.map_eq]
        exact integral_map hG.measurable.aemeasurable hf.aestronglyMeasurable
      _ = ∫ x, f (g (S x)) ∂(Programs.stdPi 2).prod (gaussianReal 0 1) := by
        simp only [g, S, Fin.snoc_castSucc, Fin.snoc_last]
      _ = _ := by
        conv_rhs => rw [← hS.map_eq]
        exact (integral_map hS.measurable.aemeasurable hfg.aestronglyMeasurable).symm
  let slots : Fin 3 → BPIndex H B :=
    ![(.inl 0, (0,a)), (.inl 0, (0,b)), (.inr (Fin.last H), i₀)]
  let test (w : Rows q) := F (fun j => w (Fintype.equivFin _ (slots j)))
  have ht : Blocks.PLx test := Blocks.PLx.comp_pl (show Blocks.PLx F from ⟨L,m,hpl⟩) (fun j => Blocks.PLx.coord
    (Fintype.equivFin _ (slots j)))
  have select (v : BPIndex H B → ℝ) :
      test (fun c => v ((Fintype.equivFin _).symm c)) = F ![v (slots 0),v (slots 1),v (slots 2)] := by
    change F (fun j => v ((Fintype.equivFin _).symm (Fintype.equivFin _ (slots j)))) = _
    simp only [Equiv.symm_apply_apply]
    apply congrArg F
    funext j
    fin_cases j <;> rfl
  have hfinite {n : ℕ} (z : Draw H d n) (i : Fin n) :
      test (fun c => E.initialField p ((Fintype.equivFin _).symm c) z i) =
        F ![preact E.φ E.data (initial p z) 0 a i, preact E.φ E.data (initial p z) 0 b i,
          (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) H a i] :=
    select (fun j => E.initialField p j z i)
  have hre (w : Rows q) :
      test (fun c => E.initialGaussian ((Fintype.equivFin _).symm c) w) = f (input w) := by
    refine (select (fun j => E.initialGaussian j w)).trans ?_
    apply congrArg F
    funext j
    fin_cases j <;> rfl
  filter_upwards [E.initial_field_ae p hi (singleProbe a 0) test ht] with z hz
  rw [← hI]
  convert hz using 3 with n
  · exact Finset.sum_congr rfl fun i _ => (hfinite (z n) i).symm
  · funext w
    exact (hre w).symm

/-- A joint PL row in the inverse rate extends to zero with a common Gaussian polynomial bound. -/
private def probeInversePath (V : Rows 4 → Rows 4) (hV : ∀ j, Blocks.PLx (fun x => V x j)) :
    ProbeKetPath := by
  classical
  have hc : Continuous V := by
    apply continuous_pi
    intro j
    obtain ⟨_,_,h⟩ := hV j
    exact h.continuous
  have hm (t : ℝ) : Measurable (fun w : Rows 3 => (Fin.cons t w : Rows 4)) := by
    apply measurable_pi_iff.2
    exact Fin.cases measurable_const (fun j => measurable_pi_apply j)
  refine { row := fun η w => V (Fin.cons η⁻¹ w)
           limit := fun w => V (Fin.cons 0 w)
           measurable := fun η _ => hc.measurable.comp (hm η⁻¹)
           measurableLimit := hc.measurable.comp (hm 0)
           tends := ?_
           growth := ?_ }
  · intro w
    have ht : Tendsto (fun η : ℝ => (Fin.cons η⁻¹ w : Rows 4)) atTop (𝓝 (Fin.cons 0 w : Rows 4)) := by
      refine tendsto_pi_nhds.2 fun j => ?_
      refine Fin.cases ?_ (fun k => ?_) j
      · simpa only [Fin.cons_zero] using tendsto_inv_atTop_zero
      · simpa only [Fin.cons_succ] using tendsto_const_nhds
    exact (hc.tendsto _).comp ht
  · have hnorm : Blocks.PLx (fun x : Rows 4 => 1+‖x‖) :=
      ⟨1,0,by simpa using Limits.pseudoLipschitz_one_add_norm_pow (k := 4) 0⟩
    obtain ⟨L,m,h⟩ := Blocks.PLx.comp_pl hnorm hV
    let C := |1+‖V 0‖|+|L|
    have hC : 0 ≤ C := add_nonneg (abs_nonneg _) (abs_nonneg _)
    refine ⟨C * 2^(m+1),m+1,by positivity,fun η hη w => ?_⟩
    have ht : |η⁻¹| ≤ 1 := by
      rw [abs_of_nonneg (inv_nonneg.mpr (zero_le_one.trans hη)), inv_eq_one_div]
      exact (div_le_one (zero_lt_one.trans_le hη)).2 hη
    have hn : ‖(Fin.cons η⁻¹ w : Rows 4)‖ ≤ 1+‖w‖ := by
      apply (pi_norm_le_iff_of_nonneg (by positivity)).2
      refine Fin.cases ?_ (fun j => ?_)
      · exact ht.trans (by linarith [norm_nonneg w])
      · exact (norm_le_pi_norm w j).trans (by linarith)
    let x : Rows 4 := Fin.cons η⁻¹ w
    have hx : 1+‖V x‖ ≤ C*(1+‖x‖)^(m+1) := by
      simpa only [Real.norm_eq_abs, abs_of_nonneg (show 0 ≤ 1+‖V x‖ by positivity)] using h.growth x
    calc
      ‖V x‖ ≤ C*(1+‖x‖)^(m+1) := by linarith
      _ ≤ C*(2*(1+‖w‖))^(m+1) := mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (by dsimp [x]; linarith [norm_nonneg w]) _) hC
      _ = _ := by rw [mul_pow, mul_assoc]

/-- The input update sums the signed optimizer response over the fixed data coordinates. -/
def probeInputSlope (a b : Fin B) (h D : ℝ) : ℝ :=
  ∑ j, -E.Q 0 0 (fun _ => -((D * deriv E.φ h) * E.data a j)) * E.data b j

/-- In inverse-rate units the two moving coordinates are affine in the input slope. -/
private def probeInputRow (a b : Fin B) (u : Rows 4) : Rows 4 :=
  let s := E.probeInputSlope a b (u 1) (u 3)
  ![E.φ (u 1), u 3, u 0 * u 2 + s, u 0 * (u 2 - E.φ (u 1)) + s]

/-- The slope register uses the same scalar optimizer at every signed data coordinate. -/
private theorem probe_input_row_pl (a b : Fin B) (j : Fin 4) :
    Blocks.PLx (fun u => E.probeInputRow a b u j) := by
  have hx := Blocks.PLx.comp_pl E.activation.pl (fun _ : Fin 1 => Blocks.PLx.coord (1 : Fin 4))
  have hd := (Blocks.PLx.coord (3 : Fin 4)).mul
    (Blocks.PLx.comp_pl E.activation.derivative (fun _ : Fin 1 => Blocks.PLx.coord (1 : Fin 4)))
  have hs : Blocks.PLx (fun u : Rows 4 => E.probeInputSlope a b (u 1) (u 3)) := by
    apply Blocks.PLx.sum Finset.univ
    intro i _
    have hQ := Blocks.PLx.comp_pl (E.optimizer.regular 0 0)
      (fun _ : Fin 1 => (hd.mul_const (E.data a i)).const_mul (-1))
    simpa only [neg_one_mul] using (hQ.const_mul (-1)).mul_const (E.data b i)
  fin_cases j
  · exact hx
  · exact Blocks.PLx.coord 3
  · exact ((Blocks.PLx.coord (0 : Fin 4)).mul (Blocks.PLx.coord 2)).add hs
  · exact ((Blocks.PLx.coord (0 : Fin 4)).mul ((Blocks.PLx.coord 2).sub hx)).add hs

/-- The ordinary input-row Gaussian path gives every fixed-rate width reading on every column. -/
theorem probe_input_kets (hi : p.InitStable) (hg : p.InitFaithful) (a b : Fin B)
    (hrad : p.radius 0 = 0) :
    let τ := Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j)
    ∃ U : ProbeKetPath,
      (∀ η, 0 < η → ∀ F : Rows 4 → ℝ, Blocks.PLx F →
        Integrable (fun w => F (U.row η w)) (Programs.stdPi 3) ∧
        Vanishes (fun n z => (∑ i, F (E.probeColumnSample p a b 0 false η 1 z i)) / n -
          ∫ w, F (U.row η w) ∂Programs.stdPi 3)) ∧
      (b = a → ∀ η w, U.row η w = E.probeInputRow a a
        ![η⁻¹, E.initDeviation a 0*w 0, E.initDeviation a 0*w 0, τ*w 2]) := by
  let τ := Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j)
  obtain ⟨C,hC,hG⟩ := E.probe_input_triple p hi a b
  let y (w : Rows 3) : Rows 3 := Fin.snoc (C.mulVec (fun j => w j.castSucc)) (τ*w (Fin.last 2))
  have hy (j : Fin 3) : Blocks.PLx (fun w => y w j) := by
    refine Fin.lastCases ?_ (fun k => ?_) j
    · simpa only [y, Fin.snoc_last] using Blocks.PLx.const_mul τ (Blocks.PLx.coord (Fin.last 2))
    · simp only [y, Fin.snoc_castSucc, Matrix.mulVec, dotProduct]
      exact Blocks.PLx.sum Finset.univ fun t _ => Blocks.PLx.const_mul _ (Blocks.PLx.coord t.castSucc)
  let input (x : Rows 4) : Rows 4 := Fin.cons (x 0) (y (fun j => x j.succ))
  have hin (j : Fin 4) : Blocks.PLx (fun x => input x j) := by
    refine Fin.cases (Blocks.PLx.coord 0) (fun k => ?_) j
    exact Blocks.PLx.comp_pl (hy k) (fun s => Blocks.PLx.coord s.succ)
  let V (x : Rows 4) := E.probeInputRow a b (input x)
  let U := probeInversePath V (fun j => Blocks.PLx.comp_pl (E.probe_input_row_pl a b j) hin)
  have hU (η : ℝ) (w : Rows 3) : U.row η w = E.probeInputRow a b (Fin.cons η⁻¹ (y w)) := rfl
  refine ⟨U,fun η hη F hF => ?_,fun hab η w => ?_⟩
  · let test (x : Rows 3) := F (E.probeInputRow a b (Fin.cons η⁻¹ x))
    have hcons (j : Fin 4) : Blocks.PLx (fun x : Rows 3 => (Fin.cons η⁻¹ x : Rows 4) j) := by
      refine Fin.cases ?_ (fun k => ?_) j
      · simpa only [Fin.cons_zero] using Blocks.PLx.const η⁻¹
      · simpa only [Fin.cons_succ] using Blocks.PLx.coord k
    have ht : Blocks.PLx test := Blocks.PLx.comp_pl hF fun j =>
      Blocks.PLx.comp_pl (E.probe_input_row_pl a b j) hcons
    have hpl : Blocks.PLx (fun w => F (U.row η w)) := Blocks.PLx.comp_pl ht hy
    obtain ⟨_,_,h⟩ := hpl
    refine ⟨(Rate.memLp_four_of_pl h).integrable (by norm_num), ?_⟩
    filter_upwards [hG test ht] with z hz
    let I := ∫ w, test (y w) ∂Programs.stdPi 3
    change Tendsto _ atTop (𝓝 I) at hz
    have centered := hz.sub_const I
    rw [sub_self] at centered
    apply centered.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    apply congrArg (fun r : ℝ => r / n - ∫ w, test (y w) ∂Programs.stdPi 3)
    apply Finset.sum_congr rfl
    intro i _
    let W := initial p (z n)
    let D := (n : ℝ)^p.outInit * upstream E.φ E.data W H a i
    let u := preact E.φ E.data W 0 a i
    let v := preact E.φ E.data W 0 b i
    have hD : (if (0 : Fin (H+1)) = Fin.last H then (z n).1 i (Fin.last d) else D) = D := by
      split
      · rename_i eq
        have he : H = 0 := by simpa using (congrArg Fin.val eq).symm
        subst H
        change _ = (n : ℝ)^p.outInit * ((n : ℝ)^(-p.outInit) * _)
        rw [← mul_assoc, ← Real.rpow_add (Nat.cast_pos.mpr hn), add_neg_cancel, Real.rpow_zero, one_mul]
        rfl
      · rfl
    have hd : (n : ℝ)^p.outInit * sensitivity E.φ E.data W 0 a i = D * deriv E.φ u := by
      simp only [D, u, sensitivity, Nat.sub_zero, mul_assoc]
    have hstep := E.probe_input_step p hg a b η (z n) i
    rw [hrad, neg_zero, Real.rpow_zero, mul_one] at hstep
    change _ - v = η * ∑ j, -E.Q 0 0 (fun _ =>
      -(((n : ℝ)^p.outInit * sensitivity E.φ E.data W 0 a i) * E.data a j)) * E.data b j at hstep
    rw [hd] at hstep
    change _ - v = η*E.probeInputSlope a b u D at hstep
    have he : preact E.φ E.data (E.weights p (singleProbe a η) 1 (z n)) 0 b i =
        v + η*E.probeInputSlope a b u D := by linarith only [hstep]
    apply congrArg F
    change E.probeInputRow a b ![η⁻¹,u,v,D] = E.probeColumnSample p a b 0 false η 1 (z n) i
    simp only [probeColumnSample, feature, if_true, Bool.false_eq_true, if_false,
      Fin.val_zero, Nat.sub_zero, hD, he, Real.rpow_one]
    let s := E.probeInputSlope a b u D
    funext j
    fin_cases j
    · rfl
    · exact hD.symm
    · change η⁻¹*v+s = (v+η*s)/η
      field_simp [hη.ne'] <;> ring
    · change η⁻¹*(v-E.φ u)+s = (v+η*s-E.φ u)/η
      field_simp [hη.ne'] <;> ring
  · have hyw : y w = ![E.initDeviation a 0*w 0, E.initDeviation a 0*w 0, τ*w 2] := by
      dsimp only [y]
      rw [hC hab]
      funext j
      fin_cases j <;> rfl
    calc
      U.row η w = E.probeInputRow a b (Fin.cons η⁻¹ (y w)) := hU η w
      _ = _ := by rw [hyw, hab] <;> rfl

end Experiment
end TensorEngine.TP4bLimits
