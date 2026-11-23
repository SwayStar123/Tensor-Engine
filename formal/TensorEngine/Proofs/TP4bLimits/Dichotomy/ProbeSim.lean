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
import TensorEngine.Proofs.TP4bLimits.Dichotomy.ProbeRows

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

/-- The old selected operand and the rate-normalized new operand of the same square matrix. -/
private def probeOperandPair (a b : Fin B) (k : Fin H) (η e : ℝ) {n : ℕ}
    (z : Draw H d n) (i : Fin n) : Rows 2 :=
  ![E.feature true k.castSucc (initial p z) i a,
    E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) i b / η^e]

/-- Both operands are read on the same column index before applying the square matrix. -/
private theorem probe_operand_width (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a b : Fin B) (k : Fin H) (η e : ℝ) (F : Rows 2 → ℝ) (hF : Blocks.PLx F) :
    ∃ m : ℝ, ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
      (∑ i, F (E.probeOperandPair p a b k η e (z n) i)) / n) atTop (𝓝 m) := by
  let test (w : Rows 4) := F ![w 0, E.φ (w 2) / η^e]
  have hφ := Blocks.PLx.comp_pl E.activation.pl (fun _ : Fin 1 => Blocks.PLx.coord (2 : Fin 4))
  have ht : Blocks.PLx test := by
    apply Blocks.PLx.comp_pl hF (s := fun j (w : Rows 4) => (![w 0, E.φ (w 2) / η^e] : Rows 2) j)
    intro j
    fin_cases j
    · exact Blocks.PLx.coord 0
    · change Blocks.PLx (fun w : Rows 4 => E.φ (w 2) / η^e)
      simpa only [div_eq_mul_inv] using hφ.mul_const (η^e)⁻¹
  obtain ⟨A,hA⟩ := E.probe_column_pre_readout p hi hg hb a b k.castSucc η 0 test ht
  refine ⟨A.P.encoded.ketAvg (fun w => w A.coord) (A.center η), ?_⟩
  filter_upwards [probeEval_ae A η] with z hz
  apply hz.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  rw [hA n hn (z n)]
  simp [test, probeColumnSample, probeOperandPair, feature]

/-- The incoming empirical Gram has deterministic entries and a nonnegative Schur complement. -/
theorem probe_operand_gram (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a b : Fin B) (k : Fin H) (η e : ℝ) :
    let P := fun n (z : Draw H d n) => E.probeOperandPair p a b k η e z
    let σ := E.initDeviation a (k.val+1)
    ∃ t v : ℝ, t^2 ≤ σ^2 * v ∧ ∀ᵐ z ∂widthLaw H d,
      Tendsto (fun n => (∑ i, P n (z n) i 0 * P n (z n) i 1) / n) atTop (𝓝 t) ∧
      Tendsto (fun n => (∑ i, (P n (z n) i 1)^2) / n) atTop (𝓝 v) := by
  let P := fun n (z : Draw H d n) => E.probeOperandPair p a b k η e z
  let σ := E.initDeviation a (k.val+1)
  obtain ⟨t,ht⟩ := E.probe_operand_width p hi hg hb a b k η e (fun w => w 0 * w 1)
    ((Blocks.PLx.coord 0).mul (Blocks.PLx.coord 1))
  have hsq : Blocks.PLx (fun w : Rows 2 => (w 1)^2) := by
    simpa only [pow_two] using (Blocks.PLx.coord (1 : Fin 2)).mul (Blocks.PLx.coord 1)
  obtain ⟨v,hv⟩ := E.probe_operand_width p hi hg hb a b k η e _ hsq
  have hx : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => (∑ i, (P n (z n) i 0)^2) / n)
      atTop (𝓝 (σ^2)) := by
    have he : σ^2 = ∫ u, E.φ (E.initDeviation a k.val * u)^2 ∂gaussianReal 0 1 :=
      Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _)
    rw [he]
    apply E.init_column_ae p hi a k.val k.isLt.le (G := fun x => E.φ x ^ 2)
    simpa only [pow_two] using E.activation.pl.mul E.activation.pl
  obtain ⟨z,htz,hvz,hxz⟩ := (ht.and (hv.and hx)).exists
  refine ⟨t,v,?_,ht.and hv⟩
  apply le_of_tendsto_of_tendsto (htz.pow 2) (hxz.mul hvz)
  apply Eventually.of_forall
  intro n
  let x (i : Fin n) := P n (z n) i 0
  let y (i : Fin n) := P n (z n) i 1
  change ((∑ i, x i * y i) / n)^2 ≤ ((∑ i, (x i)^2) / n) * ((∑ i, (y i)^2) / n)
  rw [div_pow, div_mul_div_comm, ← pow_two (n : ℝ)]
  exact div_le_div_of_nonneg_right (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y) (sq_nonneg _)

/-- Orthogonalize the transported hat against the initial forward hat, retaining singular residuals. -/
theorem probe_hat_factor {m : ℕ} (A : Matrix (Fin 3) (Fin m) ℝ)
    {σ τ : ℝ} (hσ : 0 < σ)
    (h₀ : (A * A.transpose) 0 0 = σ^2) (h₂ : (A * A.transpose) 2 2 = τ^2)
    (h₀₂ : (A * A.transpose) 0 2 = 0) (h₁₂ : (A * A.transpose) 1 2 = 0) :
    let b := (A * A.transpose) 0 1 / σ
    let c := Real.sqrt ((A * A.transpose) 1 1 - b^2)
    b^2 + c^2 = (A * A.transpose) 1 1 ∧
      MeasurePreserving (fun w : Rows 3 => ![σ*w 0, b*w 0+c*w 1, τ*w 2])
        (Programs.stdPi 3) ((Programs.stdPi m).map A.mulVec) := by
  let K := A * A.transpose
  let b := K 0 1 / σ
  let c := Real.sqrt (K 1 1 - b^2)
  have symm (i j : Fin 3) : K i j = K j i := by
    change (∑ k, A i k * A j k) = ∑ k, A j k * A i k
    exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  have hcs : (K 0 1)^2 ≤ K 0 0 * K 1 1 := by
    simpa only [K, Matrix.mul_apply, Matrix.transpose_apply, pow_two] using
      (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (A 0) (A 1))
  have hb : b * σ = K 0 1 := div_mul_cancel₀ _ hσ.ne'
  have hv : b^2 ≤ K 1 1 := by
    change (K 0 1 / σ)^2 ≤ K 1 1
    rw [div_pow]
    apply (div_le_iff₀ (sq_pos_of_pos hσ)).2
    calc (K 0 1)^2 ≤ K 0 0 * K 1 1 := hcs
         _ = K 1 1 * σ^2 := by rw [show K 0 0 = σ^2 from h₀, mul_comm]
  have hc : c^2 = K 1 1 - b^2 := Real.sq_sqrt (sub_nonneg.mpr hv)
  have hsum : b^2 + c^2 = K 1 1 := by linarith only [hc]
  let C : Matrix (Fin 3) (Fin 3) ℝ := ![![σ,0,0], ![b,c,0], ![0,0,τ]]
  have gram : A * A.transpose = C * C.transpose := by
    change K = C * C.transpose
    have h₁₀ := (symm 1 0).trans hb.symm
    have h₂₀ := (symm 2 0).trans h₀₂
    have h₂₁ := (symm 2 1).trans h₁₂
    ext i j
    have h₀' : K 0 0 = σ^2 := h₀
    have h₂' : K 2 2 = τ^2 := h₂
    rw [Matrix.mul_apply, Fin.sum_univ_three]
    simp only [Matrix.transpose_apply]
    fin_cases i <;> fin_cases j <;> simp [C]
    · linear_combination h₀'
    · linear_combination -hb
    · exact h₀₂
    · linear_combination h₁₀
    · linear_combination -hsum
    · exact h₁₂
    · exact h₂₀
    · exact h₂₁
    · linear_combination h₂'
  have hC : C.mulVec = fun w : Rows 3 => ![σ*w 0, b*w 0+c*w 1, τ*w 2] := by
    funext w j
    fin_cases j <;> simp [C, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
  refine ⟨hsum, ?_⟩
  change MeasurePreserving (fun w : Rows 3 => ![σ*w 0, b*w 0+c*w 1, τ*w 2]) _ _
  rw [← hC]
  exact ⟨Blocks.measurable_mulVec C, (Blocks.map_rows_eq A C gram).symm⟩

/-- An inactive square matrix transports the preceding postactivation power. -/
theorem probe_inactive_power {δ : ℝ} (hδ : δ ≠ 0) (k : Fin H)
    (hn : p.radius k.succ.castSucc ≠ 0) :
    probePower p δ k.succ / δ = probePower p δ k.castSucc := by
  apply (div_eq_iff hδ).2
  unfold probePower
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : i ≤ k.castSucc
  · have hiv : i.val ≤ k.val := hi
    have hle : i ≤ k.succ := show i.val ≤ k.val+1 by omega
    by_cases hr : p.radius i.castSucc = 0
    · have he : k.succ.val+1-i.val = (k.castSucc.val+1-i.val)+1 := by
        change k.val+1+1-i.val = (k.val+1-i.val)+1
        omega
      rw [if_pos ⟨hle,hr⟩, if_pos ⟨hi,hr⟩, he, pow_succ]
    · rw [if_neg (fun h => hr h.2), if_neg (fun h => hr h.2), zero_mul]
  · have hleft : ¬ (i ≤ k.succ ∧ p.radius i.castSucc = 0) := by
      rintro ⟨hle,hr⟩
      have hlt : k.val < i.val := lt_of_not_ge hi
      have hut : i.val ≤ k.val+1 := hle
      have he : i = k.succ := Fin.ext (show i.val = k.val+1 by omega)
      exact hn (he ▸ hr)
    rw [if_neg hleft, if_neg (fun h => hi h.1), zero_mul]

/-- Averaging a PL kernel along an incoming path preserves a polynomial bound uniform in the rate. -/
theorem probe_outer_path (T : ProbeKetPath) {r : ℕ} (F : Rows (r+4) → ℝ)
    (hF : Blocks.PLx F) (hT : ∀ η, 0 < η → Programs.Outer.CoordPL (T.row η)) :
    let avg (W : Rows 3 → Rows 4) (u : Rows r) := ∫ w, F (Fin.append u (W w)) ∂Programs.stdPi 3
    (∀ η, 0 < η → Blocks.PLx (avg (T.row η))) ∧ Measurable (avg T.limit) ∧
      (∀ u, Tendsto (fun η => avg (T.row η) u) atTop (𝓝 (avg T.limit u))) ∧
      ∃ C : ℝ, ∃ p : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ u, |avg (T.row η) u| ≤ C*(1+‖u‖)^p := by
  let pack : Rows r × Rows 4 →+ Rows (r+4) :=
    { toFun := fun x => Fin.append x.1 x.2
      map_zero' := by
        funext j
        refine Fin.addCases (fun i => ?_) (fun i => ?_) j <;>
          simp only [Fin.append_left, Fin.append_right, Prod.fst_zero, Prod.snd_zero, Pi.zero_apply]
      map_add' := fun x y => Programs.Univ.append_add x.1 y.1 x.2 y.2 }
  obtain ⟨L,p,hpl⟩ := hF
  have hF' : Limits.PLn F L p := hpl
  have hprod := hF'.comp_hom pack (fun x => Programs.Univ.norm_append_le x.1 x.2)
  refine ⟨fun η hη => ?_, ?_, fun u => ?_, ?_⟩
  · have h := hT η hη
    exact ⟨_,_,hprod.integral h.continuous.measurable.aestronglyMeasurable (h.integrable_pow (p+1))⟩
  · have hm : Measurable (fun x : Rows r × Rows 3 => F (pack (x.1,T.limit x.2))) :=
      hprod.continuous.measurable.comp (measurable_fst.prodMk (T.measurableLimit.comp measurable_snd))
    exact (hm.stronglyMeasurable.integral_prod_right' (ν := Programs.stdPi 3)).measurable
  · have hu : Blocks.PLx (fun v : Rows 4 => F (Fin.append u v)) := by
      apply Blocks.PLx.comp_pl (show Blocks.PLx F from ⟨L,p,hpl⟩)
        (s := fun j (v : Rows 4) => Fin.append u v j)
      intro j
      refine Fin.addCases (fun i => ?_) (fun i => ?_) j
      · simpa only [Fin.append_left] using (show Blocks.PLx (fun _ : Rows 4 => u i) from Blocks.PLx.const _)
      · simpa only [Fin.append_right] using (Blocks.PLx.coord i)
    exact (T.test_limit hu).2
  · obtain ⟨B,d,hB,hw⟩ := T.growth
    let A := (|F 0|+|L|)*(1+B)^(p+1)
    let J (w : Rows 3) := (1+‖w‖)^(d*(p+1))
    have hj : Integrable J (Programs.stdPi 3) := Programs.integrable_one_add_norm_pow_stdPi 3 _
    have hJ : 0 ≤ ∫ w, J w ∂Programs.stdPi 3 := integral_nonneg fun w => by
      dsimp [J]
      positivity
    have hA : 0 ≤ A := by
      dsimp [A]
      positivity
    refine ⟨A*(∫ w, J w ∂Programs.stdPi 3),p+1,mul_nonneg hA hJ,fun η hη u => ?_⟩
    have hdom (w : Rows 3) : ‖F (Fin.append u (T.row η w))‖ ≤ A*(1+‖u‖)^(p+1)*J w := by
      let v := T.row η w
      have hbase : 1 ≤ (1+‖w‖)^d := one_le_pow₀ (by linarith [norm_nonneg w])
      have hv₀ : ‖v‖ ≤ B*(1+‖w‖)^d := hw η hη w
      have hv : 1+‖v‖ ≤ (1+B)*(1+‖w‖)^d := by linarith only [hv₀, hbase]
      have hsize : 1+‖Fin.append u v‖ ≤ (1+‖u‖)*((1+B)*(1+‖w‖)^d) := by
        calc _ ≤ 1+‖(u,v)‖ := add_le_add le_rfl (Programs.Univ.norm_append_le u v)
             _ ≤ (1+‖u‖)*(1+‖v‖) := Programs.Outer.one_add_norm_prod_le u v
             _ ≤ _ := mul_le_mul_of_nonneg_left hv (by positivity)
      calc
        ‖F (Fin.append u v)‖ ≤ (|F 0|+|L|)*(1+‖Fin.append u v‖)^(p+1) := hpl.growth _
        _ ≤ (|F 0|+|L|)*((1+‖u‖)*((1+B)*(1+‖w‖)^d))^(p+1) :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hsize _) (by positivity)
        _ = A*(1+‖u‖)^(p+1)*J w := by
          simp only [A,J,mul_pow,pow_mul]
          ring
    calc
      _ ≤ ∫ w, A*(1+‖u‖)^(p+1)*J w ∂Programs.stdPi 3 :=
        norm_integral_le_of_norm_le (hj.const_mul _) (ae_of_all _ hdom)
      _ = _ := by
        rw [integral_const_mul]
        ring

/-- Lift a normalized scalar preactivation on the three normal coordinates to both column readings. -/
theorem probe_scalar_path (R : ProbeRow) {δ q : ℝ} (he : 0 < q/δ)
    (y : ℝ → Rows 3 → ℝ) (z : Rows 3 → ℝ)
    (hy : ∀ η, 0 < η → Blocks.PLx (y η)) (hz : Measurable z)
    (ht : ∀ w, Tendsto (fun η => y η w) atTop (𝓝 (z w)))
    (hg : ∃ C : ℝ, ∃ k : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ w, |y η w| ≤ C*(1+‖w‖)^k) :
    let x := fun w : Rows 3 => E.φ (R.σ * w 0)
    ∃ U : ProbeKetPath, (∀ η w, U.row η w =
      ![x w, R.τ*w 2, y η w, y η w - x w / η^(q/δ)]) ∧
      (∀ η, 0 < η → ∀ F : Rows 4 → ℝ, Blocks.PLx F →
        Integrable (fun w => F (U.row η w)) (Programs.stdPi 3)) ∧
      ((∀ v w, z (probeFold v w) = R.pre E.φ (if v then 1 else -1) w) →
        R.realizes E.φ δ q false U.fold) := by
  let x (w : Rows 3) := E.φ (R.σ * w 0)
  let D (w : Rows 3) := R.τ * w 2
  let V (η : ℝ) (w : Rows 3) : Rows 4 := ![x w, D w, y η w, y η w - x w/η^(q/δ)]
  let L (w : Rows 3) : Rows 4 := ![x w, D w, z w, z w]
  have hx : Blocks.PLx x := Blocks.PLx.comp_pl E.activation.pl
    (fun _ : Fin 1 => (Blocks.PLx.coord (0 : Fin 3)).const_mul R.σ)
  have hD : Blocks.PLx D := (Blocks.PLx.coord (2 : Fin 3)).const_mul R.τ
  have hV (η : ℝ) (hη : 0 < η) (i : Fin 4) : Blocks.PLx (fun w => V η w i) := by
    fin_cases i
    · exact hx
    · exact hD
    · exact hy η hη
    · change Blocks.PLx (fun w => y η w - x w/η^(q/δ))
      simpa only [div_eq_mul_inv] using (hy η hη).sub (hx.mul_const (η^(q/δ))⁻¹)
  have hlim (w : Rows 3) : Tendsto (fun η => V η w) atTop (𝓝 (L w)) := by
    have hzero : Tendsto (fun η : ℝ => x w / η^(q/δ)) atTop (𝓝 0) :=
      tendsto_const_nhds.div_atTop (tendsto_rpow_atTop he)
    apply tendsto_pi_nhds.2
    intro j
    fin_cases j
    · exact tendsto_const_nhds
    · exact tendsto_const_nhds
    · exact ht w
    · change Tendsto (fun η => y η w - x w/η^(q/δ)) atTop (𝓝 (z w))
      simpa only [sub_zero] using (ht w).sub hzero
  have hbase : Programs.Outer.CoordPL (fun w : Rows 3 => (![x w,D w] : Rows 2)) := by
    intro i
    fin_cases i
    · exact hx
    · exact hD
  obtain ⟨B,r,hB,hbaseB⟩ := hbase.growth
  obtain ⟨C,k,hC,hgrowth⟩ := hg
  let U : ProbeKetPath :=
    { row := V
      limit := L
      tends := hlim
      measurable := fun η hη => measurable_pi_iff.2 fun j => by
        obtain ⟨_,_,h⟩ := hV η (zero_lt_one.trans_le hη) j
        exact h.continuous.measurable
      measurableLimit := measurable_pi_iff.2 fun j => by
        obtain ⟨_,_,h₀⟩ := hx
        obtain ⟨_,_,h₁⟩ := hD
        fin_cases j
        · exact h₀.continuous.measurable
        · exact h₁.continuous.measurable
        · exact hz
        · exact hz
      growth := by
        refine ⟨B+C, max r k, add_nonneg hB hC, fun η hη w => ?_⟩
        let M := (1+‖w‖)^(max r k)
        have hw : 1 ≤ 1+‖w‖ := by linarith [norm_nonneg w]
        have hb : ‖(![x w,D w] : Rows 2)‖ ≤ B*M :=
          (hbaseB w).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hw (le_max_left r k)) hB)
        have h₀ : |x w| ≤ B*M := (norm_le_pi_norm (![x w,D w] : Rows 2) 0).trans hb
        have h₁ : |D w| ≤ B*M := (norm_le_pi_norm (![x w,D w] : Rows 2) 1).trans hb
        have h₂ : |y η w| ≤ C*M := (hgrowth η hη w).trans
          (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hw (le_max_right r k)) hC)
        have hp := Real.one_le_rpow hη he.le
        have h₃ : |x w / η^(q/δ)| ≤ B*M := by
          rw [abs_div, abs_of_pos (zero_lt_one.trans_le hp)]
          exact (div_le_self (abs_nonneg _) hp).trans h₀
        have hM : 0 ≤ M := pow_nonneg (zero_le_one.trans hw) _
        change ‖V η w‖ ≤ (B+C)*M
        apply (pi_norm_le_iff_of_nonneg (mul_nonneg (add_nonneg hB hC) hM)).2
        intro i
        fin_cases i
        · exact h₀.trans (by nlinarith only [mul_nonneg hC hM])
        · exact h₁.trans (by nlinarith only [mul_nonneg hC hM])
        · exact h₂.trans (by nlinarith only [mul_nonneg hB hM])
        · change |y η w - x w/η^(q/δ)| ≤ _
          calc _ ≤ |y η w| + |x w/η^(q/δ)| := abs_sub _ _
               _ ≤ C*M+B*M := add_le_add h₂ h₃
               _ = _ := by ring }
  refine ⟨U,fun _ _ => rfl,fun η hη F hF => ?_,fun hsel v w => ?_⟩
  · obtain ⟨_,_,h⟩ := Blocks.PLx.comp_pl hF (hV η hη)
    exact (Rate.memLp_four_of_pl h).integrable (by norm_num)
  · let w' := probeFold v w
    let Hη (η : ℝ) := y η w' * η^(q/δ)
    have hcancel (η : ℝ) (hη : 0 < η) : Hη η / η^(q/δ) = y η w' :=
      mul_div_cancel_right₀ _ (Real.rpow_pos_of_pos hη _).ne'
    refine ⟨Hη, ?_, ?_⟩
    · rw [← hsel v w]
      exact (ht w').congr' ((eventually_gt_atTop (0 : ℝ)).mono fun η hη => (hcancel η hη).symm)
    · filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
      have hcoords := probeFold_coords v w
      have hx' : x w' = E.φ (R.σ*w 0) :=
        (congrArg (fun u : Rows 3 => E.φ (R.σ*u 0)) (hcoords : w' = _) :)
      have hD' : D w' = R.τ*((if v then 1 else -1)*|w 2|) :=
        (congrArg (fun u : Rows 3 => R.τ*u 2) (hcoords : w' = _) :)
      change (![x w', D w', y η w', y η w' - x w'/η^(q/δ)] : Rows 4) = _
      simp only [Bool.false_eq_true, if_false, sub_div, hcancel η hη, hx', hD']

/-- Matching the selected forward query suffices to replay the whole initialization pass. -/
private theorem probe_replay_forward {n : ℕ} (a : Fin B) (k : Fin H) {W V : Weights H d n}
    (hin : ∀ i j, W (.input i j) = V (.input i j))
    (hmat : ∀ j : Fin H, j ≠ k → ∀ i s, W (.middle j i s) = V (.middle j i s))
    (hobs : preact E.φ E.data W (k.val+1) a = preact E.φ E.data V (k.val+1) a)
    (t : ℕ) : preact E.φ E.data W t a = preact E.φ E.data V t a := by
  induction t with
  | zero => exact E.preact_congr_prefix 0 a hin (fun _ h => (Nat.not_lt_zero _ h).elim)
  | succ t ih =>
    by_cases ht : t = k.val
    · simpa only [ht] using hobs
    by_cases hH : t < H
    · let j : Fin H := ⟨t,hH⟩
      have hj : j ≠ k := fun h => ht (congrArg Fin.val h)
      have hW : (fun i s => W (.middle j i s)) = fun i s => V (.middle j i s) :=
        funext₂ (hmat j hj)
      simp only [preact, dif_pos hH, ih]
      exact congrArg (fun M => Ops.linear 1 M _) hW
    · simp only [preact, dif_neg hH]

/-- Above the cut the reverse query is unnecessary, and below it its value suffices. -/
private theorem probe_replay_reverse {n : ℕ} (a : Fin B) (k : Fin H) {W V : Weights H d n}
    (hout : ∀ i, W (.output i) = V (.output i))
    (hmat : ∀ j : Fin H, j ≠ k → ∀ i s, W (.middle j i s) = V (.middle j i s))
    (hf : ∀ t, preact E.φ E.data W t a = preact E.φ E.data V t a)
    (r : ℕ) (hobs : H-k.val ≤ r → upstream E.φ E.data W (H-k.val) a =
      upstream E.φ E.data V (H-k.val) a) :
    upstream E.φ E.data W r a = upstream E.φ E.data V r a := by
  induction r with
  | zero => exact funext hout
  | succ r ih =>
    by_cases hr : r < H
    · let j : Fin H := ⟨H-1-r, by omega⟩
      by_cases hj : j = k
      · have he : H-1-r = k.val := congrArg Fin.val hj
        have h : H-k.val = r+1 := by omega
        simpa only [h] using hobs (by omega)
      have hprev := ih (fun h => hobs (Nat.le_succ_of_le h))
      have hW : (fun i s => W (.middle j i s)) = fun i s => V (.middle j i s) :=
        funext₂ (hmat j hj)
      simp only [upstream, dif_pos hr, hprev, hf]
      exact congrArg (fun M => Ops.linearT 1 M _) hW
    · simp only [upstream, dif_neg hr]

/-- The trained operand on any column factors through the two queries made on the masked column. -/
private theorem probe_replay_operand {n : ℕ} (a b : Fin B) (k : Fin H) (η : ℝ)
    (z z' : Draw H d n)
    (hin : ∀ i j, initial p z (.input i j) = initial p z' (.input i j))
    (hout : ∀ i, initial p z (.output i) = initial p z' (.output i))
    (hmat : ∀ j : Fin H, j ≠ k → ∀ i s, initial p z (.middle j i s) = initial p z' (.middle j i s))
    (hf : preact E.φ E.data (initial p z) (k.val+1) a = preact E.φ E.data (initial p z') (k.val+1) a)
    (hr : upstream E.φ E.data (initial p z) (H-k.val) a = upstream E.φ E.data (initial p z') (H-k.val) a) :
    preact E.φ E.data (E.weights p (singleProbe a η) 1 z) k.val b =
      preact E.φ E.data (E.weights p (singleProbe a η) 1 z') k.val b := by
  have hpre := E.probe_replay_forward a k hin hmat hf
  have hup (r : ℕ) := E.probe_replay_reverse a k hout hmat hpre r (fun _ => hr)
  have hs (t : ℕ) (i : Fin n) : sensitivity E.φ E.data (initial p z) t a i =
      sensitivity E.φ E.data (initial p z') t a i := by
    simp only [sensitivity, hup, hpre]
  apply E.preact_congr_prefix
  · intro i j
    simp only [E.probe_first_weight p, jacobian, hin, hs]
  · intro j hj i s
    have hne : j ≠ k := fun h => (Nat.ne_of_lt hj) (congrArg Fin.val h)
    simp only [E.probe_first_weight p, jacobian, hmat j hne, hs, hpre]

/-- Complete the two matrix queries using only their observed values. -/
private def probeQueryMatrix {n : ℕ} (u g d₀ v : Rows n) (ij : Fin n × Fin n) : ℝ :=
  g ij.1 * u ij.2 + (d₀ ij.1 / (∑ i, d₀ i ^ 2)) * Soundness.perp u v ij.2

/-- The residual of the transported operand is orthogonal to the first query direction. -/
private theorem probe_perp_orthogonal {n : ℕ} (u v : Rows n) (hu : ∑ i, u i ^ 2 = 1) :
    (∑ l, Soundness.perp u v l * u l) = 0 := by
  let c := ∑ l, u l * v l
  calc
    _ = (∑ l, u l * v l) - c * ∑ l, u l ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => by
        change (v l - c * u l) * u l = u l * v l - c * u l ^ 2
        ring
    _ = 0 := by
      rw [hu]
      dsimp only [c]
      ring

/-- The completion preserves both queries even when the reverse operand vanishes. -/
private theorem probe_query_matrix_spec {n : ℕ} (u : Rows n) (hu : ∑ i, u i ^ 2 = 1)
    (A : Fin n × Fin n → ℝ) (d₀ : Rows n) :
    let g := Soundness.rowLin u A
    let v := Soundness.colLin d₀ A
    let C := probeQueryMatrix u g d₀ v
    Soundness.rowLin u C = g ∧ Soundness.colLin d₀ C = v := by
  let g := Soundness.rowLin u A
  let v := Soundness.colLin d₀ A
  let c := ∑ l, u l * v l
  let s := ∑ i, d₀ i ^ 2
  have adj : (∑ i, g i * d₀ i) = c := by
    simp only [g, v, c, Soundness.rowLin, Soundness.colLin, LinearMap.coe_mk,
      AddHom.coe_mk, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  constructor
  · funext i
    change (∑ l, probeQueryMatrix u g d₀ v (i,l) * u l) = g i
    calc
      _ = g i * (∑ l, u l ^ 2) + (d₀ i / s) * ∑ l, Soundness.perp u v l * u l := by
        simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun _ _ => by
          dsimp only [probeQueryMatrix, s]
          ring
      _ = g i := by
        rw [hu, probe_perp_orthogonal u v hu]
        ring
  · funext j
    change (∑ i, probeQueryMatrix u g d₀ v (i,j) * d₀ i) = v j
    by_cases hs : s = 0
    · have hd (i : Fin n) : d₀ i = 0 := by
        have h := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (d₀ i))).1 hs i
          (Finset.mem_univ i)
        exact (pow_eq_zero_iff two_ne_zero).mp h
      change _ = ∑ i, A (i,j) * d₀ i
      simp only [hd, mul_zero, Finset.sum_const_zero]
    · calc
        _ = (∑ i, g i * d₀ i) * u j + (∑ i, d₀ i ^ 2) * (Soundness.perp u v j / s) := by
          simp only [Finset.sum_mul, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun _ _ => by
            dsimp only [probeQueryMatrix, s]
            ring
        _ = v j := by
          rw [adj]
          change c * u j + s * ((v j - c * u j) / s) = v j
          field_simp [hs]
          ring

private abbrev ProbeRest (d n : ℕ) (k : Fin H) :=
  (Fin n → Fin (d+1) → ℝ) × (Programs.Univ.Rest H n k → ℝ)

def probeRestLaw (d n : ℕ) (k : Fin H) : Measure (ProbeRest d n k) :=
  (Limits.weightLaw n (d+1)).prod (Programs.Univ.restLaw (gaussianReal 0 1) H n k)

private def probeJoin {n : ℕ} (k : Fin H) (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) :
    Draw H d n := (r.1, Programs.Univ.join k (fun i j => A (i,j)) r.2)

/-- Reinsert a fresh matrix while retaining every other primitive draw. -/
private theorem probe_join_law (d n : ℕ) (k : Fin H) :
    MeasurePreserving (fun x => probeJoin k x.1 x.2)
      ((probeRestLaw d n k).prod (Programs.stdG (Fin n × Fin n))) (primitiveLaw H (d+1) n) := by
  let u := Programs.Univ.restLaw (gaussianReal 0 1) H n k
  let b := Programs.Univ.blockLaw (gaussianReal 0 1) n
  let v := Limits.weightLaw n (d+1)
  haveI : IsProbabilityMeasure v := by
    dsimp [v, Limits.weightLaw]
    infer_instance
  have hs := (Programs.Univ.measurePreserving_split (n := n) (gaussianReal 0 1) k).symm
    (Programs.Univ.splitEquiv k)
  have hp := hs.comp (Measure.measurePreserving_swap (μ := u) (ν := b))
  have ht := ((MeasurePreserving.id v).prod hp).comp (measurePreserving_prodAssoc v u b)
  have hc := Programs.Univ.measurePreserving_curry (n := n) (gaussianReal 0 1)
  let f (x : ProbeRest d n k × (Fin n × Fin n → ℝ)) : Draw H d n :=
    (x.1.1, (Programs.Univ.splitEquiv k).symm ((fun i j => x.2 (i,j)),x.1.2))
  have h : MeasurePreserving f ((probeRestLaw d n k).prod (Programs.stdG (Fin n × Fin n)))
      (primitiveLaw H (d+1) n) := ht.comp ((MeasurePreserving.id (v.prod u)).prod hc)
  have he : f = fun x => probeJoin k x.1 x.2 := funext fun _ =>
    Prod.ext rfl (Programs.Univ.splitEquiv_symm_apply k _ _)
  exact he ▸ h

/-- The two adaptive operands are measurable readings of the same masked training program. -/
private theorem probe_operands_measurable (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (a b : Fin B) (k : Fin H) (η : ℝ) {n : ℕ} (hn : 0 < n) :
    Measurable (fun z : Draw H d n => sensitivity E.φ E.data (initial p z) (k.val+1) a) ∧
      Measurable (fun z : Draw H d n => fun i =>
        E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) i b) := by
  obtain ⟨A,addr,_,h⟩ := E.probe_history_register p hi hg a k.val (fun l _ => hb.1 l.castSucc)
    (fun _ _ => 0) (fun _ _ _ _ => Blocks.PLx.const 0)
  let read (s : Clip.MuSlot H d B 1 0) (z : Draw H d n) (i : Fin n) :=
    A.P.rows A.K (A.inputs η n 0) z i (addr s)
  have hm (s : Clip.MuSlot H d B 1 0) (i : Fin n) : Measurable (fun z => read s z i) :=
    (measurable_pi_apply _).comp ((measurable_pi_apply i).comp
      ((Programs.OuterRate.measurable_primitive_rows A.P A.K n).comp (measurable_id.prodMk measurable_const)))
  have hpos := (Real.rpow_pos_of_pos (Nat.cast_pos.mpr hn : (0 : ℝ) < n) p.outInit).ne'
  constructor
  · apply measurable_pi_iff.2
    intro i
    convert (hm (.adjoint 0 k.succ a) i).div_const ((n : ℝ)^p.outInit) using 1
    funext z
    obtain ⟨x,hx,_,_,hd,_⟩ := h η n hn z
    change _ = A.P.rows A.K (A.inputs η n 0) z i _ / _
    rw [hx, hd, mul_div_cancel_left₀ _ hpos]
    rfl
  · apply measurable_pi_iff.2
    intro i
    convert hm (.feature 1 k.castSucc b) i using 1
    funext z
    obtain ⟨x,hx,_,_,_,hy⟩ := h η n hn z
    exact ((hx i _).trans (hy i k.castSucc b le_rfl)).symm

abbrev ProbeNoise (d n : ℕ) (k : Fin H) :=
  ((ProbeRest d n k × Rows n) × Rows n) × Rows n

def probeNoiseLaw (d n : ℕ) (k : Fin H) : Measure (ProbeNoise d n k) :=
  let ν := Programs.stdG (Fin n)
  (((probeRestLaw d n k).prod ν).prod ν).prod ν

/-- Add the observed optimizer update to the third matrix response in preactivation units. -/
private def probeSquareRow {n : ℕ} (a : Fin B) (k : Fin H) (η e : ℝ)
    (z : Draw H d n) (y raw : Rows n) (i : Fin n) : Rows 4 :=
  let W := initial p z
  let l := k.succ.castSucc
  let x := E.feature true k.succ W i a
  let D := if k.succ = Fin.last H then z.1 i (Fin.last d)
    else (n : ℝ)^p.outInit * upstream E.φ E.data W (H-k.succ.val) a i
  let h := (n : ℝ)^(-(p.a l+p.b l)) * raw i - η * (n : ℝ)^(-(p.a l+p.c l)) *
    ∑ j, E.Q l 0 (fun _ => -((n : ℝ)^(p.d l-p.a l) * jacobian E.φ E.data W a (.middle k i j))) * y j
  ![x,D,h,h-x/η^e]

/-- The physical square update separates into a normalized matrix response and a row average. -/
private theorem probe_square_sample {n : ℕ} (a b : Fin B) (k : Fin H) (η e : ℝ) (z : Draw H d n) :
    let y (j : Fin n) := E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) j b / η^e
    E.probeSquareRow p a k η e z y (Soundness.rowLin y (fun ij => z.2 (k,ij))) =
      E.probeColumnSample p a b k.succ false η e z := by
  intro y
  let l := k.succ.castSucc
  let V := E.weights p (singleProbe a η) 1 z
  let c := (n : ℝ)^(-(p.a l+p.b l))
  let t := η * (n : ℝ)^(-(p.a l+p.c l))
  let Q (i j : Fin n) := E.Q l 0 (fun _ => -((n : ℝ)^(p.d l-p.a l) *
    jacobian E.φ E.data (initial p z) a (.middle k i j)))
  have hw (i j : Fin n) : V (.middle k i j) = c * z.2 (k,i,j) - t * Q i j :=
    E.probe_first_weight p a η z _
  funext i
  have hh : c * (∑ j, z.2 (k,i,j) * y j) - t * (∑ j, Q i j * y j) =
      preact E.φ E.data V (k.val+1) b i / η^e := by
    simp only [preact, dif_pos k.isLt, Ops.linear_apply, mul_one, hw, Finset.sum_div,
      Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    change c * (z.2 (k,i,j) * (E.φ (preact E.φ E.data V k.val b j) / η^e)) -
      t * (Q i j * (E.φ (preact E.φ E.data V k.val b j) / η^e)) = _
    ring
  let x := E.feature true k.succ (initial p z) i a
  let D := if k.succ = Fin.last H then z.1 i (Fin.last d)
    else (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H-k.succ.val) a i
  let h := preact E.φ E.data V (k.val+1) b i
  change (![x,D,_,_] : Rows 4) = ![x,D,h/η^e,(h-x)/η^e]
  funext j
  fin_cases j
  · rfl
  · rfl
  · exact hh
  · change _ - x / η^e = (h-x)/η^e
    rw [sub_div]
    exact congrArg (fun s => s - x/η^e) hh

/-- Reading the update after conditioning is measurable in its Gaussian responses. -/
private theorem probe_square_read_measurable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ} (hn : 0 < n)
    (hi : p.InitStable) (a : Fin B) (k : Fin H) (η e : ℝ) {z : Ω → Draw H d n}
    {y raw : Ω → Rows n} (hz : Measurable z) (hy : Measurable y) (hr : Measurable raw)
    (hd : Measurable (fun t => sensitivity E.φ E.data (initial p (z t)) (k.val+1) a)) :
    Measurable (fun t => E.probeSquareRow p a k η e (z t) (y t) (raw t)) := by
  let l := k.succ.castSucc
  obtain ⟨P,K,loc,hP⟩ := E.initial_field_program p hi
  let j : BPIndex H B := (.inr ⟨H-k.succ.val, by omega⟩,(0,a))
  have hup (i : Fin n) : Measurable (fun t => (n : ℝ)^p.outInit *
      upstream E.φ E.data (initial p (z t)) (H-k.succ.val) a i) := by
    have hm : Measurable (fun t => P.rows K 0 (z t) i (loc j)) :=
      (measurable_pi_apply _).comp ((measurable_pi_apply i).comp
        ((Programs.OuterRate.measurable_primitive_rows P K n).comp (hz.prodMk measurable_const)))
    convert hm using 1
    exact funext fun t => (hP n hn (z t) i j).symm
  have hφ (s : ℕ) (i : Fin n) := E.activation.diff.continuous.measurable.comp
    ((E.measurable_initial_preact p s a i).comp hz)
  obtain ⟨_,_,hQ⟩ := E.optimizer.regular l 0
  apply measurable_pi_iff.2
  intro i
  have hj (b : Fin n) : Measurable (fun t => jacobian E.φ E.data (initial p (z t)) a (.middle k i b)) :=
    ((measurable_pi_apply i).comp hd).mul (hφ k.val b)
  have hg (b : Fin n) : Measurable (fun t => E.Q l 0 (fun _ =>
      -((n : ℝ)^(p.d l-p.a l) * jacobian E.φ E.data (initial p (z t)) a (.middle k i b)))) :=
    hQ.continuous.measurable.comp (measurable_pi_iff.2 (fun _ => ((hj b).const_mul _).neg))
  have hh := (((measurable_pi_apply i).comp hr).const_mul ((n : ℝ)^(-(p.a l+p.b l)))).sub
    ((Finset.measurable_sum Finset.univ (fun j _ => (hg j).mul ((measurable_pi_apply j).comp hy))).const_mul
      (η * (n : ℝ)^(-(p.a l+p.c l))))
  apply measurable_pi_iff.2
  intro j
  fin_cases j
  · exact hφ (k.val+1) i
  · dsimp only [probeSquareRow, Matrix.cons_val_one, Matrix.cons_val_zero]
    split
    · exact (measurable_pi_apply (Fin.last d)).comp ((measurable_pi_apply i).comp (measurable_fst.comp hz))
    · exact hup i
  · exact hh
  · exact hh.sub ((hφ (k.val+1) i).div_const _)

private def probeDirection {n : ℕ} (a : Fin B) (k : Fin H) (r : ProbeRest d n k) : Rows n :=
  Soundness.unitDir (fun i => E.feature true k.castSucc (initial p (probeJoin k r 0)) i a)

/-- The observed reverse query supplies the regression coefficient of the transported residual. -/
private def probeReverseResponse {n : ℕ} (d₀ v u x ξ ζ : Rows n) (i : Fin n) : ℝ :=
  let s := ∑ j, d₀ j ^ 2
  let dir := Soundness.unitDir d₀
  let r := Soundness.perp u x
  let m := if s = 0 then dir i * ∑ j, ξ j * r j else d₀ i * (∑ j, v j * r j) / s
  let variance := (∑ j, x j ^ 2) - (∑ j, u j * x j) ^ 2
  m + Real.sqrt variance * (ζ i - dir i * ∑ j, dir j * ζ j)

/-- On every positive reverse pivot the drift is determined by the exposed vectors alone. -/
private theorem probe_reverse_response {n : ℕ} (u g d₀ x ξ ζ : Rows n) (hu : ∑ j, u j ^ 2 = 1) :
    let r := Soundness.perp u x
    let v := Soundness.lawVec u g d₀ ξ
    Soundness.lawVec (Soundness.unitDir d₀) ξ r ζ = probeReverseResponse d₀ v u x ξ ζ := by
  intro r v
  let s := ∑ j, d₀ j ^ 2
  let a := ∑ j, g j * d₀ j
  let b := ∑ j, u j * ξ j
  have ho : (∑ j, u j * r j) = 0 :=
    (Finset.sum_congr rfl (fun j _ => mul_comm (u j) (r j))).trans (probe_perp_orthogonal u x hu)
  let t := ∑ j, u j * x j
  have variance : (∑ j, r j ^ 2) = (∑ j, x j ^ 2) - t ^ 2 := by
    calc
      _ = (∑ j, x j ^ 2) - (2*t) * (∑ j, u j * x j) + t^2 * (∑ j, u j ^ 2) := by
        simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by
          change (x j - t*u j)^2 = _
          ring
      _ = _ := by
        rw [hu]
        change _ - (2*t)*t + t^2*1 = _
        ring
  have hv : (∑ j, v j * r j) = Real.sqrt s * ∑ j, ξ j * r j := by
    calc
      _ = a * (∑ j, u j * r j) + Real.sqrt s * (∑ j, ξ j * r j) -
          (Real.sqrt s * b) * (∑ j, u j * r j) := by
        simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun j _ => by
          change (u j * a + Real.sqrt s * (ξ j - u j * b)) * r j = _
          ring
      _ = _ := by
        rw [ho]
        ring
  funext i
  by_cases hs : s = 0
  · change _ + Real.sqrt (∑ j, r j ^ 2) * _ = (if s = 0 then _ else _) + _
    rw [if_pos hs, variance]
  · have hpos : 0 < s := lt_of_le_of_ne (Finset.sum_nonneg fun j _ => sq_nonneg (d₀ j)) (Ne.symm hs)
    have hσ := Real.sqrt_pos.2 hpos
    have hdrift : Soundness.unitDir d₀ i * (∑ j, ξ j * r j) = d₀ i * (∑ j, v j * r j) / s := by
      calc
        _ = d₀ i * (Real.sqrt s * ∑ j, ξ j * r j) / (Real.sqrt s)^2 := by
          change (if s = 0 then _ else d₀ i / Real.sqrt s) * _ = _
          rw [if_neg hs]
          field_simp [hσ.ne']
        _ = _ := by rw [Real.sq_sqrt hpos.le, hv]
    change _ + Real.sqrt (∑ j, r j ^ 2) * _ =
      (if s = 0 then _ else d₀ i * (∑ j, v j * r j) / s) + _
    rw [if_neg hs, variance]
    exact congrArg (fun h => h + _) hdrift

/-- Reconstruct the empirical rows from the past and three independent normal vectors. -/
def probeSquareSim {n : ℕ} (a : Fin B) (k : Fin H) (η e : ℝ)
    (D : ProbeRest d n k × Rows n → Rows n) (Y : (ProbeRest d n k × Rows n) × Rows n → Rows n)
    (q : ProbeNoise d n k) : Fin n → Rows 4 :=
  let r := q.1.1.1
  let g := q.1.1.2
  let u := E.probeDirection p a k r
  let v := Soundness.lawVec u g (D (r,g)) q.1.2
  let x := Y ((r,g),v)
  let raw := fun i => (∑ j, u j * x j) * g i +
    probeReverseResponse (D (r,g)) v u x q.1.2 q.2 i
  E.probeSquareRow p a k η e (probeJoin k r (probeQueryMatrix u g 0 0)) x raw

/-- Replaying one hidden matrix gives the exact finite-width law of its third use. -/
theorem probe_hidden_queries (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a b : Fin B) (k : Fin H) (η e : ℝ) {n : ℕ} (hn : 0 < n) :
    let μ := probeRestLaw d n k
    let ν := Programs.stdG (Fin n)
    let u := E.probeDirection p a k (n := n)
    let d₀ (z : Draw H d n) := sensitivity E.φ E.data (initial p z) (k.val+1) a
    let y (z : Draw H d n) (i : Fin n) :=
      E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) i b / η^e
    ∃ (D : ProbeRest d n k × Rows n → Rows n) (Y : (ProbeRest d n k × Rows n) × Rows n → Rows n),
      Measurable D ∧ Measurable Y ∧
      (∀ r A,
        let g := Soundness.rowLin (u r) A
        let z := probeJoin k r A
        let v := Soundness.colLin (d₀ z) A
        D (r,g) = d₀ z ∧ Y ((r,g),v) = y z) ∧
      (μ.prod (Programs.stdG (Fin n × Fin n))).map (fun x =>
        let z := probeJoin k x.1 x.2
        let g := Soundness.rowLin (u x.1) x.2
        (((x.1,g),Soundness.colLin (d₀ z) x.2),Soundness.rowLin (y z) x.2)) =
      (((μ.prod ν).prod ν).prod ν).map (fun q =>
        let r := q.1.1.1
        let g := q.1.1.2
        let v := Soundness.lawVec (u r) g (D (r,g)) q.1.2
        let x := Y ((r,g),v)
        (((r,g),v),fun i => (∑ j, u r j * x j) * g i +
          Soundness.lawVec (Soundness.unitDir (D (r,g))) q.1.2 (Soundness.perp (u r) x) q.2 i)) ∧
      Measurable (E.probeColumnSample p a b k.succ false η e (n := n)) ∧
      Measurable (E.probeSquareSim p a k η e D Y) ∧
      (primitiveLaw H (d+1) n).map (E.probeColumnSample p a b k.succ false η e) =
        (probeNoiseLaw d n k).map (E.probeSquareSim p a k η e D Y) := by
  intro μ ν u d₀ y
  haveI : IsProbabilityMeasure μ := by
    dsimp [μ, probeRestLaw, Limits.weightLaw]
    infer_instance
  let W (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) := initial p (probeJoin k r A)
  let x (r : ProbeRest d n k) (i : Fin n) := E.feature true k.castSucc (W r 0) i a
  let c := (n : ℝ)^(-(p.a k.succ.castSucc + p.b k.succ.castSucc))
  have off (r : ProbeRest d n k) (A C : Fin n × Fin n → ℝ) (j : Fin H) (hj : j ≠ k) (i s : Fin n) :
      W r A (.middle j i s) = W r C (.middle j i s) := by
    simp [W, initial, Edge.noise, probeJoin, Programs.Univ.join, hj]
  have atCut (r : ProbeRest d n k) (A : Fin n × Fin n → ℝ) (i j : Fin n) :
      W r A (.middle k i j) = c * A (i,j) := by
    simp [W, initial, Edge.noise, Edge.layer, probeJoin, Programs.Univ.join, c]
  have hu1 (r) : ∑ j, u r j ^ 2 = 1 := Soundness.sum_sq_unitDir hn _
  have fw (r) (A : Fin n × Fin n → ℝ) (i : Fin n) :
      preact E.φ E.data (W r A) (k.val+1) a i =
        c * Real.sqrt (∑ j, x r j ^ 2) * Soundness.rowLin (u r) A i := by
    have hp := E.preact_congr_prefix (U := W r A) (V := W r 0) k.val a
      (fun _ _ => rfl) (fun j hj => off r A 0 j (fun h => (Nat.ne_of_lt hj) (congrArg Fin.val h)))
    simp only [preact, dif_pos k.isLt, Ops.linear_apply, mul_one, atCut, hp]
    change (∑ j, (c * A (i,j)) * x r j) = _ * ∑ j, A (i,j) * u r j
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    have hx : x r j = Real.sqrt (∑ j, x r j ^ 2) * u r j := Soundness.eq_sqrt_mul_unitDir (x r) j
    linear_combination (c * A (i,j)) * hx
  have sameFw (r) {A C : Fin n × Fin n → ℝ} (h : Soundness.rowLin (u r) A = Soundness.rowLin (u r) C) :
      preact E.φ E.data (W r A) (k.val+1) a = preact E.φ E.data (W r C) (k.val+1) a := by
    funext i
    rw [fw, fw, h]
  have sameUp (r) {A C : Fin n × Fin n → ℝ} (h : Soundness.rowLin (u r) A = Soundness.rowLin (u r) C) :
      upstream E.φ E.data (W r A) (H-(k.val+1)) a = upstream E.φ E.data (W r C) (H-(k.val+1)) a := by
    have hpre := E.probe_replay_forward (W := W r A) (V := W r C) a k (fun _ _ => rfl) (off r A C)
      (sameFw r h)
    exact E.probe_replay_reverse (W := W r A) (V := W r C) a k (fun _ => rfl) (off r A C) hpre (H-(k.val+1))
      (fun h => by
        have := k.isLt
        omega)
  have sameD (r) {A C : Fin n × Fin n → ℝ} (h : Soundness.rowLin (u r) A = Soundness.rowLin (u r) C) :
      d₀ (probeJoin k r A) = d₀ (probeJoin k r C) := by
    funext i
    change upstream E.φ E.data (W r A) _ a i * _ = upstream E.φ E.data (W r C) _ a i * _
    rw [sameUp r h, sameFw r h]
  have bw (r) (A : Fin n × Fin n → ℝ) (i : Fin n) :
      upstream E.φ E.data (W r A) (H-k.val) a i = c * Soundness.colLin (d₀ (probeJoin k r A)) A i := by
    have hk := k.isLt
    have hrev : H-k.val = (H-(k.val+1))+1 := by omega
    have hidx : (⟨H-1-(H-(k.val+1)), by omega⟩ : Fin H) = k := Fin.ext (by
      dsimp only
      omega)
    simp only [hrev, upstream, dif_pos (show H-(k.val+1) < H by omega), Ops.linearT_apply,
      mul_one, hidx, atCut, show H-(H-(k.val+1)) = k.val+1 by omega,
      Soundness.colLin, LinearMap.coe_mk, AddHom.coe_mk]
    change (∑ j, _) = c * ∑ j, _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    change (_ * _) * (c * _) = c * (_ * (_ * _))
    ring
  let C (s : ProbeRest d n k × Rows n) := probeQueryMatrix (u s.1) s.2 0 0
  let D (s : ProbeRest d n k × Rows n) := d₀ (probeJoin k s.1 (C s))
  let M (t : (ProbeRest d n k × Rows n) × Rows n) := probeQueryMatrix (u t.1.1) t.1.2 (D t.1) t.2
  let Y (t : (ProbeRest d n k × Rows n) × Rows n) := y (probeJoin k t.1.1 (M t))
  have hj := (probe_join_law d n k).measurable
  have hu : Measurable u := measurable_pi_iff.2 (Soundness.measurable_unitDir (fun i =>
    E.activation.diff.continuous.measurable.comp ((E.measurable_initial_preact p k.val a i).comp
      (hj.comp (measurable_id.prodMk measurable_const)))))
  have cm {Ω : Type} [MeasurableSpace Ω] {u' g d' v : Ω → Rows n} (h₁ : Measurable u')
      (h₂ : Measurable g) (h₃ : Measurable d') (h₄ : Measurable v) :
      Measurable (fun s => probeQueryMatrix (u' s) (g s) (d' s) (v s)) := by
    apply measurable_pi_iff.2
    intro ij
    have hp := (measurable_pi_apply ij.2).comp (Soundness.measurable_perp h₁ h₄)
    exact (((measurable_pi_apply ij.1).comp h₂).mul ((measurable_pi_apply ij.2).comp h₁)).add
      ((((measurable_pi_apply ij.1).comp h₃).div (Finset.measurable_sum _ fun i _ =>
        ((measurable_pi_apply i).comp h₃).pow_const 2)).mul hp)
  obtain ⟨hd,hy⟩ := E.probe_operands_measurable p hi hg hb a b k η hn
  have hmD : Measurable D := hd.comp (hj.comp (measurable_fst.prodMk
    (cm (hu.comp measurable_fst) measurable_snd measurable_const measurable_const)))
  have hM : Measurable M := cm (hu.comp (measurable_fst.comp measurable_fst))
    (measurable_snd.comp measurable_fst) (hmD.comp measurable_fst) measurable_snd
  have hmY : Measurable Y := measurable_pi_iff.2 fun i => (((measurable_pi_apply i).comp hy).div_const
    (η^e)).comp (hj.comp ((measurable_fst.comp measurable_fst).prodMk hM))
  have replay (r) (A : Fin n × Fin n → ℝ) :
      let g := Soundness.rowLin (u r) A
      let v := Soundness.colLin (d₀ (probeJoin k r A)) A
      D (r,g) = d₀ (probeJoin k r A) ∧ Y ((r,g),v) = y (probeJoin k r A) := by
    intro g v
    have hzero : Soundness.colLin (0 : Rows n) A = 0 := by
      funext i
      simp [Soundness.colLin]
    have hC := (probe_query_matrix_spec (u r) (hu1 r) A 0).1
    rw [hzero] at hC
    have hD : D (r,g) = d₀ (probeJoin k r A) := sameD r hC
    let A' := M ((r,g),v)
    have hM' : A' = probeQueryMatrix (u r) g (d₀ (probeJoin k r A)) v := by
      change probeQueryMatrix _ _ (D (r,g)) _ = _
      rw [hD]
    obtain ⟨h₁,h₂⟩ := probe_query_matrix_spec (u r) (hu1 r) A (d₀ (probeJoin k r A))
    rw [← hM'] at h₁ h₂
    have hr : upstream E.φ E.data (W r A') (H-k.val) a = upstream E.φ E.data (W r A) (H-k.val) a := by
      funext i
      rw [bw, bw, sameD r h₁, h₂]
    have htrained := E.probe_replay_operand p a b k η (probeJoin k r A') (probeJoin k r A)
      (fun _ _ => rfl) (fun _ => rfl) (off r A' A) (sameFw r h₁) hr
    exact ⟨hD, funext fun i => congrArg (fun h : Fin n → ℝ => E.φ (h i) / η^e) htrained⟩
  let obs (s : ProbeRest d n k × (Fin n × Fin n → ℝ)) :=
    let z := probeJoin k s.1 s.2
    (((s.1, Soundness.rowLin (u s.1) s.2),Soundness.colLin (d₀ z) s.2),Soundness.rowLin (y z) s.2)
  let sim (q : ProbeNoise d n k) :=
    let s := q.1.1
    let v := Soundness.lawVec (u s.1) s.2 (D s) q.1.2
    let x := Y (s,v)
    (((s,v),fun i => (∑ j, u s.1 j * x j) * s.2 i +
      Soundness.lawVec (Soundness.unitDir (D s)) q.1.2 (Soundness.perp (u s.1) x) q.2 i))
  have law : (μ.prod (Programs.stdG (Fin n × Fin n))).map obs = (probeNoiseLaw d n k).map sim := by
    refine Eq.trans ?_ (Soundness.gaussLayerT2 μ u hu hu1 D hmD Y hmY)
    apply congrArg (Measure.map · _)
    funext ⟨r,A⟩
    let g := Soundness.rowLin (u r) A
    have h := replay r A
    change (((r,g),Soundness.colLin (d₀ _) A),Soundness.rowLin (y _) A) =
      (((r,g),Soundness.colLin (D (r,g)) A),Soundness.rowLin (Y ((r,g),Soundness.colLin (D (r,g)) A)) A)
    rw [h.1, h.2]
  refine ⟨D,Y,hmD,hmY,replay,law,?_⟩
  let Z (s : ProbeRest d n k × Rows n) := probeJoin k s.1 (C s)
  have hZ : Measurable Z := hj.comp (measurable_fst.prodMk
    (cm (hu.comp measurable_fst) measurable_snd measurable_const measurable_const))
  let read (t : ProbeNoise d n k) := E.probeSquareRow p a k η e (Z t.1.1) (Y t.1) t.2
  have hmread : Measurable read := E.probe_square_read_measurable p hn hi a k η e
    (hZ.comp (measurable_fst.comp measurable_fst)) (hmY.comp measurable_fst) measurable_snd
    (hmD.comp (measurable_fst.comp measurable_fst))
  have hobs : Measurable obs := by
    have hy' : Measurable y := measurable_pi_iff.2 fun i => ((measurable_pi_apply i).comp hy).div_const _
    have hd' := hd.comp hj
    have hx' := hy'.comp hj
    have hu' : Measurable (fun s : ProbeRest d n k × (Fin n × Fin n → ℝ) => u s.1) :=
      hu.comp measurable_fst
    have hA (i j : Fin n) : Measurable (fun s : ProbeRest d n k × (Fin n × Fin n → ℝ) => s.2 (i,j)) :=
      (measurable_pi_apply (i,j)).comp measurable_snd
    refine ((measurable_fst.prodMk (measurable_pi_iff.2 (fun i => ?_))).prodMk
      (measurable_pi_iff.2 (fun j => ?_))).prodMk (measurable_pi_iff.2 (fun i => ?_))
    · change Measurable (fun s : ProbeRest d n k × (Fin n × Fin n → ℝ) => ∑ j, s.2 (i,j) * u s.1 j)
      exact Finset.measurable_sum _ fun j _ => (hA i j).mul ((measurable_pi_apply j).comp hu')
    · change Measurable (fun s : ProbeRest d n k × (Fin n × Fin n → ℝ) =>
        ∑ i, s.2 (i,j) * d₀ (probeJoin k s.1 s.2) i)
      exact Finset.measurable_sum _ fun i _ => (hA i j).mul ((measurable_pi_apply i).comp hd')
    · change Measurable (fun s : ProbeRest d n k × (Fin n × Fin n → ℝ) =>
        ∑ j, s.2 (i,j) * y (probeJoin k s.1 s.2) j)
      exact Finset.measurable_sum _ fun j _ => (hA i j).mul ((measurable_pi_apply j).comp hx')
  have hsim : Measurable sim := by
    let s (q : ProbeNoise d n k) := q.1.1
    have hs : Measurable s := measurable_fst.comp measurable_fst
    have h₁ := hu.comp (measurable_fst.comp hs)
    have h₂ := hmD.comp hs
    have hv := Soundness.measurable_lawVec h₁ (measurable_snd.comp hs) h₂ (measurable_snd.comp measurable_fst)
    have hx := hmY.comp (hs.prodMk hv)
    have hout := Soundness.measurable_lawVec ((Soundness.measurable_unitDir_Y hmD).comp hs)
      (measurable_snd.comp measurable_fst) (Soundness.measurable_perp h₁ hx) measurable_snd
    refine (hs.prodMk hv).prodMk (measurable_pi_iff.2 fun i => ?_)
    exact ((Finset.measurable_sum _ fun j _ => (((measurable_pi_apply j).comp h₁).mul
      ((measurable_pi_apply j).comp hx))).mul ((measurable_pi_apply i).comp (measurable_snd.comp hs))).add
      ((measurable_pi_apply i).comp hout)
  have he (s : ProbeRest d n k × (Fin n × Fin n → ℝ)) :
      read (obs s) = E.probeColumnSample p a b k.succ false η e (probeJoin k s.1 s.2) := by
    rcases s with ⟨r,A⟩
    let z := probeJoin k r A
    let g := Soundness.rowLin (u r) A
    have h0 : Soundness.colLin (0 : Rows n) A = 0 := by
      funext i
      simp [Soundness.colLin]
    have hC := (probe_query_matrix_spec (u r) (hu1 r) A 0).1
    rw [h0] at hC
    have hf := E.probe_replay_forward (W := W r (C (r,g))) (V := W r A) a k (fun _ _ => rfl)
      (off r (C (r,g)) A) (sameFw r hC)
    have hD := sameD r hC
    have hB := sameUp r hC
    have hJ (i j : Fin n) : jacobian E.φ E.data (initial p (Z (r,g))) a (.middle k i j) =
        jacobian E.φ E.data (initial p z) a (.middle k i j) :=
      congrArg₂ (· * ·) (congrFun hD i) (congrArg E.φ (congrFun (hf k.val) j))
    have hx (i : Fin n) : E.feature true k.succ (initial p (Z (r,g))) i a =
        E.feature true k.succ (initial p z) i a := congrArg E.φ (congrFun (hf k.succ.val) i)
    have hup : upstream E.φ E.data (initial p (Z (r,g))) (H-k.succ.val) a =
        upstream E.φ E.data (initial p z) (H-k.succ.val) a := hB
    have hv := (replay r A).2
    change E.probeSquareRow p a k η e (Z (r,g)) (Y ((r,g),Soundness.colLin (d₀ z) A))
      (Soundness.rowLin (y z) A) = _
    rw [hv, ← E.probe_square_sample p]
    have hA : (fun ij : Fin n × Fin n => z.2 (k,ij)) = A := by
      funext ij
      simp [z, probeJoin, Programs.Univ.join]
    change E.probeSquareRow p a k η e (Z (r,g)) (y z) (Soundness.rowLin (y z) A) =
      E.probeSquareRow p a k η e z (y z) (Soundness.rowLin (y z) (fun ij => z.2 (k,ij)))
    rw [hA]
    funext i
    simp only [probeSquareRow, hx, hup, hJ]
    rfl
  have raw : Measurable (E.probeColumnSample p a b k.succ false η e (n := n)) := by
    let split (z : Draw H d n) : ProbeRest d n k × (Fin n × Fin n → ℝ) :=
      ((z.1,fun j => z.2 j.val),fun ij => z.2 (k,ij))
    have hm : Measurable split := by
      dsimp only [split]
      fun_prop
    convert hmread.comp (hobs.comp hm) using 1
    funext z
    have hz : probeJoin k (split z).1 (split z).2 = z := by
      refine Prod.ext ?_ ?_
      · rfl
      funext ⟨j,i,b⟩
      by_cases h : j = k <;> simp [split, probeJoin, Programs.Univ.join, h]
    exact (he (split z) |>.trans (congrArg _ hz)).symm
  have hsimeq : read ∘ sim = E.probeSquareSim p a k η e D Y := by
    funext q
    dsimp only [Function.comp_apply, read, sim, probeSquareSim, Z, C]
    rw [probe_reverse_response _ _ _ _ _ _ (hu1 q.1.1.1)]
  refine ⟨raw,hsimeq ▸ hmread.comp hsim,?_⟩
  rw [← (probe_join_law d n k).map_eq, Measure.map_map raw hj]
  have eq' := congrArg (Measure.map read) law
  rw [Measure.map_map hmread hobs, Measure.map_map hmread hsim, hsimeq] at eq'
  exact (congrArg (Measure.map · _) (funext fun s => (he s).symm)).trans eq'

end Experiment
end TensorEngine.TP4bLimits
