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
import TensorEngine.Proofs.TP4bLimits.Dichotomy.ProbeSim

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

/-- Disintegrate the finite-rate rows and identify the leading preactivation [TP4b:3207–3218]. -/
private theorem probe_column_kets (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (l : Fin (H+1)) (hl : ∃ j ≤ l, p.radius j.castSucc = 0)
    (prev : ∀ k : Fin (H+1), k.val + 1 = l.val → (∃ j ≤ k, p.radius j.castSucc = 0) →
      E.ProbeOverlap p δ a k) :
    ∃ R : ProbeRow, (R.σ = E.initDeviation a l.val ∧ (l = Fin.last H → R.τ = 1) ∧
        match R.drive with
        | .active bar => p.radius l.castSucc = 0 ∧
            ∀ x, bar.q x = -E.Q l.castSucc 0 (fun _ => -(R.τ * x))
        | .inactive _ _ _ _ => 0 < p.radius l.castSucc) ∧
      ∀ post b, ∃ T : E.ProbeColumnKets p a b l post (probeColumnPower p δ l post),
        b = a → R.realizes E.φ δ (probePower p δ l) post T.half := by
  classical
  let q := probePower p δ l
  have hq : 0 < q := by
    obtain ⟨j,hjl,hj⟩ := hl
    unfold q probePower
    apply Finset.sum_pos'
    · intro i _
      split_ifs
      · exact pow_nonneg hδ.1.le _
      · exact le_rfl
    · exact ⟨j, Finset.mem_univ j, by rw [if_pos ⟨hjl,hj⟩]; exact pow_pos hδ.1 _⟩
  let energy (k : ℕ) := ∏ m ∈ Finset.Icc k H, E.slopeEnergy a m
  have henergy (k : ℕ) : 0 < energy k := Finset.prod_pos fun m _ => E.slopeEnergy_pos a ha m
  let τ := Real.sqrt (energy (l.val+1))
  have hτ : 0 < τ := Real.sqrt_pos.2 (henergy _)
  have hlast (h : l = Fin.last H) : τ = 1 := by
    simp [τ, energy, h, Finset.Icc_eq_empty_of_lt (Nat.lt_succ_self H)]
  obtain ⟨bar,hbar,hsum⟩ := E.probe_input_bar a ha hτ
  have correction (hn : p.radius l.castSucc ≠ 0) : ∃ α : ℝ, 0 < α ∧
      ∃ j : Fin H, j.val+1 = l.val ∧
        ProbeMoment (E.probeTransposeSlope p a j τ) (probePower p δ j.castSucc) α := by
    obtain ⟨j,hjl,hj⟩ := hl
    have hne : j ≠ l := fun he => hn (he ▸ hj)
    have hlt : j.val < l.val := (show j < l from lt_of_le_of_ne hjl hne)
    let k : Fin H := ⟨l.val-1, by have := l.isLt; omega⟩
    have hk : k.val+1 = l.val := by dsimp [k]; omega
    have hjk : j ≤ k.castSucc := by change j.val ≤ l.val-1; omega
    obtain ⟨c,hc,hm⟩ := prev k.castSucc hk ⟨j,hjk,hj⟩ true
    exact ⟨_, div_pos (mul_pos hτ hc) (henergy (k.val+1)), k, hk,
      E.probe_transpose_moment p hi a k τ hm (henergy (k.val+1))⟩
  choose α hα hcor using correction
  choose readout hread using fun b η (F : Rows 4 → ℝ) (hF : Blocks.PLx F) =>
    E.probe_column_pre_readout p hi hg hb a b l η (q/δ) F hF
  let moment (b : Fin B) (η : ℝ) (F : Rows 4 → ℝ) (hF : Blocks.PLx F) :=
    let C := readout b η F hF
    C.P.encoded.ketAvg (fun w => w C.coord) (C.center η)
  have width (b : Fin B) (η : ℝ) (F : Rows 4 → ℝ) (hF : Blocks.PLx F) :
      Vanishes (fun n z => (∑ i, F (E.probeColumnSample p a b l false η (q/δ) z i)) / n -
        moment b η F hF) := by
    let C := readout b η F hF
    filter_upwards [probeEval_ae C η] with z hz
    have ht : Tendsto (fun n => C.probeEval η n (z n) - moment b η F hF) atTop (𝓝 0) := by
      change Tendsto (fun n => C.probeEval η n (z n) -
        C.P.encoded.ketAvg (fun w => w C.coord) (C.center η)) atTop (𝓝 0)
      simpa only [sub_self] using hz.sub_const (C.P.encoded.ketAvg (fun w => w C.coord) (C.center η))
    refine ht.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact congrArg (fun v => v - moment b η F hF) (hread b η F hF n hn (z n))
  let row (A : ProbeBar) (β γ : ℝ) : ProbeRow :=
    ⟨E.initDeviation a l.val, τ, E.initDeviation_pos a ha l.val, hτ,
      if l = 0 then .active bar else if h : p.radius l.castSucc = 0 then .active A
      else .inactive β γ (α h) (hα h)⟩
  let inputRows (R : ProbeRow) (T : Bool → ProbeKetPath) : Prop :=
    ∀ (v : Bool) (w : Rows 3), ∀ᶠ η : ℝ in atTop,
      let sign : ℝ := if v then 1 else -1
      let h₀ := R.σ * w 0
      let h := h₀ + η * R.pre E.φ sign w
      (T v).row η w = ![E.φ h₀, R.τ*(sign*|w 2|), h/η, (h-E.φ h₀)/η]
  have hzero (h : l = 0) : p.radius l.castSucc = 0 := by
    obtain ⟨j,hjl,hj⟩ := hl
    have he : j = l := le_antisymm hjl (by rw [h]; exact Fin.zero_le _)
    simpa only [he] using hj
  have inputPower (hz : l = 0) : q/δ = 1 := by
    have hqd : q = δ := by
      change (∑ j : Fin (H+1), if j ≤ l ∧ p.radius j.castSucc = 0
        then δ^(l.val+1-j.val) else 0) = δ
      rw [Finset.sum_eq_single l]
      · simp [hzero hz]
      · intro i _ hil
        exact if_neg fun h => hil (le_antisymm h.1 (by rw [hz]; exact Fin.zero_le _))
      · simp
    rw [hqd, div_self hδ.1.ne']
  obtain ⟨A,β,γ,hA,raw⟩ : ∃ (A : ProbeBar) (β γ : ℝ),
      (l ≠ 0 → p.radius l.castSucc = 0 → ∀ x, A.q x = -E.Q l.castSucc 0 (fun _ => -(τ*x))) ∧
      ∀ b, ∃ U : ProbeKetPath,
        (∀ η, 0 < η → ∀ F : Rows 4 → ℝ, ∀ hF : Blocks.PLx F,
          Integrable (fun w => F (U.row η w)) (Programs.stdPi 3) ∧
          moment b η F hF = ∫ w, F (U.row η w) ∂Programs.stdPi 3) ∧
        (b = a → if l = 0 then inputRows (row A β γ) U.fold
          else (row A β γ).realizes E.φ δ q false U.fold) := by
    by_cases hz : l = 0
    · have hrad := hzero hz
      have hp := inputPower hz
      subst l
      refine ⟨bar,0,0,fun hn => (hn rfl).elim,fun b => ?_⟩
      obtain ⟨U,hI,hU⟩ := E.probe_input_kets p hi hg a b hrad
      refine ⟨U,?_,fun hab => ?_⟩
      · intro η hη F hF
        obtain ⟨ht,hu⟩ := hI η hη F hF
        have hw := width b η F hF
        rw [hp] at hw
        obtain ⟨z,hz₁,hz₂⟩ := ((tends_of_vanishes_sub hw).and (tends_of_vanishes_sub hu)).exists
        exact ⟨ht,tendsto_nhds_unique hz₁ hz₂⟩
      · simp only [if_pos rfl]
        intro v w
        let R := row bar 0 0
        let u := E.initDeviation a 0 * w 0
        let sign : ℝ := if v then 1 else -1
        let D := τ*(sign*|w 2|)
        have hd : R.pre E.φ sign w = E.probeInputSlope a a u D := by
          change bar.eval (deriv E.φ u * (sign*|w 2|)) = _
          rw [hsum, probeInputSlope]
          apply Finset.sum_congr rfl
          intro j _
          rw [hbar, show τ*((deriv E.φ u * (sign*|w 2|))*E.data a j) =
            (D * deriv E.φ u)*E.data a j by dsimp [D]; ring]
        filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
        change U.row η (probeFold v w) = ![E.φ u,D,(u+η*R.pre E.φ sign w)/η,
          (u+η*R.pre E.φ sign w-E.φ u)/η]
        rw [hU hab, probeFold_coords, hd]
        let s := E.probeInputSlope a a u D
        funext j
        fin_cases j
        · rfl
        · rfl
        · change η⁻¹*u+s = (u+η*s)/η
          field_simp [hη.ne'] <;> ring
        · change η⁻¹*(u-E.φ u)+s = (u+η*s-E.φ u)/η
          field_simp [hη.ne'] <;> ring
    · have hlpos : 0 < l.val := by
        have hn : l.val ≠ 0 := fun h => hz (Fin.ext h)
        omega
      let k : Fin H := ⟨l.val-1, by have := l.isLt; omega⟩
      have hk : k.val+1 = l.val := by dsimp [k]; omega
      let σ := E.initDeviation a l.val
      have hσ : 0 < σ := E.initDeviation_pos a ha _
      choose cross energy' hcs hgram using fun b η =>
        E.probe_operand_gram p hi hg hb a b k η (q/δ)
      have hk' : k.succ = l := Fin.ext hk
      have forward (hn : p.radius l.castSucc ≠ 0) :
          ∃ t₀, 0 < t₀ ∧ Tendsto (cross a) atTop (𝓝 t₀) := by
        have he : q/δ = probePower p δ k.castSucc := by
          change probePower p δ l / δ = _
          rw [← hk']
          exact probe_inactive_power p hδ.1.ne' k (by simpa only [hk'] using hn)
        obtain ⟨i,hil,hi₀⟩ := hl
        have hne : i ≠ l := fun h => hn (h ▸ hi₀)
        have hlt : i.val < l.val := lt_of_le_of_ne hil hne
        have hik : i ≤ k.castSucc := show i.val ≤ k.val by omega
        obtain ⟨t₀,ht₀,m,hm,hm'⟩ := prev k.castSucc hk ⟨i,hik,hi₀⟩ false
        refine ⟨t₀,ht₀,?_⟩
        rw [← he] at hm'
        apply hm'.congr'
        filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
        obtain ⟨z,hr,hxy,hy⟩ := ((tends_of_vanishes_sub (hm η hη)).and (hgram a η)).exists
        refine tendsto_nhds_unique ?_ hxy
        apply (hr.div_const (η^(q/δ))).congr'
        apply Eventually.of_forall
        intro n
        let X := E.feature true k.castSucc (initial p (z n))
        let Y := E.feature true k.castSucc (E.weights p (singleProbe a η) 1 (z n))
        change ((∑ i, X i a * Y i a) / n) / η^(q/δ) = (∑ i, X i a * (Y i a / η^(q/δ))) / n
        rw [div_right_comm, Finset.sum_div]
        exact congrArg (fun v : ℝ => v / n) (Finset.sum_congr rfl fun _ _ => mul_div_assoc _ _ _)
      choose tSel htSel htend using forward
      let β := if hn : p.radius l.castSucc ≠ 0 then tSel hn / σ^2 else 0
      let crossLimit (b : Fin B) (t : ℝ) :=
        if h : b = a ∧ p.radius l.castSucc ≠ 0 then tSel h.2 else t
      let spread (t s : ℝ) := Real.sqrt (s-(t/σ)^2)
      let init (w : Rows 3) : Rows 2 := ![σ*w 0,τ*w 2]
      let value (t s : ℝ) (g : Rows 2 → ℝ) (w : Rows 3) :=
        (t/σ)*w 0 + spread t s*w 1 + g (init w)
      let read (η : ℝ) (g : Rows 2 → ℝ) (u : Rows 3) : Rows 4 :=
        let x := E.φ (u 0)
        let h := u 1 + g ![u 0,u 2]
        ![x,u 2,h,h-x/η^(q/δ)]
      let xy (u : Rows 4) := u 0*(u 2*u 3)
      let yy (u : Rows 4) := (u 2*u 3)^2
      let cov (W : Rows 3 → Rows 4) := ∫ w, xy (W w) ∂Programs.stdPi 3
      let size (W : Rows 3 → Rows 4) := ∫ w, yy (W w) ∂Programs.stdPi 3
      let gate (v : Rows 6) := v 1 * deriv E.φ (v 0)
      let kernel (v : Rows 6) := (gate v * (v 3*(v 4*v 5))) / energy l.val +
        if p.radius l.castSucc = 0 then -E.Q l.castSucc 0 (fun _ => -(gate v*v 2)) * v 4 else 0
      let shift (W : Rows 3 → Rows 4) (u : Rows 2) :=
        ∫ w, kernel (Fin.append u (W w)) ∂Programs.stdPi 3
      choose D Y hD hY replay queries hsample hsim simLaw using
        fun (b : Fin B) (η : ℝ) (n : ℕ) (hn : 0 < n) =>
          E.probe_hidden_queries p hi hg hb a b k η (q/δ) hn
      let sim (b : Fin B) (η : ℝ) (n : ℕ) : ProbeNoise d n k → Fin n → Rows 4 :=
        if hn : 0 < n then E.probeSquareSim p a k η (q/δ) (D b η n hn) (Y b η n hn) else 0
      haveI (n : ℕ) : IsProbabilityMeasure (probeNoiseLaw d n k) := by
        dsimp [probeNoiseLaw, probeRestLaw, Limits.weightLaw, Programs.stdG]
        infer_instance
      let mean (F : Rows 4 → ℝ) {n : ℕ} (v : Fin n → Rows 4) := (∑ i, F (v i)) / n
      have simWidth (b : Fin B) (η : ℝ) (F : Rows 4 → ℝ) (hF : Blocks.PLx F) :
          Programs.CvP (fun n => probeNoiseLaw d n k) (fun n z => mean F (sim b η n z))
            (moment b η F hF) := by
        let m := moment b η F hF
        have hFm : Measurable F := by
          obtain ⟨_,_,hpl⟩ := hF
          exact hpl.continuous.measurable
        intro ε hε
        let bad (n : ℕ) := {v : Fin n → Rows 4 | ε ≤ |mean F v - m|}
        have hm (n : ℕ) : MeasurableSet (bad n) := measurableSet_le measurable_const
          (((Finset.measurable_sum _ fun i _ => hFm.comp
            (measurable_pi_apply i)).div_const (n : ℝ)).sub_const m).abs
        let S (n : ℕ) := E.probeColumnSample p a b k.succ false η (q/δ) (n := n)
        have hmS (n : ℕ) : Measurable (S n) := by
          cases n with
          | zero => exact measurable_pi_iff.2 Fin.elim0
          | succ n => exact hsample b η _ (Nat.succ_pos n)
        have hw : Tendsto (fun n => (primitiveLaw H (d+1) n) ((S n) ⁻¹' bad n)) atTop (𝓝 0) := by
          apply ProgramsAS.tendsto_zero_of_ae_eventually (widthLaw H d) (fun n z => z n)
            (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).measurable)
            (fun n => (measurePreserving_eval_infinitePi (primitiveLaw H (d+1)) n).map_eq)
            (fun n => (hmS n) (hm n))
          filter_upwards [width b η F hF] with z hz
          have ht := (Metric.tendsto_nhds.mp hz ε hε)
          filter_upwards [ht] with n hn
          change ¬ ε ≤ |mean F (S n (z n)) - m|
          exact not_le.mpr (by simpa only [Real.dist_eq, sub_zero, S, hk', mean, m] using hn)
        apply hw.congr'
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        have he := congrArg (fun μ : Measure (Fin n → Rows 4) => μ (bad n)) (simLaw b η n hn)
        rw [Measure.map_apply (hmS n) (hm n), Measure.map_apply (hsim b η n hn) (hm n)] at he
        simpa only [sim, dif_pos hn] using he
      have hgate : Blocks.PLx gate := (Blocks.PLx.coord (1 : Fin 6)).mul
        (Blocks.PLx.comp_pl E.activation.derivative (fun _ : Fin 1 => Blocks.PLx.coord 0))
      have hker : Blocks.PLx kernel := by
        have hd := (hgate.mul ((Blocks.PLx.coord 3).mul ((Blocks.PLx.coord 4).mul (Blocks.PLx.coord 5)))).mul_const
          (energy l.val)⁻¹
        by_cases h : p.radius l.castSucc = 0
        · have hQ := Blocks.PLx.comp_pl (E.optimizer.regular l.castSucc 0)
            (fun _ : Fin 1 => (hgate.mul (Blocks.PLx.coord 2)).const_mul (-1))
          simpa only [kernel,if_pos h,div_eq_mul_inv,neg_one_mul] using
            hd.add ((hQ.const_mul (-1)).mul (Blocks.PLx.coord 4))
        · simpa only [kernel,if_neg h,add_zero,div_eq_mul_inv] using hd
      obtain ⟨A,γ,hA,hcols⟩ : ∃ (A : ProbeBar) (γ : ℝ),
          (p.radius l.castSucc = 0 → ∀ x, A.q x = -E.Q l.castSucc 0 (fun _ => -(τ*x))) ∧
          ∀ b, ∃ T : ProbeKetPath, (∀ η, 0 < η → Programs.Outer.CoordPL (T.row η)) ∧
            (∀ η, 0 < η → cross b η = cov (T.row η) ∧ energy' b η = size (T.row η)) ∧
            (b = a → ∀ v w,
              value (crossLimit b (cov T.limit)) (size T.limit) (shift T.limit) (probeFold v w) =
                (row A β γ).pre E.φ (if v then 1 else -1) w) ∧
            ∀ η, 0 < η → ∃ (m : ℕ) (N : Matrix (Fin 3) (Fin m) ℝ),
              let K := N * N.transpose
              K 0 0 = σ^2 ∧ K 2 2 = τ^2 ∧ K 0 2 = 0 ∧ K 1 2 = 0 ∧
              K 0 1 = cross b η ∧ K 1 1 = energy' b η ∧
              ∀ F : Rows 4 → ℝ, ∀ hF : Blocks.PLx F,
                Programs.CvP (fun n => probeNoiseLaw d n k) (fun n z => mean F (sim b η n z))
                  (∫ w, F (read η (shift (T.row η)) (N.mulVec w)) ∂Programs.stdPi m) := by
        -- The rank-two simulation is exact at every positive width. Pass its incoming empirical
        -- projections and optimizer average to their joint row limits before increasing the rate.
        sorry
      refine ⟨A,β,γ,fun _ => hA,fun b => ?_⟩
      obtain ⟨T,hT,hobs,hsel,hhat⟩ := hcols b
      let g (η : ℝ) := shift (T.row η)
      let g₀ := shift T.limit
      let t₀ := cov T.limit
      let s₀ := size T.limit
      let y (η : ℝ) := value (cross b η) (energy' b η) (g η)
      let z₀ := value (crossLimit b t₀) s₀ g₀
      obtain ⟨hgpl,hgm,hgt,Mg,r,hMg,hshift⟩ := probe_outer_path T (r := 2) kernel hker hT
      have hxy : Blocks.PLx xy := (Blocks.PLx.coord 0).mul ((Blocks.PLx.coord 2).mul (Blocks.PLx.coord 3))
      have hyy : Blocks.PLx yy := by
        have ht := (Blocks.PLx.coord (2 : Fin 4)).mul (Blocks.PLx.coord 3)
        simpa only [yy,pow_two] using ht.mul ht
      have ht : Tendsto (cross b) atTop (𝓝 t₀) :=
        (T.test_limit hxy).2.congr' ((eventually_gt_atTop (0 : ℝ)).mono fun η hη => (hobs η hη).1.symm)
      have hs : Tendsto (energy' b) atTop (𝓝 s₀) :=
        (T.test_limit hyy).2.congr' ((eventually_gt_atTop (0 : ℝ)).mono fun η hη => (hobs η hη).2.symm)
      have hcross : Tendsto (cross b) atTop (𝓝 (crossLimit b t₀)) := by
        by_cases h : b = a ∧ p.radius l.castSucc ≠ 0
        · rw [crossLimit, dif_pos h, h.1]
          exact htend h.2
        · simpa only [crossLimit, dif_neg h] using ht
      have hinit (j : Fin 2) : Blocks.PLx (fun w => init w j) := by
        fin_cases j
        · exact (Blocks.PLx.coord (0 : Fin 3)).const_mul σ
        · exact (Blocks.PLx.coord (2 : Fin 3)).const_mul τ
      have hy (η : ℝ) (hη : 0 < η) : Blocks.PLx (y η) :=
        (((Blocks.PLx.coord (0 : Fin 3)).const_mul _).add
          ((Blocks.PLx.coord (1 : Fin 3)).const_mul _)).add (Blocks.PLx.comp_pl (hgpl η hη) hinit)
      have hmi : Measurable init := measurable_pi_iff.2 fun j => by
        obtain ⟨_,_,hm⟩ := hinit j
        exact hm.continuous.measurable
      have hmz : Measurable z₀ :=
        (((measurable_pi_apply (0 : Fin 3)).const_mul _).add
          ((measurable_pi_apply (1 : Fin 3)).const_mul _)).add (hgm.comp hmi)
      have hbt := hcross.div_const σ
      have hst := (Real.continuous_sqrt.tendsto _).comp (hs.sub (hbt.pow 2))
      have hyt (w : Rows 3) : Tendsto (fun η => y η w) atTop (𝓝 (z₀ w)) :=
        ((hbt.mul_const (w 0)).add (hst.mul_const (w 1))).add (hgt (init w))
      have henergyKernel : Blocks.PLx (fun u : Rows 6 => (u 4*u 5)^2) := by
        have ht := (Blocks.PLx.coord (4 : Fin 6)).mul (Blocks.PLx.coord 5)
        simpa only [pow_two] using ht.mul ht
      obtain ⟨Mv,j,hMv,hv⟩ := (probe_outer_path T (r := 2) _ henergyKernel hT).2.2.2
      let scale := |σ|+|τ|
      let M := max Mv (Mg*(1+scale)^r)
      have hM : 0 ≤ M := hMv.trans (le_max_left _ _)
      have hscale : 0 ≤ scale := add_nonneg (abs_nonneg _) (abs_nonneg _)
      have hbd (η : ℝ) (hη : 1 ≤ η) : energy' b η ≤ M ∧ ∀ w, |g η (init w)| ≤ M*(1+‖w‖)^r := by
        have hη' := zero_lt_one.trans_le hη
        constructor
        · rw [(hobs η hη').2]
          have hv' : |size (T.row η)| ≤ Mv := by
            simpa only [norm_zero,add_zero,one_pow,mul_one] using hv η hη (0 : Rows 2)
          exact ((le_abs_self _).trans hv').trans (le_max_left _ _)
        · intro w
          have hiw : ‖init w‖ ≤ scale*‖w‖ := by
            apply (pi_norm_le_iff_of_nonneg (mul_nonneg hscale (norm_nonneg w))).2
            intro i
            fin_cases i
            · change |σ*w 0| ≤ _
              rw [abs_mul]
              exact mul_le_mul (le_add_of_nonneg_right (abs_nonneg τ)) (norm_le_pi_norm w 0)
                (abs_nonneg _) hscale
            · change |τ*w 2| ≤ _
              rw [abs_mul]
              exact mul_le_mul (le_add_of_nonneg_left (abs_nonneg σ)) (norm_le_pi_norm w 2)
                (abs_nonneg _) hscale
          have hiw' : 1+‖init w‖ ≤ (1+scale)*(1+‖w‖) := by nlinarith only [hiw,hscale,norm_nonneg w]
          calc |g η (init w)| ≤ Mg*(1+‖init w‖)^r := hshift η hη _
               _ ≤ Mg*((1+scale)*(1+‖w‖))^r := mul_le_mul_of_nonneg_left
                 (pow_le_pow_left₀ (by positivity) hiw' r) hMg
               _ ≤ M*(1+‖w‖)^r := by
                 rw [mul_pow, ← mul_assoc]
                 exact mul_le_mul_of_nonneg_right (le_max_right _ _) (by positivity)
      have hyg : ∃ C : ℝ, ∃ j : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ w, |y η w| ≤ C*(1+‖w‖)^j := by
        refine ⟨(M+2)+M,r+1,by positivity,fun η hη w => ?_⟩
        let d₁ := cross b η / σ
        let d₂ := spread (cross b η) (energy' b η)
        have hv : d₁^2 ≤ energy' b η := by
          rw [show d₁^2 = (cross b η)^2/σ^2 from div_pow _ _ _]
          apply (div_le_iff₀ (sq_pos_of_pos hσ)).2
          simpa only [hk, σ, mul_comm] using hcs b η
        have hd : d₂^2 = energy' b η - d₁^2 := Real.sq_sqrt (sub_nonneg.mpr hv)
        have hd' : |d₁| + |d₂| ≤ M+2 := by
          nlinarith only [sq_nonneg (|d₁|-1), sq_nonneg (|d₂|-1), sq_abs d₁, sq_abs d₂,
            hd, (hbd η hη).1, hM]
        let L := (1+‖w‖)^(r+1)
        have hw : 1 ≤ 1+‖w‖ := by linarith [norm_nonneg w]
        have hn : ‖w‖ ≤ L := by
          calc ‖w‖ ≤ (1+‖w‖)^1 := by simp
               _ ≤ L := pow_le_pow_right₀ hw (by omega)
        have hlin : |d₁*w 0+d₂*w 1| ≤ (M+2)*L := by
          calc _ ≤ |d₁|*|w 0| + |d₂|*|w 1| := by simpa only [abs_mul] using abs_add_le (d₁*w 0) (d₂*w 1)
               _ ≤ |d₁|*L + |d₂|*L := add_le_add
                 (mul_le_mul_of_nonneg_left ((norm_le_pi_norm w 0).trans hn) (abs_nonneg _))
                 (mul_le_mul_of_nonneg_left ((norm_le_pi_norm w 1).trans hn) (abs_nonneg _))
               _ ≤ _ := by rw [← add_mul]; exact mul_le_mul_of_nonneg_right hd' ((norm_nonneg w).trans hn)
        have hg' : |g η (init w)| ≤ M*L := ((hbd η hη).2 w).trans
          (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hw (Nat.le_succ r)) hM)
        exact (abs_add_le (d₁*w 0+d₂*w 1) (g η (init w))).trans
          ((add_le_add hlin hg').trans_eq (add_mul _ _ _).symm)
      obtain ⟨U,hU,hint,hreal⟩ := E.probe_scalar_path (row A β γ) (q := q) (δ := δ) (div_pos hq hδ.1) y z₀ hy hmz hyt hyg
      refine ⟨U,fun η hη F hF => ⟨hint η hη F hF, ?_⟩,fun hab => ?_⟩
      · obtain ⟨m,N,h₀,h₂,h₀₂,h₁₂,htN,hsN,hm⟩ := hhat η hη
        have hp := (probe_hat_factor N hσ h₀ h₂ h₀₂ h₁₂).2
        rw [htN, hsN] at hp
        let f := fun u : Rows 3 => F (read η (g η) u)
        obtain ⟨_,_,hpl⟩ := hF
        obtain ⟨_,_,hgp⟩ := hgpl η hη
        have hx : Measurable (fun u : Rows 3 => E.φ (u 0)) :=
          E.activation.diff.continuous.measurable.comp (measurable_pi_apply 0)
        have hpick : Measurable (fun u : Rows 3 => (![u 0,u 2] : Rows 2)) :=
          measurable_pi_iff.2 (fun j => by fin_cases j <;> exact measurable_pi_apply _)
        have hh := (measurable_pi_apply (1 : Fin 3)).add (hgp.continuous.measurable.comp hpick)
        have hf : Measurable f := hpl.continuous.measurable.comp (measurable_pi_iff.2 fun j => by
          fin_cases j
          · exact hx
          · exact measurable_pi_apply 2
          · exact hh
          · exact hh.sub (hx.div_const _))
        rw [Programs.CvP.unique (simWidth b η F hF) (hm F hF)]
        calc
          (∫ w, f (N.mulVec w) ∂Programs.stdPi m) =
              ∫ u, f u ∂(Programs.stdPi m).map N.mulVec :=
            (integral_map (Blocks.measurable_mulVec N).aemeasurable hf.aestronglyMeasurable).symm
          _ = ∫ w, f ![σ*w 0, (cross b η/σ)*w 0+spread (cross b η) (energy' b η)*w 1,
                τ*w 2] ∂Programs.stdPi 3 := by
            rw [← hp.map_eq]
            exact integral_map hp.measurable.aemeasurable hf.aestronglyMeasurable
          _ = _ := integral_congr_ae (ae_of_all _ fun w => congrArg F (hU η w).symm)
      · simpa only [if_neg hz] using hreal (hsel hab)
  refine ⟨row A β γ, ⟨rfl, hlast, ?_⟩, ?_⟩
  · by_cases h : l = 0
    · simp only [row, if_pos h]
      exact ⟨hzero h, fun x => by simpa only [h, Fin.castSucc_zero] using hbar x⟩
    · by_cases hz : p.radius l.castSucc = 0
      · simp only [row, if_neg h, dif_pos hz]
        exact ⟨hz, hA h hz⟩
      · simp only [row, if_neg h, dif_neg hz]
        exact lt_of_le_of_ne (hb.1 _) (Ne.symm hz)
  · intro post b
    obtain ⟨U,hid,hraw⟩ := raw b
    let T : E.ProbeColumnKets p a b l false (q/δ) := ⟨U.fold, fun η hη F hF => by
      obtain ⟨hI, hηF⟩ := hid η hη F hF
      have h := hηF.trans (probe_fold_integral hI)
      exact h ▸ width b η F hF⟩
    have hT (he : b = a) : (row A β γ).realizes E.φ δ q false T.half := by
      by_cases hz : l = 0
      · have hpower := inputPower hz
        have hrows : inputRows (row A β γ) T.half := by simpa only [if_pos hz] using hraw he
        intro v w
        let R := row A β γ
        let sign : ℝ := if v then 1 else -1
        let u := R.σ * w 0
        let d₁ := R.pre E.φ sign w
        refine ⟨fun η => u+η*d₁, ?_, ?_⟩
        · have ht : Tendsto (fun η : ℝ => u/η) atTop (𝓝 0) :=
            tendsto_const_nhds.div_atTop tendsto_id
          have hd : Tendsto (fun η : ℝ => u/η + d₁) atTop (𝓝 d₁) := by
            simpa only [zero_add] using ht.add_const d₁
          rw [hpower]
          refine hd.congr' ?_
          filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
          rw [Real.rpow_one]
          field_simp [hη.ne'] <;> ring
        · simpa only [hpower, Real.rpow_one, Bool.false_eq_true, if_false] using hrows v w
      · simpa only [if_neg hz] using hraw he
    cases post with
    | false => exact ⟨T,hT⟩
    | true =>
      obtain ⟨U,hU⟩ := E.probe_post_kets p hδ hq (row A β γ) T
      exact ⟨U, fun he => hU (hT he)⟩

/-- Convert an empirical reading in rate-normalized units to the two successive limits. -/
theorem ProbeColumnKets.moment {E : Experiment H d B} {p : AbcdParam (H+1)}
    {a b : Fin B} {l : Fin (H+1)} {post : Bool} {e s : ℝ}
    (T : E.ProbeColumnKets p a b l post e) (F : Rows 4 → ℝ) (hF : Blocks.PLx F)
    (X : ℝ → Observable H d) (hX : ∀ η, 0 < η → ∀ n z,
      (∑ i, F (E.probeColumnSample p a b l post η e z i)) / n = X η n z / η^s) :
    let G := fun w : Rows 3 => (F ((T.half true).limit w) + F ((T.half false).limit w)) / 2
    Integrable G (Programs.stdPi 3) ∧ ProbeMoment X s (∫ w, G w ∂Programs.stdPi 3) := by
  let m := fun η => ((∫ w, F ((T.half true).row η w) ∂Programs.stdPi 3) +
    (∫ w, F ((T.half false).row η w) ∂Programs.stdPi 3)) / 2
  obtain ⟨ip,hp⟩ := (T.half true).test_limit hF
  obtain ⟨im,hm⟩ := (T.half false).test_limit hF
  refine ⟨(ip.add im).div_const 2, fun η => m η * η^s, ?_, ?_⟩
  · intro η hη
    filter_upwards [T.width η hη F hF] with z hz
    simp only [hX η hη] at hz
    have h := hz.mul_const (η^s)
    simpa only [sub_mul, div_mul_cancel₀ _ (Real.rpow_pos_of_pos hη s).ne', zero_mul, m] using h
  · dsimp only
    rw [integral_div, integral_add ip im]
    refine ((hp.add hm).div_const 2).congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    exact (mul_div_cancel_right₀ (m η) (Real.rpow_pos_of_pos hη s).ne').symm

/-- A common rate divisor commutes with the empirical row mean. -/
private theorem probe_scaled_mean {n : ℕ} {c : ℝ} {f g : Fin n → ℝ} (h : ∀ i, f i = g i / c) :
    (∑ i, f i) / n = ((∑ i, g i) / n) / c := by
  simp_rw [h]
  rw [← Finset.sum_div, div_right_comm]

/-- One-layer disintegration of the normalized first-step empirical moments on the given width law. -/
theorem probe_row_transition (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (l : Fin (H+1)) (hl : ∃ j ≤ l, p.radius j.castSucc = 0)
    (prev : ∀ k : Fin (H+1), k.val + 1 = l.val → (∃ j ≤ k, p.radius j.castSucc = 0) →
      E.ProbeOverlap p δ a k) :
    ∃ R : ProbeRow, (R.σ = E.initDeviation a l.val ∧ (l = Fin.last H → R.τ = 1) ∧
        match R.drive with
        | .active bar => p.radius l.castSucc = 0 ∧
            ∀ x, bar.q x = -E.Q l.castSucc 0 (fun _ => -(R.τ * x))
        | .inactive _ _ _ _ => 0 < p.radius l.castSucc) ∧
      (∀ (back : Bool) (g : ℝ → ℝ), Blocks.PLx (fun u : Rows 1 => g (u 0)) →
        let G := R.pairTest E.φ δ back g
        Integrable G (Programs.stdPi 3) ∧
          ProbeMoment (E.probeLayerPair p a l back g) (probePower p δ l) (∫ w, G w ∂Programs.stdPi 3)) ∧
      (∀ post : Bool, ∃ other : ℝ, 0 ≤ other ∧
        let G := R.squareTest E.φ δ post
        Integrable G (Programs.stdPi 3) ∧
          ProbeMoment (fun η => E.featureSize p post (singleProbe a η) 1 l)
            (2 * (if post then probePower p δ l else probePower p δ l / δ))
            (other + (∫ w, G w ∂Programs.stdPi 3) / B)) := by
  classical
  obtain ⟨R,hR,raw⟩ := E.probe_column_kets p hi hg hb a ha δ hδ l hl prev
  have hpow : 0 < probePower p δ l := by
    obtain ⟨j,hjl,hj⟩ := hl
    unfold probePower
    apply lt_of_lt_of_le _ (Finset.single_le_sum (f := fun i : Fin (H+1) =>
      if i ≤ l ∧ p.radius i.castSucc = 0 then δ^(l.val+1-i.val) else 0)
      (fun i _ => by
        split
        · exact pow_nonneg hδ.1.le _
        · exact le_rfl) (Finset.mem_univ j))
    show 0 < (if j ≤ l ∧ p.radius j.castSucc = 0 then δ^(l.val+1-j.val) else 0)
    rw [if_pos ⟨hjl,hj⟩]
    exact pow_pos hδ.1 (l.val+1-j.val)
  have cols (post b) : ∃ T : E.ProbeColumnKets p a b l post (probeColumnPower p δ l post),
      b = a → ∀ v w, (T.half v).limit w = R.signedLimit E.φ δ post v w := by
    obtain ⟨T,hT⟩ := raw post b
    exact ⟨T, fun h => E.probe_selected_limit R hδ hpow post T.half (hT h)⟩
  refine ⟨R,hR,?_,?_⟩
  · intro back g hg'
    obtain ⟨T,hT⟩ := cols true a
    let F := fun u : Rows 4 => if back then u 1 * u 3 else g (u 0) * u 2
    have hF : Blocks.PLx F := by
      cases back
      · have hcomp : Blocks.PLx (fun u : Rows 4 => g (u 0)) :=
          Blocks.PLx.comp_pl hg' (s := fun _ (u : Rows 4) => u 0) (fun _ => Blocks.PLx.coord 0)
        exact hcomp.mul (Blocks.PLx.coord 2)
      · exact (Blocks.PLx.coord 1).mul (Blocks.PLx.coord 3)
    have h := T.moment F hF (E.probeLayerPair p a l back g) (s := probePower p δ l) (by
      intro η hη n z
      unfold probeLayerPair
      apply probe_scaled_mean
      intro i
      cases back <;> simp [F, probeColumnSample, probeColumnPower, ite_apply, mul_div_assoc] <;>
        split_ifs <;> ring)
    have he : (fun w => (F ((T.half true).limit w) + F ((T.half false).limit w)) / 2) =
        R.pairTest E.φ δ back g := by
      funext w
      rw [hT rfl true w, hT rfl false w]
      cases back <;> simp [F, ProbeRow.signedLimit, ProbeRow.pairTest] <;> ring
    simpa only [he] using h
  · intro post
    let e := probeColumnPower p δ l post
    choose T hT using cols post
    let F := fun u : Rows 4 => u 2 ^ 2
    have hF : Blocks.PLx F := by
      simpa only [F, pow_two] using (Blocks.PLx.coord (2 : Fin 4)).mul (Blocks.PLx.coord 2)
    let G := fun b (w : Rows 3) => (F (((T b).half true).limit w) + F (((T b).half false).limit w)) / 2
    let c := fun b => ∫ w, G b w ∂Programs.stdPi 3
    let X := fun b η n (z : Draw H d n) =>
      (∑ i, E.feature post l (E.weights p (singleProbe a η) 1 z) i b ^ 2) / n
    have hcol (b : Fin B) : Integrable (G b) (Programs.stdPi 3) ∧ ProbeMoment (X b) (2*e) (c b) := by
      refine (T b).moment F hF (X b) (s := 2*e) ?_
      intro η hη n z
      apply probe_scaled_mean
      intro i
      change (_ / η^e)^2 = _ / η^(2*e)
      rw [two_mul, Real.rpow_add hη, div_pow, pow_two (η^e)]
    have hGa : G a = R.squareTest E.φ δ post := by
      funext w
      dsimp only [G]
      rw [hT a rfl true w, hT a rfl false w] <;> rfl
    have hc (b : Fin B) : 0 ≤ c b := integral_nonneg fun w =>
      div_nonneg (add_nonneg (sq_nonneg _) (sq_nonneg _)) (by norm_num)
    let other := (∑ b ∈ Finset.univ.erase a, c b) / (B : ℝ)
    have hsum : (∑ b, c b) / (B : ℝ) = other + (∫ w, R.squareTest E.φ δ post w ∂Programs.stdPi 3) / B := by
      rw [← Finset.sum_erase_add Finset.univ c (Finset.mem_univ a), add_div]
      exact congrArg (other + ·) (congrArg (fun f : Rows 3 → ℝ => (∫ w, f w ∂Programs.stdPi 3) / B) hGa)
    refine ⟨other, div_nonneg (Finset.sum_nonneg fun b _ => hc b) (Nat.cast_nonneg B),
      hGa ▸ (hcol a).1, ?_⟩
    choose m hw hr using fun b => (hcol b).2
    refine ⟨fun η => (∑ b, m b η) / B, ?_, ?_⟩
    · intro η hη
      have hwidth := ae_all_iff.2 (fun b => hw b η hη)
      filter_upwards [hwidth] with z hz
      have h := (tendsto_finsetSum Finset.univ fun b _ => hz b).div_const (B : ℝ)
      have hx (n : ℕ) : E.featureSize p post (singleProbe a η) 1 l n (z n) =
          (∑ b, X b η n (z n)) / B := by
        simp only [featureSize, featureEnergy, X, ← Finset.sum_div, div_div]
        rw [Finset.sum_comm]
      simpa only [hx, Finset.sum_sub_distrib, sub_div, Finset.sum_const_zero, zero_div] using h
    · rw [← hsum]
      have h := (tendsto_finsetSum Finset.univ fun b _ => hr b).div_const (B : ℝ)
      refine h.congr fun η => ?_
      simp only [← Finset.sum_div, div_right_comm (∑ b, m b η) (η^(2*e)) (B : ℝ)]
      rfl

/-- Continuous folded tests are strictly positive in expectation when they separate at one row. -/
theorem probe_pair_pos (R : ProbeRow) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (back : Bool) (g : ℝ → ℝ) (hc : Continuous g) (hg : ∀ x, 0 ≤ x → 0 ≤ g x)
    (hg' : ∀ x, 0 < x → 0 < g x) (hi : Integrable (R.pairTest E.φ δ back g) (Programs.stdPi 3)) :
    0 < ∫ w, R.pairTest E.φ δ back g w ∂Programs.stdPi 3 := by
  obtain ⟨hle, w, hh, hv, hp, hn⟩ := E.probe_row_separates R δ hδ
  have hplus : 0 < R.value E.φ δ true 1 w :=
    Real.rpow_pos_of_pos (hp.trans_le (le_max_left _ _)) _
  have hminus : R.value E.φ δ true (-1) w = 0 := by
    simp [ProbeRow.value, max_eq_right hn, Real.zero_rpow hδ.1.ne']
  have hcont := E.probe_value_continuous R hδ.1 true
  have hφ := E.activation.diff.continuous
  haveI := Programs.isOpenPosMeasure_stdPi 3
  refine integral_pos_of_integrable_nonneg_nonzero (x := w) ?_ hi ?_ ?_
  · cases back
    · exact ((hc.comp (hφ.comp (continuous_const.mul (continuous_apply (0 : Fin 3))))).mul
        ((hcont 1).add (hcont (-1)))).div_const 2
    · exact ((continuous_const.mul (continuous_apply (2 : Fin 3)).abs).mul
        ((hcont 1).sub (hcont (-1)))).div_const 2
  · intro u
    cases back
    · exact div_nonneg (mul_nonneg (hg _ (E.activation.nonneg _).1)
        (add_nonneg (Real.rpow_nonneg (le_max_right _ _) _) (Real.rpow_nonneg (le_max_right _ _) _))) (by norm_num)
    · exact div_nonneg (mul_nonneg (mul_nonneg R.τpos.le (abs_nonneg _)) (sub_nonneg.mpr (hle u))) (by norm_num)
  · cases back
    · change g (E.φ (R.σ * w 0)) * (_ + _) / 2 ≠ 0
      rw [hminus, add_zero]
      exact (div_pos (mul_pos (hg' _ (E.activation.positive _ hh)) hplus) (by norm_num)).ne'
    · change R.τ * |w 2| * (_ - _) / 2 ≠ 0
      rw [hminus, sub_zero]
      exact (div_pos (mul_pos (mul_pos R.τpos hv) hplus) (by norm_num)).ne'

/-- Both masked pairings propagate past every active or inactive successor. -/
theorem probe_overlap_prefix (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ) :
    ∀ l : Fin (H+1), (∃ j ≤ l, p.radius j.castSucc = 0) → E.ProbeOverlap p δ a l := by
  suffices ∀ k, ∀ l : Fin (H+1), l.val = k → (∃ j ≤ l, p.radius j.castSucc = 0) →
      E.ProbeOverlap p δ a l from fun l => this l.val l rfl
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro l hl hactive
    obtain ⟨R, _, hpair, _⟩ := E.probe_row_transition p hi hg hb a ha δ hδ l hactive
      (fun i hprev => ih i.val (by omega) i rfl)
    intro back
    obtain ⟨hint, hm⟩ := hpair back id (Blocks.PLx.coord 0)
    exact ⟨_, E.probe_pair_pos R δ hδ back id continuous_id (fun _ h => h) (fun _ h => h) hint, hm⟩

/-- A one-example first step has arbitrarily large limiting energy after the first active layer [TP4b:3165–3231]. -/
theorem large_step_energy (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l j : Fin (H+1)) (hj : j ≤ l) (hr : p.radius j.castSucc = 0) (post : Bool) :
    ∀ a : Fin B, (∃ i, E.data a i ≠ 0) → ∃ v : ℝ → ℝ, Tendsto v atTop atTop ∧
      ∀ η : ℝ, 0 < η →
        Vanishes (fun n z => E.featureSize p post (singleProbe a η) 1 l n z - v η) := by
  intro a ha
  obtain ⟨δ, hδ⟩ := E.activation.asymptote
  obtain ⟨R, _, _, henergy⟩ := E.probe_row_transition p hi hg hb a ha δ hδ l ⟨j, hj, hr⟩
    (fun k _ => E.probe_overlap_prefix p hi hg hb a ha δ hδ k)
  obtain ⟨other, hother, hint, v, hwidth, hrate⟩ := henergy post
  obtain ⟨_, w, _, _, hp, _⟩ := E.probe_row_separates R δ hδ
  have hval : 0 < R.value E.φ δ post 1 w := by
    cases post
    · exact hp
    · exact Real.rpow_pos_of_pos (hp.trans_le (le_max_left _ _)) _
  haveI := Programs.isOpenPosMeasure_stdPi 3
  have hsq : 0 < ∫ u, R.squareTest E.φ δ post u ∂Programs.stdPi 3 := by
    refine integral_pos_of_integrable_nonneg_nonzero (x := w) ?_ hint ?_ ?_
    · have hcont := E.probe_value_continuous R hδ.1 post
      exact (((hcont 1).pow 2).add ((hcont (-1)).pow 2)).div_const 2
    · exact fun u => div_nonneg (add_nonneg (sq_nonneg _) (sq_nonneg _)) (by norm_num)
    · exact (div_pos (add_pos_of_pos_of_nonneg (sq_pos_of_pos hval) (sq_nonneg _)) (by norm_num)).ne'
  have hB : (0 : ℝ) < B := by exact_mod_cast Fin.pos a
  have hc := add_pos_of_nonneg_of_pos hother (div_pos hsq hB)
  have hδpos := hδ.1
  have hs : 0 < probePower p δ l := by
    unfold probePower
    apply Finset.sum_pos'
    · intro i _
      split <;> positivity
    · refine ⟨j, Finset.mem_univ _, ?_⟩
      rw [if_pos ⟨hj, hr⟩]
      exact pow_pos hδpos _
  let s := 2 * (if post then probePower p δ l else probePower p δ l / δ)
  have hsp : 0 < s := by
    dsimp [s]
    split <;> positivity
  refine ⟨v, ((tendsto_rpow_atTop hsp).atTop_mul_pos hc hrate).congr' ?_, hwidth⟩
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
  change η ^ s * (v η / η ^ s) = v η
  field_simp [(Real.rpow_pos_of_pos hη s).ne'] <;> ring

/-- A zero update exponent makes every subsequent (pre)feature and Gram observable move [thm:r=0impliesFL]. -/
theorem learns_after_active (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l j : Fin (H+1)) (hj : j ≤ l) (hr : p.radius j.castSucc = 0) :
    ∀ post kernel, E.Learns p post kernel l := by
  intro post kernel
  obtain ⟨a, i, hi_data⟩ := E.nonzero
  obtain ⟨m, hm_pos, hm⟩ := E.init_feature_energy p hi l post
  obtain ⟨v, hv_top, hv⟩ := E.large_step_energy p hi hg hb l j hj hr post a ⟨i, hi_data⟩
  have hv_large : ∀ᶠ η in atTop, 2 * m + 5 ≤ v η := (tendsto_atTop.mp hv_top) _
  obtain ⟨η, hη_large, hη_one⟩ := (hv_large.and (eventually_ge_atTop (1 : ℝ))).exists
  have hη : 0 < η := zero_lt_one.trans_le hη_one
  have hB_nat : 1 ≤ B := Fin.pos a
  have hB : (1 : ℝ) ≤ B := by exact_mod_cast hB_nat
  have hB_pos : (0 : ℝ) < B := zero_lt_one.trans_le hB
  refine ⟨singleProbe a η, 1, 1, zero_lt_one, ?_⟩
  have hvη := hv η hη
  unfold Vanishes at hm hvη
  filter_upwards [hm, hvη] with z hz₀ hz₁
  have hz₀_upper : ∀ᶠ n in atTop, E.featureEnergy post l (initial p (z n)) - m < 1 :=
    hz₀.eventually (Iio_mem_nhds (show (0 : ℝ) < 1 from zero_lt_one))
  have hz₁_lower : ∀ᶠ n in atTop,
      -1 < E.featureSize p post (singleProbe a η) 1 l n (z n) - v η :=
    hz₁.eventually (Ioi_mem_nhds (show (-1 : ℝ) < 0 by norm_num))
  filter_upwards [hz₀_upper, hz₁_lower, eventually_ge_atTop (1 : ℕ)] with n h₀ h₁ hn
  let x := E.feature post l (E.weights p (singleProbe a η) 1 (z n))
  let y := E.feature post l (initial p (z n))
  let energy (w : Fin n → Fin B → ℝ) := (∑ i, ∑ b, w i b ^ 2) / ((n : ℝ) * B)
  change energy y - m < 1 at h₀
  change -1 < energy x - v η at h₁
  cases kernel
  · let diff := (∑ i, ∑ b, (x i b - y i b) ^ 2) / ((n : ℝ) * B)
    change 1 ≤ diff
    have hs : (∑ i, ∑ b, x i b ^ 2) ≤
        ∑ i, ∑ b, (2 * (x i b - y i b) ^ 2 + 2 * y i b ^ 2) := by
      apply Finset.sum_le_sum
      intro i _
      apply Finset.sum_le_sum
      intro b _
      nlinarith only [sq_nonneg (x i b - 2 * y i b)]
    simp only [Finset.sum_add_distrib, ← Finset.mul_sum] at hs
    have hn_pos : (0 : ℝ) < n := by exact_mod_cast (Nat.succ_le_iff.mp hn)
    have henergy : energy x ≤ 2 * diff + 2 * energy y := by
      have hscaled := div_le_div_of_nonneg_right hs (mul_pos hn_pos hB_pos).le
      simpa only [energy, diff, add_div, mul_div_assoc] using hscaled
    linarith only [henergy, h₀, h₁, hη_large]
  · let g (b c : Fin B) := (∑ i, (x i b * x i c - y i b * y i c)) / (n : ℝ)
    change 1 ≤ ∑ b, ∑ c, g b c ^ 2
    have htrace : (∑ b, g b b) = (energy x - energy y) * (B : ℝ) := by
      calc
        (∑ b, g b b) = (∑ b, ∑ i, (x i b ^ 2 - y i b ^ 2)) / (n : ℝ) := by
          simp only [g, pow_two, Finset.sum_div]
        _ = (∑ i, ∑ b, (x i b ^ 2 - y i b ^ 2)) / (n : ℝ) := by
          rw [Finset.sum_comm]
        _ = (energy x - energy y) * (B : ℝ) := by
          simp only [energy, Finset.sum_sub_distrib, sub_div, sub_mul,
            ← div_div, div_mul_cancel₀ _ hB_pos.ne']
    have hgap : 2 ≤ energy x - energy y := by linarith only [h₀, h₁, hη_large, hm_pos]
    have htrace_lower : 2 * (B : ℝ) ≤ ∑ b, g b b := by
      rw [htrace]
      exact mul_le_mul_of_nonneg_right hgap hB_pos.le
    have htrace_upper : (∑ b, g b b) ≤ (∑ b, ∑ c, g b c ^ 2) + B := by
      calc
        (∑ b, g b b) ≤ ∑ b, (g b b ^ 2 + 1) := by
          exact Finset.sum_le_sum fun b _ => by nlinarith only [sq_nonneg (g b b - 1 / 2)]
        _ = (∑ b, g b b ^ 2) + B := by
          simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
            Fintype.card_fin, nsmul_eq_mul, mul_one]
        _ ≤ (∑ b, ∑ c, g b c ^ 2) + B := by
          exact add_le_add (Finset.sum_le_sum fun b _ => Finset.single_le_sum
            (f := fun c => g b c ^ 2) (fun c _ => sq_nonneg (g b c)) (Finset.mem_univ b)) le_rfl
    linarith only [hB, htrace_lower, htrace_upper]

end Experiment
end TensorEngine.TP4bLimits
