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
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Transition

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators ENNReal

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

namespace Experiment

variable (E : Experiment H d B) (p : AbcdParam (H+1))

open private fieldCov from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private ProbeDrive ProbeDrive.active ProbeDrive.inactive probePostMap probe_post_path
  probeInputRow probe_input_row_pl probeInversePath
  from TensorEngine.Proofs.TP4bLimits.Dichotomy.ProbeRows

open private initial_pair_ae probe_pre_marginal
  from TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes

/-- Coordinates of an outer pair appended to a row. -/
private theorem probe_append_coords (u : Rows 2) (v : Rows 4) :
    (Fin.append u v : Rows (2+4)) = ![u 0, u 1, v 0, v 1, v 2, v 3] := by
  funext j
  fin_cases j <;> rfl

/-- An active square matrix adds one rate power to the preceding postactivation power. -/
private theorem probe_active_power {δ : ℝ} (hδ : δ ≠ 0) (k : Fin H)
    (hz : p.radius k.succ.castSucc = 0) :
    probePower p δ k.succ / δ = probePower p δ k.castSucc + 1 := by
  apply (div_eq_iff hδ).2
  unfold probePower
  rw [add_mul, one_mul, Finset.sum_mul]
  refine Eq.trans ?_ (congrArg (_ + ·) ((Finset.sum_ite_eq' Finset.univ k.succ (fun _ => δ)).trans
    (if_pos (Finset.mem_univ _))))
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases hi : i ≤ k.castSucc
  · have hiv : i.val ≤ k.val := hi
    have hne : i ≠ k.succ := fun h => by
      have := congrArg Fin.val h
      simp only [Fin.val_succ] at this
      omega
    have hle : i ≤ k.succ := show i.val ≤ k.val+1 by omega
    have he : k.succ.val+1-i.val = (k.castSucc.val+1-i.val)+1 := by
      change k.val+1+1-i.val = (k.val+1-i.val)+1
      omega
    by_cases hr : p.radius i.castSucc = 0
    · rw [if_pos ⟨hle,hr⟩, if_pos ⟨hi,hr⟩, if_neg hne, add_zero, he, pow_succ]
    · rw [if_neg (fun h => hr h.2), if_neg (fun h => hr h.2), if_neg hne, zero_mul, add_zero]
  · by_cases he : i = k.succ
    · subst he
      rw [if_pos ⟨le_rfl,hz⟩, if_neg (fun h => hi h.1), if_pos rfl, zero_mul, zero_add,
        Nat.add_sub_cancel_left, pow_one]
    · have hn : ¬ i ≤ k.succ := fun hle => he (Fin.ext (by
        have h1 : k.val < i.val := lt_of_not_ge hi
        have h2 : i.val ≤ k.val+1 := hle
        change i.val = k.val+1
        omega))
      rw [if_neg (fun h => hn h.1), if_neg (fun h => hi h.1), if_neg he, zero_mul, add_zero]

/-- Each fixed-rate PL test of a preactivation column has an almost sure width limit. -/
private theorem probe_column_limit (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a b : Fin B) (l : Fin (H+1)) (η e : ℝ) (F : Rows 4 → ℝ) (hF : Blocks.PLx F) :
    ∃ m : ℝ, ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
      (∑ i, F (E.probeColumnSample p a b l false η e (z n) i)) / n) atTop (𝓝 m) := by
  obtain ⟨A,hA⟩ := E.probe_column_pre_readout p hi hg hb a b l η e F hF
  refine ⟨A.P.encoded.ketAvg (fun w => w A.coord) (A.center η), ?_⟩
  filter_upwards [probeEval_ae A η] with z hz
  apply hz.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact hA n hn (z n)

/-- The frozen operand and its scaled upstream row are independent centered normals. -/
private theorem probe_init_pair (hi : p.InitStable) (a : Fin B) (k : Fin H)
    (F : Rows 2 → ℝ) (hF : Blocks.PLx F) :
    ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
      (∑ i, F ![preact E.φ E.data (initial p (z n)) k.val a i,
        (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) (H-k.val) a i]) / n) atTop
      (𝓝 (∫ w, F ![E.initDeviation a k.val * w 0,
        Real.sqrt (∏ m ∈ Finset.Icc (k.val+1) H, E.slopeEnergy a m) * w 2] ∂Programs.stdPi 3)) := by
  classical
  let r := H-(k.val+1)
  let rev : Fin (H+1) := ⟨r+1, by
    dsimp [r]
    omega⟩
  let b : NT.Site 0 B := (0,a)
  let K := NT.second (NT.backLaw H 0 E.φ E.data 1 r)
  let μ := NT.preLaw 0 E.φ E.data 1 k.val
  let ν := NT.normal K
  let γ := gaussianReal 0 1
  let σ := E.initDeviation a k.val
  let τ := Real.sqrt (∏ m ∈ Finset.Icc (k.val+1) H, E.slopeEnergy a m)
  have hr : rev.val = H-k.val := by
    have := k.isLt
    dsimp [rev,r]
    omega
  have hcov : fieldCov (T := 0) E.φ E.data 1 (.inr rev) = K := by
    ext i j
    simp [fieldCov,rev,NT.decayCov,K]
  have hK := E.initial_back_psd a r (Nat.sub_le _ _)
  have hKb : K b b = ∏ m ∈ Finset.Icc (k.val+1) H, E.slopeEnergy a m := by
    simpa only [K, NT.second, pow_two] using E.backLaw_probe_second a (k.val+1) k.isLt
  haveI : IsFiniteMeasure μ := by
    dsimp only [μ]
    cases k.val <;> exact Measure.isFiniteMeasure_map _ _
  haveI : IsProbabilityMeasure ν := by
    dsimp only [ν, NT.normal]
    infer_instance
  have hμ : μ.map (fun v => v b) = γ.map (fun y => σ*y) := probe_pre_marginal E k.val b
  have hν : ν.map (fun v => v b) = γ.map (fun y => τ*y) := by
    rw [probe_normal_coord hK b]
    exact congrArg (fun t => γ.map (fun y => Real.sqrt t * y)) hKb
  have hA : MeasurePreserving (Prod.map (fun v : NT.SiteValues 0 B => v b)
      (fun v : NT.SiteValues 0 B => v b)) (μ.prod ν) ((γ.map (fun y => σ*y)).prod (γ.map (fun y => τ*y))) := by
    rw [← hμ, ← hν]
    exact ((measurable_pi_apply b).measurePreserving μ).prod ((measurable_pi_apply b).measurePreserving ν)
  have hB := ((measurable_const_mul σ).measurePreserving γ).prod ((measurable_const_mul τ).measurePreserving γ)
  have hsel : Function.Injective (![0,2] : Fin 2 → Fin 3) := by decide
  have hC : MeasurePreserving (fun w : Rows 3 => (w 0, w 2)) (Programs.stdPi 3) (γ.prod γ) :=
    (measurePreserving_finTwoArrow γ).comp
      ⟨measurable_pi_iff.2 fun _ => measurable_pi_apply _, Programs.stdG_map_comp hsel⟩
  have hD := hB.comp hC
  let f (s : ℝ × ℝ) := F ![s.1, s.2]
  have hf : Measurable f := by
    obtain ⟨_,_,h⟩ := hF
    apply h.continuous.measurable.comp
    apply measurable_pi_iff.2
    intro j
    fin_cases j
    · exact measurable_fst
    · exact measurable_snd
  have hI : (∫ xy, F ![xy.1 b, xy.2 b] ∂μ.prod ν) = ∫ w, F ![σ*w 0, τ*w 2] ∂Programs.stdPi 3 := by
    calc
      _ = ∫ s, f s ∂(γ.map (fun y => σ*y)).prod (γ.map (fun y => τ*y)) := by
        rw [← hA.map_eq]
        exact (integral_map hA.measurable.aemeasurable hf.aestronglyMeasurable).symm
      _ = _ := by
        rw [← hD.map_eq]
        exact integral_map hD.measurable.aemeasurable hf.aestronglyMeasurable
  have hp : ∀ᵐ z ∂widthLaw H d, Tendsto (fun n : ℕ =>
      (∑ i, F ![preact E.φ E.data (initial p (z n)) k.castSucc.val a i,
        (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) rev.val a i]) / n) atTop
      (𝓝 (∫ xy, F ![xy.1 b, xy.2 b] ∂μ.prod ν)) := by
    have h := initial_pair_ae E p hi a k.castSucc rev F hF
    rw [hcov] at h
    exact h
  rw [hI] at hp
  simpa only [hr, Fin.val_castSucc] using hp

/-- Before the first active layer the operand keeps its initial Gaussian row at every rate. -/
private theorem probe_frozen_operand (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (k : Fin H)
    (hr : ∀ j : Fin (H+1), j ≤ k.castSucc → 0 < p.radius j.castSucc) (η e : ℝ)
    (G : Rows 3 → ℝ) (hG : Blocks.PLx G) :
    Vanishes (fun n (z : Draw H d n) =>
      (∑ j, G ![E.feature true k.castSucc (initial p z) j a,
          (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H - k.val) a j,
          E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) j a / η^e]) / n -
        ∫ w, G ![E.φ (E.initDeviation a k.val * w 0),
          Real.sqrt (∏ m ∈ Finset.Icc (k.val+1) H, E.slopeEnergy a m) * w 2,
          E.φ (E.initDeviation a k.val * w 0) / η^e] ∂Programs.stdPi 3) := by
  have hGx := hG
  obtain ⟨L,r,hpl⟩ := hG
  let u (s : Rows 4) : Rows 3 := ![s 0, s 1, E.φ (s 2) / η^e]
  let v (s : Rows 4) : Rows 3 := ![s 0, s 1, s 0 / η^e]
  have hu (j : Fin 3) : Blocks.PLx (fun s => u s j) := by
    fin_cases j
    · exact Blocks.PLx.coord 0
    · exact Blocks.PLx.coord 1
    · change Blocks.PLx (fun s : Rows 4 => E.φ (s 2) / η^e)
      simpa only [div_eq_mul_inv] using (Blocks.PLx.comp_pl E.activation.pl
        (fun _ : Fin 1 => Blocks.PLx.coord (2 : Fin 4))).mul_const (η^e)⁻¹
  have hv (j : Fin 3) : Blocks.PLx (fun s => v s j) := by
    fin_cases j
    · exact Blocks.PLx.coord 0
    · exact Blocks.PLx.coord 1
    · change Blocks.PLx (fun s : Rows 4 => s 0 / η^e)
      simpa only [div_eq_mul_inv] using (Blocks.PLx.coord (0 : Fin 4)).mul_const (η^e)⁻¹
  have hnorm {f : Rows 4 → Rows 3} (hf : ∀ j, Blocks.PLx (fun s => f s j)) :
      Blocks.PLx (fun s => ‖f s‖) :=
    Blocks.PLx.comp_lip 1 (fun x y => by simpa only [one_mul] using abs_norm_sub_norm_le x y) hf
  let base (s : Rows 4) := 1 + ‖u s‖ + ‖v s‖
  have hbase : Blocks.PLx base := ((Blocks.PLx.const 1).add (hnorm hu)).add (hnorm hv)
  have hpow : Blocks.PLx (fun s => base s ^ r) := by
    generalize r = m
    induction m with
    | zero => simpa only [pow_zero] using Blocks.PLx.const (n := 4) 1
    | succ m ih => simpa only [pow_succ] using ih.mul hbase
  have hsq : Blocks.PLx (fun s => (base s ^ r)^2) := by simpa only [pow_two] using hpow.mul hpow
  obtain ⟨mA,hmA⟩ := E.probe_column_limit p hi hg hb a a k.castSucc η 0 _ hsq
  have hinit := E.probe_init_pair p hi a k (fun t => G ![E.φ (t 0), t 1, E.φ (t 0) / η^e])
    (Blocks.PLx.comp_pl hGx (s := fun j (t : Rows 2) => (![E.φ (t 0), t 1, E.φ (t 0) / η^e] : Rows 3) j)
      (fun j => by
        have hx := Blocks.PLx.comp_pl E.activation.pl (fun _ : Fin 1 => Blocks.PLx.coord (0 : Fin 2))
        fin_cases j
        · exact hx
        · exact Blocks.PLx.coord 1
        · change Blocks.PLx (fun t : Rows 2 => E.φ (t 0) / η^e)
          simpa only [div_eq_mul_inv] using hx.mul_const (η^e)⁻¹))
  have hB : (0 : ℝ) < B := by exact_mod_cast Fin.pos a
  filter_upwards [hmA, hinit, E.fixes_before_active p hi hg hb k.castSucc hr true false
    (singleProbe a η) 1] with z hA hI hM
  let s (n : ℕ) (i : Fin n) := E.probeColumnSample p a a k.castSucc false η 0 (z n) i
  let x (n : ℕ) (i : Fin n) (b : Fin B) := E.feature true k.castSucc (initial p (z n)) i b
  let x' (n : ℕ) (i : Fin n) (b : Fin B) :=
    E.feature true k.castSucc (E.weights p (singleProbe a η) 1 (z n)) i b
  have hs₀ (n : ℕ) (i : Fin n) : s n i 0 = x n i a := rfl
  have hs₂ (n : ℕ) (i : Fin n) : E.φ (s n i 2) = x' n i a := by
    simp [s, x', probeColumnSample, feature]
  have hus (n : ℕ) (i : Fin n) : u (s n i) = ![x n i a,
      (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) (H - k.val) a i, x' n i a / η^e] := by
    simp only [u, hs₀, hs₂]
    simp [s, probeColumnSample, Fin.castSucc_ne_last]
  have hvs (n : ℕ) (i : Fin n) : v (s n i) = ![x n i a,
      (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) (H - k.val) a i, x n i a / η^e] := by
    simp only [v, hs₀]
    simp [s, probeColumnSample, Fin.castSucc_ne_last]
  let dn (n : ℕ) := (∑ i, G (u (s n i))) / n - (∑ i, G (v (s n i))) / n
  let An (n : ℕ) := (∑ i, (base (s n i) ^ r)^2) / n
  let Mn (n : ℕ) := E.movement p true false (singleProbe a η) 1 k.castSucc n (z n)
  have hbound (n : ℕ) : dn n ^ 2 ≤ L^2 * An n * (Mn n * B / (η^e)^2) := by
    let c (i : Fin n) := |x' n i a - x n i a| / |η^e|
    have hdist (i : Fin n) : ‖u (s n i) - v (s n i)‖ ≤ c i := by
      apply (pi_norm_le_iff_of_nonneg (div_nonneg (abs_nonneg _) (abs_nonneg _))).2
      intro j
      fin_cases j
      · change ‖s n i 0 - s n i 0‖ ≤ _
        rw [sub_self, norm_zero]
        exact div_nonneg (abs_nonneg _) (abs_nonneg _)
      · change ‖s n i 1 - s n i 1‖ ≤ _
        rw [sub_self, norm_zero]
        exact div_nonneg (abs_nonneg _) (abs_nonneg _)
      · change |E.φ (s n i 2) / η^e - s n i 0 / η^e| ≤ _
        rw [hs₂, hs₀, ← sub_div, abs_div]
    have hterm (i : Fin n) : |G (u (s n i)) - G (v (s n i))| ≤ |L| * (base (s n i) ^ r * c i) := by
      have hb₀ : 0 ≤ base (s n i) ^ r := by positivity
      calc _ ≤ L * base (s n i) ^ r * ‖u (s n i) - v (s n i)‖ := hpl _ _
           _ ≤ |L| * base (s n i) ^ r * c i := mul_le_mul
             (mul_le_mul_of_nonneg_right (le_abs_self L) hb₀) (hdist i) (norm_nonneg _)
             (mul_nonneg (abs_nonneg L) hb₀)
           _ = _ := mul_assoc _ _ _
    have hsum : |∑ i, (G (u (s n i)) - G (v (s n i)))| ≤ |L| * ∑ i, base (s n i) ^ r * c i := by
      rw [Finset.mul_sum]
      exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => hterm i)
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i : Fin n => base (s n i) ^ r) c
    have hc : (∑ i, c i ^ 2) ≤ (Mn n * (n * B)) / (η^e)^2 := by
      have he : (∑ i, c i ^ 2) = (∑ i, (x' n i a - x n i a)^2) / (η^e)^2 := by
        simp only [c, div_pow, sq_abs, Finset.sum_div]
      rw [he]
      apply div_le_div_of_nonneg_right _ (sq_nonneg _)
      have hle : (∑ i, (x' n i a - x n i a)^2) ≤ ∑ i, ∑ b, (x' n i b - x n i b)^2 :=
        Finset.sum_le_sum fun i _ => Finset.single_le_sum
          (f := fun b => (x' n i b - x n i b)^2) (fun b _ => sq_nonneg _) (Finset.mem_univ a)
      rcases Nat.eq_zero_or_pos n with rfl | hn
      · simp
      · have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
        refine hle.trans_eq ?_
        change _ = (∑ i, ∑ b, (x' n i b - x n i b)^2) / ((n : ℝ) * B) * (n * B)
        rw [div_mul_cancel₀ _ (mul_pos hn' hB).ne']
    have hsq' : (∑ i, (G (u (s n i)) - G (v (s n i))))^2 ≤
        L^2 * ((∑ i, (base (s n i) ^ r)^2) * ((Mn n * (n * B)) / (η^e)^2)) := by
      have h₀ : 0 ≤ ∑ i, (base (s n i) ^ r)^2 := Finset.sum_nonneg fun i _ => sq_nonneg _
      calc _ = |∑ i, (G (u (s n i)) - G (v (s n i)))|^2 := (sq_abs _).symm
           _ ≤ (|L| * ∑ i, base (s n i) ^ r * c i)^2 := pow_le_pow_left₀ (abs_nonneg _) hsum 2
           _ = L^2 * (∑ i, base (s n i) ^ r * c i)^2 := by rw [mul_pow, sq_abs]
           _ ≤ _ := mul_le_mul_of_nonneg_left (hcs.trans (mul_le_mul_of_nonneg_left hc h₀)) (sq_nonneg L)
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [dn, An]
    · have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
      have he : dn n ^ 2 = (∑ i, (G (u (s n i)) - G (v (s n i))))^2 / (n : ℝ)^2 := by
        simp only [dn, Finset.sum_sub_distrib, ← sub_div, div_pow]
      rw [he]
      apply (div_le_iff₀ (sq_pos_of_pos hn')).2
      refine hsq'.trans_eq ?_
      simp only [An]
      field_simp
  have hd : Tendsto dn atTop (𝓝 0) := by
    have hlim : Tendsto (fun n => L^2 * An n * (Mn n * B / (η^e)^2)) atTop (𝓝 0) := by
      have h := (hA.const_mul (L^2)).mul ((hM.mul_const (B : ℝ)).div_const ((η^e)^2))
      simpa only [zero_mul, zero_div, mul_zero] using h
    have hsq0 := squeeze_zero (fun n => sq_nonneg (dn n)) hbound hlim
    have habs := (Real.continuous_sqrt.tendsto 0).comp hsq0
    simp only [Function.comp_def, Real.sqrt_sq_eq_abs, Real.sqrt_zero] at habs
    exact (tendsto_zero_iff_abs_tendsto_zero _).2 habs
  have hV : Tendsto (fun n => (∑ i, G (v (s n i))) / n) atTop (𝓝 _) := hI.congr fun n => by
    simp only [hvs]
    rfl
  have hsum := hd.add (tendsto_sub_nhds_zero_iff.2 hV)
  rw [zero_add] at hsum
  apply hsum.congr
  intro n
  have hu' : (∑ i, G (u (s n i))) = ∑ i, G ![x n i a,
      (n : ℝ)^p.outInit * upstream E.φ E.data (initial p (z n)) (H - k.val) a i, x' n i a / η^e] :=
    Finset.sum_congr rfl fun i _ => congrArg G (hus n i)
  change ((∑ i, G (u (s n i))) / n - (∑ i, G (v (s n i))) / n) + ((∑ i, G (v (s n i))) / n - _) = _
  rw [hu', sub_add_sub_cancel]
  rfl
/-- Replace the centered coordinate of a path by a bounded scalar rate factor. -/
private def ProbeKetPath.withRate (P : ProbeKetPath) (c : ℝ → ℝ) (c₀ : ℝ)
    (hc : Tendsto c atTop (𝓝 c₀)) (hb : ∀ η, 1 ≤ η → |c η| ≤ 1) : ProbeKetPath where
  row η w := ![P.row η w 0, P.row η w 1, P.row η w 2, c η]
  limit w := ![P.limit w 0, P.limit w 1, P.limit w 2, c₀]
  measurable η hη := measurable_pi_iff.2 fun j => by
    fin_cases j
    · exact measurable_pi_iff.1 (P.measurable η hη) 0
    · exact measurable_pi_iff.1 (P.measurable η hη) 1
    · exact measurable_pi_iff.1 (P.measurable η hη) 2
    · exact measurable_const
  measurableLimit := measurable_pi_iff.2 fun j => by
    fin_cases j
    · exact measurable_pi_iff.1 P.measurableLimit 0
    · exact measurable_pi_iff.1 P.measurableLimit 1
    · exact measurable_pi_iff.1 P.measurableLimit 2
    · exact measurable_const
  tends w := by
    have h := tendsto_pi_nhds.1 (P.tends w)
    apply tendsto_pi_nhds.2
    intro j
    fin_cases j
    · exact h 0
    · exact h 1
    · exact h 2
    · exact hc
  growth := by
    obtain ⟨C,q,hC,hP⟩ := P.growth
    refine ⟨C+1,q,by positivity,fun η hη w => ?_⟩
    have h1 : 1 ≤ (1+‖w‖)^q := one_le_pow₀ (by linarith [norm_nonneg w])
    have hj (i : Fin 4) : |P.row η w i| ≤ (C+1)*(1+‖w‖)^q :=
      ((norm_le_pi_norm _ i).trans (hP η hη w)).trans (by nlinarith only [h1])
    apply (pi_norm_le_iff_of_nonneg (by positivity)).2
    intro j
    fin_cases j
    · exact hj 0
    · exact hj 1
    · exact hj 2
    · exact (hb η hη).trans (by nlinarith only [h1, hC])

/-- The limiting average of a PL kernel is pseudo-Lipschitz in its outer argument. -/
private theorem probe_outer_limit (T : ProbeKetPath) {r : ℕ} (F : Rows (r+4) → ℝ)
    (hF : Blocks.PLx F) :
    Blocks.PLx (fun u : Rows r => ∫ w, F (Fin.append u (T.limit w)) ∂Programs.stdPi 3) := by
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
  obtain ⟨C,q,hC,hbd⟩ := T.growth
  have hlim (w : Rows 3) : ‖T.limit w‖ ≤ C*(1+‖w‖)^q :=
    le_of_tendsto (T.tends w).norm ((eventually_ge_atTop (1 : ℝ)).mono fun η hη => hbd η hη w)
  refine ⟨_,_,hprod.integral T.measurableLimit.aestronglyMeasurable ?_⟩
  refine ((Programs.integrable_one_add_norm_pow_stdPi 3 (q*(p+1))).const_mul ((1+C)^(p+1))).mono'
    ((measurable_const.add T.measurableLimit.norm).pow_const _).aestronglyMeasurable
    (ae_of_all _ fun w => ?_)
  have h1 : 1 ≤ (1+‖w‖)^q := one_le_pow₀ (by linarith [norm_nonneg w])
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), pow_mul, ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) (by nlinarith only [hlim w, h1]) _

/-- At a square layer the bar integrates against the limiting operand pair. -/
private theorem probe_hidden_bar (l : Fin (H+1)) {τ : ℝ} (hτ : 0 < τ) (T : ProbeKetPath)
    (hnn : ∀ w, 0 ≤ T.limit w 0 ∧ 0 ≤ T.limit w 2)
    (hpos : 0 < ∫ w, T.limit w 0 * T.limit w 2 ∂Programs.stdPi 3) :
    ∃ A : ProbeBar, (∀ x, A.q x = -E.Q l.castSucc 0 (fun _ => -(τ*x))) ∧
      ∀ s, A.eval s = ∫ w, A.q (s * T.limit w 0) * T.limit w 2 ∂Programs.stdPi 3 := by
  let q (x : ℝ) := -E.Q l.castSucc 0 (fun _ => -(τ*x))
  let pair (w : Rows 3) : ℝ × ℝ := (T.limit w 0, T.limit w 2)
  have hpair : Measurable pair := ((measurable_pi_apply 0).comp T.measurableLimit).prodMk
    ((measurable_pi_apply 2).comp T.measurableLimit)
  let μ := (Programs.stdPi 3).map pair
  have hqpl : Blocks.PLx (fun u : Rows 1 => q (u 0)) := by
    have h := Blocks.PLx.comp_pl (E.optimizer.regular l.castSucc 0)
      (fun _ : Fin 1 => (Blocks.PLx.coord (0 : Fin 1)).const_mul (-τ))
    simpa only [q, neg_mul, one_mul] using h.const_mul (-1)
  have hq : Continuous q := by
    obtain ⟨_,_,h⟩ := hqpl
    exact h.continuous.comp (continuous_pi fun _ => continuous_id)
  have hs (x : ℝ) : SignType.sign (q x) = SignType.sign x := by
    have h := E.optimizer.first l.castSucc (-(τ*x))
    rcases lt_trichotomy x 0 with hx | rfl | hx
    · have hp := sign_eq_one_iff.mp (h.trans (sign_pos (neg_pos.mpr
        (mul_neg_of_pos_of_neg hτ hx))))
      exact (sign_neg (neg_neg_of_pos hp)).trans (sign_neg hx).symm
    · have hz : E.Q l.castSucc 0 (fun _ => (0 : ℝ)) = 0 := by
        apply sign_eq_zero_iff.mp
        simpa using h
      simp [q, hz]
    · have hn := sign_eq_neg_one_iff.mp (h.trans (sign_neg (neg_neg_of_pos (mul_pos hτ hx))))
      exact (sign_pos (neg_pos.mpr hn)).trans (sign_pos hx).symm
  have heval (f : ℝ × ℝ → ℝ) (hf : Measurable f) :
      ∫ xy, f xy ∂μ = ∫ w, f (pair w) ∂Programs.stdPi 3 :=
    integral_map hpair.aemeasurable hf.aestronglyMeasurable
  have hint (f : ℝ × ℝ → ℝ) (hf : Measurable f)
      (h : Integrable (fun w => f (pair w)) (Programs.stdPi 3)) : Integrable f μ :=
    (integrable_map_measure hf.aestronglyMeasurable hpair.aemeasurable).2 h
  have hprod : Measurable (fun xy : ℝ × ℝ => xy.1 * xy.2) := measurable_fst.mul measurable_snd
  have hmeas (s : ℝ) : Measurable (fun xy : ℝ × ℝ => q (s*xy.1) * xy.2) :=
    (hq.measurable.comp (measurable_fst.const_mul s)).mul measurable_snd
  have hresp (s : ℝ) : Blocks.PLx (fun u : Rows 4 => q (s * u 0) * u 2) :=
    (Blocks.PLx.comp_pl hqpl (fun _ : Fin 1 => (Blocks.PLx.coord (0 : Fin 4)).const_mul s)).mul
      (Blocks.PLx.coord 2)
  refine ⟨{ μ := μ
            q := q
            sign := hs
            aligned := ?_
            pair_integrable := hint _ hprod (T.test_limit ((Blocks.PLx.coord 0).mul (Blocks.PLx.coord 2))).1
            pairing := ?_
            integrable := fun s => hint _ (hmeas s) (T.test_limit (hresp s)).1
            continuous := ?_ }, fun _ => rfl, fun s => heval _ (hmeas s)⟩
  · exact (ae_map_iff hpair.aemeasurable (measurableSet_le measurable_const hprod)).2
      (ae_of_all _ fun w => mul_nonneg (hnn w).1 (hnn w).2)
  · rw [heval _ hprod]
    exact hpos
  · have hk : Blocks.PLx (fun v : Rows (1+4) => q (v 0 * v 1) * v 3) :=
      (Blocks.PLx.comp_pl hqpl (fun _ : Fin 1 => (Blocks.PLx.coord 0).mul (Blocks.PLx.coord 1))).mul
        (Blocks.PLx.coord 3)
    obtain ⟨_,_,h⟩ := probe_outer_limit T _ hk
    refine (h.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)).congr fun s => ?_
    exact (heval _ (hmeas s)).symm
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

/-- Selected-column row in rate units: initial pair, preactivation and its centered copy. -/
def ProbeRow.rateRow (R : ProbeRow) (φ : ℝ → ℝ) (e : ℝ) (y : ℝ → Rows 3 → ℝ) (η : ℝ)
    (w : Rows 3) : Rows 4 :=
  ![φ (R.σ * w 0), R.τ * w 2, y η w, y η w - φ (R.σ * w 0) / η^e]

/-- Induction state of the selected column: its limiting row and unfolded preactivation path. -/
structure ProbeLayer (δ : ℝ) (a : Fin B) (l : Fin (H+1)) where
  R : ProbeRow
  y : ℝ → Rows 3 → ℝ
  spec : R.σ = E.initDeviation a l.val ∧ (l = Fin.last H → R.τ = 1) ∧
    match R.drive with
    | ProbeDrive.active bar => p.radius l.castSucc = 0 ∧
        ∀ x, bar.q x = -E.Q l.castSucc 0 (fun _ => -(R.τ * x))
    | ProbeDrive.inactive _ _ _ _ => 0 < p.radius l.castSucc
  pl : ∀ η, 0 < η → Blocks.PLx (y η)
  tends : ∀ w, Tendsto (fun η => y η w) atTop
    (𝓝 (R.drive.eval (R.σ * w 0) (w 1) (deriv E.φ (R.σ * w 0) * w 2)))
  growth : ∃ C : ℝ, ∃ k : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ w, |y η w| ≤ C*(1+‖w‖)^k
  width : ∀ η, 0 < η → ∀ F : Rows 4 → ℝ, Blocks.PLx F → Vanishes (fun n z =>
    (∑ i, F (E.probeColumnSample p a a l false η (probePower p δ l / δ) z i)) / n -
      ∫ w, F (R.rateRow E.φ (probePower p δ l / δ) y η w) ∂Programs.stdPi 3)

variable {E p}

/-- Lift the state to its preactivation and postactivation paths, folded over the upstream sign. -/
private theorem ProbeLayer.paths {δ : ℝ} {a : Fin B} {l : Fin (H+1)} (S : E.ProbeLayer p δ a l)
    (hδ : ReluAsymptote E.φ δ) (hq : 0 < probePower p δ l) :
    let q := probePower p δ l
    ∃ U P : ProbeKetPath,
      (∀ η w, U.row η w = S.R.rateRow E.φ (q/δ) S.y η w) ∧
      (∀ η, 0 < η → ∀ F : Rows 4 → ℝ, Blocks.PLx F →
        Integrable (fun w => F (U.row η w)) (Programs.stdPi 3)) ∧
      S.R.realizes E.φ δ q false U.fold ∧
      (∀ η w, P.row η w = probePostMap E.φ δ q η (U.row η w)) ∧
      S.R.realizes E.φ δ q true P.fold := by
  intro q
  let z (w : Rows 3) := S.R.drive.eval (S.R.σ * w 0) (w 1) (deriv E.φ (S.R.σ * w 0) * w 2)
  have hsel (v : Bool) (w : Rows 3) : z (probeFold v w) = S.R.pre E.φ (if v then 1 else -1) w := by
    rw [probeFold_coords]
    rfl
  have hz : Measurable z := by
    have he : z = fun w => if 0 ≤ w 2 then S.R.pre E.φ 1 w else S.R.pre E.φ (-1) w := by
      funext w
      by_cases h : 0 ≤ w 2
      · simp [z, ProbeRow.pre, h, abs_of_nonneg h]
      · simp [z, ProbeRow.pre, h, abs_of_neg (lt_of_not_ge h)]
    rw [he]
    exact Measurable.ite (measurableSet_le measurable_const (measurable_pi_apply 2))
      (E.probe_value_continuous S.R hδ.1 false 1).measurable
      (E.probe_value_continuous S.R hδ.1 false (-1)).measurable
  obtain ⟨U,hU,hint,hreal⟩ := E.probe_scalar_path S.R (q := q) (δ := δ) (div_pos hq hδ.1)
    S.y z S.pl hz S.tends S.growth
  have hfalse := hreal hsel
  obtain ⟨P,hP⟩ := probe_post_path E hδ hq U
  refine ⟨U,P,hU,hint,hfalse,hP,fun v w => ?_⟩
  obtain ⟨h,hh,hrow⟩ := hfalse v w
  refine ⟨h,hh,?_⟩
  filter_upwards [hrow, eventually_gt_atTop (0 : ℝ)] with η hrow hη
  have recover : η^(q/δ) * (h η / η^(q/δ)) = h η := by
    field_simp [(Real.rpow_pos_of_pos hη (q/δ)).ne']
  change P.row η (probeFold v w) = _
  rw [hP]
  change probePostMap E.φ δ q η ((U.fold v).row η w) = _
  rw [hrow]
  simp [probePostMap, recover, sub_div]

/-- Both readings of the selected column have folded kets with the state's signed limit. -/
private theorem ProbeLayer.columns {δ : ℝ} {a : Fin B} {l : Fin (H+1)} (S : E.ProbeLayer p δ a l)
    (hδ : ReluAsymptote E.φ δ) (hq : 0 < probePower p δ l) (post : Bool) :
    ∃ T : E.ProbeColumnKets p a a l post (probeColumnPower p δ l post),
      ∀ v w, (T.half v).limit w = S.R.signedLimit E.φ δ post v w := by
  obtain ⟨U,_,hU,hint,hfalse,_,_⟩ := S.paths hδ hq
  let T : E.ProbeColumnKets p a a l false (probePower p δ l / δ) := ⟨U.fold, fun η hη F hF => by
    have he : (∫ w, F (S.R.rateRow E.φ (probePower p δ l / δ) S.y η w) ∂Programs.stdPi 3) =
        ((∫ w, F ((U.fold true).row η w) ∂Programs.stdPi 3) +
          (∫ w, F ((U.fold false).row η w) ∂Programs.stdPi 3)) / 2 :=
      (integral_congr_ae (ae_of_all _ fun w => congrArg F (hU η w).symm)).trans
        (probe_fold_integral (hint η hη F hF))
    exact he ▸ S.width η hη F hF⟩
  cases post
  · exact ⟨T, E.probe_selected_limit S.R hδ hq false T.half hfalse⟩
  · obtain ⟨V,hV⟩ := E.probe_post_kets p hδ hq S.R T
    exact ⟨V, E.probe_selected_limit S.R hδ hq true V.half (hV hfalse)⟩

variable (E p)

/-- A path with the folded signed limit pairs positively with both initial coordinates. -/
private theorem probe_fold_pairing (R : ProbeRow) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (P : ProbeKetPath) (hP : ∀ v w, (P.fold v).limit w = R.signedLimit E.φ δ true v w)
    (back : Bool) :
    0 < ∫ w, (if back then P.limit w 1 else P.limit w 0) * P.limit w 2 ∂Programs.stdPi 3 := by
  let F (u : Rows 4) := (if back then u 1 else u 0) * u 2
  have hF : Blocks.PLx F := by
    cases back
    · exact (Blocks.PLx.coord 0).mul (Blocks.PLx.coord 2)
    · exact (Blocks.PLx.coord 1).mul (Blocks.PLx.coord 2)
  have hhalf (v : Bool) : Integrable (fun w => F (R.signedLimit E.φ δ true v w)) (Programs.stdPi 3) :=
    ((P.fold v).test_limit hF).1.congr (ae_of_all _ fun w => congrArg F (hP v w))
  have he (w : Rows 3) : (F (R.signedLimit E.φ δ true true w) + F (R.signedLimit E.φ δ true false w)) / 2 =
      R.pairTest E.φ δ back id w := by
    cases back <;> simp [F, ProbeRow.signedLimit, ProbeRow.pairTest] <;> ring
  have hint : Integrable (R.pairTest E.φ δ back id) (Programs.stdPi 3) :=
    (((hhalf true).add (hhalf false)).div_const 2).congr (ae_of_all _ he)
  have hpos := E.probe_pair_pos R δ hδ back id continuous_id (fun _ h => h) (fun _ h => h) hint
  have hfold := probe_fold_integral (P.test_limit hF).1
  have hv (v : Bool) : (∫ w, F (P.limit (probeFold v w)) ∂Programs.stdPi 3) =
      ∫ w, F (R.signedLimit E.φ δ true v w) ∂Programs.stdPi 3 :=
    integral_congr_ae (ae_of_all _ fun w => congrArg F (hP v w))
  rw [hv true, hv false, ← integral_add (hhalf true) (hhalf false), ← integral_div] at hfold
  change 0 < ∫ w, F (P.limit w) ∂Programs.stdPi 3
  rw [hfold]
  exact hpos.trans_eq (integral_congr_ae (ae_of_all _ fun w => (he w).symm))
/-- An active layer at or before `l` gives a positive rate power. -/
private theorem probe_power_pos {δ : ℝ} (hδ : 0 < δ) (l : Fin (H+1))
    (hl : ∃ j ≤ l, p.radius j.castSucc = 0) : 0 < probePower p δ l := by
  obtain ⟨j,hjl,hj⟩ := hl
  unfold probePower
  apply Finset.sum_pos'
  · intro i _
    split_ifs
    · exact pow_nonneg hδ.le _
    · exact le_rfl
  · exact ⟨j, Finset.mem_univ j, by
      rw [if_pos ⟨hjl,hj⟩]
      exact pow_pos hδ _⟩

/-- The input layer starts the induction from the ordinary Gaussian input row. -/
private theorem probe_layer_zero (hi : p.InitStable) (hg : p.InitFaithful) (a : Fin B)
    (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ) (hrad : p.radius 0 = 0) :
    Nonempty (E.ProbeLayer p δ a 0) := by
  let σ := E.initDeviation a 0
  let τ := Real.sqrt (∏ j ∈ Finset.Icc 1 H, E.slopeEnergy a j)
  have hτ : 0 < τ := Real.sqrt_pos.2 (Finset.prod_pos fun m _ => E.slopeEnergy_pos a ha m)
  obtain ⟨bar,hbar,hsum⟩ := E.probe_input_bar a ha hτ
  obtain ⟨U,hI,hU⟩ := E.probe_input_kets p hi hg a a hrad
  have hpow : probePower p δ (0 : Fin (H+1)) / δ = 1 := by
    have hqd : probePower p δ (0 : Fin (H+1)) = δ := by
      unfold probePower
      rw [Finset.sum_eq_single 0]
      · simp [hrad]
      · intro i _ hi0
        exact if_neg fun h => hi0 (le_antisymm h.1 (Fin.zero_le _))
      · simp
    rw [hqd, div_self hδ.1.ne']
  let R : ProbeRow := ⟨σ, τ, E.initDeviation_pos a ha 0, hτ, ProbeDrive.active bar⟩
  let y (η : ℝ) (w : Rows 3) := η⁻¹*(σ*w 0) + E.probeInputSlope a a (σ*w 0) (τ*w 2)
  have hrow (η : ℝ) (w : Rows 3) : U.row η w = R.rateRow E.φ 1 y η w := by
    rw [hU rfl]
    funext j
    fin_cases j
    · rfl
    · rfl
    · rfl
    · change η⁻¹*(σ*w 0 - E.φ (σ*w 0)) + E.probeInputSlope a a (σ*w 0) (τ*w 2) =
        η⁻¹*(σ*w 0) + E.probeInputSlope a a (σ*w 0) (τ*w 2) - E.φ (σ*w 0) / η^(1 : ℝ)
      rw [Real.rpow_one]
      ring
  have hd (w : Rows 3) : E.probeInputSlope a a (σ*w 0) (τ*w 2) =
      bar.eval (deriv E.φ (σ*w 0) * w 2) := by
    rw [hsum, probeInputSlope]
    apply Finset.sum_congr rfl
    intro j _
    rw [hbar, show τ*((deriv E.φ (σ*w 0) * w 2)*E.data a j) =
      ((τ*w 2) * deriv E.φ (σ*w 0))*E.data a j by ring]
  refine ⟨{ R := R, y := y, spec := ⟨rfl, fun h => ?_, hrad, hbar⟩, pl := fun η _ => ?_,
            tends := fun w => ?_, growth := ?_, width := fun η hη F hF => ?_ }⟩
  · have hH : H = 0 := by simpa using (congrArg Fin.val h).symm
    subst hH
    simp [R, τ]
  · exact Blocks.PLx.comp_pl (probe_input_row_pl E a a 2)
      (s := fun j (w : Rows 3) => (![η⁻¹, σ*w 0, σ*w 0, τ*w 2] : Rows 4) j) (fun j => by
        fin_cases j
        · exact Blocks.PLx.const _
        · exact (Blocks.PLx.coord (0 : Fin 3)).const_mul σ
        · exact (Blocks.PLx.coord (0 : Fin 3)).const_mul σ
        · exact (Blocks.PLx.coord (2 : Fin 3)).const_mul τ)
  · change Tendsto _ atTop (𝓝 (bar.eval (deriv E.φ (σ*w 0) * w 2)))
    rw [← hd]
    simpa only [zero_mul, zero_add] using
      (tendsto_inv_atTop_zero.mul_const (σ*w 0)).add_const (E.probeInputSlope a a (σ*w 0) (τ*w 2))
  · obtain ⟨C,q,hC,hgr⟩ := U.growth
    refine ⟨C,q,hC,fun η hη w => ?_⟩
    rw [show y η w = U.row η w 2 from (congrFun (hrow η w) 2).symm]
    exact (norm_le_pi_norm (U.row η w) 2).trans (hgr η hη w)
  · have h := (hI η hη F hF).2
    rw [hpow]
    simpa only [hrow] using h

/-- A hidden matrix maps the operand path of its input to the next selected-column state. -/
private theorem probe_layer_step (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (k : Fin H) (P : ProbeKetPath)
    (hP : ∀ η, 0 < η → Programs.Outer.CoordPL (P.row η))
    (hnn : ∀ η, 0 < η → ∀ w, 0 ≤ P.row η w 0 ∧ 0 ≤ P.row η w 2)
    (hin : ∀ η, 0 < η → ∀ G : Rows 3 → ℝ, Blocks.PLx G → Vanishes (fun n (z : Draw H d n) =>
      (∑ j, G ![E.feature true k.castSucc (initial p z) j a,
          (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H - k.val) a j,
          E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) j a /
            η^(probePower p δ k.succ / δ)]) / n -
        ∫ w, G ![P.row η w 0, P.row η w 1,
          P.row η w 2 * (if p.radius k.succ.castSucc = 0 then η⁻¹ else 1)] ∂Programs.stdPi 3))
    (hfor : p.radius k.succ.castSucc = 0 → 0 < ∫ w, P.limit w 0 * P.limit w 2 ∂Programs.stdPi 3)
    (hback : p.radius k.succ.castSucc ≠ 0 →
      0 < ∫ w, P.limit w 1 * P.limit w 2 ∂Programs.stdPi 3) :
    Nonempty (E.ProbeLayer p δ a k.succ) := by
  classical
  let l := k.succ
  let e := probePower p δ l / δ
  let σ := E.initDeviation a (k.val+1)
  have hσ : 0 < σ := E.initDeviation_pos a ha _
  let energy := ∏ m ∈ Finset.Icc (k.val+1) H, E.slopeEnergy a m
  have henergy : 0 < energy := Finset.prod_pos fun m _ => E.slopeEnergy_pos a ha m
  let τ := Real.sqrt (∏ m ∈ Finset.Icc (k.val+2) H, E.slopeEnergy a m)
  have hτ : 0 < τ := Real.sqrt_pos.2 (Finset.prod_pos fun m _ => E.slopeEnergy_pos a ha m)
  let c (η : ℝ) : ℝ := if p.radius l.castSucc = 0 then η⁻¹ else 1
  let c₀ : ℝ := if p.radius l.castSucc = 0 then 0 else 1
  have hc : Tendsto c atTop (𝓝 c₀) := by
    by_cases h : p.radius l.castSucc = 0
    · simpa only [c, c₀, if_pos h] using tendsto_inv_atTop_zero
    · simpa only [c, c₀, if_neg h] using (tendsto_const_nhds : Tendsto (fun _ : ℝ => (1 : ℝ)) atTop _)
  have hcb (η : ℝ) (hη : 1 ≤ η) : |c η| ≤ 1 := by
    by_cases h : p.radius l.castSucc = 0
    · simp only [c, if_pos h]
      rw [abs_of_nonneg (inv_nonneg.2 (zero_le_one.trans hη))]
      exact inv_le_one_of_one_le₀ hη
    · simp [c, h]
  let T := P.withRate c c₀ hc hcb
  have hT (η : ℝ) (hη : 0 < η) : Programs.Outer.CoordPL (T.row η) := by
    intro j
    fin_cases j
    · exact hP η hη 0
    · exact hP η hη 1
    · exact hP η hη 2
    · exact Blocks.PLx.const (c η)
  let gate (u : Rows 2) := u 1 * deriv E.φ (u 0)
  let kxy (v : Rows 6) := v 2 * (v 4 * v 5)
  let kyy (v : Rows 6) := (v 4 * v 5)^2
  let kernel (v : Rows 6) := (gate ![v 0, v 1] * (v 3*(v 4*v 5))) / energy +
    if p.radius l.castSucc = 0 then -E.Q l.castSucc 0 (fun _ => -(gate ![v 0, v 1]*v 2)) * v 4 else 0
  have hxy (u : Rows 2) (v : Rows 4) : kxy (Fin.append u v) = v 0 * (v 2 * v 3) := by
    rw [probe_append_coords]
    rfl
  have hyy (u : Rows 2) (v : Rows 4) : kyy (Fin.append u v) = (v 2 * v 3)^2 := by
    rw [probe_append_coords]
    rfl
  have hke (u : Rows 2) (v : Rows 4) : kernel (Fin.append u v) =
      (gate u * (v 1*(v 2*v 3))) / energy +
        if p.radius l.castSucc = 0 then -E.Q l.castSucc 0 (fun _ => -(gate u*v 0)) * v 2 else 0 := by
    rw [probe_append_coords]
    rfl
  have hkxy : Blocks.PLx kxy := (Blocks.PLx.coord 2).mul ((Blocks.PLx.coord 4).mul (Blocks.PLx.coord 5))
  have hkyy : Blocks.PLx kyy := by
    have ht := (Blocks.PLx.coord (4 : Fin 6)).mul (Blocks.PLx.coord 5)
    simpa only [kyy, pow_two] using ht.mul ht
  have hgate : Blocks.PLx (fun v : Rows 6 => gate ![v 0, v 1]) := (Blocks.PLx.coord (1 : Fin 6)).mul
    (Blocks.PLx.comp_pl E.activation.derivative (fun _ : Fin 1 => Blocks.PLx.coord 0))
  have hker : Blocks.PLx kernel := by
    have hd := (hgate.mul ((Blocks.PLx.coord 3).mul ((Blocks.PLx.coord 4).mul (Blocks.PLx.coord 5)))).mul_const
      energy⁻¹
    by_cases h : p.radius l.castSucc = 0
    · have hQ := Blocks.PLx.comp_pl (E.optimizer.regular l.castSucc 0)
        (fun _ : Fin 1 => (hgate.mul (Blocks.PLx.coord 2)).const_mul (-1))
      simpa only [kernel, if_pos h, div_eq_mul_inv, neg_one_mul] using
        hd.add ((hQ.const_mul (-1)).mul (Blocks.PLx.coord 4))
    · simpa only [kernel, if_neg h, add_zero, div_eq_mul_inv] using hd
  let avg (F : Rows 6 → ℝ) (W : Rows 3 → Rows 4) (u : Rows 2) :=
    ∫ w, F (Fin.append u (W w)) ∂Programs.stdPi 3
  obtain ⟨hgpl,_,hgt,Mg,r,hMg,hshift⟩ := probe_outer_path T (r := 2) kernel hker hT
  obtain ⟨_,_,hct,Mc,rc,hMc,hcov⟩ := probe_outer_path T (r := 2) kxy hkxy hT
  obtain ⟨_,_,hst,Ms,rs,hMs,hsize⟩ := probe_outer_path T (r := 2) kyy hkyy hT
  let cov (η : ℝ) := avg kxy (T.row η) 0
  let size (η : ℝ) := avg kyy (T.row η) 0
  let t₀ := avg kxy T.limit 0
  let s₀ := avg kyy T.limit 0
  let g (η : ℝ) := avg kernel (T.row η)
  let g₀ := avg kernel T.limit
  let init (w : Rows 3) : Rows 2 := ![σ*w 0, τ*w 2]
  let y (η : ℝ) (w : Rows 3) :=
    (cov η/σ)*w 0 + Real.sqrt (size η - (cov η/σ)^2)*w 1 + g η (init w)
  let z₀ (w : Rows 3) := (t₀/σ)*w 0 + Real.sqrt (s₀ - (t₀/σ)^2)*w 1 + g₀ (init w)
  have hinit (j : Fin 2) : Blocks.PLx (fun w => init w j) := by
    fin_cases j
    · exact (Blocks.PLx.coord (0 : Fin 3)).const_mul σ
    · exact (Blocks.PLx.coord (2 : Fin 3)).const_mul τ
  have hy (η : ℝ) (hη : 0 < η) : Blocks.PLx (y η) :=
    (((Blocks.PLx.coord (0 : Fin 3)).const_mul _).add
      ((Blocks.PLx.coord (1 : Fin 3)).const_mul _)).add (Blocks.PLx.comp_pl (hgpl η hη) hinit)
  have hyt (w : Rows 3) : Tendsto (fun η => y η w) atTop (𝓝 (z₀ w)) := by
    have hbt := (hct 0).div_const σ
    have hsq := (Real.continuous_sqrt.tendsto _).comp ((hst 0).sub (hbt.pow 2))
    exact ((hbt.mul_const (w 0)).add (hsq.mul_const (w 1))).add (hgt (init w))
  have hyg : ∃ C : ℝ, ∃ j : ℕ, 0 ≤ C ∧ ∀ η, 1 ≤ η → ∀ w, |y η w| ≤ C*(1+‖w‖)^j := by
    let scale := |σ|+|τ|
    have hscale : 0 ≤ scale := add_nonneg (abs_nonneg _) (abs_nonneg _)
    let M := Mg*(1+scale)^r
    have hM : 0 ≤ M := mul_nonneg hMg (by positivity)
    refine ⟨(Mc/σ + Real.sqrt Ms) + M, r+1, by positivity, fun η hη w => ?_⟩
    have hcη : |cov η| ≤ Mc := by
      simpa only [norm_zero, add_zero, one_pow, mul_one] using hcov η hη (0 : Rows 2)
    have hsη : |size η| ≤ Ms := by
      simpa only [norm_zero, add_zero, one_pow, mul_one] using hsize η hη (0 : Rows 2)
    have hd₁ : |cov η/σ| ≤ Mc/σ := by
      rw [abs_div, abs_of_pos hσ]
      exact div_le_div_of_nonneg_right hcη hσ.le
    have hd₂ : |Real.sqrt (size η - (cov η/σ)^2)| ≤ Real.sqrt Ms := by
      rw [abs_of_nonneg (Real.sqrt_nonneg _)]
      exact Real.sqrt_le_sqrt (by linarith only [le_abs_self (size η), hsη, sq_nonneg (cov η/σ)])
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
    let N := (1+‖w‖)^(r+1)
    have hw : 1 ≤ 1+‖w‖ := by linarith [norm_nonneg w]
    have hn : ‖w‖ ≤ N := by
      calc ‖w‖ ≤ (1+‖w‖)^1 := by simp
           _ ≤ N := pow_le_pow_right₀ hw (by omega)
    have hN : 0 ≤ N := (norm_nonneg w).trans hn
    have hg' : |g η (init w)| ≤ M*N := by
      calc |g η (init w)| ≤ Mg*(1+‖init w‖)^r := hshift η hη _
           _ ≤ Mg*((1+scale)*(1+‖w‖))^r := mul_le_mul_of_nonneg_left
             (pow_le_pow_left₀ (by positivity) hiw' r) hMg
           _ = M*(1+‖w‖)^r := by rw [mul_pow, ← mul_assoc]
           _ ≤ M*N := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hw (Nat.le_succ r)) hM
    have h₀ : |(cov η/σ)*w 0| ≤ (Mc/σ)*N := by
      rw [abs_mul]
      exact mul_le_mul hd₁ ((norm_le_pi_norm w 0).trans hn) (abs_nonneg _) (div_nonneg hMc hσ.le)
    have h₁ : |Real.sqrt (size η - (cov η/σ)^2)*w 1| ≤ Real.sqrt Ms*N := by
      rw [abs_mul]
      exact mul_le_mul hd₂ ((norm_le_pi_norm w 1).trans hn) (abs_nonneg _) (Real.sqrt_nonneg _)
    calc |y η w| ≤ |(cov η/σ)*w 0| + |Real.sqrt (size η - (cov η/σ)^2)*w 1| + |g η (init w)| :=
          (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)
         _ ≤ (Mc/σ)*N + Real.sqrt Ms*N + M*N := add_le_add (add_le_add h₀ h₁) hg'
         _ = _ := by ring
  have hLnn (w : Rows 3) : 0 ≤ T.limit w 0 ∧ 0 ≤ T.limit w 2 := by
    have h := tendsto_pi_nhds.1 (P.tends w)
    exact ⟨ge_of_tendsto (h 0) ((eventually_gt_atTop (0 : ℝ)).mono fun η hη => (hnn η hη w).1),
      ge_of_tendsto (h 2) ((eventually_gt_atTop (0 : ℝ)).mono fun η hη => (hnn η hη w).2)⟩
  have ht₀ : t₀ = ∫ w, P.limit w 0 * (P.limit w 2 * c₀) ∂Programs.stdPi 3 :=
    integral_congr_ae (ae_of_all _ fun w => hxy 0 (T.limit w))
  have hs₀ : s₀ = ∫ w, (P.limit w 2 * c₀)^2 ∂Programs.stdPi 3 :=
    integral_congr_ae (ae_of_all _ fun w => hyy 0 (T.limit w))
  have hg₀ (u : Rows 2) : g₀ u = ∫ w, (gate u * (P.limit w 1*(P.limit w 2*c₀))) / energy +
      (if p.radius l.castSucc = 0 then -E.Q l.castSucc 0 (fun _ => -(gate u*P.limit w 0)) * P.limit w 2
        else 0) ∂Programs.stdPi 3 :=
    integral_congr_ae (ae_of_all _ fun w => hke u (T.limit w))
  obtain ⟨D,hD,hz⟩ : ∃ D : ProbeDrive, (match D with
        | ProbeDrive.active bar => p.radius l.castSucc = 0 ∧
            ∀ x, bar.q x = -E.Q l.castSucc 0 (fun _ => -(τ * x))
        | ProbeDrive.inactive _ _ _ _ => 0 < p.radius l.castSucc) ∧
      ∀ w, z₀ w = D.eval (σ*w 0) (w 1) (deriv E.φ (σ*w 0) * w 2) := by
    by_cases hact : p.radius l.castSucc = 0
    · obtain ⟨A,hAq,hAe⟩ := E.probe_hidden_bar l hτ T hLnn (hfor hact)
      have hc0 : c₀ = 0 := if_pos hact
      refine ⟨ProbeDrive.active A, ⟨hact, hAq⟩, fun w => ?_⟩
      change _ = A.eval _
      have ht : t₀ = 0 := by simp [ht₀, hc0]
      have hs : s₀ = 0 := by simp [hs₀, hc0]
      simp only [z₀, ht, hs, hg₀, hc0, if_pos hact, hAe, hAq]
      simp only [zero_div, zero_mul, mul_zero, zero_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
        sub_self, Real.sqrt_zero, zero_add]
      refine integral_congr_ae (ae_of_all _ fun w' => ?_)
      change -E.Q l.castSucc 0 (fun _ => -(τ*w 2*deriv E.φ (σ*w 0)*P.limit w' 0)) * P.limit w' 2 =
        -E.Q l.castSucc 0 (fun _ => -(τ*(deriv E.φ (σ*w 0)*w 2*P.limit w' 0))) * P.limit w' 2
      rw [show τ*w 2*deriv E.φ (σ*w 0)*P.limit w' 0 = τ*(deriv E.φ (σ*w 0)*w 2*P.limit w' 0) by ring]
    · have hc1 : c₀ = 1 := if_neg hact
      let c₁ := ∫ w, P.limit w 1 * P.limit w 2 ∂Programs.stdPi 3
      refine ⟨ProbeDrive.inactive (t₀/σ^2) (Real.sqrt (s₀ - (t₀/σ)^2)) (τ*c₁/energy)
        (div_pos (mul_pos hτ (hback hact)) henergy),
        lt_of_le_of_ne (hb.1 _) (Ne.symm hact), fun w => ?_⟩
      change _ = t₀/σ^2*(σ*w 0) + Real.sqrt (s₀ - (t₀/σ)^2)*w 1 + τ*c₁/energy*(deriv E.φ (σ*w 0)*w 2)
      have hgw : g₀ (init w) = τ*w 2*deriv E.φ (σ*w 0)*c₁/energy := by
        rw [hg₀]
        simp only [hc1, if_neg hact, mul_one, add_zero]
        rw [integral_div, integral_const_mul]
        rfl
      simp only [z₀, hgw]
      field_simp
  let R : ProbeRow := ⟨σ, τ, hσ, hτ, D⟩
  refine ⟨{ R := R, y := y, spec := ⟨rfl, fun h => ?_, hD⟩, pl := hy,
            tends := fun w => hz w ▸ hyt w, growth := hyg, width := fun η hη F hF => ?_ }⟩
  · have hk : k.val+1 = H := by simpa using congrArg Fin.val h
    simp [R, τ, show k.val+2 = H+1 by omega]
  · let W (w : Rows 3) : Rows 3 := ![P.row η w 0, P.row η w 1, P.row η w 2 * c η]
    have hW (j : Fin 3) : Blocks.PLx (fun w => W w j) := by
      fin_cases j
      · exact hP η hη 0
      · exact hP η hη 1
      · exact (show Blocks.PLx (fun w => P.row η w 2) from hP η hη 2).mul_const (c η)
    let tT := ∫ w, W w 0 * W w 2 ∂Programs.stdPi 3
    let sT := ∫ w, (W w 2)^2 ∂Programs.stdPi 3
    let cT := ∫ w, W w 1 * W w 2 ∂Programs.stdPi 3
    let shiftT (u : Rows 2) : ℝ := gate u * cT / energy + if p.radius l.castSucc = 0 then
      η * ∫ w, -E.Q l.castSucc 0 (fun _ => -(gate u * W w 0)) * W w 2 ∂Programs.stdPi 3 else 0
    let hT' (w : Rows 3) := (tT/σ) * w 0 + Real.sqrt (sT - (tT/σ)^2) * w 1 + shiftT ![σ * w 0, τ * w 2]
    have hcovη : cov η = tT := integral_congr_ae (ae_of_all _ fun w => hxy 0 (T.row η w))
    have hsizeη : size η = sT := integral_congr_ae (ae_of_all _ fun w => hyy 0 (T.row η w))
    have hintT (F : Rows 4 → ℝ) (hF : Blocks.PLx F) :
        Integrable (fun w => F (T.row η w)) (Programs.stdPi 3) := by
      obtain ⟨_,_,h⟩ := Blocks.PLx.comp_pl hF (hT η hη)
      exact (Rate.memLp_four_of_pl h).integrable (by norm_num)
    have hshiftη (u : Rows 2) : g η u = shiftT u := by
      have he : g η u = ∫ w, (gate u * (P.row η w 1*(P.row η w 2*c η))) / energy +
          (if p.radius l.castSucc = 0 then
            -E.Q l.castSucc 0 (fun _ => -(gate u*P.row η w 0)) * P.row η w 2 else 0) ∂Programs.stdPi 3 :=
        integral_congr_ae (ae_of_all _ fun w => hke u (T.row η w))
      rw [he]
      by_cases hact : p.radius l.castSucc = 0
      · have hA : Blocks.PLx (fun v : Rows 4 => (gate u * (v 1*(v 2*v 3))) / energy) := by
          simpa only [div_eq_mul_inv] using (((Blocks.PLx.coord (1 : Fin 4)).mul
            ((Blocks.PLx.coord 2).mul (Blocks.PLx.coord 3))).const_mul (gate u)).mul_const energy⁻¹
        have hBq := Blocks.PLx.comp_pl (E.optimizer.regular l.castSucc 0)
          (fun _ : Fin 1 => ((Blocks.PLx.coord (0 : Fin 4)).const_mul (gate u)).const_mul (-1))
        have hBpl : Blocks.PLx (fun v : Rows 4 =>
            -E.Q l.castSucc 0 (fun _ => -(gate u*v 0)) * v 2) := by
          simpa only [neg_one_mul] using (hBq.const_mul (-1)).mul (Blocks.PLx.coord 2)
        have hcη : c η = η⁻¹ := if_pos hact
        simp only [if_pos hact, shiftT]
        have hiA : Integrable (fun w => (gate u * (P.row η w 1*(P.row η w 2*c η))) / energy)
            (Programs.stdPi 3) := hintT _ hA
        have hiB : Integrable (fun w => -E.Q l.castSucc 0 (fun _ => -(gate u*P.row η w 0)) *
            P.row η w 2) (Programs.stdPi 3) := hintT _ hBpl
        rw [integral_add hiA hiB, integral_div, integral_const_mul]
        congr 1
        simp only [W, Matrix.cons_val_zero, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons, hcη]
        simp only [← mul_assoc]
        rw [integral_mul_const]
        field_simp
      · simp only [if_neg hact, add_zero, shiftT]
        rw [integral_div, integral_const_mul]
        rfl
    have hyT (w : Rows 3) : y η w = hT' w := by
      change (cov η/σ)*w 0 + Real.sqrt (size η - (cov η/σ)^2)*w 1 + g η (init w) = _
      rw [hcovη, hsizeη, hshiftη]
    have hI : (∫ w, F (R.rateRow E.φ e y η w) ∂Programs.stdPi 3) =
        ∫ w, F ![E.φ (σ * w 0), τ * w 2, hT' w, hT' w - E.φ (σ * w 0) / η^e] ∂Programs.stdPi 3 :=
      integral_congr_ae (ae_of_all _ fun w => by
        change F ![E.φ (σ * w 0), τ * w 2, y η w, y η w - E.φ (σ * w 0) / η^e] = _
        rw [hyT w])
    have htr := E.probe_hidden_transition p hi hg hb a ha k η e hη W hW (hin η hη) F hF
    change Vanishes (fun n z => (∑ i, F (E.probeColumnSample p a a k.succ false η e z i)) / n -
      ∫ w, F (R.rateRow E.φ e y η w) ∂Programs.stdPi 3)
    rw [hI]
    exact htr
/-- Past an earlier active layer the operand path is the activation of the previous state. -/
private theorem probe_layer_after (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ) (k : Fin H)
    (hqk : 0 < probePower p δ k.castSucc) (S : E.ProbeLayer p δ a k.castSucc) :
    Nonempty (E.ProbeLayer p δ a k.succ) := by
  let qk := probePower p δ k.castSucc
  let e := probePower p δ k.succ / δ
  obtain ⟨U,P,hU,_,_,hPr,htrue⟩ := S.paths hδ hqk
  have hrow (η : ℝ) (w : Rows 3) : P.row η w = ![E.φ (S.R.σ*w 0), S.R.τ*w 2,
      E.φ (η^(qk/δ) * S.y η w) / η^qk,
      E.φ (η^(qk/δ) * S.y η w) / η^qk - E.φ (S.R.σ*w 0) / η^qk] := by
    rw [hPr, hU]
    rfl
  have hlim := E.probe_selected_limit S.R hδ hqk true P.fold htrue
  refine E.probe_layer_step p hi hg hb a ha δ k P (fun η hη j => ?_) (fun η hη w => ?_)
    (fun η hη G hG => ?_) (fun _ => E.probe_fold_pairing S.R δ hδ P hlim false)
    (fun _ => E.probe_fold_pairing S.R δ hδ P hlim true)
  · have hx : Blocks.PLx (fun w : Rows 3 => E.φ (S.R.σ*w 0)) := Blocks.PLx.comp_pl E.activation.pl
      (fun _ : Fin 1 => (Blocks.PLx.coord (0 : Fin 3)).const_mul S.R.σ)
    have hpost : Blocks.PLx (fun w : Rows 3 => E.φ (η^(qk/δ) * S.y η w) / η^qk) := by
      simpa only [div_eq_mul_inv] using (Blocks.PLx.comp_pl E.activation.pl
        (fun _ : Fin 1 => (S.pl η hη).const_mul (η^(qk/δ)))).mul_const (η^qk)⁻¹
    simp only [hrow]
    fin_cases j
    · exact hx
    · exact (Blocks.PLx.coord (2 : Fin 3)).const_mul S.R.τ
    · exact hpost
    · exact (by simpa only [div_eq_mul_inv] using hpost.sub (hx.mul_const (η^qk)⁻¹) :
        Blocks.PLx (fun w : Rows 3 => E.φ (η^(qk/δ) * S.y η w) / η^qk - E.φ (S.R.σ*w 0) / η^qk))
  · rw [hrow]
    exact ⟨(E.activation.nonneg _).1,
      div_nonneg (E.activation.nonneg _).1 (Real.rpow_nonneg hη.le _)⟩
  · have hc (t : ℝ) : t / η^qk * (if p.radius k.succ.castSucc = 0 then η⁻¹ else 1) = t / η^e := by
      by_cases h : p.radius k.succ.castSucc = 0
      · have he : e = qk + 1 := probe_active_power p hδ.1.ne' k h
        simp only [if_pos h, he, Real.rpow_add hη, Real.rpow_one]
        field_simp
      · have he : e = qk := probe_inactive_power p hδ.1.ne' k h
        simp only [if_neg h, he, mul_one]
    let F (u : Rows 4) := G ![u 0, u 1, E.φ (η^(qk/δ) * u 2) / η^e]
    have hF : Blocks.PLx F := by
      apply Blocks.PLx.comp_pl hG
        (s := fun j (u : Rows 4) => (![u 0, u 1, E.φ (η^(qk/δ) * u 2) / η^e] : Rows 3) j)
      intro j
      fin_cases j
      · exact Blocks.PLx.coord 0
      · exact Blocks.PLx.coord 1
      · change Blocks.PLx (fun u : Rows 4 => E.φ (η^(qk/δ) * u 2) / η^e)
        simpa only [div_eq_mul_inv] using (Blocks.PLx.comp_pl E.activation.pl
          (fun _ : Fin 1 => (Blocks.PLx.coord (2 : Fin 4)).const_mul (η^(qk/δ)))).mul_const (η^e)⁻¹
    have recover (x : ℝ) : η^(qk/δ) * (x / η^(qk/δ)) = x := by
      field_simp [(Real.rpow_pos_of_pos hη (qk/δ)).ne']
    have hs (n : ℕ) (z : Draw H d n) (i : Fin n) :
        F (E.probeColumnSample p a a k.castSucc false η (qk/δ) z i) =
          G ![E.feature true k.castSucc (initial p z) i a,
            (n : ℝ)^p.outInit * upstream E.φ E.data (initial p z) (H - k.val) a i,
            E.feature true k.castSucc (E.weights p (singleProbe a η) 1 z) i a / η^e] := by
      simp [F, probeColumnSample, feature, recover, Fin.castSucc_ne_last]
    have hI : (∫ w, F (S.R.rateRow E.φ (probePower p δ k.castSucc / δ) S.y η w) ∂Programs.stdPi 3) =
        ∫ w, G ![P.row η w 0, P.row η w 1,
          P.row η w 2 * (if p.radius k.succ.castSucc = 0 then η⁻¹ else 1)] ∂Programs.stdPi 3 :=
      integral_congr_ae (ae_of_all _ fun w => by
        simp only [hrow]
        change G ![_, _, E.φ (η^(qk/δ) * S.y η w) / η^e] = G ![_, _, E.φ (η^(qk/δ) * S.y η w) / η^qk *
          (if p.radius k.succ.castSucc = 0 then η⁻¹ else 1)]
        rw [hc]
        rfl)
    have h := S.width η hη F hF
    rw [hI] at h
    exact h.mono fun z hz => hz.congr fun n =>
      congrArg (fun t => t / (n : ℝ) - _) (Finset.sum_congr rfl fun i _ => hs n (z n) i)

/-- At the first active layer the operand is still the frozen initial feature. -/
private theorem probe_layer_first (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : 0 < δ) (k : Fin H)
    (hno : ¬ ∃ j ≤ k.castSucc, p.radius j.castSucc = 0) (hact : p.radius k.succ.castSucc = 0) :
    Nonempty (E.ProbeLayer p δ a k.succ) := by
  let σ := E.initDeviation a k.val
  let τ := Real.sqrt (∏ m ∈ Finset.Icc (k.val+1) H, E.slopeEnergy a m)
  have hσ : 0 < σ := E.initDeviation_pos a ha _
  have he : probePower p δ k.succ / δ = 1 := by
    rw [probe_active_power p hδ.ne' k hact, show probePower p δ k.castSucc = 0 from
      Finset.sum_eq_zero fun i _ => if_neg fun h => hno ⟨i,h.1,h.2⟩, zero_add]
  let V (x : Rows 4) : Rows 4 := ![E.φ (σ*x 1), τ*x 3, E.φ (σ*x 1), 0]
  have hx : Blocks.PLx (fun x : Rows 4 => E.φ (σ*x 1)) := Blocks.PLx.comp_pl E.activation.pl
    (fun _ : Fin 1 => (Blocks.PLx.coord (1 : Fin 4)).const_mul σ)
  have hV (j : Fin 4) : Blocks.PLx (fun x => V x j) := by
    fin_cases j
    · exact hx
    · exact (Blocks.PLx.coord (3 : Fin 4)).const_mul τ
    · exact hx
    · exact Blocks.PLx.const 0
  let P := probeInversePath V hV
  have hx₃ : Blocks.PLx (fun w : Rows 3 => E.φ (σ*w 0)) := Blocks.PLx.comp_pl E.activation.pl
    (fun _ : Fin 1 => (Blocks.PLx.coord (0 : Fin 3)).const_mul σ)
  refine E.probe_layer_step p hi hg hb a ha δ k P (fun η _ j => ?_)
    (fun η _ w => ⟨(E.activation.nonneg _).1, (E.activation.nonneg _).1⟩)
    (fun η hη G hG => ?_) (fun _ => ?_) (fun h => (h hact).elim)
  · fin_cases j
    · exact hx₃
    · exact (Blocks.PLx.coord (2 : Fin 3)).const_mul τ
    · exact hx₃
    · exact Blocks.PLx.const 0
  · have h := E.probe_frozen_operand p hi hg hb a k
      (fun j hj => lt_of_le_of_ne (hb.1 _) (fun h0 => hno ⟨j,hj,h0.symm⟩)) η
      (probePower p δ k.succ / δ) G hG
    have hI : (∫ w, G ![E.φ (σ * w 0), τ * w 2,
          E.φ (σ * w 0) / η^(probePower p δ k.succ / δ)] ∂Programs.stdPi 3) =
        ∫ w, G ![P.row η w 0, P.row η w 1,
          P.row η w 2 * (if p.radius k.succ.castSucc = 0 then η⁻¹ else 1)] ∂Programs.stdPi 3 :=
      integral_congr_ae (ae_of_all _ fun w => by
        simp only [if_pos hact, he, Real.rpow_one, div_eq_mul_inv]
        rfl)
    rw [← hI]
    exact h
  · change 0 < ∫ w, E.φ (σ*w 0) * E.φ (σ*w 0) ∂Programs.stdPi 3
    haveI := Programs.isOpenPosMeasure_stdPi 3
    have hcont : Continuous (fun w : Rows 3 => E.φ (σ*w 0) * E.φ (σ*w 0)) := by
      have h := E.activation.diff.continuous.comp
        (show Continuous (fun w : Rows 3 => σ*w 0) by fun_prop)
      exact h.mul h
    refine integral_pos_of_integrable_nonneg_nonzero (x := fun _ => 1) hcont
      (P.test_limit ((Blocks.PLx.coord 0).mul (Blocks.PLx.coord 2))).1 (fun w => mul_self_nonneg _)
      (mul_self_pos.2 (E.activation.positive _ (by simpa only [mul_one] using hσ)).ne').ne'

/-- Every layer at or past the first active one carries a selected-column state [TP4b:3207–3218]. -/
private theorem probe_layer (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ) (l : Fin (H+1))
    (hl : ∃ j ≤ l, p.radius j.castSucc = 0) : Nonempty (E.ProbeLayer p δ a l) := by
  induction l using Fin.induction with
  | zero =>
    obtain ⟨j,hj,hr⟩ := hl
    have h0 : j = 0 := le_antisymm hj (Fin.zero_le _)
    exact E.probe_layer_zero p hi hg a ha δ hδ (by simpa only [h0, Fin.castSucc_zero] using hr)
  | succ k ih =>
    by_cases hprev : ∃ j ≤ k.castSucc, p.radius j.castSucc = 0
    · obtain ⟨S⟩ := ih hprev
      exact E.probe_layer_after p hi hg hb a ha δ hδ k (probe_power_pos p hδ.1 _ hprev) S
    · obtain ⟨j,hj,hr⟩ := hl
      have hjk : j = k.succ := by
        by_contra hne
        have hlt : j.val < k.val + 1 := lt_of_le_of_ne hj (fun h => hne (Fin.ext h))
        exact hprev ⟨j, Nat.lt_succ_iff.mp hlt, hr⟩
      exact E.probe_layer_first p hi hg hb a ha δ hδ.1 k hprev (hjk ▸ hr)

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

/-- Selected-column disintegration of the normalized first-step moments and growth of the layer energy. -/
theorem probe_row_transition (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (l : Fin (H+1)) (hl : ∃ j ≤ l, p.radius j.castSucc = 0) :
    ∃ R : ProbeRow, (R.σ = E.initDeviation a l.val ∧ (l = Fin.last H → R.τ = 1) ∧
        match R.drive with
        | ProbeDrive.active bar => p.radius l.castSucc = 0 ∧
            ∀ x, bar.q x = -E.Q l.castSucc 0 (fun _ => -(R.τ * x))
        | ProbeDrive.inactive _ _ _ _ => 0 < p.radius l.castSucc) ∧
      (∀ (back : Bool) (g : ℝ → ℝ), Blocks.PLx (fun u : Rows 1 => g (u 0)) →
        let G := R.pairTest E.φ δ back g
        Integrable G (Programs.stdPi 3) ∧
          ProbeMoment (E.probeLayerPair p a l back g) (probePower p δ l) (∫ w, G w ∂Programs.stdPi 3)) ∧
      (∀ post : Bool, ∃ v : ℝ → ℝ, ∃ c : ℝ, 0 < c ∧
        (∀ η, 0 < η → Vanishes (fun n z => E.featureSize p post (singleProbe a η) 1 l n z - v η)) ∧
        ∀ᶠ η in atTop,
          c * η ^ (2 * (if post then probePower p δ l else probePower p δ l / δ)) ≤ v η) := by
  classical
  obtain ⟨S⟩ := E.probe_layer p hi hg hb a ha δ hδ l hl
  have hpow := probe_power_pos p hδ.1 l hl
  refine ⟨S.R,S.spec,?_,?_⟩
  · intro back g hg'
    obtain ⟨T,hT⟩ := S.columns hδ hpow true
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
      cases back <;> simp [F, probeColumnSample, probeColumnPower, ite_apply, mul_div_assoc]
      split_ifs <;> ring)
    have he : (fun w => (F ((T.half true).limit w) + F ((T.half false).limit w)) / 2) =
        S.R.pairTest E.φ δ back g := by
      funext w
      rw [hT true w, hT false w]
      cases back <;> simp [F, ProbeRow.signedLimit, ProbeRow.pairTest] <;> ring
    simpa only [he] using h
  · intro post
    let e := probeColumnPower p δ l post
    obtain ⟨T,hT⟩ := S.columns hδ hpow post
    let F := fun u : Rows 4 => u 2 ^ 2
    have hF : Blocks.PLx F := by
      simpa only [F, pow_two] using (Blocks.PLx.coord (2 : Fin 4)).mul (Blocks.PLx.coord 2)
    let X := fun b η n (z : Draw H d n) =>
      (∑ i, E.feature post l (E.weights p (singleProbe a η) 1 z) i b ^ 2) / n
    have hsel := T.moment F hF (X a) (s := 2*e) (by
      intro η hη n z
      apply probe_scaled_mean
      intro i
      change (_ / η^e)^2 = _ / η^(2*e)
      rw [two_mul, Real.rpow_add hη, div_pow, pow_two (η^e)])
    have hGa : (fun w => (F ((T.half true).limit w) + F ((T.half false).limit w)) / 2) =
        S.R.squareTest E.φ δ post := by
      funext w
      rw [hT true w, hT false w]
      rfl
    rw [hGa] at hsel
    obtain ⟨hint, ma, hwa, hra⟩ := hsel
    obtain ⟨_, w, _, _, hp, _⟩ := E.probe_row_separates S.R δ hδ
    have hval : 0 < S.R.value E.φ δ post 1 w := by
      cases post
      · exact hp
      · exact Real.rpow_pos_of_pos (hp.trans_le (le_max_left _ _)) _
    haveI := Programs.isOpenPosMeasure_stdPi 3
    have hsq : 0 < ∫ u, S.R.squareTest E.φ δ post u ∂Programs.stdPi 3 := by
      refine integral_pos_of_integrable_nonneg_nonzero (x := w) ?_ hint ?_ ?_
      · have hcont := E.probe_value_continuous S.R hδ.1 post
        exact (((hcont 1).pow 2).add ((hcont (-1)).pow 2)).div_const 2
      · exact fun u => div_nonneg (add_nonneg (sq_nonneg _) (sq_nonneg _)) (by norm_num)
      · exact (div_pos (add_pos_of_pos_of_nonneg (sq_pos_of_pos hval) (sq_nonneg _)) (by norm_num)).ne'
    have hB : (0 : ℝ) < B := by exact_mod_cast Fin.pos a
    have hFp : Blocks.PLx (fun u : Rows 4 => (if post then E.φ (u 2) else u 2)^2) := by
      have h : Blocks.PLx (fun u : Rows 4 => if post then E.φ (u 2) else u 2) := by
        cases post
        · exact Blocks.PLx.coord 2
        · exact Blocks.PLx.comp_pl E.activation.pl (fun _ : Fin 1 => Blocks.PLx.coord (2 : Fin 4))
      simpa only [pow_two] using h.mul h
    have hcol (b : Fin B) (η : ℝ) : ∃ m : ℝ, 0 ≤ m ∧
        ∀ᵐ z ∂widthLaw H d, Tendsto (fun n => X b η n (z n)) atTop (𝓝 m) := by
      obtain ⟨m,hm⟩ := E.probe_column_limit p hi hg hb a b l η 0 _ hFp
      have hx (n : ℕ) (z : Draw H d n) : (∑ i, (fun u : Rows 4 => (if post then E.φ (u 2) else u 2)^2)
          (E.probeColumnSample p a b l false η 0 z i)) / n = X b η n z := by
        cases post <;> simp [X, probeColumnSample, feature]
      simp only [hx] at hm
      obtain ⟨z,hz⟩ := hm.exists
      exact ⟨m, ge_of_tendsto' hz fun n => div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _)
        (Nat.cast_nonneg n), hm⟩
    choose m hm0 hm using hcol
    have hma (η : ℝ) (hη : 0 < η) : m a η = ma η := by
      obtain ⟨z,hz₁,hz₂⟩ := ((hm a η).and (tends_of_vanishes_sub (hwa η hη))).exists
      exact tendsto_nhds_unique hz₁ hz₂
    refine ⟨fun η => (∑ b, m b η) / B, (∫ u, S.R.squareTest E.φ δ post u ∂Programs.stdPi 3) / 2 / B,
      div_pos (half_pos hsq) hB, fun η hη => ?_, ?_⟩
    · filter_upwards [ae_all_iff.2 (fun b => hm b η)] with z hz
      have h := tendsto_sub_nhds_zero_iff.2
        ((tendsto_finsetSum Finset.univ fun b _ => hz b).div_const (B : ℝ))
      refine h.congr fun n => ?_
      simp only [featureSize, featureEnergy, X, ← Finset.sum_div, div_div]
      rw [Finset.sum_comm]
    · filter_upwards [hra.eventually (lt_mem_nhds (half_lt_self hsq)), eventually_gt_atTop (0 : ℝ)]
        with η hlt hη
      have hp := Real.rpow_pos_of_pos hη (2*e)
      have hlow : (∫ u, S.R.squareTest E.φ δ post u ∂Programs.stdPi 3) / 2 * η^(2*e) ≤ m a η := by
        rw [hma η hη]
        exact ((lt_div_iff₀ hp).1 hlt).le
      have hsum : m a η ≤ ∑ b, m b η :=
        Finset.single_le_sum (f := fun b => m b η) (fun b _ => hm0 b η) (Finset.mem_univ a)
      change _ / 2 / (B : ℝ) * η^(2*e) ≤ (∑ b, m b η) / B
      rw [div_mul_eq_mul_div]
      exact div_le_div_of_nonneg_right (hlow.trans hsum) hB.le

/-- A one-example first step has arbitrarily large limiting energy after the first active layer [TP4b:3165–3231]. -/
theorem large_step_energy (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l j : Fin (H+1)) (hj : j ≤ l) (hr : p.radius j.castSucc = 0) (post : Bool) :
    ∀ a : Fin B, (∃ i, E.data a i ≠ 0) → ∃ v : ℝ → ℝ, Tendsto v atTop atTop ∧
      ∀ η : ℝ, 0 < η →
        Vanishes (fun n z => E.featureSize p post (singleProbe a η) 1 l n z - v η) := by
  intro a ha
  obtain ⟨δ, hδ⟩ := E.activation.asymptote
  obtain ⟨_, _, _, henergy⟩ := E.probe_row_transition p hi hg hb a ha δ hδ l ⟨j, hj, hr⟩
  obtain ⟨v, c, hc, hwidth, hrate⟩ := henergy post
  have hs := probe_power_pos p hδ.1 l ⟨j, hj, hr⟩
  have hδpos := hδ.1
  have hsp : 0 < 2 * (if post then probePower p δ l else probePower p δ l / δ) := by
    split <;> positivity
  exact ⟨v, tendsto_atTop_mono' atTop hrate ((tendsto_rpow_atTop hsp).const_mul_atTop hc), hwidth⟩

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
