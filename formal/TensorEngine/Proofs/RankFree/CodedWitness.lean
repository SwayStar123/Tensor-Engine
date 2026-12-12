import TensorEngine.Proofs.RankFree.CodedComparison
import TensorEngine.Proofs.RankFree.CodedScalars
import TensorEngine.Proofs.RankFree.CodedAlignment

open MeasureTheory ProbabilityTheory Filter Finset Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

private def codedWidthB : ℝ := Classical.choose coded_good_probability

private lemma codedWidthB_spec :
    0 < codedWidthB ∧ ∃ c > (0 : ℝ), c ≤ 1/4 ∧ ∃ p > (0 : ℝ≥0∞), ∀ᶠ n in atTop,
      p ≤ Limits.weightLaw n 9 {E | CodedGood codedWidthB c E} :=
  Classical.choose_spec coded_good_probability

private def codedWidthC : ℝ := Classical.choose codedWidthB_spec.2

private lemma codedWidthC_spec :
    0 < codedWidthC ∧ codedWidthC ≤ 1/4 ∧ ∃ p > (0 : ℝ≥0∞), ∀ᶠ n in atTop,
      p ≤ Limits.weightLaw n 9 {E | CodedGood codedWidthB codedWidthC E} :=
  Classical.choose_spec codedWidthB_spec.2

private def chosenCodedMenu :=
  coded_menu_functions codedWidthB_spec.1 codedWidthC_spec.1 (codedWidthC_spec.2.1.trans (by norm_num))

/-- The scalar decoder of the selected width-indexed menus. -/
def codedWitnessDecoder : ℝ → ℝ → ℝ := Classical.choose chosenCodedMenu

/-- The family of row tents used for the last transposed query. -/
def codedWitnessTent : Row 5 → ℝ → ℝ :=
  Classical.choose (Classical.choose_spec chosenCodedMenu)

/-- The concrete nine-use program assembled from its code, decoder and row tents. -/
def codedWitnessProgram : Program 7 9 3 :=
  codedProgram codedWitnessCode codedWitnessDecoder codedWitnessTent

set_option maxHeartbeats 1200000 in
/-- The decoder aligns the transpose query with a large empirical direction. -/
lemma coded_coordinate_spike :
    let P := codedWitnessProgram
    CodedRegular P ∧ ∃ c₀ > (0 : ℝ≥0∞), ∃ c₁ > (0 : ℝ), ∀ᶠ n in atTop,
      c₀ ≤ matsLaw 7 n {W | ∃ i : Fin n, c₁ * (n : ℝ) ^ (3 / 10 : ℝ) ≤ |P.rows 9 n W i 8|} := by
  let b := codedWidthB
  let c := codedWidthC
  have hb : 0 < b := codedWidthB_spec.1
  have hc : 0 < c := codedWidthC_spec.1
  obtain ⟨p, hp, hprob⟩ := codedWidthC_spec.2.2
  let code := codedWitnessCode
  let decode := codedWitnessDecoder
  let tent := codedWitnessTent
  obtain ⟨hCode,hCodeB,hDec,hDecC,hDec₀,hTent,hTentLip,hTentB,hMenu⟩ :=
    Classical.choose_spec (Classical.choose_spec chosenCodedMenu)
  let P := codedProgram code decode tent
  let U (n : ℕ) := ((n+1 : ℕ) : ℝ)^(-(1/5:ℝ))
  have hUL : Tendsto U atTop (𝓝 0) := by
    have hcast : Tendsto (fun n : ℕ => ((n+1 : ℕ) : ℝ)) atTop atTop :=
      tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)
    exact (tendsto_rpow_neg_atTop (by norm_num : 0 < (1/5:ℝ))).comp hcast
  have hDecodeCv := coded_decoded_cv code decode tent hCode hDec hTent U hUL
    (fun n hn s u hu => (hMenu n hn s u hu).1)
  have hCv := coded_scalarCv_of_decoder code decode tent hCodeB hTent hDec₀ hDecodeCv
  have hReg : CodedRegular P := coded_program_regular code decode tent hCode hCodeB hDec hDecC hDec₀ hTent
    (fun u v s => (hTentLip u v s).trans (by linarith only [norm_nonneg (u-v)])) hTentB hCv
  refine ⟨hReg,p,hp,b*c/32,by positivity,?_⟩
  have hX : GenX.Meas P.input := coded_input_meas code decode tent hCode hDec hTent
  have hscale := coded_scale_comparison hb hc
  have hguard : ∀ᶠ n : ℕ in atTop, Real.exp (-(n : ℝ))*√(n:ℝ) < 1/4 := by
    have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
    have h := ((tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (1/2) 1 one_pos).comp hcast).eventually
      (Iio_mem_nhds (by norm_num : (0:ℝ) < 1/4))
    refine h.mono fun n hn => ?_
    simpa only [Function.comp_def, neg_one_mul, mul_neg_one, ← Real.sqrt_eq_rpow, mul_comm] using hn
  filter_upwards [hprob,hscale,hguard] with n hnGood hnScale hnGuard
  obtain ⟨hn,hProj,hCompare⟩ := hnScale
  let R : Set (Fin n → Row 9) := {G | ∃ i : Fin n, (b*c/32)*(n : ℝ)^(3/10:ℝ) ≤ |G i 8|}
  have hR : MeasurableSet R := by
    have he : R = ⋃ i : Fin n, {G : Fin n → Row 9 | (b*c/32)*(n : ℝ)^(3/10:ℝ) ≤ |G i 8|} := by
      ext G
      simp [R]
    rw [he]
    exact MeasurableSet.iUnion fun i => measurableSet_le measurable_const
      (((measurable_pi_apply (8 : Fin 9)).comp (measurable_pi_apply i)).abs)
  change p ≤ matsLaw 7 n ((P.rows 9 n) ⁻¹' R)
  rw [← Measure.map_apply (ClipMom.measurable_gvarsT (mat := P.mat) (tr := P.tr) hX 9) hR,
    GenX.resampleGen_law P.mat P.tr P.input hX,
    Measure.map_apply (GenX.measurable_resGen P.mat P.tr P.input hX 9) hR]
  refine hnGood.trans (measure_mono ?_)
  rintro E hE
  change CodedGood b c E at hE
  let F := initCol (initCol E)
  let G := GenX.resGen P.mat P.tr P.input 8 (initCol E)
  let s := avg (fun i => F i 0)
  let z := lastCol F
  let a := lastCol (initCol E)
  let ξ := lastCol E
  let w : Row n := fun i => codedRamp s (z i)
  let π := codedSpikeRms s z
  let Y := P.input 8 G
  let β := √(ip Y Y)
  let q : Row n := fun i => (w i - avg w) / π
  let u (i : Fin n) := codedData (G i)
  let v (i : Fin n) := codedFeatures (u i)
  let θ := decode s (s * avg (fun i => code (u i)))
  let T := (n : ℝ)^(1/100:ℝ)
  let r := c * ((n+2 : ℕ) : ℝ)^(-(1/5:ℝ))
  obtain ⟨i,hi,hrest⟩ := hE.onlyOne
  obtain ⟨hπ,hq⟩ :=
    coded_one_ramp (by omega : 1<n) s z i hE.smallMean hE.largeMean hi hrest
  have hForm := coded_final_replay code decode tent (by omega : n ≠ 0) E hπ
  obtain ⟨hData,hReplay⟩ := hForm
  have hG₈ := (coded_prefix_replay code decode tent (by omega : n ≠ 0) (initCol E)).1
  have hKey (i : Fin n) : u i 0 = E i 1 := by
    change G i 1 = E i 1
    rw [show G = _ from hG₈]
    rfl
  have hsG : avg (fun i => G i 0) = s := by
    change avg (fun i => G i 0) = avg (fun i => F i 0)
    rw [show G = _ from hG₈]
    rfl
  have hKeyInj : Function.Injective (fun i => u i 0) := by simpa only [hKey] using hE.keyDistinct
  have hWin : Real.exp (-(n : ℝ)) < |s| := by
    have h := hnGuard.trans (show (1/4 : ℝ) < √(n:ℝ)*s from hE.smallMean)
    have hh : Real.exp (-(n : ℝ))*√(n:ℝ) < s*√(n:ℝ) := by
      simpa only [mul_comm s] using h
    exact (lt_of_mul_lt_mul_right hh (Real.sqrt_nonneg (n:ℝ))).trans_le (le_abs_self s)
  have hV (i : Fin n) : ‖v i‖ ≤ T := by
    rw [show v i = _ from (hData i).2.2]
    exact (pi_norm_le_iff_of_nonneg (by dsimp [T]; positivity)).2 fun j => hE.maxSeed i ⟨j.val+1, by
      omega⟩
  have hPos : 3*b ≤ avg (fun i => if 1 ≤ codedRecover s u i then (1 : ℝ) else 0) := by
    have hc (i : Fin n) : codedRecover s u i = E i 7 := (hData i).2.1
    simp_rw [hc]
    exact (show 3*b ≤ 4*b by linarith only [hb]).trans hE.positive
  have hClose : (avg fun i => ∑ j ∈ univ.erase i, if ‖v i-v j‖ ≤ 2*r then (1 : ℝ) else 0) ≤ b := by
    have hv (i : Fin n) : v i = (fun j => E i ⟨j.val+1, by omega⟩) := (hData i).2.2
    simp_rw [hv]
    exact hE.sparsePairs
  obtain ⟨hYB,hYcoeff⟩ := (hMenu n (by omega) s u hKeyInj).2 hWin hV hPos hClose
  change ∀ j, 0 ≤ tent (v j) θ ∧ tent (v j) θ ≤ r at hYB
  change b*r ≤ ip (codedRecover s u) (fun j => tent (v j) θ) at hYcoeff
  have hY (i : Fin n) : Y i = tent (v i) θ := by
    change (if 8 < 9 then P.φ 8 (G i, fun l => P.emp G l) else 0) = _
    have hv : (fun j : Fin 5 => eg (G i) (j.val+1)) = v i := by
      funext j
      have hj : j.val+1 < 8 := by omega
      simp [v, u, codedFeatures, codedData, eg, hj]
    simp only [if_pos (by decide : 8 < 9), P, codedProgram,
      if_neg (by decide : ¬ (8:ℕ) < 7), if_neg (by decide : (8:ℕ) ≠ 7), hv]
    change tent (v i) (P.emp G 2) = tent (v i) θ
    rw [codedEmp_two, hsG]
  have hYcap (i : Fin n) : |Y i| ≤ r := by
    rw [hY, abs_of_nonneg (hYB i).1]
    exact (hYB i).2
  have hAY : b*r ≤ ip a Y := by
    have hA : codedRecover s u = a := funext fun j => (hData j).2.1
    have hYY : (fun i => tent (v i) θ) = Y := funext fun j => (hY j).symm
    rwa [hA,hYY] at hYcoeff
  have hr : 0 < r := by
    dsimp [r]
    positivity
  have hβ : 0 < β := by
    refine Real.sqrt_pos_of_pos (lt_of_le_of_ne (ip_self_nonneg Y) (fun h => ?_))
    have hz := eq_zero_of_ip_self Y h.symm
    rw [hz, ip_zero_right] at hAY
    exact (not_le_of_gt (mul_pos hb hr)) hAY
  have hLower := coded_spike_output_lower (by omega : 1 < n) i z a ξ Y hr hb
    (show 0 ≤ T by positivity) (fun i => hE.maxSeed i 8) (fun i => hE.maxSeed i 6) hYcap hAY hProj
  have hG (j : Fin n) : GenX.colOf (GenX.resGen P.mat P.tr P.input 9 E) 8 j =
      ip z Y + (ip a Y - β * ip q ξ) * q j + β * (ξ j - avg ξ) := congrFun (hReplay hβ) j
  refine ⟨i, ?_⟩
  change (b*c/32)*(n : ℝ)^(3/10:ℝ) ≤ |GenX.colOf (GenX.resGen P.mat P.tr P.input 9 E) 8 i|
  rw [hG, show q = _ from hq]
  exact hCompare.trans hLower

lemma moment_of_coordinate_spike (P : Program 7 9 3) {c₀ : ℝ≥0∞} {c₁ : ℝ} (hc₁ : 0 < c₁)
    (h : ∀ᶠ n in atTop,
      c₀ ≤ matsLaw 7 n {W | ∃ i : Fin n, c₁ * (n : ℝ) ^ (3 / 10 : ℝ) ≤ |P.rows 9 n W i 8|}) :
    ∃ b > (0 : ℝ), ∀ᶠ n in atTop, c₀ ≤ matsLaw 7 n {W |
      b * (n : ℝ) ^ (1 / 5 : ℝ) ≤ mom 4 (GenX.colOf (P.rows 9 n W) 8)} := by
  refine ⟨c₁ ^ 4, pow_pos hc₁ _, ?_⟩
  filter_upwards [h, eventually_ge_atTop (1 : ℕ)] with n hn hn1
  apply hn.trans (measure_mono ?_)
  rintro W ⟨i, hi⟩
  have hnr : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  let x := GenX.colOf (P.rows 9 n W) 8
  have hx : x i = P.rows 9 n W i 8 := by simp [x, GenX.colOf]
  have hp := pow_le_pow_left₀ (show 0 ≤ c₁ * (n : ℝ) ^ (3 / 10 : ℝ) by positivity) hi 4
  have he : ((n : ℝ) ^ (3 / 10 : ℝ)) ^ (4 : ℕ) = (n : ℝ) ^ (1 / 5 : ℝ) * n := by
    rw [← Real.rpow_mul_natCast hnr.le, ← Real.rpow_add_one hnr.ne']
    congr 1
    norm_num
  rw [mul_pow, he, ← mul_assoc, ← hx] at hp
  change c₁ ^ 4 * (n : ℝ) ^ (1 / 5 : ℝ) ≤ mom 4 x
  unfold mom
  apply (le_div_iff₀ hnr).2
  exact hp.trans (Finset.single_le_sum (fun j _ => pow_nonneg (abs_nonneg (x j)) _) (mem_univ i))

/-- Scalar Lipschitz control at the center alone does not prevent moment divergence. -/
lemma coded_witness :
    CodedRegular codedWitnessProgram ∧
      ∃ c₀ > (0 : ℝ≥0∞), ∃ c₁ > (0 : ℝ), ∀ᶠ n in atTop,
        c₀ ≤ matsLaw 7 n {W | c₁ * (n : ℝ) ^ (1 / 5 : ℝ) ≤
          mom 4 (GenX.colOf (codedWitnessProgram.rows 9 n W) 8)} := by
  obtain ⟨hreg, c₀, hc₀, c₁, hc₁, h⟩ := coded_coordinate_spike
  exact ⟨hreg, c₀, hc₀, moment_of_coordinate_spike _ hc₁ h⟩

end TensorEngine.Programs.RankFree
