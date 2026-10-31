/- Non-vacuity witness, part 3: the base hypotheses `PNBase0` of the witness for both alphas, the Gaussian theorem's
   instance at alpha = 1, and the alpha = 1/2 hypotheses `PNHalf0`: the depth-sum hypothesis (the trivial history gives
   zero changes, by the pointwise Gronwall bound with zero step gains) and the base point's forward orthogonality of
   each block's branch to the stream (the sign symmetry of the block's last Gaussian matrix, a measure-preserving flip
   of its coordinates that fixes the event and the stream and negates the branch). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.GaussClaims
import TensorEngine.Proofs.TrainedDeep.Witness2

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-! ### scales -/

theorem upper_rpow_sq (a : ℝ) (e : Exp) (hv : 2 * val A r e = 2 * a) : Upper A r (fun N => (N ^ a) ^ 2) e := by
  refine ⟨1, fun N hN => ?_⟩
  have hN0 : (0 : ℝ) ≤ N := by linarith
  show (N ^ a) ^ 2 ≤ 1 * N ^ (2 * val A r e)
  rw [hv, one_mul, ← Real.rpow_natCast, ← Real.rpow_mul hN0]
  norm_num [mul_comm]

theorem upper_const_sq (c : ℝ) : Upper A r (fun N => (fun _ : ℝ => c) N ^ 2) Exp.one :=
  ⟨c ^ 2, fun N hN => by
    have : (1 : ℝ) ≤ N ^ (2 * val A r Exp.one) := by rw [val_one]; simp
    have h2 := sq_nonneg c
    nlinarith⟩

theorem upper_kres_one : Upper A r (fun N => ((fun N : ℝ => N ^ (-1 : ℝ)) N) ^ 2) (PreNorm.depth (-1)) :=
  upper_rpow_sq (-1) _ (by rw [val_depth]; push_cast; ring)

theorem upper_kres_half : Upper A r (fun N => ((fun N : ℝ => N ^ (-(1 / 2 : ℝ))) N) ^ 2) (PreNorm.depth (-1/2)) :=
  upper_rpow_sq (-(1 / 2)) _ (by rw [val_depth]; push_cast; ring)

/-! ### the base hypotheses -/

theorem wnet_base0 (κ : ℝ → ℝ) (hs : Hist) (mu kexp : Exp) (hκ : Upper A r (fun N => κ N ^ 2) kexp)
    (hadam : PNAdam (wnet κ hs) A r mu) : PNBase0 (wnet κ hs) Lb A r mu kexp := by
  have hsd : Upper A r (fun N => ((fun N : ℝ => N ^ (-(1 / 2 : ℝ))) N) ^ 2) (PreNorm.width (-1/2)) :=
    upper_rpow_sq (-(1 / 2)) _ (by rw [val_width]; push_cast; ring)
  have hso : Upper A r (fun N => ((fun N : ℝ => N ^ (-1 : ℝ)) N) ^ 2) (PreNorm.width (-1)) :=
    upper_rpow_sq (-1) _ (by rw [val_width]; push_cast; ring)
  refine
    { pos := fun N => by simp [d0, n, m, d3, Lb]
      hd0 := theta_d0, hn := theta_n, hm := theta_m, hd3 := theta_d3, hL := theta_L
      blkA := fun l => ⟨rfl, rfl⟩, blkB := fun l => ⟨rfl, rfl⟩
      kE := upper_const_sq 1, kA := upper_const_sq 1, kB := upper_const_sq 1, kO := upper_const_sq 1
      sE := upper_const_sq 1, sA := hsd, sB := hsd, sO := hso
      kres := hκ
      heps := one_pos
      hX := ⟨1, fun N ω => by simp [ms, Ops.meanSquare_eq, wnet, d0]⟩
      adam := hadam
      hWo2 := fun N i j => ?_
      horthO := fun N i j j' hjj => ?_
      hsdO := fun N i j => ?_
      hindO := wnet_hindO κ hs
      hfm := fun N j => ?_ }
  · show MemLp (fun ω : Om N => N ^ (-1 : ℝ) * Zo N i j ω) 2
    exact (memLp_coord (ι := Idx N) _).const_mul _
  · show ∫ ω : Om N, (N ^ (-1 : ℝ) * Zo N i j ω) * (N ^ (-1 : ℝ) * Zo N i j' ω) = 0
    have h1 : ∫ ω : Om N, (N ^ (-1 : ℝ) * Zo N i j ω) * (N ^ (-1 : ℝ) * Zo N i j' ω)
        = N ^ (-1 : ℝ) * N ^ (-1 : ℝ) * ∫ ω : Om N, Zo N i j ω * Zo N i j' ω := by
      rw [← integral_const_mul]; congr 1; funext ω; ring
    rw [h1]
    have hne : (Sum.inr (Sum.inr (Sum.inr (i, j))) : Idx N) ≠ Sum.inr (Sum.inr (Sum.inr (i, j'))) := fun h => hjj (by
      simpa using h)
    have h0 : ∫ ω : Om N, Zo N i j ω * Zo N i j' ω = 0 := integral_coord_mul (ι := Idx N) hne
    rw [h0, mul_zero]
  · show ∫ ω : Om N, (N ^ (-1 : ℝ) * Zo N i j ω) ^ 2 = (N ^ (-1 : ℝ)) ^ 2
    have h1 : ∫ ω : Om N, (N ^ (-1 : ℝ) * Zo N i j ω) ^ 2 = (N ^ (-1 : ℝ)) ^ 2 * ∫ ω : Om N, (Zo N i j ω) ^ 2 := by
      rw [← integral_const_mul]; congr 1; funext ω; ring
    have h0 : ∫ ω : Om N, (Zo N i j ω) ^ 2 = 1 := integral_coord_sq (ι := Idx N) (Sum.inr (Sum.inr (Sum.inr (i, j))))
    rw [h1, h0, mul_one]
  · exact ((continuous_apply j).measurable.comp ((wnet κ hs).meas_f (wnet_measM κ hs) one_pos (Lb N) N)).aestronglyMeasurable

theorem net1_base0 : PNBase0 net1 Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)) :=
  wnet_base0 _ Hist.zero _ _ upper_kres_one (wnet_adam_zero _ _)

theorem netH_base0 : PNBase0 netH Lb A r muHalf (PreNorm.depth (-1/2)) :=
  wnet_base0 _ Hist.zero _ _ upper_kres_half (wnet_adam_zero _ _)

/-! ### alpha = 1: the Gaussian theorem's instance -/

/-- **`prenorm_trained_one_natural` has instances**: its conclusion for the alpha = 1 witness. -/
theorem witness_one :
    (∀ i (hi : i < PreNorm.vals.length), ChangeR A r (net1.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_one_natural r_nonneg net1_base0 (wnet_isGauss _ _) indep_Ze hasLaw_Ze (fun N l hl => indep_Za hl)
    (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl) indep_Zo hasLaw_Zo

/-! ### the zero history: every change vanishes -/

theorem gains_zero_hist {m' nn : ℕ} (hm : 0 < m') (hnn : 0 < nn) (k sd : ℝ) (W0 G ΔW : Fin m' → Fin nn → ℝ)
    (hop : Trained.OpBound m' nn (64 * sd ^ 2) W0) (hG : ∀ i j, G i j = 0) (hΔ : ∀ i j, ΔW i j = 0) :
    Gains k W0 G ΔW (k ^ 2 * (64 * sd ^ 2) * ((nn : ℝ) + (nn : ℝ) ^ 2 / m')) 0 0 := by
  have hz : ∀ M : Fin m' → Fin nn → ℝ, (∀ i j, M i j = 0) → ∀ v, ms m' (Ops.linear k M v) ≤ 0 * ms nn v := fun M hM v => by
    have : M = fun _ _ => 0 := funext fun i => funext fun j => hM i j
    subst this
    have e : Ops.linear k (fun (_ : Fin m') (_ : Fin nn) => (0 : ℝ)) v = fun _ => 0 := by
      funext i; simp [Ops.linear_apply]
    rw [e, ms_zero']; simp
  exact ⟨fun v => Trained.ms_linear_le_of_opBound hm hnn k _ W0 hop v, hz ΔW hΔ, hz G hG, by positivity, le_rfl,
    le_rfl⟩

/-- On the event, the trivial history's stream change has mean square 0 (the pointwise Gronwall bound with zero step
    and grown-part gains). -/
theorem wnet_ms_ss (κ : ℝ → ℝ) (N : ℝ) (ω : Om N) (hω : ω ∈ PNEvent Lb Ze Za Zb Zo N) (l : ℕ) (hl : l ≤ Lb N) :
    ms (n N) ((wnet κ Hist.zero).ss N ω l) ≤ 0 := by
  obtain ⟨hope, hopb, hopo⟩ := pnHop_of_gauss (wnet_isGauss κ Hist.zero) N ω hω
  have hn0 : 0 < n N := by simp [n]
  have hm0 : 0 < m N := by simp [m, n]
  have hd0 : 0 < d0 N := by simp [d0]
  have hge := gains_zero_hist hn0 hd0 1 1 ((wnet κ Hist.zero).We.W0' N ω) ((wnet κ Hist.zero).We.G N ω)
    ((wnet κ Hist.zero).We.ΔW N ω) hope (fun _ _ => rfl) (fun _ _ => rfl)
  set gA : ℝ := 1 ^ 2 * (64 * (N ^ (-(1 / 2 : ℝ))) ^ 2) * ((n N : ℝ) + (n N : ℝ) ^ 2 / m N) with hgA
  set gB : ℝ := 1 ^ 2 * (64 * (N ^ (-(1 / 2 : ℝ))) ^ 2) * ((m N : ℝ) + (m N : ℝ) ^ 2 / n N) with hgB
  have hgA0 : 0 ≤ gA := by rw [hgA]; positivity
  have hgB0 : 0 ≤ gB := by rw [hgB]; positivity
  have hbg : ∀ l < Lb N, (wnet κ Hist.zero).BlockGains N ω l gA 0 0 gB 0 0 := fun l hl =>
    ⟨gains_zero_hist hm0 hn0 1 (N ^ (-(1 / 2 : ℝ))) _ _ _ (hopb l hl).1 (fun _ _ => rfl) (fun _ _ => rfl),
      gains_zero_hist hn0 hm0 1 (N ^ (-(1 / 2 : ℝ))) _ _ _ (hopb l hl).2 (fun _ _ => rfl) (fun _ _ => rfl)⟩
  have h0 := (wnet κ Hist.zero).ss0_bound hge (show ms (d0 N) ((wnet κ Hist.zero).X0 N ω) ≤ 1 by
    simp [ms, Ops.meanSquare_eq, wnet, d0])
  have hU : blkU0 gA 0 0 gB 0 0 = 0 := by unfold blkU0; ring
  have hU1 : blkU1 gA 0 0 gB 0 0 = 0 := by unfold blkU1; ring
  have hG0 : 0 ≤ blkG (wnet κ Hist.zero).eps gA 0 0 gB 0 0 := by
    unfold blkG
    have : (0 : ℝ) < 4 / (wnet κ Hist.zero).eps := by simp [wnet]
    positivity
  have h := (wnet κ Hist.zero).ss_bound one_pos hbg (by rw [hU]) (by rw [hU1]) hG0 hl
  rw [hU, hU1] at h
  have hs0 : ms (n N) ((wnet κ Hist.zero).ss N ω 0) ≤ 0 := by simpa using h0
  have hk := sq_nonneg ((wnet κ Hist.zero).kres N)
  have hbase : (0 : ℝ) ≤ 1 + 4 * (wnet κ Hist.zero).kres N ^ 2 * (Lb N : ℝ) * blkG (wnet κ Hist.zero).eps gA 0 0 gB 0 0 := by positivity
  have hfirst : 4 * ms (n N) ((wnet κ Hist.zero).ss N ω 0) + 4 * ((wnet κ Hist.zero).kres N ^ 2 * ((Lb N : ℝ) ^ 2 * (0 + 0))) ≤ 0 := by
    nlinarith
  exact h.trans (mul_nonpos_of_nonpos_of_nonneg hfirst (pow_nonneg hbase _))

/-- On the event, every block's change through its init maps (prop) has mean square 0, so the depth sums are 0. -/
theorem wnet_hdepth (κ : ℝ → ℝ) :
    ∃ k : ℝ, 0 ≤ k ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      ∫ ω, (PNEvent Lb Ze Za Zb Zo N).indicator
        (fun ω => ms (n N) (fun i => ∑ l ∈ range j, (wnet κ Hist.zero).db N ω l 2 i)) ω
      ≤ k * ∑ l ∈ range j, ∫ ω, (PNEvent Lb Ze Za Zb Zo N).indicator (fun ω => ms (n N) ((wnet κ Hist.zero).db N ω l 2)) ω := by
  refine ⟨1, zero_le_one, fun N hN j hj => ?_⟩
  have hrhs : 0 ≤ 1 * ∑ l ∈ range j, ∫ ω, (PNEvent Lb Ze Za Zb Zo N).indicator
      (fun ω => ms (n N) ((wnet κ Hist.zero).db N ω l 2)) ω :=
    mul_nonneg zero_le_one (Finset.sum_nonneg fun l _ => integral_nonneg fun ω =>
      Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω)
  refine le_trans ?_ hrhs
  refine integral_indicator_le _ _ 0 le_rfl (fun ω => ms_nonneg _ _) fun ω hω => ?_
  obtain ⟨hope, hopb, hopo⟩ := pnHop_of_gauss (wnet_isGauss κ Hist.zero) N ω hω
  have hn0 : 0 < n N := by simp [n]
  have hm0 : 0 < m N := by simp [m, n]
  set gA : ℝ := 1 ^ 2 * (64 * (N ^ (-(1 / 2 : ℝ))) ^ 2) * ((n N : ℝ) + (n N : ℝ) ^ 2 / m N) with hgA
  set gB : ℝ := 1 ^ 2 * (64 * (N ^ (-(1 / 2 : ℝ))) ^ 2) * ((m N : ℝ) + (m N : ℝ) ^ 2 / n N) with hgB
  have hgA0 : 0 ≤ gA := by rw [hgA]; positivity
  have hgB0 : 0 ≤ gB := by rw [hgB]; positivity
  have hbg : ∀ l < Lb N, (wnet κ Hist.zero).BlockGains N ω l gA 0 0 gB 0 0 := fun l hl =>
    ⟨gains_zero_hist hm0 hn0 1 (N ^ (-(1 / 2 : ℝ))) _ _ _ (hopb l hl).1 (fun _ _ => rfl) (fun _ _ => rfl),
      gains_zero_hist hn0 hm0 1 (N ^ (-(1 / 2 : ℝ))) _ _ _ (hopb l hl).2 (fun _ _ => rfl) (fun _ _ => rfl)⟩
  have hdb : ∀ l < Lb N, ms (n N) ((wnet κ Hist.zero).db N ω l 2) ≤ 0 := fun l hl => by
    obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, h1, -⟩ := (wnet κ Hist.zero).blk_at one_pos (hbg l hl)
    have h2 := wnet_ms_ss κ N ω hω l hl.le
    have hG0 : 0 ≤ blkGP (wnet κ Hist.zero).eps gA 0 0 gB 0 0 := by
      unfold blkGP
      have : (0 : ℝ) < 4 / (wnet κ Hist.zero).eps := by simp [wnet]
      positivity
    exact h1.trans (mul_nonpos_of_nonneg_of_nonpos hG0 h2)
  have hsum := ms_sum_range_le (n N) j (fun l => (wnet κ Hist.zero).db N ω l 2)
  have hsum0 : ∑ l ∈ range j, ms (n N) ((wnet κ Hist.zero).db N ω l 2) ≤ 0 :=
    Finset.sum_nonpos fun l hl => hdb l (by have := Finset.mem_range.1 hl; omega)
  have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
  exact hsum.trans (mul_nonpos_of_nonneg_of_nonpos hj0 hsum0)

end TensorEngine.Rules.TrainedDeep.Witness
