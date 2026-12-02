/- Pointwise bounds for one draw on the operator-norm event: each layer acts on ANY vector (however it depends on the
   init weights or on training) with a gain gW (init matrix, operator norm), sW (Adam's step, bounded entries), tW
   (the grown part); from them, every tensor and channel change of a block is bounded by constants times the mean
   square of the stream change it reads, and the stream's change by a discrete Gronwall inequality. No independence. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.BasicClaims
import TensorEngine.Proofs.TrainedDeep.BoundsBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

/-! ### one block at one draw -/

section Block

variable {n m : ℕ}

/-- **One pre-norm block, pointwise.** Reading a stream x with change v (prop_grown channel), with the RMS norm (ε > 0),
    the first layer's gains (gA, sA, tA) and the second's (gB, sB, tB): the forward tensors are bounded (u ≤ 1, a,
    h ≤ gA, b ≤ gB gA), the norm's and the first layer's shared/local changes vanish or are bounded by the step gains,
    and the propagated channels (the init part's action in prop, the grown part's in prop_grown, and their sum the
    stream accumulates) are at most constants times ms v. -/
theorem block_bounds (eps : ℝ) (heps : 0 < eps) (kA kB : ℝ) (A0 GA ΔA : Fin m → Fin n → ℝ)
    (B0 GB ΔB : Fin n → Fin m → ℝ) (gA sA tA gB sB tB : ℝ) (hA : Gains kA A0 GA ΔA gA sA tA)
    (hB : Gains kB B0 GB ΔB gB sB tB) (x v : Fin n → ℝ) :
    let u := Ops.rmsnorm eps x
    let du := normChg eps x (inGrown v)
    let a := Ops.linear kA A0 u
    let da := linChg kA A0 GA ΔA u du
    let h := reluV a
    let dh := reluChg a da
    let b := Ops.linear kB B0 h
    let db := linChg kB B0 GB ΔB h dh
    ms n u ≤ 1 ∧ ms m a ≤ gA ∧ ms m h ≤ gA ∧ ms n b ≤ gB * gA ∧
    ms n (du 0) = 0 ∧ ms n (du 1) = 0 ∧ ms n (du 3) ≤ 4 / eps * ms n v ∧
    ms m (da 0) ≤ 3 * sA ∧ ms m (da 1) = 0 ∧
    (ms m (da 2) ≤ 3 * gA * (4 / eps) * ms n v ∧ ms m (da 3) ≤ 3 * tA * (4 / eps) * ms n v) ∧
    ms m (dh 0) ≤ 3 * sA ∧ ms m (dh 1) = 0 ∧
    (ms m (dh 2) ≤ 3 * gA * (4 / eps) * ms n v ∧ ms m (dh 3) ≤ 3 * tA * (4 / eps) * ms n v) ∧
    ms n (db 0) ≤ blkU0 gA sA tA gB sB tB ∧ ms n (db 1) ≤ blkU1 gA sA tA gB sB tB ∧
    ms n (propSum db) ≤ blkG eps gA sA tA gB sB tB * ms n v ∧
    ms n (db 2) ≤ blkGP eps gA sA tA gB sB tB * ms n v ∧ ms n (db 3) ≤ blkGG eps gA sA tA gB sB tB * ms n v := by
  intro u du a da h dh b db
  have hu : ms n u ≤ 1 := ms_rmsnorm_le n eps heps.le x
  have hu0 := ms_nonneg n u
  have hdu0 : du 0 = fun _ => 0 := normChg_ne eps x v (by decide)
  have hdu1 : du 1 = fun _ => 0 := normChg_ne eps x v (by decide)
  have hdu2 : du 2 = fun _ => 0 := normChg_ne eps x v (by decide)
  have hdu3 : ms n (du 3) ≤ 4 / eps * ms n v := by
    have e : du 3 = fun i => Ops.rmsnorm eps (fun j => x j + v j) i - Ops.rmsnorm eps x i := by
      funext i; simp [du, normChg, inGrown]
    rw [e]
    exact (ms_rmsnorm_change n eps heps x v).trans
      (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (by norm_num) heps.le) (ms_nonneg _ _))
  have ha : ms m a ≤ gA := (hA.g0 u).trans (by nlinarith [hA.n0])
  have hh : ms m h ≤ gA := (ms_relu_le m a).trans ha
  have hh0 := ms_nonneg m h
  have hb : ms n b ≤ gB * gA := (hB.g0 h).trans (mul_le_mul_of_nonneg_left hh hB.n0)
  obtain ⟨hda0, hda1, hda2, hda3⟩ := ms_linChg_le kA A0 GA ΔA u du gA sA tA hA.g0 hA.gs hA.gt
  have z0 : ms n (du 0) = 0 := by rw [hdu0]; exact ms_zero' n
  have z1 : ms n (du 1) = 0 := by rw [hdu1]; exact ms_zero' n
  have z2 : ms n (du 2) = 0 := by rw [hdu2]; exact ms_zero' n
  have hv0 := ms_nonneg n v
  have da0 : ms m (da 0) ≤ 3 * sA := by
    rw [z0] at hda0
    have := mul_le_mul_of_nonneg_left hu hA.ns
    exact hda0.trans (by nlinarith [hA.ns])
  have da1v : da 1 = fun _ => 0 := by
    funext i
    simp only [da, linChg, hdu1, hdu0, linear_zero_vec]
    ring
  have da1 : ms m (da 1) = 0 := by rw [da1v]; exact ms_zero' m
  have da2 : ms m (da 2) ≤ 3 * gA * (4 / eps) * ms n v := by
    rw [z2] at hda2
    have := mul_le_mul_of_nonneg_left hdu3 hA.n0
    linarith
  have da3 : ms m (da 3) ≤ 3 * tA * (4 / eps) * ms n v := by
    rw [z2] at hda3
    have := mul_le_mul_of_nonneg_left hdu3 hA.nt
    linarith
  have dh0 : ms m (dh 0) ≤ 3 * sA := (ms_reluChg_le a da 0).trans da0
  have dh1v : dh 1 = fun _ => 0 := reluChg_zero a da 1 da1v
  have dh1 : ms m (dh 1) = 0 := by rw [dh1v]; exact ms_zero' m
  have dh2 : ms m (dh 2) ≤ 3 * gA * (4 / eps) * ms n v := (ms_reluChg_le a da 2).trans da2
  have dh3 : ms m (dh 3) ≤ 3 * tA * (4 / eps) * ms n v := (ms_reluChg_le a da 3).trans da3
  have dhP : ms m (dh 2) + ms m (dh 3) ≤ 3 * (gA + tA) * (4 / eps) * ms n v := by linarith
  obtain ⟨hdb0, hdb1, hdb2, hdb3⟩ := ms_linChg_le kB B0 GB ΔB h dh gB sB tB hB.g0 hB.gs hB.gt
  have hdh00 := ms_nonneg m (dh 0)
  have db2 : ms n (db 2) ≤ blkGP eps gA sA tA gB sB tB * ms n v := by
    unfold blkGP
    have e := mul_le_mul_of_nonneg_left dhP hB.n0
    linarith
  have db3 : ms n (db 3) ≤ blkGG eps gA sA tA gB sB tB * ms n v := by
    unfold blkGG
    have e := mul_le_mul_of_nonneg_left dhP hB.nt
    linarith
  refine ⟨hu, ha, hh, hb, z0, z1, hdu3, da0, da1, ⟨da2, da3⟩, dh0, dh1, ⟨dh2, dh3⟩, ?_, ?_, ?_, db2, db3⟩
  · unfold blkU0
    have e1 := mul_le_mul_of_nonneg_left hh hB.ns
    have e2 := mul_le_mul_of_nonneg_left dh0 hB.ns
    have e3 := mul_le_mul_of_nonneg_left dh0 hB.nt
    linarith
  · unfold blkU1
    rw [dh1] at hdb1
    have e := mul_le_mul_of_nonneg_left dh0 hB.n0
    linarith
  · have hs := ms_add2 n (db 2) (db 3)
    have e : blkG eps gA sA tA gB sB tB * ms n v
        = 2 * (blkGP eps gA sA tA gB sB tB * ms n v) + 2 * (blkGG eps gA sA tA gB sB tB * ms n v) := by
      unfold blkG blkGP blkGG; ring
    show ms n (fun i => db 2 i + db 3 i) ≤ _
    rw [e]; linarith

end Block

end TensorEngine.Rules.TrainedDeep
