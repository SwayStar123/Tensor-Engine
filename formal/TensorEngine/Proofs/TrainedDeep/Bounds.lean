/- Pointwise bounds for one draw on the operator-norm event: each layer acts on ANY vector (however it depends on the
   init weights or on training) with a gain gW (init matrix, operator norm), sW (Adam's step, bounded entries), tW
   (the grown part); from them, every tensor and channel change of a block is bounded by constants times the mean
   square of the stream change it reads, and the stream's change by a discrete Gronwall inequality. No independence. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Net

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

/-- The linear op's channel changes from the gains of its three parts on arbitrary vectors. -/
theorem ms_linChg_le {m nn : ℕ} (k : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ) (x : Fin nn → ℝ) (dx : Fin 3 → Fin nn → ℝ)
    (gW sW tW : ℝ) (hW0 : ∀ v, ms m (Ops.linear k W0 v) ≤ gW * ms nn v)
    (hΔ : ∀ v, ms m (Ops.linear k ΔW v) ≤ sW * ms nn v) (hG : ∀ v, ms m (Ops.linear k G v) ≤ tW * ms nn v) :
    ms m (linChg k W0 G ΔW x dx 0) ≤ 3 * (sW * ms nn x) + 3 * (sW * ms nn (dx 0)) + 3 * (tW * ms nn (dx 0)) ∧
    ms m (linChg k W0 G ΔW x dx 1) ≤ 3 * (gW * ms nn (dx 1)) + 3 * (tW * ms nn (dx 1)) + 3 * (gW * ms nn (dx 0)) ∧
    ms m (linChg k W0 G ΔW x dx 2) ≤ 3 * (gW * ms nn (dx 2)) + 3 * (tW * ms nn (dx 2)) := by
  refine ⟨?_, ?_, ?_⟩
  · have h := ms_add3 m (Ops.linear k ΔW x) (Ops.linear k ΔW (dx 0)) (Ops.linear k G (dx 0))
    have := hΔ x; have := hΔ (dx 0); have := hG (dx 0)
    exact h.trans (by linarith)
  · have h := ms_add3 m (Ops.linear k W0 (dx 1)) (Ops.linear k G (dx 1)) (Ops.linear k W0 (dx 0))
    have := hW0 (dx 1); have := hG (dx 1); have := hW0 (dx 0)
    exact h.trans (by linarith)
  · have h := ms_add3 m (Ops.linear k W0 (dx 2)) (Ops.linear k G (dx 2)) (fun _ => 0)
    have := hW0 (dx 2); have := hG (dx 2)
    rw [ms_zero'] at h
    exact h.trans (by linarith)

theorem inProp_ne {n : ℕ} (v : Fin n → ℝ) {c : Fin 3} (hc : c ≠ 2) : inProp v c = fun _ => 0 := by
  simp [inProp, hc]

theorem normChg_ne {n : ℕ} (eps : ℝ) (x v : Fin n → ℝ) {c : Fin 3} (hc : c ≠ 2) :
    normChg eps x (inProp v) c = fun _ => 0 := by
  funext i; simp [normChg, inProp_ne v hc]

theorem reluChg_zero {n : ℕ} (a : Fin n → ℝ) (da : Fin 3 → Fin n → ℝ) (c : Fin 3) (h : da c = fun _ => 0) :
    reluChg a da c = fun _ => 0 := by
  funext i; simp [reluChg, h]

theorem ms_reluChg_le {n : ℕ} (a : Fin n → ℝ) (da : Fin 3 → Fin n → ℝ) (c : Fin 3) :
    ms n (reluChg a da c) ≤ ms n (da c) := ms_relu_change n a (da c)

/-- The gains of one layer at one draw: on every vector, the init matrix, the step and the grown part act with
    squared gains at most gW, sW, tW. -/
structure Gains {m nn : ℕ} (k : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ) (gW sW tW : ℝ) : Prop where
  g0 : ∀ v, ms m (Ops.linear k W0 v) ≤ gW * ms nn v
  gs : ∀ v, ms m (Ops.linear k ΔW v) ≤ sW * ms nn v
  gt : ∀ v, ms m (Ops.linear k G v) ≤ tW * ms nn v
  n0 : 0 ≤ gW
  ns : 0 ≤ sW
  nt : 0 ≤ tW

/-- From an operator-norm bound on W0 and entry bounds on ΔW and G. -/
theorem gains_of {m nn : ℕ} (hm : 0 < m) (hnn : 0 < nn) (k sd Bs Bt : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ)
    (hop : Trained.OpBound m nn (64 * sd ^ 2) W0) (hΔ : ∀ i j, |ΔW i j| ≤ Bs) (hG : ∀ i j, |G i j| ≤ Bt) :
    Gains k W0 G ΔW (k ^ 2 * (64 * sd ^ 2) * ((nn : ℝ) + (nn : ℝ) ^ 2 / m)) (k ^ 2 * Bs ^ 2 * (nn : ℝ) ^ 2)
      (k ^ 2 * Bt ^ 2 * (nn : ℝ) ^ 2) :=
  ⟨fun v => Trained.ms_linear_le_of_opBound hm hnn k _ W0 hop v, fun v => ms_linear_le_of_entries hm k Bs ΔW hΔ v,
    fun v => ms_linear_le_of_entries hm k Bt G hG v, by positivity, by positivity, by positivity⟩

theorem Gains.mono {m nn : ℕ} {k : ℝ} {W0 G ΔW : Fin m → Fin nn → ℝ} {g s t g' s' t' : ℝ} (h : Gains k W0 G ΔW g s t)
    (hg : g ≤ g') (hs : s ≤ s') (ht : t ≤ t') : Gains k W0 G ΔW g' s' t' :=
  ⟨fun v => (h.g0 v).trans (mul_le_mul_of_nonneg_right hg (ms_nonneg _ _)),
    fun v => (h.gs v).trans (mul_le_mul_of_nonneg_right hs (ms_nonneg _ _)),
    fun v => (h.gt v).trans (mul_le_mul_of_nonneg_right ht (ms_nonneg _ _)), h.n0.trans hg, h.ns.trans hs,
    h.nt.trans ht⟩

/-! ### one block at one draw -/

section Block

variable {n m : ℕ}

/-- The block constants: own-change bounds of the shared and local channels, and the prop gain. -/
noncomputable def blkU0 (gA sA tA gB sB tB : ℝ) : ℝ := 3 * (sB * gA) + 9 * ((sB + tB) * sA)
noncomputable def blkU1 (gA sA tA gB sB tB : ℝ) : ℝ := 9 * (gB * sA)
noncomputable def blkG (eps gA sA tA gB sB tB : ℝ) : ℝ := 3 * (gB + tB) * (3 * (gA + tA) * (4 / eps))

/-- **One pre-norm block, pointwise.** Reading a stream x with change v (prop channel), with the RMS norm (ε > 0), the
    first layer's gains (gA, sA, tA) and the second's (gB, sB, tB): the forward tensors are bounded (u ≤ 1, a, h ≤ gA,
    b ≤ gB gA), the norm's and the first layer's shared/local changes vanish or are bounded by the step gains, and the
    prop channel is at most a constant times ms v. -/
theorem block_bounds (eps : ℝ) (heps : 0 < eps) (kA kB : ℝ) (A0 GA ΔA : Fin m → Fin n → ℝ)
    (B0 GB ΔB : Fin n → Fin m → ℝ) (gA sA tA gB sB tB : ℝ) (hA : Gains kA A0 GA ΔA gA sA tA)
    (hB : Gains kB B0 GB ΔB gB sB tB) (x v : Fin n → ℝ) :
    let u := Ops.rmsnorm eps x
    let du := normChg eps x (inProp v)
    let a := Ops.linear kA A0 u
    let da := linChg kA A0 GA ΔA u du
    let h := reluV a
    let dh := reluChg a da
    let b := Ops.linear kB B0 h
    let db := linChg kB B0 GB ΔB h dh
    ms n u ≤ 1 ∧ ms m a ≤ gA ∧ ms m h ≤ gA ∧ ms n b ≤ gB * gA ∧
    ms n (du 0) = 0 ∧ ms n (du 1) = 0 ∧ ms n (du 2) ≤ 4 / eps * ms n v ∧
    ms m (da 0) ≤ 3 * sA ∧ ms m (da 1) = 0 ∧ ms m (da 2) ≤ 3 * (gA + tA) * (4 / eps) * ms n v ∧
    ms m (dh 0) ≤ 3 * sA ∧ ms m (dh 1) = 0 ∧ ms m (dh 2) ≤ 3 * (gA + tA) * (4 / eps) * ms n v ∧
    ms n (db 0) ≤ blkU0 gA sA tA gB sB tB ∧ ms n (db 1) ≤ blkU1 gA sA tA gB sB tB ∧
    ms n (db 2) ≤ blkG eps gA sA tA gB sB tB * ms n v := by
  intro u du a da h dh b db
  have hu : ms n u ≤ 1 := ms_rmsnorm_le n eps heps.le x
  have hu0 := ms_nonneg n u
  have hdu0 : du 0 = fun _ => 0 := normChg_ne eps x v (by decide)
  have hdu1 : du 1 = fun _ => 0 := normChg_ne eps x v (by decide)
  have hdu2 : ms n (du 2) ≤ 4 / eps * ms n v := by
    have e : du 2 = fun i => Ops.rmsnorm eps (fun j => x j + v j) i - Ops.rmsnorm eps x i := by
      funext i; simp [du, normChg, inProp]
    rw [e]; exact ms_rmsnorm_change n eps heps x v
  have ha : ms m a ≤ gA := (hA.g0 u).trans (by nlinarith [hA.n0])
  have hh : ms m h ≤ gA := (ms_relu_le m a).trans ha
  have hh0 := ms_nonneg m h
  have hb : ms n b ≤ gB * gA := (hB.g0 h).trans (mul_le_mul_of_nonneg_left hh hB.n0)
  obtain ⟨hda0, hda1, hda2⟩ := ms_linChg_le kA A0 GA ΔA u du gA sA tA hA.g0 hA.gs hA.gt
  have z0 : ms n (du 0) = 0 := by rw [hdu0]; exact ms_zero' n
  have z1 : ms n (du 1) = 0 := by rw [hdu1]; exact ms_zero' n
  have hv0 := ms_nonneg n v
  have hdu2' := ms_nonneg n (du 2)
  have da0 : ms m (da 0) ≤ 3 * sA := by
    rw [z0] at hda0
    have := mul_le_mul_of_nonneg_left hu hA.ns
    exact hda0.trans (by nlinarith [hA.ns])
  have da1v : da 1 = fun _ => 0 := by
    funext i
    simp only [da, linChg, hdu1, hdu0, linear_zero_vec]
    ring
  have da1 : ms m (da 1) = 0 := by rw [da1v]; exact ms_zero' m
  have da2 : ms m (da 2) ≤ 3 * (gA + tA) * (4 / eps) * ms n v := by
    have hc : 3 * (gA * ms n (du 2)) + 3 * (tA * ms n (du 2)) ≤ 3 * (gA + tA) * (4 / eps * ms n v) := by
      have := mul_le_mul_of_nonneg_left hdu2 (by linarith [hA.n0, hA.nt] : (0 : ℝ) ≤ 3 * (gA + tA))
      nlinarith
    calc _ ≤ _ := hda2
      _ ≤ _ := hc
      _ = _ := by ring
  have dh0 : ms m (dh 0) ≤ 3 * sA := (ms_reluChg_le a da 0).trans da0
  have dh1v : dh 1 = fun _ => 0 := reluChg_zero a da 1 da1v
  have dh1 : ms m (dh 1) = 0 := by rw [dh1v]; exact ms_zero' m
  have dh2 : ms m (dh 2) ≤ 3 * (gA + tA) * (4 / eps) * ms n v := (ms_reluChg_le a da 2).trans da2
  obtain ⟨hdb0, hdb1, hdb2⟩ := ms_linChg_le kB B0 GB ΔB h dh gB sB tB hB.g0 hB.gs hB.gt
  have hdh00 := ms_nonneg m (dh 0)
  have hdh20 := ms_nonneg m (dh 2)
  refine ⟨hu, ha, hh, hb, z0, z1, hdu2, da0, da1, da2, dh0, dh1, dh2, ?_, ?_, ?_⟩
  · unfold blkU0
    have e1 := mul_le_mul_of_nonneg_left hh hB.ns
    have e2 := mul_le_mul_of_nonneg_left dh0 hB.ns
    have e3 := mul_le_mul_of_nonneg_left dh0 hB.nt
    nlinarith
  · unfold blkU1
    rw [dh1] at hdb1
    have e := mul_le_mul_of_nonneg_left dh0 hB.n0
    nlinarith
  · unfold blkG
    have e1 := mul_le_mul_of_nonneg_left dh2 hB.n0
    have e2 := mul_le_mul_of_nonneg_left dh2 hB.nt
    calc ms n (db 2) ≤ 3 * (gB * ms m (dh 2)) + 3 * (tB * ms m (dh 2)) := hdb2
      _ ≤ 3 * (gB * (3 * (gA + tA) * (4 / eps) * ms n v)) + 3 * (tB * (3 * (gA + tA) * (4 / eps) * ms n v)) := by
          linarith
      _ = _ := by ring

end Block

end TensorEngine.Rules.TrainedDeep
