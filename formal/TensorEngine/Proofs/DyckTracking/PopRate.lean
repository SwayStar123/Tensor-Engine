/- P483 §14: on the good event the empirical average of a Borel test tracks its population up to `ε` times a
   polynomial in the size, from the local floors and the kernel errors of the prefixes. -/
import TensorEngine.Proofs.DyckTracking.ChkRate
import TensorEngine.Proofs.DyckTracking.PopStep

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : ℝ} {U : Usage C M} {E : FitData U p}

/-- The chain of the extra test of the prefix `K`. -/
abbrev lastPkg (ch : Chains E K R) : FitData.ChainPkg U p E.ρ E.cls K := ch.pkg K (Nat.lt_succ_self K)

/-- The coefficient of `ε D` in the kernel error of step `j` of the extra test: the smoothing's Lipschitz constant at
the record's constants times the shift and scale errors per `ε`. -/
def stepW (ch : Chains E K R) (V : ℕ → ℝ) (n : PosProfile C) (j : ℕ) : ℝ :=
  lipRaw ((lastPkg ch).Bg (Fin.last 4) * E.ρ n ^ (lastPkg ch).cg (Fin.last 4)) (E.B j * E.ρ n ^ E.c j + 1) (V j)
    (E.B j * E.ρ n ^ E.c j + 1) (E.B j * E.ρ n ^ E.c j + E.ρ n)⁻¹ ((lastPkg ch).r (Fin.last 4) (j + 1)) *
    (E.B j * E.ρ n ^ E.c j * (2 * E.ρ n) + (E.B j * E.ρ n ^ E.c j) ^ 2)

lemma stepW_nonneg (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (ch : Chains E K R)
    (n : PosProfile C) (j : ℕ) : 0 ≤ stepW ch V n j := by
  have hρ := h1 n
  have hBj := hB j
  have hm : 0 < E.B j * E.ρ n ^ E.c j := by positivity
  have hA := (lastPkg ch).g_nonneg (Fin.last 4)
  have := lipRaw_nonneg (A := (lastPkg ch).Bg (Fin.last 4) * E.ρ n ^ (lastPkg ch).cg (Fin.last 4)) (by positivity) (hV j)
    (a := E.B j * E.ρ n ^ E.c j + 1) (S := E.B j * E.ρ n ^ E.c j + 1) (by linarith) (by linarith) (inv_pos.mpr (by positivity) : 0 < (E.B j * E.ρ n ^ E.c j + E.ρ n)⁻¹)
    ((lastPkg ch).r (Fin.last 4) (j + 1))
  exact mul_nonneg this (by positivity)

lemma ctl_stepW (h1 : ∀ n, 1 ≤ E.ρ n) {V : ℕ → ℝ} (ch : Chains E K R) (j : ℕ) :
    Ctl E.ρ fun n => stepW ch V n j := by
  have hρ : Ctl E.ρ E.ρ := Ctl.size _ fun n => zero_le_one.trans (h1 n)
  have hc : Ctl E.ρ fun n => E.B j * E.ρ n ^ E.c j := (Ctl.const E.ρ (E.B j)).mul h1 (hρ.pow h1 _)
  have e : (fun n => stepW ch V n j) = fun n => (lastPkg ch).Bg (Fin.last 4) * E.ρ n ^ (lastPkg ch).cg (Fin.last 4) *
      (1 + (E.B j * E.ρ n ^ E.c j + 1) * V j + (E.B j * E.ρ n ^ E.c j + 1)) ^ (lastPkg ch).r (Fin.last 4) (j + 1) *
      (V j + 1) * gaussAbsMoment ((lastPkg ch).r (Fin.last 4) (j + 1) + 2) * (E.B j * E.ρ n ^ E.c j + E.ρ n) *
      (E.B j * E.ρ n ^ E.c j * (2 * E.ρ n) + (E.B j * E.ρ n ^ E.c j) ^ 2) := by
    funext n
    unfold stepW lipRaw
    rw [div_inv_eq_mul]
  rw [e]
  have hm1 : Ctl E.ρ fun n => E.B j * E.ρ n ^ E.c j + 1 := hc.add h1 (Ctl.const E.ρ 1)
  have hX : Ctl E.ρ fun n => (1 + (E.B j * E.ρ n ^ E.c j + 1) * V j + (E.B j * E.ρ n ^ E.c j + 1)) ^
      (lastPkg ch).r (Fin.last 4) (j + 1) :=
    (((Ctl.const E.ρ 1).add h1 (hm1.mul h1 (Ctl.const E.ρ (V j)))).add h1 hm1).pow h1 _
  exact (((((((Ctl.const E.ρ _).mul h1 (hρ.pow h1 _)).mul h1 hX).mul h1 (Ctl.const E.ρ (V j + 1))).mul h1
    (Ctl.const E.ρ _)).mul h1 (hc.add h1 hρ)).mul h1 ((hc.mul h1 ((Ctl.const E.ρ 2).mul h1 hρ)).add h1 (hc.pow h1 2)))

variable {ch : Chains E K R} {i : Region U K R} {ε : ℝ} {thr ε' : ℕ → Fin 5 → ℕ → ℝ} {Ens : ℕ → Finset (ℕ × ℝ)}

/-- The kernel errors of the prefixes of a good sample are at most `ε ν^(1/16)` times the step coefficients. -/
lemma kernBounded_of_chk (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j)
    (S : ChkSetup ch i ε thr ε' (EnergyOk Ens)) {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (hv : ∀ j < K, ∀ u, |feature U j (E.tt j) u| ≤ V j * (1 + ‖u‖) ^ d j) (cap : EnergyCap ch d i Ens)
    {g : ∀ j, Row j → ℝ}
    (hT : ∀ j < K, Test U E.cls ((lastPkg ch).Bg (Fin.last 4) * E.ρ i.val ^ (lastPkg ch).cg (Fin.last 4))
      ((lastPkg ch).r (Fin.last 4) (j + 1)) (g (j + 1))) :
    ∀ k, k ≤ K → ∀ e : StageSeed i k, Chk ch thr (EnergyOk Ens) (⟨i, e⟩ : Sample U K R k) →
      Record E.B E.c ε (E.ρ i.val) E.tt (⟨i, e⟩ : Sample U K R k) →
      KernBounded E.cls E.tt g (fun j => ε * (least i : ℝ) ^ (1 / 16 : ℝ) * stepW ch V i.val j)
        (⟨i, e⟩ : Sample U K R k)
  | 0, _, _, _, _ => trivial
  | k+1, hk, e, hc, hr => by
    have hkK : k < K := hk
    refine ⟨?_, kernBounded_of_chk h htt h1 hB S hd hV hv cap hT k (Nat.le_of_succ_le hk) (initCol e) hc.1 hr.2⟩
    have hν0 : 0 < (least i : ℝ) := Nat.cast_pos.mpr (least_pos i)
    have hW := stepW_nonneg h1 hB hV ch i.val k
    by_cases hcl : U.skeleton.outputClass k = E.cls
    · have hD := cap K (Nat.lt_succ_self K) (Fin.last 4) k (initCol e) hc.2.1.1
      have hg : Test U (U.skeleton.outputClass k) ((lastPkg ch).Bg (Fin.last 4) * E.ρ i.val ^ (lastPkg ch).cg (Fin.last 4))
          ((lastPkg ch).r (Fin.last 4) (k + 1)) (g (k + 1)) := by
        rw [hcl]
        exact hT k hkK
      have := stepErr_le h hkK (htt k hkK) (y := (⟨i, e⟩ : Sample U K R (k+1)).prev) (hB k) S.rho.2 S.rho.1
        S.eps_nonneg hr.1 hc.2.1.2.1 (S.lev k hkK).1 (mul_nonneg ((lastPkg ch).g_nonneg _) (pow_nonneg (zero_le_one.trans S.rho.1) _)) hg (hd k) (hV k) (hv k hkK) hD
      rw [hcl] at this
      refine this.trans (le_of_eq ?_)
      unfold stepW
      ring
    · rw [StepErr_inactive (hT k hkK).reads hcl, abs_zero]
      have := Real.rpow_nonneg hν0.le (1 / 16 : ℝ)
      have := S.eps_nonneg
      positivity

end TensorEngine.DyckTracking
