/- P483 §14: on the good event the empirical average of a Borel test tracks its population up to `ε` times a
   polynomial in the size, from the local floors and the kernel errors of the prefixes. -/
import TensorEngine.Proofs.DyckTracking.ChkRate
import TensorEngine.Proofs.DyckTracking.PopStep

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : WithTop ℝ} {U : Usage C M}
  {E : FitData U p}

/-- The chain of the extra test of the prefix `K`. -/
abbrev lastPkg (ch : Chains E K R) : FitData.ChainPkg U p E.ρ E.cls K := ch.pkg K (Nat.lt_succ_self K)

/-- The coefficient of `ε D` in the kernel error of step `j` of the extra test: the smoothing's Lipschitz constant at
the record's constants times the shift and scale errors per `ε`. -/
def stepW (E : FitData U p) (b : FitData.PkgBounds) (V : ℕ → ℝ) (n : PosProfile C) (j : ℕ) : ℝ :=
  lipRaw (b.Bg (Fin.last 4) * E.ρ n ^ b.cg (Fin.last 4)) (E.B j * E.ρ n ^ E.c j + 1) (V j)
    (E.B j * E.ρ n ^ E.c j + 1) (E.B j * E.ρ n ^ E.c j + E.ρ n)⁻¹ (b.r (Fin.last 4) (j + 1)) *
    (E.B j * E.ρ n ^ E.c j * (2 * E.ρ n) + (E.B j * E.ρ n ^ E.c j) ^ 2)

lemma stepW_nonneg (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (b : FitData.PkgBounds)
    (n : PosProfile C) (j : ℕ) : 0 ≤ stepW E b V n j := by
  have hρ := h1 n
  have hBj := hB j
  have hm : 0 < E.B j * E.ρ n ^ E.c j := by positivity
  have hA := b.g_nonneg (Fin.last 4)
  have := lipRaw_nonneg (A := b.Bg (Fin.last 4) * E.ρ n ^ b.cg (Fin.last 4)) (by positivity) (hV j)
    (a := E.B j * E.ρ n ^ E.c j + 1) (S := E.B j * E.ρ n ^ E.c j + 1) (by linarith) (by linarith)
      (inv_pos.mpr (by positivity) : 0 < (E.B j * E.ρ n ^ E.c j + E.ρ n)⁻¹)
    (b.r (Fin.last 4) (j + 1))
  exact mul_nonneg this (by positivity)

lemma ctl_stepW (h1 : ∀ n, 1 ≤ E.ρ n) {V : ℕ → ℝ} (b : FitData.PkgBounds) (j : ℕ) :
    Ctl E.ρ fun n => stepW E b V n j := by
  have hρ : Ctl E.ρ E.ρ := Ctl.size _ fun n => zero_le_one.trans (h1 n)
  have hc : Ctl E.ρ fun n => E.B j * E.ρ n ^ E.c j := (Ctl.const E.ρ (E.B j)).mul h1 (hρ.pow h1 _)
  have e : (fun n => stepW E b V n j) = fun n => b.Bg (Fin.last 4) * E.ρ n ^ b.cg (Fin.last 4) *
      (1 + (E.B j * E.ρ n ^ E.c j + 1) * V j + (E.B j * E.ρ n ^ E.c j + 1)) ^ b.r (Fin.last 4) (j + 1) *
      (V j + 1) * gaussAbsMoment (b.r (Fin.last 4) (j + 1) + 2) * (E.B j * E.ρ n ^ E.c j + E.ρ n) *
      (E.B j * E.ρ n ^ E.c j * (2 * E.ρ n) + (E.B j * E.ρ n ^ E.c j) ^ 2) := by
    funext n
    unfold stepW lipRaw
    rw [div_inv_eq_mul]
  rw [e]
  have hm1 : Ctl E.ρ fun n => E.B j * E.ρ n ^ E.c j + 1 := hc.add h1 (Ctl.const E.ρ 1)
  have hX : Ctl E.ρ fun n => (1 + (E.B j * E.ρ n ^ E.c j + 1) * V j + (E.B j * E.ρ n ^ E.c j + 1)) ^
      b.r (Fin.last 4) (j + 1) :=
    (((Ctl.const E.ρ 1).add h1 (hm1.mul h1 (Ctl.const E.ρ (V j)))).add h1 hm1).pow h1 _
  exact (((((((Ctl.const E.ρ _).mul h1 (hρ.pow h1 _)).mul h1 hX).mul h1 (Ctl.const E.ρ (V j + 1))).mul h1
    (Ctl.const E.ρ _)).mul h1 (hc.add h1 hρ)).mul h1 ((hc.mul h1 ((Ctl.const E.ρ 2).mul h1 hρ)).add h1 (hc.pow h1 2)))

variable {ch : Chains E K R} {i : Region U K R} {ε : ℝ} {thr ε' : ℕ → Fin 5 → ℕ → ℝ} {Ens : ℕ → Finset (ℕ × ℝ)}

/-- The kernel errors of the prefixes of a good sample are at most `ε ν^(1/16)` times the step coefficients. -/
lemma kernBounded_of_chk (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (h1 : ∀ n, 1 ≤ E.ρ n)
    (hB : ∀ j, 0 < E.B j)
    (S : ChkSetup ch i ε thr ε' (EnergyOk Ens)) {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (hv : ∀ j < K, ∀ u, |feature U j (E.tt j) u| ≤ V j * (1 + ‖u‖) ^ d j) (cap : EnergyCap ch d i Ens)
    {g : ∀ j, Row j → ℝ}
    (hT : ∀ j < K, Test U E.cls ((lastPkg ch).Bg (Fin.last 4) * E.ρ i.val ^ (lastPkg ch).cg (Fin.last 4))
      ((lastPkg ch).r (Fin.last 4) (j + 1)) (g (j + 1))) :
    ∀ k, k ≤ K → ∀ e : StageSeed i k, Chk ch thr (EnergyOk Ens) (⟨i, e⟩ : Sample U K R k) →
      Record E.B E.c ε (E.ρ i.val) E.tt (⟨i, e⟩ : Sample U K R k) →
      KernBounded E.cls E.tt g (fun j => ε * (least i : ℝ) ^ (1 / 16 : ℝ) * stepW E (lastPkg ch).toPkgBounds V i.val j)
        (⟨i, e⟩ : Sample U K R k)
  | 0, _, _, _, _ => trivial
  | k+1, hk, e, hc, hr => by
    have hkK : k < K := hk
    refine ⟨?_, kernBounded_of_chk h htt h1 hB S hd hV hv cap hT k (Nat.le_of_succ_le hk) (initCol e) hc.1 hr.2⟩
    have hν0 : 0 < (least i : ℝ) := Nat.cast_pos.mpr (least_pos i)
    have hW := stepW_nonneg h1 hB hV (lastPkg ch).toPkgBounds i.val k
    by_cases hcl : U.skeleton.outputClass k = E.cls
    · have hD := cap K (Nat.lt_succ_self K) (Fin.last 4) k (initCol e) hc.2.1.1
      have hg : Test U (U.skeleton.outputClass k)
        ((lastPkg ch).Bg (Fin.last 4) * E.ρ i.val ^ (lastPkg ch).cg (Fin.last 4))
          ((lastPkg ch).r (Fin.last 4) (k + 1)) (g (k + 1)) := by
        rw [hcl]
        exact hT k hkK
      have := stepErr_le h hkK (htt k hkK) (y := (⟨i, e⟩ : Sample U K R (k+1)).prev) (hB k) S.rho.2 S.rho.1
        S.eps_nonneg hr.1 hc.2.1.2.1 (S.lev k hkK).1
          (mul_nonneg ((lastPkg ch).g_nonneg _) (pow_nonneg (zero_le_one.trans S.rho.1) _)) hg (hd k) (hV k)
          (hv k hkK) hD
      rw [hcl] at this
      refine this.trans (le_of_eq ?_)
      unfold stepW
      ring
    · rw [StepErr_inactive (hT k hkK).reads hcl, abs_zero]
      have := Real.rpow_nonneg hν0.le (1 / 16 : ℝ)
      have := S.eps_nonneg
      positivity

/-- On the good event the average of the terminal test of the population ladder is its population up to the local floors
and the kernel errors: `ε` plus `ε ν^(1/16)` times the sum of the step coefficients. -/
theorem good_error (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j)
    (S : ChkSetup ch i ε thr ε' (EnergyOk Ens)) {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (hv : ∀ j < K, ∀ u, |feature U j (E.tt j) u| ≤ V j * (1 + ‖u‖) ^ d j) (cap : EnergyCap ch d i Ens)
    {g : ∀ j, Row j → ℝ} (hdown : ∀ j < K, g j = Qn U i.val j (g (j + 1)))
    (hgG : ∀ j ≤ K, (lastPkg ch).G (Fin.last 4) i.val j = fun u => constJ (g j u)) (e : StageSeed i K)
    (hc : Chk ch thr (EnergyOk Ens) (⟨i, e⟩ : Sample U K R K)) :
    |emp (⟨i, e⟩ : Sample U K R K) E.cls (g K) - pop i (g K)| ≤
      ε + ε * (least i : ℝ) ^ (1 / 16 : ℝ) * ∑ j ∈ range K, stepW E (lastPkg ch).toPkgBounds V i.val j := by
  have hz0 : inside (fun _ : Fin p => (0 : ℝ)) := fun _ => ⟨le_rfl, zero_le_one⟩
  have hG0 : ∀ j ≤ K, ∀ u, (lastPkg ch).G (Fin.last 4) i.val j u (base p) (fun _ => 0) = g j u := fun j hj u => by
    rw [hgG j hj]
    simp [constJ]
  have hTest : ∀ j ≤ K, Test U E.cls ((lastPkg ch).Bg (Fin.last 4) * E.ρ i.val ^ (lastPkg ch).cg (Fin.last 4))
      ((lastPkg ch).r (Fin.last 4) j) (g j) := fun j hj => by
    have hF := (lastPkg ch).fam (Fin.last 4) i.val j hj
    have e : (fun u => (lastPkg ch).G (Fin.last 4) i.val j u (base p) (fun _ => 0)) = g j := funext (hG0 j hj)
    rw [← e]
    exact ⟨(lastPkg ch).reads (Fin.last 4) i.val j hj (base p) _ hz0, (hF.at (base p) hz0).1, (hF.at (base p) hz0).2⟩
  obtain ⟨hr, hl⟩ := chk_record h htt S K le_rfl e hc
  have hb : Bounded E.cls E.tt ((lastPkg ch).G (Fin.last 4) i.val) (fun j => thr K (Fin.last 4) j + ε' K (Fin.last 4) j)
      (⟨i, e⟩ : Sample U K R K) :=
    Bounded.of_good (n := K) le_rfl h htt (fun j hj => (lastPkg ch).fam (Fin.last 4) i.val j hj)
      (fun j hj => (lastPkg ch).reads (Fin.last 4) i.val j hj) (fun j => S.nonneg K (Fin.last 4) j) _ le_rfl
      (localGood_of_chk S (Nat.lt_succ_self K) (Fin.last 4) K le_rfl e hc hr hl)
  have hs := kernBounded_of_chk h htt h1 hB S hd hV hv cap (fun j hj => hTest (j + 1) hj) K le_rfl e hc hr
  have hT := telescope_pop h hz0 hG0 (fun j hj => (hTest j hj).meas) (fun j hj => ⟨_, _, (hTest j hj).growth⟩) le_rfl
    (⟨i, e⟩ : Sample U K R K) hdown hb hs
  refine hT.trans ?_
  rw [sum_add_distrib, ← mul_sum]
  have := (S.sums K le_rfl).1 (Fin.last 4) (by decide)
  linarith [this]

end TensorEngine.DyckTracking
