/- P484 (49)-(50): the leverage gap of a chain at a sample with a step record, from the record and one empirical
energy. -/
import TensorEngine.Proofs.DyckTracking.Good

open Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t p q : ℕ} {R : WithTop ℝ} {U : Usage C M L}

/-- At a dead step the fitted scale and shift vanish, so the fitted law and the common law agree. -/
lemma predict_eq_common_dead {y : Sample U K R k} {f : Row (k+1) → ℝ}
    (hr : Reads U (U.skeleton.outputClass k) (smoothed U t (thetaHat y) (slopeHat y t) (scaleHat y) f))
    (h0 : scaleHat y = 0) (h1 : slopeHat y t = 0) : predict y t f = common y t f := by
  rw [predict, common, empirical_focus _ _ hr]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  simp [conditional, smoothed, kernel, rowScale, h0, h1]

/-- The leverage-gap coefficient of a chain test with constant `A`, degree `q` and feature bound `V`, at slope-cube
coefficient `c` and size `ρ`. -/
def gapCoef (A : ℝ) (q : ℕ) (V c ρ : ℝ) : ℝ := lipRaw A c V c (c⁻¹ / 2) q * c * (2 * ρ * √c)

lemma gapCoef_nonneg {A V c ρ : ℝ} (q : ℕ) (hA : 0 ≤ A) (hV : 0 ≤ V) (hc : 0 < c) (hρ : 0 ≤ ρ) :
    0 ≤ gapCoef A q V c ρ := by
  have := lipRaw_nonneg hA hV hc.le hc.le (by positivity : 0 < c⁻¹ / 2) q
  unfold gapCoef
  positivity

/-- A test at a sample with a step record has a leverage gap at most the energy bound times the record's constants. -/
theorem gap_of_test (h : Admissible U K) (hk : k < K) (ht : Link U k t) {y : Sample U K R k} {B ε ρ : ℝ} {c : ℕ}
    (hB : 0 < B) (hsz : size U K y.i.val ≤ ρ) (hρ : 1 ≤ ρ) (hr : StepRecord B c ε ρ t y)
    (hdg : pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y t = 0)
    (hdf : U.Opp t k → pivot U y.i.val t = 0 → empiricalD y t = 0) (hε : B * ρ ^ c * ε ≤ 1 / (2 * ρ))
    (hς : 2 * ρ * √(B * ρ ^ c) / √(width y.i (U.skeleton.outputClass k)) ≤ 1 / 2)
    {g : Row (k+1) → ℝ} {A : ℝ} (hA : 0 ≤ A) (hg : Test U (U.skeleton.outputClass k) A q g) {d : ℕ} {V : ℝ}
    (hd : 1 ≤ d) (hV : 0 ≤ V) (hv : ∀ u, |feature U k t (thetaHat y) u| ≤ V * (1 + ‖u‖)^d) {D : ℝ}
    (hD : emp y (U.skeleton.outputClass k) (energy U (U.skeleton.outputClass k) (d * (q + 1))) ≤ D) :
    |predict y t g - common y t g| ≤
      gapCoef A q V (B * ρ ^ c) ρ * D / √(width y.i (U.skeleton.outputClass k)) := by
  have hρ0 : 0 < ρ := zero_lt_one.trans_le hρ
  have hBρ : 0 < B * ρ ^ c := by positivity
  have hl : 0 < (B * ρ ^ c)⁻¹ / 2 := by positivity
  have hD0 : 0 ≤ D := (emp_energy_nonneg y _ _).trans hD
  have hRHS : 0 ≤ gapCoef A q V (B * ρ ^ c) ρ * D / √(width y.i (U.skeleton.outputClass k)) :=
    div_nonneg (mul_nonneg (gapCoef_nonneg q hA hV hBρ hρ0.le) hD0) (sqrt_nonneg _)
  rcases (h.pivot_nonneg hk y.i.val).lt_or_eq with hP | hP
  · refine (leverage_gap ht hA hg hd hV hv hr.slope_ctl hl ?_ hr.scale_ctl hς
      (fun j => StepRecord.proj_le h hk ht hsz hρ hr hdf hε j) hD).trans_eq ?_
    · have := hr.scale_inv (hr.pos.mpr hP)
      linarith
    · unfold gapCoef
      ring
  · have hs := hdg hP.symm
    have hf : Reads U (U.skeleton.outputClass k) (smoothed U t (thetaHat y) (slopeHat y t) (scaleHat y) g) :=
      hg.reads.kernel (fun u v huv => congrArg (slopeHat y t * ·) (ht.read _ u v huv)) _
    rw [predict_eq_common_dead hf hs.1 hs.2, sub_self, abs_zero]
    exact hRHS

/-- A chain at a sample with a step record has a leverage gap at most the energy bound times the record's constants. -/
theorem gap_of_record (h : Admissible U K) (hk : k < K) (ht : Link U k t) {y : Sample U K R k} {B ε ρ : ℝ} {c : ℕ}
    (hB : 0 < B) (hsz : size U K y.i.val ≤ ρ) (hρ : 1 ≤ ρ) (hr : StepRecord B c ε ρ t y)
    (hdg : pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y t = 0)
    (hdf : U.Opp t k → pivot U y.i.val t = 0 → empiricalD y t = 0) (hε : B * ρ ^ c * ε ≤ 1 / (2 * ρ))
    (hς : 2 * ρ * √(B * ρ ^ c) / √(width y.i (U.skeleton.outputClass k)) ≤ 1 / 2)
    {G : Row (k+1) → Jet p} {A : ℝ} (hG : PFam A q G) {z : Param p} (hz : inside z)
    (hrd : Reads U (U.skeleton.outputClass k) fun u => G u (base p) z) {d : ℕ} {V : ℝ} (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, |feature U k t (thetaHat y) u| ≤ V * (1 + ‖u‖)^d) {D : ℝ}
    (hD : emp y (U.skeleton.outputClass k) (energy U (U.skeleton.outputClass k) (d * (q + 1))) ≤ D) :
    |predict y t (fun u => G u (base p) z) - common y t (fun u => G u (base p) z)| ≤
      gapCoef A q V (B * ρ ^ c) ρ * D / √(width y.i (U.skeleton.outputClass k)) :=
  gap_of_test h hk ht hB hsz hρ hr hdg hdf hε hς hG.nonneg
    ⟨hrd, (hG.at (base p) hz).1, (hG.at (base p) hz).2⟩ hd hV hv hD

variable {E : FitData U p} {ch : Chains E K R}

/-- The leverage gap field of `ChkSetup`: on seeds with the dead steps, a step record and the energy bound `Dg`, the gap
of every chain reading the class of a step is at most the bound of `gap_of_record` at `Dg`. -/
theorem gap_of_energy (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) {i : Region U K R}
    {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (hB : ∀ j, 0 < E.B j)
    (hsz : size U K i.val ≤ E.ρ i.val) (hρ : 1 ≤ E.ρ i.val) {ε : ℝ}
    (hε : ∀ j < K, E.coef i.val j * ε ≤ 1 / (2 * E.ρ i.val))
    (hς : ∀ j < K, 2 * E.ρ i.val * √(E.coef i.val j) / √(width i (U.skeleton.outputClass j)) ≤ 1 / 2)
    (Dg : ℕ → TestIdx L → ℕ → ℝ) {m : ℕ} (hm : m < K + 1) (a : TestIdx L) {n' : ℕ} (hn' : n' < m)
    (hcl : testClass U E.cls m a = U.skeleton.outputClass n')
    {e : StageSeed i n'}
    (hD : emp (⟨i, e⟩ : Sample U K R n') (U.skeleton.outputClass n')
      (energy U (U.skeleton.outputClass n') (d n' * ((ch.pkg m hm).r a (n'+1) + 1))) ≤ Dg m a n')
    (hdd : Dead E.tt (⟨i, e⟩ : Sample U K R n'))
    (hr : StepRecord (E.B n') (E.c n') ε (E.ρ i.val) (E.tt n') (⟨i, e⟩ : Sample U K R n'))
    (hv : ∀ u, |feature U n' (E.tt n') (thetaHat (⟨i, e⟩ : Sample U K R n')) u| ≤ V n' * (1 + ‖u‖)^(d n'))
    {z : Param p} (hz : inside z) :
    |predict (⟨i, e⟩ : Sample U K R n') (E.tt n') (fun u => (ch.pkg m hm).G a i.val (n'+1) u (base p) z) -
      common (⟨i, e⟩ : Sample U K R n') (E.tt n') (fun u => (ch.pkg m hm).G a i.val (n'+1) u (base p) z)| ≤
      gapCoef ((ch.pkg m hm).gcoef a (E.ρ i.val)) ((ch.pkg m hm).r a (n'+1)) (V n')
        (E.coef i.val n') (E.ρ i.val) * Dg m a n' / √(width i (U.skeleton.outputClass n')) := by
  have hn'K : n' < K := hn'.trans_le (Nat.lt_succ_iff.mp hm)
  have hrd : Reads U (U.skeleton.outputClass n') fun u => (ch.pkg m hm).G a i.val (n'+1) u (base p) z := by
    have := (ch.pkg m hm).reads a i.val (n'+1) hn' (base p) z hz
    rwa [hcl] at this
  exact gap_of_record (y := (⟨i, e⟩ : Sample U K R n')) (G := (ch.pkg m hm).G a i.val (n'+1)) h hn'K (htt n' hn'K)
    (hB n') hsz hρ hr hdd.1 hdd.2 (hε n' hn'K) (hς n' hn'K)
    ((ch.pkg m hm).fam a i.val (n'+1) hn') hz hrd (hd n') (hV n') hv hD

end TensorEngine.DyckTracking
