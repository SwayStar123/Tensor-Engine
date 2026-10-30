/- Measurability and positive-measure events of the limit row map of the relu NormAdam program (for the pivot
   argument of `ReluPiv.lean` and the no-atom arguments of `ReluNull.lean`).

   The hypotheses `ReluHyp` (act = relu, act' = 1[· > 0], regular, Lipschitz limit outer functions) make the ideal
   program one with well-formed piecewise nonlinearities (`PairHyp.prog`, act' = step(var 0), no atom condition):
   * `meas_*`: the row functions h1_s, the gain g_s, the gradient rows dA_s, δx1_s s(μ_s) act(h1_s) and h2_s of the
     stage-a limit row are measurable;
   * `pos_h1_R`: P(h1_s > R) > 0 for every R, when the transposed uses before s have nonzero pivots (Fubini along
     the coordinate of the transposed use: Adam's update is bounded). -/
import TensorEngine.Proofs.NormAdam.Pivots
import TensorEngine.Proofs.Programs.NonSmooth.StagePW
import TensorEngine.Proofs.Programs.NonSmooth.TrainPiv

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX GenX.NonSmooth

/-- The hypotheses of the kink-free ideal relu program: regular configuration with act = relu, act' = 1[· > 0] and
    Lipschitz limit outer functions. -/
structure ReluHyp (c : Cfg) (Fs Gs : OuterFns) : Prop where
  hc : RegA c
  act : c.act = Ops.relu
  dact : c.dact = heav
  hF : AdamMlp.OuterPL Fs
  hG : AdamMlp.OuterPL Gs

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H0 : ReluHyp c Fs Gs)

include H0

/-- relu' = 1[· > 0] is the expression step(var 0). -/
lemma ReluHyp.hde (x : ℝ) : (PExpr.step (.var 0) : PExpr 1).eval ![x] = c.dact x := by
  rw [H0.dact]
  rfl

/-- The Lipschitz pair with act' = step(var 0). -/
lemma ReluHyp.pair : PairHyp c (.step (.var 0)) Fs Gs := ⟨H0.hc, trivial, H0.hde, H0.hF, H0.hG⟩

/-! ### Measurability of the stage-a rows -/

section Meas

/-- A row functional piecewise at the zero measure is measurable along the stage-a row. -/
lemma meas_row {a : ℕ} {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}
    (hq : PW (0 : Measure Unit) (fun _ => 0) fun v : Fin (a + a) → ℝ => q (rowV v) (zV c Fs Gs v)) :
    Measurable fun ξ : Fin a → ℝ => q (pRow c T Fs Gs a ξ)
      (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) :=
  NonSmooth.meas_row (mat := aMat T) (tr := aTr) (σ := fun _ => 1) (K := K T) H0.pair.prog
    (Ev := fun u m => idealZ c Fs Gs u m) hq

lemma pw0_h1 (a s : ℕ) :
    PW (0 : Measure Unit) (fun _ => 0) fun v : Fin (a + a) → ℝ => h1 c (rowV v) (zV c Fs Gs v) s :=
  pw_h1 (e := .step (.var 0)) H0.hc trivial H0.hde AdamMlp.pw_rowV (E := 5 * s) (fun e _ => H0.pair.pw0Z e) le_rfl
    fun r _ => (kinksBelow_zero (c := c) (5 * r + 7) r).1 le_rfl

lemma pw0_gm (a s : ℕ) :
    PW (0 : Measure Unit) (fun _ => 0) fun v : Fin (a + a) → ℝ => gm c (rowV v) (zV c Fs Gs v) s :=
  pw_gm (e := .step (.var 0)) H0.hc trivial H0.hde AdamMlp.pw_rowV (E := 5 * s) (fun e _ => H0.pair.pw0Z e) le_rfl
    fun r _ => (kinksBelow_zero (c := c) (5 * r + 7) r).1 le_rfl

lemma pw0_dA (a s : ℕ) :
    PW (0 : Measure Unit) (fun _ => 0) fun v : Fin (a + a) → ℝ => dA c (rowV v) (zV c Fs Gs v) s :=
  pw_dA (e := .step (.var 0)) H0.hc trivial H0.hde AdamMlp.pw_rowV (E := 5 * s + 5) (fun e _ => H0.pair.pw0Z e)
    (by omega) fun r _ => (kinksBelow_zero (c := c) (5 * r + 7) r).1 le_rfl

/-- δx1_s s(μ_s) h1_s, the gain gradient's entry where h1_s > 0. -/
lemma pw0_gGs (a s : ℕ) : PW (0 : Measure Unit) (fun _ => 0) fun v : Fin (a + a) → ℝ =>
    dx c (rowV v) (zV c Fs Gs v) s * sc c (zV c Fs Gs v) s * h1 c (rowV v) (zV c Fs Gs v) s :=
  ((pw_dx AdamMlp.pw_rowV (E := 5 * s + 4) (fun e _ => H0.pair.pw0Z e) (by omega)).mul
    (pw_sc H0.hc (E := 5 * s + 1) (fun e _ => H0.pair.pw0Z e) (by omega))).mul (pw0_h1 H0 a s)

lemma pw0_h2 (a s : ℕ) :
    PW (0 : Measure Unit) (fun _ => 0) fun v : Fin (a + a) → ℝ => h2 c (rowV v) (zV c Fs Gs v) s :=
  pw_h2 AdamMlp.pw_rowV (E := 5 * s + 2) (fun e _ => H0.pair.pw0Z e) (by omega)

lemma meas_h1 (a s : ℕ) : Measurable fun ξ : Fin a → ℝ => h1 c (pRow c T Fs Gs a ξ)
    (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s :=
  meas_row H0 (q := fun u z => h1 c u z s) (pw0_h1 H0 a s)

lemma meas_gm (a s : ℕ) : Measurable fun ξ : Fin a → ℝ => gm c (pRow c T Fs Gs a ξ)
    (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s :=
  meas_row H0 (q := fun u z => gm c u z s) (pw0_gm H0 a s)

lemma meas_dA (a s : ℕ) : Measurable fun ξ : Fin a → ℝ => dA c (pRow c T Fs Gs a ξ)
    (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s :=
  meas_row H0 (q := fun u z => dA c u z s) (pw0_dA H0 a s)

lemma meas_gGs (a s : ℕ) : Measurable fun ξ : Fin a → ℝ =>
    dx c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s
      * sc c (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s
      * h1 c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s :=
  meas_row H0 (q := fun u z => dx c u z s * sc c z s * h1 c u z s) (pw0_gGs H0 a s)

lemma meas_res (u : ℕ) : Measurable (resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs)
    (K T) u) :=
  NonSmooth.meas_res H0.pair.prog u

end Meas

/-! ### Positive-measure events -/

section Pos

omit H0 in
/-- h1_s of a stage-a row does not move when a coordinate j ≥ muI s of the driving row moves. -/
lemma h1_update {a : ℕ} (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) (s : ℕ) (hj : muI s ≤ (j : ℕ)) :
    h1 c (pRow c T Fs Gs a (Function.update ξ j x))
        (idealZ c Fs Gs (pRow c T Fs Gs a (Function.update ξ j x)) (pMom c T Fs Gs a)) s
      = h1 c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s :=
  h1_congr _ _ _ _ s (fun i hi => piv_row_update_lt ξ j x (hi.trans_le hj))
    (fun e he => idealZ_congr Fs Gs _ _ _ _ e
      (fun b hb => piv_row_update_lt ξ j x (by unfold muI at hj; omega)) (fun _ _ => rfl))

omit H0 in
/-- The gain g_s of a stage-a row does not move when a coordinate j ≥ muI s of the driving row moves. -/
lemma gm_update {a : ℕ} (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) (s : ℕ) (hj : muI s ≤ (j : ℕ)) :
    gm c (pRow c T Fs Gs a (Function.update ξ j x))
        (idealZ c Fs Gs (pRow c T Fs Gs a (Function.update ξ j x)) (pMom c T Fs Gs a)) s
      = gm c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s :=
  gm_congr _ _ _ _ s (fun i hi => piv_row_update_lt ξ j x (hi.trans_le hj))
    (fun e he => idealZ_congr Fs Gs _ _ _ _ e
      (fun b hb => piv_row_update_lt ξ j x (by unfold muI at hj; omega)) (fun _ _ => rfl))

omit H0 in
lemma vol_univ_ne : (volume : Measure ℝ) Set.univ ≠ 0 := by simp

/-- P(h1_s > R) > 0 at any stage that reads the needed coordinates, when the transposed uses before s have
    nonzero pivots. -/
lemma pos_h1_R {a : ℕ} (ha : 0 < a) : ∀ s, (∀ s' < s, bI s' < a ∧ Piv c T Fs Gs (bI s')) → ∀ R : ℝ,
    stdPi a {ξ | R < h1 c (pRow c T Fs Gs a ξ)
      (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s} ≠ 0 := by
  intro s
  induction s with
  | zero =>
      intro _ R
      set j : Fin a := ⟨0, ha⟩
      refine stdPi_pos_of_sections j (measurableSet_lt (measurable_const (a := R)) (meas_h1 H0 a 0)) MeasurableSet.univ
        (fun _ _ => by simp) (by simp) fun ξ _ => ?_
      have e : {x : ℝ | Function.update ξ j x ∈ {ξ | R < h1 c (pRow c T Fs Gs a ξ)
          (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) 0}} = {x : ℝ | 0 < 1 * x + (-R)} := by
        ext x
        simp only [Set.mem_ofPred_eq, h1_zero]
        rw [piv_row_first c T Fs Gs (k := 0) (by norm_num) ha]
        have hx0 : (Function.update ξ j x) ⟨0, ha⟩ = x := by simp [j]
        rw [hx0]
        constructor <;> intro hx <;> linarith
      rw [e]
      exact volume_affine_pos_ne one_ne_zero
  | succ s ih =>
      intro hp R
      obtain ⟨hja, hpiv⟩ := hp s (Nat.lt_succ_self s)
      obtain ⟨Bd, hBd0, hBd⟩ := AdamMlp.adS_bound H0.hc.β₂pos H0.hc.β₂lt H0.hc.εAdam (c := c.adam) (s + 1)
      set j : Fin a := ⟨bI s, hja⟩
      have hA := ih (fun s' hs' => hp s' (Nat.lt_succ_of_lt hs')) (R + |c.η| * Bd)
      refine stdPi_pos_of_sections j (measurableSet_lt (measurable_const (a := R)) (meas_h1 H0 a (s + 1)))
        (measurableSet_lt (measurable_const (a := R + |c.η| * Bd)) (meas_h1 H0 a s)) (fun ξ x => ?_) hA
        fun ξ hξ => ?_
      · simp only [Set.mem_ofPred_eq]
        rw [h1_update ξ j x s (by show muI s ≤ bI s; unfold muI bI; omega)]
      · replace hξ : R + |c.η| * Bd < h1 c (pRow c T Fs Gs a ξ)
            (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s := hξ
        have hall : {x : ℝ | Function.update ξ j x ∈ {ξ | R < h1 c (pRow c T Fs Gs a ξ)
            (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) (s + 1)}} = Set.univ := by
          refine Set.eq_univ_of_forall fun x => ?_
          simp only [Set.mem_ofPred_eq]
          rw [piv_h1_succ (c := c) (Fs := Fs) (Gs := Gs) (pRow c T Fs Gs a ξ) _ (pMom c T Fs Gs a) s
            (fun i hi => (piv_row_update_lt ξ j x hi).symm)]
          have key : ∀ g : Fin (s + 1) → ℝ, R < h1 c (pRow c T Fs Gs a ξ)
              (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s - c.η * AdamMlp.adS c.adam g := fun g => by
            have := (abs_le.1 ((abs_mul _ _).trans_le (mul_le_mul_of_nonneg_left (hBd g) (abs_nonneg c.η)))).2
            linarith
          exact key _
        rw [hall]
        exact vol_univ_ne

end Pos

end TensorEngine.Programs.NormAdamExec
