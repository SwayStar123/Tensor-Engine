/- The no-atom hypothesis `NullTop` for the relu NormAdam program: the limit pre-activations h1*_s (s < T) and h2*_t
   (t ≤ T) have no atom at the kink 0 of act' = relu'.

   * `null_h2`: h2*_t is affine in the Gaussian coordinate ξ_(fI t) with slope the (nonzero) pivot of the forward use;
   * `null_gm`: the trained gain g*_s has no atom at 0 (needed because the slope of h1 along a coordinate is
     g_s s(μ_s) L): g_0 = γ ≠ 0, a frozen gain stays γ, and a trained gain is a gated Adam history
     (`AdamMlp.traj`, gate h1_k > 0, entries δx1_k s(μ_k) h1_k) whose last-active-step level function is null along
     the coordinate ξ_(bI k) (`AdamMlp.frz_null` with the gain's learning rate);
   * `null_h1`: the same trajectory argument for h1 (gate h1_k > 0, entries dA_k) on {g_k ≠ 0}, with
     `null_gm` for {g_k = 0}. -/
import TensorEngine.Proofs.NormAdam.ReluPiv
import TensorEngine.Proofs.Programs.Adam.Traj

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX GenX.NonSmooth AdamMlp

/-- **The no-atom hypothesis of the relu NormAdam program**: the limit h1*_r (r < T, read by h1_(r+1)) and h2*_t
    (t ≤ T, read by δh2_t) of the program p have no atom at 0. A sufficient device for the limit
    (`kinkFree_step_iff`), not known to be necessary. -/
def NullTop (p : Cfg) (T : ℕ) : Prop :=
  (∀ r < T, stdPi (K T) {ξ | h1 p (uStar p T (Fstar p T) (Gstar p T) ξ) (zStar p T (Fstar p T) (Gstar p T) ξ) r = 0} = 0) ∧
    ∀ t ≤ T, stdPi (K T) {ξ | h2 p (uStar p T (Fstar p T) (Gstar p T) ξ) (zStar p T (Fstar p T) (Gstar p T) ξ) t = 0} = 0

/-! ### The top-stage row is the stage-K T row -/

section Top

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns}

lemma mStar_eq_pMom : mStar c T Fs Gs = pMom c T Fs Gs (K T) := by
  funext b
  unfold mStar pMom eg
  by_cases hb : b < K T
  · rw [dite_eq_left hb]
    rfl
  · rw [dite_eq_right hb]
    unfold GenX.pg
    rw [dite_eq_right hb]

lemma zStar_eq_top (ξ : Fin (K T) → ℝ) :
    zStar c T Fs Gs ξ = idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T)) := by
  unfold zStar
  rw [mStar_eq_pMom]
  rfl

lemma uStar_eq_top (ξ : Fin (K T) → ℝ) : uStar c T Fs Gs ξ = pRow c T Fs Gs (K T) ξ := rfl

end Top

/-! ### h2 -/

section H2

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H0 : ReluHyp c Fs Gs)

include H0

/-- **No atom at 0 for h2*_t** (t ≤ T), from the nonzero pivot of the forward use at step t. -/
theorem null_h2 {t : ℕ} (ht : t ≤ T) (hp : Piv c T Fs Gs (fI t)) :
    stdPi (K T) {ξ | h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t = 0} = 0 := by
  have hjlt : fI t < K T := fI_lt_K ht
  set j : Fin (K T) := ⟨fI t, hjlt⟩ with hjdef
  have hL : GenX.pg (pTh c T Fs Gs (K T)) 0 (fI t) (fI t) ≠ 0 := piv_slope' H0 hjlt hp
  have e : {ξ : Fin (K T) → ℝ | h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t = 0}
      = {ξ | (fun ξ : Fin (K T) → ℝ => h2 c (pRow c T Fs Gs (K T) ξ)
          (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) t) ξ = 0} := by
    ext ξ
    simp only [Set.mem_ofPred_eq, zStar_eq_top, uStar_eq_top]
  rw [e]
  refine stdPi_zero_null_of_affine j
    (meas_row H0 (a := K T) (q := fun u z => h2 c u z t) (pw0_h2 H0 (K T) t))
    fun ξ => ⟨GenX.pg (pTh c T Fs Gs (K T)) 0 (fI t) (fI t),
      h2 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) t
        - GenX.pg (pTh c T Fs Gs (K T)) 0 (fI t) (fI t) * ξ j, hL, fun x => ?_⟩
  have hsh := piv_shift_fI (c := c) (Fs := Fs) (Gs := Gs) (pRow c T Fs Gs (K T) ξ)
    (pRow c T Fs Gs (K T) (Function.update ξ j x)) (pMom c T Fs Gs (K T)) t
    (GenX.pg (pTh c T Fs Gs (K T)) 0 (fI t) (fI t) * (x - ξ j))
    (fun i hi => (piv_row_update_lt ξ j x hi).symm) (piv_row_update_self ξ j x)
  rw [hsh.1]
  ring

end H2


/-! ### The stage-K T rows of the driving row -/

section Row

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

/-- h1_s of the stage-K T driving row ξ. -/
def kap (s : ℕ) (ξ : Fin (K T) → ℝ) : ℝ :=
  h1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) s

/-- The gain g_s of the driving row. -/
def gmk (s : ℕ) (ξ : Fin (K T) → ℝ) : ℝ :=
  gm c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) s

/-- The backprop signal dA_s of the driving row (the entry of h1's gradient history, before the gate). -/
def dkA (s : ℕ) (ξ : Fin (K T) → ℝ) : ℝ :=
  dA c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) s

/-- The entry δx1_s s(μ_s) h1_s of the gain's gradient history (before the gate). -/
def dkG (s : ℕ) (ξ : Fin (K T) → ℝ) : ℝ :=
  dx c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) s
    * sc c (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) s * kap c T Fs Gs s ξ

/-- The gain's Adam configuration: learning rate ηG, the shared β's and ε. -/
def gainCfg (c : Cfg) : AdamMlp.Cfg := { c.adam with η := c.ηG }

variable {c T Fs Gs}

lemma regA_gainCfg (hc : RegA c) : AdamMlp.RegA (gainCfg c) :=
  ⟨hc.act, hc.dl, hc.β₂pos, hc.β₂lt, hc.εAdam⟩

lemma relu_eq_mul_heav (x : ℝ) : Ops.relu x = x * heav x := by
  unfold heav
  split_ifs with h
  · rw [Ops.relu_real, max_eq_left h.le, mul_one]
  · rw [Ops.relu_real, max_eq_right (not_lt.1 h), mul_zero]

variable (H0 : ReluHyp c Fs Gs)

include H0

lemma kap_rec (ξ : Fin (K T) → ℝ) (s : ℕ) :
    kap c T Fs Gs (s + 1) ξ = kap c T Fs Gs s ξ
      - c.η * AdamMlp.adS c.adam (fun i : Fin (s + 1) =>
        gEnt (fun r => kap c T Fs Gs r ξ) (fun r => dkA c T Fs Gs r ξ) i) := by
  have : (fun i : Fin (s + 1) => gEnt (fun r => kap c T Fs Gs r ξ) (fun r => dkA c T Fs Gs r ξ) i)
      = fun i : Fin (s + 1) => c.dact (h1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ)
        (pMom c T Fs Gs (K T))) i) * dA c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ)
        (pMom c T Fs Gs (K T))) i :=
    funext fun i => by simp only [gEnt, dkA, kap, H0.dact, mul_comm]
  rw [this]
  exact h1_succ c _ _ s

lemma gmk_rec (ξ : Fin (K T) → ℝ) (s : ℕ) :
    gmk c T Fs Gs (s + 1) ξ = gmk c T Fs Gs s ξ
      - c.ηG * AdamMlp.adS c.adam (fun i : Fin (s + 1) =>
        gEnt (fun r => kap c T Fs Gs r ξ) (fun r => dkG c T Fs Gs r ξ) i) := by
  have : (fun i : Fin (s + 1) => gEnt (fun r => kap c T Fs Gs r ξ) (fun r => dkG c T Fs Gs r ξ) i)
      = fun i : Fin (s + 1) => gG c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ)
        (pMom c T Fs Gs (K T))) i :=
    funext fun i => by
      simp only [gEnt, dkG, kap, gG, aa, H0.act, relu_eq_mul_heav]
      ring
  rw [this]
  exact gm_succ c _ _ s

/-! #### What moves with the coordinate j = bI r -/

section Update

variable {r : ℕ} (ξ : Fin (K T) → ℝ) (j : Fin (K T)) (x : ℝ) (hj : (j : ℕ) = bI r)

include hj

omit H0 in
lemma kap_upd {i : ℕ} (hi : i ≤ r) : kap c T Fs Gs i (Function.update ξ j x) = kap c T Fs Gs i ξ :=
  h1_update ξ j x i (by rw [hj]; unfold muI bI; omega)

omit H0 in
lemma gmk_upd {i : ℕ} (hi : i ≤ r) : gmk c T Fs Gs i (Function.update ξ j x) = gmk c T Fs Gs i ξ :=
  gm_update ξ j x i (by rw [hj]; unfold muI bI; omega)

omit H0 in
lemma z_upd {e : ℕ} (he : e + 2 ≤ bI r) :
    idealZ c Fs Gs (pRow c T Fs Gs (K T) (Function.update ξ j x)) (pMom c T Fs Gs (K T)) e
      = idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T)) e :=
  idealZ_congr Fs Gs _ _ _ _ e (fun b hb => piv_row_update_lt ξ j x (by rw [hj]; omega)) (fun _ _ => rfl)

omit H0 in
lemma dkA_upd_lt {i : ℕ} (hi : i < r) : dkA c T Fs Gs i (Function.update ξ j x) = dkA c T Fs Gs i ξ :=
  dA_congr _ _ _ _ i (fun b hb => piv_row_update_lt ξ j x (by rw [hj]; unfold tauI bI at *; omega))
    fun e he => z_upd ξ j x hj (by unfold bI; omega)

omit H0 in
lemma dkG_upd_lt {i : ℕ} (hi : i < r) : dkG c T Fs Gs i (Function.update ξ j x) = dkG c T Fs Gs i ξ := by
  unfold dkG
  rw [dx_congr _ _ _ _ i (fun b hb => piv_row_update_lt ξ j x (by rw [hj]; unfold tauI bI at *; omega))
    (fun e he => z_upd ξ j x hj (by unfold bI; omega)), sc_ideal, sc_ideal, kap_upd ξ j x hj hi.le]

omit H0 in
/-- dA_r is affine in the coordinate of the transposed use at step r, with slope g_r s(μ_r) L. -/
lemma dkA_upd_self :
    dkA c T Fs Gs r (Function.update ξ j x) = dkA c T Fs Gs r ξ
      + gmk c T Fs Gs r ξ * c.scale (pMom c T Fs Gs (K T) (muI r)) * GenX.pg (pTh c T Fs Gs (K T)) 0 j j * (x - ξ j) := by
  have hself := piv_row_update_self (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ j x
  rw [hj] at hself
  unfold dkA dA dx aa
  have h3 := z_upd (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ j x hj (e := 5 * r + 3) (by unfold bI; omega)
  have h4 : idealZ c Fs Gs (pRow c T Fs Gs (K T) (Function.update ξ j x)) (pMom c T Fs Gs (K T)) (5 * r + 4)
      = idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T)) (5 * r + 4) := by
    rw [idealZ_tau, idealZ_tau]
  have hg := gmk_upd (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ j x hj (i := r) le_rfl
  have hk := kap_upd (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ j x hj (i := r) le_rfl
  unfold gmk at hg
  unfold kap at hk
  rw [hg, hk, h3, h4, hself, sc_ideal, sc_ideal, hj]
  unfold gmk
  ring

omit H0 in
/-- The gain's gradient entry at step r is affine in the same coordinate, with slope s(μ_r) h1_r L. -/
lemma dkG_upd_self :
    dkG c T Fs Gs r (Function.update ξ j x) = dkG c T Fs Gs r ξ
      + c.scale (pMom c T Fs Gs (K T) (muI r)) * kap c T Fs Gs r ξ * GenX.pg (pTh c T Fs Gs (K T)) 0 j j * (x - ξ j) := by
  have hself := piv_row_update_self (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ j x
  rw [hj] at hself
  have h3 := z_upd (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ j x hj (e := 5 * r + 3) (by unfold bI; omega)
  have hk := kap_upd (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ j x hj (i := r) le_rfl
  unfold dkG dx
  rw [hk, h3, hself, sc_ideal, sc_ideal, hj]
  ring

end Update

/-! #### Measurability -/

section Meas

omit H0

lemma meas_heav {Ω : Type*} [MeasurableSpace Ω] {f : Ω → ℝ} (hf : Measurable f) :
    Measurable fun ξ => heav (f ξ) := by
  unfold heav
  exact Measurable.ite (measurableSet_lt measurable_const hf) measurable_const measurable_const

lemma meas_adS_of {Ω : Type*} [MeasurableSpace Ω] (c' : AdamMlp.Cfg) {t : ℕ} {H : Ω → Fin t → ℝ}
    (hH : ∀ i, Measurable fun ξ => H ξ i) : Measurable fun ξ => AdamMlp.adS c' (H ξ) := by
  unfold AdamMlp.adS Training.adamUpd ema
  have h1 : Measurable fun ξ => ∑ r : Fin t, (1 - c'.β₁) * c'.β₁ ^ (t - 1 - (r : ℕ)) * H ξ r :=
    Finset.measurable_sum _ fun r _ => measurable_const.mul (hH r)
  have h2 : Measurable fun ξ => ∑ r : Fin t, (1 - c'.β₂) * c'.β₂ ^ (t - 1 - (r : ℕ)) * (H ξ r * H ξ r) :=
    Finset.measurable_sum _ fun r _ => measurable_const.mul ((hH r).mul (hH r))
  exact (h1.div_const _).div ((h2.div_const _).sqrt.add_const _)

/-- The level function y_r − η' frzSum(adS; entries d_i gated by kp_i > 0; r, s; d_r) is measurable. -/
lemma meas_level {Ω : Type*} [MeasurableSpace Ω] (c' : AdamMlp.Cfg) {y d kp : ℕ → Ω → ℝ}
    (hy : ∀ i, Measurable (y i)) (hd : ∀ i, Measurable (d i)) (hk : ∀ i, Measurable (kp i)) (r s : ℕ) :
    Measurable fun ξ => y r ξ - c'.η * frzSum (AdamMlp.adS c') (gEnt (fun i => kp i ξ) (fun i => d i ξ)) r s (d r ξ) := by
  have hg : ∀ i, Measurable fun ξ => gEnt (fun i => kp i ξ) (fun i => d i ξ) i :=
    fun i => (hd i).mul (meas_heav (hk i))
  have hsum : Measurable fun ξ => ∑ k ∈ Icc r s, AdamMlp.adS c'
      (frz (gEnt (fun i => kp i ξ) (fun i => d i ξ)) r (d r ξ) k) :=
    Finset.measurable_sum _ fun k _ => meas_adS_of c' fun i => by
      unfold frz
      split_ifs
      · exact hg i
      · exact hd r
      · exact measurable_const
  exact (hy r).sub (measurable_const.mul hsum)

include H0

lemma meas_kap (s : ℕ) : Measurable (kap c T Fs Gs s) := meas_h1 H0 (K T) s

lemma meas_gmk (s : ℕ) : Measurable (gmk c T Fs Gs s) := meas_gm H0 (K T) s

lemma meas_dkA (s : ℕ) : Measurable (dkA c T Fs Gs s) := meas_dA H0 (K T) s

lemma meas_dkG (s : ℕ) : Measurable (dkG c T Fs Gs s) := meas_gGs H0 (K T) s

end Meas

/-! #### The level sets of the last-active-step displacement are null -/

section Level

omit H0

/-- **A level set of the frozen-history displacement is null** along the coordinate j of the transposed use at the
    last active step r: there the gate kp_r and the earlier entries are constant and d_r is affine with slope M ≠ 0
    (`AdamMlp.frz_null`). -/
lemma null_level (c' : AdamMlp.Cfg) (hc' : AdamMlp.RegA c') (hβ0 : 0 ≤ c'.β₁) (hβ1 : c'.β₁ < 1) (hη : c'.η ≠ 0)
    {y d kp : ℕ → (Fin (K T) → ℝ) → ℝ} {M : (Fin (K T) → ℝ) → ℝ} {r s : ℕ} (hrs : r ≤ s) (j : Fin (K T))
    (hy : ∀ i, Measurable (y i)) (hd : ∀ i, Measurable (d i)) (hk : ∀ i, Measurable (kp i)) (hM : Measurable M)
    (hkp : ∀ i ≤ r, ∀ ξ x, kp i (Function.update ξ j x) = kp i ξ)
    (hyj : ∀ ξ x, y r (Function.update ξ j x) = y r ξ)
    (hdl : ∀ i < r, ∀ ξ x, d i (Function.update ξ j x) = d i ξ) (hMj : ∀ ξ x, M (Function.update ξ j x) = M ξ)
    (hds : ∀ ξ x, d r (Function.update ξ j x) = d r ξ + M ξ * (x - ξ j)) :
    stdPi (K T) {ξ | 0 < kp r ξ ∧ M ξ ≠ 0 ∧ y r ξ - c'.η * frzSum (AdamMlp.adS c')
      (gEnt (fun i => kp i ξ) (fun i => d i ξ)) r s (d r ξ) = 0} = 0 := by
  have hmeas : MeasurableSet {ξ | 0 < kp r ξ ∧ M ξ ≠ 0 ∧ y r ξ - c'.η * frzSum (AdamMlp.adS c')
      (gEnt (fun i => kp i ξ) (fun i => d i ξ)) r s (d r ξ) = 0} :=
    (measurableSet_lt measurable_const (hk r)).inter (((hM (measurableSet_singleton 0)).compl).inter
      (meas_level c' hy hd hk r s (measurableSet_singleton 0)))
  refine stdPi_null_of_sections j hmeas fun ξ => ?_
  by_cases hp : 0 < kp r ξ ∧ M ξ ≠ 0
  · refine measure_mono_null (fun x hx => ?_) (frz_null hc' hβ0 hβ1 hη
      (gEnt (fun i => kp i ξ) (fun i => d i ξ)) hrs (y r ξ) (d r ξ - M ξ * ξ j) (M ξ) hp.2)
    have h2 : y r (Function.update ξ j x) - c'.η * frzSum (AdamMlp.adS c')
        (gEnt (fun i => kp i (Function.update ξ j x)) (fun i => d i (Function.update ξ j x))) r s
        (d r (Function.update ξ j x)) = 0 := hx.2.2
    rw [hyj, hds, frzSum_congr (AdamMlp.adS c') (g' := gEnt (fun i => kp i ξ) (fun i => d i ξ))
      (fun i hi => by simp only [gEnt]; rw [hkp i hi.le, hdl i hi])] at h2
    show y r ξ - c'.η * frzSum (AdamMlp.adS c') (gEnt (fun i => kp i ξ) (fun i => d i ξ)) r s
      ((d r ξ - M ξ * ξ j) + M ξ * x) = 0
    rw [show (d r ξ - M ξ * ξ j) + M ξ * x = d r ξ + M ξ * (x - ξ j) by ring]
    exact h2
  · have : {x : ℝ | Function.update ξ j x ∈ {ξ | 0 < kp r ξ ∧ M ξ ≠ 0 ∧ y r ξ - c'.η * frzSum (AdamMlp.adS c')
        (gEnt (fun i => kp i ξ) (fun i => d i ξ)) r s (d r ξ) = 0}} = ∅ := by
      ext x
      simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
      intro hx
      apply hp
      rw [hkp r le_rfl, hMj] at hx
      exact ⟨hx.1, hx.2.1⟩
    rw [this]
    simp

end Level

include H0

/-- The gain's level sets: {h1_r > 0, g_r − ηG frzSum(gain entries) = 0} is null (ηG ≠ 0, the transposed use at r has
    a nonzero pivot). -/
lemma null_Fg (hηG : c.ηG ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) {r s : ℕ} (hrs : r ≤ s) (hsT : s < T)
    (hp : Piv c T Fs Gs (bI r)) :
    stdPi (K T) {ξ | 0 < kap c T Fs Gs r ξ ∧ gmk c T Fs Gs r ξ - c.ηG * frzSum (AdamMlp.adS c.adam)
      (gEnt (fun i => kap c T Fs Gs i ξ) (fun i => dkG c T Fs Gs i ξ)) r s (dkG c T Fs Gs r ξ) = 0} = 0 := by
  have hjlt : bI r < K T := by unfold bI K; omega
  have hL := piv_slope' H0 hjlt hp
  have hs : 0 < c.scale (pMom c T Fs Gs (K T) (muI r)) := H0.hc.scalePos _
  have hnull := null_level (T := T) (gainCfg c) (regA_gainCfg H0.hc) hβ0 hβ1 hηG
    (y := fun i => gmk c T Fs Gs i) (d := fun i => dkG c T Fs Gs i) (kp := fun i => kap c T Fs Gs i)
    (M := fun ξ => c.scale (pMom c T Fs Gs (K T) (muI r)) * kap c T Fs Gs r ξ
      * GenX.pg (pTh c T Fs Gs (K T)) 0 (bI r) (bI r)) hrs ⟨bI r, hjlt⟩ (meas_gmk H0) (meas_dkG H0) (meas_kap H0)
    ((measurable_const.mul (meas_kap H0 r)).mul measurable_const)
    (fun i hi ξ x => kap_upd ξ ⟨bI r, hjlt⟩ x rfl hi) (fun ξ x => gmk_upd ξ ⟨bI r, hjlt⟩ x rfl le_rfl)
    (fun i hi ξ x => dkG_upd_lt ξ ⟨bI r, hjlt⟩ x rfl hi)
    (fun ξ x => by rw [kap_upd ξ ⟨bI r, hjlt⟩ x rfl le_rfl])
    (fun ξ x => dkG_upd_self ξ ⟨bI r, hjlt⟩ x rfl)
  refine measure_mono_null (fun ξ hξ => ?_) hnull
  exact ⟨hξ.1, mul_ne_zero (mul_ne_zero hs.ne' hξ.1.ne') hL, hξ.2⟩

/-- The h1 level sets on {g_r ≠ 0}. -/
lemma null_Fz (hη : c.η ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) {r s : ℕ} (hrs : r ≤ s) (hsT : s < T)
    (hp : Piv c T Fs Gs (bI r)) :
    stdPi (K T) {ξ | 0 < kap c T Fs Gs r ξ ∧ gmk c T Fs Gs r ξ ≠ 0 ∧ kap c T Fs Gs r ξ - c.η * frzSum (AdamMlp.adS c.adam)
      (gEnt (fun i => kap c T Fs Gs i ξ) (fun i => dkA c T Fs Gs i ξ)) r s (dkA c T Fs Gs r ξ) = 0} = 0 := by
  have hjlt : bI r < K T := by unfold bI K; omega
  have hL := piv_slope' H0 hjlt hp
  have hs : 0 < c.scale (pMom c T Fs Gs (K T) (muI r)) := H0.hc.scalePos _
  have hnull := null_level (T := T) c.adam H0.hc.adam hβ0 hβ1 hη
    (y := fun i => kap c T Fs Gs i) (d := fun i => dkA c T Fs Gs i) (kp := fun i => kap c T Fs Gs i)
    (M := fun ξ => gmk c T Fs Gs r ξ * c.scale (pMom c T Fs Gs (K T) (muI r))
      * GenX.pg (pTh c T Fs Gs (K T)) 0 (bI r) (bI r)) hrs ⟨bI r, hjlt⟩ (meas_kap H0) (meas_dkA H0) (meas_kap H0)
    ((((meas_gmk H0 r)).mul measurable_const).mul measurable_const)
    (fun i hi ξ x => kap_upd ξ ⟨bI r, hjlt⟩ x rfl hi) (fun ξ x => kap_upd ξ ⟨bI r, hjlt⟩ x rfl le_rfl)
    (fun i hi ξ x => dkA_upd_lt ξ ⟨bI r, hjlt⟩ x rfl hi)
    (fun ξ x => by rw [gmk_upd ξ ⟨bI r, hjlt⟩ x rfl le_rfl])
    (fun ξ x => dkA_upd_self ξ ⟨bI r, hjlt⟩ x rfl)
  refine measure_mono_null (fun ξ hξ => ?_) hnull
  exact ⟨hξ.1, mul_ne_zero (mul_ne_zero hξ.2.1 hs.ne') hL, hξ.2.2⟩

/-- **No atom at 0 for the trained gain g*_s** (s ≤ T; γ ≠ 0, the transposed uses before s have nonzero pivots). -/
theorem null_gm (hγ : c.γ ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) (hpiv : ∀ t < T, Piv c T Fs Gs (bI t)) :
    ∀ s ≤ T, stdPi (K T) {ξ | gmk c T Fs Gs s ξ = 0} = 0 := by
  have hempty : ∀ s, (c.ηG = 0 ∨ s = 0) → stdPi (K T) {ξ | gmk c T Fs Gs s ξ = 0} = 0 := fun s hs => by
    have : {ξ : Fin (K T) → ℝ | gmk c T Fs Gs s ξ = 0} = ∅ := by
      ext ξ
      simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
      unfold gmk
      rcases hs with h | rfl
      · rw [gm_eq_init (Or.inl h)]
        exact hγ
      · rw [gm_zero]
        exact hγ
    rw [this]
    simp
  intro s
  cases s with
  | zero => exact fun _ => hempty 0 (Or.inr rfl)
  | succ s =>
      intro hs
      have hsT : s < T := hs
      by_cases hηG : c.ηG = 0
      · exact hempty _ (Or.inl hηG)
      · have hcover : {ξ : Fin (K T) → ℝ | gmk c T Fs Gs (s + 1) ξ = 0} ⊆ ⋃ r ∈ Finset.range (s + 1),
            {ξ | 0 < kap c T Fs Gs r ξ ∧ gmk c T Fs Gs r ξ - c.ηG * frzSum (AdamMlp.adS c.adam)
              (gEnt (fun i => kap c T Fs Gs i ξ) (fun i => dkG c T Fs Gs i ξ)) r s (dkG c T Fs Gs r ξ) = 0} := by
          intro ξ hξ
          simp only [Set.mem_ofPred_eq] at hξ
          rcases traj_cover (A := AdamMlp.adS c.adam) (η := c.ηG) (y := fun r => gmk c T Fs Gs r ξ)
              (h := fun r => kap c T Fs Gs r ξ) (d := fun r => dkG c T Fs Gs r ξ)
              (fun t => adS_zero_hist c.adam t) (gmk_rec H0 ξ) s hξ with h0 | ⟨r, hrs, hr, hz⟩
          · exact absurd (by simpa [gmk, gm_zero] using h0) hγ
          · exact Set.mem_biUnion (Finset.mem_coe.2 (Finset.mem_range.2 (by omega))) ⟨hr, hz⟩
        refine measure_mono_null hcover ((measure_biUnion_null_iff (Finset.range (s + 1)).countable_toSet).2
          fun r hr => ?_)
        have hrs : r ≤ s := Nat.lt_succ_iff.1 (Finset.mem_range.1 hr)
        exact null_Fg H0 hηG hβ0 hβ1 hrs hsT (hpiv r (hrs.trans_lt hsT))

/-- **No atom at 0 for the limit h1*_s** (s ≤ T; η ≠ 0, γ ≠ 0, 0 ≤ β₁ < 1, nonzero pivots of the transposed uses). -/
theorem null_h1 (hη : c.η ≠ 0) (hγ : c.γ ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
    (hpiv : ∀ t < T, Piv c T Fs Gs (bI t)) : ∀ s ≤ T, stdPi (K T) {ξ | kap c T Fs Gs s ξ = 0} = 0 := by
  have h0u : 0 < K T := by unfold K; omega
  have hnull0 : stdPi (K T) {ξ | kap c T Fs Gs 0 ξ = 0} = 0 := by
    refine stdPi_zero_null_of_affine (⟨0, h0u⟩ : Fin (K T)) (meas_kap H0 0) fun ξ => ⟨1, 0, one_ne_zero, fun x => ?_⟩
    show kap c T Fs Gs 0 (Function.update ξ (⟨0, h0u⟩ : Fin (K T)) x) = 1 * x + 0
    unfold kap
    rw [h1_zero, piv_row_first c T Fs Gs (k := 0) (by norm_num) h0u]
    simp
  intro s
  cases s with
  | zero => exact fun _ => hnull0
  | succ s =>
      intro hs
      have hsT : s < T := hs
      have hcover : {ξ : Fin (K T) → ℝ | kap c T Fs Gs (s + 1) ξ = 0} ⊆ {ξ | kap c T Fs Gs 0 ξ = 0} ∪
          ⋃ r ∈ Finset.range (s + 1), ({ξ | gmk c T Fs Gs r ξ = 0} ∪
            {ξ | 0 < kap c T Fs Gs r ξ ∧ gmk c T Fs Gs r ξ ≠ 0 ∧ kap c T Fs Gs r ξ - c.η * frzSum (AdamMlp.adS c.adam)
              (gEnt (fun i => kap c T Fs Gs i ξ) (fun i => dkA c T Fs Gs i ξ)) r s (dkA c T Fs Gs r ξ) = 0}) := by
        intro ξ hξ
        simp only [Set.mem_ofPred_eq] at hξ
        rcases traj_cover (A := AdamMlp.adS c.adam) (η := c.η) (y := fun r => kap c T Fs Gs r ξ)
            (h := fun r => kap c T Fs Gs r ξ) (d := fun r => dkA c T Fs Gs r ξ)
            (fun t => adS_zero_hist c.adam t) (kap_rec H0 ξ) s hξ with h0 | ⟨r, hrs, hr, hz⟩
        · exact Or.inl h0
        · refine Or.inr (Set.mem_biUnion (x := r) (Finset.mem_coe.2 (Finset.mem_range.2 (by omega))) ?_)
          by_cases hg : gmk c T Fs Gs r ξ = 0
          · exact Or.inl hg
          · exact Or.inr ⟨hr, hg, hz⟩
      refine measure_mono_null hcover (measure_union_null hnull0 ?_)
      refine (measure_biUnion_null_iff (Finset.range (s + 1)).countable_toSet).2 fun r hr => ?_
      have hrs : r ≤ s := Nat.lt_succ_iff.1 (Finset.mem_range.1 hr)
      exact measure_union_null (null_gm H0 hγ hβ0 hβ1 hpiv r (hrs.trans hsT.le))
        (null_Fz H0 hη hβ0 hβ1 hrs hsT (hpiv r (hrs.trans_lt hsT)))

end Row

/-- **No atom for every program scale** (a Lipschitz positive norm scale: the network's program or a clipped one, every
    hypothesis on the program p, so it applies to `clip c δ` at every δ > 0): relu NormAdam with η ≠ 0, γ ≠ 0,
    ℓ' never 0, 0 ≤ β₁ < 1, any T and any η_G. γ ≠ 0 is needed for the proof device (γ = 0 gives x1_0 ≡ 0, h2*_0 ≡ 0),
    not for the limit. -/
theorem norm_adam_relu_nullTop (p : Cfg) (T : ℕ) (hp : RegA p) (hact : p.act = Ops.relu) (hdact : p.dact = heav)
    (hne : ∀ f, p.dl f ≠ 0) (hη : p.η ≠ 0) (hγ : p.γ ≠ 0) (hβ0 : 0 ≤ p.β₁) (hβ1 : p.β₁ < 1) : NullTop p T := by
  have hde : ∀ x, (PExpr.step (.var 0) : PExpr 1).eval ![x] = p.dact x := fun x => by
    rw [hdact]
    rfl
  have hO := outerPL_star (e := .step (.var 0)) hp trivial hde T
  have H0 : ReluHyp p (Fstar p T) (Gstar p T) := ⟨hp, hact, hdact, hO.1, hO.2⟩
  have hall := relu_piv_all (T := T) H0 hη hγ hβ0 hβ1 hne
  refine ⟨fun r hr => ?_, fun t ht => ?_⟩
  · have e : {ξ : Fin (K T) → ℝ | h1 p (uStar p T (Fstar p T) (Gstar p T) ξ) (zStar p T (Fstar p T) (Gstar p T) ξ) r = 0}
        = {ξ | kap p T (Fstar p T) (Gstar p T) r ξ = 0} := by
      ext ξ
      simp only [Set.mem_ofPred_eq, zStar_eq_top, uStar_eq_top, kap]
    rw [e]
    exact null_h1 H0 hη hγ hβ0 hβ1 (fun t ht => (hall t ht).2) r hr.le
  · refine null_h2 H0 ht ?_
    rcases ht.lt_or_eq with h | rfl
    · exact (hall t h).1
    · exact relu_piv_last H0 hη hγ hβ0 hβ1 hne

end TensorEngine.Programs.NormAdamExec
