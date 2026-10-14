/- No atom at 0 for the limit first-layer pre-activations h1*_s WITH momentum (0 ≤ β₁ < 1).

   With β₁ > 0 the first-layer row keeps moving after its gradient entry vanishes (relu' = 0 on {h1 ≤ 0}, but the
   first moment does not), so the β₁ = 0 argument (`null_h1_beta0`: h1 frozen on {h1 ≤ 0}) fails. Here:
   * `traj` (pure algebra, any history): if r is the LAST step ≤ s with h1_r > 0, the gradient history up to step s
     is the frozen history (g_<r, d1_r, 0, …, 0) (`frz`) and h1_(s+1) = h1_r − η Σ_(k ∈ [r, s]) adS(frz … k)
     (`frzSum`); if no step ≤ s is active, h1_(s+1) = h1_0;
   * so {h1_(s+1) = 0} ⊆ {h1_0 = 0} ∪ ⋃_(r ≤ s) {h1_r > 0, h1_r − η frzSum(g_<r; d1_r) = 0};
   * {h1_0 = 0} = {ξ_0 = 0} is null; for each r, along the Gaussian coordinate ξ_(bI r) of the transposed use at
     step r, h1_r and the earlier entries g_<r are constant and d1_r = α + L ξ_(bI r) with L the (nonzero) pivot,
     so each section is the zero set of x ↦ C − η frzSum(g; α + L x), null by `frz_null` (identity theorem for
     analytic functions when an earlier entry is nonzero, strict monotonicity otherwise); Fubini
     (`stdPi_null_of_sections`). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamRelu.MomZero
import TensorEngine.Proofs.AdamRelu.NullRelu

open MeasureTheory ProbabilityTheory Finset Filter Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth

/-! ### Frozen histories: congruence and the zero history -/

lemma frz_congr {g g' : ℕ → ℝ} {r : ℕ} (h : ∀ i < r, g i = g' i) (a : ℝ) (k : ℕ) :
    frz g r a k = frz g' r a k := by
  funext i
  unfold frz
  split_ifs with h1
  · exact h _ h1
  · rfl
  · rfl

lemma frzSum_congr (c : Cfg) {g g' : ℕ → ℝ} {r : ℕ} (h : ∀ i < r, g i = g' i) (s : ℕ) (a : ℝ) :
    frzSum c g r s a = frzSum c g' r s a := by
  unfold frzSum
  exact sum_congr rfl fun k _ => by rw [frz_congr h]

lemma adS_zero_hist (c : Cfg) {t : ℕ} : adS c (fun _ : Fin t => (0 : ℝ)) = 0 := by
  simp [adS, ema, Training.adamUpd]

lemma adS_eq_zero_of {c : Cfg} {t : ℕ} {H : Fin t → ℝ} (h : ∀ i, H i = 0) : adS c H = 0 := by
  have : H = fun _ => 0 := funext h
  rw [this, adS_zero_hist]

/-! ### The trajectory of one row (pure algebra) -/

section Traj

variable (c : Cfg) (h d : ℕ → ℝ)

/-- The gradient entry of the row at step i: d_i · relu'(h_i). -/
def gEnt (i : ℕ) : ℝ := d i * heav (h i)

variable {c h d}

lemma hist_frz {r k : ℕ} (hr : 0 < h r) (hz : ∀ i, r < i → i ≤ k → h i ≤ 0) :
    (fun i : Fin (k + 1) => gEnt h d i) = frz (gEnt h d) r (d r) k := by
  funext i
  unfold frz
  have hik := Nat.lt_succ_iff.1 i.isLt
  split_ifs with h1 h2
  · rfl
  · rw [h2]
    unfold gEnt heav
    rw [if_pos hr, mul_one]
  · unfold gEnt heav
    rw [if_neg (not_lt.2 (hz i (by omega) hik)), mul_zero]

/-- **The trajectory**: either no step ≤ s is active and h_(s+1) = h_0, or r ≤ s is the last active step and
    h_(s+1) = h_r − η frzSum(g; d_r). -/
lemma traj (hrec : ∀ s, h (s + 1) = h s - c.η * adS c (fun i : Fin (s + 1) => gEnt h d i)) :
    ∀ s, ((∀ i ≤ s, h i ≤ 0) ∧ h (s + 1) = h 0) ∨
      ∃ r ≤ s, 0 < h r ∧ (∀ i, r < i → i ≤ s → h i ≤ 0) ∧
        h (s + 1) = h r - c.η * frzSum c (gEnt h d) r s (d r) := by
  intro s
  induction s with
  | zero =>
      by_cases h0 : 0 < h 0
      · refine Or.inr ⟨0, le_rfl, h0, fun i hi hi' => absurd hi' (by omega), ?_⟩
        rw [hrec 0, hist_frz h0 (fun i hi hi' => absurd hi' (by omega))]
        simp [frzSum]
      · refine Or.inl ⟨fun i hi => by rw [Nat.le_zero.1 hi]; exact not_lt.1 h0, ?_⟩
        rw [hrec 0, adS_eq_zero_of (fun i => ?_)]
        · ring
        · have : (i : ℕ) = 0 := by omega
          rw [this]
          unfold gEnt heav
          rw [if_neg h0, mul_zero]
  | succ s ih =>
      by_cases hp : 0 < h (s + 1)
      · refine Or.inr ⟨s + 1, le_rfl, hp, fun i hi hi' => absurd hi' (by omega), ?_⟩
        rw [hrec (s + 1), hist_frz hp (fun i hi hi' => absurd hi' (by omega))]
        simp [frzSum]
      · have hz : gEnt h d (s + 1) = 0 := by
          unfold gEnt heav
          rw [if_neg hp, mul_zero]
        rcases ih with ⟨hall, heq⟩ | ⟨r, hrs, hr, hzr, heq⟩
        · refine Or.inl ⟨fun i hi => ?_, ?_⟩
          · rcases Nat.lt_or_ge i (s + 1) with hi' | hi'
            · exact hall i (by omega)
            · rw [show i = s + 1 by omega]
              exact not_lt.1 hp
          · rw [hrec (s + 1), adS_eq_zero_of (fun i => ?_), heq]
            · ring
            · have hi := Nat.lt_succ_iff.1 i.isLt
              rcases Nat.lt_or_ge (i : ℕ) (s + 1) with hi' | hi'
              · unfold gEnt heav
                rw [if_neg (not_lt.2 (hall i (by omega))), mul_zero]
              · rw [show (i : ℕ) = s + 1 by omega]
                exact hz
        · have hzr' : ∀ i, r < i → i ≤ s + 1 → h i ≤ 0 := fun i hi hi' => by
            rcases Nat.lt_or_ge i (s + 1) with h1 | h1
            · exact hzr i hi (by omega)
            · rw [show i = s + 1 by omega]
              exact not_lt.1 hp
          refine Or.inr ⟨r, by omega, hr, hzr', ?_⟩
          rw [hrec (s + 1), heq, hist_frz hr hzr']
          unfold frzSum
          rw [sum_Icc_succ_top (by omega)]
          ring

/-- The cover: h_(s+1) = 0 forces h_0 = 0 or a zero of the frozen-history level function at some r ≤ s. -/
lemma traj_cover (hrec : ∀ s, h (s + 1) = h s - c.η * adS c (fun i : Fin (s + 1) => gEnt h d i)) (s : ℕ)
    (h0 : h (s + 1) = 0) :
    h 0 = 0 ∨ ∃ r ≤ s, 0 < h r ∧ h r - c.η * frzSum c (gEnt h d) r s (d r) = 0 := by
  rcases traj hrec s with ⟨-, heq⟩ | ⟨r, hrs, hr, -, heq⟩
  · exact Or.inl (heq.symm.trans h0)
  · exact Or.inr ⟨r, hrs, hr, heq.symm.trans h0⟩

end Traj

/-! ### The ideal program -/

section H1Mom

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs)

/-- The stage-K T backprop signal d1_s of the driving row ξ. -/
def dk (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (s : ℕ) (ξ : Fin (K T) → ℝ) : ℝ :=
  d1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) s

lemma kap_rec (hc : RegR c) (ξ : Fin (K T) → ℝ) (s : ℕ) :
    kap c T Fs Gs (s + 1) ξ = kap c T Fs Gs s ξ
      - c.η * adS c (fun i : Fin (s + 1) => gEnt (fun r => kap c T Fs Gs r ξ) (fun r => dk c T Fs Gs r ξ) i) := by
  unfold kap
  rw [h1_succ]
  unfold gEnt dk
  rw [hc.dact]

include H0

lemma meas_dk (s : ℕ) : Measurable (dk c T Fs Gs s) :=
  meas_row H0 (q := fun u z => d1 c u z s)
    (pw_d1 pw_rv (E := 3 * s + 3) (fun e _ => pw_zv_free H0 e) (by omega))

lemma meas_kap (s : ℕ) : Measurable (kap c T Fs Gs s) := meas_h1 H0 (K T) s

omit H0 in
lemma meas_heav {f : (Fin (K T) → ℝ) → ℝ} (hf : Measurable f) : Measurable fun ξ => heav (f ξ) := by
  unfold heav
  exact Measurable.ite (measurableSet_lt measurable_const hf) measurable_const measurable_const

omit H0 in
lemma meas_adS_of {t : ℕ} {H : (Fin (K T) → ℝ) → Fin t → ℝ} (hH : ∀ i, Measurable fun ξ => H ξ i) :
    Measurable fun ξ => adS c (H ξ) := by
  unfold adS Training.adamUpd ema
  have h1 : Measurable fun ξ => ∑ r : Fin t, (1 - c.β₁) * c.β₁ ^ (t - 1 - (r : ℕ)) * H ξ r :=
    Finset.measurable_sum _ fun r _ => measurable_const.mul (hH r)
  have h2 : Measurable fun ξ => ∑ r : Fin t, (1 - c.β₂) * c.β₂ ^ (t - 1 - (r : ℕ)) * (H ξ r * H ξ r) :=
    Finset.measurable_sum _ fun r _ => measurable_const.mul ((hH r).mul (hH r))
  exact (h1.div_const _).div ((h2.div_const _).sqrt.add_const _)

/-- The frozen-history level function at r ≤ s of the driving row. -/
def Fz (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (r s : ℕ) (ξ : Fin (K T) → ℝ) : ℝ :=
  kap c T Fs Gs r ξ - c.η * frzSum c (gEnt (fun i => kap c T Fs Gs i ξ) (fun i => dk c T Fs Gs i ξ)) r s
    (dk c T Fs Gs r ξ)

omit H0 in
lemma Fz_eq (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (r s : ℕ) (ξ : Fin (K T) → ℝ) :
    Fz c T Fs Gs r s ξ = kap c T Fs Gs r ξ - c.η * ∑ k ∈ Icc r s, adS c
      (frz (gEnt (fun i => kap c T Fs Gs i ξ) (fun i => dk c T Fs Gs i ξ)) r (dk c T Fs Gs r ξ) k) := rfl

lemma meas_Fz (r s : ℕ) : Measurable (Fz c T Fs Gs r s) := by
  have hg : ∀ i, Measurable fun ξ => gEnt (fun i => kap c T Fs Gs i ξ) (fun i => dk c T Fs Gs i ξ) i :=
    fun i => (meas_dk H0 i).mul (meas_heav (meas_kap H0 i))
  have hsum : Measurable fun ξ => ∑ k ∈ Icc r s, adS c
      (frz (gEnt (fun i => kap c T Fs Gs i ξ) (fun i => dk c T Fs Gs i ξ)) r (dk c T Fs Gs r ξ) k) :=
    Finset.measurable_sum _ fun k _ => meas_adS_of fun i => by
      unfold frz
      split_ifs
      · exact hg i
      · exact meas_dk H0 r
      · exact measurable_const
  have e : Fz c T Fs Gs r s = fun ξ => kap c T Fs Gs r ξ - c.η * ∑ k ∈ Icc r s, adS c
      (frz (gEnt (fun i => kap c T Fs Gs i ξ) (fun i => dk c T Fs Gs i ξ)) r (dk c T Fs Gs r ξ) k) :=
    funext fun ξ => Fz_eq c T Fs Gs r s ξ
  rw [e]
  exact (meas_kap H0 r).sub (measurable_const.mul hsum)

omit H0 in
/-- d1_i does not move when a coordinate j > bI i of the driving row moves. -/
lemma dk_update_lt (ξ : Fin (K T) → ℝ) (j : Fin (K T)) (x : ℝ) {i : ℕ} (hij : bI i < (j : ℕ)) :
    dk c T Fs Gs i (Function.update ξ j x) = dk c T Fs Gs i ξ := by
  unfold dk d1
  have hz : idealZ c Fs Gs (pRow c T Fs Gs (K T) (Function.update ξ j x)) (pMom c T Fs Gs (K T)) (3 * i + 2)
      = idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T)) (3 * i + 2) :=
    idealZ_congr Fs Gs _ _ _ _ _ (fun b hb => piv_row_update_lt ξ j x (by unfold bI at hij; omega))
      (fun _ _ => rfl)
  rw [piv_row_update_lt ξ j x hij, hz]

omit H0 in
lemma dk_update_self (ξ : Fin (K T) → ℝ) (j : Fin (K T)) (x : ℝ) {r : ℕ} (hj : (j : ℕ) = bI r) :
    dk c T Fs Gs r (Function.update ξ j x)
      = dk c T Fs Gs r ξ + GenX.pg (pTh c T Fs Gs (K T)) 0 j j * (x - ξ j) := by
  unfold dk d1
  have hself := piv_row_update_self (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ j x
  rw [hj] at hself
  rw [hself]
  have hz : idealZ c Fs Gs (pRow c T Fs Gs (K T) (Function.update ξ j x)) (pMom c T Fs Gs (K T)) (3 * r + 2)
      = idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T)) (3 * r + 2) :=
    idealZ_congr Fs Gs _ _ _ _ _ (fun b hb => piv_row_update_lt ξ j x (by rw [hj]; unfold bI; omega))
      (fun _ _ => rfl)
  rw [hz, hj]
  ring

/-- For each r ≤ s < T, the set {h1_r > 0, Fz r s = 0} is null. -/
lemma null_Fz (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) (hη : c.η ≠ 0) {r s : ℕ} (hrs : r ≤ s) (hsT : s < T)
    (hp : pPiv c T Fs Gs (bI r)) :
    stdPi (K T) {ξ | 0 < kap c T Fs Gs r ξ ∧ Fz c T Fs Gs r s ξ = 0} = 0 := by
  have hjlt : bI r < K T := by unfold bI K; omega
  set j : Fin (K T) := ⟨bI r, hjlt⟩ with hjdef
  have hL : GenX.pg (pTh c T Fs Gs (K T)) 0 (bI r) (bI r) ≠ 0 := piv_slope_pw H0 hjlt hp
  have hmeas : MeasurableSet {ξ | 0 < kap c T Fs Gs r ξ ∧ Fz c T Fs Gs r s ξ = 0} :=
    (measurableSet_lt measurable_const (meas_kap H0 r)).inter (meas_Fz H0 r s (measurableSet_singleton 0))
  refine stdPi_null_of_sections j hmeas fun ξ => ?_
  have hkap : ∀ i ≤ r, ∀ x, kap c T Fs Gs i (Function.update ξ j x) = kap c T Fs Gs i ξ := fun i hi x => by
    unfold kap
    exact h1_update ξ j x i (by show fI i ≤ bI r; unfold fI bI; omega)
  by_cases hpos : 0 < kap c T Fs Gs r ξ
  · set C := kap c T Fs Gs r ξ
    set g : ℕ → ℝ := gEnt (fun i => kap c T Fs Gs i ξ) (fun i => dk c T Fs Gs i ξ)
    set L := GenX.pg (pTh c T Fs Gs (K T)) 0 (bI r) (bI r)
    set α := dk c T Fs Gs r ξ - L * ξ j
    refine measure_mono_null (fun x hx => ?_) (frz_null H0.hc hβ0 hβ1 hη g hrs C α L hL)
    simp only [Set.mem_setOf_eq] at hx ⊢
    have h2 := hx.2
    unfold Fz at h2
    rw [hkap r le_rfl x, dk_update_self ξ j x rfl] at h2
    rw [frzSum_congr c (g' := g) (fun i hi => ?_)] at h2
    · have e : dk c T Fs Gs r ξ + GenX.pg (pTh c T Fs Gs (K T)) 0 j j * (x - ξ j) = α + L * x := by
        simp only [α, L, hjdef]
        ring
      rw [e] at h2
      exact h2
    · simp only [g, gEnt]
      rw [hkap i hi.le x, dk_update_lt ξ j x (by show bI i < bI r; unfold bI; omega)]
  · have : {x : ℝ | Function.update ξ j x ∈ {ξ | 0 < kap c T Fs Gs r ξ ∧ Fz c T Fs Gs r s ξ = 0}} = ∅ := by
      ext x
      simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_and]
      intro hx
      exact absurd (by rwa [hkap r le_rfl x] at hx) hpos
    rw [this]
    simp

/-- **No atom at 0 for h1*_s with momentum** (0 ≤ β₁ < 1, η ≠ 0, the transposed uses have nonzero pivots). -/
theorem null_h1_mom (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) (hη : c.η ≠ 0)
    (hpiv : ∀ t < T, pPiv c T Fs Gs (bI t)) :
    ∀ s ≤ T, stdPi (K T) {ξ | h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) s = 0} = 0 := by
  have e : ∀ s, {ξ : Fin (K T) → ℝ | h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) s = 0}
      = {ξ | kap c T Fs Gs s ξ = 0} := fun s => by
    ext ξ
    simp only [Set.mem_setOf_eq, zStar_eq_top, uStar_eq_top, kap]
  have h0u : 0 < K T := by unfold K; omega
  have hnull0 : stdPi (K T) {ξ | kap c T Fs Gs 0 ξ = 0} = 0 := by
    refine stdPi_zero_null_of_affine (⟨0, h0u⟩ : Fin (K T)) (meas_kap H0 0)
      fun ξ => ⟨1, 0, one_ne_zero, fun x => ?_⟩
    show kap c T Fs Gs 0 (Function.update ξ (⟨0, h0u⟩ : Fin (K T)) x) = 1 * x + 0
    unfold kap
    rw [h1_zero, piv_row_first c T Fs Gs (k := 0) (by norm_num) h0u]
    simp
  intro s hs
  rw [e]
  cases s with
  | zero => exact hnull0
  | succ s =>
      have hsT : s < T := hs
      have hcover : {ξ | kap c T Fs Gs (s + 1) ξ = 0} ⊆ {ξ | kap c T Fs Gs 0 ξ = 0} ∪
          ⋃ r ∈ Finset.range (s + 1), {ξ | 0 < kap c T Fs Gs r ξ ∧ Fz c T Fs Gs r s ξ = 0} := by
        intro ξ hξ
        simp only [Set.mem_setOf_eq] at hξ
        rcases traj_cover (c := c) (h := fun r => kap c T Fs Gs r ξ) (d := fun r => dk c T Fs Gs r ξ)
            (kap_rec H0.hc ξ) s hξ with h0 | ⟨r, hrs, hr, hz⟩
        · exact Or.inl h0
        · refine Or.inr (Set.mem_biUnion (Finset.mem_coe.2 (Finset.mem_range.2 (by omega))) ⟨hr, hz⟩)
      refine measure_mono_null hcover (measure_union_null hnull0 ?_)
      refine (measure_biUnion_null_iff (Finset.range (s + 1)).countable_toSet).2 fun r hr => ?_
      have hrs : r ≤ s := Nat.lt_succ_iff.1 (Finset.mem_range.1 hr)
      exact null_Fz H0 hβ0 hβ1 hη hrs hsT (hpiv r (by omega))

end H1Mom

end TensorEngine.Programs.AdamRelu
