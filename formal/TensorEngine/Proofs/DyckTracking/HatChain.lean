/- P479 Lemma 2* (B), (C): integrating the hats of the prefix from the last down, each step a `HOsc.step`: the chain of
   hat oscillations, with the row weights unrolled through the Yang links as the read-path budget. -/
import TensorEngine.Proofs.DyckTracking.Bounds
import TensorEngine.Proofs.DyckTracking.HatCost
import TensorEngine.Proofs.DyckTracking.HatRow
import TensorEngine.Proofs.DyckTracking.HatStepOsc
import TensorEngine.Proofs.DyckTracking.Population

open Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K j k : ℕ} {U : Usage C M} {n : PosProfile C}
  {N : ι → PosProfile C} {ρ : ι → ℝ} {A : ℝ} {d : ℕ}

omit [DecidableEq C] in
lemma Osc.lift_degree {p q : ℕ} {w : ℕ → ℝ} {f : Row k → ℝ} (h : Osc A p w f) (hpq : p ≤ q) : Osc A q w f where
  meas := h.meas
  nonneg := h.nonneg
  weights := h.weights
  growth u := (h.growth u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (one_le_one_add_norm u) hpq) h.nonneg)
  osc j hj u v huv := (h.osc j hj u v huv).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀
    (le_add_of_nonneg_right (norm_nonneg _)) hpq) (mul_nonneg h.nonneg (h.weights j)))

omit [Fintype C] [Nonempty C] in
/-- One amplitude and degree for the oscillations of all the gates of the prefix. -/
lemma Reusable.gate_osc_all (h : Reusable U K) :
    ∃ (A : ℝ) (d : ℕ), 1 ≤ d ∧ ∀ r < K, Osc A d (touched U r) (gate U r) := by
  choose! A d hd hos using fun r (hr : r < K) => h.gate_osc hr
  refine ⟨∑ r ∈ range K, A r, 1 + ∑ r ∈ range K, d r, by omega, fun r hr => ?_⟩
  refine ((hos r hr).lift_degree ?_).relax ?_
  · exact (single_le_sum (f := d) (fun _ _ => Nat.zero_le _) (mem_range.2 hr)).trans (Nat.le_add_left _ _)
  · exact single_le_sum (f := A) (fun r' hr' => (hos r' (mem_range.1 hr')).nonneg) (mem_range.2 hr)

omit [DecidableEq C] in
/-- A weighted sum of oscillations oscillates with the weighted sum of the weights. -/
lemma Osc.weighted_sum {κ : Type} (S : Finset κ) {c : κ → ℝ} {f : κ → Row k → ℝ} {w : κ → ℕ → ℝ} (hA : 0 ≤ A)
    (hf : ∀ i ∈ S, Osc A d (w i) (f i)) :
    Osc (A * (1 + ∑ i ∈ S, |c i|)) d (fun j => ∑ i ∈ S, |c i| * w i j) fun z => ∑ i ∈ S, c i * f i z where
  meas := Finset.measurable_sum _ fun i hi => measurable_const.mul (hf i hi).meas
  nonneg := by positivity
  weights j := sum_nonneg fun i hi => mul_nonneg (abs_nonneg _) ((hf i hi).weights j)
  growth u := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc ∑ i ∈ S, |c i * f i u| ≤ ∑ i ∈ S, |c i| * (A * (1 + ‖u‖) ^ d) :=
          sum_le_sum fun i hi => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left ((hf i hi).growth u) (abs_nonneg _)
      _ ≤ A * (1 + ∑ i ∈ S, |c i|) * (1 + ‖u‖) ^ d := by
          rw [← sum_mul, mul_comm A, ← mul_assoc]
          have : 0 ≤ (∑ i ∈ S, |c i|) * A := mul_nonneg (sum_nonneg fun _ _ => abs_nonneg _) hA
          have := mul_nonneg (mul_nonneg hA (pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + ‖u‖) d)) zero_le_one
          nlinarith [pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + ‖u‖) d, mul_nonneg hA
            (pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + ‖u‖) d)]
  osc j hj u v huv := by
    rw [← sum_sub_distrib]
    refine (abs_sum_le_sum_abs _ _).trans ?_
    have hX : 0 ≤ (1 + ‖(u, v)‖) ^ d := by positivity
    calc ∑ i ∈ S, |c i * f i u - c i * f i v| ≤ ∑ i ∈ S, |c i| * (A * w i j * (1 + ‖(u, v)‖) ^ d) :=
          sum_le_sum fun i hi => by
            rw [← mul_sub, abs_mul]
            exact mul_le_mul_of_nonneg_left ((hf i hi).osc j hj u v huv) (abs_nonneg _)
      _ = A * (∑ i ∈ S, |c i| * w i j) * (1 + ‖(u, v)‖) ^ d := by
          rw [mul_sum, sum_mul]
          exact sum_congr rfl fun i _ => by ring
      _ ≤ A * (1 + ∑ i ∈ S, |c i|) * (∑ i ∈ S, |c i| * w i j) * (1 + ‖(u, v)‖) ^ d := by
          have hw : 0 ≤ ∑ i ∈ S, |c i| * w i j := sum_nonneg fun i hi => mul_nonneg (abs_nonneg _) ((hf i hi).weights j)
          have hs : 0 ≤ ∑ i ∈ S, |c i| := sum_nonneg fun _ _ => abs_nonneg _
          have : 0 ≤ A * (∑ i ∈ S, |c i| * w i j) * (1 + ‖(u, v)‖) ^ d := by positivity
          nlinarith [mul_nonneg this hs]
      _ = _ := by ring

variable (U n) in
/-- The absolute Yang link from the use `r` to the coordinate `k`, zero unless `r` is an earlier use. -/
def yangW (k r : ℕ) : ℝ := if h : r < k then |yangLink U n k ⟨r, h⟩| else 0

variable (U n) in
/-- The weight passed to the earlier coordinate `j` by integrating the coordinate `k` against the Yang links. -/
abbrev yangT : ℕ → ℕ → ℝ := transferWith U (yangW U n)

omit [Fintype C] [Nonempty C] in
lemma yangW_nonneg (k r : ℕ) : 0 ≤ yangW U n k r := by
  unfold yangW
  split_ifs <;> positivity

omit [Fintype C] [Nonempty C] in
lemma yangW_eq_zero {k r : ℕ} (h : ¬ U.Opp r k) : yangW U n k r = 0 := by
  unfold yangW
  split_ifs with hr
  · have : ¬ cls U.skeleton.mat U.skeleton.tr r = oppClass U.skeleton.mat U.skeleton.tr k := fun e => h ⟨hr, e⟩
    simp [yangLink, this]
  · rfl

omit [Fintype C] [Nonempty C] in
lemma yangT_eq (k j : ℕ) : yangT U n k j = ∑ t : Fin k, |yangLink U n k t| * touched U t j := by
  have e : ∀ t : Fin k, |yangLink U n k t| * touched U t j = yangW U n k t * touched U t j := fun t => by
    simp [yangW, t.isLt]
  simp_rw [e]
  rw [Fin.sum_univ_eq_sum_range (fun r => yangW U n k r * touched U r j) k, yangT, transferWith]
  refine (sum_subset (fun r hr => mem_range.2 (U.mem_partners.1 hr).1) fun r _ hr => ?_).symm.trans ?_ |>.symm
  · rw [yangW_eq_zero (fun ho => hr (U.mem_partners.2 ho)), zero_mul]
  · exact sum_congr rfl fun r _ => by unfold touched; split_ifs <;> simp

lemma inpAt_eq (t : Fin k) (z : Row k) : inpAt U n k t z = gate U t (GenX.restrRow t.isLt.le z) := by
  simp only [inpAt, inp, t.isLt.le, frz, moment_free_freeze]
  simp [moving, gate]
  rfl

/-- The Yang shift of the new row slot oscillates through the Yang links into the reads of the earlier uses. -/
lemma osc_yangShift (hA : 0 ≤ A) (hg : ∀ r < K, Osc A d (touched U r) (gate U r)) (hk : k ≤ K) :
    Osc (A * (1 + ∑ t : Fin k, |yangLink U n k t|)) d (yangT U n k) (yangShift U n k) := by
  have h := Osc.weighted_sum (univ : Finset (Fin k)) (c := fun t => yangLink U n k t) hA
    fun t _ => osc_restrict t.isLt.le (hg t (t.isLt.trans_le hk))
  have e : yangT U n k = fun j => ∑ t : Fin k, |yangLink U n k t| * touched U t j := funext (yangT_eq k)
  have e' : yangShift U n k = fun z => ∑ t : Fin k, yangLink U n k t * gate U t (GenX.restrRow t.isLt.le z) :=
    funext fun z => sum_congr rfl fun t _ => by rw [inpAt_eq]
  rw [e, e']
  exact h

variable (U N ρ) in
/-- Polynomial control, in a family of profiles, of the coefficients and the moments of the hat recursion on the
prefix `k`, with no zero pivot. -/
structure HatCtl (k : ℕ) : Prop where
  positive : ∀ i, ∀ j < k, 0 < pivot U (N i) j
  scale : ∀ j < k, Ctl ρ fun i => pivot U (N i) j
  coef : ∀ j < k, Ctl ρ fun i => ∑ a, |hatCoef U (N i) j a|
  link : ∀ j < k, Ctl ρ fun i => ∑ t : Fin j, |yangLink U (N i) j t|
  moment : ∀ j ≤ k, ∀ p : ℕ, Ctl ρ fun i => ∫ x, (1 + ‖x‖ + ‖rowOf U (N i) j x‖) ^ p ∂hatLaw U (N i) j

variable (U N ρ) in
/-- The Gaussian step of the hat `j`: the oscillation of the row shift and the controlled parameters of the kernel. -/
def HatStep (j : ℕ) : Prop :=
  ∃ (d : ℕ) (V Cc l S : ι → ℝ), 1 ≤ d ∧ Ctl ρ V ∧ Ctl ρ Cc ∧ (Ctl ρ fun i => (l i)⁻¹) ∧ Ctl ρ S ∧
    ∀ i, 1 ≤ S i ∧ 0 < l i ∧ l i ≤ √(pivot U (N i) j) ∧ √(pivot U (N i) j) ≤ S i ∧
      ∑ a, |hatCoef U (N i) j a| ≤ Cc i ∧ Osc (V i) d (yangT U (N i) j) (yangShift U (N i) j)

lemma HatCtl.step (h : Reusable U K) (H : HatCtl U N ρ k) (hk : k ≤ K) (h1 : ∀ i, 1 ≤ ρ i)
    (hρ : ∀ i, size U k (N i) ≤ ρ i) (hj : j < k) : HatStep U N ρ j := by
  obtain ⟨A, d, hd, hg⟩ := h.gate_osc_all
  have hA : 0 ≤ A := (hg j (hj.trans_le hk)).nonneg
  refine ⟨d, fun i => A * (1 + ∑ t : Fin j, |yangLink U (N i) j t|), fun i => ∑ a, |hatCoef U (N i) j a|,
    fun i => √(pivotFloor U k (N i)), fun i => 1 + √(pivot U (N i) j), hd,
    (Ctl.const ρ A).mul h1 ((Ctl.const ρ 1).add h1 (H.link j hj)), H.coef j hj, ctl_inv_sqrt_pivotFloor h1 hρ,
    (Ctl.const ρ 1).add h1 (Ctl.sqrt h1 (H.scale j hj) fun i => (H.positive i j hj).le), fun i => ?_⟩
  have hp := H.positive i j hj
  exact ⟨le_add_of_nonneg_right (sqrt_nonneg _), sqrt_pos.2 pivotFloor_pos,
    sqrt_le_sqrt (pivotFloor_le_pivot hj hp), le_add_of_nonneg_left zero_le_one, le_rfl,
    osc_yangShift hA hg (hj.le.trans hk)⟩

variable (U N ρ) in
/-- Integrating the hats of the prefix `k` from the last down, from a hat oscillation: every level is a hat
oscillation with amplitude polynomial in the size, and the row weights unroll through the Yang links to the budget. -/
def HatChain (k : ℕ) : Prop :=
  ∀ q : ℕ, ∃ (B : ℝ) (c : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ ∀ (i : ι) (A : ℝ) (w : ℕ → ℝ)
    (D : Finset (Fin k) → Row k → Row k → ℝ), HOsc A q w D →
    ∃ (G : ∀ j, Finset (Fin j) → Row j → Row j → ℝ) (v : ℕ → ℕ → ℝ), G k = D ∧
      (∀ j ≤ k, HOsc (A * B * ρ i ^ c) (r j) (v j) (G j)) ∧
      (∀ j ≤ k, ∀ t < j, v j t ≤ wbudget (yangT U (N i)) k t w) ∧
      ∀ j < k, G j = hatIntegral (hatCoef U (N i) j) (√(pivot U (N i) j)) (yangShift U (N i) j) (G (j + 1))

omit [Fintype C] [Nonempty C] in
theorem hatChain (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, HatStep U N ρ j) : HatChain U N ρ k := by
  induction k with
  | zero =>
    refine fun q => ⟨1, 0, fun _ => q, zero_le_one, fun i A w D hD => ?_⟩
    refine ⟨Function.update (fun j (_ : Finset (Fin j)) (_ : Row j) (_ : Row j) => (0 : ℝ)) 0 D, fun _ => w,
      Function.update_self _ _ _, fun j hj => ?_, fun j hj t ht => (Nat.not_lt_zero _ (ht.trans_le hj)).elim,
      fun j hj => (Nat.not_lt_zero _ hj).elim⟩
    obtain rfl : j = 0 := Nat.le_zero.mp hj
    rw [Function.update_self]
    simpa using hD
  | succ k ih =>
    intro q
    obtain ⟨d, V, Cc, l, S, hd, hV, hCc, hl, hS, hdat⟩ := hs k (Nat.lt_succ_self k)
    obtain ⟨C₀, e₀, hC₀, hcc⟩ := ctl_stepCost h1 hV hCc hl hS (fun i => (hdat i).1) k q
    have hsk : ∀ j < k, HatStep U N ρ j := fun j hj => hs j (hj.trans (Nat.lt_succ_self k))
    obtain ⟨B₁, c₁, r₁, hB₁, hq₁⟩ := ih hsk (stepDeg k q d)
    refine ⟨1 + C₀ * B₁, e₀ + c₁, fun j => if j = k + 1 then q else r₁ j, by positivity, fun i A w D hD => ?_⟩
    obtain ⟨-, hl0, hls, hsS, hc, hŻ⟩ := hdat i
    obtain ⟨G, v, hGk, hG, hv, hrec⟩ := hq₁ i _ _ _ (hD.step hŻ hd hc hl0 hls hsS)
    have hA := hD.nonneg
    have hρ : 0 < ρ i := zero_lt_one.trans_le (h1 i)
    have hρe : 1 ≤ ρ i ^ (e₀ + c₁) := one_le_pow₀ (h1 i)
    have hCB : 0 ≤ C₀ * B₁ := mul_nonneg hC₀ hB₁
    have hbw : ∀ k' < k + 1, ∀ j, 0 ≤ yangT U (N i) k' j := fun k' _ j =>
      transferWith_nonneg U (fun k r => yangW_nonneg k r) k' j
    refine ⟨Function.update G (k + 1) D, Function.update v (k + 1) w, Function.update_self _ _ _, fun j hj => ?_,
      fun j hj t ht => ?_, fun j hj => ?_⟩
    · rcases hj.lt_or_eq with hj | rfl
      · rw [Function.update_of_ne hj.ne, Function.update_of_ne hj.ne]
        beta_reduce
        rw [ite_eq_right_iff.2 fun e => absurd e hj.ne]
        refine (hG j (Nat.le_of_lt_succ hj)).relax ?_
        have hci : stepCost k q (V i) (Cc i) (l i) (S i) ≤ C₀ * ρ i ^ e₀ := (le_abs_self _).trans (hcc i)
        calc A * stepCost k q (V i) (Cc i) (l i) (S i) * B₁ * ρ i ^ c₁ ≤ A * (C₀ * ρ i ^ e₀) * B₁ * ρ i ^ c₁ := by
              gcongr
          _ = A * (C₀ * B₁) * ρ i ^ (e₀ + c₁) := by ring
          _ ≤ A * (1 + C₀ * B₁) * ρ i ^ (e₀ + c₁) := by gcongr; linarith
      · rw [Function.update_self, Function.update_self]
        beta_reduce
        rw [ite_eq_left_iff.2 fun e => absurd rfl e]
        refine hD.relax ?_
        calc A = A * 1 * 1 := by ring
          _ ≤ A * (1 + C₀ * B₁) * ρ i ^ (e₀ + c₁) := by gcongr; linarith
    · rcases hj.lt_or_eq with hj | rfl
      · rw [Function.update_of_ne hj.ne]
        refine (hv j (Nat.le_of_lt_succ hj) t ht).trans ?_
        have e : (fun j => w j + w k * yangT U (N i) k j) = fun j => w j + yangT U (N i) k j * w k :=
          funext fun j => by rw [mul_comm]
        rw [e, wbudget_step (ht.trans_le (Nat.le_of_lt_succ hj))]
      · rw [Function.update_self]
        exact le_wbudget hbw ht hD.weights
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      · rw [Function.update_of_ne (by omega : j ≠ k + 1), Function.update_of_ne (by omega : j + 1 ≠ k + 1)]
        exact hrec j hj
      · rw [Function.update_of_ne (by omega : j ≠ j + 1), Function.update_self, hGk]

end TensorEngine.DyckTracking
