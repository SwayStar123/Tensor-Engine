/- P479 Lemma 2* (B), (C): integrating the hats of the prefix from the last down, each step a `HOsc.step`: the chain of
   hat oscillations, with the row weights unrolled through the Yang links as the read-path budget. -/
import TensorEngine.Proofs.DyckTracking.Hat
import TensorEngine.Proofs.DyckTracking.HatCost
import TensorEngine.Proofs.DyckTracking.HatStepOsc
import TensorEngine.Proofs.DyckTracking.Population

open Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K j k : ℕ} {U : Usage C M 0} {n : PosProfile C}
  {N : ι → PosProfile C} {ρ : ι → ℝ} {A : ℝ} {d : ℕ}

omit [Fintype C] [Nonempty C] in
/-- One amplitude and degree for the oscillations of all the gates of the prefix. -/
lemma Reusable.gate_osc_all (h : Reusable U K) :
    ∃ (A : ℝ) (d : ℕ), 1 ≤ d ∧ ∀ r < K, Osc A d (touched U r) (gate U r) := by
  choose! A d hd hos using fun r (hr : r < K) => h.gate_osc hr
  refine ⟨∑ r ∈ range K, A r, 1 + ∑ r ∈ range K, d r, by omega, fun r hr => ?_⟩
  refine ((hos r hr).lift_degree ?_).relax ?_
  · exact (single_le_sum (f := d) (fun _ _ => Nat.zero_le _) (mem_range.2 hr)).trans (Nat.le_add_left _ _)
  · exact single_le_sum (f := A) (fun r' hr' => (hos r' (mem_range.1 hr')).nonneg) (mem_range.2 hr)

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
private lemma yangT_eq (k j : ℕ) : yangT U n k j = ∑ t : Fin k, |yangLink U n k t| * touched U t j := by
  have e : ∀ t : Fin k, |yangLink U n k t| * touched U t j = yangW U n k t * touched U t j := fun t => by
    simp [yangW, t.isLt]
  simp_rw [e]
  rw [Fin.sum_univ_eq_sum_range (fun r => yangW U n k r * touched U r j) k, yangT, transferWith]
  refine (sum_subset (fun r hr => mem_range.2 (U.mem_partners.1 hr).1) fun r _ hr => ?_).symm.trans ?_ |>.symm
  · rw [yangW_eq_zero (fun ho => hr (U.mem_partners.2 ho)), zero_mul]
  · exact sum_congr rfl fun r _ => by
      unfold touched
      split_ifs <;> simp

lemma inpAt_eq {a : ℕ} (ha : a ≤ k) (z : Row k) : inpAt U n k a z = gate U a (GenX.restrRow ha z) := by
  simp only [inpAt, inp, ha, frz, moment_free_freeze]
  simp [moving, gate]
  rfl

/-- The Yang shift of the new row slot oscillates through the Yang links into the reads of the earlier uses. -/
lemma osc_yangShift (hA : 0 ≤ A) (hg : ∀ r < K, Osc A d (touched U r) (gate U r)) (hk : k ≤ K) :
    Osc (A * (1 + ∑ t : Fin k, |yangLink U n k t|)) d (yangT U n k) (yangShift U n k) := by
  have h := Osc.weighted_sum (univ : Finset (Fin k)) (c := fun t => yangLink U n k t) hA
    fun t _ => osc_restrict t.isLt.le (hg t (t.isLt.trans_le hk))
  have e : yangT U n k = fun j => ∑ t : Fin k, |yangLink U n k t| * touched U t j := funext (yangT_eq k)
  have e' : yangShift U n k = fun z => ∑ t : Fin k, yangLink U n k t * gate U t (GenX.restrRow t.isLt.le z) :=
    funext fun z => sum_congr rfl fun t _ => by rw [inpAt_eq t.isLt.le]
  rw [e, e']
  exact h

variable (U n) in
/-- The `p`-th moment of the hats and the row at the prefix `k`. -/
abbrev hatMoment (k p : ℕ) : ℝ := ∫ x, (1 + ‖x‖ + ‖rowOf U n k x‖) ^ p ∂hatLaw U n k

variable (U N ρ) in
/-- Polynomial control, in a family of profiles, of the coefficients of the hat recursion on the prefix `k`, with no
zero pivot. The moments of the hats and of the row are assumed (to be discharged with Cor 2*). -/
structure HatCtl (k : ℕ) : Prop where
  positive : ∀ i, ∀ j < k, 0 < pivot U (N i) j
  scale : ∀ j < k, Ctl ρ fun i => pivot U (N i) j
  coef : ∀ j < k, Ctl ρ fun i => ∑ a, |hatCoef U (N i) j a|
  link : ∀ j < k, Ctl ρ fun i => ∑ t : Fin j, |yangLink U (N i) j t|
  moment : ∀ j ≤ k, ∀ p : ℕ, Ctl ρ fun i => hatMoment U (N i) j p

variable (U N ρ) in
/-- The Gaussian step of the hat `j`: the oscillation of the row shift and the controlled parameters of the kernel. -/
def HatStepCtl (j : ℕ) : Prop :=
  ∃ (d : ℕ) (V Cc l S : ι → ℝ), 1 ≤ d ∧ Ctl ρ V ∧ Ctl ρ Cc ∧ (Ctl ρ fun i => (l i)⁻¹) ∧ Ctl ρ S ∧
    ∀ i, 1 ≤ S i ∧ 0 < l i ∧ l i ≤ √(pivot U (N i) j) ∧ √(pivot U (N i) j) ≤ S i ∧
      ∑ a, |hatCoef U (N i) j a| ≤ Cc i ∧ Osc (V i) d (yangT U (N i) j) (yangShift U (N i) j)

lemma HatCtl.step (h : Reusable U K) (H : HatCtl U N ρ k) (hk : k ≤ K) (h1 : ∀ i, 1 ≤ ρ i)
    (hρ : ∀ i, size U k (N i) ≤ ρ i) (hj : j < k) : HatStepCtl U N ρ j := by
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
abbrev HatChain (k : ℕ) : Prop :=
  LevelChain (T := fun j => Finset (Fin j) → Row j → Row j → ℝ) (Ω := Unit)
    (fun _ A q w D => HOsc A q (w ()) D)
    (fun i j G G' => G = hatIntegral (hatCoef U (N i) j) (√(pivot U (N i) j)) (yangShift U (N i) j) G') ρ
    (fun i => yangT U (N i)) k

omit [Fintype C] [Nonempty C] in
lemma HatStepCtl.chainStep (h1 : ∀ i, 1 ≤ ρ i) (H : HatStepCtl U N ρ j) :
    ChainStep (T := fun j => Finset (Fin j) → Row j → Row j → ℝ) (Ω := Unit) (fun _ A q w D => HOsc A q (w ()) D)
      (fun i j G G' => G = hatIntegral (hatCoef U (N i) j) (√(pivot U (N i) j)) (yangShift U (N i) j) G') ρ
      (fun i => yangT U (N i)) j := fun q => by
  obtain ⟨d, V, Cc, l, S, hd, hV, hCc, hl, hS, hdat⟩ := H
  refine ⟨stepDeg j q d, fun i => stepCost j q (V i) (Cc i) (l i) (S i),
    ctl_stepCost h1 hV hCc hl hS (fun i => (hdat i).1) j q, fun i A w D hD => ?_⟩
  obtain ⟨-, hl0, hls, hsS, hc, hŻ⟩ := hdat i
  exact ⟨fun _ l => w () l + w () j * yangT U (N i) j l, _, hD.step hŻ hd hc hl0 hls hsS,
    fun _ l => by rw [mul_comm], rfl⟩

omit [Fintype C] [Nonempty C] in
theorem hatChain (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, HatStepCtl U N ρ j) : HatChain U N ρ k :=
  levelChain (fun _ _ _ _ _ _ h hA => h.relax hA) (fun _ _ _ _ _ h => ⟨h.nonneg, fun _ => h.weights⟩) h1
    (fun _ j _ l => transferWith_nonneg U (fun k r => yangW_nonneg k r) j l) fun j hj => (hs j hj).chainStep h1

end TensorEngine.DyckTracking
