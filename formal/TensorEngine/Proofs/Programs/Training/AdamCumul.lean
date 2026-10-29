/- Nondegeneracy of Adam's cumulative hidden-feature movement at large pre-activation: in the width-limit row `rsA`
   with batch 1 and one repeated input (coordinate weights c_j = x_j/√d), the limit pre-activation displacement
   `zLim` after t steps is nonzero for some initial readout iff some θ_q ≠ 0, q < t (`exists_zLim_ne`,
   `zLim_eq_zero`); it is the `R → ∞` limit of the displacement of the row started at `farRow x R v₀`
   (`rsA_one_large_displacement`). -/
import Mathlib.Analysis.Analytic.IsolatedZeros
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Proofs.Programs.Training.AdamLargeInit

open Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

/-- The limit hidden second-moment EMA after t steps (`rsA`'s `N` is its root). -/
def nLim2 (η β₁ β₂ : ℝ) (θ : ℕ → ℝ) (x v₀ : ℝ) (t : ℕ) : ℝ :=
  ∑ s ∈ range t, (1 - β₂) * β₂ ^ (t - 1 - s) * (θ s * vLim η β₁ β₂ θ v₀ s * x) ^ 2

/-- The limit pre-activation displacement after t Adam steps: coordinate j has input weight `c j` (= x_j/√d) and
the limit moments `mLim`, `nLim2` at x = `c j`, bias-corrected as in `rsA`. -/
def zLim (η ε β₁ β₂ : ℝ) (θ : ℕ → ℝ) {d : ℕ} (c : Fin d → ℝ) (v₀ : ℝ) (t : ℕ) : ℝ :=
  ∑ s ∈ range t, ∑ j, c j * -(η * ((mLim η β₁ β₂ θ (c j) v₀ (s + 1) / (1 - β₁ ^ (s + 1))) /
    (Real.sqrt (nLim2 η β₁ β₂ θ (c j) v₀ (s + 1)) / Real.sqrt (1 - β₂ ^ (s + 1)) + ε)))

/-- The coordinate weight Σ_j c_j² / (|c_j| y + ε) of a limit step at scalar second-moment root y. -/
private def kW {d : ℕ} (c : Fin d → ℝ) (ε y : ℝ) : ℝ := ∑ j, c j ^ 2 / (|c j| * y + ε)

private lemma kW_le {d : ℕ} {c : Fin d → ℝ} {ε y₁ y₂ : ℝ} (hy : y₁ ≤ y₂) (h : ∀ j, 0 < |c j| * y₁ + ε) :
    kW c ε y₂ ≤ kW c ε y₁ :=
  sum_le_sum fun j _ => div_le_div_of_nonneg_left (sq_nonneg _) (h j)
    (by have := abs_nonneg (c j); nlinarith)

private lemma kW_lt {d : ℕ} {c : Fin d → ℝ} {ε y₁ y₂ : ℝ} (hc : ∃ j, c j ≠ 0) (hy : y₁ < y₂)
    (h : ∀ j, 0 < |c j| * y₁ + ε) : kW c ε y₂ < kW c ε y₁ := by
  obtain ⟨j, hj⟩ := hc
  have hj := abs_pos.2 hj
  refine sum_lt_sum (fun i _ => div_le_div_of_nonneg_left (sq_nonneg _) (h i)
    (by have := abs_nonneg (c i); nlinarith)) ⟨j, mem_univ _, ?_⟩
  exact div_lt_div_of_pos_left ((pow_pos hj 2).trans_eq (sq_abs _)) (h j) (by nlinarith)

private lemma kW_analyticAt {d : ℕ} {c : Fin d → ℝ} {ε y : ℝ} (h : ∀ j, 0 < |c j| * y + ε) :
    AnalyticAt ℝ (kW c ε) y :=
  Finset.analyticAt_fun_sum _ fun j _ =>
    analyticAt_const.div ((analyticAt_const.mul analyticAt_id).add analyticAt_const) (h j).ne'

private lemma analyticAt_sqrt {y : ℝ} (hy : 0 < y) : AnalyticAt ℝ Real.sqrt y := by
  have h : AnalyticAt ℝ (fun z => Real.exp (Real.log z * (1 / 2))) y :=
    ((analyticAt_log hy).mul analyticAt_const).rexp'
  refine h.congr ((eventually_gt_nhds hy).mono fun z hz => ?_)
  simp only [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hz]

private lemma moments_analyticAt (η β₁ β₂ : ℝ) (θ : ℕ → ℝ) (s : ℕ) (v : ℝ) :
    AnalyticAt ℝ (fun v => mLim η β₁ β₂ θ 1 v s) v ∧ AnalyticAt ℝ (fun v => nLim2 η β₁ β₂ θ 1 v s) v := by
  unfold mLim nLim2 vLim
  constructor <;> fun_prop

/-- The displacement through the scalar moments (input weight 1). -/
private lemma zLim_eq (η ε β₁ β₂ : ℝ) (θ : ℕ → ℝ) {d : ℕ} (c : Fin d → ℝ) (v₀ : ℝ) (t : ℕ) :
    zLim η ε β₁ β₂ θ c v₀ t = ∑ s ∈ range t, -η * (mLim η β₁ β₂ θ 1 v₀ (s + 1) / (1 - β₁ ^ (s + 1))) *
      kW c ε (Real.sqrt (nLim2 η β₁ β₂ θ 1 v₀ (s + 1)) / Real.sqrt (1 - β₂ ^ (s + 1))) := by
  refine sum_congr rfl fun s _ => ?_
  rw [kW, Finset.mul_sum]
  refine sum_congr rfl fun j _ => ?_
  have hm : mLim η β₁ β₂ θ (c j) v₀ (s + 1) = c j * mLim η β₁ β₂ θ 1 v₀ (s + 1) := by
    simp only [mLim, Finset.mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have hn : nLim2 η β₁ β₂ θ (c j) v₀ (s + 1) = c j ^ 2 * nLim2 η β₁ β₂ θ 1 v₀ (s + 1) := by
    simp only [nLim2, Finset.mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  rw [hm, hn, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs, mul_div_assoc]
  ring

/-- If every gradient up to step s has `θ_j Σ_{q<j} tailA_q = 0`, the scalar moments are linear / quadratic in v. -/
private lemma moments_of_flat {η β₁ β₂ : ℝ} {θ : ℕ → ℝ} {s : ℕ}
    (h : ∀ j ≤ s, θ j * ∑ q ∈ range j, tailA β₁ β₂ θ q = 0) (v : ℝ) :
    mLim η β₁ β₂ θ 1 v (s + 1) = (1 - β₁) * tailP β₁ θ s * v ∧
      nLim2 η β₁ β₂ θ 1 v (s + 1) = tailD β₂ θ s * v ^ 2 := by
  have hg : ∀ j ∈ range (s + 1), θ j * vLim η β₁ β₂ θ v j * 1 = θ j * v := fun j hj => by
    rw [vLim]
    linear_combination -η * h j (Nat.lt_succ_iff.1 (mem_range.1 hj))
  constructor
  · rw [mLim, sum_congr rfl fun j hj => by rw [hg j hj], tailP, Finset.mul_sum, Finset.sum_mul]
    exact sum_congr rfl fun j _ => by simp only [Nat.add_sub_cancel]; ring
  · rw [nLim2, sum_congr rfl fun j hj => by rw [hg j hj], tailD, Finset.sum_mul]
    exact sum_congr rfl fun j _ => by simp only [Nat.add_sub_cancel]; ring

/-- Otherwise the scalar second moment is positive at v = 0. -/
private lemma nLim2_zero_pos {η β₁ β₂ : ℝ} {θ : ℕ → ℝ} {s : ℕ} (hη : 0 < η) (h₂ : 0 < β₂) (h₂' : β₂ < 1)
    (h : ¬∀ j ≤ s, θ j * ∑ q ∈ range j, tailA β₁ β₂ θ q = 0) : 0 < nLim2 η β₁ β₂ θ 1 0 (s + 1) := by
  push Not at h
  obtain ⟨j, hj, hne⟩ := h
  have hθ : θ j * vLim η β₁ β₂ θ 0 j * 1 ≠ 0 := by
    rw [vLim, show θ j * (0 - η * ∑ q ∈ range j, tailA β₁ β₂ θ q) * 1 =
      -η * (θ j * ∑ q ∈ range j, tailA β₁ β₂ θ q) by ring]
    exact mul_ne_zero (neg_ne_zero.2 hη.ne') hne
  refine lt_of_lt_of_le ?_ (single_le_sum (f := fun i => (1 - β₂) * β₂ ^ (s + 1 - 1 - i) *
    (θ i * vLim η β₁ β₂ θ 0 i * 1) ^ 2) (fun i _ => by have := sub_pos.2 h₂'; positivity)
    (mem_range.2 (Nat.lt_succ_of_le hj)))
  exact mul_pos (mul_pos (sub_pos.2 h₂') (pow_pos h₂ _)) (pow_pos (abs_pos.2 hθ) 2 |>.trans_eq (sq_abs _))

/-- If θ vanishes up to q except at p, then `θ p · tailP q ≥ 0`. -/
private lemma theta_mul_tailP_nonneg {β₁ : ℝ} {θ : ℕ → ℝ} {p q : ℕ} (h₁ : 0 ≤ β₁)
    (h : ∀ j ≤ q, j ≠ p → θ j = 0) : 0 ≤ θ p * tailP β₁ θ q := by
  rw [tailP, Finset.mul_sum]
  refine sum_nonneg fun j hj => ?_
  by_cases hjp : j = p
  · subst hjp
    rw [show θ j * (β₁ ^ (q - j) * θ j) = β₁ ^ (q - j) * (θ j * θ j) by ring]
    exact mul_nonneg (pow_nonneg h₁ _) (mul_self_nonneg _)
  · rw [h j (Nat.lt_succ_iff.1 (mem_range.1 hj)) hjp]
    simp

/-- `tailA` is `tailP` times a factor. -/
private lemma tailA_eq_mul (β₁ β₂ : ℝ) (θ : ℕ → ℝ) (q : ℕ) :
    tailA β₁ β₂ θ q = tailP β₁ θ q *
      ((1 - β₁) / (1 - β₁ ^ (q + 1)) / (Real.sqrt (tailD β₂ θ q) / Real.sqrt (1 - β₂ ^ (q + 1)))) := by
  unfold tailA
  ring

/-- Before the second nonzero gradient after the first one p, the summed tail direction has the sign of θ p. -/
private lemma theta_mul_tailSum_pos {β₁ β₂ : ℝ} {θ : ℕ → ℝ} {p m : ℕ} (h₁ : 0 ≤ β₁) (h₁' : β₁ < 1) (h₂ : 0 ≤ β₂)
    (h₂' : β₂ < 1) (hp : θ p ≠ 0) (hpre : ∀ j < p, θ j = 0) (h : ∀ j < m, j ≠ p → θ j = 0) (hm : p < m) :
    0 < θ p * ∑ q ∈ range m, tailA β₁ β₂ θ q := by
  rw [Finset.mul_sum]
  have hpos : 0 < θ p * tailA β₁ β₂ θ p := by
    have := tailA_mul_tailP_pos θ h₁ h₁' h₂ h₂' hp hpre
    rwa [tailP_of_prefix_zero β₁ θ hpre, mul_comm] at this
  refine lt_of_lt_of_le hpos (single_le_sum (f := fun q => θ p * tailA β₁ β₂ θ q) (fun q hq => ?_)
    (mem_range.2 hm))
  have hb : 0 ≤ 1 - β₁ ^ (q + 1) := sub_nonneg.2 (pow_le_one₀ h₁ h₁'.le)
  rw [tailA_eq_mul, ← mul_assoc]
  exact mul_nonneg (theta_mul_tailP_nonneg h₁ fun j hj hjp => h j (by have := mem_range.1 hq; omega) hjp)
    (div_nonneg (div_nonneg (sub_nonneg.2 h₁'.le) hb) (div_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)))

/-- A step all of whose gradients have `θ_j Σ_{q<j} tailA_q = 0` has seen no nonzero θ except the first one p. -/
private lemma eq_zero_of_flat {β₁ β₂ : ℝ} {θ : ℕ → ℝ} {p s : ℕ} (h₁ : 0 ≤ β₁) (h₁' : β₁ < 1) (h₂ : 0 ≤ β₂)
    (h₂' : β₂ < 1) (hp : θ p ≠ 0) (hpre : ∀ j < p, θ j = 0)
    (h : ∀ j ≤ s, θ j * ∑ q ∈ range j, tailA β₁ β₂ θ q = 0) : ∀ j ≤ s, j ≠ p → θ j = 0 := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hjs hjp
    by_contra hne
    rcases lt_or_gt_of_ne hjp with hlt | hgt
    · exact hne (hpre j hlt)
    · have hpos := theta_mul_tailSum_pos (β₂ := β₂) h₁ h₁' h₂ h₂' hp hpre
        (fun i hi hip => ih i hi (by omega) hip) hgt
      rw [(mul_eq_zero.1 (h j hjs)).resolve_left hne, mul_zero] at hpos
      exact lt_irrefl _ hpos

/-- The cumulative movement witness: with some nonzero input weight and some θ_q ≠ 0 (q < t), some initial readout
makes the limit pre-activation displacement after t Adam steps nonzero. Verifies the `non-lazy tensors`
desideratum's nondegeneracy witness for cumulative hidden-feature movement under Adam (one hidden layer, batch 1, one
repeated input with coordinate weights c_j = x_j/√d, large-pre-activation limit of the width-limit row `rsA`). -/
theorem exists_zLim_ne {η ε β₁ β₂ : ℝ} (θ : ℕ → ℝ) {d : ℕ} {c : Fin d → ℝ} {t : ℕ} (hc : ∃ j, c j ≠ 0)
    (hη : 0 < η) (hε : 0 < ε) (h₁ : 0 ≤ β₁) (h₁' : β₁ < 1) (h₂ : 0 < β₂) (h₂' : β₂ < 1)
    (hθ : ∃ q < t, θ q ≠ 0) : ∃ v₀, zLim η ε β₁ β₂ θ c v₀ t ≠ 0 := by
  classical
  have hex : ∃ q, θ q ≠ 0 := let ⟨q, _, hq⟩ := hθ; ⟨q, hq⟩
  -- p: the first nonzero gradient
  set p := Nat.find hex
  have hp : θ p ≠ 0 := Nat.find_spec hex
  have hpre : ∀ j < p, θ j = 0 := fun j hj => not_not.1 (Nat.find_min hex hj)
  have hpt : p < t := let ⟨_, hq, hne⟩ := hθ; lt_of_le_of_lt (Nat.find_min' hex hne) hq
  set flat := fun s => ∀ j ≤ s, θ j * ∑ q ∈ range j, tailA β₁ β₂ θ q = 0
  set a := fun s : ℕ => (1 - β₁) * tailP β₁ θ s / (1 - β₁ ^ (s + 1))
  set b := fun s : ℕ => Real.sqrt (tailD β₂ θ s) / Real.sqrt (1 - β₂ ^ (s + 1))
  set g := fun s v => -η * (mLim η β₁ β₂ θ 1 v (s + 1) / (1 - β₁ ^ (s + 1))) *
    kW c ε (Real.sqrt (nLim2 η β₁ β₂ θ 1 v (s + 1)) / Real.sqrt (1 - β₂ ^ (s + 1)))
  -- Fp: the flat terms continued analytically through v = 0 from the right
  set Fp := fun v => ∑ s ∈ range t, if flat s then -η * (a s * v) * kW c ε (b s * v) else g s v
  have hflat : ∀ s, flat s → ∀ v, g s v = -η * (a s * v) * kW c ε (b s * |v|) := fun s hs v => by
    obtain ⟨hm, hn⟩ := moments_of_flat (η := η) hs v
    simp only [g, a, b, hm, hn, Real.sqrt_mul' _ (sq_nonneg v), Real.sqrt_sq_eq_abs, mul_div_right_comm]
  have hF : ∀ v, zLim η ε β₁ β₂ θ c v t = ∑ s ∈ range t, g s v := fun v => zLim_eq η ε β₁ β₂ θ c v t
  have hright : ∀ v, 0 ≤ v → zLim η ε β₁ β₂ θ c v t = Fp v := fun v hv => by
    rw [hF]
    refine sum_congr rfl fun s _ => ?_
    split_ifs with hs
    · rw [hflat s hs, abs_of_nonneg hv]
    · rfl
  have hdiff : ∀ v, zLim η ε β₁ β₂ θ c v t - Fp v = ∑ s ∈ range t,
      if flat s then -η * (a s * v) * (kW c ε (b s * |v|) - kW c ε (b s * v)) else 0 := fun v => by
    rw [hF, ← sum_sub_distrib]
    refine sum_congr rfl fun s _ => ?_
    split_ifs with hs
    · rw [hflat s hs]
      ring
    · ring
  have hana : AnalyticAt ℝ Fp 0 := by
    refine Finset.analyticAt_fun_sum _ fun s _ => ?_
    by_cases hs : flat s
    · simp only [hs, ↓reduceIte]
      exact (analyticAt_const.mul (analyticAt_const.mul analyticAt_id)).mul
        ((kW_analyticAt (c := c) (y := b s * 0) fun j => by simp [hε]).comp_of_eq
          (analyticAt_const.mul analyticAt_id) rfl)
    · simp only [hs, ↓reduceIte, g]
      obtain ⟨hM, hN⟩ := moments_analyticAt η β₁ β₂ θ (s + 1) 0
      refine (analyticAt_const.mul (hM.div_const)).mul ((kW_analyticAt fun j => ?_).comp
        ((analyticAt_sqrt (nLim2_zero_pos hη h₂ h₂' hs)).comp_of_eq hN rfl).div_const)
      positivity
  rcases hana.eventually_eq_zero_or_eventually_ne_zero with h0 | hne
  · -- Fp vanishes near 0: on small v < 0 the displacement is the explicit difference, of the sign of -θ p
    have hden : ∀ᶠ v in 𝓝 (0 : ℝ), ∀ s ∈ range t, ∀ j, 0 < |c j| * (b s * v) + ε := by
      refine (eventually_all_finset _).2 fun s _ => eventually_all.2 fun j => ?_
      have : Tendsto (fun v => |c j| * (b s * v) + ε) (𝓝 0) (𝓝 ε) := by
        simpa using ((continuous_const.mul (continuous_const.mul continuous_id)).add continuous_const).tendsto
          (0 : ℝ) (f := fun v => |c j| * (b s * v) + ε)
      exact this.eventually (lt_mem_nhds hε)
    obtain ⟨v, ⟨hF0, hd⟩, hv⟩ :=
      (((h0.and hden).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Set.Iio (0 : ℝ)))).exists
    refine ⟨v, fun hz => ?_⟩
    have hv : v < 0 := hv
    have hsum := hdiff v
    rw [hz, hF0, sub_zero] at hsum
    have hpθ : ∀ s, flat s → 0 ≤ θ p * a s := fun s hs => by
      have := theta_mul_tailP_nonneg h₁ (eq_zero_of_flat h₁ h₁' h₂.le h₂' hp hpre hs)
      have hb : 0 ≤ 1 - β₁ ^ (s + 1) := sub_nonneg.2 (pow_le_one₀ h₁ h₁'.le)
      simp only [a, ← mul_div_assoc, mul_left_comm (θ p)]
      exact div_nonneg (mul_nonneg (sub_nonneg.2 h₁'.le) this) hb
    have hpflat : flat p := fun j hj => by
      rcases hj.lt_or_eq with hj | rfl
      · rw [hpre j hj, zero_mul]
      · rw [sum_eq_zero fun q hq => by
          rw [tailA_eq_mul, tailP_of_prefix_zero β₁ θ fun i hi => hpre i (by have := mem_range.1 hq; omega),
            hpre q (mem_range.1 hq), zero_mul], mul_zero]
    have hneg : θ p * ∑ s ∈ range t, (if flat s then -η * (a s * v) * (kW c ε (b s * |v|) - kW c ε (b s * v))
        else 0) < 0 := by
      rw [Finset.mul_sum]
      refine (sum_lt_sum (g := fun _ => (0 : ℝ)) (fun s hs => ?_) ⟨p, mem_range.2 hpt, ?_⟩).trans_eq (by simp)
      · split_ifs with hfs
        · have hbs : 0 ≤ b s := div_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
          have hk : kW c ε (b s * |v|) ≤ kW c ε (b s * v) :=
            kW_le (mul_le_mul_of_nonneg_left (le_abs_self v) hbs) (hd s hs)
          rw [show θ p * (-η * (a s * v) * (kW c ε (b s * |v|) - kW c ε (b s * v))) =
            (-η * v) * (θ p * a s) * (kW c ε (b s * |v|) - kW c ε (b s * v)) by ring]
          exact mul_nonpos_of_nonneg_of_nonpos (mul_nonneg (by nlinarith) (hpθ s hfs)) (by linarith)
        · simp
      · have hb1 : 0 < 1 - β₁ ^ (p + 1) := sub_pos.2 (pow_lt_one₀ h₁ h₁' p.succ_ne_zero)
        have ha : 0 < θ p * a p := by
          simp only [a, tailP_of_prefix_zero β₁ θ hpre]
          rw [show θ p * ((1 - β₁) * θ p / (1 - β₁ ^ (p + 1))) = (1 - β₁) * (θ p * θ p) / (1 - β₁ ^ (p + 1)) by ring]
          exact div_pos (mul_pos (sub_pos.2 h₁') (mul_self_pos.2 hp)) hb1
        have hbp : 0 < b p := by
          simp only [b, tailD_of_prefix_zero β₂ θ hpre]
          exact div_pos (Real.sqrt_pos.2 (mul_pos (sub_pos.2 h₂') (pow_pos (abs_pos.2 hp) 2 |>.trans_eq (sq_abs _))))
            (Real.sqrt_pos.2 (sub_pos.2 (pow_lt_one₀ h₂.le h₂' p.succ_ne_zero)))
        have hk : kW c ε (b p * |v|) < kW c ε (b p * v) :=
          kW_lt hc (by rw [abs_of_neg hv]; nlinarith) (hd p (mem_range.2 hpt))
        simp only [hpflat, ↓reduceIte]
        rw [show θ p * (-η * (a p * v) * (kW c ε (b p * |v|) - kW c ε (b p * v))) =
          (-η * v) * (θ p * a p) * (kW c ε (b p * |v|) - kW c ε (b p * v)) by ring]
        exact mul_neg_of_pos_of_neg (mul_pos (by nlinarith) ha) (by linarith)
    rw [← hsum, mul_zero] at hneg
    exact lt_irrefl _ hneg
  · -- Fp has no zeros near 0 but 0 itself: a small v > 0 works
    obtain ⟨v, hv0, hv⟩ := ((hne.filter_mono (nhdsWithin_mono (0 : ℝ) (s := Set.Ioi 0) fun x hx => ne_of_gt hx)).and
      (self_mem_nhdsWithin (s := Set.Ioi (0 : ℝ)))).exists
    exact ⟨v, by rw [hright v (le_of_lt hv)]; exact hv0⟩

/-- Without a nonzero θ_q (q < t) the limit displacement vanishes. -/
theorem zLim_eq_zero (η ε β₁ β₂ : ℝ) {θ : ℕ → ℝ} {d : ℕ} (c : Fin d → ℝ) (v₀ : ℝ) {t : ℕ}
    (h : ∀ q < t, θ q = 0) : zLim η ε β₁ β₂ θ c v₀ t = 0 := by
  refine sum_eq_zero fun s hs => sum_eq_zero fun j _ => ?_
  have : mLim η β₁ β₂ θ (c j) v₀ (s + 1) = 0 := sum_eq_zero fun i hi => by
    rw [h i (by have := mem_range.1 hs; have := mem_range.1 hi; omega)]
    ring
  simp [this]

/-! ### The large-row limits -/

variable {d : ℕ}

/-- As `R → ∞` the hidden second-moment root of coordinate `j` after `t` steps tends to `√nLim2` at
    `c_j = x_j/√d`. -/
theorem rsA_one_large_second_moment {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0) (hε : 0 ≤ ε) (hη : 0 ≤ η)
    (θ : ℕ → ℝ) (v₀ : ℝ)
    (hφ : Tendsto (fun z => φ z / z) atTop (𝓝 1)) (hφ' : Tendsto φ' atTop (𝓝 1)) (t : ℕ) (j : Fin d) :
    Tendsto (fun R => (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ (farRow x R v₀)).N j) atTop
      (𝓝 (Real.sqrt (nLim2 η β₁ β₂ θ (x j * (1 / Real.sqrt d)) v₀ t))) := by
  have h := tendsto_finsetSum (range t) fun s _ =>
    have hv := rsA_one_large_readout (φ' := φ') hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη θ v₀ hφ s
    have hZ := rsA_one_large_preactivation (φ := φ) (φ' := φ') hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε hη θ v₀ s
    ((((hv.const_mul (θ s)).mul (hφ'.comp hZ)).mul_const (x j * (1 / Real.sqrt d))).pow 2).const_mul
      ((1 - β₂) * β₂ ^ (t - 1 - s))
  simp only [mul_one] at h
  exact h.sqrt.congr fun R => (rsA_one_second_moment_sqrt φ φ' η ε β₁ β₂ x hβ₂ hβ₂' t θ (farRow x R v₀) j).symm

/-- As `R → ∞` the pre-activation displacement `Z_t − Z_0` of the row started at `farRow x R v₀` tends to `zLim`
    (coordinate weights `c_j = x_j/√d`). -/
theorem rsA_one_large_displacement {φ φ' : ℝ → ℝ} {η ε β₁ β₂ : ℝ} {x : Fin d → ℝ} (hx : x ≠ 0) (hβ₁ : 0 ≤ β₁)
    (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1) (hβ₁₂ : β₂ = 0 → β₁ = 0) (hε : 0 < ε) (hη : 0 ≤ η)
    (θ : ℕ → ℝ) (v₀ : ℝ)
    (hφ : Tendsto (fun z => φ z / z) atTop (𝓝 1)) (hφ' : Tendsto φ' atTop (𝓝 1)) (t : ℕ) :
    Tendsto (fun R => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) t θ (farRow x R v₀)).u x - R) atTop
      (𝓝 (zLim η ε β₁ β₂ θ (fun j => x j * (1 / Real.sqrt d)) v₀ t)) := by
  have h := tendsto_finsetSum (range t) fun s _ => tendsto_finsetSum univ fun j _ =>
    have hb : 0 < Real.sqrt (1 - β₂ ^ (s + 1)) :=
      Real.sqrt_pos.2 (sub_pos.2 (pow_lt_one₀ hβ₂ hβ₂' s.succ_ne_zero))
    (((((rsA_one_large_limit hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε.le hη θ v₀ hφ hφ' (s + 1) j).div_const
      (1 - β₁ ^ (s + 1))).div (((rsA_one_large_second_moment hx hβ₁ hβ₁' hβ₂ hβ₂' hβ₁₂ hε.le hη θ v₀ hφ hφ' (s + 1)
        j).div_const _).add_const ε) (add_pos_of_nonneg_of_pos (div_nonneg (Real.sqrt_nonneg _) hb.le) hε).ne'
          ).const_mul η).neg.const_mul (x j * (1 / Real.sqrt d)))
  refine h.congr fun R => ?_
  have hsum := Finset.sum_range_sub (fun s => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ => x) s θ (farRow x R v₀)).u x) t
  rw [(rsA_one_large_init φ φ' η ε β₁ β₂ hx θ v₀ R).1] at hsum
  rw [← hsum]
  refine sum_congr rfl fun s _ => ?_
  rw [(rsA_one_step φ φ' η ε β₁ β₂ x s θ (farRow x R v₀)).2, Finset.mul_sum]
  exact sum_congr rfl fun j _ => by simp only [Pi.div_apply]; ring

end TensorEngine.Programs.Training
