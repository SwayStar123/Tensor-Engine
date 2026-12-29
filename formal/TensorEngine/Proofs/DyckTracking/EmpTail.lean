/- A stopped tracking theorem. Only finite, predictable matrix and moment
   checks occur in the event; no null-support or kernel-matching check. -/
import TensorEngine.Proofs.DyckTracking.EmpControl
import TensorEngine.Proofs.DyckTracking.EmpSupport

open MeasureTheory ProbabilityTheory Finset Filter Real Matrix
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k r q s : ℕ}
  {R : WithTop ℝ} {U : Usage C M 0} {x : Sample U K R k} {A H η B l : ℝ} {a : C}

local notation "outC" => U.skeleton.outputClass k

/-- Prefix diagnostics for a fixed moment order. The two determinants are
for the retained empirical Grams. No condition is imposed on the noise
scale or fitted coefficients of a discarded instruction. -/
structure Check (x : Sample U K R k) (r : ℕ) (l B H : ℝ) : Prop where
  same : IsUnit (gramOn (inputCols x) (prev U x.i.val k)).det
  opposite : IsUnit (gramOn (inputCols x) (basisAt U x.i.val k)).det
  live : pivot U x.i.val k ≠ 0 → sigma x ∈ Set.Icc l B ∧
    (∀ j, |sameCoeff x j| ≤ B) ∧ (∀ j, |crossCoeff x j| ≤ B)
  leverage : ∀ j, restrictP x j j ≤ H / √(width x.i outC)
  moment : ∑ j, sizeAt x j ^ r ≤ width x.i outC * H

def Checks (r : ℕ) (l B H : ℝ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | _+1, x => Checks r l B H x.prev ∧ Check x.prev r l B H

lemma Check.rank (hc : Check x r l B H) (hl : 0 < l) (hw : ⌈(2*H)^2⌉₊ ≤ least x.i) : Rank x := by
  refine ⟨hc.same, hc.opposite, fun hp =>
    ⟨hl.trans_le (hc.live hp.ne').1.1, fun j => (hc.leverage j).trans ?_⟩⟩
  have hh : 2*H ≤ √(width x.i outC) := (le_abs_self _).trans ((sqrt_sq_eq_abs _).symm.trans_le
    (sqrt_le_sqrt ((Nat.le_ceil _).trans (Nat.cast_le.mpr (hw.trans (minDim_le _ _))))))
  rw [div_le_iff₀ (sqrt_pos.mpr (width_pos _ _))]
  linarith

theorem checks_ae (h : FreeReusable U K) (hk : k ≤ K) (i : Region U K R)
    (hA : 0 ≤ A) (hl : 0 < l) (hH : 0 ≤ H) (hη : 0 < η) (hw : cutoff A H η q ≤ least i)
    (s : ℕ) (a : C) (B : ℝ) :
    ∀ᵐ e ∂seedLaw i k, let y : Sample U K R k := ⟨i,e⟩
      Checks (q*(4*s+4)) l B H y →
        Ranked y ∧ Boxed l B y ∧ Safe a s q A (momentBound A H q (4*s+4)) η y := by
  induction k with
  | zero => exact ae_of_all _ fun _ _ => ⟨trivial, trivial, trivial⟩
  | succ k ih =>
    have hs := ranked_support h i (Nat.le_of_succ_le hk)
    filter_upwards [init_ae (ih (Nat.le_of_succ_le hk)), init_ae (hs.basis h hk)] with e hprev hstep
    intro y hc
    obtain ⟨hp, ht⟩ := hc
    obtain ⟨hr, hb, hg⟩ := hprev hp
    have hr' := ht.rank hl ((le_max_left _ _).trans hw)
    obtain ⟨hb', hd⟩ := hstep hr hr'
    have hctrl : Control y.prev (q*(4*s+4)) H := ⟨hb', ht.leverage, ht.moment⟩
    exact ⟨⟨hr, hr'⟩, ⟨⟨ht.live, fun h0 => hb'.discard (hd h0)⟩, hb⟩,
      ⟨fun _ => hctrl.guard hA hH hη hw, hg⟩⟩

/-- On all seeds passing the prefix diagnostics, a polynomial-growth Borel
test of the actual rows concentrates about the fully frozen recursion at the
class floor, to every tail order. This does not estimate the probability of
diagnostic failure or the drift of the frozen law from the population law. -/
theorem frozen_tracking (h : FreeReusable U K) (hk : k ≤ K) {f : Row k → ℝ}
    (hm : Measurable f) (hp : PolyBounded f) (hr : Reads U a f)
    (hl : 0 < l) (hB : 0 < B) (s : ℕ) :
    ∃ r : ℕ, ∀ H η : ℝ, 0 ≤ H → 0 < η → ∃ (N : ℕ) (D : ℝ), 0 ≤ D ∧
      ∀ i : Region U K R, N ≤ least i →
        seedLaw i k {e | let y : Sample U K R k := ⟨i,e⟩
          Checks r l B H y ∧ η * floorScale i a ≤ |emp y a f - frozen y f|} ≤
          ENNReal.ofReal (D / (least i : ℝ)^s) := by
  obtain ⟨A, q, hA, ht⟩ := fitted_tail (R := R) h hk hl hB (Nice.fixed hm hp)
    (a := a) (fun z _ => by simpa only [constJ_base] using hr)
  refine ⟨q*(4*s+4), fun H η hH hη => ?_⟩
  let ε := η / (2*k+1)
  have he : 0 < ε := by
    unfold ε
    positivity
  let Mo := momentBound A H q (4*s+4)
  let D := boundedCost (dim K) (2*s) / ε^(4*s) + tailCost (dim K) * Mo / ε^2
  refine ⟨cutoff A H ε q, k * |D|, by positivity, fun i hi => ?_⟩
  have hsmall : (k : ℝ) * (2 * (ε * floorScale i a)) < η * floorScale i a := by
    have hle : (k : ℝ) * 2 * ε < η := by
      unfold ε
      rw [← mul_div_assoc, div_lt_iff₀ (by positivity)]
      nlinarith
    simpa only [mul_assoc] using mul_lt_mul_of_pos_right hle (floor_pos i a)
  refine le_trans ?_ ((ht i ε he s Mo).trans ?_)
  · refine measure_mono_ae ?_
    filter_upwards [checks_ae h hk i hA hl hH he hi s a B] with e hgood
    rintro ⟨hc, hbad⟩
    obtain ⟨_, hb, hs⟩ := hgood hc
    refine ⟨hb, hs, ?_⟩
    simpa only [constJ_base] using hsmall.trans_le hbad
  · rw [mul_div_assoc, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
    exact mul_le_mul_right (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right
      (le_abs_self D) (by positivity))) _

end TensorEngine.DyckTracking.Empirical
