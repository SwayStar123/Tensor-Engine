import TensorEngine.Proofs.BorelFeedback.VarDim.BalancedLocal

open Set Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {R : ℝ}

/-- A constant zero-pivot pattern on the ratio box. -/
def ConstantZeros (K : ℕ) (R : ℝ) : Prop :=
  ∀ a ∈ ratioBox R, ∀ b ∈ ratioBox R, ∀ k < K,
    P.pivot (P.balanced a) k = 0 ↔ P.pivot (P.balanced b) k = 0

/-- Population zero coefficients, Stein coefficients and innovation variances are continuous. -/
def SeedContinuity (K : ℕ) (R : ℝ) : Prop :=
  ∀ k < K, ContinuousOn (fun r => P.coef (P.balanced r) k) (ratioBox R) ∧
    ContinuousOn (fun r => P.stein (P.balanced r) k) (ratioBox R) ∧
    ContinuousOn (fun r => P.pivot (P.balanced r) k) (ratioBox R)

/-- A dependent family of linear surrogates compared entrywise on the ambient prefix. -/
def SurrogateContinuity (K : ℕ) (R : ℝ) : Prop :=
  ∀ k ≤ K, ContinuousOn (fun r (j a : Fin k) =>
    if P.pivot (P.balanced r) j = 0 ∧ a.val ∈ P.keep (P.balanced r) j (cls P.mat P.tr j) then
      P.coef (P.balanced r) j a else 0) (ratioBox R)

/-- A fixed event can be used whenever the zero-pivot pattern is fixed. -/
lemma rank_event_constant (hz : ConstantZeros P K R) (ha : a ∈ ratioBox R) (hb : b ∈ ratioBox R) :
    ∀ n, P.rankEvent (P.balanced a) .source n K = P.rankEvent (P.balanced b) .source n K := by
  sorry

/-- Weighted L¹ continuity of innovation densities and H2(b) cutoffs give population continuity even on null events. -/
lemma restricted_population_continuity (hz : ConstantZeros P K R)
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hf : ∀ r ∈ ratioBox R, P.zeroOsc (P.balanced r) (P.classTest c f)) :
    CentersContinuous P (ratioBox R) P.balanced c f ∧ SeedContinuity P K R ∧ SurrogateContinuity P K R := by
  sorry

/-- Union bounds for the fixed-rank event yield the unconditional corollaries with the right complement hypothesis. -/
def RankBoxCorollaries (A : ∀ n : PosProfile C, Set (Draw M n)) : Prop :=
  (Rate (Filter.principal (widthBox R)) (fun n => matsLaw M (Width n) (A n)ᶜ) →
    BoxTails P R c f (allDraws M)) ∧
  ∀ n : ℕ → PosProfile C, (∀ j, n j ∈ widthBox R) → Tendsto (fun j => minDim (n j).1) atTop atTop →
    Tendsto (fun j => matsLaw M (Width (n j)) (A (n j))ᶜ) atTop (𝓝 0) →
    InProbability P .source c f n (fun j => P.balanced (minimumRatios (n j).1))

lemma restricted_box_corollaries {A : ∀ n : PosProfile C, Set (Draw M n)} (h : BoxTails P R c f A) :
    RankBoxCorollaries P c f (R := R) A := by
  sorry

/-- P449 6.4: fixed-pattern continuity independent of the probability of the fixed rank event. -/
theorem vardim_rank_box {a : C → ℝ} (ha : a ∈ ratioBox R) (hz : ConstantZeros P K R)
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hf : ∀ r ∈ ratioBox R, P.zeroOsc (P.balanced r) (P.classTest c f)) :
    CentersContinuous P (ratioBox R) P.balanced c f ∧ SeedContinuity P K R ∧ SurrogateContinuity P K R ∧
    BoxTails P R c f (fun n => P.rankEvent (P.balanced a) .source n K) ∧
    BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1))
      (fun n => P.rankEvent (P.balanced a) .source n K) ∧
    RankBoxCorollaries P c f (R := R) (fun n => P.rankEvent (P.balanced a) .source n K) := by
  obtain ⟨hc,hs,hA⟩ := restricted_population_continuity P c f hz h hf
  have hl r (hr : r ∈ ratioBox R) :
      P.Tails (comap (fun n : PosProfile C => minimumRatios n.1) (𝓝 r))
        .source K c f (fun _ => P.balanced r) (fun n => P.rankEvent (P.balanced a) .source n K) := by
    have h₀ := (vardim_rank_local.{u} (fun b => zero_lt_one.trans_le (hr.1 b).1) (h r hr) (hf r hr)).1
    have he := funext (rank_event_constant P hz hr ha)
    simpa only [LocalTails, normalise_eq (fun b => (hr.1 b).1) hr.2, he] using h₀
  have ht := moving_of_local P .source c f (balanced_geometry (C := C) R).1
    (balanced_geometry (C := C) R).2.1 hc hl
  exact ⟨hc, hs, hA, ht, box_as_of_tails.{u} P .source c f ht, restricted_box_corollaries P c f ht⟩

/-- Lower floor approximation stays inside a nonintegral ratio box. -/
def floorProfile (r : C → ℝ) (hr : ∀ b, 1 ≤ r b) (j : ℕ) : PosProfile C :=
  ⟨fun b => ⌊((j + 1 : ℕ) : ℝ) * r b⌋₊, fun b =>
    Nat.floor_pos.2 (by have hj : (1 : ℝ) ≤ ((j + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos j
                        nlinarith [mul_nonneg (sub_nonneg.mpr hj) (sub_nonneg.mpr (hr b)), hr b])⟩

/-- Local domination by reference rank events within the box. -/
def DominatesLocally (A : ∀ n : PosProfile C, Set (Draw M n)) (K : ℕ) (R : ℝ) : Prop :=
  ∀ a ∈ ratioBox R, ∃ U ∈ 𝓝 a,
    Tendsto (fun n : PosProfile C => matsLaw M (Width n) (A n \ P.rankEvent (P.balanced a) .source n K))
      (comap (fun n : PosProfile C => minDim n.1) atTop ⊓
        Filter.principal (widthBox R ∩ {n | minimumRatios n.1 ∈ U})) (𝓝 0)

/-- The common event has nonvanishing probability along every interior floor approximation. -/
def FloorNonvanishing (A : ∀ n : PosProfile C, Set (Draw M n)) (R : ℝ) : Prop :=
  ∀ r, ∀ hr : r ∈ ratioBox R, ∃ η : ℝ≥0∞, 0 < η ∧ ∀ᶠ j in atTop,
    let n := floorProfile r (fun b => (hr.1 b).1) j
    η ≤ matsLaw M (Width n) (A n)

/-- Along the floor profiles, a mismatching determinant contradicts domination and positive mass. -/
lemma rank_zero_clopen (A : ∀ n : PosProfile C, Set (Draw M n)) (hm : ∀ n, MeasurableSet (A n))
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hd : DominatesLocally P A K R) (hn : FloorNonvanishing A R) :
    ∀ k < K, ConstantZeros P k R →
      IsClopen {r : ↥(ratioBox (C := C) R) | P.pivot (P.balanced r.val) k = 0} := by
  sorry

/-- The nonempty balanced ratio box is connected by segments to the all-one ratio. -/
lemma balanced_preconnected (R : ℝ) : IsPreconnected (ratioBox (C := C) R) := by
  sorry

/-- Clopen strata on the connected box give constancy by induction over the prefix. -/
lemma rank_constant_from_clopen (hc : IsPreconnected (ratioBox (C := C) R))
    (h : ∀ k < K, ConstantZeros P k R →
      IsClopen {r : ↥(ratioBox (C := C) R) | P.pivot (P.balanced r.val) k = 0}) :
    ConstantZeros P K R := by
  sorry

/-- P449 6.5: nonvanishing dominating events force a common zero-pivot pattern. -/
theorem vardim_dominating_rank_rigidity (A : ∀ n : PosProfile C, Set (Draw M n)) (hm : ∀ n, MeasurableSet (A n))
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hd : DominatesLocally P A K R) (hn : FloorNonvanishing A R) :
    ConstantZeros P K R :=
  rank_constant_from_clopen P (balanced_preconnected R) (rank_zero_clopen P A hm h hd hn)

end TensorEngine.BorelFeedback.VarDim
