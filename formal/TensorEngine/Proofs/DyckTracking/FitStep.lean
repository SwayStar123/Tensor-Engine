/- One fitted step: the mean is the feature times an affine cube coordinate and the std an affine cube coordinate, with
   transition weights the floor span (`PathCompare.lean`'s enlarged weights). -/
import TensorEngine.Proofs.DyckTracking.ChainLaw
import TensorEngine.Proofs.DyckTracking.Link
import TensorEngine.Proofs.DyckTracking.PathCompare

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t p : ℕ} {U : Usage C M L}
  {N : ι → PosProfile C} {ρ : ι → ℝ} {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p}

variable (U N) in
/-- The fitted floor span of a profile: the enlarged transition weights `bw`, through the floors `fl`. -/
abbrev fitWeights (fl : ι → C → ℝ) : ι → ℕ → ℕ → ℝ := fun i => floorSpan U (fl i) (N i)

omit [Fintype C] [DecidableEq C] [Nonempty C] in
/-- The mean, the polynomial growth and the std of a step of a chain are what a measurable polynomial chain needs. -/
lemma PStep.bounds {bw : ι → ℕ → ℕ → ℝ} {Λ : ∀ k : ℕ, ι → Param p → Measure (Row k)}
    (H : PStep U ρ bw Λ Mn Sd k) (i : ι) {x : Param p} (hx : inside x) :
    Measurable (fun u => Mn k i u (base p) x) ∧
      (∃ A d, 0 ≤ A ∧ ∀ u, |Mn k i u (base p) x| ≤ A * (1 + ‖u‖) ^ d) ∧ 0 ≤ Sd k i (base p) x := by
  obtain ⟨d, V, l, S, -, -, -, -, H⟩ := H
  have hc := H.osc_at hx i
  exact ⟨hc.meas, ⟨V i, d, hc.nonneg, hc.growth⟩, (H.scale_bounds hx i).1⟩

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma floorSpan_single {fl : C → ℝ} {n : PosProfile C} (hk : U.partners k = {t}) (j : ℕ) :
    floorSpan U fl n k j = (U.refocusSum n k t + fl (U.skeleton.outputClass k)) * touched U t j := by
  simp only [floorSpan, transferWith, hk, sum_singleton, touched]
  split_ifs <;> simp

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma floorSpan_none {fl : C → ℝ} {n : PosProfile C} (hk : U.partners k = ∅) (j : ℕ) :
    floorSpan U fl n k j = 0 := by
  simp [floorSpan, transferWith, hk]

omit [Fintype C] [Nonempty C] in
lemma feature_first (hk : t = k) (θ : Row L) : feature U k t θ = 0 := by
  funext u
  simp [feature, hk]

omit [Fintype C] [DecidableEq C] [Nonempty C] in
/-- A link of a coordinate without partners is the coordinate itself. -/
lemma Link.eq_of_partners_empty (ht : Link U k t) (he : U.partners k = ∅) : t = k := by
  rcases ht with ⟨rfl, _⟩ | ht
  · rfl
  · exact (notMem_empty _ (he ▸ U.mem_partners.mpr ht)).elim

section Step

variable (h : Admissible U K) (hk : k < K) (ht : Link U k t) {fl : ι → C → ℝ} {lc lr qc qr : ι → ℝ} {κ κ' : Fin p}
include h hk ht

omit [Fintype C] [Nonempty C] in
/-- The mean jet, rescaled to the floor span: the amplitude times the cube radius stays controlled. -/
lemma fit_osc (h1 : ∀ i, 1 ≤ ρ i) (hρ : ∀ i, size U K (N i) ≤ ρ i) (hfl : ∀ i c, 0 < fl i c)
    (hfl1 : ∀ i c, fl i c ≤ 1) {Fe : ι → Row k → Jet p} {V₀ : ι → ℝ} {d : ℕ} (hV₀ : Ctl ρ V₀)
    (hF : ∀ i, POsc (V₀ i) d (fun _ => touched U t) (Fe i))
    (hz : U.partners k = ∅ → ∀ i u a x, Fe i u a x = 0)
    (hmean : ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, |lc i| + |lr i| ≤
      B * ρ i ^ c * (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k))) :
    ∃ V : ι → ℝ, (∀ i, POsc (V i) d (fun _ => fitWeights U N fl i k) fun u => mulJ (Fe i u) (affJ κ (lc i) (lr i))) ∧
      Ctl ρ V := by
  rcases (U.partners k).eq_empty_or_nonempty with he | ⟨r, hr⟩
  · refine ⟨fun _ => 0, fun i => ?_, Ctl.const ρ 0⟩
    have hf : ∀ u, mulJ (Fe i u) (affJ κ (lc i) (lr i)) = 0 := fun u => by
      have : Fe i u = 0 := funext fun a => funext fun x => hz he i u a x
      rw [this, mulJ_zero_left]
    have hw : (fun _ : Mask p => fitWeights U N fl i k) = fun _ _ => 0 := funext fun _ => funext fun j => by
      rw [fitWeights, floorSpan_none he]
    simp only [hf, hw]
    exact POsc.zero (fun _ _ => le_rfl) fun _ _ _ _ => le_rfl
  · have ho : U.Opp t k := by
      rcases ht with ⟨rfl, he'⟩ | ht
      · exact (notMem_empty _ (he' ▸ hr)).elim
      · exact ht
    have hp := partner_unique U h.simple hk ho
    obtain ⟨B, c, hB, hb⟩ := hmean
    have hκ i : 0 < U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k) :=
      add_pos_of_nonneg_of_pos (refocus_nonneg U _ _ _) (hfl _ _)
    have hκρ i : U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k) ≤ 2 * ρ i :=
      add_le_add ((refocusSum_le_size hk ho.1).trans (hρ i)) (hfl1 _ _) |>.trans (by linarith [h1 i])
    have hbound i : |max 1 (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k))⁻¹ *
        (|lc i| + |lr i|)| ≤ (2 * B) * ρ i ^ (c + 1) := by
      have hρ0 : 0 < ρ i := zero_lt_one.trans_le (h1 i)
      have hm : max 1 (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k))⁻¹ *
          (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k)) ≤ 2 * ρ i := by
        rw [max_mul_of_nonneg _ _ (hκ i).le, one_mul, inv_mul_cancel₀ (hκ i).ne']
        exact max_le (hκρ i) (by linarith [h1 i])
      have hmx : 0 ≤ max 1 (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k))⁻¹ :=
        zero_le_one.trans (le_max_left _ _)
      rw [abs_of_nonneg (by positivity)]
      calc _ ≤ max 1 (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k))⁻¹ *
            (B * ρ i ^ c * (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k))) :=
            mul_le_mul_of_nonneg_left (hb i) hmx
        _ = B * ρ i ^ c * (max 1 (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k))⁻¹ *
            (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k))) := by ring
        _ ≤ B * ρ i ^ c * (2 * ρ i) := mul_le_mul_of_nonneg_left hm (by positivity)
        _ = (2 * B) * ρ i ^ (c + 1) := by ring
    refine ⟨fun i => 2 ^ p * V₀ i * (max 1 (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k))⁻¹ *
      (|lc i| + |lr i|)), fun i => ?_, ((Ctl.const ρ (2 ^ p)).mul h1 hV₀).mul h1 ⟨2 * B, c + 1, by positivity, hbound⟩⟩
    have hP := (hF i).reweight (hκ i)
    have hw : (fun j => (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k)) * touched U t j) =
        fitWeights U N fl i k := by
      funext j
      rw [fitWeights, floorSpan_single hp]
    rw [hw] at hP
    have := hP.mulJ_right (JReg.affJ κ (lc i) (lr i)) (measurable_affJ κ (lc i) (lr i))
      (fun a x hx => abs_affJ_le κ (lc i) (lr i) a hx)
    convert this using 1
    ring

omit [Fintype C] [Nonempty C] in
/-- One fitted step is a parametrised transition, live on a std cube bounded below or dead on a null cube. -/
theorem pstep_affine (h1 : ∀ i, 1 ≤ ρ i) (hρ : ∀ i, size U K (N i) ≤ ρ i) (hfl : ∀ i c, 0 < fl i c)
    (hfl1 : ∀ i c, fl i c ≤ 1) {Fe : ι → Row k → Jet p} {V₀ : ι → ℝ} {d : ℕ} (hd : 1 ≤ d) (hV₀ : Ctl ρ V₀)
    (hF : ∀ i, POsc (V₀ i) d (fun _ => touched U t) (Fe i))
    (hFz : U.partners k = ∅ → ∀ i u a x, Fe i u a x = 0)
    (hMn : ∀ i, Mn k i = fun u => mulJ (Fe i u) (affJ κ (lc i) (lr i)))
    (hSd : ∀ i, Sd k i = affJ κ' (qc i) (qr i))
    (hmean : ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, |lc i| + |lr i| ≤
      B * ρ i ^ c * (U.refocusSum (N i) k t + fl i (U.skeleton.outputClass k)))
    (hstd : (∃ l S : ι → ℝ, Ctl ρ S ∧ (Ctl ρ fun i => (l i)⁻¹) ∧
        ∀ i, 0 < l i ∧ l i ≤ qc i ∧ l i ≤ qc i + qr i ∧ |qc i| + |qr i| ≤ S i) ∨
      ∀ i, lc i = 0 ∧ lr i = 0 ∧ qc i = 0 ∧ qr i = 0)
    (hprev : ∀ j < k, PStep U ρ (fitWeights U N fl) (chainLaw Mn Sd) Mn Sd j) :
    PStep U ρ (fitWeights U N fl) (chainLaw Mn Sd) Mn Sd k := by
  obtain ⟨V, hosc, hV⟩ := fit_osc h hk ht h1 hρ hfl hfl1 (κ := κ) (lc := lc) (lr := lr) hV₀ hF hFz hmean
  have hosc' i : POsc (V i) d (fun _ => fitWeights U N fl i k) (Mn k i) := by
    rw [hMn i]
    exact hosc i
  have hz : U.partners k = ∅ → ∀ i u a x, Mn k i u a x = 0 := fun he i u a x => by
    have : Fe i u = 0 := funext fun a => funext fun x => hFz he i u a x
    simp [hMn i, this, mulJ_zero_left]
  have hb : ∀ i x, inside x → Measurable (fun u => Mn k i u (base p) x) ∧
      (∃ A d, 0 ≤ A ∧ ∀ u, |Mn k i u (base p) x| ≤ A * (1 + ‖u‖) ^ d) ∧ 0 ≤ Sd k i (base p) x := by
    intro i x hx
    have hP := (hosc' i).at (base p) hx
    have hS0 : 0 ≤ Sd k i (base p) x := by
      rcases hstd with ⟨l, S, _, _, hl⟩ | hd0
      · rw [hSd i]
        exact ((hl i).1.le).trans (le_affJ_base (hl i).2.1 (hl i).2.2.1 hx)
      · rw [hSd i, (hd0 i).2.2.1, (hd0 i).2.2.2]
        simp [affJ_base]
    exact ⟨hP.meas, ⟨_, d, hP.nonneg, hP.growth⟩, hS0⟩
  have hpoly : ∀ i x, inside x → PolyMoments (chainLaw Mn Sd (k+1) i x) := by
    intro i x hx
    have hbj : ∀ j < k + 1, Measurable (fun u => Mn j i u (base p) x) ∧
        (∃ A d, 0 ≤ A ∧ ∀ u, |Mn j i u (base p) x| ≤ A * (1 + ‖u‖) ^ d) ∧ 0 ≤ Sd j i (base p) x := fun j hj => by
      rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      · exact (hprev j hj).bounds i hx
      · exact hb i x hx
    exact polyMoments_chainLaw i (k+1) (fun j hj => (hbj j hj).1) (fun j hj => (hbj j hj).2.1)
      fun j hj => (hbj j hj).2.2
  rcases hstd with ⟨l, S, hS, hl, hlS⟩ | hd0
  · exact ⟨d, V, l, S, hV, hS, hl, hz,
      PTransition.affine hd hosc' hSd
        (fun i => (hlS i).1) (fun i => (hlS i).2.1) (fun i => (hlS i).2.2.1) (fun i => (hlS i).2.2.2) hpoly⟩
  · refine ⟨d, fun _ => 0, fun _ => 1, fun _ => 0, Ctl.const ρ 0, Ctl.const ρ 0, Ctl.const ρ 1⁻¹, hz, ?_⟩
    have hm0 i : Mn k i = 0 := by
      funext u a x
      rw [hMn i, (hd0 i).1, (hd0 i).2.1]
      have e : affJ κ 0 0 = (0 : Jet p) := by
        funext a x
        simp [affJ]
      show mulJ (Fe i u) (affJ κ 0 0) a x = 0
      rw [e, mulJ_zero_right]
      rfl
    exact { mean := fun i => by
              rw [hm0 i]
              exact POsc.zero (hosc' i).weights (hosc' i).mono
            degree := hd
            low_pos := fun _ => one_pos
            scale_nonneg := fun _ => le_rfl
            branch := .inr ⟨fun i u a x => by
              rw [hm0 i]
              rfl, fun i a x => by
              rw [hSd i, (hd0 i).2.2.1, (hd0 i).2.2.2]
              simp [affJ]⟩
            next := fun _ _ _ => rfl
            poly := hpoly }

end Step

section Steps

variable {tt : ℕ → ℕ} {fl : ι → C → ℝ} {lc lr qc qr : ℕ → ι → ℝ} {κ κ' : ℕ → Fin p} {Fe : ∀ j : ℕ, ι → Row j → Jet p}

omit [Fintype C] [Nonempty C] in
/-- Every step of the fitted chain is a parametrised transition. -/
theorem psteps_affine (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j)) (h1 : ∀ i, 1 ≤ ρ i)
    (hρ : ∀ i, size U K (N i) ≤ ρ i) (hfl : ∀ i c, 0 < fl i c) (hfl1 : ∀ i c, fl i c ≤ 1)
    (hjet : ∀ j < K, ∃ (V₀ : ι → ℝ) (d : ℕ), 1 ≤ d ∧ Ctl ρ V₀ ∧ ∀ i, POsc (V₀ i) d (fun _ => touched U (tt j)) (Fe j i))
    (hFz : ∀ j < K, U.partners j = ∅ → ∀ i u a x, Fe j i u a x = 0)
    (hMn : ∀ j < K, ∀ i, Mn j i = fun u => mulJ (Fe j i u) (affJ (κ j) (lc j i) (lr j i)))
    (hSd : ∀ j < K, ∀ i, Sd j i = affJ (κ' j) (qc j i) (qr j i))
    (hmean : ∀ j < K, ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ i, |lc j i| + |lr j i| ≤
      B * ρ i ^ c * (U.refocusSum (N i) j (tt j) + fl i (U.skeleton.outputClass j)))
    (hstd : ∀ j < K, (∃ l S : ι → ℝ, Ctl ρ S ∧ (Ctl ρ fun i => (l i)⁻¹) ∧
        ∀ i, 0 < l i ∧ l i ≤ qc j i ∧ l i ≤ qc j i + qr j i ∧ |qc j i| + |qr j i| ≤ S i) ∨
      ∀ i, lc j i = 0 ∧ lr j i = 0 ∧ qc j i = 0 ∧ qr j i = 0) :
    ∀ k ≤ K, ∀ j < k, PStep U ρ (fitWeights U N fl) (chainLaw Mn Sd) Mn Sd j := by
  intro k
  induction k with
  | zero => exact fun _ j hj => (Nat.not_lt_zero _ hj).elim
  | succ k ih =>
    intro hk j hj
    have hkK : k < K := hk
    have hprev := ih hkK.le
    rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
    · exact hprev j hj
    · obtain ⟨V₀, d, hd, hV₀, hF⟩ := hjet j hkK
      exact pstep_affine h hkK (htt _ hkK) h1 hρ hfl hfl1 hd hV₀ hF (hFz j hkK) (hMn _ hkK) (hSd _ hkK) (hmean _ hkK)
          (hstd _ hkK) hprev

end Steps

end TensorEngine.DyckTracking
