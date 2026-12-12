import TensorEngine.Proofs.BorelFeedback.VarDim.RankZeroLocal
import Mathlib.Analysis.Convex.PathConnected
import Mathlib.Topology.Connected.Clopen
import TensorEngine.Proofs.BorelFeedback.VarDim.BalancedLocal
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenMoments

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

private lemma keep_eq_of_earlier_zeros {a b : C → ℝ} {k : ℕ} (hk : k < K)
    (hA : RestrictedHyp P (P.balanced a) K) (hB : RestrictedHyp P (P.balanced b) K)
    (hz : ∀ j < k, P.pivot (P.balanced a) j = 0 ↔ P.pivot (P.balanced b) j = 0)
    (w : Fin (2*M)) : P.keep (P.balanced a) k w = P.keep (P.balanced b) k w := by
  have hA' := valid_jointBorel (q := .restricted) hA
  have hB' := valid_jointBorel (q := .restricted) hB
  have hpos (r : C → ℝ) (j : ℕ) : 0 < P.pivot (P.balanced r) j ↔ P.pivot (P.balanced r) j ≠ 0 :=
    ⟨fun hp => hp.ne',fun hn => lt_of_le_of_ne (integral_nonneg fun _ => sq_nonneg _) hn.symm⟩
  ext j
  rw [mem_keep_iff_positive hA' (fun i hi => restricted_frozen_growth hA hi) hk,
    mem_keep_iff_positive hB' (fun i hi => restricted_frozen_growth hB hi) hk]
  constructor
  · rintro ⟨hj,hw,hp⟩
    exact ⟨hj,hw,(hpos b j).2 (fun hzb => (hpos a j).1 hp ((hz j hj).2 hzb))⟩
  · rintro ⟨hj,hw,hp⟩
    exact ⟨hj,hw,(hpos a j).2 (fun hza => (hpos b j).1 hp ((hz j hj).1 hza))⟩

/-- A fixed event can be used when the zero pattern and the retained-basis moment requirements hold. -/
lemma rank_event_constant {a b : C → ℝ} (hz : ConstantZeros P K R) (ha : a ∈ ratioBox R) (hb : b ∈ ratioBox R)
    (hA : RestrictedHyp P (P.balanced a) K) (hB : RestrictedHyp P (P.balanced b) K) :
    ∀ n, P.rankEvent (P.balanced a) .source n K = P.rankEvent (P.balanced b) .source n K := by
  have hkeep (k : ℕ) (hk : k < K) := keep_eq_of_earlier_zeros P hk hA hB
    (fun j hj => hz a ha b hb j (hj.trans hk))
  intro n
  ext W
  constructor
  · intro he j hj hzb
    have H := he j hj ((hz a ha b hb j hj).2 hzb)
    rw [hkeep j hj] at H
    exact H
  · intro he j hj hza
    have H := he j hj ((hz a ha b hb j hj).1 hza)
    rw [← hkeep j hj] at H
    exact H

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
  let centre (n : PosProfile C) := P.balanced (minimumRatios n.1)
  let bad (ε : ℝ) (n : PosProfile C) : Set (Draw M n) :=
    {W | ε ≤ |P.average .source n c f W - P.realLimit (centre n) c f| ∨
      ε ≤ ‖P.parameters .source n K W - (P.pop (centre n) K).θ‖}
  have hsplit (ε : ℝ) (n : PosProfile C) :
      matsLaw M (Width n) (bad ε n) ≤
        matsLaw M (Width n) (A n ∩ bad ε n) + matsLaw M (Width n) (A n)ᶜ := by
    refine (measure_mono ?_).trans (measure_union_le _ _)
    intro x hx
    by_cases hxa : x ∈ A n
    · exact Or.inl ⟨hxa,hx⟩
    · exact Or.inr hxa
  constructor
  · intro hb ε hε s
    obtain ⟨D,hD,hd⟩ := h ε hε s
    obtain ⟨D',hD',hd'⟩ := hb s
    refine ⟨D+D',ENNReal.add_ne_top.2 ⟨hD,hD'⟩, ?_⟩
    filter_upwards [hd,hd'] with n hn hn'
    rw [ENNReal.add_div]
    simpa only [allDraws, Set.univ_inter] using (hsplit ε n).trans (add_le_add hn hn')
  · intro n hn hm ha ε hε
    obtain ⟨D,hD,hd⟩ := h ε hε 1
    have ht := ENNReal.Tendsto.const_div (ENNReal.tendsto_nat_nhds_top.comp hm) (Or.inr hD)
    have hsum : Tendsto (fun j => D / (minDim (n j).1 : ℝ≥0∞) +
        matsLaw M (Width (n j)) (A (n j))ᶜ) atTop (𝓝 0) := by
      simpa only [Function.comp_apply, ENNReal.div_top, zero_add] using ht.add ha
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => bot_le)
    intro j
    exact (hsplit ε (n j)).trans (add_le_add (by simpa only [pow_one] using Filter.eventually_principal.1 hd (n j) (hn j)) le_rfl)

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
    have he := funext (rank_event_constant P hz hr ha (h r hr) (h a ha))
    simpa only [LocalTails, normalise_eq (fun b => (hr.1 b).1) hr.2, he] using h₀
  have ht := moving_of_local P .source c f (balanced_geometry (C := C) R).1
    (balanced_geometry (C := C) R).2.1 hc hl
  exact ⟨hc, hs, hA, ht, box_as_of_tails.{u} P .source c f ht, restricted_box_corollaries P c f ht⟩

/-- Lower floor approximation stays inside a nonintegral ratio box. -/
def floorProfile (r : C → ℝ) (hr : ∀ b, 1 ≤ r b) (j : ℕ) : PosProfile C :=
  ⟨fun b => ⌊((j + 1 : ℕ) : ℝ) * r b⌋₊, fun b =>
    Nat.floor_pos.2 (by have hj : (1 : ℝ) ≤ ((j + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos j
                        nlinarith [mul_nonneg (sub_nonneg.mpr hj) (sub_nonneg.mpr (hr b)), hr b])⟩

lemma floorProfile_minDim {r : C → ℝ} (h : r ∈ ratioBox R) (j : ℕ) :
    minDim (floorProfile r (fun b => (h.1 b).1) j).1 = j+1 := by
  obtain ⟨c₀,hc₀⟩ := h.2
  apply le_antisymm
  · exact (minDim_le _ c₀).trans_eq (by simp only [floorProfile,hc₀,mul_one,Nat.floor_natCast])
  · apply (Finset.le_inf'_iff _ _).2
    intro c _
    apply Nat.le_floor
    exact le_mul_of_one_le_right (Nat.cast_nonneg _) ((h.1 c).1)

lemma floorProfile_mem {r : C → ℝ} (h : r ∈ ratioBox R) (j : ℕ) :
    floorProfile r (fun b => (h.1 b).1) j ∈ widthBox R := by
  intro c
  have hc : 0 ≤ r c := zero_le_one.trans (h.1 c).1
  rw [floorProfile_minDim h]
  refine (Nat.floor_le (by positivity : 0 ≤ ((j+1 : ℕ) : ℝ)*r c)).trans ?_
  exact (mul_le_mul_of_nonneg_left (h.1 c).2 (Nat.cast_nonneg _)).trans_eq (mul_comm _ _)

lemma floorProfile_tendsto {r : C → ℝ} (h : r ∈ ratioBox R) :
    Tendsto (fun j => minimumRatios (floorProfile r (fun b => (h.1 b).1) j).1) atTop (𝓝 r) := by
  refine tendsto_pi_nhds.2 fun c => ?_
  have hJ : Tendsto (fun j : ℕ => ((j+1 : ℕ) : ℝ)) atTop atTop :=
    tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)
  have hh := (tendsto_nat_floor_mul_div_atTop (zero_le_one.trans (h.1 c).1)).comp hJ
  refine hh.congr fun j => ?_
  rw [minimumRatios,floorProfile_minDim h]
  simp only [Function.comp_apply,floorProfile,mul_comm]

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

/-- Domination transports to any interior floor family reaching the selected neighbourhood. -/
lemma dominates_floor {A : ∀ n : PosProfile C, Set (Draw M n)} (hd : DominatesLocally P A K R)
    {a : C → ℝ} (ha : a ∈ ratioBox R) :
    ∃ U ∈ 𝓝 a, ∀ r, ∀ hr : r ∈ ratioBox R, r ∈ U →
      Tendsto (fun j =>
        let n := floorProfile r (fun b => (hr.1 b).1) j
        matsLaw M (Width n) (A n \ P.rankEvent (P.balanced a) .source n K)) atTop (𝓝 0) := by
  obtain ⟨U,hU,ht⟩ := hd a ha
  obtain ⟨V,hVU,hVo,haV⟩ := mem_nhds_iff.1 hU
  refine ⟨V,hVo.mem_nhds haV,fun r hr hrV => ?_⟩
  let n := floorProfile r (fun b => (hr.1 b).1)
  have h₁ : Tendsto n atTop (comap (fun n : PosProfile C => minDim n.1) atTop) := by
    apply tendsto_comap_iff.2
    change Tendsto (fun j => minDim (n j).1) atTop atTop
    simpa only [n,floorProfile_minDim hr] using
      (show Tendsto (fun j : ℕ => j+1) atTop atTop from tendsto_add_atTop_nat 1)
  have h₂ : Tendsto n atTop (Filter.principal (widthBox R ∩ {n | minimumRatios n.1 ∈ U})) := by
    apply tendsto_principal.2
    filter_upwards [(floorProfile_tendsto hr).eventually (hVo.mem_nhds hrV)] with j hj
    exact ⟨floorProfile_mem hr j,hVU hj⟩
  exact ht.comp (tendsto_inf.2 ⟨h₁,h₂⟩)

/-- Along the floor profiles, a mismatching determinant contradicts domination and positive mass. -/
lemma rank_zero_clopen (A : ∀ n : PosProfile C, Set (Draw M n)) (hm : ∀ n, MeasurableSet (A n))
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hd : DominatesLocally P A K R) (hn : FloorNonvanishing A R) :
    ∀ k < K, ConstantZeros P k R →
      IsClopen {r : ↥(ratioBox (C := C) R) | P.pivot (P.balanced r.val) k = 0} := by
  intro k hk hOld
  let B := ratioBox (C := C) R
  let p := P.balanced
  let rank (r : C → ℝ) (n : PosProfile C) := P.rankEvent (p r) .source n K
  let bad (r : C → ℝ) (n : PosProfile C) :=
    P.rankEvent (p r) .source n k ∩ {W |
      gsNrm (cls P.mat P.tr) (GenX.xin (P.paddedWith .source n (fun _ => none)) (P.run .source n k W)) k = 0}
  have hKeep (r t : C → ℝ) (hr : r ∈ B) (ht : t ∈ B) :
      P.keep (p r) k (cls P.mat P.tr k) = P.keep (p t) k (cls P.mat P.tr k) := by
    exact keep_eq_of_earlier_zeros P hk (h r hr) (h t ht) (hOld r hr t ht) _
  have hPos (r : C → ℝ) (hr : r ∈ B) (hpr : 0 < P.pivot (p r) k) :
      ∃ U ∈ 𝓝 r, ∀ t, ∀ ht : t ∈ B, t ∈ U →
        Tendsto (fun j => let n := floorProfile t (fun b => (ht.1 b).1) j
          matsLaw M (Width n) (bad r n)) atTop (𝓝 0) := by
    have hρ (a : C) : 0 < r a := zero_lt_one.trans_le (hr.1 a).1
    have hl : ActiveLimits P .source (p r) (ratioFilter C r) K := by
      simpa only [normalise_eq (fun b => (hr.1 b).1) hr.2] using balanced_active_limits (P := P) (K := K) hρ
    obtain ⟨C₀,hC₀,hTail⟩ := active_positive_zero_tail (p := p r) (v := .source) (F := ratioFilter C r)
      (h r hr) hl hk hpr 1
    change {n : PosProfile C | matsLaw M (Width n) (bad r n) ≤ C₀ / (minDim n.1 : ℝ≥0∞)^1} ∈ ratioFilter C r at hTail
    obtain ⟨U,hU,hU'⟩ := Filter.mem_comap.1 hTail
    obtain ⟨V,hVU,hVo,hrV⟩ := mem_nhds_iff.1 hU
    refine ⟨V,hVo.mem_nhds hrV,fun t ht htV => ?_⟩
    let n := floorProfile t (fun b => (ht.1 b).1)
    have hM : Tendsto (fun j => (minDim (n j).1 : ℝ≥0∞)) atTop (𝓝 ⊤) := by
      simp only [n,floorProfile_minDim ht]
      exact ENNReal.tendsto_nat_nhds_top.comp (tendsto_add_atTop_nat 1)
    have hz : Tendsto (fun j => C₀ / (minDim (n j).1 : ℝ≥0∞)) atTop (𝓝 0) := by
      simpa only [ENNReal.div_top] using ENNReal.Tendsto.const_div hM (Or.inr hC₀)
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hz
    · exact Filter.Eventually.of_forall fun _ => bot_le
    · filter_upwards [(floorProfile_tendsto ht).eventually (hVo.mem_nhds htV)] with j hj
      have h := hU' (show n j ∈ (fun n : PosProfile C => minimumRatios n.1) ⁻¹' U from hVU hj)
      simpa only [Set.mem_setOf_eq,pow_one] using h
  have clash (r t s : C → ℝ) (hr : r ∈ B) (ht : t ∈ B) (hs : s ∈ B)
      (hz : P.pivot (p t) k = 0)
      (hR : Tendsto (fun j => let n := floorProfile s (fun b => (hs.1 b).1) j
        matsLaw M (Width n) (A n \ rank r n)) atTop (𝓝 0))
      (hT : Tendsto (fun j => let n := floorProfile s (fun b => (hs.1 b).1) j
        matsLaw M (Width n) (A n \ rank t n)) atTop (𝓝 0))
      (hD : Tendsto (fun j => let n := floorProfile s (fun b => (hs.1 b).1) j
        matsLaw M (Width n) (bad r n)) atTop (𝓝 0)) : False := by
    let n := floorProfile s (fun b => (hs.1 b).1)
    have hle (j : ℕ) : matsLaw M (Width (n j)) (A (n j)) ≤
        (matsLaw M (Width (n j)) (A (n j) \ rank r (n j)) +
          matsLaw M (Width (n j)) (A (n j) \ rank t (n j))) +
          matsLaw M (Width (n j)) (bad r (n j)) := by
      refine (measure_mono ?_).trans ((measure_union_le (μ := matsLaw M (Width (n j))) _ _).trans
        (add_le_add (measure_union_le (μ := matsLaw M (Width (n j))) _ _) le_rfl))
      intro W hW
      by_cases hr' : W ∈ rank r (n j)
      · by_cases ht' : W ∈ rank t (n j)
        · exact Or.inr (rank_event_incompatible_subset (P := P) (v := .source) hk hz (hKeep r t hr ht) _ ⟨hr',ht'⟩)
        · exact Or.inl (Or.inr ⟨hW,ht'⟩)
      · exact Or.inl (Or.inl ⟨hW,hr'⟩)
    have hlim := (hR.add hT).add hD
    have h0 : Tendsto (fun j => matsLaw M (Width (n j)) (A (n j))) atTop (𝓝 0) :=
      tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by simpa only [zero_add] using hlim)
        (fun _ => bot_le) hle
    obtain ⟨η,hη,hη'⟩ := hn s hs
    obtain ⟨j,hj,hj'⟩ := (hη'.and ((tendsto_order.1 h0).2 η hη)).exists
    exact (not_lt_of_ge hj) hj'
  let Z : Set ↥B := {r | P.pivot (p r.val) k = 0}
  have hZo : IsOpen Z := by
    apply isOpen_iff_mem_nhds.2
    intro a ha
    obtain ⟨U,hU,hUd⟩ := dominates_floor P hd a.property
    have hUp : Subtype.val ⁻¹' U ∈ 𝓝 a := continuous_subtype_val.continuousAt.preimage_mem_nhds hU
    apply Filter.mem_of_superset hUp
    intro b hb
    by_contra hzb
    have hzA : P.pivot (p a.val) k = 0 := ha
    have hpos : 0 < P.pivot (p b.val) k :=
      lt_of_le_of_ne (integral_nonneg fun _ => sq_nonneg _) (Ne.symm hzb)
    obtain ⟨V,hV,hVp⟩ := hPos b.val b.property hpos
    obtain ⟨Q,hQ,hQd⟩ := dominates_floor P hd b.property
    have hbQ : b.val ∈ Q := mem_of_mem_nhds hQ
    have hbV : b.val ∈ V := mem_of_mem_nhds hV
    exact clash b.val a.val b.val b.property a.property b.property hzA
      (hQd b.val b.property hbQ) (hUd b.val b.property hb) (hVp b.val b.property hbV)
  have hZc : IsOpen Zᶜ := by
    apply isOpen_iff_mem_nhds.2
    intro a ha
    have hpos : 0 < P.pivot (p a.val) k :=
      lt_of_le_of_ne (integral_nonneg fun _ => sq_nonneg _) (Ne.symm ha)
    obtain ⟨U,hU,hUd⟩ := dominates_floor P hd a.property
    obtain ⟨V,hV,hVp⟩ := hPos a.val a.property hpos
    have hUV : Subtype.val ⁻¹' (U ∩ V) ∈ 𝓝 a :=
      continuous_subtype_val.continuousAt.preimage_mem_nhds (inter_mem hU hV)
    apply Filter.mem_of_superset hUV
    intro b hb
    refine fun hzB => ?_
    obtain ⟨Q,hQ,hQd⟩ := dominates_floor P hd b.property
    exact clash a.val b.val b.val a.property b.property b.property hzB
      (hUd b.val b.property hb.1) (hQd b.val b.property (mem_of_mem_nhds hQ))
      (hVp b.val b.property hb.2)
  exact ⟨isOpen_compl_iff.1 hZc,hZo⟩

/-- The nonempty balanced ratio box is connected by segments to the all-one ratio. -/
lemma balanced_preconnected (R : ℝ) : IsPreconnected (ratioBox (C := C) R) := by
  by_cases hR : 1 ≤ R
  · have h1 : (1 : C → ℝ) ∈ ratioBox R :=
      ⟨fun _ => ⟨le_rfl,hR⟩, Classical.choice ‹Nonempty C›, rfl⟩
    have hs : StarConvex ℝ (1 : C → ℝ) (ratioBox R) := by
      intro x hx a b ha hb hab
      obtain ⟨c,hc⟩ := hx.2
      refine ⟨fun j => ⟨?_,?_⟩, c, ?_⟩
      · change 1 ≤ a * 1 + b * x j
        nlinarith [mul_nonneg hb (sub_nonneg.2 (hx.1 j).1)]
      · change a * 1 + b * x j ≤ R
        nlinarith [mul_nonneg ha (sub_nonneg.2 hR), mul_nonneg hb (sub_nonneg.2 (hx.1 j).2)]
      · change a * 1 + b * x c = 1
        rw [hc, mul_one, mul_one, hab]
    exact (hs.isPathConnected h1).isConnected.isPreconnected
  · have he : ratioBox (C := C) R = ∅ := by
      apply Set.eq_empty_iff_forall_notMem.2
      intro x hx
      obtain ⟨c,hc⟩ := hx.2
      exact hR ((hx.1 c).1.trans (hx.1 c).2)
    rw [he]
    exact isPreconnected_empty

/-- Clopen strata on the connected box give constancy by induction over the prefix. -/
lemma rank_constant_from_clopen (hc : IsPreconnected (ratioBox (C := C) R))
    (h : ∀ k < K, ConstantZeros P k R →
      IsClopen {r : ↥(ratioBox (C := C) R) | P.pivot (P.balanced r.val) k = 0}) :
    ConstantZeros P K R := by
  let : PreconnectedSpace ↥(ratioBox (C := C) R) := isPreconnected_iff_preconnectedSpace.1 hc
  have hall : ∀ k < K, ∀ a ∈ ratioBox R, ∀ b ∈ ratioBox R,
      P.pivot (P.balanced a) k = 0 ↔ P.pivot (P.balanced b) k = 0 := by
    intro k
    induction k using Nat.strong_induction_on with
    | h k ih =>
      intro hk a ha b hb
      let S := {r : ↥(ratioBox (C := C) R) | P.pivot (P.balanced r.val) k = 0}
      have hS : IsClopen S := h k hk (fun x hx y hy j hj => ih j hj (hj.trans hk) x hx y hy)
      change (⟨a,ha⟩ : ↥(ratioBox (C := C) R)) ∈ S ↔ ⟨b,hb⟩ ∈ S
      rcases isClopen_iff.1 hS with hz | hz <;> simp [hz]
  exact fun a ha b hb k hk => hall k hk a ha b hb

/-- P449 6.5: nonvanishing dominating events force a common zero-pivot pattern. -/
theorem vardim_dominating_rank_rigidity (A : ∀ n : PosProfile C, Set (Draw M n)) (hm : ∀ n, MeasurableSet (A n))
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hd : DominatesLocally P A K R) (hn : FloorNonvanishing A R) :
    ConstantZeros P K R :=
  rank_constant_from_clopen P (balanced_preconnected R) (rank_zero_clopen P A hm h hd hn)

end TensorEngine.BorelFeedback.VarDim
