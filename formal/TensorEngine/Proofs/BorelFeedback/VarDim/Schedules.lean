import TensorEngine.Proofs.BorelFeedback.VarDim.Hypotheses
import TensorEngine.Proofs.VardimRate.BorelBox

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C) (f : Row K × Row L → ℝ)

/-- A positive-scale ratio schedule need not diverge for its tail statement. -/
def RatioSchedule (n : ℕ → PosProfile C) (w : ℕ → ℝ) (ρ : C → ℝ) : Prop :=
  (∀ j, 0 < w j) ∧ ∀ b, Tendsto (fun j => ((n j).1 b : ℝ) / w j) atTop (𝓝 (ρ b))

/-- A coupling with a draw of the right matrix law at every schedule entry. -/
def DrawCoupling {Ω : Type u} [MeasurableSpace Ω] (μ : Measure Ω) (n : ℕ → PosProfile C)
    (W : ∀ j, Ω → Draw M (n j)) : Prop :=
  (∀ j, Measurable (W j)) ∧ ∀ j, μ.map (W j) = matsLaw M (Width (n j))

/-- Joint scalar and test deviations on an event under a width coupling. -/
def ASOn (n : ℕ → PosProfile C) (p : ℕ → Scales) (A : ∀ j, Set (Draw M (n j))) : Prop :=
  ∀ {Ω : Type u} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ j, Ω → Draw M (n j)),
    DrawCoupling μ n W → (∀ᵐ ω ∂μ, ∀ᶠ j in atTop, W j ω ∈ A j) →
    ∀ᵐ ω ∂μ,
      Tendsto (fun j => P.average v (n j) c f (W j ω) - P.realLimit (p j) c f) atTop (𝓝 0) ∧
      Tendsto (fun j => P.parameters v (n j) K (W j ω) - (P.pop (p j) K).θ) atTop (𝓝 0)

/-- Marginal convergence in probability for a sequence of varying probability spaces. -/
def InProbability (n : ℕ → PosProfile C) (p : ℕ → Scales) : Prop :=
  ∀ ε > (0 : ℝ), Tendsto (fun j => matsLaw M (Width (n j))
    {W | ε ≤ |P.average v (n j) c f W - P.realLimit (p j) c f| ∨
      ε ≤ ‖P.parameters v (n j) K W - (P.pop (p j) K).θ‖}) atTop (𝓝 0)

/-- For a ratio schedule, both restricted probabilities decay in its chosen base width. -/
def RatioTails (ρ : C → ℝ) (A : ∀ n : PosProfile C, Set (Draw M n)) : Prop :=
  ∀ n w, RatioSchedule n w ρ → ∀ ε > (0 : ℝ), ∀ s : ℕ, ∃ B : ℝ≥0∞, B ≠ ⊤ ∧
    ∀ᶠ j in atTop, matsLaw M (Width (n j)) (A (n j) ∩ {W |
      ε ≤ |P.average v (n j) c f W - P.realLimit (P.balanced ρ) c f| ∨
      ε ≤ ‖P.parameters v (n j) K W - (P.pop (P.balanced ρ) K).θ‖}) ≤
        B / ENNReal.ofReal (w j) ^ s

/-- Ratio schedules: tails, in-probability convergence when the restriction is probable, and Borel–Cantelli. -/
def RatioConclusions (ρ : C → ℝ) (A : ∀ n : PosProfile C, Set (Draw M n)) : Prop :=
  RatioTails P v c f ρ A ∧
  ∀ n w, RatioSchedule n w ρ →
    (Tendsto w atTop atTop →
      Tendsto (fun j => matsLaw M (Width (n j)) (A (n j))ᶜ) atTop (𝓝 0) →
      InProbability P v c f n (fun _ => P.balanced ρ)) ∧
    ((∃ s : ℕ, Summable (fun j => (w j)⁻¹ ^ s)) →
      ASOn.{u} P v c f n (fun _ => P.balanced ρ) (fun j => A (n j))) ∧
    ((∀ s : ℕ, ∃ B : ℝ≥0∞, B ≠ ⊤ ∧ ∀ᶠ j in atTop,
      matsLaw M (Width (n j)) (A (n j))ᶜ ≤ B / ENNReal.ofReal (w j) ^ s) →
      ∀ ε > (0 : ℝ), ∀ s : ℕ, ∃ B : ℝ≥0∞, B ≠ ⊤ ∧ ∀ᶠ j in atTop,
        matsLaw M (Width (n j)) {W |
          ε ≤ |P.average v (n j) c f W - P.realLimit (P.balanced ρ) c f| ∨
          ε ≤ ‖P.parameters v (n j) K W - (P.pop (P.balanced ρ) K).θ‖} ≤
          B / ENNReal.ofReal (w j) ^ s)

/-- Box schedule tracking on the prescribed event, without assuming that event itself is probable. -/
def BoxAS (B : Set (PosProfile C)) (p : PosProfile C → Scales) (A : ∀ n : PosProfile C, Set (Draw M n)) : Prop :=
  ∀ n : ℕ → PosProfile C, (∀ j, n j ∈ B) → (∃ s : ℕ, Summable (fun j => ((minDim (n j).1 : ℝ)⁻¹) ^ s)) →
    ASOn.{u} P v c f n (fun j => p (n j)) (fun j => A (n j))

/-- The common test and scalar bad event for a restricted coupling. -/
def scheduleBad (n : ℕ → PosProfile C) (p : ℕ → Scales)
    (A : ∀ j, Set (Draw M (n j))) (ε : ℝ) (j : ℕ) : Set (Draw M (n j)) :=
  A j ∩ {W | ε ≤ |P.average v (n j) c f W - P.realLimit (p j) c f| ∨
    ε ≤ ‖P.parameters v (n j) K W - (P.pop (p j) K).θ‖}

/-- Borel–Cantelli works on an eventually true event, with both centres moving. -/
lemma as_on_of_summable (n : ℕ → PosProfile C) (p : ℕ → Scales) (A : ∀ j, Set (Draw M (n j)))
    (h : ∀ ε > (0 : ℝ), (∑' j, matsLaw M (Width (n j)) (scheduleBad P v c f n p A ε j)) ≠ ⊤) :
    ASOn.{u} P v c f n p A := by
  intro Ω mΩ μ W hw hA
  have hdev (k : ℕ) : ∀ᵐ ω ∂μ, ∀ᶠ j in atTop, W j ω ∉
      scheduleBad P v c f n p A (1/((k : ℝ)+1)) j :=
    ProgramsAS.ae_eventually_of_summable (h _ (by positivity)) μ W hw.1 hw.2
  filter_upwards [ae_all_iff.2 hdev, hA] with ω hω hA'
  have hεdev (ε : ℝ) (hε : 0 < ε) : ∀ᶠ j in atTop,
      |P.average v (n j) c f (W j ω) - P.realLimit (p j) c f| < ε ∧
      ‖P.parameters v (n j) K (W j ω) - (P.pop (p j) K).θ‖ < ε := by
    obtain ⟨k,hk⟩ := exists_nat_one_div_lt hε
    filter_upwards [hω k, hA'] with j hj haj
    have hn :
        ¬ (1/((k : ℝ)+1) ≤ |P.average v (n j) c f (W j ω) - P.realLimit (p j) c f| ∨
           1/((k : ℝ)+1) ≤ ‖P.parameters v (n j) K (W j ω) - (P.pop (p j) K).θ‖) :=
      fun hx => hj ⟨haj,hx⟩
    exact ⟨(lt_of_not_ge (fun h => hn (Or.inl h))).trans hk,
      (lt_of_not_ge (fun h => hn (Or.inr h))).trans hk⟩
  refine ⟨Metric.tendsto_nhds.2 (fun ε hε => ?_), Metric.tendsto_nhds.2 (fun ε hε => ?_)⟩
  · exact (hεdev ε hε).mono fun j hj => by simpa only [Real.dist_eq, sub_zero] using hj.1
  · exact (hεdev ε hε).mono fun j hj => by simpa only [dist_eq_norm, sub_zero] using hj.2

/-- Minimum-normalization and comparison with the base width; then union bound and Borel–Cantelli. -/
lemma ratio_conclusions_of_local {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b)
    (A : ∀ n : PosProfile C, Set (Draw M n)) (h : LocalTails P ρ c f A) :
    RatioConclusions.{u} P .source c f ρ A := by
  have htail : RatioTails P .source c f ρ A := by
    intro n w hs ε hε s
    obtain ⟨R,a,ha,hev⟩ := eventually_balanced_minDim hρ hs.2
    have ht : Tendsto (fun m => normalise fun b => ((n m).1 b : ℝ) / w m)
        atTop (𝓝 (normalise ρ)) :=
      (continuousAt_normalise hρ).tendsto.comp (tendsto_pi_nhds.2 hs.2)
    have hn : Tendsto n atTop (ratioFilter C (normalise ρ)) := by
      apply tendsto_comap_iff.2
      exact ht.congr (fun j => by
        rw [Function.comp_apply, minimumRatios_eq, normalise_div (hs.1 j)])
    obtain ⟨D,hD,hd⟩ := h ε hε s
    have he := hn.eventually hd
    obtain ⟨B,hB,hB'⟩ := tail_le_of_minDim (n := fun j => (n j).1)
      (w := w) (K := D.toReal) ENNReal.toReal_nonneg ha (s := s)
      (bad := fun j => matsLaw M (Width (n j)) (scheduleBad P .source c f n
        (fun _ => P.balanced ρ) (fun j => A (n j)) ε j)) (by
          filter_upwards [he,hev] with j hj hbal
          refine ⟨hbal.2.1, hbal.2.2, ?_⟩
          have hm : (0 : ℝ) < minDim (n j).1 := Nat.cast_pos.2 (minDim_pos (n j).2)
          rw [ofReal_mul_zpow_neg ENNReal.toReal_nonneg hm, ENNReal.ofReal_toReal hD,
            ENNReal.ofReal_natCast]
          simpa only [scheduleBad, div_eq_mul_inv, ENNReal.inv_pow] using hj)
    exact ⟨B,hB,by simpa only [scheduleBad, div_eq_mul_inv, ENNReal.inv_pow] using hB'⟩
  refine ⟨htail, ?_⟩
  intro n w hs
  let bad (ε : ℝ) (j : ℕ) : Set (Draw M (n j)) :=
    {W | ε ≤ |P.average .source (n j) c f W - P.realLimit (P.balanced ρ) c f| ∨
      ε ≤ ‖P.parameters .source (n j) K W - (P.pop (P.balanced ρ) K).θ‖}
  have hsplit (j : ℕ) (ε : ℝ) :
      matsLaw M (Width (n j)) (bad ε j) ≤ matsLaw M (Width (n j)) (A (n j) ∩ bad ε j) +
        matsLaw M (Width (n j)) (A (n j))ᶜ := by
    refine (measure_mono ?_).trans (measure_union_le _ _)
    intro x hx
    by_cases hxa : x ∈ A (n j)
    · exact Or.inl ⟨hxa,hx⟩
    · exact Or.inr hxa
  refine ⟨?_, ?_, ?_⟩
  · intro hw hA ε hε
    obtain ⟨D,hD,hd⟩ := htail n w hs ε hε 1
    have ht := ENNReal.Tendsto.const_div (ENNReal.tendsto_ofReal_atTop.comp hw) (Or.inr hD)
    have hsum : Tendsto (fun j => D / ENNReal.ofReal (w j) +
        matsLaw M (Width (n j)) (A (n j))ᶜ) atTop (𝓝 0) := by
      simpa only [Function.comp_apply, ENNReal.div_top, zero_add] using ht.add hA
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
      (Filter.Eventually.of_forall fun _ => bot_le)
    filter_upwards [hd] with j hj
    exact (hsplit j ε).trans (add_le_add (by simpa only [pow_one] using hj) le_rfl)
  · rintro ⟨s,hsum⟩
    apply as_on_of_summable.{u}
    intro ε hε
    obtain ⟨D,hD,hd⟩ := htail n w hs ε hε s
    apply tsum_ne_top_of_eventually_le (fun j => measure_ne_top _ _) hd
    simp only [div_eq_mul_inv, ENNReal.inv_pow, ENNReal.tsum_mul_left]
    apply ENNReal.mul_ne_top hD
    have he (j : ℕ) : ENNReal.ofReal ((w j)⁻¹ ^ s) = (ENNReal.ofReal (w j))⁻¹ ^ s := by
      rw [ENNReal.ofReal_pow (inv_nonneg.2 (hs.1 j).le), ENNReal.ofReal_inv_of_pos (hs.1 j)]
    simpa only [← he] using hsum.tsum_ofReal_ne_top
  · intro hA ε hε s
    obtain ⟨D,hD,hd⟩ := htail n w hs ε hε s
    obtain ⟨D',hD',hd'⟩ := hA s
    refine ⟨D+D', ENNReal.add_ne_top.2 ⟨hD,hD'⟩, ?_⟩
    filter_upwards [hd,hd'] with j hj hj'
    rw [ENNReal.add_div]
    exact (hsplit j ε).trans (add_le_add hj hj')

/-- Borel–Cantelli with varying centres and an eventually true event. -/
lemma box_as_of_tails {B : Set (PosProfile C)} {p : PosProfile C → Scales} {A : ∀ n : PosProfile C, Set (Draw M n)}
    (h : P.Tails (Filter.principal B) v K c f p A) : BoxAS.{u} P v c f B p A := by
  intro n hn hsum
  obtain ⟨s,hs⟩ := hsum
  apply as_on_of_summable.{u}
  intro ε hε
  obtain ⟨D,hD,hd⟩ := h ε hε s
  have hb (j : ℕ) :
      matsLaw M (Width (n j)) (scheduleBad P v c f n (fun j => p (n j)) (fun j => A (n j)) ε j) ≤
        D * ((minDim (n j).1 : ℝ≥0∞)⁻¹) ^ s := by
    rw [← ENNReal.inv_pow, ← div_eq_mul_inv]
    exact (mem_principal.1 hd) (hn j)
  refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_le_tsum hb)
  rw [ENNReal.tsum_mul_left]
  apply ENNReal.mul_ne_top hD
  have he (j : ℕ) : ENNReal.ofReal (((minDim (n j).1 : ℝ)⁻¹) ^ s) =
      ((minDim (n j).1 : ℝ≥0∞)⁻¹) ^ s := by
    have hpos : (0 : ℝ) < minDim (n j).1 := Nat.cast_pos.2 (minDim_pos (n j).2)
    rw [ENNReal.ofReal_pow (inv_nonneg.2 hpos.le), ENNReal.ofReal_inv_of_pos hpos,
      ENNReal.ofReal_natCast]
  simp_rw [← he]
  exact hs.tsum_ofReal_ne_top

/-- A centre can come from a different program on a boundary face. -/
def centerTails (F : Filter (PosProfile C)) (θ : PosProfile C → Row L) (l : PosProfile C → ℝ)
    (A : ∀ n : PosProfile C, Set (Draw M n)) : Prop :=
  ∀ ε > (0 : ℝ), Rate F fun n => matsLaw M (Width n) (A n ∩
    {W | ε ≤ |P.average v n c f W - l n| ∨ ε ≤ ‖P.parameters v n K W - θ n‖})

/-- Pointwise local bounds give continuous centres whenever arbitrarily large common profiles exist. -/
lemma centers_of_local_at {α : Type*} [TopologicalSpace α] {G : Set α} {r : PosProfile C →
    α} (θ : α → Row L) (l : α → ℝ)
    (hdense : ∀ a ∈ G, ∀ U ∈ 𝓝 a, ∀ m : ℕ, ∃ n : PosProfile C, r n ∈ U ∧ m ≤ minDim n.1)
    (h : ∀ a ∈ G, centerTails P v c f (comap r (𝓝 a)) (fun _ => θ a) (fun _ => l a) (allDraws M)) :
    ContinuousOn θ G ∧ ContinuousOn l G := by
  let bad (δ : ℝ) (x : α) (n : PosProfile C) :=
    {W : Draw M n | δ ≤ |P.average v n c f W - l x| ∨
      δ ≤ ‖P.parameters v n K W - θ x‖}
  have hloc : ∀ a ∈ G, ∀ ε > (0 : ℝ),
      ∀ᶠ b in 𝓝[G] a, ‖θ b - θ a‖ < ε ∧ |l b - l a| < ε := by
    intro a ha ε hε
    obtain ⟨D,hD,hd⟩ := h a ha (ε/2) (half_pos hε) 1
    obtain ⟨U,hU,hUsub⟩ := mem_comap.1 hd
    filter_upwards [mem_nhdsWithin_of_mem_nhds (interior_mem_nhds.2 hU),
      self_mem_nhdsWithin] with b hbU hb
    obtain ⟨D',hD',hd'⟩ := h b hb (ε/2) (half_pos hε) 1
    obtain ⟨V,hV,hVsub⟩ := mem_comap.1 hd'
    obtain ⟨m,hm⟩ := ENNReal.exists_nat_gt (ENNReal.add_ne_top.2 ⟨hD,hD'⟩)
    obtain ⟨n,hn,hmn⟩ := hdense b hb (interior U ∩ V) (inter_mem (isOpen_interior.mem_nhds hbU) hV) m
    have hna : matsLaw M (Width n) (bad (ε/2) a n) ≤ D / (minDim n.1 : ℝ≥0∞) := by
      have hh := hUsub (show n ∈ r ⁻¹' U from interior_subset (s := U) hn.1)
      change matsLaw M (Width n) (Set.univ ∩ bad (ε/2) a n) ≤ D / (minDim n.1 : ℝ≥0∞)^1 at hh
      simpa only [Set.univ_inter, pow_one] using hh
    have hnb : matsLaw M (Width n) (bad (ε/2) b n) ≤ D' / (minDim n.1 : ℝ≥0∞) := by
      have hh := hVsub (show n ∈ r ⁻¹' V from hn.2)
      change matsLaw M (Width n) (Set.univ ∩ bad (ε/2) b n) ≤ D' / (minDim n.1 : ℝ≥0∞)^1 at hh
      simpa only [Set.univ_inter, pow_one] using hh
    have hsmall : D / (minDim n.1 : ℝ≥0∞) + D' / (minDim n.1 : ℝ≥0∞) < 1 := by
      rw [← ENNReal.add_div, ENNReal.div_lt_iff
        (Or.inl (Nat.cast_ne_zero.2 (minDim_pos n.2).ne')) (Or.inl (by simp)), one_mul]
      exact hm.trans_le (by exact_mod_cast hmn)
    have hx : ∃ W : Draw M n, W ∉ bad (ε/2) a n ∧ W ∉ bad (ε/2) b n := by
      by_contra hn'
      push_neg at hn'
      have hsub : (Set.univ : Set (Draw M n)) ⊆ bad (ε/2) a n ∪ bad (ε/2) b n := by
        intro W _
        exact or_iff_not_imp_left.2 (hn' W)
      have hh := ((measure_mono hsub).trans (measure_union_le _ _)).trans (add_le_add hna hnb)
      rw [measure_univ] at hh
      exact (not_lt_of_ge hh) hsmall
    obtain ⟨W,hWa,hWb⟩ := hx
    simp only [bad, Set.mem_setOf_eq, not_or, not_le] at hWa hWb
    constructor
    · have htri := dist_triangle (θ b) (P.parameters v n K W) (θ a)
      simp only [dist_eq_norm] at htri
      rw [norm_sub_rev (θ b) (P.parameters v n K W)] at htri
      linarith [hWa.2, hWb.2]
    · linarith [abs_sub_le (l b) (P.average v n c f W) (l a), abs_sub_comm (l b) (P.average v n c f W)]
  refine ⟨?_,?_⟩
  · intro a ha
    exact Metric.tendsto_nhds.2 fun ε hε => (hloc a ha ε hε).mono fun b hb => by
      simpa only [dist_eq_norm] using hb.1
  · intro a ha
    exact Metric.tendsto_nhds.2 fun ε hε => (hloc a ha ε hε).mono fun b hb => by
      simpa only [Real.dist_eq] using hb.2

/-- The finite subcover step works also on a common rank event. -/
lemma moving_of_local_at {α : Type*} [TopologicalSpace α] {G : Set α} {r : PosProfile C → α} (θ : α → Row L) (l : α → ℝ)
    {B : Set (PosProfile C)} {A : ∀ n : PosProfile C, Set (Draw M n)}
    (hG : IsCompact G) (hr : ∀ n ∈ B, r n ∈ G) (hc : ContinuousOn θ G ∧ ContinuousOn l G)
    (h : ∀ a ∈ G, centerTails P v c f (comap r (𝓝 a)) (fun _ => θ a) (fun _ => l a) A) :
    centerTails P v c f (Filter.principal B) (θ ∘ r) (l ∘ r) A := by
  classical
  intro ε hε s
  let bad (δ : ℝ) (x : α) (n : PosProfile C) :=
    A n ∩ {W | δ ≤ |P.average v n c f W - l x| ∨ δ ≤ ‖P.parameters v n K W - θ x‖}
  have hloc (a : G) : ∃ U : Set α, IsOpen U ∧ a.val ∈ U ∧ ∃ D : ℝ≥0∞, D ≠ ⊤ ∧
      ∀ n ∈ B, r n ∈ U →
        matsLaw M (Width n) (bad ε (r n) n) ≤ D / (minDim n.1 : ℝ≥0∞) ^ s := by
    obtain ⟨D,hD,hd⟩ := h a.val a.property (ε/2) (half_pos hε) s
    obtain ⟨U,hU,hsub⟩ := mem_comap.1 hd
    have ht : {b | ‖θ b - θ a.val‖ < ε/2} ∈ 𝓝[G] a.val := by
      change θ ⁻¹' Metric.ball (θ a.val) (ε/2) ∈ 𝓝[G] a.val
      exact
        hc.1 a.val a.property (Metric.ball_mem_nhds (θ a.val) (half_pos hε))
    have hl : {b | |l b - l a.val| < ε/2} ∈ 𝓝[G] a.val := by
      change l ⁻¹' Metric.ball (l a.val) (ε/2) ∈ 𝓝[G] a.val
      exact
        hc.2 a.val a.property (Metric.ball_mem_nhds (l a.val) (half_pos hε))
    obtain ⟨V,hV,hVsub⟩ := mem_nhdsWithin_iff_exists_mem_nhds_inter.1 (inter_mem ht hl)
    refine ⟨interior (U ∩ V), isOpen_interior,
      mem_interior_iff_mem_nhds.2 (inter_mem hU hV), D,hD, ?_⟩
    intro n hn hnV
    have hUV := interior_subset hnV
    have hcenter := hVsub ⟨hUV.2, hr n hn⟩
    change ‖θ (r n) - θ a.val‖ < ε/2 ∧ |l (r n) - l a.val| < ε/2 at hcenter
    apply le_trans (measure_mono ?_) (hsub hUV.1)
    intro W hW
    refine ⟨hW.1, ?_⟩
    have hnone : ε/2 ≤ |P.average v n c f W - l a.val| ∨
        ε/2 ≤ ‖P.parameters v n K W - θ a.val‖ := by
      by_contra hn'
      push Not at hn'
      rcases hW.2 with htest | hscalar
      · have htri := abs_sub_le (P.average v n c f W) (l a.val) (l (r n))
        rw [abs_sub_comm (l a.val) (l (r n))] at htri
        linarith [hcenter.2, hn'.1]
      · have ht := dist_triangle (P.parameters v n K W) (θ a.val) (θ (r n))
        simp only [dist_eq_norm] at ht
        rw [norm_sub_rev (θ a.val) (θ (r n))] at ht
        linarith [hcenter.1, hn'.2]
    exact hnone
  choose U hU hu D hD hrate using hloc
  have hcover : G ⊆ ⋃ a : G, U a := fun a ha => Set.mem_iUnion.2 ⟨⟨a,ha⟩, hu ⟨a,ha⟩⟩
  obtain ⟨t,ht⟩ := hG.elim_finite_subcover U hU hcover
  refine ⟨∑ a ∈ t, D a, ENNReal.sum_ne_top.2 (fun a _ => hD a), ?_⟩
  apply mem_principal.2
  intro n hn
  obtain ⟨a,ha,hnU⟩ := Set.mem_iUnion₂.1 (ht (hr n hn))
  exact (hrate a n hn hnU).trans (ENNReal.div_le_div_right
    (Finset.single_le_sum (fun a _ => bot_le) ha) _)

lemma centers_of_local {α : Type*} [TopologicalSpace α] {G : Set α} {r : PosProfile C → α} {p : α → Scales}
    (hdense : ∀ a ∈ G, ∀ U ∈ 𝓝 a, ∀ m : ℕ, ∃ n : PosProfile C, r n ∈ U ∧ m ≤ minDim n.1)
    (h : ∀ a ∈ G, P.Tails (comap r (𝓝 a)) v K c f (fun _ => p a) (allDraws M)) :
    CentersContinuous P G p c f :=
  centers_of_local_at P v c f (fun x => (P.pop (p x) K).θ) (fun x => P.realLimit (p x) c f)
    hdense h

lemma moving_of_local {α : Type*} [TopologicalSpace α] {G : Set α} {r : PosProfile C → α} {p : α → Scales}
    {B : Set (PosProfile C)} {A : ∀ n : PosProfile C, Set (Draw M n)}
    (hG : IsCompact G) (hr : ∀ n ∈ B, r n ∈ G) (hc : CentersContinuous P G p c f)
    (h : ∀ a ∈ G, P.Tails (comap r (𝓝 a)) v K c f (fun _ => p a) A) :
    P.Tails (Filter.principal B) v K c f (fun n => p (r n)) A :=
  moving_of_local_at P v c f (r := r) (fun x => (P.pop (p x) K).θ) (fun x => P.realLimit (p x) c f)
    hG hr hc h

omit [DecidableEq C] in
/-- Balanced ratio boxes are compact and approximated by integer profiles of arbitrarily large minimum width. -/
lemma balanced_geometry (R : ℝ) :
    IsCompact (ratioBox (C := C) R) ∧ (∀ n ∈ widthBox (C := C) R, minimumRatios n.1 ∈ ratioBox R) ∧
      ∀ a ∈ ratioBox (C := C) R, ∀ U ∈ 𝓝 a, ∀ m : ℕ,
        ∃ n : PosProfile C, minimumRatios n.1 ∈ U ∧ m ≤ minDim n.1 := by
  refine ⟨?_, ?_, ?_⟩
  · let faces (b : C) : Set (C → ℝ) := {r | r b = 1}
    have he : ratioBox (C := C) R = Set.Icc (fun _ => 1) (fun _ => R) ∩ ⋃ b, faces b := by
      ext r
      constructor
      · intro h
        exact ⟨⟨fun b => (h.1 b).1, fun b => (h.1 b).2⟩, Set.mem_iUnion.2 h.2⟩
      · intro h
        have hm : ∃ b, r ∈ faces b := Set.mem_iUnion.1 h.2
        exact ⟨fun b => ⟨h.1.1 b, h.1.2 b⟩, hm⟩
    rw [he]
    exact isCompact_Icc.inter_right
      (isClosed_iUnion_of_finite fun b => isClosed_eq (continuous_apply b) continuous_const)
  · intro n hn
    obtain ⟨h1,h2⟩ := minimumRatios_normal n.2
    refine ⟨fun b => ⟨h1 b, ?_⟩, h2⟩
    exact (div_le_iff₀ (Nat.cast_pos.2 (minDim_pos n.2))).2 (hn b)
  · intro a ha U hU m
    obtain ⟨n, hp, hn, hm⟩ := exists_profile_near (fun b => (ha.1 b).1) ha.2 hU m
    exact ⟨⟨n,hp⟩, hn, hm⟩

/-- Balanced local-to-box assembly using two tails, compactness and Borel–Cantelli. -/
lemma unconditional_box {R : ℝ}
    (h : ∀ r ∈ ratioBox R, LocalTails P r c f (allDraws M)) :
    CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M) ∧
      BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1)) (allDraws M) := by
  obtain ⟨hG, hmap, hdense⟩ := balanced_geometry (C := C) R
  have hlocal : ∀ r ∈ ratioBox R, P.Tails (comap (fun n : PosProfile C => minimumRatios n.1) (𝓝 r))
      .source K c f (fun _ => P.balanced r) (allDraws M) := by
    intro r hr
    -- Rewrite only the filter normalization, keeping the centre at r.
    simpa only [LocalTails, normalise_eq (fun b => (hr.1 b).1) hr.2] using h r hr
  have hc := centers_of_local P .source c f hdense hlocal
  have ht := moving_of_local P .source c f hG hmap hc hlocal
  exact ⟨hc, ht, box_as_of_tails.{u} P .source c f ht⟩

end TensorEngine.BorelFeedback.VarDim
