import TensorEngine.Proofs.DyckTower.Borel
import TensorEngine.Proofs.DyckTower.Envelope

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable

open Real

variable {M K : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {φ : (j : ℕ) → Row j → ℝ}

private lemma liveBox {i : ℕ} {f : Row i → ℝ} (hf : Measurable f) (hl : ¬ f =ᵐ[stdPi i] 0) :
    ∀ᶠ B : ℝ in atTop, ENNReal.ofReal (exp (-B)) ≤ ∫⁻ u, boxEnergy f B u ∂stdPi i := by
  have he : ∃ r : ℕ, 0 < ∫⁻ u, boxEnergy f r u ∂stdPi i := by
    by_contra! h
    have hz : ∀ᵐ u ∂stdPi i, ∀ r : ℕ, boxEnergy f r u = 0 := by
      rw [ae_all_iff]
      intro r
      have hm : Measurable (boxEnergy f r) :=
        Measurable.ite (measurableSet_le measurable_norm measurable_const)
          (hf.pow_const 2).ennreal_ofReal measurable_const
      exact (lintegral_eq_zero_iff hm).mp (le_bot_iff.mp (h r))
    apply hl
    filter_upwards [hz] with u hu
    obtain ⟨r,hr⟩ := exists_nat_ge ‖u‖
    have hr' := hu r
    rw [boxEnergy,ite_eq_left hr, ENNReal.ofReal_eq_zero] at hr'
    exact sq_eq_zero_iff.mp (le_antisymm hr' (sq_nonneg _))
  obtain ⟨r,hr⟩ := he
  have ht := ENNReal.tendsto_ofReal (tendsto_exp_atBot.comp tendsto_neg_atTop_atBot)
  rw [ENNReal.ofReal_zero] at ht
  filter_upwards [ht.eventually (gt_mem_nhds hr),eventually_ge_atTop (r:ℝ)] with B h hB
  refine (le_of_lt h).trans (lintegral_mono fun u => ?_)
  dsimp [boxEnergy]
  split_ifs with h₁ h₂
  · exact le_rfl
  · exact (h₂ (h₁.trans hB)).elim
  all_goals exact bot_le

/-- Uniform pivot floor at arbitrary ratios for nonzero polynomial gates (no zero pivots, which
the population pivot bound allows in general). -/
theorem polynomial_floor {C : Type} [Fintype C] [DecidableEq C] [Nonempty C]
    (P : Program C M 0) (hs : Once P.mat P.tr K)
    (hm : ∀ i, Measurable fun u => P.gate i u 0) (hp : ∀ i, PolyBounded fun u => P.gate i u 0)
    (hl : ∀ j < K, Leading (fun u => P.gate j u 0)) :
    ∃ c : ℝ, 0 < c ∧ ∀ γ j, j < K → c ≤ P.pivot ⟨1, γ⟩ j := by
  simp_rw [pivot_program]
  exact polynomial_pivot_floor_of_leading hs hm hp hl

private lemma uniformBox (K : ℕ) (hm : ∀ i, Measurable (φ i))
    (hl : ∀ i < K, ¬ φ i =ᵐ[stdPi i] 0) :
    ∃ R : ℝ, 1 ≤ R ∧ ∀ j < K, ENNReal.ofReal (exp (-R)) ≤ ∫⁻ u, boxEnergy (φ j) R u ∂stdPi j := by
  have h : ∀ᶠ R : ℝ in atTop, ∀ j ∈ (range K : Set ℕ),
      ENNReal.ofReal (exp (-R)) ≤ ∫⁻ u, boxEnergy (φ j) R u ∂stdPi j :=
    (eventually_all_finite (range K).finite_toSet).mpr fun j hj => liveBox (hm j) (hl j (mem_range.mp hj))
  obtain ⟨R,hR,he⟩ := ((eventually_ge_atTop 1).and h).exists
  exact ⟨R,hR,fun j hj => he j (mem_range.mpr hj)⟩

/-- Uniform height-K floor for live Borel gates under a polynomial shift bound. -/
lemma shiftFloor (hs : Once mat tr K) (hm : ∀ i, Measurable (φ i)) (hp : ∀ i, PolyBounded (φ i))
    (hl : ∀ i < K, ¬ φ i =ᵐ[stdPi i] 0) (a b : ℕ) :
    ∃ C : ℝ, 0 < C ∧ ∃ d : ℕ, ∀ γ Λ, 1 ≤ Λ →
      (∀ k ≤ K, ∀ T : ℝ, 1 ≤ T →
        (∀ j < k, 0 < pivot mat tr φ γ j ∧ (pivot mat tr φ γ j)⁻¹ ≤ T) →
        Shifts mat tr φ γ k a b (2*(Λ*T))) →
      ∀ j < K, 0 < pivot mat tr φ γ j ∧ (pivot mat tr φ γ j)⁻¹ ≤ tower C d Λ K := by
  obtain ⟨R,hR,he⟩ := uniformBox K hm hl
  obtain ⟨d,hd⟩ := upper hs hm hp a b
  let B := max R (max (2^d) (2^a*(1+R)^b))
  have hr : R ≤ B := le_max_left ..
  have hb : 1 ≤ B := hR.trans hr
  have hb' : 0 < B := by linarith
  refine ⟨(K*3+1)*B^3, by positivity, (d+a+1)*3, fun γ Λ hΛ h => ?_⟩
  apply borel_pivot_floor_of_envelopes hs hm hp hr hb (by omega : 1 ≤ d+a+1) hΛ _ γ
  · intro k hk T hT ht j hj
    have hu := h k hk T hT ht
    have hx : 1 ≤ Λ*T := one_le_mul_of_one_le_of_one_le hΛ hT
    have hx' := zero_le_one.trans hx
    constructor
    · refine (hd γ _ (by linarith : 2 ≤ 2*(Λ*T)) j (hj.trans_le hk)
        (fun i hi => hu i (hi.trans hj))).trans ?_
      rw [mul_pow]
      exact mul_le_mul ((le_max_left ..).trans (le_max_right ..)) (pow_le_pow_right₀ hx (by omega))
        (pow_nonneg hx' _) hb'.le
    intro u hu'
    apply (hu j hj u).trans
    rw [mul_pow, mul_right_comm]
    have hB : 2^a * (1+R)^b ≤ B := (le_max_right ..).trans (le_max_right ..)
    exact mul_le_mul (le_trans (by gcongr) hB) (pow_le_pow_right₀ hx (by omega)) (by positivity) hb'.le
  intro j hj
  exact (ENNReal.ofReal_le_ofReal (exp_le_exp.mpr (neg_le_neg hr))).trans (he j hj)

private lemma inputBound (hp : ∀ i, PolyBounded (φ i)) (K : ℕ) :
    ∃ b : ℕ, ∀ j < K, ∀ u : Row j, ∑ i ∈ range j, |inp 1 φ j i u| ≤ 2^b * (1+‖u‖)^b := by
  suffices ∀ᶠ b : ℕ in atTop, ∀ j ∈ (range K : Set ℕ),
      ∀ u : Row j, ∑ i ∈ range j, |inp 1 φ j i u| ≤ 2^b * (1+‖u‖)^b by
    obtain ⟨b,hb⟩ := this.exists
    exact ⟨b,fun j hj => hb j (mem_range.mpr hj)⟩
  apply (eventually_all_finite (range K).finite_toSet).mpr
  intro j _
  have h : PolyBounded (fun u : Row j => ∑ i ∈ range j, |inp 1 φ j i u|) := by
    apply PolyBounded.sum
    intro i _
    obtain ⟨A,p,h⟩ := polyBounded_inp (σ := 1) (k := j) hp i
    exact ⟨A,p,fun u => by simpa using h u⟩
  obtain ⟨A,hA,p,he⟩ := h.exists_nonneg
  obtain ⟨m,hm⟩ := pow_unbounded_of_one_lt A (by norm_num : (1:ℝ) < 2)
  filter_upwards [eventually_ge_atTop m, eventually_ge_atTop p] with b hb hb'
  intro u
  exact (le_abs_self _).trans ((bound_mono_pow hA he hb' u).trans
    (mul_le_mul_of_nonneg_right (hm.le.trans (pow_le_pow_right₀ (by norm_num) hb)) (by positivity)))

private lemma shiftBound (hs : Once mat tr K) (hp : ∀ i, PolyBounded (φ i)) (a : ℕ) :
    ∃ b : ℕ, ∀ k ≤ K, ∀ γ x, 2 ≤ x →
      (∀ j < k, ∀ i < j, |dStar mat tr 1 φ γ (law mat tr φ γ j) i| ≤ x^a) →
      Shifts mat tr φ γ k (a+b) b x := by
  obtain ⟨b,hb⟩ := inputBound hp K
  refine ⟨b,fun k hk γ x hx hd j hj u => ?_⟩
  let μ := law mat tr φ γ j
  have hn := hs.initial (hj.trans_le hk) φ μ
  have hx' : 0 ≤ x := by linarith
  rw [shift,meanStar,hn,sum_empty,zero_add]
  let S := retained mat tr 1 φ μ (oppClass mat tr j)
  have he : S ⊆ range j := filter_subset ..
  apply (abs_sum_le_sum_abs ..).trans
  calc
    _ ≤ ∑ i ∈ S, x^a * |inp 1 φ j i u| := sum_le_sum fun i hi => by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (hd j hj i (mem_range.mp (he hi))) (abs_nonneg _)
    _ ≤ ∑ i ∈ range j, x^a * |inp 1 φ j i u| :=
      sum_le_sum_of_subset_of_nonneg he (fun _ _ _ => by positivity)
    _ ≤ _ := by
      rw [← mul_sum, pow_add, mul_assoc]
      exact mul_le_mul_of_nonneg_left ((hb j (hj.trans_le hk) u).trans
        (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by norm_num) hx _) (by positivity))) (by positivity)

/-- Maximum of one and all inverse pivots strictly before the current instruction. -/
def previous (q : ℕ → ℝ) : ℕ → ℝ
  | 0 => 1
  | j+1 => max (previous q j) (q j)⁻¹

private lemma previous_le {q : ℕ → ℝ} {T : ℝ} (ht : 1 ≤ T) {k : ℕ} (h : ∀ i < k, (q i)⁻¹ ≤ T) :
    previous q k ≤ T := by
  induction k with
  | zero => exact ht
  | succ k ih => exact max_le (ih fun i hi => h i (by omega)) (h k (by omega))

/-- Population pivot floor, conditional, with no zero pivots (which the general bound allows): live Borel gates, Stein
bound assumed. Λ is free, so 1/π ≤ T_K(Λ_n) is not established. -/
theorem borel_floor {C : Type} [Fintype C] [DecidableEq C] [Nonempty C]
    (P : Program C M 0) (hs : Once P.mat P.tr K)
    (hm : ∀ i, Measurable fun u => P.gate i u 0) (hp : ∀ i, PolyBounded fun u => P.gate i u 0)
    (hl : ∀ j < K, ¬ (fun u => P.gate j u 0) =ᵐ[stdPi j] 0) (a : ℕ) :
    ∃ B : ℝ, 0 < B ∧ ∃ d : ℕ, ∀ γ Λ, 1 ≤ Λ →
      (∀ j < K, ∀ i < j, |P.stein ⟨1, γ⟩ j i| ≤ (2*(Λ * previous (P.pivot ⟨1, γ⟩) j))^a) →
      ∀ j < K, 0 < P.pivot ⟨1, γ⟩ j ∧ (P.pivot ⟨1, γ⟩ j)⁻¹ ≤ tower B d Λ K := by
  obtain ⟨b,hb⟩ := shiftBound hs hp a
  obtain ⟨B,hB,d,hd⟩ := shiftFloor hs hm hp hl (a+b) b
  refine ⟨B,hB,d,fun γ Λ hΛ h j hj => ?_⟩
  rw [pivot_program]
  refine hd γ Λ hΛ ?_ j hj
  intro k hk T ht hq
  have hx : 1 ≤ Λ*T := one_le_mul_of_one_le_of_one_le hΛ ht
  apply hb k hk γ _ (by linarith)
  intro l hl i hi
  let f := fun i u => P.gate i u 0
  have he : P.freeze ⟨1, γ⟩ = f := funext (moment_free_freeze P _)
  have h' := h l (hl.trans_le hk) i hi
  rw [Program.stein, pop_law_of_frozen P _ f (fun _ _ => by rw [he]), he] at h'
  have hu : previous (P.pivot ⟨1, γ⟩) l ≤ T := previous_le ht fun s hs => by
    rw [pivot_program]
    exact (hq s (hs.trans hl)).2
  have hp' : ∀ l, 1 ≤ previous (P.pivot ⟨1, γ⟩) l := by
    intro l
    induction l with
    | zero => exact le_rfl
    | succ l ih => exact ih.trans (le_max_left ..)
  apply h'.trans
  have := zero_le_one.trans (hp' l)
  have := zero_le_one.trans hΛ
  gcongr

end TensorEngine.BorelFeedback.VarDim.Tower
