import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.VardimRate.BorelTails.Concentration
import TensorEngine.Proofs.VardimRate.BorelTails.Sharp
import TensorEngine.Proofs.VardimRate.BorelTails.Rate
import TensorEngine.Proofs.VardimRate.Shared
import TensorEngine.Proofs.VardimRate.BorelTails.SingleRow
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open VardimRate Forward

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Ratio schedules need not be monotone or injective; the real reference width must diverge. -/
structure RatioSchedule (n : ℕ → C → ℕ) (w : ℕ → ℝ) (r : C → ℝ) : Prop where
  pos : ∀ c, 0 < r c
  width : Tendsto w atTop atTop
  ratio : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (r c))

omit [DecidableEq C] in
/-- A positive ratio schedule eventually stays in a box and escapes every finite minimum width. -/
lemma ratio_eventually_box {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r) :
    ∃ R ≥ (1 : ℝ), Tendsto n atTop (profileAtTop C ⊓ 𝓟 (box R)) := by
  obtain ⟨R, a, ha, hev⟩ := eventually_balanced_minDim hn.pos hn.ratio
  obtain ⟨_, he⟩ := hev.exists
  refine ⟨R, he.1.R_one_le, tendsto_inf.2 ⟨?_, tendsto_principal.2 (hev.mono fun _ h => h.1)⟩⟩
  apply tendsto_comap_iff.2
  apply tendsto_atTop.2
  intro k
  filter_upwards [hev, (tendsto_atTop.1 hn.width) ((k : ℝ) / a)] with m hm hw
  exact_mod_cast (le_trans (((div_le_iff₀ ha).1 hw).trans_eq (mul_comm _ _)) hm.2.2 :
    (k : ℝ) ≤ minDim (n m))

/-- Exact summability at every positive exponent constant. -/
abbrev CostSum := ScaleSummable

/-- First Borel–Cantelli on the actual marginal deviations. -/
def CompleteOn (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ∀ ε > (0 : ℝ), (∑' m, tail P (n m) (center P r) ε) ≠ ∞

/-- Fresh independent draws at occurrence m, even when an earlier occurrence has the same profile. -/
def ProductAS (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ∀ᵐ W ∂Measure.infinitePi (fun m => law P.spec (n m)),
    Tendsto (fun m => average P (n m) (W m) - center P r) atTop (𝓝 0)

/-- Every occurrence-wise coupling, using the existing moving-centre coupling predicate with a constant centre. -/
abbrev AllAS (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ProgramsAS.EveryCouplingAS (fun m => law P.spec (n m)) (fun m => average P (n m)) (fun _ => center P r)

omit [Fintype C] [Nonempty C] in
/-- First and second BC give the exact fixed-observable criterion; no use of a class-optimal upper exponent. -/
theorem vardim_borel_actual_tail_iff (P : Observable C) (n : ℕ → C → ℕ) (r : C → ℝ)
    (hX : ∀ m, Measurable (average P (n m))) :
    (AllAS P n r ↔ CompleteOn P n r) ∧ (ProductAS P n r ↔ CompleteOn P n r) := by
  have h := ProgramsAS.every_coupling_equivalence (fun m => law P.spec (n m)) hX (fun _ => center P r)
  exact ⟨h.2, h.1.symm.trans h.2⟩

/-- Compare the cost scales across a fixed positive multiplicative change of width. -/
lemma scale_lower (H : TailScale) (hH : H.Valid) {a : ℝ} (ha : 0 < a) :
    ∃ c > (0 : ℝ), ∀ᶠ x : ℝ in atTop, ∀ y ≥ a * x, c * H.eval x ≤ H.eval y := by
  cases H with
  | power β =>
    have hβ : 0 < β := hH.1
    refine ⟨a ^ β, Real.rpow_pos_of_pos ha _, ?_⟩
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with x hx y hy
    change a ^ β * x ^ β ≤ y ^ β
    rw [← Real.mul_rpow ha.le hx]
    exact Real.rpow_le_rpow (mul_nonneg ha.le hx) hy hβ.le
  | logarithmic γ =>
    have hγ : 0 < γ := zero_lt_one.trans hH
    refine ⟨(2 : ℝ)⁻¹ ^ γ, by positivity, ?_⟩
    filter_upwards [eventually_ge_atTop (0 : ℝ), eventually_ge_atTop ((a^2)⁻¹)] with x hx hx' y hy
    have ha2 : 0 < a^2 := by positivity
    have hax : 1 ≤ a^2 * x := by
      have hh := mul_le_mul_of_nonneg_left hx' ha2.le
      rwa [mul_inv_cancel₀ ha2.ne'] at hh
    have hxx : x ≤ a^2 * x^2 := by
      nlinarith [mul_le_mul_of_nonneg_right hax hx]
    have hy₀ : 0 ≤ y := (mul_nonneg ha.le hx).trans hy
    have hs : 2+x ≤ (2+y)^2 := by
      nlinarith [sq_nonneg (a*x), mul_le_mul hy hy (mul_nonneg ha.le hx) hy₀]
    have hlog := Real.log_le_log (by linarith : 0 < 2+x) hs
    rw [Real.log_pow] at hlog
    change (2 : ℝ)⁻¹ ^ γ * Real.log (2+x)^γ ≤ Real.log (2+y)^γ
    have hlog0 := Real.log_nonneg (by linarith : 1 ≤ 2+x)
    rw [← Real.mul_rpow (by positivity) hlog0]
    exact Real.rpow_le_rpow (by positivity) (by push_cast at hlog; linarith) hγ.le

/-- Shift the deterministic moving centre using its continuity, then sum the tails. -/
lemma complete_of_upper (P : Observable C) {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ}
    (hn : RatioSchedule n w r) (H : TailScale) (hH : H.Valid) (hs : CostSum H.eval w)
    (z : (C → ℕ) → ℝ) (hz : Tendsto (fun m => z (n m)) atTop (𝓝 (center P r))) (D : Set (C → ℕ))
    (hdom : ∀ᶠ m in atTop, n m ∈ D) (hu : ∀ ε > (0 : ℝ), Upper P D z H.eval ε) :
    CompleteOn P n r := by
  intro ε hε
  obtain ⟨R, a, ha, hev⟩ := eventually_balanced_minDim hn.pos hn.ratio
  obtain ⟨c, hc, hscale⟩ := scale_lower H hH ha
  obtain ⟨K, hK, b, hb, hU⟩ := hu (ε/2) (half_pos hε)
  refine tsum_ne_top_of_eventually_le (b := fun m =>
    ENNReal.ofReal (K * Real.exp (-((b*c) * H.eval (w m)))))
    (fun _ => measure_ne_top _ _) ?_ (((hs (b*c) (mul_pos hb hc)).mul_left K).tsum_ofReal_ne_top)
  have hz' := Metric.tendsto_nhds.1 hz (ε/2) (half_pos hε)
  filter_upwards [hev, hdom, hn.width.eventually hscale, hz'] with m hm hd hs hz'
  calc
    tail P (n m) (center P r) ε ≤ tail P (n m) (z (n m)) (ε/2) := by
      apply measure_mono
      intro W hW
      change ε ≤ |average P (n m) W - center P r| at hW
      change ε / 2 ≤ |average P (n m) W - z (n m)|
      rw [Real.dist_eq] at hz'
      linarith [abs_sub_le (average P (n m) W) (z (n m)) (center P r)]
    _ ≤ _ := (hU (n m) hd).trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left
      (Real.exp_le_exp.2 (neg_le_neg (by
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_left (hs _ hm.2.2) hb.le))) hK.le))

/-- Arbitrarily small lower exponent constants imply necessity for complete convergence. -/
lemma cost_of_complete (K : Observable C → Prop) {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ}
    (hn : RatioSchedule n w r) (H : TailScale) (hH : H.Valid)
    (hl : ∀ a > (0 : ℝ), ∃ P, K P ∧ ∃ ε > (0 : ℝ), LocalLower P r H.eval a ε)
    (hc : ∀ P, K P → CompleteOn P n r) :
    CostSum H.eval w := by
  intro a ha
  obtain ⟨R, κ, hκ, hbal⟩ := eventually_balanced_minDim hn.pos hn.ratio
  obtain ⟨_, hb⟩ := hbal.exists
  let c₀ : C := Classical.arbitrary C
  let B : ℝ := R * (2 * r c₀)
  have hB : 0 < B := mul_pos (zero_lt_one.trans_le hb.1.R_one_le) (mul_pos (by norm_num) (hn.pos c₀))
  obtain ⟨c, hc', hscale⟩ := scale_lower H hH (inv_pos.2 hB)
  obtain ⟨P, hP, ε, hε, hLower⟩ := hl (a*c) (mul_pos ha hc')
  obtain ⟨bad, N, hfin, hsum, hN⟩ := ScaleLocalLower.normalize hLower (fun _ => measure_ne_top _ _) n (hc P hP ε hε)
  have hrat : ∀ᶠ m in atTop, (n m c₀ : ℝ) / w m < 2 * r c₀ :=
    (hn.ratio c₀).eventually (Iio_mem_nhds (by linarith [hn.pos c₀]))
  have hwidth : Tendsto (fun m => (n m P.cls : ℝ)) atTop atTop := by
    refine tendsto_atTop.2 fun T => ?_
    filter_upwards [hbal, (tendsto_atTop.1 hn.width) (T / κ)] with m hm hw
    have ht : T ≤ κ * w m := ((div_le_iff₀ hκ).1 hw).trans_eq (mul_comm _ _)
    exact ht.trans (hm.2.2.trans (hm.1.lower _))
  have hs : Summable fun m => (bad (n m)).toReal := ENNReal.summable_toReal hsum
  apply hs.of_norm_bounded_eventually_nat
  filter_upwards [hbal, hrat, hwidth.eventually hscale,
    (tendsto_atTop.1 hwidth) (N : ℝ)] with m hm hrat hsm hmN
  have hu : (n m P.cls : ℝ) ≤ B * w m := by
    have hnc := ((div_lt_iff₀ hm.2.1).1 hrat).le
    have hv := (hm.1.lower c₀).trans hnc
    have hR₀ : 0 ≤ R := zero_le_one.trans hm.1.R_one_le
    have hu' := mul_le_mul_of_nonneg_left hv hR₀
    exact (hm.1.upper _).trans (by simpa only [B, mul_assoc] using hu')
  have hw : B⁻¹ * (n m P.cls : ℝ) ≤ w m := by
    rw [inv_mul_eq_div]
    exact (div_le_iff₀ hB).2 (hu.trans_eq (mul_comm _ _))
  have he : Real.exp (-(a * H.eval (w m))) ≤ Real.exp (-((a*c) * H.eval (n m P.cls))) := by
    apply Real.exp_le_exp.2
    rw [mul_assoc]
    exact neg_le_neg (mul_le_mul_of_nonneg_left (hsm _ hw) ha.le)
  rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
  exact he.trans (by
    simpa only [ENNReal.toReal_ofReal (Real.exp_pos _).le] using
      ENNReal.toReal_mono (hfin _) (hN (n m) (by exact_mod_cast hmN)))

/-- A class converges in both coupling conventions exactly when the same schedule criterion holds. -/
def ScheduleIffs (K : Observable C → Prop) (n : ℕ → C → ℕ) (r : C → ℝ) (S : Prop) : Prop :=
  ((∀ P, K P → AllAS P n r) ↔ S) ∧ ((∀ P, K P → ProductAS P n r) ↔ S)

/-- Choice of the class criterion used to instantiate the generic coupling iff. -/
def ClassComplete (K : Observable C → Prop) (n : ℕ → C → ℕ) (r : C → ℝ) : Prop :=
  ∀ P, K P → CompleteOn P n r

omit [Fintype C] [Nonempty C] in
/-- Package any complete-convergence class criterion in both coupling conventions. -/
theorem class_coupling_iffs (K : Observable C → Prop) (n : ℕ → C → ℕ) (r : C → ℝ) (S : Prop)
    (hm : ∀ P, K P → ∀ m, Measurable (average P (n m)))
    (hc : ClassComplete K n r ↔ S) : ScheduleIffs K n r S := by
  exact ⟨Iff.trans ⟨fun h P hp => (vardim_borel_actual_tail_iff P n r (hm P hp)).1.1 (h P hp),
      fun h P hp => (vardim_borel_actual_tail_iff P n r (hm P hp)).1.2 (h P hp)⟩ hc,
    Iff.trans ⟨fun h P hp => (vardim_borel_actual_tail_iff P n r (hm P hp)).2.1 (h P hp),
      fun h P hp => (vardim_borel_actual_tail_iff P n r (hm P hp)).2.2 (h P hp)⟩ hc⟩

omit [Fintype C] [Nonempty C] in
/-- The program marginals are measurable, including any finite zero-width prefix before the positive tail. -/
lemma observable_average_measurable (P : Observable C)
    (hp : MeasProgram P.spec P.D) (hm : Measurable P.test) (n : C → ℕ) :
    Measurable (average P n) := by
  let S := P.spec
  have hE : ∀ k ≤ P.D, Measurable fun W : WIdx S n → ℝ => execute S n W k := by
    intro k
    induction k with
    | zero =>
      intro _
      exact measurable_pi_iff.2 fun i => Fin.elim0 i
    | succ k ih =>
      intro hk
      have hprev := ih (Nat.le_of_succ_le hk)
      have hinput (i : ℕ) : Measurable fun W : WIdx S n → ℝ => input S n (execute S n W k) i := by
        have hh : Measurable fun W : WIdx S n → ℝ => history S (S.inputClass k) (execute S n W k) i :=
          measurable_pi_iff.2 fun t => by
            unfold history
            split_ifs
            · exact (measurable_pi_apply i).comp ((measurable_pi_apply t).comp hprev)
            · exact measurable_const
        have he : (fun W : WIdx S n → ℝ => input S n (execute S n W k) i) =
            fun W => S.σ k * S.φ k 0 (history S (S.inputClass k) (execute S n W k) i) := by
          funext W
          unfold input
          rw [hp.momentFree k (Nat.lt_of_succ_le hk)]
        rw [he]
        exact (hp.measurable k (Nat.lt_of_succ_le hk)).comp hh
      refine measurable_pi_iff.2 fun t => ?_
      cases t using Fin.lastCases with
      | cast t =>
        simp only [execute, Fin.snoc_castSucc]
        change Measurable ((fun H : Fin k → ℕ → ℝ => H t) ∘
          (fun W : WIdx S n → ℝ => execute S n W k))
        exact (measurable_pi_apply t).comp hprev
      | last =>
        simp only [execute, Fin.snoc_last]
        refine measurable_pi_iff.2 fun i => ?_
        unfold next
        split_ifs
        all_goals
          unfold Programs.eg
          split_ifs
          · simp only [Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum, matrix]
            exact Measurable.mul (Finset.measurable_sum _ fun j _ =>
              by first | exact (hinput _).mul (measurable_pi_apply _) | exact (measurable_pi_apply _).mul (hinput _))
              measurable_const
          · exact measurable_const
  exact (measurable_empiricalAverage_history S n P.cls hm).comp (hE P.D le_rfl)

/-- Move the population centre to the limiting width ratios. -/
lemma polynomial_schedule_center (P : Observable C) (q b : ℝ) (hq : 0 ≤ q) (hb : 0 ≤ b)
    (hp : Polynomial P q b) {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ}
    (hn : RatioSchedule n w r) :
    Tendsto (fun m => center P (minimumRatios (n m))) atTop (𝓝 (center P r)) := by
  have hc := continuousOn_realLimit P.spec hp.1
    (fun k hk => (hp.2.1 k hk).polyBounded hq) P.cls hp.2.2.1 (hp.2.2.2.polyBounded hb)
  have hr : Tendsto (fun m c => (n m c : ℝ) / w m) atTop (𝓝 r) := tendsto_pi_nhds.2 hn.ratio
  obtain ⟨R, a, ha, hev⟩ := eventually_balanced_minDim hn.pos hn.ratio
  have hpos : ∀ᶠ m in atTop, (fun c => (n m c : ℝ) / w m) ∈ {r | ∀ c, 0 < r c} :=
    hev.mono fun m hm c => div_pos (Nat.cast_pos.2 (hm.1.pos c)) hm.2.1
  refine ((hc r hn.pos).tendsto.comp (tendsto_nhdsWithin_iff.2 ⟨hr, hpos⟩)).congr' ?_
  filter_upwards [hev] with m hm
  have hmin : (0 : ℝ) < minDim (n m) := zero_lt_one.trans_le hm.1.one_le
  have he : minimumRatios (n m) =
      fun c => w m / minDim (n m) * ((n m c : ℝ) / w m) := by
    funext c
    simp only [minimumRatios]
    field_simp [hm.2.1.ne', hmin.ne']
  change P.spec.realLimit (fun c => (n m c : ℝ) / w m) P.cls P.test =
    P.spec.realLimit (minimumRatios (n m)) P.cls P.test
  rw [he, P.spec.realLimit_smul _ (div_pos hm.2.1 hmin).ne']

private theorem box_exp_anti (D T q b : ℕ) (h : T ≤ D) (hq : 1 ≤ q) :
    exponent D q b ≤ exponent T q b := by
  have hq' : (1 : ℝ) ≤ q := by exact_mod_cast hq
  have hpow (a c : ℕ) (h : a ≤ c) : (q : ℝ)^a ≤ (q : ℝ)^c :=
    pow_le_pow_right₀ hq' h
  unfold exponent
  apply min_le_min_left
  apply min_le_min
  · exact one_div_le_one_div_of_le (by positivity) (hpow _ _ (Nat.div_le_div_right h))
  · by_cases hb : (b : ℝ) = 0
    · simp [hb]
    · simp only [ite_eq_right hb]
      have hb' : (0 : ℝ) < b := lt_of_le_of_ne (Nat.cast_nonneg b) (Ne.symm hb)
      exact div_le_div_of_nonneg_left (by norm_num) (by positivity)
        (mul_le_mul_of_nonneg_left (hpow _ _ (Nat.div_le_div_right (Nat.sub_le_sub_right h 1))) hb'.le)

private theorem forward_exp_anti (D T q b : ℕ) (h : T ≤ D) :
    forwardExponent D q b ≤ forwardExponent T q b := by
  unfold forwardExponent
  apply min_le_min_right
  split_ifs with hD hT
  · exact le_rfl
  · omega
  · exact min_le_left _ _
  · exact le_rfl

/-- Integer class exponent is positive and ≤ 1 at admissible labels. -/
lemma oriented_exponent_valid (f : Bool) (D q b : ℕ) (hq : 1 ≤ q) :
    (TailScale.power (orientedExponent f D q b)).Valid := by
  have hq' : (1 : ℝ) ≤ q := by exact_mod_cast hq
  cases f
  · exact polynomial_exponent_valid D hq' (Nat.cast_nonneg _)
  · exact forward_exponent_valid D hq' (Nat.cast_nonneg _)

/-- Polynomial class sufficiency: eventual balance, minimum-width conversion and moving-centre convergence. -/
lemma depth_complete_suff (f : Bool) (D q b : ℕ) (hq : 1 ≤ q) {n : ℕ → C → ℕ} {w : ℕ → ℝ}
    {r : C → ℝ} (hn : RatioSchedule n w r)
    (hs : CostSum (fun x => x ^ orientedExponent f D q b) w) :
    ∀ P : Observable C, DepthClass f D q b P → CompleteOn P n r := by
  intro P hp
  obtain ⟨hd, hdepth, hP, hf⟩ := hp
  obtain ⟨R, hR, hnR⟩ := ratio_eventually_box hn
  have hbox : ∀ᶠ m in atTop, n m ∈ box R := tendsto_principal.1 (hnR.mono_right inf_le_right)
  have hH := oriented_exponent_valid f D q b hq
  have hq' : (1 : ℝ) ≤ q := by exact_mod_cast hq
  have hb : (0 : ℝ) ≤ b := Nat.cast_nonneg _
  cases f
  · refine complete_of_upper P hn _ hH hs (fun m => center P (minimumRatios m)) (polynomial_schedule_center P q b (by linarith) hb hP hn)
      (box R) hbox fun ε hε => ?_
    obtain ⟨K, hK, a, ha, hU⟩ := vardim_borel_stretched_balanced P q b hq' hb hP hd R ε hR hε
    refine ⟨K, hK, a, ha, fun m hm => (hU m hm).trans (ENNReal.ofReal_le_ofReal ?_)⟩
    have hν := (show Balanced m R (minDim m) from hm).one_le
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (neg_le_neg
      (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hν (box_exp_anti D P.D q b hdepth hq)) ha.le))) hK.le
  · have hF := hf rfl
    have hc := Forward.realLimit_eq_one P.spec hF hn.pos P.cls P.test
    have hz : Tendsto (fun _ : ℕ => center P (fun _ => 1)) atTop (𝓝 (center P r)) := by
      rw [show center P r = center P (fun _ => 1) from hc]
      exact tendsto_const_nhds
    refine complete_of_upper P hn _ hH hs (fun _ => center P (fun _ => 1)) hz {m | ∀ c, 0 < m c}
      (hbox.mono fun m hm => (show Balanced (n m) R (minDim (n m)) from hm).pos) fun ε hε => ?_
    obtain ⟨K, hK, a, ha, hU⟩ := vardim_borel_stretched_forward P q b hq' hb hP hd hF ε hε
    refine ⟨K, hK, a, ha, fun m hm => (hU m hm).trans (ENNReal.ofReal_le_ofReal ?_)⟩
    have hν : (1 : ℝ) ≤ minDim m := by exact_mod_cast minDim_pos hm
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (neg_le_neg
      (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hν (forward_exp_anti D P.D q b hdepth)) ha.le))) hK.le

/-- Use the local, tunable lower bounds at the reference ratio of the schedule. -/
lemma depth_witness_for_schedule (f : Bool) (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) :
    ∀ a > (0 : ℝ), ∃ P : Observable C, DepthClass f D q b P ∧ ∃ ε > (0 : ℝ),
      LocalLower P r (TailScale.power (orientedExponent f D q b)).eval a ε := by
  intro a ha
  obtain ⟨P, _, hp, _, ε, hε, hl⟩ := depth_witness f D q b hD hq r hr (Classical.arbitrary C) a ha
  exact ⟨P, hp, ε, hε, hl⟩

/-- Polynomial schedule iff at integer growth labels, with the sharp depth exponent in each orientation regime. -/
theorem vardim_borel_depth_schedule_iff (f : Bool) (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r) :
    ScheduleIffs (DepthClass f D q b) n r (CostSum (fun x => x ^ orientedExponent f D q b) w) :=
  class_coupling_iffs (DepthClass f D q b) n r (CostSum (fun x => x ^ orientedExponent f D q b) w)
    (fun P hp m => observable_average_measurable P hp.2.2.1.1 hp.2.2.1.2.2.1 (n m))
    ⟨cost_of_complete (DepthClass f D q b) hn (.power (orientedExponent f D q b))
      (oriented_exponent_valid f D q b hq) (depth_witness_for_schedule f D q b hD hq r hn.pos),
      depth_complete_suff f D q b hq hn⟩

/-- The fixed-control-power class is restricted to actual forward source normalization. -/
def ForwardControl (h : ℝ) (P : Observable C) : Prop :=
  ControlledAt P h ∧ P.spec.Forward P.D

/-- Use the one-layer controlled witness and take the exponential coefficient large enough. -/
lemma controlled_tunable (h : ℝ) (hh : 0 < h) (hh₂ : h < 2) (r : C → ℝ) (hr : ∀ c, 0 < r c) :
    ∀ a > (0 : ℝ), ∃ P : Observable C, ForwardControl h P ∧ LocalLower P r (logScale (2/h)) a 1 := by
  intro a ha
  have hγ : 0 < 2 / h := div_pos (by norm_num) hh
  obtain ⟨B, hB, hcost⟩ : ∃ B : ℝ, 0 < B ∧ 1 / (2*a) < B ^ (2/h) := by
    obtain ⟨B, hB, ht⟩ := ((eventually_gt_atTop (0 : ℝ)).and
      ((tendsto_rpow_atTop hγ).eventually_gt_atTop (1 / (2*a)))).exists
    exact ⟨B, hB, ht⟩
  have hcost' : 1 / (2 * B ^ (2/h)) < a := by
    have hB' : 0 < B ^ (2/h) := Real.rpow_pos_of_pos hB _
    apply (div_lt_iff₀ (by positivity : 0 < 2 * B ^ (2/h))).2
    have ht := (div_lt_iff₀ (by positivity : 0 < 2*a)).1 hcost
    nlinarith
  obtain ⟨hc, N, hN⟩ := vardim_borel_controlled_lower (Classical.arbitrary C) h B a hh hh₂ hB hcost'
  have hf : (oneRow (Classical.arbitrary C) (expPowerTest h B)).spec.Forward 1 := fun _ _ => rfl
  have he := Forward.realLimit_eq_one _ hf hr (Classical.arbitrary C) (fun u : Fin 1 → ℝ => expPowerTest h B (u 0))
  refine ⟨_, ⟨hc, hf⟩, 1, one_pos, N, ?_⟩
  intro n hn
  simpa only [center, he, one_mul] using hN n hn

/-- TP1 upper rate summed on ratio schedules. -/
lemma controlled_complete_suff (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r)
    (hs : CostSum (logScale (2/h)) w) :
    ∀ P : Observable C, ForwardControl h P → CompleteOn P n r := by
  intro P hp
  obtain ⟨R, _, hnR⟩ := ratio_eventually_box hn
  have hbox : ∀ᶠ m in atTop, n m ∈ box R := tendsto_principal.1 (hnR.mono_right inf_le_right)
  have hc := Forward.realLimit_eq_one P.spec hp.2 hn.pos P.cls P.test
  have hz : Tendsto (fun _ : ℕ => center P (fun _ => 1)) atTop (𝓝 (center P r)) := by
    rw [show center P r = center P (fun _ => 1) from hc]
    exact tendsto_const_nhds
  have hH : (TailScale.logarithmic (2/h)).Valid := (lt_div_iff₀ hh).2 (by simpa using hh₂)
  exact complete_of_upper P hn _ hH hs (fun _ => center P (fun _ => 1)) hz {m | ∀ c, 0 < m c}
    (hbox.mono fun m hm => (show Balanced (n m) R (minDim (n m)) from hm).pos)
    (fun ε hε => vardim_borel_controlled_log_rate P h hh hh₂ hp.1 hp.2 ε hε)

/-- Supply the prescribed unit deviation and the valid log-scale label to the generic tail argument. -/
lemma controlled_witness_for_schedule (h : ℝ) (hh : 0 < h) (hh₂ : h < 2) (r : C → ℝ) (hr : ∀ c, 0 < r c) :
    ∀ a > (0 : ℝ), ∃ P : Observable C, ForwardControl h P ∧
      ∃ ε > (0 : ℝ), LocalLower P r (TailScale.logarithmic (2/h)).eval a ε := by
  intro a ha
  obtain ⟨P, hp, hl⟩ := controlled_tunable h hh hh₂ r hr a ha
  exact ⟨P, hp, 1, one_pos, hl⟩

/-- Exact schedule condition for a common TP1 control power; fresh draws and all couplings are equivalent. -/
theorem vardim_borel_controlled_schedule_iff (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r) :
    ScheduleIffs (ForwardControl h) n r (CostSum (logScale (2/h)) w) :=
  class_coupling_iffs (ForwardControl h) n r (CostSum (logScale (2/h)) w)
    (fun P hp m => observable_average_measurable P hp.1.1 hp.1.2.2.1 (n m))
    ⟨cost_of_complete (ForwardControl h) hn (.logarithmic (2/h))
        ((lt_div_iff₀ hh).2 (by simpa using hh₂))
        (controlled_witness_for_schedule h hh hh₂ r hn.pos),
      controlled_complete_suff h hh hh₂ hn⟩

#print axioms vardim_borel_actual_tail_iff
#print axioms vardim_borel_depth_schedule_iff
#print axioms vardim_borel_controlled_schedule_iff

end TensorEngine.VardimReal.BorelTails
