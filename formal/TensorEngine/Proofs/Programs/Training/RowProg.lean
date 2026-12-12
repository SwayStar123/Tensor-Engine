/- Row programs: the general limit theorem behind several training steps, batches, Adam and relu.

   With fixed fan-in d and no n × n matrix, every quantity a one-hidden-layer network computes during training
   is a row average (1/n) Σ_i F(θ, E i) of a function of the iid row E i and of finitely many random scalars θ
   (the loss gradients χ_(t,b), one per step and sample). This file proves, once:

   * `LocPolyS T F θ0 Bad`: F(θ, ·) measurable; near θ0 (pd ≤ 1) |F| ≤ C(1 + ‖r‖)^q; and for pd T θ θ0 ≤ δ and r
     outside a "bad" set Bad δ, |F θ r − F θ0 r| ≤ C(1 + ‖r‖)^q pd T θ θ0. `BadOK`: the bad sets are measurable
     and their measure → 0 as δ → 0⁺. `LPS` = some bad family with both. Bad sets are what lets relu' (a jump)
     in: near the kink a small change of θ flips relu', but that region has vanishing mass when the limit
     pre-activation has no atom at 0 (`LPS.jump`, the sandwich argument).
   * closure of `LPS` under rows of polynomial growth, coordinates, +, −, ×, finite sums, Lipschitz maps of one
     or two variables, jump maps (`LPS.jump`) and Adam's ratio m / (N + ε) (`LPS.ratio`);
   * `lln_LPS`: the law of large numbers at random parameters converging coordinatewise;
   * `rowProg_limit`: if the realised scalars satisfy θ_p = g_p((1/n) Σ_i F_p(θ, E i)) with F_p reading only
     θ_0..θ_(p-1), then θ_p → θ*_p (`progStar`, the limit recursion), by strong induction. -/
import Mathlib.MeasureTheory.Order.Group.Lattice
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.Defs
import TensorEngine.Proofs.Programs.Training.LocPoly

open MeasureTheory ProbabilityTheory Finset Filter Topology Set

noncomputable section

namespace TensorEngine.Programs.Training

section Defs

variable {k : ℕ}

/-- Locally Lipschitz at θ0 outside the bad sets, polynomially bounded. -/
def LocPolyS (T : ℕ) (F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ) (θ0 : ℕ → ℝ) (Bad : ℝ → Set (Fin k → ℝ)) : Prop :=
  (∀ θ, Measurable (F θ)) ∧ ∃ C : ℝ, 0 ≤ C ∧ ∃ q : ℕ, ∀ θ r, pd T θ θ0 ≤ 1 →
    |F θ r| ≤ C * (1 + ‖r‖) ^ q ∧
      ∀ δ, pd T θ θ0 ≤ δ → r ∉ Bad δ → |F θ r - F θ0 r| ≤ C * (1 + ‖r‖) ^ q * pd T θ θ0

/-- Bad sets: measurable, with measure → 0 as δ → 0⁺. -/
def BadOK (Bad : ℝ → Set (Fin k → ℝ)) : Prop :=
  (∀ δ > 0, MeasurableSet (Bad δ)) ∧ Tendsto (fun δ => stdPi k (Bad δ)) (𝓝[>] 0) (𝓝 0)

/-- `LocPolyS` for some admissible bad family. -/
def LPS (T : ℕ) (F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ) (θ0 : ℕ → ℝ) : Prop :=
  ∃ Bad : ℝ → Set (Fin k → ℝ), BadOK Bad ∧ LocPolyS T F θ0 Bad

end Defs

section Bad

variable {k : ℕ}

lemma badOK_empty : BadOK (fun _ => (∅ : Set (Fin k → ℝ))) :=
  ⟨fun _ _ => MeasurableSet.empty, by simp⟩

lemma BadOK.union {B₁ B₂ : ℝ → Set (Fin k → ℝ)} (h₁ : BadOK B₁) (h₂ : BadOK B₂) :
    BadOK (fun δ => B₁ δ ∪ B₂ δ) := by
  refine ⟨fun δ hδ => (h₁.1 δ hδ).union (h₂.1 δ hδ), ?_⟩
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by simpa using h₁.2.add h₂.2)
    (fun _ => zero_le) (fun δ => measure_union_le _ _)

/-- The bad set of a jump at 0 of a function of F θ0: the region |F θ0 r| ≤ C(1 + ‖r‖)^q δ. Its measure → 0
    when F θ0 has no atom at 0. -/
lemma badOK_level {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) {C : ℝ} (hC : 0 ≤ C) (q : ℕ)
    (hatom : stdPi k {r | f r = 0} = 0) :
    BadOK (fun δ => {r : Fin k → ℝ | |f r| ≤ C * (1 + ‖r‖) ^ q * δ}) := by
  have hmeas : ∀ δ, MeasurableSet {r : Fin k → ℝ | |f r| ≤ C * (1 + ‖r‖) ^ q * δ} := fun δ =>
    measurableSet_le hf.abs (by fun_prop)
  refine ⟨fun δ _ => hmeas δ, ?_⟩
  have h := tendsto_measure_biInter_gt (μ := stdPi k) (a := (0 : ℝ))
    (s := fun δ => {r : Fin k → ℝ | |f r| ≤ C * (1 + ‖r‖) ^ q * δ})
    (fun δ _ => (hmeas δ).nullMeasurableSet)
    (fun i j _ hij r hr => by
      simp only [mem_setOf_eq] at hr ⊢
      exact hr.trans (mul_le_mul_of_nonneg_left hij (by positivity)))
    ⟨1, one_pos, measure_ne_top _ _⟩
  have hsub : (⋂ δ > (0 : ℝ), {r : Fin k → ℝ | |f r| ≤ C * (1 + ‖r‖) ^ q * δ}) ⊆ {r | f r = 0} := by
    intro r hr
    simp only [mem_iInter, mem_setOf_eq] at hr
    by_contra hne
    have hpos : 0 < |f r| := abs_pos.2 hne
    have hc : 0 ≤ C * (1 + ‖r‖) ^ q := by positivity
    have := hr (|f r| / (2 * (C * (1 + ‖r‖) ^ q + 1))) (by positivity)
    have h2 : C * (1 + ‖r‖) ^ q * (|f r| / (2 * (C * (1 + ‖r‖) ^ q + 1))) < |f r| := by
      rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
      nlinarith
    linarith
  rw [measure_mono_null hsub hatom] at h
  exact h

end Bad

/-! ### Closure -/

section Closure

variable {k T : ℕ} {θ0 : ℕ → ℝ}

lemma LPS.of_row {a : (Fin k → ℝ) → ℝ} (ha : Measurable a) {C : ℝ} (hC : 0 ≤ C) (q : ℕ)
    (hb : ∀ r, |a r| ≤ C * (1 + ‖r‖) ^ q) : LPS T (fun _ => a) θ0 :=
  ⟨_, badOK_empty, fun _ => ha, C, hC, q, fun θ r _ => ⟨hb r, fun δ _ _ => by
    simp only [sub_self, abs_zero]; exact mul_nonneg (by positivity) (pd_nonneg _ _ _)⟩⟩

lemma LPS.const (c : ℝ) : LPS (k := k) T (fun _ _ => c) θ0 :=
  LPS.of_row measurable_const (abs_nonneg c) 0 fun r => by simp

lemma LPS.coord {s : ℕ} (hs : s < T) : LPS (k := k) T (fun θ _ => θ s) θ0 := by
  refine ⟨_, badOK_empty, fun _ => measurable_const, |θ0 s| + 1, by positivity, 0, fun θ r h => ⟨?_, ?_⟩⟩
  · simp only [pow_zero, mul_one]
    have := (abs_sub_le_pd hs θ θ0).trans h
    have := abs_sub_abs_le_abs_sub (θ s) (θ0 s)
    linarith
  · intro δ _ _
    simp only [pow_zero, mul_one]
    exact (abs_sub_le_pd hs θ θ0).trans
      (le_mul_of_one_le_left (pd_nonneg _ _ _) (by linarith [abs_nonneg (θ0 s)]))

lemma LPS.congr {F G : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LPS T F θ0) (h : ∀ θ r, F θ r = G θ r) :
    LPS T G θ0 := by
  have : F = G := funext fun θ => funext fun r => h θ r
  exact this ▸ hF

/-- Lipschitz maps of two variables (|f x y − f x' y'| ≤ L(|x − x'| + |y − y'|)). -/
lemma LPS.comp₂ {F G : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LPS T F θ0) (hG : LPS T G θ0) {f : ℝ → ℝ → ℝ}
    {L : ℝ} (hf : ∀ x y x' y', |f x y - f x' y'| ≤ L * (|x - x'| + |y - y'|)) :
    LPS T (fun θ r => f (F θ r) (G θ r)) θ0 := by
  obtain ⟨B₁, hB₁, hFm, C1, hC1, q1, hF⟩ := hF
  obtain ⟨B₂, hB₂, hGm, C2, hC2, q2, hG⟩ := hG
  have hL : 0 ≤ L := by
    have := hf 1 0 0 0
    norm_num at this
    exact (abs_nonneg _).trans this
  have hfc : Continuous fun p : ℝ × ℝ => f p.1 p.2 := by
    refine Metric.continuous_iff.2 fun p ε hε => ⟨ε / (2 * (L + 1)), by positivity, fun p' hp' => ?_⟩
    rw [Prod.dist_eq, max_lt_iff] at hp'
    rw [Real.dist_eq]
    have h1 := hf p'.1 p'.2 p.1 p.2
    rw [Real.dist_eq] at hp'
    have : L * (|p'.1 - p.1| + |p'.2 - p.2|) < ε := by
      calc L * (|p'.1 - p.1| + |p'.2 - p.2|) ≤ L * (ε / (2 * (L + 1)) + ε / (2 * (L + 1))) := by
            gcongr
            · exact hp'.1.le
            · exact hp'.2.le
        _ = ε * (L / (L + 1)) := by field_simp; ring
        _ < ε := mul_lt_of_lt_one_right hε (by rw [div_lt_one (by positivity)]; linarith)
    linarith
  refine ⟨fun δ => B₁ δ ∪ B₂ δ, hB₁.union hB₂,
    fun θ => hfc.measurable.comp ((hFm θ).prodMk (hGm θ)), |f 0 0| + L * (C1 + C2), by positivity,
    q1 + q2, fun θ r h => ⟨?_, fun δ hδ hr => ?_⟩⟩
  · obtain ⟨hF1, -⟩ := hF θ r h
    obtain ⟨hG1, -⟩ := hG θ r h
    have e1 := pow_le_pow_add_left r q1 q2
    have e2 := pow_le_pow_add_right r q1 q2
    have hs : 1 ≤ (1 + ‖r‖) ^ (q1 + q2) := one_le_pow₀ (one_le_one_add_norm r)
    have h0 := hf (F θ r) (G θ r) 0 0
    simp only [sub_zero] at h0
    have h00 : |f (F θ r) (G θ r)| ≤ |f 0 0| + L * (|F θ r| + |G θ r|) := by
      have := abs_sub_abs_le_abs_sub (f (F θ r) (G θ r)) (f 0 0)
      linarith
    calc |f (F θ r) (G θ r)| ≤ |f 0 0| + L * (|F θ r| + |G θ r|) := h00
      _ ≤ |f 0 0| * (1 + ‖r‖) ^ (q1 + q2) + L * (C1 * (1 + ‖r‖) ^ (q1 + q2) + C2 * (1 + ‖r‖) ^ (q1 + q2)) := by
          gcongr
          · exact le_mul_of_one_le_right (abs_nonneg _) hs
          · exact hF1.trans (mul_le_mul_of_nonneg_left e1 hC1)
          · exact hG1.trans (mul_le_mul_of_nonneg_left e2 hC2)
      _ = _ := by ring
  · simp only [Set.mem_union, not_or] at hr
    obtain ⟨-, hF2⟩ := hF θ r h
    obtain ⟨-, hG2⟩ := hG θ r h
    have e1 := pow_le_pow_add_left r q1 q2
    have e2 := pow_le_pow_add_right r q1 q2
    have hp := pd_nonneg T θ θ0
    have hs : 0 ≤ (1 + ‖r‖) ^ (q1 + q2) * pd T θ θ0 := by positivity
    calc |f (F θ r) (G θ r) - f (F θ0 r) (G θ0 r)| ≤ L * (|F θ r - F θ0 r| + |G θ r - G θ0 r|) := hf _ _ _ _
      _ ≤ L * (C1 * (1 + ‖r‖) ^ (q1 + q2) * pd T θ θ0 + C2 * (1 + ‖r‖) ^ (q1 + q2) * pd T θ θ0) := by
          gcongr
          · exact (hF2 δ hδ hr.1).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left e1 hC1) hp)
          · exact (hG2 δ hδ hr.2).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left e2 hC2) hp)
      _ ≤ (|f 0 0| + L * (C1 + C2)) * (1 + ‖r‖) ^ (q1 + q2) * pd T θ θ0 := by
          nlinarith [mul_nonneg (abs_nonneg (f 0 0)) hs]

lemma LPS.add {F G : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LPS T F θ0) (hG : LPS T G θ0) :
    LPS T (fun θ r => F θ r + G θ r) θ0 :=
  hF.comp₂ hG (f := (· + ·)) (L := 1) fun x y x' y' => by
    rw [one_mul, show x + y - (x' + y') = (x - x') + (y - y') by ring]
    exact abs_add_le _ _

lemma LPS.sub {F G : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LPS T F θ0) (hG : LPS T G θ0) :
    LPS T (fun θ r => F θ r - G θ r) θ0 :=
  hF.comp₂ hG (f := (· - ·)) (L := 1) fun x y x' y' => by
    rw [one_mul, show x - y - (x' - y') = (x - x') - (y - y') by ring]
    exact abs_sub _ _

/-- Lipschitz maps of one variable. -/
lemma LPS.comp {F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LPS T F θ0) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ L * |x - y|) : LPS T (fun θ r => φ (F θ r)) θ0 := by
  have hL := lip_nonneg hφ
  have h := hF.comp₂ hF (f := fun x _ => φ x) (L := L) fun x y x' y' =>
    (hφ x x').trans (mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (abs_nonneg _)) hL)
  exact h

lemma LPS.mul {F G : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LPS T F θ0) (hG : LPS T G θ0) :
    LPS T (fun θ r => F θ r * G θ r) θ0 := by
  obtain ⟨B₁, hB₁, hFm, C1, hC1, q1, hF⟩ := hF
  obtain ⟨B₂, hB₂, hGm, C2, hC2, q2, hG⟩ := hG
  refine ⟨fun δ => B₁ δ ∪ B₂ δ, hB₁.union hB₂, fun θ => (hFm θ).mul (hGm θ), 2 * (C1 * C2), by positivity,
    q1 + q2, fun θ r h => ⟨?_, fun δ hδ hr => ?_⟩⟩
  · obtain ⟨hF1, -⟩ := hF θ r h
    obtain ⟨hG1, -⟩ := hG θ r h
    have hs : 0 ≤ (1 + ‖r‖) := by positivity
    rw [abs_mul]
    calc |F θ r| * |G θ r| ≤ (C1 * (1 + ‖r‖) ^ q1) * (C2 * (1 + ‖r‖) ^ q2) := by gcongr
      _ = C1 * C2 * (1 + ‖r‖) ^ (q1 + q2) := by ring
      _ ≤ 2 * (C1 * C2) * (1 + ‖r‖) ^ (q1 + q2) := by
          linarith [mul_nonneg (mul_nonneg hC1 hC2) (pow_nonneg hs (q1 + q2))]
  · simp only [Set.mem_union, not_or] at hr
    have h0 : pd T θ0 θ0 ≤ 1 := by rw [pd_self]; exact zero_le_one
    obtain ⟨hF1, hF2⟩ := hF θ r h
    obtain ⟨hG1', -⟩ := hG θ0 r h0
    obtain ⟨-, hG2⟩ := hG θ r h
    calc |F θ r * G θ r - F θ0 r * G θ0 r| = |F θ r * (G θ r - G θ0 r) + G θ0 r * (F θ r - F θ0 r)| := by
          ring_nf
      _ ≤ |F θ r| * |G θ r - G θ0 r| + |G θ0 r| * |F θ r - F θ0 r| := by
          refine (abs_add_le _ _).trans (le_of_eq ?_)
          rw [abs_mul, abs_mul]
      _ ≤ (C1 * (1 + ‖r‖) ^ q1) * (C2 * (1 + ‖r‖) ^ q2 * pd T θ θ0)
          + (C2 * (1 + ‖r‖) ^ q2) * (C1 * (1 + ‖r‖) ^ q1 * pd T θ θ0) := by
          gcongr
          · exact hG2 δ hδ hr.2
          · exact hF2 δ hδ hr.1
      _ = 2 * (C1 * C2) * (1 + ‖r‖) ^ (q1 + q2) * pd T θ θ0 := by ring

lemma LPS.const_mul {F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LPS T F θ0) (c : ℝ) :
    LPS T (fun θ r => c * F θ r) θ0 :=
  (LPS.const c).mul hF

lemma LPS.sum {ι : Type*} (s : Finset ι) {F : ι → (ℕ → ℝ) → (Fin k → ℝ) → ℝ}
    (hF : ∀ j ∈ s, LPS T (F j) θ0) : LPS T (fun θ r => ∑ j ∈ s, F j θ r) θ0 := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (LPS.const (k := k) (T := T) (θ0 := θ0) 0)
  | insert j s hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (hF j (Finset.mem_insert_self j s)).add (ih fun i hi => hF i (Finset.mem_insert_of_mem hi))

/-- The horizon can be enlarged. -/
lemma LPS.mono {F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} {T' : ℕ} (hF : LPS T F θ0) (hT : T ≤ T') :
    LPS T' F θ0 := by
  obtain ⟨B, hB, hFm, C, hC, q, h⟩ := hF
  have hpd : ∀ θ, pd T θ θ0 ≤ pd T' θ θ0 := fun θ =>
    (pi_norm_le_iff_of_nonneg (pd_nonneg _ _ _)).2 fun s => by
      simpa [Real.norm_eq_abs] using abs_sub_le_pd (lt_of_lt_of_le s.2 hT) θ θ0
  refine ⟨B, hB, hFm, C, hC, q, fun θ r h1 => ⟨(h θ r ((hpd θ).trans h1)).1, fun δ hδ hr => ?_⟩⟩
  exact ((h θ r ((hpd θ).trans h1)).2 δ ((hpd θ).trans hδ) hr).trans
    (mul_le_mul_of_nonneg_left (hpd θ) (by positivity))

/-- **Jump maps (the sandwich).** φ' bounded and Lipschitz on each side of 0 (relu' = 1[x > 0] with any value
    at 0): φ'(F) is `LPS` provided the limit F θ0 has no atom at 0. -/
lemma LPS.jump {F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LPS T F θ0) {ψ : ℝ → ℝ} {M L : ℝ}
    (hψm : Measurable ψ) (hM : ∀ x, |ψ x| ≤ M) (hL : 0 ≤ L)
    (hpos : ∀ x y, 0 < x → 0 < y → |ψ x - ψ y| ≤ L * |x - y|)
    (hneg : ∀ x y, x < 0 → y < 0 → |ψ x - ψ y| ≤ L * |x - y|)
    (hatom : stdPi k {r | F θ0 r = 0} = 0) : LPS T (fun θ r => ψ (F θ r)) θ0 := by
  obtain ⟨B, hB, hFm, C, hC, q, hF⟩ := hF
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  refine ⟨fun δ => B δ ∪ {r | |F θ0 r| ≤ C * (1 + ‖r‖) ^ q * δ}, hB.union (badOK_level (hFm θ0) hC q hatom),
    fun θ => hψm.comp (hFm θ), M + L * C, by positivity, q, fun θ r h => ⟨?_, fun δ hδ hr => ?_⟩⟩
  · have hs : 1 ≤ (1 + ‖r‖) ^ q := one_le_pow₀ (one_le_one_add_norm r)
    calc |ψ (F θ r)| ≤ M := hM _
      _ ≤ M + L * C := le_add_of_nonneg_right (mul_nonneg hL hC)
      _ ≤ (M + L * C) * (1 + ‖r‖) ^ q := le_mul_of_one_le_right (by positivity) hs
  · simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hr
    obtain ⟨hrB, hlev⟩ := hr
    obtain ⟨-, hF2⟩ := hF θ r h
    have hd := hF2 δ hδ hrB
    have hdd : |F θ r - F θ0 r| < |F θ0 r| :=
      hd.trans_lt (lt_of_le_of_lt (mul_le_mul_of_nonneg_left hδ (by positivity)) hlev)
    have hsame : |ψ (F θ r) - ψ (F θ0 r)| ≤ L * |F θ r - F θ0 r| := by
      rcases lt_trichotomy (F θ0 r) 0 with hn | hz | hp
      · have : F θ r < 0 := by
          rw [abs_of_neg hn] at hdd
          have := (abs_lt.1 hdd).2
          linarith
        exact hneg _ _ this hn
      · rw [hz, abs_zero] at hdd
        exact absurd hdd (not_lt.2 (abs_nonneg _))
      · have : 0 < F θ r := by
          rw [abs_of_pos hp] at hdd
          have := (abs_lt.1 hdd).1
          linarith
        exact hpos _ _ this hp
    have hs : 0 ≤ (1 + ‖r‖) ^ q * pd T θ θ0 := by have := pd_nonneg T θ θ0; positivity
    calc |ψ (F θ r) - ψ (F θ0 r)| ≤ L * (C * (1 + ‖r‖) ^ q * pd T θ θ0) :=
          hsame.trans (mul_le_mul_of_nonneg_left hd hL)
      _ ≤ (M + L * C) * (1 + ‖r‖) ^ q * pd T θ θ0 := by nlinarith [mul_nonneg hM0 hs]

/-- **Adam's ratio.** m / (N + ε) with N ≥ 0 is `LPS` (ε > 0): |m/(N + ε)| ≤ |m|/ε has polynomial growth, so no
    bound of m by N is needed. -/
lemma LPS.ratio {F N : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LPS T F θ0) (hN : LPS T N θ0)
    (hN0 : ∀ θ r, 0 ≤ N θ r) {ε : ℝ} (hε : 0 < ε) :
    LPS T (fun θ r => F θ r / (N θ r + ε)) θ0 := by
  obtain ⟨B₁, hB₁, hFm, C1, hC1, q1, hF⟩ := hF
  obtain ⟨B₂, hB₂, hNm, C2, hC2, q2, hN'⟩ := hN
  have hC : C1 ≤ C1 + C1 * C2 / ε := le_add_of_nonneg_right (by positivity)
  refine ⟨fun δ => B₁ δ ∪ B₂ δ, hB₁.union hB₂, fun θ => (hFm θ).div ((hNm θ).add measurable_const),
    (C1 + C1 * C2 / ε) / ε, by positivity, q1 + q2, fun θ r h => ⟨?_, fun δ hδ hr => ?_⟩⟩
  · obtain ⟨hF1, -⟩ := hF θ r h
    have hpos : 0 < N θ r + ε := by linarith [hN0 θ r]
    rw [abs_div, abs_of_pos hpos, div_mul_eq_mul_div]
    calc |F θ r| / (N θ r + ε) ≤ |F θ r| / ε :=
          div_le_div_of_nonneg_left (abs_nonneg _) hε (by linarith [hN0 θ r])
      _ ≤ _ := by
          gcongr
          exact hF1.trans (mul_le_mul hC (pow_le_pow_add_left r q1 q2) (by positivity) (by positivity))
  · simp only [Set.mem_union, not_or] at hr
    obtain ⟨-, hF2⟩ := hF θ r h
    obtain ⟨-, hN2⟩ := hN' θ r h
    obtain ⟨hF0, -⟩ := hF θ0 r (by rw [pd_self]; exact zero_le_one)
    set P := 1 + ‖r‖
    have hP : 0 ≤ P := by positivity
    have hp := pd_nonneg T θ θ0
    have hpos : 0 < N θ r + ε := by linarith [hN0 θ r]
    have hpos0 : 0 < N θ0 r + ε := by linarith [hN0 θ0 r]
    -- |F θ0 / (N θ0 + ε)| ≤ K with K polynomial in r
    set K := C1 * P ^ q1 / ε
    have key : |F θ r / (N θ r + ε) - F θ0 r / (N θ0 r + ε)|
        ≤ (|F θ r - F θ0 r| + K * |N θ r - N θ0 r|) / ε := by
      have e : F θ r / (N θ r + ε) - F θ0 r / (N θ0 r + ε)
          = (F θ r - F θ0 r) / (N θ r + ε) + (F θ0 r / (N θ0 r + ε)) * ((N θ0 r - N θ r) / (N θ r + ε)) := by
        field_simp
        ring
      have hq : |F θ0 r / (N θ0 r + ε)| ≤ K := by
        rw [abs_div, abs_of_pos hpos0]
        exact (div_le_div_of_nonneg_left (abs_nonneg _) hε (by linarith [hN0 θ0 r])).trans
          (div_le_div_of_nonneg_right hF0 hε.le)
      rw [e]
      have t1 : |(F θ r - F θ0 r) / (N θ r + ε)| ≤ |F θ r - F θ0 r| / ε := by
        rw [abs_div, abs_of_pos hpos]
        exact div_le_div_of_nonneg_left (abs_nonneg _) hε (by linarith [hN0 θ r])
      have t2 : |(N θ0 r - N θ r) / (N θ r + ε)| ≤ |N θ r - N θ0 r| / ε := by
        rw [abs_div, abs_of_pos hpos, abs_sub_comm]
        exact div_le_div_of_nonneg_left (abs_nonneg _) hε (by linarith [hN0 θ r])
      calc _ ≤ |(F θ r - F θ0 r) / (N θ r + ε)| + |F θ0 r / (N θ0 r + ε)| * |(N θ0 r - N θ r) / (N θ r + ε)| := by
            refine (abs_add_le _ _).trans (le_of_eq ?_)
            rw [abs_mul]
        _ ≤ |F θ r - F θ0 r| / ε + K * (|N θ r - N θ0 r| / ε) :=
            add_le_add t1 (mul_le_mul hq t2 (abs_nonneg _) (by positivity))
        _ = _ := by ring
    refine key.trans ?_
    rw [div_le_iff₀ hε]
    have h1 := (hF2 δ hδ hr.1).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (pow_le_pow_add_left r q1 q2) hC1) hp)
    have h2 := mul_le_mul_of_nonneg_left (hN2 δ hδ hr.2) (by positivity : 0 ≤ K)
    have : (C1 + C1 * C2 / ε) / ε * P ^ (q1 + q2) * pd T θ θ0 * ε
        = C1 * P ^ (q1 + q2) * pd T θ θ0 + K * (C2 * P ^ q2 * pd T θ θ0) := by
      simp only [K, pow_add]
      field_simp
    rw [this]
    linarith

end Closure

/-! ### The law of large numbers -/

section LLN

variable {k T : ℕ}

theorem lln_LPS {F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} {θs : ℕ → ℝ} (hF : LPS T F θs)
    {θ : ∀ n, (Fin n → Fin k → ℝ) → ℕ → ℝ}
    (hθ : ∀ s < T, CvP (fun n => Limits.weightLaw n k) (fun n E => θ n E s) (θs s)) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => (∑ i, F (θ n E) (E i)) / n)
      (∫ r, F θs r ∂(stdPi k)) := by
  obtain ⟨Bad, ⟨hBm, hBt⟩, hFm, C, hC, q, hb⟩ := hF
  have h0 : pd T θs θs ≤ 1 := by rw [pd_self]; exact zero_le_one
  set K : (Fin k → ℝ) → ℝ := fun r => C * (1 + ‖r‖) ^ q with hKdef
  have hK0 : ∀ r, 0 ≤ K r := fun r => by positivity
  have hKm : Measurable K := by fun_prop
  have hKL : MemLp K 2 (stdPi k) :=
    memLp_of_pow_bound hKm.aestronglyMeasurable hC q fun r => by rw [abs_of_nonneg (hK0 r)]
  have hFL : MemLp (F θs) 2 (stdPi k) :=
    memLp_of_pow_bound (hFm θs).aestronglyMeasurable hC q fun r => (hb θs r h0).1
  have hA := lln_memLp hFL
  have hB := lln_memLp hKL
  set a := ∫ r, F θs r ∂(stdPi k)
  set b := ∫ r, K r ∂(stdPi k)
  intro ε hε
  -- a δ ∈ (0, 1) whose bad set carries little of 2K
  have hset := (hKL.integrable one_le_two).const_mul 2 |>.tendsto_setIntegral_nhds_zero
    (l := 𝓝[>] (0 : ℝ)) (s := Bad) hBt
  have hev : ∀ᶠ δ in 𝓝[>] (0 : ℝ), (∫ r in Bad δ, 2 * K r ∂(stdPi k)) < ε / 4 ∧ δ < 1 ∧ 0 < δ :=
    ((hset.eventually (gt_mem_nhds (by positivity : (0 : ℝ) < ε / 4))).and
      (((tendsto_nhdsWithin_of_tendsto_nhds tendsto_id).eventually (gt_mem_nhds one_pos)).and
        self_mem_nhdsWithin))
  obtain ⟨δ, hδJ, hδ1, hδ0⟩ := hev.exists
  set J : (Fin k → ℝ) → ℝ := (Bad δ).indicator fun r => 2 * K r
  have hJL : MemLp J 2 (stdPi k) := (hKL.const_mul 2).indicator (hBm δ hδ0)
  have hJ0 : ∀ r, 0 ≤ J r := fun r => Set.indicator_nonneg (fun r _ => by positivity) r
  have hJint : ∫ r, J r ∂(stdPi k) < ε / 4 := by
    rw [integral_indicator (hBm δ hδ0)]
    exact hδJ
  have hC' := lln_memLp hJL
  set c := ∫ r, J r ∂(stdPi k)
  set δ' : ℝ := min δ (ε / (4 * (|b| + 1)))
  have hδ'0 : 0 < δ' := lt_min hδ0 (by positivity)
  have hδ'δ : δ' ≤ δ := min_le_left _ _
  have hδ'b : δ' * (|b| + 1) ≤ ε / 4 := by
    have h1 : δ' ≤ ε / (4 * (|b| + 1)) := min_le_right _ _
    calc δ' * (|b| + 1) ≤ ε / (4 * (|b| + 1)) * (|b| + 1) := by gcongr
      _ = ε / 4 := by field_simp
  -- the pointwise bound
  have hpt : ∀ θ' r, pd T θ' θs ≤ δ → |F θ' r - F θs r| ≤ pd T θ' θs * K r + J r := by
    intro θ' r h
    have h1 : pd T θ' θs ≤ 1 := h.trans hδ1.le
    by_cases hr : r ∈ Bad δ
    · have hJr : J r = 2 * K r := Set.indicator_of_mem hr _
      have := (hb θ' r h1).1
      have := (hb θs r h0).1
      have := abs_sub (F θ' r) (F θs r)
      nlinarith [mul_nonneg (pd_nonneg T θ' θs) (hK0 r)]
    · have hJr : J r = 0 := Set.indicator_of_notMem hr _
      rw [hJr, add_zero, mul_comm]
      exact (hb θ' r h1).2 δ h hr
  have hsub : ∀ n, {E : Fin n → Fin k → ℝ | ε ≤ |(∑ i, F (θ n E) (E i)) / n - a|}
      ⊆ (({E | ε / 4 ≤ |(∑ i, F θs (E i)) / n - a|} ∪ ⋃ s : Fin T, {E | δ' ≤ |θ n E s - θs s|})
        ∪ {E | 1 ≤ |(∑ i, K (E i)) / n - b|}) ∪ {E | ε / 4 ≤ |(∑ i, J (E i)) / n - c|} := by
    intro n E hE
    by_contra hcon
    simp only [Set.mem_union, Set.mem_iUnion, Set.mem_setOf_eq, not_or, not_exists, not_le] at hcon hE
    obtain ⟨⟨⟨hA', hθ'⟩, hB'⟩, hJ'⟩ := hcon
    have hpd : pd T (θ n E) θs < δ' := pd_lt_of_forall hδ'0 fun s hs => hθ' ⟨s, hs⟩
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hBle : (∑ i, K (E i)) / n ≤ |b| + 1 := by
      have := (abs_lt.1 hB').2
      linarith [le_abs_self b]
    have hJle : (∑ i, J (E i)) / n < c + ε / 4 := by
      have := (abs_lt.1 hJ').2
      linarith
    have hdiff : |(∑ i, F (θ n E) (E i)) / n - (∑ i, F θs (E i)) / n|
        ≤ pd T (θ n E) θs * ((∑ i, K (E i)) / n) + (∑ i, J (E i)) / n := by
      rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib, mul_div_assoc', ← add_div,
        Finset.mul_sum, ← Finset.sum_add_distrib]
      exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
        (sum_le_sum fun i _ => hpt _ _ (hpd.le.trans hδ'δ))) hn
    have h1 : pd T (θ n E) θs * ((∑ i, K (E i)) / n) ≤ pd T (θ n E) θs * (|b| + 1) :=
      mul_le_mul_of_nonneg_left hBle (pd_nonneg _ _ _)
    have h2 : pd T (θ n E) θs * (|b| + 1) < δ' * (|b| + 1) := mul_lt_mul_of_pos_right hpd (by positivity)
    have h3 := abs_sub_le ((∑ i, F (θ n E) (E i)) / n) ((∑ i, F θs (E i)) / n) a
    linarith
  have hU : Tendsto (fun n => ∑ s : Fin T, Limits.weightLaw n k {E | δ' ≤ |θ n E s - θs s|}) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (Finset.univ : Finset (Fin T)) fun s _ => hθ s s.2 δ' hδ'0
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using (((hA (ε / 4) (by positivity)).add hU).add (hB 1 one_pos)).add (hC' (ε / 4) (by positivity)))
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => ?_)
  refine (measure_mono (hsub n)).trans ((measure_union_le _ _).trans (add_le_add_left ?_ _))
  refine (measure_union_le _ _).trans (add_le_add_left ?_ _)
  exact (measure_union_le _ _).trans (add_le_add_right (measure_iUnion_fintype_le _ _) _)

end LLN

/-! ### Row programs -/

section Prog

variable {k : ℕ}

theorem progStar_eq (g : ℕ → ℝ → ℝ) (F : ℕ → (ℕ → ℝ) → (Fin k → ℝ) → ℝ)
    (hF : ∀ p (θ θ' : ℕ → ℝ), (∀ s < p, θ s = θ' s) → ∀ r, F p θ r = F p θ' r) (p : ℕ) :
    progStar g F p = g p (∫ r, F p (progStar g F) r ∂(stdPi k)) := by
  conv_lhs => rw [progStar]
  congr 2
  funext r
  exact hF p _ _ (fun s hs => by simp [hs]) r

/-- **Row programs converge.** If the realised scalars satisfy θ_p = g_p((1/n) Σ_i F_p(θ, E i)), F_p reads only
    θ_0..θ_(p-1) and is `LPS` (horizon p) at the limit, and every g_p is continuous, then θ_p → θ*_p. -/
theorem rowProg_limit (g : ℕ → ℝ → ℝ) (F : ℕ → (ℕ → ℝ) → (Fin k → ℝ) → ℝ) (hg : ∀ p, Continuous (g p))
    (hF : ∀ p (θ θ' : ℕ → ℝ), (∀ s < p, θ s = θ' s) → ∀ r, F p θ r = F p θ' r)
    (hL : ∀ p, LPS p (F p) (progStar g F)) {θ : ∀ n, (Fin n → Fin k → ℝ) → ℕ → ℝ}
    (hid : ∀ n E p, θ n E p = g p ((∑ i, F p (θ n E) (E i)) / n)) (p : ℕ) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => θ n E p) (progStar g F p) := by
  induction p using Nat.strong_induction_on with
  | _ p ih =>
    have hc := (lln_LPS (hL p) (θ := θ) fun s hs => ih s hs).comp (g p) (hg p).continuousAt
    exact CvP.congr_lim (progStar_eq g F hF p).symm (CvP.congr (fun n E => (hid n E p).symm) hc)

end Prog

end TensorEngine.Programs.Training
