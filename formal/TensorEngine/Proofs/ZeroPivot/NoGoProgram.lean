import TensorEngine.Proofs.BorelFeedback.FirstColumn
import TensorEngine.Proofs.ZeroPivot.NoGoDecode

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded measurable_eg polyBounded_eg retained limLaw stepRow meanStar qStar)

/-- The gate: zero on the decoded sample, the first scalar elsewhere. -/
def nogoGate (u t₀ t₁ : ℝ) : ℝ := if u ∈ decoded t₁ then 0 else t₀

/-- Two constant-input columns, then a third matrix on the input `g(u₀; θ)`; the scalars read column `c`. -/
def nogo (c : ℕ) (g : ℝ → ℝ → ℝ → ℝ) : Program 3 2 where
  mat := fun k => if k = 0 then 0 else if k = 1 then 1 else 2
  tr := fun _ => false
  time := fun _ => 2
  ordered := fun _ _ _ => le_rfl
  scalar := fun j => if j = 0 then .moment (fun x => eg x.1 c)
    else .moment (fun x => independentMoment (eg x.1 c))
  φ := fun k x => if h : 2 ≤ k then g (eg x.1 0) (x.2 ⟨0, h⟩) (x.2 ⟨1, h⟩) else 1

variable {c : ℕ} {g : ℝ → ℝ → ℝ → ℝ}

lemma nogo_mat (k : ℕ) : (nogo c g).mat k = if k = 0 then 0 else if k = 1 then 1 else 2 := rfl

lemma nogo_tr (k : ℕ) : (nogo c g).tr k = false := rfl

lemma nogo_time (j : Fin 2) : (nogo c g).time j = 2 := rfl

lemma nogo_input {k : ℕ} (h : 2 ≤ k) (u : Row k) (t : Row 2) :
    (nogo c g).input k u t = g (eg u 0) (t 0) (t 1) := by
  simp only [Program.input, nogo, h, dite_true]

lemma nogo_input_early {k : ℕ} (hk : k < 2) (u : Row k) (t : Row 2) : (nogo c g).input k u t = 1 := by
  simp only [Program.input, nogo, show ¬ 2 ≤ k by omega, dite_false]

lemma nogo_freeze_early {k : ℕ} (hk : k < 2) (u : Row k) : (nogo c g).freeze k u = 1 :=
  nogo_input_early hk u _

private lemma nogo_cls_ne {a b : ℕ} (hab : a < b) (hb : b ≤ 2) :
    cls (nogo c g).mat (nogo c g).tr a ≠ cls (nogo c g).mat (nogo c g).tr b ∧
    cls (nogo c g).mat (nogo c g).tr a ≠ oppClass (nogo c g).mat (nogo c g).tr b := by
  interval_cases b <;> interval_cases a <;> simp [cls, oppClass, bClass, nogo_mat, nogo_tr, Fin.ext_iff]

lemma nogo_retained_empty {b : ℕ} (hb : b ≤ 2) {k : ℕ} (hk : k = b) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → Row k → ℝ) (ν : Measure (Row k)) :
    retained (nogo c g).mat (nogo c g).tr σ φ ν (cls (nogo c g).mat (nogo c g).tr b) = ∅ ∧
    retained (nogo c g).mat (nogo c g).tr σ φ ν (oppClass (nogo c g).mat (nogo c g).tr b) = ∅ := by
  subst hk
  constructor <;>
  · refine Finset.filter_eq_empty_iff.2 fun a ha h => ?_
    have := nogo_cls_ne (c := c) (g := g) (Finset.mem_range.1 ha) hb
    first | exact this.1 h.1 | exact this.2 h.1

private lemma nogo_pop_one :
    ((nogo c g).pop 1).law = limLaw (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) 1 1 :=
  first_pop_constant_law _ (nogo_freeze_early (by omega) _)

private lemma nogo_pop_two :
    ((nogo c g).pop 2).law =
      ((limLaw (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) 1 1).prod (gaussianReal 0 1)).map
        (stepRow (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) 1
          (limLaw (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) 1 1)) := by
  rw [square_frozen_law (nogo c g) 2 (fun _ _ => 1)
    (fun j hj => funext fun u => (nogo_freeze_early hj u).symm)]
  rfl

private lemma nogo_meanStar (ν : Measure (Row 1)) (u : Row 1) :
    meanStar (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) 1 ν u = 0 := by
  obtain ⟨h1, h2⟩ := nogo_retained_empty (c := c) (g := g) (b := 1) (by omega) rfl 1 (fun _ _ => 1) ν
  simp [meanStar, h1, h2]

private lemma nogo_qStar (ν : Measure (Row 1)) [IsProbabilityMeasure ν] :
    qStar (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) ν = 1 := by
  obtain ⟨h1, -⟩ := nogo_retained_empty (c := c) (g := g) (b := 1) (by omega) rfl 1 (fun _ _ => 1) ν
  simp [qStar, Programs.Measurable.resStar, h1, Programs.inp]

private lemma eg_snoc_last {k : ℕ} (u : Row k) (y : ℝ) :
    eg (Fin.snoc (α := fun _ => ℝ) u y : Row (k + 1)) k = y := by
  unfold eg
  rw [dif_pos (Nat.lt_succ_self k)]
  exact Fin.snoc_last _ _

private lemma eg_snoc_lt {k s : ℕ} (hs : s < k) (u : Row k) (y : ℝ) :
    eg (Fin.snoc (α := fun _ => ℝ) u y : Row (k + 1)) s = eg u s := by
  simp [eg, hs, hs.trans (Nat.lt_succ_self k), Fin.snoc]

/-- The first two population coordinates are centred. -/
lemma nogo_pop_two_mean (hc : c < 2) :
    ∫ u, eg u c ∂((nogo c g).pop 2).law = 0 := by
  have hν : IsProbabilityMeasure (limLaw (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) 1 1) :=
    Programs.Measurable.isProbabilityMeasure_limLaw (fun _ => measurable_const) 1
  have hf : Measurable (stepRow (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) 1
      (limLaw (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) 1 1)) :=
    Programs.Measurable.measurable_stepRow (fun _ => measurable_const) _
  rw [nogo_pop_two, integral_map (hf.aemeasurable) ((measurable_eg 2 c).aestronglyMeasurable)]
  have hstep (p : Row 1 × ℝ) : stepRow (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) 1
      (limLaw (nogo c g).mat (nogo c g).tr 1 (fun _ _ => 1) 1 1) p =
      Fin.snoc (α := fun _ => ℝ) p.1 p.2 := by
    simp only [stepRow, nogo_meanStar, nogo_qStar, zero_add, Real.sqrt_one, one_mul]
  simp only [hstep]
  have h0 := first_pop_mean (nogo c g) (nogo_freeze_early (by omega) _)
  rw [nogo_pop_one] at h0
  clear hf hstep
  interval_cases c
  · simp only [eg_snoc_lt (Nat.zero_lt_one)]
    rw [integral_fun_fst (fun v : Row 1 => eg v 0)]
    simp only [probReal_univ, one_smul]
    simpa [eg] using h0
  · simp only [eg_snoc_last]
    rw [integral_fun_snd (fun y : ℝ => y)]
    simp only [probReal_univ, one_smul]
    exact integral_id_gaussianReal

lemma nogo_theta_zero (hc : c < 2) : ((nogo c g).pop 2).θ 0 = 0 := by
  rw [population_instruction (P := nogo c g) (k := 2) (0 : Fin 2) rfl]
  change ∫ u, eg u c ∂((nogo c g).pop 2).law = 0
  exact nogo_pop_two_mean hc

lemma nogo_freeze_two (hc : c < 2) (hg0 : ∀ u t₁, g u 0 t₁ = 0) (u : Row 2) :
    (nogo c g).freeze 2 u = 0 := by
  rw [Program.freeze, nogo_input le_rfl, nogo_theta_zero hc]
  exact hg0 _ _

lemma nogo_standing (hc : c < 2) (hgm : Measurable fun p : ℝ × ℝ × ℝ => g p.1 p.2.1 p.2.2)
    (hg0 : ∀ u t₁, g u 0 t₁ = 0) : Standing (nogo c g) 3 := by
  refine ⟨?_, ?_, fun j => (nogo_time j).le.trans (by norm_num), ?_⟩
  · intro k hk
    by_cases h2 : 2 ≤ k
    · have hk2 : k = 2 := by omega
      subst hk2
      have h₀ : Measurable fun x : Row 2 × ({j : Fin 2 // (nogo c g).time j ≤ 2} → ℝ) => x.2 ⟨0, le_rfl⟩ :=
        (measurable_pi_apply _).comp measurable_snd
      have h₁ : Measurable fun x : Row 2 × ({j : Fin 2 // (nogo c g).time j ≤ 2} → ℝ) => x.2 ⟨1, le_rfl⟩ :=
        (measurable_pi_apply _).comp measurable_snd
      exact hgm.comp (((measurable_eg 2 0).comp measurable_fst).prodMk (h₀.prodMk h₁))
    · simp only [nogo, h2, dite_false]
      exact measurable_const
  · intro k hk
    by_cases h2 : 2 ≤ k
    · have hk2 : k = 2 := by omega
      subst hk2
      rw [show (nogo c g).freeze 2 = fun _ => 0 from funext (nogo_freeze_two hc hg0)]
      exact PolyBounded.const 0
    · rw [show (nogo c g).freeze k = fun _ => 1 from funext (nogo_freeze_early (by omega))]
      exact PolyBounded.const 1
  · intro j
    fin_cases j
    · change Measurable (fun x : Row 2 × Row 0 => eg x.1 c) ∧ PolyBounded (fun u : Row 2 => eg u c)
      exact ⟨(measurable_eg 2 c).comp measurable_fst, polyBounded_eg c⟩
    · change Measurable (fun x : Row 2 × Row 1 => independentMoment (eg x.1 c)) ∧
        PolyBounded (fun u : Row 2 => independentMoment (eg u c))
      exact ⟨code_borel.comp ((measurable_eg 2 c).comp measurable_fst), ⟨1, 0, fun u => by
        have h := code_bounded (eg u c)
        simpa only [pow_zero, mul_one, abs_of_nonneg h.1] using h.2⟩⟩

lemma nogo_same_two : (nogo c g).same 2 = ∅ :=
  (nogo_retained_empty (c := c) (g := g) (b := 2) le_rfl rfl 1 _ _).1

lemma nogo_pivot (hc : c < 2) (hg0 : ∀ u t₁, g u 0 t₁ = 0) :
    (nogo c g).pivot 0 = 1 ∧ (nogo c g).pivot 1 = 1 ∧ (nogo c g).pivot 2 = 0 := by
  refine ⟨pivot_zero_of_const_one _ (nogo_freeze_early (by omega)), ?_, ?_⟩
  · have hν : IsProbabilityMeasure ((nogo c g).pop 1).law := by
      rw [nogo_pop_one]
      exact Programs.Measurable.isProbabilityMeasure_limLaw (fun _ => measurable_const) 1
    obtain ⟨h1, -⟩ := nogo_retained_empty (c := c) (g := g) (b := 1) (by omega) rfl 1 (nogo c g).freeze
      ((nogo c g).pop 1).law
    simp [Program.pivot, qStar, Programs.Measurable.resStar, h1, Programs.inp,
      nogo_freeze_early (c := c) (g := g) (show 1 < 2 by omega)]
  · obtain ⟨h1, -⟩ := nogo_retained_empty (c := c) (g := g) (b := 2) le_rfl rfl 1 (nogo c g).freeze
      ((nogo c g).pop 2).law
    simp [Program.pivot, qStar, Programs.Measurable.resStar, h1, Programs.inp,
      nogo_freeze_two hc hg0]

lemma nogo_integrands
    (hH : H1 ((nogo c g).pop 2).law ((nogo c g).pop 2).θ ((nogo c g).inputTest 2)) :
    (nogo c g).integrands 3 fun k F => H1 ((nogo c g).pop k).law ((nogo c g).pop k).θ F := by
  refine ⟨fun k hk => ?_, fun j => ?_⟩
  · by_cases h2 : 2 ≤ k
    · obtain rfl : k = 2 := by omega
      exact hH
    · rw [show (nogo c g).inputTest k = fun _ => 1 from
        funext fun x => nogo_input_early (by omega) _ _]
      exact h1_const _ _ _
  · fin_cases j
    · change H1 ((nogo c g).pop 2).law ((nogo c g).pop 2).θ (fun x : Row 2 × Row 2 => eg x.1 c)
      exact h1_parameterFree (measurable_eg 2 c) (polyBounded_eg c) _ _
    · change H1 ((nogo c g).pop 2).law ((nogo c g).pop 2).θ
        (fun x : Row 2 × Row 2 => independentMoment (eg x.1 c))
      exact h1_parameterFree (F := fun u : Row 2 => independentMoment (eg u c))
        (code_borel.comp (measurable_eg 2 c)) ⟨1, 0, fun u => by
          have h := code_bounded (eg u c)
          simpa only [pow_zero, mul_one, abs_of_nonneg h.1] using h.2⟩ _ _

/-- The program whose third input is identically zero: the frozen comparison program. -/
abbrev nogoZero : Program 3 2 := nogo 0 fun _ _ _ => 0

lemma nogoZero_constantHyp : ConstantHyp nogoZero 3 := by
  have hs := nogo_standing (c := 0) (g := fun _ _ _ => 0) (by omega) measurable_const fun _ _ => rfl
  refine ⟨hs, nogo_integrands ?_, fun k hk hz => ?_⟩
  · rw [show nogoZero.inputTest 2 = fun _ => 0 from
      funext fun x => nogo_input le_rfl _ _]
    exact h1_const _ _ _
  · obtain ⟨h0, h1, h2⟩ := nogo_pivot (c := 0) (g := fun _ _ _ => 0) (by omega) fun _ _ => rfl
    have hk2 : k = 2 := by
      interval_cases k
      · exact absurd (h0.symm.trans hz) one_ne_zero
      · exact absurd (h1.symm.trans hz) one_ne_zero
      · rfl
    subst hk2
    refine ⟨1, one_pos, ∅, MeasurableSet.empty, measure_empty, fun u _ t _ => ?_⟩
    rw [nogo_same_two, Finset.sum_empty]
    exact nogo_input le_rfl _ _

/-- A parameter-dominated Borel function is `H1` at a parameter where the dominating coordinate vanishes. -/
lemma h1_of_bound_coord {d l : ℕ} (ν : Measure (Row d)) [IsProbabilityMeasure ν] (θ : Row l) (i : Fin l)
    (hθ : θ i = 0) {F : Row d × Row l → ℝ} (hm : Measurable F) (hb : ∀ x, |F x| ≤ |x.2 i|) :
    H1 ν θ F := by
  have hnorm (t : Row l) : |t i| ≤ ‖t - θ‖ := by
    simpa only [Pi.sub_apply, hθ, sub_zero, Real.norm_eq_abs] using norm_le_pi_norm (t - θ) i
  have hF0 (u : Row d) : F (u, θ) = 0 := by
    have h := hb (u, θ)
    simp only [hθ, abs_zero] at h
    exact abs_nonpos_iff.1 h
  refine ⟨⟨hm, 1, zero_lt_one, 1, 0, fun u t ht => ?_⟩,
    1, (fun r _ => r), ⟨zero_lt_one, ⟨1, 0, ?_⟩, ?_, ?_⟩, ∅, MeasurableSet.empty, measure_empty, ?_⟩
  · simpa using (hb (u, t)).trans ((hnorm t).trans ht)
  · intro r hr hrs
    exact ⟨measurable_const, fun u => ⟨hr.le, by simpa using hrs⟩⟩
  · intro r _ _
    exact integrable_const r
  · simp only [integral_const, probReal_univ, one_smul]
    exact tendsto_id.mono_left nhdsWithin_le_nhds
  · intro r _ _ u _ t ht
    rw [hF0 u, sub_zero]
    exact (hb (u, t)).trans ((hnorm t).trans ht)

lemma nogo_integrands_of_bound (hc : c < 2) (hgm : Measurable fun p : ℝ × ℝ × ℝ => g p.1 p.2.1 p.2.2)
    (hg0 : ∀ u t₁, g u 0 t₁ = 0) (hb : ∀ u t₀ t₁, |g u t₀ t₁| ≤ |t₀|) :
    (nogo c g).integrands 3 fun k F => H1 ((nogo c g).pop k).law ((nogo c g).pop k).θ F := by
  have hs := nogo_standing hc hgm hg0
  have hν := (probability_moments_pop hs 2 (by omega)).1
  refine nogo_integrands (h1_of_bound_coord _ _ (0 : Fin 2) (nogo_theta_zero hc) ?_ fun x => ?_)
  · change Measurable fun x : Row 2 × Row 2 => (nogo c g).input 2 x.1 x.2
    simp only [nogo_input le_rfl]
    have h₀ : Measurable fun x : Row 2 × Row 2 => x.2 0 := (measurable_pi_apply _).comp measurable_snd
    have h₁ : Measurable fun x : Row 2 × Row 2 => x.2 1 := (measurable_pi_apply _).comp measurable_snd
    exact hgm.comp (((measurable_eg 2 0).comp measurable_fst).prodMk (h₀.prodMk h₁))
  · change |(nogo c g).input 2 x.1 x.2| ≤ |x.2 0|
    rw [nogo_input le_rfl]
    exact hb _ _ _

/-- The last executed column reads the matrix of its instruction on the executed input. -/
lemma nogo_run_last {n k : ℕ} (W : Idx 3 n → ℝ) (i : Fin n) :
    (nogo c g).run n (k + 1) W i (Fin.last k) =
      (1 / Real.sqrt n) * ∑ j, W ((nogo c g).mat k, i, j) * (nogo c g).X k ((nogo c g).run n k W) j := by
  have h := congrFun (ClipMom.gvarsT_last (mat := (nogo c g).mat) (tr := (nogo c g).tr) (nogo c g).X (k := k) W) i
  change (nogo c g).run n (k + 1) W i (Fin.last k) =
    ClipMom.act (nogo c g).mat (nogo c g).tr W k ((nogo c g).X k ((nogo c g).run n k W)) i at h
  rw [h]
  simp [ClipMom.act, nogo_tr, Ops.linear_apply, blk]
  exact mul_comm _ _

lemma nogo_X_early {n k : ℕ} (hk : k < 2) (G : Fin n → Row k) (i : Fin n) : (nogo c g).X k G i = 1 :=
  nogo_input_early hk _ _

lemma nogo_run_two (W : Idx 3 n → ℝ) (i : Fin n) :
    (nogo c g).run n 2 W i 0 = gaussianColumn 0 W i ∧ (nogo c g).run n 2 W i 1 = gaussianColumn 1 W i := by
  have h0 (i : Fin n) : (nogo c g).run n 1 W i 0 = gaussianColumn 0 W i := by
    have := first_run_const (nogo c g) rfl (fun G i => nogo_X_early (by omega) G i) W i
    simpa [nogo_mat, gaussianColumn] using this
  have hG : (fun i (j : Fin 1) => (nogo c g).run n 2 W i (Fin.castLE (show 1 ≤ 2 by decide) j)) =
      (nogo c g).run n 1 W :=
    GenX.gvarsT_restrict (nogo c g).mat (nogo c g).tr (nogo c g).X W (show 1 ≤ 2 by decide)
  refine ⟨(congrFun (congrFun hG i) 0).trans (h0 i), ?_⟩
  have := nogo_run_last (c := c) (g := g) (k := 1) W i
  simp only [nogo_X_early (c := c) (g := g) (k := 1) (by omega)] at this
  simpa [nogo_mat, gaussianColumn, Finset.mul_sum, mul_comm] using this

lemma nogo_eg_run_two {w : Fin 3} (hw : (w : ℕ) = c) (hc : c < 2) (W : Idx 3 n → ℝ) (i : Fin n) :
    eg ((nogo c g).run n 2 W i) c = gaussianColumn w W i := by
  obtain ⟨h0, h1⟩ := nogo_run_two (c := c) (g := g) W i
  interval_cases c
  · obtain rfl : w = 0 := Fin.ext hw
    simpa [eg] using h0
  · obtain rfl : w = 1 := Fin.ext hw
    simpa [eg] using h1

/-- The scalars of any executed prefix of length at least two are the mean and code of column `w`. -/
lemma nogo_scalars {w : Fin 3} (hw : (w : ℕ) = c) (hc : c < 2) {K : ℕ} (hK : 2 ≤ K)
    (W : Idx 3 n → ℝ) (G : Fin n → Row K)
    (hG : ∀ i, GenX.restrRow hK (G i) = (nogo c g).run n 2 W i) :
    (nogo c g).evalScalars G 0 = avg (gaussianColumn w W) ∧
      (nogo c g).evalScalars G 1 = sampleCode (gaussianColumn w W) := by
  have he (i : Fin n) : eg (GenX.restrRow hK (G i)) c = gaussianColumn w W i := by
    rw [hG i]
    exact nogo_eg_run_two hw hc W i
  constructor
  · rw [evalScalars_instruction (P := nogo c g) G 0 ((nogo_time 0).le.trans hK)]
    change (avg fun i => eg (GenX.restrRow hK (G i)) c) = _
    simp only [he]
  · rw [evalScalars_instruction (P := nogo c g) G 1 ((nogo_time 1).le.trans hK)]
    change (avg fun i => independentMoment (eg (GenX.restrRow hK (G i)) c)) = _
    simp [he, avg, Programs.Measurable.winAvg, sampleCode, div_eq_mul_inv, mul_comm]

lemma nogo_X_two {w : Fin 3} (hw : (w : ℕ) = c) (hc : c < 2) (W : Idx 3 n → ℝ) (j : Fin n) :
    (nogo c g).X 2 ((nogo c g).run n 2 W) j =
      g (gaussianColumn 0 W j) (avg (gaussianColumn w W)) (sampleCode (gaussianColumn w W)) := by
  obtain ⟨h0, h1⟩ := nogo_scalars (g := g) hw hc le_rfl W ((nogo c g).run n 2 W) fun _ => rfl
  change (nogo c g).input 2 ((nogo c g).run n 2 W j) ((nogo c g).evalScalars ((nogo c g).run n 2 W)) = _
  rw [nogo_input le_rfl, h0, h1]
  congr 1
  simpa [eg] using (nogo_run_two (c := c) (g := g) W j).1

lemma nogo_run_three {w : Fin 3} (hw : (w : ℕ) = c) (hc : c < 2) (W : Idx 3 n → ℝ) (i : Fin n) :
    (nogo c g).run n 3 W i 2 = (1 / Real.sqrt n) * ∑ j, W (2, i, j) *
      g (gaussianColumn 0 W j) (avg (gaussianColumn w W)) (sampleCode (gaussianColumn w W)) := by
  have h := nogo_run_last (c := c) (g := g) (k := 2) W i
  simp only [nogo_X_two hw hc] at h
  exact h

/-- A zero-pivot input leaves the new population coordinate at zero. -/
lemma nogo_pop_three_last (hc : c < 2) (hgm : Measurable fun p : ℝ × ℝ × ℝ => g p.1 p.2.1 p.2.2)
    (hg0 : ∀ u t₁, g u 0 t₁ = 0) : ∀ᵐ u ∂((nogo c g).pop 3).law, u 2 = 0 := by
  have hs := nogo_standing hc hgm hg0
  let μ := ((nogo c g).pop 2).law
  let f := stepRow (nogo c g).mat (nogo c g).tr 1 (nogo c g).freeze 1 μ
  have hf : Measurable f := by
    rw [show f = stepRow (nogo c g).mat (nogo c g).tr 1 (clipFrozen (nogo c g) 3) 1 μ from
      (stepRow_congr_prefix _ _ _ (fun a ha => if_pos (by omega))).symm]
    exact Programs.Measurable.measurable_stepRow hs.measurable_clip μ
  have he : ((nogo c g).pop 3).law = (μ.prod (gaussianReal 0 1)).map f := by
    dsimp only [f, μ]
    rw [pop_eq_frozen _ 3, pop_eq_frozen _ 2]
    rfl
  obtain ⟨h1, h2⟩ := nogo_retained_empty (c := c) (g := g) (b := 2) le_rfl rfl 1 (nogo c g).freeze μ
  have hlast (p : Row 2 × ℝ) : f p 2 = 0 := by
    have hq := (nogo_pivot hc hg0).2.2
    simp only [Program.pivot] at hq
    change Fin.snoc (α := fun _ => ℝ) p.1 (meanStar (nogo c g).mat (nogo c g).tr 1 (nogo c g).freeze 1 μ p.1 +
      √(qStar (nogo c g).mat (nogo c g).tr 1 (nogo c g).freeze μ) * p.2) (Fin.last 2) = 0
    rw [Fin.snoc_last, hq]
    simp [meanStar, h1, h2]
  rw [he]
  exact (ae_map_iff hf.aemeasurable (measurableSet_eq_fun (measurable_pi_apply 2) measurable_const)).2
    (ae_of_all _ hlast)

end TensorEngine.BorelFeedback
