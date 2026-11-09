/- Proofs of the generated claim statements of area GateLevel (`TensorEngine/Generated/GateLevel.lean`, generated from
   `tensor_engine/claims/gate_level.py`): gate 1a.1's lack-of-fit level and its scalar closed form. -/
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability
import Mathlib.Order.ConditionallyCompleteLattice.Indexed
import TensorEngine.Generated.GateLevel

open MeasureTheory ProbabilityTheory Matrix

namespace TensorEngine

/-- A term `q * r` with `lo ≤ r ≤ hi` lies between the min and max of its endpoint values. -/
private lemma mul_mem_minmax (q lo hi r : ℝ) (h1 : lo ≤ r) (h2 : r ≤ hi) :
    min (q * lo) (q * hi) ≤ q * r ∧ q * r ≤ max (q * lo) (q * hi) := by
  rcases le_total 0 q with h | h
  · exact ⟨(min_le_left _ _).trans (by nlinarith), (by nlinarith : q * r ≤ q * hi).trans (le_max_right _ _)⟩
  · exact ⟨(min_le_right _ _).trans (by nlinarith), (by nlinarith : q * r ≤ q * lo).trans (le_max_left _ _)⟩

/-- Every value in `[Σ min, Σ max]` is `Σ q r` for some box point `r`. -/
private lemma box_sum_surjOn (W : ℕ) (q lo hi : Fin W → ℝ) (hlh : ∀ w, lo w ≤ hi w) (s : ℝ)
    (hs0 : ∑ w, min (q w * lo w) (q w * hi w) ≤ s) (hs1 : s ≤ ∑ w, max (q w * lo w) (q w * hi w)) :
    ∃ r : Fin W → ℝ, (∀ w, lo w ≤ r w ∧ r w ≤ hi w) ∧ ∑ w, q w * r w = s := by
  set e0 := ∑ w, min (q w * lo w) (q w * hi w)
  set e1 := ∑ w, max (q w * lo w) (q w * hi w)
  let a : Fin W → ℝ := fun w => if q w * lo w ≤ q w * hi w then lo w else hi w
  let b : Fin W → ℝ := fun w => if q w * lo w ≤ q w * hi w then hi w else lo w
  have ha : ∀ w, q w * a w = min (q w * lo w) (q w * hi w) := by
    intro w
    by_cases h : q w * lo w ≤ q w * hi w
    · simp [a, h]
    · simp [a, h, min_eq_right (not_le.mp h).le]
  have hb : ∀ w, q w * b w = max (q w * lo w) (q w * hi w) := by
    intro w
    by_cases h : q w * lo w ≤ q w * hi w
    · simp [b, h]
    · simp [b, h, max_eq_left (not_le.mp h).le]
  have hab : ∀ w, (lo w ≤ a w ∧ a w ≤ hi w) ∧ (lo w ≤ b w ∧ b w ≤ hi w) := by
    intro w
    by_cases h : q w * lo w ≤ q w * hi w <;> simp [a, b, h, hlh w]
  obtain ⟨t, ht0, ht1, hts⟩ : ∃ t : ℝ, 0 ≤ t ∧ t ≤ 1 ∧ s = (1 - t) * e0 + t * e1 := by
    by_cases h : e0 = e1
    · exact ⟨0, le_rfl, zero_le_one, by simp; linarith⟩
    · have hlt : 0 < e1 - e0 := sub_pos.mpr (lt_of_le_of_ne (hs0.trans hs1) h)
      refine ⟨(s - e0) / (e1 - e0), div_nonneg (by linarith) hlt.le, ?_, ?_⟩
      · rw [div_le_one hlt]; linarith
      · field_simp; ring
  refine ⟨fun w => (1 - t) * a w + t * b w, fun w => ?_, ?_⟩
  · obtain ⟨⟨a1, a2⟩, b1, b2⟩ := hab w
    constructor <;> nlinarith
  · have : ∀ w, q w * ((1 - t) * a w + t * b w) = (1 - t) * (q w * a w) + t * (q w * b w) := fun w => by ring
    simp only [this, Finset.sum_add_distrib, ← Finset.mul_sum, ha, hb, hts]
    rfl

theorem lack_of_fit_level_identity_holds : lack_of_fit_level_identity := by
  intro Ω _ _ W p tq np α n thr lo hi ρ m Q Sinv c mp sd hW hn hα hS hρ hm hmp hT hwid
  set T := {ω | thr ω < n ω * ((c ω - fun j => ∑ w, Q ω w j * (ρ w * m w / mp ω w)) ⬝ᵥ
        (Sinv ω *ᵥ (c ω - fun j => ∑ w, Q ω w j * (ρ w * m w / mp ω w))))} with hTdef
  set F : Fin W → Set Ω := fun w => {ω | mp ω w + tq * sd ω w / Real.sqrt np < m w} with hF
  refine le_trans (measure_mono (t := T ∪ ⋃ w, F w) ?_) ?_
  · intro ω hω
    by_cases h : ∃ w, ω ∈ F w
    · exact Or.inr (Set.mem_iUnion.2 h)
    · left
      push Not at h
      have hle : ∀ w, m w ≤ mp ω w + tq * sd ω w / Real.sqrt np := fun w => not_lt.1 (h w)
      have hb : ∀ w, min (lo w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0 ≤ ρ w * m w / mp ω w ∧
          ρ w * m w / mp ω w ≤ max (hi w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0 := by
        intro w
        have hp := hmp ω w
        have ht : m w / mp ω w ≤ 1 + tq * sd ω w / (Real.sqrt np * mp ω w) := by
          have h1 : m w / mp ω w ≤ (mp ω w + tq * sd ω w / Real.sqrt np) / mp ω w :=
            div_le_div_of_nonneg_right (hle w) hp.le
          rwa [add_div, div_self hp.ne', div_div] at h1
        have ht0 : 0 < m w / mp ω w := div_pos (hm w) hp
        set g := 1 + tq * sd ω w / (Real.sqrt np * mp ω w)
        set t := m w / mp ω w
        have hr : ρ w * m w / mp ω w = ρ w * t := by rw [mul_div_assoc]
        rw [hr]
        obtain ⟨hl, hh⟩ := hρ w
        rcases le_total 0 (ρ w) with h0 | h0
        · refine ⟨le_trans (min_le_right _ _) (mul_nonneg h0 ht0.le), le_trans ?_ (le_max_left _ _)⟩
          nlinarith
        · refine ⟨le_trans (min_le_left _ _) ?_,
            le_trans (mul_nonpos_of_nonpos_of_nonneg h0 ht0.le) (le_max_right _ _)⟩
          nlinarith
      have hbdd : BddBelow (Set.range fun (r : {r : Fin W → ℝ //
          ∀ w, min (lo w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0 ≤ r w ∧
            r w ≤ max (hi w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0}) =>
          (c ω - fun j => ∑ w, Q ω w j * r.1 w) ⬝ᵥ (Sinv ω *ᵥ (c ω - fun j => ∑ w, Q ω w j * r.1 w))) :=
        ⟨0, by rintro _ ⟨r, rfl⟩; exact hS ω _⟩
      have hinf := ciInf_le hbdd ⟨fun w => ρ w * m w / mp ω w, hb⟩
      exact lt_of_lt_of_le hω (mul_le_mul_of_nonneg_left hinf (hn ω))
  · refine le_trans (measure_union_le _ _) ?_
    refine le_trans (add_le_add hT (measure_iUnion_fintype_le _ _)) ?_
    refine le_trans (add_le_add le_rfl (Finset.sum_le_sum fun w _ => hwid w)) ?_
    have hW' : (0 : ℝ) < W := by exact_mod_cast hW
    rw [← ENNReal.ofReal_sum_of_nonneg (fun w _ => by positivity), ← ENNReal.ofReal_add (by positivity)
      (Finset.sum_nonneg fun w _ => by positivity)]
    refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
    ring

theorem lack_of_fit_distance_scalar_identity_holds : lack_of_fit_distance_scalar_identity := by
  intro W n S c q lo hi hS hn hlh
  set e0 := ∑ w, min (q w * lo w) (q w * hi w)
  set e1 := ∑ w, max (q w * lo w) (q w * hi w)
  have he : e0 ≤ e1 := Finset.sum_le_sum fun w _ => (min_le_left _ _).trans (le_max_left _ _)
  have hge : ∀ s, e0 ≤ s → s ≤ e1 → (max (e0 - c) 0 + max (c - e1) 0) ^ 2 ≤ (c - s) ^ 2 := by
    intro s h0 h1
    rcases le_total c e0 with hc | hc
    · rw [max_eq_right (by linarith : c - e1 ≤ 0), add_zero, max_eq_left (by linarith)]
      nlinarith
    · rcases le_total c e1 with hc' | hc'
      · rw [max_eq_right (by linarith : e0 - c ≤ 0), max_eq_right (by linarith : c - e1 ≤ 0)]
        nlinarith [sq_nonneg (c - s)]
      · rw [max_eq_right (by linarith : e0 - c ≤ 0), zero_add, max_eq_left (by linarith)]
        nlinarith
  obtain ⟨r, hr, hrs⟩ := box_sum_surjOn W q lo hi hlh (max e0 (min c e1))
    (le_max_left _ _) (max_le he (min_le_right _ _))
  have hatt : (c - max e0 (min c e1)) ^ 2 = (max (e0 - c) 0 + max (c - e1) 0) ^ 2 := by
    rcases le_total c e0 with hc | hc
    · rw [min_eq_left (hc.trans he), max_eq_left hc, max_eq_right (by linarith : c - e1 ≤ 0), add_zero,
        max_eq_left (by linarith)]
      ring
    · rcases le_total c e1 with hc' | hc'
      · rw [min_eq_left hc', max_eq_right hc, max_eq_right (by linarith : e0 - c ≤ 0),
          max_eq_right (by linarith : c - e1 ≤ 0)]
        simp
      · rw [min_eq_right hc', max_eq_right he, max_eq_right (by linarith : e0 - c ≤ 0), zero_add,
          max_eq_left (by linarith)]
  have : Nonempty {r : Fin W → ℝ // ∀ w, lo w ≤ r w ∧ r w ≤ hi w} := ⟨⟨r, hr⟩⟩
  have hbdd : BddBelow (Set.range fun r : {r : Fin W → ℝ // ∀ w, lo w ≤ r w ∧ r w ≤ hi w} =>
      (c - ∑ w, q w * r.1 w) ^ 2 / S) := ⟨0, by rintro _ ⟨x, rfl⟩; positivity⟩
  have hinf : ⨅ (r : {r : Fin W → ℝ // ∀ w, lo w ≤ r w ∧ r w ≤ hi w}), (c - ∑ w, q w * r.1 w) ^ 2 / S
      = (max (e0 - c) 0 + max (c - e1) 0) ^ 2 / S := by
    refine le_antisymm ((ciInf_le hbdd ⟨r, hr⟩).trans (by simp only [hrs, hatt]; exact le_rfl)) (le_ciInf fun x => ?_)
    refine div_le_div_of_nonneg_right (hge _ ?_ ?_) hS.le
    · exact Finset.sum_le_sum fun w _ => (mul_mem_minmax _ _ _ _ (x.2 w).1 (x.2 w).2).1
    · exact Finset.sum_le_sum fun w _ => (mul_mem_minmax _ _ _ _ (x.2 w).1 (x.2 w).2).2
  rw [hinf, mul_div_assoc]

/-- `null_distance`'s p = 1 branch's level: the level theorem with its infimum in the closed form. -/
theorem lack_of_fit_level_scalar {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (W : ℕ) (tq np α : ℝ) (n thr S : Ω → ℝ) (lo hi ρ m : Fin W → ℝ) (Q : Ω → Fin W → Fin 1 → ℝ)
    (c : Ω → Fin 1 → ℝ) (mp sd : Ω → Fin W → ℝ)
    (hW : 0 < W) (hn : ∀ ω, 0 ≤ n ω) (hα : 0 ≤ α) (hS : ∀ ω, 0 < S ω)
    (hρ : ∀ w, lo w ≤ ρ w ∧ ρ w ≤ hi w) (hm : ∀ w, 0 < m w) (hmp : ∀ ω w, 0 < mp ω w)
    (hT : volume {ω | thr ω < n ω * ((c ω - fun j => ∑ w, Q ω w j * (ρ w * m w / mp ω w)) ⬝ᵥ
      ((!![1 / S ω] : Matrix (Fin 1) (Fin 1) ℝ) *ᵥ (c ω - fun j => ∑ w, Q ω w j * (ρ w * m w / mp ω w))))}
      ≤ ENNReal.ofReal ((1 - 1 / 2) * α))
    (hwid : ∀ w, volume {ω | mp ω w + tq * sd ω w / Real.sqrt np < m w} ≤ ENNReal.ofReal (1 / 2 * α / W)) :
    volume {ω | thr ω < n ω *
      (max ((∑ w, min (Q ω w 0 * min (lo w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0)
          (Q ω w 0 * max (hi w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0)) - c ω 0) 0 +
        max (c ω 0 - ∑ w, max (Q ω w 0 * min (lo w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0)
          (Q ω w 0 * max (hi w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0)) 0) ^ 2 / S ω}
      ≤ ENNReal.ofReal α := by
  have key := lack_of_fit_level_identity_holds (Ω := Ω) W 1 tq np α n thr lo hi ρ m Q
    (fun ω => !![1 / S ω]) c mp sd hW hn hα
    (fun ω v => by
      simp [dotProduct, Matrix.mulVec]
      nlinarith [mul_nonneg (inv_nonneg.2 (hS ω).le) (mul_self_nonneg (v 0))])
    hρ hm hmp hT hwid
  refine le_of_eq_of_le (congrArg volume ?_) key
  ext ω
  simp only [Set.mem_ofPred_eq]
  have hlh : ∀ w, min (lo w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0 ≤
      max (hi w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0 := by
    intro w
    exact (min_le_right _ _).trans (le_max_right _ _)
  have h := lack_of_fit_distance_scalar_identity_holds W (n ω) (S ω) (c ω 0) (fun w => Q ω w 0)
    (fun w => min (lo w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0)
    (fun w => max (hi w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0) (hS ω) (hn ω) hlh
  rw [h]
  refine iff_of_eq (congrArg _ (congrArg _ (iInf_congr fun r => ?_)))
  simp [dotProduct, Matrix.mulVec]
  ring

noncomputable section Witness

local instance : MeasureSpace (Fin 4) := ⟨(4 : ENNReal)⁻¹ • Measure.count⟩

private lemma witness_vol (s : Set (Fin 4)) : (volume : Measure (Fin 4)) s = (4 : ENNReal)⁻¹ * Measure.count s := rfl

local instance : IsProbabilityMeasure (volume : Measure (Fin 4)) :=
  ⟨by
    rw [witness_vol, Measure.count_univ]
    simp [ENat.card_eq_coe_fintype_card]
    exact ENNReal.inv_mul_cancel (by simp) (by simp)⟩

private lemma witness_single (a : Fin 4) : (volume : Measure (Fin 4)) {a} = 4⁻¹ := by
  rw [witness_vol, Measure.count_singleton]; simp

private lemma witness_quarter : ENNReal.ofReal (1 / 4) = (4 : ENNReal)⁻¹ := by
  rw [show (1 / 4 : ℝ) = 4⁻¹ by norm_num, ENNReal.ofReal_inv_of_pos (by norm_num)]
  simp

private def wQ : Fin 4 → Fin 1 → Fin 1 → ℝ := fun _ _ _ => 1
private def wc : Fin 4 → Fin 1 → ℝ := fun ω _ => if ω = 0 then 10 else if ω = 1 then 4 else 1
private def wmp : Fin 4 → Fin 1 → ℝ := fun ω _ => if ω = 1 then 1 / 2 else 2

/-- The T² event of the witness. -/
private def witnessT : Set (Fin 4) := {ω | 0 < 1 * ((wc ω - fun j => ∑ w, wQ ω w j * (1 * 2 / wmp ω w)) ⬝ᵥ
    ((1 : Matrix (Fin 1) (Fin 1) ℝ) *ᵥ (wc ω - fun j => ∑ w, wQ ω w j * (1 * 2 / wmp ω w))))}

/-- The width-bound failure event of the witness. -/
private def witnessF : Set (Fin 4) := {ω | wmp ω 0 + 1 * 1 / Real.sqrt 1 < 2}

/-- The widened box of the witness. -/
private abbrev wBox (ω : Fin 4) : Type := {r : Fin 1 → ℝ //
      ∀ w, min (-1 * (1 + 1 * 1 / (Real.sqrt 1 * wmp ω w))) 0 ≤ r w ∧
        r w ≤ max (1 * (1 + 1 * 1 / (Real.sqrt 1 * wmp ω w))) 0}

/-- The statistic D² of the witness. -/
private def witnessD (ω : Fin 4) : ℝ := ⨅ r : wBox ω,
    (wc ω - fun j => ∑ w, wQ ω w j * r.1 w) ⬝ᵥ
      ((1 : Matrix (Fin 1) (Fin 1) ℝ) *ᵥ (wc ω - fun j => ∑ w, wQ ω w j * r.1 w))

/-- The rejection event of the witness. -/
private def witnessE : Set (Fin 4) := {ω | 0 < 1 * witnessD ω}

private lemma witnessT_eq : witnessT = {0} := by
  ext ω; fin_cases ω <;> simp [witnessT, wc, wQ, wmp, dotProduct] <;> norm_num

private lemma witnessF_eq : witnessF = {1} := by
  ext ω; fin_cases ω <;> norm_num [witnessF, wmp]

private lemma one_le_witnessD (ω : Fin 4) (hω : ω = 0 ∨ ω = 1) : 1 ≤ witnessD ω := by
  have : Nonempty (wBox ω) :=
    ⟨⟨fun _ => 0, fun w => by rcases hω with rfl | rfl <;> simp [wmp]⟩⟩
  refine le_ciInf fun r => ?_
  have h := (r.2 0).2
  rcases hω with rfl | rfl <;> simp [wc, wQ, wmp, dotProduct] at h ⊢ <;>
    rcases h with h | h <;> nlinarith

private lemma witnessD_le_zero (ω : Fin 4) (hω : ω ≠ 0 ∧ ω ≠ 1) : witnessD ω ≤ 0 := by
  have hb : BddBelow (Set.range fun (r : wBox ω) =>
      (wc ω - fun j => ∑ w, wQ ω w j * r.1 w) ⬝ᵥ
        ((1 : Matrix (Fin 1) (Fin 1) ℝ) *ᵥ (wc ω - fun j => ∑ w, wQ ω w j * r.1 w))) :=
    ⟨0, by rintro _ ⟨r, rfl⟩; simp [dotProduct]; exact mul_self_nonneg _⟩
  have hmem : ∀ w, min (-1 * (1 + 1 * 1 / (Real.sqrt 1 * wmp ω w))) 0 ≤ (fun _ => (1 : ℝ)) w ∧
      (fun _ => (1 : ℝ)) w ≤ max (1 * (1 + 1 * 1 / (Real.sqrt 1 * wmp ω w))) 0 := by
    intro w
    have : wmp ω w = 2 := by simp [wmp, hω.2]
    rw [this]
    norm_num
  refine (ciInf_le hb ⟨fun _ => 1, hmem⟩).trans (le_of_eq ?_)
  simp [wc, wQ, hω.1, hω.2, dotProduct]

private lemma witnessE_eq : witnessE = {0, 1} := by
  ext ω
  simp only [witnessE, Set.mem_ofPred_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
  constructor
  · intro h
    by_contra hn
    push Not at hn
    linarith [witnessD_le_zero ω hn]
  · intro h
    linarith [one_le_witnessD ω h]

-- Toy values: W = p = 1, lo = -1, hi = 1, ρ = 1, m = 2, sd = tq = np = 1, n = 1, thr = 0, α = 1/2, mp ∈ {2, 1/2}.
/-- A toy instance (W = p = 1) where the pilot's coverage failure on atom 1 causes a rejection that
the T² event alone would miss, so the level bound 1/2 is attained. -/
theorem lack_of_fit_level_witness :
    0 < (volume : Measure (Fin 4)) witnessT ∧
      (volume : Measure (Fin 4)) witnessT ≤ ENNReal.ofReal ((1 - 1 / 2) * (1 / 2)) ∧
    0 < (volume : Measure (Fin 4)) witnessF ∧
      (volume : Measure (Fin 4)) witnessF ≤ ENNReal.ofReal (1 / 2 * (1 / 2) / (1 : ℕ)) ∧
    (volume : Measure (Fin 4)) witnessE = ENNReal.ofReal (1 / 2) := by
  have hT : (volume : Measure (Fin 4)) witnessT ≤ ENNReal.ofReal ((1 - 1 / 2) * (1 / 2)) := by
    rw [witnessT_eq, witness_single, show (1 - 1 / 2) * (1 / 2 : ℝ) = 1 / 4 by norm_num, witness_quarter]
  have hF : (volume : Measure (Fin 4)) witnessF ≤ ENNReal.ofReal (1 / 2 * (1 / 2) / (1 : ℕ)) := by
    rw [witnessF_eq, witness_single, show 1 / 2 * (1 / 2 : ℝ) / (1 : ℕ) = 1 / 4 by norm_num, witness_quarter]
  have hE : (volume : Measure (Fin 4)) witnessE ≤ ENNReal.ofReal (1 / 2) := by
    refine lack_of_fit_level_identity_holds (Ω := Fin 4) 1 1 1 1 (1 / 2) (fun _ => 1) (fun _ => 0)
      (fun _ => -1) (fun _ => 1) (fun _ => 1) (fun _ => 2) wQ (fun _ => 1) wc wmp (fun _ _ => 1)
      (by norm_num) (fun _ => by norm_num) (by norm_num) ?_ ?_ ?_ ?_ hT ?_
    · intro ω v
      simp [dotProduct]
      exact mul_self_nonneg _
    · intro w; norm_num
    · intro w; norm_num
    · intro ω w; fin_cases w; fin_cases ω <;> norm_num [wmp]
    · intro w
      fin_cases w
      exact hF
  refine ⟨?_, hT, ?_, hF, le_antisymm hE ?_⟩
  · rw [witnessT_eq, witness_single]; simp
  · rw [witnessF_eq, witness_single]; simp
  · rw [witnessE_eq, show ({0, 1} : Set (Fin 4)) = {0} ∪ {1} by rfl,
      measure_union (by simp) (measurableSet_singleton _), witness_single, witness_single,
      ← witness_quarter, ← ENNReal.ofReal_add (by norm_num) (by norm_num)]
    exact ENNReal.ofReal_le_ofReal (by norm_num)

end Witness

end TensorEngine
