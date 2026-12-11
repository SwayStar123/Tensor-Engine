import TensorEngine.Proofs.RankFree.TransferDefs
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow
import TensorEngine.Proofs.Programs.Degenerate.Cvp

open MeasureTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open GenX (restrRow measurable_restrRow stdPi_map_restr)

variable {M K L : ℕ} (P : Program M K L)

/-- The scheduled prefix consists exactly of the registers already available. -/
lemma Program.lt_count_iff {k l : ℕ} :
    l < count L P.stage k ↔ l < L ∧ P.stage l ≤ k := by
  constructor
  · intro hl
    by_contra h
    have hsub : (Finset.range L).filter (fun a => P.stage a ≤ k) ⊆ Finset.range l := by
      intro a ha
      obtain ⟨haL, hak⟩ := Finset.mem_filter.mp ha
      by_contra hn
      have hla : l ≤ a := Nat.le_of_not_lt (fun hlt => hn (Finset.mem_range.mpr hlt))
      exact h ⟨hla.trans_lt (Finset.mem_range.mp haL), (P.ordered hla).trans hak⟩
    have hcard := Finset.card_le_card hsub
    simp only [Finset.card_range] at hcard
    exact (not_lt_of_ge hcard) hl
  · rintro ⟨hl, hk⟩
    have hsub : Finset.range (l + 1) ⊆ (Finset.range L).filter (fun a => P.stage a ≤ k) := by
      intro a ha
      have hal := Nat.le_of_lt_succ (Finset.mem_range.mp ha)
      exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (hal.trans_lt hl), (P.ordered hal).trans hk⟩
    simpa [count] using Finset.card_le_card hsub

lemma Program.count_mono {j k : ℕ} (hjk : j ≤ k) : count L P.stage j ≤ count L P.stage k := by
  unfold count
  exact Finset.card_le_card fun a ha =>
    Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp ha).1, (Finset.mem_filter.mp ha).2.trans hjk⟩

/-- Freezing a prefix substitutes the scalar center at each use. -/
lemma Program.frozen_gate_eq (k a : ℕ) (ha : a < k) :
    P.frozen k a = fun u => P.φ a (u, fun l => P.star a l) := by
  induction k with
  | zero => omega
  | succ k ih =>
    by_cases e : a = k
    · subst a
      simp [Program.frozen, Program.star, Program.law]
    · simp [Program.frozen, e, ih (by omega)]

lemma Program.frozen_gate_outside (k a : ℕ) (ha : k ≤ a) :
    P.frozen k a = fun _ => 0 := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Program.frozen]
    simp only [ite_eq_right (show a ≠ k by omega), ih (by omega)]

/-- Regression laws use only gates before the horizon. -/
lemma limLaw_congr_prefix {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (σ θ : ℕ → ℝ) {φ ψ : (a : ℕ) → Row a → ℝ} (k : ℕ)
    (he : ∀ a < k, φ a = ψ a) :
    Measurable.limLaw mat tr σ φ θ k = Measurable.limLaw mat tr σ ψ θ k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hi := ih (fun a ha => he a (Nat.lt_succ_of_lt ha))
    have hinp (a : ℕ) : inp σ φ k a = inp σ ψ k a := by
      funext v
      by_cases ha : a ≤ k
      · simp only [inp, dite_eq_left ha, he a (Nat.lt_succ_of_le ha)]
      · simp only [inp, dite_eq_right ha]
    rw [Measurable.limLaw, Measurable.limLaw, hi]
    let ν := Measurable.limLaw mat tr σ ψ θ k
    have hgram : Measurable.popGram σ φ ν = Measurable.popGram σ ψ ν := by
      funext a b
      simp only [Measurable.popGram, hinp]
    congr 1
    funext x
    change Measurable.stepRow mat tr σ φ θ ν x = Measurable.stepRow mat tr σ ψ θ ν x
    simp only [Measurable.stepRow, Measurable.meanStar, Measurable.qStar, Measurable.dStar,
      Measurable.resStar, Measurable.cStar, Measurable.retained, hgram, hinp]

lemma Program.law_frozen_prefix {j k : ℕ} (hjk : j ≤ k) :
    Measurable.limLaw P.mat P.tr 1 (P.frozen k) 1 j = P.law j := by
  apply limLaw_congr_prefix
  intro a ha
  rw [P.frozen_gate_eq k a (ha.trans_le hjk), P.frozen_gate_eq j a ha]

lemma Program.frozen_measurable_of_mixed {S : Set ℕ} (h : P.Mixed S) {k : ℕ} (hk : k ≤ K) (a : ℕ) :
    Measurable (P.frozen k a) := by
  by_cases ha : a < k
  · rw [P.frozen_gate_eq k a ha]
    exact (h.gate a (ha.trans_le hk)).1.comp (measurable_id.prodMk measurable_const)
  · rw [P.frozen_gate_outside k a (le_of_not_gt ha)]
    exact measurable_const

lemma Program.law_map_prefix_of_mixed {S : Set ℕ} (h : P.Mixed S)
    {j k : ℕ} (hjk : j ≤ k) (hk : k ≤ K) :
    (P.law k).map (restrRow hjk) = P.law j := by
  have hm a := P.frozen_measurable_of_mixed h hk a
  rw [← P.law_frozen_prefix hjk]
  change (Measurable.limLaw P.mat P.tr 1 (P.frozen k) 1 k).map _ = _
  rw [Measurable.limLaw_eq_map_zRow hm k, Measurable.limLaw_eq_map_zRow hm j,
    Measure.map_map (measurable_restrRow hjk) (Measurable.measurable_zRow hm k),
    ← stdPi_map_restr hjk,
    Measure.map_map (Measurable.measurable_zRow hm j) (measurable_restrRow hjk)]
  congr 1
  exact funext (Measurable.restrRow_zRow hjk)

lemma read_eq_restrRow {j k : ℕ} (hjk : j ≤ k) (u : Row k) :
    read u j = restrRow hjk u := by
  funext a
  simp only [read, restrRow, eg, dite_eq_left (a.isLt.trans_le hjk)]
  rfl

/-- Population scalar centers agree across prefixes whenever the register is available. -/
lemma Program.star_prefix_mixed {S : Set ℕ} (h : P.Mixed S)
    {j k : ℕ} (hjk : j ≤ k) (hk : k ≤ K) {l : ℕ} (hl : l < count L P.stage j) :
    P.star k l = P.star j l := by
  induction l using Nat.strong_induction_on with
  | h l ih =>
    obtain ⟨hL, hs⟩ := P.lt_count_iff.1 hl
    have hlk := hl.trans_le (P.count_mono hjk)
    have he : (fun a : Fin l => P.star k a) = fun a : Fin l => P.star j a :=
      funext fun a => ih a a.isLt (a.isLt.trans hl)
    rw [Program.star, Program.star, Program.scalars, Program.scalars, ite_eq_left hlk, ite_eq_left hl]
    change (match P.scalar l with
      | .inl f => ∫ u, f (read u (P.stage l), fun a => P.star k a) ∂(P.law k)
      | .inr f => f (fun a => P.star k a)) = _
    rw [he]
    have hlocal := h.scalar l hL
    cases hm : P.scalar l with
    | inr f => rfl
    | inl f =>
      rw [hm] at hlocal
      have hf : Measurable (fun u : Row j => f (read u (P.stage l), fun a => P.star j a)) :=
        hlocal.1.comp ((measurable_pi_iff.2 fun a => Measurable.measurable_eg _ _).prodMk measurable_const)
      have hr (u : Row k) : read (restrRow hjk u) (P.stage l) = read u (P.stage l) := by
        funext a
        simp only [read, restrRow, eg, dite_eq_left (a.isLt.trans_le hs),
          dite_eq_left (a.isLt.trans_le (hs.trans hjk))]
        rfl
      change (∫ u, f (read u (P.stage l), fun a => P.star j a) ∂(P.law k)) =
        ∫ u, f (read u (P.stage l), fun a => P.star j a) ∂(P.law j)
      rw [← P.law_map_prefix_of_mixed h hjk hk, integral_map (measurable_restrRow hjk).aemeasurable
        hf.aestronglyMeasurable]
      simp_rw [hr]

/-- An empirical scalar does not change when the execution is restricted to an earlier
prefix in which the scalar is already available. -/
lemma Program.emp_prefix {n j k : ℕ} (hjk : j ≤ k) (G : Fin n → Row k) {l : ℕ}
    (hl : l < count L P.stage j) :
    P.emp G l = P.emp (fun i => restrRow hjk (G i)) l := by
  induction l using Nat.strong_induction_on with
  | h l ih =>
    obtain ⟨_, hs⟩ := P.lt_count_iff.1 hl
    have hlk := hl.trans_le (P.count_mono hjk)
    let H : Fin n → Row j := fun i => restrRow hjk (G i)
    have he : (fun a : Fin l => P.emp G a) = fun a : Fin l => P.emp H a :=
      funext fun a => ih a a.isLt (a.isLt.trans hl)
    change P.emp G l = P.emp H l
    rw [Program.emp, Program.emp, Program.scalars, Program.scalars, ite_eq_left hlk, ite_eq_left hl]
    change (match P.scalar l with
      | .inl f => avg fun i => f (read (G i) (P.stage l), fun a => P.emp G a)
      | .inr f => f (fun a => P.emp G a)) = _
    rw [he]
    have hr (i : Fin n) : read (H i) (P.stage l) = read (G i) (P.stage l) := by
      funext a
      simp only [H, read, restrRow, eg, dite_eq_left (a.isLt.trans_le hs),
        dite_eq_left (a.isLt.trans_le (hs.trans hjk))]
      rfl
    cases hm : P.scalar l with
    | inr f => rfl
    | inl f =>
      change (avg fun i => f (read (G i) (P.stage l), fun a => P.emp H a)) =
        avg fun i => f (read (H i) (P.stage l), fun a => P.emp H a)
      simp_rw [hr]

/-- A rate for available scalars restricts to any earlier measurable prefix. -/
lemma Program.scalarCv_prefix_of_mixed {S : Set ℕ} (hm : P.Mixed S) {j k : ℕ}
    (hjk : j ≤ k) (hk : k ≤ K) {I : RatePred} (h : P.scalarCv I k) : P.scalarCv I j := by
  intro l hl
  have hrow (n : ℕ) (W : Draw M n) : (fun i => restrRow hjk (P.rows k n W i)) =
      P.rows j n W := GenX.gvarsT_restrictD P.mat P.tr P.input hjk W
  simpa only [P.star_prefix_mixed hm hjk hk hl, P.emp_prefix hjk _ hl, hrow] using
    h l (hl.trans_le (P.count_mono hjk))

end TensorEngine.Programs.RankFree
