-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.FrozenPopulation

open Finset MeasureTheory
open TensorEngine.Programs

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L}

lemma measurable_population_inp (h : Standing P K) {a : ℕ} (ha : a < K) :
    Measurable (inp 1 P.freeze k a) := by
  rw [← inp_clipFrozen_eq_for_input ha]
  exact Programs.Measurable.measurable_inp (σ := 1) (measurable_clipFrozen h) k a

lemma polyBounded_population_inp (h : Standing P K) {a : ℕ} (ha : a < K) :
    PolyBounded (inp 1 P.freeze k a) := by
  rw [← inp_clipFrozen_eq_for_input ha]
  exact polyBounded_inp (σ := 1) (polyBounded_clipFrozen h) a

/-- A population-zero input still satisfies its retained relation on any later row law. -/
lemma population_zero_input_relation (h : Standing P K) (hk : k ≤ K) {a : ℕ}
    (ha : a < k) (hz : P.pivot a = 0) : ∀ᵐ u ∂(P.pop k).law,
    inp 1 P.freeze k a u = ∑ j ∈ P.same a, P.coef a j * inp 1 P.freeze k j u := by
  have hRel : ∀ᵐ u ∂(P.pop a).law,
      inp 1 P.freeze a a u = ∑ j ∈ P.same a, P.coef a j * inp 1 P.freeze a j u := by
    have hz' := resStar_ae_zero (population_resStar_sq_integrable h (ha.trans_le hk)) hz
    filter_upwards [hz'] with u hu
    simpa only [resStar,Pi.zero_apply,sub_eq_zero,Program.same,Program.coef] using hu
  have hM : MeasurableSet {u | inp 1 P.freeze a a u =
      ∑ j ∈ P.same a, P.coef a j * inp 1 P.freeze a j u} :=
    measurableSet_eq_fun (measurable_population_inp h (ha.trans_le hk))
      (Finset.measurable_sum _ fun j hj => (measurable_population_inp h
        ((mem_retained_iff.1 hj).1.trans (ha.trans_le hk))).const_mul _)
  rw [← population_law_restrRow h ha.le hk] at hRel
  have hRel' := (ae_map_iff
    (p := fun u => inp 1 P.freeze a a u = ∑ j ∈ P.same a, P.coef a j * inp 1 P.freeze a j u)
    (GenX.measurable_restrRow ha.le).aemeasurable hM).1 hRel
  filter_upwards [hRel'] with u hu
  change inp 1 P.freeze a a (GenX.restrRow ha.le u) = _ at hu
  rw [inp_restrRow ha.le le_rfl,hu]
  apply sum_congr rfl
  intro j hj
  rw [inp_restrRow ha.le (mem_retained_iff.1 hj).1.le]

/-- The terminal class restrictions of the globally Borel clipped program are exactly the
    positive earlier input slots, even when the next input is outside the standing hypothesis. -/
lemma mem_clipped_retained_terminal (h : Standing P K) (hk : k ≤ K) {a : ℕ} {w : Fin (2*M)} :
    a ∈ retained P.mat P.tr 1 (clipFrozen P K) (P.pop k).law w ↔
      a < k ∧ cls P.mat P.tr a = w ∧ 0 < P.pivot a := by
  rw [mem_retained_iff]
  have he (ha : a < k) :
      P.pivot a = cholRec (cls P.mat P.tr)
        (popGram 1 (clipFrozen P K) (P.pop k).law) a a ^ 2 := by
    have hAK := ha.trans_le hk
    unfold Program.pivot
    rw [qStar_eq_cholRec_sq (memLp_population_inp h a hAK)]
    rw [cholRec_congr (cls P.mat P.tr) a (fun i j hi hj => ?_) a]
    rw [population_gram_stage h ha.le hk hAK hi hj]
    simp only [popGram,inp_clipFrozen_eq_for_input (hi.trans_lt hAK),
      inp_clipFrozen_eq_for_input (hj.trans_lt hAK)]
  refine ⟨fun ⟨ha,hc,hp⟩ => ⟨ha,hc,?_⟩, fun ⟨ha,hc,hp⟩ => ⟨ha,hc,?_⟩⟩
  · rw [he ha]
    exact sq_pos_of_ne_zero hp
  · intro hzero
    rw [he ha,hzero] at hp
    norm_num at hp

end TensorEngine.BorelFeedback
