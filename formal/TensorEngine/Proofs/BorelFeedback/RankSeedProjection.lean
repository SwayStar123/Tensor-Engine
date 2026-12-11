-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Seeds
import TensorEngine.Proofs.BorelFeedback.PopulationRetained
import TensorEngine.Proofs.BorelFeedback.ScalarPrefixCausality
import TensorEngine.Proofs.BorelFeedback.PrefixProjection
import TensorEngine.Proofs.Programs.Measurable.Design

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (popGram winAvg_self)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- Each entry of a terminal retained Gram is a seed at the later of its two input prefixes. -/
lemma retained_seed_projection_rate (h : q.Valid P K) (hSeeds : ∀ j < K, SeedRates P q j)
    (hk : k ≤ K) {a b : ℕ} (ha : a < k) (hb : b < k)
    (hpa : 0 < P.pivot a) (hpb : 0 < P.pivot b) (hc : cls P.mat P.tr a = cls P.mat P.tr b) :
    ∀ ε > 0, resRate (k := k) fun n => (P.resampled ⁻¹' q.event P) ∩ {E |
      ε ≤ |ip (GenX.xin P.X (P.resampled E) a) (GenX.xin P.X (P.resampled E) b) -
        popGram 1 P.freeze (P.pop k).law a b|} := by
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  let j := max a b
  have haj : a ≤ j := le_max_left _ _
  have hbj : b ≤ j := le_max_right _ _
  have hjk : j < k := max_lt ha hb
  have hjK := hjk.trans_le hk
  have hclass : cls P.mat P.tr a = cls P.mat P.tr j ∧ cls P.mat P.tr b = cls P.mat P.tr j := by
    rcases le_total a b with h|h
    · simpa [j,max_eq_right h] using hc
    · simpa [j,max_eq_left h] using hc.symm
  have hm (u : ℕ) (hu : u ≤ j) (hp : 0 < P.pivot u) (hc : cls P.mat P.tr u = cls P.mat P.tr j) :
      u ∈ insert j (P.same j) := by
    rcases hu.lt_or_eq with hlt|rfl
    · exact mem_insert_of_mem ((mem_retained_population hP hjK).2 ⟨hlt,hc,hp⟩)
    · exact mem_insert_self _ _
  let F (x : Row j × Row L) := P.inputAt a x.1 x.2 * P.inputAt b x.1 x.2
  have hF : F ∈ SeedTest P j :=
    Or.inl ⟨a,hm a haj hpa hclass.1,b,hm b hbj hpb hclass.2,rfl⟩
  intro ε hε
  have hRate := hSeeds j hjK F hF ε hε
  apply Rate.FastRate.mono _ (resRate_restrictArray hjk.le hRate)
  intro n _
  apply measure_mono
  intro E hE
  let G := P.resampled E
  have he : restrictArray hjk.le G = P.resampled (restrictArray hjk.le E) :=
    restrict_resampled hjk.le E
  have hc₀ : P.center F = popGram 1 P.freeze (P.pop k).law a b := by
    rw [← population_gram_stage hP hjk.le hk hjK haj hbj]
    simp only [F,Program.center,popGram,inputAt_population P haj,inputAt_population P hbj]
  have hStat : P.stat F (restrictArray hjk.le G) = ip (GenX.xin P.X G a) (GenX.xin P.X G b) := by
    simp only [F,Program.stat,avg,winAvg_self,ip]
    simp_rw [← xin_eq_inputAt, xin_restrictArray hjk.le G a haj, xin_restrictArray hjk.le G b hbj]
    ring
  refine ⟨?_,?_⟩
  · change P.resampled (restrictArray hjk.le E) ∈ q.event P
    rw [← he]
    exact restrictArray_mem_event hjk.le hE.1
  · change ε ≤ |P.stat F (P.resampled (restrictArray hjk.le E)) - P.center F|
    rw [← he,hStat,hc₀]
    exact hE.2

end TensorEngine.BorelFeedback
