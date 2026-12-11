-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.FeedbackRegression
import TensorEngine.Proofs.BorelFeedback.SeedCutoffs
import TensorEngine.Proofs.BorelFeedback.ScalarPrefixCausality
import TensorEngine.Proofs.Programs.Measurable.Design
import Mathlib.Data.Finset.Sum

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

lemma measurable_inputAt_before (h : Standing P K) (hk : k < K) (a : ℕ) :
    Measurable (fun p : Row k × Row L => P.inputAt a p.1 p.2) := by
  unfold Program.inputAt Program.input
  split_ifs with ha
  · apply (h.input a (ha.trans_lt hk)).comp
    exact (measurable_pi_iff.2 fun j => (measurable_pi_apply _).comp measurable_fst).prodMk
      (measurable_pi_iff.2 fun j => (measurable_pi_apply j.val).comp measurable_snd)
  · exact measurable_const

/-- Retained regression coefficients are close to their fixed population values on a Borel seed event. -/
lemma feedback_regression_cutoff (h : Standing P K) (hk : k < K) (hs : SeedRates P q k)
    (ε : ℝ) (hε : 0 < ε) :
    let ν := (P.pop k).law
    let a₀ := coefF P.mat P.tr 1 P.freeze ν (popGram 1 P.freeze ν) (crossGram 1 P.freeze ν)
    ∃ S : ∀ n, Set (Fin n → Row k),
      (∀ n, MeasurableSet (S n) ∧ S n ⊆ P.resampled ⁻¹' q.event P) ∧
      resRate (k := k) (fun n => Set.diff (P.resampled ⁻¹' q.event P) (S n)) ∧
      ∀ n E, E ∈ S n →
        dist (regCoefN P.mat P.tr 1 P.freeze ν P.X 1 E) a₀ < ε ∧
          ∀ a b : ℕ, (a ∈ insert k (P.same k) ∧ b ∈ insert k (P.same k)) ∨
            (a ∈ P.opposite k ∧ b ∈ P.opposite k) →
            |ip (GenX.xin P.X (P.resampled E) a) (GenX.xin P.X (P.resampled E) b) -
              popGram 1 P.freeze ν a b| < ε := by
  classical
  intro ν a₀
  let X := insert k (P.same k)
  let U := P.opposite k
  let J₀ := X ×ˢ X ∪ U ×ˢ U
  let J₁ := U ×ˢ X
  let F₀ (a b : ℕ) (p : Row k × Row L) := P.inputAt a p.1 p.2 * P.inputAt b p.1 p.2
  let F₁ (a b : ℕ) (p : Row k × Row L) := eg p.1 a * P.inputAt b p.1 p.2
  let F : ((ℕ × ℕ) ⊕ (ℕ × ℕ)) → Row k × Row L → ℝ
    | .inl p => F₀ p.1 p.2
    | .inr p => F₁ p.1 p.2
  have hJ (a b : ℕ) :
      (a,b) ∈ J₀ ↔ (a ∈ X ∧ b ∈ X) ∨ (a ∈ U ∧ b ∈ U) := by simp [J₀]
  have hX (a : ℕ) (ha : a ∈ X) : a ≤ k := by
    rcases Finset.mem_insert.1 ha with rfl | h
    · exact le_rfl
    · exact (mem_retained_iff.1 h).1.le
  have hU (a : ℕ) (ha : a ∈ U) : a ≤ k := (mem_retained_iff.1 ha).1.le
  have hF (j : ((ℕ × ℕ) ⊕ (ℕ × ℕ))) (hj : j ∈ J₀.disjSum J₁) :
      Measurable (F j) ∧ F j ∈ SeedTest P k := by
    cases j with
    | inl ab =>
      refine ⟨(measurable_inputAt_before h hk _).mul (measurable_inputAt_before h hk _),?_⟩
      rcases (hJ _ _).1 (Finset.inl_mem_disjSum.1 hj) with ⟨ha,hb⟩ | ⟨ha,hb⟩
      · exact Or.inl ⟨_,ha,_,hb,rfl⟩
      · exact Or.inr (Or.inl ⟨_,ha,_,hb,rfl⟩)
    | inr ab =>
      have hj' : ab.1 ∈ U ∧ ab.2 ∈ X := Finset.mem_product.1 (Finset.inr_mem_disjSum.1 hj)
      exact ⟨((measurable_eg k _).comp measurable_fst).mul (measurable_inputAt_before h hk _),
        Or.inr (Or.inr (Or.inl ⟨_,hj'.1,_,hj'.2,rfl⟩))⟩
  obtain ⟨δ,hδ,hTol⟩ := feedback_coefficient_tol h hk hε
  let r := min δ ε
  obtain ⟨S,hS,hSr,hdev⟩ := exists_seed_cutoff h hk.le hs _ F hF r (lt_min hδ hε)
  refine ⟨S,hS,hSr,fun n E hE => ?_⟩
  let G := P.resampled E
  let x := GenX.xin P.X G
  let Γ (a b : ℕ) := ip (x a) (x b)
  let Ξ (a b : ℕ) := ip (GenX.colOf G a) (x b)
  have hGram (a b : ℕ) (hab : (a ∈ X ∧ b ∈ X) ∨ (a ∈ U ∧ b ∈ U)) :
      |Γ a b - popGram 1 P.freeze ν a b| < r := by
    have ha : a ≤ k := hab.elim (fun h => hX _ h.1) (fun h => hU _ h.1)
    have hb : b ≤ k := hab.elim (fun h => hX _ h.2) (fun h => hU _ h.2)
    have he₀ : P.center (F₀ a b) = popGram 1 P.freeze ν a b := by
      simp only [F₀,Program.center,ν,popGram,inputAt_population P ha,inputAt_population P hb]
    have he₁ : P.stat (F₀ a b) G = Γ a b := by
      simp only [F₀,Program.stat,avg,Programs.Measurable.winAvg_self,Γ,ip,x,xin_eq_inputAt]
      ring
    rw [← he₀,← he₁]
    exact hdev n E hE (.inl (a,b)) (Finset.inl_mem_disjSum.2 ((hJ a b).2 hab))
  refine ⟨?_,fun a b hab => (hGram a b hab).trans_le (min_le_right _ _)⟩
  rw [regCoefN_eq_coefF]
  simp only [one_mul]
  change dist (coefF P.mat P.tr 1 P.freeze ν Γ Ξ) a₀ < ε
  apply hTol
  · exact fun a b hab => (hGram a b hab).trans_le (min_le_left _ _)
  · intro a ha b hb
    have hb' := hX b hb
    have he₀ : P.center (F₁ a b) = crossGram 1 P.freeze ν a b := by
      simp only [F₁,Program.center,ν,crossGram,inputAt_population P hb']
    have he₁ : P.stat (F₁ a b) G = Ξ a b := by
      simp only [F₁,Program.stat,avg,Programs.Measurable.winAvg_self,Ξ,ip,x,xin_eq_inputAt,GenX.colOf,eg]
      ring
    rw [← he₀,← he₁]
    exact (hdev n E hE (.inr (a,b))
      (Finset.inr_mem_disjSum.2 (Finset.mem_product.2 ⟨ha,hb⟩))).trans_le (min_le_left _ _)

end TensorEngine.BorelFeedback
