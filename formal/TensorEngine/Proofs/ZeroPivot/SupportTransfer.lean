import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.ZeroPivot.NoGoTransfer

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Rate (FastRate rateClosed_fastRate)

universe u

variable {M L : ℕ} {P : Program M L} {φ' : (k : ℕ) → Row k × ({j : Fin L // P.time j ≤ k} → ℝ) → ℝ}

/-- The executions of the two programs differ on a set of fast-decaying probability. -/
def RunsAgreeFast (P Q : Program M L) (k : ℕ) : Prop :=
  FastRate fun n => matsLaw M n {W | Q.run n k W ≠ P.run n k W}

lemma badRate_of_withInput {k : ℕ} (hd : RunsAgreeFast P (P.withInput φ') k) (B : ∀ n, Set (Fin n → Row k))
    (h : (P.withInput φ').badRate k B) : P.badRate k B := by
  unfold Program.badRate at h ⊢
  refine FastRate.mono (fun n _ => ?_) (rateClosed_fastRate.add h hd)
  calc matsLaw M n (P.run n k ⁻¹' B n)
      ≤ matsLaw M n ((P.withInput φ').run n k ⁻¹' B n ∪ {W | (P.withInput φ').run n k W ≠ P.run n k W}) :=
        measure_mono fun W hW => by
          by_cases e : (P.withInput φ').run n k W = P.run n k W
          · exact Or.inl (by simpa only [Set.mem_preimage, e] using hW)
          · exact Or.inr e
    _ ≤ _ := measure_union_le _ _

lemma testRate_of_withInput {k : ℕ} (hd : RunsAgreeFast P (P.withInput φ') k)
    (hpop : (P.withInput φ').pop k = P.pop k) (R : ∀ n, Set (Fin n → Row k)) (F : Row k × Row L → ℝ)
    (h : TestRate (P.withInput φ') R F) : TestRate P R F := by
  have hc : (P.withInput φ').center F = P.center F := by simp only [Program.center, hpop]
  have hs (n : ℕ) (G : Fin n → Row k) : (P.withInput φ').stat F G = P.stat F G := by
    simp only [Program.stat, evalScalars_withInput]
  simp only [TestRate, hc, hs] at h
  exact fun ε hε => badRate_of_withInput hd _ (h ε hε)

lemma scalarRate_of_withInput {k : ℕ} (hd : RunsAgreeFast P (P.withInput φ') k)
    (hpop : (P.withInput φ').pop k = P.pop k) (R : ∀ n, Set (Fin n → Row k))
    (h : ScalarRate (P.withInput φ') R) : ScalarRate P R := by
  simp only [ScalarRate, hpop, evalScalars_withInput] at h
  exact fun ε hε => badRate_of_withInput hd _ (h ε hε)

lemma asLimit_of_withInput {k : ℕ} (hd : RunsAgreeFast P (P.withInput φ') k)
    (hpop : (P.withInput φ').pop k = P.pop k) (F : Row k × Row L → ℝ)
    (h : ASLimit.{u} (P.withInput φ') F) : ASLimit.{u} P F := by
  have hc : (P.withInput φ').center F = P.center F := by simp only [Program.center, hpop]
  have hs (n : ℕ) (G : Fin n → Row k) : (P.withInput φ').stat F G = P.stat F G := by
    simp only [Program.stat, evalScalars_withInput]
  have hsum : ∑' n, matsLaw M n {W | (P.withInput φ').run n k W ≠ P.run n k W} ≠ ⊤ :=
    Rate.invSq_summable (fun _ => prob_le_one) hd.invSqRate
  intro Ω _ μ W hW
  have h1 := h μ W hW
  have h2 := ProgramsAS.ae_eventually_of_summable (A := fun n => {W | (P.withInput φ').run n k W ≠ P.run n k W})
    hsum μ W hW.1 hW.2
  simp only [hc, hs, hpop, evalScalars_withInput] at h1
  filter_upwards [h1, h2] with w hw hn
  have he : ∀ᶠ n in atTop, (P.withInput φ').run n k (W n w) = P.run n k (W n w) :=
    hn.mono fun n hn => not_not.1 hn
  refine ⟨hw.1.congr' (he.mono fun n hn => by rw [hn]), hw.2.congr' (he.mono fun n hn => by rw [hn])⟩

end TensorEngine.BorelFeedback
