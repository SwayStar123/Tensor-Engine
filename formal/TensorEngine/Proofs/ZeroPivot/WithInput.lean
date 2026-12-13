import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.ProgramsAS.Coupling

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Rate (FastRate rateClosed_fastRate)

universe u

variable {M L K : ℕ} {P : Program M L}

/-- The same program with other G-instruction inputs. -/
def Program.withInput (P : Program M L)
    (φ' : (k : ℕ) → Row k × ({j : Fin L // P.time j ≤ k} → ℝ) → ℝ) : Program M L :=
  { P with φ := φ' }

variable {φ' : (k : ℕ) → Row k × ({j : Fin L // P.time j ≤ k} → ℝ) → ℝ}

lemma popScalars_withInput {k : ℕ} (μ : Measure (Row k)) (t : Row L) :
    (P.withInput φ').popScalars μ t = P.popScalars μ t := by
  simp only [Program.popScalars, Program.lawFold, Program.withInput]
  congr 1
  funext t j
  rcases P.scalar j with Φ | ψ <;> dsimp only <;> congr!

/-- Inputs agreeing on the frozen population scalars give the same population. -/
lemma pop_withInput (h : ∀ k < K, ∀ u, (P.withInput φ').input k u (P.pop k).θ = P.input k u (P.pop k).θ) :
    ∀ k ≤ K, (P.withInput φ').pop k = P.pop k := by
  intro k
  induction k with
  | zero =>
    intro _
    simp only [Program.pop, Program.evolve, popScalars_withInput]
  | succ k ih =>
    intro hk
    have hold := ih (by omega)
    have hg := h k (by omega)
    simp only [Program.pop, Program.evolve] at hold ⊢
    rw [hold]
    have hg' : ∀ u, (P.withInput φ').input k u (P.evolve 1 1 P.input (fun {k} μ t => P.popScalars μ t) k).θ =
        P.input k u (P.evolve 1 1 P.input (fun {k} μ t => P.popScalars μ t) k).θ := hg
    simp only [hg', popScalars_withInput]
    rfl

lemma evalScalars_withInput {n k : ℕ} (G : Fin n → Row k) :
    (P.withInput φ').evalScalars G = P.evalScalars G := by
  simp only [Program.evalScalars, Program.sampleFold, Program.withInput]
  congr 1
  funext t j
  rcases P.scalar j with Φ | ψ <;> dsimp only <;> congr!

lemma gvarsT_congr_input {mat : ℕ → Fin M} {tr : ℕ → Bool} {X X' : GenX.InMap} {n : ℕ}
    (W : Idx M n → ℝ) (k : ℕ)
    (h : ∀ j < k, X' j (GenX.gvarsT mat tr X n j W) = X j (GenX.gvarsT mat tr X n j W)) :
    GenX.gvarsT mat tr X' n k W = GenX.gvarsT mat tr X n k W := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hprev := ih fun j hj => h j (by omega)
    have hx : GenX.xin X' (GenX.gvarsT mat tr X n k W) k = GenX.xin X (GenX.gvarsT mat tr X n k W) k := by
      rw [ClipMom.xin_self, ClipMom.xin_self]
      exact h k (by omega)
    funext i
    simp only [GenX.gvarsT, hprev, hx]

/-- Inputs agreeing along the executed prefixes give the same execution. -/
lemma run_withInput {n k : ℕ} (W : Idx M n → ℝ)
    (h : ∀ j < k, (P.withInput φ').X j (P.run n j W) = P.X j (P.run n j W)) :
    (P.withInput φ').run n k W = P.run n k W :=
  gvarsT_congr_input W k h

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

lemma runsAgreeFast_of_ae {Q : Program M L} {k : ℕ}
    (h : ∀ n, ∀ᵐ W ∂matsLaw M n, Q.run n k W = P.run n k W) : RunsAgreeFast P Q k := by
  have h0 : (fun n => matsLaw M n {W | Q.run n k W ≠ P.run n k W}) = fun _ => 0 :=
    funext fun n => ae_iff.1 (h n)
  unfold RunsAgreeFast
  rw [h0]
  exact rateClosed_fastRate.zero

/-- Rates and almost-sure limits transfer from a program to one whose executions agree at a fast rate. -/
lemma transfer_withInput {k : ℕ} (hd : RunsAgreeFast P (P.withInput φ') k)
    (hpop : (P.withInput φ').pop k = P.pop k) (R : ∀ n, Set (Fin n → Row k)) (F : Row k × Row L → ℝ)
    (h : TestRate (P.withInput φ') R F ∧ ScalarRate (P.withInput φ') R ∧ ASLimit.{u} (P.withInput φ') F) :
    TestRate P R F ∧ ScalarRate P R ∧ ASLimit.{u} P F :=
  ⟨testRate_of_withInput hd hpop R F h.1, scalarRate_of_withInput hd hpop R h.2.1,
    asLimit_of_withInput.{u} hd hpop F h.2.2⟩

end TensorEngine.BorelFeedback
