import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.Programs.ClipMom.Seed

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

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

lemma badRate_withInput {k : ℕ}
    (hrun : ∀ n, ∀ᵐ W ∂matsLaw M n, (P.withInput φ').run n k W = P.run n k W)
    (B : ∀ n, Set (Fin n → Row k)) : (P.withInput φ').badRate k B ↔ P.badRate k B := by
  unfold Program.badRate
  have h : (fun n => matsLaw M n ((P.withInput φ').run n k ⁻¹' B n)) =
      fun n => matsLaw M n (P.run n k ⁻¹' B n) := by
    funext n
    refine measure_congr (Filter.eventuallyEqSet_iff.2 ?_)
    filter_upwards [hrun n] with W hW
    simp only [Set.mem_preimage, hW]
  rw [h]

/-- A test converges at rate in `P` exactly when it does in the program with agreeing executions. -/
lemma testRate_withInput {k : ℕ}
    (hrun : ∀ n, ∀ᵐ W ∂matsLaw M n, (P.withInput φ').run n k W = P.run n k W)
    (hpop : (P.withInput φ').pop k = P.pop k) (R : ∀ n, Set (Fin n → Row k)) (F : Row k × Row L → ℝ) :
    TestRate (P.withInput φ') R F ↔ TestRate P R F := by
  have hc : (P.withInput φ').center F = P.center F := by simp only [Program.center, hpop]
  have hs (n : ℕ) (G : Fin n → Row k) : (P.withInput φ').stat F G = P.stat F G := by
    simp only [Program.stat, evalScalars_withInput]
  simp only [TestRate, hc, hs]
  exact forall₂_congr fun _ _ => badRate_withInput hrun _

lemma scalarRate_withInput {k : ℕ}
    (hrun : ∀ n, ∀ᵐ W ∂matsLaw M n, (P.withInput φ').run n k W = P.run n k W)
    (hpop : (P.withInput φ').pop k = P.pop k) (R : ∀ n, Set (Fin n → Row k)) :
    ScalarRate (P.withInput φ') R ↔ ScalarRate P R := by
  simp only [ScalarRate, hpop, evalScalars_withInput]
  exact forall₂_congr fun _ _ => badRate_withInput hrun _

lemma ae_run_withInput {Ω : Type u} [MeasurableSpace Ω] {k : ℕ}
    (hrun : ∀ n, ∀ᵐ W ∂matsLaw M n, (P.withInput φ').run n k W = P.run n k W)
    (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hW : Coupled μ W) :
    ∀ᵐ w ∂μ, ∀ n, (P.withInput φ').run n k (W n w) = P.run n k (W n w) :=
  ae_all_iff.2 fun n => ae_of_ae_map (hW.1 n).aemeasurable (by
    rw [hW.2 n]
    exact hrun n)

lemma asLimit_withInput {k : ℕ}
    (hrun : ∀ n, ∀ᵐ W ∂matsLaw M n, (P.withInput φ').run n k W = P.run n k W)
    (hpop : (P.withInput φ').pop k = P.pop k) (F : Row k × Row L → ℝ) :
    ASLimit.{u} (P.withInput φ') F ↔ ASLimit.{u} P F := by
  have hc : (P.withInput φ').center F = P.center F := by simp only [Program.center, hpop]
  have hs (n : ℕ) (G : Fin n → Row k) : (P.withInput φ').stat F G = P.stat F G := by
    simp only [Program.stat, evalScalars_withInput]
  simp only [ASLimit, hc, hs, hpop, evalScalars_withInput]
  constructor
  · intro h Ω _ μ W hW
    have h1 := h μ W hW
    have h2 := ae_run_withInput hrun μ W hW
    filter_upwards [h1, h2] with w hw hk
    simpa only [hk] using hw
  · intro h Ω _ μ W hW
    have h1 := h μ W hW
    have h2 := ae_run_withInput hrun μ W hW
    filter_upwards [h1, h2] with w hw hk
    simpa only [hk] using hw

end TensorEngine.BorelFeedback
