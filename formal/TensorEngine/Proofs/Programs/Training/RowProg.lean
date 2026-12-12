/- Causal row programs with locally regular rows and finitely many observed parameters. -/
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import TensorEngine.Proofs.Programs.Training.Defs

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

open GenX.NonSmooth

/-- Only coordinates below T are observed. -/
def ParT (_T : ℕ) := ℕ → ℝ

instance (T : ℕ) : AddCommGroup (ParT T) := inferInstanceAs (AddCommGroup (ℕ → ℝ))

instance (T : ℕ) : SeminormedAddCommGroup (ParT T) :=
  SeminormedAddCommGroup.induced _ (Fin T → ℝ)
    (⟨⟨fun θ s => θ s, rfl⟩, fun _ _ => rfl⟩ : ParT T →+ (Fin T → ℝ))

variable {T k : ℕ}

/-- Sup distance on the first T coordinates. -/
def pd (T : ℕ) (θ θ' : ℕ → ℝ) : ℝ := ‖fun i : Fin T => θ i - θ' i‖

lemma ParT.norm_sub (θ θ' : ParT T) : ‖θ - θ'‖ = pd T θ θ' := rfl

lemma ParT.coord {θ₀ : ParT T} {s : ℕ} (hs : s < T) :
    LocReg (K := k) (fun θ _ => θ s) θ₀ :=
  LocReg.param fun θ θ' => by
    rw [ParT.norm_sub, ← Real.norm_eq_abs]
    exact norm_le_pi_norm (fun i : Fin T => θ i - θ' i) ⟨s, hs⟩

lemma ParT.tendsto {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {θ : ∀ n, Ω n → ParT T} {θ₀ : ParT T}
    (h : ∀ s < T, CvP μ (fun n ω => θ n ω s) (θ₀ s)) :
    ∀ δ > 0, Tendsto (fun n => μ n {ω | δ ≤ ‖θ n ω - θ₀‖}) atTop (𝓝 0) :=
  fun _ hδ => tendsto_norm_of_cvP (θ := fun n ω (s : Fin T) => θ n ω s)
    (θs := fun s => θ₀ s) (fun s => h s s.isLt) hδ

theorem progStar_eq (g : ℕ → ℝ → ℝ) (F : ℕ → (ℕ → ℝ) → (Fin k → ℝ) → ℝ)
    (hF : ∀ p (θ θ' : ℕ → ℝ), (∀ s < p, θ s = θ' s) → ∀ r, F p θ r = F p θ' r) (p : ℕ) :
    progStar g F p = g p (∫ r, F p (progStar g F) r ∂(stdPi k)) := by
  conv_lhs => rw [progStar]
  congr 2
  funext r
  exact hF p _ _ (fun s hs => by simp [hs]) r

/-- A row program converges up to H if its limit satisfies the population recursion. -/
theorem rowProg_limit (g : ℕ → ℝ → ℝ) (F : ℕ → (ℕ → ℝ) → (Fin k → ℝ) → ℝ)
    {θs : ℕ → ℝ} (hg : ∀ p, ContinuousAt (g p) (∫ r, F p θs r ∂(stdPi k)))
    (hs : ∀ p, θs p = g p (∫ r, F p θs r ∂(stdPi k)))
    (H : ℕ) (hL : ∀ p ≤ H, LocReg (Θ := ParT p) (F p) θs)
    {θ : ∀ n, (Fin n → Fin k → ℝ) → ℕ → ℝ}
    (hid : ∀ n E p, θ n E p = g p ((∑ i, F p (θ n E) (E i)) / n)) (p : ℕ) (hp : p ≤ H) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => θ n E p) (θs p) := by
  induction p using Nat.strong_induction_on with
  | _ p ih =>
    have h := lln_param_reg (hL p hp) θ (ParT.tendsto fun s h => ih s h (h.le.trans hp))
    exact CvP.congr_lim (hs p).symm (CvP.congr (fun n E => (hid n E p).symm) (h.comp _ (hg p)))

end TensorEngine.Programs.Training
