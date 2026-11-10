/- The ordered sandwich at finite width: the executed program's class averages of the transposed use's output energy
   and of its input energy converge in probability (`netsor_master_vardim_real_pl`) to the limit energies that
   `sandwich_limit` places within r E X² ≤ E Z² ≤ r (1 + r) E X², so the executed averages leave that band by more
   than any ε > 0 with probability → 0. -/
import TensorEngine.Proofs.TransposeBounds.Limit
import TensorEngine.Proofs.VardimPL.Master

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TransposeBounds

open VardimReal

variable {C : Type} [DecidableEq C] [Fintype C] (S : Spec C) (ρ : C → ℝ)

omit [DecidableEq C] [Fintype C] in
/-- Two limits in probability with lo b ≤ a ≤ hi b: P(X < lo Y - ε ∨ X > hi Y + ε) → 0. -/
lemma cvp_band {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] {μ : ∀ m, Measure (Ω m)} {X Y : ∀ m, Ω m → ℝ}
    {a b lo hi : ℝ} (hX : Programs.CvP μ X a) (hY : Programs.CvP μ Y b) (hlo : lo * b ≤ a) (hhi : a ≤ hi * b)
    {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun m => μ m {ω | X m ω < lo * Y m ω - ε ∨ hi * Y m ω + ε < X m ω}) atTop (𝓝 0) := by
  have h1 := hX.sub ((Programs.CvP.const lo).mul hY) ε hε
  have h2 := ((Programs.CvP.const hi).mul hY).sub hX ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (by simpa using h1.add h2)
    (Eventually.of_forall fun _ => zero_le)
    (Eventually.of_forall fun m => (measure_mono fun ω hω => ?_).trans (measure_union_le _ _))
  rcases hω with h | h
  · left
    show ε ≤ |X m ω - lo * Y m ω - (a - lo * b)|
    exact le_abs.2 (Or.inr (by linarith))
  · right
    show ε ≤ |hi * Y m ω - X m ω - (hi * b - a)|
    exact le_abs.2 (Or.inr (by linarith))

lemma pseudoLipschitz_coord {T : ℕ} (k : Fin T) : Limits.PseudoLipschitz (fun u : Fin T → ℝ => u k) 1 0 :=
  fun u u' => by simpa using norm_le_pi_norm (u - u') k

/-- **The ordered sandwich at finite width.** With widths n_c(m) / m → ρ_c, the output energy
‖g^k‖² / n(outputClass k) and the input energy ‖x̃^k‖² / n(inputClass k) (the class averages of u_k² and of the
input's square) converge in probability to E Z² and E X², with r E X² ≤ E Z² ≤ r (1 + r) E X²; so for every ε > 0
the executed energies leave [r empIn - ε, r (1 + r) empIn + ε] with probability → 0. -/
theorem sandwich_width {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c) {k : ℕ} (hk : k < T)
    (htr : S.tr k = true)
    (hord : ∀ i j, i < j → j < k → S.mat i = S.mat k → S.mat j = S.mat k → S.tr i = true → S.tr j = true)
    (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    Programs.CvP (fun m => law S (n m))
      (fun m W => empiricalAverage S (n m) (execute S (n m) W T) (S.outputClass k) fun u => u ⟨k, hk⟩ ^ 2)
      (S.realLimit ρ (S.outputClass k) fun u => u ⟨k, hk⟩ ^ 2) ∧
    Programs.CvP (fun m => law S (n m))
      (fun m W => empiricalAverage S (n m) (execute S (n m) W T) (S.inputClass k)
        fun u : Fin T → ℝ => S.rowInput u k ^ 2)
      (S.realLimit ρ (S.inputClass k) fun u : Fin T → ℝ => S.rowInput u k ^ 2) ∧
    S.hatScale ρ k * S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) ≤
      S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) ∧
    S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) ≤
      S.hatScale ρ k * (1 + S.hatScale ρ k) *
        S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) ∧
    ∀ ε > 0, Tendsto (fun m => law S (n m) {W |
      empiricalAverage S (n m) (execute S (n m) W T) (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) <
        S.hatScale ρ k * empiricalAverage S (n m) (execute S (n m) W T) (S.inputClass k)
          (fun u : Fin T → ℝ => S.rowInput u k ^ 2) - ε ∨
      S.hatScale ρ k * (1 + S.hatScale ρ k) * empiricalAverage S (n m) (execute S (n m) W T) (S.inputClass k)
          (fun u : Fin T → ℝ => S.rowInput u k ^ 2) + ε <
        empiricalAverage S (n m) (execute S (n m) W T) (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2)})
      atTop (𝓝 0) := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, hlo, hup⟩ := sandwich_limit S ρ P hρ hk htr hord
  have hZ := (netsor_master_vardim_real_pl S P (S.outputClass k) _ (pseudoLipschitz_coord ⟨k, hk⟩).sq ρ hρ n hn).1
  have hX := (netsor_master_vardim_real_pl S P (S.inputClass k) _ (S.rowInput_pseudoLipschitz P hk T).sq ρ hρ n hn).1
  exact ⟨hZ, hX, hlo, hup, fun ε hε => cvp_band hZ hX hlo hup hε⟩

end TensorEngine.TransposeBounds
