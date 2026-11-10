/- The ordered sandwich at finite width: the executed program's class averages of the transposed use's output energy
   and of its input energy converge in probability (`netsor_master_vardim_real_pl`) to the limit energies that
   `sandwich_limit` places within r E X² ≤ E Z² ≤ r (1 + r) E X². -/
import TensorEngine.Proofs.TransposeBounds.Limit
import TensorEngine.Proofs.VardimPL.Master

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TransposeBounds

open VardimReal

variable {C : Type} [DecidableEq C] [Fintype C] (S : Spec C) (ρ : C → ℝ)

lemma pseudoLipschitz_coord {T : ℕ} (k : Fin T) : Limits.PseudoLipschitz (fun u : Fin T → ℝ => u k) 1 0 :=
  fun u u' => by simpa using norm_le_pi_norm (u - u') k

/-- **The ordered sandwich at finite width.** With widths n_c(m) / m → ρ_c, the output energy
‖g^k‖² / n_out and the input energy ‖x̃^k‖² / n_in (the class averages of u_k² and of the input's square) converge in
probability to E Z² and E X², with r E X² ≤ E Z² ≤ r (1 + r) E X². -/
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
        S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, hlo, hup⟩ := sandwich_limit S ρ P hρ hk htr hord
  exact ⟨(netsor_master_vardim_real_pl S P _ _ (pseudoLipschitz_coord ⟨k, hk⟩).sq ρ hρ n hn).1,
    (netsor_master_vardim_real_pl S P _ _ (S.rowInput_pseudoLipschitz P hk T).sq ρ hρ n hn).1, hlo, hup⟩

end TensorEngine.TransposeBounds
