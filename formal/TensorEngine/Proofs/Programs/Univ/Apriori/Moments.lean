/- A-priori bounds for the universality programme (task 41), G8 part 2: Golikov–Yang's Lemma J.3 for general
   NETSOR⊤ programs. Every coordinate of every row is `Tame` (induction on the instruction, `newcoord_tame` for the
   new coordinate and `Tame.comp` for the nonlinear input), hence so is every `PolySmooth` function of a row, and
   every moment of a row is bounded uniformly in the width, the row and the entry laws of the class. -/
import TensorEngine.Proofs.Programs.Univ.Apriori.Newcoord

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- **J.3, coordinates.** Every scaled partial of every coordinate of every row has bounded moments of every order,
    uniformly in the width, the row and every entry law of the class. -/
theorem coord_tame (hφ : ∀ k, PolySmooth (φ k)) (m : ℕ → ℝ) (k : ℕ) :
    Tame m (fun n (p : Fin n × Fin k) W => gvarsT mat tr σ φ n k W p.1 p.2) := by
  induction k with
  | zero => exact ⟨fun n p => p.2.elim0, fun R q => ⟨0, fun n ν hν p => p.2.elim0⟩⟩
  | succ k ih =>
    have hX : Tame m (fun n (β : Fin n) W => φ k (gvarsT mat tr σ φ n k W β)) := Tame.comp ih (hφ k)
    have h := (Tame.sum_elim ih (newcoord_tame hX)).reindex fun n (p : Fin n × Fin (k + 1)) =>
      Fin.lastCases (motive := fun _ => (Fin n × Fin k) ⊕ Fin n) (Sum.inr p.1) (fun s => Sum.inl (p.1, s)) p.2
    have e : (fun n (p : Fin n × Fin (k + 1)) (W : Idx M n → ℝ) => gvarsT mat tr σ φ n (k + 1) W p.1 p.2)
        = fun n p W => Sum.elim (fun (p : Fin n × Fin k) (W : Idx M n → ℝ) => gvarsT mat tr σ φ n k W p.1 p.2)
          (fun (α : Fin n) (W : Idx M n → ℝ) => gvarsT mat tr σ φ n (k + 1) W α (Fin.last k))
          (Fin.lastCases (motive := fun _ => (Fin n × Fin k) ⊕ Fin n) (Sum.inr p.1)
            (fun s => Sum.inl (p.1, s)) p.2) W := by
      funext n p W
      obtain ⟨α, s⟩ := p
      induction s using Fin.lastCases with
      | last => simp
      | cast s => simp [gvarsT_castSucc]
    rw [e]
    exact h

/-- **J.3, rows.** Every `PolySmooth` function of a row is tame. -/
theorem row_tame (hφ : ∀ k, PolySmooth (φ k)) (m : ℕ → ℝ) {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : PolySmooth f) :
    Tame m (fun n (α : Fin n) W => f (gvarsT mat tr σ φ n k W α)) :=
  Tame.comp (coord_tame hφ m k) hf

/-- **J.3, moments.** Every moment of `1 + ‖G^k_α‖` is bounded uniformly in the width, the row and the entry laws
    of the class. -/
theorem row_moment (hφ : ∀ k, PolySmooth (φ k)) (m : ℕ → ℝ) (k q : ℕ) :
    ∃ B : ℝ, ∀ (n : ℕ) (ν : Idx M n → Measure ℝ), (∀ e, InClass m (ν e)) → ∀ α : Fin n,
      Integrable (fun W => (1 + ‖gvarsT mat tr σ φ n k W α‖) ^ q) (prodLaw ν) ∧
        ∫ W, (1 + ‖gvarsT mat tr σ φ n k W α‖) ^ q ∂prodLaw ν ≤ B := by
  obtain ⟨B₀, hB₀⟩ := (coord_tame (mat := mat) (tr := tr) (σ := σ) hφ m k).2 0 q
  refine ⟨((k : ℝ) + 2) ^ q * (2 + k * B₀), fun n ν hν α => ?_⟩
  have := isProbabilityMeasure_prodLaw hν
  set G : (Idx M n → ℝ) → Fin k → ℝ := fun W => gvarsT mat tr σ φ n k W α with hG
  have hGa : ∀ a, MomLe (prodLaw ν) (fun W => G W a) q B₀ := fun a => hB₀ n ν hν (α, a) [] (le_refl _)
  have hGc : Continuous G := continuous_pi fun a => ((coord_tame (mat := mat) (tr := tr) (σ := σ) hφ m k).1 n
    (α, a)).continuous
  have hsum : Integrable (fun W => ∑ a, |G W a| ^ q) (prodLaw ν) := integrable_finsetSum _ fun a _ => (hGa a).1
  have hpt : ∀ W, |(1 + ‖G W‖)| ^ q ≤ ((k : ℝ) + 2) ^ q * (2 + ∑ a, |G W a| ^ q) := fun W => by
    have hS : ‖G W‖ ≤ ∑ a, |G W a| := (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun a _ => abs_nonneg _)).2
      fun a => by
        simpa using Finset.single_le_sum (f := fun a => |G W a|) (fun _ _ => abs_nonneg _) (Finset.mem_univ a)
    have h1 := abs_sum_pow_le Finset.univ (fun o : Option (Fin k) => o.elim 1 fun a => |G W a|) q
    simp only [Fintype.sum_option, Option.elim_none, Option.elim_some, Finset.card_univ,
      Fintype.card_option, Fintype.card_fin, abs_one, one_pow, Nat.cast_add, Nat.cast_one,
      abs_abs] at h1
    have hnn : 0 ≤ 1 + ∑ a, |G W a| := add_nonneg zero_le_one (Finset.sum_nonneg fun a _ => abs_nonneg _)
    rw [abs_of_nonneg hnn] at h1
    calc |(1 + ‖G W‖)| ^ q = (1 + ‖G W‖) ^ q := by rw [abs_of_nonneg (by positivity)]
      _ ≤ (1 + ∑ a, |G W a|) ^ q := by gcongr
      _ ≤ _ := h1.trans (le_of_eq (by ring))
  have hmain := MomLe.of_le (P := prodLaw ν) (H := fun W => 1 + ‖G W‖) (q := q)
    (g := fun W => ((k : ℝ) + 2) ^ q * (2 + ∑ a, |G W a| ^ q)) (continuous_const.add hGc.norm)
    (((integrable_const _).add hsum).const_mul _) hpt (B := ((k : ℝ) + 2) ^ q * (2 + k * B₀)) ?_
  · have habs : ∀ W, |(1 + ‖G W‖)| = 1 + ‖G W‖ := fun W => abs_of_nonneg (by positivity)
    simp only [MomLe, habs] at hmain
    exact hmain
  · rw [integral_const_mul, integral_add (integrable_const _) hsum, integral_finsetSum _ fun a _ => (hGa a).1]
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
    have : ∑ a, ∫ W, |G W a| ^ q ∂prodLaw ν ≤ k * B₀ := by
      simpa using Finset.sum_le_sum (s := Finset.univ) fun a _ => (hGa a).2
    have hk : (0 : ℝ) ≤ ((k : ℝ) + 2) ^ q := by positivity
    nlinarith

end TensorEngine.Programs.Univ
