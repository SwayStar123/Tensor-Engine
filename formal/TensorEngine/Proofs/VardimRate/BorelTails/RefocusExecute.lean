import TensorEngine.Proofs.VardimRate.BetaStar.FreshSquare
import TensorEngine.Proofs.VardimRate.BorelTails.RefocusLimit
import TensorEngine.Proofs.VardimRate.BorelTails.SelectedRow
import TensorEngine.Proofs.VardimRate.BorelTails.SingleRow

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs

private abbrev S := refocusSpec 2
local instance : NeZero S.M := ⟨show (2:ℕ) ≠ 0 by decide⟩
private abbrev Wt (n : ℕ) := WIdx S (fun _ => n) → ℝ
private abbrev first {n : ℕ} (W : Wt n) (i : Fin n) :=
  execute S (fun _ => n) W 1 0 i

private lemma first_law (n : ℕ) (hn : 0 < n) :
    MeasurePreserving first (law S (fun _ => n)) (stdPi n) := by
  let idx (p : Fin n × Fin n) : WIdx S (fun _ => n) := ⟨0,p⟩
  have hidx : Function.Injective idx := fun _ _ he => eq_of_heq (Sigma.mk.inj he).2
  have h : MeasurePreserving (fun W p => W (idx p)) (law S (fun _ => n))
      (stdG (Fin n × Fin n)) := ⟨by fun_prop, stdG_map_comp hidx⟩
  have he : (first (n := n)) = (fun z : Fin n × Fin n → ℝ =>
      Ops.linear (1 / Real.sqrt n) (fun i l => z (i,l)) (fun _ => 1)) ∘ (fun W p => W (idx p)) := by
    funext W i
    change execute S (fun _ => n) W 1 (Fin.last 0) i = _
    rw [execute, Fin.snoc_last]
    change eg (Ops.linear (1/Real.sqrt n) (fun a b : Fin n => W (idx (a,b)))
      (fun a : Fin n => input S (fun _ => n) (execute S (fun _ => n) W 0) a)) i = _
    rw [eg_of_lt]
    have h₀ (a) : input S (fun _ => n) (execute S (fun _ => n) W 0) a = 1 := one_mul 1
    simp only [h₀, Function.comp_apply]
  rw [he]
  exact (GaussianInputs.onesBlock_law n n hn).comp h

private def fresh {n : ℕ} (W : Wt n) (A : Fin n → Fin n → ℝ) : Wt n :=
  BetaStar.replaceSquare S (fun _ => n) () (fun _ => rfl) (fun _ => rfl) 1 W A

private lemma fresh_first {n : ℕ} (W : Wt n) (A : Fin n → Fin n → ℝ) :
    first (fresh W A) = first W := by
  have hp := BetaStar.replaceSquare_prefix S (fun _ => n) () (fun _ => rfl) (fun _ => rfl)
    1 W A 1 (by
      intro j hj
      have : j = 0 := by omega
      subst j
      exact fun he => Nat.zero_ne_one (congrArg Fin.val he))
  funext i
  exact congrFun (congrFun hp 0) i

private lemma round_trip {n : ℕ} (W : Wt n) (A : Fin n → Fin n → ℝ) (i : Fin n) :
    execute S (fun _ => n) (fresh W A) 3 2 i =
      (∑ j, A i j * ∑ k, A k j * first W k ^ 2) / n := by
  let G := execute S (fun _ => n) (fresh W A)
  let a := 1/Real.sqrt n
  have hinput (k : Fin n) : input S (fun _ => n) (G 1) k = first W k ^ 2 := by
    change 1 * first (fresh W A) k ^ 2 = _
    rw [one_mul, fresh_first]
  have hstep (j : Fin n) : input S (fun _ => n) (G 2) j =
      (∑ k, A k j * first W k ^ 2) * a := by
    change 1 * G 2 (Fin.last 1) j = _
    change 1 * execute S (fun _ => n) (fresh W A) 2 (Fin.last 1) j = _
    rw [one_mul, execute, Fin.snoc_last]
    have he : matrix S (fresh W A) 1 = A :=
      funext fun l => funext fun k => BetaStar.replaceSquare_block S (fun _ => n) ()
        (fun _ => rfl) (fun _ => rfl) 1 W A l k
    change eg (Ops.linearT a (matrix S (fresh W A) 1)
      (fun k : Fin n => input S (fun _ => n) (G 1) k)) j = _
    rw [eg_of_lt, he, Ops.linearT_apply]
    exact congrArg (· * a) (sum_congr rfl fun k _ => by rw [hinput, mul_comm])
  change execute S (fun _ => n) (fresh W A) 3 (Fin.last 2) i = _
  rw [execute, Fin.snoc_last]
  change eg (Ops.linear a (matrix S (fresh W A) 1)
    (fun j : Fin n => input S (fun _ => n) (G 2) j)) i = _
  have he : matrix S (fresh W A) 1 = A :=
    funext fun l => funext fun k => BetaStar.replaceSquare_block S (fun _ => n) ()
      (fun _ => rfl) (fun _ => rfl) 1 W A l k
  rw [eg_of_lt, he, Ops.linear_apply]
  simp_rw [hstep, ← mul_assoc, ← sum_mul]
  rw [mul_assoc, ← sq, show a^2 = (n:ℝ)⁻¹ by
    unfold a
    rw [one_div, inv_pow, Real.sq_sqrt (Nat.cast_nonneg _)], div_eq_mul_inv]

/-- Selection precedes the fresh block, so its successful section has mass at least a quarter. -/
lemma refocus_hit (n : ℕ) (hn : 400 ≤ n) (M : ℝ) (hM : 0 < M)
    (hm : Measurable (average (refocus 2 (expPowerTest 1 (2/5))) (fun _ => n))) :
    let p := gaussianReal 0 1 {x | Real.log (M*n)/(9/25) ≤ x^2}
    (1-(1-p)^n)/4 ≤ law S (fun _ => n)
      {W | M ≤ average (refocus 2 (expPowerTest 1 (2/5))) (fun _ => n) W} := by
  let t := Real.log (M*n)/(9/25)
  let U := {x : ℝ | t ≤ x^2}
  let B := Set.pi (Set.univ : Set (Fin n)) (fun _ => Uᶜ)
  let E := (first (n := n)) ⁻¹' Bᶜ
  let F := {W : Wt n | M ≤ average (refocus 2 (expPowerTest 1 (2/5))) (fun _ => n) W}
  have hn₀ : 0 < n := by omega
  have hn' : (0:ℝ) < n := Nat.cast_pos.2 hn₀
  have hU : MeasurableSet U := measurableSet_le measurable_const (by fun_prop)
  have hB : MeasurableSet B := .univ_pi fun _ => hU.compl
  have hl := first_law n hn₀
  have hE : MeasurableSet E := hl.measurable hB.compl
  have he : law S (fun _ => n) E = 1 - (1 - gaussianReal 0 1 U)^n := by
    rw [hl.measure_preimage hB.compl.nullMeasurableSet, prob_compl_eq_one_sub hB]
    simp [B, stdPi, Measure.pi_pi, prob_compl_eq_one_sub hU]
  change (1 - (1 - gaussianReal 0 1 U)^n)/4 ≤ law S (fun _ => n) F
  rw [← he, div_eq_mul_inv, mul_comm, ← one_div]
  refine BetaStar.fresh_square_section_lower S _ () (fun _ => rfl) (fun _ => rfl)
    1 hE (measurableSet_le measurable_const hm) ?_ _ ?_
  · intro W A
    change first (fresh W A) ∈ Bᶜ ↔ first W ∈ Bᶜ
    exact iff_of_eq (congrArg (· ∈ Bᶜ) (fresh_first W A))
  intro W hW
  have hex : ∃ i, t ≤ first W i ^ 2 := by
    by_contra! h
    exact hW (fun i _ => (h i).not_ge)
  obtain ⟨i,hi⟩ := hex
  refine (selected_row hn i (fun k => first W k ^ 2) (sq_nonneg _)).trans (measure_mono ?_)
  intro A hA
  have ht : (9/10:ℝ) * first W i ^ 2 ≤ execute S (fun _ => n) (fresh W A) 3 2 i := by
    rw [round_trip, le_div_iff₀ hn']
    exact (show (9/10:ℝ) * first W i ^ 2 * n = (9/10:ℝ) * n * first W i ^ 2 by ring).le.trans hA
  let g := fun j : Fin n => expPowerTest 1 (2/5) (execute S (fun _ => n) (fresh W A) 3 2 j)
  change M ≤ (∑ j, g j) / n
  rw [le_div_iff₀ hn']
  refine le_trans ?_ (single_le_sum (f := g) (fun _ _ => (Real.exp_pos _).le) (mem_univ i))
  unfold g expPowerTest
  rw [Real.rpow_one, ← Real.log_le_iff_le_exp (mul_pos hM hn')]
  unfold t at hi
  linarith [le_abs_self (execute S (fun _ => n) (fresh W A) 3 2 i)]

end TensorEngine.VardimReal.BorelTails
