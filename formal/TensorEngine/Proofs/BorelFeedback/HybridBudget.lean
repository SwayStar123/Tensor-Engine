-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.Programs.Measurable.Design

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (winAvg winAvg_const winAvg_mono winAvg_mul_const winAvg_self)

variable {M L k : ℕ} {P : Program M L} {dead : Set ℕ} {c : Coefficients L}

private lemma abs_pow_le_one_add_double_pow (x : ℝ) (hx : 0 ≤ x) (p : ℕ) :
    x^p ≤ 1+x^(2*p) := by
  by_cases h : x ≤ 1
  · exact (by simpa using pow_le_pow_left₀ hx h p :
      x^p ≤ 1).trans (le_add_of_nonneg_right (pow_nonneg hx _))
  · exact (pow_le_pow_right₀ (le_of_not_ge h) (by omega)).trans
      (le_add_of_nonneg_left zero_le_one)

/-- Population linear reconstruction and the dead-row defect dominate the complete hybrid budget. -/
lemma hybrid_budget_pow_le {d e : ℕ} (A : Row d →L[ℝ] Row e) (u : Row d) (v : Row e) (p : ℕ) :
    (1+‖u‖+‖v‖)^p ≤ (2*(1+‖A‖))^p *
      ((1+‖u‖)^p+1+‖v-A u‖^(2*p)) := by
  let R := 1 + ‖A‖
  let E := ‖v-A u‖
  have hR : 1 ≤ R := le_add_of_nonneg_right (norm_nonneg A)
  have hV : ‖v‖ ≤ ‖A‖*‖u‖+E := by
    have h := norm_add_le (A u) (v-A u)
    rw [show A u + (v - A u) = v by abel] at h
    exact h.trans (add_le_add (A.le_opNorm u) le_rfl)
  have h1 : 1+‖u‖+‖v‖ ≤ R*(1+‖u‖)+E := by
    dsimp [R]
    nlinarith [norm_nonneg A]
  have h2 : (R*(1+‖u‖)+E)^p ≤ (2:ℝ)^p * ((R*(1+‖u‖))^p+E^p) :=
    (add_pow_le (by positivity) (norm_nonneg _) p).trans
      (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by norm_num) (Nat.sub_le _ _)) (by positivity))
  have hR₀ : 0 ≤ R^p := by positivity
  have hRp : 1 ≤ R^p := one_le_pow₀ hR
  have hE : E^p ≤ R^p * (1+E^(2*p)) :=
    (abs_pow_le_one_add_double_pow E (norm_nonneg _) p).trans
      (le_mul_of_one_le_left (by positivity) hRp)
  calc
    _ ≤ (R*(1+‖u‖)+E)^p := pow_le_pow_left₀ (by positivity) h1 p
    _ ≤ (2:ℝ)^p * ((R*(1+‖u‖))^p+E^p) := h2
    _ ≤ (2:ℝ)^p * (R^p*(1+‖u‖)^p+R^p*(1+E^(2*p))) := by
      rw [mul_pow R]
      exact mul_le_mul_of_nonneg_left (add_le_add le_rfl hE) (by positivity)
    _ = _ := by rw [mul_pow]; ring

/-- The hybrid row budget has a uniform empirical polynomial cutoff at every degree. -/
lemma hybrid_budget_rate (hs : (StagePolicy.hybrid dead c).Invariant P k) (p : ℕ) :
    ∃ C : ℝ, resRate (k := k) (fun n => {E |
      C ≤ avg (fun i => (1+‖pick (P.pos k) (P.resampled E i)‖+
        ‖pick (P.deadAt dead k) (P.resampled E i)‖)^p)}) := by
  classical
  by_cases h0 : p = 0
  · subst p
    refine ⟨2,?_⟩
    apply Rate.FastRate.mono ?_ Rate.FastRate.zero
    intro n hn
    have h1 : ¬ ((2:ℝ) ≤ 1) := by norm_num
    simp [avg,winAvg_const (by omega : 0 < n) le_rfl,h1]
  obtain ⟨s,hsR⟩ := hs.1
  let f (u : Row (Fintype.card ↑(P.pos k))) := (1+‖u‖)^p
  let μf := ∫ u, f u ∂(P.reducedLaw k)
  let A := P.surrogate dead k
  let B := (2*(1+‖A‖))^p
  have hB : 0 ≤ B := by dsimp [B]; positivity
  let u (n : ℕ) (E : Fin n → Row k) (i : Fin n) := pick (P.pos k) (P.resampled E i)
  let v (n : ℕ) (E : Fin n → Row k) (i : Fin n) := pick (P.deadAt dead k) (P.resampled E i)
  let R (n : ℕ) : Set (Fin n → Row k) := {E | 1 ≤ |avg (fun i => f (u n E i))-μf|}
  let S (n : ℕ) : Set (Fin n → Row k) := {E | 1 ≤ avg (fun i => ‖v n E i-A (u n E i)‖^(2*p))}
  have hR : resRate R := by
    have hf : Measurable f := by dsimp [f]; fun_prop
    have hb : Programs.Measurable.PolyBounded f := ⟨1,p,fun u => by
      have h0 : 0 ≤ (1+‖u‖)^p := by positivity
      simp [f,abs_of_nonneg h0]⟩
    simpa only [StagePolicy.event,Set.preimage_univ,Set.univ_inter,R,u,μf] using
      hs.2.1 f hf hb 1 one_pos
  have hS : resRate S := hsR.2 p (Nat.pos_of_ne_zero h0) 1 one_pos
  refine ⟨B*(μf+3)+1,Rate.FastRate.mono ?_ (hR.add hS)⟩
  intro n hn
  refine (measure_mono (t := R n ∪ S n) ?_).trans (measure_union_le _ _)
  intro E hE
  by_contra H
  have hr : |avg (fun i => f (u n E i))-μf| < 1 := lt_of_not_ge fun h => H (Or.inl h)
  have hd : avg (fun i => ‖v n E i-A (u n E i)‖^(2*p)) < 1 := lt_of_not_ge fun h => H (Or.inr h)
  have hUpper : avg (fun i => (1+‖u n E i‖+‖v n E i‖)^p) ≤ B*(μf+3) := by
    calc
      _ ≤ avg (fun i => B*(f (u n E i)+1+‖v n E i-A (u n E i)‖^(2*p))) :=
        winAvg_mono _ fun i _ => hybrid_budget_pow_le A (u n E i) (v n E i) p
      _ = (avg (fun i => f (u n E i))+1+avg (fun i => ‖v n E i-A (u n E i)‖^(2*p)))*B := by
        unfold avg
        have hOne := winAvg_const (by omega : 0 < n) (le_rfl : n ≤ n) (1:ℝ)
        calc
          _ = (winAvg n (fun i => f (u n E i)) + winAvg n (fun _ : Fin n => (1:ℝ)) +
              winAvg n (fun i => ‖v n E i-A (u n E i)‖^(2*p)))*B := by
            simp only [winAvg_self, mul_add, Finset.sum_add_distrib, ← Finset.mul_sum]
            ring
          _ = _ := by rw [hOne]
      _ ≤ _ := by
        rw [mul_comm B]
        apply mul_le_mul_of_nonneg_right _ hB
        linarith [le_abs_self (avg (fun i => f (u n E i))-μf)]
  have hLower : B*(μf+3)+1 ≤ avg (fun i => (1+‖u n E i‖+‖v n E i‖)^p) := hE
  linarith

end TensorEngine.BorelFeedback
