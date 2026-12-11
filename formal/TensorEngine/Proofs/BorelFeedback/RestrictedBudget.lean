-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry
import TensorEngine.Proofs.Programs.Measurable.Design

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (winAvg_mono winAvg_mul_const)

variable {M L k : ℕ} {P : Program M L}

/-- On the rank event, the common reconstructed row map and the reduced LLN
    give polynomial empirical cutoffs for the whole row. -/
lemma restricted_budget_rate (hs : (StagePolicy.restricted (L := L)).Invariant P k) (p : ℕ) :
    ∃ C : ℝ, resRate (k := k) (fun n => (P.resampled ⁻¹' P.rankEvent) ∩ {E |
      C ≤ avg (fun i => (1+‖P.resampled E i‖)^p)}) := by
  obtain ⟨s,A,hAm,hA,hAr⟩ := hs.1
  let A₀ := P.surrogate Set.univ k
  let f (u : Row (Fintype.card ↑(P.pos k))) := (1+‖u‖)^p
  let μf := ∫ u, f u ∂(P.reducedLaw k)
  let B := (2+‖A₀‖)^p
  have hB : 0 ≤ B := by dsimp [B]; positivity
  let Q (n : ℕ) : Set (Fin n → Row k) := P.resampled ⁻¹' P.rankEvent
  let V (n : ℕ) (E : Fin n → Row k) := A n (fun j => GenX.restrRow (Nat.sub_le k 1) (E j))
  let R (n : ℕ) := Q n ∩ {E | 1 ≤ ‖V n E - A₀‖}
  let S (n : ℕ) := Q n ∩ {E | 1 ≤ |avg (fun i => f (pick (P.pos k) (P.resampled E i))) - μf|}
  have hR : resRate R := hAr 1 one_pos
  have hS : resRate S := by
    have hf : Measurable f := by dsimp [f]; fun_prop
    have hb : Programs.Measurable.PolyBounded f := ⟨1,p,fun u => by
      have hn : 0 ≤ (1+‖u‖)^p := by positivity
      simp [f,abs_of_nonneg hn]⟩
    exact hs.2.1 f hf hb 1 one_pos
  refine ⟨B*(μf+1)+1,Rate.FastRate.mono ?_ ((s.high.add hR).add hS)⟩
  intro n _
  refine (measure_mono (t := ((Q n \ s.good n) ∪ R n) ∪ S n) ?_).trans
    ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
  intro E hE
  by_contra H
  have hg : E ∈ s.good n := by
    by_contra hn
    exact H (Or.inl (Or.inl ⟨hE.1,hn⟩))
  have hr : ‖V n E-A₀‖ < 1 := lt_of_not_ge fun hh => H (Or.inl (Or.inr ⟨hE.1,hh⟩))
  have hV : ‖V n E‖ ≤ ‖A₀‖+1 := by
    have h := norm_add_le (V n E-A₀) A₀
    rw [sub_add_cancel] at h
    linarith
  let u (i : Fin n) := pick (P.pos k) (P.resampled E i)
  have hs' : |avg (fun i => f (u i))-μf| < 1 := lt_of_not_ge fun hh => H (Or.inr ⟨hE.1,hh⟩)
  have hsize (i : Fin n) : ‖P.resampled E i‖ ≤ (2+‖A₀‖)*‖u i‖ := by
    have he : P.resampled E i = P.merge k (u i) (V n E (u i)) := hA n E hg i
    rw [he]
    refine (norm_merge_le _ _ _ _).trans ?_
    nlinarith [((V n E).le_opNorm (u i)).trans
      (mul_le_mul_of_nonneg_right hV (norm_nonneg (u i)))]
  have hUpper : avg (fun i => (1+‖P.resampled E i‖)^p) ≤ B*(μf+1) := by
    calc
      _ ≤ avg (fun i => f (u i)*B) := by
        apply winAvg_mono
        intro i _
        have harg : 1+‖P.resampled E i‖ ≤ (2+‖A₀‖)*(1+‖u i‖) := by
          nlinarith [hsize i,norm_nonneg A₀]
        simpa only [f,B,mul_pow,mul_comm] using pow_le_pow_left₀ (by positivity) harg p
      _ = avg (fun i => f (u i))*B := winAvg_mul_const _ _ _
      _ ≤ _ := by
        rw [mul_comm B]
        apply mul_le_mul_of_nonneg_right _ hB
        linarith [le_abs_self (avg (fun i => f (u i))-μf)]
  exact (not_le_of_gt (show B*(μf+1) < B*(μf+1)+1 by linarith)) (hE.2.trans hUpper)

end TensorEngine.BorelFeedback
