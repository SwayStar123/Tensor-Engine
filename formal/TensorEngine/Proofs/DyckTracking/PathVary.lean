/- Vary one link at a time in the weighted parameter box. The missing label
   on a differentiated path is paid for by its increment, even at zero. -/
import TensorEngine.Proofs.DyckTracking.PathProducts

open Finset
noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback BorelFeedback.VarDim

variable {K L M : ℕ} {C ι : Type} {U : Usage C M 0} {B : Table L} {d : Row K}
  {R : Row K →L[ℝ] Row K} {g : ℕ → Row K → ℝ} {Q : ι → Row K → ℝ}
  {p q : Knobs L} {w : Fin L → ℝ} {A T D₀ : ℝ}

private lemma vary_one {f : Knobs L → ℝ} (hf : HasJets f) (j : Fin L) (c : ℝ)
    (h : ∀ t ∈ Set.Icc (0:ℝ) 1, |c * response [j] f (p + t • (c • axis j))| ≤ A) :
    |response [] f (p + c • axis j) - response [] f p| ≤ A := by
  let z (t : ℝ) := p + t • (c • axis j)
  have he (t : ℝ) : HasDerivAt (fun s => response [] f (z s)) (c * response [j] f (z t)) t := by
    have hd : HasDerivAt (fun r : ℝ => response [] f (z t + r • (c • axis j)))
        (c * response [j] f (z t)) (t-t) := by
      rw [sub_self]
      exact (hf [source] (axis j) (z t)).smul c
    refine (hd.comp_sub_const t t).congr_of_eventuallyEq (Filter.Eventually.of_forall fun s => ?_)
    exact congrArg (response [] f) (by simp only [z, add_assoc, ← add_smul, add_sub_cancel])
  simpa only [z, one_smul, zero_smul, add_zero, Real.norm_eq_abs] using
    norm_image_sub_le_of_norm_deriv_le_segment_01' (f := fun t => response [] f (z t))
      (f' := fun t => c * response [j] f (z t)) (fun t _ => (he t).hasDerivWithinAt)
      (fun t ht => (Real.norm_eq_abs _).trans_le (h t ⟨ht.1, ht.2.le⟩))

private lemma vary_box {f : Knobs L → ℝ} (hf : HasJets f)
    (hp : ∀ j, |p.2 j| ≤ D₀ * w j) (hq : ∀ j, |q.2 j| ≤ D₀ * w j) (he : q.1 = p.1)
    (hd : ∀ j, |q.2 j - p.2 j| ≤ T * w j) (ht : 0 ≤ T)
    (hb : ∀ x : Knobs L, x.1 = p.1 → (∀ j, |x.2 j| ≤ D₀ * w j) →
      ∀ j, |response [j] f x| * w j ≤ A) :
    |response [] f q - response [] f p| ≤ L * (T * A) := by
  let z (s : Finset (Fin L)) : Knobs L := (p.1, fun l => if l ∈ s then q.2 l else p.2 l)
  have hz (s) (j) : |(z s).2 j| ≤ D₀ * w j := by
    dsimp only [z]
    split
    exacts [hq j, hp j]
  have aux (s : Finset (Fin L)) :
      |response [] f (z s) - response [] f p| ≤ s.card * (T * A) := by
    induction s using Finset.induction_on with
    | empty => simp [z]
    | @insert j s hj ih =>
      let c := q.2 j - p.2 j
      have ez : z (insert j s) = z s + c • axis j := by
        ext l
        · simp [z, axis]
        · by_cases hl : l = j
          · subst l
            simp [z, c, axis, hj]
          · simp [z, axis, hl]
      refine (abs_sub_le _ (response [] f (z s)) _).trans ?_
      rw [card_insert_of_notMem hj, Nat.cast_add, Nat.cast_one, add_mul, one_mul, add_comm _ (T*A), ez]
      refine add_le_add (vary_one hf j c fun t ht' => ?_) ih
      rw [abs_mul]
      refine (mul_le_mul_of_nonneg_right (hd j) (abs_nonneg _)).trans ?_
      rw [mul_assoc, mul_comm (w j)]
      refine mul_le_mul_of_nonneg_left (hb _ (by simp [z, axis]) ?_ j) ht
      intro l
      have e : (z s + t • (c • axis j)).2 l =
          (1-t) * (z s).2 l + t * (z (insert j s)).2 l := by
        rw [ez]
        simp only [Prod.snd_add, Prod.smul_snd, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
        ring
      rw [e]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul, abs_of_nonneg ht'.1, abs_of_nonneg (sub_nonneg.mpr ht'.2)]
      exact (add_le_add (mul_le_mul_of_nonneg_left (hz s l) (sub_nonneg.mpr ht'.2))
        (mul_le_mul_of_nonneg_left (hz _ l) ht'.1)).trans_eq (by ring)
  simpa [z, ← he] using aux univ

/-- Relative Lipschitz bound in the link parameters, uniform in the source density.
The coefficient of the perturbation retains the full path price. -/
theorem labelled_variation (hq : Rapid Q) (hc : Compatible U B d R g) (hr : Reads U g)
    (hg : Regular R g) (hp : polynomial R g) (hD : 0 ≤ D₀) :
    ∃ C₀ : ℝ, 0 ≤ C₀ ∧ ∀ i w, (∀ l, 0 ≤ w l) → (∀ l, w l ≤ 1) →
      ∀ p q : Knobs L, |p.1| ≤ D₀ → q.1 = p.1 →
      (∀ l, |p.2 l| ≤ D₀ * w l) → (∀ l, |q.2 l| ≤ D₀ * w l) →
      ∀ δ : ℝ, 0 ≤ δ → (∀ l, |q.2 l - p.2 l| ≤ δ * w l) →
      ∀ T : ℝ, 0 ≤ T → (∀ ls, Path U B d K ls → price w ls ≤ T) →
      |response [] (mean U B d R g (Q i)) q - response [] (mean U B d R g (Q i)) p| ≤
        C₀ * δ * T := by
  obtain ⟨A, hA, hb⟩ := labelled_jet_bound hq hc hr hg hp hD
  refine ⟨L * A, by positivity, fun i w hw hw1 p q h1 he hp' hq' δ hδ hd T hT ht => ?_⟩
  refine (vary_box (A := A * T) (hasJets_mean hq hc hr hp hg i) hp' hq' he hd hδ ?_).trans_eq (by ring)
  intro x hx hh j
  have hs : price w [j] = w j := by
    unfold price
    rw [prod_eq_single j]
    · simp
    · intro l _ hl
      simp [Ne.symm hl]
    · simp
  rw [← hs]
  exact hb i w hw hw1 x (by rwa [hx]) hh T hT ht [j] le_rfl

end TensorEngine.DyckTracking.PathJet
