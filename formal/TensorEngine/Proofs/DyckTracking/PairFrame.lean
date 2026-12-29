/- A common frame for a table and its normalized increment. We need not pick
   coordinates continuously as the ordering of the tree sums changes. -/
import TensorEngine.Proofs.DyckTracking.PopFrame

open Finset
noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs VardimReal.Forward PathJet

variable {C ι : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k L : ℕ}
  {U : Usage C M 0} {R : Row k →L[ℝ] Row k} {a z : ι → Entries k}
  {F : ι → ℕ → ℕ → ℝ} {D E : ℝ} {δ : ι → ℝ}
  {B : Table L} {P Z : ι → Knobs L}

def advance (a z : ι → Entries k) (δ : ι → ℝ) (i : ι) : Entries k := a i + δ i • z i

/-- A compatible table with a fixed box and entrywise weights. -/
structure Controlled (U : Usage C M 0) (R : Row k →L[ℝ] Row k) (a : ι → Entries k)
    (F : ι → ℕ → ℕ → ℝ) (D : ℝ) : Prop where
  respects : ∀ i, Respects U R (a i)
  box : ∀ i j r, |entry (a i) j r| ≤ D
  price : ∀ i j r, |entry (a i) j r| ≤ D * F i j r

omit [Fintype C] [Nonempty C] in
lemma Adapted.advance (hp : Adapted U F a R B P E) (hz : Adapted U F z R B Z E)
    (hd : ∀ i, δ i ∈ Set.Icc (0:ℝ) 1) :
    Adapted U F (advance a z δ) R B (fun i => P i + δ i • Z i) (2*E) := by
  have he := hp.pos
  have hi i : ‖δ i‖ ≤ 1 := (abs_of_nonneg (hd i).1).trans_le (hd i).2
  refine ⟨by positivity, hp.comp, fun i => by simp [hp.base, hz.base], fun i => ?_,
    fun i l j r hr hn => ?_, fun i x => ?_⟩
  · rw [two_mul]
    refine (norm_add_le _ _).trans (add_le_add (hp.box i) ?_)
    rw [norm_smul]
    exact (mul_le_of_le_one_left (norm_nonneg _) (hi i)).trans (hz.box i)
  · rw [two_mul, add_mul, Prod.snd_add, Pi.add_apply, Prod.smul_snd, Pi.smul_apply, smul_eq_mul]
    refine (abs_add_le _ _).trans (add_le_add (hp.active _ _ _ _ hr hn) ?_)
    rw [abs_mul]
    exact (mul_le_of_le_one_left (abs_nonneg _) (hi i)).trans (hz.active _ _ _ _ hr hn)
  · have eq : AllRoots.advance a z δ i = fun j => 1 * a i j - (-δ i) * z i j := by
      ext j
      simp [AllRoots.advance]
    simp only [Prod.snd_add, Pi.add_apply, Prod.smul_snd, Pi.smul_apply, smul_eq_mul, add_smul,
      mul_smul, sum_add_distrib, ← smul_sum, hp.sum, hz.sum, eq]
    rw [pulls_linear, one_smul, neg_smul, sub_neg_eq_add]

/-- Both systems of coordinates use exactly the same fields, including in the
presence of vanishing weights. -/
theorem paired_frame (h : FreeReusable U K) (hk : k < K) (m : PosProfile C)
    (hD : 0 < D) (ha : Controlled U (project U m k) a F D) (hz : Controlled U (project U m k) z F D) :
    ∃ (L : ℕ) (B : Table L) (P Z : ι → Knobs L) (E : ℝ),
      Adapted U F a (project U m k) B P E ∧ Adapted U F z (project U m k) B Z E := by
  let b (i : ι × Bool) := if i.2 then z i.1 else a i.1
  obtain ⟨L, B, Q, E, ht⟩ := table_frame (a := b) h hk m (fun i => F i.1) hD
    (fun i => by
      unfold b
      split
      exacts [hz.respects _, ha.respects _])
    (fun i j r => by
      unfold b
      split
      exacts [hz.box _ _ _, ha.box _ _ _])
    (fun i j r => by
      unfold b
      split
      exacts [hz.price _ _ _, ha.price _ _ _])
  exact ⟨L, B, fun i => Q (i, false), fun i => Q (i, true), E,
    ⟨ht.pos, ht.comp, fun i => ht.base (i, false), fun i => ht.box (i, false),
      fun i => ht.active (i, false), fun i => ht.sum (i, false)⟩,
    ⟨ht.pos, ht.comp, fun i => ht.base (i, true), fun i => ht.box (i, true),
      fun i => ht.active (i, true), fun i => ht.sum (i, true)⟩⟩

end TensorEngine.DyckTracking.AllRoots
