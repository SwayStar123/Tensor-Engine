/- A strictly causal translation preserves volume. Adding dummy coordinates at zero pivots
   puts even a singular support in this setting. -/
import TensorEngine.Proofs.DyckTracking.ActLeb
import TensorEngine.Proofs.DyckTracking.PathJet

open Finset MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable

variable {K L M : ℕ} {C : Type} {U : Usage C M 0} {B : Table L} {d : Row K}
  {R : Row K →L[ℝ] Row K} {g : ℕ → Row K → ℝ}

def StrictPast (f : Row K → Row K) : Prop :=
  ∀ (i : Fin K) (z z' : Row K), (∀ j < i, z j = z' j) → f z i = f z' i

private lemma vol_append (k : ℕ) :
    (volume : Measure (Row (k+1))) =
      ((volume : Measure (Row k)).prod volume).map (fun p : Row k × ℝ => append p.1 p.2) := by
  simpa only [actLeb_univ_eq, actCoord, mem_univ, ite_true] using
    (actLeb_snoc (k := k) (A := univ) (A' := univ) (fun _ => by simp))

/-- The inverse-coordinate formula uses no differentiability of a gate. -/
lemma StrictPast.preserve {f : Row K → Row K} (hp : StrictPast f) (hm : Measurable f) :
    MeasurePreserving (fun z => z - f z) volume volume := by
  induction K with
  | zero =>
    rw [show (fun z => z - f z) = id from funext fun _ => Subsingleton.elim _ _]
    exact MeasurePreserving.id _
  | succ k ih =>
    let u : Row k → Row (k+1) := fun z => append z 0
    let a : Row k → Row k := fun z => Fin.init (f (u z))
    let b : Row k → ℝ := fun z => f (u z) (Fin.last k)
    have hu : Measurable u := (measurable_snoc k).comp (measurable_id.prodMk measurable_const)
    have hb : Measurable b := (measurable_pi_apply _).comp (hm.comp hu)
    have ha : StrictPast a := by
      intro i z z' hz
      refine hp i.castSucc (u z) (u z') ?_
      intro j
      refine Fin.lastCases ?_ (fun t => ?_) j
      · exact fun h => absurd h (not_lt.mpr (Fin.castSucc_lt_last _).le)
      · intro ht
        simpa [u, append] using hz t (Fin.castSucc_lt_castSucc_iff.mp ht)
    have hmp := ih ha ((measurable_init k).comp (hm.comp hu))
    have hg := hmp.skew_product (μc := (volume : Measure ℝ)) (μd := volume)
      (g := fun z y => y - b z) (measurable_snd.sub (hb.comp measurable_fst))
      (ae_of_all _ fun z => by simp only [sub_eq_add_neg, map_add_right_eq_self])
    have he (z : Row k) (y : ℝ) : f (append z y) = f (u z) := by
      funext i
      refine hp _ _ _ fun j hj => ?_
      revert hj
      refine Fin.lastCases ?_ (fun t => ?_) j
      · intro hj
        exact absurd hj (not_lt.mpr (Fin.le_last _))
      · simp [append, u]
    have eq : (fun p : Row k × ℝ => append p.1 p.2 - f (append p.1 p.2)) =
        fun p : Row k × ℝ => append (p.1 - a p.1) (p.2 - b p.1) := by
      funext p i
      rw [he]
      refine Fin.lastCases ?_ (fun j => ?_) i <;> simp [append, a, b, Fin.init]
    refine ⟨measurable_id.sub hm, ?_⟩
    have h₁ : Measurable (fun z => z - f z) := measurable_id.sub hm
    have h₂ : Measurable (fun p : Row k × ℝ => append p.1 p.2) := measurable_snoc k
    rw [vol_append, Measure.map_map h₁ h₂]
    exact (congrArg (Measure.map · _) eq).trans
      ((Measure.map_map h₂ hg.measurable).symm.trans (congrArg _ hg.map_eq))

/-- K substitutions suffice for the forward recursion of a K-step prefix. -/
def forward (f : Row K → Row K) (x : Row K) : ℕ → Row K
  | 0 => x
  | j+1 => x + f (forward f x j)

lemma StrictPast.forward_sub {f : Row K → Row K} (hp : StrictPast f) (z : Row K) :
    forward f (z - f z) K = z := by
  have he (n : ℕ) : ∀ i : Fin K, i.val < n → forward f (z - f z) n i = z i := by
    induction n with
    | zero => exact fun _ h => absurd h (Nat.not_lt_zero _)
    | succ n ih =>
      intro i hi
      rw [forward, Pi.add_apply, Pi.sub_apply, hp i _ z (fun j hj => ih j
        ((Fin.lt_def.mp hj).trans_le (Nat.le_of_lt_succ hi))), sub_add_cancel]
  exact funext fun i => he K i i.isLt

lemma StrictPast.fixed {f : Row K → Row K} (hp : StrictPast f) (x : Row K) :
    forward f x K = x + f (forward f x K) := by
  have he (n : ℕ) : ∀ i : Fin K, i.val < n → forward f x n i = (x + f (forward f x n)) i := by
    induction n with
    | zero => exact fun _ h => absurd h (Nat.not_lt_zero _)
    | succ n ih =>
      intro i hi
      rw [forward, Pi.add_apply, Pi.add_apply]
      exact congrArg _ (hp i _ _ fun j hj => ih j ((Fin.lt_def.mp hj).trans_le (Nat.le_of_lt_succ hi)))
  exact funext fun i => he K i i.isLt

/-- R reconstructs coordinates in time order and fixes the source and each labelled shift.
Only the values on the support of the hats are constrained. -/
structure Compatible (U : Usage C M 0) (B : Table L) (d : Row K) (R : Row K →L[ℝ] Row K)
    (g : ℕ → Row K → ℝ) : Prop where
  past : ∀ (i : Fin K) (z z' : Row K), (∀ j ≤ i, z j = z' j) → R z i = R z' i
  proj : ∀ x, R (R x) = R x
  src : R d = d
  links : ∀ l, ∀ᵐ z ∂volume, R (field U B g l (R z)) = field U B g l (R z)

def drift (U : Usage C M 0) (B : Table L) (d : Row K) (R : Row K →L[ℝ] Row K)
    (g : ℕ → Row K → ℝ) (p : Knobs L) (z : Row K) := shift U B d g p (R z)

lemma strict_drift (hc : Compatible U B d R g) (hr : Reads U g) (p : Knobs L) :
    StrictPast (drift U B d R g p) := by
  intro i x y hxy
  simp only [drift, shift, Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, field]
  congr 1
  refine sum_congr rfl fun l _ => congrArg _ (sum_congr rfl fun r hri => congrArg _ ?_)
  have hri' := (U.mem_partners.mp hri).1
  refine hr r (hri'.trans i.isLt).le _ _ fun j hj => hc.past j _ _ ?_
  exact fun t ht => hxy t (ht.trans_lt ((U.causal _ _ hj).1.trans hri'))

lemma smooth_drift (U : Usage C M 0) (B : Table L) (d : Row K) (R : Row K →L[ℝ] Row K)
    (hg : ∀ j ≤ K, ContDiff ℝ ∞ (g j)) : ContDiff ℝ ∞ (fun w : Knobs L × Row K =>
      drift U B d R g w.1 w.2) := by
  have hj (l : Fin L) : ContDiff ℝ ∞ (fun w : Knobs L × Row K => field U B g l (R w.2)) := by
    refine contDiff_pi.mpr fun i => ContDiff.sum fun r hr => contDiff_const.mul ?_
    exact (hg r ((U.mem_partners.mp hr).1.trans i.isLt).le).comp (R.contDiff.comp contDiff_snd)
  exact (contDiff_fst.fst.smul contDiff_const).add
    (ContDiff.sum fun l _ => ((contDiff_apply ℝ ℝ l).comp contDiff_fst.snd).smul (hj l))

lemma smooth_forward (U : Usage C M 0) (B : Table L) (d : Row K) (R : Row K →L[ℝ] Row K)
    (hg : ∀ j ≤ K, ContDiff ℝ ∞ (g j)) (n : ℕ) :
    ContDiff ℝ ∞ (fun w : Knobs L × Row K => forward (drift U B d R g w.1) w.2 n) := by
  induction n with
  | zero => exact contDiff_snd
  | succ n ih => exact contDiff_snd.add ((smooth_drift U B d R hg).comp (contDiff_fst.prodMk ih))

lemma smooth_fixed (hc : Compatible U B d R g) (hr : Reads U g)
    (hg : ∀ j ≤ K, ContDiff ℝ ∞ (g j)) (p : Knobs L) (x : Row K) :
    R (forward (drift U B d R g p) x K) = R x + shift U B d g p (R (forward (drift U B d R g p) x K)) := by
  have hf (l : Fin L) : Continuous (fun z => field U B g l (R z)) := by
    refine continuous_pi fun i => continuous_finsetSum _ fun r hr => continuous_const.mul ?_
    exact (hg r ((U.mem_partners.mp hr).1.trans i.isLt).le).continuous.comp R.continuous
  have he l := Measure.eq_of_ae_eq (f := fun z => R (field U B g l (R z)))
    (g := fun z => field U B g l (R z)) (hc.links l) (R.continuous.comp (hf l)) (hf l)
  have he' (l z) : R (field U B g l (R z)) = field U B g l (R z) := congrFun (he l) z
  refine (congrArg R ((strict_drift hc hr p).fixed x)).trans ?_
  simp only [drift, shift, map_add, map_smul, map_sum, hc.src, he']

end TensorEngine.DyckTracking.PathJet
