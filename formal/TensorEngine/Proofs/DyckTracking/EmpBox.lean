/- The empirical cube records the scaled coefficients of the padded design
   in active-row coordinates. A discarded slot uses the fixed population relation. -/
import TensorEngine.Proofs.DyckTracking.EmpAffine

open MeasureTheory Finset Real Matrix
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {U : Usage C M 0} {n : PosProfile C} {B l : ℝ} {R : WithTop ℝ} {x : Sample U K R k}

def relation (U : Usage C M 0) (n : PosProfile C) (k : ℕ) (u : Row k) : ℝ :=
  ∑ j ∈ prev U n k, U.skeleton.coef (moving U n) k j * eg u j

def means (U : Usage C M 0) (n : PosProfile C) (B : ℝ) (k : ℕ) (z : Param (dim K)) (u : Row k) :=
  if hk : k < K then
    if pivot U n k = 0 then relation U n k u else affineMean U n B hk u (base _) z
  else 0

def scales (U : Usage C M 0) (n : PosProfile C) (l B : ℝ) (k : ℕ) (z : Param (dim K)) :=
  if hk : k < K then
    if pivot U n k = 0 then 0 else affJ (addr ⟨k,hk⟩ none) l B (base _) z
  else 0

lemma channels (h : FreeReusable U K) (hk : k < K) (n : PosProfile C) (hl : 0 < l) (hB : 0 < B) :
    Channel U (means (K := K) U n B k) (scales U n l B k) := by
  unfold means scales
  by_cases hp : pivot U n k = 0
  · simp only [dite_eq_left hk, ite_eq_left hp]
    refine Channel.dead (Finset.measurable_sum _ fun j _ =>
      measurable_const.mul (measurable_eg k j))
      (PolyBounded.sum _ fun j _ => (PolyBounded.const _).mul (polyBounded_eg j)) ?_
    intro u v huv
    exact sum_congr rfl fun j hj => by
      obtain ⟨hlt, he⟩ := mem_keep_lt hj
      rw [GenX.eg_fin _ hlt, GenX.eg_fin _ hlt, huv _ (outputClass_eq_of_same (P := U.skeleton) he)]
  · simp only [dite_eq_left hk, ite_eq_right hp]
    exact Channel.live (affine_nice h hk n B) (fun z _ => affine_reads U hk n B z)
      (Std.affine _ hl le_rfl (le_add_of_nonneg_right hB.le) le_rfl)

def sameCoeff (x : Sample U K R k) := cReg (inputCols x) (prev U x.i.val k) k

def crossCoeff (x : Sample U K R k) (j : ℕ) :=
  dReg (inputCols x) (colOf (rows x)) (prev U x.i.val k) (basisAt U x.i.val k) k j *
    √((Width x.i.val : ℝ) / width x.i (U.skeleton.outputClass k))

/-- Predictable coefficients and scales of a single fitted kernel. -/
structure Box (x : Sample U K R k) (l B : ℝ) : Prop where
  live : pivot U x.i.val k ≠ 0 → sigma x ∈ Set.Icc l B ∧
    (∀ j, |sameCoeff x j| ≤ B) ∧ (∀ j, |crossCoeff x j| ≤ B)
  dead : pivot U x.i.val k = 0 → sigma x = 0 ∧ center x = relation U x.i.val k

def encode (x : Sample U K R k) (l B : ℝ) (w : Slot K) :=
  if pivot U x.i.val k = 0 then 0 else
    match w with
    | none => (sigma x - l) / B
    | some (false, j) => (sameCoeff x j + B) / (2*B)
    | some (true, j) => (crossCoeff x j + B) / (2*B)

lemma Box.inside (hb : Box x l B) (hl : 0 < l) (hB : 0 < B) (w : Slot K) :
    encode x l B w ∈ Set.Icc (0:ℝ) 1 := by
  unfold encode
  split
  · exact ⟨le_rfl, zero_le_one⟩
  rename_i hp
  obtain ⟨hs, hc, hd⟩ := hb.live hp
  have he (v : ℝ) (hv : |v| ≤ B) : (v+B)/(2*B) ∈ Set.Icc (0:ℝ) 1 := by
    obtain ⟨hv₁, hv₂⟩ := abs_le.mp hv
    exact ⟨div_nonneg (by linarith) (by positivity), (div_le_one (by positivity)).mpr (by linarith)⟩
  rcases w with _ | ⟨b,j⟩
  · exact ⟨div_nonneg (sub_nonneg.mpr hs.1) hB.le, (div_le_one hB).mpr
      ((sub_le_self _ hl.le).trans hs.2)⟩
  cases b
  · exact he _ (hc j)
  · exact he _ (hd j)

lemma Box.realize (hb : Box x l B) (h : FreeReusable U K) (hk : k < K) (n : PosProfile C)
    (hB : 0 < B) (z : Param (dim K)) (hz : ∀ w, z (addr ⟨k,hk⟩ w) = encode x l B w) :
    means U n B k z = center x ∧ scales U n l B k z = sigma x := by
  obtain ⟨_, hs, hp, hc⟩ := rigid_step h hk n x.i.val
  unfold means scales
  by_cases h0 : pivot U n k = 0
  · obtain ⟨he, ht⟩ := hb.dead (hp.mp h0)
    simp only [dite_eq_left hk, ite_eq_left h0, he, ht, and_true]
    funext u
    simp only [relation, prev, hs, hc h0]
  have h1 := mt hp.mpr h0
  simp only [dite_eq_left hk, ite_eq_right h0, affJ_base, hz, encode, ite_eq_right h1]
  refine ⟨?_, ?_⟩
  swap
  · rw [mul_div_cancel₀ _ hB.ne']
    ring
  funext u
  simp only [center, affineMean, Pi.add_apply, Finset.sum_apply, affJ_base, prev, basisAt, hs]
  refine congrArg₂ (· + ·) (sum_congr rfl fun j hj => ?_) (sum_congr rfl fun j hj => ?_)
  · have hjK := (mem_retained_iff.mp hj).1.trans hk
    simp only [pick, dite_eq_left hjK, hz, encode, ite_eq_right h1,
      mul_div_cancel₀ _ (show (2:ℝ)*B ≠ 0 by positivity), sameCoeff]
    ring
  · have hjk := (mem_retained_iff.mp hj).1
    have hjK := hjk.trans hk
    have he : xg U k j u = feature U k j (thetaHat x) u := by
      rw [xg, feature, dite_eq_left hjk.le, dite_eq_left hjk, show thetaHat x = 0 from Subsingleton.elim _ _]
    simp only [pick, dite_eq_left hjK, hz, encode, ite_eq_right h1,
      mul_div_cancel₀ _ (show (2:ℝ)*B ≠ 0 by positivity), he, crossCoeff]
    ring

def Boxed (l B : ℝ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | _+1, y => Box y.prev l B ∧ Boxed l B y.prev

def record (l B : ℝ) : ∀ {k}, Sample U K R k → ℕ → Slot K → ℝ
  | 0, _, _, _ => 0
  | j+1, y, t, w => if t = j then encode y.prev l B w else record l B y.prev t w

def fitted (l B : ℝ) (x : Sample U K R k) : Param (dim K) :=
  fun i => let t := (Fintype.equivFin (Fin K × Slot K)).symm i
           record l B x t.1 t.2

lemma Boxed.param (hb : Boxed l B x) (hl : 0 < l) (hB : 0 < B) : inside (fitted l B x) := by
  have he (j w) : record l B x j w ∈ Set.Icc (0:ℝ) 1 := by
    induction k with
    | zero => exact ⟨le_rfl, zero_le_one⟩
    | succ k ih =>
      rw [record]
      split
      · exact hb.1.inside hl hB _
      · exact ih hb.2
  exact fun _ => he _ _

lemma Boxed.realize (hb : Boxed l B x) (h : FreeReusable U K) (hk : k ≤ K) (n : PosProfile C)
    (hB : 0 < B) : Realizes (means U n B) (scales U n l B) (fitted l B x) x := by
  suffices hh : ∀ z : Param (dim K), (∀ (j : Fin K), j.val < k → ∀ w,
      z (addr j w) = record l B x j w) → Realizes (means U n B) (scales U n l B) z x by
    exact hh _ (fun j _ w => by simp [fitted, addr])
  induction k with
  | zero => exact fun _ _ => trivial
  | succ k ih =>
    intro z hz
    obtain ⟨hc, hp⟩ := hb
    have he (w) : z (addr ⟨k,hk⟩ w) = encode x.prev l B w := by
      simpa only [record, ite_true] using hz ⟨k,hk⟩ (Nat.lt_succ_self k) w
    obtain ⟨hm, hs⟩ := hc.realize h hk n hB z he
    refine ⟨hm, hs, ih hp (Nat.le_of_succ_le hk) z (fun j hj w => ?_)⟩
    simpa only [record, ite_eq_right hj.ne] using hz j (Nat.lt_succ_of_lt hj) w

/-- All orders on the finite-width resampling law against the fully frozen
retained-row recursion. The terminal test may use every fitted parameter. -/
theorem fitted_tail (h : FreeReusable U K) (hk : k ≤ K) (hl : 0 < l) (hB : 0 < B)
    {F : Row k → Jet (dim K)} (hf : Nice F) {a : C}
    (hr : ∀ z, inside z → Reads U a (fun u => F u (base _) z)) :
    ∃ (A : ℝ) (q : ℕ), 0 ≤ A ∧ ∀ (i : Region U K R) (η : ℝ), 0 < η → ∀ (s : ℕ) (Mo : ℝ),
      seedLaw i k {e | let y : Sample U K R k := ⟨i,e⟩
        let f := fun u => F u (base _) (fitted l B y)
        Boxed l B y ∧ Safe a s q A Mo η y ∧
          k * (2 * (η * floorScale i a)) < |emp y a f - frozen y f|} ≤
        k * cost (dim K) s η Mo (least i) := by
  let m : PosProfile C := ⟨fun _ => 1, fun _ => one_pos⟩
  obtain ⟨A, q, hA, ht⟩ := channel_tail (R := R) h hk
    (fun j hj => channels h (hj.trans_le hk) m hl hB) hf hr
  refine ⟨A, q, hA, fun i η hη s Mo => (measure_mono ?_).trans (ht i η hη s Mo)⟩
  rintro e ⟨hb, hs, he⟩
  exact ⟨hs, _, hb.param hl hB, hb.realize h hk m hB, he⟩

end TensorEngine.DyckTracking.Empirical
