/- Relative continuity about the moving population law, uniformly over actual
   profiles and all compatible changes on one finite Dyck region. -/
import TensorEngine.Proofs.DyckTracking.Relative
import TensorEngine.Proofs.DyckTracking.PopRegion
import TensorEngine.Proofs.DyckTracking.FitRecord

open MeasureTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C ι : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {U : Usage C M 0} {n : PosProfile C} {R A D : ℝ}

lemma Envelope.reindex {κ : Type} {W : ι → Row k ≃L[ℝ] Row k} (hw : Envelope W A)
    (f : κ → ι) (hD : A ≤ D) : Envelope (fun i => W (f i)) D := by
  refine ⟨hw.pos.trans_le hD, fun _ _ => (hw.upper _ _).trans ?_, fun _ _ => (hw.inv _ _).trans ?_,
    fun i => ⟨(inv_anti₀ hw.pos hD).trans (hw.scale _).1, (hw.scale _).2.trans hD⟩⟩
  · exact mul_le_mul_of_nonneg_right hD (norm_nonneg _)
  · exact mul_le_mul_of_nonneg_right hD (norm_nonneg _)

def tolerance (U : Usage C M 0) (n : PosProfile C) (k t : ℕ) :=
  incoming U n k t + k * profFloor n (U.skeleton.inputClass k)

def linkBudget (U : Usage C M 0) (n : PosProfile C) (k r : ℕ) :=
  U.refocusSum n k r + profFloor n (U.skeleton.outputClass k)

lemma tolerance_nn (U : Usage C M 0) (n : PosProfile C) (k j : ℕ) : 0 ≤ tolerance U n k j :=
  add_nonneg (incoming_nonneg _ _) (mul_nonneg (Nat.cast_nonneg _) (profFloor_pos _ _).le)

lemma linkBudget_nn (U : Usage C M 0) (n : PosProfile C) (k r : ℕ) : 0 ≤ linkBudget U n k r :=
  add_nonneg (refocus_nonneg _ _ _ _) (profFloor_pos _ _).le

/-- Closing the return transports the input floor to the output floor. -/
lemma close_tolerance (n : PosProfile C) {r : ℕ} (hr : r ∈ U.partners k) :
    U.edgeRatio k n * tolerance U n k r ≤ (1+k) * linkBudget U n k r := by
  unfold tolerance linkBudget
  rw [mul_add, mul_left_comm (U.edgeRatio _ _) (k:ℝ), edgeRatio_mul_profFloor]
  rw [show U.edgeRatio k n * incoming U n k r = U.refocusSum n k r from
    refocusing_path_sum U (U.mem_partners.mp hr) n]
  nlinarith [mul_nonneg (Nat.cast_nonneg k) (refocus_nonneg U n k r),
    profFloor_pos n (U.skeleton.outputClass k)]

/-- A trial frozen law. The increment z is divided by the perturbation scale δ;
it is an arbitrary compatible table, not a normal-equation solution. -/
structure Trial (U : Usage C M 0) (K k : ℕ) (R A : ℝ)
    (W : PosProfile C → Row k ≃L[ℝ] Row k) where
  i : Region U K R
  V : Row k ≃L[ℝ] Row k
  z : Entries k
  δ : ℝ
  scale : δ ∈ Set.Ioc (0:ℝ) 1
  env : Envelope (fun _ : Unit => V) A
  cov : ∀ v x, |covForm V v x - covForm (W i.val) v x| ≤ δ * ‖v‖ * ‖x‖
  respects : Respects U (project U i.val k) z
  price : ∀ j r, |entry z j r| ≤ A * linkBudget U i.val j r

variable {W : PosProfile C → Row k ≃L[ℝ] Row k}

abbrev Trial.profile (t : Trial U K k R A W) := t.i.val

private lemma budget_le_mass {j r : ℕ} (hj : j < K) :
    linkBudget U n j r ≤ refocusMass U K n + 1 := by
  refine add_le_add ?_ (profFloor_le_one _ _)
  by_cases hr : r < j
  · exact refocusSum_le_mass hj hr
  have he : U.refocusSum n j r = 0 := sum_eq_zero fun T _ => (hr T.root.1).elim
  rw [he]
  exact zero_le_one.trans one_le_refocusMass

lemma trials_controlled (h : FreeReusable U K) (hk : k < K) (m : PosProfile C)
    (hA : 0 < A) {a : Region U K R → Entries k}
    (ha : Ready U (fun i : Region U K R => i.val) a D) (W : PosProfile C → Row k ≃L[ℝ] Row k) :
    ∃ B : ℝ, 0 < B ∧
      Controlled U (project U m k) (fun t : Trial U K k R A W => a t.i) (fun t => linkBudget U t.profile) B ∧
      Controlled U (project U m k) (fun t : Trial U K k R A W => t.z) (fun t => linkBudget U t.profile) B := by
  let Λ := 1 + ∑ j ∈ range K, ∑ r ∈ range j, Fintype.card (Refocusing U j r) * max R 0
  let B := max D (max A (A*(Λ+1)))
  have hD : D ≤ B := le_max_left _ _
  have hab : A ≤ B := (le_max_left _ _).trans (le_max_right _ _)
  have hB := hA.trans_le hab
  refine ⟨B, hB, ⟨fun t => (ha.fits t.i).respects h hk m,
    fun t j r => (ha.box t.i j r).trans hD, fun t j r => ?_⟩, ⟨fun t => ?_, fun t j r => ?_, fun t j r => ?_⟩⟩
  · exact (ha.price t.i j r).trans (mul_le_mul hD (le_add_of_nonneg_right (profFloor_pos _ _).le)
      (refocus_nonneg _ _ _ _) hB.le)
  · rw [project_fixed h hk.le m t.profile]
    exact t.respects
  · by_cases hj : j < k
    · have hle : refocusMass U K t.profile ≤ Λ := refocusMass_region t.i le_rfl
      exact (t.price j r).trans ((mul_le_mul_of_nonneg_left
        ((budget_le_mass (U := U) (n := t.profile) (r := r) (hj.trans hk)).trans (add_le_add hle le_rfl)) hA.le).trans
          ((le_max_right _ _).trans (le_max_right _ _)))
    simp only [entry, dite_eq_right hj, abs_zero]
    exact hB.le
  · exact (t.price j r).trans (mul_le_mul_of_nonneg_right hab (linkBudget_nn _ _ _ _))

/-- Frozen score minus the score of the actual moving law, not of another
supplied recursion. The coordinates of the latter are the original innovations. -/
def Trial.gap (t : Trial U K k R A W) (a : Entries k) (d : Row k) : ℝ :=
  responseAt U (project U t.profile k) t.V (a + t.δ • t.z) d -
    ∫ x, xAt U t.profile k k x * ((W t.profile).symm d ⬝ᵥ x) ∂stdPi k

variable (h : FreeReusable U K) (hk : k < K)
include h hk

private lemma region_levels (R : ℝ) :
    Levels U (fun i : Region U K R => i.val) k ∧
    ∃ (a : Region U K R → Entries k) (D : ℝ), Ready U (fun i => i.val) a D := by
  have hm := fun i : Region U K R => refocusMass_region i le_rfl
  have hl := le_add_of_nonneg_right (a := (1:ℝ)) (sum_nonneg fun j (_ : j ∈ range K) =>
    sum_nonneg fun r (_ : r ∈ range j) =>
      mul_nonneg (Nat.cast_nonneg (Fintype.card (Refocusing U j r))) (le_max_right R 0))
  obtain ⟨hs, ht⟩ := controlled_population (N := fun i : Region U K R => i.val) h hl hm hk.le
  exact ⟨hs, prepare hk.le hl hm ht⟩

/-- Relative continuity of the source response at the moving population law.
One population solution works for all box radii and perturbations, and one
representative of the change works for all directions on the support. -/
theorem reuse_relative_region (R : ℝ) :
    ∃ (a : Region U K R → Entries k) (D : ℝ), Ready U (fun i => i.val) a D ∧
      ∀ A : ℝ, 0 < A → ∃ c : ℝ, 0 ≤ c ∧
      ∀ t : Trial U K k R A (liftEquiv h hk.le), ∃ b : Row k,
        (∀ j, |b j| ≤ c * t.δ * tolerance U t.profile k j) ∧
        (∀ j : Fin k, j.val ∈ U.partners k →
          U.edgeRatio k t.profile * |b j| ≤ c * t.δ * (1+k) * linkBudget U t.profile k j) ∧
        ∀ d, project U t.profile k d = d → t.gap (a t.i) d = b ⬝ᵥ d := by
  obtain ⟨hs, a, D, ha⟩ := region_levels h hk R
  refine ⟨a, D, ha, fun A hA => ?_⟩
  let I := Trial U K k R A (liftEquiv h hk.le)
  let N := fun t : I => t.profile
  let m : PosProfile C := ⟨fun _ => 1, fun _ => one_pos⟩
  obtain ⟨B, hB, hbase, hinc⟩ := trials_controlled h hk m hA ha (liftEquiv h hk.le)
  obtain ⟨E, hw⟩ := hs.envelope h hk.le
  have hv : Envelope (fun t : I => t.V) A :=
    ⟨hA, fun t => t.env.upper (), fun t => t.env.inv (), fun t => t.env.scale ()⟩
  have hc : CovClose (fun t : I => liftEquiv h hk.le t.profile) (fun t => t.V) (fun t => t.δ) :=
    fun t => t.cov
  obtain ⟨c, h0, hb⟩ := relative_coefficients (N := N) (fl := fun t => profFloor (N t)) h hk
    (fun t j => (profFloor_pos _ _).le) (fun t => t.scale) hc
    (hw.reindex (fun t : I => t.i) (le_max_left E A))
    (hv.reindex id (le_max_right E A)) hB hbase hinc
  refine ⟨c, h0, fun t => ?_⟩
  obtain ⟨b, hle, he⟩ := hb t
  refine ⟨b, hle, fun j hj => ?_, fun d hd => ?_⟩
  · have hh := close_tolerance t.profile hj
    refine (mul_le_mul_of_nonneg_left (hle j) (U.edgeRatio_pos k _).le).trans ?_
    rw [mul_left_comm, mul_assoc (c*t.δ)]
    exact mul_le_mul_of_nonneg_left hh (mul_nonneg h0 t.scale.1.le)
  · have eq := project_fixed h hk.le m t.profile
    rw [eq] at he
    refine Eq.trans ?_ (he d hd)
    unfold Trial.gap responseAt
    refine congrArg (_ - ·) (integral_congr_ae ?_)
    filter_upwards [(ha.fits t.i).predict h hk t.profile] with ξ hξ
    exact congrArg (· * _) hξ.symm

end TensorEngine.DyckTracking.AllRoots
