/- Polynomial-growth gates preserve rapid decay in the inverse formula for parameter jets,
   uniformly on bounded parameter sets. No gate is differentiated. -/
import Mathlib.Analysis.SpecialFunctions.JapaneseBracket
import TensorEngine.Proofs.DyckTracking.PathDecay
import TensorEngine.Proofs.DyckTracking.PathShear

open Finset MeasureTheory Real Filter Metric
open scoped ContDiff Topology

noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable

variable {K L M : ℕ} {C ι : Type} {U : Usage C M 0} {B : Table L} {d : Row K}
  {R : Row K →L[ℝ] Row K} {g : ℕ → Row K → ℝ} {Q : ι → Row K → ℝ}
  {ρ : ι → ℝ} {Z : ι → Row K} {P : ι → Knobs L}

def polynomial (R : Row K →L[ℝ] Row K) (g : ℕ → Row K → ℝ) :=
  ∀ j ≤ K, PolyBounded fun z => g j (R z)

private lemma ctl_gate (h1 : ∀ i, 1 ≤ ρ i) (hg : polynomial R g)
    (hz : Ctl ρ fun i => ‖Z i‖) {j : ℕ} (hj : j ≤ K) : Ctl ρ fun i => g j (R (Z i)) := by
  obtain ⟨A,p,ha⟩ := hg j hj
  exact ((Ctl.const _ A).mul h1 (((Ctl.const _ 1).add h1 hz).pow h1 p)).mono
    fun i => (ha _).trans (le_abs_self _)

private lemma ctl_coord (h1 : ∀ i, 1 ≤ ρ i) (hg : polynomial R g)
    (hz : Ctl ρ fun i => ‖Z i‖) {c : ℝ} (hp : ∀ i, ‖P i‖ ≤ c) (U : Usage C M 0)
    (B : Table L) (d : Row K) (j : Fin K) :
    Ctl ρ fun i => drift U B d R g (P i) (Z i) j := by
  have hc : Ctl ρ fun i => (P i).1 := (Ctl.const _ c).mono fun i =>
    (norm_fst_le (P i)).trans ((hp i).trans (le_abs_self _))
  have hl (l : Fin L) : Ctl ρ fun i => (P i).2 l := (Ctl.const _ c).mono fun i =>
    (norm_le_pi_norm (P i).2 l).trans ((norm_snd_le _).trans ((hp i).trans (le_abs_self _)))
  simp only [drift, shift, Pi.add_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, field]
  refine (hc.mul h1 (Ctl.const _ (d j))).add h1 (Ctl.sum h1 univ fun l _ =>
    (hl l).mul h1 (Ctl.sum h1 _ fun r hr => (Ctl.const _ (B l j r)).mul h1 ?_))
  exact ctl_gate h1 hg hz ((U.mem_partners.mp hr).1.trans j.isLt).le

/-- All earlier slots are polynomially bounded in the inverse-coordinate vector. -/
private lemma ctl_row (hc : Compatible U B d R g) (hr : Reads U g) (hg : polynomial R g)
    {c : ℝ} (hp : ∀ i, ‖P i‖ ≤ c) (Z : ι → Row K) :
    Ctl (fun i => 1 + ‖Z i - drift U B d R g (P i) (Z i)‖) fun i => ‖Z i‖ := by
  let f (i) := drift U B d R g (P i)
  let Y i := Z i - f i (Z i)
  let s i := 1 + ‖Y i‖
  have h1 (i) : 1 ≤ s i := one_le_one_add_norm _
  have hx : Ctl s fun i => ‖Y i‖ :=
    (Ctl.size s (fun i => zero_le_one.trans (h1 i))).mono fun i => by
      rw [abs_norm]
      exact (le_add_of_nonneg_left zero_le_one).trans (le_abs_self _)
  have he (n) : Ctl s fun i => ‖forward (f i) (Y i) n‖ := by
    induction n with
    | zero => exact hx
    | succ n ih =>
      have hF : Ctl s fun i => ‖f i (forward (f i) (Y i) n)‖ := by
        refine ctl_norm_pi h1 fun j => ?_
        exact (ctl_coord h1 hg ih hp U B d j).mono fun i => by rw [abs_norm, Real.norm_eq_abs]
      refine (hx.add h1 hF).mono fun i => ?_
      rw [abs_norm, forward]
      exact (norm_add_le _ _).trans (le_abs_self _)
  refine (he K).mono fun i => ?_
  rw [show forward (f i) (Y i) K = Z i from (strict_drift hc hr (P i)).forward_sub _]

/-- At fixed z, varying a link translates only the density. -/
def arg (U : Usage C M 0) (B : Table L) (d : Row K) (R : Row K →L[ℝ] Row K)
    (g : ℕ → Row K → ℝ) (z : Row K) (p : Knobs L) := z - drift U B d R g p z

lemma smooth_arg (U : Usage C M 0) (B : Table L) (d : Row K) (R : Row K →L[ℝ] Row K)
    (g : ℕ → Row K → ℝ) (z : Row K) : ContDiff ℝ ∞ (arg U B d R g z) := by
  unfold arg drift shift
  fun_prop

private lemma D_arg {q : Row K → ℝ} (hq : ContDiff ℝ ∞ q)
    (U : Usage C M 0) (B : Table L) (d : Row K) (R : Row K →L[ℝ] Row K)
    (g : ℕ → Row K → ℝ) (z : Row K) (v : Knobs L) :
    D v (q ∘ arg U B d R g z) = fun p => ∑ j : Fin K,
      D (Pi.single j 1) q (arg U B d R g z p) * (-drift U B d R g v z j) := by
  funext p
  have he (r : ℝ) : arg U B d R g z (p + r • v) =
      arg U B d R g z p + r • (-drift U B d R g v z) := by
    simp only [arg, drift, shift, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, Pi.add_apply,
      Pi.smul_apply, smul_eq_mul, add_smul, mul_smul, sum_add_distrib, smul_neg, smul_add, Finset.smul_sum]
    abel
  have hh : D v (q ∘ arg U B d R g z) p = D (-drift U B d R g v z) q (arg U B d R g z p) := by
    simp only [D, lineDeriv, Function.comp_apply, he]
  rw [hh, D_eq hq, congrFun (Training.dual_eq_sum _) _]
  exact sum_congr rfl fun j _ => by
    rw [D_eq hq]
    rfl

private lemma absorb (hq : Rapid Q) (hc : Compatible U B d R g) (hr : Reads U g) (hg : polynomial R g)
    {c : ℝ} (hp : ∀ i, ‖P i‖ ≤ c) (Z : ι → Row K) (vs : List (Knobs L)) {a : ι → ℝ}
    (ha : Ctl (fun i => 1 + ‖arg U B d R g (Z i) (P i)‖) a) :
    Ctl (fun _ => 1) fun i => mixed vs (Q i ∘ arg U B d R g (Z i)) (P i) * a i := by
  induction vs generalizing Q a with
  | nil =>
    obtain ⟨A,n,hA,ha⟩ := ha
    obtain ⟨T,hT,ht⟩ := hq.bound [] n
    refine ⟨T*A,0,by positivity,fun i => ?_⟩
    rw [pow_zero,mul_one,abs_mul]
    refine (mul_le_mul_of_nonneg_left (ha i) (abs_nonneg _)).trans ?_
    rw [mul_left_comm, mul_comm T]
    exact mul_le_mul_of_nonneg_left (ht i _) hA
  | cons v vs ih =>
    let s (i) := 1 + ‖arg U B d R g (Z i) (P i)‖
    have h1 i : 1 ≤ s i := one_le_one_add_norm _
    have hz : Ctl s fun i => ‖Z i‖ := ctl_row hc hr hg hp Z
    let H (j : Fin K) (i : ι) := D (Pi.single j 1) (Q i) ∘ arg U B d R g (Z i)
    have hH (j i) : ContDiff ℝ ∞ (H j i) :=
      ((hq.deriv (Pi.single j 1)).smooth i).comp (smooth_arg _ _ _ _ _ _)
    have hterm (j : Fin K) : Ctl (fun _ => 1) fun i =>
        mixed vs (H j i) (P i) * ((-drift U B d R g v (Z i) j) * a i) := by
      have hv : Ctl s fun i => -drift U B d R g v (Z i) j :=
        (ctl_coord h1 hg hz (P := fun _ => v) (c := ‖v‖) (fun _ => le_rfl) U B d j).mono fun i => by rw [abs_neg]
      exact ih (hq.deriv _) (hv.mul h1 ha)
    refine (Ctl.sum (ρ := fun _ : ι => 1) (fun _ => le_rfl) univ fun j _ => hterm j).mono fun i => ?_
    rw [mixed, D_arg (hq.smooth i)]
    have he (j : Fin K) : ContDiff ℝ ∞ (fun p => H j i p * (-drift U B d R g v (Z i) j)) :=
      (hH j i).mul contDiff_const
    change |mixed vs (fun p => ∑ j, H j i p * (-drift U B d R g v (Z i) j)) (P i) * a i| ≤ _
    rw [mixed_sum (fun j _ => he j), sum_mul]
    exact le_of_eq (congrArg abs (sum_congr rfl fun j _ => by
      rw [mixed_mul_const (hH j i), mul_assoc]))

/-- An integrable tail envelope of any requested polynomial order, uniform in the source density
family and the parameters on a ball. -/
theorem tail (hq : Rapid Q) (hc : Compatible U B d R g) (hr : Reads U g) (hg : polynomial R g)
    (c : ℝ) (vs : List (Knobs L)) (n : ℕ) :
    ∃ T : ℝ, 0 ≤ T ∧ ∀ i p z, ‖p‖ ≤ c →
      |mixed vs (Q i ∘ arg U B d R g z) p * g K (R z)| * (1 + ‖z‖) ^ n ≤ T := by
  let I := ι × (↥(closedBall (0 : Knobs L) c) × Row K)
  let Z : I → Row K := fun i => i.2.2
  let P : I → Knobs L := fun i => i.2.1.val
  let s (i) := 1 + ‖arg U B d R g (Z i) (P i)‖
  have h1 i : 1 ≤ s i := one_le_one_add_norm _
  have hp (i) : ‖P i‖ ≤ c := by simpa only [P, mem_closedBall, dist_zero_right] using i.2.1.property
  have hz : Ctl s fun i => ‖Z i‖ := ctl_row hc hr hg hp Z
  have hq' : Rapid (fun i : I => Q i.1) :=
    ⟨fun i => hq.smooth _, fun v m => (hq.bound v m).imp fun _ h => ⟨h.1,fun i => h.2 i.1⟩⟩
  have ha := (ctl_gate h1 hg hz le_rfl).mul h1 (((Ctl.const _ 1).add h1 hz).pow h1 n)
  obtain ⟨T,e,hT,ht⟩ := absorb hq' hc hr hg hp Z vs ha
  refine ⟨T,hT,fun i p z h => ?_⟩
  have := ht (i,⟨p,by simpa using h⟩,z)
  simpa only [P,Z,one_pow,mul_one,← mul_assoc, abs_mul, abs_of_nonneg
    (by positivity : 0 ≤ (1 + ‖z‖) ^ n)] using this

end TensorEngine.DyckTracking.PathJet
