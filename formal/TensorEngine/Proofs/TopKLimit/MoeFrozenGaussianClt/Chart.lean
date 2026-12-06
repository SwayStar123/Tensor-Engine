import Mathlib.Analysis.Calculus.FDeriv.Measurable
import Mathlib.Analysis.Normed.Operator.Prod
import Mathlib.MeasureTheory.SpecificCodomains.Pi
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.CLT.EmpiricalDelta
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Core
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Probability


/-! The empirical chart of a clamped GenX tape, with exact elimination at discarded pivots. -/
open MeasureTheory ProbabilityTheory Filter Topology
noncomputable section

namespace TensorEngine.TopKLimit.FrozenClt
open Programs
open CLT.Empirical hiding Vec

namespace Clamp
variable (p : Tape)
abbrev input := p.clamp p.φ p.star
abbrev readout := p.clamp p.ψ p.star

def center (k : ℕ) : GenX.ParG k :=
  GenX.thetaStarG p.mat p.tr (fun _ => 1) (input p) (readout p) p.K k

def seedPrefix {d : ℕ} (k : ℕ) (z : Vec d) : Vec k := fun i => eg z i

def coeff (k n : ℕ) (E : Rows p.K n) : GenX.ParG k :=
  GenX.thetaHatG p.mat p.tr (fun _ => 1) (input p) (readout p) p.K k (fun i => seedPrefix k (E i))

/-- The population Cholesky pivot of the clamped program. -/
def pivot (u : ℕ) : ℝ :=
  cholRec (cls p.mat p.tr) (GenX.gramG p.mat p.tr (fun _ => 1) (input p) u (center p u)) u u

/-- Clamping makes each slot pseudo-Lipschitz in the row alone. -/
lemma jointPL (f : Slot) (hf : Regular f) : GenX.JointPL (p.clamp f p.star) := by
  unfold Tape.clamp
  exact GenX.jointPL_of_pl (P := fun _ => True) (g := fun a =>
    f a (fun i => if h : i.val < p.K then p.star ⟨i.val, h⟩ else 0))
    (fun a _ => hf.row_pl a _)

/-- A zero population pivot forces the executed residual to vanish on every draw. -/
lemma discarded_exact {u : ℕ} (hu : u < p.K) (h0 : pivot p u = 0)
    (n : ℕ) (W : p.Draw n) :
    GenX.empPivot p.mat p.tr (fun _ => 1) (input p) (readout p) n u W = 0 := by
  have hφ := jointPL p p.φ p.regφ
  have hψ := jointPL p p.ψ p.regψ
  have hMF : GenX.MomentFree (input p) := fun _ _ _ _ => rfl
  obtain ⟨β, hβ⟩ := GenX.exact_of_momentFree p.mat p.tr (fun _ => 1) hφ hψ
    (GenX.degMomentFree_of_momentFree p.mat p.tr (fun _ => 1) (input p) (readout p) hMF p.K) u hu h0
  exact GenX.empPivot_eq_zero_of_rel p.mat p.tr (fun _ => 1) (input p) (readout p) W β (hβ n W)

/-- The coefficient table slot containing stored readout moments. -/
private abbrev momentSlot : Fin 5 := 4

/-- Raw averages for a parameter row, including both transpose corrections. -/
inductive Probe (k : ℕ)
  | gram (a b : Fin (k+1))
  | noise (t : Fin k)
  | ansIn (t : Fin k)
  | ansDir (t u : Fin k)
  | moment
  deriving DecidableEq, Fintype

def probes (k : ℕ) (θ : GenX.ParG k) (z : Vec p.K) : Probe k → ℝ :=
  let v := seedPrefix k z
  let st := GenX.stG p.mat p.tr (fun _ => 1) (input p) k θ v
  let x := fun a => GenX.inpM (fun _ => 1) (input p) θ k a (fun j => st j 0)
  let a := GenX.aRow p.mat p.tr θ st (eg v)
  fun
  | .gram i j => x i * x j
  | .noise t => sg st 1 t * eg z k
  | .ansIn t => a t * x k
  | .ansDir t u => a t * sg st 1 u
  | .moment => readout p k (fun i => GenX.pg θ momentSlot i i) (fun i => st i 0)

open scoped NNReal

/-! Polynomial envelopes on balls for the joint parameter/innovation row calculus. -/
private structure Envelope where
  coefficient : ℝ≥0
  degree : ℕ

private def Envelope.eval (p : Envelope) (r : ℝ) : ℝ :=
  p.coefficient * (1 + r) ^ p.degree

private lemma Envelope.nonneg (p : Envelope) {r : ℝ} (hr : 0 ≤ r) : 0 ≤ p.eval r := by
  unfold Envelope.eval
  positivity

private def Envelope.const (a : ℝ≥0) : Envelope := ⟨a, 0⟩

private def Envelope.radius : Envelope := ⟨1, 1⟩

private def Envelope.plus (p q : Envelope) : Envelope :=
  ⟨p.coefficient + q.coefficient, p.degree + q.degree⟩

private def Envelope.times (p q : Envelope) : Envelope :=
  ⟨p.coefficient * q.coefficient, p.degree + q.degree⟩

private def Envelope.subst (p q : Envelope) : Envelope :=
  ⟨p.coefficient * (1 + q.coefficient) ^ p.degree, q.degree * p.degree⟩

private lemma Envelope.eval_const (a : ℝ≥0) (r : ℝ) : (Envelope.const a).eval r = a := by
  simp [Envelope.eval, Envelope.const]

private lemma Envelope.eval_radius (r : ℝ) : Envelope.radius.eval r = 1 + r := by
  simp [Envelope.eval, Envelope.radius]

private lemma Envelope.eval_times (p q : Envelope) (r : ℝ) :
    (p.times q).eval r = p.eval r * q.eval r := by
  simp only [Envelope.times, Envelope.eval, NNReal.coe_mul, pow_add]
  ring

private lemma Envelope.le_plus (p q : Envelope) {r : ℝ} (hr : 0 ≤ r) :
    p.eval r + q.eval r ≤ (p.plus q).eval r := by
  simp only [Envelope.plus, Envelope.eval, NNReal.coe_add, add_mul]
  have hbase : 1 ≤ 1 + r := by linarith
  exact add_le_add
    (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hbase (Nat.le_add_right ..)) p.coefficient.coe_nonneg)
    (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hbase (Nat.le_add_left ..)) q.coefficient.coe_nonneg)

private lemma Envelope.le_subst (p q : Envelope) {r : ℝ} (hr : 0 ≤ r) :
    p.eval (q.eval r) ≤ (p.subst q).eval r := by
  have hbase : 1 ≤ 1 + r := by linarith
  have hpow := one_le_pow₀ (n := q.degree) hbase
  simp only [Envelope.subst, Envelope.eval, NNReal.coe_mul, NNReal.coe_pow, NNReal.coe_add, NNReal.coe_one,
    pow_mul]
  rw [mul_assoc, ← mul_pow]
  apply mul_le_mul_of_nonneg_left _ p.coefficient.coe_nonneg
  apply pow_le_pow_left₀ (by positivity)
  rw [add_mul, one_mul]
  linarith

section RowCalculus
variable {E F G : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F] [NormedAddCommGroup G] [NormedSpace ℝ G]

/-- On each origin ball the derivative has a polynomial Lipschitz bound in its radius. -/
private def RowReg (f : E → F) : Prop :=
  ∃ D : E → E →L[ℝ] F, (∀ x, HasFDerivAt f (D x) x) ∧ ∃ P : Envelope,
    ∀ r x y, ‖x‖ ≤ r → ‖y‖ ≤ r → ‖D x - D y‖ ≤ P.eval r * ‖x - y‖

/-- Integrating on the ball bounds values and increments with the same envelope as the jets. -/
private lemma RowReg.estimates {f : E → F} (hf : RowReg f) :
    ∃ D : E → E →L[ℝ] F, (∀ x, HasFDerivAt f (D x) x) ∧ ∃ P : Envelope,
    ∀ r x y, ‖x‖ ≤ r → ‖y‖ ≤ r →
      ‖f x‖ ≤ P.eval r ∧ ‖D x‖ ≤ P.eval r ∧
      ‖f x - f y‖ ≤ P.eval r * ‖x - y‖ ∧ ‖D x - D y‖ ≤ P.eval r * ‖x - y‖ := by
  obtain ⟨D, hd, A, ha⟩ := hf
  let B := Envelope.plus (.const ‖D 0‖₊) (.times A .radius)
  let C := Envelope.plus (.const ‖f 0‖₊) (.times B .radius)
  refine ⟨D, hd, .plus (.plus A B) C, fun r x y hx hy => ?_⟩
  have hr := (norm_nonneg x).trans hx
  have hb (t : E) (ht : ‖t‖ ≤ r) : ‖D t‖ ≤ B.eval r := by
    have h := ha r t 0 ht (by simpa using hr)
    rw [sub_zero] at h
    calc
      ‖D t‖ ≤ ‖D t - D 0‖ + ‖D 0‖ := by simpa using norm_add_le (D t - D 0) (D 0)
      _ ≤ B.eval r := by
        apply le_trans _ (Envelope.le_plus _ _ hr)
        rw [Envelope.eval_const, Envelope.eval_times, Envelope.eval_radius, coe_nnnorm]
        linarith [mul_le_mul_of_nonneg_left (show ‖t‖ ≤ 1 + r by linarith) (A.nonneg hr)]
  have lip (u v : E) (hu : ‖u‖ ≤ r) (hv : ‖v‖ ≤ r) :
      ‖f u - f v‖ ≤ B.eval r * ‖u - v‖ := by
    apply (convex_closedBall (0 : E) r).norm_image_sub_le_of_norm_hasFDerivWithin_le
      (fun t _ => (hd t).hasFDerivWithinAt)
    · exact fun t ht => hb t (by simpa using ht)
    · simpa using hv
    · simpa using hu
  have hc : ‖f x‖ ≤ C.eval r := by
    have hl := lip x 0 hx (by simpa using hr)
    rw [sub_zero] at hl
    have hn : ‖f x‖ ≤ ‖f x - f 0‖ + ‖f 0‖ := by simpa using norm_add_le (f x - f 0) (f 0)
    apply le_trans _ (Envelope.le_plus _ _ hr)
    rw [Envelope.eval_const, Envelope.eval_times, Envelope.eval_radius, coe_nnnorm]
    linarith [mul_le_mul_of_nonneg_left (show ‖x‖ ≤ 1 + r by linarith) (B.nonneg hr)]
  have hab := Envelope.le_plus A B hr
  have habc := Envelope.le_plus (A.plus B) C hr
  let P := Envelope.plus (.plus A B) C
  have hA : A.eval r ≤ P.eval r := by
    dsimp [P]
    linarith [B.nonneg hr, C.nonneg hr]
  have hB : B.eval r ≤ P.eval r := by
    dsimp [P]
    linarith [A.nonneg hr, C.nonneg hr]
  have hC : C.eval r ≤ P.eval r := by
    dsimp [P]
    linarith [(A.plus B).nonneg hr]
  exact ⟨hc.trans hC, (hb x hx).trans hB,
    (lip x y hx hy).trans (mul_le_mul_of_nonneg_right hB (norm_nonneg _)),
    (ha r x y hx hy).trans (mul_le_mul_of_nonneg_right hA (norm_nonneg _))⟩

private lemma RowReg.comp {f : E → F} {g : F → G} (hg : RowReg g) (hf : RowReg f) :
    RowReg (fun x => g (f x)) := by
  obtain ⟨D, hd, P, hp⟩ := hf.estimates
  obtain ⟨L, hl, Q, hq⟩ := hg.estimates
  let A := Q.subst P
  refine ⟨fun x => (L (f x)).comp (D x), fun x => (hl _).comp x (hd x),
    .plus (.times (.times A P) P) (.times A P), fun r x y hx hy => ?_⟩
  obtain ⟨hfx, hdx, hxy, hdxy⟩ := hp r x y hx hy
  obtain ⟨hfy, _, _, _⟩ := hp r y x hy hx
  obtain ⟨_, _, _, hlxy⟩ := hq _ _ _ hfx hfy
  have hly := (hq _ _ _ hfy hfx).2.1
  let R := P.eval r
  let S := Q.eval R
  have hrad : 0 ≤ r := (norm_nonneg _).trans hx
  have hr : 0 ≤ R := (norm_nonneg _).trans hfx
  have hs : 0 ≤ S := Q.nonneg hr
  have h1 : ‖L (f x) - L (f y)‖ ≤ S * (R * ‖x - y‖) :=
    hlxy.trans (mul_le_mul_of_nonneg_left hxy hs)
  rw [show (L (f x)).comp (D x) - (L (f y)).comp (D y) =
      (L (f x) - L (f y)).comp (D x) + (L (f y)).comp (D x - D y) by
        rw [ContinuousLinearMap.sub_comp, ContinuousLinearMap.comp_sub]
        abel]
  calc
    _ ≤ _ := norm_add_le _ _
    _ ≤ (S * (R * ‖x - y‖)) * R + S * (R * ‖x - y‖) :=
      add_le_add ((ContinuousLinearMap.opNorm_comp_le ..).trans
        (mul_le_mul h1 hdx (norm_nonneg _) (by positivity)))
        ((ContinuousLinearMap.opNorm_comp_le ..).trans
          (mul_le_mul hly hdxy (norm_nonneg _) hs))
    _ = ((S * R * R) + S * R) * ‖x - y‖ := by ring
    _ ≤ _ := by
      apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
      have hsA : S ≤ A.eval r := Q.le_subst P hrad
      refine (add_le_add ?_ ?_).trans (Envelope.le_plus _ _ hrad)
      · rw [Envelope.eval_times, Envelope.eval_times]
        gcongr
      · rw [Envelope.eval_times]
        gcongr

private lemma reg_linear (L : E →L[ℝ] F) : RowReg L :=
  ⟨fun _ => L, fun _ => L.hasFDerivAt, .const 0, by simp [Envelope.eval_const]⟩

private lemma reg_const (b : F) : RowReg (fun _ : E => b) :=
  ⟨fun _ => 0, fun _ => hasFDerivAt_const _ _, .const 0, by simp [Envelope.eval_const]⟩

private lemma reg_pair {f : E → F} {g : E → G} (hf : RowReg f) (hg : RowReg g) :
    RowReg (fun x => (f x, g x)) := by
  obtain ⟨D, hd, P, hp⟩ := hf
  obtain ⟨L, hl, Q, hq⟩ := hg
  refine ⟨fun x => (D x).prod (L x), fun x => (hd x).prodMk (hl x), .plus P Q,
    fun r x y hx hy => ?_⟩
  rw [show (D x).prod (L x) - (D y).prod (L y) = (D x - D y).prod (L x - L y) from rfl,
    ContinuousLinearMap.opNorm_prod, Prod.norm_def, max_le_iff]
  have hr := (norm_nonneg x).trans hx
  have h := mul_le_mul_of_nonneg_right (Envelope.le_plus P Q hr) (norm_nonneg (x - y))
  rw [add_mul] at h
  exact ⟨(hp r x y hx hy).trans
      ((le_add_of_nonneg_right (mul_nonneg (Q.nonneg hr) (norm_nonneg _))).trans h),
    (hq r x y hx hy).trans
      ((le_add_of_nonneg_left (mul_nonneg (P.nonneg hr) (norm_nonneg _))).trans h)⟩

private lemma reg_add {f g : E → ℝ} (hf : RowReg f) (hg : RowReg g) :
    RowReg (fun x => f x + g x) :=
  (reg_linear (ContinuousLinearMap.fst ℝ ℝ ℝ + ContinuousLinearMap.snd ℝ ℝ ℝ)).comp (reg_pair hf hg)

private lemma reg_sub {f g : E → ℝ} (hf : RowReg f) (hg : RowReg g) :
    RowReg (fun x => f x - g x) :=
  (reg_linear (ContinuousLinearMap.fst ℝ ℝ ℝ - ContinuousLinearMap.snd ℝ ℝ ℝ)).comp (reg_pair hf hg)

private lemma reg_mul {f g : E → ℝ} (hf : RowReg f) (hg : RowReg g) :
    RowReg (fun x => f x * g x) := by
  let b : IsBoundedBilinearMap ℝ (fun x : ℝ × ℝ => x.1 * x.2) := isBoundedBilinearMap_mul
  let L := b.toContinuousLinearMap.deriv₂
  have hb : RowReg (fun u : ℝ × ℝ => u.1 * u.2) := by
    refine ⟨L, b.hasFDerivAt, .const ‖L‖₊, fun r x y _ _ => ?_⟩
    rw [← map_sub, Envelope.eval_const]
    exact L.le_opNorm _
  exact hb.comp (reg_pair hf hg)

private lemma reg_sum {ι : Type} (s : Finset ι) (f : ι → E → ℝ) (hf : ∀ i, RowReg (f i)) :
    RowReg (fun x => ∑ i ∈ s, f i x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (reg_const (E := E) (0 : ℝ))
  | insert i s hi ih => simpa [Finset.sum_insert hi] using (reg_add (hf i) ih)

private lemma Envelope.common {ι : Type} (s : Finset ι) (P : ι → Envelope) :
    ∃ Q : Envelope, ∀ i ∈ s, ∀ r, 0 ≤ r → (P i).eval r ≤ Q.eval r := by
  classical
  induction s using Finset.induction_on with
  | empty => exact ⟨.radius, by simp⟩
  | insert i s hi ih =>
    obtain ⟨Q, hQ⟩ := ih
    refine ⟨.plus (P i) Q, fun j hj r hr => ?_⟩
    rcases Finset.mem_insert.mp hj with rfl | hj
    · exact (le_add_of_nonneg_right (Q.nonneg hr)).trans (Envelope.le_plus _ _ hr)
    · exact (hQ j hj r hr).trans
        ((le_add_of_nonneg_left ((P i).nonneg hr)).trans (Envelope.le_plus _ _ hr))

private lemma reg_pi {ι : Type} [Fintype ι] {f : ι → E → F} (hf : ∀ i, RowReg (f i)) :
    RowReg (fun x i => f i x) := by
  classical
  choose D hd P hp using hf
  obtain ⟨Q, hQ⟩ := Envelope.common Finset.univ P
  refine ⟨fun x => ContinuousLinearMap.pi (fun i => D i x), fun x =>
    hasFDerivAt_pi.mpr (fun i => hd i x), Q, fun r x y hx hy => ?_⟩
  have hr := (norm_nonneg x).trans hx
  change ‖ContinuousLinearMap.pi (fun i => D i x - D i y)‖ ≤ _
  apply ContinuousLinearMap.norm_pi_le_of_le _ (mul_nonneg (Q.nonneg hr) (norm_nonneg _))
  exact fun i => (hp i r x y hx hy).trans
    (mul_le_mul_of_nonneg_right (hQ i (Finset.mem_univ _) r hr) (norm_nonneg _))

private lemma reg_slot {f : Slot} (hf : Regular f) (k : ℕ) (s : Vec k) :
    RowReg (f k s) := by
  obtain ⟨δ, hδ, C, n, h⟩ := hf k s
  let I := (0 : Vec k →L[ℝ] Vec k).prod (ContinuousLinearMap.id ℝ _)
  let D := fderiv ℝ (Function.uncurry (f k))
  have hs : ‖s - s‖ < δ := by simpa using hδ
  refine ⟨fun x => (D (s, x)).comp I, fun x => ?_,
    ⟨‖C‖₊ * 2 ^ n * ‖I‖₊, n⟩, fun r x y hx hy => ?_⟩
  · exact ((h (s, x) (s, x) hs hs).1.hasFDerivAt).comp x
      ((hasFDerivAt_const s x).prodMk (hasFDerivAt_id x))
  · rw [← ContinuousLinearMap.sub_comp]
    have hxy := (h (s, x) (s, y) hs hs).2
    have he : ‖(s, x) - (s, y)‖ = ‖x - y‖ := by simp [Prod.norm_def]
    rw [he] at hxy
    refine (ContinuousLinearMap.opNorm_comp_le ..).trans ?_
    have hC : C ≤ ‖C‖ := le_abs_self C
    have hp : (1 + ‖x‖ + ‖y‖)^n ≤ (2 * (1 + r))^n :=
      pow_le_pow_left₀ (by positivity) (by linarith) _
    have hb := mul_le_mul hC hp (by positivity) (norm_nonneg C)
    have hD := hxy.trans (mul_le_mul_of_nonneg_right hb (norm_nonneg (x - y)))
    calc
      _ ≤ (‖C‖ * (2 * (1 + r))^n * ‖x - y‖) * ‖I‖ :=
        mul_le_mul_of_nonneg_right hD (norm_nonneg I)
      _ = _ := by
        simp only [Envelope.eval, NNReal.coe_mul, NNReal.coe_pow, NNReal.coe_ofNat, coe_nnnorm, mul_pow]
        ring
end RowCalculus

section RowStage
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable (p : Tape) {k m : ℕ} {θ : E → GenX.ParG m}
  {st : E → Fin k → Fin 2 → ℝ} {e : E → ℕ → ℝ}

private lemma reg_eg {v : E → Vec k} (hv : ∀ i, RowReg (fun x => v x i)) (s : ℕ) :
    RowReg (fun x => eg (v x) s) := by
  by_cases hs : s < k
  · simpa only [eg, dite_eq_left hs] using hv ⟨s, hs⟩
  · simpa only [eg, dite_eq_right hs] using (reg_const (E := E) (0 : ℝ))

private lemma reg_pg (hθ : ∀ i j q, RowReg (fun x => θ x i j q)) (q : Fin 5) (s t : ℕ) :
    RowReg (fun x => GenX.pg (θ x) q s t) := by
  by_cases hs : s < m
  all_goals by_cases ht : t < m
  all_goals simp only [GenX.pg, hs, ht, dite_true, dite_false]
  · exact hθ _ _ _
  all_goals exact reg_const _

private lemma reg_sg (h : ∀ i q, RowReg (fun x => st x i q)) (q : Fin 2) (s : ℕ) :
    RowReg (fun x => sg (st x) q s) :=
  reg_eg (v := fun x i => st x i q) (fun i => h i q) s

private lemma reg_inp {u : E → Vec k} (hu : ∀ i, RowReg (fun x => u x i)) (a : ℕ) :
    RowReg (fun x => GenX.inpM (fun _ => 1) (input p) (θ x) k a (u x)) := by
  by_cases ha : a ≤ k
  · simp only [GenX.inpM, dite_eq_left ha, one_mul, input, Tape.clamp]
    exact (reg_slot p.regφ a _).comp (reg_pi (fun i => hu (Fin.castLE ha i)))
  · simpa only [GenX.inpM, dite_eq_right ha] using (reg_const (E := E) (0 : ℝ))

private lemma reg_ite (c : Prop) [Decidable c] {f : E → ℝ} (hf : RowReg f) :
    RowReg (fun x => if c then f x else 0) := by
  by_cases h : c
  · simpa [h] using hf
  · simpa [h] using (reg_const (E := E) (0 : ℝ))

variable (hθ : ∀ i j q, RowReg (fun x => θ x i j q))
  (hst : ∀ i q, RowReg (fun x => st x i q)) (he : ∀ s, RowReg (fun x => e x s))

include hθ hst he in
private lemma reg_answer (s : ℕ) :
    RowReg (fun x => GenX.aRow p.mat p.tr (θ x) (st x) (e x) s) := by
  unfold GenX.aRow
  apply reg_sub (he s)
  apply reg_sum
  intro t
  exact reg_ite _ (reg_mul (reg_pg hθ 1 s t) (reg_sg hst 1 t))

include hθ hst he in
private lemma reg_gamma (s : ℕ) :
    RowReg (fun x => GenX.gamRow p.mat p.tr (θ x) (st x) (e x) s) := by
  unfold GenX.gamRow
  apply reg_mul (reg_pg hθ 3 s s)
  apply reg_add (reg_mul (reg_pg hθ 0 s s) (reg_answer p hθ hst he s))
  apply reg_sum
  intro t
  exact reg_ite _ (reg_mul (reg_pg hθ 2 s t) (reg_sg hst 1 t))

/-- The inverse pivot in slot 3 is read from the table, not recomputed from this row. -/
private lemma reg_stage (k : ℕ) (θ : E → GenX.ParG k) (v : E → Vec k)
    (ht : ∀ i j q, RowReg (fun x => θ x i j q)) (hv : ∀ i, RowReg (fun x => v x i))
    (i : Fin k) (q : Fin 2) :
    RowReg (fun x => GenX.stG p.mat p.tr (fun _ => 1) (input p) k (θ x) (v x) i q) := by
  induction k generalizing q with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    let st := fun x => GenX.stG p.mat p.tr (fun _ => 1) (input p) k (GenX.restP (θ x)) (Fin.init (v x))
    have hs (j l) : RowReg (fun x => st x j l) :=
      ih (fun x => GenX.restP (θ x)) (fun x => Fin.init (v x))
        (fun i j => ht i.castSucc j.castSucc) (fun i => hv i.castSucc) j l
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp only [GenX.stG, Fin.snoc_last]
      fin_cases q
      · change RowReg (fun x => GenX.newG p.mat p.tr (θ x) (st x) (eg (v x)))
        unfold GenX.newG
        apply reg_add
        · apply reg_add
          · apply reg_sum
            intro s
            exact reg_ite _ (reg_mul (reg_pg ht 0 k s) (reg_gamma p ht hs (reg_eg hv) s))
          · exact reg_mul (reg_pg ht 0 k k) (reg_answer p ht hs (reg_eg hv) k)
        · apply reg_sum
          intro t
          exact reg_ite _ (reg_mul (reg_pg ht 2 k t) (reg_sg hs 1 t))
      · change RowReg (fun x => GenX.newD p.mat p.tr (fun _ => 1) (input p) (θ x) (st x))
        unfold GenX.newD
        apply reg_mul (reg_pg ht 3 k k)
        apply reg_sub (reg_inp p (fun j => hs j 0) k)
        apply reg_sum
        intro u
        exact reg_ite _ (reg_mul (reg_pg ht 0 k u) (reg_sg hs 1 u))
    · simpa only [GenX.stG, Fin.snoc_castSucc] using hs j q

private lemma reg_eval {ι : Type} [Fintype ι] {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]
    {f : E → ι → V} (hf : RowReg f) (i : ι) : RowReg (fun x => f x i) :=
  (reg_linear (ContinuousLinearMap.proj i)).comp hf

private lemma reg_probes (k : ℕ) : RowReg (Function.uncurry (probes p k)) := by
  let T := GenX.ParG k × Vec p.K
  have ht (i j q) : RowReg (fun x : T => x.1 i j q) :=
    reg_eval (reg_eval (reg_eval (reg_linear (ContinuousLinearMap.fst ℝ (GenX.ParG k) (Vec p.K))) i) j) q
  have hz (i) : RowReg (fun x : T => x.2 i) :=
    reg_eval (reg_linear (ContinuousLinearMap.snd ℝ (GenX.ParG k) (Vec p.K))) i
  let v := fun x : T => seedPrefix k x.2
  have hv (i : Fin k) : RowReg (fun x => v x i) := reg_eg hz i
  let st := fun x : T => GenX.stG p.mat p.tr (fun _ => 1) (input p) k x.1 (v x)
  have hs (i q) : RowReg (fun x => st x i q) := reg_stage p k _ _ ht hv i q
  apply reg_pi
  intro i
  cases i with
  | gram i j => exact reg_mul (reg_inp p (fun j => hs j 0) i) (reg_inp p (fun j => hs j 0) j)
  | noise t => exact reg_mul (reg_sg hs 1 t) (reg_eg hz k)
  | ansIn t => exact reg_mul (reg_answer p ht hs (reg_eg hv) t) (reg_inp p (fun j => hs j 0) k)
  | ansDir t u => exact reg_mul (reg_answer p ht hs (reg_eg hv) t) (reg_sg hs 1 u)
  | moment => exact (reg_slot p.regψ k _).comp (reg_pi (fun j => hs j 0))
end RowStage

/-- Restrict the joint derivative to parameter increments, holding the innovation fixed. -/
private lemma reg_taylor {d : ℕ} {V H : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]
    [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V]
    [NormedAddCommGroup H] [NormedSpace ℝ H] [MeasurableSpace H] [BorelSpace H]
    [FiniteDimensional ℝ H] {f : V → Vec d → H} (hf : RowReg (Function.uncurry f)) (a : V) :
    ProbeTaylor f a := by
  obtain ⟨D, hd, P, hp⟩ := hf.estimates
  have hc : Continuous (Function.uncurry f) := continuous_iff_continuousAt.mpr
    (fun x => (hd x).continuousAt)
  let I := (ContinuousLinearMap.id ℝ V).prod (0 : V →L[ℝ] Vec d)
  have hI : ‖I‖ ≤ 1 := by
    rw [ContinuousLinearMap.opNorm_prod, Prod.norm_def]
    simp [ContinuousLinearMap.norm_id_le]
  let L := fun (t : V) (z : Vec d) => (D (t, z)).comp I
  have hl (t : V) (z : Vec d) : HasFDerivAt (fun b => f b z) (L t z) t := by
    change HasFDerivAt ((Function.uncurry f) ∘ (fun b => (b, z))) ((D (t, z)).comp I) t
    apply HasFDerivAt.comp (f := fun b : V => (b, z)) t (hd (t, z))
    exact (hasFDerivAt_id t).prodMk (hasFDerivAt_const z t)
  have hm : Measurable (L a) := by
    have hc' : Continuous (Function.uncurry (fun (z : Vec d) (t : V) => f t z)) :=
      hc.comp continuous_swap
    have h := (measurable_fderiv_with_param ℝ hc').comp
      (measurable_id.prodMk (measurable_const (a := a)))
    simpa only [Function.comp_def, id_eq, (hl _ _).fderiv] using h
  let C := (P.coefficient : ℝ) * (‖a‖ + 2)^P.degree
  refine ⟨hc.measurable, L a, hm, 2 * C, P.degree, 1, one_pos, fun z => ?_⟩
  let r := ‖a‖ + 1 + ‖z‖
  have haz : ‖(a, z)‖ ≤ r := by
    rw [Prod.norm_def, max_le_iff]
    constructor
    all_goals dsimp [r]
    all_goals linarith [norm_nonneg a, norm_nonneg z]
  have hP : P.eval r ≤ C * (1 + ‖z‖)^P.degree := by
    dsimp only [Envelope.eval, C]
    rw [mul_assoc, ← mul_pow]
    gcongr
    dsimp [r]
    nlinarith [mul_nonneg (norm_nonneg a) (norm_nonneg z), norm_nonneg z]
  have h0 := hp r (a, z) (a, z) haz haz
  have hbig : P.eval r ≤ 2 * C * (1 + ‖z‖)^P.degree := by
    linarith [P.nonneg ((norm_nonneg _).trans haz)]
  constructor
  · have hnorm := (ContinuousLinearMap.opNorm_comp_le (D (a, z)) I).trans
      (mul_le_of_le_one_right (norm_nonneg _) hI)
    change ‖Function.uncurry f (a, z)‖ + ‖(D (a, z)).comp I‖ ≤ _
    linarith [h0.1, h0.2.1]
  · intro h hh
    have hb (t : V) (ht : t ∈ segment ℝ a (a + h)) : ‖L t z - L a z‖ ≤ P.eval r * ‖h‖ := by
      have ht' : ‖t - a‖ ≤ ‖h‖ := by simpa using norm_sub_le_of_mem_segment ht
      have htz : ‖(t, z)‖ ≤ r := by
        rw [Prod.norm_def, max_le_iff]
        have hn : ‖t‖ ≤ ‖t - a‖ + ‖a‖ := by simpa using norm_add_le (t - a) a
        constructor
        all_goals dsimp [r]
        all_goals linarith [norm_nonneg a, norm_nonneg z]
      have hdiff := (hp r (t, z) (a, z) htz haz).2.2.2
      have he : ‖(t, z) - (a, z)‖ = ‖t - a‖ := by simp [Prod.norm_def]
      rw [he] at hdiff
      dsimp only [L]
      rw [← ContinuousLinearMap.sub_comp]
      exact (ContinuousLinearMap.opNorm_comp_le ..).trans
        ((mul_le_of_le_one_right (norm_nonneg _) hI).trans
          (hdiff.trans (mul_le_mul_of_nonneg_left ht' (P.nonneg ((norm_nonneg _).trans haz)))))
    have ht := norm_taylor_le (x := a) (y := a + h) (C := P.eval r) (fun t _ => hl t z)
      (fun t ht => by simpa using hb t ht)
    rw [add_sub_cancel_left] at ht
    exact ht.trans (mul_le_mul_of_nonneg_right hbig (by positivity))

/-- The probe vector admits a weighted parameter Taylor expansion. -/
lemma probes_regular {k : ℕ} : ProbeTaylor (probes p k) (center p k) := by
  exact reg_taylor (reg_probes p k) _

def gramOf {k : ℕ} (b : Probe k → ℝ) (i j : ℕ) : ℝ :=
  if hi : i < k+1 then if hj : j < k+1 then b (.gram ⟨i,hi⟩ ⟨j,hj⟩) else 0 else 0

/-- A fixed-rank chart agrees with the unmodified Cholesky computation on its rank stratum. -/
def MaskOK (k : ℕ) (b : Probe k → ℝ) : Prop :=
  ∀ u ≤ k, pivot p u = 0 → cholRec (cls p.mat p.tr) (gramOf b) u u = 0

private lemma seedPrefix_eq_restrict {d k : ℕ} (h : k ≤ d) (z : Vec d) :
    seedPrefix k z = fun i => z (Fin.castLE h i) := by
  funext i
  rw [seedPrefix, eg, dite_eq_left (i.isLt.trans_le h)]
  rfl

/-- The empirical Gram respects the population zero-pivot mask almost surely. -/
lemma mask_ae {k : ℕ} (hk : k < p.K)
    (hz : ∀ u < p.K, pivot p u = 0 → ∀ n (W : p.Draw n),
      GenX.empPivot p.mat p.tr (fun _ => 1) (input p) (readout p) n u W = 0) (n : ℕ) :
    ∀ᵐ E ∂rowLaw p.K n, MaskOK p k (avg (probes p k (coeff p k n E)) E) := by
  let R (E : Rows p.K n) : Rows k n := fun i => seedPrefix k (E i)
  have hrow : MeasurePreserving (seedPrefix k) (stdPi p.K) (stdPi k) := by
    rw [show seedPrefix k = _ from funext (seedPrefix_eq_restrict hk.le)]
    exact ⟨measurable_restrict_castLE hk.le, stdPi_map_castLE p.K k hk.le⟩
  have hR : MeasurePreserving R (rowLaw p.K n) (rowLaw k n) :=
    measurePreserving_pi (fun _ : Fin n => stdPi p.K) (fun _ => stdPi k) (fun _ => hrow)
  have hφ := jointPL p p.φ p.regφ
  have hψ := jointPL p p.ψ p.regψ
  have hzero (u : ℕ) (hu : u ≤ k) (h0 : pivot p u = 0) :
      ∀ᵐ E ∂rowLaw p.K n, cholRec (cls p.mat p.tr)
        (gramOf (avg (probes p k (coeff p k n E)) E)) u u = 0 := by
    have hl := GenX.rowPivot_measure p.mat p.tr (fun _ => 1) hφ hψ (n := n) hk.le hu
    have hempty : {Ws : p.Draw n | GenX.empPivot p.mat p.tr (fun _ => 1) (input p) (readout p) n u Ws ≠ 0}
        = ∅ := by
      ext Ws
      simp [hz u (hu.trans_lt hk) h0 n Ws]
    rw [hempty, measure_empty] at hl
    have hae := ae_iff.mpr hl
    rw [show Limits.weightLaw n k = _ from hR.map_eq.symm] at hae
    have hpull := ae_of_ae_map hR.aemeasurable hae
    filter_upwards [hpull] with E hE
    rw [cholRec_congr (cls p.mat p.tr) u (Γ' := GenX.empGramM (fun _ => 1) (input p) (coeff p k n E)
      (fun i => GenX.zG p.mat p.tr (fun _ => 1) (input p) k (coeff p k n E) (R E i)))]
    · exact hE
    · intro a b ha hb
      have ha' : a < k + 1 := Nat.lt_succ_of_le (ha.trans hu)
      have hb' : b < k + 1 := Nat.lt_succ_of_le (hb.trans hu)
      simp only [gramOf, dite_eq_left ha', dite_eq_left hb', avg, probes, GenX.empGramM, R,
        Pi.smul_apply, Finset.sum_apply, smul_eq_mul, div_eq_mul_inv]
      exact mul_comm _ _
  exact ae_all_iff.2 fun u => by
    by_cases hu : u ≤ k ∧ pivot p u = 0
    · exact (hzero u hu.1 hu.2).mono fun _ he _ _ => he
    · exact ae_of_all _ fun _ h h0 => (hu ⟨h, h0⟩).elim

def popStats (k : ℕ) := ∫ z, probes p k (center p k) z ∂stdPi p.K

def HasCholChart (k : ℕ) : Prop :=
  ∃ L : (Probe k → ℝ) → Fin (k+1) → Fin (k+1) → ℝ,
      DifferentiableAt ℝ L (popStats p k) ∧
      (∀ᶠ b in 𝓝 (popStats p k), MaskOK p k b → ∀ i j,
        L b i j = cholRec (cls p.mat p.tr) (gramOf b) i j) ∧ MaskOK p k (popStats p k)

/-- At fixed parameters, all probes have Gaussian-integrable polynomial growth. -/
private lemma probes_integrable {k : ℕ} (hk : k ≤ p.K) (θ : GenX.ParG k) :
    ∀ c, Integrable (fun z => probes p k θ z c) (stdPi p.K) := by
  let st (t : GenX.ParG k) (z : Vec p.K) := GenX.stG p.mat p.tr (fun _ => 1) (input p) k t (seedPrefix k z)
  have hφ := jointPL p p.φ p.regφ
  have hψ := jointPL p p.ψ p.regψ
  have hnorm (z : Vec p.K) : ‖seedPrefix k z‖ ≤ ‖z‖ := by
    rw [seedPrefix_eq_restrict hk]
    exact (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => norm_le_pi_norm z (Fin.castLE hk i)
  have hsub (z w : Vec p.K) : ‖seedPrefix k z - seedPrefix k w‖ ≤ ‖z - w‖ := by
    rw [show seedPrefix k z - seedPrefix k w = seedPrefix k (z - w) by
      simp only [seedPrefix_eq_restrict hk]
      rfl]
    exact hnorm (z - w)
  have hst (j : Fin k) (q : Fin 2) : LocPL (fun t z => st t z j q) θ :=
    (GenX.locPL_stGM p.mat p.tr (fun _ => 1) (input p) hφ k θ j q).comp_lip
      (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have hx (a : ℕ) : LocPL (fun t z => GenX.inpM (fun _ => 1) (input p) t k a (fun j => st t z j 0)) θ :=
    (GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (input p) hφ θ a).comp_lip
      (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have hev (j : ℕ) : LocPL (fun (_ : GenX.ParG k) (z : Vec p.K) => eg (seedPrefix k z) j) θ :=
    (locPL_eg (θ₀ := θ) (m := k) j).comp_lip (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have ha (j : ℕ) : LocPL (fun t z => GenX.aRow p.mat p.tr t (st t z) (eg (seedPrefix k z)) j) θ :=
    GenX.locPL_aRowM p.mat p.tr (P := id) (GenX.locPL_pgM θ) hst hev j
  have hm : LocPL (fun t z => readout p k (fun i => GenX.pg t momentSlot i i) (fun i => st t z i 0)) θ :=
    (GenX.locPL_mom_zGM p.mat p.tr (fun _ => 1) (input p) hφ hψ θ).comp_lip
      (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have hp (c : Probe k) : LocPL (fun t z => probes p k t z c) θ := by
    cases c with
    | gram i j => exact (hx i).mul (hx j)
    | noise t => exact (locPL_sg hst 1 t).mul (locPL_eg k)
    | ansIn t => exact (ha t).mul (hx k)
    | ansDir t u => exact (ha t).mul (locPL_sg hst 1 u)
    | moment => exact hm
  intro c
  obtain ⟨C, q, _, hb⟩ := (hp c).growth
  exact integrable_stdPi_of_growth (hp c).continuous_at₀.aestronglyMeasurable
    (fun z => hb θ z (by simp))

/-- The diagonal at the population probes is the pivot at its own stage. -/
private lemma popStats_diag {k u : ℕ} (hk : k ≤ p.K) (hu : u ≤ k) :
    cholRec (cls p.mat p.tr) (gramOf (popStats p k)) u u = pivot p u := by
  have hφ := jointPL p p.φ p.regφ
  unfold pivot
  refine cholRec_congr (cls p.mat p.tr) u (fun a b ha hb => ?_) u
  have ha' : a < k + 1 := Nat.lt_succ_of_le (ha.trans hu)
  have hb' : b < k + 1 := Nat.lt_succ_of_le (hb.trans hu)
  rw [gramOf, dite_eq_left ha', dite_eq_left hb', popStats, eval_integral (probes_integrable p hk (center p k))]
  let x (c : ℕ) (z : Vec k) :=
    GenX.inpM (fun _ => 1) (input p) (center p k) k c
      (GenX.zG p.mat p.tr (fun _ => 1) (input p) k (center p k) z)
  change (∫ z, x a (seedPrefix k z) * x b (seedPrefix k z) ∂stdPi p.K) = _
  have hx (c : ℕ) : Continuous (x c) :=
    (GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (input p) hφ (center p k) c).continuous_at₀
  simp_rw [seedPrefix_eq_restrict hk]
  rw [integral_stdPi_castLE hk (g := fun z => x a z * x b z) ((hx a).mul (hx b))]
  exact GenX.gramGM_stage p.mat p.tr (fun _ => 1) hφ hu ha hb

/-- Cholesky recursion with discarded columns held constant. -/
private def maskedChol {k : ℕ} (b : Probe k → ℝ) (i j : ℕ) : ℝ :=
  if pivot p j = 0 then 0
  else if h : j < i then
    if cls p.mat p.tr j = cls p.mat p.tr i then
      (gramOf b i j - ∑ t : Fin j, if cls p.mat p.tr t = cls p.mat p.tr i then
        maskedChol b j t * maskedChol b i t else 0) / maskedChol b j j
    else 0
  else if j = i then
    Real.sqrt (gramOf b i i - ∑ t : Fin i, if cls p.mat p.tr t = cls p.mat p.tr i then
      maskedChol b i t ^ 2 else 0)
  else 0
termination_by (i, j)
decreasing_by
  all_goals first
    | exact Prod.Lex.left _ _ h
    | exact Prod.Lex.right _ (by omega)

private lemma maskedChol_eq {k : ℕ} {b : Probe k → ℝ} (hb : MaskOK p k b) :
    ∀ i ≤ k, ∀ j, maskedChol p b i j = cholRec (cls p.mat p.tr) (gramOf b) i j := by
  intro i
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    intro hi j
    induction j using Nat.strong_induction_on with
    | _ j hj =>
      rcases lt_trichotomy j i with h | heq | h
      · by_cases hc : cls p.mat p.tr j = cls p.mat p.tr i
        · rw [cholRec_lt_same _ _ h hc, maskedChol, dite_eq_left h, ite_eq_left hc]
          by_cases h0 : pivot p j = 0
          · rw [ite_eq_left h0, hb j (h.le.trans hi) h0, div_zero]
          · rw [ite_eq_right h0, ih j h (h.le.trans hi) j]
            congr 2
            exact Finset.sum_congr rfl fun t _ => by rw [ih j h (h.le.trans hi) t, hj t t.isLt]
        · rw [cholRec_lt_ne _ _ h hc, maskedChol, dite_eq_left h, ite_eq_right hc, ite_self]
      · subst j
        rw [maskedChol, dite_eq_right (lt_irrefl i), ite_eq_left rfl]
        by_cases h0 : pivot p i = 0
        · rw [ite_eq_left h0, hb i hi h0]
        · rw [ite_eq_right h0, cholRec_diag]
          congr 2
          exact Finset.sum_congr rfl fun t _ => by rw [hj t t.isLt]
      · rw [cholRec_gt _ _ h, maskedChol, dite_eq_right (not_lt_of_ge h.le), ite_eq_right h.ne', ite_self]

/-- Extend the Cholesky computation smoothly by holding discarded columns at zero. -/
lemma chol_chart {k : ℕ} (hk : k < p.K) :
    HasCholChart p k := by
  have hp := fun u hu => popStats_diag p hk.le (u := u) hu
  have hb : MaskOK p k (popStats p k) := fun u hu h0 => (hp u hu).trans h0
  refine ⟨fun b i j => maskedChol p b i j, ?_,
    Filter.Eventually.of_forall (fun b hm i j => maskedChol_eq p hm i (Nat.le_of_lt_succ i.isLt) j), hb⟩
  have hG (i j : ℕ) : DifferentiableAt ℝ (fun b : Probe k → ℝ => gramOf b i j) (popStats p k) := by
    unfold gramOf
    split
    · split
      · exact differentiableAt_pi.1 differentiableAt_id _
      · exact differentiableAt_const _
    · exact differentiableAt_const _
  have hd : ∀ i ≤ k, ∀ j, DifferentiableAt ℝ (fun b => maskedChol p b i j) (popStats p k) := by
    intro i
    induction i using Nat.strong_induction_on with
    | _ i ih =>
      intro hi j
      induction j using Nat.strong_induction_on with
      | _ j hj =>
        by_cases h0 : pivot p j = 0
        · convert (differentiableAt_const (c := (0 : ℝ)) (x := popStats p k)) using 1
          funext b
          rw [maskedChol, ite_eq_left h0]
        rcases lt_trichotomy j i with h | heq | h
        · by_cases hc : cls p.mat p.tr j = cls p.mat p.tr i
          · have hs : DifferentiableAt ℝ (fun b => ∑ t : Fin j, if cls p.mat p.tr t = cls p.mat p.tr i
                then maskedChol p b j t * maskedChol p b i t else 0) (popStats p k) := by
              refine DifferentiableAt.fun_sum fun t _ => ?_
              by_cases ht : cls p.mat p.tr t = cls p.mat p.tr i
              · simpa only [ite_eq_left ht] using (ih j h (h.le.trans hi) t).fun_mul (hj t t.isLt)
              · simpa only [ite_eq_right ht] using
                  (differentiableAt_const (c := (0 : ℝ)) (x := popStats p k))
            have hn : maskedChol p (popStats p k) j j ≠ 0 := by
              rw [maskedChol_eq p hb j (h.le.trans hi) j, hp j (h.le.trans hi)]
              exact h0
            have he := ((hG i j).fun_sub hs).fun_mul ((ih j h (h.le.trans hi) j).fun_inv hn)
            convert he using 1
            funext b
            rw [maskedChol, ite_eq_right h0, dite_eq_left h, ite_eq_left hc, div_eq_mul_inv]
          · convert (differentiableAt_const (c := (0 : ℝ)) (x := popStats p k)) using 1
            funext b
            rw [maskedChol, ite_eq_right h0, dite_eq_left h, ite_eq_right hc]
        · subst j
          let rad (b : Probe k → ℝ) := gramOf b i i - ∑ t : Fin i,
              if cls p.mat p.tr t = cls p.mat p.tr i then maskedChol p b i t ^ 2 else 0
          have hr : DifferentiableAt ℝ rad (popStats p k) := by
            refine (hG i i).fun_sub (DifferentiableAt.fun_sum fun t _ => ?_)
            by_cases ht : cls p.mat p.tr t = cls p.mat p.tr i
            · simpa only [ite_eq_left ht] using (hj t t.isLt).fun_pow 2
            · simpa only [ite_eq_right ht] using
                (differentiableAt_const (c := (0 : ℝ)) (x := popStats p k))
          have hr0 : rad (popStats p k) ≠ 0 := by
            intro hz
            apply h0
            rw [← hp i hi, ← maskedChol_eq p hb i hi i, maskedChol, ite_eq_right h0,
              dite_eq_right (lt_irrefl i), ite_eq_left rfl]
            change Real.sqrt (rad (popStats p k)) = 0
            rw [hz, Real.sqrt_zero]
          convert hr.sqrt hr0 using 1
          funext b
          rw [maskedChol, ite_eq_right h0, dite_eq_right (lt_irrefl i), ite_eq_left rfl]
        · convert (differentiableAt_const (c := (0 : ℝ)) (x := popStats p k)) using 1
          funext b
          rw [maskedChol, ite_eq_right h0, dite_eq_right (not_lt_of_ge h.le), ite_eq_right h.ne']
  exact differentiableAt_pi.2 fun i => differentiableAt_pi.2 fun j =>
    hd i (Nat.le_of_lt_succ i.isLt) j

def statsPair (k n : ℕ) (E : Rows p.K n) :=
  (coeff p k n E, avg (probes p k (coeff p k n E)) E)

/-- Opposite-class corrections only refer to predecessors. -/
private lemma prior_of_opp {k : ℕ} (t : Fin (k+1))
    (h : cls p.mat p.tr t = oppClass p.mat p.tr k) : (t : ℕ) < k := by
  have ht := t.isLt
  have hne : (t : ℕ) ≠ k := by
    intro he
    apply GenX.cls_ne_opp p.mat p.tr k
    simpa only [he] using h
  omega

private def chartRow {k : ℕ} (L : Fin (k+1) → Fin (k+1) → ℝ) (b : Probe k → ℝ)
    (t : Fin (k+1)) : Fin 5 → ℝ :=
  ![L (Fin.last k) t,
    if h : cls p.mat p.tr t = oppClass p.mat p.tr k then b (.noise ⟨t, prior_of_opp p t h⟩) else 0,
    if h : cls p.mat p.tr t = oppClass p.mat p.tr k then
      let s : Fin k := ⟨t, prior_of_opp p t h⟩
      b (.ansIn s) - ∑ u : Fin k, if cls p.mat p.tr u = cls p.mat p.tr k then
        L (Fin.last k) u.castSucc * b (.ansDir s u) else 0
    else 0,
    if (t : ℕ) = k ∧ usedLater p.mat p.K k ∧ pivot p k ≠ 0 then
      (L (Fin.last k) (Fin.last k))⁻¹ else 0,
    if (t : ℕ) = k then b .moment else 0]

private lemma chartRow_diff {k : ℕ}
    {L : (Probe k → ℝ) → Fin (k+1) → Fin (k+1) → ℝ}
    (hd : DifferentiableAt ℝ L (popStats p k))
    (hdiag : L (popStats p k) (Fin.last k) (Fin.last k) = pivot p k) :
    DifferentiableAt ℝ (fun b => chartRow p (L b) b) (popStats p k) := by
  have hL (t : Fin (k+1)) :
      DifferentiableAt ℝ (fun b => L b (Fin.last k) t) (popStats p k) :=
    differentiableAt_pi.1 (differentiableAt_pi.1 hd _) _
  have hb (i : Probe k) : DifferentiableAt ℝ (fun b : Probe k → ℝ => b i) (popStats p k) :=
    (ContinuousLinearMap.proj i : (Probe k → ℝ) →L[ℝ] ℝ).differentiableAt
  refine differentiableAt_pi.2 fun t => differentiableAt_pi.2 fun q => ?_
  fin_cases q
  · exact hL t
  · by_cases h : cls p.mat p.tr t = oppClass p.mat p.tr k
    · simpa [chartRow, h] using hb (.noise ⟨t, prior_of_opp p t h⟩)
    · simp [chartRow, h, differentiableAt_const]
  · by_cases h : cls p.mat p.tr t = oppClass p.mat p.tr k
    · simp only [chartRow, dite_eq_left h]
      apply (hb _).sub
      apply DifferentiableAt.fun_sum
      intro u _
      by_cases hu : cls p.mat p.tr u = cls p.mat p.tr k
      · simp only [ite_eq_left hu]
        exact (hL u.castSucc).fun_mul (hb (.ansDir ⟨t, prior_of_opp p t h⟩ u))
      · simp [hu, differentiableAt_const]
    · simp [chartRow, h, differentiableAt_const]
  · by_cases h : (t : ℕ) = k ∧ usedLater p.mat p.K k ∧ pivot p k ≠ 0
    · simp only [chartRow, ite_eq_left h]
      exact (hL (Fin.last k)).fun_inv (hdiag ▸ h.2.2)
    · simp [chartRow, h, differentiableAt_const]
  · by_cases h : (t : ℕ) = k
    · simpa [chartRow, h] using hb .moment
    · simp [chartRow, h, differentiableAt_const]

private lemma seedPrefix_init {d k : ℕ} (z : Vec d) :
    Fin.init (seedPrefix (k+1) z) = seedPrefix k z := rfl

private lemma popStats_apply {k : ℕ} (hk : k < p.K) (i : Probe k) :
    popStats p k i = ∫ z, probes p k (center p k) z i ∂stdPi p.K := by
  obtain ⟨hm, D, hD, C, q, r, hr, h⟩ := probes_regular p
  have hp : MemLp (fun z : Vec p.K => (1 + ‖z‖) ^ q) 2 (stdPi p.K) := by
    cases q with
    | zero => simpa using (memLp_const (μ := stdPi p.K) (p := 2) (1 : ℝ))
    | succ q => exact memLp_two_of_pl (Limits.pseudoLipschitz_one_add_norm_pow q)
  have hi : MemLp (probes p k (center p k)) 2 (stdPi p.K) :=
    (hp.const_mul C).of_le (hm.comp measurable_prodMk_left).aestronglyMeasurable
      (Eventually.of_forall fun z => (le_add_of_nonneg_right (norm_nonneg (D z))).trans
        ((h z).1.trans (le_abs_self _)))
  exact ((ContinuousLinearMap.proj i : (Probe k → ℝ) →L[ℝ] ℝ).integral_comp_comm
    (hi.integrable one_le_two)).symm

private lemma integral_seedPrefix {k : ℕ} (hk : k ≤ p.K) {f : Vec k → ℝ} (hf : Continuous f) :
    (∫ z, f (seedPrefix k z) ∂stdPi p.K) = ∫ v, f v ∂stdPi k := by
  have he : (seedPrefix k : Vec p.K → Vec k) = GenX.restrRow hk := by
    funext z i
    simp only [seedPrefix, eg, dite_eq_left (i.isLt.trans_le hk), GenX.restrRow]
    rfl
  rw [he, GenX.integral_restr hk hf]

private lemma pop_chol {k : ℕ} (hk : k < p.K) (t : ℕ) :
    cholRec (cls p.mat p.tr) (gramOf (popStats p k)) k t =
      cholRec (cls p.mat p.tr) (GenX.gramG p.mat p.tr (fun _ => 1) (input p) k (center p k)) k t := by
  refine cholRec_congr (cls p.mat p.tr) k (fun a b ha hb => ?_) t
  rw [gramOf, dite_eq_left (Nat.lt_succ_of_le ha), dite_eq_left (Nat.lt_succ_of_le hb), popStats_apply p hk]
  have hφ := jointPL p p.φ p.regφ
  exact integral_seedPrefix p hk.le
    ((GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (input p) hφ (center p k) a).continuous_at₀.mul
      (GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (input p) hφ (center p k) b).continuous_at₀)

private lemma chartRow_pop {k : ℕ} (hk : k < p.K) {L : Fin (k+1) → Fin (k+1) → ℝ}
    (hL : ∀ t, L (Fin.last k) t =
      cholRec (cls p.mat p.tr) (GenX.gramG p.mat p.tr (fun _ => 1) (input p) k (center p k)) k t) :
    chartRow p L (popStats p k) =
      GenX.newRowStar p.mat p.tr (fun _ => 1) (input p) (readout p) p.K k (center p k) := by
  let θ := center p k
  have hφ := jointPL p p.φ p.regφ
  have hψ := jointPL p p.ψ p.regψ
  have hS := GenX.locPL_stGM p.mat p.tr (fun _ => 1) (input p) hφ k θ
  have hx a := GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (input p) hφ θ a
  have ha (t : ℕ) := GenX.locPL_aRowM p.mat p.tr (P := id)
    (GenX.locPL_pgM θ) hS (ev := fun _ e => eg e) locPL_eg t
  funext t q
  fin_cases q
  · exact hL t
  · by_cases ht : cls p.mat p.tr t = oppClass p.mat p.tr k
    · simp only [chartRow, GenX.newRowStar, dite_eq_left ht,
        popStats_apply p hk]
      let f (z : Vec k) := sg (GenX.stG p.mat p.tr (fun _ => 1) (input p) k θ z) 1 t
      have hf : Continuous f := (locPL_sg hS 1 t).continuous_at₀
      calc
        _ = ∫ z : Vec p.K, f (Fin.init (seedPrefix (k+1) z)) * (seedPrefix (k+1) z) (Fin.last k)
              ∂stdPi p.K := rfl
        _ = ∫ z : Vec (k+1), f (Fin.init z) * z (Fin.last k) ∂stdPi (k+1) :=
          integral_seedPrefix p (Nat.succ_le_of_lt hk)
            ((hf.comp (continuous_pi fun i => continuous_apply i.castSucc)).mul (continuous_apply _))
        _ = 0 := integral_init_mul_last hf
    · simp [chartRow, GenX.newRowStar, ht]
  · by_cases ht : cls p.mat p.tr t = oppClass p.mat p.tr k
    · simp [chartRow, GenX.newRowStar, ht, hL, popStats_apply p hk]
      congr 1
      · exact integral_seedPrefix p hk.le ((ha t).continuous_at₀.mul (hx k).continuous_at₀)
      · apply Finset.sum_congr rfl
        intro u _
        by_cases hu : cls p.mat p.tr u = cls p.mat p.tr k
        · rw [ite_eq_left hu, ite_eq_left hu]
          exact congrArg (_ * ·) (integral_seedPrefix p hk.le
            ((ha t).continuous_at₀.mul (locPL_sg hS 1 u).continuous_at₀))
        · rw [ite_eq_right hu, ite_eq_right hu]
    · simp [chartRow, GenX.newRowStar, ht]
  · by_cases hp : pivot p k = 0
    · have hz : cholRec (cls p.mat p.tr)
          (GenX.gramG p.mat p.tr (fun _ => 1) (input p) k (center p k)) k k = 0 := hp
      simp [chartRow, GenX.newRowStar, hp, hz]
    · simp [chartRow, GenX.newRowStar, hp, hL]
  · by_cases ht : (t : ℕ) = k
    · simp only [chartRow, GenX.newRowStar, ite_eq_left ht,
        popStats_apply p hk]
      exact integral_seedPrefix p hk.le
        (GenX.locPL_mom_zGM p.mat p.tr (fun _ => 1) (input p) hφ hψ θ).continuous_at₀
    · simp [chartRow, GenX.newRowStar, ht]

private lemma chartRow_sample {k n : ℕ} (θ : GenX.ParG k) (E : Rows p.K n)
    {L : Fin (k+1) → Fin (k+1) → ℝ}
    (hL : ∀ i j, L i j = cholRec (cls p.mat p.tr) (gramOf (avg (probes p k θ) E)) i j)
    (hm : MaskOK p k (avg (probes p k θ) E)) :
    chartRow p L (avg (probes p k θ) E) =
      GenX.newRowHat p.mat p.tr (fun _ => 1) (input p) (readout p) p.K k θ
        (fun i => seedPrefix (k+1) (E i)) := by
  have hav (i : Probe k) : avg (probes p k θ) E i = (∑ j, probes p k θ (E j) i) / n := by
    simp [avg, Finset.sum_apply, div_eq_inv_mul]
  have hchol (t : Fin (k+1)) : L (Fin.last k) t = cholRec (cls p.mat p.tr)
      (GenX.empGramM (fun _ => 1) (input p) θ
        (fun i => GenX.zG p.mat p.tr (fun _ => 1) (input p) k θ (seedPrefix k (E i)))) k t := by
    rw [hL]
    refine cholRec_congr (cls p.mat p.tr) k (fun a b ha hb => ?_) t
    rw [gramOf, dite_eq_left (Nat.lt_succ_of_le ha), dite_eq_left (Nat.lt_succ_of_le hb), hav]
    rfl
  funext t q
  fin_cases q
  · exact hchol t
  · simp [chartRow, GenX.newRowHat, seedPrefix_init, hav, probes]
    rfl
  · simp [chartRow, GenX.newRowHat, seedPrefix_init, hav, probes, hchol]
    rfl
  · have hdiag : L (Fin.last k) (Fin.last k) = cholRec (cls p.mat p.tr)
        (GenX.empGramM (fun _ => 1) (input p) θ
          (fun i => GenX.zG p.mat p.tr (fun _ => 1) (input p) k θ (seedPrefix k (E i)))) k k :=
      hchol (Fin.last k)
    by_cases hp : pivot p k = 0
    · have hz := (hL (Fin.last k) (Fin.last k)).trans (hm k le_rfl hp)
      simp [chartRow, GenX.newRowHat, seedPrefix_init, hp, hdiag.symm.trans hz]
    · simp [chartRow, GenX.newRowHat, seedPrefix_init, hp, hdiag]
  · simp [chartRow, GenX.newRowHat, seedPrefix_init, hav, probes]
    rfl

/-- Assemble the next parameter row from the raw means and masked Cholesky table. -/
lemma next_chart {k : ℕ} (hk : k < p.K)
    (hi : Linearized p.K (statsPair p k) (center p k, popStats p k))
    (hm : ∀ n, ∀ᵐ E ∂rowLaw p.K n, MaskOK p k (statsPair p k n E).2)
    (hc : HasCholChart p k) :
    ∃ G : GenX.ParG k × (Probe k → ℝ) → GenX.ParG (k+1),
      DifferentiableAt ℝ G (center p k, popStats p k) ∧
      G (center p k, popStats p k) = center p (k+1) ∧
      Tendsto (fun n => rowLaw p.K n {E | coeff p (k+1) n E ≠ G (statsPair p k n E)}) atTop (𝓝 0) := by
  obtain ⟨L, hL, heq, hmask⟩ := hc
  have hpop (t : Fin (k+1)) := (heq.self_of_nhds hmask (Fin.last k) t).trans (pop_chol p hk t)
  let G := fun x : GenX.ParG k × (Probe k → ℝ) => GenX.growP x.1 (chartRow p (L x.2) x.2)
  refine ⟨G, ?_, ?_, ?_⟩
  · have hd : DifferentiableAt ℝ (fun x : GenX.ParG k × (Probe k → ℝ) =>
        chartRow p (L x.2) x.2) (center p k, popStats p k) :=
      (chartRow_diff p hL (hpop (Fin.last k))).comp (f := Prod.snd)
        (center p k, popStats p k) differentiableAt_snd
    refine differentiableAt_pi.2 fun i => ?_
    cases i using Fin.lastCases with
    | last => simpa only [G, GenX.growP, Fin.snoc_last] using hd
    | cast i =>
      refine differentiableAt_pi.2 fun j => ?_
      cases j using Fin.lastCases with
      | last => simpa only [G, GenX.growP, Fin.snoc_castSucc, Fin.snoc_last] using
          (differentiableAt_const (c := (0 : Fin 5 → ℝ)) (x := (center p k, popStats p k)))
      | cast j =>
        simp only [G, GenX.growP, Fin.snoc_castSucc]
        have hf : DifferentiableAt ℝ (fun x : GenX.ParG k × (Probe k → ℝ) => x.1)
            (center p k, popStats p k) := differentiableAt_fst
        exact differentiableAt_pi.1 (differentiableAt_pi.1 hf i) j
  · change GenX.growP (center p k) (chartRow p (L (popStats p k)) (popStats p k)) = _
    rw [chartRow_pop p hk hpop]
    rfl
  · obtain ⟨u, hu⟩ := hi
    have hcv : CvP (rowLaw p.K) (fun n E => ‖statsPair p k n E - (center p k, popStats p k)‖) 0 :=
      unscale_tight (fun _ _ => norm_nonneg _) (influence_tight hu)
    have hnearChart : ∀ᶠ x in 𝓝 (center p k, popStats p k), MaskOK p k x.2 → ∀ i j,
        L x.2 i j = cholRec (cls p.mat p.tr) (gramOf x.2) i j :=
      (continuous_snd.continuousAt : ContinuousAt Prod.snd (center p k, popStats p k)).tendsto
        |>.eventually heq
    obtain ⟨r, hr, hb⟩ := Metric.eventually_nhds_iff_ball.1 hnearChart
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hcv r hr)
      (fun _ => zero_le) (fun n => measure_mono_ae ?_)
    filter_upwards [hm n] with E hE hne
    by_contra hfar
    have hnear : statsPair p k n E ∈ Metric.ball (center p k, popStats p k) r := by
      simpa only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg (norm_nonneg _), not_le,
        Metric.mem_ball, dist_eq_norm] using hfar
    apply hne
    have hrow := chartRow_sample p (coeff p k n E) E (hb _ hnear hE) hE
    change coeff p (k+1) n E = GenX.growP (coeff p k n E) _
    exact (congrArg (GenX.growP (coeff p k n E)) hrow).symm

/-- Assemble the measurable empirical row without masking any pivots. -/
private lemma measurable_seedRowHat {k n : ℕ} {θ : Rows p.K n → GenX.ParG k}
    (hθ : Measurable θ) (t : Fin (k+1)) (q : Fin 5) :
    Measurable (fun E => GenX.newRowHat p.mat p.tr (fun _ => 1) (input p) (readout p) p.K k (θ E)
      (fun i => seedPrefix (k+1) (E i)) t q) := by
  let b (E : Rows p.K n) := avg (probes p k (θ E)) E
  obtain ⟨D, hD, _⟩ := reg_probes p k
  have hp : Continuous (Function.uncurry (probes p k)) :=
    continuous_iff_continuousAt.2 fun x => (hD x).continuousAt
  have hb (j : Probe k) : Measurable (fun E => b E j) := by
    simp only [b, avg, Pi.smul_apply, Finset.sum_apply]
    apply measurable_const.mul
    apply Finset.measurable_sum
    intro i _
    exact (measurable_pi_apply j).comp
      (hp.measurable.comp (hθ.prodMk (measurable_pi_apply i)))
  have hav (E : Rows p.K n) (j : Probe k) :
      b E j = (∑ i, probes p k (θ E) (E i) j) / n := by
    simp [b, avg, Finset.sum_apply, div_eq_inv_mul]
  let L (E : Rows p.K n) (u : ℕ) := cholRec (cls p.mat p.tr) (gramOf (b E)) k u
  have hL (u : ℕ) : Measurable (fun E => L E u) := by
    apply measurable_cholRec
    intro a c
    by_cases ha : a < k+1
    all_goals by_cases hc : c < k+1
    all_goals simp only [gramOf, ha, hc, dite_true, dite_false]
    · exact hb _
    all_goals exact measurable_const
  have hchol (E : Rows p.K n) (u : ℕ) : L E u = cholRec (cls p.mat p.tr)
      (GenX.empGramM (fun _ => 1) (input p) (θ E)
        (fun i => GenX.zG p.mat p.tr (fun _ => 1) (input p) k (θ E) (seedPrefix k (E i)))) k u := by
    refine cholRec_congr (cls p.mat p.tr) k (fun a c ha hc => ?_) u
    rw [gramOf, dite_eq_left (Nat.lt_succ_of_le ha), dite_eq_left (Nat.lt_succ_of_le hc), hav]
    rfl
  fin_cases q
  · simpa [GenX.newRowHat, seedPrefix_init, ← hchol] using hL t
  · by_cases ht : cls p.mat p.tr t = oppClass p.mat p.tr k
    · simpa [GenX.newRowHat, ht, seedPrefix_init, hav, probes, seedPrefix] using
        hb (.noise ⟨t, prior_of_opp p t ht⟩)
    · simp [GenX.newRowHat, ht]
  · by_cases ht : cls p.mat p.tr t = oppClass p.mat p.tr k
    · let s : Fin k := ⟨t, prior_of_opp p t ht⟩
      have hsum : Measurable (fun E => ∑ u : Fin k,
          if cls p.mat p.tr u = cls p.mat p.tr k then L E u * b E (.ansDir s u) else 0) := by
        apply Finset.measurable_sum
        intro u _
        by_cases hu : cls p.mat p.tr u = cls p.mat p.tr k
        · simpa [hu] using (hL u).fun_mul (hb (.ansDir s u))
        · simp [hu]
      convert (hb (.ansIn s)).fun_sub hsum using 1
      funext E
      simp [GenX.newRowHat, ht, seedPrefix_init, hav, probes, hchol, s]
      rfl
    · simp [GenX.newRowHat, ht]
  · by_cases ht : (t : ℕ) = k ∧ usedLater p.mat p.K k
    · simpa [GenX.newRowHat, ht, seedPrefix_init, hchol] using (hL k).fun_inv
    · simp [GenX.newRowHat, ht]
  · by_cases ht : (t : ℕ) = k
    · convert hb .moment using 1
      funext E
      simp [GenX.newRowHat, ht, seedPrefix_init, hav, probes]
      rfl
    · simp [GenX.newRowHat, ht]

/-- The empirical coefficient recursion is measurable for all ranks. -/
lemma coeff_measurable (k n : ℕ) : Measurable (coeff p k n) := by
  induction k with
  | zero => exact measurable_pi_iff.2 fun i => Fin.elim0 i
  | succ k ih =>
    change Measurable (fun E => GenX.growP (coeff p k n E) (GenX.newRowHat p.mat p.tr (fun _ => 1)
      (input p) (readout p) p.K k (coeff p k n E) (fun i => seedPrefix (k+1) (E i))))
    refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun q => ?_
    refine Fin.lastCases ?_ (fun i => ?_) i
    · simpa only [GenX.growP, Fin.snoc_last] using measurable_seedRowHat p ih j q
    · refine Fin.lastCases ?_ (fun j => ?_) j
      · simp only [GenX.growP, Fin.snoc_castSucc, Fin.snoc_last]
        exact measurable_const
      · simpa only [GenX.growP, Fin.snoc_castSucc] using
          measurable_pi_iff.1 (measurable_pi_iff.1 (measurable_pi_iff.1 ih i) j) q

/-- Extend the coefficient expansion by one stage. -/
theorem coeff_succ {k : ℕ} (hk : k < p.K)
    (hi : Linearized p.K (coeff p k) (center p k)) :
    Linearized p.K (coeff p (k+1)) (center p (k+1)) := by
  obtain ⟨u, hu⟩ := hi
  have ha : Linearized p.K (statsPair p k) (center p k, popStats p k) :=
    ⟨_, append_average hu (probes_regular p)⟩
  obtain ⟨G, hG, h0, he⟩ := next_chart p hk ha
    (mask_ae p hk (fun _ hu hz => discarded_exact p hu hz)) (chol_chart p hk)
  rw [← h0]
  exact apply_chart ha hG (coeff_measurable p (k+1)) he

/-- The stage-zero coefficient table is empty. -/
lemma coeff_zero : Linearized p.K (coeff p 0) (center p 0) := by
  have hc : ∀ n E, coeff p 0 n E = 0 := fun _ _ => Subsingleton.elim _ _
  have hx : center p 0 = 0 := Subsingleton.elim _ _
  refine ⟨fun _ => 0, ?_, measurable_const, MemLp.zero, by simp, ?_⟩
  · exact fun n => measurable_const' fun E E' => (hc n E).trans (hc n E').symm
  · intro ε hε
    simp only [hc, hx, avg, Finset.sum_const_zero, smul_zero, sub_zero, norm_zero,
      mul_zero, abs_zero, hε.not_ge, Set.ofPred_false, measure_empty]
    exact tendsto_const_nhds

/-- The coefficient table has a joint influence expansion at every stage. -/
theorem coeff_expansion (k : ℕ) (hk : k ≤ p.K) :
    Linearized p.K (coeff p k) (center p k) := by
  induction k with
  | zero => exact coeff_zero p
  | succ k ih => exact coeff_succ p (Nat.lt_of_succ_le hk) (ih (Nat.le_of_succ_le hk))

def stored (n : ℕ) (E : Rows p.K n) : Vec p.K :=
  fun j => GenX.pg (coeff p p.K n E) momentSlot j j

private abbrev clampedInput : GenX.InMap := GenX.xM (fun _ => 1) (input p) (readout p)

private lemma meas_clampedInput : GenX.Meas (clampedInput p) :=
  GenX.meas_xM (fun _ => 1) (jointPL p p.φ p.regφ) (jointPL p p.ψ p.regψ)

private def readMoments {n : ℕ} (G : Rows p.K n) : Vec p.K :=
  fun j => GenX.momF (readout p) G j

private lemma measurable_readMoments (n : ℕ) :
    Measurable (readMoments p (n := n)) :=
  measurable_pi_iff.2 fun j => GenX.measurable_momF (jointPL p p.ψ p.regψ) j

private lemma stored_eq_readMoments (n : ℕ) :
    stored p n = readMoments p ∘ GenX.resGen p.mat p.tr (clampedInput p) p.K := by
  funext E j
  have he : (fun i => seedPrefix p.K (E i)) = E :=
    funext fun i => funext fun t => GenX.eg_of_lt (E i) t
  unfold stored coeff
  rw [he]
  exact (GenX.momF_resGenM p.mat p.tr (fun _ => 1) (input p) (readout p) p.K E j.isLt).symm

/-- The resampled diagonal readout has the executed clamped readout law. -/
lemma fixed_law (n : ℕ) : (p.law n).map (p.fixed n) =
    (rowLaw p.K n).map (stored p n) := by
  have hg := GenX.measurable_gvarsTM p.mat p.tr (fun _ => 1) (φ := input p) (ψ := readout p)
    (meas_clampedInput p) (n := n) p.K
  have hs := GenX.measurable_resGen p.mat p.tr (clampedInput p) (meas_clampedInput p)
    (n := n) p.K
  change (matsLaw p.M n).map
    (readMoments p ∘ GenX.gvarsT p.mat p.tr (clampedInput p) n p.K) = _
  rw [stored_eq_readMoments, ← Measure.map_map (measurable_readMoments p n) hg,
    ← Measure.map_map (measurable_readMoments p n) hs,
    GenX.resampleGen_law p.mat p.tr (clampedInput p) (meas_clampedInput p)]

/-- Clamping at the population moments leaves the readout center unchanged. -/
lemma fixed_center (j : Fin p.K) : GenX.pg (center p p.K) momentSlot j j = p.star j := by
  unfold center
  rw [GenX.thetaStarG_congr_at p.mat p.tr (fun _ => 1) (φ := p.φ) (ψ := p.ψ) p.K p.K]
  · exact GenX.pg_star4_eq p.mat p.tr (fun _ => 1) p.φ p.ψ j.isLt
  · intro a ha z
    have h : (fun b : Fin a => GenX.pg
        (GenX.thetaStarG p.mat p.tr (fun _ => 1) p.φ p.ψ p.K a) momentSlot b b) =
        fun b : Fin a => if hb : b.val < p.K then p.star ⟨b.val, hb⟩ else 0 := by
      funext b
      rw [dite_eq_left (b.isLt.trans ha)]
      exact GenX.pg_star4_eq p.mat p.tr (fun _ => 1) p.φ p.ψ b.isLt
    exact ⟨congrArg (fun s => p.φ a s z) h, congrArg (fun s => p.ψ a s z) h⟩

/-- Read the moment expansion by taking the diagonal of the coefficient table. -/
lemma stored_expansion (hc : Linearized p.K (coeff p p.K) (center p p.K))
    (hm : ∀ j : Fin p.K, GenX.pg (center p p.K) momentSlot j j = p.star j) :
    Linearized p.K (stored p) p.star := by
  obtain ⟨u, hX, hu, h₂, h₀, he⟩ := hc
  let T : GenX.ParG p.K →L[ℝ] Vec p.K :=
    ContinuousLinearMap.pi fun j =>
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 5 => ℝ) momentSlot).comp
        ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin p.K => Fin 5 → ℝ) j).comp
          (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin p.K => Fin p.K → Fin 5 → ℝ) j))
  have hT (θ : GenX.ParG p.K) (j : Fin p.K) : T θ j = GenX.pg θ momentSlot j j := by
    simp [T, GenX.pg, j.isLt]
  have hcenter : T (center p p.K) = p.star := funext fun j => (hT _ j).trans (hm j)
  have hstored (n : ℕ) : stored p n = T ∘ coeff p p.K n := by
    funext E j
    exact (hT _ j).symm
  have hnorm (θ : GenX.ParG p.K) : ‖T θ‖ ≤ ‖θ‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
    exact (norm_le_pi_norm (θ j j) momentSlot).trans
      ((norm_le_pi_norm (θ j) j).trans (norm_le_pi_norm θ j))
  refine ⟨T ∘ u, ?_, T.continuous.measurable.comp hu, T.comp_memLp' h₂, ?_, ?_⟩
  · intro n
    rw [hstored]
    exact T.continuous.measurable.comp (hX n)
  · have hi : Integrable u (stdPi p.K) := h₂.integrable (by norm_num)
    simp [T.integral_comp_comm hi, h₀]
  · intro ε hε
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (he ε hε)
      (fun _ => zero_le) fun n => measure_mono fun E hE => ?_
    simp only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg
      (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))] at hE ⊢
    rw [hstored, Function.comp_apply, ← hcenter, avg_clm, ← map_sub, ← map_sub] at hE
    exact hE.trans (mul_le_mul_of_nonneg_left (hnorm _) (Real.sqrt_nonneg _))

/-- Transfer the joint fluctuation law from innovations to executed matrices. -/
lemma transport_fixed {R : Fin p.K → Fin p.K → ℝ}
    (hμ : ∀ n, (p.law n).map (p.fixed n) = (rowLaw p.K n).map (stored p n))
    (hR : InLawTo (rowLaw p.K) (fun n E => Real.sqrt n • (stored p n E - p.star)) (gaussLaw R)) :
    InLawTo p.law (p.fine p.fixed) (gaussLaw R) := by
  let A (n : ℕ) (v : Vec p.K) : Vec p.K := Real.sqrt n • (v - p.star)
  have hA (n : ℕ) : Measurable (A n) := by
    unfold A
    fun_prop
  have hf (n : ℕ) : Measurable (p.fixed n) :=
    (measurable_readMoments p n).comp
      (GenX.measurable_gvarsTM p.mat p.tr (fun _ => 1) (φ := input p) (ψ := readout p) (meas_clampedInput p) p.K)
  have hs (n : ℕ) : Measurable (stored p n) := by
    rw [stored_eq_readMoments]
    exact (measurable_readMoments p n).comp
      (GenX.measurable_resGen p.mat p.tr (clampedInput p) (meas_clampedInput p) p.K)
  have hmap (n : ℕ) : (p.law n).map (A n ∘ p.fixed n) =
      (rowLaw p.K n).map (A n ∘ stored p n) := by
    rw [← Measure.map_map (hA n) (hf n), ← Measure.map_map (hA n) (hs n), hμ n]
  refine ⟨fun n => ((hA n).comp (hf n)).aemeasurable, fun g hg hb => ?_⟩
  refine (hR.2 g hg hb).congr' (Eventually.of_forall fun n => ?_)
  change (∫ E, g ((A n ∘ stored p n) E) ∂rowLaw p.K n) =
    ∫ W, g ((A n ∘ p.fixed n) W) ∂p.law n
  rw [← integral_map ((hA n).comp (hs n)).aemeasurable hg.aestronglyMeasurable,
    ← integral_map ((hA n).comp (hf n)).aemeasurable hg.aestronglyMeasurable, hmap n]

end Clamp

end TensorEngine.TopKLimit.FrozenClt
