import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Frozen
import TensorEngine.Proofs.Programs.Tight

/-! Restore the *executed* moment feedback.  In contrast to the auxiliary resampling
chart, all derivatives below hold the original matrix draw W (not its Gaussian
regression coefficients) fixed. No rank condition is imposed on the live tape. -/
noncomputable section
open MeasureTheory Filter Topology
namespace TensorEngine.TopKLimit.B6
open Programs

namespace Restoration

abbrev Mat (k : ℕ) := Matrix (Fin k) (Fin k) ℝ
abbrev Param (p : Tape) := ∀ n, p.Draw n → Vec p.K

def rows (p : Tape) (n : ℕ) (W : p.Draw n) (s : Vec p.K) : Fin n → Vec p.K :=
  GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) (p.clamp p.φ s) (p.clamp p.ψ s)) n p.K W

def coordinateD {k : ℕ} (f : Vec k → ℝ) (s : Vec k) (a : Fin k) : ℝ :=
  fderiv ℝ f s (Pi.single a 1)

def jac (p : Tape) (n : ℕ) (W : p.Draw n) : Mat p.K :=
  fun j a => coordinateD (fun s => p.atParam n W s j) p.star a

/-- A direction of the tangent program needs only pseudo-Lipschitz maps: the
derivatives of the original maps need not themselves be differentiable. -/
structure Dual (p : Tape) where
  K : ℕ
  mat : ℕ → Fin p.M
  tr : ℕ → Bool
  φ : Slot
  mf : GenX.MomentFree φ
  pl : GenX.JointPL φ
  base : Fin p.K → Fin K
  slope : Fin p.K → Fin p.K → Fin K
  test : Fin p.K → Fin p.K → Vec K → ℝ
  test_pl : ∀ j a, ∃ L q, Limits.PseudoLipschitz (test j a) L q

def Dual.run {p : Tape} (d : Dual p) (n : ℕ) (W : p.Draw n) : Fin n → Vec d.K :=
  GenX.gvarsT d.mat d.tr (GenX.xM (fun _ => 1) d.φ (fun _ _ _ => 0)) n d.K W

def Encodes {p : Tape} (d : Dual p) : Prop :=
  (∀ n W i j, d.run n W i (d.base j) = rows p n W p.star i j) ∧
  (∀ n W i j a, d.run n W i (d.slope j a) =
      coordinateD (fun s => rows p n W s i j) p.star a) ∧
  (∀ n W j a, jac p n W j a = (∑ i, d.test j a (d.run n W i)) / n)

/-- P420 Astra §2, scalar restoration (M); P423 fixed-probe qualification.
Compile each base query followed by its K tangent queries with the SAME label and orientation;
the chain rule gives the readout Jacobian as averages of PL tests of this single transcript. -/
lemma encode_tangent (p : Tape) : ∃ d : Dual p, Encodes d := by
  sorry

/-- P420 Astra §2, tangent LLN (S); P422 zero-pivot scope.
Use the moment-free rank theorem and NETSOR⊤+ master theorem on the augmented tape;
all PL tests, not just first-degree tests, then have deterministic limits. -/
lemma dual_good {p : Tape} (d : Dual p) :
    ∃ Z : Vec d.K → Vec d.K, GenX.Good d.run Z p.law := by
  sorry

def JacLimit (p : Tape) (D : Mat p.K) : Prop :=
  (∀ j a, j ≤ a → D j a = 0) ∧
  ∀ j a, InProbTo p.law (fun n W => jac p n W j a) (D j a)

/-- P420 Astra (7), tangent LLN (S); P423 derivative at fixed matrices.
Integrate each tangent readout test under the same population row law; response j ignores
scalar inputs indexed ≥ j, so this matrix of deterministic limits is strictly lower triangular. -/
lemma tangent_lln {p : Tape} {d : Dual p} (hd : Encodes d)
    {Z : Vec d.K → Vec d.K} (hg : GenX.Good d.run Z p.law) :
    ∃ D, JacLimit p D := by
  sorry

def SlowMax (p : Tape) : Prop :=
  ∀ δ : ℝ, 0 < δ →
    Tight p.law (fun n W => (n : ℝ) ^ (-δ) *
      (‖rows p n W p.star‖ +
        ‖(fun (i : Fin n) (j a : Fin p.K) =>
          coordinateD (fun s => rows p n W s i j) p.star a)‖))

/-- P420 Astra §2, random Taylor estimate (M); no independence from the perturbation.
Apply the augmented master theorem to arbitrarily high fixed powers; the largest base
and tangent entries cost at most an arbitrarily small power of n, jointly. -/
lemma tangent_max {p : Tape} {d : Dual p} (hd : Encodes d)
    {Z : Vec d.K → Vec d.K} (hg : GenX.Good d.run Z p.law) : SlowMax p := by
  sorry

def RootTight (p : Tape) (h : Param p) : Prop :=
  Tight p.law (fun n W => Real.sqrt n * ‖h n W‖)

def inputCol (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (s : Vec p.K) : Vec n :=
  fun i => p.φ j (fun a : Fin j.val => s ⟨a.val, a.isLt.trans j.isLt⟩)
    (fun a : Fin j.val => rows p n W s i ⟨a.val, a.isLt.trans j.isLt⟩)

def ansCol (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (s : Vec p.K) : Vec n :=
  fun i => rows p n W s i j

/-- Normalized Euclidean Taylor remainder O_p(n⁻¹⁺ᵟ), for each δ > 0. -/
def ColumnRate (p : Tape) (h : Param p) (f : ∀ n, p.Draw n → Vec p.K → Vec n) : Prop :=
  ∀ δ : ℝ, 0 < δ → Tight p.law (fun n W => (n : ℝ) ^ (1-δ) *
    Real.sqrt (Stab.ms (fun i => f n W (p.star + h n W) i - f n W p.star i -
      ∑ a, coordinateD (fun s => f n W s i) p.star a * h n W a)))

/-- Usable Taylor inequality at two rows: only their scalar components must lie
in the localization ball, and the weight is allowed to grow in the row variables. -/
def RowTaylor (f : Slot) : Prop :=
  ∀ k (s : Vec k), ∃ r > 0, ∃ C : ℝ, ∃ q : ℕ, ∀ x y : Vec k × Vec k,
    ‖x.1 - s‖ < r → ‖y.1 - s‖ < r →
    |f k y.1 y.2 - f k x.1 x.2 - fderiv ℝ (Function.uncurry (f k)) x (y-x)| ≤
      C * (1 + ‖x.2‖ + ‖y.2‖)^q * ‖y-x‖^2

/-- P420 sol §1 / Astra §2, primitive Taylor bound (S); both derivative arguments vary.
Integrate the weighted Lipschitz bound for the full derivative on the segment x..y;
convexity of the scalar ball keeps the entire segment inside the localization. -/
lemma weighted_taylor {f : Slot} (hf : Regular f) : RowTaylor f := by
  intro k s
  obtain ⟨r, hr, C, q, hreg⟩ := hf k s
  refine ⟨r, hr, |C| * 2 ^ q, q, ?_⟩
  intro x y hx hy
  let F := Function.uncurry (f k)
  let A := fderiv ℝ F x
  let B : ℝ := 1 + ‖x.2‖ + ‖y.2‖
  have hscalar : ∀ z ∈ segment ℝ x y, ‖z.1 - s‖ < r := by
    intro z hz
    simp only [← dist_eq_norm, ← Metric.mem_ball] at hx hy ⊢
    exact (convex_ball s r).segment_subset hx hy (Prod.segment_subset x y hz).1
  have hrow : ∀ z ∈ segment ℝ x y, ‖z.2‖ ≤ ‖x.2‖ + ‖y.2‖ := by
    intro z hz
    rw [← mem_closedBall_zero_iff]
    exact (convex_closedBall (0 : Vec k) (‖x.2‖ + ‖y.2‖)).segment_subset
      (mem_closedBall_zero_iff.mpr (le_add_of_nonneg_right (norm_nonneg _)))
      (mem_closedBall_zero_iff.mpr (le_add_of_nonneg_left (norm_nonneg _)))
      (Prod.segment_subset x y hz).2
  have hder : ∀ z ∈ segment ℝ x y,
      HasFDerivWithinAt (fun w => F w - A w) (fderiv ℝ F z - A) (segment ℝ x y) z := by
    intro z hz
    exact ((hreg z x (hscalar z hz) hx).1.hasFDerivAt.sub A.hasFDerivAt).hasFDerivWithinAt
  have hbound : ∀ z ∈ segment ℝ x y,
      ‖fderiv ℝ F z - A‖ ≤ (|C| * 2 ^ q) * B ^ q * ‖y - x‖ := by
    intro z hz
    calc
      ‖fderiv ℝ F z - A‖ ≤ C * (1 + ‖z.2‖ + ‖x.2‖) ^ q * ‖z - x‖ :=
        (hreg z x (hscalar z hz) hx).2
      _ ≤ |C| * (2 * B) ^ q * ‖y - x‖ := by
        gcongr
        · exact le_abs_self C
        · dsimp [B]
          linarith [hrow z hz, norm_nonneg y.2]
        · exact norm_sub_le_of_mem_segment hz
      _ = _ := by rw [mul_pow, ← mul_assoc]
  have hm := (convex_segment x y).norm_image_sub_le_of_norm_hasFDerivWithin_le
    hder hbound (left_mem_segment ℝ x y) (right_mem_segment ℝ x y)
  change |F y - F x - A (y - x)| ≤ (|C| * 2 ^ q) * B ^ q * ‖y - x‖ ^ 2
  have hsub : F y - F x - A (y - x) = (F y - A y) - (F x - A x) := by
    rw [map_sub]
    ring
  rw [hsub, ← Real.norm_eq_abs, pow_two, ← mul_assoc]
  exact hm

/-- P420 Astra §2, weighted row Taylor induction (L, research); P423 fixes matrices, not moving inputs.
An earlier normalized error bounds its sup norm at a cost √n; localize the scalar parameter
and apply weighted C¹,¹ at the base row plus tangent, spending arbitrarily small powers of n. -/
lemma input_rate {p : Tape} {h : Param p} (hm : SlowMax p) (hh : RootTight p h)
    (ht : RowTaylor p.φ) (j : Fin p.K) (ih : ∀ k < j, ColumnRate p h (ansCol p k)) :
    ColumnRate p h (inputCol p j) := by
  sorry

/-- P420 Astra §2, matrix Taylor induction (S); P422 never skips a live zero pivot.
The remainder of a linear query is the very same initial matrix (or transpose) on the input
remainder; apply Stab.opNormBoundC_eight, also for the transposed normalized matrix. -/
lemma matrix_rate {p : Tape} {h : Param p} (j : Fin p.K)
    (hin : ColumnRate p h (inputCol p j)) : ColumnRate p h (ansCol p j) := by
  sorry

/-- P420 Astra §2, averaged Taylor remainder (M); initialization-dependent h is allowed.
Use weighted Taylor on ψ with all column remainders and average the result via Cauchy–Schwarz.
This controls the actual error, stronger than VectorDelta's distributional delta theorem. -/
lemma average_error {p : Tape} {h : Param p} (hm : SlowMax p) (hh : RootTight p h)
    (ht : RowTaylor p.ψ) (hcol : ∀ j, ColumnRate p h (ansCol p j)) :
    InProbTo p.law (fun n W => Real.sqrt n *
      ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv (jac p n W) (h n W)‖) 0 := by
  sorry

def Responds (p : Tape) (D : Mat p.K) : Prop :=
  ∀ h : Param p, RootTight p h → InProbTo p.law (fun n W => Real.sqrt n *
    ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv D (h n W)‖) 0

/-- Nonnegative errors have only an upper tail. -/
private lemma inProbTo_zero_iff_toZeroAbove {p : Tape} {X : ∀ n, p.Draw n → ℝ}
    (hX : ∀ n W, 0 ≤ X n W) : InProbTo p.law X 0 ↔ GenX.ToZeroAbove X p.law := by
  simp only [InProbTo, GenX.ToZeroAbove, sub_zero,
    show ∀ n W, |X n W| = X n W from fun n W => abs_of_nonneg (hX n W)]

/-- P420 Astra §2, Slutsky on tangent coefficients (S); P423 fixed-matrix derivative.
An o_p(1) Jacobian error times a tight rescaled shift vanishes jointly;
no independent copy of the Jacobian or shift is introduced. -/
lemma replace_jac {p : Tape} {D : Mat p.K} (hD : JacLimit p D)
    {h : Param p} (hh : RootTight p h)
    (he : InProbTo p.law (fun n W => Real.sqrt n *
      ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv (jac p n W) (h n W)‖) 0) :
    InProbTo p.law (fun n W => Real.sqrt n *
      ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv D (h n W)‖) 0 := by
  let J := jac p
  let Δ := fun n W => ∑ j, ∑ a, |J n W j a - D j a|
  have hΔ (n : ℕ) (W : p.Draw n) : 0 ≤ Δ n W := by
    dsimp [Δ]
    positivity
  have hentry (j a : Fin p.K) : CvP p.law (fun n W => |J n W j a - D j a|) 0 := by
    have hja : CvP p.law (fun n W => J n W j a) (D j a) := hD.2 j a
    simpa only [sub_self, abs_zero] using
      hja.comp (fun z => |z - D j a|) (continuous_abs.comp (continuous_id.sub continuous_const)).continuousAt
  have hsum : CvP p.law Δ 0 := by
    simpa only [Finset.sum_const_zero] using
      CvP.finset_sum Finset.univ (fun j _ => CvP.finset_sum Finset.univ (fun a _ => hentry j a))
  have hz := (inProbTo_zero_iff_toZeroAbove hΔ).mp hsum
  let E := fun n W => p.atParam n W (p.star + h n W) - p.fixed n W
  let err := fun (n : ℕ) W => Real.sqrt n * ‖E n W - mv (J n W) (h n W)‖
  have hnonneg (n : ℕ) (W : p.Draw n) : 0 ≤ err n W :=
    mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)
  have herr := (inProbTo_zero_iff_toZeroAbove hnonneg).mp he
  have htotal := GenX.toZeroAbove_add herr (GenX.toZeroAbove_mul_bdd hz hΔ hh)
  change InProbTo p.law (fun n W => Real.sqrt n * ‖E n W - mv D (h n W)‖) 0
  refine (inProbTo_zero_iff_toZeroAbove (fun _ _ =>
    mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))).mpr ?_
  intro ε hε
  refine Stab.tendsto_measure_zero_of_subset' (fun n W hW => ?_) (htotal ε hε)
  have hle : ‖E n W - mv D (h n W)‖ ≤ ‖E n W - mv (J n W) (h n W)‖ + Δ n W * ‖h n W‖ := by
    calc
      _ ≤ ‖E n W - mv (J n W) (h n W)‖ + ‖mv (J n W) (h n W) - mv D (h n W)‖ := by
        simpa only [dist_eq_norm] using dist_triangle (E n W) (mv (J n W) (h n W)) (mv D (h n W))
      _ ≤ _ := by
        apply add_le_add_right
        exact (congrArg norm (mv_sub_left (J n W) D (h n W))).le.trans
          (norm_mv_le (fun j a => J n W j a - D j a) (h n W))
  have hW' : ε ≤ Real.sqrt n * ‖E n W - mv D (h n W)‖ := hW
  apply hW'.trans
  calc
    _ ≤ Real.sqrt n * (‖E n W - mv (J n W) (h n W)‖ + Δ n W * ‖h n W‖) :=
      mul_le_mul_of_nonneg_left hle (Real.sqrt_nonneg _)
    _ = _ := by
      dsimp [err]
      ring

def Causal (p : Tape) : Prop :=
  (∀ n W j (s t : Vec p.K), (∀ a < j, s a = t a) → p.atParam n W s j = p.atParam n W t j) ∧
  (∀ n W, p.live n W = p.atParam n W (p.live n W))

/-- P420 Astra scalar recursion before (7) (M); no pivot assumption.
Restrict momF and gvarsT to each chronological prefix; replaying the executed scalar
values as parameters reproduces exactly the same columns and moments on W. -/
lemma causal (p : Tape) : Causal p := by
  sorry

/-- P420 Astra (7), tightness bootstrap (M); no independence hypothesis.
Use zero-padded shifts supported below j and induction on j, starting with tight frozen noise.
Causality makes the j-th response unchanged by the padding. -/
lemma live_tight {p : Tape} {R D : Mat p.K} (hc : Causal p) (hr : Responds p D)
    (hf : InLawTo p.law (p.fine p.fixed) (gaussLaw R)) :
    RootTight p (fun n W => p.live n W - p.star) := by
  sorry

/-- The inverse of 1-D for a strictly lower triangular D (empty matrix allowed). -/
def resolve {k : ℕ} (D : Mat k) : Mat k := ∑ j : Fin k, D ^ (j : ℕ)

/-- P420 Astra (7), triangular substitution (M); keep the joint field.
Apply the same-W Taylor formula at the live shift. Since D^K = 0, the finite geometric
sum sends the centered frozen vector to the centered live vector up to o_p(1). -/
lemma feedback_error {p : Tape} {D : Mat p.K} (hD : JacLimit p D) (hc : Causal p)
    (hr : Responds p D) (ht : RootTight p (fun n W => p.live n W - p.star)) :
    InProbTo p.law (fun n W =>
      ‖p.fine p.live n W - mv (resolve D) (p.fine p.fixed n W)‖) 0 := by
  sorry

/-- P420 Astra (7), pushforward and Slutsky (M); singular covariance allowed.
Use the varying-space Slutsky theorem in VectorDelta, the bounded-continuous-test bridge,
and gaussLaw's linear image formula, checking live measurability by program recursion. -/
lemma feedback_law {p : Tape} {R L : Mat p.K}
    (hf : InLawTo p.law (p.fine p.fixed) (gaussLaw R))
    (he : InProbTo p.law (fun n W => ‖p.fine p.live n W - mv L (p.fine p.fixed n W)‖) 0) :
    InLawTo p.law (p.fine p.live) (gaussLaw (L * R)) := by
  sorry

end Restoration
open Restoration

/-- P420 Astra §2 (7), scalar restoration (S, assembly).
Differentiate the executed scalar response, never a pseudoinverse at a rank change;
apply the triangular transform to the single, joint frozen Gaussian. -/
theorem live_clt (p : Tape) : ∃ R, InLawTo p.law (p.fine p.live) (gaussLaw R) := by
  obtain ⟨R, hf⟩ := fixed_clt p
  obtain ⟨d, hd⟩ := encode_tangent p
  obtain ⟨Z, hg⟩ := dual_good d
  obtain ⟨D, hD⟩ := tangent_lln hd hg
  have hm := tangent_max hd hg
  have hr : Responds p D := by
    intro h hh
    have hc : ∀ j, ColumnRate p h (ansCol p j) := by
      intro j
      induction j using WellFoundedLT.induction with
      | _ j ih => exact matrix_rate j (input_rate hm hh (weighted_taylor p.regφ) j ih)
    exact replace_jac hD hh (average_error hm hh (weighted_taylor p.regψ) hc)
  have hc := causal p
  exact ⟨_, feedback_law hf (feedback_error hD hc hr (live_tight hc hr hf))⟩

end TensorEngine.TopKLimit.B6
