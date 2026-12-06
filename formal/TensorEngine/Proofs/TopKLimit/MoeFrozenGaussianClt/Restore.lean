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
  sorry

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

/-- P420 Astra §2, Slutsky on tangent coefficients (S); P423 fixed-matrix derivative.
An o_p(1) Jacobian error times a tight rescaled shift vanishes jointly;
no independent copy of the Jacobian or shift is introduced. -/
lemma replace_jac {p : Tape} {D : Mat p.K} (hD : JacLimit p D)
    {h : Param p} (hh : RootTight p h)
    (he : InProbTo p.law (fun n W => Real.sqrt n *
      ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv (jac p n W) (h n W)‖) 0) :
    InProbTo p.law (fun n W => Real.sqrt n *
      ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv D (h n W)‖) 0 := by
  sorry

def Causal (p : Tape) : Prop :=
  (∀ n W j (s t : Vec p.K), (∀ a < j, s a = t a) → p.atParam n W s j = p.atParam n W t j) ∧
  (∀ n W, p.live n W = p.atParam n W (p.live n W))

/-- P420 Astra scalar recursion before (7) (M); no pivot assumption.
Restrict momF and gvarsT to each chronological prefix; replaying the executed scalar
values as parameters reproduces exactly the same columns and moments on W. -/
lemma causal (p : Tape) : Causal p := by
  sorry

local instance (p : Tape) (n : ℕ) : IsProbabilityMeasure (p.law n) := by
  unfold Tape.law
  infer_instance

private lemma continuous_mv {k : ℕ} (R : Mat k) : Continuous (mv R) :=
  continuous_const.matrix_mulVec continuous_id

/-- View the Gaussian test limit on the standard Gaussian sample space. -/
private lemma inLawTo_gaussLaw_iff {p : Tape} {v : Param p} {R : Mat p.K} :
    InLawTo p.law v (gaussLaw R) ↔
      TendstoInDistribution v atTop (mv R) p.law (stdG (Fin p.K)) := by
  have hm := (continuous_mv R).measurable.aemeasurable (μ := stdG (Fin p.K))
  have hi (g : Vec p.K → ℝ) (hg : Continuous g) :
      (∫ x, g x ∂gaussLaw R) = ∫ ξ, g (mv R ξ) ∂stdG (Fin p.K) :=
    integral_map hm hg.aestronglyMeasurable
  constructor
  · intro ⟨hv, ht⟩
    apply (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ hv hm).2
    intro g
    rw [← hi g g.continuous]
    exact ht g g.continuous ⟨‖g‖, fun x => by
      simpa only [Real.norm_eq_abs] using g.norm_coe_le_norm x⟩
  · intro h
    refine ⟨h.forall_aemeasurable, ?_⟩
    intro g hg ⟨C, hC⟩
    let f : BoundedContinuousFunction (Vec p.K) ℝ := BoundedContinuousFunction.mkOfBound ⟨g, hg⟩ (C + C)
      (fun x y => (Real.dist_eq _ _).trans_le ((abs_sub _ _).trans (add_le_add (hC x) (hC y))))
    rw [hi g hg]
    exact (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
      h.forall_aemeasurable hm).1 h f

/-- Closed norm tails of the limiting law control the eventual tails of the sequence. -/
private lemma tight_of_gaussLaw {p : Tape} {v : Param p} {R : Mat p.K}
    (h : InLawTo p.law v (gaussLaw R)) : Tight p.law (fun n W => ‖v n W‖) := by
  have hw := inLawTo_gaussLaw_iff.mp h
  let E (j : ℕ) : Set (Vec p.K) := {x | (j : ℝ) ≤ ‖x‖}
  have hclosed (j : ℕ) : IsClosed (E j) := isClosed_le continuous_const continuous_norm
  have hanti : Antitone E := fun i j hij x hx => (Nat.cast_le.mpr hij : (i : ℝ) ≤ j).trans hx
  have hempty : (⋂ j, E j) = ∅ := by
    ext x
    simp only [Set.mem_iInter, E, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
    intro hx
    obtain ⟨j, hj⟩ := exists_nat_gt ‖x‖
    exact (not_le_of_gt hj) (hx j)
  let ν := (stdG (Fin p.K)).map (mv R)
  have : IsProbabilityMeasure ν := by
    dsimp only [ν]
    infer_instance
  have ht := tendsto_measure_iInter_atTop (μ := ν)
    (fun j => (hclosed j).measurableSet.nullMeasurableSet) hanti ⟨0, measure_ne_top _ _⟩
  rw [hempty, measure_empty] at ht
  intro δ hδ
  obtain ⟨j, hj⟩ := (ht.eventually (gt_mem_nhds hδ)).exists
  have hls := ProbabilityMeasure.limsup_measure_closed_le_of_tendsto hw.tendsto (hclosed j)
  have hev : ∀ᶠ n in atTop, (p.law n).map (v n) (E j) < δ :=
    eventually_lt_of_limsup_lt (hls.trans_lt hj)
  refine ⟨j, hev.mono fun n hn => ?_⟩
  rw [Measure.map_apply_of_aemeasurable (h.1 n) (hclosed j).measurableSet] at hn
  exact (measure_mono (fun W (hW : (j : ℝ) < ‖v n W‖) => hW.le)).trans hn.le

private lemma rootTight_of_coordinates {p : Tape} {h : Param p}
    (hh : ∀ a, Tight p.law (fun n W => Real.sqrt n * |h n W a|)) : RootTight p h := by
  have hs := Tight.sum Finset.univ (fun a _ => hh a)
  refine Tight.mono (Eventually.of_forall fun n W => ?_) hs
  rw [← Real.norm_of_nonneg (Real.sqrt_nonneg n), ← norm_smul]
  refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun a _ => by positivity)).2 fun a => ?_
  simpa only [Pi.smul_apply, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (Real.sqrt_nonneg n)] using
    (Finset.single_le_sum (f := fun b => Real.sqrt n * |h n W b|)
      (fun b _ => by positivity) (Finset.mem_univ a))

/-- P420 Astra (7), tightness bootstrap (M); no independence hypothesis.
Use zero-padded shifts supported below j and induction on j, starting with tight frozen noise.
Causality makes the j-th response unchanged by the padding. -/
lemma live_tight {p : Tape} {R D : Mat p.K} (hc : Causal p) (hr : Responds p D)
    (hf : InLawTo p.law (p.fine p.fixed) (gaussLaw R)) :
    RootTight p (fun n W => p.live n W - p.star) := by
  let u : Param p := fun n W => p.live n W - p.star
  have hfixed := tight_of_gaussLaw hf
  suffices hu : ∀ j, Tight p.law (fun n W => Real.sqrt n * |u n W j|) by
    exact rootTight_of_coordinates hu
  intro j
  induction j using WellFoundedLT.induction with
  | _ j ih =>
    let h : Param p := fun n W a => if a < j then u n W a else 0
    have hh : RootTight p h := rootTight_of_coordinates fun a => by
      by_cases ha : a < j
      · simpa only [h, ite_eq_left ha] using ih a ha
      · simpa only [h, ite_eq_right ha, abs_zero, mul_zero] using
          (tight_const (μ := p.law) 0)
    let e : Param p := fun n W =>
      p.atParam n W (p.star + h n W) - p.fixed n W - mv D (h n W)
    have hprob : InProbTo p.law (fun n W => Real.sqrt n * ‖e n W‖) 0 := hr h hh
    have herr : Tight p.law (fun n W => Real.sqrt n * ‖e n W‖) := by
      intro δ hδ
      refine ⟨1, ?_⟩
      filter_upwards [(tendsto_order.1 (hprob 1 one_pos)).2 δ hδ] with n hn
      refine (measure_mono fun W (hW : 1 < Real.sqrt n * ‖e n W‖) => ?_).trans hn.le
      simpa only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))]
        using hW.le
    let C : ℝ := ∑ a, |D j a|
    have hC : 0 ≤ C := Finset.sum_nonneg fun _ _ => abs_nonneg _
    refine Tight.mono (Eventually.of_forall fun n W => ?_) ((hfixed.add (hh.const_mul hC)).add herr)
    have hread : p.atParam n W (p.star + h n W) j = p.live n W j := by
      rw [hc.1 n W j _ (p.live n W), ← hc.2 n W]
      intro a ha
      simp only [Pi.add_apply, h, ite_eq_left ha, u, Pi.sub_apply]
      ring
    have hlinear : |mv D (h n W) j| ≤ C * ‖h n W‖ := by
      unfold mv C
      rw [Finset.sum_mul]
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => ?_)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (norm_le_pi_norm (h n W) a) (abs_nonneg _)
    have hcoord : u n W j =
        (p.fixed n W j - p.star j) + mv D (h n W) j + e n W j := by
      simp only [e, Pi.sub_apply, hread, u]
      ring
    calc
      Real.sqrt n * |u n W j| ≤
          Real.sqrt n * (|p.fixed n W j - p.star j| + |mv D (h n W) j| + |e n W j|) := by
        rw [hcoord]
        exact mul_le_mul_of_nonneg_left
          ((abs_add_le _ _).trans (add_le_add_left (abs_add_le _ _) _)) (Real.sqrt_nonneg _)
      _ ≤ ‖p.fine p.fixed n W‖ + C * (Real.sqrt n * ‖h n W‖) + Real.sqrt n * ‖e n W‖ := by
        rw [mul_add, mul_add, mul_left_comm C]
        refine add_le_add (add_le_add ?_ (mul_le_mul_of_nonneg_left hlinear (Real.sqrt_nonneg _)))
          (mul_le_mul_of_nonneg_left (norm_le_pi_norm (e n W) j) (Real.sqrt_nonneg _))
        simpa only [Real.norm_eq_abs, Tape.fine, abs_mul, abs_of_nonneg (Real.sqrt_nonneg n)] using
          norm_le_pi_norm (p.fine p.fixed n W) j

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

private lemma measurable_regular {f : Slot} (hf : Regular f) (k : ℕ) :
    Measurable (Function.uncurry (f k)) := by
  apply Continuous.measurable
  apply continuous_iff_continuousAt.2
  intro x
  obtain ⟨r, hr, C, q, h⟩ := hf k x.1
  have hx : ‖x.1 - x.1‖ < r := by simpa only [sub_self, norm_zero] using hr
  exact (h x x hx hx).1.continuousAt

/-- Measurable slots give measurable readouts after executing the whole tape. -/
private lemma measurable_readouts (p : Tape) {φ ψ : Slot}
    (hφ : ∀ k, Measurable (Function.uncurry (φ k)))
    (hψ : ∀ k, Measurable (Function.uncurry (ψ k))) (n : ℕ) :
    Measurable (fun (W : p.Draw n) (j : Fin p.K) =>
      GenX.momF ψ (GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) φ ψ) n p.K W) j) := by
  refine measurable_pi_iff.2 fun j => (GenX.measurable_momF_of_meas hψ j).comp ?_
  exact GenX.measurable_gvarsTM p.mat p.tr _ (GenX.meas_xM_of_meas _ hφ hψ) p.K

private lemma measurable_fine {p : Tape} {v : Param p} {n : ℕ} (hv : Measurable (v n)) :
    Measurable (p.fine v n) :=
  measurable_pi_iff.2 fun j =>
    (((measurable_pi_apply j).comp hv).sub_const (p.star j)).const_mul (Real.sqrt n)

/-- P420 Astra (7), pushforward and Slutsky (M); singular covariance allowed.
Use the varying-space Slutsky theorem in VectorDelta, the bounded-continuous-test bridge,
and gaussLaw's linear image formula, checking live measurability by program recursion. -/
lemma feedback_law {p : Tape} {R L : Mat p.K}
    (hf : InLawTo p.law (p.fine p.fixed) (gaussLaw R))
    (he : InProbTo p.law (fun n W => ‖p.fine p.live n W - mv L (p.fine p.fixed n W)‖) 0) :
    InLawTo p.law (p.fine p.live) (gaussLaw (L * R)) := by
  have hmLive (n : ℕ) : Measurable (p.fine p.live n) :=
    measurable_fine (measurable_readouts p (measurable_regular p.regφ) (measurable_regular p.regψ) n)
  have hclamp {f : Slot} (hf : Regular f) (k : ℕ) :
      Measurable (Function.uncurry (p.clamp f p.star k)) :=
    (measurable_regular hf k).comp (measurable_const.prodMk measurable_snd)
  have hmFixed (n : ℕ) : Measurable (p.fine p.fixed n) :=
    measurable_fine (measurable_readouts p (hclamp p.regφ) (hclamp p.regψ) n)
  let e : Param p := fun n W => p.fine p.live n W - mv L (p.fine p.fixed n W)
  have hm (n : ℕ) : Measurable (e n) :=
    (hmLive n).sub ((continuous_mv L).measurable.comp (hmFixed n))
  have hzero : CLT.CvPDist p.law e 0 := by
    intro ε hε
    simpa only [dist_zero_right, sub_zero, abs_norm, e] using he ε hε
  have hs := CLT.varying_continuous_comp_prodMk_cvpDist (inLawTo_gaussLaw_iff.mp hf) hm hzero
    (g := fun z : Vec p.K × Vec p.K => mv L z.1 + z.2)
    (((continuous_mv L).comp continuous_fst).add continuous_snd)
  have hjoin (n : ℕ) (W : p.Draw n) : mv L (p.fine p.fixed n W) + e n W = p.fine p.live n W := by
    dsimp only [e]
    abel
  have hlim (ξ : Vec p.K) : mv L (mv R ξ) = mv (L * R) ξ :=
    Matrix.mulVec_mulVec ξ L R
  apply inLawTo_gaussLaw_iff.mpr
  simpa only [hjoin, add_zero, hlim] using hs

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
