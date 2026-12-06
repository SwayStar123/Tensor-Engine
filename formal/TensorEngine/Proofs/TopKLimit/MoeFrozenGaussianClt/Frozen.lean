import Mathlib.Tactic.DeriveFintype
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Core
import TensorEngine.Proofs.Blocks.GaussRows

/-!
Scalar-*clamped* program on the common iid innovation array. Instead of differentiating an
unrolled V-statistic in pinned rows, keep the finite-dimensional conditioning coefficients as
state. Then P420 astra (5) is just the plug-in expansion of ONE empirical average per stage.
The state includes the empirical projection onto previously revealed transpose directions.
The population and sample use exactly the same GenX slots and matrix labels.
-/

open MeasureTheory ProbabilityTheory Filter Topology
open scoped MatrixOrder Matrix.Norms.L2Operator
noncomputable section

namespace TensorEngine.TopKLimit.B6
open Programs

abbrev Rows (d n : ℕ) := Fin n → Vec d
abbrev rowLaw (d n : ℕ) := Limits.weightLaw n d

def avg {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] {d n : ℕ}
    (f : Vec d → V) (E : Rows d n) : V := (n : ℝ)⁻¹ • ∑ i, f (E i)

/-- A *same-array* expansion; not merely a CLT for each coordinate. -/
def HasInfluence {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] [MeasurableSpace V]
    (d : ℕ) (X : ∀ n, Rows d n → V) (x : V) (u : Vec d → V) : Prop :=
  (∀ n, Measurable (X n)) ∧ Measurable u ∧ MemLp u 2 (stdPi d) ∧
    (∫ z, u z ∂stdPi d) = 0 ∧ InProbTo (rowLaw d)
      (fun n E => Real.sqrt n * ‖X n E - x - avg u E‖) 0

def Linearized {V : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] [MeasurableSpace V]
    (d : ℕ) (X : ∀ n, Rows d n → V) (x : V) : Prop :=
  ∃ u, HasInfluence d X x u

section Delta
variable {d : ℕ} {V H : Type} [NormedAddCommGroup V] [NormedSpace ℝ V]
  [MeasurableSpace V] [BorelSpace V] [FiniteDimensional ℝ V]
  [NormedAddCommGroup H] [NormedSpace ℝ H] [MeasurableSpace H] [BorelSpace H]
  [FiniteDimensional ℝ H]

/-- At the center x only, uniform in the probe row z (but with polynomial envelope in z).
The derivative includes every occurrence of the old conditioning parameters in the row map. -/
def ProbeTaylor (f : V → Vec d → H) (x : V) : Prop :=
  Measurable (Function.uncurry f) ∧ ∃ D : Vec d → V →L[ℝ] H, Measurable D ∧
    ∃ C : ℝ, ∃ q : ℕ, ∃ r > 0, ∀ z,
    ‖f x z‖ + ‖D z‖ ≤ C * (1 + ‖z‖)^q ∧
    ∀ h : V, ‖h‖ < r → ‖f (x+h) z - f x z - D z h‖ ≤ C * (1 + ‖z‖)^q * ‖h‖^2

def appendIF (f : V → Vec d → H) (x : V) (u : Vec d → V) (z : Vec d) : V × H :=
  (u z, f x z - (∫ w, f x w ∂stdPi d) +
    ∫ w, (fderiv ℝ (fun t => f t w) x) (u z) ∂stdPi d)

/-- P420 astra (5)-(6) [M; P423 fixed probe]. Append a row average at the *random* old parameters.
Its influence is the centered fixed probe plus the expected parameter derivative times the old influence. -/
lemma append_average {X : ∀ n, Rows d n → V} {x : V} {u : Vec d → V}
    (hu : HasInfluence d X x u) {f : V → Vec d → H} (hf : ProbeTaylor f x) :
    HasInfluence d (fun n E => (X n E, avg (f (X n E)) E))
      (x, ∫ z, f x z ∂stdPi d) (appendIF f x u) := by
  sorry

/-- P420 astra (6) [M; P422 positive-pivot localization]. Postcompose in a smooth chart;
a different measurable implementation on events of vanishing probability has the same expansion. -/
lemma apply_chart {X : ∀ n, Rows d n → V} {x : V} (hx : Linearized d X x)
    {g : V → H} (hg : DifferentiableAt ℝ g x) {Y : ∀ n, Rows d n → H}
    (hm : ∀ n, Measurable (Y n))
    (he : Tendsto (fun n => rowLaw d n {E | Y n E ≠ g (X n E)}) atTop (𝓝 0)) :
    Linearized d Y (g x) := by
  sorry
end Delta

namespace Clamp
variable (p : Tape)
abbrev F := p.clamp p.φ p.star
abbrev S := p.clamp p.ψ p.star

/-- P420 astra §2 [S; P422]. C11 with polynomial weight gives pseudo-Lipschitz rows at each
fixed scalar argument. The clamped map ignores its first vector, including on padding slots. -/
lemma jointPL (f : Slot) (hf : Regular f) : GenX.JointPL (p.clamp f p.star) := by
  sorry

def center (k : ℕ) : GenX.ParG k :=
  GenX.thetaStarG p.mat p.tr (fun _ => 1) (F p) (S p) p.K k

def seedPrefix {d : ℕ} (k : ℕ) (z : Vec d) : Vec k := fun i => eg z i

def coeff (k n : ℕ) (E : Rows p.K n) : GenX.ParG k :=
  GenX.thetaHatG p.mat p.tr (fun _ => 1) (F p) (S p) p.K k (fun i => seedPrefix k (E i))

/-- The mask is indexed by the very population pivot of `exact_of_momentFree`, not an
independently specified matrix inverse or pivot guessed from the live MoE. -/
def pivot (u : ℕ) : ℝ :=
  cholRec (cls p.mat p.tr) (GenX.gramG p.mat p.tr (fun _ => 1) (F p) u (center p u)) u u

/-- P420 astra (4) [S; P422 zero-pivot identification]. At the clamped program's own `thetaStarG`,
a zero Cholesky diagonal forces the corresponding executed residual to vanish for *every* draw.
Use `exact_of_momentFree` and `empPivot_eq_zero_of_rel`; this includes last uses of a matrix. -/
lemma discarded_exact {u : ℕ} (hu : u < p.K) (h0 : pivot p u = 0)
    (n : ℕ) (W : p.Draw n) :
    GenX.empPivot p.mat p.tr (fun _ => 1) (F p) (S p) n u W = 0 := by
  sorry

/-- All raw averages needed for a GenX parameter row, including *both* transpose corrections. -/
inductive Probe (k : ℕ)
  | gram (a b : Fin (k+1))
  | noise (t : Fin k)
  | ansIn (t : Fin k)
  | ansDir (t u : Fin k)
  | moment
  deriving DecidableEq, Fintype

def probes (k : ℕ) (θ : GenX.ParG k) (z : Vec p.K) : Probe k → ℝ :=
  let v := seedPrefix k z
  let st := GenX.stG p.mat p.tr (fun _ => 1) (F p) k θ v
  let x := fun a => GenX.inpM (fun _ => 1) (F p) θ k a (fun j => st j 0)
  let a := GenX.aRow p.mat p.tr θ st (eg v)
  fun
  | .gram i j => x i * x j
  | .noise t => sg st 1 t * eg z k
  | .ansIn t => a t * x k
  | .ansDir t u => a t * sg st 1 u
  | .moment => S p k (fun i => GenX.pg θ 4 i i) (fun i => st i 0)

/-- P420 astra (4)-(6) [M; P423 fixed-probe qualification]. With seeds fixed, expand all row
products jointly in θ, including the direction row in the projection. No "moving L is constant" rule. -/
lemma probes_regular {k : ℕ} (hk : k < p.K) : ProbeTaylor (probes p k) (center p k) := by
  sorry

def gramOf {k : ℕ} (b : Probe k → ℝ) (i j : ℕ) : ℝ :=
  if hi : i < k+1 then if hj : j < k+1 then b (.gram ⟨i,hi⟩ ⟨j,hj⟩) else 0 else 0

/-- A fixed-rank chart agrees with the unmodified Cholesky computation on its rank stratum. -/
def MaskOK (k : ℕ) (b : Probe k → ℝ) : Prop :=
  ∀ u ≤ k, pivot p u = 0 → cholRec (cls p.mat p.tr) (gramOf b) u u = 0

/-- P420 astra (4) [M; P422]. Identify the raw Gram at the resampled empirical parameters with
the executed input Gram in law (`rowPivot_measure`); the deterministic frozen mask is valid a.s. -/
lemma mask_ae {k : ℕ} (hk : k < p.K)
    (hz : ∀ u < p.K, pivot p u = 0 → ∀ n (W : p.Draw n),
      GenX.empPivot p.mat p.tr (fun _ => 1) (F p) (S p) n u W = 0) (n : ℕ) :
    ∀ᵐ E ∂rowLaw p.K n, MaskOK p k (avg (probes p k (coeff p k n E)) E) := by
  sorry

def popStats (k : ℕ) := ∫ z, probes p k (center p k) z ∂stdPi p.K

def HasCholChart (k : ℕ) : Prop :=
  ∃ L : (Probe k → ℝ) → Fin (k+1) → Fin (k+1) → ℝ,
      DifferentiableAt ℝ L (popStats p k) ∧
      (∀ᶠ b in 𝓝 (popStats p k), MaskOK p k b → ∀ i j,
        L b i j = cholRec (cls p.mat p.tr) (gramOf b) i j) ∧ MaskOK p k (popStats p k)

/-- P420 astra (4) [M; P422]. Smooth extension of the Cholesky table at the population probes.
Force a discarded diagonal and its column to constant zero; sqrt and inverse on retained pivots are smooth. -/
lemma chol_chart {k : ℕ} (hk : k < p.K) :
    HasCholChart p k := by
  sorry

def statsPair (k n : ℕ) (E : Rows p.K n) :=
  (coeff p k n E, avg (probes p k (coeff p k n E)) E)

/-- P420 astra (3)-(4) [M; P422/P423]. Assemble newRowHat from its raw means and masked Cholesky;
a zero reciprocal slot must itself be masked. Equality uses concentration near the center and exact zero pivots. -/
lemma next_chart {k : ℕ} (hk : k < p.K)
    (hi : Linearized p.K (statsPair p k) (center p k, popStats p k))
    (hm : ∀ n, ∀ᵐ E ∂rowLaw p.K n, MaskOK p k (statsPair p k n E).2)
    (hc : HasCholChart p k) :
    ∃ G : GenX.ParG k × (Probe k → ℝ) → GenX.ParG (k+1),
      DifferentiableAt ℝ G (center p k, popStats p k) ∧
      G (center p k, popStats p k) = center p (k+1) ∧
      Tendsto (fun n => rowLaw p.K n {E | coeff p (k+1) n E ≠ G (statsPair p k n E)}) atTop (𝓝 0) := by
  sorry

/-- P420 astra (3) [S; unrestricted ranks]. Coefficients of the clamped row map are measurable:
use measurability of thetaHatG and restriction to the first k seed coordinates. -/
lemma coeff_measurable (k n : ℕ) : Measurable (coeff p k n) := by
  sorry

/-- P420 astra (3)-(6) [S; P422, P423]. Append the joint raw means, then apply
the masked coefficient chart to form growP θ (newRowHat ...), including the projection slot. -/
theorem coeff_succ {k : ℕ} (hk : k < p.K)
    (hi : Linearized p.K (coeff p k) (center p k)) :
    Linearized p.K (coeff p (k+1)) (center p (k+1)) := by
  obtain ⟨u, hu⟩ := hi
  have ha : Linearized p.K (statsPair p k) (center p k, popStats p k) :=
    ⟨_, append_average hu (probes_regular p hk)⟩
  obtain ⟨G, hG, h0, he⟩ := next_chart p hk ha
    (mask_ae p hk (fun _ hu hz => discarded_exact p hu hz)) (chol_chart p hk)
  rw [← h0]
  exact apply_chart ha hG (coeff_measurable p (k+1)) he

/-- P420 astra (6) [S; neither repair]. The stage-zero parameter table is the unique empty array.
Its influence and same-array error are identically zero at every width. -/
lemma coeff_zero : Linearized p.K (coeff p 0) (center p 0) := by
  sorry

/-- P420 astra (6) [S; P422/P423 handled by step]. Empty coefficient table then induct on the
*common* clamped tape, with earlier zero pivots identified before linearizing the next slot. -/
theorem coeff_expansion (k : ℕ) (hk : k ≤ p.K) :
    Linearized p.K (coeff p k) (center p k) := by
  induction k with
  | zero => exact coeff_zero p
  | succ k ih => exact coeff_succ p (Nat.lt_of_succ_le hk) (ih (Nat.le_of_succ_le hk))

def stored (n : ℕ) (E : Rows p.K n) : Vec p.K :=
  fun j => GenX.pg (coeff p p.K n E) 4 j j

/-- P420 astra (3) [S; P422 identification]. Read the stored diagonal using `momF_resGenM`:
`fibreG` / `resampleGen_joint` give the law for the *whole* clamped tape, not just its individual slots. -/
lemma fixed_law (n : ℕ) : (p.law n).map (p.fixed n) =
    (rowLaw p.K n).map (stored p n) := by
  sorry

/-- P420 astra §2 [S; P422 identification]. Clamping both inputs and tests to momStar leaves
population parameters unchanged through K (`thetaStarG_congr_at`, `pg_star4_eq`). -/
lemma fixed_center (j : Fin p.K) : GenX.pg (center p p.K) 4 j j = p.star j := by
  sorry

/-- P420 astra (6) [S; both repairs upstream]. Extract the stored moments by a fixed linear
projection on the *same* expansion, with their centers identified via the clamped population recursion. -/
lemma stored_expansion (hc : Linearized p.K (coeff p p.K) (center p p.K))
    (hm : ∀ j : Fin p.K, GenX.pg (center p p.K) 4 j j = p.star j) :
    Linearized p.K (stored p) p.star := by
  sorry

/-- The bounded-continuous tests characterize weak convergence of the pushed-forward laws. -/
private lemma inLawTo_iff_distribution {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {P : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (P n)]
    {E : Type*} [TopologicalSpace E] [MeasurableSpace E] [OpensMeasurableSpace E]
    {Y : ∀ n, Ω n → E} {ν : Measure E} [IsProbabilityMeasure ν] :
    InLawTo P Y ν ↔ TendstoInDistribution Y atTop id P ν := by
  constructor
  · rintro ⟨hm, ht⟩
    refine (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ hm aemeasurable_id).2 ?_
    intro g
    apply ht g g.continuous
    refine ⟨dist g 0, fun x => ?_⟩
    simpa [Real.dist_eq] using BoundedContinuousFunction.dist_coe_le_dist (f := g) (g := 0) x
  · intro h
    refine ⟨h.forall_aemeasurable, fun g hg ⟨C, hC⟩ => ?_⟩
    let f : BoundedContinuousFunction E ℝ := BoundedContinuousFunction.mkOfBound ⟨g, hg⟩ (C + C) (fun x y => by
      have h := dist_triangle (g x) 0 (g y)
      have h' : dist (g x) (g y) ≤ |g x| + |g y| := by
        simpa [Real.dist_eq, abs_neg] using h
      exact h'.trans (add_le_add (hC x) (hC y)))
    exact (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
      h.forall_aemeasurable aemeasurable_id).1 h f

/-- The Gaussian with covariance `R Rᵀ`, in ordinary Pi coordinates. -/
private lemma map_multivariateGaussian_factor {j : ℕ} (R : Matrix (Fin j) (Fin j) ℝ) :
    (multivariateGaussian 0 (R * R.transpose)).map (WithLp.ofLp (p := 2)) = gaussLaw R := by
  have hm := (Blocks.matCLM R).continuous.measurable
  rw [← Blocks.rows_gauss, ← Blocks.stdG_map_toLp, Measure.map_map hm (by fun_prop),
    Measure.map_map (by fun_prop) (hm.comp (by fun_prop))]
  rfl

/-- P420 astra (2) [M; neither repair]. Express the joint iid influence limit in ordinary Pi
coordinates and gaussLaw's square-factor convention; use iid_joint_clt and testCov_posSemidef. -/
lemma iid_gauss {d j : ℕ} (u : Vec d → Vec j) (hm : Measurable u)
    (h₂ : MemLp u 2 (stdPi d)) (h₀ : (∫ z, u z ∂stdPi d) = 0) :
    ∃ R : Fin j → Fin j → ℝ,
      InLawTo (rowLaw d) (fun n E => Real.sqrt n • avg u E) (gaussLaw R) := by
  let ψ : Fin j → Vec d → ℝ := fun i z => u z i
  have hmψ (i : Fin j) : Measurable (ψ i) := (measurable_pi_apply i).comp hm
  have h₂ψ (i : Fin j) : MemLp (ψ i) 2 (stdPi d) :=
    h₂.continuousLinearMap_comp (ContinuousLinearMap.proj (R := ℝ) i)
  have h₀ψ (i : Fin j) : (∫ z, ψ i z ∂stdPi d) = 0 := by
    change (∫ z, (ContinuousLinearMap.proj (R := ℝ) i) (u z) ∂stdPi d) = 0
    rw [ContinuousLinearMap.integral_comp_comm _ (h₂.integrable one_le_two), h₀, map_zero]
  let C := CLT.testCov (stdPi d) ψ
  let R := CFC.sqrt C
  have hC : C.PosSemidef := CLT.testCov_posSemidef (stdPi d) h₂ψ
  have hR : R * R.transpose = C := by
    have hs : R.conjTranspose = R := (CFC.sqrt_nonneg C).isSelfAdjoint
    rw [Matrix.conjTranspose_eq_transpose_of_trivial] at hs
    rw [hs]
    exact CFC.sqrt_mul_sqrt_self C hC.nonneg
  have hmap : (multivariateGaussian 0 C).map (WithLp.ofLp (p := 2)) = gaussLaw R :=
    hR ▸ map_multivariateGaussian_factor R
  let : IsProbabilityMeasure (gaussLaw R) := by
    unfold gaussLaw
    infer_instance
  have h := (CLT.iid_joint_clt (stdPi d) hmψ h₂ψ).continuous_comp
    (g := WithLp.ofLp (p := 2)) (by fun_prop)
  have hfl : (fun n (E : Rows d n) => WithLp.ofLp (CLT.jointFluctuation (stdPi d) ψ n E)) =
      (fun (n : ℕ) (E : Rows d n) => Real.sqrt n • avg u E) := by
    funext n E i
    change CLT.fluctuation (stdPi d) (ψ i) n E = (Real.sqrt n • avg u E) i
    rw [CLT.fluctuation_eq_sqrt_mean, h₀ψ, sub_zero]
    simp only [avg, ψ, Pi.smul_apply, smul_eq_mul, Finset.sum_apply, div_eq_mul_inv]
    ring
  have hd := CLT.tendstoInDistribution_id_of_map_eq h hmap
  refine ⟨R, inLawTo_iff_distribution.mpr ?_⟩
  rw [← hfl]
  exact hd

/-- P420 astra (2) [M; neither repair]. Slutsky on the common iid array (not an independent copy);
convert the bounded-continuous tests to varying-space convergence in distribution and back. -/
lemma iid_slutsky {d j : ℕ} {u : Vec d → Vec j} {X : ∀ n, Rows d n → Vec j} {x : Vec j}
    {R : Fin j → Fin j → ℝ} (hm : ∀ n, Measurable (X n))
    (he : InProbTo (rowLaw d) (fun n E => Real.sqrt n * ‖X n E - x - avg u E‖) 0)
    (hu : InLawTo (rowLaw d) (fun n E => Real.sqrt n • avg u E) (gaussLaw R)) :
    InLawTo (rowLaw d) (fun n E => Real.sqrt n • (X n E - x)) (gaussLaw R) := by
  let U : ∀ n, Rows d n → Vec j := fun n E => Real.sqrt n • avg u E
  let Y : ∀ n, Rows d n → Vec j := fun n E => Real.sqrt n • (X n E - x)
  let : IsProbabilityMeasure (gaussLaw R) := by
    unfold gaussLaw
    infer_instance
  have hU : TendstoInDistribution U atTop id (rowLaw d) (gaussLaw R) :=
    (inLawTo_iff_distribution (P := rowLaw d) (Y := U)).mp hu
  let U' (n : ℕ) := (hU.forall_aemeasurable n).mk (U n)
  have hue (n : ℕ) : U n =ᵐ[rowLaw d n] U' n := (hU.forall_aemeasurable n).ae_eq_mk
  have hU' : TendstoInDistribution U' atTop id (rowLaw d) (gaussLaw R) :=
    hU.congr hue EventuallyEq.rfl
  let D (n : ℕ) (E : Rows d n) := Y n E - U' n E
  have hDm (n : ℕ) : Measurable (D n) :=
    (((hm n).sub_const x).const_smul (Real.sqrt n)).sub (hU.forall_aemeasurable n).measurable_mk
  have hD : CLT.CvPDist (rowLaw d) D 0 := by
    intro ε hε
    refine (he ε hε).congr' (Eventually.of_forall fun n => ?_)
    apply measure_congr
    filter_upwards [hue n] with E hE
    have hnorm : ‖Y n E - U n E‖ = Real.sqrt n * ‖X n E - x - avg u E‖ := by
      simp only [Y, U, ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)]
    simp only [D, dist_zero_right, ← hE, hnorm, sub_zero,
      abs_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg (X n E - x - avg u E)))]
  have hs := CLT.varying_continuous_comp_prodMk_cvpDist
    (g := fun z : Vec j × Vec j => z.2 + z.1) hU' hDm hD (by fun_prop)
  simp only [D, sub_add_cancel, zero_add, id_eq] at hs
  exact (inLawTo_iff_distribution (P := rowLaw d) (Y := Y)).mpr hs

/-- P420 astra (2),(6) [S; neither repair]. Joint CLT from a same-array expansion.
Apply the iid CLT just once, to all coordinates of the *one* vector influence. -/
theorem linearized_clt {d j : ℕ} {X : ∀ n, Rows d n → Vec j} {x : Vec j}
    (hx : Linearized d X x) :
    ∃ R : Fin j → Fin j → ℝ,
      InLawTo (rowLaw d) (fun n E => Real.sqrt n • (X n E - x)) (gaussLaw R) := by
  obtain ⟨u, hm, hum, h₂, h₀, he⟩ := hx
  obtain ⟨R, hu⟩ := iid_gauss u hum h₂ h₀
  exact ⟨R, iid_slutsky hm he hu⟩

/-- P420 astra (3) [S; P422]. Move the joint root-n limit from iid rows to original matrices,
using measurability of the clamped program, exact pushforward and a deterministic affine recentering. -/
lemma transport_fixed {R : Fin p.K → Fin p.K → ℝ}
    (hμ : ∀ n, (p.law n).map (p.fixed n) = (rowLaw p.K n).map (stored p n))
    (hR : InLawTo (rowLaw p.K) (fun n E => Real.sqrt n • (stored p n E - p.star)) (gaussLaw R)) :
    InLawTo p.law (p.fine p.fixed) (gaussLaw R) := by
  sorry

end Clamp

/-- P420 astra §2 (2) [S; P422 and P423]. Joint centered Gaussian CLT, with all scalar arguments
clamped. Live scalar restoration is separate and must use the original matrices for tangent queries. -/
theorem fixed_clt (p : Tape) : ∃ R, InLawTo p.law (p.fine p.fixed) (gaussLaw R) := by
  obtain ⟨R, hR⟩ := Clamp.linearized_clt (Clamp.stored_expansion p
    (Clamp.coeff_expansion p p.K le_rfl) (Clamp.fixed_center p))
  exact ⟨R, Clamp.transport_fixed p (Clamp.fixed_law p) hR⟩

end TensorEngine.TopKLimit.B6
