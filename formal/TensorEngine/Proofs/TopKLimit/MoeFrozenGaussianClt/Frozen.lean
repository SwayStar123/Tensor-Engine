import Mathlib.Tactic.DeriveFintype
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Core

/-!
Scalar-*clamped* program on the common iid innovation array. Instead of differentiating an
unrolled V-statistic in pinned rows, keep the finite-dimensional conditioning coefficients as
state. Then P420 astra (5) is just the plug-in expansion of ONE empirical average per stage.
The state includes the empirical projection onto previously revealed transpose directions.
The population and sample use exactly the same GenX slots and matrix labels.
-/

open MeasureTheory ProbabilityTheory Filter Topology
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

/-- Bound the derivative on a fixed-scalar slice before applying the mean value inequality. -/
private lemma regular_row_pl (f : Slot) (hf : Regular f) (a : ℕ) (s : Vec a) :
    ∃ L q, Limits.PseudoLipschitz (f a s) L q := by
  obtain ⟨δ, hδ, C, q, h⟩ := hf a s
  let g := Function.uncurry (f a)
  let A := ‖fderiv ℝ g (s, (0 : Vec a))‖
  refine ⟨A + |C|, q + 1, fun x y => ?_⟩
  let R := ‖x‖ + ‖y‖
  let B := (A + |C|) * (1 + R) ^ (q + 1)
  let D := ({s} : Set (Vec a)) ×ˢ Metric.closedBall (0 : Vec a) R
  have hD : Convex ℝ D := (convex_singleton s).prod (convex_closedBall _ _)
  have hdiff : ∀ z ∈ D, DifferentiableAt ℝ g z := by
    rintro ⟨t, v⟩ ⟨ht, _⟩
    have ht' : t = s := ht
    subst t
    exact (h (s, v) (s, v) (by simpa) (by simpa)).1
  have hbound : ∀ z ∈ D, ‖fderiv ℝ g z‖ ≤ B := by
    rintro ⟨t, v⟩ ⟨ht, hv⟩
    have ht' : t = s := ht
    subst t
    have hvR : ‖v‖ ≤ R := by simpa using hv
    have hd : ‖fderiv ℝ g (s, v) - fderiv ℝ g (s, 0)‖ ≤ C * (1 + ‖v‖) ^ q * ‖v‖ := by
      simpa [g, Prod.norm_def, max_eq_right (norm_nonneg v)] using
        (h (s, v) (s, 0) (by simpa) (by simpa)).2
    have hR : 0 ≤ R := add_nonneg (norm_nonneg _) (norm_nonneg _)
    have hpow : 1 ≤ (1 + R) ^ (q + 1) := one_le_pow₀ (by linarith)
    calc
      ‖fderiv ℝ g (s, v)‖ ≤ ‖fderiv ℝ g (s, v) - fderiv ℝ g (s, 0)‖ + A :=
        (norm_le_norm_add_norm_sub' _ _).trans_eq (add_comm _ _)
      _ ≤ C * (1 + ‖v‖) ^ q * ‖v‖ + A := add_le_add_left hd A
      _ ≤ |C| * (1 + R) ^ q * (1 + R) + A := by
        gcongr
        · exact le_abs_self C
        · linarith
      _ ≤ B := by
        dsimp [B]
        rw [mul_assoc, ← pow_succ, add_comm A |C|, add_mul]
        exact add_le_add_right (le_mul_of_one_le_right (norm_nonneg (fderiv ℝ g (s, 0))) hpow) _
  have hx : (s, x) ∈ D := ⟨rfl, by simp [R]⟩
  have hy : (s, y) ∈ D := ⟨rfl, by simp [R]⟩
  simpa [g, B, R, Real.norm_eq_abs, Prod.norm_def, max_eq_right (norm_nonneg (x - y)),
    add_assoc] using hD.norm_image_sub_le_of_norm_fderiv_le hdiff hbound hy hx

private lemma regular_clamp_pl (f : Slot) (hf : Regular f) : GenX.JointPL (p.clamp f p.star) := by
  unfold Tape.clamp
  simpa only [ite_eq_left trivial] using
    (GenX.jointPL_of_pl (P := fun _ => True) (g := fun a =>
      f a (fun i => if h : i.val < p.K then p.star ⟨i.val, h⟩ else 0))
      (fun a _ => regular_row_pl f hf a _))

/-- P420 astra (4) [S; P422 zero-pivot identification]. At the clamped program's own `thetaStarG`,
a zero Cholesky diagonal forces the corresponding executed residual to vanish for *every* draw.
Use `exact_of_momentFree` and `empPivot_eq_zero_of_rel`; this includes last uses of a matrix. -/
lemma discarded_exact {u : ℕ} (hu : u < p.K) (h0 : pivot p u = 0)
    (n : ℕ) (W : p.Draw n) :
    GenX.empPivot p.mat p.tr (fun _ => 1) (F p) (S p) n u W = 0 := by
  have hφ := regular_clamp_pl p p.φ p.regφ
  have hψ := regular_clamp_pl p p.ψ p.regψ
  have hMF : GenX.MomentFree (F p) := fun _ _ _ _ => rfl
  obtain ⟨β, hβ⟩ := GenX.exact_of_momentFree p.mat p.tr (fun _ => 1) hφ hψ
    (GenX.degMomentFree_of_momentFree p.mat p.tr (fun _ => 1) (F p) (S p) hMF p.K) u hu h0
  exact GenX.empPivot_eq_zero_of_rel p.mat p.tr (fun _ => 1) (F p) (S p) W β (hβ n W)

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
  have hc : ∀ n E, coeff p 0 n E = 0 := fun _ _ => Subsingleton.elim _ _
  have hx : center p 0 = 0 := Subsingleton.elim _ _
  refine ⟨fun _ => 0, ?_, measurable_const, MemLp.zero, by simp, ?_⟩
  · exact fun n => measurable_const' fun E E' => (hc n E).trans (hc n E').symm
  · intro ε hε
    simp only [hc, hx, avg, Finset.sum_const_zero, smul_zero, sub_zero, norm_zero,
      mul_zero, abs_zero, hε.not_ge, Set.ofPred_false, measure_empty]
    exact tendsto_const_nhds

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
  unfold center
  rw [GenX.thetaStarG_congr_at p.mat p.tr (fun _ => 1) (φ := p.φ) (ψ := p.ψ) p.K p.K]
  · exact GenX.pg_star4_eq p.mat p.tr (fun _ => 1) p.φ p.ψ j.isLt
  · intro a ha z
    have h : (fun b : Fin a => GenX.pg
        (GenX.thetaStarG p.mat p.tr (fun _ => 1) p.φ p.ψ p.K a) 4 b b) =
        fun b : Fin a => if hb : b.val < p.K then p.star ⟨b.val, hb⟩ else 0 := by
      funext b
      rw [dite_eq_left (b.isLt.trans ha)]
      exact GenX.pg_star4_eq p.mat p.tr (fun _ => 1) p.φ p.ψ b.isLt
    exact ⟨congrArg (fun s => p.φ a s z) h, congrArg (fun s => p.ψ a s z) h⟩

/-- P420 astra (6) [S; both repairs upstream]. Extract the stored moments by a fixed linear
projection on the *same* expansion, with their centers identified via the clamped population recursion. -/
lemma stored_expansion (hc : Linearized p.K (coeff p p.K) (center p p.K))
    (hm : ∀ j : Fin p.K, GenX.pg (center p p.K) 4 j j = p.star j) :
    Linearized p.K (stored p) p.star := by
  obtain ⟨u, hX, hu, h₂, h₀, he⟩ := hc
  let T : GenX.ParG p.K →L[ℝ] Vec p.K :=
    ContinuousLinearMap.pi fun j =>
      (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 5 => ℝ) 4).comp
        ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin p.K => Fin 5 → ℝ) j).comp
          (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin p.K => Fin p.K → Fin 5 → ℝ) j))
  have hT (θ : GenX.ParG p.K) (j : Fin p.K) : T θ j = GenX.pg θ 4 j j := by
    simp [T, GenX.pg, j.isLt]
  have hcenter : T (center p p.K) = p.star := funext fun j => (hT _ j).trans (hm j)
  have hstored (n : ℕ) : stored p n = T ∘ coeff p p.K n := by
    funext E j
    exact (hT _ j).symm
  have hnorm (θ : GenX.ParG p.K) : ‖T θ‖ ≤ ‖θ‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
    exact (norm_le_pi_norm (θ j j) 4).trans
      ((norm_le_pi_norm (θ j) j).trans (norm_le_pi_norm θ j))
  refine ⟨T ∘ u, ?_, T.continuous.measurable.comp hu, T.comp_memLp' h₂, ?_, ?_⟩
  · intro n
    rw [hstored]
    exact T.continuous.measurable.comp (hX n)
  · have hi : Integrable u (stdPi p.K) := h₂.integrable (by norm_num)
    simp [T.integral_comp_comm hi, h₀]
  · have havg (n : ℕ) (E : Rows p.K n) : avg (T ∘ u) E = T (avg u E) := by
      simp [avg, map_sum]
    intro ε hε
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (he ε hε)
      (fun _ => zero_le) fun n => measure_mono fun E hE => ?_
    simp only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg
      (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))] at hE ⊢
    rw [hstored, Function.comp_apply, ← hcenter, havg, ← map_sub, ← map_sub] at hE
    exact hE.trans (mul_le_mul_of_nonneg_left (hnorm _) (Real.sqrt_nonneg _))

/-- P420 astra (2) [M; neither repair]. Express the joint iid influence limit in ordinary Pi
coordinates and gaussLaw's square-factor convention; use iid_joint_clt and testCov_posSemidef. -/
lemma iid_gauss {d j : ℕ} (u : Vec d → Vec j) (hm : Measurable u)
    (h₂ : MemLp u 2 (stdPi d)) (h₀ : (∫ z, u z ∂stdPi d) = 0) :
    ∃ R : Fin j → Fin j → ℝ,
      InLawTo (rowLaw d) (fun n E => Real.sqrt n • avg u E) (gaussLaw R) := by
  sorry

/-- P420 astra (2) [M; neither repair]. Slutsky on the common iid array (not an independent copy);
convert the bounded-continuous tests to varying-space convergence in distribution and back. -/
lemma iid_slutsky {d j : ℕ} {u : Vec d → Vec j} {X : ∀ n, Rows d n → Vec j} {x : Vec j}
    {R : Fin j → Fin j → ℝ} (hm : ∀ n, Measurable (X n))
    (he : InProbTo (rowLaw d) (fun n E => Real.sqrt n * ‖X n E - x - avg u E‖) 0)
    (hu : InLawTo (rowLaw d) (fun n E => Real.sqrt n • avg u E) (gaussLaw R)) :
    InLawTo (rowLaw d) (fun n E => Real.sqrt n • (X n E - x)) (gaussLaw R) := by
  sorry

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
