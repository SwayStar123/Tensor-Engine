import Mathlib.MeasureTheory.SpecificCodomains.Pi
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

/-- A fixed scalar slice has polynomially weighted Lipschitz increments. -/
private lemma clampJointPL (f : Slot) (hf : Regular f) : GenX.JointPL (p.clamp f p.star) := by
  intro a
  let s : Vec a := fun i => if h : i.val < p.K then p.star ⟨i.val, h⟩ else 0
  let g := Function.uncurry (f a)
  obtain ⟨δ, hδ, C, q, hreg⟩ := hf a s
  refine ⟨‖fderiv ℝ g (s, 0)‖ + |C|, q + 1, fun v w => ?_⟩
  let r (z : Vec (a + a)) : Vec a := fun i => z (Fin.natAdd a i)
  have hr (z : Vec (a + a)) : ‖r z‖ ≤ ‖z‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => norm_le_pi_norm z (Fin.natAdd a i)
  let R := ‖v‖ + ‖w‖
  let B : Set (Vec a × Vec a) := {s} ×ˢ Metric.closedBall 0 R
  let L := (‖fderiv ℝ g (s, 0)‖ + |C|) * (1 + R) ^ (q + 1)
  have hR : 0 ≤ R := by positivity
  have hb (z : Vec (a + a)) (hz : ‖z‖ ≤ R) : (s, r z) ∈ B :=
    ⟨rfl, by simpa [Metric.mem_closedBall, dist_zero_right] using (hr z).trans hz⟩
  have hs (x : Vec a × Vec a) (hx : x ∈ B) : x.1 = s := hx.1
  have hnear (x : Vec a × Vec a) (hx : x ∈ B) : ‖x.1 - s‖ < δ := by
    simpa [hs x hx] using hδ
  have hnorm (x : Vec a × Vec a) (hx : x ∈ B) : ‖x.2‖ ≤ R := by
    have h := hx.2
    simpa [Metric.mem_closedBall, dist_zero_right] using h
  have hder (x : Vec a × Vec a) (hx : x ∈ B) : ‖fderiv ℝ g x‖ ≤ L := by
    have hd := (hreg x (s, 0) (hnear x hx) (by simpa using hδ)).2
    have he : ‖x - (s, 0)‖ = ‖x.2‖ := by
      simp [Prod.norm_def, hs x hx]
    change ‖fderiv ℝ g x - fderiv ℝ g (s, 0)‖ ≤ _ at hd
    simp only [norm_zero, add_zero, he] at hd
    have hpow : 1 ≤ (1 + R) ^ (q + 1) := one_le_pow₀ (by linarith)
    calc
      ‖fderiv ℝ g x‖ ≤ ‖fderiv ℝ g x - fderiv ℝ g (s, 0)‖ + ‖fderiv ℝ g (s, 0)‖ :=
        norm_le_norm_sub_add _ _
      _ ≤ |C| * (1 + R)^q * (1 + R) + ‖fderiv ℝ g (s, 0)‖ := by
        gcongr
        exact hd.trans (by
          gcongr
          · exact le_abs_self C
          · exact hnorm x hx
          · linarith [hnorm x hx])
      _ ≤ L := by
        dsimp [L]
        rw [pow_succ, add_mul]
        rw [pow_succ] at hpow
        linarith [mul_le_mul_of_nonneg_left hpow (norm_nonneg (fderiv ℝ g (s, 0)))]
  have hm := Convex.norm_image_sub_le_of_norm_fderiv_le (f := g) (s := B)
    (fun x hx => (hreg x x (hnear x hx) (hnear x hx)).1) hder
    ((convex_singleton s).prod (convex_closedBall 0 R))
    (hb w (by dsimp [R]; linarith [norm_nonneg v])) (hb v (by dsimp [R]; linarith [norm_nonneg w]))
  rw [add_assoc 1 ‖v‖ ‖w‖]
  change |g (s, r v) - g (s, r w)| ≤ L * ‖v - w‖
  rw [← Real.norm_eq_abs]
  refine hm.trans (mul_le_mul_of_nonneg_left ?_ (by dsimp [L]; positivity))
  change max ‖s - s‖ ‖r v - r w‖ ≤ ‖v - w‖
  rw [sub_self, norm_zero, max_eq_right (norm_nonneg _)]
  exact hr (v - w)

private lemma seedPrefix_eq_restrict {d k : ℕ} (h : k ≤ d) (z : Vec d) :
    seedPrefix k z = fun i => z (Fin.castLE h i) := by
  funext i
  rw [seedPrefix, eg, dite_eq_left (i.isLt.trans_le h)]
  rfl

/-- P420 astra (4) [M; P422]. Identify the raw Gram at the resampled empirical parameters with
the executed input Gram in law (`rowPivot_measure`); the deterministic frozen mask is valid a.s. -/
lemma mask_ae {k : ℕ} (hk : k < p.K)
    (hz : ∀ u < p.K, pivot p u = 0 → ∀ n (W : p.Draw n),
      GenX.empPivot p.mat p.tr (fun _ => 1) (F p) (S p) n u W = 0) (n : ℕ) :
    ∀ᵐ E ∂rowLaw p.K n, MaskOK p k (avg (probes p k (coeff p k n E)) E) := by
  let R (E : Rows p.K n) : Rows k n := fun i => seedPrefix k (E i)
  have hrow : MeasurePreserving (seedPrefix k) (stdPi p.K) (stdPi k) := by
    rw [show seedPrefix k = _ from funext (seedPrefix_eq_restrict hk.le)]
    exact ⟨measurable_restrict_castLE hk.le, stdPi_map_castLE p.K k hk.le⟩
  have hR : MeasurePreserving R (rowLaw p.K n) (rowLaw k n) :=
    measurePreserving_pi (fun _ : Fin n => stdPi p.K) (fun _ => stdPi k) (fun _ => hrow)
  have hφ := clampJointPL p p.φ p.regφ
  have hψ := clampJointPL p p.ψ p.regψ
  have hzero (u : ℕ) (hu : u ≤ k) (h0 : pivot p u = 0) :
      ∀ᵐ E ∂rowLaw p.K n, cholRec (cls p.mat p.tr)
        (gramOf (avg (probes p k (coeff p k n E)) E)) u u = 0 := by
    have hl := GenX.rowPivot_measure p.mat p.tr (fun _ => 1) hφ hψ (n := n) hk.le hu
    have hempty : {Ws : p.Draw n | GenX.empPivot p.mat p.tr (fun _ => 1) (F p) (S p) n u Ws ≠ 0}
        = ∅ := by
      ext Ws
      simp [hz u (hu.trans_lt hk) h0 n Ws]
    rw [hempty, measure_empty] at hl
    have hae := ae_iff.mpr hl
    rw [show Limits.weightLaw n k = _ from hR.map_eq.symm] at hae
    have hpull := ae_of_ae_map hR.aemeasurable hae
    filter_upwards [hpull] with E hE
    rw [cholRec_congr (cls p.mat p.tr) u (Γ' := GenX.empGramM (fun _ => 1) (F p) (coeff p k n E)
      (fun i => GenX.zG p.mat p.tr (fun _ => 1) (F p) k (coeff p k n E) (R E i)))]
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
  let st (t : GenX.ParG k) (z : Vec p.K) := GenX.stG p.mat p.tr (fun _ => 1) (F p) k t (seedPrefix k z)
  have hφ := clampJointPL p p.φ p.regφ
  have hψ := clampJointPL p p.ψ p.regψ
  have hnorm (z : Vec p.K) : ‖seedPrefix k z‖ ≤ ‖z‖ := by
    rw [seedPrefix_eq_restrict hk]
    exact (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => norm_le_pi_norm z (Fin.castLE hk i)
  have hsub (z w : Vec p.K) : ‖seedPrefix k z - seedPrefix k w‖ ≤ ‖z - w‖ := by
    rw [show seedPrefix k z - seedPrefix k w = seedPrefix k (z - w) by
      simp only [seedPrefix_eq_restrict hk]
      rfl]
    exact hnorm (z - w)
  have hst (j : Fin k) (q : Fin 2) : LocPL (fun t z => st t z j q) θ :=
    (GenX.locPL_stGM p.mat p.tr (fun _ => 1) (F p) hφ k θ j q).comp_lip
      (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have hx (a : ℕ) : LocPL (fun t z => GenX.inpM (fun _ => 1) (F p) t k a (fun j => st t z j 0)) θ :=
    (GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (F p) hφ θ a).comp_lip
      (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have hev (j : ℕ) : LocPL (fun (_ : GenX.ParG k) (z : Vec p.K) => eg (seedPrefix k z) j) θ :=
    (locPL_eg (θ₀ := θ) (m := k) j).comp_lip (g := id) rfl (fun _ _ => le_rfl) hsub hnorm
  have ha (j : ℕ) : LocPL (fun t z => GenX.aRow p.mat p.tr t (st t z) (eg (seedPrefix k z)) j) θ :=
    GenX.locPL_aRowM p.mat p.tr (P := id) (GenX.locPL_pgM θ) hst hev j
  have hm : LocPL (fun t z => S p k (fun i => GenX.pg t 4 i i) (fun i => st t z i 0)) θ :=
    (GenX.locPL_mom_zGM p.mat p.tr (fun _ => 1) (F p) hφ hψ θ).comp_lip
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
  have hφ := clampJointPL p p.φ p.regφ
  unfold pivot
  refine cholRec_congr (cls p.mat p.tr) u (fun a b ha hb => ?_) u
  have ha' : a < k + 1 := Nat.lt_succ_of_le (ha.trans hu)
  have hb' : b < k + 1 := Nat.lt_succ_of_le (hb.trans hu)
  rw [gramOf, dite_eq_left ha', dite_eq_left hb', popStats, eval_integral (probes_integrable p hk (center p k))]
  let x (c : ℕ) (z : Vec k) :=
    GenX.inpM (fun _ => 1) (F p) (center p k) k c
      (GenX.zG p.mat p.tr (fun _ => 1) (F p) k (center p k) z)
  change (∫ z, x a (seedPrefix k z) * x b (seedPrefix k z) ∂stdPi p.K) = _
  have hx (c : ℕ) : Continuous (x c) :=
    (GenX.locPL_inp_zGM p.mat p.tr (fun _ => 1) (F p) hφ (center p k) c).continuous_at₀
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

/-- P420 astra (4) [M; P422]. Smooth extension of the Cholesky table at the population probes.
Force a discarded diagonal and its column to constant zero; sqrt and inverse on retained pivots are smooth. -/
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
