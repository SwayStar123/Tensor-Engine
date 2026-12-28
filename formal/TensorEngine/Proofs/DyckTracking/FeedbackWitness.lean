/- A scalar-feedback usage at L = 1: an RMS-normalised gate fed by one moment scalar, admissible and branched. -/
import TensorEngine.Proofs.DyckTracking.MapCont
import TensorEngine.Proofs.DyckTracking.NullSet

open MeasureTheory Set Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

section Normaliser

/-- The RMS normaliser `1 / sqrt (max θ 0 + 1)`, clamped so that it is defined and bounded on every scalar. -/
def rmsScale (θ : ℝ) : ℝ := (√(max θ 0 + 1))⁻¹

/-- Its derivative away from the clamp's kink. -/
def rmsDeriv (θ : ℝ) : ℝ := if 0 < θ then -(1 / 2) * rmsScale θ ^ 3 else 0

lemma max_add_one_pos (θ : ℝ) : 0 < max θ 0 + 1 := by linarith [le_max_right θ 0]

lemma rmsScale_pos (θ : ℝ) : 0 < rmsScale θ :=
  inv_pos.mpr (Real.sqrt_pos.mpr (max_add_one_pos θ))

lemma rmsScale_le_one (θ : ℝ) : rmsScale θ ≤ 1 :=
  inv_le_one_of_one_le₀ (Real.one_le_sqrt.mpr (by linarith [le_max_right θ 0]))

lemma abs_rmsDeriv_le (θ : ℝ) : |rmsDeriv θ| ≤ 1 := by
  unfold rmsDeriv
  split_ifs
  · have h0 := rmsScale_pos θ
    have h1 := rmsScale_le_one θ
    rw [abs_mul, abs_pow, abs_of_pos h0]
    norm_num
    nlinarith [pow_le_one₀ h0.le h1 (n := 3)]
  · simp

lemma rmsScale_continuous : Continuous rmsScale :=
  ((continuous_id.max continuous_const).add continuous_const).sqrt.inv₀ fun θ =>
    (Real.sqrt_pos.mpr (max_add_one_pos θ)).ne'

lemma measurable_rmsDeriv : Measurable rmsDeriv :=
  Measurable.ite (measurableSet_lt measurable_const measurable_id)
    (measurable_const.mul (rmsScale_continuous.measurable.pow_const 3)) measurable_const

lemma abs_inv_sqrt_sub_le {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : |(√(a + 1))⁻¹ - (√(b + 1))⁻¹| ≤ |a - b| := by
  have hx : 1 ≤ √(a + 1) := Real.one_le_sqrt.mpr (by linarith)
  have hy : 1 ≤ √(b + 1) := Real.one_le_sqrt.mpr (by linarith)
  have hxa : √(a + 1) ^ 2 = a + 1 := Real.sq_sqrt (by linarith)
  have hyb : √(b + 1) ^ 2 = b + 1 := Real.sq_sqrt (by linarith)
  generalize √(a + 1) = x at *
  generalize √(b + 1) = y at *
  have h1 : |x⁻¹ - y⁻¹| ≤ |x - y| := by
    calc |x⁻¹ - y⁻¹| = |y - x| / (x * y) := by
          rw [inv_sub_inv (by positivity) (by positivity), abs_div, abs_of_pos (by positivity : 0 < x * y)]
      _ ≤ |y - x| := div_le_self (abs_nonneg _) (by nlinarith)
      _ = |x - y| := abs_sub_comm _ _
  refine h1.trans ?_
  have : a - b = (x - y) * (x + y) := by nlinarith
  rw [this, abs_mul]
  exact le_mul_of_one_le_right (abs_nonneg _) (by rw [abs_of_pos (by positivity)]; linarith)

lemma abs_rmsScale_sub_le (θ θ' : ℝ) : |rmsScale θ - rmsScale θ'| ≤ |θ - θ'| :=
  (abs_inv_sqrt_sub_le (le_max_right _ _) (le_max_right _ _)).trans (abs_max_sub_max_le_abs _ _ _)

lemma hasDerivAt_rmsScale {θ : ℝ} (h : θ ≠ 0) : HasDerivAt rmsScale (rmsDeriv θ) θ := by
  rcases h.lt_or_gt with hn | hp
  · have : rmsScale =ᶠ[nhds θ] fun _ => rmsScale 0 :=
      (eventually_lt_nhds hn).mono fun s hs => by simp [rmsScale, max_eq_right hs.le]
    simpa [rmsDeriv, not_lt.mpr hn.le] using (hasDerivAt_const θ (rmsScale 0)).congr_of_eventuallyEq this
  · have hs : 0 < θ + 1 := by linarith
    have hd : HasDerivAt (fun s => (√(s + 1))⁻¹) (-(1 / (2 * √(θ + 1))) / √(θ + 1) ^ 2) θ :=
      (((hasDerivAt_id θ).add_const 1).sqrt hs.ne').inv (Real.sqrt_pos.mpr hs).ne' |>.congr_deriv (by simp)
    have e : rmsScale =ᶠ[nhds θ] fun s => (√(s + 1))⁻¹ :=
      (eventually_gt_nhds hp).mono fun s hs => by simp [rmsScale, max_eq_left hs.le]
    refine (hd.congr_of_eventuallyEq e).congr_deriv ?_
    have h2 : √(θ + 1) ^ 2 = θ + 1 := Real.sq_sqrt hs.le
    have h3 : 0 < √(θ + 1) := Real.sqrt_pos.mpr hs
    simp only [rmsDeriv, hp, ↓reduceIte, rmsScale, max_eq_left hp.le]
    field_simp

/-- The clamped normaliser is absolutely continuous along every affine section, with the a.e. derivative. -/
lemma acPair_rmsScale (b : ℝ) {r : ℝ} (hr : 0 < r) :
    acPair (fun t => rmsScale (b + r * (2 * t - 1))) fun t => 2 * r * rmsDeriv (b + r * (2 * t - 1)) := by
  have hL : LipschitzWith (Real.toNNReal (2 * r)) fun t => rmsScale (b + r * (2 * t - 1)) :=
    LipschitzWith.of_dist_le_mul fun s t => by
      rw [Real.dist_eq, Real.dist_eq, Real.coe_toNNReal _ (by positivity)]
      refine (abs_rmsScale_sub_le _ _).trans (le_of_eq ?_)
      rw [show b + r * (2 * s - 1) - (b + r * (2 * t - 1)) = 2 * r * (s - t) by ring, abs_mul,
        abs_of_pos (by positivity : 0 < 2 * r)]
  refine acPair.of_hasDerivAt hL.lipschitzOnWith.absolutelyContinuousOnInterval ?_
  have h1 : ∀ᵐ t ∂(volume : Measure ℝ), t ≠ (1 - b / r) / 2 := by simp [ae_iff, measure_singleton]
  filter_upwards [ae_restrict_of_ae h1] with t ht
  have hne : b + r * (2 * t - 1) ≠ 0 := fun h => ht (by field_simp; linarith)
  have hin : HasDerivAt (fun t : ℝ => b + r * (2 * t - 1)) (2 * r) t :=
    ((((hasDerivAt_id t).const_mul 2).sub_const 1).const_mul r).const_add b |>.congr_deriv (by simp; ring)
  refine ((hasDerivAt_rmsScale hne).comp t hin).congr_deriv ?_
  ring

end Normaliser

section Jet

variable {k : ℕ}

/-- A gate factoring as a polynomially bounded row function times a scalar function that is bounded with its derivative
on `T` and absolutely continuous along affine sections inside `T` is a polynomial jet in one scalar on the scalars
reading `T`. -/
lemma polyJet_mul {α : Row k → ℝ} {G G' : ℝ → ℝ} {T : Set ℝ} {B : ℝ} (hα : Measurable α) (hαb : PolyBounded α)
    (hG : Measurable G) (hG' : Measurable G') (hb : ∀ s ∈ T, |G s| ≤ B ∧ |G' s| ≤ B)
    (hac : ∀ b r : ℝ, 0 < r → Icc (b - r) (b + r) ⊆ T →
      acPair (fun t => G (b + r * (2 * t - 1))) fun t => 2 * r * G' (b + r * (2 * t - 1))) :
    PolyJet {θ : Row 1 | θ 0 ∈ T} fun (u : Row k) (θ : Row 1) => α u * G (θ 0) := by
  obtain ⟨A, hA, d, hd⟩ := hαb.exists_nonneg
  have hm : Measurable fun z : Row k × Row 1 => α z.1 * G (z.2 0) :=
    (hα.comp measurable_fst).mul (hG.comp ((measurable_pi_apply 0).comp measurable_snd))
  refine ⟨A * |B|, d, 0, hm, fun u a θ => α u * if a 0 then G' (θ 0) else G (θ 0), fun c r hr hr1 hc => ?_⟩
  have hT (θ : Row 1) (hθ : ‖θ - c‖ ≤ r) : θ 0 ∈ T := hc (mem_closedBall_iff_norm.2 hθ)
  refine ⟨fun u => ?_, fun a => ?_, fun u => ?_, fun u a θ hθ => ?_⟩
  · funext θ
    simp [base]
  · by_cases ha : a 0 = true
    · simp only [ha, ↓reduceIte]
      exact (hα.comp measurable_fst).mul (hG'.comp ((measurable_pi_apply 0).comp measurable_snd))
    · simp only [ha, ↓reduceIte]
      exact hm
  · refine ⟨fun x _ => ?_, fun _ _ _ => trivial⟩
    have e0 : (fun t => slice (cubeJ c r fun a θ => α u * if a 0 then G' (θ 0) else G (θ 0)) false t (base 0) x) =
        fun t => α u * G (c 0 + r * (2 * t - 1)) := by
      funext t
      simp [slice, cubeJ, front, Finset.filter_singleton]
    have e1 : (fun t => slice (cubeJ c r fun a θ => α u * if a 0 then G' (θ 0) else G (θ 0)) true t (base 0) x) =
        fun t => α u * (2 * r * G' (c 0 + r * (2 * t - 1))) := by
      funext t
      simp [slice, cubeJ, front, Finset.filter_singleton]
      ring
    rw [e0, e1]
    refine (hac (c 0) r hr fun s hs => hT (fun _ => s) ?_).const_mul (α u)
    refine (pi_norm_le_iff_of_nonneg hr.le).2 fun i => ?_
    obtain rfl : i = 0 := Subsingleton.elim _ _
    simpa [abs_le, sub_le_iff_le_add, le_sub_iff_add_le, add_comm] using hs
  · have hg := hb (θ 0) (hT θ hθ)
    have hu : |α u| ≤ A * (1 + ‖u‖) ^ d := hd u
    have hi : |if a 0 = true then G' (θ 0) else G (θ 0)| ≤ |B| := by
      split_ifs
      exacts [hg.2.trans (le_abs_self B), hg.1.trans (le_abs_self B)]
    rw [abs_mul, pow_zero, mul_one]
    calc _ ≤ A * (1 + ‖u‖) ^ d * |B| := mul_le_mul hu hi (abs_nonneg _) (by positivity)
      _ = _ := by ring

end Jet

section Usage

/-- One matrix used forward, then transposed. The only scalar is the mean square of the first row coordinate, and
the transposed use reads that coordinate through the clamped RMS normaliser. -/
def rmsProgram : Program Bool 1 1 where
  mat _ := 0
  tr k := decide (k = 1)
  source _ := false
  target _ := true
  time _ := 1
  ordered := fun _ _ _ => le_rfl
  scalar _ := .moment fun x => eg x.1 0 ^ 2
  φ k x := if k = 0 then 1 else eg x.1 0 * rmsScale (if h : 1 ≤ k then x.2 ⟨0, h⟩ else 0)
  momentClass _ := true

def rmsUsage : Usage Bool 1 1 where
  skeleton := rmsProgram
  reads k := if k = 1 then {0} else ∅
  causal := by
    intro k j hj
    by_cases hk : k = 1
    · obtain rfl : j = 0 := by simpa [hk] using hj
      subst hk
      exact ⟨by decide, rfl⟩
    · simp [hk] at hj

lemma gate_zero (u : Row 0) (θ : Row 1) : rmsUsage.skeleton.gate 0 u θ = 1 := rfl

lemma gate_one (u : Row 1) (θ : Row 1) : rmsUsage.skeleton.gate 1 u θ = eg u 0 * rmsScale (θ 0) := by
  have hm : rmsUsage.skeleton.mask (rmsUsage.skeleton.inputClass 1) u = u := by
    funext j
    obtain rfl : j = 0 := Subsingleton.elim _ _
    rfl
  simp only [BorelFeedback.VarDim.Program.gate, hm]
  rfl

lemma gate_jet : ∀ k < 2, PolyJet Set.univ (rmsUsage.skeleton.gate k) := by
  intro k hk
  interval_cases k
  · have e : rmsUsage.skeleton.gate 0 = fun (_ : Row 0) (_ : Row 1) => (1 : ℝ) := by
      funext u θ
      exact gate_zero u θ
    rw [e]
    exact polyJet_const 1
  · have : PolyJet Set.univ fun (u : Row 1) (θ : Row 1) => eg u 0 * rmsScale (θ 0) :=
      (polyJet_mul (k := 1) (α := fun u => eg u 0) (G := rmsScale) (G' := rmsDeriv) (T := Set.univ) (B := 1)
        (measurable_eg _ _) (polyBounded_eg 0) rmsScale_continuous.measurable measurable_rmsDeriv
        (fun s _ => ⟨(abs_of_pos (rmsScale_pos s)).trans_le (rmsScale_le_one s), abs_rmsDeriv_le s⟩)
        fun b r hr _ => acPair_rmsScale b hr).mono_set (fun _ _ => trivial)
    have e : rmsUsage.skeleton.gate 1 = fun (u : Row 1) (θ : Row 1) => eg u 0 * rmsScale (θ 0) := by
      funext u θ
      exact gate_one u θ
    rw [e]
    exact this

lemma moment_jet : ∀ ℓ ψ, rmsUsage.skeleton.scalar ℓ = .moment ψ → PolyJet Set.univ fun u θ => ψ (u, θ) := by
  intro ℓ ψ h
  obtain rfl : ℓ = 0 := Subsingleton.elim _ _
  change (BorelFeedback.Scalar.moment fun x => eg x.1 0 ^ 2) = BorelFeedback.Scalar.moment ψ at h
  obtain rfl := BorelFeedback.Scalar.moment.inj h
  obtain ⟨A, hA, d, hd⟩ := ((polyBounded_eg 0).pow 2).exists_nonneg
  have hm : Measurable fun z : Row (rmsUsage.skeleton.time 0) × Row ((0 : Fin 1) : ℕ) => eg z.1 0 ^ 2 :=
    ((measurable_eg _ _).comp measurable_fst).pow_const 2
  exact ⟨A, d, 0, hm, fun u _ _ => eg u 0 ^ 2, fun c r _ _ _ =>
    ⟨fun _ => rfl, fun _ => hm, fun _ => trivial, fun u _ _ _ => by simpa using hd u⟩⟩

lemma borel : rmsUsage.skeleton.jointBorel 2 := by
  refine ⟨⟨fun k hk => (gate_jet k hk).measurable, fun j => ?_⟩, fun j => trivial⟩
  have hm : ∀ x : Row 1 × Row 1, eg (rmsUsage.skeleton.mask true x.1) 0 = eg x.1 0 := fun x => rfl
  change Measurable fun x : Row 1 × Row 1 => eg (rmsUsage.skeleton.mask true x.1) 0 ^ 2
  simp only [hm]
  exact ((measurable_eg _ _).comp measurable_fst).pow_const 2

theorem rms_admissible : Admissible rmsUsage 2 where
  borel := borel
  reads k hk θ u v h := by
    interval_cases k
    · rfl
    · change rmsUsage.skeleton.gate 1 u θ = rmsUsage.skeleton.gate 1 v θ
      rw [gate_one, gate_one]
      have := h 0 (by simp [rmsUsage])
      simp [eg, this]
  map_bdd ℓ Φ h := nomatch h
  simple a ha b hb hab := by
    simp only [Set.mem_Iio] at ha hb
    interval_cases a <;> interval_cases b <;> first | rfl | exact absurd hab (by decide)

lemma polyMaps : PolyMaps rmsUsage := fun _ _ h => nomatch h

lemma gate_eq_zero_iff {k : ℕ} (hk : k < 2) (u : Row k) (θ θ' : Row 1) :
    rmsUsage.skeleton.gate k u θ = 0 ↔ rmsUsage.skeleton.gate k u θ' = 0 := by
  interval_cases k
  · simp [gate_zero]
  · simp [gate_one, (rmsScale_pos _).ne']

/-- The jets of every polynomial gate and moment of the RMS usage on every box of radius one. -/
lemma rms_boxes {ι : Type} (N : ι → PosProfile Bool) : JetBoxes rmsUsage 2 N (fun _ => 1) :=
  .of_univ (fun _ => ⟨one_pos, le_rfl⟩) gate_jet moment_jet

lemma rms_jetted {ι : Type} (N : ι → PosProfile Bool) : Jetted rmsUsage 2 N := ⟨_, rms_boxes N⟩

theorem rms_localJets {R : WithTop ℝ} : LocalJets rmsUsage 2 R :=
  .of_univ gate_jet moment_jet

theorem rms_branched {ι : Type} (N : ι → PosProfile Bool) (ρ : ι → ℝ) {k : ℕ} (hk : k < 2) :
    Branched rmsUsage N ρ k :=
  branched_of_zero_iff rms_admissible (rms_jetted N) hk fun _ _ u => gate_eq_zero_iff hk u _ _

/-- The RMS usage has an inactivity radius: the zero set of each gate does not depend on the scalar. -/
theorem rms_inactive : InactiveRadius rmsUsage 2 (fun n => n) (fun _ => 1) := by
  refine ⟨fun _ => ⟨one_pos, le_rfl⟩, fun n k hk hz θ _ => ?_⟩
  have h0 := gate_ae_zero_of rms_admissible.simple rms_admissible.borel ((rms_jetted fun _ : Unit => n).growth ()) hk hz
  filter_upwards [h0] with u hu
  exact (gate_eq_zero_iff hk u _ _).mp hu

/-- Every gate of the RMS usage is inactive or active on any Dyck region, at a scalar-dependent gate. -/
theorem rms_dich {R : WithTop ℝ} : Dich rmsUsage 2 R :=
  dich_of_zero_iff fun _ hk u θ θ' => gate_eq_zero_iff hk u θ θ'

/-- Every hypothesis of the scalar-feedback rate theorem holds at one scalar, with a gate that depends on it. -/
theorem rms_usage_witness : Admissible rmsUsage 2 ∧ InactiveRadius rmsUsage 2 (fun n => n) (fun _ => 1) ∧
    Jetted rmsUsage 2 (fun n : PosProfile Bool => n) ∧
    JetBoxes rmsUsage 2 (fun n : PosProfile Bool => n) (fun _ => 1) ∧
    (∀ ℓ : Fin 1, rmsUsage.skeleton.time ℓ ≤ 2) ∧ (∀ R : ℝ, Dich rmsUsage 2 R) ∧
    (∃ (u θ θ' : Row 1), rmsUsage.skeleton.gate 1 u θ ≠ rmsUsage.skeleton.gate 1 u θ') ∧
    (∀ {ι : Type} (N : ι → PosProfile Bool) (ρ : ι → ℝ), ∀ k < 2, Branched rmsUsage N ρ k) ∧
    PolyMaps rmsUsage ∧ (∀ R, MapsCont rmsUsage 2 R) ∧ ∀ R, LocalJets rmsUsage 2 R := by
  refine ⟨rms_admissible, rms_inactive, rms_jetted _, rms_boxes _,
    fun _ => Nat.le_succ 1, fun _ => rms_dich, ⟨fun _ => 1, 0, fun _ => 3, ?_⟩,
    fun N ρ k hk => rms_branched N ρ hk, polyMaps, fun R => polyMaps.mapsCont 2 R, fun R => rms_localJets⟩
  rw [gate_one, gate_one]
  have h3 : rmsScale 3 = 1 / 2 := by
    rw [rmsScale, show max (3 : ℝ) 0 + 1 = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    norm_num
  have h0 : rmsScale 0 = 1 := by simp [rmsScale]
  simp [eg, h3, h0]

end Usage

end TensorEngine.DyckTracking
