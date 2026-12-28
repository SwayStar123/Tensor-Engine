/- A scalar-feedback usage at L = 2: a mean-square moment and a scalar map `x ↦ √|x - c|` of it, continuous and locally
bounded, so `dyck_feedback_rate` applies, but not polynomially Lipschitz at `c`. -/
import TensorEngine.Proofs.DyckTracking.MapCont

open MeasureTheory Set Finset Real Filter
open scoped Classical Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

section Sqrt

/-- The square root of the distance of the first coordinate from `c`: continuous, with an infinite slope at `c`. -/
def sqrtMap (c : ℝ) (x : Row 1) : ℝ := √|x 0 - c|

lemma continuous_sqrtMap (c : ℝ) : Continuous (sqrtMap c) :=
  (continuous_abs.comp ((continuous_apply 0).sub continuous_const)).sqrt

lemma sqrtMap_locBdd (c : ℝ) : LocBdd (sqrtMap c) := fun x =>
  ⟨{y | sqrtMap c y < sqrtMap c x + 1},
    (isOpen_lt (continuous_sqrtMap c) continuous_const).mem_nhds (by simp), sqrtMap c x + 1, fun y hy => by
      rw [abs_of_nonneg (show 0 ≤ sqrtMap c y from Real.sqrt_nonneg _)]
      exact hy.le⟩

/-- The map is not polynomially Lipschitz: at `c` its difference quotient is unbounded. -/
lemma not_polyLip_sqrtMap (c : ℝ) : ¬ PolyLip (sqrtMap c) := by
  rintro ⟨A, e, hA, -, hl⟩
  set C : ℝ := A * (2 + 2 * |c|) ^ e with hC
  have hC0 : 0 ≤ C := by positivity
  set t : ℝ := 1 / (C + 1) ^ 2 with ht
  have ht0 : 0 < t := by positivity
  have ht1 : t ≤ 1 := by
    rw [ht, div_le_one (by positivity)]
    nlinarith
  have h := hl (fun _ => c + t) (fun _ => c)
  have hx : ‖(fun _ : Fin 1 => c + t)‖ ≤ |c| + 1 := by
    rw [pi_norm_le_iff_of_nonneg (by positivity)]
    intro i
    rw [Real.norm_eq_abs]
    calc |c + t| ≤ |c| + |t| := abs_add_le _ _
      _ ≤ |c| + 1 := by
        rw [abs_of_pos ht0]
        linarith
  have hy : ‖(fun _ : Fin 1 => c)‖ = |c| := by simp
  have hd : ‖(fun _ : Fin 1 => c + t) - fun _ => c‖ = t := by
    have e : ((fun _ : Fin 1 => c + t) - fun _ => c) = fun _ => t := funext fun _ => by simp
    rw [e]
    simp [abs_of_pos ht0]
  simp only [sqrtMap, add_sub_cancel_left, sub_self, abs_zero, Real.sqrt_zero, sub_zero, hd,
    abs_of_pos ht0, abs_of_nonneg (Real.sqrt_nonneg _)] at h
  have h2 : (1 + ‖(fun _ : Fin 1 => c + t)‖ + ‖(fun _ : Fin 1 => c)‖) ^ e ≤ (2 + 2 * |c|) ^ e :=
    pow_le_pow_left₀ (by positivity) (by
      rw [hy]
      linarith) _
  have hs : √t = 1 / (C + 1) := by
    rw [ht, one_div, Real.sqrt_inv, Real.sqrt_sq (by positivity), one_div]
  have h3 : A * (1 + ‖(fun _ : Fin 1 => c + t)‖ + ‖(fun _ : Fin 1 => c)‖) ^ e * t ≤ C * t :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h2 hA) ht0.le
  have h4 := h.trans h3
  rw [hs, ht] at h4
  rw [div_le_iff₀ (by positivity)] at h4
  field_simp at h4
  nlinarith

end Sqrt

section Usage

/-- One matrix used forward, then transposed, with two scalars: the mean square of the first row coordinate, a
moment, and the map `sqrtMap c` of that moment. The transposed use reads the first row coordinate. -/
def sqrtProgram (c : ℝ) : Program Bool 1 2 where
  mat _ := 0
  tr k := decide (k = 1)
  source _ := false
  target _ := true
  time _ := 1
  ordered := fun _ _ _ => le_rfl
  scalar j := match j with
    | ⟨0, _⟩ => .moment fun x => eg x.1 0 ^ 2
    | ⟨1, _⟩ => .map (sqrtMap c)
  φ k x := if k = 0 then 1 else eg x.1 0
  momentClass _ := true

def sqrtUsage (c : ℝ) : Usage Bool 1 2 where
  skeleton := sqrtProgram c
  reads k := if k = 1 then {0} else ∅
  causal := by
    intro k j hj
    by_cases hk : k = 1
    · obtain rfl : j = 0 := by simpa [hk] using hj
      subst hk
      exact ⟨by decide, rfl⟩
    · simp [hk] at hj

variable (c : ℝ)

lemma sqrt_gate_zero (u : Row 0) (θ : Row 2) : (sqrtUsage c).skeleton.gate 0 u θ = 1 := rfl

lemma sqrt_gate_one (u : Row 1) (θ : Row 2) : (sqrtUsage c).skeleton.gate 1 u θ = eg u 0 := by
  have hm : (sqrtUsage c).skeleton.mask ((sqrtUsage c).skeleton.inputClass 1) u = u := by
    funext j
    obtain rfl : j = 0 := Subsingleton.elim _ _
    rfl
  simp only [BorelFeedback.VarDim.Program.gate, hm]
  rfl

lemma sqrt_gate_jet : ∀ k < 2, PolyJet Set.univ ((sqrtUsage c).skeleton.gate k) := by
  intro k hk
  interval_cases k
  · have e : (sqrtUsage c).skeleton.gate 0 = fun (u : Row 0) (_ : Row 2) => (1 : ℝ) := by
      funext u θ
      exact sqrt_gate_zero c u θ
    rw [e]
    exact polyJet_indep measurable_const (PolyBounded.const 1)
  · have e : (sqrtUsage c).skeleton.gate 1 = fun (u : Row 1) (_ : Row 2) => eg u 0 := by
      funext u θ
      exact sqrt_gate_one c u θ
    rw [e]
    exact polyJet_indep (measurable_eg _ _) (polyBounded_eg 0)

lemma sqrt_moment_jet (ℓ : Fin 2) (ψ) (h : (sqrtUsage c).skeleton.scalar ℓ = .moment ψ) :
    PolyJet Set.univ fun u θ => ψ (u, θ) := by
  fin_cases ℓ
  · change (BorelFeedback.Scalar.moment fun x => eg x.1 0 ^ 2) = BorelFeedback.Scalar.moment ψ at h
    obtain rfl := BorelFeedback.Scalar.moment.inj h
    exact polyJet_indep (α := fun u => eg u 0 ^ 2) ((measurable_eg _ _).pow_const 2) ((polyBounded_eg 0).pow 2)
  · exact absurd h (by simp [sqrtUsage, sqrtProgram])

theorem sqrt_localJets {R : WithTop ℝ} : LocalJets (sqrtUsage c) 2 R :=
  .of_univ (sqrt_gate_jet c) (sqrt_moment_jet c)

lemma sqrt_borel : (sqrtUsage c).skeleton.jointBorel 2 := by
  refine ⟨⟨fun k hk => (sqrt_gate_jet c k hk).measurable, fun j => ?_⟩, fun j => ?_⟩
  · fin_cases j
    · have hm : ∀ x : Row 1 × Row 2, eg ((sqrtUsage c).skeleton.mask true x.1) 0 = eg x.1 0 := fun x => rfl
      change Measurable fun x : Row 1 × Row 2 => eg ((sqrtUsage c).skeleton.mask true x.1) 0 ^ 2
      simp only [hm]
      exact ((measurable_eg _ _).comp measurable_fst).pow_const 2
    · trivial
  · fin_cases j
    · trivial
    · exact (continuous_sqrtMap c).measurable

lemma sqrt_cls_ne : cls (sqrtUsage c).skeleton.mat (sqrtUsage c).skeleton.tr 0 ≠
    cls (sqrtUsage c).skeleton.mat (sqrtUsage c).skeleton.tr 1 :=
  (by decide : cls (sqrtUsage 0).skeleton.mat (sqrtUsage 0).skeleton.tr 0 ≠
    cls (sqrtUsage 0).skeleton.mat (sqrtUsage 0).skeleton.tr 1)

theorem sqrt_admissible : Admissible (sqrtUsage c) 2 where
  borel := sqrt_borel c
  reads k hk θ u v h := by
    interval_cases k
    · rfl
    · change (sqrtUsage c).skeleton.gate 1 u θ = (sqrtUsage c).skeleton.gate 1 v θ
      rw [sqrt_gate_one, sqrt_gate_one]
      have := h 0 (by simp [sqrtUsage])
      simp [eg, this]
  map_bdd ℓ Φ h := by
    fin_cases ℓ
    · exact absurd h (by simp [sqrtUsage, sqrtProgram])
    · change BorelFeedback.Scalar.map (sqrtMap c) = BorelFeedback.Scalar.map Φ at h
      obtain rfl := BorelFeedback.Scalar.map.inj h
      exact sqrtMap_locBdd c
  simple a ha b hb hab := by
    simp only [Set.mem_Iio] at ha hb
    interval_cases a <;> interval_cases b <;>
      first | rfl | exact absurd hab (sqrt_cls_ne c) | exact absurd hab (sqrt_cls_ne c).symm

lemma sqrt_gate_eq_zero_iff {k : ℕ} (hk : k < 2) (u : Row k) (θ θ' : Row 2) :
    (sqrtUsage c).skeleton.gate k u θ = 0 ↔ (sqrtUsage c).skeleton.gate k u θ' = 0 := by
  interval_cases k
  · simp [sqrt_gate_zero]
  · simp [sqrt_gate_one]

theorem sqrt_mapsCont {R : WithTop ℝ} : MapsCont (sqrtUsage c) 2 R := fun ℓ Φ h x _ => by
  fin_cases ℓ
  · exact absurd h (by simp [sqrtUsage, sqrtProgram])
  · change BorelFeedback.Scalar.map (sqrtMap c) = BorelFeedback.Scalar.map Φ at h
    obtain rfl := BorelFeedback.Scalar.map.inj h
    exact (continuous_sqrtMap c).continuousAt

theorem sqrt_not_polyMaps : ¬ PolyMaps (sqrtUsage c) := fun hp =>
  not_polyLip_sqrtMap c (hp ⟨1, by omega⟩ (sqrtMap c) rfl)

/-- The square-root slot preserves control even on unbounded scales. -/
theorem sqrt_mapsCtl {ι : Type} {ρ : ι → ℝ} (h1 : ∀ i, 1 ≤ ρ i) : MapsCtl (sqrtUsage c) ρ := by
  intro ℓ Φ hs
  fin_cases ℓ
  · exact absurd hs (by simp [sqrtUsage, sqrtProgram])
  obtain rfl := BorelFeedback.Scalar.map.inj (show BorelFeedback.Scalar.map (sqrtMap c) = .map Φ from hs)
  intro x hx
  have hd : Ctl ρ fun i => |x i 0 - c| := (hx.add h1 (Ctl.const ρ |c|)).mono fun i => by
    rw [abs_abs]
    exact (abs_sub _ _).trans ((add_le_add_left ((Real.norm_eq_abs _).symm.trans_le
      (norm_le_pi_norm (x i) 0)) _).trans (le_abs_self _))
  simpa [sqrtMap, abs_of_nonneg (Real.sqrt_nonneg _)] using hd.sqrt h1 (fun _ => abs_nonneg _)

/-- A negative shift separates every population mean square from the cusp. -/
theorem sqrt_mapsLipAt {ι : Type} (hc : c < 0) (N : ι → PosProfile Bool) (r : ι → ℝ) :
    MapsLipAt (sqrtUsage c) N r := by
  intro ℓ Φ hs
  fin_cases ℓ
  · exact absurd hs (by simp [sqrtUsage, sqrtProgram])
  obtain rfl := BorelFeedback.Scalar.map.inj (show BorelFeedback.Scalar.map (sqrtMap c) = .map Φ from hs)
  refine ⟨(√(-c))⁻¹, 0, by positivity, ?_⟩
  intro i y x _
  have hx : 0 ≤ x 0 := by
    change 0 ≤ ((sqrtUsage c).skeleton.pop (moving (sqrtUsage c) (N i)) 1).θ 0
    rw [windowPopulation_instruction (P := (sqrtUsage c).skeleton) (moving (sqrtUsage c) (N i)) (k := 1) 0 rfl]
    change 0 ≤ ∫ u : Row 1, eg u 0 ^ 2 ∂lawAt (sqrtUsage c) (N i) 1
    exact integral_nonneg fun _ => sq_nonneg _
  have hw : -c ≤ |x 0 - c| := (by linarith : -c ≤ x 0 - c).trans (le_abs_self _)
  rw [pow_zero, mul_one, inv_mul_eq_div]
  refine (Rates.abs_sqrt_sub_le (abs_nonneg _) ((neg_pos.mpr hc).trans_le hw)).trans
    (div_le_div₀ (norm_nonneg _) ?_ (Real.sqrt_pos.mpr (neg_pos.mpr hc)) (Real.sqrt_le_sqrt hw))
  refine (abs_abs_sub_abs_le_abs_sub _ _).trans ?_
  rw [sub_sub_sub_cancel_right]
  simpa using norm_le_pi_norm (y - x) 0

/-- The square-root slot is never polynomially Lipschitz, yet for negative shifts satisfies both
quantitative map hypotheses. For every shift it is continuous at the population inputs. -/
theorem sqrt_usage_witness : Admissible (sqrtUsage c) 2 ∧ (∀ ℓ : Fin 2, (sqrtUsage c).skeleton.time ℓ ≤ 2) ∧
    (∀ R : ℝ, LocalJets (sqrtUsage c) 2 R ∧ MapsCont (sqrtUsage c) 2 R ∧ Dich (sqrtUsage c) 2 R) ∧
    ¬ PolyMaps (sqrtUsage c) ∧ (∀ {ι : Type} {ρ : ι → ℝ}, (∀ i, 1 ≤ ρ i) → MapsCtl (sqrtUsage c) ρ) ∧
    ∀ {ι : Type}, c < 0 → ∀ (N : ι → PosProfile Bool) (r : ι → ℝ), MapsLipAt (sqrtUsage c) N r :=
  ⟨sqrt_admissible c, fun _ => Nat.le_succ 1, fun _ => ⟨sqrt_localJets c, sqrt_mapsCont c,
    dich_of_zero_iff fun _ hk u θ θ' => sqrt_gate_eq_zero_iff c hk u θ θ'⟩, sqrt_not_polyMaps c,
    fun h1 => sqrt_mapsCtl c h1, fun hc => sqrt_mapsLipAt c hc⟩

end Usage

end TensorEngine.DyckTracking
