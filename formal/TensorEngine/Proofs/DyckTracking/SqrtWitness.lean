/- A scalar-feedback usage at L = 2 whose scalar map is the square root of the absolute value of the first scalar:
continuous and locally bounded, so `dyck_feedback_rate` applies, but not polynomially Lipschitz at zero. -/
import TensorEngine.Proofs.DyckTracking.FeedbackWitness
import TensorEngine.Proofs.DyckTracking.MapCont
import TensorEngine.Proofs.DyckTracking.Dichotomy
import TensorEngine.Proofs.DyckTracking.Theorem

open MeasureTheory Set Finset Real Filter
open scoped Classical Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

section Sqrt

/-- The square root of the absolute value of the first coordinate. -/
def sqrtMap (x : Row 1) : ℝ := √|x 0|

lemma continuous_sqrtMap : Continuous sqrtMap :=
  (continuous_abs.comp (continuous_apply 0)).sqrt

lemma sqrtMap_locBdd : LocBdd sqrtMap := fun x =>
  ⟨{y | sqrtMap y < sqrtMap x + 1}, (isOpen_lt continuous_sqrtMap continuous_const).mem_nhds (by simp),
    sqrtMap x + 1, fun y hy => by
      rw [abs_of_nonneg (by unfold sqrtMap; positivity)]
      exact hy.le⟩

/-- The square root of the absolute value is not polynomially Lipschitz: at zero its difference quotient is unbounded. -/
lemma not_polyLip_sqrtMap : ¬ PolyLip sqrtMap := by
  rintro ⟨A, e, hA, -, hl⟩
  set C : ℝ := A * 2 ^ e with hC
  have hC0 : 0 ≤ C := by positivity
  set t : ℝ := 1 / (C + 1) ^ 2 with ht
  have ht0 : 0 < t := by positivity
  have ht1 : t ≤ 1 := by
    rw [ht, div_le_one (by positivity)]
    nlinarith
  have h := hl (fun _ => t) 0
  have hn : ‖(fun _ : Fin 1 => t)‖ = t := by
    simp [abs_of_pos ht0]
  simp only [sqrtMap, Pi.zero_apply, abs_zero, Real.sqrt_zero, sub_zero, norm_zero, add_zero, hn, abs_of_pos ht0,
    abs_of_nonneg (Real.sqrt_nonneg _)] at h
  have h2 : (1 + t) ^ e ≤ 2 ^ e := pow_le_pow_left₀ (by linarith) (by linarith) _
  have hs : √t = 1 / (C + 1) := by
    rw [ht, one_div, Real.sqrt_inv, Real.sqrt_sq (by positivity), one_div]
  have h3 : A * (1 + t) ^ e * t ≤ C * t := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h2 hA) ht0.le
  have h4 := h.trans h3
  rw [hs, ht] at h4
  rw [div_le_iff₀ (by positivity)] at h4
  field_simp at h4
  nlinarith

end Sqrt

section Jet

variable {k L : ℕ}

/-- A polynomially bounded Borel gate that ignores the scalars is a polynomial jet: its mixed derivatives vanish. -/
lemma polyJet_indep {α : Row k → ℝ} (hα : Measurable α) (hb : PolyBounded α) :
    PolyJet fun (u : Row k) (_ : Row L) => α u := by
  obtain ⟨A, hA, d, hd⟩ := hb.exists_nonneg
  refine ⟨A, d, 0, fun u a _ => if a = base L then α u else 0, fun c r hr hr1 => ?_⟩
  refine ⟨fun u => ?_, fun a => ?_, fun u => ?_, fun u a θ _ => ?_⟩
  · funext θ
    simp
  · by_cases ha : a = base L
    · simp only [ha, ↓reduceIte]
      exact hα.comp measurable_fst
    · simp [ha]
  · have : cubeJ c r (fun a _ => if a = base L then α u else 0) = pullJ (Fin.elim0 : Fin 0 → Fin L) fun _ _ => α u := by
      funext a x
      by_cases ha : a = base L
      · subst ha
        simp [cubeJ, pullJ, base]
      · have : ¬ ∀ i, a i = true → i ∈ range (Fin.elim0 : Fin 0 → Fin L) := fun h' => ha (funext fun i => by
          cases hai : a i
          · rfl
          · exact absurd (h' i hai) (by simp))
        simp only [pullJ, this, cubeJ, ha, ite_false, mul_zero]
    rw [this]
    exact JReg.pull (fun a => a.elim0) trivial
  · by_cases ha : a = base L
    · simpa [ha] using hd u
    · simp only [ha, ite_false, abs_zero]
      positivity

end Jet

section Usage

/-- The program of `rmsUsage` with a second scalar, the square root map of the first, which is the constant zero
moment. -/
def sqrtProgram : Program Bool 1 2 where
  mat _ := 0
  tr k := decide (k = 1)
  source _ := false
  target _ := true
  time _ := 1
  ordered := fun _ _ _ => le_rfl
  scalar j := match j with
    | ⟨0, _⟩ => .moment fun _ => 0
    | ⟨1, _⟩ => .map sqrtMap
  φ k x := if k = 0 then 1 else eg x.1 0
  momentClass _ := true

def sqrtUsage : Usage Bool 1 2 where
  skeleton := sqrtProgram
  reads k := if k = 1 then {0} else ∅
  causal := by
    intro k j hj
    by_cases hk : k = 1
    · obtain rfl : j = 0 := by simpa [hk] using hj
      subst hk
      exact ⟨by decide, rfl⟩
    · simp [hk] at hj

lemma sqrt_gate_zero (u : Row 0) (θ : Row 2) : sqrtUsage.skeleton.gate 0 u θ = 1 := rfl

lemma sqrt_gate_one (u : Row 1) (θ : Row 2) : sqrtUsage.skeleton.gate 1 u θ = eg u 0 := by
  have hm : sqrtUsage.skeleton.mask (sqrtUsage.skeleton.inputClass 1) u = u := by
    funext j
    obtain rfl : j = 0 := Subsingleton.elim _ _
    rfl
  simp only [BorelFeedback.VarDim.Program.gate, hm]
  rfl

lemma sqrt_gate_jet : ∀ k < 2, PolyJet (sqrtUsage.skeleton.gate k) := by
  intro k hk
  interval_cases k
  · have e : sqrtUsage.skeleton.gate 0 = fun (u : Row 0) (_ : Row 2) => (1 : ℝ) := by
      funext u θ
      exact sqrt_gate_zero u θ
    rw [e]
    exact polyJet_indep measurable_const (PolyBounded.const 1)
  · have e : sqrtUsage.skeleton.gate 1 = fun (u : Row 1) (_ : Row 2) => eg u 0 := by
      funext u θ
      exact sqrt_gate_one u θ
    rw [e]
    exact polyJet_indep (measurable_eg _ _) (polyBounded_eg 0)

lemma sqrt_borel : sqrtUsage.skeleton.jointBorel 2 := by
  refine ⟨⟨fun k hk => (sqrt_gate_jet k hk).measurable, fun j => ?_⟩, fun j => ?_⟩
  · fin_cases j
    · exact measurable_const
    · trivial
  · fin_cases j
    · trivial
    · exact continuous_sqrtMap.measurable

theorem sqrt_admissible : Admissible sqrtUsage 2 where
  borel := sqrt_borel
  reads k hk θ u v h := by
    interval_cases k
    · rfl
    · change sqrtUsage.skeleton.gate 1 u θ = sqrtUsage.skeleton.gate 1 v θ
      rw [sqrt_gate_one, sqrt_gate_one]
      have := h 0 (by simp [sqrtUsage])
      simp [eg, this]
  gate_jet := sqrt_gate_jet
  moment_jet ℓ ψ h := by
    fin_cases ℓ
    · change (BorelFeedback.Scalar.moment fun _ => (0 : ℝ)) = BorelFeedback.Scalar.moment ψ at h
      obtain rfl := BorelFeedback.Scalar.moment.inj h
      exact polyJet_indep (α := fun _ => (0 : ℝ)) measurable_const (PolyBounded.const 0)
    · exact absurd h (by simp [sqrtUsage, sqrtProgram])
  map_bdd ℓ Φ h := by
    fin_cases ℓ
    · exact absurd h (by simp [sqrtUsage, sqrtProgram])
    · change BorelFeedback.Scalar.map sqrtMap = BorelFeedback.Scalar.map Φ at h
      obtain rfl := BorelFeedback.Scalar.map.inj h
      exact sqrtMap_locBdd
  simple a ha b hb hab := by
    simp only [Set.mem_Iio] at ha hb
    interval_cases a <;> interval_cases b <;> first | rfl | exact absurd hab (by decide)

lemma sqrt_gate_eq_zero_iff {k : ℕ} (hk : k < 2) (u : Row k) (θ θ' : Row 2) :
    sqrtUsage.skeleton.gate k u θ = 0 ↔ sqrtUsage.skeleton.gate k u θ' = 0 := by
  interval_cases k
  · simp [sqrt_gate_zero]
  · simp [sqrt_gate_one]

theorem sqrt_mapsCont {R : WithTop ℝ} : MapsCont sqrtUsage 2 R := fun ℓ Φ h => by
  fin_cases ℓ
  · exact absurd h (by simp [sqrtUsage, sqrtProgram])
  · change BorelFeedback.Scalar.map sqrtMap = BorelFeedback.Scalar.map Φ at h
    obtain rfl := BorelFeedback.Scalar.map.inj h
    exact ⟨Set.univ, isOpen_univ, Set.subset_univ _, continuous_sqrtMap.continuousOn⟩

theorem sqrt_not_polyMaps : ¬ PolyMaps sqrtUsage := fun hp =>
  not_polyLip_sqrtMap (hp ⟨1, by omega⟩ sqrtMap rfl)

/-- The hypotheses of `dyck_feedback_rate` hold at a usage whose scalar map is continuous, locally bounded and not
polynomially Lipschitz, so the polynomial rates do not apply to it. -/
theorem sqrt_usage_witness : Admissible sqrtUsage 2 ∧ (∀ ℓ : Fin 2, sqrtUsage.skeleton.time ℓ ≤ 2) ∧
    (∀ R : ℝ, MapsCont sqrtUsage 2 R ∧ Dich sqrtUsage 2 R) ∧ ¬ PolyMaps sqrtUsage :=
  ⟨sqrt_admissible, fun _ => Nat.le_succ 1, fun _ => ⟨sqrt_mapsCont, dich_of_zero_iff fun _ hk u θ θ' =>
    sqrt_gate_eq_zero_iff hk u θ θ'⟩, sqrt_not_polyMaps⟩

/-- `dyck_feedback_rate` at the square root usage: the final scalars track their population values at every order. -/
theorem sqrt_feedback_rate {R : ℝ} (c : Bool) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion sqrtUsage 2 R, matsLaw 1 (Width n)
      {W | ε ≤ |sqrtUsage.skeleton.average .input n c (fun _ : Row 2 × Row 2 => 0) W -
          sqrtUsage.skeleton.realLimit (moving sqrtUsage n) c (fun _ : Row 2 × Row 2 => 0)| ∨
        ε ≤ ‖sqrtUsage.skeleton.parameters .input n 2 W - thetaStar sqrtUsage n 2‖} ≤
        ENNReal.ofReal (B / (minDim n.val : ℝ) ^ s) := by
  obtain ⟨A, q, e, hJ⟩ := polyJet_indep (k := 2) (L := 2) (α := fun _ => (0 : ℝ)) measurable_const
    (PolyBounded.const 0)
  exact dyck_feedback_rate sqrt_admissible sqrt_mapsCont (dich_of_zero_iff fun _ hk u θ θ' =>
    sqrt_gate_eq_zero_iff hk u θ θ') (fun _ => Nat.le_succ 1) c hε (fun _ => fun _ => 0) ⟨A, q, e, fun _ _ => hJ⟩ s

end Usage

end TensorEngine.DyckTracking
