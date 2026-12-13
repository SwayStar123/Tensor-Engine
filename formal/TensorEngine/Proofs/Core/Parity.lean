import TensorEngine.Core.Parity
import TensorEngine.Proofs.Core.Gauss

/-! Soundness of the parity decider (`Core/Parity.lean`): an `odd` slot is an odd function of var, an `even` one an
even function (`parity_sound`), so an `odd` slot's Gaussian expectation is 0 (`parity_odd_expectation`). -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Core.Interval

/-- What a parity says of a real jet's value function. -/
def ParRel (F : ℝ → RJ) : Parity → Prop
  | .odd => ∀ z, (F (-z)).v = -(F z).v
  | .even => ∀ z, (F (-z)).v = (F z).v
  | .unknown => True

lemma apply_rel {F : ℝ → RJ} {A : Parity} (g : ℝ → ℝ) {F' : ℝ → RJ} (hF' : ∀ z, (F' z).v = g (F z).v)
    (h : ParRel F A) : ParRel F' A.apply := by
  cases A <;> simp only [ParRel, Parity.apply] at h ⊢
  intro z
  rw [hF', hF', h z]

lemma odd_rel {F : ℝ → RJ} {A : Parity} {g : ℝ → ℝ} (hg : ∀ t, g (-t) = -g t) {F' : ℝ → RJ}
    (hF' : ∀ z, (F' z).v = g (F z).v) (h : ParRel F A) : ParRel F' A := by
  cases A <;> simp only [ParRel] at h ⊢ <;> intro z <;> rw [hF', hF', h z]
  exact hg _

lemma add_rel {F₁ F₂ F' : ℝ → RJ} {A B : Parity} {op : ℝ → ℝ → ℝ} (hop : ∀ x y, op (-x) (-y) = -op x y)
    (hF' : ∀ z, (F' z).v = op (F₁ z).v (F₂ z).v) (ha : ParRel F₁ A) (hb : ParRel F₂ B) :
    ParRel F' (A.add B) := by
  cases A <;> cases B <;> simp only [ParRel, Parity.add] at ha hb ⊢ <;> intro z <;> rw [hF', hF', ha z, hb z]
  exact hop _ _

lemma mul_rel {F₁ F₂ F' : ℝ → RJ} {A B : Parity} (hF' : ∀ z, (F' z).v = (F₁ z).v * (F₂ z).v)
    (ha : ParRel F₁ A) (hb : ParRel F₂ B) : ParRel F' (A.mul B) := by
  cases A <;> cases B <;> simp only [ParRel, Parity.mul] at ha hb ⊢ <;> intro z <;> rw [hF', hF', ha z, hb z] <;>
    ring

lemma parity_rel (ρ : ℕ → ℝ) : Ops.Sound ParRel (jetOps ρ) parityOps where
  rat _ _ := rfl
  pi _ := rfl
  param _ _ := rfl
  var _ := rfl
  add ha hb := add_rel (op := (· + ·)) (fun x y => by ring) (fun _ => rfl) ha hb
  sub ha hb := add_rel (op := (· - ·)) (fun x y => by ring) (fun _ => rfl) ha hb
  mul ha hb := mul_rel (fun _ => rfl) ha hb
  neg ha := odd_rel (g := (- ·)) (fun _ => rfl) (fun _ => rfl) ha
  sq ha := mul_rel (fun _ => by simp [jetOps, sq]) ha ha
  inv ha hB := ⟨_, rfl, (Option.some_inj.mp hB) ▸ odd_rel (g := (·⁻¹)) (fun t => inv_neg) (fun _ => rfl) ha⟩
  sqrt ha hB := ⟨_, rfl, (Option.some_inj.mp hB) ▸ apply_rel Real.sqrt (fun _ => rfl) ha⟩
  exp ha := apply_rel Real.exp (fun _ => rfl) ha
  log1p ha hB := ⟨_, rfl, Option.some.inj hB ▸ apply_rel (fun t => Real.log (1+t)) (fun _ => rfl) ha⟩
  tanh ha := odd_rel Real.tanh_neg (fun _ => rfl) ha
  erf ha := odd_rel ErfBridge.erf_neg (fun _ => rfl) ha
  sin ha hB := ⟨_, rfl, (Option.some_inj.mp hB) ▸ odd_rel Real.sin_neg (fun _ => rfl) ha⟩
  softplus ha hB := ⟨_, rfl, (Option.some_inj.mp hB) ▸ apply_rel softplusR (fun _ => rfl) ha⟩
  abs {a A B} ha hB := by
    refine ⟨_, rfl, Option.some_inj.mp hB ▸ ?_⟩
    cases A <;> simp only [Parity.mul, ParRel] at ha ⊢ <;> intro z <;> simp [RJ.comp, ha z]
  sign ha hB := ⟨_, rfl, Option.some_inj.mp hB ▸ odd_rel (g := Real.sign) (fun _ => Real.sign_neg) (fun _ => rfl) ha⟩

/-- **The parity decider is sound**: for every parameter, an `odd` slot is an odd function of var and an `even`
slot an even one. -/
theorem parity_sound {p : List Instr} {ks : List ℕ} {Ps : List Parity} (h : parityOps.outs p ks = some Ps)
    (ρ : ℕ → ℝ) : Ps.length = ks.length ∧ ∀ i (hi : i < ks.length) (hP : i < Ps.length),
      (Ps[i] = .odd → ∀ z, denote p ks[i] ρ (-z) = -denote p ks[i] ρ z) ∧
        (Ps[i] = .even → ∀ z, denote p ks[i] ρ (-z) = denote p ks[i] ρ z) := by
  obtain ⟨St, hSt, rfl⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨st, hst, hrel⟩ := Ops.slot_rel (parity_rel ρ) hSt
  refine ⟨by simp, fun i hi _ => ?_⟩
  simp only [List.getElem_map, denote_eq_slot hst]
  have hr := hrel ks[i]
  refine ⟨fun e => ?_, fun e => ?_⟩ <;> rw [e] at hr <;> exact hr

/-- An `odd` slot's Gaussian expectation is 0, for every parameter. -/
theorem parity_odd_expectation {p : List Instr} {ks : List ℕ} {Ps : List Parity} (h : parityOps.outs p ks = some Ps)
    (ρ : ℕ → ℝ) (i : ℕ) (hi : i < ks.length) (hP : i < Ps.length) (hodd : Ps[i] = .odd) :
    ∫ z, denote p ks[i] ρ z ∂(gaussianReal 0 1) = 0 := by
  have hf := (parity_sound h ρ).2 i hi hP |>.1 hodd
  have e := integral_neg_eq_self (fun z => denote p ks[i] ρ z * gaussianPDFReal 0 1 z) volume
  simp only [hf, pdf_neg, neg_mul, integral_neg] at e
  rw [integral_eq_mul_pdf]
  linarith

end TensorEngine.Core.Interval
