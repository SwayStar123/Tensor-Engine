import TensorEngine.Proofs.Core.Program

open TensorEngine.Ops
noncomputable section
namespace TensorEngine.Core.Interval

/-- The algebra with one value, total everywhere. -/
def unitOps : Ops Unit :=
  ⟨fun _ => (), (), fun _ => (), (), fun _ _ => (), fun _ _ => (), fun _ _ => (), fun _ => (), fun _ => (),
    fun _ => some (), fun _ => some (), fun _ => (), fun _ => some (), fun _ => (), fun _ => (), fun _ => some (), fun _ => some (),
    fun _ => some (), fun _ => some (), fun _ => some ()⟩

lemma unitOps_run : ∀ (p : List Instr) (st : Slots Unit) (n : ℕ), ∃ st', unitOps.run p st n = some st'
  | [], st, _ => ⟨st, rfl⟩
  | ins :: p, st, n => by
    obtain ⟨a, ha⟩ : ∃ a, unitOps.step st n ins = some a := by cases ins <;> exact ⟨(), rfl⟩
    simpa only [Ops.run, ha, Option.bind_some] using unitOps_run p (st.push a) (n + 1)

lemma continuous_softplusR : Continuous softplusR :=
  (continuous_const.add Real.continuous_exp).log fun t => (add_pos one_pos (Real.exp_pos t)).ne'

variable {α : Type}

/-- Lift the program to functions of an arbitrary measurable input. -/
def funOps (X : α → ℝ) (B : ℕ → α → ℝ) : Ops (α → ℝ) where
  rat q _ := q
  pi _ := Real.pi
  param := B
  var := X
  add := (· + ·)
  sub := (· - ·)
  mul := (· * ·)
  neg := (-·)
  sq f x := f x ^ 2
  inv f := some (fun x => (f x)⁻¹)
  sqrt f := some (Real.sqrt ∘ f)
  exp f := Real.exp ∘ f
  log1p f := some fun x => Real.log (1 + f x)
  tanh f := Real.tanh ∘ f
  erf f := ScalarErf.erf ∘ f
  sin f := some (Real.sin ∘ f)
  softplus f := some (softplusR ∘ f)
  atan f := some (Real.arctan ∘ f)
  abs f := some (|f ·|)
  sign f := some (Real.sign ∘ f)

lemma fun_eval (X : α → ℝ) (B : ℕ → α → ℝ) (x : α) :
    Ops.Sound (fun a f => a = f x) (valOps (fun i => B i x) (X x)) (funOps X B) := by
  constructor <;> intros <;> simp_all [funOps, valOps] <;> subst_vars <;> rfl

lemma fun_meas [MeasurableSpace α] {X : α → ℝ} {B : ℕ → α → ℝ} (hx : Measurable X) (hb : ∀ i, Measurable (B i)) :
    Ops.Sound (fun f _ => Measurable f) (funOps X B) unitOps where
  rat _ := measurable_const
  pi := measurable_const
  param := hb
  var := hx
  add ha hb := ha.add hb
  sub ha hb := ha.sub hb
  mul ha hb := ha.mul hb
  neg ha := ha.neg
  sq ha := ha.pow_const 2
  inv ha _ := ⟨_, rfl, measurable_inv.comp ha⟩
  sqrt ha _ := ⟨_, rfl, Real.continuous_sqrt.measurable.comp ha⟩
  exp ha := Real.measurable_exp.comp ha
  log1p ha _ := ⟨_, rfl, Real.measurable_log.comp (measurable_const.add ha)⟩
  tanh ha := continuous_tanh'.measurable.comp ha
  erf ha := continuous_erf.measurable.comp ha
  sin ha _ := ⟨_, rfl, Real.measurable_sin.comp ha⟩
  softplus ha _ := ⟨_, rfl, continuous_softplusR.measurable.comp ha⟩
  atan ha _ := ⟨_, rfl, Real.continuous_arctan.measurable.comp ha⟩
  abs ha _ := ⟨_, rfl, continuous_abs.measurable.comp ha⟩
  sign ha _ := by
    have hs : Measurable Real.sign := Measurable.ite measurableSet_Iio measurable_const
      (Measurable.ite measurableSet_Ioi measurable_const measurable_const)
    exact ⟨_, rfl, hs.comp ha⟩

lemma varying [MeasurableSpace α] {X : α → ℝ} {B : α → ℕ → ℝ} (hx : Measurable X)
    (hb : ∀ i, Measurable fun x => B x i) (p : List Instr) (k : ℕ) :
    Measurable fun x => denote p k (B x) (X x) := by
  obtain ⟨St, hSt⟩ := unitOps_run p [] 0
  obtain ⟨st, hs, hr⟩ := Ops.slot_rel (fun_meas (B := fun i x => B x i) hx hb) hSt
  convert (hr k) using 1
  funext x
  obtain ⟨s, h, r⟩ := Ops.slot_rel (fun_eval _ _ x) hs
  simpa only [denote, h, Option.elim_some] using r k

end TensorEngine.Core.Interval
