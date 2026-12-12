/- Measurability of the AdamNet IR: for a regular net, the executed run, its row expressions, moments and
   own updates are measurable in the program's array (every map of an instruction is continuous). -/
import TensorEngine.Proofs.AdamNet.Exec
import TensorEngine.Proofs.AttentionAdam.MatrixInvariant
import TensorEngine.Proofs.NetLaw.Lemmas

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX AttentionAdam

variable {Tag Mat Vec : Type} [Fintype Tag] {net : Net Tag Mat Vec} {ker : NonSmooth.PExpr 1 → Prop}
  {α : Type*} [MeasurableSpace α] {n : ℕ}

/-- A measurable matrix state: its weight and both moments. -/
def MeasMS {α : Type*} [MeasurableSpace α] {m k : ℕ} (M : α → MatrixState m k) : Prop :=
  Measurable (fun x => (M x).weight) ∧ Measurable (fun x => (M x).first) ∧ Measurable (fun x => (M x).second)

/-- A matrix Adam step on a measurable gradient keeps the state measurable. -/
lemma MeasMS.step {α : Type*} [MeasurableSpace α] {m k : ℕ} {M : α → MatrixState m k} (hM : MeasMS M)
    (a : AdamMlp.Cfg) (lr : ℝ) (s : ℕ) {g : α → Fin m → Fin k → ℝ} (hg : Measurable g) :
    MeasMS fun x => matrixStep a lr s (g x) (M x) := by
  obtain ⟨hw, h1, h2⟩ := hM
  have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
  simp only [MeasMS, matrixStep, Training.adamUpd]
  refine ⟨?_, ?_, ?_⟩ <;> fun_prop

/-! ### Measurability of the IR -/

omit [Fintype Tag] in
/-- A regular row expression is measurable in its rows, moments and parameters. -/
theorem RE.measurable_eval {bdd : Vec → Prop} {u m : α → Tag → ℝ} {w : α → Vec → ℝ}
    (hu : ∀ a, Measurable fun x => u x a) (hm : ∀ a, Measurable fun x => m x a)
    (hw : ∀ v, Measurable fun x => w x v) :
    ∀ e : RE Tag Vec, e.RegWith ker bdd → Measurable fun x => e.eval (u x) (m x) (w x)
  | .row a, _ => hu a
  | .vpar v, _ => hw v
  | .cst _, _ => measurable_const
  | .sum es, h => Finset.measurable_sum _ fun i _ => measurable_eval hu hm hw (es i) (h i)
  | .scl _ ms e, h =>
      (h.1.choose_spec.choose_spec.continuous.measurable.comp (measurable_pi_iff.2 fun j => hm (ms j))).mul
        (measurable_eval hu hm hw e h.2)
  | .lip _ e, h => h.1.continuous.measurable.comp (measurable_eval hu hm hw e h.2)
  | .bmul _ e e', h =>
      ((NonSmooth.PExpr.measurable_eval _ h.2.1.wf).comp (measurable_pi_iff.2 fun i => by
        fin_cases i
        exact measurable_eval hu hm hw e h.2.2.2.1)).mul
        (measurable_eval hu hm hw e' h.2.2.2.2)
  | .vmul v e, h => (hw v).mul (measurable_eval hu hm hw e h.2)

namespace Net

variable (hins : ∀ a, (net.ins a).RegWith ker net.Bdd)
include hins

/-- The rows are measurable in the matrix-use outputs, moments and parameters. -/
theorem measurable_rowVal {fb m : α → Tag → ℝ} {w : α → Vec → ℝ} (hfb : ∀ a, Measurable fun x => fb x a)
    (hm : ∀ a, Measurable fun x => m x a) (hw : ∀ v, Measurable fun x => w x v) (a : Tag) :
    Measurable fun x => net.rowVal (fb x) (m x) (w x) a := by
  induction hk : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  rcases hi : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
  · simp only [rowVal_of_fwd hi]
    exact hfb a
  · simp only [rowVal_of_bwd hi]
    exact hfb a
  · have hR := hins a
    rw [hi] at hR
    simp only [rowVal_of_row hi]
    refine RE.measurable_eval (u := fun x b => if _h : net.N.rk b < net.N.rk a then net.rowVal (fb x) (m x) (w x) b
      else 0) (fun b => ?_) hm hw e hR
    by_cases hb : net.N.rk b < net.N.rk a
    · simp only [hb, ↓reduceDIte]
      exact ih _ (hk ▸ hb) b rfl
    · simp only [hb, ↓reduceDIte]
      exact measurable_const
  · simp only [rowVal_of_mom hi]
    exact measurable_const

/-- A row expression is measurable in the matrix-use outputs, moments and parameters. -/
theorem measurable_ev {fb m : α → Tag → ℝ} {w : α → Vec → ℝ} (hfb : ∀ a, Measurable fun x => fb x a)
    (hm : ∀ a, Measurable fun x => m x a) (hw : ∀ v, Measurable fun x => w x v) {e : RE Tag Vec}
    (he : e.RegWith ker net.Bdd) : Measurable fun x => net.ev (fb x) (m x) (w x) e :=
  RE.measurable_eval (measurable_rowVal hins hfb hm hw) hm hw e he

/-- The matrix-use outputs and moments of ranks below a, read inside the pass of a. -/
private abbrev passFb (net : Net Tag Mat Vec) (W : α → Mat → Fin n → Fin n → ℝ) (w : α → Vec → Fin n → ℝ) (a : Tag)
    (x : α) (b : Tag) : Fin n → ℝ := if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).1 else 0

private abbrev passM (net : Net Tag Mat Vec) (W : α → Mat → Fin n → Fin n → ℝ) (w : α → Vec → Fin n → ℝ) (a : Tag)
    (x : α) (b : Tag) : ℝ := if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).2 else 0

variable {W : α → Mat → Fin n → Fin n → ℝ} {w : α → Vec → Fin n → ℝ}
  (hW : ∀ k i j, Measurable fun x => W x k i j) (hw : ∀ v i, Measurable fun x => w x v i)
include hW hw

/-- The matrix-use outputs and the moments of a pass are measurable in the weights. -/
theorem measurable_pass (a : Tag) :
    (∀ i, Measurable fun x => (net.pass (W x) (w x) a).1 i) ∧ Measurable fun x => (net.pass (W x) (w x) a).2 := by
  induction hk : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  have hfb : ∀ b i, Measurable fun x => passFb net W w a x b i := fun b i => by
    by_cases hb : net.N.rk b < net.N.rk a
    · simp only [passFb, hb, ↓reduceDIte]
      exact (ih _ (hk ▸ hb) b rfl).1 i
    · simp only [passFb, hb, ↓reduceDIte]
      exact measurable_const
  have hm : ∀ b, Measurable fun x => passM net W w a x b := fun b => by
    by_cases hb : net.N.rk b < net.N.rk a
    · simp only [passM, hb, ↓reduceDIte]
      exact (ih _ (hk ▸ hb) b rfl).2
    · simp only [passM, hb, ↓reduceDIte]
      exact measurable_const
  have hx : ∀ e : RE Tag Vec, e.RegWith ker net.Bdd → ∀ i, Measurable fun x =>
      net.ev (fun b => passFb net W w a x b i) (passM net W w a x) (fun v => w x v i) e :=
    fun e he i => measurable_ev hins (fun b => hfb b i) hm (fun v => hw v i) he
  have hR := hins a
  rcases hi : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
  · rw [hi] at hR
    have h : ∀ x, net.pass (W x) (w x) a = (Ops.linear (1 / Real.sqrt n) (W x k') fun i =>
        net.ev (fun b => passFb net W w a x b i) (passM net W w a x) (fun v => w x v i) e, 0) :=
      fun x => by
      rw [pass]
      simp only [hi]
    simp only [h]
    refine ⟨fun i => ?_, measurable_const⟩
    simp only [Ops.linear_apply]
    exact (Finset.measurable_sum _ fun j _ => (hW k' i j).mul (hx e hR j)).mul_const _
  · rw [hi] at hR
    have h : ∀ x, net.pass (W x) (w x) a = (Ops.linearT (1 / Real.sqrt n) (W x k') fun i =>
        net.ev (fun b => passFb net W w a x b i) (passM net W w a x) (fun v => w x v i) e, 0) :=
      fun x => by
      rw [pass]
      simp only [hi]
    simp only [h]
    refine ⟨fun j => ?_, measurable_const⟩
    simp only [Ops.linearT_apply]
    exact (Finset.measurable_sum _ fun i _ => (hx e hR i).mul (hW k' i j)).mul_const _
  · have h : ∀ x, net.pass (W x) (w x) a = (0, 0) := fun x => by
      rw [pass]
      simp only [hi]
    simp only [h]
    exact ⟨fun _ => measurable_const, measurable_const⟩
  · rw [hi] at hR
    have h : ∀ x, net.pass (W x) (w x) a = (0, (∑ i,
        net.ev (fun b => passFb net W w a x b i) (passM net W w a x) (fun v => w x v i) e *
        net.ev (fun b => passFb net W w a x b i) (passM net W w a x) (fun v => w x v i) e') / n) :=
      fun x => by
      rw [pass]
      simp only [hi]
    simp only [h]
    exact ⟨fun _ => measurable_const,
      (Finset.measurable_sum _ fun i _ => (hx e hR.1 i).mul (hx e' hR.2 i)).div_const _⟩

/-- A row expression of the network is measurable in the weights. -/
theorem measurable_reW {e : RE Tag Vec} (he : e.RegWith ker net.Bdd) (i : Fin n) :
    Measurable fun x => net.reW (W x) (w x) e i :=
  measurable_ev hins (fun b => (measurable_pass hins hW hw b).1 i)
    (fun b => (measurable_pass hins hW hw b).2) (fun v => hw v i) he

/-- A moment of the network is measurable in the weights. -/
theorem measurable_momW (a : Tag) : Measurable fun x => net.momW (W x) (w x) a :=
  (measurable_pass hins hW hw a).2

end Net

/-- A state that is measurable in the parameter x: its weights and Adam moments. -/
def MeasState (S : α → State Mat Vec n) : Prop :=
  (∀ k, MeasMS fun x => (S x).mat k) ∧ ∀ v, MeasMS fun x => (S x).vec v

lemma MeasState.W {S : α → State Mat Vec n} (h : MeasState S) (k : Mat) (i j : Fin n) :
    Measurable fun x => (S x).W k i j :=
  (measurable_pi_apply j).comp ((measurable_pi_apply i).comp (h.1 k).1)

lemma MeasState.w {S : α → State Mat Vec n} (h : MeasState S) (v : Vec) (i : Fin n) :
    Measurable fun x => (S x).w v i :=
  (measurable_pi_apply 0).comp ((measurable_pi_apply i).comp (h.2 v).1)

namespace Net

section Run

variable (hreg : net.RegWith ker)
include hreg

/-- A step of Adam keeps a state measurable. -/
theorem measurable_step {S : α → State Mat Vec n} (h : MeasState S) (s : ℕ) :
    MeasState fun x => net.step s (S x) := by
  refine ⟨fun k => ?_, fun v => ?_⟩
  · refine (h.1 k).step _ _ _ (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
    refine Finset.measurable_sum _ (fun p _ => ?_) |>.div_const _
    exact (measurable_reW hreg.ins h.W h.w (hreg.mgrad k p).1 i).mul
      (measurable_reW hreg.ins h.W h.w (hreg.mgrad k p).2 j)
  · refine (h.2 v).step _ _ _ (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ => ?_)
    refine Finset.measurable_sum _ (fun p _ => ?_) |>.div_const _
    exact (measurable_reW hreg.ins h.W h.w (hreg.vgrad v p).1 i).mul
      (measurable_reW hreg.ins h.W h.w (hreg.vgrad v p).2 i)

/-- The run from measurable initial matrices and vector inits is measurable at every step. -/
theorem measurable_run {W₀ : α → Mat → Fin n → Fin n → ℝ} {g : α → Vec → Fin n → ℝ}
    (hW₀ : ∀ k i j, Measurable fun x => W₀ x k i j) (hg : ∀ v i, Measurable fun x => g x v i) (t : ℕ) :
    MeasState fun x => net.run (W₀ x) (g x) t := by
  induction t with
  | zero =>
    refine ⟨fun k => ⟨?_, ?_, ?_⟩, fun v => ⟨?_, ?_, ?_⟩⟩
    all_goals simp only [run, init, matrixInit]
    · exact measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => hW₀ k i j
    · exact measurable_const
    · exact measurable_const
    · refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ => ?_
      unfold initVec
      cases net.vinit v
      · exact hg v i
      · exact measurable_const
    · exact measurable_const
    · exact measurable_const
  | succ t ih => exact measurable_step hreg ih t

end Run

section Exec

variable [Fintype Mat] [Fintype Vec] (hreg : net.RegWith ker) (T t : ℕ)
include hreg

theorem measurable_exRun : MeasState fun Ws : Idx (net.nMat T) n → ℝ => net.exRun T Ws t :=
  measurable_run hreg (fun k i j => measurable_pi_apply (net.matIdx T k, i, j))
    (fun v i => (measurable_pi_apply i).comp (measurable_gaussianColumn (net.freshIdx T (net.vslot v)))) t

/-- A moment of the executed run is measurable in the program's array. -/
theorem measurable_exMom (a : Tag) :
    Measurable fun Ws : Idx (net.nMat T) n → ℝ => net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w a :=
  measurable_momW hreg.ins (measurable_exRun hreg T t).W (measurable_exRun hreg T t).w a

/-- A row expression of the executed run is measurable in the program's array. -/
theorem measurable_exRow {e : RE Tag Vec} (he : e.RegWith ker net.Bdd) (i : Fin n) :
    Measurable fun Ws : Idx (net.nMat T) n → ℝ =>
      net.reW (net.exRun T Ws t).W (net.exRun T Ws t).w e i :=
  measurable_reW hreg.ins (measurable_exRun hreg T t).W (measurable_exRun hreg T t).w he i

/-- The executed own update of a matrix at coordinate i is measurable in the program's array. -/
theorem measurable_exOwn (k : Mat) {e : RE Tag Vec} (he : e.RegWith ker net.Bdd) (i : Fin n) :
    Measurable fun Ws : Idx (net.nMat T) n → ℝ => Ops.linear (1 / Real.sqrt n)
      (fun i j => (net.exRun T Ws (t + 1)).W k i j - (net.exRun T Ws t).W k i j)
      (net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w e) i := by
  simp only [Ops.linear_apply]
  exact (Finset.measurable_sum _ fun j _ =>
    (((measurable_exRun hreg T (t + 1)).W k i j).sub ((measurable_exRun hreg T t).W k i j)).mul
      (measurable_exRow hreg T (t + 1) he j)).mul_const _

/-- The executed vector own update at coordinate i is measurable in the program's array. -/
theorem measurable_exVown {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).RegWith ker net.Bdd)
    (i : Fin n) :
    Measurable fun Ws : Idx (net.nMat T) n → ℝ => ∑ d, ((net.exRun T Ws (t + 1)).w (vs d) i -
      (net.exRun T Ws t).w (vs d) i) * net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w (rs d) i :=
  Finset.measurable_sum _ fun d _ =>
    (((measurable_exRun hreg T (t + 1)).w (vs d) i).sub ((measurable_exRun hreg T t).w (vs d) i)).mul
      (measurable_exRow hreg T (t + 1) (hrs d) i)

end Exec

end Net

end TensorEngine.Programs.AdamNet
