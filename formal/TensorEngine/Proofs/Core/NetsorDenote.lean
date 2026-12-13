/- A tape (`Core/Tape.lean`) as a NETSOR⊤+ program (`Programs/Resampling/Spec.lean`) and its master theorem, proved
   once for every tape; a compiled program's init pass (`Prog.tape`) is one. The base constants, learning rates,
   readout width and a continuous ℓ' are free (`Model`). -/
import TensorEngine.Proofs.Core.NetsorReg
import TensorEngine.Proofs.Programs.Resampling.Master

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Rate TensorEngine.Programs.GenX.ParamControlled

/-- The matrix a stage reads. -/
def Stage.mat : Stage → ℕ
  | .gvar m _ _ _ | .vec m | .mom m _ => m

/-- The terms a stage reads: a G-var's input, a moment's summand. -/
def Stage.terms : Stage → List Term
  | .gvar _ _ _ e | .mom _ e => [e]
  | .vec _ => []

variable (t : Tape) (μ : Model)

/-- The tape as a NETSOR⊤+ layout: a stage's row reads the earlier rows and moments at readout coordinate 0. -/
def Tape.denote : Spec (t.mats + 1) where
  mat a := ⟨((t.stages[a]?).map Stage.mat).getD 0 % (t.mats + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩
  tr a := match t.stages[a]? with
    | some (.gvar _ tr _ _) => tr
    | _ => false
  σ a := match t.stages[a]? with
    | some (.gvar _ _ sc _) => μ.κ sc
    | _ => 1
  φ a m u := match t.stages[a]? with
    | some (.gvar _ _ _ e) => e.eval μ (coord u) (coord m) 0
    | some (.vec _) => 1
    | _ => 0
  ψ b m u := match t.stages[b]? with
    | some (.mom _ e) => e.eval μ (coord u) (coord m) 0
    | _ => 0
  K := t.stages.length

/-- No term the tape reads hits a relu VJP's kink under the limit law. -/
def Tape.NoKink : Prop :=
  ∀ a < (t.denote μ).K, ∀ s, t.stages[a]? = some s → ∀ e ∈ s.terms, ∀ᵐ ξ ∂(stdPi a),
    ¬ e.Kinked μ (coord ((t.denote μ).row a ξ)) (coord fun b : Fin a => (t.denote μ).mstar b) 0

theorem measurable_stacked {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} (h : Measurable (Function.uncurry f)) :
    Measurable (GenX.NonSmooth.stacked f) := by
  have hs : Measurable fun v : Fin (a + a) → ℝ => ((fun b : Fin a => v (Fin.castAdd a b)), fun c : Fin a => v (Fin.natAdd a c)) :=
    (Measurable.of_eval fun _ => measurable_pi_apply _).prodMk (Measurable.of_eval fun _ => measurable_pi_apply _)
  exact h.comp hs

variable {t μ}

theorem Tape.measurable_φ (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (a : ℕ) :
    Measurable (Function.uncurry ((t.denote μ).φ a)) := by
  rcases h : t.stages[a]? with _ | s
  · simp only [Tape.denote, h]
    exact measurable_const
  · cases s <;> simp only [Tape.denote, h]
    case gvar => exact (Term.regular μ hℓ 0 _ 0).1
    all_goals exact measurable_const

theorem Tape.measurable_ψ (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (b : ℕ) :
    Measurable (Function.uncurry ((t.denote μ).ψ b)) := by
  rcases h : t.stages[b]? with _ | s
  · simp only [Tape.denote, h]
    exact measurable_const
  · cases s <;> simp only [Tape.denote, h]
    case mom => exact (Term.regular μ hℓ 0 _ 0).1
    all_goals exact measurable_const

/-- A tape is in the master theorem's class. -/
theorem Tape.classALoc (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hk : t.NoKink μ) :
    ClassALoc (t.denote μ) := by
  refine ⟨fun a _ => measurable_stacked (Tape.measurable_φ hℓ a), fun b _ => measurable_stacked (Tape.measurable_ψ hℓ b),
    fun a ha => ?_, fun b hb => ?_⟩
  · rcases h : t.stages[a]? with _ | s
    · simp only [Tape.denote, h]
      exact localRegAt_const _ _ _
    · cases s <;> simp only [Tape.denote, h]
      case gvar m tr sc e => exact Term.localRegAt μ hℓ e 0 _ (hk a ha _ h e (by simp [Stage.terms]))
      all_goals exact localRegAt_const _ _ _
  · rcases h : t.stages[b]? with _ | s
    · simp only [Tape.denote, h]
      exact localRegAt_const _ _ _
    · have hbK : b < (t.denote μ).K := (List.getElem?_eq_some_iff.1 h).1
      cases s <;> simp only [Tape.denote, h]
      case mom m e => exact Term.localRegAt μ hℓ e 0 _ (hk b hbK _ h e (by simp [Stage.terms]))
      all_goals exact localRegAt_const _ _ _

/-- **The master theorem for a tape**: under the pivot premise, `NoKink` and continuity of ℓ', the mean square of any
    term read at the horizon with no kink converges, at rate ideal `I`, to its limit's. -/
theorem Tape.converge {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hk : t.NoKink μ)
    (hP : (t.denote μ).pivots I (t.denote μ).K) (e : Term)
    (he : ∀ᵐ ξ ∂(stdPi (t.denote μ).K), ¬ e.Kinked μ (coord ((t.denote μ).row (t.denote μ).K ξ))
      (coord fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).mstar b) 0) :
    CvI I (matsLaw (t.mats + 1))
      (fun n W => (∑ i, e.eval μ (coord ((t.denote μ).rows (t.denote μ).K n W i))
        (coord fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).moment (t.denote μ).K b n W) 0 ^ 2) / n)
      (∫ ξ, e.eval μ (coord ((t.denote μ).row (t.denote μ).K ξ))
        (coord fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).mstar b) 0 ^ 2 ∂(stdPi (t.denote μ).K)) := by
  obtain ⟨_, h⟩ := master hI (t.denote μ) (t.classALoc hℓ hk) le_rfl hP
  have hreg := Term.localRegAt μ hℓ (.mul e e) 0 (fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).mstar b)
    (z := (t.denote μ).row (t.denote μ).K) (by
      filter_upwards [he] with ξ hξ h'
      exact h'.elim hξ hξ)
  have hf : (fun (m : Fin ((t.denote μ).K + 1) → ℝ) (u : Fin (t.denote μ).K → ℝ) => (Term.mul e e).eval μ (coord u)
      (coord m) 0) = fun m u => e.eval μ (coord u) (coord m) 0 ^ 2 := by
    funext m u
    exact (sq _).symm
  rw [hf] at hreg
  exact h (fun m u => e.eval μ (coord u) (coord m) 0 ^ 2) hreg

/-! ### Reading a term at an earlier stage -/

/-- `e` reads rows and moments below `a`, at readout coordinates below `R` (`d` inside a `sum` or `loss`). -/
def Term.Below (d R a : ℕ) : Term → Prop
  | .row j | .mom j => j < a
  | .rowR j | .momR j => j + R ≤ a
  | .c _ | .lr _ => True
  | .act _ e | .neg e => e.Below d R a
  | .vjp _ x y | .add x y | .mul x y => x.Below d R a ∧ y.Below d R a
  | .sum e | .loss e => e.Below d d a

theorem Term.eval_congr {a : ℕ} {u u' m m' : ℕ → ℝ} (hu : ∀ j < a, u j = u' j) (hm : ∀ j < a, m j = m' j) :
    ∀ (e : Term) {R : ℕ}, e.Below μ.dOut R a → ∀ r < R, e.eval μ u m r = e.eval μ u' m' r := by
  have hm' : ∀ (e : Term) {R : ℕ}, e.Below μ.dOut R a → ∀ r < R,
      e.eval μ (fun _ => 0) m r = e.eval μ (fun _ => 0) m' r := by
    intro e
    induction e with
    | row j | rowR j => exact fun _ _ _ => rfl
    | mom j => exact fun h _ _ => hm j h
    | momR j => exact fun h r hr => hm _ (by simp only [Term.Below] at h; omega)
    | c _ | lr _ => exact fun _ _ _ => rfl
    | act k e ih | neg e ih => exact fun h r hr => by simp only [Term.eval, ih h r hr]
    | vjp k x y ihx ihy | add x y ihx ihy | mul x y ihx ihy =>
      exact fun h r hr => by simp only [Term.eval, ihx h.1 r hr, ihy h.2 r hr]
    | sum e ih => exact fun h _ _ => by simp only [Term.eval]; exact Finset.sum_congr rfl fun r' _ => ih h r' r'.2
    | loss y ih =>
      exact fun h r _ => by simp only [Term.eval]; split_ifs <;> simp only [fun r' : Fin μ.dOut => ih h r' r'.2]
  intro e
  induction e with
  | row j => exact fun h _ _ => hu j h
  | rowR j => exact fun h r hr => hu _ (by simp only [Term.Below] at h; omega)
  | mom j => exact fun h _ _ => hm j h
  | momR j => exact fun h r hr => hm _ (by simp only [Term.Below] at h; omega)
  | c _ | lr _ => exact fun _ _ _ => rfl
  | act k e ih | neg e ih => exact fun h r hr => by simp only [Term.eval, ih h r hr]
  | vjp k x y ihx ihy | add x y ihx ihy | mul x y ihx ihy =>
    exact fun h r hr => by simp only [Term.eval, ihx h.1 r hr, ihy h.2 r hr]
  | sum e ih => exact fun h _ _ => by simp only [Term.eval]; exact Finset.sum_congr rfl fun r' _ => ih h r' r'.2
  | loss y _ =>
    exact fun h r _ => by simp only [Term.eval]; split_ifs <;> simp only [fun r' : Fin μ.dOut => hm' y h r' r'.2]

/-! ### A compiled program's init tape -/

variable (p : Prog) (μ)

/-- Initial vectors: the program's, then the readout's rows. -/
def Prog.vectors : ℕ := p.vecs.length + μ.dOut

/-- The horizon: vectors, instructions and the readout's moment stages. -/
def Prog.horizon : ℕ := p.vectors μ + p.instrs.length + μ.dOut

/-- Matrices: the program's square ones, one per initial vector, and the moment stages' one. -/
def Prog.matrices : ℕ := (p.tape μ.dOut).mats + 1

/-- The stage of the program's G-var `j`. -/
def Prog.gStage (j : ℕ) : ℕ := if j < p.forward then p.vectors μ + j else p.vectors μ + μ.dOut + j

/-- The stage whose moment is readout coordinate `r`. -/
def Prog.yStage (r : ℕ) : ℕ := p.vectors μ + p.forward + r

/-- The program as a NETSOR⊤+ layout. -/
def Prog.denote : Spec (p.matrices μ) := (p.tape μ.dOut).denote μ

/-- `e` read at moments `m` and row `u`. -/
def Prog.rowMap (e : Expr) {k a : ℕ} (m : Fin a → ℝ) (u : Fin k → ℝ) : ℝ :=
  (p.lower μ.dOut e).eval μ (coord u) (coord m) 0

/-- The seed Σ_r ℓ'_r(κ y) u_r at moments `m` and row `u`. -/
def Prog.seedAt {k a : ℕ} (m : Fin a → ℝ) (u : Fin k → ℝ) : ℝ :=
  ∑ r : Fin μ.dOut, μ.loss (fun r' => μ.κ p.scale * coord m (p.yStage μ r')) r * coord u (p.vecs.length + r)

theorem Prog.rowMap_seed {k a : ℕ} (m : Fin a → ℝ) (u : Fin k → ℝ) : p.rowMap μ .seed m u = p.seedAt μ m u := by
  simp only [Prog.rowMap, Prog.lower, Term.eval, Prog.seedAt, Prog.yStage, Prog.vectors]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [dite_cond_eq_true (eq_true r.2)]

/-- No map the program reads hits a relu VJP's kink under the limit law: its tape's terms and each row at the horizon. -/
def Prog.NoKink : Prop :=
  (p.tape μ.dOut).NoKink μ ∧ ∀ r ∈ p.rows, ∀ᵐ ξ ∂(stdPi (p.denote μ).K), ¬ (p.lower μ.dOut r.expr).Kinked μ
    (coord ((p.denote μ).row (p.denote μ).K ξ)) (coord fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).mstar b) 0

theorem Prog.K_eq (hF : p.forward ≤ p.instrs.length) : (p.denote μ).K = p.horizon μ := by
  simp only [Prog.denote, Tape.denote, Prog.tape, Prog.horizon, Prog.vectors, List.length_append, List.length_map,
    List.length_range, List.length_take, List.length_drop]
  omega

theorem Prog.stage_gvar (hF : p.forward ≤ p.instrs.length) {k : ℕ} {i : Instr} (hk : p.instrs[k]? = some i) :
    (p.tape μ.dOut).stages[p.gStage μ k]? = some (.gvar i.mat i.tr i.scale (p.lower μ.dOut i.input)) := by
  have hkl := (List.getElem?_eq_some_iff.1 hk).1
  simp only [Prog.tape, Prog.gStage, Prog.vectors]
  by_cases hkF : k < p.forward
  · rw [ite_eq_left hkF, List.append_assoc, List.append_assoc, List.getElem?_append_right (by simp),
      List.getElem?_append_left (by simp; omega)]
    simp [List.getElem?_take, hkF, hk]
  · rw [ite_eq_right hkF, List.getElem?_append_right (by simp; omega)]
    simp only [List.length_append, List.length_map, List.length_range, List.length_take, List.getElem?_map,
      List.getElem?_drop]
    rw [show p.forward + (p.vecs.length + μ.dOut + μ.dOut + k - (p.vecs.length + μ.dOut + min p.forward
      p.instrs.length + μ.dOut)) = k by omega, hk]
    rfl

theorem Prog.stage_y {r : ℕ} (hr : r < μ.dOut) (hF : p.forward ≤ p.instrs.length) :
    (p.tape μ.dOut).stages[p.yStage μ r]? = some (.mom (p.mats.length + p.vectors μ)
      (.mul (.row (p.vecs.length + r)) (p.lower μ.dOut p.readout))) := by
  simp only [Prog.tape, Prog.yStage, Prog.vectors]
  rw [List.getElem?_append_left (by simp; omega), List.getElem?_append_right (by simp; omega)]
  simp only [List.length_append, List.length_map, List.length_range, List.length_take, List.getElem?_map]
  rw [show p.vecs.length + μ.dOut + p.forward + r - (p.vecs.length + μ.dOut + min p.forward p.instrs.length) = r by
    omega, List.getElem?_range hr]
  rfl

variable {p μ}

/-- The denoted program is in the master theorem's class. -/
theorem Prog.classALoc (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hk : p.NoKink μ) :
    ClassALoc (p.denote μ) :=
  Tape.classALoc hℓ hk.1

/-- **The master theorem for a compiled program**: under the pivot premise, `NoKink` and continuity of ℓ' (`μ.loss`),
    every row's mean square at the horizon converges, at rate ideal `I`, to its limit's. -/
theorem Prog.rows_converge {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hk : p.NoKink μ)
    (hP : (p.denote μ).pivots I (p.denote μ).K) {r : Row} (hr : r ∈ p.rows) :
    CvI I (matsLaw (p.matrices μ))
      (fun n W => (∑ i, p.rowMap μ r.expr (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).moment (p.denote μ).K b n W)
        ((p.denote μ).rows (p.denote μ).K n W i) ^ 2) / n)
      (∫ ξ, p.rowMap μ r.expr (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).mstar b)
        ((p.denote μ).row (p.denote μ).K ξ) ^ 2 ∂(stdPi (p.denote μ).K)) :=
  Tape.converge hI hℓ hk.1 hP _ (hk.2 r hr)

end TensorEngine.Core.Netsor
