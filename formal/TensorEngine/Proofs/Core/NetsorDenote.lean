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
  have hs : Measurable fun v : Fin (a + a) → ℝ => ((fun b : Fin a => v (Fin.castAdd a b)), fun c : Fin a => v
      (Fin.natAdd a c)) :=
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
  refine ⟨fun a _ => measurable_stacked (Tape.measurable_φ hℓ a), fun b _ => measurable_stacked (Tape.measurable_ψ hℓ
      b),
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

/-- **The master theorem for a tape**: under the pivot premise, `NoKink` and continuity of ℓ', the cross-moment of two
    terms read at the horizon, each with no kink, converges, at rate ideal `I`, to its limit's. -/
theorem Tape.converge {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hk : t.NoKink μ)
    (hP : (t.denote μ).pivots I (t.denote μ).K) (e₁ e₂ : Term)
    (h₁ : ∀ᵐ ξ ∂(stdPi (t.denote μ).K), ¬ e₁.Kinked μ (coord ((t.denote μ).row (t.denote μ).K ξ))
      (coord fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).mstar b) 0)
    (h₂ : ∀ᵐ ξ ∂(stdPi (t.denote μ).K), ¬ e₂.Kinked μ (coord ((t.denote μ).row (t.denote μ).K ξ))
      (coord fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).mstar b) 0) :
    CvI I (matsLaw (t.mats + 1))
      (fun n W => (∑ i, e₁.eval μ (coord ((t.denote μ).rows (t.denote μ).K n W i))
        (coord fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).moment (t.denote μ).K b n W) 0 *
        e₂.eval μ (coord ((t.denote μ).rows (t.denote μ).K n W i))
        (coord fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).moment (t.denote μ).K b n W) 0) / n)
      (∫ ξ, e₁.eval μ (coord ((t.denote μ).row (t.denote μ).K ξ))
        (coord fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).mstar b) 0 *
        e₂.eval μ (coord ((t.denote μ).row (t.denote μ).K ξ))
        (coord fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).mstar b) 0 ∂(stdPi (t.denote μ).K)) := by
  obtain ⟨_, h⟩ := master hI (t.denote μ) (t.classALoc hℓ hk) le_rfl hP
  exact h (fun m u => e₁.eval μ (coord u) (coord m) 0 * e₂.eval μ (coord u) (coord m) 0)
    (Term.localRegAt μ hℓ (.mul e₁ e₂) 0 (fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).mstar b)
      (z := (t.denote μ).row (t.denote μ).K) (by
        filter_upwards [h₁, h₂] with ξ h₁ h₂ h'
        exact h'.elim h₁ h₂))

/-! ### Reading a term at an earlier stage -/

/-- `e` reads rows and moments below `a`, at readout coordinates below `R` (`d` inside a `sum` or `loss`). -/
def Term.Below (d R a : ℕ) : Term → Prop
  | .row j | .mom j => j < a
  | .rowR j | .momR j => j + R ≤ a
  | .c _ | .lr _ | .lit _ => True
  | .act _ e | .neg e | .smap _ e => e.Below d R a
  | .vjp _ x y | .add x y | .mul x y => x.Below d R a ∧ y.Below d R a
  | .sum e | .loss e => e.Below d d a

theorem Term.eval_congr {a : ℕ} {m m' : ℕ → ℝ} (hm : ∀ j < a, m j = m' j) :
    ∀ (e : Term) {u u' : ℕ → ℝ} {R : ℕ}, (∀ j < a, u j = u' j) → e.Below μ.dOut R a →
      ∀ r < R, e.eval μ u m r = e.eval μ u' m' r := by
  intro e
  induction e with
  | row j => exact fun hu h _ _ => hu j h
  | rowR j => exact fun hu h r hr => hu _ (by simp only [Term.Below] at h <;> omega)
  | mom j => exact fun _ h _ _ => hm j h
  | momR j => exact fun _ h r hr => hm _ (by simp only [Term.Below] at h <;> omega)
  | c _ | lr _ | lit _ => exact fun _ _ _ _ => rfl
  | act k e ih | neg e ih | smap k e ih => exact fun hu h r hr => by simp only [Term.eval, ih hu h r hr]
  | vjp k x y ihx ihy | add x y ihx ihy | mul x y ihx ihy =>
    exact fun hu h r hr => by simp only [Term.eval, ihx hu h.1 r hr, ihy hu h.2 r hr]
  | sum e ih =>
    exact fun hu h _ _ => Finset.sum_congr rfl fun r' _ => ih hu h r' r'.2
  | loss y ih =>
    intro _ _ _ _ h r _
    have hy : (fun r' : Fin μ.dOut => y.eval μ (fun _ => 0) m r') = fun r' : Fin μ.dOut => y.eval μ (fun _ => 0) m' r'
        :=
      funext fun r' => ih (fun _ _ => rfl) h r' r'.2
    simp only [Term.eval, hy]

/-! ### A tape's rows at the horizon -/

theorem Ops.linear_scale {m k : ℕ} (f a : ℝ) (w : Fin m → Fin k → ℝ) (y : Fin k → ℝ) (i : Fin m) :
    Ops.linear f w (fun j => a * y j) i = Ops.linear (a * f) w y i := by
  simp only [Ops.linear_apply, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem Ops.linearT_scale {m k : ℕ} (f a : ℝ) (w : Fin m → Fin k → ℝ) (y : Fin m → ℝ) (i : Fin k) :
    Ops.linearT f w (fun j => a * y j) i = Ops.linearT (a * f) w y i := by
  simp only [Ops.linearT_apply, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring


section Exec

variable {M n : ℕ} (S : Spec M) (W : Idx M n → ℝ)

theorem Spec.exec_stage {a : ℕ} (ha : a < S.K) (i : Fin n) :
    S.rows S.K n W i ⟨a, ha⟩ =
      (if S.tr a then
        Ops.linearT (1 / Real.sqrt n) (blk W (S.mat a))
          (fun j => S.σ a * S.φ a (fun b : Fin a => S.moment a b n W) (S.rows a n W j)) i
      else Ops.linear (1 / Real.sqrt n) (blk W (S.mat a))
          (fun j => S.σ a * S.φ a (fun b : Fin a => S.moment a b n W) (S.rows a n W j)) i) := by
  have h := congrFun (congrFun (GenX.gvarsT_restrictD S.mat S.tr (GenX.xM S.σ S.φ S.ψ) (Nat.succ_le_of_lt ha) W) i)
    (Fin.last a)
  have h2 : (⟨a, ha⟩ : Fin S.K) = Fin.castLE (Nat.succ_le_of_lt ha) (Fin.last a) := rfl
  rw [h2]
  show GenX.gvarsT _ _ _ n _ W i (Fin.castLE _ (Fin.last a)) = _
  rw [h]
  show Fin.snoc (α := fun _ => ℝ) _ _ (Fin.last a) = _
  rw [Fin.snoc_last]
  have hx : GenX.xin (GenX.xM S.σ S.φ S.ψ) (GenX.gvarsT S.mat S.tr (GenX.xM S.σ S.φ S.ψ) n a W) a =
      fun j => S.σ a * S.φ a (fun b : Fin a => S.moment a b n W) (S.rows a n W j) := by
    funext j
    unfold GenX.xin
    rw [dite_eq_left le_rfl]
    rfl
  rw [hx]
  split_ifs <;> rfl

theorem Spec.coord_rows {a : ℕ} (ha : a ≤ S.K) (i : Fin n) {x : ℕ} (hx : x < a) :
    coord (S.rows a n W i) x = coord (S.rows S.K n W i) x := by
  have h := congrFun (congrFun (GenX.gvarsT_restrictD S.mat S.tr (GenX.xM S.σ S.φ S.ψ) ha W) i) ⟨x, hx⟩
  unfold coord
  rw [dite_eq_left hx, dite_eq_left (hx.trans_le ha)]
  exact h.symm

theorem Spec.coord_moment {a : ℕ} (ha : a ≤ S.K) {x : ℕ} (hx : x < a) :
    coord (fun b : Fin a => S.moment a b n W) x = coord (fun b : Fin (S.K + 1) => S.moment S.K b n W) x := by
  unfold coord
  rw [dite_eq_left hx, dite_eq_left (by omega)]
  show GenX.momF _ (S.rows a n W) x = GenX.momF _ (S.rows S.K n W) x
  rw [← GenX.momF_restrict _ _ ha x hx.le]
  congr 1
  exact (GenX.gvarsT_restrictD S.mat S.tr (GenX.xM S.σ S.φ S.ψ) ha W).symm

theorem Spec.coord_moment_eq {b : ℕ} (hb : b < S.K) :
    coord (fun c : Fin (S.K + 1) => S.moment S.K c n W) b =
      (∑ j, S.ψ b (fun c : Fin b => S.moment b c n W) (S.rows b n W j)) / n := by
  unfold coord
  rw [dite_eq_left (by omega)]
  show GenX.momF S.ψ (S.rows S.K n W) b = _
  conv_lhs => unfold GenX.momF
  rw [dite_eq_left hb.le]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have hU : (fun c : Fin b => S.rows S.K n W j (Fin.castLE hb.le c)) = S.rows b n W j :=
    congrFun (GenX.gvarsT_restrictD S.mat S.tr (GenX.xM S.σ S.φ S.ψ) hb.le W) j
  have hM : (fun c : Fin b => GenX.momF S.ψ (S.rows S.K n W) c) = fun c : Fin b => S.moment b c n W := by
    funext c
    show _ = GenX.momF _ (S.rows b n W) c
    rw [← GenX.momF_restrict _ _ hb.le c c.2.le]
    congr 1
    exact GenX.gvarsT_restrictD S.mat S.tr (GenX.xM S.σ S.φ S.ψ) hb.le W
  rw [hU, hM]

end Exec

section Exec

variable (t μ) {n : ℕ} (W : Idx (t.mats + 1) n → ℝ)

/-- `e` read at the horizon's row of coordinate `i` and moments, at readout coordinate `r`. -/
def Tape.ev (e : Term) (i : Fin n) (r : ℕ := 0) : ℝ :=
  e.eval μ (coord ((t.denote μ).rows (t.denote μ).K n W i))
    (coord fun b : Fin ((t.denote μ).K + 1) => (t.denote μ).moment (t.denote μ).K b n W) r

/-- A term below stage `a` reads the same at the stage-`a` arrays as at the horizon. -/
theorem Tape.eval_stage {a R r : ℕ} (ha : a ≤ (t.denote μ).K) {e : Term} (hb : e.Below μ.dOut R a) (hr : r < R)
    (i : Fin n) :
    e.eval μ (coord ((t.denote μ).rows a n W i)) (coord fun b : Fin a => (t.denote μ).moment a b n W) r =
      t.ev μ W e i r :=
  Term.eval_congr (fun _ hj => Spec.coord_moment _ W ha hj) e (fun _ hj => Spec.coord_rows _ W ha i hj) hb r hr

/-- A G-var stage's row at the horizon. -/
theorem Tape.row_gvar {a m sc : ℕ} {tr : Bool} {e : Term} (h : t.stages[a]? = some (.gvar m tr sc e))
    (hb : e.Below μ.dOut 1 a) (hm : m < t.mats + 1) (i : Fin n) :
    coord ((t.denote μ).rows (t.denote μ).K n W i) a =
      if tr then Ops.linearT (μ.κ sc * (1 / Real.sqrt n)) (blk W ⟨m, hm⟩) (fun j => t.ev μ W e j) i
      else Ops.linear (μ.κ sc * (1 / Real.sqrt n)) (blk W ⟨m, hm⟩) (fun j => t.ev μ W e j) i := by
  have haK : a < (t.denote μ).K := (List.getElem?_eq_some_iff.1 h).1
  have hmat : (t.denote μ).mat a = ⟨m, hm⟩ := Fin.ext (by simp [Tape.denote, h, Stage.mat, Nat.mod_eq_of_lt hm])
  have hφ : ∀ j, (t.denote μ).φ a (fun b : Fin a => (t.denote μ).moment a b n W) ((t.denote μ).rows a n W j) =
      t.ev μ W e j := fun j => by
    simp only [Tape.denote, h]
    exact t.eval_stage μ W haK.le hb one_pos j
  unfold coord
  rw [dite_cond_eq_true (eq_true haK), Spec.exec_stage _ W haK i, hmat]
  simp only [hφ, show (t.denote μ).σ a = μ.κ sc by simp [Tape.denote, h],
    show (t.denote μ).tr a = tr by simp [Tape.denote, h]]
  cases tr
  · exact Ops.linear_scale _ _ _ _ _
  · exact Ops.linearT_scale _ _ _ _ _

/-- An initial vector's row at the horizon. -/
theorem Tape.row_vec {a m : ℕ} (h : t.stages[a]? = some (.vec m)) (hm : m < t.mats + 1) (i : Fin n) :
    coord ((t.denote μ).rows (t.denote μ).K n W i) a = Ops.linear (1 / Real.sqrt n) (blk W ⟨m, hm⟩) (fun _ => 1) i := by
  have haK : a < (t.denote μ).K := (List.getElem?_eq_some_iff.1 h).1
  have hmat : (t.denote μ).mat a = ⟨m, hm⟩ := Fin.ext (by simp [Tape.denote, h, Stage.mat, Nat.mod_eq_of_lt hm])
  unfold coord
  rw [dite_cond_eq_true (eq_true haK), Spec.exec_stage _ W haK i, hmat]
  simp [Tape.denote, h]

/-- A moment stage's moment at the horizon. -/
theorem Tape.mom_at {b m : ℕ} {e : Term} (h : t.stages[b]? = some (.mom m e)) (hb : e.Below μ.dOut 1 b) :
    coord (fun c : Fin ((t.denote μ).K + 1) => (t.denote μ).moment (t.denote μ).K c n W) b = (∑ j, t.ev μ W e j) / n
        := by
  have hbK : b < (t.denote μ).K := (List.getElem?_eq_some_iff.1 h).1
  rw [Spec.coord_moment_eq _ W hbK]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Tape.denote, h]
  exact t.eval_stage μ W hbK.le hb one_pos j

end Exec

/-! ### A compiled program's init tape -/

variable (p : Prog) (μ)

/-- Initial vectors: the program's, then the readout's rows. -/
def Prog.vectors : ℕ := p.vecs.length + μ.dOut

theorem Prog.vecs_lt_vectors {p : Prog} {μ : Model} {x : ℕ} (hx : x < p.vecs.length) : x < p.vectors μ := by
  unfold Prog.vectors
  omega

theorem Prog.ro_lt_vectors {p : Prog} {μ : Model} {r : ℕ} (hr : r < μ.dOut) : p.vecs.length + r < p.vectors μ := by
  unfold Prog.vectors
  omega

/-- Matrices: the program's square ones, one per initial vector, the moment stages' one and the readout bias's. -/
def Prog.matrices : ℕ := p.mats.length + (p.vecs.length + μ.dOut) + p.biasRows μ.dOut + 1

/-- Readout bias coordinate `r`'s draw block: past the moment block. -/
def Prog.biasBlk (r : ℕ) : ℕ := p.mats.length + (p.vecs.length + μ.dOut) + 1 + r

/-- The readout bias's value at θ, coordinate `r`: its base constant times its block's mean; 0 without a bias. -/
def Prog.biasAt {n : ℕ} (θ : Idx (p.matrices μ) n → ℝ) (r : Fin μ.dOut) : ℝ := match p.rbias with
  | some q => if h : p.biasBlk μ r < p.matrices μ then μ.κ (p.params.idxOf q) * (∑ i, ∑ j, θ (⟨_, h⟩, i, j)) / (n * n)
    else 0
  | none => 0

/-- The program as a NETSOR⊤+ layout. -/
def Prog.denote (p : Prog) (z : ℕ → Bool) (μ : Model) : Spec (p.matrices μ) := (p.tape z μ.dOut).denote μ

/-- `e` read at moments `m` and row `u`. -/
def Prog.rowMap (e : Expr) {k a : ℕ} (m : Fin a → ℝ) (u : Fin k → ℝ) : ℝ :=
  (p.lower μ.dOut e).eval μ (coord u) (coord m) 0

/-- The seed Σ_r ℓ'_r(κ y) u_r at moments `m` and row `u`. -/
def Prog.seedAt {k a : ℕ} (m : Fin a → ℝ) (u : Fin k → ℝ) : ℝ :=
  ∑ r : Fin μ.dOut, μ.loss (fun r' => μ.κ p.scale * coord m (p.yStage μ.dOut r')) r * coord u (p.vecs.length + r)

theorem Prog.rowMap_seed {k a : ℕ} (m : Fin a → ℝ) (u : Fin k → ℝ) : p.rowMap μ .seed m u = p.seedAt μ m u := by
  simp only [Prog.rowMap, Prog.lower, Term.eval, Prog.seedAt, Prog.yStage, Nat.add_zero]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [dite_cond_eq_true (eq_true r.2)]

/-- No map the program reads hits a relu VJP's kink under the limit law: its tape's terms and each row at the horizon.
-/
def Prog.NoKink : Prop :=
  (p.tape p.zeroVec μ.dOut).NoKink μ ∧ ∀ r ∈ p.rows, ∀ᵐ ξ ∂(stdPi (p.denote p.zeroVec μ).K), ¬ (p.lower μ.dOut r.expr).Kinked μ
    (coord ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ)) (coord fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).mstar b) 0

theorem Prog.stage_instr {z : ℕ → Bool} (hF : p.forward ≤ p.instrs.length) {k : ℕ} {i : Instr} (hk : p.instrs[k]? = some i) :
    (p.tape z μ.dOut).stages[p.gStage μ.dOut k]? = some (if i.mom then Stage.mom (p.mats.length + p.vectors μ)
      (p.lower μ.dOut i.input) else .gvar i.mat i.tr i.scale (p.lower μ.dOut i.input)) := by
  have hkl := (List.getElem?_eq_some_iff.1 hk).1
  simp only [Prog.tape, Prog.gStage, Prog.vectors]
  by_cases hkF : k < p.forward
  · rw [ite_eq_left hkF, List.append_assoc, List.append_assoc, List.getElem?_append_right (by simp),
      List.getElem?_append_left (by simp <;> omega)]
    simp [hkF, hk]
  · rw [ite_eq_right hkF, List.getElem?_append_right (by simp <;> omega)]
    simp only [List.length_append, List.length_map, List.length_range, List.length_take, List.getElem?_map,
      List.getElem?_drop]
    rw [show p.forward + (p.vecs.length + μ.dOut + μ.dOut + k - (p.vecs.length + μ.dOut + min p.forward
      p.instrs.length + μ.dOut)) = k by omega, hk]
    rfl

theorem Prog.stage_gvar {z : ℕ → Bool} (hF : p.forward ≤ p.instrs.length) {k : ℕ} {i : Instr} (hk : p.instrs[k]? = some i)
    (hm : i.mom = false) :
    (p.tape z μ.dOut).stages[p.gStage μ.dOut k]? = some (.gvar i.mat i.tr i.scale (p.lower μ.dOut i.input)) := by
  rw [Prog.stage_instr μ p hF hk, hm]
  rfl

theorem Prog.stage_mom {z : ℕ → Bool} (hF : p.forward ≤ p.instrs.length) {k : ℕ} {i : Instr} (hk : p.instrs[k]? = some i)
    (hm : i.mom = true) :
    (p.tape z μ.dOut).stages[p.gStage μ.dOut k]? = some (.mom (p.mats.length + p.vectors μ) (p.lower μ.dOut i.input)) := by
  rw [Prog.stage_instr μ p hF hk, hm]
  rfl

theorem Prog.stage_y {z : ℕ → Bool} {r : ℕ} (hr : r < μ.dOut) (hF : p.forward ≤ p.instrs.length) :
    (p.tape z μ.dOut).stages[p.yStage μ.dOut r]? = some (.mom (p.mats.length + p.vectors μ)
      (.mul (.row (p.vecs.length + r)) (p.lower μ.dOut p.readout))) := by
  simp only [Prog.tape, Prog.yStage, Prog.vectors]
  rw [List.getElem?_append_left (by simp <;> omega), List.getElem?_append_right (by simp <;> omega)]
  simp only [List.length_append, List.length_map, List.length_range, List.length_take, List.getElem?_map]
  rw [show p.vecs.length + μ.dOut + p.forward + r - (p.vecs.length + μ.dOut + min p.forward p.instrs.length) = r by
    omega, List.getElem?_range hr]
  rfl

section Layout

variable {p} (d : ℕ)

theorem Prog.tape_length {z : ℕ → Bool} (hF : p.forward ≤ p.instrs.length) :
    (p.tape z d).stages.length = p.vecs.length + d + p.instrs.length + d := by
  simp only [Prog.tape, List.length_append, List.length_map, List.length_range, List.length_take, List.length_drop]
  omega

theorem Prog.stage_vecs {z : ℕ → Bool} {a : ℕ} (ha : a < p.vecs.length + d) :
    (p.tape z d).stages[a]? = some (p.vecStage z a) := by
  simp only [Prog.tape, List.append_assoc]
  rw [List.getElem?_append_left (by simpa using ha)]
  simp [List.getElem?_range ha]

theorem Prog.stage_vec {z : ℕ → Bool} {a : ℕ} (ha : a < p.vecs.length + d) (hz : z a = false) :
    (p.tape z d).stages[a]? = some (.vec (p.mats.length + a)) := by
  rw [p.stage_vecs d ha, Prog.vecStage, hz]
  rfl

/-- A zero initial vector's stage: its matrix applied to 0. -/
theorem Prog.stage_zero {z : ℕ → Bool} {a : ℕ} (ha : a < p.vecs.length + d) (hz : z a = true) :
    (p.tape z d).stages[a]? = some (.gvar (p.mats.length + a) false 0 (.lit 0)) := by
  rw [p.stage_vecs d ha, Prog.vecStage, hz]
  rfl

/-- Every bucket is its index's exact subsequence, collisions included. -/
theorem buckets_get {α : Type} (key : α → String) (n : ℕ) (xs : List α) (t : String) :
    (buckets key n xs)[bucket n t]? =
      some (xs.filter fun x => bucket n (key x) == bucket n t) := by
  induction xs with
  | nil => simp [buckets, bucket, Nat.mod_lt _ (Nat.succ_pos _)]
  | cons r rs ih =>
    simp only [buckets, List.foldr_cons, Array.getElem?_modify] at ih ⊢
    rw [ih]
    by_cases h : bucket n (key r) = bucket n t <;> simp [h]

@[simp] theorem members_eq (xs : List String) (name : String) : members xs name = xs.contains name := by
  apply Bool.eq_iff_iff.mpr
  simp [members, buckets_get]

@[simp] theorem members_fun (xs : List String) : members xs = xs.contains :=
  funext (members_eq xs)

/-- The readout's rows are drawn: no zero vector lies past `vecs`. -/
theorem Prog.zeroVec_lt {a : ℕ} (hz : p.zeroVec a = true) : a < p.vecs.length := by
  by_contra h
  simp [Prog.zeroVec, List.getElem?_eq_none (Nat.le_of_not_lt h)] at hz

theorem Prog.zeroVec_ge {a : ℕ} (ha : p.vecs.length ≤ a) : p.zeroVec a = false :=
  Bool.eq_false_iff.2 fun hz => absurd (p.zeroVec_lt hz) (by omega)

theorem Prog.zeroVec_nil (h : p.zvecs = []) (a : ℕ) : p.zeroVec a = false := by
  cases hv : p.vecs[a]? <;> simp [Prog.zeroVec, hv, h]

end Layout

/-! ### Rows at init with zero initial vectors -/

section Init

variable {p} (d : ℕ) {u m : ℕ → ℝ} {r : ℕ}

theorem Prog.zcol_eval (hz : ∀ i, p.zeroVec i = true → u i = 0) {e : Expr} (h : e.zcol p.zeroVec = true) :
    (p.lower d e).eval μ u m r = 0 := by
  match e, h with
  | .mul (.c _) (.v i), h => simp [Prog.lower, Term.eval, hz i h]

theorem Expr.zcol_false {z : ℕ → Bool} (hz : ∀ i, z i = false) (e : Expr) : e.zcol z = false := by
  unfold Expr.zcol
  split <;> simp [hz]

/-- With no zero vector, the init view is the identity. -/
theorem Expr.init_id {z : ℕ → Bool} (hz : ∀ i, z i = false) : ∀ e : Expr, e.init z = e
  | .add a b => by simp [Expr.init, Expr.zcol_false hz, Expr.init_id hz a, Expr.init_id hz b]
  | .mul a b => by simp [Expr.init, Expr.zcol_false hz, Expr.init_id hz a, Expr.init_id hz b]
  | .act _ e | .map _ e => by simp [Expr.init, Expr.init_id hz e]
  | .vjp _ d x => by simp [Expr.init, Expr.init_id hz d, Expr.init_id hz x]
  | .g _ | .v _ | .c _ | .seed | .lit _ | .mom _ => rfl

/-- A row read where the zero vectors' coordinates are 0 is its init view's (`Expr.init`). -/
theorem Prog.lower_init (hz : ∀ i, p.zeroVec i = true → u i = 0) :
    ∀ e : Expr, (p.lower d (e.init p.zeroVec)).eval μ u m r = (p.lower d e).eval μ u m r
  | .add a b => by
    have ha := Prog.lower_init hz a
    have hb := Prog.lower_init hz b
    simp only [Expr.init]
    split_ifs with h1 h2
    · simp [Prog.lower, Term.eval, ha, Prog.zcol_eval μ d hz h1]
    · simp [Prog.lower, Term.eval, hb, Prog.zcol_eval μ d hz h2]
    · simp [Prog.lower, Term.eval, ha, hb]
  | .mul a b => by
    have ha := Prog.lower_init hz a
    have hb := Prog.lower_init hz b
    simp only [Expr.init]
    split_ifs with h
    · have h0 := Prog.zcol_eval μ d hz (m := m) (r := r) h
      simp only [Prog.lower, Term.eval, ha, hb] at h0 ⊢
      rw [h0, Rat.cast_zero]
    · simp [Prog.lower, Term.eval, ha, hb]
  | .act k e => by simp [Expr.init, Prog.lower, Term.eval, Prog.lower_init hz e]
  | .vjp k dy x => by simp [Expr.init, Prog.lower, Term.eval, Prog.lower_init hz dy, Prog.lower_init hz x]
  | .map f e => by simp [Expr.init, Prog.lower, Term.eval, Prog.lower_init hz e]
  | .g _ | .v _ | .c _ | .seed | .lit _ | .mom _ => by simp [Expr.init]

theorem Prog.rowMap_init {k a : ℕ} {mm : Fin a → ℝ} {uu : Fin k → ℝ} (hz : ∀ i, p.zeroVec i = true → coord uu i = 0)
    (e : Expr) : p.rowMap μ (e.init p.zeroVec) mm uu = p.rowMap μ e mm uu :=
  Prog.lower_init μ μ.dOut hz e

/-- With no zero vector, the program is its init view (`Prog.atInit`). -/
theorem Prog.atInit_nil (h : p.zvecs = []) : p.atInit = p := by
  have hi := Expr.init_id (p.zeroVec_nil h)
  rcases p with ⟨mats, vecs, zvecs, vecOut, params, instrs, forward, readout, scale, rows⟩
  subst h
  simp only [Prog.atInit, hi]
  congr
  · exact List.map_id'' (fun _ => rfl) _
  · exact List.map_id'' (fun _ => rfl) _

@[simp] theorem Prog.atInit_mats : p.atInit.mats = p.mats := rfl
@[simp] theorem Prog.atInit_vecs : p.atInit.vecs = p.vecs := rfl
@[simp] theorem Prog.atInit_params : p.atInit.params = p.params := rfl
@[simp] theorem Prog.atInit_forward : p.atInit.forward = p.forward := rfl
@[simp] theorem Prog.atInit_scale : p.atInit.scale = p.scale := rfl

theorem Prog.atInit_instr {k : ℕ} {i : Instr} (h : p.instrs[k]? = some i) :
    p.atInit.instrs[k]? = some { i with input := i.input.init p.zeroVec } := by
  simp [Prog.atInit, h]

/-- A row the init view finds by tensor and pass is a row's init view. -/
theorem Prog.atInit_find {f : Row → Bool} (hf : ∀ r : Row, f { r with expr := r.expr.init p.zeroVec } = f r)
    {r' : Row} (h : p.atInit.rows.find? f = some r') :
    ∃ r, p.rows.find? f = some r ∧ r'.expr = r.expr.init p.zeroVec := by
  simp only [Prog.atInit, List.find?_map, Function.comp_def, hf, Option.map_eq_some_iff] at h
  obtain ⟨r, hr, rfl⟩ := h
  exact ⟨r, hr, rfl⟩

/-- `e` reads no zero column (`Expr.zcol`) anywhere, as an init view does (`Expr.zfree_init`). -/
def Expr.ZFree (z : ℕ → Bool) : Expr → Prop
  | .act _ e | .map _ e => e.ZFree z
  | .vjp _ a b | .add a b => a.ZFree z ∧ b.ZFree z
  | .mul a b => (Expr.mul a b).zcol z = false ∧ a.ZFree z ∧ b.ZFree z
  | _ => True

theorem Expr.zfree_init (z : ℕ → Bool) : ∀ e : Expr, (e.init z).ZFree z
  | .add a b => by
    simp only [Expr.init]
    split_ifs
    exacts [Expr.zfree_init z a, Expr.zfree_init z b, ⟨Expr.zfree_init z a, Expr.zfree_init z b⟩]
  | .mul a b => by
    simp only [Expr.init]
    split_ifs with h
    · trivial
    · exact ⟨Bool.eq_false_iff.2 h, Expr.zfree_init z a, Expr.zfree_init z b⟩
  | .act _ e | .map _ e => Expr.zfree_init z e
  | .vjp _ a b => ⟨Expr.zfree_init z a, Expr.zfree_init z b⟩
  | .g _ | .v _ | .c _ | .seed | .lit _ | .mom _ => trivial

end Init

variable {p μ}

/-- The denoted program is in the master theorem's class. -/
theorem Prog.classALoc (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hk : p.NoKink μ) :
    ClassALoc (p.denote p.zeroVec μ) :=
  Tape.classALoc hℓ hk.1

/-- **The master theorem for a compiled program**: under the pivot premise, `NoKink` and continuity of ℓ' (`μ.loss`),
    the cross-moment of any two compiled rows at the horizon converges, at rate ideal `I`, to its limit's. -/
theorem Prog.rows_converge {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hk : p.NoKink μ)
    (hP : (p.denote p.zeroVec μ).pivots I (p.denote p.zeroVec μ).K) {r₁ r₂ : Row} (h₁ : r₁ ∈ p.rows) (h₂ : r₂ ∈ p.rows) :
    CvI I (matsLaw (p.matrices μ))
      (fun n W => (∑ i, p.rowMap μ r₁.expr (fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).moment (p.denote p.zeroVec μ).K b n
          W)
        ((p.denote p.zeroVec μ).rows (p.denote p.zeroVec μ).K n W i) *
        p.rowMap μ r₂.expr (fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).moment (p.denote p.zeroVec μ).K b n W)
        ((p.denote p.zeroVec μ).rows (p.denote p.zeroVec μ).K n W i)) / n)
      (∫ ξ, p.rowMap μ r₁.expr (fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).mstar b)
        ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ) *
        p.rowMap μ r₂.expr (fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).mstar b)
        ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ) ∂(stdPi (p.denote p.zeroVec μ).K)) :=
  Tape.converge hI hℓ hk.1 hP _ _ (hk.2 r₁ h₁) (hk.2 r₂ h₂)

theorem Prog.plain_instr {p : Prog} (h : p.plain = true) {k : ℕ} {i : Instr} (hk : p.instrs[k]? = some i) :
    i.mom = false ∧ i.input.plain = true := by
  simp only [Prog.plain, Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true'] at h
  exact h.1.2 i (List.mem_of_getElem? hk)

theorem Prog.plain_readout {p : Prog} (h : p.plain = true) : p.readout.plain = true := by
  simp only [Prog.plain, Bool.and_eq_true] at h
  exact h.1.1

theorem Prog.plain_row {p : Prog} (h : p.plain = true) {r : Row} (hr : r ∈ p.rows) : r.expr.plain = true := by
  simp only [Prog.plain, Bool.and_eq_true, List.all_eq_true] at h
  exact h.2 r hr

end TensorEngine.Core.Netsor
