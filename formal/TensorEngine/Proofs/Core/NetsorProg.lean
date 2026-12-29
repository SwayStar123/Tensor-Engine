/- A compiled program run at one width n for one example: each tensor's executed row (`Prog.val`), the draw's blocks
   (`Prog.square`, `Prog.vector`, `Prog.readRows`), and the well-formedness `compile`'s checks give (`compile_wf`,
   `compile_good`): the instructions, readout and rows read only earlier stages. -/
import TensorEngine.Core.NetsorTermCompile
import TensorEngine.Proofs.Core.NetsorDenote

open TensorEngine.Programs TensorEngine.Programs.GenX.ParamControlled

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert


/-- `e` reads only G-vars below `gb`, initial vectors below `vb`, and the seed if `sd`. -/
def Expr.Below (gb vb : ℕ) (sd : Bool) : Expr → Prop
  | .g j => j < gb
  | .v i => i < vb
  | .c _ => True
  | .act _ e => e.Below gb vb sd
  | .vjp _ d x => d.Below gb vb sd ∧ x.Below gb vb sd
  | .add a b => a.Below gb vb sd ∧ b.Below gb vb sd
  | .mul a b => a.Below gb vb sd ∧ b.Below gb vb sd
  | .seed => sd = true
  | .lit _ => True
  | .mom b => b < gb
  | .map _ e => e.Below gb vb sd

theorem Expr.Below.init {gb vb : ℕ} {sd : Bool} (z : ℕ → Bool) :
    ∀ {e : Expr}, e.Below gb vb sd → (e.init z).Below gb vb sd
  | .add a b, h => by
    simp only [Expr.init]
    split_ifs
    exacts [Expr.Below.init z h.1, Expr.Below.init z h.2, ⟨Expr.Below.init z h.1, Expr.Below.init z h.2⟩]
  | .mul a b, h => by
    simp only [Expr.init]
    split_ifs
    exacts [trivial, ⟨Expr.Below.init z h.1, Expr.Below.init z h.2⟩]
  | .act _ e, h | .map _ e, h => Expr.Below.init z (e := e) h
  | .vjp _ d x, h => ⟨Expr.Below.init z h.1, Expr.Below.init z h.2⟩
  | .g _, h | .v _, h | .c _, h | .seed, h | .lit _, h | .mom _, h => h

theorem Expr.Below.mono {gb gb' vb vb' : ℕ} {sd sd' : Bool} (hg : gb ≤ gb') (hv : vb ≤ vb')
    (hs : sd = true → sd' = true) {e : Expr} (h : e.Below gb vb sd) : e.Below gb' vb' sd' := by
  induction e with
  | g j => exact lt_of_lt_of_le h hg
  | v i => exact lt_of_lt_of_le h hv
  | c _ => trivial
  | act _ e ih => exact ih h
  | vjp _ d x ihd ihx => exact ⟨ihd h.1, ihx h.2⟩
  | add a b iha ihb => exact ⟨iha h.1, ihb h.2⟩
  | mul a b iha ihb => exact ⟨iha h.1, ihb h.2⟩
  | seed => exact hs h
  | lit _ => trivial
  | mom b => exact lt_of_lt_of_le h hg
  | map _ e ih => exact ih h



variable (c : Cert) (p : Prog) (z : ℕ → Bool) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)

/-- The executed rows at the horizon. -/
def Prog.exec (i : Fin n) : Fin (p.denote z μ).K → ℝ := (p.denote z μ).rows (p.denote z μ).K n W i

/-- The executed moments at the horizon. -/
def Prog.moments (b : Fin ((p.denote z μ).K + 1)) : ℝ := (p.denote z μ).moment (p.denote z μ).K b n W

/-- Tensor `t`'s compiled value at coordinate `i` (its gradient's if `bw`), `0` if it has no row. -/
def Prog.val (t : String) (bw : Bool) (i : Fin n) : ℝ :=
  match p.rows.find? fun r => r.tensor == t && r.backward == bw with
  | some r => p.rowMap μ r.expr (p.moments z μ W) (p.exec z μ W i)
  | none => 0

/-- Parameter `q`'s square matrix: its block of the draw, `0` if `q` is not a matrix. -/
def Prog.square (q : String) (i j : Fin n) : ℝ :=
  if h : q ∈ p.mats ∧ p.mats.idxOf q < p.matrices μ then W (⟨p.mats.idxOf q, h.2⟩, i, j) else 0

/-- Parameter `q`'s initial vector (an input layer's selected column or a drawn bias), `0` if `q` has none. -/
def Prog.vector (q : String) (i : Fin n) : ℝ := if q ∈ p.vecs then coord (p.exec z μ W i) (p.vecs.idxOf q) else 0

/-- The readout's rows. -/
def Prog.readRows (r : Fin μ.dOut) (i : Fin n) : ℝ := coord (p.exec z μ W i) (p.vecs.length + r)

/-- A zero initial vector's row is 0: its matrix applied to 0. -/
theorem Prog.exec_zero {z : ℕ → Bool} {a : ℕ} (ha : a < p.vecs.length + μ.dOut) (hz : z a = true) (i : Fin n) :
    coord (p.exec z μ W i) a = 0 := by
  have hm : p.mats.length + a < (p.tape z μ.dOut).mats + 1 := by
    simp only [Prog.tape]
    omega
  refine ((p.tape z μ.dOut).row_gvar μ W (p.stage_zero μ.dOut ha hz) trivial hm i).trans ?_
  simp [Tape.ev, Term.eval, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]

/-- The exponent at x* of op `g`'s weight scale (`gauge`), 0 where it is undefined. -/
def gaugeAt (g : GOp) (q : String) : ℚ := (gauge c g q).toOption.getD 0

/-- Op `g`'s weight scale at width n: its base constant times n^(its gauge). -/
def Prog.weight (n : ℕ) (g : GOp) (q : String) : ℝ := μ.κ (p.params.idxOf q) * (n : ℝ) ^ ((gaugeAt c g q : ℚ) : ℝ)

/-- Op `g`'s size exponent `key` (`size`), `-1` where it is undefined. -/
def sizeAt (g : GOp) (key : String) : ℚ := (size c g key).toOption.getD (-1)

/-- The readout at weight scale `w` reading `t`: its outputs y = `Ops.linear` of its rows. -/
def Prog.readoutAt (w : ℝ) (t : String) : Fin μ.dOut → ℝ := Ops.linear w (p.readRows z μ W) (p.val z μ W t false)


/-- The readout of a compiled program: its op and parameter. -/
def readoutOf (g : GOp) (q : String) : Prop :=
  g ∈ c.ops ∧ g.param = some q ∧ sizeAt c g "pin" = 1 ∧ sizeAt c g "pout" = 0



/-- A compiled row reading only G-vars below `gb`, vectors below `vb` and the seed if `sd` lowers to a term below the
    stage `a` they precede. -/
theorem Prog.lower_below (p : Prog) (μ : Model) {gb vb : ℕ} {sd : Bool} {a R : ℕ} (hg : ∀ j < gb, p.gStage μ.dOut j < a)
    (hv : vb ≤ a) (hs : sd = true → p.vectors μ + p.forward + μ.dOut ≤ a) :
    ∀ e : Expr, e.Below gb vb sd → (p.lower μ.dOut e).Below μ.dOut R a
  | .g j, h => hg j h
  | .v x, h => lt_of_lt_of_le h hv
  | .c _, _ => trivial
  | .lit _, _ => trivial
  | .mom b, h => hg b h
  | .map _ e, h | .act _ e, h => Prog.lower_below p μ hg hv hs e h
  | .vjp k d x, h => ⟨Prog.lower_below p μ hg hv hs d h.1, Prog.lower_below p μ hg hv hs x h.2⟩
  | .add x y, h | .mul x y, h => ⟨Prog.lower_below p μ hg hv hs x h.1, Prog.lower_below p μ hg hv hs y h.2⟩
  | .seed, h => by
    have := hs h
    simp only [Prog.lower, Term.Below, Prog.vectors, Prog.yStage] at this ⊢
    exact ⟨⟨trivial, by omega⟩, by omega⟩

/-- The compiled program's instructions and readout, as the semantic lemmas read them: the forward ones
    (G-vars below `forward`) apply a matrix, the rest its transpose. -/
structure Prog.Good (p : Prog) : Prop where
  fwd : p.forward ≤ p.instrs.length
  instr : ∀ k < p.instrs.length, ∃ m sc e, p.instrs[k]? = some (Instr.mk m (decide (p.forward ≤ k)) sc e false) ∧
    m < p.mats.length ∧ e.Below k p.vecs.length (decide (p.forward ≤ k))
  readout : p.readout.Below p.forward p.vecs.length false
  rows : ∀ r ∈ p.rows, r.expr.Below p.instrs.length p.vecs.length true
  plain : p.plain = true

/-- The compiled program's instructions and readout without the plain-class premise: each instruction reads earlier
    stages and is a matrix instruction (forward below `forward`, its transpose after) or a moment. -/
structure Prog.Wf (p : Prog) : Prop where
  fwd : p.forward ≤ p.instrs.length
  instr : ∀ k < p.instrs.length, ∃ i, p.instrs[k]? = some i ∧ i.input.Below k p.vecs.length (decide (p.forward ≤ k)) ∧
    (i.mom = false → i.tr = decide (p.forward ≤ k) ∧ i.mat < p.mats.length)
  readout : p.readout.Below p.forward p.vecs.length false
  rows : ∀ r ∈ p.rows, r.expr.Below p.instrs.length p.vecs.length true

theorem Prog.Good.wf {p : Prog} (hg : p.Good) : p.Wf where
  fwd := hg.fwd
  instr k hk := by
    obtain ⟨m, sc, e, h, hm, hb⟩ := hg.instr k hk
    exact ⟨_, h, hb, fun _ => ⟨rfl, hm⟩⟩
  readout := hg.readout
  rows := hg.rows

theorem Prog.Wf.good {p : Prog} (hw : p.Wf) (hpl : p.plain = true) : p.Good where
  fwd := hw.fwd
  instr k hk := by
    obtain ⟨i, h, hb, hm⟩ := hw.instr k hk
    obtain ⟨hmom, -⟩ := Prog.plain_instr hpl h
    obtain ⟨htr, hlt⟩ := hm hmom
    refine ⟨i.mat, i.scale, i.input, ?_, hlt, hb⟩
    rw [← htr, ← hmom]
    exact h
  readout := hw.readout
  rows := hw.rows
  plain := hpl

/-- The row map `e` at coordinate `i` of the executed program. -/
def Prog.ev (e : Expr) (i : Fin n) : ℝ := p.rowMap μ e (p.moments z μ W) (p.exec z μ W i)

/-- A row is its init view's (`Expr.init`): the zero vectors' rows are 0. -/
theorem Prog.ev_init (e : Expr) (i : Fin n) : p.ev p.zeroVec μ W (e.init p.zeroVec) i = p.ev p.zeroVec μ W e i :=
  Prog.rowMap_init μ (fun _ ha => p.exec_zero μ W ((p.zeroVec_lt ha).trans_le (Nat.le_add_right _ _)) ha i) e

/-- A row below instruction `k` lowers to a term below its stage. -/
theorem Prog.lower_below_gStage (p : Prog) (μ : Model) {k : ℕ} {e : Expr}
    (hb : e.Below k p.vecs.length (decide (p.forward ≤ k))) :
    (p.lower μ.dOut e).Below μ.dOut 1 (p.gStage μ.dOut k) := by
  refine Prog.lower_below p μ ?_ ?_ ?_ e hb
  · intro j' hj'
    unfold Prog.gStage
    by_cases hkF : k < p.forward
    · rw [ite_eq_left hkF, ite_eq_left (by omega)]
      omega
    · rw [ite_eq_right hkF]
      split_ifs <;> omega
  · unfold Prog.gStage
    split_ifs <;> omega
  · intro hs
    have : p.forward ≤ k := by simpa using hs
    unfold Prog.gStage Prog.vectors
    rw [ite_eq_right (by omega)]
    omega

theorem Prog.ev_g (p : Prog) {z : ℕ → Bool} (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (hg : p.Wf) {k m sc : ℕ}
    {e : Expr} (hk : p.instrs[k]? = some (Instr.mk m (decide (p.forward ≤ k)) sc e false)) (hm : m < p.matrices μ)
    (hb : e.Below k p.vecs.length (decide (p.forward ≤ k))) (i : Fin n) :
    p.ev z μ W (.g k) i =
      if p.forward ≤ k then Ops.linearT (μ.κ sc * (1 / Real.sqrt n)) (blk W ⟨m, hm⟩) (fun j => p.ev z μ W e j) i
      else Ops.linear (μ.κ sc * (1 / Real.sqrt n)) (blk W ⟨m, hm⟩) (fun j => p.ev z μ W e j) i := by
  have hb' := Prog.lower_below_gStage p μ (k := k) hb
  have h := (p.tape z μ.dOut).row_gvar μ W (p.stage_gvar μ hg.fwd hk rfl) hb' hm i
  refine h.trans ?_
  by_cases hF : p.forward ≤ k
  · simp only [hF, decide_true, ite_true]
    rfl
  · simp only [hF, decide_false, ite_false, Bool.false_eq_true]
    rfl

/-- A moment instruction's value: the mean over the width of its input row. -/
theorem Prog.ev_mom (p : Prog) {z : ℕ → Bool} (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (hg : p.Wf) {b : ℕ} {e : Expr}
    (hb : p.instrs[b]? = some (Instr.moment e)) (hbe : e.Below b p.vecs.length (decide (p.forward ≤ b))) (i : Fin n) :
    p.ev z μ W (.mom b) i = (∑ j, p.ev z μ W e j) / n :=
  (p.tape z μ.dOut).mom_at μ W (p.stage_mom μ hg.fwd hb rfl) (Prog.lower_below_gStage p μ hbe)

theorem find_rows (l : List (String × Expr)) (b : Bool) (t : String) :
    (l.map fun (u, e) => Row.mk u b e).find? (fun r => r.tensor == t && r.backward == b) =
      (l.lookup t).map fun e => Row.mk t b e := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨u, e⟩ := a
    by_cases hu : t = u
    · subst hu
      simp
    · have h1 : (u == t) = false := by simpa using Ne.symm hu
      have h2 : (t == u) = false := by simpa using hu
      simp [List.lookup, h1, h2, ih]

theorem find_rows_ne (l : List (String × Expr)) {b b' : Bool} (hb : b ≠ b') (t : String) :
    (l.map fun (u, e) => Row.mk u b e).find? (fun r => r.tensor == t && r.backward == b') = none := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨u, e⟩ := a
    simp [hb, ih]

theorem any_rows (l : List (String × Expr)) (b : Bool) (t : String) :
    ((l.map fun (u, e) => Row.mk u b e).any fun r => r.tensor == t && r.backward == b) = (l.lookup t).isSome := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨u, e⟩ := a
    by_cases hu : t = u
    · subst hu
      simp
    · have h1 : (u == t) = false := by simpa using Ne.symm hu
      have h2 : (t == u) = false := by simpa using hu
      simp [List.lookup, h1, h2, ih]


theorem Prog.ev_add (p : Prog) {z : ℕ → Bool} (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (a b : Expr) (i : Fin n) :
    p.ev z μ W (.add a b) i = p.ev z μ W a i + p.ev z μ W b i := rfl

theorem Prog.ev_mulc (p : Prog) {z : ℕ → Bool} (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (q : ℕ) (e : Expr)
    (i : Fin n) : p.ev z μ W (.mul (.c q) e) i = μ.κ q * p.ev z μ W e i := rfl

theorem Prog.ev_mul (p : Prog) {z : ℕ → Bool} (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (a b : Expr) (i : Fin n) :
    p.ev z μ W (.mul a b) i = p.ev z μ W a i * p.ev z μ W b i := rfl

theorem Prog.ev_act (p : Prog) {z : ℕ → Bool} (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (k : Kernel) (e : Expr)
    (i : Fin n) : p.ev z μ W (.act k e) i = k.fn (p.ev z μ W e i) := rfl

theorem Prog.ev_vjp (p : Prog) {z : ℕ → Bool} (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (k : Kernel) (d x : Expr)
    (i : Fin n) : p.ev z μ W (.vjp k d x) i = k.vjp (p.ev z μ W d i) (p.ev z μ W x i) := rfl

theorem Prog.ev_v (p : Prog) {z : ℕ → Bool} (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (j : ℕ) (i : Fin n) :
    p.ev z μ W (.v j) i = coord (p.exec z μ W i) j := rfl


theorem Prog.moment_y (p : Prog) {z : ℕ → Bool} (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (hg : p.Wf) {r' : ℕ}
    (hr' : r' < μ.dOut) :
    coord (fun b : Fin ((p.denote z μ).K + 1) => (p.denote z μ).moment (p.denote z μ).K b n W) (p.yStage μ.dOut r') =
      (∑ j, p.readRows z μ W ⟨r', hr'⟩ j * p.ev z μ W p.readout j) / n := by
  have hb : (Term.mul (.row (p.vecs.length + r')) (p.lower μ.dOut p.readout)).Below μ.dOut 1 (p.yStage μ.dOut r') := by
    refine ⟨?_, Prog.lower_below p μ ?_ ?_ (fun h => by cases h) _ hg.readout⟩
    · show p.vecs.length + r' < p.yStage μ.dOut r'
      unfold Prog.yStage
      omega
    · intro j' hj'
      unfold Prog.gStage Prog.yStage
      rw [ite_eq_left hj']
      omega
    · unfold Prog.yStage
      omega
  exact (p.tape z μ.dOut).mom_at μ W (p.stage_y μ hr' hg.fwd) hb

theorem sizeAt_ok (c : Cert) (g : GOp) (key : String) {a : Rat} (h : size c g key = .ok a) : sizeAt c g key = a := by
  unfold sizeAt
  rw [h]
  rfl

theorem gaugeAt_ok (c : Cert) (g : GOp) (q : String) {a : Rat} (h : gauge c g q = .ok a) : gaugeAt c g q = a := by
  unfold gaugeAt
  rw [h]
  rfl


/-- A bias of the readout's output (its term adds a parameter leaf to it, `Valued.addsLeaf`) with a zero init law and
    no factor: the readout's own bias,
    which `compile` leaves out of the forward rows and, where the loss reads it, records as `p.rbias`. -/
def ZeroBias (c : Cert) (p : Prog) (D : String) (g g₀ : GOp) : Prop :=
  (termOf g).any (fun t => Valued.addsLeaf t (axOf c g D t)) = true ∧ g.ins = [g₀.out] ∧
    Protocol.str g.fields "law" "-" = "zero" ∧ g.factor = none ∧
    (g.loss = true → ∃ q, g.param = some q ∧ p.rbias = some q)

/-- Op `g` is a forward op: no mapped, split or unit op and no stopped gradient. -/
def Guarded (g : GOp) : Prop :=
  g.mapped = false ∧ g.split = false ∧ g.unit = false ∧ ∀ b ∈ g.sends, b = true

/-! ### What `compile` checks -/

theorem Expr.within_below {gb vb : Nat} {sd : Bool} : ∀ {e : Expr}, e.within gb vb sd = true → e.Below gb vb sd
  | .g _, h | .mom _, h | .v _, h => by simpa [Expr.within, Expr.fold, Expr.Below] using h
  | .c _, _ | .lit _, _ => trivial
  | .seed, h => h
  | .act _ e, h | .map _ e, h => Expr.within_below (e := e) h
  | .vjp _ a b, h | .add a b, h | .mul a b, h => by
    simp only [Expr.within, Expr.fold, Bool.and_eq_true] at h
    exact ⟨Expr.within_below h.1, Expr.within_below h.2⟩

/-- `Prog.wf` decides `Prog.Wf`. -/
theorem Prog.wf_sound {p : Prog} (h : p.wf = true) : p.Wf := by
  simp only [Prog.wf, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨hf, hi⟩, hr⟩, hrows⟩ := h
  refine ⟨hf, fun k hk => ⟨p.instrs[k], List.getElem?_eq_getElem hk, ?_⟩, Expr.within_below hr,
    fun r hm => Expr.within_below (hrows r hm)⟩
  have := hi (p.instrs[k], k) (List.mem_zipIdx_iff_getElem?.2 (by simp [hk]))
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at this
  refine ⟨Expr.within_below this.1, fun hm => ?_⟩
  rcases this.2 with h | h
  · simp [hm] at h
  · exact h

theorem Prog.checkShape_ok {p : Prog} {c : Cert} {u : Unit} (h : p.checkShape c = .ok u) :
    (p.plain = true → p.shaped = true) ∧ p.stepsAll c = true ∧ Packing.fault c = none := by
  unfold Prog.checkShape at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  split at h <;> try contradiction
  rename_i hsd
  split at h <;> try contradiction
  rename_i hst
  split at h <;> try contradiction
  rename_i hfan
  exact ⟨fun hp => by simpa [hp] using hsd, by simpa using hst, Option.eq_none_iff_forall_ne_some.mpr hfan⟩

/-- What a compiled program passed: the initial checks, constant starts and loss law, well-formedness, its own
    check (the passes read back from it alone give its rows, readout and base constant) and its shape checks. -/
theorem compile_spec {c : Cert} {p : Prog} (hc : compile c = .ok p) :
    p.wf = true ∧ (c.ops.map (·.out)).Nodup ∧ sharedParam c = false ∧ (∃ x, lossLaw c = .ok x) ∧
      (p.plain = true → p.shaped = true) ∧ p.stepsAll c = true ∧ (inputCut c).separate p = true ∧
      widthOnly c ((widthAxis c).getD "") = none ∧ (∀ g ∈ c.ops, representedFactor g = true) ∧
      (inputCut c).free = none ∧ Packing.fault c = none ∧
      c.ops.findSome? constantFault = none ∧ lateRead c = none ∧ ∃ D f bw, widthAxis (inputCut c).body = some D ∧
      passes (Entries.lookup p) (inputCut c).body D = .ok (f, bw) ∧ termRows f bw = p.rows ∧
      (f.readout.any fun (_, _, k, e) => k == p.scale && decide (e = p.readout)) = true := by
  unfold compile at hc
  cases hsize : widthOnly c ((widthAxis c).getD "")
  case some why => simp [hsize, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at hc
  simp only [hsize] at hc
  cases hs : streamCheck c
  case error e => simp [hs, bind, Except.bind] at hc
  simp only [hs, bind, Except.bind, pure, Except.pure] at hc
  by_cases hnd : (c.ops.map (·.out)).Nodup
  case neg => simp [hnd, throw, throwThe, MonadExceptOf.throw] at hc
  simp only [hnd, decide_true, Bool.not_true, Bool.false_eq_true, ite_false] at hc
  cases hsh : sharedParam c
  case true => simp [hsh, throw, throwThe, MonadExceptOf.throw] at hc
  simp only [hsh, Bool.false_eq_true, ite_false] at hc
  cases hconst : c.ops.findSome? constantFault
  case some why => simp [hconst, throw, throwThe, MonadExceptOf.throw] at hc
  simp only [hconst] at hc
  cases hl : lossLaw c
  case error e => simp [hl] at hc
  rename_i x
  simp only [hl] at hc
  cases ho : lateRead c
  case some out => simp [ho, throw, throwThe, MonadExceptOf.throw] at hc
  cases hb : c.ops.find? (!representedFactor ·)
  case some g => simp [ho, hb, throw, throwThe, MonadExceptOf.throw] at hc
  have hbase : ∀ g ∈ c.ops, representedFactor g = true := by
    intro g hg
    simpa using List.find?_eq_none.mp hb g hg
  cases hpin : (inputCut c).free
  case some g =>
    simp only [ho, hb, hpin] at hc
    repeat first | contradiction | split at hc
  simp only [ho, hb, hpin, Intern.verify_eq, Intern.contains_eq] at hc
  split at hc <;> try contradiction
  rename_i D hD
  split at hc <;> try contradiction
  split at hc <;> try contradiction
  split at hc <;> try contradiction
  rename_i hsep
  split at hc <;> try contradiction
  rename_i hck
  split at hc <;> try contradiction
  rename_i hwf
  split at hc <;> try contradiction
  rename_i hcs
  cases hc
  obtain ⟨hsd, hst, hpack⟩ := Prog.checkShape_ok hcs
  refine ⟨by simpa using hwf, hnd, rfl, ⟨x, rfl⟩, hsd, hst, by simpa using hsep, rfl, hbase, rfl, hpack, rfl, rfl, D, ?_⟩
  unfold checks at hck
  split at hck
  · rename_i f bw hp
    simp only [Bool.not_eq_true', Bool.not_eq_false, Bool.and_eq_true, decide_eq_true_eq] at hck
    exact ⟨f, bw, hD, hp, hck.1, hck.2⟩
  · simp at hck

/-- Each deterministic constant in a compiled certificate has a known, nonzero start per unit scale. -/
theorem compile_const_nonzero {c : Cert} {p : Prog} (hc : compile c = .ok p)
    {g : GOp} (hg : g ∈ c.ops) (hlaw : Protocol.str g.fields "law" "-" = "const") :
    ∃ r, parseRat (Protocol.str g.fields "constStart" "-") = some r ∧ r ≠ 0 := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hconst, _⟩ := compile_spec hc
  have h := List.findSome?_eq_none_iff.mp hconst g hg
  cases hv : parseRat (Protocol.str g.fields "constStart" "-") <;> simp [constantFault, hlaw, hv] at h ⊢
  exact h

theorem compile_wf {c : Cert} {p : Prog} (hc : compile c = .ok p) : p.Wf :=
  Prog.wf_sound (compile_spec hc).1

/-- A plain compiled program is `Good`: the master theorem's tape (`Prog.denote`) applies. -/
theorem compile_good {c : Cert} {p : Prog} (hc : compile c = .ok p) (hpl : p.plain = true) : p.Good :=
  (compile_wf hc).good hpl

/-- A program `compile` accepts has a proved loss law. -/
theorem compile_lossLaw {c : Cert} {p : Prog} (hc : compile c = .ok p) : ∃ x, lossLaw c = .ok x :=
  (compile_spec hc).2.2.2.1

end TensorEngine.Core.Netsor
