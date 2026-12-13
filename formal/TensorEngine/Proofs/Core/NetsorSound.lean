/- `compile`'s soundness for one example and one width n for every size: each compiled tensor's row solves its op's `Ops`
   equation (weights are the program's draw, scaled by their base constant times n^gauge) and each gradient row is the
   sum of its consumers' VJPs, seeded by ℓ' at the readout. Every op is plain and is a row, the readout or the readout's
   zero bias; only the latter two are loss ops. The bound graph's `law` and `square` fields are trusted. -/
import TensorEngine.Proofs.Core.NetsorCompile
import TensorEngine.Proofs.Core.NetsorDenote

open TensorEngine.Programs TensorEngine.Programs.GenX.ParamControlled

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

variable (c : Cert) (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)

/-- The executed rows at the horizon. -/
def Prog.exec (i : Fin n) : Fin (p.denote μ).K → ℝ := (p.denote μ).rows (p.denote μ).K n W i

/-- The executed moments at the horizon. -/
def Prog.moments (b : Fin ((p.denote μ).K + 1)) : ℝ := (p.denote μ).moment (p.denote μ).K b n W

/-- Tensor `t`'s compiled value at coordinate `i` (its gradient's if `bw`), `0` if it has no row. -/
def Prog.val (t : String) (bw : Bool) (i : Fin n) : ℝ :=
  match p.rows.find? fun r => r.tensor == t && r.backward == bw with
  | some r => p.rowMap μ r.expr (p.moments μ W) (p.exec μ W i)
  | none => 0

/-- Parameter `q`'s square matrix: its block of the draw, `0` if `q` is not a matrix. -/
def Prog.square (q : String) (i j : Fin n) : ℝ :=
  if h : q ∈ p.mats ∧ p.mats.idxOf q < p.matrices μ then W (⟨p.mats.idxOf q, h.2⟩, i, j) else 0

/-- Parameter `q`'s initial vector (an input layer's selected column or a drawn bias), `0` if `q` has none. -/
def Prog.vector (q : String) (i : Fin n) : ℝ := if q ∈ p.vecs then coord (p.exec μ W i) (p.vecs.idxOf q) else 0

/-- The readout's rows. -/
def Prog.readRows (r : Fin μ.dOut) (i : Fin n) : ℝ := coord (p.exec μ W i) (p.vecs.length + r)

/-- The exponent at x* of op `g`'s weight scale (`gauge`), 0 where it is undefined. -/
def gaugeAt (g : GOp) (q : String) : ℚ := (gauge c g q).toOption.getD 0

/-- Op `g`'s weight scale at width n: its base constant times n^(its gauge). -/
def Prog.weight (n : ℕ) (g : GOp) (q : String) : ℝ := μ.κ (p.params.idxOf q) * (n : ℝ) ^ ((gaugeAt c g q : ℚ) : ℝ)

/-- The kind of op `g`. -/
def kindOf (g : GOp) : String := Protocol.str g.fields "kind" ""

/-- Op `g`'s size exponent `key` (`size`), `-1` where it is undefined. -/
def sizeAt (g : GOp) (key : String) : ℚ := (size c g key).toOption.getD (-1)

/-- The readout `g` (parameter `q`) reading `t`: its outputs y = `Ops.linear` of its rows. -/
def Prog.readoutAt (g : GOp) (q t : String) : Fin μ.dOut → ℝ :=
  Ops.linear (p.weight c μ n g q) (p.readRows μ W) (p.val μ W t false)

/-- Op `g`'s forward equation at coordinate `i`, its one input `t` and parameter `q`. -/
def Prog.Forward (g : GOp) (t q : String) (i : Fin n) : Prop :=
  match kindOf g with
  | "act" => ∀ k, Kernel.ofName (Protocol.str g.fields "fn" "") = some k →
    p.val μ W g.out false i = k.fn (p.val μ W t false i)
  | "bias" => p.val μ W g.out false i = Ops.biasAdd (p.val μ W t false i)
      (if Protocol.str g.fields "law" "-" = "gaussian" then p.weight c μ n g q * p.vector μ W q i else 0)
  | "linear" =>
    if sizeAt c g "pin" = 0 then p.val μ W g.out false i = p.weight c μ n g q * p.vector μ W q i
    else p.val μ W g.out false i = Ops.linear (p.weight c μ n g q) (p.square μ W q) (p.val μ W t false) i
  | _ => False

/-- Op `g`'s VJP into its input `t`'s gradient row at coordinate `i` (that row times n^-ρ, ρ the readout's gauge
    `rho`); the readout's is its rows' transposed product with the loss gradient at its outputs. -/
def Prog.vjp (rho : ℚ) (g : GOp) (t q : String) (i : Fin n) : ℝ :=
  match kindOf g with
  | "act" => match Kernel.ofName (Protocol.str g.fields "fn" "") with
    | some k => k.vjp (p.val μ W g.out true i) (p.val μ W t false i)
    | none => 0
  | "bias" => p.val μ W g.out true i
  | "linear" =>
    if sizeAt c g "pout" = 0 then
      (n : ℝ) ^ (-(rho : ℝ)) * Ops.linearT (p.weight c μ n g q) (p.readRows μ W) (μ.loss (p.readoutAt c μ W g q t)) i
    else Ops.linearT (p.weight c μ n g q) (p.square μ W q) (p.val μ W g.out true) i
  | _ => 0

/-- The readout of a compiled program: its op and parameter. -/
def readoutOf (g : GOp) (q : String) : Prop :=
  g ∈ c.ops ∧ kindOf g = "linear" ∧ g.param = some q ∧ sizeAt c g "pin" = 1 ∧ sizeAt c g "pout" = 0



theorem Prog.exec_stage {a : ℕ} (ha : a < (p.denote μ).K) (i : Fin n) :
    (p.denote μ).rows (p.denote μ).K n W i ⟨a, ha⟩ =
      (if (p.denote μ).tr a then
        Ops.linearT (1 / Real.sqrt n) (blk W ((p.denote μ).mat a))
          (fun j => (p.denote μ).σ a * (p.denote μ).φ a (fun b : Fin a => (p.denote μ).moment a b n W)
            ((p.denote μ).rows a n W j)) i
      else Ops.linear (1 / Real.sqrt n) (blk W ((p.denote μ).mat a))
          (fun j => (p.denote μ).σ a * (p.denote μ).φ a (fun b : Fin a => (p.denote μ).moment a b n W)
            ((p.denote μ).rows a n W j)) i) := by
  have h := congrFun (congrFun (GenX.gvarsT_restrictD (p.denote μ).mat (p.denote μ).tr
    (GenX.xM (p.denote μ).σ (p.denote μ).φ (p.denote μ).ψ) (Nat.succ_le_of_lt ha) W) i) (Fin.last a)
  have h2 : (⟨a, ha⟩ : Fin (p.denote μ).K) = Fin.castLE (Nat.succ_le_of_lt ha) (Fin.last a) := rfl
  rw [h2]
  show GenX.gvarsT _ _ _ n _ W i (Fin.castLE _ (Fin.last a)) = _
  rw [h]
  show Fin.snoc (α := fun _ => ℝ) _ _ (Fin.last a) = _
  rw [Fin.snoc_last]
  have hx : GenX.xin (GenX.xM (p.denote μ).σ (p.denote μ).φ (p.denote μ).ψ)
      (GenX.gvarsT (p.denote μ).mat (p.denote μ).tr (GenX.xM (p.denote μ).σ (p.denote μ).φ (p.denote μ).ψ) n a W) a =
      fun j => (p.denote μ).σ a * (p.denote μ).φ a (fun b : Fin a => (p.denote μ).moment a b n W)
        ((p.denote μ).rows a n W j) := by
    funext j
    unfold GenX.xin
    rw [dite_eq_left le_rfl]
    rfl
  rw [hx]
  split_ifs <;> rfl

theorem Expr.eval_congr {g g' v v' c : ℕ → ℝ} {s s' : ℝ} {gb vb : ℕ} {sd : Bool} :
    ∀ e : Expr, e.Below gb vb sd → (∀ j < gb, g j = g' j) → (∀ x < vb, v x = v' x) → (sd = true → s = s') →
      e.eval g v c s = e.eval g' v' c s'
  | .g j, h, hg, _, _ => hg j h
  | .v x, h, _, hv, _ => hv x h
  | .c _, _, _, _, _ => rfl
  | .act k e, h, hg, hv, hs => by
    simp only [Expr.eval]
    rw [Expr.eval_congr e h hg hv hs]
  | .vjp k d x, h, hg, hv, hs => by
    simp only [Expr.eval]
    rw [Expr.eval_congr d h.1 hg hv hs, Expr.eval_congr x h.2 hg hv hs]
  | .add a b, h, hg, hv, hs => by
    simp only [Expr.eval]
    rw [Expr.eval_congr a h.1 hg hv hs, Expr.eval_congr b h.2 hg hv hs]
  | .mul a b, h, hg, hv, hs => by
    simp only [Expr.eval]
    rw [Expr.eval_congr a h.1 hg hv hs, Expr.eval_congr b h.2 hg hv hs]
  | .seed, h, _, _, hs => hs h

theorem Prog.coord_rows (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) {a : ℕ}
    (ha : a ≤ (p.denote μ).K) (i : Fin n) {x : ℕ} (hx : x < a) :
    coord ((p.denote μ).rows a n W i) x = coord ((p.denote μ).rows (p.denote μ).K n W i) x := by
  have h := congrFun (congrFun (GenX.gvarsT_restrictD (p.denote μ).mat (p.denote μ).tr
    (GenX.xM (p.denote μ).σ (p.denote μ).φ (p.denote μ).ψ) ha W) i) ⟨x, hx⟩
  unfold coord
  rw [dite_eq_left hx, dite_eq_left (hx.trans_le ha)]
  exact h.symm

theorem Prog.coord_moment (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) {a : ℕ}
    (ha : a ≤ (p.denote μ).K) {x : ℕ} (hx : x < a) :
    coord (fun b : Fin a => (p.denote μ).moment a b n W) x =
      coord (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).moment (p.denote μ).K b n W) x := by
  unfold coord
  rw [dite_eq_left hx, dite_eq_left (by omega)]
  show GenX.momF _ ((p.denote μ).rows a n W) x = GenX.momF _ ((p.denote μ).rows (p.denote μ).K n W) x
  rw [← GenX.momF_restrict _ _ ha x hx.le]
  congr 1
  exact (GenX.gvarsT_restrictD (p.denote μ).mat (p.denote μ).tr
    (GenX.xM (p.denote μ).σ (p.denote μ).φ (p.denote μ).ψ) ha W).symm

theorem Prog.seedAt_congr (p : Prog) (μ : Model) {a k a' k' : ℕ} (m : Fin a → ℝ) (u : Fin k → ℝ)
    (m' : Fin a' → ℝ) (u' : Fin k' → ℝ) (hm : ∀ r < μ.dOut, coord m (p.yStage μ r) = coord m' (p.yStage μ r))
    (hu : ∀ r < μ.dOut, coord u (p.vecs.length + r) = coord u' (p.vecs.length + r)) :
    p.seedAt μ m u = p.seedAt μ m' u' := by
  unfold Prog.seedAt
  refine Finset.sum_congr rfl fun r _ => ?_
  have : (fun r' : Fin μ.dOut => μ.κ p.scale * coord m (p.yStage μ r')) =
      fun r' : Fin μ.dOut => μ.κ p.scale * coord m' (p.yStage μ r') := funext fun r' => by rw [hm r' r'.2]
  rw [this, hu r r.2]

/-- A row map read at the stage-`a` arrays is its reading at the horizon, if it reads only what is before `a`. -/
theorem Prog.rowMap_stage (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) {e : Expr} {gb vb : ℕ}
    {sd : Bool} {a : ℕ} (ha : a ≤ (p.denote μ).K) (i : Fin n) (hb : e.Below gb vb sd)
    (hg : ∀ j < gb, p.gStage μ j < a) (hv : vb ≤ a) (hs : sd = true → p.vectors μ + p.forward + μ.dOut ≤ a) :
    p.rowMap μ e (fun b : Fin a => (p.denote μ).moment a b n W) ((p.denote μ).rows a n W i) =
      p.rowMap μ e (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).moment (p.denote μ).K b n W)
        ((p.denote μ).rows (p.denote μ).K n W i) := by
  unfold Prog.rowMap
  refine Expr.eval_congr e hb (fun j hj => ?_) (fun x hx => ?_) (fun hsd => ?_)
  · exact Prog.coord_rows p μ W ha i (hg j hj)
  · exact Prog.coord_rows p μ W ha i (lt_of_lt_of_le hx hv)
  · have := hs hsd
    refine Prog.seedAt_congr p μ _ _ _ _ (fun r hr => ?_) (fun r hr => ?_)
    · refine Prog.coord_moment p μ W ha ?_
      unfold Prog.yStage Prog.vectors
      unfold Prog.vectors at this
      omega
    · exact Prog.coord_rows p μ W ha i (by unfold Prog.vectors at this; omega)

/-- The compiled program's instructions and readout, as the semantic lemmas read them: the forward ones
    (G-vars below `forward`) apply a matrix, the rest its transpose. -/
structure Prog.Good (p : Prog) : Prop where
  fwd : p.forward ≤ p.instrs.length
  instr : ∀ k < p.instrs.length, ∃ m sc e, p.instrs[k]? = some (Instr.mk m (decide (p.forward ≤ k)) sc e) ∧
    m < p.mats.length ∧ e.Below k p.vecs.length (decide (p.forward ≤ k))
  readout : p.readout.Below p.forward p.vecs.length false

/-- The row map `e` at coordinate `i` of the executed program. -/
def Prog.ev (e : Expr) (i : Fin n) : ℝ := p.rowMap μ e (p.moments μ W) (p.exec μ W i)

theorem Ops.linear_scale {m k : ℕ} (f a : ℝ) (w : Fin m → Fin k → ℝ) (y : Fin k → ℝ) (i : Fin m) :
    Ops.linear f w (fun j => a * y j) i = Ops.linear (a * f) w y i := by
  simp only [Ops.linear_apply, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem Ops.linearT_scale {m k : ℕ} (f a : ℝ) (w : Fin m → Fin k → ℝ) (y : Fin m → ℝ) (i : Fin k) :
    Ops.linearT f w (fun j => a * y j) i = Ops.linearT (a * f) w y i := by
  simp only [Ops.linearT_apply, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem Prog.ev_g (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (hg : p.Good) {k m sc : ℕ}
    {e : Expr} (hk : p.instrs[k]? = some (Instr.mk m (decide (p.forward ≤ k)) sc e)) (hm : m < p.matrices μ)
    (hb : e.Below k p.vecs.length (decide (p.forward ≤ k))) (i : Fin n) :
    p.ev μ W (.g k) i =
      if p.forward ≤ k then Ops.linearT (μ.κ sc * (1 / Real.sqrt n)) (blk W ⟨m, hm⟩) (fun j => p.ev μ W e j) i
      else Ops.linear (μ.κ sc * (1 / Real.sqrt n)) (blk W ⟨m, hm⟩) (fun j => p.ev μ W e j) i := by
  have hkl : k < p.instrs.length := (List.getElem?_eq_some_iff.1 hk).1
  have hFl := hg.fwd
  have haK : p.gStage μ k < (p.denote μ).K := by
    show _ < p.horizon μ
    unfold Prog.gStage Prog.horizon Prog.vectors
    split_ifs <;> omega
  have hI : p.instrAt μ (p.gStage μ k) = some (Instr.mk m (decide (p.forward ≤ k)) sc e) := by
    unfold Prog.instrAt Prog.gStage Prog.vectors
    by_cases hkF : k < p.forward
    · have hn : ¬ p.forward ≤ k := by omega
      simp only [hkF, ite_true, hn, decide_false] at hk ⊢
      rw [ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel_left]
      exact hk
    · have hy : p.forward ≤ k := by omega
      simp only [hkF, ite_false, hy, decide_true] at hk ⊢
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
        show p.vecs.length + μ.dOut + μ.dOut + k - (p.vecs.length + μ.dOut) - μ.dOut = k by omega]
      exact hk
  have htr : (p.denote μ).tr (p.gStage μ k) = decide (p.forward ≤ k) := by
    simp [Prog.denote, hI]
  have hmat : (p.denote μ).mat (p.gStage μ k) = ⟨m, hm⟩ := by
    apply Fin.ext
    simp [Prog.denote, hI, Nat.mod_eq_of_lt hm]
  have hσ : (p.denote μ).σ (p.gStage μ k) = μ.κ sc := by
    simp [Prog.denote, hI]
  have hφ : ∀ (m' u : Fin (p.gStage μ k) → ℝ), (p.denote μ).φ (p.gStage μ k) m' u = p.rowMap μ e m' u := by
    intro m' u
    simp [Prog.denote, hI]
  have hev : p.ev μ W (.g k) i = (p.denote μ).rows (p.denote μ).K n W i ⟨p.gStage μ k, haK⟩ := by
    simp only [Prog.ev, Prog.rowMap, Expr.eval, coord, haK, dite_true, Prog.exec]
  have hrow : ∀ j, p.rowMap μ e (fun b : Fin (p.gStage μ k) => (p.denote μ).moment (p.gStage μ k) b n W)
      ((p.denote μ).rows (p.gStage μ k) n W j) = p.ev μ W e j := by
    intro j
    refine Prog.rowMap_stage p μ W haK.le j hb ?_ ?_ ?_
    · intro j' hj'
      unfold Prog.gStage
      by_cases hkF : k < p.forward
      · rw [ite_eq_left hkF, ite_eq_left (by omega)]
        omega
      · rw [ite_eq_right hkF]
        split_ifs <;> unfold Prog.vectors <;> omega
    · unfold Prog.gStage Prog.vectors
      split_ifs <;> omega
    · intro hs
      have : p.forward ≤ k := by simpa using hs
      unfold Prog.gStage Prog.vectors
      rw [ite_eq_right (by omega)]
      omega
  rw [hev, Prog.exec_stage p μ W haK i, htr, hmat, hσ]
  simp only [hφ, hrow]
  by_cases hF : p.forward ≤ k
  · simp only [hF, decide_true, ite_true]
    exact Ops.linearT_scale _ _ _ _ _
  · simp only [hF, decide_false, ite_false, Bool.false_eq_true]
    exact Ops.linear_scale _ _ _ _ _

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

/-- The rows `p` was compiled with, as a forward and a backward list. -/
theorem Prog.val_eq (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (s : State)
    (hr : p.rows = rowsOf s) (t : String) (bw : Bool) (i : Fin n) :
    p.val μ W t bw i = match (if bw then s.bw else s.fw).lookup t with
      | some e => p.ev μ W e i
      | none => 0 := by
  unfold Prog.val
  rw [hr]
  unfold rowsOf
  rw [List.find?_append]
  cases bw
  · rw [find_rows, find_rows_ne _ (by decide)]
    cases hl : s.fw.lookup t <;> simp [hl, Prog.ev]
  · rw [find_rows_ne _ (by decide), find_rows]
    cases hl : s.bw.lookup t <;> simp [hl, Prog.ev]

theorem Prog.rows_any_fw (p : Prog) (s : State) (hr : p.rows = rowsOf s) (t : String) :
    (p.rows.any fun r => r.tensor == t && !r.backward) = (s.fw.lookup t).isSome := by
  rw [hr]
  unfold rowsOf
  rw [List.any_append]
  have := any_rows s.fw false t
  have h2 : ((s.bw.map fun (u, e) => Row.mk u true e).any fun r => r.tensor == t && !r.backward) = false := by
    simp [List.any_eq_false]
  simpa [h2, Bool.not_eq_true'] using this

theorem Prog.rows_any_bw (p : Prog) (s : State) (hr : p.rows = rowsOf s) (t : String) :
    (p.rows.any fun r => r.tensor == t && r.backward) = (s.bw.lookup t).isSome := by
  rw [hr]
  unfold rowsOf
  rw [List.any_append]
  have := any_rows s.bw true t
  have h2 : ((s.fw.map fun (u, e) => Row.mk u false e).any fun r => r.tensor == t && r.backward) = false := by
    simp [List.any_eq_false]
  simpa [h2] using this

theorem Prog.ev_add (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (a b : Expr) (i : Fin n) :
    p.ev μ W (.add a b) i = p.ev μ W a i + p.ev μ W b i := rfl

theorem Prog.ev_mulc (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (q : ℕ) (e : Expr)
    (i : Fin n) : p.ev μ W (.mul (.c q) e) i = μ.κ q * p.ev μ W e i := rfl

/-- The weights `ModelB` reads at width `n` and draw `W`. -/
def Prog.wts (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) : Wts n where
  κ := μ.κ
  Cn := 1 / Real.sqrt n
  A m a b := if h : m < p.matrices μ then W (⟨m, h⟩, a, b) else 0

theorem Prog.modelB (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (hg : p.Good) (s : State)
    (hs : s.prog.instrs = p.instrs) :
    ModelB (p.wts μ W) s fun i e => p.ev μ W e i := by
  refine ⟨fun i a b => rfl, fun i k d x => rfl, fun k m sc e hk i => ?_⟩
  rw [hs] at hk
  obtain ⟨m', sc', e', h, hm, hb⟩ := hg.instr k (List.getElem?_eq_some_iff.1 hk).1
  rw [hk] at h
  obtain ⟨rfl, hd, rfl, rfl⟩ := Instr.mk.injEq _ _ _ _ _ _ _ _ ▸ Option.some.inj h
  have hF : p.forward ≤ k := by simpa using hd.symm
  have hm' : m < p.matrices μ := by
    unfold Prog.matrices
    omega
  show p.ev μ W (.g k) i = _
  rw [Prog.ev_g p μ W hg (by simpa [hF] using hk) hm' (by simpa [hF] using hb), ite_eq_left hF]
  congr 1
  funext a b
  simp [Prog.wts, blk, dite_eq_left hm']

/-- Some weights, to read facts that do not depend on them. -/
def Wts.zero (n : ℕ) : Wts n := ⟨fun _ => 0, 0, fun _ _ _ => 0⟩

theorem good_of {c : Cert} {sF s : State} {r : ℕ} {t0 : String} (hf : InvF c c.ops.length sF)
    (hro : sF.readout = some (r, t0)) (hB : ∀ {n : ℕ} (W : Wts n), InvB c W sF r t0 0 s) :
    ({ s.prog with rows := rowsOf s } : Prog).Good := by
  have hi := hB (Wts.zero 0)
  refine ⟨?_, fun k hk => ?_, ?_⟩
  · show s.prog.forward ≤ s.prog.instrs.length
    rw [hi.forward]
    exact hi.le.instrs.length_le
  · show ∃ m sc e, s.prog.instrs[k]? = some (Instr.mk m (decide (s.prog.forward ≤ k)) sc e) ∧
      m < s.prog.mats.length ∧ e.Below k s.prog.vecs.length (decide (s.prog.forward ≤ k))
    rw [hi.forward, hi.vecs]
    by_cases hkF : k < sF.prog.instrs.length
    · obtain ⟨m, sc, e, h, hb, hm⟩ := hf.instrs k hkF
      have hn : ¬ sF.prog.instrs.length ≤ k := by omega
      simp only [hn, decide_false]
      exact ⟨m, sc, e, getElem?_prefix hi.le.instrs h, hi.le.mats.length_le.trans' hm, hb⟩
    · have hy : sF.prog.instrs.length ≤ k := by omega
      simp only [hy, decide_true]
      obtain ⟨m, sc, e, h, hb, hm⟩ := hi.binstrs k hy hk
      exact ⟨m, sc, e, h, hm, hb⟩
  · obtain ⟨g, hg, hr, p, t, e, -, -, -, -, -, -, -, h8, -, h10, h11, -⟩ := hf.readout r t0 hro
    rw [hro] at h10
    obtain ⟨-, rfl⟩ := Prod.mk.inj (Option.some.inj h10)
    show s.prog.readout.Below s.prog.forward s.prog.vecs.length false
    obtain ⟨-, h2, -⟩ := hi.le.readout _ hro
    rw [h2, h11, hi.forward, hi.vecs]
    exact hf.below _ _ (lookup_mem h8)

theorem Prog.moment_y (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (hg : p.Good) {r' : ℕ}
    (hr' : r' < μ.dOut) :
    coord (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).moment (p.denote μ).K b n W) (p.yStage μ r') =
      (∑ j, p.readRows μ W ⟨r', hr'⟩ j * p.ev μ W p.readout j) / n := by
  have hFl := hg.fwd
  have hb : p.yStage μ r' < (p.denote μ).K := by
    show _ < p.horizon μ
    unfold Prog.yStage Prog.horizon Prog.vectors
    omega
  unfold coord
  rw [dite_eq_left (by omega)]
  show GenX.momF (p.denote μ).ψ ((p.denote μ).rows (p.denote μ).K n W) (p.yStage μ r') = _
  unfold GenX.momF
  rw [dite_eq_left hb.le]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have hψ : ∀ (m u : Fin (p.yStage μ r') → ℝ), (p.denote μ).ψ (p.yStage μ r') m u =
      coord u (p.vecs.length + r') * p.rowMap μ p.readout m u := by
    intro m u
    have h1 : p.yStage μ r' - p.vectors μ - p.forward = r' := by
      unfold Prog.yStage
      omega
    show (if p.vectors μ + p.forward ≤ p.yStage μ r' ∧ p.yStage μ r' < p.vectors μ + p.forward + μ.dOut then
      coord u (p.vecs.length + (p.yStage μ r' - p.vectors μ - p.forward)) * p.rowMap μ p.readout m u else 0) = _
    rw [ite_eq_left (by unfold Prog.yStage; omega), h1]
  have hU : (fun c : Fin (p.yStage μ r') => (p.denote μ).rows (p.denote μ).K n W j (Fin.castLE hb.le c)) =
      (p.denote μ).rows (p.yStage μ r') n W j :=
    congrFun (GenX.gvarsT_restrictD (p.denote μ).mat (p.denote μ).tr
      (GenX.xM (p.denote μ).σ (p.denote μ).φ (p.denote μ).ψ) hb.le W) j
  have hM : (fun c : Fin (p.yStage μ r') => GenX.momF (p.denote μ).ψ ((p.denote μ).rows (p.denote μ).K n W) c) =
      fun c : Fin (p.yStage μ r') => (p.denote μ).moment (p.yStage μ r') c n W := by
    funext c
    show _ = GenX.momF _ ((p.denote μ).rows (p.yStage μ r') n W) c
    rw [← GenX.momF_restrict _ _ hb.le c c.2.le]
    congr 1
    exact GenX.gvarsT_restrictD (p.denote μ).mat (p.denote μ).tr
      (GenX.xM (p.denote μ).σ (p.denote μ).φ (p.denote μ).ψ) hb.le W
  rw [hψ, hU, hM]
  have hrd : p.rowMap μ p.readout (fun c : Fin (p.yStage μ r') => (p.denote μ).moment (p.yStage μ r') c n W)
      ((p.denote μ).rows (p.yStage μ r') n W j) = p.ev μ W p.readout j := by
    refine Prog.rowMap_stage p μ W hb.le j hg.readout ?_ ?_ (fun h => by cases h)
    · intro j' hj'
      unfold Prog.gStage Prog.yStage Prog.vectors
      rw [ite_eq_left hj']
      omega
    · unfold Prog.yStage Prog.vectors
      omega
  rw [hrd, Prog.coord_rows p μ W hb.le j (by unfold Prog.yStage Prog.vectors; omega)]
  rfl

theorem sizeAt_ok (c : Cert) (g : GOp) (key : String) {a : Rat} (h : size c g key = .ok a) : sizeAt c g key = a := by
  unfold sizeAt
  rw [h]
  rfl

theorem gaugeAt_ok (c : Cert) (g : GOp) (q : String) {a : Rat} (h : gauge c g q = .ok a) : gaugeAt c g q = a := by
  unfold gaugeAt
  rw [h]
  rfl

/-- The readout's VJP is its seed: ℓ' at the readout's outputs, n^-ρ with ρ = -1 undoing the 1/n of the moments. -/
theorem Prog.readout_vjp (c : Cert) (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (hg : p.Good)
    (s : State) (hr : p.rows = rowsOf s) {g : GOp} {q t : String} (hpar : g.param = some q)
    (hk : kindOf g = "linear") (hpout : size c g "pout" = .ok 0) (hgauge : gauge c g q = .ok (-1))
    (hfw : s.fw.lookup t = some p.readout) (hsc : p.scale = p.params.idxOf q) (i : Fin n) :
    p.vjp c μ W (gaugeAt c g q) g t (g.param.getD "") i = p.ev μ W (.mul (.c p.scale) .seed) i := by
  have hga := gaugeAt_ok c g q hgauge
  have hsz : sizeAt c g "pout" = 0 := sizeAt_ok c g "pout" hpout
  have hn : (0 : ℝ) < n := Nat.cast_pos.2 i.pos
  have hw : p.weight c μ n g q = μ.κ p.scale * (n : ℝ)⁻¹ := by
    unfold Prog.weight
    rw [hga, hsc]
    norm_num [Real.rpow_neg_one]
  have hro : p.readoutAt c μ W g q t =
      fun r' : Fin μ.dOut => μ.κ p.scale * coord (p.moments μ W) (p.yStage μ r') := by
    funext r'
    have hmy : coord (p.moments μ W) (p.yStage μ r') = _ := Prog.moment_y p μ W hg r'.2
    rw [hmy]
    unfold Prog.readoutAt
    rw [Ops.linear_apply, hw]
    have : ∀ j, p.val μ W t false j = p.ev μ W p.readout j := fun j => by
      rw [Prog.val_eq p μ W s hr, ite_eq_right (by decide), hfw]
    simp only [this]
    unfold Prog.readRows
    ring
  rw [hpar, Option.getD_some]
  simp only [Prog.vjp, hk, hsz, ite_true, hro, hw, hga]
  simp only [Prog.ev_mulc]
  show _ = μ.κ p.scale * p.seedAt μ (p.moments μ W) (p.exec μ W i)
  unfold Prog.seedAt
  simp only [Ops.linearT_apply, Prog.readRows]
  norm_num [Real.rpow_one]
  rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  field_simp

theorem Prog.val_true (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (s : State)
    (hr : p.rows = rowsOf s) (t : String) (i : Fin n) :
    p.val μ W t true i = valB s (fun i e => p.ev μ W e i) t i := by
  rw [Prog.val_eq p μ W s hr]
  rfl

theorem Prog.val_false (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (s : State)
    (hr : p.rows = rowsOf s) (t : String) (i : Fin n) :
    p.val μ W t false i = valF s (fun i e => p.ev μ W e i) t i := by
  rw [Prog.val_eq p μ W s hr]
  rfl

theorem rpow_neg_half (n : ℕ) : (n : ℝ) ^ (((-1 / 2 : ℚ)) : ℝ) = 1 / Real.sqrt n := by
  rw [show (((-1 / 2 : ℚ)) : ℝ) = -(1 / 2) by push_cast; ring, Real.rpow_neg (Nat.cast_nonneg n),
    ← Real.sqrt_eq_rpow]
  simp

/-- A non-readout, non-input op's VJP, as the statement writes it, is `vjpAt`. -/
theorem Prog.vjp_eq (c : Cert) (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (s : State)
    (hr : p.rows = rowsOf s) (hpar : p.params = s.prog.params) (hma : p.mats = s.prog.mats) {j : ℕ} {g : GOp}
    {t : String} (hd : Done c j s g) (hins : g.ins = [t]) (hnr : ¬ RdDone c j s g) (hprod : produced c t = true)
    (ρ : ℚ) (i : Fin n) :
    p.vjp c μ W ρ g t (g.param.getD "") i = vjpAt (p.wts μ W) s (fun i e => p.ev μ W e i) g t i := by
  have hv : ∀ t' i', p.val μ W t' true i' = valB s (fun i e => p.ev μ W e i) t' i' :=
    fun t' i' => Prog.val_true p μ W s hr t' i'
  have hf : ∀ t' i', p.val μ W t' false i' = valF s (fun i e => p.ev μ W e i) t' i' :=
    fun t' i' => Prog.val_false p μ W s hr t' i'
  cases hd with
  | act h1 h2 h3 h4 h5 h6 =>
    have hk : kindOf g = "act" := h2
    simp only [Prog.vjp, hk, vjpAt, h2, ite_true, hv, hf]
    rfl
  | biasOut h1 h2 h3 =>
    have hk : kindOf g = "bias" := h2
    simp only [Prog.vjp, hk, vjpAt, h2, hv, show ("bias" = "act") = False by decide, ite_false, ite_true]
  | biasZero h1 h2 h3 h4 h5 h6 h7 =>
    have hk : kindOf g = "bias" := h3
    simp only [Prog.vjp, hk, vjpAt, h3, hv, show ("bias" = "act") = False by decide, ite_false, ite_true]
  | biasDrawn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
    have hk : kindOf g = "bias" := h3
    simp only [Prog.vjp, hk, vjpAt, h3, hv, show ("bias" = "act") = False by decide, ite_false, ite_true]
  | input h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
    obtain rfl : t = _ := (List.cons.inj (hins.symm.trans h2)).1
    rw [h6] at hprod
    cases hprod
  | square h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 =>
    have hk : kindOf g = "linear" := h3
    have hsz : sizeAt c g "pout" = 1 := sizeAt_ok c g "pout" h5
    have hga := gaugeAt_ok c g _ h6
    have hsq : ∀ q ∈ s.prog.mats, p.square μ W q = (p.wts μ W).A (s.prog.mats.idxOf q) := by
      intro q hq
      have hlt : s.prog.mats.idxOf q < p.matrices μ := by
        unfold Prog.matrices
        rw [hma]
        have := List.idxOf_lt_length_of_mem hq
        omega
      funext a b
      simp only [Prog.square, Prog.wts, hma, hq, hlt, true_and, dite_true]
    have hvf : p.val μ W g.out true = fun j => valB s (fun i e => p.ev μ W e i) g.out j := funext (hv _)
    simp only [Prog.vjp, hk, vjpAt, h3, hsz, show ("linear" = "act") = False by decide,
      show ("linear" = "bias") = False by decide, show ((1 : ℚ) = 0) = False by norm_num, ite_false, ite_true,
      h1, Option.getD_some, Prog.weight, hga, rpow_neg_half, hpar, hsq _ h10, hvf]
    rfl
  | readout h => exact absurd h hnr

theorem Done.ins {c : Cert} {j : ℕ} {s : State} {g : GOp} (h : Done c j s g) : ∃ t, g.ins = [t] := by
  cases h with
  | act h1 => exact ⟨_, h1⟩
  | biasOut h1 => exact ⟨_, h1⟩
  | biasZero h1 h2 => exact ⟨_, h2⟩
  | biasDrawn h1 h2 => exact ⟨_, h2⟩
  | input h1 h2 => exact ⟨_, h2⟩
  | square h1 h2 => exact ⟨_, h2⟩
  | readout h =>
    obtain ⟨p, t, e, h1, h2⟩ := h
    exact ⟨_, h2.1⟩

theorem Prog.forward_of_done (c : Cert) (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (s : State)
    (hr : p.rows = rowsOf s) (hpar : p.params = s.prog.params) (hma : p.mats = s.prog.mats)
    (hvec : p.vecs = s.prog.vecs) (hins' : p.instrs = s.prog.instrs) (hG : p.Good) {j : ℕ} {g : GOp} {t q : String}
    (hd : Done c j s g) (hins : g.ins = [t]) (hq : g.param = some q ∨ g.param = none)
    (hrow : (s.fw.lookup g.out).isSome = true) (i : Fin n) : p.Forward c μ W g t q i := by
  have hf : ∀ t' i', p.val μ W t' false i' = valF s (fun i e => p.ev μ W e i) t' i' :=
    fun t' i' => Prog.val_false p μ W s hr t' i'
  cases hd with
  | act h1 h2 h3 h4 h5 h6 =>
    obtain rfl : t = _ := (List.cons.inj (hins.symm.trans h1)).1
    have hk : kindOf g = "act" := h2
    simp only [Prog.Forward, hk]
    intro k hk'
    obtain rfl : k = _ := Option.some.inj (hk'.symm.trans h3)
    rw [hf, hf]
    simp only [valF, h5, h6]
    rfl
  | biasOut h1 h2 h3 =>
    rw [h3] at hrow
    cases hrow
  | biasZero h1 h2 h3 h4 h5 h6 h7 =>
    obtain rfl : t = _ := (List.cons.inj (hins.symm.trans h2)).1
    obtain rfl : q = _ := by
      rcases hq with hq | hq
      · exact Option.some.inj (hq.symm.trans h1)
      · rw [h1] at hq
        cases hq
    have hk : kindOf g = "bias" := h3
    simp only [Prog.Forward, hk, h4, String.reduceEq, ite_false]
    rw [hf, hf]
    simp only [valF, h6, h7, Ops.biasAdd, add_zero]
  | biasDrawn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
    obtain rfl : t = _ := (List.cons.inj (hins.symm.trans h2)).1
    obtain rfl : q = _ := by
      rcases hq with hq | hq
      · exact Option.some.inj (hq.symm.trans h1)
      · rw [h1] at hq
        cases hq
    have hk : kindOf g = "bias" := h3
    have hga := gaugeAt_ok c g _ h5
    simp only [Prog.Forward, hk, h4, ite_true]
    rw [hf, hf]
    simp only [valF, h9, h10, Ops.biasAdd, Prog.weight, hga, hpar, hvec, Prog.vector, h8, ite_true, Prog.ev_add,
      Prog.ev_mulc]
    simp [Prog.ev, Prog.rowMap, Expr.eval]
  | input h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
    obtain rfl : q = _ := by
      rcases hq with hq | hq
      · exact Option.some.inj (hq.symm.trans h1)
      · rw [h1] at hq
        cases hq
    have hk : kindOf g = "linear" := h3
    have hga := gaugeAt_ok c g _ h7
    have hsz : sizeAt c g "pin" = 0 := sizeAt_ok c g "pin" h4
    simp only [Prog.Forward, hk, hsz, ite_true]
    rw [hf]
    simp only [valF, h10, Prog.weight, hga, hpar, hvec, Prog.vector, h9, ite_true, Prog.ev_mulc]
    simp [Prog.ev, Prog.rowMap, Expr.eval]
  | square h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 =>
    rename_i q' t' e k
    obtain rfl : t = t' := (List.cons.inj (hins.symm.trans h2)).1
    obtain rfl : q = q' := by
      rcases hq with hq | hq
      · exact Option.some.inj (hq.symm.trans h1)
      · rw [h1] at hq
        cases hq
    have hk : kindOf g = "linear" := h3
    have hga := gaugeAt_ok c g _ h6
    have hsz : sizeAt c g "pin" = 1 := sizeAt_ok c g "pin" h4
    have hI0 : p.instrs[k]? = some (Instr.mk (s.prog.mats.idxOf q) false (s.prog.params.idxOf q) e) := by
      rw [hins']
      exact h12
    obtain ⟨m', sc', e', hI, hm', hb'⟩ := hG.instr k (List.getElem?_eq_some_iff.1 hI0).1
    rw [hI0] at hI
    obtain ⟨rfl, hdc, rfl, rfl⟩ := Instr.mk.inj (Option.some.inj hI)
    have hF : ¬ p.forward ≤ k := by simpa using hdc.symm
    have hm : s.prog.mats.idxOf q < p.matrices μ := by
      unfold Prog.matrices
      rw [hma] at hm' ⊢
      omega
    have hw : p.weight c μ n g q = μ.κ (s.prog.params.idxOf q) * (1 / Real.sqrt n) := by
      unfold Prog.weight
      rw [hga, hpar, rpow_neg_half]
    have hsq : p.square μ W q = blk W ⟨s.prog.mats.idxOf q, hm⟩ := by
      funext a b
      simp [Prog.square, blk, hma, h10, hm]
    have hvt : p.val μ W t false = fun j => p.ev μ W e j := funext fun j => by
      rw [hf]
      simp [valF, h8]
    simp only [Prog.Forward, hk, hsz, show ((1 : ℚ) = 0) = False by norm_num, ite_false]
    rw [hf, hw, hsq, hvt]
    simp only [valF, h9]
    show p.ev μ W (.g k) i = _
    rw [Prog.ev_g p μ W hG (by rw [hI0, ← hdc]) hm hb', ite_eq_right hF]
  | readout h =>
    obtain ⟨p', t', e, -, -, -, -, -, -, -, -, h9, -⟩ := h
    rw [h9] at hrow
    cases hrow

theorem mem_drop_idx {α : Type} {l : List α} {k : ℕ} {x : α} (h : x ∈ l.drop k) : ∃ i, k ≤ i ∧ l[i]? = some x := by
  obtain ⟨m, hm⟩ := List.mem_iff_getElem?.1 h
  rw [List.getElem?_drop] at hm
  exact ⟨k + m, by omega, hm⟩

/-- A bias of the readout's output with a zero init law: the readout's own bias, which `compile` leaves out. -/
def ZeroBias (g g₀ : GOp) : Prop :=
  kindOf g = "bias" ∧ g.ins = [g₀.out] ∧ Protocol.str g.fields "law" "-" = "zero"

/-- Op `g` (index `j`) is a forward row, the readout `g₀` (index `r`) or the readout's zero bias; and only the
    latter two read the readout's output. -/
theorem Done.cls {c : Cert} {j r : ℕ} {s : State} {g g₀ : GOp} {t0 : String} (hd : Done c j s g)
    (hj : c.ops[j]? = some g) (hro : s.readout = some (r, t0)) (hg₀ : c.ops[r]? = some g₀)
    (hfw0 : s.fw.lookup g₀.out = none) (hp0 : produced c g₀.out = true) :
    ((s.fw.lookup g.out).isSome = true ∨ g = g₀ ∨ ZeroBias g g₀) ∧
      (g.ins = [g₀.out] → g = g₀ ∨ ZeroBias g g₀) := by
  have hin : ∀ {t}, g.ins = [t] → g.ins = [g₀.out] → t = g₀.out := fun h h' =>
    (List.cons.inj (h.symm.trans h')).1
  cases hd with
  | act h1 h2 h3 h4 h5 h6 =>
    exact ⟨Or.inl (by rw [h6]; rfl), fun h => by rw [hin h1 h, hfw0] at h5; cases h5⟩
  | biasOut h1 h2 h3 h4 h5 =>
    obtain ⟨⟨r', t'⟩, hr', hrt⟩ := (Option.any_eq_true _ _).1 h5
    rw [hro] at hr'
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj hr')
    have hrt' : ((c.ops[r]?).any fun x => x.out == _) = true := hrt
    rw [hg₀] at hrt'
    have hz : ZeroBias g g₀ := ⟨h2, by rw [h1, (by simpa using hrt' : g₀.out = _)], h4⟩
    exact ⟨Or.inr (Or.inr hz), fun _ => Or.inr hz⟩
  | biasZero h1 h2 h3 h4 h5 h6 h7 =>
    exact ⟨Or.inl (by rw [h7]; rfl), fun h => by rw [hin h2 h, hfw0] at h6; cases h6⟩
  | biasDrawn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
    exact ⟨Or.inl (by rw [h10]; rfl), fun h => by rw [hin h2 h, hfw0] at h9; cases h9⟩
  | input h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
    exact ⟨Or.inl (by rw [h10]; rfl), fun h => by rw [hin h2 h] at h6; exact absurd (hp0.symm.trans h6) (by decide)⟩
  | square h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 =>
    exact ⟨Or.inl (by rw [h9]; rfl), fun h => by rw [hin h2 h, hfw0] at h8; cases h8⟩
  | readout h =>
    obtain ⟨p, t, e, -, -, -, -, -, -, -, -, -, h10, -⟩ := h
    rw [hro] at h10
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj h10)
    have : g = g₀ := Option.some.inj (hj.symm.trans hg₀)
    exact ⟨Or.inr (Or.inl this), fun _ => Or.inl this⟩

/-- A compiled program's instructions are well formed (`Prog.Good`). -/
theorem compile_good (hc : compile c = .ok p) : p.Good := by
  obtain ⟨-, sF, r, t0, s, hf, hro, -, -, hB, hp⟩ := compile_spec hc
  rw [hp]
  exact good_of hf hro hB

/-- **`compile` is sound**: at every width and draw, each forward row solves its op's `Ops` equation and each
    gradient row is the sum of its consumers' VJPs, seeded at the readout. Every op is plain (no stopped gradient,
    stream, mapped, split or unit op), and is a forward row, the readout or the readout's zero bias; only the latter
    two are loss ops. -/
theorem compile_sound (hc : compile c = .ok p) :
    (∀ g ∈ c.ops, ∀ t, g.ins = [t] → (p.rows.any fun r => r.tensor == g.out && !r.backward) →
      ∀ i, p.Forward c μ W g t (g.param.getD "") i) ∧
    ∃ g₀ q₀, readoutOf c g₀ q₀ ∧ (∀ g ∈ c.ops, Guarded g) ∧
      (∀ g ∈ c.ops, g = g₀ ∨ (p.rows.any fun r => r.tensor == g.out && !r.backward) = true ∨ ZeroBias g g₀) ∧
      (∀ g ∈ c.ops, g.loss = true → g = g₀ ∨ ZeroBias g g₀) ∧ ∀ t, (p.rows.any fun r => r.tensor == t && r.backward) → ∀ i,
      p.val μ W t true i = ((c.ops.filter (·.ins.contains t)).map fun g =>
        p.vjp c μ W (gaugeAt c g₀ q₀) g t (g.param.getD "") i).sum := by
  obtain ⟨hnd, sF, r, t0, s, hf, hro, hgd, hloss, hB, hp⟩ := compile_spec hc
  have hi0 := hB (Wts.zero 0)
  have hr : p.rows = rowsOf s := by rw [hp]
  have hpar : p.params = s.prog.params := by rw [hp]
  have hma : p.mats = s.prog.mats := by rw [hp]
  have hvec : p.vecs = s.prog.vecs := by rw [hp]
  have hins' : p.instrs = s.prog.instrs := by rw [hp]
  have hG : p.Good := compile_good c p hc
  have hfwS : ∀ {j g}, Done c j sF g → Done c j s g := fun hd =>
    hd.mono hi0.le fun h => by rw [hi0.fw]; exact h
  obtain ⟨g, hg, hrN, hrd⟩ := hf.readout r t0 hro
  have hrdS : RdDone c r s g := hrd.mono hi0.le fun h => by rw [hi0.fw]; exact h
  refine ⟨fun g' hg' t hins hrow i => ?_, ?_⟩
  · obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 hg'
    have hd := hfwS (hf.done j g' (List.getElem?_eq_some_iff.1 hj).1 hj)
    rw [Prog.rows_any_fw p s hr] at hrow
    exact Prog.forward_of_done c p μ W s hr hpar hma hvec hins' hG hd hins (by cases g'.param <;> simp) hrow i
  · obtain ⟨q₀, t', e', hpg, hgi, hkd, hpin, hpout, hgauge, hmade, hfw, hfwout, hrs, hrdexpr, hparams, hscale⟩ := hrdS
    have hrs' := (hi0.le.readout _ hro).1
    have hro_s := hrs'
    rw [hrs] at hrs'
    obtain ⟨-, rfl⟩ := Prod.mk.inj (Option.some.inj hrs')
    have hp0 : produced c g.out = true := List.any_eq_true.2 ⟨g, List.mem_of_getElem? hg, by simp⟩
    have hcls : ∀ j x, c.ops[j]? = some x → ((s.fw.lookup x.out).isSome = true ∨ x = g ∨ ZeroBias x g) ∧
        (x.ins = [g.out] → x = g ∨ ZeroBias x g) := fun j x hx =>
      (hfwS (hf.done j x (List.getElem?_eq_some_iff.1 hx).1 hx)).cls hx hro_s hg hfwout hp0
    refine ⟨g, q₀, ⟨List.mem_of_getElem? hg, hkd, hpg, sizeAt_ok c g "pin" hpin, sizeAt_ok c g "pout" hpout⟩, hgd,
      fun x hx => ?_, fun x hx hl => ?_, ?_⟩
    · obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 hx
      rcases (hcls j x hj).1 with h | h | h
      · exact Or.inr (Or.inl (by rw [Prog.rows_any_fw p s hr]; exact h))
      · exact Or.inl h
      · exact Or.inr (Or.inr h)
    · obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 hx
      rcases hloss j x hj hl with rfl | ⟨g₁, hg₁, h⟩
      · have := hg.symm.trans hj
        exact Or.inl (Option.some.inj this).symm
      · obtain rfl : g₁ = g := Option.some.inj (hg₁.symm.trans hg)
        exact (hcls j x hj).2 h
    intro t hrow i
    rw [Prog.rows_any_bw p s hr] at hrow
    obtain ⟨d, hd⟩ := Option.isSome_iff_exists.1 hrow
    have hi := hB (p.wts μ W)
    have hM := Prog.modelB p μ W hG s hins'.symm
    have hexpr : p.readout = e' := by
      rw [hp]
      exact hrdexpr
    have hscale' : p.scale = p.params.idxOf q₀ := by
      rw [hp]
      exact hscale
    have hscF : p.scale = sF.prog.scale := by
      rw [hp]
      exact (hi0.le.readout _ hro).2.2
    have hrlen : r < c.ops.length := hrN
    have hdrop : c.ops.drop r = g :: c.ops.drop (r + 1) := by
      rw [List.drop_eq_getElem_cons hrlen]
      congr 1
      exact Option.some.inj ((List.getElem?_eq_getElem hrlen).symm.trans hg)
    have hsplit : c.ops = c.ops.take r ++ g :: c.ops.drop (r + 1) := by
      rw [← hdrop, List.take_append_drop]
    have hprod : produced c t = true := by
      obtain ⟨e, he⟩ := hi.keys t d (lookup_mem hd)
      exact hf.produced he
    have hel : ∀ j x, c.ops[j]? = some x → j ≠ r → x.ins.contains t = true →
        p.vjp c μ W (gaugeAt c g q₀) x t (x.param.getD "") i =
          vjpAt (p.wts μ W) s (fun i e => p.ev μ W e i) x t i := by
      intro j x hx hjr hct
      have hd' := hfwS (hf.done j x (List.getElem?_eq_some_iff.1 hx).1 hx)
      obtain ⟨t', hxi⟩ := hd'.ins
      obtain rfl : t' = t := (by simpa [hxi] using hct : t = t').symm
      refine Prog.vjp_eq c p μ W s hr hpar hma hd' hxi (fun h => hjr ?_) hprod _ i
      obtain ⟨p1, t1, e1, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11⟩ := h
      rw [(hi0.le.readout _ hro).1] at k10
      exact (Prod.mk.inj (Option.some.inj k10)).1.symm
    have hzero : ∀ j x, c.ops[j]? = some x → r < j → x.ins.contains t = true →
        p.vjp c μ W (gaugeAt c g q₀) x t (x.param.getD "") i = 0 := by
      intro j x hx hrj hct
      rw [hel j x hx (by omega) hct]
      apply vjpAt_zero
      cases hb : s.bw.lookup x.out with
      | none => rfl
      | some db =>
        obtain ⟨j', hj', hjo⟩ := hi.keys2 x.out db (lookup_mem hb)
        have := out_inj hnd hjo (k := j) (by simp [hx])
        omega
    have hfc : (c.ops.take r).filter (·.ins.contains t) = (c.ops.take r).filter (·.ins == [t]) :=
      List.filter_congr fun x hx => by
        obtain ⟨j, -, hj, hxj⟩ := mem_proc (by simpa using hx : x ∈ (c.ops.take r).drop 0)
        obtain ⟨t', hxi⟩ := (hfwS (hf.done j x (List.getElem?_eq_some_iff.1 hxj).1 hxj)).ins
        by_cases h : t = t'
        · subst h
          simp [hxi]
        · simp [hxi, h, Ne.symm h]
    have hA : (((c.ops.take r).filter (·.ins.contains t)).map fun x =>
        p.vjp c μ W (gaugeAt c g q₀) x t (x.param.getD "") i).sum =
        ((((c.ops.take r).drop 0).filter (·.ins == [t])).map fun x =>
          vjpAt (p.wts μ W) s (fun i e => p.ev μ W e i) x t i).sum := by
      rw [hfc, List.drop_zero]
      congr 1
      apply List.map_congr_left
      intro x hx
      obtain ⟨hx1, hx2⟩ := List.mem_filter.1 hx
      obtain ⟨j, -, hj, hxj⟩ := mem_proc (by simpa using hx1 : x ∈ (c.ops.take r).drop 0)
      obtain ⟨t', hxi⟩ := (hfwS (hf.done j x (List.getElem?_eq_some_iff.1 hxj).1 hxj)).ins
      refine hel j x hxj (by omega) ?_
      simp [hxi] at hx2 ⊢
      exact hx2.symm
    have hC : (((c.ops.drop (r + 1)).filter (·.ins.contains t)).map fun x =>
        p.vjp c μ W (gaugeAt c g q₀) x t (x.param.getD "") i).sum = 0 := by
      apply List.sum_eq_zero
      intro v hv
      obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hv
      obtain ⟨hx1, hx2⟩ := List.mem_filter.1 hx
      obtain ⟨j, hj, hxj⟩ := mem_drop_idx hx1
      exact hzero j x hxj (by omega) hx2
    have hB' : (if t = t' then (fun i e => p.ev μ W e i) i (.mul (.c sF.prog.scale) .seed) else 0) =
        if g.ins.contains t = true then p.vjp c μ W (gaugeAt c g q₀) g t (g.param.getD "") i else 0 := by
      by_cases htt : t = t'
      · subst htt
        have hct : g.ins.contains t = true := by simp [hgi]
        have hfw' : s.fw.lookup t = some p.readout := by
          rw [hexpr]
          exact hfw
        rw [ite_eq_left rfl, ite_eq_left hct]
        show p.ev μ W (.mul (.c sF.prog.scale) .seed) i = _
        rw [← hscF]
        exact (Prog.readout_vjp c p μ W hG s hr hpg hkd hpout hgauge hfw' hscale' i).symm
      · have hct : ¬ g.ins.contains t = true := by
          simp [hgi]
          exact htt
        rw [ite_eq_right htt, ite_eq_right hct]
    rw [Prog.val_true p μ W s hr]
    simp only [valB, hd]
    have hs := hi.sem (fun i e => p.ev μ W e i) hM t d hd i
    beta_reduce at hs
    rw [hs, hB', ← hA]
    conv_rhs => rw [hsplit]
    rw [List.filter_append, List.filter_cons]
    split_ifs with hct
    · simp only [List.map_cons, List.sum_cons, List.map_append, List.sum_append, hC]
      ring
    · simp only [List.map_append, List.sum_append, hC]
      ring

end TensorEngine.Core.Netsor
