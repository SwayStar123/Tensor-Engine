/- The network's iid law for the transformer (task 44, T5): limits of program-array observables hold under
   `law c = stdG (Ent c n)`, the network's own N(0, 1) entries.

   * `Net.measurable_exRun`: for a regular AdamNet, the executed run, its row expressions and moments are measurable in
     the program's array (every map of an instruction is continuous).
   * `readOff`: the network's entries read from the program's array (embedding columns and readout rows are the IR's
     Gaussian columns, matrices are blocks) push the array law forward to `law c` (`map_readOff`: normalised sums over
     disjoint coordinate sets, `Blocks.map_sel_sum_var`), and have a linear measurable section `back` (`readOff_back`).
   * `cvP_of_toConst`: a program-array limit of an observable of the network read from the array holds under `law c`
     (the observable is measurable as the program-side observable composed with `back`, then `tendsto_of_map_eq`). -/
import TensorEngine.Proofs.Transformer.ExecEq
import TensorEngine.Proofs.NetLaw.AttentionAdam
import TensorEngine.Proofs.Blocks.CondGauss

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX AttentionAdam
open AttentionAdam.Prog (MeasMS)

variable {Tag Mat Vec : Type} [Fintype Tag] {net : Net Tag Mat Vec} {α : Type*} [MeasurableSpace α] {n : ℕ}

/-! ### Measurability of the IR -/

omit [Fintype Tag] in
/-- A regular row expression is measurable in its rows, moments and parameters. -/
theorem RE.measurable_eval {bdd : Vec → Prop} {u m : α → Tag → ℝ} {w : α → Vec → ℝ}
    (hu : ∀ a, Measurable fun x => u x a) (hm : ∀ a, Measurable fun x => m x a)
    (hw : ∀ v, Measurable fun x => w x v) :
    ∀ e : RE Tag Vec, e.Reg bdd → Measurable fun x => e.eval (u x) (m x) (w x)
  | .row a, _ => hu a
  | .vpar v, _ => hw v
  | .cst _, _ => measurable_const
  | .sum es, h => Finset.measurable_sum _ fun i _ => measurable_eval hu hm hw (es i) (h i)
  | .scl _ ms e, h =>
      (h.1.choose_spec.choose_spec.continuous.measurable.comp (measurable_pi_iff.2 fun j => hm (ms j))).mul
        (measurable_eval hu hm hw e h.2)
  | .lip _ e, h => h.1.continuous.measurable.comp (measurable_eval hu hm hw e h.2)
  | .bmul _ e e', h =>
      (h.2.1.continuous.measurable.comp (measurable_eval hu hm hw e h.2.2.1)).mul
        (measurable_eval hu hm hw e' h.2.2.2)
  | .vmul v e, h => (hw v).mul (measurable_eval hu hm hw e h.2)


namespace Net

lemma rowVal_fwd {a : Tag} {k : Mat} {e : RE Tag Vec} (h : net.ins a = .fwd k e) (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = fb a := by
  rw [rowVal]
  simp only [h]

lemma rowVal_bwd {a : Tag} {k : Mat} {e : RE Tag Vec} (h : net.ins a = .bwd k e) (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = fb a := by
  rw [rowVal]
  simp only [h]

lemma rowVal_mom {a : Tag} {e e' : RE Tag Vec} (h : net.ins a = .mom e e') (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a = 0 := by
  rw [rowVal]
  simp only [h]

lemma rowVal_rowE {a : Tag} {e : RE Tag Vec} (h : net.ins a = .row e) (fb m : Tag → ℝ) (w : Vec → ℝ) :
    net.rowVal fb m w a =
      e.eval (fun b => if _h : net.N.rk b < net.N.rk a then net.rowVal fb m w b else 0) m w := by
  rw [rowVal]
  simp only [h]

variable (hins : ∀ a, (net.ins a).Reg net.Bdd)
include hins

/-- The rows are measurable in the matrix-use outputs, moments and parameters. -/
theorem measurable_rowVal {fb m : α → Tag → ℝ} {w : α → Vec → ℝ} (hfb : ∀ a, Measurable fun x => fb x a)
    (hm : ∀ a, Measurable fun x => m x a) (hw : ∀ v, Measurable fun x => w x v) (a : Tag) :
    Measurable fun x => net.rowVal (fb x) (m x) (w x) a := by
  induction hk : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  rcases hi : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
  · simp only [rowVal_fwd hi]
    exact hfb a
  · simp only [rowVal_bwd hi]
    exact hfb a
  · have hR := hins a
    rw [hi] at hR
    simp only [rowVal_rowE hi]
    refine RE.measurable_eval (u := fun x b => if _h : net.N.rk b < net.N.rk a then net.rowVal (fb x) (m x) (w x) b
      else 0) (fun b => ?_) hm hw e hR
    by_cases hb : net.N.rk b < net.N.rk a
    · simp only [hb, ↓reduceDIte]
      exact ih _ (hk ▸ hb) b rfl
    · simp only [hb, ↓reduceDIte]
      exact measurable_const
  · simp only [rowVal_mom hi]
    exact measurable_const


/-- A row expression is measurable in the matrix-use outputs, moments and parameters. -/
theorem measurable_ev {fb m : α → Tag → ℝ} {w : α → Vec → ℝ} (hfb : ∀ a, Measurable fun x => fb x a)
    (hm : ∀ a, Measurable fun x => m x a) (hw : ∀ v, Measurable fun x => w x v) {e : RE Tag Vec}
    (he : e.Reg net.Bdd) : Measurable fun x => net.ev (fb x) (m x) (w x) e :=
  RE.measurable_eval (measurable_rowVal hins hfb hm hw) hm hw e he

variable {W : α → Mat → Fin n → Fin n → ℝ} {w : α → Vec → Fin n → ℝ}
  (hW : ∀ k i j, Measurable fun x => W x k i j) (hw : ∀ v i, Measurable fun x => w x v i)
include hW hw

/-- The matrix-use outputs and the moments of a pass are measurable in the weights. -/
theorem measurable_pass (a : Tag) :
    (∀ i, Measurable fun x => (net.pass (W x) (w x) a).1 i) ∧ Measurable fun x => (net.pass (W x) (w x) a).2 := by
  induction hk : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  have hfb : ∀ b i, Measurable fun x =>
      (if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).1 else 0) i := fun b i => by
    by_cases hb : net.N.rk b < net.N.rk a
    · simp only [hb, ↓reduceDIte]
      exact (ih _ (hk ▸ hb) b rfl).1 i
    · simp only [hb, ↓reduceDIte]
      exact measurable_const
  have hm : ∀ b, Measurable fun x =>
      (if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).2 else 0) := fun b => by
    by_cases hb : net.N.rk b < net.N.rk a
    · simp only [hb, ↓reduceDIte]
      exact (ih _ (hk ▸ hb) b rfl).2
    · simp only [hb, ↓reduceDIte]
      exact measurable_const
  have hx : ∀ e : RE Tag Vec, e.Reg net.Bdd → ∀ i, Measurable fun x => net.ev
      (fun b => (if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).1 else 0) i)
      (fun b => if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).2 else 0) (fun v => w x v i) e :=
    fun e he i => measurable_ev hins (fun b => hfb b i) hm (fun v => hw v i) he
  have hR := hins a
  rcases hi : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
  · rw [hi] at hR
    have h : ∀ x, net.pass (W x) (w x) a = (Ops.linear (1 / Real.sqrt n) (W x k') fun i => net.ev
        (fun b => (if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).1 else 0) i)
        (fun b => if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).2 else 0) (fun v => w x v i) e, 0) :=
      fun x => by
      rw [pass]
      simp only [hi]
    simp only [h]
    refine ⟨fun i => ?_, measurable_const⟩
    simp only [Ops.linear_apply]
    exact (Finset.measurable_sum _ fun j _ => (hW k' i j).mul (hx e hR j)).mul_const _
  · rw [hi] at hR
    have h : ∀ x, net.pass (W x) (w x) a = (Ops.linearT (1 / Real.sqrt n) (W x k') fun i => net.ev
        (fun b => (if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).1 else 0) i)
        (fun b => if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).2 else 0) (fun v => w x v i) e, 0) :=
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
    have h : ∀ x, net.pass (W x) (w x) a = (0, (∑ i, net.ev
        (fun b => (if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).1 else 0) i)
        (fun b => if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).2 else 0) (fun v => w x v i) e *
        net.ev (fun b => (if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).1 else 0) i)
        (fun b => if _h : net.N.rk b < net.N.rk a then (net.pass (W x) (w x) b).2 else 0) (fun v => w x v i) e') / n) :=
      fun x => by
      rw [pass]
      simp only [hi]
    simp only [h]
    exact ⟨fun _ => measurable_const,
      (Finset.measurable_sum _ fun i _ => (hx e hR.1 i).mul (hx e' hR.2 i)).div_const _⟩


/-- A row expression of the network is measurable in the weights. -/
theorem measurable_reW {e : RE Tag Vec} (he : e.Reg net.Bdd) (i : Fin n) :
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

variable (hreg : net.Reg)
include hreg

/-- A step of Adam keeps a state measurable. -/
theorem measurable_step {S : α → State Mat Vec n} (h : MeasState S) (s : ℕ) :
    MeasState fun x => net.step s (S x) := by
  refine ⟨fun k => ?_, fun v => ?_⟩
  · refine (h.1 k).step _ _ _ (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
    refine Finset.measurable_sum _ (fun p _ => ?_) |>.div_const _
    exact (measurable_reW hreg.ins h.W h.w (hreg.mgrad k p).1 i).mul (measurable_reW hreg.ins h.W h.w (hreg.mgrad k p).2 j)
  · refine (h.2 v).step _ _ _ (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ => ?_)
    refine Finset.measurable_sum _ (fun p _ => ?_) |>.div_const _
    exact (measurable_reW hreg.ins h.W h.w (hreg.vgrad v p).1 i).mul (measurable_reW hreg.ins h.W h.w (hreg.vgrad v p).2 i)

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

variable [Fintype Mat] [Fintype Vec] (hreg : net.Reg) (T t : ℕ)
include hreg

theorem measurable_exRun : MeasState fun Ws : Idx (net.nMat T) n → ℝ => net.exRun T Ws t :=
  measurable_run hreg (fun k i j => measurable_pi_apply (net.matIdx T k, i, j))
    (fun v i => (measurable_pi_apply i).comp (measurable_gaussianColumn (net.freshIdx T (net.vslot v)))) t

/-- A moment of the executed run is measurable in the program's array. -/
theorem measurable_exMom (a : Tag) :
    Measurable fun Ws : Idx (net.nMat T) n → ℝ => net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w a :=
  measurable_momW hreg.ins (measurable_exRun hreg T t).W (measurable_exRun hreg T t).w a

/-- A row expression of the executed run is measurable in the program's array. -/
theorem measurable_exRow {e : RE Tag Vec} (he : e.Reg net.Bdd) (i : Fin n) :
    Measurable fun Ws : Idx (net.nMat T) n → ℝ =>
      net.reW (net.exRun T Ws t).W (net.exRun T Ws t).w e i :=
  measurable_reW hreg.ins (measurable_exRun hreg T t).W (measurable_exRun hreg T t).w he i

/-- The executed own update of a matrix at coordinate i is measurable in the program's array. -/
theorem measurable_exOwn (k : Mat) {e : RE Tag Vec} (he : e.Reg net.Bdd) (i : Fin n) :
    Measurable fun Ws : Idx (net.nMat T) n → ℝ => Ops.linear (1 / Real.sqrt n)
      (fun i j => (net.exRun T Ws (t + 1)).W k i j - (net.exRun T Ws t).W k i j)
      (net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w e) i := by
  simp only [Ops.linear_apply]
  exact (Finset.measurable_sum _ fun j _ =>
    (((measurable_exRun hreg T (t + 1)).W k i j).sub ((measurable_exRun hreg T t).W k i j)).mul
      (measurable_exRow hreg T (t + 1) he j)).mul_const _

/-- The executed vector own update at coordinate i is measurable in the program's array. -/
theorem measurable_exVown {D : ℕ} (vs : Fin D → Vec) {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).Reg net.Bdd)
    (i : Fin n) :
    Measurable fun Ws : Idx (net.nMat T) n → ℝ => ∑ d, ((net.exRun T Ws (t + 1)).w (vs d) i -
      (net.exRun T Ws t).w (vs d) i) * net.reW (net.exRun T Ws (t + 1)).W (net.exRun T Ws (t + 1)).w (rs d) i :=
  Finset.measurable_sum _ fun d _ =>
    (((measurable_exRun hreg T (t + 1)).w (vs d) i).sub ((measurable_exRun hreg T t).w (vs d) i)).mul
      (measurable_exRow hreg T (t + 1) (hrs d) i)

end Exec

section Blocks

variable [Fintype Mat] [Fintype Vec] (T : ℕ)

lemma matIdx_injective {k k' : Mat} (h : net.matIdx T k = net.matIdx T k') : k = k' := by
  have h2 := congrArg Fin.val h
  exact (Fintype.equivFin Mat).injective (Fin.ext h2)

lemma freshIdx_vslot_inj {v v' : Vec} (h : net.freshIdx T (net.vslot v) = net.freshIdx T (net.vslot v')) : v = v' := by
  have hv := vslot_lt_K (net := net) T v
  have hv' := vslot_lt_K (net := net) T v'
  simp only [freshIdx, min_eq_left hv.le, min_eq_left hv'.le, Fin.mk.injEq, add_right_inj] at h
  exact (Fintype.equivFin Vec).injective (Fin.ext h)

lemma matIdx_ne_freshIdx (k : Mat) (j : ℕ) : net.matIdx T k ≠ net.freshIdx T j := fun h => by
  have h1 := (Fintype.equivFin Mat k).isLt
  have h2 := congrArg Fin.val h
  simp only [matIdx, freshIdx] at h2
  omega

end Blocks

end Net

end TensorEngine.Programs.AdamNet

namespace TensorEngine.Programs.Transformer

open AdamNet GenX

variable (c : Cfg) (T : ℕ)

/-! ### The network's entries read from the program's array -/

/-- The network's entries read from the program's array: embedding columns and readout rows are the IR's Gaussian
    columns, the matrices are blocks. -/
def readOff (n : ℕ) (Ws : Idx ((tfNet c).nMat T) n → ℝ) : Ent c n → ℝ
  | .inl (i, a) => (tfNet c).g0 T Ws (.emb a) i
  | .inr (.inl (m, i, j)) => (tfNet c).W0 T Ws m i j
  | .inr (.inr (o, i)) => (tfNet c).g0 T Ws (.rd o) i

lemma initW_readOff {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) : initW (readOff c T n Ws) = irW c T Ws := rfl

lemma netW_readOff {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) (t : ℕ) :
    netW (readOff c T n Ws) t = runW c T Ws t := rfl

lemma measurable_readOff (n : ℕ) : Measurable (readOff c T n) := by
  refine measurable_pi_iff.2 fun k => ?_
  rcases k with ⟨i, a⟩ | ⟨m, i, j⟩ | ⟨o, i⟩
  · exact (measurable_pi_apply i).comp (measurable_gaussianColumn _)
  · exact measurable_pi_apply _
  · exact (measurable_pi_apply i).comp (measurable_gaussianColumn _)

/-- Row i of block b of the array. -/
def rowSel {M n : ℕ} (b : Fin M) (i : Fin n) : Finset (Idx M n) :=
  univ.map ⟨fun l => (b, i, l), fun _ _ h => (Prod.mk.inj (Prod.mk.inj h).2).2⟩

lemma mem_rowSel {M n : ℕ} {b : Fin M} {i : Fin n} {x : Idx M n} : x ∈ rowSel b i ↔ x.1 = b ∧ x.2.1 = i := by
  obtain ⟨x1, x2, x3⟩ := x
  simp only [rowSel, Finset.mem_map, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨_, h⟩
    cases h
    exact ⟨rfl, rfl⟩
  · rintro ⟨h1, h2⟩
    subst h1 h2
    exact ⟨x3, rfl⟩

lemma card_rowSel {M n : ℕ} (b : Fin M) (i : Fin n) : (rowSel b i).card = n := by
  simp [rowSel]

/-- The coordinates of the array that each network entry sums. -/
def entSel (n : ℕ) : Ent c n → Finset (Idx ((tfNet c).nMat T) n)
  | .inl (i, a) => rowSel ((tfNet c).freshIdx T ((tfNet c).vslot (.emb a))) i
  | .inr (.inl (m, i, j)) => {((tfNet c).matIdx T m, i, j)}
  | .inr (.inr (o, i)) => rowSel ((tfNet c).freshIdx T ((tfNet c).vslot (.rd o))) i

lemma entSel_card_pos {n : ℕ} (hn : 0 < n) (k : Ent c n) : 0 < (entSel c T n k).card := by
  rcases k with ⟨i, a⟩ | ⟨m, i, j⟩ | ⟨o, i⟩ <;> simp [entSel, card_rowSel, hn]

lemma entSel_disjoint {n : ℕ} (k k' : Ent c n) (hk : k ≠ k') : Disjoint (entSel c T n k) (entSel c T n k') := by
  have hF : ∀ v v' : Vec c.L c.d c.O,
      (tfNet c).freshIdx T ((tfNet c).vslot v) = (tfNet c).freshIdx T ((tfNet c).vslot v') → v = v' :=
    fun v v' h => Net.freshIdx_vslot_inj T h
  rw [Finset.disjoint_left]
  rintro ⟨x1, x2, x3⟩ h h'
  rcases k with ⟨i, a⟩ | ⟨m, i, j⟩ | ⟨o, i⟩ <;> rcases k' with ⟨i', a'⟩ | ⟨m', i', j'⟩ | ⟨o', i'⟩ <;>
    simp only [entSel, mem_rowSel, Finset.mem_singleton, Prod.mk.injEq] at h h'
  · exact hk (by rw [← h.2, ← h'.2, Vec.emb.inj (hF _ _ (h.1.symm.trans h'.1))])
  · exact Net.matIdx_ne_freshIdx T m' _ (h'.1.symm.trans h.1)
  · exact absurd (hF _ _ (h.1.symm.trans h'.1)) (by simp)
  · exact Net.matIdx_ne_freshIdx T m _ (h.1.symm.trans h'.1)
  · exact hk (by rw [← h.2.1, ← h.2.2, ← h'.2.1, ← h'.2.2, Net.matIdx_injective T (h.1.symm.trans h'.1)])
  · exact Net.matIdx_ne_freshIdx T m _ (h.1.symm.trans h'.1)
  · exact absurd (hF _ _ (h.1.symm.trans h'.1)) (by simp)
  · exact Net.matIdx_ne_freshIdx T m' _ (h'.1.symm.trans h.1)
  · exact hk (by rw [← h.2, ← h'.2, Vec.rd.inj (hF _ _ (h.1.symm.trans h'.1))])

lemma readOff_eq (n : ℕ) (Ws : Idx ((tfNet c).nMat T) n → ℝ) (k : Ent c n) :
    readOff c T n Ws k = (∑ a ∈ entSel c T n k, Ws a) / Real.sqrt (entSel c T n k).card := by
  rcases k with ⟨i, a⟩ | ⟨m, i, j⟩ | ⟨o, i⟩
  · simp [readOff, entSel, Net.g0, rowSel, blk, div_eq_mul_inv]
    exact Or.inl rfl
  · simp [readOff, entSel, Net.W0, blk]
  · simp [readOff, entSel, Net.g0, rowSel, blk, div_eq_mul_inv]
    exact Or.inl rfl

/-- **The read-off of the program's array has the network's iid law.** -/
theorem map_readOff (n : ℕ) : (matsLaw ((tfNet c).nMat T) n).map (readOff c T n) = law c n := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have : IsProbabilityMeasure (law c 0) := by
      unfold law
      infer_instance
    exact probMeasure_eq_of_subsingleton _ _
  have e : readOff c T n = fun (x : Idx ((tfNet c).nMat T) n → ℝ) k =>
      (∑ a ∈ entSel c T n k, x a) / Real.sqrt (entSel c T n k).card :=
    funext fun Ws => funext fun k => readOff_eq c T n Ws k
  rw [e]
  exact Blocks.map_sel_sum_var (entSel c T n) (entSel_card_pos c T hn) (entSel_disjoint c T)

/-! ### A linear section of the read-off -/

/-- The linear section of `readOff`: entry k spreads θ_k / √|sel k| over its coordinates. -/
def back (n : ℕ) (θ : Ent c n → ℝ) : Idx ((tfNet c).nMat T) n → ℝ := fun a =>
  ∑ k, if a ∈ entSel c T n k then θ k / Real.sqrt (entSel c T n k).card else 0

lemma measurable_back (n : ℕ) : Measurable (back c T n) := by
  refine measurable_pi_iff.2 fun a => Finset.measurable_sum _ fun k _ => ?_
  by_cases h : a ∈ entSel c T n k
  · simp only [h, ↓reduceIte]
    exact (measurable_pi_apply k).div_const _
  · simp only [h, ↓reduceIte]
    exact measurable_const

lemma readOff_back (n : ℕ) (θ : Ent c n → ℝ) : readOff c T n (back c T n θ) = θ := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · funext k
    rcases k with ⟨i, a⟩ | ⟨m, i, j⟩ | ⟨o, i⟩ <;> exact i.elim0
  funext k
  have hpos := entSel_card_pos c T hn k
  have hb : ∀ a ∈ entSel c T n k, back c T n θ a = θ k / Real.sqrt (entSel c T n k).card := fun a ha => by
    refine (Finset.sum_eq_single k (fun k' _ hk' => ?_) (fun h => absurd (Finset.mem_univ k) h)).trans
      (by simp only [ha, ↓reduceIte])
    simp only [Finset.disjoint_left.1 (entSel_disjoint c T k k' hk'.symm) ha, ↓reduceIte]
  rw [readOff_eq, Finset.sum_congr rfl hb, Finset.sum_const, nsmul_eq_mul]
  have hs : Real.sqrt (entSel c T n k).card ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hpos)).ne'
  have hsq := Real.mul_self_sqrt (Nat.cast_nonneg (entSel c T n k).card)
  field_simp
  rw [Real.sq_sqrt (Nat.cast_nonneg _)]
  ring

/-- **Transport to the network's law.** A program-array limit of a measurable observable of the network read from the
    array holds under the network's own iid law `law c`: the observable is the program-side one composed with `back`,
    hence measurable, and `readOff` pushes the array law forward to `law c`. -/
theorem cvP_of_toConst {Φ : (n : ℕ) → (Idx ((tfNet c).nMat T) n → ℝ) → ℝ} (hΦ : ∀ n, Measurable (Φ n))
    {F : (n : ℕ) → (Ent c n → ℝ) → ℝ} (hF : ∀ n Ws, F n (readOff c T n Ws) = Φ n Ws) {a : ℝ}
    (h : InProb.ToConst Φ a) : CvP (law c) F a := by
  have hFb : ∀ n θ, F n θ = Φ n (back c T n θ) := fun n θ => by rw [← hF, readOff_back]
  have hm : ∀ n, Measurable (F n) := fun n => by
    rw [show F n = Φ n ∘ back c T n from funext (hFb n)]
    exact (hΦ n).comp (measurable_back c T n)
  refine tendsto_of_map_eq (measurable_readOff c T) (map_readOff c T) F hm fun ε hε => ?_
  simpa only [hF] using h ε hε

end TensorEngine.Programs.Transformer
