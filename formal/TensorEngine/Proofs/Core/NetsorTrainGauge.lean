/- The abc-symmetry of a compiled program's SGD run (`Prog.sgd`): scaling matrix `m`'s draw entrywise by `t m`, its base
   constant by `1 / t m` and its learning-rate constant by `t m ^ 2` leaves every iterate's effective weight, every
   compiled value and every row unchanged, at every step, width, draw and coordinate and for every activation. -/
import TensorEngine.Proofs.Core.NetsorLimit
import TensorEngine.Proofs.Core.NetsorTrain

open TensorEngine.Programs TensorEngine.Programs.GenX.ParamControlled

noncomputable section

namespace TensorEngine.Core.Netsor

/-- `μ` with base constants `κ` and learning-rate constants `η`. -/
def Model.rescale (μ : Model) (κ η : ℕ → ℝ) : Model := { μ with κ := κ, η := η }

/-- The draw with matrix `m` scaled entrywise by `t m`. -/
def scaleDraw {M n : ℕ} (t : ℕ → ℝ) (W : Idx M n → ℝ) : Idx M n → ℝ := fun x => t x.1 * W x

/-- `e` reads each column and the seed only through a base constant that undoes its draw's factor: `κ' q * t = κ q`. -/
inductive Expr.Inv (κ κ' tv : ℕ → ℝ) (tro : ℝ) : Expr → Prop
  | g (j : ℕ) : Expr.Inv κ κ' tv tro (.g j)
  | col (q i : ℕ) : κ' q * tv i = κ q → Expr.Inv κ κ' tv tro (.mul (.c q) (.v i))
  | seed (q : ℕ) : κ' q * tro = κ q → Expr.Inv κ κ' tv tro (.mul (.c q) .seed)
  | act (k : Kernel) {e : Expr} : Expr.Inv κ κ' tv tro e → Expr.Inv κ κ' tv tro (.act k e)
  | vjp (k : Kernel) {d x : Expr} : Expr.Inv κ κ' tv tro d → Expr.Inv κ κ' tv tro x →
      Expr.Inv κ κ' tv tro (.vjp k d x)
  | add {a b : Expr} : Expr.Inv κ κ' tv tro a → Expr.Inv κ κ' tv tro b → Expr.Inv κ κ' tv tro (.add a b)
  | mul {a b : Expr} : Expr.Inv κ κ' tv tro a → Expr.Inv κ κ' tv tro b → Expr.Inv κ κ' tv tro (.mul a b)

/-- A gauge move: matrix, column `x` and readout row `r` have draw factors `t m`, `t (mats + x)`, `tro`; each base
    constant is scaled by their inverse, each learning rate by their square, and every compiled row is invariant. -/
structure Prog.Gauge (p : Prog) (μ : Model) (κ' η' t : ℕ → ℝ) (tro : ℝ) : Prop where
  inst : ∀ (k : ℕ) (i : Instr), p.instrs[k]? = some i →
    κ' i.scale * t i.mat = μ.κ i.scale ∧ η' i.scale = t i.mat ^ 2 * μ.η i.scale
  vec : ∀ (j k : ℕ) (g : Expr), p.vecGrad j = some (k, g) →
    κ' k * t (p.mats.length + j) = μ.κ k ∧ η' k = t (p.mats.length + j) ^ 2 * μ.η k
  ro : ∀ r < μ.dOut, t (p.mats.length + p.vecs.length + r) = tro
  scale : κ' p.scale * tro = μ.κ p.scale ∧ η' p.scale = tro ^ 2 * μ.η p.scale
  input : ∀ (k : ℕ) (i : Instr), p.instrs[k]? = some i → i.input.Inv μ.κ κ' (fun x => t (p.mats.length + x)) tro
  readout : p.readout.Inv μ.κ κ' (fun x => t (p.mats.length + x)) tro
  rows : ∀ r ∈ p.rows, r.expr.Inv μ.κ κ' (fun x => t (p.mats.length + x)) tro

section

variable {p : Prog} {μ : Model} {κ' η' t : ℕ → ℝ} {tro : ℝ} {n : ℕ}

local notation "μ'" => Model.rescale μ κ' η'

@[simp] theorem Model.rescale_κ (κ η : ℕ → ℝ) : (μ.rescale κ η).κ = κ := rfl

@[simp] theorem Model.rescale_η (κ η : ℕ → ℝ) : (μ.rescale κ η).η = η := rfl

@[simp] theorem Model.rescale_loss (κ η : ℕ → ℝ) : (μ.rescale κ η).loss = μ.loss := rfl

@[simp] theorem Model.rescale_dOut (κ η : ℕ → ℝ) : (μ.rescale κ η).dOut = μ.dOut := rfl

/-- A matrix's gauge move scales its step by `s`: -η n κ / n^(3/2) with `κ' s = κ` and `η' = s² η`. -/
theorem Model.stepAt_gauge {q : ℕ} {s : ℝ} (hκ : κ' q * s = μ.κ q) (hη : η' q = s ^ 2 * μ.η q) (n : ℕ) :
    (μ.rescale κ' η').stepAt n q = s * μ.stepAt n q := by
  have h : η' q * κ' q = s * (μ.η q * μ.κ q) := by
    rw [hη, ← hκ]
    ring
  simp only [Model.stepAt, Model.rescale_κ, Model.rescale_η]
  rw [show η' q * n * κ' q = s * (μ.η q * n * μ.κ q) by linear_combination n * h]
  ring

theorem linearT_blk_scale {M n : ℕ} (t : ℕ → ℝ) (W : Idx M n → ℝ) (w : Fin M) (f : ℝ) (y : Fin n → ℝ) (i : Fin n) :
    Ops.linearT f (blk (fun x : Idx M n => t x.1.val * W x) w) y i = t w.val * Ops.linearT f (blk W w) y i := by
  simp only [Ops.linearT_apply, blk, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem Prog.ev_act (k : Kernel) (e : Expr) (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev μ W (.act k e) i = k.fn (p.ev μ W e i) := rfl

theorem Prog.ev_vjp (k : Kernel) (d x : Expr) (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev μ W (.vjp k d x) i = k.vjp (p.ev μ W d i) (p.ev μ W x i) := rfl

theorem Prog.ev_mul (a b : Expr) (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev μ W (.mul a b) i = p.ev μ W a i * p.ev μ W b i := rfl

theorem Prog.ev_v (j : ℕ) (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev μ W (.v j) i = coord (p.exec μ W i) j := rfl

/-- An initial column of the rescaled model at the scaled draw is its matrix's factor times the original. -/
theorem Prog.exec_v_gauge (W : Idx (p.matrices μ) n → ℝ) {x : ℕ} (hx : x < p.vectors μ) (i : Fin n) :
    coord (p.exec μ' (scaleDraw t W) i) x = t (p.mats.length + x) * coord (p.exec μ W i) x := by
  have hs := p.stage_vec μ.dOut (a := x) hx
  have hm : p.mats.length + x < (p.tape μ.dOut).mats + 1 := by
    unfold Prog.vectors at hx
    simp only [Prog.tape]
    omega
  have h1 := (p.tape μ.dOut).row_vec μ W hs hm i
  have h2 := (p.tape μ.dOut).row_vec μ' (scaleDraw t W) hs hm i
  exact h2.trans ((linear_blk_scale t W ⟨_, hm⟩ _ _ _).trans (congrArg _ h1.symm))

/-- An invariant row map reads the same at the rescaled model and scaled draw, given its G-vars and seed do. -/
theorem Prog.ev_inv_expr (W : Idx (p.matrices μ) n → ℝ) {k : ℕ} {sd : Bool}
    (hg : ∀ j < k, ∀ i, p.ev μ' (scaleDraw t W) (.g j) i = p.ev μ W (.g j) i)
    (hs : sd = true → ∀ i, p.ev μ' (scaleDraw t W) .seed i = tro * p.ev μ W .seed i)
    (hv : ∀ x < p.vecs.length, ∀ i, coord (p.exec μ' (scaleDraw t W) i) x = t (p.mats.length + x) *
      coord (p.exec μ W i) x) {e : Expr} (hi : e.Inv μ.κ κ' (fun x => t (p.mats.length + x)) tro)
    (hb : e.Below k p.vecs.length sd) (i : Fin n) :
    p.ev μ' (scaleDraw t W) e i = p.ev μ W e i := by
  induction hi generalizing i with
  | g j => exact hg j hb i
  | col q j h =>
    rw [Prog.ev_mulc, Prog.ev_mulc, Prog.ev_v, Prog.ev_v, hv j hb.2 i, Model.rescale_κ, ← h]
    ring
  | seed q h =>
    rw [Prog.ev_mulc, Prog.ev_mulc, hs hb.2 i, Model.rescale_κ, ← h]
    ring
  | act k _ ih => rw [Prog.ev_act, Prog.ev_act, ih hb i]
  | vjp k _ _ ihd ihx => rw [Prog.ev_vjp, Prog.ev_vjp, ihd hb.1 i, ihx hb.2 i]
  | add _ _ iha ihb => rw [Prog.ev_add, Prog.ev_add, iha hb.1 i, ihb hb.2 i]
  | mul _ _ iha ihb => rw [Prog.ev_mul, Prog.ev_mul, iha hb.1 i, ihb hb.2 i]

theorem Prog.useOf_mat {m : ℕ} {tr : Bool} {i : Instr} (h : p.useOf m tr = some i) : i.mat = m := by
  exact (by simpa using List.find?_some h : i.mat = m ∧ i.tr = tr).1

theorem linear_gauge {M n : ℕ} (t : ℕ → ℝ) (W : Idx M n → ℝ) (w : Fin M) (a b c : ℝ) (y : Fin n → ℝ) (i : Fin n)
    (h : a * t w.val = b) :
    Ops.linear (a * c) (blk (scaleDraw t W) w) y i = Ops.linear (b * c) (blk W w) y i := by
  rw [show blk (scaleDraw t W) w = blk (fun x : Idx M n => t x.1.val * W x) w from rfl, linear_blk_scale]
  simp only [Ops.linear_apply]
  rw [← h]
  ring

theorem linearT_gauge {M n : ℕ} (t : ℕ → ℝ) (W : Idx M n → ℝ) (w : Fin M) (a b c : ℝ) (y : Fin n → ℝ) (i : Fin n)
    (h : a * t w.val = b) :
    Ops.linearT (a * c) (blk (scaleDraw t W) w) y i = Ops.linearT (b * c) (blk W w) y i := by
  rw [show blk (scaleDraw t W) w = blk (fun x : Idx M n => t x.1.val * W x) w from rfl, linearT_blk_scale]
  simp only [Ops.linearT_apply]
  rw [← h]
  ring

theorem Prog.vecs_lt_vectors {x : ℕ} (hx : x < p.vecs.length) : x < p.vectors μ := by
  unfold Prog.vectors
  omega

theorem Prog.ro_lt_vectors {r : ℕ} (hr : r < μ.dOut) : p.vecs.length + r < p.vectors μ := by
  unfold Prog.vectors
  omega

variable (hG : p.Good) (hg : p.Gauge μ κ' η' t tro) (W : Idx (p.matrices μ) n → ℝ)

include hG hg

/-- The readout's moments scale with its rows' factor `tro`, given the forward G-vars are invariant. -/
theorem Prog.y_gauge (hF : ∀ j < p.forward, ∀ i, p.ev μ' (scaleDraw t W) (.g j) i = p.ev μ W (.g j) i) {r : ℕ}
    (hr : r < μ.dOut) :
    coord (p.moments μ' (scaleDraw t W)) (p.yStage μ.dOut r) = tro * coord (p.moments μ W) (p.yStage μ.dOut r) := by
  have h1 := Prog.moment_y p μ' (scaleDraw t W) hG hr
  have h2 := Prog.moment_y p μ W hG hr
  have hrd : ∀ j, p.ev μ' (scaleDraw t W) p.readout j = p.ev μ W p.readout j := fun j =>
    Prog.ev_inv_expr W hF (fun h => by cases h) (fun _ hx i => Prog.exec_v_gauge W (Prog.vecs_lt_vectors hx) i)
      hg.readout hG.readout j
  have hrr : ∀ j, p.readRows μ' (scaleDraw t W) ⟨r, hr⟩ j = tro * p.readRows μ W ⟨r, hr⟩ j := fun j => by
    unfold Prog.readRows
    rw [Prog.exec_v_gauge W (Prog.ro_lt_vectors hr) j, ← add_assoc,
      hg.ro r hr]
  simp only [Model.rescale_dOut] at h1
  show coord (fun b : Fin ((p.denote μ').K + 1) => (p.denote μ').moment (p.denote μ').K b n (scaleDraw t W))
    (p.yStage μ.dOut r) = tro * coord (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).moment (p.denote μ).K b n W)
    (p.yStage μ.dOut r)
  have hs : ∑ j, p.readRows μ' (scaleDraw t W) ⟨r, hr⟩ j * p.ev μ' (scaleDraw t W) p.readout j =
      tro * ∑ j, p.readRows μ W ⟨r, hr⟩ j * p.ev μ W p.readout j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hrr j, hrd j]
    ring
  refine h1.trans ((congrArg (· / (n : ℝ)) hs).trans ?_)
  rw [h2]
  ring

/-- The seed scales with the readout rows' factor, given the forward G-vars are invariant. -/
theorem Prog.seed_gauge (hF : ∀ j < p.forward, ∀ i, p.ev μ' (scaleDraw t W) (.g j) i = p.ev μ W (.g j) i)
    (i : Fin n) : p.ev μ' (scaleDraw t W) .seed i = tro * p.ev μ W .seed i := by
  rw [show p.ev μ' (scaleDraw t W) .seed i = p.seedAt μ' (p.moments μ' (scaleDraw t W)) (p.exec μ' (scaleDraw t W) i)
      from p.rowMap_seed μ' _ _,
    show p.ev μ W .seed i = p.seedAt μ (p.moments μ W) (p.exec μ W i) from p.rowMap_seed μ _ _]
  unfold Prog.seedAt
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  have hy : (fun r' : Fin μ.dOut => κ' p.scale * coord (p.moments μ' (scaleDraw t W)) (p.yStage μ.dOut r')) =
      fun r' : Fin μ.dOut => μ.κ p.scale * coord (p.moments μ W) (p.yStage μ.dOut r') := by
    funext r'
    rw [Prog.y_gauge hG hg W hF r'.2, ← hg.scale.1]
    ring
  have hx : coord (p.exec μ' (scaleDraw t W) i) (p.vecs.length + r) =
      tro * coord (p.exec μ W i) (p.vecs.length + r) := by
    rw [Prog.exec_v_gauge W (Prog.ro_lt_vectors r.2) i, ← add_assoc, hg.ro r r.2]
  refine (congrArg₂ (· * ·) (congrArg (fun f => μ.loss f r) hy) hx).trans ?_
  ring

/-- Every G-var is invariant. -/
theorem Prog.g_gauge : ∀ j, j < p.instrs.length → ∀ i, p.ev μ' (scaleDraw t W) (.g j) i = p.ev μ W (.g j) i := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hlt i
    obtain ⟨m, sc, e, hk, hm, hb⟩ := hG.instr j hlt
    have hmM : m < p.matrices μ := lt_trans hm Prog.matrices_gt
    have h1 := (hg.inst j _ hk).1
    have hev : ∀ x, p.ev μ' (scaleDraw t W) e x = p.ev μ W e x := fun x =>
      Prog.ev_inv_expr W (fun j' hj' i' => ih j' hj' (lt_trans hj' hlt) i')
        (fun hs i' => Prog.seed_gauge hG hg W (fun j' hj' i'' =>
          ih j' (lt_of_lt_of_le hj' (of_decide_eq_true hs)) (lt_of_lt_of_le hj' (hG.fwd)) i'') i')
        (fun x hx i' => Prog.exec_v_gauge W (Prog.vecs_lt_vectors hx) i') (hg.input j _ hk) hb x
    rw [Prog.ev_g p μ' (scaleDraw t W) hG hk hmM hb i, Prog.ev_g p μ W hG hk hmM hb i]
    simp only [hev]
    by_cases hF : p.forward ≤ j
    · simp only [hF, ite_true]
      exact linearT_gauge t W ⟨m, hmM⟩ _ _ _ _ i h1
    · simp only [hF, ite_false]
      exact linear_gauge t W ⟨m, hmM⟩ _ _ _ _ i h1

/-- Every gauge-invariant row map reads the same at the rescaled model and scaled draw. -/
theorem Prog.ev_gauge {e : Expr} (hi : e.Inv μ.κ κ' (fun x => t (p.mats.length + x)) tro)
    (hb : e.Below p.instrs.length p.vecs.length true) (i : Fin n) :
    p.ev μ' (scaleDraw t W) e i = p.ev μ W e i :=
  Prog.ev_inv_expr W (Prog.g_gauge hG hg W)
    (fun _ => Prog.seed_gauge hG hg W fun j hj => Prog.g_gauge hG hg W j (lt_of_lt_of_le hj hG.fwd))
    (fun _ hx i' => Prog.exec_v_gauge W (Prog.vecs_lt_vectors hx) i') hi hb i

/-- The outputs scale with the readout rows' factor. -/
theorem Prog.out_gauge (r : Fin μ.dOut) : p.out μ' (scaleDraw t W) r = tro * p.out μ W r := by
  have hrd : ∀ j, p.ev μ' (scaleDraw t W) p.readout j = p.ev μ W p.readout j := fun j =>
    Prog.ev_inv_expr W (fun j' hj' i => Prog.g_gauge hG hg W j' (lt_of_lt_of_le hj' hG.fwd) i) (fun h => by cases h)
      (fun _ hx i => Prog.exec_v_gauge W (Prog.vecs_lt_vectors hx) i) hg.readout hG.readout j
  have hrr : ∀ j, p.readRows μ' (scaleDraw t W) r j = tro * p.readRows μ W r j := fun j => by
    unfold Prog.readRows
    rw [Prog.exec_v_gauge W (Prog.ro_lt_vectors r.2) j, ← add_assoc, hg.ro r r.2]
  have hs : ∑ j, p.readRows μ' (scaleDraw t W) r j * p.ev μ' (scaleDraw t W) p.readout j =
      tro * ∑ j, p.readRows μ W r j * p.ev μ W p.readout j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hrr j, hrd j]
    ring
  refine (congrArg (· / (n : ℝ)) hs).trans ?_
  show tro * (∑ j, p.readRows μ W r j * p.ev μ W p.readout j) / n = tro * p.out μ W r
  unfold Prog.out
  ring

/-- One gradient step scales entry `x` by its matrix's factor. -/
theorem Prog.delta_gauge (x : Idx (p.matrices μ) n) :
    p.delta μ' (scaleDraw t W) x = t x.1 * p.delta μ W x := by
  unfold Prog.delta
  by_cases h1 : x.1.val < p.mats.length
  · simp only [h1, dite_true]
    rcases hf : p.useOf x.1 false with _ | f <;> rcases hb : p.useOf x.1 true with _ | b <;> simp only [mul_zero]
    obtain ⟨kf, hkf⟩ := Prog.useOf_mem hf
    obtain ⟨kb, hkb⟩ := Prog.useOf_mem hb
    obtain ⟨hlf, hbf, -, -⟩ := p.input_below hG hkf
    obtain ⟨hlb, hbb, -, -⟩ := p.input_below hG hkb
    have hev : ∀ (i : Instr) (k : ℕ), p.instrs[k]? = some i → ∀ y, p.ev μ' (scaleDraw t W) i.input y =
        p.ev μ W i.input y := fun i k hk y => by
      obtain ⟨hl, hbi, -, -⟩ := p.input_below hG hk
      exact Prog.ev_gauge hG hg W (hg.input k i hk) (hbi.mono hl le_rfl fun _ => rfl) y
    have hs := Model.stepAt_gauge (hg.inst kf f hkf).1 (hg.inst kf f hkf).2 n
    rw [Prog.useOf_mat hf] at hs
    simp only [hev f kf hkf, hev b kb hkb, hs]
    ring
  · simp only [h1, dite_false]
    by_cases h2 : x.1.val < p.mats.length + p.vecs.length
    · simp only [h2, dite_true]
      rcases hv : p.vecGrad (x.1.val - p.mats.length) with _ | ⟨k, g⟩
      · simp
      · obtain ⟨r, hr, rfl⟩ := Prog.vecGrad_mem hv
        have hs := Model.stepAt_gauge (hg.vec _ k _ hv).1 (hg.vec _ k _ hv).2 n
        rw [show p.mats.length + (x.1.val - p.mats.length) = x.1.val by omega] at hs
        simp only
        rw [Prog.ev_gauge hG hg W (hg.rows r hr) (hG.rows r hr) x.2.1, hs]
        ring
    · simp only [h2, dite_false]
      by_cases h3 : x.1.val < p.mats.length + p.vecs.length + μ.dOut
      · have h3' : x.1.val < p.mats.length + p.vecs.length + (μ.rescale κ' η').dOut := h3
        rw [dite_eq_left h3', dite_eq_left h3]
        have hro := hg.ro (x.1.val - p.mats.length - p.vecs.length) (by omega)
        rw [show p.mats.length + p.vecs.length + (x.1.val - p.mats.length - p.vecs.length) = x.1.val by omega] at hro
        have hs := Model.stepAt_gauge (μ := μ) hg.scale.1 hg.scale.2 n
        have hl : (fun r : Fin μ.dOut => κ' p.scale * p.out μ' (scaleDraw t W) r) =
            fun r : Fin μ.dOut => μ.κ p.scale * p.out μ W r := by
          funext r
          rw [Prog.out_gauge hG hg W r, ← hg.scale.1]
          ring
        rw [Prog.ev_gauge hG hg W hg.readout (hG.readout.mono hG.fwd le_rfl fun h => by cases h) x.2.1]
        rw [hs, hro]
        show tro * μ.stepAt n p.scale * μ.loss (fun r : Fin μ.dOut => κ' p.scale * p.out μ' (scaleDraw t W) r) ⟨_, _⟩ *
          p.ev μ W p.readout x.2.1 = _
        rw [hl]
        ring
      · have h3' : ¬ x.1.val < p.mats.length + p.vecs.length + (μ.rescale κ' η').dOut := h3
        rw [dite_eq_right h3', dite_eq_right h3, mul_zero]

/-- **The abc-symmetry of SGD**, for any activation: a gauge move (`Prog.Gauge`) scales every iterate entrywise by `t m`. -/
theorem Prog.sgd_gauge (s : ℕ) : p.sgd μ' (scaleDraw t W) s = scaleDraw t (p.sgd μ W s) := by
  induction s with
  | zero => rfl
  | succ s ih =>
    funext x
    show p.sgd μ' (scaleDraw t W) s x + p.delta μ' (p.sgd μ' (scaleDraw t W) s) x =
      t x.1 * (p.sgd μ W s x + p.delta μ (p.sgd μ W s) x)
    refine (congrArg₂ (· + ·) (congrFun ih x)
      ((congrArg (fun θ => p.delta μ' θ x) ih).trans (Prog.delta_gauge hG hg (p.sgd μ W s) x))).trans ?_
    show t x.1 * p.sgd μ W s x + t x.1 * p.delta μ (p.sgd μ W s) x = _
    ring

/-- Every iterate's effective weight `κ q * W` is unchanged. -/
theorem Prog.sgd_eff (s : ℕ) {q m : ℕ} (h : κ' q * t m = μ.κ q) (x : Idx (p.matrices μ) n) (hx : x.1.val = m) :
    κ' q * p.sgd μ' (scaleDraw t W) s x = μ.κ q * p.sgd μ W s x := by
  rw [Prog.sgd_gauge hG hg W s]
  show κ' q * (t x.1 * _) = _
  rw [← h, hx]
  ring

/-- Every gauge-invariant row map reads the same at every iterate. -/
theorem Prog.sgd_ev (s : ℕ) {e : Expr} (hi : e.Inv μ.κ κ' (fun x => t (p.mats.length + x)) tro)
    (hb : e.Below p.instrs.length p.vecs.length true) (i : Fin n) :
    p.ev μ' (p.sgd μ' (scaleDraw t W) s) e i = p.ev μ (p.sgd μ W s) e i := by
  rw [Prog.sgd_gauge hG hg W s]
  exact Prog.ev_gauge hG hg (p.sgd μ W s) hi hb i

/-- Every compiled value, forward and gradient, is unchanged at every iterate. -/
theorem Prog.sgd_val (s : ℕ) (name : String) (bw : Bool) (i : Fin n) :
    p.val μ' (p.sgd μ' (scaleDraw t W) s) name bw i = p.val μ (p.sgd μ W s) name bw i := by
  unfold Prog.val
  rcases hf : p.rows.find? (fun r => r.tensor == name && r.backward == bw) with _ | r
  · simp only [hf]
  · simp only [hf]
    have hr := List.mem_of_find?_eq_some hf
    exact Prog.sgd_ev hG hg W s (hg.rows r hr) (hG.rows r hr) i

/-- The readout's loss argument is unchanged at every iterate. -/
theorem Prog.sgd_out (s : ℕ) (r : Fin μ.dOut) :
    κ' p.scale * p.out μ' (p.sgd μ' (scaleDraw t W) s) r = μ.κ p.scale * p.out μ (p.sgd μ W s) r := by
  have h := Prog.out_gauge hG hg (p.sgd μ W s) r
  refine ((congrArg (fun θ => κ' p.scale * p.out μ' θ r) (Prog.sgd_gauge hG hg W s)).trans
    (congrArg (κ' p.scale * ·) h)).trans ?_
  rw [← hg.scale.1]
  ring

end

end TensorEngine.Core.Netsor
