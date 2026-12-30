/- The abc-symmetry of plain SGD (`Prog.sgd`, the trainCheck premise: no momentum or decay; exact at finite `n`, no
   probability). Scaling matrix `m`'s draw by `τ m`, its base constant by `1 / τ m` and its learning-rate constant by
   `τ m ^ 2` leaves every iterate's effective weight, compiled value and row unchanged. This is the engine's move between
   the gauge-invariant (sigma, mu) exponents and the stored init / multiplier / lr (`parameterization.py`'s gauges;
   `calculus.py`'s SGD lr = mu - g - 2 alpha), along the gauge (lineality) directions, with `τ` allowed to depend on `n`
   (`τ = n ^ θ`). `compile_gauge` derives the gauge from `compile`; the result is the compensated counterpart of
   `limitOps_gauge`, which scales draws alone. It covers every catalogue map: the proof never reads `Kernel.fn`. -/
import TensorEngine.Proofs.Core.NetsorLimit
import TensorEngine.Proofs.Core.NetsorShape
import TensorEngine.Proofs.Core.NetsorTrain

open TensorEngine.Programs TensorEngine.Programs.GenX.ParamControlled TensorEngine.Core.Cert

noncomputable section

namespace TensorEngine.Core.Netsor

/-- `e` reads each column and the seed only through a base constant that undoes its draw's factor: `κ' q * t = κ q`. -/
inductive Expr.Inv (κ κ' tv : ℕ → ℝ) (tro : ℝ) : Expr → Prop
  | g (j : ℕ) : Expr.Inv κ κ' tv tro (.g j)
  | c (q : ℕ) : κ' q = κ q → Expr.Inv κ κ' tv tro (.c q)
  | col (q i : ℕ) : κ' q * tv i = κ q → Expr.Inv κ κ' tv tro (.mul (.c q) (.v i))
  | seed (q : ℕ) : κ' q * tro = κ q → Expr.Inv κ κ' tv tro (.mul (.c q) .seed)
  | act (k : Kernel) {e : Expr} : Expr.Inv κ κ' tv tro e → Expr.Inv κ κ' tv tro (.act k e)
  | vjp (k : Kernel) {d x : Expr} : Expr.Inv κ κ' tv tro d → Expr.Inv κ κ' tv tro x →
      Expr.Inv κ κ' tv tro (.vjp k d x)
  | add {a b : Expr} : Expr.Inv κ κ' tv tro a → Expr.Inv κ κ' tv tro b → Expr.Inv κ κ' tv tro (.add a b)
  | mul {a b : Expr} : Expr.Inv κ κ' tv tro a → Expr.Inv κ κ' tv tro b → Expr.Inv κ κ' tv tro (.mul a b)

/-- A gauge move: matrix, column `x`, readout row `r` and readout-bias block `m` have draw factors `t m`,
    `t (mats + x)`, `tro`, `t m`; each base constant is scaled by their inverse, each learning rate by their square, and
    every compiled row is invariant. -/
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
  bias : ∀ q, p.rbias = some q → ∀ r < μ.dOut, κ' (p.params.idxOf q) * t (p.biasBlk μ r) = μ.κ (p.params.idxOf q) ∧
    η' (p.params.idxOf q) = t (p.biasBlk μ r) ^ 2 * μ.η (p.params.idxOf q)

/-- The draw factor of matrix `m`, column `m - mats`, the `d` readout rows (and moment block) or the readout bias's
    blocks, from one factor per base constant. -/
def Prog.factor (p : Prog) (d : ℕ) (τ : ℕ → ℝ) (m : ℕ) : ℝ :=
  match p.mats[m]? with
  | some q => τ (p.params.idxOf q)
  | none =>
    match p.vecs[m - p.mats.length]? with
    | some q => τ (p.params.idxOf q)
    | none => match p.rbias with
      | some q => if p.mats.length + p.vecs.length + d < m then τ (p.params.idxOf q) else τ p.scale
      | none => τ p.scale

variable {d : ℕ}

theorem Prog.factor_mat {p : Prog} {τ : ℕ → ℝ} {m : ℕ} {q : String} (h : p.mats[m]? = some q) :
    p.factor d τ m = τ (p.params.idxOf q) := by
  simp [Prog.factor, h]

theorem Prog.factor_vec {p : Prog} {τ : ℕ → ℝ} {i : ℕ} {q : String} (h : p.vecs[i]? = some q) :
    p.factor d τ (p.mats.length + i) = τ (p.params.idxOf q) := by
  simp [Prog.factor, h]

theorem Prog.factor_tail {p : Prog} {τ : ℕ → ℝ} {m : ℕ} (hm : p.mats.length + p.vecs.length ≤ m) :
    p.factor d τ m = match p.rbias with
      | some q => if p.mats.length + p.vecs.length + d < m then τ (p.params.idxOf q) else τ p.scale
      | none => τ p.scale := by
  have h : p.vecs.length ≤ m - p.mats.length := by omega
  simp [Prog.factor, List.getElem?_eq_none (show p.mats.length ≤ m by omega), List.getElem?_eq_none h]

theorem Prog.factor_ro {p : Prog} {τ : ℕ → ℝ} {r : ℕ} (hr : r < d) :
    p.factor d τ (p.mats.length + p.vecs.length + r) = τ p.scale := by
  rw [Prog.factor_tail (by omega)]
  split
  · exact if_neg (by omega)
  · rfl

theorem Prog.factor_bias {p : Prog} {τ : ℕ → ℝ} {m : ℕ} {q : String} (hq : p.rbias = some q)
    (hm : p.mats.length + p.vecs.length + d < m) : p.factor d τ m = τ (p.params.idxOf q) := by
  rw [Prog.factor_tail (by omega), hq]
  exact if_pos hm

theorem Prog.vecGrad_idx {p : Prog} {j k : ℕ} {g : Expr} (h : p.vecGrad j = some (k, g)) :
    ∃ q, p.vecs[j]? = some q ∧ k = p.params.idxOf q := by
  simp only [Prog.vecGrad, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
  obtain ⟨q, hq, t, -, r, -, h⟩ := h
  exact ⟨q, hq, (Prod.mk.inj (Option.some.inj h)).1.symm⟩

theorem Shape.inv {p : Prog} {μ : Model} {κ' : ℕ → ℝ} (τ : ℕ → ℝ) (hκ : ∀ q, κ' q * τ q = μ.κ q)
    (hfix : ∀ q, p.drawless q = true → τ q = 1) {sd : Bool}
    {e : Expr} (h : Shape p.params p.vecs p.scale p.drawless sd e) :
    e.Inv μ.κ κ' (fun x => p.factor d τ (p.mats.length + x)) (τ p.scale) := by
  induction h with
  | g sd j => exact .g j
  | c sd q hq => exact .c q (by simpa [hfix q hq] using hκ q)
  | col sd q i n h1 _ h3 => exact .col q i (by rw [Prog.factor_vec h1, h3]; exact hκ _)
  | seed => exact .seed _ (hκ _)
  | act sd k _ ih => exact .act k ih
  | vjp sd k _ _ ihd ihx => exact .vjp k ihd ihx
  | add sd _ _ iha ihb => exact .add iha ihb
  | mul sd _ _ iha ihb => exact .mul iha ihb

/-- Every plain compiled program (no norm) has the gauge of any per-constant factors `τ`, with `κ' q τ q = κ q` and
    `η' q = τ q ^ 2 η q`, one on its drawless constants (a free factor's own, `Prog.drawless`). -/
theorem compile_gauge {c : Cert} {p : Prog} (hc : compile c = .ok p) (hpl : p.plain = true) {μ : Model} {κ' η' : ℕ → ℝ} (τ : ℕ → ℝ)
    (hκ : ∀ q, κ' q * τ q = μ.κ q) (hη : ∀ q, η' q = τ q ^ 2 * μ.η q)
    (hfix : ∀ q, p.drawless q = true → τ q = 1) :
    p.Gauge μ κ' η' (p.factor μ.dOut τ) (τ p.scale) where
  inst k i hk := by
    obtain ⟨⟨q, hq, -, hs⟩, -⟩ := (compile_shaped hc hpl).instrs k i hk
    rw [Prog.factor_mat hq, hs]
    exact ⟨hκ _, hη _⟩
  vec j k g hv := by
    obtain ⟨q, hq, rfl⟩ := Prog.vecGrad_idx hv
    rw [Prog.factor_vec hq]
    exact ⟨hκ _, hη _⟩
  ro _ hr := Prog.factor_ro hr
  scale := ⟨hκ _, hη _⟩
  input k i hk := ((compile_shaped hc hpl).instrs k i hk).2.inv τ hκ hfix
  readout := (compile_shaped hc hpl).readout.inv τ hκ hfix
  rows r hr := ((compile_shaped hc hpl).rows r hr).inv τ hκ hfix
  bias _ hq r _ := by
    rw [Prog.factor_bias hq (show p.mats.length + p.vecs.length + μ.dOut < p.biasBlk μ r by
      unfold Prog.biasBlk
      omega)]
    exact ⟨hκ _, hη _⟩


section

variable {p : Prog} {z : ℕ → Bool} {μ : Model} {κ' η' t : ℕ → ℝ} {tro : ℝ} {n : ℕ}

local notation "μ'" => Model.rescale μ κ' η'

@[simp] theorem Model.rescale_κ (κ η : ℕ → ℝ) : (μ.rescale κ η).κ = κ := rfl

@[simp] theorem Model.rescale_η (κ η : ℕ → ℝ) : (μ.rescale κ η).η = η := rfl

@[simp] theorem Model.rescale_dOut (κ η : ℕ → ℝ) : (μ.rescale κ η).dOut = μ.dOut := rfl

/-- A matrix's gauge move scales its step by `s`. -/
theorem Model.stepAt_gauge {q : ℕ} {s : ℝ} (hκ : κ' q * s = μ.κ q) (hη : η' q = s ^ 2 * μ.η q) (n : ℕ) :
    (μ.rescale κ' η').stepAt n q = s * μ.stepAt n q := by
  have h : η' q * κ' q = s * (μ.η q * μ.κ q) := by
    rw [hη, ← hκ]
    ring
  simp only [Model.stepAt, Model.rescale_κ, Model.rescale_η]
  rw [show η' q * n * κ' q = s * (μ.η q * n * μ.κ q) by linear_combination n * h]
  ring

/-- An invariant row map reads the same at the rescaled model and scaled draw, given its G-vars and seed do. -/
theorem Prog.ev_inv_expr (W : Idx (p.matrices μ) n → ℝ) {k : ℕ} {sd : Bool}
    (hg : ∀ j < k, ∀ i, p.ev z μ' (scaleDraw t W) (.g j) i = p.ev z μ W (.g j) i)
    (hs : sd = true → ∀ i, p.ev z μ' (scaleDraw t W) .seed i = tro * p.ev z μ W .seed i)
    (hv : ∀ x < p.vecs.length, ∀ i, coord (p.exec z μ' (scaleDraw t W) i) x = t (p.mats.length + x) *
      coord (p.exec z μ W i) x) {e : Expr} (hi : e.Inv μ.κ κ' (fun x => t (p.mats.length + x)) tro)
    (hb : e.Below k p.vecs.length sd) (i : Fin n) :
    p.ev z μ' (scaleDraw t W) e i = p.ev z μ W e i := by
  induction hi generalizing i with
  | g j => exact hg j hb i
  | c q h => exact h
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
  exact (by simpa using List.find?_some h : (i.mom = false ∧ i.mat = m) ∧ i.tr = tr).1.2

/-- The G-var's matrix product at a scaled draw, with the base constant undoing the factor. -/
theorem linear_ite_gauge {M n : ℕ} (P : Prop) [Decidable P] (t : ℕ → ℝ) (W : Idx M n → ℝ) (w : Fin M)
    (a b c : ℝ) (y : Fin n → ℝ) (i : Fin n) (h : a * t w.val = b) :
    (if P then Ops.linearT (a * c) (blk (scaleDraw t W) w) y i else Ops.linear (a * c) (blk (scaleDraw t W) w) y i) =
      if P then Ops.linearT (b * c) (blk W w) y i else Ops.linear (b * c) (blk W w) y i := by
  split_ifs
  · rw [linearT_blk_scale]
    simp only [Ops.linearT_apply]
    rw [← h]
    ring
  · rw [linear_blk_scale]
    simp only [Ops.linear_apply]
    rw [← h]
    ring

variable (hG : p.Good) (hg : p.Gauge μ κ' η' t tro) (W : Idx (p.matrices μ) n → ℝ)

include hG hg

/-- The readout map reads the same, given the forward G-vars do. -/
theorem Prog.readout_gauge (hF : ∀ j < p.forward, ∀ i, p.ev z μ' (scaleDraw t W) (.g j) i = p.ev z μ W (.g j) i)
    (j : Fin n) : p.ev z μ' (scaleDraw t W) p.readout j = p.ev z μ W p.readout j :=
  Prog.ev_inv_expr W hF (fun h => by cases h) (fun _ hx i => Prog.exec_v_scale κ' η' t W (Prog.vecs_lt_vectors hx) i)
    hg.readout hG.readout j

omit hG in
/-- Readout row `r` scales with the factor `tro`. -/
theorem Prog.readRows_gauge (r : Fin μ.dOut) (j : Fin n) :
    p.readRows z μ' (scaleDraw t W) r j = tro * p.readRows z μ W r j := by
  unfold Prog.readRows
  rw [Prog.exec_v_scale κ' η' t W (Prog.ro_lt_vectors r.2) j, ← add_assoc, hg.ro r r.2]

/-- The weighted outputs are unchanged, given the forward G-vars are invariant. -/
theorem Prog.out_gauge (hF : ∀ j < p.forward, ∀ i, p.ev z μ' (scaleDraw t W) (.g j) i = p.ev z μ W (.g j) i)
    (r : Fin μ.dOut) : κ' p.scale * p.out z μ' (scaleDraw t W) r = μ.κ p.scale * p.out z μ W r := by
  have hs : ∑ j, p.readRows z μ' (scaleDraw t W) r j * p.ev z μ' (scaleDraw t W) p.readout j =
      tro * ∑ j, p.readRows z μ W r j * p.ev z μ W p.readout j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Prog.readRows_gauge hg W r j, Prog.readout_gauge hG hg W hF j]
    ring
  have h : p.out z μ' (scaleDraw t W) r = tro * p.out z μ W r := by
    refine (congrArg (· / (n : ℝ)) hs).trans ?_
    show tro * (∑ j, p.readRows z μ W r j * p.ev z μ W p.readout j) / n = tro * p.out z μ W r
    unfold Prog.out
    ring
  rw [h, ← hg.scale.1]
  ring

/-- The seed scales with the readout rows' factor, given the forward G-vars are invariant. -/
theorem Prog.seed_gauge (hF : ∀ j < p.forward, ∀ i, p.ev z μ' (scaleDraw t W) (.g j) i = p.ev z μ W (.g j) i)
    (i : Fin n) : p.ev z μ' (scaleDraw t W) .seed i = tro * p.ev z μ W .seed i := by
  rw [Prog.ev_seed hG, Prog.ev_seed hG, Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  have hl : (fun r' : Fin μ.dOut => κ' p.scale * p.out z μ' (scaleDraw t W) r') =
      fun r' : Fin μ.dOut => μ.κ p.scale * p.out z μ W r' := funext fun r' => Prog.out_gauge hG hg W hF r'
  refine (congrArg₂ (· * ·) (congrArg (fun f => μ.loss f r) hl) (Prog.readRows_gauge hg W r i)).trans ?_
  ring

/-- Every G-var is invariant. -/
theorem Prog.g_gauge : ∀ j, j < p.instrs.length → ∀ i, p.ev z μ' (scaleDraw t W) (.g j) i = p.ev z μ W (.g j) i := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hlt i
    obtain ⟨m, sc, e, hk, hm, hb⟩ := hG.instr j hlt
    have hmM : m < p.matrices μ := lt_trans hm Prog.matrices_gt
    have h1 := (hg.inst j _ hk).1
    have hev : ∀ x, p.ev z μ' (scaleDraw t W) e x = p.ev z μ W e x := fun x =>
      Prog.ev_inv_expr W (fun j' hj' i' => ih j' hj' (lt_trans hj' hlt) i')
        (fun hs i' => Prog.seed_gauge hG hg W (fun j' hj' i'' =>
          ih j' (lt_of_lt_of_le hj' (of_decide_eq_true hs)) (lt_of_lt_of_le hj' (hG.fwd)) i'') i')
        (fun x hx i' => Prog.exec_v_scale κ' η' t W (Prog.vecs_lt_vectors hx) i') (hg.input j _ hk) hb x
    rw [Prog.ev_g (z := z) p μ' (scaleDraw t W) hG.wf hk hmM hb i, Prog.ev_g (z := z) p μ W hG.wf hk hmM hb i]
    simp only [hev]
    exact linear_ite_gauge _ t W ⟨m, hmM⟩ _ _ _ _ i h1

/-- The forward G-vars are invariant. -/
theorem Prog.fwd_gauge : ∀ j < p.forward, ∀ i, p.ev z μ' (scaleDraw t W) (.g j) i = p.ev z μ W (.g j) i :=
  fun j hj i => Prog.g_gauge hG hg W j (lt_of_lt_of_le hj hG.fwd) i

/-- Every gauge-invariant row map reads the same at the rescaled model and scaled draw. -/
theorem Prog.ev_gauge {e : Expr} (hi : e.Inv μ.κ κ' (fun x => t (p.mats.length + x)) tro)
    (hb : e.Below p.instrs.length p.vecs.length true) (i : Fin n) :
    p.ev z μ' (scaleDraw t W) e i = p.ev z μ W e i :=
  Prog.ev_inv_expr W (Prog.g_gauge hG hg W) (fun _ => Prog.seed_gauge hG hg W (Prog.fwd_gauge hG hg W))
    (fun _ hx i' => Prog.exec_v_scale κ' η' t W (Prog.vecs_lt_vectors hx) i') hi hb i

omit hG in
/-- The readout bias is invariant. -/
theorem Prog.biasAt_gauge (r : Fin μ.dOut) : p.biasAt μ' (scaleDraw t W) r = p.biasAt μ W r := by
  unfold Prog.biasAt
  rcases hq : p.rbias with _ | q
  · rfl
  dsimp only
  by_cases h : p.biasBlk μ r < p.matrices μ
  · have h' : p.biasBlk μ' r < p.matrices μ' := h
    rw [dif_pos h', dif_pos h]
    have hb := (hg.bias q hq r r.2).1
    simp only [scaleDraw, ← Finset.mul_sum, Model.rescale_κ]
    rw [← mul_assoc]
    exact congrArg (fun a => a * (∑ i, ∑ j, W (⟨p.biasBlk μ r, h⟩, i, j)) / (n * n)) hb
  · have h' : ¬p.biasBlk μ' r < p.matrices μ' := h
    rw [dif_neg h', dif_neg h]

omit hG hg in
/-- A quantity read at a model reads the same at that model with an equal loss. -/
theorem Prog.model_congr {M : Model} {L : (Fin M.dOut → ℝ) → Fin M.dOut → ℝ} (h : M.loss = L) {α : ℕ → Sort _}
    (F : ∀ M : Model, (Idx (p.matrices M) n → ℝ) → α M.dOut) (θ : Idx (p.matrices M) n → ℝ) :
    F M θ = F { M with loss := L } θ := by
  subst h
  rfl

omit hG in
/-- The network's model at the scaled draw is the rescaled network's model at the draw. -/
theorem Prog.model_gauge : (p.model μ' (scaleDraw t W)).loss = (p.model μ W).loss :=
  funext fun (o : Fin μ.dOut → ℝ) => congrArg (fun b => μ.loss (o + b)) (funext (Prog.biasAt_gauge hg W))

omit hG in
theorem Prog.Gauge.model (θ : Idx (p.matrices μ) n → ℝ) : p.Gauge (p.model μ θ) κ' η' t tro :=
  ⟨hg.inst, hg.vec, hg.ro, hg.scale, hg.input, hg.readout, hg.rows, hg.bias⟩

/-- Every gauge-invariant row map of the network reads the same at the rescaled model and scaled draw. -/
theorem Prog.net_gauge {e : Expr} (hi : e.Inv μ.κ κ' (fun x => t (p.mats.length + x)) tro)
    (hb : e.Below p.instrs.length p.vecs.length true) (i : Fin n) :
    p.net z μ' (scaleDraw t W) e i = p.net z μ W e i :=
  (Prog.model_congr (α := fun _ => ℝ) (Prog.model_gauge hg W) (fun M θ => p.ev z M θ e i) (scaleDraw t W)).trans
    (Prog.ev_gauge (μ := p.model μ W) hG (hg.model W) W hi hb i)

/-- The loss's input is invariant. -/
theorem Prog.logitAt_gauge (r : Fin μ.dOut) : p.logitAt z μ' (scaleDraw t W) r = p.logitAt z μ W r := by
  unfold Prog.logitAt
  rw [Prog.biasAt_gauge hg W r]
  congr 1
  refine (congrArg (κ' p.scale * ·) (congrFun (Prog.model_congr (α := fun d => Fin d → ℝ) (Prog.model_gauge hg W)
    (fun M θ r => p.out z M θ r) (scaleDraw t W)) r)).trans ?_
  exact Prog.out_gauge (μ := p.model μ W) hG (hg.model W) W (Prog.fwd_gauge (μ := p.model μ W) hG (hg.model W) W) r

/-- One gradient step scales entry `x` by its matrix's factor. -/
theorem Prog.delta_gauge (x : Idx (p.matrices μ) n) :
    p.delta z μ' (scaleDraw t W) x = t x.1 * p.delta z μ W x := by
  unfold Prog.delta
  by_cases h1 : x.1.val < p.mats.length
  · simp only [h1, dite_true]
    rcases hf : p.useOf x.1 false with _ | f <;> rcases hb : p.useOf x.1 true with _ | b <;> simp only [mul_zero]
    obtain ⟨kf, hkf⟩ := Prog.useOf_mem hf
    obtain ⟨kb, hkb⟩ := Prog.useOf_mem hb
    have hev : ∀ (i : Instr) (k : ℕ), p.instrs[k]? = some i → ∀ y, p.net z μ' (scaleDraw t W) i.input y =
        p.net z μ W i.input y := fun i k hk y => by
      obtain ⟨hl, hbi, -, -⟩ := p.input_below hG hk
      exact Prog.net_gauge hG hg W (hg.input k i hk) (hbi.mono hl le_rfl fun _ => rfl) y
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
        rw [Prog.net_gauge hG hg W (hg.rows r hr) (hG.rows r hr) x.2.1, hs]
        ring
    · simp only [h2, dite_false]
      have hl : p.logitAt z μ' (scaleDraw t W) = p.logitAt z μ W := funext (Prog.logitAt_gauge hG hg W)
      by_cases h3 : x.1.val < p.mats.length + p.vecs.length + μ.dOut
      · have h3' : x.1.val < p.mats.length + p.vecs.length + (μ.rescale κ' η').dOut := h3
        rw [dite_eq_left h3', dite_eq_left h3]
        have hro := hg.ro (x.1.val - p.mats.length - p.vecs.length) (by omega)
        rw [show p.mats.length + p.vecs.length + (x.1.val - p.mats.length - p.vecs.length) = x.1.val by omega] at hro
        have hs := Model.stepAt_gauge (μ := μ) hg.scale.1 hg.scale.2 n
        rw [Prog.net_gauge hG hg W hg.readout (hG.readout.mono hG.fwd le_rfl fun h => by cases h) x.2.1, hs, hro, hl]
        dsimp only [Model.rescale]
        ring
      · have h3' : ¬ x.1.val < p.mats.length + p.vecs.length + (μ.rescale κ' η').dOut := h3
        rw [dite_eq_right h3', dite_eq_right h3]
        by_cases h4 : p.mats.length + p.vecs.length + μ.dOut < x.1.val
        · have h4' : p.mats.length + p.vecs.length + (μ.rescale κ' η').dOut < x.1.val := h4
          rw [dite_eq_left h4', dite_eq_left h4]
          rcases hq : p.rbias with _ | q
          · simp
          dsimp only
          rw [hl]
          have hx := x.1.2
          simp only [Prog.matrices, Prog.biasRows, hq, Option.isSome_some, ite_true] at hx
          obtain ⟨hκ, hη⟩ := hg.bias q hq (x.1.val - (p.mats.length + p.vecs.length + μ.dOut) - 1) (by omega)
          rw [show p.biasBlk μ (x.1.val - (p.mats.length + p.vecs.length + μ.dOut) - 1) = x.1.val by
            unfold Prog.biasBlk
            omega] at hκ hη
          dsimp only [Model.rescale]
          rw [hη, ← hκ]
          ring
        · have h4' : ¬ p.mats.length + p.vecs.length + (μ.rescale κ' η').dOut < x.1.val := h4
          rw [dite_eq_right h4', dite_eq_right h4, mul_zero]

/-- Every iterate is the original scaled entrywise by its matrix's factor. -/
theorem Prog.iterate_gauge (s : ℕ) : p.sgd z μ' (scaleDraw t W) s = scaleDraw t (p.sgd z μ W s) := by
  induction s with
  | zero => rfl
  | succ s ih =>
    funext x
    show p.sgd z μ' (scaleDraw t W) s x + p.delta z μ' (p.sgd z μ' (scaleDraw t W) s) x =
      t x.1 * (p.sgd z μ W s x + p.delta z μ (p.sgd z μ W s) x)
    refine (congrArg₂ (· + ·) (congrFun ih x)
      ((congrArg (fun θ => p.delta z μ' θ x) ih).trans (Prog.delta_gauge hG hg (p.sgd z μ W s) x))).trans ?_
    show t x.1 * p.sgd z μ W s x + t x.1 * p.delta z μ (p.sgd z μ W s) x = _
    ring

end

section

variable {c : Cert} {p : Prog} {z : ℕ → Bool} {μ : Model} {κ' η' : ℕ → ℝ} (hc : compile c = .ok p) (hpl : p.plain = true) (τ : ℕ → ℝ)
  (hκ : ∀ q, κ' q * τ q = μ.κ q) (hη : ∀ q, η' q = τ q ^ 2 * μ.η q) (hfix : ∀ q, p.drawless q = true → τ q = 1)
  {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)

include hc hpl hκ hη hfix

/-- **The abc-symmetry of SGD**: scaling each matrix's draw by its constant's factor `τ q`, base constants by `1 / τ q` and
    learning rates by `τ q ^ 2` scales every iterate entrywise by the same factors. -/
theorem Prog.sgd_gauge (s : ℕ) :
    p.sgd z (μ.rescale κ' η') (scaleDraw (p.factor μ.dOut τ) W) s = scaleDraw (p.factor μ.dOut τ) (p.sgd z μ W s) :=
  Prog.iterate_gauge (compile_good hc hpl) (compile_gauge hc hpl τ hκ hη hfix) W s

/-- Every plain compiled program's (no norm) rows read at the base model, forward and gradient, are unchanged at every
    iterate (the network's, `Prog.model`, where the readout bias is zero, as at `s = 0`). -/
theorem Prog.sgd_val (s : ℕ) (name : String) (bw : Bool) (i : Fin n) :
    p.val z (μ.rescale κ' η') (p.sgd z (μ.rescale κ' η') (scaleDraw (p.factor μ.dOut τ) W) s) name bw i =
      p.val z μ (p.sgd z μ W s) name bw i := by
  have hG := compile_good hc hpl
  have hg := compile_gauge hc hpl τ hκ hη hfix
  unfold Prog.val
  rcases hf : p.rows.find? (fun r => r.tensor == name && r.backward == bw) with _ | r
  · simp only [hf]
  · simp only [hf]
    have hr := List.mem_of_find?_eq_some hf
    rw [Prog.sgd_gauge hc hpl τ hκ hη hfix W s]
    exact Prog.ev_gauge hG hg (p.sgd z μ W s) (hg.rows r hr) (hG.rows r hr) i

/-- Every plain compiled program's (no norm) readout loss argument is unchanged at every iterate. -/
theorem Prog.sgd_out (s : ℕ) (r : Fin μ.dOut) :
    κ' p.scale * p.out z (μ.rescale κ' η') (p.sgd z (μ.rescale κ' η') (scaleDraw (p.factor μ.dOut τ) W) s) r =
      μ.κ p.scale * p.out z μ (p.sgd z μ W s) r := by
  rw [Prog.sgd_gauge hc hpl τ hκ hη hfix W s]
  have hG := compile_good hc hpl
  have hg := compile_gauge hc hpl τ hκ hη hfix
  exact Prog.out_gauge hG hg _ (Prog.fwd_gauge hG hg _) r

end

end TensorEngine.Core.Netsor
