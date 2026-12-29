/- The master theorem at an op's init forward row (`Core/NetsorLimit.lean`'s `limitOps`): a compiled program's forward
   G-var has a limit mean square that is positive (`limitOps_sound`, about the compiled value of the op's output, whose
   op equations are `compile_sound`'s), so the certificate checker may read it through the limit law, with Gaussian
   initial draws, in place of the forward independence premises. At every LP point the matrix is independent of its actual
   input (`limitOps_gauge`), even when that input does not scale homogeneously. -/
import TensorEngine.Proofs.Programs.UsedOnce
import TensorEngine.Proofs.Core.NetsorPivots
import TensorEngine.Core.NetsorLimit

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate TensorEngine.Core.Cert

/-- `μ` with base constants `κ` and learning-rate constants `η`. -/
def Model.rescale (μ : Model) (κ η : ℕ → ℝ) : Model := { μ with κ := κ, η := η }

/-- The draw with matrix `m` scaled entrywise by `t m`. -/
def scaleDraw {M n : ℕ} (t : ℕ → ℝ) (W : Idx M n → ℝ) : Idx M n → ℝ := fun x => t x.1 * W x

theorem Prog.fixed_eval (p : Prog) (μ ν : Model) (d : ℕ) {x : Expr} {stable : ℕ → Bool}
    (hx : x.fixed stable = true) (u m u' m' : ℕ → ℝ) (r : ℕ)
    (hm : ∀ i, stable i = true → m' (p.gStage d i) = m (p.gStage d i)) :
    (p.lower d x).eval ν u' m' r = (p.lower d x).eval μ u m r := by
  induction x with
  | lit => rfl
  | mom j => exact hm j hx
  | map k x ih | act k x ih => simp only [Prog.lower, Term.eval, ih hx]
  | mul x y ix iy | add x y ix iy =>
    simp only [Expr.fixed, Bool.and_eq_true] at hx
    simp only [Prog.lower, Term.eval, ix hx.1, iy hx.2]
  | _ => simp [Expr.fixed] at hx

/-- The factor a homogeneous map picks up when its G-vars scale by `tg` and its columns by `tv`: its atom's. -/
def Expr.fac (tg tv : ℕ → ℝ) : Expr → ℝ
  | .g j => tg j
  | .v i => tv i
  | .mul x y => x.fac tg tv * y.fac tg tv
  | .act _ e => e.fac tg tv
  | _ => 1

theorem Expr.fac_fixed (a b : ℕ → ℝ) {x : Expr} {steady : ℕ → Bool} (h : x.fixed steady = true) :
    x.fac a b = 1 := by
  induction x with
  | act _ _ ih => exact ih h
  | mul l r il ir =>
    simp only [Expr.fixed, Bool.and_eq_true] at h
    simp only [Expr.fac, il h.1, ir h.2, one_mul]
  | _ => first | rfl | simp [Expr.fixed] at h

theorem Expr.fac_nonneg {tg tv : ℕ → ℝ} (hg : ∀ j, 0 ≤ tg j) (hv : ∀ i, 0 ≤ tv i) (e : Expr) : 0 ≤ e.fac tg tv := by
  induction e with
  | g j => exact hg j
  | act k e ih => exact ih
  | v i => exact hv i
  | mul a b ia ib => exact mul_nonneg ia ib
  | _ => exact zero_le_one

/-- A homogeneous map's term scales with its atom's factor, for G-var and column rows scaled by `tg` and `tv`. -/
theorem Prog.lower_gain (p : Prog) (μ : Model) {b : ℕ} {tg tv : ℕ → ℝ} (hg : ∀ j, 0 ≤ tg j) (hv : ∀ i, 0 ≤ tv i)
    {u u' m m' : ℕ → ℝ} {ok : ℕ → Bool}
    (hu : ∀ j < b, ok j = true → u' (p.gStage μ.dOut j) = tg j * u (p.gStage μ.dOut j))
    (hvec : ∀ i < p.vecs.length, u' i = tv i * u i)
    (hm : ∀ i, p.atInit.steady i = true → m' (p.gStage μ.dOut i) = m (p.gStage μ.dOut i))
    {r : ℕ} (e : Expr) (h : e.homog b p.atInit.steady = true)
    (hp : e.path ok = true) (hb : e.Below b p.vecs.length false) :
    (p.lower μ.dOut e).eval μ u' m' r = e.fac tg tv * (p.lower μ.dOut e).eval μ u m r := by
  induction e with
  | g j =>
    have hj : j < b := by simpa [Expr.homog] using h
    simp only [Prog.lower, Term.eval, Expr.fac, hu j hj (by simpa [Expr.path, Expr.pathStep, Expr.fold] using hp)]
  | v i => exact hvec _ hb
  | c q | lit q => simp [Expr.fac, Prog.lower, Term.eval]
  | seed | vjp _ _ _ _ _ => simp [Expr.homog] at h
  | map _ _ _ | mom _ | add _ _ _ _ =>
    simp only [Expr.fac, one_mul]
    exact p.fixed_eval μ μ μ.dOut (stable := p.atInit.steady) h u m u' m' r hm
  | mul x y ix iy =>
    simp only [Expr.homog, Expr.path, Expr.pathStep, Expr.fold, Bool.and_eq_true] at h hp
    simp only [Prog.lower, Term.eval, Expr.fac, ix h.1 hp.1 hb.1, iy h.2 hp.2 hb.2]
    ring
  | act k e ih =>
    cases k <;> simp only [Expr.homog] at h
    case relu =>
      simp only [Prog.lower, Term.eval, Kernel.fn, Ops.relu_real, Expr.fac, ih h hp hb]
      rw [← mul_zero (e.fac tg tv), ← mul_max_of_nonneg _ _ (Expr.fac_nonneg hg hv e)]
      simp
    all_goals
      simp only [Prog.lower, Term.eval, Expr.fac, Expr.fac_fixed tg tv h, one_mul,
        p.fixed_eval μ μ μ.dOut (x := e) h u m u' m' r hm]

/-- G-var `j`'s gain under per-matrix factors `t` (matrix `mats.length + x` draws column `x`): its matrix's factor
    times its input's, the factors along the chain from its matrix back through the G-vars to its column. -/
def Prog.gain (p : Prog) (t : ℕ → ℝ) (j : ℕ) : ℝ :=
  match p.instrs[j]? with
  | none => 1
  | some ins => t ins.mat * ins.input.fac (fun i => if h : i < j then p.gain t i else 1) (fun x => t (p.mats.length + x))
termination_by j
decreasing_by exact h

theorem Prog.gain_nonneg (p : Prog) {t : ℕ → ℝ} (ht : ∀ q, 0 ≤ t q) (j : ℕ) : 0 ≤ p.gain t j := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    rw [Prog.gain]
    split
    · exact zero_le_one
    · refine mul_nonneg (ht _) (Expr.fac_nonneg (fun i => ?_) (fun x => ht _) _)
      split
      · exact ih i ‹_›
      · exact zero_le_one

theorem Prog.homog_le {p : Prog} {j j' : ℕ} (h : j' ≤ j) (hh : p.homog j = true) : p.homog j' = true := by
  unfold Prog.homog at *
  simp only [List.all_eq_true, List.mem_range] at *
  exact fun i hi => hh i (by omega)

theorem Prog.homog_instr {p : Prog} {j : ℕ} (hj : j < p.forward) (hh : p.homog j = true) {m sc : ℕ} {tr : Bool}
    {e : Expr} (hk : p.instrs[j]? = some (Instr.mk m tr sc e false)) : e.homog j = true := by
  have h := (List.all_eq_true.1 hh) j (List.mem_range.2 (Nat.lt_succ_self j))
  let tab := p.scaleTable (fun _ => false)
  have he : (tab[j]?.getD {}).grade.2 = true := by
    have hlen : j < tab.size := by
      simpa [tab, Prog.scaleTable, Prog.scan, scan_size] using (List.getElem?_eq_some_iff.mp hk).1
    change (!decide (j < p.forward) || tab[j]?.all (·.grade.2)) = true at h
    simpa [hj, hlen] using h
  unfold tab Prog.scaleTable at he
  rw [p.scan_eq _ _ hk] at he
  simpa only [scaleTest, gaugeSlot, Bool.false_eq_true, ite_false, (gaugeStep_eq ..).1, Expr.grade_eq] using he

variable {p : Prog} {μ : Model}

theorem linear_blk_scale {M n : ℕ} (t : ℕ → ℝ) (W : Idx M n → ℝ) (w : Fin M) (f : ℝ) (y : Fin n → ℝ) (i : Fin n) :
    Ops.linear f (blk (scaleDraw t W) w) y i = t w.val * Ops.linear f (blk W w) y i := by
  simp only [Ops.linear_apply, blk, scaleDraw, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem linearT_blk_scale {M n : ℕ} (t : ℕ → ℝ) (W : Idx M n → ℝ) (w : Fin M) (f : ℝ) (y : Fin n → ℝ) (i : Fin n) :
    Ops.linearT f (blk (scaleDraw t W) w) y i = t w.val * Ops.linearT f (blk W w) y i := by
  simp only [Ops.linearT_apply, blk, scaleDraw, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem linear_mul {n : ℕ} (f a : ℝ) (w : Fin n → Fin n → ℝ) (y : Fin n → ℝ) (i : Fin n) :
    Ops.linear f w (fun j => a * y j) i = a * Ops.linear f w y i := by
  simp only [Ops.linear_apply, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- An initial column scales with its matrix's factor, at any rescaling of the base constants and rates. -/
theorem Prog.exec_v_scale {z : ℕ → Bool} (κ' η' t : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) {x : ℕ} (hx : x < p.vectors μ)
    (i : Fin n) :
    coord (p.exec z (μ.rescale κ' η') (scaleDraw t W) i) x = t (p.mats.length + x) * coord (p.exec z μ W i) x := by
  cases hz : z x
  case true => rw [Prog.exec_zero p (μ.rescale κ' η') _ hx hz, Prog.exec_zero p μ _ hx hz, mul_zero]
  have hs := p.stage_vec (z := z) μ.dOut (a := x) hx hz
  have hm : p.mats.length + x < (p.tape z μ.dOut).mats + 1 := by
    unfold Prog.vectors at hx
    simp only [Prog.tape]
    omega
  have h1 := (p.tape z μ.dOut).row_vec μ W hs hm i
  have h2 := (p.tape z μ.dOut).row_vec (μ.rescale κ' η') (scaleDraw t W) hs hm i
  exact h2.trans ((linear_blk_scale t W ⟨_, hm⟩ _ _ _).trans (congrArg _ h1.symm))

theorem Prog.scales_eq {j : ℕ} {i : Instr} (hi : p.instrs[j]? = some i) :
    p.scales j = (!i.mom && i.input.homog j p.steady &&
      i.input.path fun k => if k < j then p.scales k else false) := by
  unfold Prog.scales Prog.scaleTable
  rw [p.scan_eq _ _ hi, scaleTest_eq]
  congr 2
  funext k
  split <;> rfl

theorem Prog.fixed_at {j : ℕ} (hj : p.steady j = true) :
    ∃ i, p.instrs[j]? = some i ∧ i.mom = true ∧
      i.input.fixed (fun k => if k < j then p.steady k else false) = true := by
  cases hi : p.instrs[j]? with
  | none =>
    have hlen : (p.scan false fixedTest).size ≤ j := by
      simpa [Prog.scan, scan_size] using List.getElem?_eq_none_iff.mp hi
    simp [Prog.steady, Prog.fixedArray, Array.getElem?_eq_none hlen] at hj
  | some i =>
    have h : (p.scan false fixedTest)[j]?.getD false = true := hj
    rw [p.scan_eq false fixedTest hi] at h
    exact ⟨i, rfl, Bool.and_eq_true_iff.mp h⟩

theorem Expr.fixed_mono {x : Expr} (h : x.fixed = true) (s : ℕ → Bool) : x.fixed s = true := by
  induction x with
  | map k x ih | act k x ih => exact ih h
  | mul a b ia ib | add a b ia ib =>
    simp only [Expr.fixed, Bool.and_eq_true] at h ⊢
    exact ⟨ia h.1, ib h.2⟩
  | lit => rfl
  | _ => simp [Expr.fixed] at h

theorem Expr.homog_mono {x : Expr} {b : ℕ} (h : x.homog b = true) (s : ℕ → Bool) : x.homog b s = true := by
  induction x with
  | map _ _ _ | add _ _ _ _ | mom _ => exact Expr.fixed_mono h s
  | mul a b ia ib =>
    simp only [Expr.homog, Bool.and_eq_true] at h ⊢
    exact ⟨ia h.1, ib h.2⟩
  | act k e ih =>
    cases k <;> first | exact ih h | exact Expr.fixed_mono (x := e) h s
  | _ => exact h

theorem Expr.path_of {ok : ℕ → Bool} {b : ℕ} (h : ∀ i < b, ok i = true) {x : Expr} (hx : x.homog b = true) :
    x.path ok = true := by
  induction x with
  | g j => exact h j (by simpa [Expr.homog] using hx)
  | act k x ih =>
    cases k <;> first | rfl | exact ih hx
  | mul x y ix iy =>
    simp only [Expr.path, Expr.pathStep, Expr.fold, Expr.homog, Bool.and_eq_true] at hx ⊢
    exact ⟨ix hx.1, iy hx.2⟩
  | _ => rfl

theorem Prog.Good.scales (h : p.Good) (hh : p.atInit.homog p.forward = true) {j : ℕ} (hj : j < p.forward) :
    p.atInit.scales j = true := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    obtain ⟨m, sc, e, hk, -⟩ := h.instr j (hj.trans_le h.fwd)
    have hi := p.atInit_instr hk
    have he := Prog.homog_instr (p := p.atInit) hj (Prog.homog_le hj.le hh) hi
    rw [Prog.scales_eq hi]
    refine Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr ⟨rfl, Expr.homog_mono he _⟩, Expr.path_of ?_ he⟩
    exact fun k hk => by simpa [hk] using ih k hk (hk.trans hj)

theorem Prog.Wf.scales_instr (hG : p.Wf) {j : ℕ} (hj : j < p.forward) (hh : p.atInit.scales j = true) :
    ∃ m sc e, p.instrs[j]? = some (Instr.mk m (decide (p.forward ≤ j)) sc e false) ∧ m < p.mats.length ∧
      e.Below j p.vecs.length (decide (p.forward ≤ j)) ∧ (e.init p.zeroVec).homog j p.atInit.steady = true ∧
      (e.init p.zeroVec).path (fun i => if i < j then p.atInit.scales i else false) = true := by
  obtain ⟨i, hk, hb, hi⟩ := hG.instr j (hj.trans_le hG.fwd)
  rw [Prog.scales_eq (p.atInit_instr hk)] at hh
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hh
  obtain ⟨⟨hm, hhom⟩, hpath⟩ := hh
  obtain ⟨ht, hlt⟩ := hi hm
  refine ⟨i.mat, i.scale, i.input, ?_, hlt, hb, hhom, hpath⟩
  rw [← ht, ← hm]
  exact hk

theorem Prog.Wf.moment_eq (hg : p.Wf) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)
    {k : ℕ} {i : Instr} (hk : p.instrs[k]? = some i) (hm : i.mom = true) :
    coord (p.moments p.zeroVec μ W) (p.gStage μ.dOut k) =
      (∑ j, p.ev p.zeroVec μ W (i.input.init p.zeroVec) j) / n := by
  obtain ⟨i', h, hb, -⟩ := hg.instr k (List.getElem?_eq_some_iff.mp hk).1
  obtain rfl := Option.some.inj (h.symm.trans hk)
  simp only [Prog.ev_init]
  exact (p.tape p.zeroVec μ.dOut).mom_at μ W (p.stage_mom μ hg.fwd h hm) (p.lower_below_gStage μ hb)

/-- A certified invariant register agrees for any two draws and base constants at the same width. -/
theorem Prog.Wf.steady_eq (hg : p.Wf) (μ ν : Model) (hd : ν.dOut = μ.dOut) {n : ℕ}
    (W : Idx (p.matrices μ) n → ℝ) (V : Idx (p.matrices ν) n → ℝ) (k : ℕ) (hk : p.atInit.steady k = true) :
    coord (p.moments p.zeroVec ν V) (p.gStage μ.dOut k) =
      coord (p.moments p.zeroVec μ W) (p.gStage μ.dOut k) := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    obtain ⟨i, hi, hm, hf⟩ := Prog.fixed_at hk
    simp only [Prog.atInit, List.getElem?_map, Option.map_eq_some_iff] at hi
    obtain ⟨i, hi, rfl⟩ := hi
    have hv := hg.moment_eq ν V hi hm
    rw [hd] at hv
    rw [hv, hg.moment_eq μ W hi hm]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    unfold Prog.ev Prog.rowMap
    rw [hd]
    refine p.fixed_eval μ ν μ.dOut hf _ _ _ _ 0 ?_
    intro l hl
    split at hl
    · exact ih l ‹_› hl
    · contradiction

/-- **A homogeneous forward G-var scales exactly with its chain**: with each matrix (and each column's) draw scaled
    entrywise by a positive `t`, the G-var is its gain times the unscaled one, at every width and coordinate. -/
theorem Prog.ev_gain {t : ℕ → ℝ} (ht : ∀ q, 0 < t q) (hG : p.Wf) {j : ℕ} (hj : j < p.forward)
    (hh : p.atInit.scales j = true) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev p.zeroVec μ (scaleDraw t W) (.g j) i = p.atInit.gain t j * p.ev p.zeroVec μ W (.g j) i := by
  induction j using Nat.strong_induction_on generalizing i with
  | _ j ih =>
    obtain ⟨m, sc, e, hk, hm, hb, hhom, hpath⟩ := hG.scales_instr hj hh
    have hmM : m < p.matrices μ := by
      simp only [Prog.matrices]
      omega
    have hnf : ¬ p.forward ≤ j := by omega
    have hdf : decide (p.forward ≤ j) = false := decide_eq_false hnf
    have hk' : p.atInit.instrs[j]? = some (Instr.mk m false sc (e.init p.zeroVec) false) := by
      rw [hdf] at hk
      rw [p.atInit_instr hk]
    have hge : ∀ W' : Idx (p.matrices μ) n → ℝ, p.ev p.zeroVec μ W' (.g j) i =
        Ops.linear (μ.κ sc * (1 / Real.sqrt n)) (blk W' ⟨m, hmM⟩) (fun x => p.ev p.zeroVec μ W' e x) i := fun W' => by
      rw [Prog.ev_g (z := p.zeroVec) p μ W' hG hk hmM hb i]
      simp only [hnf, ↓reduceIte]
    have hev : ∀ x, p.ev p.zeroVec μ (scaleDraw t W) e x = (e.init p.zeroVec).fac
        (fun i => if h : i < j then p.atInit.gain t i else 1) (fun x => t (p.mats.length + x)) * p.ev p.zeroVec μ W e x := by
      intro x
      rw [← p.ev_init μ _ e, ← p.ev_init μ W e]
      have hb' : e.Below j p.vecs.length false := by rw [hdf] at hb; exact hb
      have hcg : ∀ y, 0 ≤ (fun i => if h : i < j then p.atInit.gain t i else 1) y := fun y => by
        dsimp only
        split
        · exact Prog.gain_nonneg _ (fun q => (ht q).le) y
        · exact zero_le_one
      exact Prog.lower_gain p μ (b := j) (ok := fun y => if y < j then p.atInit.scales y else false)
        (tg := fun i => if h : i < j then p.atInit.gain t i else 1)
        (tv := fun y => t (p.mats.length + y)) hcg (fun y => (ht _).le)
        (fun y hy hsy => by
          simp only [hy, ↓reduceDIte, ↓reduceIte] at hsy ⊢
          exact ih y hy (lt_trans hy hj) hsy x)
        (fun y hy => Prog.exec_v_scale μ.κ μ.η t W (Prog.vecs_lt_vectors hy) x)
        (hG.steady_eq μ μ rfl W (scaleDraw t W)) _ hhom hpath (hb'.init _)
    rw [hge, hge, Prog.gain, hk']
    dsimp only
    simp only [hev, linear_mul, Prog.atInit_mats]
    rw [linear_blk_scale]
    ring

/-- A forward G-var's limit mean square is positive: its pivot times its own Gaussian coordinate. -/
theorem Prog.forward_ms_pos {p : Prog} {μ : Model} (hU : p.unshared = true) (hG : p.atInit.gaussFwd = true)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {j : ℕ} (hj : j < p.forward) (hslot : p.gSlot j = true) :
    0 < ∫ ξ, coord ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ) (p.gStage μ.dOut j) ^ 2 ∂(stdPi (p.denote p.zeroVec μ).K) := by
  have hs : p.vectors μ + j < p.vectors μ + p.forward := by omega
  have hK : p.vectors μ + j < (p.denote p.zeroVec μ).K := by
    have := Prog.unshared_forward hU
    show p.vectors μ + j < (p.tape p.zeroVec μ.dOut).stages.length
    rw [Prog.tape_length (z := p.zeroVec) μ.dOut this]
    unfold Prog.vectors
    omega
  have hst : p.gStage μ.dOut j = p.vectors μ + j := by simp [Prog.gStage, Prog.vectors, hj]
  have hg : p.IsG μ (p.vectors μ + j) := Or.inr (by simpa using hslot)
  have hpos := Prog.pivot_pos hU hG hκ _ hs hg (p.zeroVec_ge (by
    unfold Prog.vectors
    omega))
  set k0 : Fin (p.denote p.zeroVec μ).K := ⟨_, hK⟩
  have key : ∀ ξ : Fin (p.denote p.zeroVec μ).K → ℝ,
      coord ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ) (p.gStage μ.dOut j) =
        (p.denote p.zeroVec μ).pivotStar (p.vectors μ + j) * ξ k0 := by
    intro ξ
    rw [hst, Spec.coord_row _ (Prog.fresh hU hs hg)]
    simp [coord, hK, k0]
  simp only [key, sq]
  exact (Support.coord_holds Fin.val k0).integral_pos rfl hpos.ne'

/-- The compiled value of a forward tensor is its row's map, at the first row for it. -/
theorem Prog.val_forward {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (t : String) (x : Fin n) {r : Row}
    (h : p.rows.find? (fun r => r.tensor == t && !r.backward) = some r) :
    p.val p.zeroVec μ W t false x = p.ev p.zeroVec μ W r.expr x := by
  have e : (fun r : Row => r.tensor == t && r.backward == false) = fun r => r.tensor == t && !r.backward := by
    funext r
    simp
  unfold Prog.val
  rw [e, h]
  rfl

/-- A collision cannot change which row is first for a tensor and pass. -/
theorem Prog.findRow_eq (p : Prog) (t : String) (bw : Bool) :
    p.findRow t bw = p.rows.find? (fun r => r.tensor == t && r.backward == bw) := by
  simp only [Prog.findRow, Row.matches, buckets_get, Option.getD_some, List.find?_filter]
  congr 1
  funext r
  by_cases h : r.tensor = t <;> simp [h]
  cases r.backward <;> cases bw <;> rfl

theorem Prog.findRow_true (p : Prog) (t : String) :
    p.findRow t true = p.rows.find? (fun r => r.tensor == t && r.backward) := by
  simp [Prog.findRow_eq]

theorem Prog.findRow_false (p : Prog) (t : String) :
    p.findRow t false = p.rows.find? (fun r => r.tensor == t && !r.backward) := by
  simp [Prog.findRow_eq]

/-- An op `limitOps` marks in pass `pass`: the program is in the unshared, kink-free class and `Prog.marked` holds at
    init. -/
theorem limitOps_marked {c : Cert} {p : Prog} (hc : compile c = .ok p) {pass : Pass} {i : ℕ}
    (hi : (limitOps c pass)[i]? = some true) :
    p.unshared = true ∧ p.atInit.kinkFree = true ∧ ∃ g, c.ops[i]? = some g ∧ p.marked pass g = true := by
  simp only [limitOps, Prog.limitOps, hc] at hi
  split_ifs at hi with hup
  · simp only [Bool.and_eq_true] at hup
    simp only [List.getElem?_map, Option.map_eq_some_iff] at hi
    exact ⟨hup.1, hup.2, hi⟩
  · simp [List.getElem?_replicate] at hi

/-- The compiled op `g.out`'s row, if `limitOps` marks the op: a forward matrix slot. -/
theorem limitOps_row {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c .forward)[i]? = some true) :
    p.unshared = true ∧ p.atInit.kinkFree = true ∧ ∃ g r j, c.ops[i]? = some g ∧
      p.rows.find? (fun r => r.tensor == g.out && !r.backward) = some r ∧ r.expr.init p.zeroVec = .g j ∧ j < p.forward ∧
      p.gSlot j = true := by
  obtain ⟨hU, hK, g, hg, hf⟩ := limitOps_marked hc hi
  refine ⟨hU, hK, ?_⟩
  simp only [Prog.marked, Prog.markedTable, Prog.forwardMarks, Prog.findRow_false] at hf
  rcases hfind : p.atInit.rows.find? (fun r => r.tensor == g.out && !r.backward) with _ | r'
  · simp [hfind] at hf
  · obtain ⟨r, hr, he⟩ := p.atInit_find (fun _ => rfl) hfind
    rw [hfind] at hf
    obtain ⟨tn, bw, ex⟩ := r'
    simp only at he
    subst he
    generalize he : r.expr.init p.zeroVec = ex at hf
    cases ex <;> simp at hf
    rename_i j
    have hfw : j < p.forward := of_decide_eq_true hf.1
    exact ⟨g, r, j, hg, hr, he, hfw, hf.2⟩

/-- Cross-entropy against class `y`: the loss gradient is `softmax q - e_y`. -/
def Model.CrossEntropy (μ : Model) (y : Fin μ.dOut) : Prop :=
  ∀ q r, μ.loss q r = Real.exp (q r) / ∑ s, Real.exp (q s) - if r = y then 1 else 0

/-- A traced value: the loss gradient is one at every entry. -/
def Model.TracedValue (μ : Model) : Prop := ∀ q r, μ.loss q r = 1

theorem Model.CrossEntropy.continuous {μ : Model} {y : Fin μ.dOut} (h : μ.CrossEntropy y) :
    Continuous fun q : Fin μ.dOut → ℝ => μ.loss q := by
  have : (fun q : Fin μ.dOut → ℝ => μ.loss q) =
      fun q r => Real.exp (q r) / ∑ s, Real.exp (q s) - if r = y then 1 else 0 := by
    funext q r
    exact h q r
  rw [this]
  refine continuous_pi fun r => Continuous.sub (Continuous.div ?_ ?_ fun q => ?_) continuous_const
  · exact Real.continuous_exp.comp (continuous_apply r)
  · exact continuous_finsetSum _ fun s _ => Real.continuous_exp.comp (continuous_apply s)
  · exact (Finset.sum_pos (fun s _ => Real.exp_pos _) ⟨r, Finset.mem_univ r⟩).ne'

/-- Over at least two classes the cross-entropy gradient is nowhere zero: `softmax - e_y` is positive at any class other
    than the target. -/
theorem Model.CrossEntropy.ne_zero {μ : Model} {y : Fin μ.dOut} (h : μ.CrossEntropy y) (hC : 2 ≤ μ.dOut)
    (v : Fin μ.dOut → ℝ) : ∃ r, μ.loss v r ≠ 0 := by
  obtain ⟨r, hr⟩ : ∃ r : Fin μ.dOut, r ≠ y := by
    by_contra hne
    push Not at hne
    have : Fintype.card (Fin μ.dOut) ≤ 1 := Fintype.card_le_one_iff.2 fun a b => (hne a).trans (hne b).symm
    simp at this
    omega
  refine ⟨r, ?_⟩
  rw [h, if_neg hr, sub_zero]
  exact (div_pos (Real.exp_pos _) (Finset.sum_pos (fun s _ => Real.exp_pos _) ⟨r, Finset.mem_univ r⟩)).ne'

theorem Model.TracedValue.continuous {μ : Model} (h : μ.TracedValue) :
    Continuous fun q : Fin μ.dOut → ℝ => μ.loss q := by
  have : (fun q : Fin μ.dOut → ℝ => μ.loss q) = fun _ _ => 1 := by
    funext q r
    exact h q r
  rw [this]
  exact continuous_const

/-- A traced value's gradient is nowhere zero. -/
theorem Model.TracedValue.ne_zero {μ : Model} (h : μ.TracedValue) (hd : 0 < μ.dOut) (v : Fin μ.dOut → ℝ) :
    ∃ r, μ.loss v r ≠ 0 :=
  ⟨⟨0, hd⟩, by rw [h]; exact one_ne_zero⟩

/-- The compiled program's loss law is proved: continuous, with a nonzero gradient at every readout. -/
theorem lossLaw_proved {c : Cert} {x : String × Nat} (h : lossLaw c = .ok x) : provedLoss x.1 x.2 = true := by
  unfold lossLaw at h
  split at h
  · dsimp only at h
    split at h
    · rename_i hp
      simp only [Except.ok.injEq] at h
      subst h
      exact hp
    · simp at h
  · simp at h
  · simp at h

/-- The model's loss is the certificate's declared law: its width, and a target class (cross-entropy) or all-one
    gradients (a traced value). The only link between the compiled law and the model, trusted as `lossLaw`'s fields. -/
def Model.Proved (μ : Model) (c : Cert) : Prop :=
  ∀ law d, lossLaw c = .ok (law, d) → μ.dOut = d ∧
    ((law = "cross_entropy" ∧ ∃ y, μ.CrossEntropy y) ∨ (law = "value" ∧ μ.TracedValue))

/-- The model of a compiled program has the loss the theorems assume: continuous, with a nonzero gradient at every
    readout. -/
theorem Model.Proved.loss {c : Cert} {p : Prog} (hc : compile c = .ok p) {μ : Model} (hμ : μ.Proved c) :
    Continuous (fun q : Fin μ.dOut → ℝ => μ.loss q) ∧ ∀ v, ∃ r, μ.loss v r ≠ 0 := by
  obtain ⟨⟨law, d⟩, hl⟩ := compile_lossLaw hc
  have hp := lossLaw_proved hl
  obtain ⟨hd, hlaw⟩ := hμ law d hl
  simp only [provedLoss] at hp
  rcases hlaw with ⟨rfl, y, hy⟩ | ⟨rfl, hv⟩
  · exact ⟨hy.continuous, hy.ne_zero (by simpa [hd] using hp)⟩
  · exact ⟨hv.continuous, hv.ne_zero (by simpa [hd] using hp)⟩

/-- **A forward row at a limit op**: if `limitOps` marks op `i` of a certificate that compiles to `p`, then for nonzero
    base constants and a continuous loss gradient, the compiled value of its output has a mean square converging, at
    any rate ideal, to a positive limit (the master theorem's, `Prog.rows_converge`). -/
theorem limitOps_sound {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c .forward)[i]? = some true)
    (μ : Model) (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ g, c.ops[i]? = some g ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec μ W g.out false x ^ 2) / n) L := by
  obtain ⟨hU, hK, g, r, j, hg, hfind, hrx, hj, hslot⟩ := limitOps_row hc hi
  obtain ⟨hℓ, -⟩ := Model.Proved.loss hc hμ
  have hG := (Prog.kinkFree_iff.1 hK).1
  have hr : r ∈ p.rows := List.mem_of_find?_eq_some hfind
  have conv := Prog.rows_converge hI hℓ (Prog.noKink hU hK hκ) (Prog.pivots hU hG hκ hI) hr hr
  have hgj : ∀ {k a} (u : Fin k → ℝ), (∀ i, p.zeroVec i = true → coord u i = 0) → ∀ m : Fin a → ℝ,
      p.rowMap μ r.expr m u = p.rowMap μ (.g j) m u := fun u hu m => by
    rw [← p.rowMap_init μ hu, hrx]
  have hfin : ∀ n (W : Idx (p.matrices μ) n → ℝ) x (m : Fin ((p.denote p.zeroVec μ).K + 1) → ℝ),
      p.rowMap μ r.expr m ((p.denote p.zeroVec μ).rows (p.denote p.zeroVec μ).K n W x) =
        p.rowMap μ (.g j) m ((p.denote p.zeroVec μ).rows (p.denote p.zeroVec μ).K n W x) :=
    fun n W x => hgj _ fun i hi => Prog.exec_zero p μ W ((p.zeroVec_lt hi).trans_le (Nat.le_add_right _ _)) hi x
  have hlim : ∀ (ξ : Fin (p.denote p.zeroVec μ).K → ℝ) (m : Fin ((p.denote p.zeroVec μ).K + 1) → ℝ),
      p.rowMap μ r.expr m ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ) =
        p.rowMap μ (.g j) m ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ) :=
    fun ξ => hgj _ fun i hi => Prog.row_zero hU hi ξ
  simp only [hfin, hlim] at conv
  refine ⟨g, hg, ?L, ?pos, ?cv⟩
  case cv =>
    have key : (fun (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) => (∑ x, p.val p.zeroVec μ W g.out false x ^ 2) / n) =
        fun n W => (∑ x, p.rowMap μ (.g j) (fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).moment (p.denote p.zeroVec μ).K b n W)
          ((p.denote p.zeroVec μ).rows (p.denote p.zeroVec μ).K n W x) *
          p.rowMap μ (.g j) (fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).moment (p.denote p.zeroVec μ).K b n W)
          ((p.denote p.zeroVec μ).rows (p.denote p.zeroVec μ).K n W x)) / n := by
      funext n W
      have hv : ∀ x, p.val p.zeroVec μ W g.out false x = p.ev p.zeroVec μ W (.g j) x := fun x => by
        rw [Prog.val_forward W _ x hfind, ← p.ev_init μ W r.expr, hrx]
      simp only [hv, sq]
      rfl
    rw [key]
    exact conv
  case pos =>
    refine lt_of_lt_of_eq (Prog.forward_ms_pos hU hG hκ hj hslot)
      (integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_))
    simp only [Prog.rowMap, Prog.lower, Term.eval, sq]

open TensorEngine.Programs.GenX ProbabilityTheory

variable {M n : ℕ}

/-- The executed prefix factors measurably through its blocks, including under deterministic
    rescalings. Repeated blocks inside the prefix are allowed. -/
private theorem prefix_factor (mat : ℕ → Fin M) (tr : ℕ → Bool) {X : InMap} (hX : Meas X)
    (t : ℕ → ℝ) (n k : ℕ) :
    ∃ f : Limits.PSpace n k → Fin n → Fin k → ℝ, Measurable f ∧
      ∀ W, GenX.gvarsT mat tr X n k (scaleDraw t W) = f (toPS mat n k W) := by
  induction k with
  | zero => exact ⟨fun _ _ => Fin.elim0, measurable_const, fun _ => rfl⟩
  | succ k ih =>
    obtain ⟨f, hf, he⟩ := ih
    let step (z : Limits.PSpace n k × (Fin n → Fin n → ℝ)) :=
      (if tr k then Ops.linearT else Ops.linear) (1 / Real.sqrt n)
        (fun i j => t (mat k) * z.2 i j) (xin X (f z.1) k)
    refine ⟨fun z i => Fin.snoc (α := fun _ => ℝ) (f z.1 i) (step z i), ?_, fun W => ?_⟩
    · have h := measurable_xin_of hX (hf.comp (measurable_fst (β := Fin n → Fin n → ℝ))) k
      refine measurable_pi_iff.mpr fun i => ?_
      have hs : Measurable fun z => step z i := by
        unfold step
        split <;> simp only [Ops.linear_apply, Ops.linearT_apply] <;> fun_prop
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (((measurable_pi_apply i).comp (hf.comp measurable_fst)).prodMk hs)
    · simp only [GenX.gvarsT, he]
      cases ht : tr k <;> simp only [step, ht, Bool.false_eq_true, ite_false, ite_true] <;> rfl

/-- The input of a matrix instruction is independent of its block. The equality
    uses the actual input, not a rescaling of its value at a different LP point. -/
structure FreshRow (w : Fin M) (a : ℝ) (X Y : (Idx M n → ℝ) → Fin n → ℝ) : Prop where
  measurable : Measurable X
  independent : IndepFun X (fun W => blk W w) (matsLaw M n)
  linear : ∀ W, Y W = Ops.linear a (blk W w) (X W)

/-- Given the input, the output coordinates are iid centered Gaussians of
    variance a²‖x‖₂². This also covers zero inputs without dividing by their norm. -/
theorem FreshRow.gaussian {w : Fin M} {a : ℝ} {X Y : (Idx M n → ℝ) → Fin n → ℝ}
    (h : FreshRow w a X Y) {A : Set ((Fin n → ℝ) × (Fin n → ℝ))} (hA : MeasurableSet A) :
    (matsLaw M n).map (fun W => (X W, Y W)) A =
      ∫⁻ x, (Measure.pi fun _ : Fin n => gaussianReal 0 (a ^ 2 * ∑ j, x j ^ 2).toNNReal)
        {y | (x, y) ∈ A} ∂((matsLaw M n).map X) := by
  let L (z : (Fin n → ℝ) × (Fin n → Fin n → ℝ)) := (z.1, Ops.linear a z.2 z.1)
  have hL : Measurable L := by
    refine measurable_fst.prodMk (measurable_pi_iff.mpr fun i => ?_)
    simp only [Ops.linear_apply]
    fun_prop
  have hB := measurable_blk (n := n) w
  have hp := (indepFun_iff_map_prod_eq_prod_map_map h.measurable.aemeasurable hB.aemeasurable).mp h.independent
  have eq : (fun W => (X W, Y W)) = L ∘ (fun W => (X W, blk W w)) := by
    funext W
    rw [h.linear]
    rfl
  rw [eq, ← Measure.map_map hL (h.measurable.prodMk hB), hp, matsLaw_map_blk,
    Measure.map_apply hL hA, Measure.prod_apply (hL hA)]
  refine lintegral_congr fun x => ?_
  have hlin : Measurable fun W : Fin n → Fin n → ℝ => Ops.linear a W x := by
    refine measurable_pi_iff.mpr fun i => ?_
    simp only [Ops.linear_apply]
    fun_prop
  have hAx : MeasurableSet {y | (x, y) ∈ A} := (measurable_const.prodMk measurable_id) hA
  rw [← Limits.map_linear_gaussian, Measure.map_apply hlin hAx]
  rfl

/-- Local law for an actual instruction and the tensor it produces. -/
def Prog.forwardLaw (p : Prog) (μ : Model) (t : ℕ → ℝ) (n j : ℕ) (out : String) : Prop :=
  ∃ (m sc : ℕ) (e : Expr) (hm : m < p.matrices μ),
    p.instrs[j]? = some ⟨m, false, sc, e, false⟩ ∧
    FreshRow (n := n) ⟨m, hm⟩ (t m * μ.κ sc / Real.sqrt n)
      (fun W => p.ev p.zeroVec μ (scaleDraw t W) e)
      (fun W => p.val p.zeroVec μ (scaleDraw t W) out false)

theorem Prog.fresh_forward (hU : p.unshared = true) {j : ℕ} (hj : j < p.forward)
    (hg : p.gSlot j = true) {out : String} {r : Row}
    (hr : p.rows.find? (fun row => row.tensor == out && !row.backward) = some r)
    (he : r.expr.init p.zeroVec = .g j) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q)
    (t : ℕ → ℝ) (n : ℕ) : p.forwardLaw μ t n j out := by
  have hw := Prog.unshared_wf hU
  have hl := hj.trans_le hw.fwd
  obtain ⟨i, hi, hb, ht⟩ := hw.instr j hl
  have hm : i.mom = false := by
    rw [← (List.getElem?_eq_some_iff.mp hi).2]
    exact (Prog.gSlot_iff hl).mp hg
  have hmt := ht hm
  have hmat := hmt.2.trans (Prog.matrices_gt (p := p) (μ := μ))
  have hk : p.instrs[j]? = some ⟨i.mat, decide (p.forward ≤ j), i.scale, i.input, false⟩ := by
    rw [← hmt.1, ← hm]
    exact hi
  refine ⟨i.mat, i.scale, i.input, hmat, by simpa [not_le.mpr hj] using hk, ?_⟩
  let T := p.tape p.zeroVec μ.dOut
  let S := T.denote μ
  let a := p.gStage μ.dOut j
  have ha : a = p.vectors μ + j := by simp [a, Prog.gStage, Prog.vectors, hj]
  have hs := p.stage_gvar (z := p.zeroVec) μ hw.fwd hi hm
  have hK : a < S.K := (List.getElem?_eq_some_iff.mp hs).1
  have hB : S.mat a = ⟨i.mat, hmat⟩ :=
    Fin.ext ((Tape.denote_gvar (μ := μ) hs).2.2.trans (Nat.mod_eq_of_lt hmat))
  have hF : ∀ b < a, S.mat b ≠ S.mat a := by
    rw [ha]
    exact Prog.fresh (μ := μ) hU (by omega) (Or.inr (by simpa using hg))
  have hX : Meas (xM S.σ S.φ S.ψ) :=
    meas_xM_of_meas _ (Tape.measurable_φ (t := T) hℓ) (Tape.measurable_ψ (t := T) hℓ)
  obtain ⟨f, hf, hfe⟩ := prefix_factor S.mat S.tr hX t n a
  let F (z : Limits.PSpace n a) (k : Fin n) :=
    S.φ a (fun b : Fin a => momF S.ψ (f z) b) (f z k)
  have hFm : Measurable F := by
    refine measurable_pi_iff.mpr fun k => (Tape.measurable_φ (t := T) hℓ a).comp
      ((measurable_pi_iff.mpr fun b => ?_).prodMk ((measurable_pi_apply k).comp hf))
    exact (measurable_momF_of_meas (Tape.measurable_ψ (t := T) hℓ) _).comp hf
  have hEq : (fun W : Idx (p.matrices μ) n → ℝ => p.ev p.zeroVec μ (scaleDraw t W) i.input) =
      F ∘ toPS S.mat n a := by
    funext W k
    unfold Function.comp F
    rw [← hfe W, (Tape.denote_gvar (μ := μ) hs).2.1]
    exact (T.eval_stage μ _ hK.le (p.lower_below_gStage μ hb) one_pos k).symm
  constructor
  · rw [hEq]
    exact hFm.comp (measurable_toPS _ _ _)
  · rw [hEq]
    have hb := indepFun_toPS_blk S.mat n a hF
    rw [hB] at hb
    exact hb.comp hFm measurable_id
  · intro W
    funext k
    rw [Prog.val_forward _ _ k hr, ← p.ev_init μ _ r.expr, he,
      Prog.ev_g p μ _ hw hk hmat hb, ite_eq_right (not_le.mpr hj), linear_blk_scale]
    simp only [Ops.linear_apply]
    ring

/-- The init row of a marked op has the fresh Gaussian law (`FreshRow.gaussian`)
    relative to its actual input at every width and rescaling. On a homogeneous
    chain it also scales pointwise by the product of the draw factors. -/
theorem limitOps_gauge {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .forward)[i]? = some true) :
    ∃ g r j, c.ops[i]? = some g ∧
      p.rows.find? (fun row => row.tensor == g.out && !row.backward) = some r ∧
      r.expr.init p.zeroVec = .g j ∧ j < p.forward ∧ p.gSlot j = true ∧
      (∀ μ : Model, (Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) →
        ∀ t n, p.forwardLaw μ t n j g.out) ∧
      (p.atInit.scales j = true → ∀ (μ : Model) (t : ℕ → ℝ), (∀ q, 0 < t q) →
        ∀ (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) (x : Fin n),
          p.val p.zeroVec μ (scaleDraw t W) g.out false x =
            p.atInit.gain t j * p.val p.zeroVec μ W g.out false x) := by
  obtain ⟨hU, -, g, r, j, hg, hfind, hrx, hj, hslot⟩ := limitOps_row hc hi
  refine ⟨g, r, j, hg, hfind, hrx, hj, hslot, fun _ => Prog.fresh_forward hU hj hslot hfind hrx,
    fun hh μ t ht n W x => ?_⟩
  have hv : ∀ W' : Idx (p.matrices μ) n → ℝ, p.val p.zeroVec μ W' g.out false x = p.ev p.zeroVec μ W' (.g j) x := fun W' => by
    rw [Prog.val_forward W' _ x hfind, ← p.ev_init μ W' r.expr, hrx]
  rw [hv, hv]
  exact Prog.ev_gain ht (compile_wf hc) hj hh W x

end TensorEngine.Core.Netsor
