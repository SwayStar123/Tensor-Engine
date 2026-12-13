/- The master theorem at an op's init forward row (`Core/NetsorLimit.lean`'s `limitOps`): a compiled program's forward
   G-var has a limit mean square that is positive (`limitOps_sound`, about the compiled value of the op's output, whose
   op equations are `compile_sound`'s), so the certificate checker may read it through the limit law, with Gaussian
   initial draws, in place of the forward independence premises. And its homogeneous chain scales exactly with its
   draws' per-matrix factors (`limitOps_gauge`), so the same row is Θ(n^shift) at any point of the LP's polyhedron. -/
import TensorEngine.Proofs.Core.NetsorPivots
import TensorEngine.Proofs.Core.NetsorSound
import TensorEngine.Core.NetsorLimit

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate TensorEngine.Core.Cert

/-- The factor a homogeneous map picks up when its G-vars scale by `tg` and its columns by `tv`: its atom's. -/
def Expr.fac (tg tv : ℕ → ℝ) : Expr → ℝ
  | .g j => tg j
  | .mul _ (.v i) => tv i
  | .act _ e => e.fac tg tv
  | _ => 1

theorem Expr.fac_nonneg {tg tv : ℕ → ℝ} (hg : ∀ j, 0 ≤ tg j) (hv : ∀ i, 0 ≤ tv i) (e : Expr) : 0 ≤ e.fac tg tv := by
  induction e with
  | g j => exact hg j
  | act k e ih => exact ih
  | mul a b _ _ => cases b <;> first | exact hv _ | exact zero_le_one
  | _ => exact zero_le_one

/-- A homogeneous map scales with its atom's factor. -/
theorem Expr.eval_gain {b : ℕ} {e : Expr} (h : e.homog b = true) {tg tv : ℕ → ℝ} (hg : ∀ j, 0 ≤ tg j)
    (hv : ∀ i, 0 ≤ tv i) (g v c : ℕ → ℝ) (s s' : ℝ) :
    e.eval (fun j => tg j * g j) (fun i => tv i * v i) c s' = e.fac tg tv * e.eval g v c s := by
  induction e with
  | g j => rfl
  | v i => simp [Expr.homog] at h
  | c p => simp [Expr.homog] at h
  | seed => simp [Expr.homog] at h
  | vjp k dy x _ _ => simp [Expr.homog] at h
  | add x y _ _ => simp [Expr.homog] at h
  | mul x y _ _ =>
    cases x <;> cases y <;> simp [Expr.homog] at h
    simp only [Expr.eval, Expr.fac]
    ring
  | act k e ih =>
    cases k <;> simp [Expr.homog] at h
    simp only [Expr.eval, Kernel.fn, Ops.relu_real, Expr.fac, ih h]
    rw [← mul_zero (e.fac tg tv), ← mul_max_of_nonneg _ _ (Expr.fac_nonneg hg hv e)]
    simp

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
    {e : Expr} (hk : p.instrs[j]? = some (Instr.mk m tr sc e)) : e.homog j = true := by
  have := (List.all_eq_true.1 hh) j (List.mem_range.2 (Nat.lt_succ_self j))
  simpa [hj, hk] using this

variable {p : Prog} {μ : Model}

theorem linear_blk_scale {M n : ℕ} (t : ℕ → ℝ) (W : Idx M n → ℝ) (w : Fin M) (f : ℝ) (y : Fin n → ℝ) (i : Fin n) :
    Ops.linear f (blk (fun x : Idx M n => t x.1.val * W x) w) y i = t w.val * Ops.linear f (blk W w) y i := by
  simp only [Ops.linear_apply, blk, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem linear_mul {n : ℕ} (f a : ℝ) (w : Fin n → Fin n → ℝ) (y : Fin n → ℝ) (i : Fin n) :
    Ops.linear f w (fun j => a * y j) i = a * Ops.linear f w y i := by
  simp only [Ops.linear_apply, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- An initial column scales with its matrix's factor. -/
theorem Prog.ev_v_scale (t : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) {x : ℕ} (hx : x < p.vectors μ)
    (i : Fin n) :
    p.ev μ (fun w => t w.1 * W w) (.v x) i = t (p.mats.length + x) * p.ev μ W (.v x) i := by
  have hK : x < (p.denote μ).K := by
    show x < p.horizon μ
    unfold Prog.horizon
    omega
  have hc : ∀ W' : Idx (p.matrices μ) n → ℝ,
      p.ev μ W' (.v x) i = (p.denote μ).rows (p.denote μ).K n W' i ⟨x, hK⟩ := fun W' => by
    show coord ((p.denote μ).rows _ n W' i) x = _
    simp only [coord, hK, ↓reduceDIte]
  have hi : p.instrAt μ x = none := by simp [Prog.instrAt, hx]
  have hmat : ((p.denote μ).mat x).val = p.mats.length + x := by simp [Prog.denote, hi, hx]
  have hin : ∀ W' : Idx (p.matrices μ) n → ℝ,
      p.ev μ W' (.v x) i = Ops.linear (1 / Real.sqrt n) (blk W' ((p.denote μ).mat x)) (fun _ => 1) i := fun W' => by
    rw [hc, Prog.exec_stage p μ W' hK]
    have htr : (p.denote μ).tr x = false := by simp [Prog.denote, hi]
    have hx1 : (fun j => (p.denote μ).σ x * (p.denote μ).φ x (fun b : Fin x => (p.denote μ).moment x b n W')
        ((p.denote μ).rows x n W' j)) = fun _ => (1 : ℝ) := by
      funext j
      simp [Prog.denote, hi, hx]
    rw [htr, hx1]
    simp
  rw [hin, hin, linear_blk_scale, hmat]

/-- **A homogeneous forward G-var scales exactly with its chain**: with each matrix (and each column's) draw scaled
    entrywise by a positive `t`, the G-var is its gain times the unscaled one, at every width and coordinate. -/
theorem Prog.ev_gain {t : ℕ → ℝ} (ht : ∀ q, 0 < t q) (hG : p.Good) {j : ℕ} (hj : j < p.forward)
    (hh : p.homog j = true) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) :
    p.ev μ (fun x => t x.1 * W x) (.g j) i = p.gain t j * p.ev μ W (.g j) i := by
  induction j using Nat.strong_induction_on generalizing i with
  | _ j ih =>
    have hlt : j < p.instrs.length := lt_of_lt_of_le hj hG.fwd
    obtain ⟨m, sc, e, hk, hm, hb⟩ := hG.instr j hlt
    have hmM : m < p.matrices μ := by
      unfold Prog.matrices
      omega
    have hnf : ¬ p.forward ≤ j := by omega
    have hdf : decide (p.forward ≤ j) = false := decide_eq_false hnf
    have hhom : e.homog j = true := Prog.homog_instr hj hh (by rw [hdf] at hk; exact hk)
    have hge : ∀ W' : Idx (p.matrices μ) n → ℝ, p.ev μ W' (.g j) i =
        Ops.linear (μ.κ sc * (1 / Real.sqrt n)) (blk W' ⟨m, hmM⟩) (fun x => p.ev μ W' e x) i := fun W' => by
      rw [Prog.ev_g p μ W' hG hk hmM hb i]
      simp only [hnf, ↓reduceIte]
    have hev : ∀ x, p.ev μ (fun y => t y.1 * W y) e x =
        e.fac (fun i => if h : i < j then p.gain t i else 1) (fun x => t (p.mats.length + x)) * p.ev μ W e x := by
      intro x
      have hb' : e.Below j p.vecs.length false := by rw [hdf] at hb; exact hb
      have hcg : ∀ y, 0 ≤ (fun i => if h : i < j then p.gain t i else 1) y := fun y => by
        dsimp only
        split
        · exact Prog.gain_nonneg p (fun q => (ht q).le) y
        · exact zero_le_one
      have h1 := Expr.eval_congr (c := μ.κ) (s := p.seedAt μ (p.moments μ (fun y => t y.1 * W y)) (p.exec μ (fun y => t y.1 * W y) x))
        (s' := p.seedAt μ (p.moments μ W) (p.exec μ W x)) e hb'
        (g := fun y => p.ev μ (fun y => t y.1 * W y) (.g y) x)
        (g' := fun y => (fun i => if h : i < j then p.gain t i else 1) y * p.ev μ W (.g y) x)
        (v := fun y => p.ev μ (fun y => t y.1 * W y) (.v y) x)
        (v' := fun y => t (p.mats.length + y) * p.ev μ W (.v y) x)
        (fun y hy => by
          show _ = (if h : y < j then p.gain t y else 1) * _
          simp only [hy, ↓reduceDIte]
          exact ih y hy (lt_trans hy hj) (Prog.homog_le hy.le hh) x)
        (fun y hy => Prog.ev_v_scale t W (lt_of_lt_of_le hy (by unfold Prog.vectors; omega)) x)
        (fun h => by simp at h)
      have h2 := Expr.eval_gain (b := j) (e := e) hhom (tg := fun i => if h : i < j then p.gain t i else 1)
        (tv := fun y => t (p.mats.length + y)) hcg (fun y => (ht _).le) (fun y => p.ev μ W (.g y) x)
        (fun y => p.ev μ W (.v y) x) μ.κ (p.seedAt μ (p.moments μ W) (p.exec μ W x))
        (p.seedAt μ (p.moments μ W) (p.exec μ W x))
      exact h1.trans h2
    rw [hge, hge, Prog.gain, hk]
    dsimp only
    simp only [hev, linear_mul]
    rw [linear_blk_scale]
    ring

/-- A forward G-var's limit mean square is positive: its pivot times its own Gaussian coordinate. -/
theorem Prog.forward_ms_pos {p : Prog} {μ : Model} (hU : p.unshared = true) (hG : p.gaussFwd = true)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {j : ℕ} (hj : j < p.forward) :
    0 < ∫ ξ, coord ((p.denote μ).row (p.denote μ).K ξ) (p.gStage μ j) ^ 2 ∂(stdPi (p.denote μ).K) := by
  have hs : p.vectors μ + j < p.vectors μ + p.forward := by omega
  have hK : p.vectors μ + j < (p.denote μ).K := by
    have := Prog.unshared_forward hU
    show p.vectors μ + j < p.horizon μ
    unfold Prog.horizon
    omega
  have hst : p.gStage μ j = p.vectors μ + j := by simp [Prog.gStage, hj]
  have hpos := Prog.pivot_pos hU hG hκ _ hs
  set k0 : Fin (p.denote μ).K := ⟨_, hK⟩
  set c := (p.denote μ).pivotStar (p.vectors μ + j)
  have key : ∀ ξ : Fin (p.denote μ).K → ℝ, coord ((p.denote μ).row (p.denote μ).K ξ) (p.gStage μ j) ^ 2 =
      (c * ∑ k, (Pi.single k0 1 : Fin (p.denote μ).K → ℝ) k * ξ k) *
        (c * ∑ k, (Pi.single k0 1 : Fin (p.denote μ).K → ℝ) k * ξ k) := by
    intro ξ
    rw [hst, Spec.coord_row _ (Prog.fresh hU hs)]
    simp [coord, hK, sq, Pi.single_apply, k0]
    rfl
  simp only [key]
  exact integral_sq_lin_pos (F := id) continuous_id (fun x => by simp) (by simp)
    hpos.ne' ⟨k0, by simp⟩

/-- The compiled value of a forward tensor is its row's map, at the first row for it. -/
theorem Prog.val_forward {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (t : String) (x : Fin n) {r : Row}
    (h : p.rows.find? (fun r => r.tensor == t && !r.backward) = some r) :
    p.val μ W t false x = p.ev μ W r.expr x := by
  have e : (fun r : Row => r.tensor == t && r.backward == false) = fun r => r.tensor == t && !r.backward := by
    funext r
    simp
  unfold Prog.val
  rw [e, h]
  rfl

/-- The compiled op `g.out`'s row, if `limitOps` marks the op: a forward G-var of a homogeneous chain. -/
theorem limitOps_row {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c)[i]? = some true) :
    p.unshared = true ∧ p.kinkFree = true ∧ ∃ g r j, c.ops[i]? = some g ∧
      p.rows.find? (fun r => r.tensor == g.out && !r.backward) = some r ∧ r.expr = .g j ∧ j < p.forward ∧
      p.homog j = true := by
  have hrow : (limitOps c)[i]? = some true := hi
  simp only [limitOps, limitStatus, hc] at hrow
  split_ifs at hrow with hup
  · simp only [Bool.and_eq_true] at hup
    refine ⟨hup.1, hup.2, ?_⟩
    simp only [Except.toOption, Option.getD_some, List.getElem?_map, Option.map_eq_some_iff] at hrow
    obtain ⟨g, hg, hf⟩ := hrow
    rcases hfind : p.rows.find? (fun r => r.tensor == g.out && !r.backward) with _ | r
    · simp [hfind] at hf
    · obtain ⟨tn, bw, ex⟩ := r
      rw [hfind] at hf
      cases ex <;> simp at hf
      rename_i j
      exact ⟨g, ⟨tn, bw, .g j⟩, j, hg, hfind, rfl, hf.1, hf.2⟩
  · simp [Except.toOption, List.getElem?_replicate] at hrow

/-- **A forward row at a limit op**: if `limitOps` marks op `i` of a certificate that compiles to `p`, then for nonzero
    base constants and a continuous loss gradient, the compiled value of its output has a mean square converging, at
    any rate ideal, to a positive limit (the master theorem's, `Prog.rows_converge`). -/
theorem limitOps_sound {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c)[i]? = some true)
    (μ : Model) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ g, c.ops[i]? = some g ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val μ W g.out false x ^ 2) / n) L := by
  obtain ⟨hU, hK, g, r, j, hg, hfind, hrx, hj, -⟩ := limitOps_row hc hi
  have hG : p.gaussFwd = true := by
    simp only [Prog.kinkFree, Bool.and_eq_true] at hK
    exact hK.1.1.1
  have hr : r ∈ p.rows := List.mem_of_find?_eq_some hfind
  have conv := Prog.rows_converge p μ hI hℓ (Prog.noKink hU hK hκ) (Prog.pivots hU hG hκ hI) hr
  rw [hrx] at conv
  refine ⟨g, hg, _, Prog.forward_ms_pos hU hG hκ hj, ?_⟩
  have key : (fun (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) => (∑ x, p.val μ W g.out false x ^ 2) / n) =
      fun n W => (∑ x, p.rowMap μ (.g j) (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).moment (p.denote μ).K b n W)
        ((p.denote μ).rows (p.denote μ).K n W x) ^ 2) / n := by
    funext n W
    have hv : ∀ x, p.val μ W g.out false x = p.ev μ W (.g j) x := fun x => by
      rw [Prog.val_forward W _ x hfind, hrx]
    simp only [hv]
    rfl
  rw [key]
  exact conv

/-- **The homogeneous chain's lift**: with each matrix's draw (and each initial column's) scaled entrywise by a positive
    factor `t`, the compiled value of a marked op's output is its gain (the product of the factors along its chain:
    `Prog.gain`) times the unscaled one, at every width, draw and coordinate. The chain is one path: `Expr.homog`
    admits no sum, so each G-var reads one earlier G-var or one column. -/
theorem limitOps_gauge {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c)[i]? = some true)
    (μ : Model) {t : ℕ → ℝ} (ht : ∀ q, 0 < t q) :
    ∃ g j, c.ops[i]? = some g ∧ j < p.forward ∧ ∀ (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) (x : Fin n),
      p.val μ (fun w => t w.1 * W w) g.out false x = p.gain t j * p.val μ W g.out false x := by
  obtain ⟨-, -, g, r, j, hg, hfind, hrx, hj, hh⟩ := limitOps_row hc hi
  refine ⟨g, j, hg, hj, fun n W x => ?_⟩
  have hv : ∀ W' : Idx (p.matrices μ) n → ℝ, p.val μ W' g.out false x = p.ev μ W' (.g j) x := fun W' => by
    rw [Prog.val_forward W' _ x hfind, hrx]
  rw [hv, hv]
  exact Prog.ev_gain ht (compile_good c p hc) hj hh W x

end TensorEngine.Core.Netsor
