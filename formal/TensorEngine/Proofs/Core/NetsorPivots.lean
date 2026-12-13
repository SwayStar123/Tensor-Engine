/- The master theorem's two premises for a compiled program (`Core/Netsor.lean`'s `unshared`, `gaussFwd`, `kinkFree`
   checks): the pivots (`Prog.pivots`) and no relu VJP at a kink (`Prog.noKink`). With no earlier use of its matrix,
   a vector or forward stage's limit row is its pivot times its own Gaussian coordinate, so the pivot is positive, a
   Gaussian pre-activation is a nonzero linear form of the row (null at 0) and a readout moment stage's input is 0. -/
import TensorEngine.Proofs.Core.NetsorDenote
import TensorEngine.Proofs.Programs.Chol
import TensorEngine.Proofs.Programs.Defs
import TensorEngine.Proofs.Programs.Degenerate.Defs
import TensorEngine.Proofs.Programs.GS
import TensorEngine.Proofs.Programs.GaussianGrowth
import TensorEngine.Proofs.Programs.General.Algebra
import TensorEngine.Proofs.Programs.General.X.Base
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.General.X.MDefs
import TensorEngine.Proofs.Programs.General.X.MPivot
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.NonSmooth.Dir
import TensorEngine.Proofs.Programs.Rate.Defs
import TensorEngine.Proofs.Programs.Resampling.Spec

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate

variable {p : Prog} {μ : Model}



theorem Prog.unshared_forward (h : p.unshared = true) : p.forward ≤ p.instrs.length := by
  simp only [Prog.unshared, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1

theorem Prog.unshared_mat (h : p.unshared = true) (k : ℕ) (hk : k < p.instrs.length) :
    p.instrs[k].mat < p.mats.length := by
  simp only [Prog.unshared, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  exact h.1.2 _ (List.getElem_mem hk)

theorem Prog.unshared_sep (h : p.unshared = true) {i j : ℕ} (hi : i < p.instrs.length) (hj : j < p.instrs.length)
    (hij : i < j) (hm : p.instrs[i].mat = p.instrs[j].mat) : i < p.forward ∧ p.forward ≤ j := by
  simp only [Prog.unshared, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies] at h
  have := h.2 ⟨i, hi⟩ ⟨j, hj⟩
  simpa [hij, hm] using this




theorem Prog.denote_none {a : ℕ} (h : p.instrAt μ a = none) :
    (p.denote μ).σ a = 1 ∧ (p.denote μ).tr a = false ∧
    (∀ m u : Fin a → ℝ, (p.denote μ).φ a m u = if a < p.vectors μ then 1 else 0) ∧
    ((p.denote μ).mat a : ℕ) = if a < p.vectors μ then p.mats.length + a else p.mats.length + p.vectors μ := by
  simp [Prog.denote, h]

theorem Prog.denote_some {a : ℕ} {i : Instr} (h : p.instrAt μ a = some i) :
    (p.denote μ).σ a = μ.κ i.scale ∧ (p.denote μ).tr a = i.tr ∧
    (∀ m u : Fin a → ℝ, (p.denote μ).φ a m u = p.rowMap μ i.input m u) ∧
    ((p.denote μ).mat a : ℕ) = i.mat % p.matrices μ := by
  simp [Prog.denote, h]

theorem Prog.instrAt_vec {a : ℕ} (h : a < p.vectors μ) : p.instrAt μ a = none := by
  simp [Prog.instrAt, h]

theorem Prog.instrAt_fwd {a : ℕ} (h1 : p.vectors μ ≤ a) (h2 : a < p.vectors μ + p.forward) :
    p.instrAt μ a = p.instrs[a - p.vectors μ]? := by
  simp [Prog.instrAt, show ¬ a < p.vectors μ by omega, h2]

theorem Prog.instrAt_mom {a : ℕ} (h1 : p.vectors μ + p.forward ≤ a) (h2 : a < p.vectors μ + p.forward + μ.dOut) :
    p.instrAt μ a = none := by
  simp [Prog.instrAt, show ¬ a < p.vectors μ by omega, show ¬ a < p.vectors μ + p.forward by omega, h2]

theorem Prog.instrAt_bwd {a : ℕ} (h : p.vectors μ + p.forward + μ.dOut ≤ a) :
    p.instrAt μ a = p.instrs[a - p.vectors μ - μ.dOut]? := by
  simp [Prog.instrAt, show ¬ a < p.vectors μ by omega, show ¬ a < p.vectors μ + p.forward by omega,
    show ¬ a < p.vectors μ + p.forward + μ.dOut by omega]



/-- The limit row of a stage with no earlier use of its matrix: its G-var is its pivot times its own coordinate. -/
theorem Spec.row_fresh {M : ℕ} (S : Spec M) {s a : ℕ} (hs : s < a) (hf : ∀ t < s, S.mat t ≠ S.mat s)
    (ξ : Fin a → ℝ) : S.row a ξ ⟨s, hs⟩ = S.pivotStar s * ξ ⟨s, hs⟩ := by
  have h1 := zG_stage S.mat S.tr S.σ S.φ S.ψ (K := S.K) (Nat.succ_le_of_lt hs) ξ (Fin.last s)
  have hc : (Fin.castLE (Nat.succ_le_of_lt hs) (Fin.last s) : Fin a) = ⟨s, hs⟩ := Fin.ext rfl
  rw [hc] at h1
  change zG S.mat S.tr S.σ S.φ a (thetaStarG S.mat S.tr S.σ S.φ S.ψ S.K a) ξ ⟨s, hs⟩ = _
  rw [h1]
  set e : Fin (s + 1) → ℝ := fun i => ξ (Fin.castLE (Nat.succ_le_of_lt hs) i) with he
  set θ := thetaStarG S.mat S.tr S.σ S.φ S.ψ S.K (s + 1) with hθ
  have hz : zG S.mat S.tr S.σ S.φ (s + 1) θ e (Fin.last s)
      = newG S.mat S.tr θ (stG S.mat S.tr S.σ S.φ s (restP θ) (Fin.init e)) (eg e) := by
    simp only [zG, stG, Fin.snoc_last]
    rfl
  rw [hz]
  have hsame : ∀ t : Fin s, ¬ cls S.mat S.tr t = cls S.mat S.tr s := fun t h =>
    hf t t.isLt (Fin.ext (((cls_eq_iff S.mat S.tr).1 h).1 ▸ rfl))
  have hopp : ∀ t : Fin s, ¬ cls S.mat S.tr t = oppClass S.mat S.tr s := fun t h =>
    hf t t.isLt (Fin.ext (((cls_eq_opp_iff S.mat S.tr).1 h).1 ▸ rfl))
  simp only [newG, aRow, hsame, hopp, ite_false, Finset.sum_const_zero, zero_add, add_zero, sub_zero]
  have hp : pg θ 0 s s = S.pivotStar s := pg_star_own_chol S.mat S.tr S.σ S.ψ (Nat.lt_succ_self s) le_rfl
  rw [hp]
  congr 1
  simp [eg, he]



theorem Expr.leaves_valid {np nv b : ℕ} {e : Expr} {l : List Expr} (h : e.leaves np nv b = some l) :
    l ≠ [] ∧ ∀ x ∈ l, (∃ j < b, x = .g j) ∨ ∃ q < np, ∃ i < nv, x = .mul (.c q) (.v i) := by
  fun_induction Expr.leaves np nv b e generalizing l with
  | case1 j hj =>
    cases h
    simp [hj]
  | case2 j hj => simp at h
  | case3 q i hq =>
    cases h
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hq
    simp [hq]
  | case4 q i hq => simp at h
  | case5 x y l1 l2 h1 h2 ih1 ih2 =>
    cases h
    obtain ⟨n1, v1⟩ := ih1 h2
    obtain ⟨-, v2⟩ := ih2 h1
    refine ⟨by simp [n1], fun z hz => ?_⟩
    rcases List.mem_append.1 hz with hz | hz
    exacts [v1 z hz, v2 z hz]
  | _ => simp at h

theorem Expr.leaves_eval {np nv b : ℕ} {G V C : ℕ → ℝ} {s : ℝ} {e : Expr} {l : List Expr}
    (h : e.leaves np nv b = some l) : e.eval G V C s = (l.map fun x => x.eval G V C s).sum := by
  fun_induction Expr.leaves np nv b e generalizing l with
  | case1 j hj =>
    cases h
    simp [Expr.eval]
  | case3 q i hq =>
    cases h
    simp [Expr.eval]
  | case5 x y l1 l2 h1 h2 ih1 ih2 =>
    cases h
    simp [Expr.eval, ih1 h2, ih2 h1]
  | _ => simp at h

/-- The coordinate a leaf reads. -/
def Expr.crd (g : ℕ → ℕ) : Expr → ℕ
  | .g j => g j
  | .mul _ (.v i) => i
  | _ => 0

/-- The coefficient of a leaf's coordinate in its Gaussian limit. -/
def Expr.coef (g : ℕ → ℕ) (ℓ κ : ℕ → ℝ) : Expr → ℝ
  | .g j => ℓ (g j)
  | .mul (.c q) (.v i) => κ q * ℓ i
  | _ => 0

theorem sum_coord_mul {a : ℕ} (ξ : Fin a → ℝ) {α : Type*} (l : List α) (c : α → ℕ) (r : α → ℝ)
    (hc : ∀ x ∈ l, c x < a) :
    ∑ k : Fin a, (l.map fun x => if c x = k.val then r x else 0).sum * ξ k =
      (l.map fun x => r x * coord ξ (c x)).sum := by
  induction l with
  | nil => simp
  | cons x t ih =>
    have hx := hc x (by simp)
    simp only [List.map_cons, List.sum_cons, add_mul, Finset.sum_add_distrib]
    rw [ih fun y hy => hc y (by simp [hy])]
    congr 1
    rw [Finset.sum_eq_single ⟨c x, hx⟩]
    · simp [coord, hx]
    · intro k _ hk
      simp [Ne.symm (Fin.val_ne_of_ne hk)]
    · simp

theorem Expr.gauss_lin {a np nv b : ℕ} {e : Expr} (he : e.gauss np nv b = true) (g : ℕ → ℕ) (ℓ κ : ℕ → ℝ)
    (hκ : ∀ q < np, κ q ≠ 0) (hj : ∀ j < b, g j < a ∧ ℓ (g j) ≠ 0) (hi : ∀ i < nv, i < a ∧ ℓ i ≠ 0)
    (hgg : ∀ j < b, ∀ j' < b, g j = g j' → j = j') (hgi : ∀ j < b, ∀ i < nv, g j ≠ i)
    (U : (Fin a → ℝ) → ℕ → ℝ) (hU : ∀ ξ c, (c < nv ∨ ∃ j < b, g j = c) → U ξ c = ℓ c * coord ξ c) :
    ∃ w : Fin a → ℝ, (∃ k, w k ≠ 0) ∧
      ∀ (ξ : Fin a → ℝ) (s : ℝ), e.eval (fun j => U ξ (g j)) (U ξ) κ s = ∑ k, w k * ξ k := by
  unfold Expr.gauss at he
  split at he
  · rename_i l hl
    obtain ⟨hne, hv⟩ := Expr.leaves_valid hl
    have hkey := of_decide_eq_true he
    have hcrd : ∀ x ∈ l, Expr.crd g x < a ∧ Expr.coef g ℓ κ x ≠ 0 := by
      intro x hx
      rcases hv x hx with ⟨j, hjb, rfl⟩ | ⟨q, hq, i, hiv, rfl⟩
      · exact hj j hjb
      · exact ⟨(hi i hiv).1, mul_ne_zero (hκ q hq) (hi i hiv).2⟩
    have hinj : (l.map (Expr.crd g)).Nodup := by
      rw [List.Nodup, List.pairwise_map] at hkey ⊢
      refine hkey.imp_of_mem fun {x y} hx hy hxy h => hxy ?_
      rcases hv x hx with ⟨j, hjb, rfl⟩ | ⟨q, hq, i, hiv, rfl⟩ <;>
        rcases hv y hy with ⟨j', hjb', rfl⟩ | ⟨q', hq', i', hiv', rfl⟩
      · simp [Expr.crd] at h
        simp [Expr.key, hgg j hjb j' hjb' h]
      · exact absurd h (hgi j hjb i' hiv')
      · exact absurd h.symm (hgi j' hjb' i hiv)
      · simp [Expr.crd] at h
        simp [Expr.key, h]
    have hev : ∀ ξ s, ∀ x ∈ l, x.eval (fun j => U ξ (g j)) (U ξ) κ s = Expr.coef g ℓ κ x * coord ξ (Expr.crd g x) := by
      intro ξ s x hx
      rcases hv x hx with ⟨j, hjb, rfl⟩ | ⟨q, hq, i, hiv, rfl⟩
      · simp [Expr.eval, Expr.crd, Expr.coef, hU ξ (g j) (Or.inr ⟨j, hjb, rfl⟩)]
      · simp [Expr.eval, Expr.crd, Expr.coef, hU ξ i (Or.inl hiv), mul_assoc]
    refine ⟨fun k => (l.map fun x => if Expr.crd g x = k.val then Expr.coef g ℓ κ x else 0).sum, ?_, fun ξ s => ?_⟩
    · obtain ⟨x0, t, rfl⟩ := List.exists_cons_of_ne_nil hne
      obtain ⟨hlt, hc0⟩ := hcrd x0 (by simp)
      refine ⟨⟨Expr.crd g x0, hlt⟩, ?_⟩
      have ht : ∀ y ∈ t, Expr.crd g y ≠ Expr.crd g x0 := fun y hy =>
        fun h => (List.nodup_cons.1 hinj).1 (List.mem_map.2 ⟨y, hy, h⟩)
      simp only [List.map_cons, List.sum_cons, ite_true]
      rw [List.sum_eq_zero fun z hz => ?_, add_zero]
      · exact hc0
      · obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hz
        simp [ht y hy]
    · rw [Expr.leaves_eval hl, sum_coord_mul ξ l (Expr.crd g) (Expr.coef g ℓ κ) fun x hx => (hcrd x hx).1]
      exact congrArg List.sum (List.map_congr_left fun x hx => hev ξ s x hx)
  · exact absurd he (by simp)

/-- A program with every relu VJP at a Gaussian pre-activation reads no kink at almost every row. -/
theorem Expr.ae_not_kinked {a np nv b : ℕ} (g : ℕ → ℕ) (ℓ κ : ℕ → ℝ) (hκ : ∀ q < np, κ q ≠ 0)
    (hj : ∀ j < b, g j < a ∧ ℓ (g j) ≠ 0) (hi : ∀ i < nv, i < a ∧ ℓ i ≠ 0)
    (hgg : ∀ j < b, ∀ j' < b, g j = g j' → j = j') (hgi : ∀ j < b, ∀ i < nv, g j ≠ i)
    (U : (Fin a → ℝ) → ℕ → ℝ) (hU : ∀ ξ c, (c < nv ∨ ∃ j < b, g j = c) → U ξ c = ℓ c * coord ξ c)
    (s : (Fin a → ℝ) → ℝ) :
    ∀ e : Expr, e.kinkFree np nv b = true → ∀ᵐ ξ ∂(stdPi a), ¬ e.Kinked (fun j => U ξ (g j)) (U ξ) κ (s ξ) := by
  intro e
  induction e with
  | g j => exact fun _ => ae_of_all _ fun ξ h => h
  | v i => exact fun _ => ae_of_all _ fun ξ h => h
  | c q => exact fun _ => ae_of_all _ fun ξ h => h
  | seed => exact fun _ => ae_of_all _ fun ξ h => h
  | act k e ih => exact fun h => ih (by simpa [Expr.kinkFree] using h)
  | add x y ihx ihy =>
    intro h
    simp only [Expr.kinkFree, Bool.and_eq_true] at h
    filter_upwards [ihx h.1, ihy h.2] with ξ h1 h2
    simp [Expr.Kinked, h1, h2]
  | mul x y ihx ihy =>
    intro h
    simp only [Expr.kinkFree, Bool.and_eq_true] at h
    filter_upwards [ihx h.1, ihy h.2] with ξ h1 h2
    simp [Expr.Kinked, h1, h2]
  | vjp k dy x ihd ihx =>
    intro h
    simp only [Expr.kinkFree, Bool.and_eq_true] at h
    obtain ⟨⟨hd, hx⟩, hk⟩ := h
    have h3 : ∀ᵐ ξ ∂(stdPi a), k = .relu → x.eval (fun j => U ξ (g j)) (U ξ) κ (s ξ) ≠ 0 := by
      cases k with
      | relu =>
        obtain ⟨w, hw, hev⟩ := Expr.gauss_lin hk g ℓ κ hκ hj hi hgg hgi U hU
        rw [ae_iff]
        refine measure_mono_null (fun ξ hξ => ?_) (NonSmooth.stdPi_lin_null (X := w) hw)
        simp only [Set.mem_ofPred_eq, not_forall, not_not] at hξ ⊢
        rw [← hev ξ (s ξ)]
        exact hξ.2
      | tanh => exact ae_of_all _ fun ξ h => absurd h (by simp)
      | silu => exact ae_of_all _ fun ξ h => absurd h (by simp)
    filter_upwards [ihd hd, ihx hx, h3] with ξ h1 h2 h4
    simp only [Expr.Kinked, not_or]
    exact ⟨h1, h2, fun h5 => h4 h5.1 h5.2⟩



theorem Kernel.fn_one_ne (k : Kernel) : k.fn 1 ≠ 0 := by
  cases k
  · simp [Kernel.fn]
  · simp only [Kernel.fn, Ops.tanhAct_real]
    rw [Real.tanh_eq_sinh_div_cosh]
    exact (div_pos (Real.sinh_pos_iff.2 one_pos) (Real.cosh_pos 1)).ne'
  · simp only [Kernel.fn, Ops.silu_real]
    exact mul_ne_zero one_ne_zero (Real.sigmoid_pos 1).ne'

/-- A Gaussian linear form through a map with linear growth has a positive second moment. -/
theorem integral_sq_lin_pos {a : ℕ} {F : ℝ → ℝ} (hF : Continuous F) (hb : ∀ x, |F x| ≤ 1 + |x|) (h1 : F 1 ≠ 0)
    {c : ℝ} (hc : c ≠ 0) {w : Fin a → ℝ} (hw : ∃ k, w k ≠ 0) :
    0 < ∫ ξ, (c * F (∑ k, w k * ξ k)) * (c * F (∑ k, w k * ξ k)) ∂(stdPi a) := by
  obtain ⟨k0, hk0⟩ := hw
  have hX : Continuous fun ξ : Fin a → ℝ => ∑ k, w k * ξ k :=
    continuous_finsetSum _ fun k _ => continuous_const.mul (continuous_apply k)
  have hf : Continuous fun ξ : Fin a → ℝ => c * F (∑ k, w k * ξ k) := continuous_const.mul (hF.comp hX)
  have hint : Integrable (fun ξ : Fin a → ℝ => (c * F (∑ k, w k * ξ k)) * (c * F (∑ k, w k * ξ k))) (stdPi a) := by
    refine integrable_stdPi_of_growth (hf.mul hf).aestronglyMeasurable
      (C := (|c| * (1 + ∑ k, |w k|)) ^ 2) (r := 2) fun ξ => ?_
    have hξ := norm_nonneg ξ
    have hXb : |∑ k, w k * ξ k| ≤ (∑ k, |w k|) * ‖ξ‖ := by
      calc |∑ k, w k * ξ k| ≤ ∑ k, |w k * ξ k| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ k, |w k| * ‖ξ‖ := Finset.sum_le_sum fun k _ => by
            rw [abs_mul]
            exact mul_le_mul_of_nonneg_left (by simpa using norm_le_pi_norm ξ k) (abs_nonneg _)
        _ = (∑ k, |w k|) * ‖ξ‖ := (Finset.sum_mul _ _ _).symm
    have hW : 0 ≤ ∑ k, |w k| := Finset.sum_nonneg fun k _ => abs_nonneg _
    have hfb : |c * F (∑ k, w k * ξ k)| ≤ |c| * (1 + ∑ k, |w k|) * (1 + ‖ξ‖) := by
      rw [abs_mul]
      calc |c| * |F (∑ k, w k * ξ k)| ≤ |c| * (1 + (∑ k, |w k|) * ‖ξ‖) :=
            mul_le_mul_of_nonneg_left ((hb _).trans (by linarith)) (abs_nonneg _)
        _ ≤ |c| * (1 + ∑ k, |w k|) * (1 + ‖ξ‖) := by
            rw [mul_assoc]
            refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
            nlinarith [mul_nonneg hW hξ]
    rw [abs_mul]
    calc |c * F (∑ k, w k * ξ k)| * |c * F (∑ k, w k * ξ k)|
        ≤ (|c| * (1 + ∑ k, |w k|) * (1 + ‖ξ‖)) * (|c| * (1 + ∑ k, |w k|) * (1 + ‖ξ‖)) :=
          mul_le_mul hfb hfb (abs_nonneg _) (by positivity)
      _ = (|c| * (1 + ∑ k, |w k|)) ^ 2 * (1 + ‖ξ‖) ^ 2 := by ring
  have := isOpenPosMeasure_stdPi a
  refine integral_pos_of_integrable_nonneg_nonzero (x := Pi.single k0 (w k0)⁻¹) (hf.mul hf) hint
    (fun ξ => mul_self_nonneg _) ?_
  have h1' : ∑ k, w k * (Pi.single k0 (w k0)⁻¹ : Fin a → ℝ) k = 1 := by
    simp [Pi.single_apply, hk0]
  simp only [h1']
  exact mul_ne_zero (mul_ne_zero hc h1) (mul_ne_zero hc h1)



theorem Spec.coord_row {M : ℕ} (S : Spec M) {s : ℕ} (hf : ∀ t < s, S.mat t ≠ S.mat s) (a : ℕ) (ξ : Fin a → ℝ) :
    coord (S.row a ξ) s = S.pivotStar s * coord ξ s := by
  by_cases hs : s < a
  · simp [coord, hs, Spec.row_fresh S hs hf ξ]
  · simp [coord, hs]

theorem Prog.matrices_gt : p.mats.length < p.matrices μ := by
  simp [Prog.matrices]

theorem Prog.fwd_stage (hU : p.unshared = true) {k : ℕ} (hk : k < p.forward) :
    ∃ h : k < p.instrs.length, p.instrAt μ (p.vectors μ + k) = some p.instrs[k] ∧
      ((p.denote μ).mat (p.vectors μ + k) : ℕ) = p.instrs[k].mat := by
  have hl : k < p.instrs.length := hk.trans_le (Prog.unshared_forward hU)
  have hi : p.instrAt μ (p.vectors μ + k) = some p.instrs[k] := by
    rw [Prog.instrAt_fwd (by omega) (by omega), Nat.add_sub_cancel_left, List.getElem?_eq_getElem hl]
  refine ⟨hl, hi, ?_⟩
  rw [(Prog.denote_some hi).2.2.2]
  exact Nat.mod_eq_of_lt ((Prog.unshared_mat hU k hl).trans Prog.matrices_gt)

theorem Prog.vec_stage {a : ℕ} (ha : a < p.vectors μ) :
    (p.denote μ).σ a = 1 ∧ (∀ m u : Fin a → ℝ, (p.denote μ).φ a m u = 1) ∧
      ((p.denote μ).mat a : ℕ) = p.mats.length + a := by
  obtain ⟨h1, -, h3, h4⟩ := Prog.denote_none (Prog.instrAt_vec (p := p) (μ := μ) ha)
  exact ⟨h1, fun m u => by simp [h3, ha], by simp [h4, ha]⟩

/-- No earlier stage shares the matrix of a vector or forward stage. -/
theorem Prog.fresh (hU : p.unshared = true) {s : ℕ} (hs : s < p.vectors μ + p.forward) :
    ∀ t < s, (p.denote μ).mat t ≠ (p.denote μ).mat s := by
  intro t ht h
  have h' := congrArg Fin.val h
  by_cases hsv : s < p.vectors μ
  · rw [(Prog.vec_stage hsv).2.2, (Prog.vec_stage (ht.trans hsv)).2.2] at h'
    omega
  · obtain ⟨k, rfl⟩ : ∃ k, s = p.vectors μ + k := ⟨s - p.vectors μ, by omega⟩
    obtain ⟨hl, -, hm⟩ := Prog.fwd_stage (μ := μ) hU (show k < p.forward by omega)
    rw [hm] at h'
    have hlt := Prog.unshared_mat hU k hl
    by_cases htv : t < p.vectors μ
    · rw [(Prog.vec_stage htv).2.2] at h'
      omega
    · obtain ⟨k', rfl⟩ : ∃ k', t = p.vectors μ + k' := ⟨t - p.vectors μ, by omega⟩
      obtain ⟨hl', -, hm'⟩ := Prog.fwd_stage (μ := μ) hU (show k' < p.forward by omega)
      rw [hm'] at h'
      have := Prog.unshared_sep hU hl' hl (by omega) h'
      omega



theorem Expr.pre_cases {np nv b : ℕ} {e : Expr} (h : e.pre np nv b = true) :
    (∃ k x, e = .act k x ∧ x.gauss np nv b = true) ∨ e.gauss np nv b = true := by
  unfold Expr.pre at h
  split at h
  · rename_i k x
    exact Or.inl ⟨k, x, rfl, h⟩
  · exact Or.inr h

/-- The gauss-reading data of a forward stage's pre-activation: its limit is a nonzero Gaussian linear form. -/
theorem Prog.fwd_lin (hU : p.unshared = true) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {k : ℕ}
    (ih : ∀ t < p.vectors μ + k, 0 < (p.denote μ).pivotStar t) (hk : k < p.forward) {e : Expr}
    (he : e.gauss p.params.length p.vecs.length k = true) (s : ℕ) (hs : s = p.vectors μ + k) :
    ∃ w : Fin s → ℝ, (∃ j, w j ≠ 0) ∧ ∀ (ξ : Fin s → ℝ) (s0 : ℝ),
      e.eval (fun j => coord ((p.denote μ).row s ξ) (p.gStage μ j)) (coord ((p.denote μ).row s ξ)) μ.κ s0 =
        ∑ j, w j * ξ j := by
  have hV : p.vecs.length ≤ p.vectors μ := by simp [Prog.vectors]
  have hg : ∀ j < k, p.gStage μ j = p.vectors μ + j := fun j hj => by
    simp [Prog.gStage, show j < p.forward by omega]
  have hgl : ∀ j < k, p.gStage μ j < s ∧ p.vectors μ ≤ p.gStage μ j := fun j hj => by
    rw [hg j hj]
    omega
  refine Expr.gauss_lin (a := s) (np := p.params.length) (nv := p.vecs.length) (b := k) he (p.gStage μ)
    (p.denote μ).pivotStar μ.κ hκ
    (fun j hj => ⟨(hgl j hj).1, (ih _ ((hgl j hj).1.trans_eq hs)).ne'⟩) (fun i hi => ⟨by omega, (ih i (by omega)).ne'⟩)
    (fun j hj j' hj' h => by
      rw [hg j hj, hg j' hj'] at h
      omega)
    (fun j hj i hi => (lt_of_lt_of_le (lt_of_lt_of_le hi hV) (hgl j hj).2).ne')
    (fun ξ c => coord ((p.denote μ).row s ξ) c) (fun ξ c hc => ?_)
  refine Spec.coord_row _ (fun t ht => Prog.fresh (μ := μ) hU (s := c) ?_ t ht) s ξ
  rcases hc with hc | ⟨j, hj, rfl⟩
  · omega
  · rw [hg j hj]
    omega


/-- The forward and vector stages' pivots are positive: the first use of a fresh matrix reads a Gaussian input. -/
theorem Prog.pivot_pos (hU : p.unshared = true) (hG : p.gaussFwd = true) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) :
    ∀ s, s < p.vectors μ + p.forward → 0 < (p.denote μ).pivotStar s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs
  have hf := Prog.fresh (μ := μ) hU hs
  have hcls : ∀ t < s, cls (p.denote μ).mat (p.denote μ).tr t ≠ cls (p.denote μ).mat (p.denote μ).tr s :=
    fun t ht h => hf t ht ((cls_eq_iff _ _).1 h).1
  have hpiv : (p.denote μ).pivotStar s = √(gramG (p.denote μ).mat (p.denote μ).tr (p.denote μ).σ (p.denote μ).φ s
      ((p.denote μ).star s) s s) := cholRec_first _ _ hcls
  rw [hpiv]
  refine Real.sqrt_pos.2 ?_
  unfold gramG
  by_cases hsv : s < p.vectors μ
  · obtain ⟨h1, h2, -⟩ := Prog.vec_stage hsv
    have : ∀ ξ : Fin s → ℝ, inpM (p.denote μ).σ (p.denote μ).φ ((p.denote μ).star s) s s
        (zG (p.denote μ).mat (p.denote μ).tr (p.denote μ).σ (p.denote μ).φ s ((p.denote μ).star s) ξ) = 1 := by
      intro ξ
      simp [inpM, h1, h2]
    simp [this]
  · obtain ⟨k, rfl⟩ : ∃ k, s = p.vectors μ + k := ⟨s - p.vectors μ, by omega⟩
    have hk : k < p.forward := by omega
    obtain ⟨hl, hi, -⟩ := Prog.fwd_stage (μ := μ) hU hk
    obtain ⟨hσ, -, hφ, -⟩ := Prog.denote_some hi
    have hpre : p.instrs[k].scale < p.params.length ∧ (p.instrs[k]).input.pre p.params.length p.vecs.length k = true := by
      simp only [Prog.gaussFwd, List.all_eq_true, List.mem_finRange, true_implies] at hG
      simpa [show ¬ p.forward ≤ k by omega] using hG ⟨k, hl⟩
    have hinp : ∀ ξ : Fin (p.vectors μ + k) → ℝ, inpM (p.denote μ).σ (p.denote μ).φ ((p.denote μ).star (p.vectors μ + k))
        (p.vectors μ + k) (p.vectors μ + k) (zG (p.denote μ).mat (p.denote μ).tr (p.denote μ).σ (p.denote μ).φ
          (p.vectors μ + k) ((p.denote μ).star (p.vectors μ + k)) ξ) = μ.κ p.instrs[k].scale *
        (p.instrs[k].input.eval (fun j => coord ((p.denote μ).row (p.vectors μ + k) ξ) (p.gStage μ j))
          (coord ((p.denote μ).row (p.vectors μ + k) ξ)) μ.κ
          (p.seedAt μ (fun b : Fin (p.vectors μ + k) => pg ((p.denote μ).star (p.vectors μ + k)) 4 b b)
            ((p.denote μ).row (p.vectors μ + k) ξ))) := by
      intro ξ
      simp only [inpM, le_refl, ↓reduceDIte, hσ, hφ]
      rfl
    have hc : μ.κ p.instrs[k].scale ≠ 0 := hκ _ hpre.1
    rcases Expr.pre_cases hpre.2 with ⟨kk, x, hx, hxg⟩ | hxg
    · obtain ⟨w, hw, hev⟩ := Prog.fwd_lin hU hκ (fun t ht => ih t ht (by omega)) hk hxg _ rfl
      have := integral_sq_lin_pos (kk.fn_continuous) (kk.fn_abs) (kk.fn_one_ne) hc hw
      refine lt_of_lt_of_eq this (integral_congr_ae (ae_of_all _ fun ξ => ?_))
      simp only [hinp, hx, Expr.eval, hev]
    · obtain ⟨w, hw, hev⟩ := Prog.fwd_lin hU hκ (fun t ht => ih t ht (by omega)) hk hxg _ rfl
      have := integral_sq_lin_pos (F := id) continuous_id (fun x => by simp) one_ne_zero hc hw
      refine lt_of_lt_of_eq this (integral_congr_ae (ae_of_all _ fun ξ => ?_))
      simp only [hinp, hev, id]



theorem Expr.not_kinked_of_vjpFree {g v c : ℕ → ℝ} {s : ℝ} : ∀ {e : Expr}, e.vjpFree = true → ¬ e.Kinked g v c s
  | .g _, _ => id
  | .v _, _ => id
  | .c _, _ => id
  | .seed, _ => id
  | .act _ e, h => Expr.not_kinked_of_vjpFree (e := e) (by simpa [Expr.vjpFree] using h)
  | .add x y, h => by
    simp only [Expr.vjpFree, Bool.and_eq_true] at h
    simp [Expr.Kinked, Expr.not_kinked_of_vjpFree h.1, Expr.not_kinked_of_vjpFree h.2]
  | .mul x y, h => by
    simp only [Expr.vjpFree, Bool.and_eq_true] at h
    simp [Expr.Kinked, Expr.not_kinked_of_vjpFree h.1, Expr.not_kinked_of_vjpFree h.2]
  | .vjp .., h => by simp [Expr.vjpFree] at h

/-- The kink-free expressions read no kink at almost every row of a stage that has all the stages they read. -/
theorem Prog.ae_not_kinked (hU : p.unshared = true) (hG : p.gaussFwd = true) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {a b : ℕ}
    (hb : b ≤ p.forward) (hba : ∀ j < b, p.gStage μ j < a) (hva : p.vecs.length ≤ a) {e : Expr}
    (he : e.kinkFree p.params.length p.vecs.length b = true) (s : (Fin a → ℝ) → ℝ) :
    ∀ᵐ ξ ∂(stdPi a), ¬ e.Kinked (fun j => coord ((p.denote μ).row a ξ) (p.gStage μ j))
      (coord ((p.denote μ).row a ξ)) μ.κ (s ξ) := by
  have hV : p.vecs.length ≤ p.vectors μ := by simp [Prog.vectors]
  have hg : ∀ j < b, p.gStage μ j = p.vectors μ + j := fun j hj => by
    simp [Prog.gStage, show j < p.forward by omega]
  have hgl : ∀ j < b, p.gStage μ j < p.vectors μ + p.forward ∧ p.vectors μ ≤ p.gStage μ j := fun j hj => by
    rw [hg j hj]
    omega
  refine Expr.ae_not_kinked (a := a) (np := p.params.length) (nv := p.vecs.length) (b := b) (p.gStage μ)
    (p.denote μ).pivotStar μ.κ hκ
    (fun j hj => ⟨hba j hj, (Prog.pivot_pos hU hG hκ _ (hgl j hj).1).ne'⟩)
    (fun i hi => ⟨by omega, (Prog.pivot_pos hU hG hκ i (by omega)).ne'⟩)
    (fun j hj j' hj' h => by
      rw [hg j hj, hg j' hj'] at h
      omega)
    (fun j hj i hi => (lt_of_lt_of_le (lt_of_lt_of_le hi hV) (hgl j hj).2).ne')
    (fun ξ c => coord ((p.denote μ).row a ξ) c) (fun ξ c hc => ?_) s e he
  refine Spec.coord_row _ (fun t ht => Prog.fresh (μ := μ) hU (s := c) ?_ t ht) a ξ
  rcases hc with hc | ⟨j, hj, rfl⟩
  · omega
  · rw [hg j hj]
    omega

/-- A compiled program with every relu VJP at a Gaussian pre-activation reads no kink in the limit. -/
theorem Prog.noKink (hU : p.unshared = true) (hK : p.kinkFree = true) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) : p.NoKink μ := by
  simp only [Prog.kinkFree, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies] at hK
  obtain ⟨⟨⟨hG, hro⟩, hins⟩, hrows⟩ := hK
  have hfl := Prog.unshared_forward hU
  have hV : p.vecs.length ≤ p.vectors μ := by simp [Prog.vectors]
  refine ⟨fun a ha i hi => ?_, fun b _ => ae_of_all _ fun ξ => Expr.not_kinked_of_vjpFree hro, fun r hr => ?_⟩
  · by_cases hav : a < p.vectors μ
    · rw [Prog.instrAt_vec hav] at hi
      cases hi
    by_cases haf : a < p.vectors μ + p.forward
    · rw [Prog.instrAt_fwd (by omega) haf, List.getElem?_eq_some_iff] at hi
      obtain ⟨hl, rfl⟩ := hi
      have h1 := hins ⟨a - p.vectors μ, hl⟩
      simp only at h1
      rw [Nat.min_eq_left (by omega)] at h1
      refine Prog.ae_not_kinked hU hG hκ (b := a - p.vectors μ) (by omega) (fun j hj => ?_) (by omega) h1 _
      simp [Prog.gStage, show j < p.forward by omega]
      omega
    by_cases ham : a < p.vectors μ + p.forward + μ.dOut
    · rw [Prog.instrAt_mom (by omega) ham] at hi
      cases hi
    · rw [Prog.instrAt_bwd (by omega), List.getElem?_eq_some_iff] at hi
      obtain ⟨hl, rfl⟩ := hi
      have h1 := hins ⟨a - p.vectors μ - μ.dOut, hl⟩
      simp only at h1
      rw [Nat.min_eq_right (by omega)] at h1
      refine Prog.ae_not_kinked hU hG hκ (b := p.forward) le_rfl (fun j hj => ?_) (by omega) h1 _
      simp [Prog.gStage, hj]
      omega
  · have hK : p.vecs.length ≤ (p.denote μ).K := by
      simp only [Prog.denote, Prog.horizon, Prog.vectors]
      omega
    refine Prog.ae_not_kinked hU hG hκ le_rfl (fun j hj => ?_) hK (hrows r hr) _
    simp [Prog.gStage, Prog.denote, Prog.horizon, hj]
    omega


/-- A row of the Gram matrix that vanishes leaves a zero pivot. -/
theorem cholRec_row_zero {N : ℕ} (c : ℕ → Fin N) (Γ : ℕ → ℕ → ℝ) (k : ℕ) (h : ∀ t, Γ k t = 0) :
    cholRec c Γ k k = 0 := by
  have hl : ∀ s < k, cholRec c Γ k s = 0 := by
    intro s
    induction s using Nat.strong_induction_on with
    | _ s ih =>
    intro hsk
    by_cases hm : c s = c k
    · rw [cholRec_lt_same c Γ hsk hm, h s, Finset.sum_eq_zero fun t _ => by
        simp [ih t t.isLt (t.isLt.trans hsk)]]
      simp
    · exact cholRec_lt_ne c Γ hsk hm
  rw [cholRec_diag, h k, Finset.sum_eq_zero fun t _ => by simp [hl t t.isLt]]
  simp

theorem Prog.mom_stage {a : ℕ} (h1 : p.vectors μ + p.forward ≤ a) (h2 : a < p.vectors μ + p.forward + μ.dOut) :
    (∀ m u : Fin a → ℝ, (p.denote μ).φ a m u = 0) ∧ ((p.denote μ).mat a : ℕ) = p.mats.length + p.vectors μ := by
  obtain ⟨-, -, h3, h4⟩ := Prog.denote_none (Prog.instrAt_mom (p := p) (μ := μ) h1 h2)
  exact ⟨fun m u => by simp [h3, show ¬ a < p.vectors μ by omega], by simp [h4, show ¬ a < p.vectors μ by omega]⟩

theorem Prog.bwd_stage (hU : p.unshared = true) {a : ℕ} (h1 : p.vectors μ + p.forward + μ.dOut ≤ a)
    (h2 : a < (p.denote μ).K) :
    ∃ h : a - p.vectors μ - μ.dOut < p.instrs.length,
      ((p.denote μ).mat a : ℕ) = p.instrs[a - p.vectors μ - μ.dOut].mat := by
  have hl : a - p.vectors μ - μ.dOut < p.instrs.length := by
    simp only [Prog.denote, Prog.horizon] at h2
    omega
  have hi : p.instrAt μ a = some p.instrs[a - p.vectors μ - μ.dOut] := by
    rw [Prog.instrAt_bwd h1, List.getElem?_eq_getElem hl]
  refine ⟨hl, ?_⟩
  rw [(Prog.denote_some hi).2.2.2]
  exact Nat.mod_eq_of_lt ((Prog.unshared_mat hU _ hl).trans Prog.matrices_gt)

/-- A readout moment stage's input is zero, so its empirical pivot is. -/
theorem Prog.empPivot_mom {a : ℕ} (h1 : p.vectors μ + p.forward ≤ a) (h2 : a < p.vectors μ + p.forward + μ.dOut)
    (n : ℕ) (Ws : Idx (p.matrices μ) n → ℝ) : (p.denote μ).pivot n a Ws = 0 := by
  obtain ⟨hφ, -⟩ := Prog.mom_stage h1 h2
  refine cholRec_row_zero _ _ a fun t => ?_
  have hx : xin (xM (p.denote μ).σ (p.denote μ).φ (p.denote μ).ψ) (gvarsT (p.denote μ).mat (p.denote μ).tr
      (xM (p.denote μ).σ (p.denote μ).φ (p.denote μ).ψ) n a Ws) a = 0 := by
    unfold xin
    simp only [le_refl, ↓reduceDIte]
    funext j
    simp [xM, hφ]
  simp only [empGram_eq_ip, hx, ip_zero_left]

/-- **The pivots premise of the master theorem for a compiled program**: every pivot a later use of the same matrix
    divides by is nonzero in the limit, or (a readout moment's stage) zero at every width. -/
theorem Prog.pivots (hU : p.unshared = true) (hG : p.gaussFwd = true) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) : (p.denote μ).pivots I (p.denote μ).K := by
  intro u j huj hjK hu hmat
  have h' := congrArg Fin.val hmat
  by_cases huv : u < p.vectors μ
  · exfalso
    rw [(Prog.vec_stage huv).2.2] at h'
    by_cases hjv : j < p.vectors μ
    · rw [(Prog.vec_stage hjv).2.2] at h'
      omega
    by_cases hjf : j < p.vectors μ + p.forward
    · obtain ⟨hl, -, hm⟩ := Prog.fwd_stage (μ := μ) hU (show j - p.vectors μ < p.forward by omega)
      rw [show p.vectors μ + (j - p.vectors μ) = j by omega] at hm
      have := Prog.unshared_mat hU _ hl
      omega
    by_cases hjm : j < p.vectors μ + p.forward + μ.dOut
    · rw [(Prog.mom_stage (by omega) hjm).2] at h'
      omega
    · obtain ⟨hl, hm⟩ := Prog.bwd_stage (μ := μ) hU (by omega) hjK
      rw [hm] at h'
      have := Prog.unshared_mat hU _ hl
      omega
  by_cases huf : u < p.vectors μ + p.forward
  · exact Or.inl (Prog.pivot_pos hU hG hκ u huf).ne'
  by_cases hum : u < p.vectors μ + p.forward + μ.dOut
  · right
    have : (fun n => matsLaw (p.matrices μ) n {Ws | (p.denote μ).pivot n u Ws ≠ 0}) = fun _ => 0 := by
      funext n
      simp [Prog.empPivot_mom (by omega) hum]
    rw [this]
    exact hI.zero
  · exfalso
    obtain ⟨hl, hm⟩ := Prog.bwd_stage (μ := μ) hU (by omega) hu
    obtain ⟨hl', hm'⟩ := Prog.bwd_stage (μ := μ) hU (by omega) hjK
    rw [hm, hm'] at h'
    have := Prog.unshared_sep hU hl hl' (by omega) h'
    omega


end TensorEngine.Core.Netsor
