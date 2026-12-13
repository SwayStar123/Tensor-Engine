/- The master theorem at an op's forward row (`Core/NetsorLimit.lean`'s `limitOps`): a compiled program's forward G-var
   has a limit mean square that is positive, so the certificate checker may read it through the limit law, with
   Gaussian initial draws, in place of the forward independence premises. -/
import TensorEngine.Proofs.Core.NetsorPivots
import TensorEngine.Core.NetsorLimit

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate TensorEngine.Core.Cert

/-- A homogeneous map scales with its G-vars and initial vectors. -/
theorem Expr.eval_homog {b : ℕ} {e : Expr} (h : e.homog b = true) {t : ℝ} (ht : 0 < t) (g v c : ℕ → ℝ)
    (s : ℝ) :
    e.eval (fun j => t * g j) (fun i => t * v i) c s = t * e.eval g v c s := by
  induction e with
  | g j => rfl
  | v i => simp [Expr.homog] at h
  | c p => simp [Expr.homog] at h
  | seed => simp [Expr.homog] at h
  | vjp k dy x _ _ => simp [Expr.homog] at h
  | add x y _ _ => simp [Expr.homog] at h
  | mul x y _ _ =>
    cases x <;> cases y <;> simp [Expr.homog] at h
    simp only [Expr.eval]
    ring
  | act k e ih =>
    cases k <;> simp [Expr.homog] at h
    simp only [Expr.eval, Kernel.fn, Ops.relu_real, ih h]
    rw [← mul_zero t, ← mul_max_of_nonneg _ _ ht.le]
    simp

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

/-- **A forward row at a limit op**: if `limitOps` marks op `i` of a certificate that compiles to `p`, then for nonzero
    base constants, a row of `p` for its output, not a gradient, has a mean square converging, at any rate ideal, to a
    positive limit (the master theorem's, `Prog.rows_converge`). The model's loss gradient is constant 0: forward rows
    do not read it. -/
theorem limitOps_sound {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c)[i]? = some true)
    (μ : Model) (hμ : μ.loss = fun _ _ => 0) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ g, c.ops[i]? = some g ∧ ∃ r ∈ p.rows, r.tensor = g.out ∧ r.backward = false ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ))
        (fun n W => (∑ k, p.rowMap μ r.expr
          (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).moment (p.denote μ).K b n W)
          ((p.denote μ).rows (p.denote μ).K n W k) ^ 2) / n) L := by
  have hrow : (limitOps c)[i]? = some true := hi
  simp only [limitOps, hc] at hrow
  split_ifs at hrow with hup
  · simp only [Bool.and_eq_true] at hup
    obtain ⟨hU, hK⟩ := hup
    simp only [List.getElem?_map, Option.map_eq_some_iff] at hrow
    obtain ⟨g, hg, hf⟩ := hrow
    simp only [List.any_eq_true, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true'] at hf
    obtain ⟨r, hr, ⟨ht, hb⟩, hx⟩ := hf
    have hG : p.gaussFwd = true := by
      simp only [Prog.kinkFree, Bool.and_eq_true] at hK
      exact hK.1.1.1
    refine ⟨g, hg, r, hr, ht, hb, ?_⟩
    revert hx
    rcases hrx : r.expr with _ | _ | _ | _ | _ | _ | _ | _ <;> simp only [Bool.false_eq_true, false_implies]
    intro hx
    have hj : _ < p.forward := of_decide_eq_true (Bool.and_eq_true_iff.1 hx).1
    have hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q := by
      rw [hμ]
      exact continuous_const
    have conv := Prog.rows_converge p μ hI hℓ (Prog.noKink hU hK hκ) (Prog.pivots hU hG hκ hI) hr
    rw [hrx] at conv
    exact ⟨_, Prog.forward_ms_pos hU hG hκ hj, conv⟩
  · simp [List.getElem?_replicate] at hrow

end TensorEngine.Core.Netsor
