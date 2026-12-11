-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.PLClamp
import TensorEngine.Proofs.Programs.Measurable.PLLimit
import TensorEngine.Proofs.Programs.Outer.Vstat

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- Interface to Yang's scalar/row recursion for arbitrary scalar scheduling. -/
structure YangOutput (K L : ℕ) where
  row : Row K → Row K
  scalar : Row L
  gate : (a : ℕ) → Row a → ℝ

/-- The Yang population algorithm is built by causal scalar integration with the existing frozen zG. -/
def Program.yangStage : (k : ℕ) → YangOutput k L
  | 0 => ⟨fun _ => Fin.elim0, fun l => P.scalars 0 (fun b f => f (read (Fin.elim0 : Row 0) (P.stage b))) l, fun _ _ => 0⟩
  | k + 1 =>
    let gate := fun a (u : Row a) =>
      if a = k then P.φ a (u, read (yangStage k).scalar (count L P.stage a))
      else (yangStage k).gate a u
    let row := Programs.zG P.mat P.tr 1 gate (k + 1)
      (Programs.thetaStarG P.mat P.tr 1 gate (k + 1) (k + 1))
    ⟨row, fun l => P.scalars (k + 1)
      (fun b f => ∫ z, f (read (row z) (P.stage b)) ∂stdPi (k + 1)) l, gate⟩

private lemma frozen_pl (p : ℕ) (hg : P.globalPL p) {k : ℕ} (hk : k ≤ K) :
    ∀ a, ∃ C d, Limits.PseudoLipschitz (P.frozen k a) C d := by
  intro a
  by_cases ha : a < k
  · obtain ⟨C, hC⟩ := hg.1 a (ha.trans_le hk)
    let A : Row (count L P.stage a) × Row a ≃+ Row a × Row (count L P.stage a) := AddEquiv.prodComm
    have hswap (w : Row (count L P.stage a) × Row a) : ‖A w‖ ≤ ‖w‖ := by
      change max ‖w.2‖ ‖w.1‖ ≤ max ‖w.1‖ ‖w.2‖
      rw [max_comm]
    let θ : Row (count L P.stage a) := fun l => P.star a l
    rw [P.frozen_gate_eq k a ha]
    refine ⟨|C| * (1 + 2 * ‖θ‖) ^ p, p, ?_⟩
    have he : (fun z : Row a => P.φ a (A.toAddMonoidHom (θ, z))) =
        fun z : Row a => P.φ a (z, θ) := rfl
    change Limits.PseudoLipschitz (fun z : Row a => P.φ a (z, θ)) _ _
    rw [← he]
    simpa only [abs_abs] using (hC.comp_hom A.toAddMonoidHom hswap).section θ
  · rw [P.frozen_gate_outside k a (Nat.le_of_not_lt ha)]
    exact ⟨0, 0, by simp [Limits.PseudoLipschitz]⟩

private lemma scalars_map (p : ℕ) (hg : P.globalPL p) {k : ℕ} {G : Row k → Row k}
    (hm : Measurable G) (hμ : (stdPi k).map G = P.law k) (l : ℕ) :
    P.scalars k (fun b f => ∫ z, f (read (G z) (P.stage b)) ∂stdPi k) l = P.star k l := by
  induction l using Nat.strong_induction_on with
  | h l ih =>
    rw [Program.star, Program.scalars, Program.scalars]
    by_cases hl : l < count L P.stage k
    · have ht : (fun a : Fin l => P.scalars k
          (fun b f => ∫ z, f (read (G z) (P.stage b)) ∂stdPi k) a) =
          fun a : Fin l => P.star k a := funext fun a => ih a a.isLt
      simp only [ite_eq_left hl]
      rw [ht]
      have hlL := (P.lt_count_iff.1 hl).1
      have h := hg.2 l hlL
      cases hs : P.scalar l with
      | inr f => rfl
      | inl f =>
        rw [hs] at h
        obtain ⟨C, hC⟩ := h
        have hf : Measurable (fun u : Row k => f (read u (P.stage l), fun a : Fin l => P.star k a)) :=
          hC.continuous.measurable.comp ((measurable_pi_iff.2 fun _ =>
            Measurable.measurable_eg _ _).prodMk measurable_const)
        change (∫ z, f (read (G z) (P.stage l), fun a : Fin l => P.star k a) ∂stdPi k) =
          ∫ u, f (read u (P.stage l), fun a : Fin l => P.star k a) ∂P.law k
        rw [← hμ, integral_map hm.aemeasurable hf.aestronglyMeasurable]
    · simp only [ite_eq_right hl]

private lemma yangStage_agrees (p : ℕ) (hg : P.globalPL p) (k : ℕ) (hk : k ≤ K) :
    (P.yangStage k).gate = P.frozen k ∧ Measurable (P.yangStage k).row ∧
    (stdPi k).map (P.yangStage k).row = P.law k ∧
    ∀ l : Fin L, (P.yangStage k).scalar l = P.star k l := by
  induction k with
  | zero =>
    have hm : Measurable (P.yangStage 0).row := measurable_const
    have hμ : (stdPi 0).map (P.yangStage 0).row = P.law 0 := by
      change (stdPi 0).map (fun _ => (Fin.elim0 : Row 0)) = Measure.dirac Fin.elim0
      rw [Measure.map_const, measure_univ, one_smul]
    refine ⟨rfl, hm, hμ, fun l => ?_⟩
    simpa only [Program.yangStage, integral_const, probReal_univ, one_smul] using
      scalars_map P p hg hm hμ l
  | succ k ih =>
    obtain ⟨hgk, _, _, hθ⟩ := ih (Nat.le_of_succ_le hk)
    have hcount : count L P.stage k ≤ L := by
      unfold count
      exact (Finset.card_filter_le _ _).trans_eq (Finset.card_range L)
    have hgate : (P.yangStage (k + 1)).gate = P.frozen (k + 1) := by
      funext a u
      by_cases hh : a = k
      · subst a
        rw [P.frozen_gate_eq (k + 1) k (Nat.lt_succ_self k)]
        simp only [Program.yangStage, ite_true]
        congr 1
        have he : read (P.yangStage k).scalar (count L P.stage k) =
            fun j : Fin (count L P.stage k) => P.star k j := by
          funext j
          have hj := j.isLt.trans_le hcount
          simpa only [read, eg, dite_eq_left hj] using hθ ⟨j, hj⟩
        rw [he]
      · simp only [Program.yangStage, Program.frozen, ite_eq_right hh, hgk]
    let gate := (P.yangStage (k + 1)).gate
    have hPL : ∀ a, ∃ C d, Limits.PseudoLipschitz (gate a) C d := by
      dsimp [gate]
      rw [hgate]
      exact frozen_pl P p hg hk
    have hm : Measurable (P.yangStage (k + 1)).row :=
      (Programs.continuous_zG P.mat P.tr 1 gate hPL
        (Programs.thetaStarG P.mat P.tr 1 gate (k + 1) (k + 1))).measurable
    have hμ : (stdPi (k + 1)).map (P.yangStage (k + 1)).row = P.law (k + 1) := by
      change (stdPi (k + 1)).map (Programs.zG P.mat P.tr 1 gate (k + 1)
        (Programs.thetaStarG P.mat P.tr 1 gate (k + 1) (k + 1))) = _
      change _ = Measurable.limLaw P.mat P.tr 1 (P.frozen (k + 1)) 1 (k + 1)
      rw [← hgate]
      exact (Measurable.limLaw_eq_map_zG hPL (k + 1)).symm
    exact ⟨hgate, hm, hμ, fun l => scalars_map P p hg hm hμ l⟩

/-- The referee's limit identification, using the existing frozen PL law identification. -/
lemma yang_regression_limit (p : ℕ) (hg : P.globalPL p) :
    ∀ k ≤ K, (stdPi k).map (P.yangStage k).row = P.law k ∧
      ∀ l : Fin L, (P.yangStage k).scalar l = P.star k l := by
  intro k hk
  exact (yangStage_agrees P p hg k hk).2.2

/-- P445b G9 Theorem T2 restricted to square scalar and coordinate-moment readouts. -/
def SquareG9 (p : ℕ) : Prop :=
    (∀ l : Fin L, ∀ ε > 0, Stretched (beta K p p) fun n =>
      matsLaw M n {W | ε ≤ |P.emp (P.rows K n W) l - (P.yangStage K).scalar l|}) ∧
    ∀ k < K, ∀ r > 0, Stretched (beta K p (2 * r - 1)) fun n =>
      matsLaw M n {W | (∫ z, |eg ((P.yangStage K).row z) k| ^ (2 * r) ∂stdPi K) + 1 <
        mom (2 * r) (GenX.colOf (P.rows K n W) k)}

lemma moment_yang_to_law (p : ℕ) (hp : P.globalPL p)
    (hy : (stdPi K).map (P.yangStage K).row = P.law K) (k r : ℕ) :
    (∫ z, |eg ((P.yangStage K).row z) k| ^ (2 * r) ∂stdPi K) =
      ∫ u, |eg u k| ^ (2 * r) ∂P.law K := by
  have hm := (yangStage_agrees P p hp K le_rfl).2.1
  have hf : Measurable (fun u : Row K => |eg u k| ^ (2 * r)) :=
    (Measurable.measurable_eg _ _).abs.pow_const _
  rw [← hy, integral_map hm.aemeasurable hf.aestronglyMeasurable]

end TensorEngine.Programs.RankFree
