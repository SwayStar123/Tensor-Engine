import TensorEngine.Proofs.BorelFeedback.VarDim.ConstantRigidity
import TensorEngine.Proofs.BorelFeedback.VarDim.RetainedProjection
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCore

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k j : ℕ}
variable {P : Program C M L} {p : Scales} {q : StagePolicy L}

private lemma embed_clip_window {dead : Set ℕ} {b : Coefficients L}
    (hb : P.toProgram.Causal b K) (hk : k ≤ K) (t : Row L)
    (u : Row (Fintype.card ↑(P.pos p k))) (v : Row (Fintype.card ↑(P.deadAt p dead k))) :
    P.embed p dead b k (clipScalars P.toProgram k t) u v = P.embed p dead b k t u v := by
  funext i
  have he : b i (clipScalars P.toProgram k t) = b i t :=
    hb i.val (i.isLt.trans_le hk) _ _ (fun j hj => by
      change (if P.time j ≤ k then t j else 0) = t j
      exact if_pos (hj.trans i.isLt.le))
  simp only [Program.embed, rebuildRow,he]

lemma lifted_window_embed {dead : Set ℕ} {b : Coefficients L}
    (hb : P.toProgram.Causal b K) (hj : j ≤ k) (hk : k ≤ K) {f : Row j × Row L → ℝ}
    (hC : ∀ u t, f (u,clipScalars P.toProgram j t) = f (u,t)) :
    let g := selectedPrefix (P.pos p j) (P.pos p k)
    let v := selectedPrefix (P.deadAt p dead j) (P.deadAt p dead k)
    let t := clipScalars P.toProgram j
    (fun x : (Row (Fintype.card ↑(P.pos p k)) × Row (Fintype.card ↑(P.deadAt p dead k))) × Row L =>
      f (GenX.restrRow hj (P.embed p dead b k x.2 x.1.1 x.1.2),x.2)) =
    fun x => f (P.embed p dead b j (t x.2) (g x.1.1) (v x.1.2), t x.2) := by
  dsimp only
  funext x
  let w := P.embed p dead b k x.2 x.1.1 x.1.2
  have hp : pick (P.pos p k) w = x.1.1 := pick_window_embed_pos x.2 x.1.1 x.1.2
  have hd : pick (P.deadAt p dead k) w = x.1.2 := pick_window_embed_dead x.2 x.1.1 x.1.2
  have hw : w = P.embed p dead b k x.2 (pick (P.pos p k) w) (pick (P.deadAt p dead k) w) := by rw [hp,hd]
  have hR := window_restrRow_embed_of_eq hj w x.2 hw
  dsimp only at hR
  rw [← selectedPrefix_pick hj (P.pos p j) (P.pos p k)
    (fun i hi => by simpa [Program.pos, positiveSlots] using hi),
    ← selectedPrefix_pick hj (P.deadAt p dead j) (P.deadAt p dead k)
      (fun i hi => by simpa [Program.deadAt, zeroSlots] using hi),hp,hd] at hR
  change f (GenX.restrRow hj w,x.2) = _
  rw [hR,
    embed_clip_window hb (hj.trans hk),hC]

/-- Lift an earlier causally available test through compatible positive, dead and scalar projections. -/
lemma lifted_window_osc {dead : Set ℕ} {b : Coefficients L}
    (hB : P.jointBorel K) (hb : P.toProgram.Causal b K) (hj : j ≤ k) (hk : k ≤ K)
    {f : Row j × Row L → ℝ} (hf : P.osc p dead b f)
    (hC : ∀ u t, f (u,clipScalars P.toProgram j t) = f (u,t)) :
    P.osc p dead b (fun x : Row k × Row L => f (GenX.restrRow hj x.1,x.2)) := by
  let g := selectedPrefix (P.pos p j) (P.pos p k)
  let v := selectedPrefix (P.deadAt p dead j) (P.deadAt p dead k)
  let t := clipScalars P.toProgram j
  have hnorm (x : Row L) : ‖t x - (P.pop p j).θ‖ ≤ ‖x - (P.pop p k).θ‖ := by
    rw [← population_clipScalars p hj]
    exact norm_clipScalars_sub_le P.toProgram j x (P.pop p k).θ
  have hh := h2b_projection g.continuous.measurable (selectedPrefix_norm_le _ _)
    (reducedLaw_window_prefix hB hj hk) v (selectedPrefix_opNorm_le _ _)
    (surrogate_prefix_commutes (dead := dead) hj) (continuous_clipScalars P.toProgram j).measurable
    (population_clipScalars p hj) hnorm hf.2
  refine ⟨hf.1.comp (((GenX.measurable_restrRow hj).comp measurable_fst).prodMk measurable_snd),?_⟩
  rw [lifted_window_embed (p := p) (dead := dead) hb hj hk hC]
  exact hh

/-- Every earlier gate inherits oscillation after being lifted to the current row prefix. -/
lemma lifted_window_gate_admitted (h : Valid P p q K) (hk : k < K) (a : ℕ) :
    Admitted P p q (gateAt P a (k := k)) := by
  by_cases ha : a ≤ k
  · have hB := valid_jointBorel h
    have he : gateAt P a (k := k) = fun x => P.gate a (GenX.restrRow ha x.1) x.2 := by
      funext x
      exact dite_eq_left ha
    have hC (u : Row a) (t : Row L) :
        P.gate a u (clipScalars P.toProgram a t) = P.gate a u t :=
      input_clipScalars P.toProgram a (P.mask (P.inputClass a) u) t
    rw [he]
    cases q with
    | restricted =>
      exact lifted_window_osc hB (fun _ _ _ _ _ => rfl) ha hk.le (h.2.1 a (ha.trans_lt hk)) hC
    | hybrid dead b =>
      exact lifted_window_osc hB h.1.causal ha hk.le (h.2.1 a (ha.trans_lt hk)) hC
  · have he : gateAt P a (k := k) = fun _ => 0 := by funext x; simp [gateAt,ha]
    rw [he]
    cases q with
    | restricted => exact ⟨measurable_const,oscillation_const _ 0⟩
    | hybrid dead b => exact ⟨measurable_const,oscillation_const _ 0⟩

end TensorEngine.BorelFeedback.VarDim
