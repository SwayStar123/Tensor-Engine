import Mathlib.Topology.Connected.Clopen
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor
import TensorEngine.Proofs.BorelFeedback.VarDim.ConstantRigidity
import TensorEngine.Proofs.BorelFeedback.VarDim.RankData

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}

private lemma clopen_same_membership {X : Type*} [TopologicalSpace X] [PreconnectedSpace X]
    {S : Set X} (h : IsClopen S) (a b : X) : a ∈ S ↔ b ∈ S := by
  rcases isClopen_iff.1 h with hz | hz <;> simp [hz]

/-- On a connected reference family, local fixed-law rank continuity and the uniform zero
    identities pin down the null sets, the retained indices, and the singular regressions. -/
lemma rigid_constant_on_connected (P : Program C M L) {α : Type*} [TopologicalSpace α]
    {G : Set α} (p : α → Scales) (hG : IsPreconnected G) (h : ∀ x ∈ G, ConstantHyp P (p x) K)
    (hθ : ContinuousOn (fun x => (P.pop (p x) K).θ) G) : Rigid P G p K := by
  classical
  let : PreconnectedSpace G := isPreconnected_iff_preconnectedSpace.1 hG
  let pop (a : G) (k : ℕ) := (P.pop (p a.val) k).law
  let piv (a : G) (k : ℕ) := P.pivot (p a.val) k
  let keep (a : G) (k : ℕ) := P.keep (p a.val) k
  let coef (a : G) (k : ℕ) := P.coef (p a.val) k
  let T (k : ℕ) : Prop :=
    (∀ j ≤ k, ∀ x y : G, SameNull (pop x j) (pop y j)) ∧
    ∀ j < k, ∀ x y : G, keep x j = keep y j ∧
      (piv x j = 0 ↔ piv y j = 0) ∧ (piv x j = 0 → coef x j = coef y j)
  have hθ' (j : ℕ) (hj : j ≤ K) : Continuous (fun x : G => (P.pop (p x.val) j).θ) := by
    have hh : Continuous (fun x : G => (P.pop (p x.val) K).θ) :=
      continuousOn_iff_continuous_restrict.1 hθ
    have he : (fun x : G => (P.pop (p x.val) j).θ) =
        fun x : G => clipScalars P.toProgram j (P.pop (p x.val) K).θ :=
      funext fun x => (population_clipScalars (P := P) (p x.val) hj).symm
    rw [he]
    exact (continuous_clipScalars P.toProgram j).comp hh
  have hT : ∀ k ≤ K, T k := by
    intro k
    induction k with
    | zero =>
      intro _
      refine ⟨?_,fun j hj => (Nat.not_lt_zero j hj).elim⟩
      intro j hj x y
      have hj' : j = 0 := Nat.eq_zero_of_le_zero hj
      subst j
      exact ⟨Measure.AbsolutelyContinuous.rfl,Measure.AbsolutelyContinuous.rfl⟩
    | succ k ih =>
      intro hk
      have hk' : k < K := hk
      obtain ⟨hprev,hOld⟩ := ih hk'.le
      have hkeep (a b : G) : keep a k = keep b k := by
        funext w
        ext j
        have ha := h a.val a.property
        have hb := h b.val b.property
        change j ∈ P.keep (p a.val) k w ↔ j ∈ P.keep (p b.val) k w
        rw [mem_keep_iff_positive (constant_jointBorel ha) (fun i hi => constant_frozen_growth ha hi) hk',
          mem_keep_iff_positive (constant_jointBorel hb) (fun i hi => constant_frozen_growth hb hi) hk']
        have hp (x : G) : (0 : ℝ) ≤ piv x j := integral_nonneg fun _ => sq_nonneg _
        refine ⟨fun ⟨hj,hw,hp'⟩ => ⟨hj,hw,?_⟩,fun ⟨hj,hw,hp'⟩ => ⟨hj,hw,?_⟩⟩
        · exact lt_of_le_of_ne (hp b) (fun he => hp'.ne' ((hOld j hj a b).2.1.2 he.symm))
        · exact lt_of_le_of_ne (hp a) (fun he => hp'.ne' ((hOld j hj a b).2.1.1 he.symm))
      have hzeroNear (a : G) (hz : piv a k = 0) :
          ∀ᶠ b in 𝓝 a, piv b k = 0 ∧ coef a k = coef b k := by
        obtain ⟨r,hr,hR⟩ := constant_zero_near_center (h a.val a.property) hk' hz
        have hn := ((hθ' k hk'.le).continuousAt (x := a)).eventually
          (Metric.ball_mem_nhds ((P.pop (p a.val) k).θ) hr)
        filter_upwards [hn] with b hb
        have hd : ‖(P.pop (p b.val) k).θ - (P.pop (p a.val) k).θ‖ < r := by
          simpa only [Metric.mem_ball,dist_eq_norm] using hb
        exact hR _ (h b.val b.property) (hprev k le_rfl a b)
          (congrFun (hkeep a b) _) hd.le
      have hposNear (a : G) (hp : 0 < piv a k) :
          ∀ᶠ b in 𝓝 a, 0 < piv b k := by
        obtain ⟨r,hr,hR⟩ := constant_positive_near_center (h a.val a.property) hk' hp
        have hn := ((hθ' k hk'.le).continuousAt (x := a)).eventually
          (Metric.ball_mem_nhds ((P.pop (p a.val) k).θ) hr)
        filter_upwards [hn] with b hb
        have hd : ‖(P.pop (p b.val) k).θ - (P.pop (p a.val) k).θ‖ < r := by
          simpa only [Metric.mem_ball,dist_eq_norm] using hb
        exact hR _ (h b.val b.property) (hprev k le_rfl a b)
          (congrFun (hkeep a b) _) hd.le
      let Z : Set G := {x | piv x k = 0}
      have hOpen : IsOpen Z := isOpen_iff_mem_nhds.2 fun a ha => (hzeroNear a ha).mono fun _ hb => hb.1
      have hComp : IsOpen Zᶜ := isOpen_iff_mem_nhds.2 fun a ha =>
        (hposNear a (lt_of_le_of_ne (integral_nonneg fun _ => sq_nonneg _) (Ne.symm ha))).mono
          (fun _ hb => hb.ne')
      have hCl : IsClopen Z := ⟨by simpa only [compl_compl] using hComp.isClosed_compl,hOpen⟩
      have hz (a b : G) : piv a k = 0 ↔ piv b k = 0 :=
        clopen_same_membership hCl a b
      have hcoef (a b : G) (ha : piv a k = 0) : coef a k = coef b k := by
        let W : Set G := {x | coef a k = coef x k}
        have hW (x : G) : ∀ᶠ y in 𝓝 x, coef x k = coef y k :=
          (hzeroNear x ((hz a x).1 ha)).mono fun _ hy => hy.2
        have hOpen : IsOpen W := isOpen_iff_mem_nhds.2 fun x hx =>
          (hW x).mono (fun _ hy => hx.trans hy)
        have hComp : IsOpen Wᶜ := isOpen_iff_mem_nhds.2 fun x hx =>
          (hW x).mono (fun _ hy he => hx (he.trans hy.symm))
        have hCl' : IsClopen W := ⟨by simpa only [compl_compl] using hComp.isClosed_compl,hOpen⟩
        exact (clopen_same_membership hCl' a b).1 rfl
      refine ⟨?_,?_⟩
      · intro j hj a b
        rcases Nat.lt_or_eq_of_le hj with hlt | rfl
        · exact hprev j (Nat.lt_succ_iff.1 hlt) a b
        · exact constant_population_sameNull_succ (h a.val a.property) (h b.val b.property) hk'
            (hprev k le_rfl a b) (hz a b) (fun hz => ⟨congrFun (hkeep a b) _, hcoef a b hz⟩)
      · intro j hj a b
        rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hlt | rfl
        · exact hOld j hlt a b
        · exact ⟨hkeep a b,hz a b,hcoef a b⟩
  intro a ha b hb
  let a' : G := ⟨a,ha⟩
  let b' : G := ⟨b,hb⟩
  obtain ⟨hp,hk⟩ := hT K le_rfl
  refine ⟨fun j hj => ⟨hp j hj a' b',fun c => same_null_map (hp j hj a' b') (measurable_mask (P := P) c)⟩,?_⟩
  intro j hj
  obtain ⟨he,hz,hc⟩ := hk j hj a' b'
  exact ⟨congrFun he,hz,hc⟩

end TensorEngine.BorelFeedback.VarDim
