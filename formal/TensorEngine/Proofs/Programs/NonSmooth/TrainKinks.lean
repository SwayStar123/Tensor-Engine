/- No atoms at the kinks of the relu T-step program (round 3, NonSmooth, instance C(2)): the preactivations h1_s and
   h2_r of the limit row map have no atom at 0, by Fubini over one Gaussian coordinate.
   * h2_r = Z_(fIdx r) − η Σ_(r'<r) ⟨x1_r', x1_r⟩ δh2_r', the sum reading coordinates before fIdx r only: affine in
     ξ_(fIdx r) with slope the pivot of the forward use of W at step r (`h2F_shift`).
   * h1_(s+1) = h1_s − η δx1_s relu'(h1_s), δx1_s affine in ξ_(bIdx s) with slope the pivot of the transposed use at
     step s, h1_s not reading that coordinate (`h1F_shift`): on {h1_s > 0} affine with slope −η L ≠ 0, on {h1_s < 0}
     equal to h1_s ≠ 0, and {h1_s = 0} is null by induction (h1_0 = ξ_0).
   The pivots are those that `NonDegenerateG` provides (uses of W used again later), plus the last forward use of W
   (a hypothesis, needed only for the moments ⟨δh2_r, δh2_T⟩ of the last block). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MlpT
import TensorEngine.Proofs.Programs.NonSmooth.TrainEval

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

/-- The diagonal parameter of the limit at a later stage is the pivot. -/
lemma pg_star_pivot {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {K k m : ℕ} (hkm : k < m) :
    pg (thetaStarG mat tr σ φ ψ K m) 0 k k
      = cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k := by
  rw [pg_thetaStarGM_stage mat tr σ φ ψ (Nat.succ_le_of_lt hkm) 0 (Nat.lt_succ_self k) (Nat.lt_succ_self k)]
  show pg (growP (thetaStarG mat tr σ φ ψ K k) _) 0 k k = _
  rw [pg_growP_new _ _ 0 (Nat.lt_succ_self k)]
  rfl

variable {dl : ℝ → ℝ} (hl : Lip dl) (η : ℝ) (T : ℕ)

/-- The evaluation point of the program at stage a (moments, G-vars of the limit row map). -/
abbrev ptT (a : ℕ) (ξ : Fin a → ℝ) : Fin (a + a) → ℝ :=
  Fin.append (fun b : Fin a => pg (tTh Ops.relu heav dl η T a) 4 b b)
    (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) a (tTh Ops.relu heav dl η T a) ξ)

include hl

lemma measurable_tPhi_relu : ∀ a (m : Fin a → ℝ), Measurable (tPhi Ops.relu heav dl η T a m) := by
  rw [← pwFun_tPhiE]
  exact measurable_pwFun (tPhiE_wf_of η T hl)

lemma measurable_ptT (a : ℕ) : Measurable (ptT η T (dl := dl) a) := by
  refine (continuous_append_right _).measurable.comp (measurable_pi_iff.2 fun c => ?_)
  exact measurable_stG _ _ _ _ (measurable_tPhi_relu hl η T) a _ c 0

lemma measurable_h1_row (a s : ℕ) :
    Measurable fun ξ => h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) s := by
  have e : (fun ξ => h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) s)
      = fun ξ => (h1E η T a s).eval (ptT η T (dl := dl) a ξ) := funext fun ξ => (eval_h1E η T a _ _ s).symm
  rw [e]
  exact (PExpr.measurable_eval _ (wf_h1E η T a s)).comp (measurable_ptT hl η T a)

lemma measurable_h2_row (a r : ℕ) :
    Measurable fun ξ => h2F Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) r := by
  have e : (fun ξ => h2F Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) r)
      = fun ξ => (h2E dl η T a r).eval (ptT η T (dl := dl) a ξ) := funext fun ξ => (eval_h2E dl η T a _ _ r).symm
  rw [e]
  exact (PExpr.measurable_eval _ (wf_h2E hl η T a r)).comp (measurable_ptT hl η T a)

/-- **h2_r has no atom at 0** when the forward use of W at step r has a nonzero pivot. -/
lemma null_h2 {a r : ℕ} (hra : fIdx T r < a) (hpiv : tPiv Ops.relu heav dl η T (fIdx T r)) :
    stdPi a {ξ | h2F Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) r = 0} = 0 := by
  set j : Fin a := ⟨fIdx T r, hra⟩
  have hL : pg (tTh Ops.relu heav dl η T a) 0 j j ≠ 0 := by
    rw [show ((j : ℕ)) = fIdx T r from rfl, pg_star_pivot _ _ _ _ _ hra]
    exact hpiv
  refine NonSmooth.stdPi_zero_null_of_affine j (measurable_h2_row hl η T a r) fun ξ => ?_
  refine ⟨pg (tTh Ops.relu heav dl η T a) 0 j j,
    h2F Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) r
      - pg (tTh Ops.relu heav dl η T a) 0 j j * ξ j, hL, fun x => ?_⟩
  rw [h2F_shift (tRow Ops.relu heav dl η T a ξ) (tRow Ops.relu heav dl η T a (Function.update ξ j x)) _ r
    (pg (tTh Ops.relu heav dl η T a) 0 j j * (x - ξ j))
    (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm) (tRow_update_self Ops.relu heav dl η T ξ j x)]
  ring

/-- **h1_s has no atom at 0** when the transposed uses of W at the steps before s have nonzero pivots. -/
lemma null_h1 (hη : η ≠ 0) {a : ℕ} (ha : 0 < a) : ∀ s, (∀ s' < s, bIdx T s' < a ∧ tPiv Ops.relu heav dl η T (bIdx T s')) →
    stdPi a {ξ | h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) s = 0} = 0 := by
  intro s
  induction s with
  | zero =>
      intro _
      set j : Fin a := ⟨0, ha⟩
      refine NonSmooth.stdPi_zero_null_of_affine j (measurable_h1_row hl η T a 0) fun ξ => ⟨1, tRow Ops.relu heav dl η T a ξ 0 - ξ j,
        one_ne_zero, fun x => ?_⟩
      simp only [h1F_zero]
      have h := tRow_update_self Ops.relu heav dl η T ξ j x
      rw [show ((j : ℕ)) = 0 from rfl, tL00 Ops.relu heav dl η T ha] at h
      rw [h]
      ring
  | succ s ih =>
      intro hp
      obtain ⟨hja, hpiv⟩ := hp s (Nat.lt_succ_self s)
      have hnull := ih fun s' hs' => hp s' (Nat.lt_succ_of_lt hs')
      set j : Fin a := ⟨bIdx T s, hja⟩
      set L := pg (tTh Ops.relu heav dl η T a) 0 j j
      have hL : L ≠ 0 := by
        rw [show L = pg (tTh Ops.relu heav dl η T a) 0 (bIdx T s) (bIdx T s) from rfl, pg_star_pivot _ _ _ _ _ hja]
        exact hpiv
      set G : (Fin a → ℝ) → ℝ := fun ξ => h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ)
        (tMom Ops.relu heav dl η T a) s with hG
      set F : (Fin a → ℝ) → ℝ := fun ξ => h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ)
        (tMom Ops.relu heav dl η T a) (s + 1) with hF
      -- G does not read ξ_j; F is affine in ξ_j with slope −η L relu'(G)
      have hGu : ∀ ξ x, G (Function.update ξ j x) = G ξ := fun ξ x =>
        (h1F_congr (tRow Ops.relu heav dl η T a ξ) _ _ s
          (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm) s le_rfl).symm
      have hFu : ∀ ξ x, F (Function.update ξ j x) = F ξ - η * (L * (x - ξ j)) * heav (G ξ) := fun ξ x =>
        h1F_shift (tRow Ops.relu heav dl η T a ξ) (tRow Ops.relu heav dl η T a (Function.update ξ j x)) _ s
          (L * (x - ξ j)) (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm)
          (tRow_update_self Ops.relu heav dl η T ξ j x)
      have hFG : ∀ ξ, G ξ ≤ 0 → F ξ = G ξ := by
        intro ξ hg
        show h1F Ops.relu heav η T _ _ (s + 1) = _
        rw [h1F_succ]
        have : heav (G ξ) = 0 := by unfold heav; rw [if_neg (not_lt.mpr hg)]
        rw [show h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) s = G ξ from rfl,
          this, mul_zero, sub_zero]
      have hmF : Measurable F := measurable_h1_row hl η T a (s + 1)
      have hmG : Measurable G := measurable_h1_row hl η T a s
      have hsub : {ξ | F ξ = 0} ⊆ {ξ | G ξ = 0} ∪ {ξ | F ξ = 0 ∧ 0 < G ξ} := by
        intro ξ hξ
        simp only [Set.mem_setOf_eq] at hξ
        rcases lt_trichotomy (G ξ) 0 with h | h | h
        · exact absurd ((hFG ξ h.le).symm.trans hξ) h.ne
        · exact Or.inl h
        · exact Or.inr ⟨hξ, h⟩
      have h2 : stdPi a {ξ | F ξ = 0 ∧ 0 < G ξ} = 0 := by
        refine NonSmooth.stdPi_null_of_affine j ((hmF (measurableSet_singleton 0)).inter (hmG measurableSet_Ioi))
          fun ξ => ?_
        by_cases hg : 0 < G ξ
        · refine ⟨-(η * L), F ξ + η * L * ξ j, neg_ne_zero.mpr (mul_ne_zero hη hL), fun x hx => ?_⟩
          · have h0 := hx.1
            rw [hFu, show heav (G ξ) = 1 from by unfold heav; rw [if_pos hg]] at h0
            linarith
        · refine ⟨1, 0, one_ne_zero, fun x hx => ?_⟩
          have := hx.2
          rw [hGu] at this
          exact absurd this hg
      exact measure_mono_null hsub (measure_union_null hnull h2)

end TensorEngine.Programs.GenX.NonSmooth
