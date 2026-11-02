/- Stage-wise facts of a well-formed piecewise program (`ProgWF`, no atom condition) for the pivot arguments of the relu
   Adam programs (`AdamRelu`, `AdamBatch`, `NormAdam`):
   * `stageRow`, `stageMom`: the stage-a limit row and stored moments (the program's `pRow`, `pMom` are these);
   * `pb_stage0`, `meas_row`, `meas_res`: the row functions and the residual of the stage-a row are measurable
     (piecewise expressions of a polynomially bounded measurable row map, no atom hypothesis);
   * `piv_stage_pw`, `piv_slope_pw`, `piv_of_resid_pos`: the pivot of an earlier use is the same at every later stage, it
     is the slope of the later row coordinate, and a use has a nonzero pivot as soon as its residual is nonzero on
     a set of positive measure (`NonSmooth.pivot_ne_pw`);
   * `pos_of_affine`, `pos_chain`: P(q_s > R) > 0 for every R along a chain of measurable quantities, from an affine
     base case and a coordinate per step that q_s ignores and after which q_(s+1) stays above R wherever q_s is
     above R + M (Fubini, `stdPi_pos_of_sections`). -/
import TensorEngine.Proofs.Programs.NonSmooth.FrozenRowsPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ)

/-- The G-var row at stage u of the horizon-K limit program, by index. -/
abbrev stageRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ :=
  eg fun i : Fin u => zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ i

/-- The stored limit moments at stage u, by index. -/
abbrev stageMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => pg (thetaStarG mat tr σ φ ψ K u) 4 b b

/-- The stored moments of a stage-k array read by index: `pg` vanishes off the array. -/
lemma eg_pg_diag {k : ℕ} (θ : ParG k) : eg (fun b : Fin k => pg θ 4 b b) = fun b => pg θ 4 b b := by
  funext b
  unfold eg
  by_cases hb : b < k
  · rw [dite_eq_left hb]
  · rw [dite_eq_right hb]
    unfold pg
    rw [dite_eq_right hb]

/-- A continuous function with two different values is not a.e. constant: {h ≠ B} has positive length. -/
lemma vol_ne_of_cont {h : ℝ → ℝ} (hc : Continuous h) {x1 x2 : ℝ} (hne : h x1 ≠ h x2) (B : ℝ) :
    volume {x : ℝ | h x - B ≠ 0} ≠ 0 := by
  intro h0
  have hae : (fun x => h x) =ᵐ[volume] fun _ => B := by
    rw [Filter.EventuallyEq, ae_iff]
    simpa [sub_eq_zero] using h0
  have h := (Continuous.ae_eq_iff_eq volume hc continuous_const).1 hae
  exact hne ((congrFun h x1).trans (congrFun h x2).symm)

/-! ### Positive-measure events along a chain -/

/-- P(q_0 > R) > 0 for every R when q_0 is affine with nonzero slope along coordinate j. -/
lemma pos_of_affine {a : ℕ} {q : (Fin a → ℝ) → ℝ} (hq : Measurable q) (j : Fin a)
    (haff : ∀ ξ, ∃ α L : ℝ, L ≠ 0 ∧ ∀ x, q (Function.update ξ j x) = α + L * x) (R : ℝ) :
    stdPi a {ξ | R < q ξ} ≠ 0 := by
  refine stdPi_pos_of_sections j (measurableSet_lt measurable_const hq) MeasurableSet.univ
    (fun _ _ => by simp) (by simp) fun ξ _ => ?_
  obtain ⟨α, L, hL, h⟩ := haff ξ
  have e : {x : ℝ | Function.update ξ j x ∈ {ξ | R < q ξ}} = {x : ℝ | 0 < L * x + (α - R)} := by
    ext x
    simp only [Set.mem_ofPred_eq, h]
    constructor <;> intro hx <;> linarith
  rw [e]
  exact volume_affine_pos_ne hL

/-- **P(q_s > R) > 0 along a chain**: q_0 has the property `h0`, and for each s with P s there is a coordinate j that q_s
    ignores and a bound M such that q_(s+1) > R along j wherever q_s > R + M. -/
lemma pos_chain {a : ℕ} {q : ℕ → (Fin a → ℝ) → ℝ} (hq : ∀ s, Measurable (q s))
    (h0 : ∀ R, stdPi a {ξ | R < q 0 ξ} ≠ 0) {P : ℕ → Prop}
    (hstep : ∀ s, P s → ∃ (j : Fin a) (M : ℝ), (∀ ξ x, q s (Function.update ξ j x) = q s ξ) ∧
      ∀ ξ x R, R + M < q s ξ → R < q (s + 1) (Function.update ξ j x)) :
    ∀ s, (∀ s' < s, P s') → ∀ R, stdPi a {ξ | R < q s ξ} ≠ 0 := by
  intro s
  induction s with
  | zero => exact fun _ => h0
  | succ s ih =>
      intro hp R
      obtain ⟨j, M, hfix, hlift⟩ := hstep s (hp s (Nat.lt_succ_self s))
      refine stdPi_pos_of_sections j (measurableSet_lt measurable_const (hq (s + 1)))
        (measurableSet_lt measurable_const (hq s)) (fun ξ x => ?_)
        (ih (fun s' hs' => hp s' (Nat.lt_succ_of_lt hs')) (R + M)) fun ξ hξ => ?_
      · simp only [Set.mem_ofPred_eq, hfix]
      · have hall : {x : ℝ | Function.update ξ j x ∈ {ξ | R < q (s + 1) ξ}} = Set.univ :=
          Set.eq_univ_of_forall fun x => hlift ξ x R hξ
        rw [hall]
        simp

variable {mat tr σ φ ψ K} (H0 : ProgWF φ ψ)
include H0

/-! ### Measurability of the stage-a rows -/

lemma pb_stageRow (a j : ℕ) : PB fun ξ : Fin a → ℝ => stageRow mat tr σ φ ψ K a ξ j := by
  by_cases hj : j < a
  · have e : (fun ξ : Fin a → ℝ => stageRow mat tr σ φ ψ K a ξ j) = fun ξ => stG mat tr σ (pwFun (eφ0 H0)) a
        (thetaStarG mat tr σ φ ψ K a) ξ ⟨j, hj⟩ 0 := by
      funext ξ
      unfold stageRow eg
      rw [pwFun_eφ0 H0]
      simp only [hj, dite_true]
      rfl
    rw [e]
    exact pb_stG mat tr σ (pwf_eφ0 H0) a (thetaStarG mat tr σ φ ψ K a) ⟨j, hj⟩ 0
  · have e : (fun ξ : Fin a → ℝ => stageRow mat tr σ φ ψ K a ξ j) = fun _ => (0 : ℝ) := by
      funext ξ
      simp [stageRow, eg, hj]
    rw [e]
    exact PB.const 0

/-- A row functional piecewise in (row, events read at the moments) at the zero measure is PB along the stage-a row. -/
lemma pb_stage0 {a : ℕ} {Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ} {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}
    (hq : PW (0 : Measure Unit) (fun _ => 0) fun v : Fin (a + a) → ℝ => q (rowV v) (Ev (rowV v) (momV v))) :
    PB fun ξ : Fin a → ℝ => q (stageRow mat tr σ φ ψ K a ξ)
      (Ev (stageRow mat tr σ φ ψ K a ξ) (stageMom mat tr σ φ ψ K a)) := by
  obtain ⟨e, hwf, -, heq⟩ := hq
  have hu : ∀ i : Fin (a + a), PB fun ξ : Fin a → ℝ =>
      (Fin.append (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b)
        (fun j : Fin a => zG mat tr σ φ a (thetaStarG mat tr σ φ ψ K a) ξ j) : Fin (a + a) → ℝ) i := by
    intro i
    refine Fin.addCases (fun b => ?_) (fun j => ?_) i
    · simp only [Fin.append_left]
      exact PB.const _
    · simp only [Fin.append_right]
      have e1 : (fun ξ : Fin a → ℝ => zG mat tr σ φ a (thetaStarG mat tr σ φ ψ K a) ξ j)
          = fun ξ => stageRow mat tr σ φ ψ K a ξ j := by
        funext ξ
        simp [stageRow, eg, j.isLt]
      rw [e1]
      exact pb_stageRow H0 a j
  have h := PB.eval (u := fun i ξ => (Fin.append (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b)
    (fun j : Fin a => zG mat tr σ φ a (thetaStarG mat tr σ φ ψ K a) ξ j) : Fin (a + a) → ℝ) i) hu e hwf
  have e2 : (fun ξ : Fin a → ℝ => e.eval fun i => (Fin.append (fun b : Fin a => pg (thetaStarG mat tr σ φ ψ K a) 4 b b)
      (fun j : Fin a => zG mat tr σ φ a (thetaStarG mat tr σ φ ψ K a) ξ j) : Fin (a + a) → ℝ) i)
      = fun ξ => q (stageRow mat tr σ φ ψ K a ξ)
        (Ev (stageRow mat tr σ φ ψ K a ξ) (stageMom mat tr σ φ ψ K a)) := by
    funext ξ
    show e.eval (Fin.append _ _) = _
    rw [heq]
    simp only [rowV_append, momV_append]
  rwa [e2] at h

lemma meas_row {a : ℕ} {Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ} {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}
    (hq : PW (0 : Measure Unit) (fun _ => 0) fun v : Fin (a + a) → ℝ => q (rowV v) (Ev (rowV v) (momV v))) :
    Measurable fun ξ : Fin a → ℝ => q (stageRow mat tr σ φ ψ K a ξ)
      (Ev (stageRow mat tr σ φ ψ K a ξ) (stageMom mat tr σ φ ψ K a)) :=
  (pb_stage0 H0 hq).1

lemma meas_res (u : ℕ) : Measurable (resStar mat tr σ φ ψ K u) := by
  have h := (pb_resStar mat tr σ (pwf_eφ0 H0) (eψ := eψ0 H0) K u).1
  rwa [pwFun_eφ0 H0, pwFun_eψ0 H0] at h

/-! ### Pivots of earlier uses at later stages -/

lemma piv_stage_pw {s u : ℕ} (hsu : s < u) :
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) s s
      = cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s s := by
  have h := cholRec_congr (cls mat tr) s
    (fun a b ha hb => gramPW_stage mat tr σ (pwf_eφ0 H0) (eψ := eψ0 H0) (K := K) hsu.le ha hb) s
  rw [pwFun_eφ0 H0, pwFun_eψ0 H0] at h
  exact h

lemma piv_slope_pw {j u : ℕ} (hju : j < u)
    (hp : cholRec (cls mat tr) (gramG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j)) j j ≠ 0) :
    pg (thetaStarG mat tr σ φ ψ K u) 0 j j ≠ 0 := by
  have h := pg_star_chol_pw mat tr σ (pwf_eφ0 H0) (eψ := eψ0 H0) (K := K) (u := u) hju le_rfl
  rw [pwFun_eφ0 H0, pwFun_eψ0 H0] at h
  rw [h, piv_stage_pw H0 hju]
  exact hp

/-- The pivot of use u from a positive-measure residual (earlier pivots of its class nonzero). -/
lemma piv_of_resid_pos {u : ℕ} (hu : u < K)
    (hprev : ∀ s < u, cls mat tr s = cls mat tr u →
      cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s s ≠ 0)
    (hpos : stdPi u {ξ | resStar mat tr σ φ ψ K u ξ ≠ 0} ≠ 0) :
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ≠ 0 := by
  have h := pivot_ne_pw mat tr σ (pwf_eφ0 H0) (eψ := eψ0 H0) (K := K) hu
    (fun s hs hc => by
      rw [pwFun_eφ0 H0, pwFun_eψ0 H0]
      rw [piv_stage_pw H0 hs]
      exact hprev s hs hc)
  rw [pwFun_eφ0 H0, pwFun_eψ0 H0] at h
  exact h hpos

/-! ### The residual of a use when only the earlier inputs of its class matter -/

section Update

omit H0

variable {u : ℕ} (θ : ParG u)

/-- The directions of the earlier uses of a class do not move when their inputs do not (the Gram-Schmidt recursion
    of `sg_dir_rec` reads only the inputs and the directions of its class). -/
lemma sg_update_of_inp (ξ ξ' : Fin u → ℝ) (k : Fin (2 * M))
    (hin : ∀ s < u, cls mat tr s = k → inpM σ φ θ u s (zG mat tr σ φ u θ ξ') = inpM σ φ θ u s (zG mat tr σ φ u θ ξ)) :
    ∀ s < u, cls mat tr s = k → sg (stG mat tr σ φ u θ ξ') 1 s = sg (stG mat tr σ φ u θ ξ) 1 s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs hk
  rw [sg_dir_rec mat tr σ φ hs θ ξ', sg_dir_rec mat tr σ φ hs θ ξ, hin s hs hk]
  congr 2
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs with h
  · rw [ih t t.isLt (t.isLt.trans hs) (h.trans hk)]
  · rfl

/-- **The residual moves only through the input of u when the inputs of the earlier uses of its class do not move.** -/
lemma resStar_update_inp {K : ℕ} (ξ : Fin u → ℝ) (j : Fin u) (x : ℝ)
    (hin : ∀ s < u, cls mat tr s = cls mat tr u →
      inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) (Function.update ξ j x))
        = inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)) :
    resStar mat tr σ φ ψ K u (Function.update ξ j x)
      = inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)
          (Function.update ξ j x))
        - (inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)
          - resStar mat tr σ φ ψ K u ξ) := by
  have hsg := sg_update_of_inp (thetaStarG mat tr σ φ ψ K u) ξ (Function.update ξ j x) (cls mat tr u) hin
  unfold resStar
  have hsum : (∑ s : Fin u, if cls mat tr s = cls mat tr u then
        cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u s
          * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) (Function.update ξ j x)) 1 s else 0)
      = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
        cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u s
          * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ) 1 s else 0 :=
    Finset.sum_congr rfl fun s _ => by
      split_ifs with hc
      · rw [hsg s s.isLt hc]
      · rfl
  rw [hsum]
  ring

end Update

end TensorEngine.Programs.GenX.NonSmooth
