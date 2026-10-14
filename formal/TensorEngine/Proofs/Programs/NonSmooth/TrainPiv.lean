/- Nondegeneracy of the relu T-step program (round 3, NonSmooth): every limit pivot that `NonDegenerateG` asks for
   is nonzero (`relu_t_nonDegenerate`), for ℓ' Lipschitz and never 0 and η ≠ 0. Round 2 proved this for tanh with
   `pivot_ne_of_dep` (continuity of the residual: act injective, act' never 0, act bounded), which relu violates.
   Here the pivot is the L² norm of the Gram-Schmidt residual (`pivot_sq_eq_pw`), and the residual is nonzero on a
   set of positive Gaussian measure by Fubini (`stdPi_pos_of_sections`):
   * forward use of W at step t ≥ 1: along the coordinate ξ_j of the transposed use at step t − 1, the input
     relu(h1_t) = relu(h1_(t-1) − η (L (ξ_j − ·) + …) relu'(h1_(t-1))) is relu of a nonconstant affine function of
     ξ_j on {h1_(t-1) > 0}, which has positive measure (`pos_h1`); the earlier directions do not read ξ_j;
   * transposed use at step t: along the coordinate of the forward use at step t, the input
     ℓ'(f_t) v_t relu'(h2_t) jumps (h2_t affine in it with slope the forward pivot) on {v_t ≠ 0}, which has positive
     measure (`pos_v`: v_0 = ξ_1, and v_(t+1) = v_t where h2_t < 0). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.NonSmooth.PivPW
import TensorEngine.Proofs.Programs.NonSmooth.TrainKinks

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

/-! ### Sections of relu and of a step -/

lemma vol_relu_ne {c b B : ℝ} (hc : c ≠ 0) : volume {x : ℝ | Ops.relu (c * x + b) - B ≠ 0} ≠ 0 := by
  by_cases hB : B ≤ 0
  · have hsub : {x : ℝ | 0 < c * x + b} ⊆ {x : ℝ | Ops.relu (c * x + b) - B ≠ 0} := fun x hx => by
      simp only [Set.mem_setOf_eq, Ops.relu_real] at hx ⊢
      rw [max_eq_left hx.le]
      linarith
    exact fun h0 => volume_affine_pos_ne hc (measure_mono_null hsub h0)
  · have hsub : {x : ℝ | 0 < -c * x + -b} ⊆ {x : ℝ | Ops.relu (c * x + b) - B ≠ 0} := fun x hx => by
      simp only [Set.mem_setOf_eq, Ops.relu_real] at hx ⊢
      rw [max_eq_right (by linarith)]
      linarith
    exact fun h0 => volume_affine_pos_ne (neg_ne_zero.2 hc) (measure_mono_null hsub h0)

lemma vol_heav_ne {κ c b B : ℝ} (hκ : κ ≠ 0) (hc : c ≠ 0) :
    volume {x : ℝ | κ * heav (c * x + b) - B ≠ 0} ≠ 0 := by
  by_cases hB : B = 0
  · have hsub : {x : ℝ | 0 < c * x + b} ⊆ {x : ℝ | κ * heav (c * x + b) - B ≠ 0} := fun x hx => by
      simp only [Set.mem_setOf_eq] at hx ⊢
      rw [show heav (c * x + b) = 1 from if_pos hx, hB]
      simpa using hκ
    exact fun h0 => volume_affine_pos_ne hc (measure_mono_null hsub h0)
  · have hsub : {x : ℝ | 0 < -c * x + -b} ⊆ {x : ℝ | κ * heav (c * x + b) - B ≠ 0} := fun x hx => by
      simp only [Set.mem_setOf_eq] at hx ⊢
      rw [show heav (c * x + b) = 0 from if_neg (by linarith)]
      simpa using hB
    exact fun h0 => volume_affine_pos_ne (neg_ne_zero.2 hc) (measure_mono_null hsub h0)

variable {dl : ℝ → ℝ} {η : ℝ} {T : ℕ}

/-! ### Measurability and the residual -/

lemma measurable_v_row (hl : Lip dl) (a t : ℕ) :
    Measurable fun ξ => vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) t := by
  have e : (fun ξ => vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) t)
      = fun ξ => (vE dl η T a t).eval (ptT η T (dl := dl) a ξ) := funext fun ξ => (eval_vE dl η T a _ _ t).symm
  rw [e]
  exact (PExpr.measurable_eval _ (wf_vE hl η T a t)).comp (measurable_ptT hl η T a)

lemma vF_succ (u m : ℕ → ℝ) (t : ℕ) :
    vF Ops.relu heav dl η T u m (t + 1)
      = vF Ops.relu heav dl η T u m t - η * (dl (m (outIdx T t)) * Ops.relu (h2F Ops.relu heav dl η T u m t)) := by
  unfold vF
  rw [Fin.sum_univ_castSucc]
  simp only [Fin.coe_castSucc, Fin.val_last]
  ring

/-- The stage-u pivot of an earlier use s is its own-stage pivot. -/
lemma piv_stage_relu (hl : Lip dl) {s u : ℕ} (hsu : s < u) :
    cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) u
        (tTh Ops.relu heav dl η T u)) s s
      = cholRec (cls (tMat T) (tTr T)) (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) s
        (tTh Ops.relu heav dl η T s)) s s := by
  have h := cholRec_congr (cls (tMat T) (tTr T)) s
    (fun c d hc hd => gramPW_stage (tMat T) (tTr T) (fun _ => 1) (eψ := tPsiE dl η T) (tPhiE_wf_of η T hl)
      (K := tK T) hsu.le hc hd) s
  simp only [pwFun_tPhiE, pwFun_tPsiE] at h
  exact h

/-- The residual moves with ξ_j only through the input when every earlier use of u's class comes before j. -/
lemma resStar_update {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {K u : ℕ} (j : Fin u)
    (hj : ∀ s < u, cls mat tr s = cls mat tr u → s < j) (ξ : Fin u → ℝ) (x : ℝ) :
    resStar mat tr σ φ ψ K u (Function.update ξ j x)
      = inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)
          (Function.update ξ j x))
        - (inpM σ φ (thetaStarG mat tr σ φ ψ K u) u u (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ)
          - resStar mat tr σ φ ψ K u ξ) := by
  unfold resStar
  have hsum : (∑ s : Fin u, if cls mat tr s = cls mat tr u then
        cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u s
          * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) (Function.update ξ j x)) 1 s else 0)
      = ∑ s : Fin u, if cls mat tr s = cls mat tr u then
        cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u s
          * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ξ) 1 s else 0 := by
    refine Finset.sum_congr rfl fun s _ => ?_
    split_ifs with hc
    · rw [sg_of_lt, sg_of_lt, stG_update_lt mat tr σ φ _ ξ j x s (hj s s.isLt hc)]
    · rfl
  rw [hsum]
  ring

/-! ### Positive-measure events of the limit row map -/

section Pos

variable (hl : Lip dl) (hη : η ≠ 0)
include hl

/-- P(h1_s > 0) > 0 at any stage that reads the needed coordinates, when the transposed uses before s have
    nonzero pivots. -/
lemma pos_h1 {a : ℕ} (ha : 0 < a) (hη : η ≠ 0) : ∀ s, (∀ s' < s, bIdx T s' < a ∧ tPiv Ops.relu heav dl η T (bIdx T s')) →
    stdPi a {ξ | 0 < h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) s} ≠ 0 := by
  intro s
  induction s with
  | zero =>
      intro _
      set j : Fin a := ⟨0, ha⟩
      refine stdPi_pos_of_sections j (measurable_h1_row hl η T a 0 measurableSet_Ioi) MeasurableSet.univ
        (fun _ _ => by simp) (by simp) fun ξ _ => ?_
      have h := tRow_update_self Ops.relu heav dl η T ξ j
      rw [show ((j : ℕ)) = 0 from rfl, tL00 Ops.relu heav dl η T ha] at h
      have e : {x : ℝ | Function.update ξ j x ∈ {ξ | 0 < h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ)
          (tMom Ops.relu heav dl η T a) 0}} = {x : ℝ | 0 < 1 * x + (tRow Ops.relu heav dl η T a ξ 0 - ξ j)} := by
        ext x
        simp only [Set.mem_setOf_eq, h1F_zero, h x]
        constructor <;> intro hx <;> linarith
      rw [e]
      exact volume_affine_pos_ne one_ne_zero
  | succ s ih =>
      intro hp
      obtain ⟨hja, hpiv⟩ := hp s (Nat.lt_succ_self s)
      have hA := ih fun s' hs' => hp s' (Nat.lt_succ_of_lt hs')
      set j : Fin a := ⟨bIdx T s, hja⟩
      set L := pg (tTh Ops.relu heav dl η T a) 0 j j
      have hL : L ≠ 0 := by
        rw [show L = pg (tTh Ops.relu heav dl η T a) 0 (bIdx T s) (bIdx T s) from rfl, pg_star_pivot _ _ _ _ _ hja]
        exact hpiv
      have hGu : ∀ ξ x, h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a (Function.update ξ j x))
          (tMom Ops.relu heav dl η T a) s = h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ)
          (tMom Ops.relu heav dl η T a) s := fun ξ x =>
        (h1F_congr (tRow Ops.relu heav dl η T a ξ) _ _ s
          (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm) s le_rfl).symm
      refine stdPi_pos_of_sections j (measurable_h1_row hl η T a (s + 1) measurableSet_Ioi)
        (measurable_h1_row hl η T a s measurableSet_Ioi) (fun ξ x => by simp only [Set.mem_preimage, hGu]) hA
        fun ξ hξ => ?_
      replace hξ : 0 < h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) s := hξ
      have hF : ∀ x, h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a (Function.update ξ j x))
          (tMom Ops.relu heav dl η T a) (s + 1) = (-(η * L)) * x + (h1F Ops.relu heav η T
            (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) (s + 1) + η * L * ξ j) := fun x => by
        rw [h1F_shift (tRow Ops.relu heav dl η T a ξ) (tRow Ops.relu heav dl η T a (Function.update ξ j x)) _ s
          (L * (x - ξ j)) (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm)
          (tRow_update_self Ops.relu heav dl η T ξ j x), show heav _ = 1 from if_pos hξ]
        ring
      have e : {x : ℝ | Function.update ξ j x ∈ {ξ | 0 < h1F Ops.relu heav η T (tRow Ops.relu heav dl η T a ξ)
          (tMom Ops.relu heav dl η T a) (s + 1)}} = {x : ℝ | 0 < (-(η * L)) * x + (h1F Ops.relu heav η T
            (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) (s + 1) + η * L * ξ j)} := by
        ext x
        simp only [Set.mem_setOf_eq, hF x]
      rw [e]
      exact volume_affine_pos_ne (neg_ne_zero.2 (mul_ne_zero hη hL))

/-- P(v_t ≠ 0) > 0 at any stage that reads the needed coordinates, when the forward uses before t have nonzero
    pivots. -/
lemma pos_v {a : ℕ} (ha : 1 < a) : ∀ t, (∀ r < t, fIdx T r < a ∧ tPiv Ops.relu heav dl η T (fIdx T r)) →
    stdPi a {ξ | vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) t ≠ 0} ≠ 0 := by
  intro t
  induction t with
  | zero =>
      intro _
      set j : Fin a := ⟨1, ha⟩
      refine stdPi_pos_of_sections j ((measurable_v_row hl a 0) (measurableSet_singleton 0).compl)
        MeasurableSet.univ (fun _ _ => by simp) (by simp) fun ξ _ => ?_
      have e : {x : ℝ | Function.update ξ j x ∈ {ξ | vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ)
          (tMom Ops.relu heav dl η T a) 0 ≠ 0}} = {x : ℝ | x ≠ 0} := by
        ext x
        simp only [Set.mem_setOf_eq]
        unfold vF
        simp only [Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
        rw [tRow_first Ops.relu heav dl η T (by norm_num) ha]
        simp [j]
      rw [e]
      have hsub : {x : ℝ | 0 < 1 * x + 0} ⊆ {x : ℝ | x ≠ 0} := fun x hx => by
        simp only [Set.mem_setOf_eq] at hx ⊢
        linarith
      exact fun h0 => volume_affine_pos_ne one_ne_zero (measure_mono_null hsub h0)
  | succ t ih =>
      intro hp
      obtain ⟨hja, hpiv⟩ := hp t (Nat.lt_succ_self t)
      have hA := ih fun r hr => hp r (Nat.lt_succ_of_lt hr)
      set j : Fin a := ⟨fIdx T t, hja⟩
      set L := pg (tTh Ops.relu heav dl η T a) 0 j j
      have hL : L ≠ 0 := by
        rw [show L = pg (tTh Ops.relu heav dl η T a) 0 (fIdx T t) (fIdx T t) from rfl, pg_star_pivot _ _ _ _ _ hja]
        exact hpiv
      have hVu : ∀ ξ x, vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T a (Function.update ξ j x))
          (tMom Ops.relu heav dl η T a) t = vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ)
          (tMom Ops.relu heav dl η T a) t := fun ξ x =>
        (vF_congr (tRow Ops.relu heav dl η T a ξ) _ _ t
          (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm) t le_rfl).symm
      refine stdPi_pos_of_sections j ((measurable_v_row hl a (t + 1)) (measurableSet_singleton 0).compl)
        ((measurable_v_row hl a t) (measurableSet_singleton 0).compl)
        (fun ξ x => by
          simp only [Set.mem_preimage, Set.mem_compl_iff, Set.mem_singleton_iff, hVu])
        hA fun ξ hξ => ?_
      have hξ' : vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) t ≠ 0 := hξ
      have hsub : {x : ℝ | 0 < (-L) * x + (L * ξ j - h2F Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ)
          (tMom Ops.relu heav dl η T a) t)} ⊆ {x : ℝ | Function.update ξ j x ∈ (fun ξ =>
            vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) (t + 1)) ⁻¹' {0}ᶜ} :=
        fun x hx => by
          simp only [Set.mem_setOf_eq, Set.mem_preimage, Set.mem_compl_iff, Set.mem_singleton_iff] at hx ⊢
          rw [vF_succ, hVu, h2F_shift (tRow Ops.relu heav dl η T a ξ) (tRow Ops.relu heav dl η T a
            (Function.update ξ j x)) _ t (L * (x - ξ j)) (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm)
            (tRow_update_self Ops.relu heav dl η T ξ j x)]
          rw [show Ops.relu (h2F Ops.relu heav dl η T (tRow Ops.relu heav dl η T a ξ) (tMom Ops.relu heav dl η T a) t
            + L * (x - ξ j)) = 0 by rw [Ops.relu_real, max_eq_right (by linarith)]]
          simpa using hξ'
      exact fun h0 => volume_affine_pos_ne (neg_ne_zero.2 hL) (measure_mono_null hsub h0)

end Pos

/-! ### The pivots -/

lemma fIdx_mono {a b : ℕ} (h : a ≤ b) : fIdx T a ≤ fIdx T b := by
  have := Nat.mul_le_mul_left (bsz T) h
  unfold fIdx
  omega

lemma bIdx_mono {a b : ℕ} (h : a ≤ b) : bIdx T a ≤ bIdx T b := by
  have := Nat.mul_le_mul_left (bsz T) h
  unfold bIdx
  omega

variable (hl : Lip dl) (hη : η ≠ 0) (hdl : ∀ f, dl f ≠ 0)
include hl hη hdl

/-- The pivot of a use, from a positive-measure residual (the earlier pivots of its class being nonzero). -/
lemma piv_of_pos {u : ℕ} (hu : u < tK T)
    (hprev : ∀ s < u, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) u → tPiv Ops.relu heav dl η T s)
    (hpos : stdPi u {ξ | resStar (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T)
      (tPsi Ops.relu heav dl η T) (tK T) u ξ ≠ 0} ≠ 0) : tPiv Ops.relu heav dl η T u := by
  have h := pivot_ne_pw (tMat T) (tTr T) (fun _ => 1) (tPhiE_wf_of η T hl) (eψ := tPsiE dl η T) hu
  simp only [pwFun_tPhiE, pwFun_tPsiE] at h
  exact h (fun s hs hc => by rw [piv_stage_relu hl hs]; exact hprev s hs hc) hpos

lemma measurable_res (u : ℕ) : Measurable (resStar (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T)
    (tPsi Ops.relu heav dl η T) (tK T) u) := by
  have h := (pb_resStar (tMat T) (tTr T) (fun _ => 1) (tPhiE_wf_of η T hl) (eψ := tPsiE dl η T) (tK T) u).1
  simp only [pwFun_tPhiE, pwFun_tPsiE] at h
  exact h

/-- The forward use of W at step t ≤ T has a nonzero pivot when every use at an earlier step has. -/
lemma piv_fwd {t : ℕ} (htT : t ≤ T)
    (ih : ∀ m < t, tPiv Ops.relu heav dl η T (fIdx T m) ∧ tPiv Ops.relu heav dl η T (bIdx T m)) :
    tPiv Ops.relu heav dl η T (fIdx T t) := by
  have hFK : fIdx T t < tK T := fIdx_lt_tK T htT
  set u := fIdx T t with hu
  have hprevF : ∀ s < u, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) u → ∃ t' < t, s = fIdx T t' := by
    intro s hs hc
    obtain ⟨t', rfl⟩ := cls_eq_fwd T (hs.trans hFK) hc
    refine ⟨t', ?_, rfl⟩
    by_contra h
    have := fIdx_mono (T := T) (not_lt.1 h)
    omega
  refine piv_of_pos hl hη hdl hFK (fun s hs hc => ?_) ?_
  · obtain ⟨t', ht', rfl⟩ := hprevF s hs hc
    exact (ih t' ht').1
  have hinp : ∀ ξ, inpM (fun _ => 1) (tPhi Ops.relu heav dl η T) (tTh Ops.relu heav dl η T u) u u
      (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) u (tTh Ops.relu heav dl η T u) ξ)
      = Ops.relu (h1F Ops.relu heav η T (tRow Ops.relu heav dl η T u ξ) (tMom Ops.relu heav dl η T u) t) :=
    fun ξ => by rw [t_inp, tPhi_fIdx]
  cases t with
  | zero =>
      have h0u : 0 < u := by rw [hu]; unfold fIdx; omega
      set j : Fin u := ⟨0, h0u⟩
      refine stdPi_pos_of_sections j ((measurable_res hl hη hdl u) (measurableSet_singleton 0).compl)
        MeasurableSet.univ (fun _ _ => by simp) (by simp) fun ξ _ => ?_
      have hj : ∀ s < u, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) u → s < j := by
        intro s hs hc
        obtain ⟨t', ht', _⟩ := hprevF s hs hc
        exact absurd ht' (Nat.not_lt_zero _)
      have hrow := tRow_update_self Ops.relu heav dl η T ξ j
      rw [show ((j : ℕ)) = 0 from rfl, tL00 Ops.relu heav dl η T h0u] at hrow
      have e : {x : ℝ | Function.update ξ j x ∈ {ξ | resStar (tMat T) (tTr T) (fun _ => 1)
          (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T) (tK T) u ξ ≠ 0}}
          = {x : ℝ | Ops.relu (1 * x + (tRow Ops.relu heav dl η T u ξ 0 - ξ j))
              - (Ops.relu (h1F Ops.relu heav η T (tRow Ops.relu heav dl η T u ξ) (tMom Ops.relu heav dl η T u) 0)
                - resStar (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T)
                  (tK T) u ξ) ≠ 0} := by
        ext x
        simp only [Set.mem_setOf_eq]
        rw [resStar_update _ _ _ _ _ j hj, hinp, hinp, h1F_zero, h1F_zero, hrow x]
        ring_nf
      rw [e]
      exact vol_relu_ne one_ne_zero
  | succ t' =>
      have hjlt : bIdx T t' < u := by rw [hu]; exact bIdx_lt_fIdx_succ T t'
      set j : Fin u := ⟨bIdx T t', hjlt⟩
      have hBp : tPiv Ops.relu heav dl η T (bIdx T t') := (ih t' (Nat.lt_succ_self t')).2
      set L := pg (tTh Ops.relu heav dl η T u) 0 j j
      have hL : L ≠ 0 := by
        rw [show L = pg (tTh Ops.relu heav dl η T u) 0 (bIdx T t') (bIdx T t') from rfl, pg_star_pivot _ _ _ _ _ hjlt]
        exact hBp
      have hj : ∀ s < u, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) u → s < j := by
        intro s hs hc
        obtain ⟨t'', ht'', rfl⟩ := hprevF s hs hc
        exact fIdx_lt_bIdx_of_le T (Nat.lt_succ_iff.1 ht'')
      have hA : stdPi u {ξ | 0 < h1F Ops.relu heav η T (tRow Ops.relu heav dl η T u ξ)
          (tMom Ops.relu heav dl η T u) t'} ≠ 0 :=
        pos_h1 hl (by omega) hη t' fun s' hs' => ⟨(bIdx_lt_bIdx T hs').trans hjlt,
          (ih s' (hs'.trans (Nat.lt_succ_self t'))).2⟩
      have hGu : ∀ ξ x, h1F Ops.relu heav η T (tRow Ops.relu heav dl η T u (Function.update ξ j x))
          (tMom Ops.relu heav dl η T u) t' = h1F Ops.relu heav η T (tRow Ops.relu heav dl η T u ξ)
          (tMom Ops.relu heav dl η T u) t' := fun ξ x =>
        (h1F_congr (tRow Ops.relu heav dl η T u ξ) _ _ t'
          (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm) t' le_rfl).symm
      refine stdPi_pos_of_sections j ((measurable_res hl hη hdl u) (measurableSet_singleton 0).compl)
        (measurable_h1_row hl η T u t' measurableSet_Ioi) (fun ξ x => by simp only [Set.mem_preimage, hGu]) hA
        fun ξ hξ => ?_
      replace hξ : 0 < h1F Ops.relu heav η T (tRow Ops.relu heav dl η T u ξ) (tMom Ops.relu heav dl η T u) t' := hξ
      have e : {x : ℝ | Function.update ξ j x ∈ {ξ | resStar (tMat T) (tTr T) (fun _ => 1)
          (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T) (tK T) u ξ ≠ 0}}
          = {x : ℝ | Ops.relu ((-(η * L)) * x + (h1F Ops.relu heav η T (tRow Ops.relu heav dl η T u ξ)
                (tMom Ops.relu heav dl η T u) (t' + 1) + η * L * ξ j))
              - (Ops.relu (h1F Ops.relu heav η T (tRow Ops.relu heav dl η T u ξ) (tMom Ops.relu heav dl η T u)
                  (t' + 1))
                - resStar (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T)
                  (tK T) u ξ) ≠ 0} := by
        ext x
        simp only [Set.mem_setOf_eq]
        rw [resStar_update _ _ _ _ _ j hj, hinp, hinp,
          h1F_shift (tRow Ops.relu heav dl η T u ξ) (tRow Ops.relu heav dl η T u (Function.update ξ j x)) _ t'
            (L * (x - ξ j)) (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm)
            (tRow_update_self Ops.relu heav dl η T ξ j x), show heav _ = 1 from if_pos hξ]
        ring_nf
      rw [e]
      exact vol_relu_ne (neg_ne_zero.2 (mul_ne_zero hη hL))

/-- **Every pivot `NonDegenerateG` needs is nonzero** (forward and transposed use of W at every step t < T). -/
theorem relu_t_pivots : ∀ t < T, tPiv Ops.relu heav dl η T (fIdx T t) ∧ tPiv Ops.relu heav dl η T (bIdx T t) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT
  have hFK : fIdx T t < tK T := fIdx_lt_tK T htT.le
  have hBK : bIdx T t < tK T := bIdx_lt_tK T htT.le
  -- the forward use
  have hF : tPiv Ops.relu heav dl η T (fIdx T t) := piv_fwd hl hη hdl htT.le fun m hm => ih m hm (hm.trans htT)
  refine ⟨hF, ?_⟩
  -- the transposed use
  set u := bIdx T t with hu
  have hjlt : fIdx T t < u := fIdx_lt_bIdx T t
  set j : Fin u := ⟨fIdx T t, hjlt⟩
  set L := pg (tTh Ops.relu heav dl η T u) 0 j j
  have hL : L ≠ 0 := by
    rw [show L = pg (tTh Ops.relu heav dl η T u) 0 (fIdx T t) (fIdx T t) from rfl, pg_star_pivot _ _ _ _ _ hjlt]
    exact hF
  have hprevB : ∀ s < u, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) u → ∃ t' < t, s = bIdx T t' := by
    intro s hs hc
    obtain ⟨t', ht'T, rfl⟩ := cls_eq_bwd T htT (hs.trans hBK) hc
    refine ⟨t', ?_, rfl⟩
    by_contra h
    have := bIdx_mono (T := T) (not_lt.1 h)
    omega
  have hj : ∀ s < u, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) u → s < j := by
    intro s hs hc
    obtain ⟨t', ht', rfl⟩ := hprevB s hs hc
    exact bIdx_lt_fIdx T ht'
  refine piv_of_pos hl hη hdl hBK (fun s hs hc => ?_) ?_
  · obtain ⟨t', ht', rfl⟩ := hprevB s hs hc
    exact (ih t' ht' (ht'.trans htT)).2
  have hinp : ∀ ξ, inpM (fun _ => 1) (tPhi Ops.relu heav dl η T) (tTh Ops.relu heav dl η T u) u u
      (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) u (tTh Ops.relu heav dl η T u) ξ)
      = d2F Ops.relu heav dl η T (tRow Ops.relu heav dl η T u ξ) (tMom Ops.relu heav dl η T u) t :=
    fun ξ => by rw [t_inp, tPhi_bIdx Ops.relu heav dl η T htT]
  have hA : stdPi u {ξ | vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T u ξ) (tMom Ops.relu heav dl η T u) t
      ≠ 0} ≠ 0 :=
    pos_v hl (by rw [hu]; unfold bIdx; omega) t fun r hr => ⟨(fIdx_lt_fIdx T hr).trans hjlt,
      (ih r hr (hr.trans htT)).1⟩
  have hVu : ∀ ξ x, vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T u (Function.update ξ j x))
      (tMom Ops.relu heav dl η T u) t = vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T u ξ)
      (tMom Ops.relu heav dl η T u) t := fun ξ x =>
    (vF_congr (tRow Ops.relu heav dl η T u ξ) _ _ t
      (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm) t le_rfl).symm
  refine stdPi_pos_of_sections j ((measurable_res hl hη hdl u) (measurableSet_singleton 0).compl)
    ((measurable_v_row hl u t) (measurableSet_singleton 0).compl)
    (fun ξ x => by
      simp only [Set.mem_preimage, Set.mem_compl_iff, Set.mem_singleton_iff, hVu]) hA fun ξ hξ => ?_
  have hξ' : vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T u ξ) (tMom Ops.relu heav dl η T u) t ≠ 0 := hξ
  have e : {x : ℝ | Function.update ξ j x ∈ {ξ | resStar (tMat T) (tTr T) (fun _ => 1)
      (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T) (tK T) u ξ ≠ 0}}
      = {x : ℝ | dl (tMom Ops.relu heav dl η T u (outIdx T t))
            * vF Ops.relu heav dl η T (tRow Ops.relu heav dl η T u ξ) (tMom Ops.relu heav dl η T u) t
            * heav (L * x + (h2F Ops.relu heav dl η T (tRow Ops.relu heav dl η T u ξ)
            (tMom Ops.relu heav dl η T u) t - L * ξ j))
          - (d2F Ops.relu heav dl η T (tRow Ops.relu heav dl η T u ξ) (tMom Ops.relu heav dl η T u) t
            - resStar (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T)
              (tK T) u ξ) ≠ 0} := by
    ext x
    simp only [Set.mem_setOf_eq]
    rw [resStar_update _ _ _ _ _ j hj, hinp, hinp]
    unfold d2F
    rw [hVu, h2F_shift (tRow Ops.relu heav dl η T u ξ) (tRow Ops.relu heav dl η T u (Function.update ξ j x)) _ t
      (L * (x - ξ j)) (fun i hi => (tRow_update_lt Ops.relu heav dl η T ξ j x hi).symm)
      (tRow_update_self Ops.relu heav dl η T ξ j x)]
    ring_nf
  rw [e]
  exact vol_heav_ne (mul_ne_zero (hdl _) hξ') hL

/-- The last forward use of W (step T, not used again) also has a nonzero pivot. -/
theorem relu_t_last_pivot : tPiv Ops.relu heav dl η T (fIdx T T) :=
  piv_fwd hl hη hdl le_rfl fun m hm => relu_t_pivots hl hη hdl m hm

/-- **NonDegenerateG holds for the relu T-step program** (ℓ' Lipschitz and never 0, η ≠ 0). -/
theorem relu_t_nonDegenerate :
    NonDegenerateG (tMat T) (tTr T) (fun _ => 1) (tPhi Ops.relu heav dl η T) (tPsi Ops.relu heav dl η T) (tK T) := by
  have hpiv := relu_t_pivots (T := T) hl hη hdl
  intro u j huj hj hm
  have hu : u < tK T := huj.trans hj
  by_cases hWu : isW T u
  · rcases (isW_iff T).1 hWu with ⟨t, rfl⟩ | ⟨t, ht, rfl⟩
    · have htT : t < T := by
        by_contra hT
        have hWj : isW T j := by
          by_contra h
          rw [tMat_fIdx] at hm
          exact tMat_ne_zero T hj h hm.symm
        rcases (isW_iff T).1 hWj with ⟨t2, rfl⟩ | ⟨t2, ht2, rfl⟩
        · have h12 : t < t2 := by
            by_contra h
            rcases (not_lt.1 h).lt_or_eq with h | h
            · exact absurd huj (not_lt.2 (fIdx_lt_fIdx T h).le)
            · rw [h] at huj; exact lt_irrefl _ huj
          exact absurd hj (not_lt.2 (tK_le_fIdx T (lt_of_le_of_lt (not_lt.1 hT) h12)))
        · exact absurd huj (not_lt.2 (bIdx_lt_fIdx T (lt_of_lt_of_le ht2 (not_lt.1 hT))).le)
      exact (hpiv t htT).1
    · exact (hpiv t ht).2
  · exfalso
    by_cases hWj : isW T j
    · have h0 : tMat T j = 0 := by unfold tMat; rw [if_pos hWj]
      exact tMat_ne_zero T hu hWu (hm.trans h0)
    · exact absurd (tMat_inj T hu hj hWu hWj hm) huj.ne

end TensorEngine.Programs.GenX.NonSmooth
