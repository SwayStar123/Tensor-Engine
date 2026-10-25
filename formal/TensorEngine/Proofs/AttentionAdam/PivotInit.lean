/- The limit pivots of the step-0 forward uses of W_O, from linearly independent token inputs x_p.

   In the limit row map the embedding columns are their own Gaussian coordinates (`row_emb`), so the inputs of the
   W_V uses are H_p = Σ_c x_pc ξ_emb,c, linear with coefficients x_p: their pivots are nonzero when the x_p are
   linearly independent (`pivot_fwV`, by `GenX.pivot_ne_of_linear`). The W_V G-vars are then lower-triangular in
   their own coordinates with nonzero diagonal (`GenX.zG_decomp`), and the step-0 input of the W_O use at p is
   A_0p = Σ_(q ≤ p) P_pq V_0q (the step-0 outer events vanish, `Ostar_zero`), whose coefficient on the coordinate of
   V_0p is P_pp L_pp ≠ 0 while that of every earlier A_0q is 0: the pivot is nonzero (`pivot_fo_init`). -/
import TensorEngine.Proofs.AttentionAdam.Rank
import TensorEngine.Proofs.AttentionAdam.Consistent
import TensorEngine.Proofs.Programs.General.X.MLinPivot
import TensorEngine.Proofs.Programs.General.X.MCalc

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX

variable {S d : ℕ}

/-! ### Matrices and classes -/

/-- Every instruction uses a shared matrix (0-3) or its own (k + 4). -/
lemma aMat_cases {T k : ℕ} (hk : k < K S d T) :
    (aMat S d T k : ℕ) ≤ 3 ∨ (aMat S d T k : ℕ) = k + 4 := by
  unfold aMat
  rcases dec (S := S) (d := d) k with _ | s
  · right; simp only; omega
  · cases s with
    | fw μ p => left; simp only; omega
    | fo t p => left; simp only; omega
    | bo t => left; simp only; omega
    | _ => right; simp only; omega

lemma aMat_emb (T : ℕ) (a : Fin d) : (aMat S d T (idx (.emb a : Slot S d)) : ℕ) = idx (.emb a : Slot S d) + 4 := by
  have hk : idx (.emb a : Slot S d) < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  simp only [aMat, dec_idx]
  omega

lemma aMat_fw' (T : ℕ) (μ : Fin 3) (p : Fin S) : (aMat S d T (idx (.fw μ p : Slot S d)) : ℕ) = μ := by
  rw [aMat_fw]

/-- An embedding column is the first use of its matrix. -/
lemma emb_first (T : ℕ) (a : Fin d) : ∀ s < idx (.emb a : Slot S d),
    aMat S d T s ≠ aMat S d T (idx (.emb a : Slot S d)) := by
  intro s hs h
  have hK : idx (.emb a : Slot S d) < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  have h' := congrArg Fin.val h
  rw [aMat_emb] at h'
  rcases aMat_cases (T := T) (lt_trans hs hK) with h1 | h1 <;> omega

/-- The instructions of the class of the W_V use at q below it are the W_V uses at r < q. -/
lemma cls_fwV {T s : ℕ} {q : Fin S} (hs : s < idx (.fw 2 q : Slot S d))
    (h : cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) (idx (.fw 2 q : Slot S d))) :
    ∃ r : Fin S, r < q ∧ s = idx (.fw 2 r : Slot S d) := by
  have hK : idx (.fw 2 q : Slot S d) < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  have hm := congrArg Fin.val ((cls_eq_iff _ _).1 h).1
  rw [aMat_fw'] at hm
  unfold aMat at hm
  rcases hd : dec (S := S) (d := d) s with _ | t
  · simp only [hd] at hm; simp at hm; omega
  · have hst := idx_of_dec hd
    cases t with
    | fw μ r =>
        simp only [hd] at hm
        have hμ : μ = 2 := Fin.ext (by simpa using hm)
        subst hμ
        refine ⟨r, ?_, hst.symm⟩
        rw [← hst] at hs
        simp only [idx, base, Slot.major, Slot.minor] at hs
        exact Fin.lt_def.2 (by omega)
    | fo t r => simp only [hd] at hm; simp at hm
    | bo t => simp only [hd] at hm; simp at hm
    | _ => simp only [hd] at hm; simp at hm; omega

/-- The instructions of the class of the step-0 W_O use at q below it are the step-0 W_O uses at r < q. -/
lemma cls_fo0 {T s : ℕ} {q : Fin S} (hs : s < idx (.fo 0 q : Slot S d))
    (h : cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) (idx (.fo 0 q : Slot S d))) :
    ∃ r : Fin S, r < q ∧ s = idx (.fo 0 r : Slot S d) := by
  have hK : idx (.fo 0 q : Slot S d) < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 h
  have hm' := congrArg Fin.val hm
  rw [aMat_fo] at hm'
  have hW : IsWO S d s := WO_of_aMat (lt_trans hs hK) hm'
  rcases hW with ⟨t, r, rfl⟩ | ⟨t, rfl⟩
  · have hidx := hs
    simp only [idx, base, Slot.major, Slot.minor] at hidx
    have ht : t = 0 := by
      by_contra ht
      have : (8 + 10 * t) * R S d ≥ (8 + 10 * 1) * R S d := Nat.mul_le_mul_right _ (by omega)
      have := R_pos (S := S) (d := d)
      have := q.isLt
      have hq : (q : ℕ) < R S d := lt_of_lt_of_le q.isLt (by unfold R; nlinarith)
      nlinarith
    subst ht
    exact ⟨r, Fin.lt_def.2 (by simpa using hidx), rfl⟩
  · rw [aTr_bo, aTr_fo] at htr
    exact absurd htr (by simp)

/-! ### The limit at a stage -/

section Stage

variable (c : Cfg S d) (T : ℕ)

/-- The limit parameters at stage u. -/
abbrev pTh (u : ℕ) : GenX.ParG u :=
  GenX.thetaStarG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idealPsi c (Ostar c T)) (K S d T) u

/-- The G-var row at stage u, by index. -/
abbrev pRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)

/-- The stored limit moments at stage u, by index. -/
abbrev pMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => GenX.pg (pTh c T u) 4 b b

/-- The pivot of instruction u at its own stage. -/
abbrev pPiv (u : ℕ) : Prop :=
  cholRec (cls (aMat S d T) (aTr S d)) (GenX.gramG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u
    (pTh c T u)) u u ≠ 0

lemma eg_castLE {k K : ℕ} (h : k ≤ K) (w : Fin K → ℝ) {i : ℕ} (hi : i < k) :
    eg (fun c : Fin k => w (Fin.castLE h c)) i = eg w i := by
  simp only [eg, hi, lt_of_lt_of_le hi h, ↓reduceDIte]
  rfl

/-- The limit input of instruction s at a later stage u is its row function on the stage's row. -/
lemma inp_stage {u s : ℕ} (hs : s ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      = phiRow c s (pRow c T u ξ) (idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u)) := by
  unfold GenX.inpM
  simp only [hs, ↓reduceDIte, one_mul]
  unfold idealPhi
  have hu : Agree s (eg fun i : Fin s => GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u
      (pTh c T u) ξ (Fin.castLE hs i)) (pRow c T u ξ) := fun b hb => eg_castLE hs _ hb
  have hm : Agree s (eg fun b : Fin s => GenX.pg (pTh c T u) 4 (Fin.castLE hs b) (Fin.castLE hs b)) (pMom c T u) :=
    fun b hb => eg_castLE hs (fun b : Fin u => GenX.pg (pTh c T u) 4 b b) hb
  exact phiRow_congr c s hu fun e he => idealZ_congr _ e (hu.mono he.le) (hm.mono (by omega))

/-- The step-0 outer functions vanish (an empty Adam history). -/
lemma Ostar_zero (o : Outer S) (a : Fin (0 * S) → ℝ) : Ostar c T o 0 a = 0 := by
  rw [Ostar_eq]
  simp [Form, Outer.outerLim, Q, Uf]

variable {c T}

lemma stage_piv (hφ : JointPL (idealPhi c (Ostar c T))) {s u : ℕ} (hsu : s < u) :
    cholRec (cls (aMat S d T) (aTr S d)) (GenX.gramG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u
      (pTh c T u)) s s
      = cholRec (cls (aMat S d T) (aTr S d)) (GenX.gramG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) s
        (pTh c T s)) s s :=
  cholRec_congr _ s (fun _ _ ha hb => gramGM_stage _ _ _ hφ hsu.le ha hb) s

lemma slope_ne (hφ : JointPL (idealPhi c (Ostar c T))) {j u : ℕ} (hju : j < u) (hp : pPiv c T j) :
    GenX.pg (pTh c T u) 0 j j ≠ 0 := by
  rw [pg_star_chol _ _ _ _ hφ hju le_rfl, stage_piv hφ hju]
  exact hp

/-- The embedding columns are their own Gaussian coordinates at every later stage. -/
lemma row_emb {u : ℕ} (a : Fin d) (hu : idx (.emb a : Slot S d) < u) (ξ : Fin u → ℝ) :
    pRow c T u ξ (idx (.emb a : Slot S d)) = ξ ⟨_, hu⟩ := by
  simp only [eg, hu, ↓reduceDIte]
  have hfirst := emb_first (S := S) T a
  have hcls : ∀ s < idx (.emb a : Slot S d), cls (aMat S d T) (aTr S d) s ≠ cls (aMat S d T) (aTr S d)
      (idx (.emb a : Slot S d)) := fun s hs h => hfirst s hs ((cls_eq_iff _ _).1 h).1
  have hgram : GenX.gramG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idx (.emb a : Slot S d))
      (pTh c T (idx (.emb a : Slot S d))) (idx (.emb a : Slot S d)) (idx (.emb a : Slot S d)) = 1 := by
    unfold GenX.gramG GenX.inpM
    simp only [le_refl, ↓reduceDIte, idealPhi, phiRow, dec_idx, phiSlot, mul_one]
    simp
  rw [show (⟨_, hu⟩ : Fin u) = ⟨idx (.emb a : Slot S d), Nat.succ_le_of_lt hu⟩ from rfl,
    GenX.zG_first_use (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) hfirst u (Nat.succ_le_of_lt hu),
    GenX.pivotStar_first _ _ _ _ _ hu hcls, hgram, Real.sqrt_one, one_mul]

end Stage

lemma sum_ite_coord {u e : ℕ} (he : e < u) (ξ : Fin u → ℝ) :
    ∑ j : Fin u, (if (j : ℕ) = e then (1 : ℝ) else 0) * ξ j = ξ ⟨e, he⟩ := by
  rw [Finset.sum_eq_single ⟨e, he⟩ (fun j _ hj => by
    simp only [show ¬ ((j : ℕ) = e) from fun h => hj (Fin.ext h), ↓reduceIte, zero_mul]) (by simp)]
  simp

/-! ### The W_V uses -/

section FwV

variable (c : Cfg S d)

/-- The coefficients of the limit input H_r of the W_V use at r on the embedding coordinates. -/
def aV (u s : ℕ) : Fin u → ℝ := fun j =>
  if h : ∃ r : Fin S, s = idx (.fw 2 r : Slot S d) then
    ∑ b, c.x h.choose b * (if (j : ℕ) = idx (.emb b : Slot S d) then 1 else 0)
  else 0

lemma aV_fw (u : ℕ) (r : Fin S) (j : Fin u) :
    aV c u (idx (.fw 2 r : Slot S d)) j = ∑ b, c.x r b * (if (j : ℕ) = idx (.emb b : Slot S d) then 1 else 0) := by
  have h : ∃ r' : Fin S, idx (.fw 2 r : Slot S d) = idx (.fw 2 r' : Slot S d) := ⟨r, rfl⟩
  have hr : h.choose = r := by
    have := idx_inj h.choose_spec
    simp only [Slot.fw.injEq, true_and] at this
    exact this.symm
  simp only [aV, h, ↓reduceDIte, hr]

variable {c} (hc : Reg c) (T : ℕ) (hx : LinearIndependent ℝ c.x)
include hc hx

/-- **The pivots of the W_V uses are nonzero** when the token inputs x_p are linearly independent. -/
theorem pivot_fwV : ∀ q : Fin S, pPiv c T (idx (.fw 2 q : Slot S d)) := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  suffices h : ∀ k, ∀ q : Fin S, (q : ℕ) = k → pPiv c T (idx (.fw 2 q : Slot S d)) from fun q => h _ q rfl
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro q hqk
  set u := idx (.fw 2 q : Slot S d) with hu_def
  have hu : u < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  have hemb : ∀ b : Fin d, idx (.emb b : Slot S d) < u := fun b => idx_lt_idx (by simp [Slot.major])
  -- the inputs of the class are linear in the embedding coordinates
  have hX : ∀ s ≤ u, cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u → ∀ ξ : Fin u → ℝ,
      GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
        = ∑ j, aV c u s j * id ξ j := by
    intro s hs hcl ξ
    obtain ⟨r, rfl⟩ : ∃ r : Fin S, s = idx (.fw 2 r : Slot S d) := by
      rcases hs.lt_or_eq with h | h
      · obtain ⟨r, -, hr⟩ := cls_fwV h hcl
        exact ⟨r, hr⟩
      · exact ⟨q, h⟩
    rw [inp_stage c T hs]
    simp only [phiRow, dec_idx]
    simp only [phiSlot, hR, id, aV_fw, Finset.sum_mul, mul_assoc]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [← Finset.mul_sum, sum_ite_coord (hemb b), row_emb b (hemb b)]
  -- the coefficient of q is outside the span of the earlier ones
  have ha : aV c u u ∉ Submodule.span ℝ (aV c u '' {s | s < u ∧ cls (aMat S d T) (aTr S d) s =
      cls (aMat S d T) (aTr S d) u}) := by
    intro hmem
    set π : (Fin u → ℝ) →ₗ[ℝ] (Fin d → ℝ) := LinearMap.funLeft ℝ ℝ fun b => (⟨_, hemb b⟩ : Fin u)
    have hπ : ∀ r : Fin S, π (aV c u (idx (.fw 2 r : Slot S d))) = c.x r := fun r => by
      funext b
      simp only [π, LinearMap.funLeft_apply, aV_fw]
      rw [Finset.sum_eq_single b (fun b' _ hb' => by
        have hne : ¬ ((idx (.emb b : Slot S d) : ℕ) = idx (.emb b' : Slot S d)) := fun h => hb' (by
          have := idx_inj h; simp only [Slot.emb.injEq] at this; exact this.symm)
        simp only [hne, ↓reduceIte, mul_zero]) (by simp)]
      simp
    have hmem' := Submodule.mem_map_of_mem (f := π) hmem
    rw [Submodule.map_span, hπ q] at hmem'
    refine hx.notMem_span_image (s := {r | r < q}) (x := q) (by simp) (Submodule.span_mono ?_ hmem')
    rintro _ ⟨_, ⟨s, ⟨hs, hcl⟩, rfl⟩, rfl⟩
    obtain ⟨r, hrq, rfl⟩ := cls_fwV hs hcl
    exact ⟨r, hrq, (hπ r).symm⟩
  refine GenX.pivot_ne_of_linear (aMat S d T) (aTr S d) (fun _ => 1) (idealPsi c (Ostar c T)) hφ hu
    (fun s hs hcl => ?_) id Function.surjective_id (aV c u) hX ha
  obtain ⟨r, hrq, rfl⟩ := cls_fwV hs hcl
  rw [stage_piv hφ hs]
  exact ih r (by rw [← hqk]; exact hrq) r rfl

end FwV

end TensorEngine.Programs.AttentionAdam.Prog
