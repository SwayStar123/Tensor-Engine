/- The limit pivots of the step-0 forward uses of W_O, from linearly independent token inputs x_p.

   In the limit row map the embedding columns are their own Gaussian coordinates (`row_init`), so the inputs of the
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

open GenX Ops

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

/-- The initial slots (embedding columns, initial readout) use their own matrices. -/
lemma aMat_init (T : ℕ) {s0 : Slot S d} (h0 : s0.major = 0) : (aMat S d T (idx s0) : ℕ) = idx s0 + 4 := by
  have hk : idx s0 < K S d T := idx_lt_base_of (by omega)
  cases s0 <;> simp only [Slot.major] at h0 <;> first | omega | (simp only [aMat, dec_idx]; omega)

lemma aMat_fw' (T : ℕ) (μ : Fin 3) (p : Fin S) : (aMat S d T (idx (.fw μ p : Slot S d)) : ℕ) = μ := by
  rw [aMat_fw]

/-- An initial slot is the first use of its matrix. -/
lemma init_first (T : ℕ) {s0 : Slot S d} (h0 : s0.major = 0) : ∀ s < idx s0, aMat S d T s ≠ aMat S d T (idx s0) := by
  intro s hs h
  have hK : idx s0 < K S d T := idx_lt_base_of (by omega)
  have h' := congrArg Fin.val h
  rw [aMat_init T h0] at h'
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

/-- The initial slots (embedding columns, initial readout) are their own Gaussian coordinates at every later stage. -/
lemma row_init {u : ℕ} {s0 : Slot S d} (h0 : s0.major = 0) (hu : idx s0 < u) (ξ : Fin u → ℝ) :
    pRow c T u ξ (idx s0) = ξ ⟨_, hu⟩ := by
  simp only [eg, hu, ↓reduceDIte]
  have hfirst := init_first (S := S) T h0
  have hcls : ∀ s < idx s0, cls (aMat S d T) (aTr S d) s ≠ cls (aMat S d T) (aTr S d) (idx s0) :=
    fun s hs h => hfirst s hs ((cls_eq_iff _ _).1 h).1
  have hphi : ∀ (m v : Fin (idx s0) → ℝ), idealPhi c (Ostar c T) (idx s0) m v = 1 := fun m v => by
    cases s0 <;> simp only [Slot.major] at h0 <;> first | omega | simp [idealPhi, phiRow, dec_idx, phiSlot]
  have hgram : GenX.gramG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idx s0)
      (pTh c T (idx s0)) (idx s0) (idx s0) = 1 := by
    unfold GenX.gramG GenX.inpM
    simp only [le_refl, ↓reduceDIte, hphi, mul_one]
    simp
  rw [show (⟨_, hu⟩ : Fin u) = ⟨idx s0, Nat.succ_le_of_lt hu⟩ from rfl,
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
    rw [← Finset.mul_sum, sum_ite_coord (hemb b), row_init (s0 := .emb b) rfl (hemb b)]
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

/-! ### The step-0 W_O uses -/

section Fo0

lemma softmax_diag_pos (p : Fin S) (sc : Fin S → ℝ) : 0 < causalSoftmaxRow p sc p := by
  rw [causalSoftmaxRow_eq]
  simp only [le_refl, ↓reduceIte]
  refine div_pos (Real.exp_pos _) (lt_of_lt_of_le (by simpa using Real.exp_pos (sc p))
    (Finset.single_le_sum (f := fun j => if j ≤ p then Real.exp (sc j) else 0)
      (fun j _ => by split_ifs <;> positivity) (Finset.mem_univ p)))

lemma sum_fin_lt {u k : ℕ} (hk : k ≤ u) (F : ℕ → ℝ) :
    ∑ s : Fin k, F s = ∑ j : Fin u, if (j : ℕ) < k then F j else 0 := by
  rw [Fin.sum_univ_eq_sum_range F k, Fin.sum_univ_eq_sum_range (fun j => if j < k then F j else 0) u,
    ← Finset.sum_filter]
  congr 1
  ext j
  simp only [Finset.mem_range, Finset.mem_filter]
  omega

variable (c : Cfg S d) (T : ℕ)

/-- The coefficient of the coordinate j in the limit W_V G-var of position r at stage u. -/
def coefZ (u : ℕ) (r : Fin S) (j : Fin u) : ℝ :=
  (if (j : ℕ) < idx (.fw 2 r : Slot S d) ∧ cls (aMat S d T) (aTr S d) j = cls (aMat S d T) (aTr S d)
      (idx (.fw 2 r : Slot S d)) then GenX.pg (pTh c T u) 0 (idx (.fw 2 r : Slot S d)) j else 0)
    + if (j : ℕ) = idx (.fw 2 r : Slot S d) then
      GenX.pg (pTh c T u) 0 (idx (.fw 2 r : Slot S d)) (idx (.fw 2 r : Slot S d)) else 0

/-- The step-0 limit attention weights at stage u. -/
def Pc (u : ℕ) (q r : Fin S) : ℝ := causalSoftmaxRow q (fun k => pMom c T u (idx (.sc 0 q k : Slot S d))) r

/-- The coefficients of the step-0 limit input of the W_O use at q, A_0q = Σ_r P_qr V_0r. -/
def aO (u s : ℕ) : Fin u → ℝ := fun j =>
  if h : ∃ q : Fin S, s = idx (.fo 0 q : Slot S d) then ∑ r, Pc c T u h.choose r * coefZ c T u r j else 0

lemma aO_fo (u : ℕ) (q : Fin S) (j : Fin u) :
    aO c T u (idx (.fo 0 q : Slot S d)) j = ∑ r, Pc c T u q r * coefZ c T u r j := by
  have h : ∃ q' : Fin S, idx (.fo 0 q : Slot S d) = idx (.fo 0 q' : Slot S d) := ⟨q, rfl⟩
  have hq : h.choose = q := by
    have := idx_inj h.choose_spec
    simp only [Slot.fo.injEq, true_and] at this
    exact this.symm
  simp only [aO, h, ↓reduceDIte]
  rw [hq]

variable {c} (hc : Reg c)
include hc

/-- The limit W_V G-var of position r is linear in the coordinates of the W_V uses. -/
lemma row_fwV {u : ℕ} (hu : u ≤ K S d T) (r : Fin S) (hr : idx (.fw 2 r : Slot S d) < u) (ξ : Fin u → ℝ) :
    pRow c T u ξ (idx (.fw 2 r : Slot S d)) = ∑ j, coefZ c T u r j * ξ j := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  simp only [eg, hr, ↓reduceDIte]
  rw [GenX.zG_decomp (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idealPsi c (Ostar c T)) hφ hu hr ξ]
  have hopp : ∀ t : ℕ, cls (aMat S d T) (aTr S d) t ≠ oppClass (aMat S d T) (aTr S d) (idx (.fw 2 r : Slot S d)) := by
    intro t ht
    obtain ⟨hm, htr⟩ := (cls_eq_opp_iff _ _).1 ht
    rw [aTr_fw] at htr
    have htt : aTr S d t = true := by simpa using htr
    unfold aTr at htt
    rcases hd : dec (S := S) (d := d) t with _ | v
    · simp [hd] at htt
    · cases v with
      | bo t' =>
          rw [← idx_of_dec hd, aMat_bo, aMat_fw] at hm
          exact absurd (congrArg Fin.val hm) (by simp)
      | _ => simp [hd] at htt
  simp only [hopp, ↓reduceIte, Finset.sum_const_zero, add_zero]
  rw [sum_fin_lt hr.le (fun s => if cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d)
    (idx (.fw 2 r : Slot S d)) then GenX.pg (pTh c T u) 0 (idx (.fw 2 r : Slot S d)) s * eg ξ s else 0)]
  simp only [coefZ, add_mul, Finset.sum_add_distrib]
  congr 1
  · refine Finset.sum_congr rfl fun j _ => ?_
    simp only [eg, j.isLt, ↓reduceDIte, Fin.eta]
    by_cases h1 : (j : ℕ) < idx (.fw 2 r : Slot S d) <;>
      by_cases h2 : cls (aMat S d T) (aTr S d) j = cls (aMat S d T) (aTr S d) (idx (.fw 2 r : Slot S d)) <;>
      simp [h1, h2]
  · rw [Finset.sum_eq_single ⟨_, hr⟩ (fun j _ hj => by
      simp only [show ¬ ((j : ℕ) = idx (.fw 2 r : Slot S d)) from fun h => hj (Fin.ext h), ↓reduceIte, zero_mul])
      (by simp)]
    simp [eg, hr]

omit hc in
lemma z_sc {u : ℕ} (v : ℕ → ℝ) (q k : Fin S) :
    idealZ c (Ostar c T) v (pMom c T u) (idx (.sc 0 q k : Slot S d)) = pMom c T u (idx (.sc 0 q k : Slot S d)) := by
  rw [idealZ_eq]
  simp only [evIdeal, dec_idx, evIdealSlot]

omit hc in
lemma z_zf0 {u : ℕ} (v : ℕ → ℝ) (μ : Fin 4) (r : Fin S) :
    idealZ c (Ostar c T) v (pMom c T u) (idx (.zf μ 0 r : Slot S d)) = 0 := by
  rw [idealZ_eq]
  simp only [evIdeal, dec_idx, evIdealSlot]
  exact Ostar_zero c T _ _

/-- The step-0 limit input of the W_O use at q is linear in the coordinates of the W_V uses. -/
lemma inp_fo0 {u : ℕ} (hu : u ≤ K S d T) (q : Fin S) (hs : idx (.fo 0 q : Slot S d) ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u (idx (.fo 0 q : Slot S d))
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      = ∑ j, aO c T u (idx (.fo 0 q : Slot S d)) j * ξ j := by
  have hr : ∀ r : Fin S, idx (.fw 2 r : Slot S d) < u := fun r =>
    lt_of_lt_of_le (idx_lt_idx (by simp [Slot.major])) hs
  rw [inp_stage c T hs]
  simp only [phiRow, dec_idx, phiSlot, aR, pR, scR, xR, z_sc, z_zf0, mul_zero, sub_zero, Fin.isValue]
  simp only [aO_fo, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [row_fwV T hc hu r (hr r), Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Pc]
  ring

omit hc in
/-- On the coordinate of the W_V use at p, only the step-0 W_O input at p has a nonzero coefficient. -/
lemma aO_sep {u : ℕ} {p q : Fin S} (hqp : q ≤ p) (hp : idx (.fw 2 p : Slot S d) < u) :
    aO c T u (idx (.fo 0 q : Slot S d)) ⟨_, hp⟩ = if q = p then Pc c T u p p
      * GenX.pg (pTh c T u) 0 (idx (.fw 2 p : Slot S d)) (idx (.fw 2 p : Slot S d)) else 0 := by
  rw [aO_fo, Finset.sum_eq_single p]
  · simp only [coefZ, lt_irrefl, false_and, ↓reduceIte, zero_add]
    split_ifs with h
    · subst h; rfl
    · simp only [Pc]
      rw [causalSoftmaxRow_masked _ _ _ (fun h' => h (le_antisymm hqp h')), zero_mul]
  · intro r _ hrp
    rcases lt_or_gt_of_ne hrp with h | h
    · have h1 : ¬ ((idx (.fw 2 p : Slot S d) : ℕ) < idx (.fw 2 r : Slot S d)) := by
        simp only [idx, base, Slot.major, Slot.minor]; omega
      have h2 : ¬ ((idx (.fw 2 p : Slot S d) : ℕ) = idx (.fw 2 r : Slot S d)) := fun e => hrp (by
        have := idx_inj e; simp only [Slot.fw.injEq, true_and] at this; exact this.symm)
      simp only [coefZ, h1, false_and, ↓reduceIte, h2, add_zero, mul_zero]
    · simp only [Pc]
      rw [causalSoftmaxRow_masked _ _ _ (fun h' => absurd (lt_of_le_of_lt hqp h) (not_lt.2 h')), zero_mul]
  · simp

variable (hx : LinearIndependent ℝ c.x)
include hx

/-- **The pivots of the step-0 forward uses of W_O are nonzero** when the token inputs x_p are linearly
    independent. -/
theorem pivot_fo_init : ∀ p : Fin S, pPiv c T (idx (.fo 0 p : Slot S d)) := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  suffices h : ∀ k, ∀ p : Fin S, (p : ℕ) = k → pPiv c T (idx (.fo 0 p : Slot S d)) from fun p => h _ p rfl
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro p hpk
  set u := idx (.fo 0 p : Slot S d) with hu_def
  have hu : u < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  have hp : idx (.fw 2 p : Slot S d) < u := idx_lt_idx (by simp [Slot.major])
  have hX : ∀ s ≤ u, cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u → ∀ ξ : Fin u → ℝ,
      GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
        = ∑ j, aO c T u s j * id ξ j := by
    intro s hs hcl ξ
    obtain ⟨q, rfl⟩ : ∃ q : Fin S, s = idx (.fo 0 q : Slot S d) := by
      rcases hs.lt_or_eq with h | h
      · obtain ⟨q, -, hq⟩ := cls_fo0 h hcl
        exact ⟨q, hq⟩
      · exact ⟨p, h⟩
    exact inp_fo0 T hc hu.le q hs ξ
  have ha : aO c T u u ∉ Submodule.span ℝ (aO c T u '' {s | s < u ∧ cls (aMat S d T) (aTr S d) s =
      cls (aMat S d T) (aTr S d) u}) := by
    intro hmem
    have hle : Submodule.span ℝ (aO c T u '' {s | s < u ∧ cls (aMat S d T) (aTr S d) s =
        cls (aMat S d T) (aTr S d) u}) ≤ LinearMap.ker (LinearMap.proj (R := ℝ) (φ := fun _ : Fin u => ℝ) ⟨_, hp⟩) := by
      rw [Submodule.span_le]
      rintro _ ⟨s, ⟨hs, hcl⟩, rfl⟩
      obtain ⟨q, hqp, rfl⟩ := cls_fo0 hs hcl
      simp only [SetLike.mem_coe, LinearMap.mem_ker, LinearMap.coe_proj, Function.eval]
      rw [aO_sep T hqp.le hp]
      simp only [ne_of_lt hqp, ↓reduceIte]
    have h0 := hle hmem
    simp only [LinearMap.mem_ker, LinearMap.coe_proj, Function.eval] at h0
    rw [aO_sep T le_rfl hp] at h0
    simp only [↓reduceIte] at h0
    exact mul_ne_zero (softmax_diag_pos p _).ne' (slope_ne hφ hp (pivot_fwV hc T hx p)) h0
  refine GenX.pivot_ne_of_linear (aMat S d T) (aTr S d) (fun _ => 1) (idealPsi c (Ostar c T)) hφ hu
    (fun s hs hcl => ?_) id Function.surjective_id (aO c T u) hX ha
  obtain ⟨q, hqp, rfl⟩ := cls_fo0 hs hcl
  rw [stage_piv hφ hs]
  exact ih q (by rw [← hpk]; exact hqp) q rfl

end Fo0

/-- **The pivot of the first transposed use of W_O is nonzero**: its limit input v_0 is a Gaussian coordinate. -/
theorem pivot_bo0 {c : Cfg S d} (hc : Reg c) {T : ℕ} (hT : 0 < T) : pPiv c T (idx (.bo 0 : Slot S d)) := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  set u := idx (.bo 0 : Slot S d) with hu_def
  have hu : u < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  have hrd : idx (.rd : Slot S d) < u := idx_lt_idx (by simp [Slot.major])
  refine GenX.pivot_first_ne _ _ _ _ _ hφ (fun t ht h => ?_) (fun _ => 1) ?_
  · obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 h
    have hm' := congrArg Fin.val hm
    rw [aMat_bo] at hm'
    rcases WO_of_aMat (ht.trans hu) hm' with ⟨t', r, rfl⟩ | ⟨t', rfl⟩
    · rw [aTr_fo, aTr_bo] at htr
      exact absurd htr (by simp)
    · rcases Nat.eq_zero_or_pos t' with h0 | h0
      · subst h0
        exact lt_irrefl _ ht
      · exact lt_asymm ht (idx_lt_idx (by simp only [Slot.major]; omega))
  · rw [inp_stage c T le_rfl]
    simp only [hu_def, phiRow, dec_idx, phiSlot, vR, Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
    rw [row_init (s0 := .rd) rfl hrd]
    exact one_ne_zero

end TensorEngine.Programs.AttentionAdam.Prog
