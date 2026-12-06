/- Limit pivots of the W_Q, W_K, W_V uses and of the step-0 W_O uses from linearly independent token inputs: the
   inputs of each family are linear in the Gaussian row with coefficients outside the span of the earlier ones
   (`pivot_of_family`). -/
import TensorEngine.Proofs.AttentionAdam.Consistent
import TensorEngine.Proofs.Programs.General.X.MLinPivot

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

/-- The uses of W_O: forward on A_tp, transposed on v_t. -/
def IsWO (S d k : ℕ) : Prop :=
  (∃ (t : ℕ) (p : Fin S), k = idx (Slot.fo (d := d) t p)) ∨ ∃ t : ℕ, k = idx (Slot.bo (S := S) (d := d) t)

lemma WO_of_aMat {T k : ℕ} (hk : k < K S d T) (h : (aMat S d T k : ℕ) = 3) : IsWO S d k := by
  unfold aMat at h
  rcases hd : dec (S := S) (d := d) k with _ | s
  · simp only [hd] at h
    omega
  · have hs := idx_of_dec hd
    cases s with
    | fw μ p => simp only [hd] at h; omega
    | fo t p => exact Or.inl ⟨t, p, hs.symm⟩
    | bo t => exact Or.inr ⟨t, hs.symm⟩
    | _ => simp only [hd] at h; omega

/-- The uses of W_Q, W_K, W_V (matrices 0-2) are their forward uses on the tokens. -/
lemma fw_of_aMat {T k : ℕ} (hk : k < K S d T) (h : (aMat S d T k : ℕ) < 3) :
    ∃ (μ : Fin 3) (p : Fin S), k = idx (.fw μ p : Slot S d) := by
  unfold aMat at h
  rcases hd : dec (S := S) (d := d) k with _ | s
  · simp only [hd] at h
    omega
  · have hs := idx_of_dec hd
    cases s with
    | fw μ p => exact ⟨μ, p, hs.symm⟩
    | _ => simp only [hd] at h; omega

/-- The initial slots (embedding columns, initial readout) use their own matrices. -/
lemma aMat_init (T : ℕ) {s0 : Slot S d} (h0 : s0.major = 0) : (aMat S d T (idx s0) : ℕ) = idx s0 + 4 := by
  have hk : idx s0 < K S d T := idx_lt_base_of (by omega)
  cases s0 <;> simp only [Slot.major] at h0 <;> first | omega | (simp only [aMat, dec_idx]; omega)

/-- An initial slot is the first use of its matrix. -/
lemma init_first (T : ℕ) {s0 : Slot S d} (h0 : s0.major = 0) :
    ∀ s < idx s0, aMat S d T s ≠ aMat S d T (idx s0) := by
  intro s hs h
  have hK : idx s0 < K S d T := idx_lt_base_of (by omega)
  have h' := congrArg Fin.val h
  rw [aMat_init T h0] at h'
  rcases aMat_cases (T := T) (lt_trans hs hK) with h1 | h1 <;> omega

/-- The instructions of the class of the use of W_μ (μ < 3) at q below it are its uses at r < q. -/
lemma cls_fw {T s : ℕ} {μ : Fin 3} {q : Fin S} (hs : s < idx (.fw μ q : Slot S d))
    (h : cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) (idx (.fw μ q : Slot S d))) :
    ∃ r : Fin S, r < q ∧ s = idx (.fw μ r : Slot S d) := by
  have hK : idx (.fw μ q : Slot S d) < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  have hm := congrArg Fin.val ((cls_eq_iff _ _).1 h).1
  rw [aMat_fw] at hm
  unfold aMat at hm
  have hμ := μ.isLt
  rcases hd : dec (S := S) (d := d) s with _ | t
  · simp only [hd] at hm; omega
  · have hst := idx_of_dec hd
    cases t with
    | fw μ' r =>
        simp only [hd] at hm
        obtain rfl : μ' = μ := Fin.ext (by simpa using hm)
        refine ⟨r, ?_, hst.symm⟩
        rw [← hst] at hs
        simp only [idx, base, Slot.major, Slot.minor] at hs
        exact Fin.lt_def.2 (by omega)
    | _ => simp only [hd] at hm; omega

/-- The instructions of the class of the W_O use at (t, q) below it are the W_O uses at (t', r) before (t, q). -/
lemma cls_fo {T s t : ℕ} {q : Fin S} (hK : idx (.fo t q : Slot S d) < K S d T) (hs : s < idx (.fo t q : Slot S d))
    (h : cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) (idx (.fo t q : Slot S d))) :
    ∃ (t' : ℕ) (r : Fin S), s = idx (.fo t' r : Slot S d) ∧ (t' < t ∨ t' = t ∧ r < q) := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 h
  have hm' := congrArg Fin.val hm
  rw [aMat_fo] at hm'
  rcases WO_of_aMat (lt_trans hs hK) hm' with ⟨t', r, rfl⟩ | ⟨t', rfl⟩
  · refine ⟨t', r, rfl, ?_⟩
    have hR : (q : ℕ) < R S d := lt_of_lt_of_le q.isLt (by unfold R; nlinarith [Nat.le_mul_self S])
    have hidx := hs
    simp only [idx, base, Slot.major, Slot.minor] at hidx
    rcases lt_trichotomy t' t with h1 | rfl | h1
    · exact Or.inl h1
    · exact Or.inr ⟨rfl, Fin.lt_def.2 (by omega)⟩
    · have : (8 + 10 * (t + 1)) * R S d ≤ (8 + 10 * t') * R S d := Nat.mul_le_mul_right _ (by omega)
      nlinarith
  · rw [aTr_bo, aTr_fo] at htr
    exact absurd htr (by simp)

/-- All forward uses of W_O share a class. -/
lemma cls_fo_fo (T t t' : ℕ) (p p' : Fin S) :
    cls (aMat S d T) (aTr S d) (idx (.fo t p : Slot S d)) = cls (aMat S d T) (aTr S d) (idx (.fo t' p' : Slot S d)) :=
  (cls_eq_iff _ _).2 ⟨by rw [aMat_fo, aMat_fo], by rw [aTr_fo, aTr_fo]⟩

/-- The instructions of the class of the transposed W_O use at step t below it are its uses at the steps r < t. -/
lemma cls_bo {T s t : ℕ} (hK : idx (.bo t : Slot S d) < K S d T) (hs : s < idx (.bo t : Slot S d))
    (h : cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) (idx (.bo t : Slot S d))) :
    ∃ r < t, s = idx (.bo r : Slot S d) := by
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 h
  have hm' := congrArg Fin.val hm
  rw [aMat_bo] at hm'
  rcases WO_of_aMat (lt_trans hs hK) hm' with ⟨t', r, rfl⟩ | ⟨r, rfl⟩
  · rw [aTr_fo, aTr_bo] at htr
    exact absurd htr (by simp)
  · refine ⟨r, ?_, rfl⟩
    by_contra hr
    exact absurd hs (not_lt.2 (base_mono (by simp only [Slot.major]; omega)))

/-- The instructions of the class of the step-0 W_O use at q below it are the step-0 W_O uses at r < q. -/
lemma cls_fo0 {T s : ℕ} {q : Fin S} (hs : s < idx (.fo 0 q : Slot S d))
    (h : cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) (idx (.fo 0 q : Slot S d))) :
    ∃ r : Fin S, r < q ∧ s = idx (.fo 0 r : Slot S d) := by
  obtain ⟨t', r, rfl, h1 | ⟨rfl, hr⟩⟩ :=
    cls_fo (idx_lt_base_of (by simp only [Slot.major]; omega)) hs h
  · omega
  · exact ⟨r, hr, rfl⟩

/-! ### The limit at a stage -/

section Stage

variable (c : Cfg S d) (T : ℕ)

section Entry

variable [AdamMlp.Plan c.adam]

/-- The limit parameters at stage u. -/
abbrev pTh (u : ℕ) : GenX.ParG u :=
  GenX.thetaStarG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idealPsi c (Ostar c T)) (K S d T) u

/-- The G-var row at stage u, by index. -/
abbrev pRow (u : ℕ) (ξ : Fin u → ℝ) : ℕ → ℝ :=
  eg (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)

/-- The stored limit moments at stage u, by index. -/
abbrev pMom (u : ℕ) : ℕ → ℝ := eg fun b : Fin u => GenX.pg (pTh c T u) 4 b b

end Entry

/-- The pivot of instruction u at its own stage. -/
abbrev pPiv (u : ℕ) : Prop :=
  cholRec (cls (aMat S d T) (aTr S d)) (GenX.gramG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u
    (pTh c T u)) u u ≠ 0

lemma eg_castLE {k K : ℕ} (h : k ≤ K) (w : Fin K → ℝ) {i : ℕ} (hi : i < k) :
    eg (fun c : Fin k => w (Fin.castLE h c)) i = eg w i := by
  simp only [eg, hi, lt_of_lt_of_le hi h, ↓reduceDIte]
  rfl

/-- An ideal input at an earlier index reads the restricted moments and row as the full ones. -/
lemma idealPhi_restrict (Of : OuterFns S) {s u : ℕ} (h : s ≤ u) (m v : Fin u → ℝ) :
    idealPhi c Of s (fun b : Fin s => m (Fin.castLE h b)) (fun b => v (Fin.castLE h b))
      = phiRow c s (eg v) (idealZ c Of (eg v) (eg m)) := by
  have hv : Agree s (eg fun b : Fin s => v (Fin.castLE h b)) (eg v) := fun b hb => eg_castLE h v hb
  have hm : Agree s (eg fun b : Fin s => m (Fin.castLE h b)) (eg m) := fun b hb => eg_castLE h m hb
  exact phiRow_congr c s hv fun e he => idealZ_congr Of e (hv.mono he.le) (hm.mono (by omega))

/-- The limit input of instruction s at a later stage u is its row function on the stage's row. -/
lemma inp_stage {u s : ℕ} (hs : s ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u s
        (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      = phiRow c s (pRow c T u ξ) (idealZ c (Ostar c T) (pRow c T u ξ) (pMom c T u)) := by
  unfold GenX.inpM
  simp only [hs, ↓reduceDIte, one_mul]
  exact idealPhi_restrict c _ hs (fun b : Fin u => GenX.pg (pTh c T u) 4 b b) _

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

/-- **Pivots of a family** F q whose class below F q is {F r : r < q} and whose limit inputs are linear in the Gaussian
    row with coefficients a: nonzero when each a (F q) (F q) is outside the span of the earlier ones. -/
theorem pivot_of_family (hφ : JointPL (idealPhi c (Ostar c T))) (F : Fin S → ℕ) (hK : ∀ q, F q < K S d T)
    (hcls : ∀ q s, s < F q → cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) (F q) → ∃ r < q, s = F r)
    (a : (u : ℕ) → ℕ → Fin u → ℝ)
    (hX : ∀ q r, F r ≤ F q → ∀ ξ : Fin (F q) → ℝ, GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T (F q))
      (F q) (F r) (GenX.zG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (F q) (pTh c T (F q)) ξ)
        = ∑ j, a (F q) (F r) j * ξ j)
    (ha : ∀ q, a (F q) (F q) ∉ Submodule.span ℝ ((fun r => a (F q) (F r)) '' {r | r < q})) :
    ∀ q, pPiv c T (F q) := by
  intro q
  induction q using WellFoundedLT.induction with
  | _ q ih =>
  refine GenX.pivot_ne_of_linear (aMat S d T) (aTr S d) (fun _ => 1) (idealPsi c (Ostar c T)) hφ (hK q)
    (fun s hs hcl => ?_) (a (F q)) (fun s hs hcl ξ => ?_) (fun hmem => ha q (Submodule.span_mono ?_ hmem))
  · obtain ⟨r, hrq, rfl⟩ := hcls q s hs hcl
    rw [stage_piv hφ hs]
    exact ih r hrq
  · rcases hs.lt_or_eq with h | h
    · obtain ⟨r, -, rfl⟩ := hcls q s h hcl
      exact hX q r h.le ξ
    · subst h
      exact hX q q le_rfl ξ
  · rintro _ ⟨s, ⟨hs, hcl⟩, rfl⟩
    obtain ⟨r, hrq, rfl⟩ := hcls q s hs hcl
    exact ⟨r, hrq, rfl⟩

end Stage

/-! ### The W_Q, W_K, W_V uses -/

section Fw

variable (c : Cfg S d)

/-- The coefficients of the limit input H_r of the use of W_μ at r on the embedding coordinates. -/
def aFw (μ : Fin 3) (u s : ℕ) : Fin u → ℝ := fun j =>
  if h : ∃ r : Fin S, s = idx (.fw μ r : Slot S d) then
    ∑ b, c.x h.choose b * (if (j : ℕ) = idx (.emb b : Slot S d) then 1 else 0)
  else 0

lemma aFw_fw (μ : Fin 3) (u : ℕ) (r : Fin S) (j : Fin u) :
    aFw c μ u (idx (.fw μ r : Slot S d)) j = ∑ b, c.x r b * (if (j : ℕ) = idx (.emb b : Slot S d) then 1 else 0) := by
  have h : ∃ r' : Fin S, idx (.fw μ r : Slot S d) = idx (.fw μ r' : Slot S d) := ⟨r, rfl⟩
  have hr : h.choose = r := by
    have := idx_inj h.choose_spec
    simp only [Slot.fw.injEq, true_and] at this
    exact this.symm
  simp only [aFw, h, ↓reduceDIte, hr]

variable {c} (T : ℕ) (hc : Reg c) (hx : LinearIndependent ℝ c.x)
include hc hx

/-- **The pivots of the W_Q, W_K, W_V uses are nonzero** when the token inputs x_p are linearly independent. -/
theorem pivot_fw (μ : Fin 3) : ∀ q : Fin S, pPiv c T (idx (.fw μ q : Slot S d)) := by
  refine pivot_of_family (jointPL_idealPhi hc.entry (outerPL_star T hc.entry)) (fun q => idx (.fw μ q : Slot S d))
    (fun q => idx_lt_base_of (by simp only [Slot.major]; omega)) (fun q s hs hcl => cls_fw hs hcl) (aFw c μ)
    (fun q r hrq ξ => ?_) (fun q hmem => ?_)
  -- the inputs are linear in the embedding coordinates
  · have hemb : ∀ b : Fin d, idx (.emb b : Slot S d) < idx (.fw μ q : Slot S d) :=
      fun b => idx_lt_idx (by simp [Slot.major])
    rw [inp_stage c T hrq]
    simp only [phiRow, dec_idx]
    simp only [phiSlot, hR, aFw_fw, Finset.sum_mul, mul_assoc]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [← Finset.mul_sum, sum_ite_coord (hemb b), row_init (s0 := .emb b) rfl (hemb b)]
  -- the coefficients restricted to the embedding coordinates are the x_r
  · have hemb : ∀ b : Fin d, idx (.emb b : Slot S d) < idx (.fw μ q : Slot S d) :=
      fun b => idx_lt_idx (by simp [Slot.major])
    set π : (Fin (idx (.fw μ q : Slot S d)) → ℝ) →ₗ[ℝ] (Fin d → ℝ) := LinearMap.funLeft ℝ ℝ fun b => ⟨_, hemb b⟩
    have hπ : ∀ r : Fin S, π (aFw c μ _ (idx (.fw μ r : Slot S d))) = c.x r := fun r => by
      funext b
      simp only [π, LinearMap.funLeft_apply, aFw_fw]
      rw [Finset.sum_eq_single b (fun b' _ hb' => by
        have hne : ¬ ((idx (.emb b : Slot S d) : ℕ) = idx (.emb b' : Slot S d)) := fun h => hb' (by
          have := idx_inj h; simp only [Slot.emb.injEq] at this; exact this.symm)
        simp only [hne, ↓reduceIte, mul_zero]) (by simp)]
      simp
    have hmem' := Submodule.mem_map_of_mem (f := π) hmem
    rw [Submodule.map_span, hπ q] at hmem'
    refine hx.notMem_span_image (s := {r | r < q}) (x := q) (by simp) (Submodule.span_mono ?_ hmem')
    rintro _ ⟨_, ⟨r, hrq, rfl⟩, rfl⟩
    exact ⟨r, hrq, (hπ r).symm⟩

end Fw

/-! ### The step-0 W_O uses -/

section Fo0

lemma softmax_diag_pos (p : Fin S) (sc : Fin S → ℝ) : 0 < causalSoftmaxRow p sc p := by
  rw [causalSoftmaxRow_eq]
  simp only [le_refl, ↓reduceIte]
  refine div_pos (Real.exp_pos _) (lt_of_lt_of_le (by simpa using Real.exp_pos (sc p))
    (Finset.single_le_sum (f := fun j => if j ≤ p then Real.exp (sc j) else 0)
      (fun j _ => by split_ifs <;> positivity) (Finset.mem_univ p)))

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
  have hφ := jointPL_idealPhi hc.entry (outerPL_star T hc.entry)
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
lemma z_sc {m : ℕ → ℝ} {t : ℕ} (v : ℕ → ℝ) (q k : Fin S) :
    idealZ c (Ostar c T) v m (idx (.sc t q k : Slot S d)) = m (idx (.sc t q k : Slot S d)) := by
  rw [idealZ_eq]
  simp only [evIdeal, dec_idx, evIdealSlot]

omit hc in
lemma z_zf0 {m : ℕ → ℝ} (v : ℕ → ℝ) (μ : Fin 4) (r : Fin S) :
    idealZ c (Ostar c T) v m (idx (.zf μ 0 r : Slot S d)) = 0 := by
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
  simp only [phiRow, dec_idx, phiSlot, aR, pR, scR, xR, AdamMlp.mCarry_adam, z_sc, z_zf0, mul_zero, sub_zero, Fin.isValue]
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
  have hφ := jointPL_idealPhi hc.entry (outerPL_star T hc.entry)
  have hK : ∀ q : Fin S, idx (.fo 0 q : Slot S d) < K S d T :=
    fun q => idx_lt_base_of (by simp only [Slot.major]; omega)
  refine pivot_of_family hφ (fun q => idx (.fo 0 q : Slot S d)) hK (fun q s hs hcl => cls_fo0 hs hcl) (aO c T)
    (fun q r hrq ξ => inp_fo0 T hc (hK q).le r hrq ξ) (fun p hmem => ?_)
  beta_reduce at hmem ⊢
  have hp : idx (.fw 2 p : Slot S d) < idx (.fo 0 p : Slot S d) := idx_lt_idx (by simp [Slot.major])
  -- on the coordinate of the W_V use at p only A_0p has a nonzero coefficient
  have hle : Submodule.span ℝ ((fun r => aO c T _ (idx (.fo 0 r : Slot S d))) '' {r | r < p})
      ≤ LinearMap.ker (LinearMap.proj (R := ℝ) (φ := fun _ : Fin (idx (.fo 0 p : Slot S d)) => ℝ) ⟨_, hp⟩) := by
    rw [Submodule.span_le]
    rintro _ ⟨r, (hrp : r < p), rfl⟩
    simp only [SetLike.mem_coe, LinearMap.mem_ker, LinearMap.coe_proj, Function.eval]
    rw [aO_sep T (le_of_lt hrp) hp]
    simp only [ne_of_lt hrp, ↓reduceIte]
  have h0 := hle hmem
  simp only [LinearMap.mem_ker, LinearMap.coe_proj, Function.eval] at h0
  rw [aO_sep T le_rfl hp] at h0
  simp only [↓reduceIte] at h0
  exact mul_ne_zero (softmax_diag_pos p _).ne' (slope_ne hφ hp (pivot_fw T hc hx 2 p)) h0

end Fo0

/-- **The pivot of the first transposed use of W_O is nonzero**: its limit input v_0 is a Gaussian coordinate. -/
theorem pivot_bo0 {c : Cfg S d} (T : ℕ) (hc : Reg c) (hT : 0 < T) : pPiv c T (idx (.bo 0 : Slot S d)) := by
  have hφ := jointPL_idealPhi hc.entry (outerPL_star T hc.entry)
  have hu : idx (.bo 0 : Slot S d) < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  have hrd : idx (.rd : Slot S d) < idx (.bo 0 : Slot S d) := idx_lt_idx (by simp [Slot.major])
  refine GenX.pivot_first_ne _ _ _ _ _ hφ (fun t ht h => ?_) (fun _ => 1) ?_
  · obtain ⟨r, hr, -⟩ := cls_bo hu ht h
    omega
  · rw [inp_stage c T le_rfl]
    simp only [phiRow, dec_idx, phiSlot, vR, Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero]
    rw [row_init (s0 := .rd) rfl hrd]
    exact one_ne_zero

end TensorEngine.Programs.AttentionAdam.Prog
